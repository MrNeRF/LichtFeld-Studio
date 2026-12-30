/* SPDX-FileCopyrightText: 2025 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "core/camera.hpp"
#include "core/camera_training.hpp"
#include "core/cuda/lanczos_resize/lanczos_resize.hpp"
#include "core/cuda/mask_normalization.hpp"
#include "core/shared_image_ops.hpp"
#if LFS_HAS_CUDA
#include "core/cuda_error_typed.hpp"
#endif
#include "core/image_io.hpp"
#include "core/image_loader.hpp"
#include "core/logger.hpp"
#include "core/native_fs.hpp"
#include "core/normal_prior_rotation.hpp"
#include "core/path_utils.hpp"
#include "core/tensor_backend.hpp"
#if LFS_HAS_CUDA
#include "core/tensor_cuda_interop.hpp"
#endif
#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#if LFS_HAS_CUDA
#include <cuda_runtime.h>
#endif
#include <format>
#include <stdexcept>

namespace lfs::core {
    std::expected<double, lfs::Error> temporalObservationTime(const Camera* camera) {
        const auto failure = [](std::string message) {
            return std::unexpected(lfs::make_error({
                .code = lfs::ErrorCode::FailedPrecondition,
                .domain = lfs::ErrorDomain::Core,
                .user_message = std::move(message),
                .detection = LFS_SOURCE_SITE_CURRENT(),
            }));
        };
        if (!camera)
            return failure("Temporal capture contains a null camera");
        const auto seconds = camera->capture_seconds();
        if (!seconds || !std::isfinite(*seconds) || *seconds < 0.0) {
            return failure(std::format(
                "Invalid capture time for camera '{}'", path_to_utf8(camera->image_path())));
        }
        return *seconds;
    }

    // Host data uploaded on a CUDA stream must land before its source is freed;
    // the other backends copy synchronously.
    static void finish_upload([[maybe_unused]] cudaStream_t stream, [[maybe_unused]] const char* what) {
#if LFS_HAS_CUDA
        if (stream) {
            LFS_CUDA_TRY(cudaStreamSynchronize(stream), stream, what);
        }
#endif
    }

    static Tensor resize_prior(const Tensor& source, const int height, const int width,
                               const gpu_ops::Resample mode, cudaStream_t stream) {
        if (const auto backend = gpu_backend_of(source)) {
            if (const auto* ops = shared_image_ops(*backend); ops && ops->resize) {
#if LFS_HAS_CUDA
                if (*backend == GpuBackend::CUDA) {
                    const CUDAStreamGuard execution_scope(stream);
                    return ops->resize(source, height, width, mode, 2);
                }
#endif
                return ops->resize(source, height, width, mode, 2);
            }
        }
        return mode == gpu_ops::Resample::NormalPrior
                   ? resize_normal_prior(source, height, width, stream)
                   : resize_depth_prior(source, height, width, stream);
    }

    static GpuBackend tensor_backend(const Tensor& tensor) {
        return gpu_backend_of(tensor).value_or(default_gpu_backend());
    }

    static Tensor normalize_mask_bytes_for_backend(const Tensor& bytes) {
#if LFS_HAS_CUDA
        if (tensor_backend(bytes) == GpuBackend::CUDA)
            return cuda::normalize_mask_bytes(bytes);
#endif
        const auto* const ops = shared_image_ops(tensor_backend(bytes));
        if (!ops || !ops->convert)
            throw std::runtime_error("Mask byte normalization is unavailable for the active tensor backend");
        auto normalized = Tensor::empty(bytes.shape(), Device::GPU, DataType::Float32);
        ops->convert(bytes, normalized, gpu_ops::ImageConversion::MaskU8HWToF32HW,
                     bytes.shape()[0], bytes.shape()[1], 1, {});
        return normalized;
    }

    static Tensor quantize_mask_to_grid_for_backend(Tensor& mask) {
#if LFS_HAS_CUDA
        if (tensor_backend(mask) == GpuBackend::CUDA)
            return cuda::quantize_mask_to_byte_grid(mask, false);
#endif
        mask = mask.contiguous().clamp(0.0f, 1.0f);
        auto bytes = mask.mul(255.0f).to(DataType::UInt8).contiguous();
        mask = normalize_mask_bytes_for_backend(bytes);
        return {};
    }

    static Tensor threshold_mask_for_backend(const Tensor& mask, const float threshold) {
#if LFS_HAS_CUDA
        if (tensor_backend(mask) == GpuBackend::CUDA)
            return cuda::threshold_mask(mask, threshold);
#endif
        auto result = mask.contiguous();
        const auto* const ops = shared_image_ops(tensor_backend(mask));
        if (!ops || !ops->mask)
            throw std::runtime_error("Mask thresholding is unavailable for the active tensor backend");
        ops->mask(result, gpu_ops::MaskTransform::Threshold, threshold);
        return result.to(DataType::UInt8).contiguous();
    }

    static Tensor resize_mask(const Tensor& mask, const int height, const int width, const MaskSampling sampling,
                              cudaStream_t stream) {
        if (sampling == MaskSampling::Continuous)
            return resize_prior(mask, height, width, gpu_ops::Resample::LanczosGray, stream);
#if LFS_HAS_CUDA
        if (tensor_backend(mask) == GpuBackend::CUDA)
            return lanczos_resize_grayscale(mask, height, width, 2, stream, false, sampling);
#endif
        return resize_three_class_mask(mask, height, width, stream);
    }

    // Directs CUDA work to the camera's stream. Other backends keep their own queue.
#if LFS_HAS_CUDA
    using CameraStreamScope = std::optional<CUDAStreamGuard>;
    static CameraStreamScope enter_camera_stream(cudaStream_t stream) {
        // The guard cannot move, and MSVC does not elide it out of a conditional expression.
        if (default_gpu_backend() == GpuBackend::CUDA)
            return CameraStreamScope(std::in_place, stream);
        return CameraStreamScope();
    }
#else
    struct CameraStreamScope {};
    static CameraStreamScope enter_camera_stream(cudaStream_t) { return {}; }
#endif

    static Tensor world_to_view(const Tensor& R, const Tensor& t) {
        // Create 4x4 identity matrix
        auto w2c = Tensor::eye(4, R.device());

        // Set rotation and translation parts
        auto w2c_cpu = w2c.cpu();
        auto R_cpu = R.cpu();
        auto t_cpu = t.cpu().reshape({3});

        auto w2c_acc = w2c_cpu.accessor<float, 2>();
        auto R_acc = R_cpu.accessor<float, 2>();
        auto t_acc = t_cpu.accessor<float, 1>();

        // Copy rotation [0:3, 0:3] = R
        for (size_t i = 0; i < 3; ++i) {
            for (size_t j = 0; j < 3; ++j) {
                w2c_acc(i, j) = R_acc(i, j);
            }
        }

        // Copy translation [0:3, 3] = t
        for (size_t i = 0; i < 3; ++i) {
            w2c_acc(i, 3) = t_acc(i);
        }

        // Return as [1, 4, 4] on the GPU
        return w2c_cpu.to(Device::GPU).unsqueeze(0).contiguous();
    }

    static std::array<float, 9> camera_rotation_to_cpu_array(const Tensor& R) {
        std::array<float, 9> result{};
        auto R_cpu = R.cpu().contiguous();
        auto R_acc = R_cpu.accessor<float, 2>();
        for (size_t row = 0; row < 3; ++row) {
            for (size_t col = 0; col < 3; ++col) {
                result[row * 3 + col] = R_acc(row, col);
            }
        }
        return result;
    }

    static std::optional<std::array<float, 9>> normal_prior_rotation(
        const Camera::SourceState& source, const bool world_space, const std::array<float, 9>& prior_world_rotation) {
        std::array<float, 9> result{};
        if (!world_space) {
            if (!source.undistort_prepared || !is_view(source.undistort_params))
                return std::nullopt;
            const auto& view_to_source = source.undistort_params.view_rotation;
            for (size_t row = 0; row < 3; ++row)
                for (size_t col = 0; col < 3; ++col)
                    result[row * 3 + col] = view_to_source[col * 3 + row];
            return result;
        }

        const auto w2c = camera_rotation_to_cpu_array(source.R);
        for (size_t row = 0; row < 3; ++row)
            for (size_t col = 0; col < 3; ++col)
                for (size_t k = 0; k < 3; ++k)
                    result[row * 3 + col] += w2c[row * 3 + k] * prior_world_rotation[k * 3 + col];
        return result;
    }

    std::optional<std::array<float, 9>> normal_prior_rotation(
        const Camera& camera, const bool world_space, const std::array<float, 9>& prior_world_rotation) {
        return normal_prior_rotation(camera.source_state(), world_space, prior_world_rotation);
    }

    namespace {
        [[nodiscard]] std::pair<int, int> compute_resized_source_dimensions(
            const Camera::SourceState& source, const int resize_factor, const int max_width,
            int* const source_width, int* const source_height) {
            int width = 0;
            int height = 0;
            if (source.has_image && !source.image_path.empty()) {
                const auto image_info = get_image_info(source.image_path);
                width = std::get<0>(image_info);
                height = std::get<1>(image_info);
            } else if (source.undistort_prepared) {
                width = source.undistort_params.src_width;
                height = source.undistort_params.src_height;
            } else {
                width = source.camera_width;
                height = source.camera_height;
            }
            if (source_width)
                *source_width = width;
            if (source_height)
                *source_height = height;

            width = (std::max)(1, width);
            height = (std::max)(1, height);
            return resized_image_dimensions(width, height, resize_factor, max_width);
        }
    } // namespace

    Camera::Camera(const Tensor& R,
                   const Tensor& T,
                   float focal_x, float focal_y,
                   float center_x, float center_y,
                   const Tensor radial_distortion,
                   const Tensor tangential_distortion,
                   CameraModelType camera_model_type,
                   const std::string& image_name,
                   const std::filesystem::path& image_path,
                   const std::filesystem::path& mask_path,
                   int camera_width, int camera_height,
                   int uid,
                   int camera_id,
                   const std::filesystem::path& depth_path,
                   const std::filesystem::path& normal_path)
        : _uid(uid),
          _camera_id(camera_id),
          _focal_x(focal_x),
          _focal_y(focal_y),
          _center_x(center_x),
          _center_y(center_y),
          _R(R),
          _T(T),
          _radial_distortion(radial_distortion),
          _tangential_distortion(tangential_distortion),
          _camera_model_type(camera_model_type),
          _image_name(image_name),
          _image_path(image_path),
          _mask_path(mask_path),
          _depth_path(depth_path),
          _normal_path(normal_path),
          _camera_width(camera_width),
          _camera_height(camera_height),
          _image_width(camera_width),
          _image_height(camera_height) {

        // Validate inputs
        if (!R.is_valid() || R.numel() == 0) {
            LOG_ERROR("Camera constructor: R tensor is invalid or empty");
            throw std::runtime_error("Camera constructor: R tensor is invalid or empty");
        }
        if (!T.is_valid() || T.numel() == 0) {
            LOG_ERROR("Camera constructor: T tensor is invalid or empty");
            throw std::runtime_error("Camera constructor: T tensor is invalid or empty");
        }
        // Cameras without lens distortion carry empty float32 coefficient tensors, as the
        // project format requires. Coefficients passed by loaders are kept unchanged.
        if (!_radial_distortion.is_valid())
            _radial_distortion = Tensor::empty({0}, Device::CPU, DataType::Float32);
        if (!_tangential_distortion.is_valid())
            _tangential_distortion = Tensor::empty({0}, Device::CPU, DataType::Float32);

        // Compute world-to-view transform
        _world_view_transform = world_to_view(R, T);

        // Compute camera position: inverse of w2v gives c2w, position is c2w[:3, 3]
        // For transformation matrix [R|t], inverse is [R^T | -R^T*t]
        auto w2v_cpu = _world_view_transform.squeeze(0).cpu();
        auto w2v_acc = w2v_cpu.accessor<float, 2>();

        // Extract 3x3 rotation part
        std::vector<float> rot_data(9);
        for (size_t i = 0; i < 3; ++i) {
            for (size_t j = 0; j < 3; ++j) {
                rot_data[i * 3 + j] = w2v_acc(i, j);
            }
        }
        auto R_part = Tensor::from_vector(rot_data, TensorShape({3, 3}), Device::CPU);

        // Extract translation part
        std::vector<float> t_data = {w2v_acc(0, 3), w2v_acc(1, 3), w2v_acc(2, 3)};
        auto t_part = Tensor::from_vector(t_data, TensorShape({3}), Device::CPU);

        // Compute camera position: -R^T * t
        auto R_T = R_part.transpose(0, 1);
        auto cam_pos = R_T.matmul(t_part.unsqueeze(1)).squeeze(1).neg();

        _cam_position = cam_pos.to(Device::GPU).contiguous();

        _FoVx = focal2fov(_focal_x, _camera_width);
        _FoVy = focal2fov(_focal_y, _camera_height);

        // Create _stream lazily on first synchronous fallback load so datasets with
        // tens of thousands of pinhole views do not create/teardown tens of thousands
        // of unused CUDA streams when PipelinedImageLoader is active.
        _stream = nullptr;
    }

    cudaStream_t Camera::camera_stream() const {
#if LFS_HAS_CUDA
        // Camera metadata and the other backends do not need a CUDA image stream.
        if (default_gpu_backend() != GpuBackend::CUDA || !gpu_backend_available(GpuBackend::CUDA))
            return nullptr;
        const std::lock_guard lock(_stream_mutex);
        if (_stream != nullptr)
            return _stream;

        cudaStream_t stream = nullptr;
        const auto stream_create_site = LFS_SOURCE_SITE_CURRENT();
        ::lfs::core::record_cuda_breadcrumb(
            "cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking)",
            __FILE__, __LINE__, nullptr);
        const auto stream_create_state = ::lfs::core::prepare_cuda_check(
            "cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking)",
            stream_create_site, nullptr);
        const cudaError_t stream_create_status =
            cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking);
        const auto stream_create_completion =
            ::lfs::core::complete_cuda_check(stream_create_status, stream_create_state);
        if (stream_create_completion.effective_error != cudaSuccess) {
            ::lfs::core::log_cuda_teardown_failure(
                stream_create_status, stream_create_state, stream_create_completion,
                "cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking)",
                "camera stream creation, falling back to default stream",
                stream_create_site);
            return nullptr;
        }
        _stream = stream;
        return _stream;
#else
        return nullptr;
#endif
    }

    std::shared_ptr<Camera> Camera::make_pinhole_view(const UndistortParams& params, const int uid,
                                                      const std::string& image_name) const {
        const auto source = source_state();
        const auto rotation = Tensor::from_vector(
                                  std::vector<float>(std::begin(params.view_rotation), std::end(params.view_rotation)),
                                  {3, 3}, Device::CPU)
                                  .transpose(0, 1)
                                  .contiguous();
        auto view = std::make_shared<Camera>(
            rotation.matmul(source.R.cpu()), rotation.matmul(source.T.cpu().reshape({3, 1})).reshape({3}),
            params.dst_fx, params.dst_fy, params.dst_cx, params.dst_cy, Tensor{}, Tensor{},
            CameraModelType::PINHOLE, image_name, source.image_path, mask_path(),
            params.dst_width, params.dst_height, uid, _camera_id, source.depth_path, source.normal_path);
        view->_photograph_uid = _uid;
        view->_capture_seconds = _capture_seconds;
        view->_split = _split;
        view->_has_alpha = _has_alpha;
        view->_has_image = source.has_image;
        {
            const std::lock_guard lock(_mask_mutex);
            view->_extra_mask_paths = _extra_mask_paths;
            view->_mask_asset_uuid = _mask_asset_uuid;
            view->_mask_asset_owner = _mask_asset_owner;
            view->_in_memory_mask_raw = _in_memory_mask_raw;
            view->_mask_revision = _mask_revision;
        }
        view->_sfm_observations = _sfm_observations;
        view->_sfm_observation_source = _sfm_observation_source;
        view->_sfm_observation_node = _sfm_observation_node;
        view->_sfm_observation_count = _sfm_observation_count;
        view->adopt_undistortion(params, UndistortDestination::Calibration);
        view->prepare_undistortion();
        view->restore_image_dimensions(view->camera_width(), view->camera_height(), false);
        return view;
    }

    static void retire_camera_stream([[maybe_unused]] cudaStream_t stream) noexcept {
#if LFS_HAS_CUDA
        if (!stream)
            return;
        release_cuda_stream(stream);
        LFS_CUDA_LOG_STREAM_DESTROY(stream, "camera stream teardown");
#endif
    }

    Camera::~Camera() {
        cudaStream_t stream = nullptr;
        {
            const std::lock_guard lock(_stream_mutex);
            stream = _stream;
            _stream = nullptr;
        }
        retire_camera_stream(stream);
    }

    Camera::Camera(Camera&& other) noexcept
        : _FoVx(other._FoVx),
          _FoVy(other._FoVy),
          _uid(other._uid),
          _camera_id(other._camera_id),
          _photograph_uid(other._photograph_uid),
          _capture_seconds(other._capture_seconds),
          _focal_x(other._focal_x),
          _focal_y(other._focal_y),
          _center_x(other._center_x),
          _center_y(other._center_y),
          _R(std::move(other._R)),
          _T(std::move(other._T)),
          _radial_distortion(std::move(other._radial_distortion)),
          _tangential_distortion(std::move(other._tangential_distortion)),
          _camera_model_type(other._camera_model_type),
          _image_path(std::move(other._image_path)),
          _image_name(std::move(other._image_name)),
          _mask_path(std::move(other._mask_path)),
          _extra_mask_paths(std::move(other._extra_mask_paths)),
          _depth_path(std::move(other._depth_path)),
          _normal_path(std::move(other._normal_path)),
          _depth_prior_size(other._depth_prior_size),
          _normal_prior_size(other._normal_prior_size),
          _has_alpha(other._has_alpha),
          _has_image(other._has_image),
          _split(other._split),
          _camera_width(other._camera_width),
          _camera_height(other._camera_height),
          _image_width(other._image_width),
          _image_height(other._image_height),
          _image_size_loaded(other._image_size_loaded),
          _source_image_width(other._source_image_width),
          _source_image_height(other._source_image_height),
          _world_view_transform(std::move(other._world_view_transform)),
          _cam_position(std::move(other._cam_position)),
          _cached_mask(std::move(other._cached_mask)),
          _mask_loaded(other._mask_loaded),
          _cached_mask_resize_factor(other._cached_mask_resize_factor),
          _cached_mask_max_width(other._cached_mask_max_width),
          _cached_mask_invert(other._cached_mask_invert),
          _cached_mask_threshold(other._cached_mask_threshold),
          _cached_mask_binarize(other._cached_mask_binarize),
          _cached_mask_was_undistorted(other._cached_mask_was_undistorted),
          _cached_mask_sampling(other._cached_mask_sampling),
          _in_memory_mask_raw(std::move(other._in_memory_mask_raw)),
          _mask_revision(other._mask_revision),
          _mask_asset_uuid(other._mask_asset_uuid),
          _mask_asset_owner(std::move(other._mask_asset_owner)),
          _source_generation(other._source_generation),
          _depth_cache(std::move(other._depth_cache)),
          _depth_quantization_step(other._depth_quantization_step),
          _normal_cache(std::move(other._normal_cache)),
          _undistort_precomputed(other._undistort_precomputed),
          _undistort_prepared(other._undistort_prepared),
          _undistort_destination(other._undistort_destination),
          _undistort_params(other._undistort_params),
          _calibration_revision(other.calibration_revision()),
          _sfm_observations(std::move(other._sfm_observations)),
          _sfm_observation_source(std::move(other._sfm_observation_source)),
          _sfm_observation_node(other._sfm_observation_node),
          _sfm_observation_count(other._sfm_observation_count) {
        {
            const std::lock_guard lock(other._stream_mutex);
            _stream = other._stream;
            other._stream = nullptr;
        }
        other._mask_loaded = false;
        other._depth_cache.clear();
        other._normal_cache.clear();
        other._undistort_precomputed = false;
        other._undistort_prepared = false;
        other._undistort_destination = UndistortDestination::Calibration;
    }

    Camera& Camera::operator=(Camera&& other) noexcept {
        if (this != &other) {
            cudaStream_t replaced_stream = nullptr;
            {
                const std::scoped_lock lock(_stream_mutex, other._stream_mutex);
                replaced_stream = _stream;
                _stream = other._stream;
                other._stream = nullptr;
            }
            retire_camera_stream(replaced_stream);

            // Move all members
            _FoVx = other._FoVx;
            _FoVy = other._FoVy;
            _uid = other._uid;
            _camera_id = other._camera_id;
            _photograph_uid = other._photograph_uid;
            _capture_seconds = other._capture_seconds;
            _focal_x = other._focal_x;
            _focal_y = other._focal_y;
            _center_x = other._center_x;
            _center_y = other._center_y;
            _R = std::move(other._R);
            _T = std::move(other._T);
            _radial_distortion = std::move(other._radial_distortion);
            _tangential_distortion = std::move(other._tangential_distortion);
            _camera_model_type = other._camera_model_type;
            _image_path = std::move(other._image_path);
            _image_name = std::move(other._image_name);
            _mask_path = std::move(other._mask_path);
            _extra_mask_paths = std::move(other._extra_mask_paths);
            _depth_path = std::move(other._depth_path);
            _normal_path = std::move(other._normal_path);
            _depth_prior_size = other._depth_prior_size;
            _normal_prior_size = other._normal_prior_size;
            _has_alpha = other._has_alpha;
            _has_image = other._has_image;
            _split = other._split;
            _camera_width = other._camera_width;
            _camera_height = other._camera_height;
            _image_width = other._image_width;
            _image_height = other._image_height;
            _image_size_loaded = other._image_size_loaded;
            _source_image_width = other._source_image_width;
            _source_image_height = other._source_image_height;
            _world_view_transform = std::move(other._world_view_transform);
            _cam_position = std::move(other._cam_position);
            _cached_mask = std::move(other._cached_mask);
            _mask_loaded = other._mask_loaded;
            _cached_mask_resize_factor = other._cached_mask_resize_factor;
            _cached_mask_max_width = other._cached_mask_max_width;
            _cached_mask_invert = other._cached_mask_invert;
            _cached_mask_threshold = other._cached_mask_threshold;
            _cached_mask_binarize = other._cached_mask_binarize;
            _cached_mask_was_undistorted = other._cached_mask_was_undistorted;
            _cached_mask_sampling = other._cached_mask_sampling;
            _cached_primary_mask_stamp = other._cached_primary_mask_stamp;
            _cached_extra_mask_stamps = std::move(other._cached_extra_mask_stamps);
            _in_memory_mask_raw = std::move(other._in_memory_mask_raw);
            _mask_revision = other._mask_revision;
            _mask_asset_uuid = other._mask_asset_uuid;
            _mask_asset_owner = std::move(other._mask_asset_owner);
            _source_generation = other._source_generation;
            _depth_cache = std::move(other._depth_cache);
            _depth_quantization_step = other._depth_quantization_step;
            _normal_cache = std::move(other._normal_cache);
            _undistort_precomputed = other._undistort_precomputed;
            _undistort_prepared = other._undistort_prepared;
            _undistort_destination = other._undistort_destination;
            _undistort_params = other._undistort_params;
            ++_calibration_revision;
            _sfm_observations = std::move(other._sfm_observations);
            _sfm_observation_source = std::move(other._sfm_observation_source);
            _sfm_observation_node = other._sfm_observation_node;
            _sfm_observation_count = other._sfm_observation_count;

            other._mask_loaded = false;
            other._depth_cache.clear();
            other._normal_cache.clear();
            other._undistort_precomputed = false;
            other._undistort_prepared = false;
            other._undistort_destination = UndistortDestination::Calibration;
        }
        return *this;
    }

    Camera::Camera(const Camera& other, const Tensor& transform)
        : _uid(other._uid),
          _camera_id(other._camera_id),
          _photograph_uid(other._photograph_uid),
          _capture_seconds(other._capture_seconds),
          _radial_distortion(other._radial_distortion),
          _tangential_distortion(other._tangential_distortion),
          _camera_model_type(other._camera_model_type),
          _image_name(other._image_name),
          _mask_path(other.mask_path()),
          _has_alpha(other._has_alpha),
          _split(other._split),
          _image_width(other._image_width),
          _image_height(other._image_height),
          _image_size_loaded(other._image_size_loaded),
          // Its own position, like the transform the caller hands it: moving one camera never moves the other.
          _cam_position(other._cam_position.is_valid() ? other._cam_position.clone() : Tensor{}),
          _calibration_revision(other.calibration_revision()) {
        _world_view_transform = transform;
        {
            const std::lock_guard lock(other._mask_mutex);
            _extra_mask_paths = other._extra_mask_paths;
            _mask_asset_uuid = other._mask_asset_uuid;
            _mask_asset_owner = other._mask_asset_owner;
        }
        _sfm_observations = other._sfm_observations;
        _sfm_observation_source = other._sfm_observation_source;
        _sfm_observation_node = other._sfm_observation_node;
        _sfm_observation_count = other._sfm_observation_count;
        {
            const std::lock_guard lock(other._prior_mutex);
            _has_image = other._has_image;
            _FoVx = other._FoVx;
            _FoVy = other._FoVy;
            _focal_x = other._focal_x;
            _focal_y = other._focal_y;
            _center_x = other._center_x;
            _center_y = other._center_y;
            _R = other._R;
            _T = other._T;
            _image_path = other._image_path;
            _depth_path = other._depth_path;
            _normal_path = other._normal_path;
            _depth_prior_size = other._depth_prior_size;
            _normal_prior_size = other._normal_prior_size;
            _camera_width = other._camera_width;
            _camera_height = other._camera_height;
            _source_image_width = other._source_image_width;
            _source_image_height = other._source_image_height;
            _undistort_precomputed = other._undistort_precomputed;
            _undistort_prepared = other._undistort_prepared;
            _undistort_destination = other._undistort_destination;
            _undistort_params = other._undistort_params;
        }
        _stream = nullptr;
    }

    void Camera::to_backend(const GpuBackend backend) {
        const auto migrate = [backend](Tensor& tensor) {
            if (tensor.is_valid() && tensor.device() == Device::GPU && gpu_backend_of(tensor) != backend) {
                auto migrated = tensor.to(backend);
                std::swap(tensor, migrated);
            }
        };
        const std::scoped_lock lock(_mask_mutex, _prior_mutex);
        for (auto* tensor : {&_R, &_T, &_radial_distortion, &_tangential_distortion, &_world_view_transform,
                             &_cam_position, &_cached_mask, &_in_memory_mask_raw, &_depth_cache.tensor,
                             &_normal_cache.tensor})
            migrate(*tensor);
    }

    Tensor Camera::K() const {
        // Create [1, 3, 3] zero matrix on same device as world_view_transform
        auto K = Tensor::zeros({1, 3, 3}, _world_view_transform.device());
        auto [fx, fy, cx, cy] = get_intrinsics();

        // Fill in the intrinsic matrix on CPU then move to device
        auto K_cpu = K.cpu();
        auto K_acc = K_cpu.accessor<float, 3>();
        K_acc(0, 0, 0) = fx;
        K_acc(0, 1, 1) = fy;
        K_acc(0, 0, 2) = cx;
        K_acc(0, 1, 2) = cy;
        K_acc(0, 2, 2) = 1.0f;

        return K_cpu.to(_world_view_transform.device()).contiguous();
    }

    std::tuple<float, float, float, float> Camera::get_intrinsics() const {
        const float x_scale = static_cast<float>(_image_width) / static_cast<float>(_camera_width);
        const float y_scale = static_cast<float>(_image_height) / static_cast<float>(_camera_height);
        return {_focal_x * x_scale, _focal_y * y_scale, _center_x * x_scale, _center_y * y_scale};
    }

    Tensor Camera::load_and_get_image(int resize_factor, int max_width, const bool output_uint8,
                                      const bool update_dimensions) {
        return load_and_get_image(resize_factor, max_width, output_uint8, update_dimensions,
                                  load_image_cached);
    }

    Tensor Camera::load_and_get_image(int resize_factor, int max_width, const bool output_uint8,
                                      const bool update_dimensions,
                                      const ImageLoadFunc& image_loader) {
        const auto source = source_state();
        if (!source.has_image) {
            throw std::runtime_error(std::format(
                "Dataset image '{}' is missing: {}",
                _image_name,
                lfs::core::path_to_utf8(source.image_path)));
        }

        const cudaStream_t stream = camera_stream();
        const ImageLoadParams params{
            .path = source.image_path,
            .resize_factor = resize_factor,
            .max_width = max_width,
            .stream = stream,
            .output_uint8 = output_uint8};

        auto image = image_loader(params);
        if (update_dimensions) {
            const auto shape = image.shape();
            _image_width = shape[2];
            _image_height = shape[1];
            _image_size_loaded = true;
        }

        if (image.device() != Device::GPU) {
            image = image.to(Device::GPU, stream);
            finish_upload(stream, "image upload sync");
        }

        return image;
    }

    Camera::SourceState Camera::source_state_locked() const {
        return {
            .generation = _source_generation,
            .has_image = _has_image,
            .image_path = _image_path,
            .depth_path = _depth_path,
            .normal_path = _normal_path,
            .camera_width = _camera_width,
            .camera_height = _camera_height,
            .source_image_width = _source_image_width,
            .source_image_height = _source_image_height,
            .undistort_prepared = _undistort_prepared,
            .undistort_params = _undistort_params,
            .R = _R,
            .T = _T,
        };
    }

    Camera::SourceState Camera::source_state() const {
        const std::lock_guard lock(_prior_mutex);
        return source_state_locked();
    }

    void Camera::load_image_size(const int resize_factor, const int max_width) {
        const auto source = source_state();
        if (source.undistort_prepared) {
            const auto grid = compute_undistort_grid(source.undistort_params, resize_factor, max_width);
            _image_width = grid.width;
            _image_height = grid.height;
            _image_size_loaded = true;
            return;
        }

        int source_width = 0;
        int source_height = 0;
        const auto [target_width, target_height] = compute_resized_source_dimensions(
            source, resize_factor, max_width, &source_width, &source_height);
        {
            const std::lock_guard lock(_prior_mutex);
            if (_source_generation == source.generation) {
                _source_image_width = source_width;
                _source_image_height = source_height;
            }
        }

        LOG_DEBUG("load_image_size(): Base dimensions: {}x{}, resize_factor={}, max_width={}",
                  source_width, source_height, resize_factor, max_width);

        if (resize_factor > 0) {
            if (source_width % resize_factor || source_height % resize_factor) {
                LOG_WARN("width or height are not divisible by resize_factor w {} h {} resize_factor {}",
                         source_width, source_height, resize_factor);
            }
        }
        _image_width = target_width;
        _image_height = target_height;
        LOG_DEBUG("load_image_size(): Final dimensions: {}x{}", _image_width, _image_height);
        _image_size_loaded = true;
    }

    size_t Camera::get_num_bytes_from_file(int resize_factor, int max_width) const {
        const auto source = source_state();
        if (!source.has_image) {
            return 0;
        }
        const auto [w, h, c] = get_image_info(source.image_path);
        if (source.undistort_prepared) {
            const auto grid = compute_undistort_grid(source.undistort_params, resize_factor, max_width);
            return static_cast<size_t>(grid.width) * grid.height * c * sizeof(uint8_t);
        }
        const auto [target_width, target_height] = resized_image_dimensions(w, h, resize_factor, max_width);
        return static_cast<size_t>(target_width) * target_height * c * sizeof(uint8_t);
    }

    size_t Camera::get_num_bytes_from_file() const {
        const auto source = source_state();
        if (!source.has_image) {
            return 0;
        }
        auto [w, h, c] = get_image_info(source.image_path);
        size_t num_bytes = static_cast<size_t>(w) * h * c * sizeof(uint8_t);
        return num_bytes;
    }

    static bool path_is_under_root(const std::filesystem::path& stored,
                                   const std::filesystem::path& old_root,
                                   std::filesystem::path& relative_out) {
        // A saved UNC root must not capture a native POSIX path that happens
        // to spell /server/share after separator normalization.
        if (path_to_utf8(old_root).starts_with("\\\\")) {
            const auto text = path_to_utf8(stored);
            if (!text.starts_with("\\\\") && !text.starts_with("//"))
                return false;
        }
        const auto relative =
            path_from_source_format(stored, old_root).lexically_normal().lexically_relative(path_from_source_format(old_root, old_root).lexically_normal());
        if (relative.empty()) {
            return false;
        }
        const auto first = relative.begin();
        if (first != relative.end() && *first == "..") {
            return false;
        }
        relative_out = relative;
        return true;
    }

    static void rebase_path_if_under(std::filesystem::path& stored,
                                     const std::filesystem::path& old_root,
                                     const std::filesystem::path& new_root) {
        if (stored.empty()) {
            return;
        }
        std::filesystem::path relative;
        if (!path_is_under_root(stored, old_root, relative)) {
            return;
        }
        stored = new_root / relative;
    }

    void Camera::rebase_asset_paths(const std::filesystem::path& old_root,
                                    const std::filesystem::path& new_root) {
        {
            const std::lock_guard lock(_mask_mutex);
            bool mask_changed = false;
            if (!_mask_asset_uuid) {
                const auto previous_mask_path = _mask_path;
                rebase_path_if_under(_mask_path, old_root, new_root);
                mask_changed = (_mask_path != previous_mask_path);
            }
            for (auto& extra : _extra_mask_paths) {
                const auto previous_extra = extra;
                rebase_path_if_under(extra, old_root, new_root);
                mask_changed = mask_changed || (extra != previous_extra);
            }
            if (mask_changed) {
                ++_mask_revision;
                _global_mask_revision.fetch_add(1, std::memory_order_release);
                _cached_mask = Tensor();
                _mask_loaded = false;
                _cached_primary_mask_stamp.reset();
                _cached_extra_mask_stamps.clear();
            }
        }
        {
            const std::lock_guard lock(_prior_mutex);
            const auto previous_image_path = _image_path;
            const auto previous_depth_path = _depth_path;
            const auto previous_normal_path = _normal_path;
            rebase_path_if_under(_image_path, old_root, new_root);
            rebase_path_if_under(_depth_path, old_root, new_root);
            rebase_path_if_under(_normal_path, old_root, new_root);
            const bool image_changed = _image_path != previous_image_path;
            const bool depth_changed = _depth_path != previous_depth_path;
            const bool normal_changed = _normal_path != previous_normal_path;
            if (depth_changed) {
                _depth_prior_size = {};
                _depth_quantization_step = -1.0f;
            }
            if (normal_changed)
                _normal_prior_size = {};
            if (image_changed)
                ++_source_generation;
            if (image_changed || depth_changed)
                _depth_cache.invalidate();
            if (image_changed || normal_changed)
                _normal_cache.invalidate();
        }
    }

    void Camera::set_image_source(std::filesystem::path path, const bool has_image) {
        const std::lock_guard lock(_prior_mutex);
        if (_image_path == path && _has_image == has_image)
            return;
        _image_path = std::move(path);
        _has_image = has_image;
        ++_source_generation;
        _depth_cache.invalidate();
        _normal_cache.invalidate();
    }

    bool Camera::has_image() const {
        const std::lock_guard lock(_prior_mutex);
        return _has_image;
    }

    void Camera::set_has_image(const bool has_image) {
        const std::lock_guard lock(_prior_mutex);
        if (_has_image == has_image)
            return;
        _has_image = has_image;
        ++_source_generation;
        _depth_cache.invalidate();
        _normal_cache.invalidate();
    }

    std::filesystem::path Camera::depth_path() const {
        const std::lock_guard lock(_prior_mutex);
        return _depth_path;
    }

    std::filesystem::path Camera::normal_path() const {
        const std::lock_guard lock(_prior_mutex);
        return _normal_path;
    }

    bool Camera::has_depth() const {
        const auto path = depth_path();
        return !path.empty() && lfs::core::native_fs::exists(path);
    }

    bool Camera::has_normal() const {
        const auto path = normal_path();
        return !path.empty() && lfs::core::native_fs::exists(path);
    }

    Camera::PriorSize Camera::depth_prior_size() const {
        const std::lock_guard lock(_prior_mutex);
        return _depth_prior_size;
    }

    Camera::PriorSize Camera::normal_prior_size() const {
        const std::lock_guard lock(_prior_mutex);
        return _normal_prior_size;
    }

    void Camera::set_prior_sizes(const PriorSize depth, const PriorSize normal) {
        const std::lock_guard lock(_prior_mutex);
        _depth_prior_size = depth;
        _normal_prior_size = normal;
    }

    void Camera::set_depth_path(std::filesystem::path path) {
        const std::lock_guard lock(_prior_mutex);
        _depth_path = std::move(path);
        _depth_prior_size = {};
        _depth_quantization_step = -1.0f;
        _depth_cache.invalidate();
    }

    void Camera::set_normal_path(std::filesystem::path path) {
        const std::lock_guard lock(_prior_mutex);
        _normal_path = std::move(path);
        _normal_prior_size = {};
        _normal_cache.invalidate();
    }

    void Camera::release_depth_cache() {
        const std::lock_guard lock(_prior_mutex);
        _depth_cache.invalidate();
    }

    void Camera::release_normal_cache() {
        const std::lock_guard lock(_prior_mutex);
        _normal_cache.invalidate();
    }

    void Camera::set_mask_path(std::filesystem::path path, std::optional<Uuid> asset_uuid,
                               std::shared_ptr<const void> asset_owner) {
        const std::lock_guard lock(_mask_mutex);
        _mask_path = std::move(path);
        _mask_asset_uuid = asset_uuid;
        _mask_asset_owner = std::move(asset_owner);
        if (asset_uuid)
            _in_memory_mask_raw = Tensor();
        ++_mask_revision;
        _global_mask_revision.fetch_add(1, std::memory_order_release);
        _cached_mask = Tensor();
        _mask_loaded = false;
        _cached_primary_mask_stamp.reset();
        _cached_extra_mask_stamps.clear();
    }

    void Camera::set_extra_mask_paths(std::vector<std::filesystem::path> paths) {
        const std::lock_guard lock(_mask_mutex);
        _extra_mask_paths = std::move(paths);
        ++_mask_revision;
        _global_mask_revision.fetch_add(1, std::memory_order_release);
        _cached_mask = Tensor();
        _mask_loaded = false;
        _cached_primary_mask_stamp.reset();
        _cached_extra_mask_stamps.clear();
    }

    std::vector<std::filesystem::path> Camera::extra_mask_paths() const {
        const std::lock_guard lock(_mask_mutex);
        return _extra_mask_paths;
    }

    std::vector<std::filesystem::path> Camera::all_mask_paths() const {
        const std::lock_guard lock(_mask_mutex);
        std::vector<std::filesystem::path> paths;
        paths.reserve((_mask_path.empty() ? 0u : 1u) + _extra_mask_paths.size());
        const auto append_unique = [&](const std::filesystem::path& candidate) {
            if (candidate.empty())
                return;
            const auto norm = candidate.lexically_normal();
            for (const auto& existing : paths) {
                std::error_code ec;
                if (lfs::core::native_fs::equivalent(existing, candidate, ec) ||
                    (ec && existing.lexically_normal() == norm)) {
                    return;
                }
            }
            paths.push_back(candidate);
        };
        append_unique(_mask_path);
        for (const auto& extra : _extra_mask_paths)
            append_unique(extra);
        return paths;
    }

    void Camera::release_cached_mask() {
        const std::lock_guard lock(_mask_mutex);
        _cached_mask = Tensor();
        _mask_loaded = false;
        _cached_primary_mask_stamp.reset();
        _cached_extra_mask_stamps.clear();
    }

    bool Camera::has_cached_mask() const {
        const std::lock_guard lock(_mask_mutex);
        return _cached_mask.is_valid();
    }

    std::filesystem::path Camera::mask_path() const {
        const std::lock_guard lock(_mask_mutex);
        return _mask_path;
    }

    std::optional<Uuid> Camera::mask_asset_uuid() const {
        const std::lock_guard lock(_mask_mutex);
        return _mask_asset_uuid;
    }

    std::shared_ptr<const void> Camera::mask_asset_owner() const {
        const std::lock_guard lock(_mask_mutex);
        return _mask_asset_owner;
    }

    bool Camera::has_in_memory_mask() const {
        const std::lock_guard lock(_mask_mutex);
        return _in_memory_mask_raw.is_valid();
    }

    Tensor Camera::raw_mask_tensor() const {
        const std::lock_guard lock(_mask_mutex);
        return _in_memory_mask_raw;
    }

    std::uint64_t Camera::mask_revision() const {
        const std::lock_guard lock(_mask_mutex);
        return _mask_revision;
    }

    bool Camera::has_mask() const {
        std::filesystem::path path;
        std::vector<std::filesystem::path> extras;
        {
            const std::lock_guard lock(_mask_mutex);
            if (_in_memory_mask_raw.is_valid())
                return true;
            path = _mask_path;
            extras = _extra_mask_paths;
        }
        if (!path.empty() && lfs::core::native_fs::exists(path))
            return true;
        for (const auto& extra : extras) {
            if (!extra.empty())
                return true;
        }
        return false;
    }

    void Camera::set_mask_tensor(Tensor mask) {
        const std::lock_guard lock(_mask_mutex);
        _in_memory_mask_raw = std::move(mask);
        ++_mask_revision;
        _global_mask_revision.fetch_add(1, std::memory_order_release);
        // Force reprocessing on the next load_and_get_mask call.
        _cached_mask = Tensor();
        _mask_loaded = false;
        _cached_primary_mask_stamp.reset();
        _cached_extra_mask_stamps.clear();
    }

    Tensor Camera::read_mask_image(
        const std::filesystem::path& path, const int resize_factor, const int max_width,
        const bool invert_mask, const bool apply_undistortion, const MaskSampling sampling,
        const SourceState& source, const cudaStream_t stream) const {
        Tensor mask;
        const bool warp_full_resolution = source.undistort_prepared && apply_undistortion;
        const bool semantic_prewarp = sampling == MaskSampling::ThreeClass && !warp_full_resolution;
        const ImageLoadParams params{
            .path = path,
            .resize_factor = warp_full_resolution || semantic_prewarp ? 1 : resize_factor,
            .max_width = warp_full_resolution || semantic_prewarp ? 0 : max_width,
            .stream = stream,
            .mask_grayscale = true};

        mask = load_image_cached(params);

        if (mask.device() != Device::GPU) {
            mask = mask.to(Device::GPU, stream);
            finish_upload(stream, "mask upload sync");
        }

        // Convert RGB [C,H,W] to grayscale [H,W]
        if (mask.ndim() == 3 && mask.shape()[0] >= 3) {
            const auto r = mask.slice(0, 0, 1).squeeze(0);
            const auto g = mask.slice(0, 1, 2).squeeze(0);
            const auto b = mask.slice(0, 2, 3).squeeze(0);
            mask = (r + g + b) / 3.0f;
        } else if (mask.ndim() == 3 && mask.shape()[0] == 1) {
            mask = mask.squeeze(0);
        }
        if (sampling == MaskSampling::ThreeClass && invert_mask)
            mask = Tensor::full(mask.shape(), 1.0f, mask.device()) - mask;
        if (warp_full_resolution) {
            const auto scaled = prepare_undistort_params(
                source.undistort_params, static_cast<int>(mask.shape()[1]), static_cast<int>(mask.shape()[0]),
                resize_factor, max_width);
            mask = undistort_mask_area(mask, scaled, stream, sampling);
        } else if (semantic_prewarp) {
            const int source_height = static_cast<int>(mask.shape()[0]);
            const int source_width = static_cast<int>(mask.shape()[1]);
            const auto [target_width, target_height] = resized_image_dimensions(
                source_width, source_height, resize_factor, max_width);
            mask = resize_mask(mask, target_height, target_width, sampling, stream);
        }
        // Match the sidecar training cache before continuous inversion.
        quantize_mask_to_grid_for_backend(mask);
        return mask;
    }

    Tensor Camera::finish_mask(
        Tensor mask, const int resize_factor, const int max_width, const bool invert_mask,
        const float mask_threshold, const bool binarize, const bool apply_undistortion,
        const MaskSampling sampling, const SourceState& source, const cudaStream_t stream) const {
        if (invert_mask && sampling == MaskSampling::Continuous) {
            mask = Tensor::full(mask.shape(), 1.0f, mask.device()) - mask;
        }

        if (source.undistort_prepared && apply_undistortion) {
            const auto scaled = prepare_undistort_params(
                source.undistort_params,
                static_cast<int>(mask.shape()[1]),
                static_cast<int>(mask.shape()[0]),
                resize_factor,
                max_width);
            mask = undistort_mask_area(mask, scaled, stream, sampling);
        }

        if (binarize) {
            const float final_threshold = mask_threshold > 0.0f && mask_threshold <= 1.0f
                                              ? mask_threshold
                                              : 0.5f;
            mask = threshold_mask_for_backend(mask, final_threshold);
        } else {
            // Keep Float32 [0,1] so undistorted samples match the pipelined
            // loader / fused-kernel domain (kMaskKeepMin). Rounding through
            // UInt8 truncates interpolated values such as 250.6 → 250.
            mask = mask.contiguous();
        }
        finish_upload(stream, "mask load sync");
        return mask;
    }

    Tensor Camera::load_mask_file(const std::filesystem::path& path, const int resize_factor, const int max_width,
                                  const bool invert_mask, const float mask_threshold, const bool binarize,
                                  const bool apply_undistortion, const MaskSampling sampling) const {
        const auto source = source_state();
        const cudaStream_t stream = camera_stream();
        [[maybe_unused]] const auto stream_scope = enter_camera_stream(stream);
        return finish_mask(
            read_mask_image(path, resize_factor, max_width, invert_mask, apply_undistortion, sampling, source, stream),
            resize_factor, max_width, invert_mask, mask_threshold, binarize, false, sampling, source, stream);
    }

    Tensor Camera::load_and_get_mask(const int resize_factor, const int max_width,
                                     const bool invert_mask, const float mask_threshold,
                                     const bool binarize, const bool apply_undistortion,
                                     const MaskSampling sampling) {
        return mask_prior(resize_factor, max_width, invert_mask, mask_threshold, binarize, apply_undistortion, sampling, true);
    }

    Tensor Camera::read_mask_prior(int resize_factor, int max_width, bool invert_mask, float mask_threshold,
                                   bool binarize, bool apply_undistortion, MaskSampling sampling) {
        return mask_prior(resize_factor, max_width, invert_mask, mask_threshold, binarize, apply_undistortion, sampling, false);
    }

    Tensor Camera::mask_prior(int resize_factor, int max_width, bool invert_mask, float mask_threshold,
                              bool binarize, bool apply_undistortion, MaskSampling sampling, bool publish) {
        Tensor raw;
        std::filesystem::path path;
        std::vector<std::filesystem::path> extra_paths;
        std::optional<MaskFileStamp> cached_primary_stamp;
        std::vector<MaskFileStamp> cached_extra_stamps;
        Tensor cached_candidate;
        bool cache_params_match = false;
        std::uint64_t revision = 0;
        const auto source = source_state();
        const bool undistort = source.undistort_prepared && apply_undistortion;
        {
            const std::lock_guard lock(_mask_mutex);
            raw = _in_memory_mask_raw;
            path = _mask_path;
            extra_paths = _extra_mask_paths;
            revision = _mask_revision;
            if (_mask_loaded && _cached_mask.is_valid() &&
                _cached_mask_resize_factor == resize_factor &&
                _cached_mask_max_width == max_width &&
                _cached_mask_invert == invert_mask &&
                _cached_mask_threshold == mask_threshold &&
                _cached_mask_binarize == binarize &&
                _cached_mask_was_undistorted == undistort &&
                _cached_mask_sampling == sampling) {
                if (raw.is_valid() && extra_paths.empty())
                    return _cached_mask;
                cache_params_match = true;
                cached_candidate = _cached_mask;
                cached_primary_stamp = _cached_primary_mask_stamp;
                cached_extra_stamps = _cached_extra_mask_stamps;
            }
        }

        const auto probe_stamp = [](const std::filesystem::path& file) -> std::optional<MaskFileStamp> {
            std::error_code ec;
            if (file.empty() || !lfs::core::native_fs::is_regular_file(file, ec) || ec)
                return std::nullopt;
            MaskFileStamp stamp{};
            ec.clear();
            const auto sz = lfs::core::native_fs::file_size(file, ec);
            if (!ec)
                stamp.size = sz;
            ec.clear();
            const auto mtime = lfs::core::native_fs::last_write_time(file, ec);
            if (!ec)
                stamp.mtime_ticks = static_cast<std::int64_t>(mtime.time_since_epoch().count());
            return stamp;
        };

        const std::optional<MaskFileStamp> current_primary_stamp =
            (!raw.is_valid() && !path.empty()) ? probe_stamp(path) : std::nullopt;
        std::vector<std::filesystem::path> existing_extras;
        std::vector<MaskFileStamp> current_extra_stamps;
        existing_extras.reserve(extra_paths.size());
        current_extra_stamps.reserve(extra_paths.size());
        for (const auto& extra : extra_paths) {
            if (extra.empty())
                continue;
            const auto stamp = probe_stamp(extra);
            if (!stamp) {
                throw std::runtime_error(std::format(
                    "Camera mask file does not exist or is not a regular file: '{}'",
                    path_to_utf8(extra)));
            }
            existing_extras.push_back(extra);
            current_extra_stamps.push_back(*stamp);
        }
        if (cache_params_match &&
            current_primary_stamp == cached_primary_stamp &&
            current_extra_stamps == cached_extra_stamps) {
            return cached_candidate;
        }
        // The decode runs without the lock: it calls the installed image loader and, short of memory, the
        // pressure clients. A mask set meanwhile changes the revision, and this load then caches nothing.
        const cudaStream_t stream = camera_stream();
        [[maybe_unused]] const auto stream_scope = enter_camera_stream(stream);

        const auto load_source_mask_gpu = [&](const std::filesystem::path& file) -> Tensor {
            const ImageLoadParams load_params{
                .path = file,
                .resize_factor = 1,
                .max_width = 0,
                .stream = stream,
                .mask_grayscale = true};
            Tensor m = load_image_cached(load_params);
            if (m.device() != Device::GPU) {
                m = m.to(Device::GPU, stream);
                finish_upload(stream, "mask upload sync");
            }
            if (m.ndim() == 3 && m.shape()[0] >= 3) {
                const auto r = m.slice(0, 0, 1).squeeze(0);
                const auto g = m.slice(0, 1, 2).squeeze(0);
                const auto b = m.slice(0, 2, 3).squeeze(0);
                m = (r + g + b) / 3.0f;
            } else if (m.ndim() == 3 && m.shape()[0] == 1) {
                m = m.squeeze(0);
            }
            if (m.dtype() == DataType::UInt8) {
                m = normalize_mask_bytes_for_backend(m);
            } else if (m.dtype() != DataType::Float32) {
                m = m.to(DataType::Float32);
            }
            return m.contiguous();
        };

        const auto combine_source_mask = [&](Tensor base, const Tensor& extra) -> Tensor {
            Tensor rhs = extra;
            if (rhs.ndim() == 2 && base.ndim() == 2 &&
                (rhs.shape()[0] != base.shape()[0] || rhs.shape()[1] != base.shape()[1])) {
                rhs = resize_mask(rhs, static_cast<int>(base.shape()[0]), static_cast<int>(base.shape()[1]), sampling, stream);
            }
            return invert_mask ? base.maximum(rhs) : base.minimum(rhs);
        };

        Tensor mask;
        if (raw.is_valid()) {
            bool semantic_resampled = false;
            // A source-grid mask follows the selected image file's resize.
            // Already-resized and unknown-grid masks keep their accepted shape.
            mask = raw;
            if (mask.device() != Device::GPU) {
                mask = mask.to(Device::GPU, stream);
                finish_upload(stream, "mask upload sync");
            }
            if (mask.dtype() == DataType::UInt8) {
                mask = normalize_mask_bytes_for_backend(mask);
            } else if (mask.dtype() != DataType::Float32) {
                mask = mask.to(DataType::Float32);
            }
            // Allow (1, H, W) or (H, W, 1) shapes by squeezing the singleton.
            if (mask.ndim() == 3 && mask.shape()[0] == 1) {
                mask = mask.squeeze(0);
            } else if (mask.ndim() == 3 && mask.shape()[2] == 1) {
                mask = mask.squeeze(2);
            }
            if (mask.ndim() == 2)
                mask = mask.contiguous();
            for (const auto& extra : existing_extras) {
                mask = combine_source_mask(std::move(mask), load_source_mask_gpu(extra));
            }
            if (sampling == MaskSampling::ThreeClass && invert_mask)
                mask = Tensor::full(mask.shape(), 1.0f, mask.device()) - mask;
            if (mask.ndim() == 2 && !undistort && (resize_factor > 1 || max_width > 0)) {
                int source_width = source.source_image_width;
                int source_height = source.source_image_height;
                if (source_width <= 0 || source_height <= 0) {
                    source_width = source.camera_width;
                    source_height = source.camera_height;
                    if (source.has_image && !source.image_path.empty()) {
                        std::error_code error;
                        if (lfs::core::native_fs::exists(source.image_path, error) && !error) {
                            try {
                                const auto [width, height, channels] = get_image_info(source.image_path);
                                if (width > 0 && height > 0) {
                                    source_width = width;
                                    source_height = height;
                                }
                            } catch (const std::exception& error) {
                                LOG_DEBUG("Keeping injected mask after image size probe failed: {}", error.what());
                            }
                        }
                    }
                }
                if (source_width > 0 && source_height > 0 &&
                    mask.shape()[0] == static_cast<size_t>(source_height) &&
                    mask.shape()[1] == static_cast<size_t>(source_width)) {
                    const auto [target_width, target_height] = resized_image_dimensions(
                        source_width, source_height, resize_factor, max_width);
                    if (target_width != source_width || target_height != source_height) {
                        mask = resize_mask(mask, target_height, target_width, sampling, stream);
                        semantic_resampled = sampling == MaskSampling::ThreeClass;
                    }
                }
            }
            if (mask.ndim() == 2 && !undistort && sampling == MaskSampling::ThreeClass && !semantic_resampled) {
                mask = resize_mask(mask, static_cast<int>(mask.shape()[0]), static_cast<int>(mask.shape()[1]), sampling, stream);
            }
        } else {
            const bool primary_exists = !path.empty() && lfs::core::native_fs::exists(path);
            if (!primary_exists && existing_extras.empty()) {
                return Tensor();
            }
            if (primary_exists && existing_extras.empty()) {
                mask = read_mask_image(path, resize_factor, max_width, invert_mask, apply_undistortion, sampling,
                                       source, stream);
            } else if (!primary_exists && existing_extras.size() == 1) {
                mask = read_mask_image(existing_extras.front(), resize_factor, max_width, invert_mask,
                                       apply_undistortion, sampling, source, stream);
            } else {
                size_t start_idx = 0;
                if (primary_exists) {
                    mask = load_source_mask_gpu(path);
                } else {
                    mask = load_source_mask_gpu(existing_extras.front());
                    start_idx = 1;
                }
                for (size_t i = start_idx; i < existing_extras.size(); ++i) {
                    mask = combine_source_mask(std::move(mask), load_source_mask_gpu(existing_extras[i]));
                }
                if (sampling == MaskSampling::ThreeClass && invert_mask)
                    mask = Tensor::full(mask.shape(), 1.0f, mask.device()) - mask;
                if (undistort) {
                    const auto scaled = prepare_undistort_params(
                        source.undistort_params, static_cast<int>(mask.shape()[1]), static_cast<int>(mask.shape()[0]),
                        resize_factor, max_width);
                    mask = undistort_mask_area(mask, scaled, stream, sampling);
                } else {
                    const int src_h = static_cast<int>(mask.shape()[0]);
                    const int src_w = static_cast<int>(mask.shape()[1]);
                    const auto [target_w, target_h] = resized_image_dimensions(src_w, src_h, resize_factor, max_width);
                    if (target_w != src_w || target_h != src_h || sampling == MaskSampling::ThreeClass) {
                        mask = resize_mask(mask, target_h, target_w, sampling, stream);
                    }
                }
                quantize_mask_to_grid_for_backend(mask);
            }
        }

        mask = finish_mask(std::move(mask), resize_factor, max_width, invert_mask, mask_threshold, binarize,
                           apply_undistortion && raw.is_valid(), sampling, source, stream);
        LOG_DEBUG("Loaded mask for {}: [{},{}]", _image_name, mask.shape()[0], mask.shape()[1]);

        if (!publish)
            return mask;
        const std::lock_guard lock(_mask_mutex);
        if (_mask_revision == revision) {
            _cached_mask = mask;
            _mask_loaded = true;
            _cached_mask_resize_factor = resize_factor;
            _cached_mask_max_width = max_width;
            _cached_mask_invert = invert_mask;
            _cached_mask_threshold = mask_threshold;
            _cached_mask_binarize = binarize;
            _cached_mask_was_undistorted = undistort;
            _cached_mask_sampling = sampling;
            _cached_primary_mask_stamp = current_primary_stamp;
            _cached_extra_mask_stamps = std::move(current_extra_stamps);
        }
        return mask;
    }

    namespace {
        [[nodiscard]] Tensor load_depth_prior_file(
            const Camera::SourceState& source, const int resize_factor, const int max_width,
            const cudaStream_t stream) {
            const auto& path = source.depth_path;
            [[maybe_unused]] const auto stream_scope = enter_camera_stream(stream);
            if (path.empty() || !lfs::core::native_fs::exists(path))
                return {};

            Tensor depth;
            if (auto [gray, native_width, native_height] = load_image_gray_high_bitdepth(path); gray) {
                const auto cpu_depth = Tensor::from_blob(
                    gray,
                    TensorShape({static_cast<size_t>(native_height), static_cast<size_t>(native_width)}),
                    Device::CPU, DataType::Float32);
                depth = cpu_depth.to(Device::GPU, stream);
                finish_upload(stream, "depth upload sync");
                free_image_float(gray);
            } else {
                const ImageLoadParams params{
                    .path = path,
                    .stream = stream,
                };
                try {
                    depth = load_image_cached(params);
                } catch (const std::exception& e) {
                    LOG_WARN("Depth map {} could not be loaded: {}",
                             lfs::core::path_to_utf8(path), e.what());
                    return {};
                }
                if (!depth.is_valid())
                    return {};
                if (depth.device() != Device::GPU) {
                    depth = depth.to(Device::GPU, stream);
                    finish_upload(stream, "depth upload sync");
                }
                if (depth.dtype() == DataType::UInt8)
                    depth = depth.to(DataType::Float32).div(255.0f);
                else if (depth.dtype() != DataType::Float32)
                    depth = depth.to(DataType::Float32);
            }

            if (!depth.is_valid())
                return {};
            if (depth.ndim() == 3 && depth.shape()[0] >= 3) {
                const auto red = depth.slice(0, 0, 1).squeeze(0);
                const auto green = depth.slice(0, 1, 2).squeeze(0);
                const auto blue = depth.slice(0, 2, 3).squeeze(0);
                depth = (red + green + blue) / 3.0f;
            } else if (depth.ndim() == 3 && depth.shape()[0] == 1) {
                depth = depth.squeeze(0);
            } else if (depth.ndim() == 3 && depth.shape()[2] == 1) {
                depth = depth.squeeze(2);
            }

            if (source.undistort_prepared) {
                const auto scaled = prepare_undistort_params(
                    source.undistort_params,
                    static_cast<int>(depth.shape()[1]),
                    static_cast<int>(depth.shape()[0]),
                    resize_factor,
                    max_width);
                depth = undistort_depth_area(depth.contiguous(), scaled, stream);
            } else {
                const auto [target_width, target_height] = compute_resized_source_dimensions(
                    source, resize_factor, max_width, nullptr, nullptr);
                depth = resize_prior(depth.contiguous(), target_height, target_width, gpu_ops::Resample::DepthPrior, stream);
            }

            depth = depth.contiguous();
            finish_upload(stream, "depth load sync");
            return depth;
        }

        [[nodiscard]] Tensor load_normal_prior_file(
            const Camera::SourceState& source, const int resize_factor, const int max_width,
            const Camera::NormalPriorDecode& decode, const bool apply_undistortion,
            const std::string& image_name, const cudaStream_t stream) {
            const auto& path = source.normal_path;
            [[maybe_unused]] const auto stream_scope = enter_camera_stream(stream);
            if (path.empty() || !lfs::core::native_fs::exists(path))
                return {};

            Tensor normal;
            if (auto [rgb, native_width, native_height] = load_image_rgb_high_bitdepth(path); rgb) {
                const auto cpu_normal = Tensor::from_blob(
                    rgb,
                    TensorShape({static_cast<size_t>(native_height), static_cast<size_t>(native_width), 3}),
                    Device::CPU, DataType::Float32);
                normal = cpu_normal.to(Device::GPU, stream);
                finish_upload(stream, "normal upload sync");
                free_image_float(rgb);
                normal = normal.permute({2, 0, 1}).contiguous();
            } else {
                const ImageLoadParams params{
                    .path = path,
                    .stream = stream,
                };
                try {
                    normal = load_image_cached(params);
                } catch (const std::exception& e) {
                    LOG_WARN("Normal map for {} could not be loaded from {}: {}", image_name,
                             lfs::core::path_to_utf8(path), e.what());
                    return {};
                }
                if (normal.is_valid() && normal.device() != Device::GPU) {
                    normal = normal.to(Device::GPU, stream);
                    finish_upload(stream, "normal upload sync");
                }
                if (normal.is_valid()) {
                    if (normal.dtype() == DataType::UInt8)
                        normal = normal.to(DataType::Float32).div(255.0f);
                    else if (normal.dtype() != DataType::Float32)
                        normal = normal.to(DataType::Float32);
                }
            }

            if (!normal.is_valid() || normal.ndim() != 3) {
                LOG_WARN("Normal map for {} could not be loaded from {}", image_name,
                         lfs::core::path_to_utf8(path));
                return {};
            }
            if (normal.shape()[0] != 3) {
                if (normal.shape()[0] > 3) {
                    normal = normal.slice(0, 0, 3).contiguous();
                } else if (normal.shape()[2] == 3) {
                    normal = normal.permute({2, 0, 1}).contiguous();
                } else {
                    LOG_WARN("Normal map for {} has {} channels, expected 3", image_name,
                             normal.shape()[0]);
                    return {};
                }
            }

            normal = normal.mul(2.0f).sub(1.0f);
            const auto rotation = normal_prior_rotation(source, decode.world_space, decode.world_rotation);
            if (decode.srgb || decode.flip_yz || rotation) {
                auto normal_cpu = normal.cpu().contiguous();
                const size_t pixel_count = normal_cpu.shape()[1] * normal_cpu.shape()[2];
                if (decode.srgb)
                    srgb_normal_prior_to_linear_chw(normal_cpu.ptr<float>(), pixel_count * 3);
                if (decode.flip_yz)
                    flip_normal_prior_yz_chw(normal_cpu.ptr<float>(), pixel_count);
                if (rotation)
                    transform_normal_prior_world_to_camera_chw(normal_cpu.ptr<float>(), pixel_count, *rotation);
                normal = normal_cpu.to(Device::GPU, stream);
                finish_upload(stream, "normal upload sync");
            }

            if (source.undistort_prepared && apply_undistortion) {
                const auto scaled = prepare_undistort_params(
                    source.undistort_params,
                    static_cast<int>(normal.shape()[2]),
                    static_cast<int>(normal.shape()[1]),
                    resize_factor,
                    max_width);
                normal = undistort_normal_area(normal.contiguous(), scaled, stream);
            } else {
                const auto [target_width, target_height] = compute_resized_source_dimensions(
                    source, resize_factor, max_width, nullptr, nullptr);
                normal = resize_prior(normal.contiguous(), target_height, target_width, gpu_ops::Resample::NormalPrior, stream);
            }

            normal = normal.contiguous();
            finish_upload(stream, "normal load sync");
            return normal;
        }
    } // namespace

    Tensor Camera::depth_prior(const int resize_factor, const int max_width, const bool publish) const {
        PriorCacheKey key{};
        SourceState source;
        std::uint64_t generation = 0;
        {
            const std::lock_guard lock(_prior_mutex);
            key = {.resize_factor = resize_factor, .max_width = max_width, .undistorted = _undistort_prepared};
            if (_depth_cache.key == key)
                return _depth_cache.tensor;
            if (publish)
                _depth_cache.clear();
            generation = _depth_cache.generation;
            source = source_state_locked();
        }

        auto depth = load_depth_prior_file(source, resize_factor, max_width, camera_stream());
        if (publish && depth.is_valid()) {
            const std::lock_guard lock(_prior_mutex);
            if (_depth_cache.generation == generation) {
                _depth_cache.tensor = depth;
                _depth_cache.key = key;
            }
            LOG_DEBUG("Loaded depth for {}: [{},{}]", _image_name, depth.shape()[0], depth.shape()[1]);
        }
        return depth;
    }

    Tensor Camera::normal_prior(const int resize_factor, const int max_width, const NormalPriorDecode& decode,
                                const bool apply_undistortion, const bool publish) const {
        NormalPriorCacheKey key{};
        SourceState source;
        std::uint64_t generation = 0;
        {
            const std::lock_guard lock(_prior_mutex);
            key = {
                .prior = {.resize_factor = resize_factor,
                          .max_width = max_width,
                          .undistorted = _undistort_prepared && apply_undistortion},
                .apply_undistortion = apply_undistortion,
                .decode = decode,
            };
            if (_normal_cache.key == key)
                return _normal_cache.tensor;
            if (publish)
                _normal_cache.clear();
            generation = _normal_cache.generation;
            source = source_state_locked();
        }

        auto normal = load_normal_prior_file(source, resize_factor, max_width, decode, apply_undistortion,
                                             _image_name, camera_stream());
        if (publish && normal.is_valid()) {
            const std::lock_guard lock(_prior_mutex);
            if (_normal_cache.generation == generation) {
                _normal_cache.tensor = normal;
                _normal_cache.key = key;
            }
            LOG_DEBUG("Loaded normal map for {}: [{},{}]", _image_name, normal.shape()[1], normal.shape()[2]);
        }
        return normal;
    }

    Tensor Camera::load_and_get_depth(const int resize_factor, const int max_width) {
        return depth_prior(resize_factor, max_width, true);
    }

    Tensor Camera::read_depth_prior(const int resize_factor, const int max_width) const {
        return depth_prior(resize_factor, max_width, false);
    }

    Tensor Camera::load_and_get_normal(const int resize_factor, const int max_width,
                                       const NormalPriorDecode& decode, const bool apply_undistortion) {
        return normal_prior(resize_factor, max_width, decode, apply_undistortion, true);
    }

    Tensor Camera::read_normal_prior(const int resize_factor, const int max_width,
                                     const NormalPriorDecode& decode, const bool apply_undistortion) const {
        return normal_prior(resize_factor, max_width, decode, apply_undistortion, false);
    }

    float Camera::depth_prior_quantization_step() {
        std::filesystem::path path;
        std::uint64_t generation = 0;
        {
            const std::lock_guard lock(_prior_mutex);
            if (_depth_quantization_step >= 0.0f)
                return _depth_quantization_step;
            path = _depth_path;
            generation = _depth_cache.generation;
        }

        const float quantization_step =
            !path.empty() && lfs::core::native_fs::exists(path)
                ? image_quantization_step(path)
                : 0.0f;
        {
            const std::lock_guard lock(_prior_mutex);
            if (_depth_cache.generation == generation && _depth_quantization_step < 0.0f)
                _depth_quantization_step = quantization_step;
            return _depth_cache.generation == generation
                       ? _depth_quantization_step
                       : quantization_step;
        }
    }

    void Camera::precompute_undistortion(float blank_pixels) {
        const std::lock_guard lock(_prior_mutex);
        if (_undistort_precomputed)
            return;
        if (!has_distortion())
            return;

        ++_source_generation;
        _depth_cache.invalidate();
        _normal_cache.invalidate();

        _undistort_params = compute_undistort_params(
            _focal_x, _focal_y, _center_x, _center_y,
            _camera_width, _camera_height,
            _radial_distortion, _tangential_distortion,
            _camera_model_type, blank_pixels);

        _undistort_precomputed = true;
        ++_calibration_revision;
    }

    void Camera::adopt_undistortion(const UndistortParams& params, const UndistortDestination destination) noexcept {
        const std::lock_guard lock(_prior_mutex);
        ++_source_generation;
        _depth_cache.invalidate();
        _normal_cache.invalidate();
        _undistort_params = params;
        _undistort_destination = destination;
        _undistort_precomputed = true;
        ++_calibration_revision;
    }

    void Camera::prepare_undistortion(float blank_pixels) {
        {
            const std::lock_guard lock(_prior_mutex);
            if (_undistort_prepared)
                return;
        }

        precompute_undistortion(blank_pixels);
        // The image probe runs unlocked; a path or calibration replaced meanwhile restarts the preparation.
        for (;;) {
            SourceState source;
            bool probe_image_size = false;
            {
                const std::lock_guard lock(_prior_mutex);
                if (_undistort_prepared)
                    return;
                if (!_undistort_precomputed)
                    return;
                source = source_state_locked();
                probe_image_size = _undistort_destination == UndistortDestination::Calibration &&
                                   source.has_image && !source.image_path.empty();
            }

            std::optional<std::pair<int, int>> image_size;
            if (probe_image_size && lfs::core::native_fs::exists(source.image_path)) {
                const auto image_info = get_image_info(source.image_path);
                image_size = {std::get<0>(image_info), std::get<1>(image_info)};
            }

            const std::lock_guard lock(_prior_mutex);
            if (_undistort_prepared)
                return;
            if (!_undistort_precomputed)
                return;
            if (_source_generation != source.generation)
                continue;

            ++_source_generation;
            _depth_cache.invalidate();
            _normal_cache.invalidate();

            // The calibration can describe a larger image than the selected image folder.
            if (_undistort_destination == UndistortDestination::Calibration && image_size) {
                const auto [width, height] = *image_size;
                auto& params = _undistort_params;
                if (width < params.src_width || height < params.src_height) {
                    const int dst_width = (std::max)(1, static_cast<int>(std::lround(
                                                            static_cast<double>(params.dst_width) *
                                                            (std::min)(width, params.src_width) / params.src_width)));
                    const int dst_height = (std::max)(1, static_cast<int>(std::lround(
                                                             static_cast<double>(params.dst_height) *
                                                             (std::min)(height, params.src_height) / params.src_height)));
                    const float scale_x = static_cast<float>(dst_width) / params.dst_width;
                    const float scale_y = static_cast<float>(dst_height) / params.dst_height;
                    params.dst_fx *= scale_x;
                    params.dst_fy *= scale_y;
                    params.dst_cx *= scale_x;
                    params.dst_cy *= scale_y;
                    params.dst_width = dst_width;
                    params.dst_height = dst_height;
                }
            }

            _focal_x = _undistort_params.dst_fx;
            _focal_y = _undistort_params.dst_fy;
            _center_x = _undistort_params.dst_cx;
            _center_y = _undistort_params.dst_cy;
            _camera_width = _undistort_params.dst_width;
            _camera_height = _undistort_params.dst_height;
            _FoVx = focal2fov(_focal_x, _camera_width);
            _FoVy = focal2fov(_focal_y, _camera_height);
            _undistort_prepared = true;
            ++_calibration_revision;
            return;
        }
    }

    void Camera::restore_undistortion_state(
        const CameraCalibration& source,
        const CameraCalibration& destination,
        const bool prepared,
        const bool crop_solve_failed) {
        const auto valid = [](const CameraCalibration& calibration) {
            return std::isfinite(calibration.fx) && calibration.fx > 0.0f &&
                   std::isfinite(calibration.fy) && calibration.fy > 0.0f &&
                   std::isfinite(calibration.cx) && std::isfinite(calibration.cy) &&
                   calibration.width > 0 && calibration.height > 0;
        };
        if (!valid(source) || !valid(destination)) {
            throw std::invalid_argument("Invalid saved undistortion calibration");
        }
        if ((_camera_model_type != CameraModelType::PINHOLE &&
             _camera_model_type != CameraModelType::FISHEYE &&
             _camera_model_type != CameraModelType::THIN_PRISM_FISHEYE) ||
            !has_distortion()) {
            throw std::invalid_argument(
                "Saved undistortion calibration is incompatible with the camera model");
        }

        auto params = detail::initialize_undistort_params(
            source.fx, source.fy, source.cx, source.cy,
            source.width, source.height,
            _radial_distortion, _tangential_distortion,
            _camera_model_type);
        params.dst_fx = destination.fx;
        params.dst_fy = destination.fy;
        params.dst_cx = destination.cx;
        params.dst_cy = destination.cy;
        params.dst_width = destination.width;
        params.dst_height = destination.height;
        params.crop_solve_failed = crop_solve_failed;

        const std::lock_guard lock(_prior_mutex);
        ++_source_generation;
        _depth_cache.invalidate();
        _normal_cache.invalidate();
        _undistort_params = params;
        _undistort_destination = UndistortDestination::Calibration;
        _undistort_precomputed = true;
        const CameraCalibration& current = prepared ? destination : source;
        _focal_x = current.fx;
        _focal_y = current.fy;
        _center_x = current.cx;
        _center_y = current.cy;
        _camera_width = current.width;
        _camera_height = current.height;
        _FoVx = focal2fov(_focal_x, _camera_width);
        _FoVy = focal2fov(_focal_y, _camera_height);
        _undistort_prepared = prepared;
        ++_calibration_revision;
    }

    void Camera::translate(const Tensor& trans) {
        // Shift the camera's world-space position by trans.
        // For the view transform: new T = T - R * trans
        // (so that p_cam = R*p_world_new + T_new still holds after shifting world by trans)
        Tensor R_cpu;
        Tensor T_cpu;
        {
            std::lock_guard<std::mutex> lock(_prior_mutex);
            R_cpu = _R.cpu().contiguous();
            T_cpu = _T.cpu().contiguous();
        }
        auto t_cpu = trans.cpu().contiguous();

        auto R_acc = R_cpu.accessor<float, 2>();
        auto T_acc = T_cpu.accessor<float, 1>();
        auto t_acc = t_cpu.accessor<float, 1>();

        std::vector<float> T_new(3);
        for (int i = 0; i < 3; ++i) {
            float Rt_i = 0.f;
            for (int j = 0; j < 3; ++j)
                Rt_i += R_acc(i, j) * t_acc(j);
            T_new[i] = T_acc(i) - Rt_i;
        }

        auto next_T = Tensor::from_vector(T_new, {3}, Device::CPU);
        {
            std::lock_guard<std::mutex> lock(_prior_mutex);
            _T = std::move(next_T);
            _world_view_transform = world_to_view(_R, _T);
        }
        _cam_position = _cam_position + trans.to(Device::GPU).contiguous();
        if (_sfm_observation_source)
            set_sfm_observations(sfm_observations());
        for (auto& observation : _sfm_observations) {
            observation.x += t_acc(0);
            observation.y += t_acc(1);
            observation.z += t_acc(2);
        }
    }

    void Camera::set_pose(const Tensor& R, const Tensor& T) {
        set_pose(R, T, nullptr);
    }

    void Camera::set_pose(const Tensor& R, const Tensor& T, const float* shared_centre) {
        auto R_cpu = R.cpu().contiguous();
        auto T_cpu = T.cpu().contiguous();
        if (R_cpu.numel() != 9 || T_cpu.numel() != 3)
            throw std::invalid_argument("Camera::set_pose expects a 3x3 R and a 3-element T");
        const auto r = R_cpu.to_vector();
        const auto t = T_cpu.to_vector();
        const std::array<float, 16> w2c{r[0], r[1], r[2], t[0], r[3], r[4], r[5], t[1],
                                        r[6], r[7], r[8], t[2], 0.0f, 0.0f, 0.0f, 1.0f};
        std::array<float, 3> centre{};
        if (!shared_centre) {
            for (int j = 0; j < 3; ++j)
                centre[j] = -(r[j] * t[0] + r[3 + j] * t[1] + r[6 + j] * t[2]);
            shared_centre = centre.data();
        }
        set_device_pose(Tensor::from_vector(std::vector<float>(w2c.begin(), w2c.end()), {4, 4}, Device::CPU),
                        Tensor::from_vector(std::vector<float>(shared_centre, shared_centre + 3), {3}, Device::CPU));
        {
            const std::lock_guard lock(_prior_mutex);
            _R = R_cpu.reshape({3, 3});
            _T = T_cpu.reshape({3});
            _normal_cache.invalidate();
        }
    }

    void Camera::set_device_pose(const Tensor& world_to_camera, const Tensor& position) {
        const GpuBackendScope scope(*gpu_backend_of(_world_view_transform));
        _world_view_transform.copy_from(world_to_camera.to(_world_view_transform.device()).reshape(_world_view_transform.shape()));
        _cam_position.copy_from(position.to(_cam_position.device()).reshape(_cam_position.shape()));
    }

    bool Camera::has_distortion() const noexcept {
        // A panorama has no lens correction of its own.
        if (_camera_model_type == CameraModelType::EQUIRECTANGULAR)
            return false;
        if (_radial_distortion.is_valid() && _radial_distortion.numel() > 0)
            return true;
        if (_tangential_distortion.is_valid() && _tangential_distortion.numel() > 0)
            return true;
        if (_camera_model_type != CameraModelType::PINHOLE)
            return true;
        return false;
    }

} // namespace lfs::core
