/* SPDX-FileCopyrightText: 2025 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "core/camera.hpp"
#include "core/camera_training.hpp"
#include "core/cuda/lanczos_resize/lanczos_resize.hpp"
#include "core/cuda/mask_normalization.hpp"
#include "core/cuda/undistort/undistort.hpp"
#include "core/cuda_error_typed.hpp"
#include "core/image_io.hpp"
#include "core/image_loader.hpp"
#include "core/logger.hpp"
#include "core/native_fs.hpp"
#include "core/normal_prior_rotation.hpp"
#include "core/path_utils.hpp"
#include "core/tensor/internal/memory_pool.hpp"
#include "core/tensor/internal/tensor_ops.hpp"
#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <cuda_runtime.h>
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

    // Row-major [R | t; 0 0 0 1], computed on the host.
    static std::array<float, 16> world_to_view_matrix(const Tensor& R, const Tensor& t) {
        auto R_cpu = (R.device() == Device::CPU ? R : R.cpu()).contiguous();
        auto t_cpu = (t.device() == Device::CPU ? t : t.cpu()).contiguous();

        auto R_acc = R_cpu.accessor<float, 2>();
        auto t_acc = t_cpu.accessor<float, 1>();

        std::array<float, 16> w2c{};
        for (size_t i = 0; i < 3; ++i) {
            for (size_t j = 0; j < 3; ++j) {
                w2c[i * 4 + j] = R_acc(i, j);
            }
            w2c[i * 4 + 3] = t_acc(i);
        }
        w2c[15] = 1.0f;
        return w2c;
    }

    static Tensor world_to_view(const Tensor& R, const Tensor& t) {
        const auto w2c = world_to_view_matrix(R, t);
        // Return as [1, 4, 4] on CUDA
        return Tensor::from_vector(std::vector<float>(w2c.begin(), w2c.end()), {1, 4, 4}, Device::CPU)
            .to(Device::CUDA);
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
        [[nodiscard]] std::array<float, 16> mul4x4_row_major(const std::array<float, 16>& a,
                                                             const std::array<float, 16>& b) noexcept {
            std::array<float, 16> out{};
            for (int r = 0; r < 4; ++r) {
                for (int c = 0; c < 4; ++c) {
                    double sum = 0.0;
                    for (int k = 0; k < 4; ++k)
                        sum += static_cast<double>(a[r * 4 + k]) * static_cast<double>(b[k * 4 + c]);
                    out[r * 4 + c] = static_cast<float>(sum);
                }
            }
            return out;
        }

        [[nodiscard]] std::array<float, 16> invert_rigid_se3_row_major(const std::array<float, 16>& m) noexcept {
            std::array<float, 16> inv{
                m[0], m[4], m[8], 0.0f,
                m[1], m[5], m[9], 0.0f,
                m[2], m[6], m[10], 0.0f,
                0.0f, 0.0f, 0.0f, 1.0f};
            for (int r = 0; r < 3; ++r) {
                const double tx = static_cast<double>(m[3]);
                const double ty = static_cast<double>(m[7]);
                const double tz = static_cast<double>(m[11]);
                inv[r * 4 + 3] = static_cast<float>(-(static_cast<double>(inv[r * 4 + 0]) * tx +
                                                      static_cast<double>(inv[r * 4 + 1]) * ty +
                                                      static_cast<double>(inv[r * 4 + 2]) * tz));
            }
            return inv;
        }

        // Left-multiplier mapping mid-frame W2C to W2C at relative time `s` (s = -0.5 start, +0.5 end):
        //   R(s) = exp(-[s * omega_dt]x) * R_mid
        //   t(s) = exp(-[s * omega_dt]x) * (t_mid - s * vel_dt)
        [[nodiscard]] std::array<float, 16> rolling_shutter_rel_matrix(
            const std::array<float, 3>& omega_dt,
            const std::array<float, 3>& vel_dt,
            const double s) noexcept {
            const double wx = -s * static_cast<double>(omega_dt[0]);
            const double wy = -s * static_cast<double>(omega_dt[1]);
            const double wz = -s * static_cast<double>(omega_dt[2]);
            const double th2 = wx * wx + wy * wy + wz * wz;
            double a = 1.0;
            double b = 0.5;
            if (th2 > 1e-12) {
                const double th = std::sqrt(th2);
                a = std::sin(th) / th;
                b = (1.0 - std::cos(th)) / th2;
            }
            const double R[9] = {
                1.0 + b * (wx * wx - th2),
                b * wx * wy - a * wz,
                b * wx * wz + a * wy,
                b * wx * wy + a * wz,
                1.0 + b * (wy * wy - th2),
                b * wy * wz - a * wx,
                b * wx * wz - a * wy,
                b * wy * wz + a * wx,
                1.0 + b * (wz * wz - th2),
            };
            const double dvx = -s * static_cast<double>(vel_dt[0]);
            const double dvy = -s * static_cast<double>(vel_dt[1]);
            const double dvz = -s * static_cast<double>(vel_dt[2]);
            std::array<float, 16> m{
                static_cast<float>(R[0]), static_cast<float>(R[1]), static_cast<float>(R[2]),
                static_cast<float>(R[0] * dvx + R[1] * dvy + R[2] * dvz),
                static_cast<float>(R[3]), static_cast<float>(R[4]), static_cast<float>(R[5]),
                static_cast<float>(R[3] * dvx + R[4] * dvy + R[5] * dvz),
                static_cast<float>(R[6]), static_cast<float>(R[7]), static_cast<float>(R[8]),
                static_cast<float>(R[6] * dvx + R[7] * dvy + R[8] * dvz),
                0.0f, 0.0f, 0.0f, 1.0f};
            return m;
        }

        template <size_t N>
        [[nodiscard]] bool all_finite(const std::array<float, N>& values) noexcept {
            return std::ranges::all_of(values, [](const float v) { return std::isfinite(v); });
        }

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

        // Compute the world-to-view transform and the camera position on the host.
        // For transformation matrix [R|t], inverse is [R^T | -R^T*t], so the position is -R^T*t.
        const auto w2c = world_to_view_matrix(R, T);
        std::array<float, 3> position{};
        for (size_t i = 0; i < 3; ++i) {
            float sum = 0.0f;
            for (size_t k = 0; k < 3; ++k)
                sum += w2c[k * 4 + i] * w2c[k * 4 + 3];
            position[i] = -sum;
        }

        // Upload both with a single wait. Waiting for each transfer dominated the construction
        // time of datasets with thousands of cameras.
        _world_view_transform = Tensor::empty({1, 4, 4}, Device::CUDA, DataType::Float32);
        _cam_position = Tensor::empty({3}, Device::CUDA, DataType::Float32);
        const cudaStream_t upload_stream = _world_view_transform.stream();
        LFS_CUDA_TRY(cudaMemcpyAsync(_world_view_transform.ptr<float>(), w2c.data(), sizeof(w2c),
                                     cudaMemcpyHostToDevice, upload_stream),
                     upload_stream, "camera pose upload");
        LFS_CUDA_TRY(cudaMemcpyAsync(_cam_position.ptr<float>(), position.data(), sizeof(position),
                                     cudaMemcpyHostToDevice, upload_stream),
                     upload_stream, "camera position upload");
        LFS_CUDA_TRY(cudaStreamSynchronize(upload_stream), upload_stream, "camera pose upload sync");

        _FoVx = focal2fov(_focal_x, _camera_width);
        _FoVy = focal2fov(_focal_y, _camera_height);

        // Create _stream lazily on first synchronous fallback load so datasets with
        // tens of thousands of pinhole views do not create/teardown tens of thousands
        // of unused CUDA streams when PipelinedImageLoader is active.
        _stream = nullptr;
    }

    cudaStream_t Camera::camera_stream() const {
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
        view->_sfm_observation_point3d_ids = _sfm_observation_point3d_ids;
        view->_sfm_observation_source = _sfm_observation_source;
        view->_sfm_observation_node = _sfm_observation_node;
        view->_sfm_observation_count = _sfm_observation_count;
        view->_sfm_observation_convention = _sfm_observation_convention;
        view->adopt_undistortion(params, UndistortDestination::Calibration);
        view->prepare_undistortion();
        view->restore_image_dimensions(view->camera_width(), view->camera_height(), false);
        return view;
    }

    Camera::~Camera() {
        cudaStream_t stream = nullptr;
        {
            const std::lock_guard lock(_stream_mutex);
            stream = _stream;
            _stream = nullptr;
        }
        if (!stream)
            return;
        CudaMemoryPool::instance().release_stream(stream);
        LFS_CUDA_LOG_STREAM_DESTROY(stream, "camera stream teardown");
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
          _rolling_shutter(other._rolling_shutter),
          _rs_start_rel(std::move(other._rs_start_rel)),
          _rs_end_rel(std::move(other._rs_end_rel)),
          _world_view_transform_start(std::move(other._world_view_transform_start)),
          _world_view_transform_end(std::move(other._world_view_transform_end)),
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
          _sfm_observations(std::move(other._sfm_observations)),
          _sfm_observation_point3d_ids(std::move(other._sfm_observation_point3d_ids)),
          _sfm_observation_source(std::move(other._sfm_observation_source)),
          _sfm_observation_node(other._sfm_observation_node),
          _sfm_observation_count(other._sfm_observation_count),
          _sfm_observation_convention(other._sfm_observation_convention) {
        {
            const std::lock_guard lock(other._stream_mutex);
            _stream = other._stream;
            other._stream = nullptr;
        }
        other._mask_loaded = false;
        other._rolling_shutter = {};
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
            if (replaced_stream) {
                CudaMemoryPool::instance().release_stream(replaced_stream);
                LFS_CUDA_LOG_STREAM_DESTROY(replaced_stream, "camera stream teardown");
            }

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
            _rolling_shutter = other._rolling_shutter;
            _rs_start_rel = std::move(other._rs_start_rel);
            _rs_end_rel = std::move(other._rs_end_rel);
            _world_view_transform_start = std::move(other._world_view_transform_start);
            _world_view_transform_end = std::move(other._world_view_transform_end);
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
            _sfm_observations = std::move(other._sfm_observations);
            _sfm_observation_point3d_ids = std::move(other._sfm_observation_point3d_ids);
            _sfm_observation_source = std::move(other._sfm_observation_source);
            _sfm_observation_node = other._sfm_observation_node;
            _sfm_observation_count = other._sfm_observation_count;
            _sfm_observation_convention = other._sfm_observation_convention;

            other._mask_loaded = false;
            other._rolling_shutter = {};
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
          _camera_model_type(other._camera_model_type),
          _image_name(other._image_name),
          _mask_path(other.mask_path()),
          _has_alpha(other._has_alpha),
          _split(other._split),
          _image_width(other._image_width),
          _image_height(other._image_height),
          _image_size_loaded(other._image_size_loaded),
          // Its own position, like the transform the caller hands it: moving one camera never moves the other.
          _cam_position(other._cam_position.is_valid() ? other._cam_position.clone() : Tensor{}) {
        _world_view_transform = transform;
        {
            const std::lock_guard lock(other._mask_mutex);
            _extra_mask_paths = other._extra_mask_paths;
            _mask_asset_uuid = other._mask_asset_uuid;
            _mask_asset_owner = other._mask_asset_owner;
        }
        _sfm_observations = other._sfm_observations;
        _sfm_observation_point3d_ids = other._sfm_observation_point3d_ids;
        _sfm_observation_source = other._sfm_observation_source;
        _sfm_observation_node = other._sfm_observation_node;
        _sfm_observation_count = other._sfm_observation_count;
        _sfm_observation_convention = other._sfm_observation_convention;
        {
            const std::lock_guard prior_lock(other._prior_mutex);
            const std::lock_guard intr_lock(other._intrinsics_mutex);
            _has_image = other._has_image;
            _FoVx = other._FoVx;
            _FoVy = other._FoVy;
            _focal_x = other._focal_x;
            _focal_y = other._focal_y;
            _center_x = other._center_x;
            _center_y = other._center_y;
            _radial_distortion = other._radial_distortion;
            _tangential_distortion = other._tangential_distortion;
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
        if (other.has_rolling_shutter()) {
            _rolling_shutter = other._rolling_shutter;
            if (_world_view_transform.is_valid() && _world_view_transform.numel() == 16) {
                const auto mid_vec = _world_view_transform.cpu().contiguous().to_vector();
                std::array<float, 16> mid_w2c{};
                std::copy_n(mid_vec.begin(), 16, mid_w2c.begin());
                sync_rolling_shutter_transforms_from_host(mid_w2c, nullptr, true);
            }
        }
    }

    void Camera::initialize_cuda_tensors() {
        if (!_world_view_transform.is_valid() || !_cam_position.is_valid()) {
            Tensor R_cpu;
            Tensor T_cpu;
            {
                const std::lock_guard lock(_prior_mutex);
                R_cpu = _R.cpu().contiguous();
                T_cpu = _T.cpu().contiguous();
            }
            _world_view_transform = world_to_view(R_cpu, T_cpu);
            auto R_T = R_cpu.transpose(0, 1);
            auto cam_pos = R_T.matmul(T_cpu.unsqueeze(1)).squeeze(1).neg();
            _cam_position = cam_pos.to(Device::CUDA).contiguous();
        }
        if (has_rolling_shutter() &&
            (!_rs_start_rel.is_valid() || !_rs_end_rel.is_valid() ||
             !_world_view_transform_start.is_valid() || !_world_view_transform_end.is_valid())) {
            const auto mid_vec = _world_view_transform.cpu().contiguous().to_vector();
            if (mid_vec.size() == 16) {
                std::array<float, 16> mid_w2c{};
                std::copy_n(mid_vec.begin(), 16, mid_w2c.begin());
                sync_rolling_shutter_transforms_from_host(mid_w2c, nullptr, true);
            }
        }
    }

    void Camera::sync_rolling_shutter_transforms_from_host(
        const std::array<float, 16>& mid_w2c, cudaStream_t stream, const bool sync_stream) {
        if (!has_rolling_shutter())
            return;
        if (!_rs_start_rel.is_valid() || _rs_start_rel.numel() != 16) {
            _rs_start_rel = Tensor::from_vector(
                std::vector<float>(_rolling_shutter.start_rel.begin(), _rolling_shutter.start_rel.end()),
                {4, 4}, Device::CUDA);
        } else {
            LFS_CUDA_TRY(cudaMemcpyAsync(_rs_start_rel.ptr<float>(), _rolling_shutter.start_rel.data(),
                                         16 * sizeof(float), cudaMemcpyHostToDevice, stream),
                         stream, "camera rolling-shutter start_rel upload");
        }
        if (!_rs_end_rel.is_valid() || _rs_end_rel.numel() != 16) {
            _rs_end_rel = Tensor::from_vector(
                std::vector<float>(_rolling_shutter.end_rel.begin(), _rolling_shutter.end_rel.end()),
                {4, 4}, Device::CUDA);
        } else {
            LFS_CUDA_TRY(cudaMemcpyAsync(_rs_end_rel.ptr<float>(), _rolling_shutter.end_rel.data(),
                                         16 * sizeof(float), cudaMemcpyHostToDevice, stream),
                         stream, "camera rolling-shutter end_rel upload");
        }
        const auto start_w2c = mul4x4_row_major(_rolling_shutter.start_rel, mid_w2c);
        const auto end_w2c = mul4x4_row_major(_rolling_shutter.end_rel, mid_w2c);
        if (!_world_view_transform_start.is_valid() || _world_view_transform_start.numel() != 16) {
            _world_view_transform_start = Tensor::empty({1, 4, 4}, Device::CUDA, DataType::Float32);
        }
        if (!_world_view_transform_end.is_valid() || _world_view_transform_end.numel() != 16) {
            _world_view_transform_end = Tensor::empty({1, 4, 4}, Device::CUDA, DataType::Float32);
        }
        LFS_CUDA_TRY(cudaMemcpyAsync(_world_view_transform_start.ptr<float>(), start_w2c.data(),
                                     16 * sizeof(float), cudaMemcpyHostToDevice, stream),
                     stream, "camera rolling-shutter start pose upload");
        LFS_CUDA_TRY(cudaMemcpyAsync(_world_view_transform_end.ptr<float>(), end_w2c.data(),
                                     16 * sizeof(float), cudaMemcpyHostToDevice, stream),
                     stream, "camera rolling-shutter end pose upload");
        if (sync_stream) {
            LFS_CUDA_TRY(cudaStreamSynchronize(stream), stream, "camera rolling-shutter upload sync");
        }
    }

    void Camera::set_rolling_shutter(const ShutterType type,
                                     const std::array<float, 3> omega_dt,
                                     const std::array<float, 3> vel_dt,
                                     const float readout_seconds,
                                     const std::array<float, 3> omega_camera,
                                     const std::array<float, 3> velocity_camera) {
        if (type == ShutterType::GLOBAL || !all_finite(omega_dt) || !all_finite(vel_dt) ||
            !std::isfinite(readout_seconds) || !all_finite(omega_camera) || !all_finite(velocity_camera)) {
            clear_rolling_shutter();
            return;
        }
        _rolling_shutter.type = type;
        _rolling_shutter.readout_seconds = readout_seconds;
        _rolling_shutter.omega_camera = omega_camera;
        _rolling_shutter.velocity_camera = velocity_camera;
        _rolling_shutter.start_rel = rolling_shutter_rel_matrix(omega_dt, vel_dt, -0.5);
        _rolling_shutter.end_rel = rolling_shutter_rel_matrix(omega_dt, vel_dt, 0.5);
        if (_world_view_transform.is_valid() && _world_view_transform.numel() == 16) {
            const auto mid_vec = _world_view_transform.cpu().contiguous().to_vector();
            std::array<float, 16> mid_w2c{};
            std::copy_n(mid_vec.begin(), 16, mid_w2c.begin());
            sync_rolling_shutter_transforms_from_host(mid_w2c, nullptr, true);
        }
    }

    void Camera::set_rolling_shutter_poses(const ShutterType type,
                                           const std::array<float, 16>& w2c_start,
                                           const std::array<float, 16>& w2c_end,
                                           const float readout_seconds,
                                           const std::array<float, 3> omega_camera,
                                           const std::array<float, 3> velocity_camera) {
        if (type == ShutterType::GLOBAL || !all_finite(w2c_start) || !all_finite(w2c_end) ||
            !std::isfinite(readout_seconds) || !all_finite(omega_camera) || !all_finite(velocity_camera) ||
            !_world_view_transform.is_valid() || _world_view_transform.numel() != 16) {
            clear_rolling_shutter();
            return;
        }
        const auto mid_vec = _world_view_transform.cpu().contiguous().to_vector();
        std::array<float, 16> mid_w2c{};
        std::copy_n(mid_vec.begin(), 16, mid_w2c.begin());
        if (!all_finite(mid_w2c)) {
            clear_rolling_shutter();
            return;
        }
        const auto inv_mid = invert_rigid_se3_row_major(mid_w2c);
        _rolling_shutter.type = type;
        _rolling_shutter.readout_seconds = readout_seconds;
        _rolling_shutter.omega_camera = omega_camera;
        _rolling_shutter.velocity_camera = velocity_camera;
        _rolling_shutter.start_rel = mul4x4_row_major(w2c_start, inv_mid);
        _rolling_shutter.end_rel = mul4x4_row_major(w2c_end, inv_mid);
        sync_rolling_shutter_transforms_from_host(mid_w2c, nullptr, true);
    }

    void Camera::set_rolling_shutter_relative(const RollingShutter& rolling_shutter) {
        if (rolling_shutter.type == ShutterType::GLOBAL ||
            !std::isfinite(rolling_shutter.readout_seconds) ||
            rolling_shutter.readout_seconds < 0.0f ||
            !all_finite(rolling_shutter.omega_camera) ||
            !all_finite(rolling_shutter.velocity_camera) ||
            !all_finite(rolling_shutter.start_rel) ||
            !all_finite(rolling_shutter.end_rel)) {
            clear_rolling_shutter();
            return;
        }
        _rolling_shutter = rolling_shutter;
        if (_world_view_transform.is_valid() && _world_view_transform.numel() == 16) {
            const auto mid_vec = _world_view_transform.cpu().contiguous().to_vector();
            std::array<float, 16> mid_w2c{};
            std::copy_n(mid_vec.begin(), 16, mid_w2c.begin());
            if (all_finite(mid_w2c)) {
                sync_rolling_shutter_transforms_from_host(mid_w2c, nullptr, true);
            }
        }
    }

    void Camera::clear_rolling_shutter() {
        _rolling_shutter = {};
        _rs_start_rel = {};
        _rs_end_rel = {};
        _world_view_transform_start = {};
        _world_view_transform_end = {};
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
        const std::lock_guard lock(_intrinsics_mutex);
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

        if (image.device() != Device::CUDA) {
            image = image.to(Device::CUDA, stream);
            if (stream) {
                LFS_CUDA_TRY(cudaStreamSynchronize(stream), stream, "image upload sync");
            }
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

    void Camera::set_source_image_dimensions(const int width, const int height) {
        if (width <= 0 || height <= 0)
            return;
        const std::lock_guard lock(_prior_mutex);
        _source_image_width = width;
        _source_image_height = height;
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

        if (mask.device() != Device::CUDA) {
            mask = mask.to(Device::CUDA, stream);
            if (stream) {
                LFS_CUDA_TRY(cudaStreamSynchronize(stream), stream, "mask upload sync");
            }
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
            mask = lanczos_resize_grayscale(
                mask, target_height, target_width, 2, stream, false, sampling);
        }
        // Match the sidecar training cache before continuous inversion.
        cuda::quantize_mask_to_byte_grid(mask, false);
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
            mask = cuda::threshold_mask(mask, final_threshold);
        } else {
            // Keep Float32 [0,1] so undistorted samples match the pipelined
            // loader / fused-kernel domain (kMaskKeepMin). Rounding through
            // UInt8 truncates interpolated values such as 250.6 → 250.
            mask = mask.contiguous();
        }
        if (stream) {
            LFS_CUDA_TRY(cudaStreamSynchronize(stream), stream, "mask load sync");
        }
        return mask;
    }

    Tensor Camera::load_mask_file(const std::filesystem::path& path, const int resize_factor, const int max_width,
                                  const bool invert_mask, const float mask_threshold, const bool binarize,
                                  const bool apply_undistortion, const MaskSampling sampling) const {
        const auto source = source_state();
        const cudaStream_t stream = camera_stream();
        const CUDAStreamGuard stream_guard(stream);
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
        const CUDAStreamGuard stream_guard(stream);

        const auto load_source_mask_gpu = [&](const std::filesystem::path& file) -> Tensor {
            const ImageLoadParams load_params{
                .path = file,
                .resize_factor = 1,
                .max_width = 0,
                .stream = stream,
                .mask_grayscale = true};
            Tensor m = load_image_cached(load_params);
            if (m.device() != Device::CUDA) {
                m = m.to(Device::CUDA, stream);
                if (stream) {
                    LFS_CUDA_TRY(cudaStreamSynchronize(stream), stream, "mask upload sync");
                }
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
                m = cuda::normalize_mask_bytes(m);
            } else if (m.dtype() != DataType::Float32) {
                m = m.to(DataType::Float32);
            }
            return m.contiguous();
        };

        const auto combine_source_mask = [&](Tensor base, const Tensor& extra) -> Tensor {
            Tensor rhs = extra;
            if (rhs.ndim() == 2 && base.ndim() == 2 &&
                (rhs.shape()[0] != base.shape()[0] || rhs.shape()[1] != base.shape()[1])) {
                rhs = lanczos_resize_grayscale(
                    rhs, static_cast<int>(base.shape()[0]), static_cast<int>(base.shape()[1]),
                    2, stream, false, sampling);
            }
            return invert_mask ? base.maximum(rhs) : base.minimum(rhs);
        };

        Tensor mask;
        if (raw.is_valid()) {
            bool semantic_resampled = false;
            // A source-grid mask follows the selected image file's resize.
            // Already-resized and unknown-grid masks keep their accepted shape.
            mask = raw;
            if (mask.device() != Device::CUDA) {
                mask = mask.to(Device::CUDA, stream);
                if (stream) {
                    LFS_CUDA_TRY(cudaStreamSynchronize(stream), stream, "mask upload sync");
                }
            }
            if (mask.dtype() == DataType::UInt8) {
                mask = cuda::normalize_mask_bytes(mask);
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
                        mask = lanczos_resize_grayscale(
                            mask, target_height, target_width, 2, stream, false, sampling);
                        semantic_resampled = sampling == MaskSampling::ThreeClass;
                    }
                }
            }
            if (mask.ndim() == 2 && !undistort && sampling == MaskSampling::ThreeClass && !semantic_resampled) {
                mask = lanczos_resize_grayscale(
                    mask, static_cast<int>(mask.shape()[0]), static_cast<int>(mask.shape()[1]),
                    2, stream, false, sampling);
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
                        mask = lanczos_resize_grayscale(mask, target_h, target_w, 2, stream, false, sampling);
                    }
                }
                cuda::quantize_mask_to_byte_grid(mask, false);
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
            const CUDAStreamGuard stream_guard(stream);
            if (path.empty() || !lfs::core::native_fs::exists(path))
                return {};

            Tensor depth;
            if (auto [gray, native_width, native_height] = load_image_gray_high_bitdepth(path); gray) {
                const auto cpu_depth = Tensor::from_blob(
                    gray,
                    TensorShape({static_cast<size_t>(native_height), static_cast<size_t>(native_width)}),
                    Device::CPU, DataType::Float32);
                depth = cpu_depth.to(Device::CUDA, stream);
                if (stream)
                    LFS_CUDA_TRY(cudaStreamSynchronize(stream), stream, "depth upload sync");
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
                if (depth.device() != Device::CUDA) {
                    depth = depth.to(Device::CUDA, stream);
                    if (stream)
                        LFS_CUDA_TRY(cudaStreamSynchronize(stream), stream, "depth upload sync");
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
                depth = resize_depth_prior(depth.contiguous(), target_height, target_width, stream);
            }

            depth = depth.contiguous();
            if (stream)
                LFS_CUDA_TRY(cudaStreamSynchronize(stream), stream, "depth load sync");
            return depth;
        }

        [[nodiscard]] Tensor load_normal_prior_file(
            const Camera::SourceState& source, const int resize_factor, const int max_width,
            const Camera::NormalPriorDecode& decode, const bool apply_undistortion,
            const std::string& image_name, const cudaStream_t stream) {
            const auto& path = source.normal_path;
            const CUDAStreamGuard stream_guard(stream);
            if (path.empty() || !lfs::core::native_fs::exists(path))
                return {};

            Tensor normal;
            if (auto [rgb, native_width, native_height] = load_image_rgb_high_bitdepth(path); rgb) {
                const auto cpu_normal = Tensor::from_blob(
                    rgb,
                    TensorShape({static_cast<size_t>(native_height), static_cast<size_t>(native_width), 3}),
                    Device::CPU, DataType::Float32);
                normal = cpu_normal.to(Device::CUDA, stream);
                if (stream)
                    LFS_CUDA_TRY(cudaStreamSynchronize(stream), stream, "normal upload sync");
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
                if (normal.is_valid() && normal.device() != Device::CUDA) {
                    normal = normal.to(Device::CUDA, stream);
                    if (stream)
                        LFS_CUDA_TRY(cudaStreamSynchronize(stream), stream, "normal upload sync");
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
                normal = normal_cpu.to(Device::CUDA, stream);
                if (stream)
                    LFS_CUDA_TRY(cudaStreamSynchronize(stream), stream, "normal upload sync");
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
                normal = resize_normal_prior(normal.contiguous(), target_height, target_width, stream);
            }

            normal = normal.contiguous();
            if (stream)
                LFS_CUDA_TRY(cudaStreamSynchronize(stream), stream, "normal load sync");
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
        float fx = 0.0f, fy = 0.0f, cx = 0.0f, cy = 0.0f;
        int cw = 0, ch = 0;
        Tensor rad, tan;
        {
            const std::lock_guard intr_lock(_intrinsics_mutex);
            const bool distorted =
                _camera_model_type != CameraModelType::EQUIRECTANGULAR &&
                ((_radial_distortion.is_valid() && _radial_distortion.numel() > 0) ||
                 (_tangential_distortion.is_valid() && _tangential_distortion.numel() > 0) ||
                 _camera_model_type != CameraModelType::PINHOLE);
            if (!distorted)
                return;
            fx = _focal_x;
            fy = _focal_y;
            cx = _center_x;
            cy = _center_y;
            cw = _camera_width;
            ch = _camera_height;
            rad = _radial_distortion;
            tan = _tangential_distortion;
        }

        ++_source_generation;
        _depth_cache.invalidate();
        _normal_cache.invalidate();

        _undistort_params = compute_undistort_params(
            fx, fy, cx, cy,
            cw, ch,
            rad, tan,
            _camera_model_type, blank_pixels);

        _undistort_precomputed = true;
    }

    void Camera::adopt_undistortion(const UndistortParams& params, const UndistortDestination destination) noexcept {
        const std::lock_guard lock(_prior_mutex);
        ++_source_generation;
        _depth_cache.invalidate();
        _normal_cache.invalidate();
        _undistort_params = params;
        _undistort_destination = destination;
        _undistort_precomputed = true;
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

            {
                const std::lock_guard intr_lock(_intrinsics_mutex);
                _focal_x = _undistort_params.dst_fx;
                _focal_y = _undistort_params.dst_fy;
                _center_x = _undistort_params.dst_cx;
                _center_y = _undistort_params.dst_cy;
                _camera_width = _undistort_params.dst_width;
                _camera_height = _undistort_params.dst_height;
                _FoVx = focal2fov(_focal_x, _camera_width);
                _FoVy = focal2fov(_focal_y, _camera_height);
            }
            _undistort_prepared = true;
            return;
        }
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
        if (has_rolling_shutter()) {
            const std::array<float, 16> mid_w2c{
                R_acc(0, 0), R_acc(0, 1), R_acc(0, 2), T_new[0],
                R_acc(1, 0), R_acc(1, 1), R_acc(1, 2), T_new[1],
                R_acc(2, 0), R_acc(2, 1), R_acc(2, 2), T_new[2],
                0.0f, 0.0f, 0.0f, 1.0f};
            sync_rolling_shutter_transforms_from_host(mid_w2c, nullptr, true);
        }
        _cam_position = _cam_position + trans.to(Device::CUDA).contiguous();
        if (_sfm_observation_source)
            set_sfm_observations(sfm_observations());
        for (auto& observation : _sfm_observations) {
            observation.x += t_acc(0);
            observation.y += t_acc(1);
            observation.z += t_acc(2);
        }
    }

    void Camera::set_pose(const Tensor& R, const Tensor& T, cudaStream_t stream) {
        set_pose(R, T, stream, nullptr);
    }

    void Camera::set_pose(const Tensor& R, const Tensor& T, cudaStream_t stream, const float* shared_centre) {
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
        LFS_CUDA_TRY(cudaMemcpyAsync(_world_view_transform.ptr<float>(), w2c.data(), sizeof(w2c),
                                     cudaMemcpyHostToDevice, stream),
                     stream, "camera pose upload");
        LFS_CUDA_TRY(cudaMemcpyAsync(_cam_position.ptr<float>(), shared_centre, sizeof(centre),
                                     cudaMemcpyHostToDevice, stream),
                     stream, "camera position upload");
        if (has_rolling_shutter()) {
            sync_rolling_shutter_transforms_from_host(w2c, stream, false);
        }
        LFS_CUDA_TRY(cudaStreamSynchronize(stream), stream, "camera pose upload sync");
        {
            const std::lock_guard lock(_prior_mutex);
            _R = R_cpu.reshape({3, 3});
            _T = T_cpu.reshape({3});
            _normal_cache.invalidate();
        }
    }

    void Camera::set_device_pose(const float* w2c, const float* cam_position, cudaStream_t stream) {
        LFS_CUDA_TRY(cudaMemcpyAsync(_world_view_transform.ptr<float>(), w2c, 16 * sizeof(float),
                                     cudaMemcpyDeviceToDevice, stream),
                     stream, "camera device pose");
        LFS_CUDA_TRY(cudaMemcpyAsync(_cam_position.ptr<float>(), cam_position, 3 * sizeof(float),
                                     cudaMemcpyDeviceToDevice, stream),
                     stream, "camera device position");
        if (has_rolling_shutter() && _rs_start_rel.is_valid() && _rs_end_rel.is_valid() &&
            _world_view_transform_start.is_valid() && _world_view_transform_end.is_valid()) {
            tensor_ops::launch_sgemm(_rs_start_rel.ptr<float>(), w2c,
                                     _world_view_transform_start.ptr<float>(), 4, 4, 4, stream);
            tensor_ops::launch_sgemm(_rs_end_rel.ptr<float>(), w2c,
                                     _world_view_transform_end.ptr<float>(), 4, 4, 4, stream);
        }
    }

    void Camera::set_physical_intrinsics(const float focal_x, const float focal_y,
                                         const float center_x, const float center_y,
                                         const Tensor& radial_distortion,
                                         const Tensor& tangential_distortion) {
        Tensor rad_copy = radial_distortion.is_valid()
                              ? radial_distortion.clone()
                              : Tensor::empty({0}, Device::CPU, DataType::Float32);
        Tensor tan_copy = tangential_distortion.is_valid()
                              ? tangential_distortion.clone()
                              : Tensor::empty({0}, Device::CPU, DataType::Float32);
        const std::lock_guard prior_lock(_prior_mutex);
        if (_undistort_prepared)
            return;
        {
            const std::lock_guard intr_lock(_intrinsics_mutex);
            _focal_x = focal_x;
            _focal_y = focal_y;
            _center_x = center_x;
            _center_y = center_y;
            if (_camera_width > 0 && _focal_x > 0.0f) {
                _FoVx = focal2fov(_focal_x, _camera_width);
            }
            if (_camera_height > 0 && _focal_y > 0.0f) {
                _FoVy = focal2fov(_focal_y, _camera_height);
            }
            _radial_distortion = std::move(rad_copy);
            _tangential_distortion = std::move(tan_copy);
        }
        _undistort_precomputed = false;
        _undistort_params = {};
        ++_source_generation;
        _depth_cache.invalidate();
        _normal_cache.invalidate();
    }

    bool Camera::has_distortion() const noexcept {
        // A panorama has no lens correction of its own.
        if (_camera_model_type == CameraModelType::EQUIRECTANGULAR)
            return false;
        const std::lock_guard lock(_intrinsics_mutex);
        if (_radial_distortion.is_valid() && _radial_distortion.numel() > 0)
            return true;
        if (_tangential_distortion.is_valid() && _tangential_distortion.numel() > 0)
            return true;
        if (_camera_model_type != CameraModelType::PINHOLE)
            return true;
        return false;
    }

} // namespace lfs::core
