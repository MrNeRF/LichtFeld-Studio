/* SPDX-FileCopyrightText: 2025 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include "core/camera_types.h"
#include "core/cuda/undistort/undistort.hpp"
#include "core/export.hpp"
#include "core/image_loader.hpp"
#include "core/native_fs.hpp"
#include "core/tensor.hpp"
#include "core/uuid.hpp"
#include <array>
#include <cassert>
#include <cstdint>
#include <cuda_runtime.h>
#include <filesystem>
#include <future>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace lfs::core {

    enum class CameraSplit : uint8_t {
        Train,
        Eval
    };

    enum class ShutterType : uint8_t {
        ROLLING_TOP_TO_BOTTOM = 0,
        ROLLING_LEFT_TO_RIGHT = 1,
        ROLLING_BOTTOM_TO_TOP = 2,
        ROLLING_RIGHT_TO_LEFT = 3,
        GLOBAL = 4,
    };

    struct PriorCacheKey {
        int resize_factor;
        int max_width;
        bool undistorted;
        bool operator==(const PriorCacheKey&) const = default;
    };

    class LFS_CORE_API Camera {
    public:
        Camera() = default;

        Camera(const Tensor& R,
               const Tensor& T,
               float focal_x, float focal_y,
               float center_x, float center_y,
               Tensor radial_distortion,
               Tensor tangential_distortion,
               CameraModelType camera_model_type,
               const std::string& image_name,
               const std::filesystem::path& image_path,
               const std::filesystem::path& mask_path,
               int camera_width, int camera_height,
               int uid,
               int camera_id = 0,
               const std::filesystem::path& depth_path = {},
               const std::filesystem::path& normal_path = {});
        Camera(const Camera&, const Tensor& transform);

        std::shared_ptr<Camera> make_pinhole_view(const UndistortParams& params, int uid,
                                                  const std::string& image_name) const;

        // Destructor to clean up CUDA stream
        ~Camera();

        // Delete copy, define proper move semantics
        Camera(const Camera&) = delete;
        Camera& operator=(const Camera&) = delete;
        Camera(Camera&& other) noexcept;
        // Re-identifies an imported observation before it is inserted into a scene.
        Camera(Camera&& other, int observation_uid) noexcept
            : Camera(std::move(other)) {
            _uid = observation_uid;
            _photograph_uid.reset();
        }
        Camera& operator=(Camera&& other) noexcept;

        // Initialize GPU tensors on demand
        void initialize_cuda_tensors();

        // Load image from disk and return it
        Tensor load_and_get_image(int resize_factor = -1, int max_width = 0, bool output_uint8 = false,
                                  bool update_dimensions = true);
        Tensor load_and_get_image(int resize_factor, int max_width, bool output_uint8,
                                  bool update_dimensions, const ImageLoadFunc& image_loader);

        // Load mask from disk, process it, and return it (cached)
        Tensor load_and_get_mask(int resize_factor = -1, int max_width = 0,
                                 bool invert_mask = false, float mask_threshold = 0.5f, bool binarize = true,
                                 bool apply_undistortion = true,
                                 MaskSampling sampling = MaskSampling::Continuous);

        // Read through existing entries without retaining a newly decoded training mask.
        Tensor read_mask_prior(int resize_factor, int max_width, bool invert_mask, float mask_threshold,
                               bool binarize, bool apply_undistortion = true,
                               MaskSampling sampling = MaskSampling::Continuous);

        [[nodiscard]] bool has_cached_mask() const;
        // The next load_and_get_mask loads and processes the mask again.
        void release_cached_mask();

        // Same processing as load_and_get_mask for an explicit mask file, without caching.
        Tensor load_mask_file(const std::filesystem::path& path, int resize_factor, int max_width,
                              bool invert_mask, float mask_threshold, bool binarize, bool apply_undistortion,
                              MaskSampling sampling = MaskSampling::Continuous) const;

        // Load depth map from disk, convert to [H,W] float32 [0,1], and return it (cached)
        Tensor load_and_get_depth(int resize_factor = -1, int max_width = 0);
        // Read without publishing into the training cache.
        Tensor read_depth_prior(int resize_factor = -1, int max_width = 0) const;

        // Dataset-level normal-prior decode settings resolved by the trainer's
        // startup probe. Must be consistent across calls (the cache stores the
        // converted map).
        struct NormalPriorDecode {
            bool srgb = false;    // invert the sRGB display transform before decode
            bool flip_yz = false; // OpenGL -> OpenCV camera convention
            bool world_space = false;
            // Prior-world -> reconstruction-world rotation (row-major); the
            // camera's world-to-camera rotation is applied on top.
            std::array<float, 9> world_rotation{1.f, 0.f, 0.f, 0.f, 1.f, 0.f, 0.f, 0.f, 1.f};
            bool operator==(const NormalPriorDecode&) const = default;
        };

        struct NormalPriorCacheKey {
            PriorCacheKey prior;
            bool apply_undistortion;
            NormalPriorDecode decode;
            bool operator==(const NormalPriorCacheKey&) const = default;
        };

        // Load normal map from disk, decode unit normals as [3,H,W]
        // float32 in [-1,1] (file encoding v = n*0.5+0.5), and return it (cached).
        Tensor load_and_get_normal(int resize_factor, int max_width,
                                   const NormalPriorDecode& decode,
                                   bool apply_undistortion = true);
        // Read without publishing into the training cache.
        Tensor read_normal_prior(int resize_factor, int max_width,
                                 const NormalPriorDecode& decode,
                                 bool apply_undistortion = true) const;

        // Quantization step of the depth prior's file encoding in target units
        // (1/255 for 8-bit, 1/65535 for 16-bit, 0 for float). Header probe on
        // first call, cached.
        float depth_prior_quantization_step();

        void release_depth_cache();
        void release_normal_cache();

        // Attach an in-memory mask (skips file load). Expected (H,W) or
        // (1,H,W) at the image's on-disk resolution; dtype uint8 [0,255] or
        // float32 [0,1]. Lazily processed on the next load_and_get_mask call.
        void set_mask_tensor(Tensor mask);

        // Load image from disk just to populate _image_width/_image_height
        void load_image_size(int resize_factor = -1, int max_width = 0);
        bool image_size_loaded() const noexcept { return _image_size_loaded; }

        // Get number of bytes in the image file
        size_t get_num_bytes_from_file(int resize_factor = -1, int max_width = 0) const;
        size_t get_num_bytes_from_file() const;

        // Accessors - now return const references to avoid copies
        const Tensor& world_view_transform() const {
            return _world_view_transform;
        }
        const Tensor& cam_position() const {
            return _cam_position;
        }

        // Direct GPU pointer access (tensors are already contiguous on CUDA)
        const float* world_view_transform_ptr() const {
            return _world_view_transform.ptr<float>();
        }
        const float* cam_position_ptr() const {
            return _cam_position.ptr<float>();
        }

        // Rolling-shutter state relative to the mid-frame world-to-camera pose (R, T):
        //   T_start = start_rel * T_mid,  T_end = end_rel * T_mid
        // Keeping start_rel and end_rel fixed in camera axes preserves the shutter motion
        // symmetrically across set_pose(), set_device_pose(), and translate().
        struct RollingShutter {
            ShutterType type = ShutterType::GLOBAL;
            float readout_seconds = 0.0f;
            std::array<float, 3> omega_camera{0.0f, 0.0f, 0.0f};
            std::array<float, 3> velocity_camera{0.0f, 0.0f, 0.0f};
            std::array<float, 16> start_rel{1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1};
            std::array<float, 16> end_rel{1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1};
        };

        void set_rolling_shutter(ShutterType type,
                                 std::array<float, 3> omega_dt,
                                 std::array<float, 3> vel_dt,
                                 float readout_seconds = 0.0f,
                                 std::array<float, 3> omega_camera = {0.0f, 0.0f, 0.0f},
                                 std::array<float, 3> velocity_camera = {0.0f, 0.0f, 0.0f});
        void set_rolling_shutter_poses(ShutterType type,
                                       const std::array<float, 16>& w2c_start,
                                       const std::array<float, 16>& w2c_end,
                                       float readout_seconds = 0.0f,
                                       std::array<float, 3> omega_camera = {0.0f, 0.0f, 0.0f},
                                       std::array<float, 3> velocity_camera = {0.0f, 0.0f, 0.0f});
        void set_rolling_shutter_relative(const RollingShutter& rolling_shutter);
        void clear_rolling_shutter();

        [[nodiscard]] bool has_rolling_shutter() const noexcept {
            return _rolling_shutter.type != ShutterType::GLOBAL;
        }
        [[nodiscard]] ShutterType shutter_type() const noexcept { return _rolling_shutter.type; }
        [[nodiscard]] const RollingShutter& rolling_shutter() const noexcept { return _rolling_shutter; }
        [[nodiscard]] const Tensor& world_view_transform_start() const noexcept {
            return _world_view_transform_start;
        }
        [[nodiscard]] const Tensor& world_view_transform_end() const noexcept {
            return _world_view_transform_end;
        }
        [[nodiscard]] const float* world_view_transform_start_ptr() const noexcept {
            return has_rolling_shutter() && _world_view_transform_start.is_valid()
                       ? _world_view_transform_start.ptr<float>()
                       : nullptr;
        }
        [[nodiscard]] const float* world_view_transform_end_ptr() const noexcept {
            return has_rolling_shutter() && _world_view_transform_end.is_valid()
                       ? _world_view_transform_end.ptr<float>()
                       : nullptr;
        }

        const Tensor& R() const { return _R; }
        const Tensor& T() const { return _T; }

        Tensor K() const;

        std::tuple<float, float, float, float> get_intrinsics() const;

        int image_height() const noexcept { return _image_height; }
        int image_width() const noexcept { return _image_width; }
        void set_image_dimensions(int width, int height) noexcept {
            _image_width = width;
            _image_height = height;
            _image_size_loaded = true;
        }
        void restore_image_dimensions(int width, int height, bool size_loaded) noexcept {
            _image_width = width;
            _image_height = height;
            _image_size_loaded = size_loaded;
        }
        int camera_height() const noexcept { return _camera_height; }
        int camera_width() const noexcept { return _camera_width; }
        float focal_x() const noexcept {
            const std::lock_guard lock(_intrinsics_mutex);
            return _focal_x;
        }
        float focal_y() const noexcept {
            const std::lock_guard lock(_intrinsics_mutex);
            return _focal_y;
        }
        float center_x() const noexcept {
            const std::lock_guard lock(_intrinsics_mutex);
            return _center_x;
        }
        float center_y() const noexcept {
            const std::lock_guard lock(_intrinsics_mutex);
            return _center_y;
        }
        Tensor radial_distortion() const {
            const std::lock_guard lock(_intrinsics_mutex);
            return _radial_distortion;
        }
        Tensor tangential_distortion() const {
            const std::lock_guard lock(_intrinsics_mutex);
            return _tangential_distortion;
        }
        CameraModelType camera_model_type() const noexcept { return _camera_model_type; }
        const std::string& image_name() const noexcept { return _image_name; }
        // image_path(), is_undistort_prepared() and undistort_params() read without locking and serve the
        // thread that edits the scene. Other threads read the same state through source_state().
        const std::filesystem::path& image_path() const noexcept { return _image_path; }
        // Replace a preview source and its availability at once, at the same resolution and calibration.
        void set_image_source(std::filesystem::path path, bool has_image);

        // One consistent copy of the source files, pose and calibration. The generation changes with every
        // replacement of the image path, its availability or the undistortion.
        struct SourceState {
            std::uint64_t generation = 0;
            bool has_image = true;
            std::filesystem::path image_path;
            std::filesystem::path depth_path;
            std::filesystem::path normal_path;
            int camera_width = 0;
            int camera_height = 0;
            int source_image_width = 0;
            int source_image_height = 0;
            bool undistort_prepared = false;
            UndistortParams undistort_params{};
            Tensor R;
            Tensor T;
        };
        [[nodiscard]] SourceState source_state() const;
        void set_source_image_dimensions(int width, int height);
        std::filesystem::path mask_path() const;
        std::vector<std::filesystem::path> extra_mask_paths() const;
        std::vector<std::filesystem::path> all_mask_paths() const;
        std::filesystem::path depth_path() const;
        std::filesystem::path normal_path() const;
        void set_depth_path(std::filesystem::path path);
        void set_normal_path(std::filesystem::path path);
        // A project mask retains its cache-file lease independently of the document.
        void set_mask_path(std::filesystem::path path, std::optional<Uuid> asset_uuid = std::nullopt,
                           std::shared_ptr<const void> asset_owner = {});
        void set_extra_mask_paths(std::vector<std::filesystem::path> paths);
        std::optional<Uuid> mask_asset_uuid() const;
        std::shared_ptr<const void> mask_asset_owner() const;

        // Sparse SfM observations for this image (COLMAP 2D points with a 3D id).
        // Pixel coordinates are in the camera's native width/height at load
        // (images_N scale already applied). World xyz is reconstruction space
        // and follows Camera::translate.
        struct SfmObservation {
            float u = 0.0f;
            float v = 0.0f;
            float x = 0.0f;
            float y = 0.0f;
            float z = 0.0f;
        };

        // Convention of exported 2D sparse observations relative to rolling-shutter motion:
        // - Unknown: not declared by sidecar (legacy datasets).
        // - RawSensor: raw distorted/measured sensor pixels captured at row readout time.
        // - FrameCenterCompensated: 2D pixels shifted in-place to frame-center time (t=0).
        enum class SfmObservationConvention : std::uint8_t {
            Unknown = 0,
            RawSensor = 1,
            FrameCenterCompensated = 2,
        };

        // Observations stored in a project and decoded on first use.
        class SfmObservationSource {
        public:
            virtual ~SfmObservationSource() = default;
            [[nodiscard]] virtual const std::vector<SfmObservation>& observations(
                const Uuid& camera_node) const = 0;
        };

        void set_sfm_observations(std::vector<SfmObservation> observations) {
            _sfm_observations = std::move(observations);
            _sfm_observation_point3d_ids.clear();
            _sfm_observation_source.reset();
        }
        void set_sfm_observations(std::vector<SfmObservation> observations,
                                  std::vector<std::int64_t> point3d_ids) {
            _sfm_observations = std::move(observations);
            _sfm_observation_point3d_ids = std::move(point3d_ids);
            _sfm_observation_source.reset();
        }
        void set_sfm_observation_source(std::shared_ptr<const SfmObservationSource> source,
                                        const Uuid& camera_node, std::size_t count) {
            _sfm_observations.clear();
            _sfm_observation_point3d_ids.clear();
            _sfm_observation_source = std::move(source);
            _sfm_observation_node = camera_node;
            _sfm_observation_count = count;
        }
        [[nodiscard]] const std::vector<SfmObservation>& sfm_observations() const {
            return _sfm_observation_source ? _sfm_observation_source->observations(_sfm_observation_node)
                                           : _sfm_observations;
        }
        [[nodiscard]] const std::vector<std::int64_t>& sfm_observation_point3d_ids() const noexcept {
            return _sfm_observation_point3d_ids;
        }
        [[nodiscard]] std::size_t sfm_observation_count() const noexcept {
            return _sfm_observation_source ? _sfm_observation_count : _sfm_observations.size();
        }
        [[nodiscard]] const SfmObservationSource* sfm_observation_source() const noexcept {
            return _sfm_observation_source.get();
        }
        void set_sfm_observation_convention(SfmObservationConvention convention) noexcept {
            _sfm_observation_convention = convention;
        }
        [[nodiscard]] SfmObservationConvention sfm_observation_convention() const noexcept {
            return _sfm_observation_convention;
        }

        // Rewrites image/mask/depth/normal paths that live under old_root to the same
        // relative location under new_root. Paths outside old_root are left unchanged.
        // In-memory masks do not originate from _mask_path. Rebased priors are reloaded
        // because the new root may contain different files.
        void rebase_asset_paths(const std::filesystem::path& old_root,
                                const std::filesystem::path& new_root);
        bool has_in_memory_mask() const;
        Tensor raw_mask_tensor() const;
        std::uint64_t mask_revision() const;
        static std::uint64_t global_mask_revision() noexcept {
            return _global_mask_revision.load(std::memory_order_acquire);
        }
        bool has_mask() const;
        bool has_depth() const;
        bool has_normal() const;
        // A prior file's size as the dataset loader read it at admission; 0 x 0 when
        // unknown. Changing the file's path forgets it.
        struct PriorSize {
            int width = 0;
            int height = 0;
        };
        PriorSize depth_prior_size() const;
        PriorSize normal_prior_size() const;
        void set_prior_sizes(PriorSize depth, PriorSize normal);
        bool has_alpha() const noexcept { return _has_alpha; }
        void set_has_alpha(bool v) noexcept { _has_alpha = v; }
        // Set at dataset load when the bound image file is absent. Independent of
        // scene-graph training_enabled (user disable). Dummy/test cameras keep the
        // default true even if image_path does not exist.
        bool has_image() const;
        void set_has_image(bool has_image);
        CameraSplit split() const noexcept { return _split; }
        void set_split(const CameraSplit split) noexcept {
            assert((split == CameraSplit::Train || split == CameraSplit::Eval) && "Camera split must be Train or Eval");
            _split = split;
        }
        int uid() const noexcept { return _uid; }
        int camera_id() const noexcept { return _camera_id; }
        std::optional<double> capture_seconds() const noexcept { return _capture_seconds; }
        void set_capture_seconds(std::optional<double> seconds) noexcept { _capture_seconds = seconds; }
        // The scene camera a pinhole view is cut from; any other camera is its own photograph.
        int photograph_uid() const noexcept { return _photograph_uid.value_or(_uid); }

        float FoVx() const noexcept {
            const std::lock_guard lock(_intrinsics_mutex);
            return _FoVx;
        }
        float FoVy() const noexcept {
            const std::lock_guard lock(_intrinsics_mutex);
            return _FoVy;
        }

        // Translate the camera by trans in world space (cam_pos += trans, T updated accordingly)
        void translate(const Tensor& trans);

        // Moves the camera to the world-to-camera pose [R | T] (R 3x3, T 3), finished on `stream` when this returns.
        // The device transform and position are rewritten in place, so their device pointers stay valid.
        void set_pose(const Tensor& R, const Tensor& T, cudaStream_t stream);
        void set_pose(const Tensor& R, const Tensor& T, cudaStream_t stream, const float* shared_centre);
        // Updates the shared physical lens calibration (focal lengths, principal point, distortion)
        // in source-camera pixel coordinates and refreshes cached FoV scalars.
        void set_physical_intrinsics(float focal_x, float focal_y, float center_x, float center_y,
                                     const Tensor& radial_distortion, const Tensor& tangential_distortion);
        // Moves only the device transform (float [16], row-major) and position (float [3]), ordered on `stream`
        // without a host sync. R() and T() keep the previous pose until set_pose.
        void set_device_pose(const float* w2c, const float* cam_position, cudaStream_t stream);

        void precompute_undistortion(float blank_pixels = 0.0f);
        enum class UndistortDestination { Calibration,
                                          Explicit };

        // Install parameters computed for an equivalent camera record without
        // repeating the distortion solve or its device-to-host copies.
        // An explicit destination keeps its grid regardless of the source file resolution.
        void adopt_undistortion(const UndistortParams& params,
                                UndistortDestination destination = UndistortDestination::Calibration) noexcept;
        bool is_undistort_precomputed() const noexcept { return _undistort_precomputed; }
        void prepare_undistortion(float blank_pixels = 0.0f);
        bool is_undistort_prepared() const noexcept { return _undistort_prepared; }
        bool has_distortion() const noexcept;
        const UndistortParams& undistort_params() const noexcept { return _undistort_params; }

    private:
        // IDs
        float _FoVx = 0.f;
        float _FoVy = 0.f;
        friend class Scene;
        int _uid = -1;
        int _camera_id = 0;
        std::optional<int> _photograph_uid;
        std::optional<double> _capture_seconds;
        float _focal_x = 0.f;
        float _focal_y = 0.f;
        float _center_x = 0.f;
        float _center_y = 0.f;

        // redundancy with _world_view_transform, but save calculation and passing from GPU 2 CPU
        Tensor _R;
        Tensor _T;

        Tensor _radial_distortion;
        Tensor _tangential_distortion;
        CameraModelType _camera_model_type = CameraModelType::PINHOLE;

        // Image info
        std::string _image_name;
        std::filesystem::path _image_path;
        Tensor mask_prior(int resize_factor, int max_width, bool invert_mask, float mask_threshold,
                          bool binarize, bool apply_undistortion, MaskSampling sampling, bool publish);
        Tensor read_mask_image(const std::filesystem::path& path, int resize_factor, int max_width,
                               bool invert_mask, bool apply_undistortion, MaskSampling sampling,
                               const SourceState& source, cudaStream_t stream) const;
        Tensor finish_mask(Tensor mask, int resize_factor, int max_width, bool invert_mask, float mask_threshold,
                           bool binarize, bool apply_undistortion, MaskSampling sampling,
                           const SourceState& source, cudaStream_t stream) const;
        [[nodiscard]] SourceState source_state_locked() const;
        [[nodiscard]] cudaStream_t camera_stream() const;
        // A publishing read fills the training cache; any other read leaves it untouched.
        Tensor depth_prior(int resize_factor, int max_width, bool publish) const;
        Tensor normal_prior(int resize_factor, int max_width, const NormalPriorDecode& decode,
                            bool apply_undistortion, bool publish) const;
        std::filesystem::path _mask_path;
        std::vector<std::filesystem::path> _extra_mask_paths;
        std::filesystem::path _depth_path;
        std::filesystem::path _normal_path;
        PriorSize _depth_prior_size;
        PriorSize _normal_prior_size;
        bool _has_alpha = false;
        bool _has_image = true;
        CameraSplit _split = CameraSplit::Train;
        int _camera_width = 0;
        int _camera_height = 0;
        int _image_width = 0;
        int _image_height = 0;
        bool _image_size_loaded = false;
        int _source_image_width = 0;
        int _source_image_height = 0;

        // GPU tensors (computed on demand)
        Tensor _world_view_transform;
        Tensor _cam_position;
        RollingShutter _rolling_shutter;
        Tensor _rs_start_rel;               // [4, 4] CUDA when rolling shutter active, empty otherwise
        Tensor _rs_end_rel;                 // [4, 4] CUDA when rolling shutter active, empty otherwise
        Tensor _world_view_transform_start; // [1, 4, 4] CUDA when rolling shutter active, empty otherwise
        Tensor _world_view_transform_end;   // [1, 4, 4] CUDA when rolling shutter active, empty otherwise

        void sync_rolling_shutter_transforms_from_host(const std::array<float, 16>& mid_w2c,
                                                       cudaStream_t stream, bool sync_stream);

        // Training's loaders, the evaluation, pose refinement and the application load and replace one camera's
        // mask from several threads; this guards every mask field below and _mask_path.
        mutable std::mutex _mask_mutex;
        // Mask caching (processed mask stored on GPU). Keyed on the processing
        // arguments: a binarized 0.5 load must not poison a later SegmentAndIgnore
        // keep-band load (or the reverse).
        Tensor _cached_mask;
        bool _mask_loaded = false;
        int _cached_mask_resize_factor = 0;
        int _cached_mask_max_width = 0;
        bool _cached_mask_invert = false;
        float _cached_mask_threshold = 0.5f;
        bool _cached_mask_binarize = true;
        bool _cached_mask_was_undistorted = false;
        MaskSampling _cached_mask_sampling = MaskSampling::Continuous;
        struct MaskFileStamp {
            std::uintmax_t size = 0;
            std::int64_t mtime_ticks = 0;
            bool operator==(const MaskFileStamp&) const = default;
        };
        std::optional<MaskFileStamp> _cached_primary_mask_stamp;
        std::vector<MaskFileStamp> _cached_extra_mask_stamps;
        // Raw, pre-supplied in-memory mask (used by direct-scene plugins) —
        // takes precedence over _mask_path when set. Processed on first use.
        Tensor _in_memory_mask_raw;
        std::uint64_t _mask_revision = 0;
        static inline std::atomic<std::uint64_t> _global_mask_revision{0};
        std::optional<Uuid> _mask_asset_uuid;
        std::shared_ptr<const void> _mask_asset_owner;

        // Guards the source state (image path, calibration, undistortion, pose, prior paths) and the prior
        // caches shared by training, loading and preview threads.
        mutable std::mutex _prior_mutex;
        // Leaf lock protecting scalar intrinsics and distortion tensor handles across concurrent readers
        // (Python bindings, copies, rasterization) and physical lens calibration updates.
        mutable std::mutex _intrinsics_mutex;
        std::uint64_t _source_generation = 0;

        // A load started before the last invalidation does not publish its result.
        template <typename Key>
        struct PriorCache {
            Tensor tensor;
            std::optional<Key> key;
            std::uint64_t generation = 0;
            void clear() {
                tensor = Tensor();
                key.reset();
            }
            void invalidate() {
                clear();
                ++generation;
            }
        };
        // Processed depth and decoded camera-space normals stored on GPU.
        mutable PriorCache<PriorCacheKey> _depth_cache;
        float _depth_quantization_step = -1.0f;
        mutable PriorCache<NormalPriorCacheKey> _normal_cache;

        // Undistortion state
        bool _undistort_precomputed = false;
        bool _undistort_prepared = false;
        UndistortDestination _undistort_destination = UndistortDestination::Calibration;
        UndistortParams _undistort_params{};

        // CUDA stream for async operations.
        mutable std::mutex _stream_mutex;
        mutable cudaStream_t _stream = nullptr;

        std::vector<SfmObservation> _sfm_observations;
        std::vector<std::int64_t> _sfm_observation_point3d_ids;
        std::shared_ptr<const SfmObservationSource> _sfm_observation_source;
        Uuid _sfm_observation_node{};
        std::size_t _sfm_observation_count = 0;
        SfmObservationConvention _sfm_observation_convention = SfmObservationConvention::Unknown;
    };
    inline float focal2fov(float focal, int pixels) {
        return 2.0f * std::atan(pixels / (2.0f * focal));
    }

    inline float fov2focal(float fov, int pixels) {
        float tan_fov = std::tan(fov * 0.5f);
        return pixels / (2.0f * tan_fov);
    }

} // namespace lfs::core
