/* SPDX-FileCopyrightText: 2025 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "fast_rasterizer_cuda.hpp"
#include "core/cuda/memory_arena.hpp"
#include "core/logger.hpp"
#include "core/native_fs.hpp"
#include "core/path_utils.hpp"
#include "core/sh_layout.hpp"
#include "core/sh_value_quant.hpp"
#include "core/splat_exportable_storage.hpp"
#include "core/tensor.hpp"
#include "core/tensor_cuda_interop.hpp"
#include "diagnostics/vram_profiler.hpp"
#include "lens_domain.hpp"
#include "lfs/training/ops/fast_cuda.hpp"
#include "lfs/training/perf_bench.hpp"
#include "lfs/training/sh_value_storage.hpp"
#include "lfs/training/vram_ledger.hpp"
#include "pop_scores_cuda.hpp"
#include "training/kernels/background_sh.hpp"
#include "training/kernels/densification_rows.hpp"
#include <algorithm>
#include <bit>
#include <cassert>
#include <chrono>
#include <cmath>
#include <ctime>
#include <filesystem>
#include <format>
#include <fstream>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace lfs::training {
    // Forward pass context - holds intermediate buffers needed for backward
    struct CudaFastFrame {
        CudaFastFrame() = default;
        ~CudaFastFrame() {
            release_forward_context();
        }

        CudaFastFrame(const CudaFastFrame&) = delete;
        CudaFastFrame& operator=(const CudaFastFrame&) = delete;

        CudaFastFrame(CudaFastFrame&& other) noexcept {
            move_from(std::move(other));
        }

        CudaFastFrame& operator=(CudaFastFrame&& other) noexcept {
            if (this != &other) {
                release_forward_context();
                move_from(std::move(other));
            }
            return *this;
        }

        lfs::core::Tensor image;
        lfs::core::Tensor alpha;
        lfs::core::Tensor depth;    // Empty unless rendered
        lfs::core::Tensor bg_color; // Saved for alpha gradient computation

        // Gaussian parameters (saved to avoid re-fetching in backward)
        lfs::core::Tensor means;
        lfs::core::Tensor raw_scales;
        lfs::core::Tensor raw_rotations;
        lfs::core::Tensor raw_opacities;
        lfs::core::Tensor shN;

        const float* w2c_ptr = nullptr;
        const float* cam_position_ptr = nullptr;

        // Forward context (contains buffer pointers, frame_id, etc.)
        fast_lfs::rasterization::ForwardContext forward_ctx = {};
        // Last queue using the frame, retained beyond execution-scope lifetime.
        cudaStream_t completion_stream = nullptr;

        int active_sh_bases = 0;
        int width = 0;
        int height = 0;
        float focal_x = 0.0f;
        float focal_y = 0.0f;
        float center_x = 0.0f;
        float center_y = 0.0f;
        bool mip_filter = false;

        // Background image for per-pixel blending (optional, empty = use bg_color)
        lfs::core::Tensor bg_image;
        // Q16 bounds handle captured with the forward. Empty unless that forward was Q16.
        lfs::core::Tensor sh_value_bounds;
        // The lens' active tiles, read by the forward and kept until the frame is over.
        kernels::CameraSupport camera_support{};

        void set_forward_context(fast_lfs::rasterization::ForwardContext ctx) noexcept {
            release_forward_context();
            forward_ctx = ctx;
            completion_stream = ctx.stream;
            owns_forward_context_ = ctx.success;
        }

        void release_forward_context() noexcept {
            if (!owns_forward_context_) {
                camera_support = {};
                return;
            }
            owns_forward_context_ = false;
            fast_lfs::rasterization::release_forward_context(forward_ctx, completion_stream);
            forward_ctx = {};
            completion_stream = nullptr;
            camera_support = {};
        }

        void mark_forward_context_released() noexcept {
            owns_forward_context_ = false;
            forward_ctx = {};
            completion_stream = nullptr;
            camera_support = {};
        }

    private:
        bool owns_forward_context_ = false;

        void move_from(CudaFastFrame&& other) noexcept {
            image = std::move(other.image);
            alpha = std::move(other.alpha);
            depth = std::move(other.depth);
            bg_color = std::move(other.bg_color);
            means = std::move(other.means);
            raw_scales = std::move(other.raw_scales);
            raw_rotations = std::move(other.raw_rotations);
            raw_opacities = std::move(other.raw_opacities);
            shN = std::move(other.shN);
            w2c_ptr = std::exchange(other.w2c_ptr, nullptr);
            cam_position_ptr = std::exchange(other.cam_position_ptr, nullptr);
            forward_ctx = std::exchange(other.forward_ctx, {});
            completion_stream = std::exchange(other.completion_stream, nullptr);
            active_sh_bases = std::exchange(other.active_sh_bases, 0);
            width = std::exchange(other.width, 0);
            height = std::exchange(other.height, 0);
            focal_x = std::exchange(other.focal_x, 0.0f);
            focal_y = std::exchange(other.focal_y, 0.0f);
            center_x = std::exchange(other.center_x, 0.0f);
            center_y = std::exchange(other.center_y, 0.0f);
            mip_filter = std::exchange(other.mip_filter, false);
            bg_image = std::move(other.bg_image);
            sh_value_bounds = std::move(other.sh_value_bounds);
            camera_support = std::exchange(other.camera_support, {});
            owns_forward_context_ = std::exchange(other.owns_forward_context_, false);
        }
    };

    namespace {
        struct FastCaches {
            core::Tensor image;
            core::Tensor alpha;
            core::Tensor depth;
            core::Tensor normal;
            int width = -1;
            int height = -1;
        };

        struct CudaFastState : lfs::gpu_ops::BackendState {
            FastCaches caches;
            CudaFastFrame frame;
            // Arena use of the last successful backward.
            FastGSPhaseMemory phase_memory{};
            std::string message;
        };

        [[nodiscard]] CudaFastState& state_of(lfs::gpu_ops::FastSaved& saved) {
            if (!saved.backend) {
                throw std::logic_error("fast raster op called without a created state");
            }
            return static_cast<CudaFastState&>(*saved.backend);
        }

        [[nodiscard]] const CudaFastState* state_of(const lfs::gpu_ops::FastSaved& saved) {
            return static_cast<const CudaFastState*>(saved.backend.get());
        }

        [[nodiscard]] int checked_dim_to_int(size_t value, const char* name) {
            if (value > static_cast<size_t>(std::numeric_limits<int>::max())) {
                throw std::overflow_error(std::string(name) + " exceeds int range");
            }
            return static_cast<int>(value);
        }

        [[nodiscard]] bool has_background_image(const core::Tensor& bg_image) {
            return bg_image.is_valid() && !bg_image.is_empty();
        }

        // The rasterizer clips here. The ray-depth step stops at the far plane unless the caller sets a limit.
        constexpr float kNearPlane = 0.01f;
        constexpr float kFarPlane = 1e10f;

        [[nodiscard]] core::NativeLens native_lens(const lfs::gpu_ops::FastNativeLens& lens) {
            core::NativeLens native;
            native.kind = static_cast<core::ProjectionKind>(lens.kind);
            native.num_distortion = lens.num_distortion;
            std::copy(lens.distortion.begin(), lens.distortion.end(), std::begin(native.distortion));
            native.domain_limit = lens.domain_limit;
            native.has_prism_or_tangential = lens.has_prism_or_tangential;
            native.render_min_dx = lens.render_min_dx;
            native.render_max_dx = lens.render_max_dx;
            native.render_min_dy = lens.render_min_dy;
            native.render_max_dy = lens.render_max_dy;
            return native;
        }

        // The rays of the whole render through its lens. A thin prism lens packs more than k1..k4, and with zero
        // coefficients there both fisheye models are the same.
        [[nodiscard]] kernels::BackgroundShCamera support_camera(const core::NativeLens& lens,
                                                                 const lfs::gpu_ops::FastParams& params) {
            const auto model = lens.kind == core::ProjectionKind::DistortedPerspective ? core::CameraModelType::PINHOLE
                               : lens.has_prism_or_tangential                          ? core::CameraModelType::THIN_PRISM_FISHEYE
                                                                                       : core::CameraModelType::FISHEYE;
            kernels::BackgroundShCamera view{.fx = params.intrinsics.fx,
                                             .fy = params.intrinsics.fy,
                                             .cx = params.intrinsics.cx,
                                             .cy = params.intrinsics.cy,
                                             .width = params.full_image.w,
                                             .height = params.full_image.h,
                                             .model = static_cast<int>(model),
                                             .num_distortion = lens.num_distortion,
                                             .radial_limit = lens.domain_limit,
                                             .calibrated = true,
                                             .native_lens_domain = true};
            std::copy_n(lens.distortion, 12, view.distortion);
            return view;
        }

        // Whether every tile of the full frame sees the lens domain, so the rasterizer needs no per-tile test.
        using FullSupportCache = CalibrationCache<21, bool>;

        [[nodiscard]] FullSupportCache& full_support_cache() {
            static FullSupportCache cache;
            return cache;
        }

        // Every calibration input of cache_camera_support().
        [[nodiscard]] FullSupportCache::Key support_key(const kernels::BackgroundShCamera& view) {
            FullSupportCache::Key key{std::bit_cast<std::uint32_t>(view.fx), std::bit_cast<std::uint32_t>(view.fy),
                                      std::bit_cast<std::uint32_t>(view.cx), std::bit_cast<std::uint32_t>(view.cy),
                                      static_cast<std::uint32_t>(view.width), static_cast<std::uint32_t>(view.height),
                                      static_cast<std::uint32_t>(view.model),
                                      static_cast<std::uint32_t>(view.num_distortion),
                                      std::bit_cast<std::uint32_t>(view.radial_limit)};
            for (size_t i = 0; i < 12; ++i)
                key[9 + i] = std::bit_cast<std::uint32_t>(view.distortion[i]);
            return key;
        }

        // Reads the tile bitset back and waits for it. Empty when there is no bitset or the readback fails.
        [[nodiscard]] std::optional<bool> read_all_tiles_active(const std::uint32_t* active_tiles, const size_t n_tiles,
                                                                const cudaStream_t stream) {
            if (!active_tiles || n_tiles == 0)
                return std::nullopt;
            std::vector<std::uint32_t> words((n_tiles + 31) / 32);
            cudaError_t err = cudaMemcpyAsync(words.data(), active_tiles, words.size() * sizeof(std::uint32_t),
                                              cudaMemcpyDeviceToHost, stream);
            if (err == cudaSuccess)
                err = cudaStreamSynchronize(stream);
            if (err != cudaSuccess) {
                LOG_WARN("FastGS could not read back the lens support tiles, keeping the per-tile test: {}",
                         cudaGetErrorString(err));
                // The forward pass checks the last error and must not report this one as its own.
                (void)cudaGetLastError();
                return std::nullopt;
            }
            if (const auto rem = static_cast<unsigned>(n_tiles % 32); rem != 0)
                words.back() |= ~((1u << rem) - 1u);
            return std::all_of(words.begin(), words.end(), [](const std::uint32_t word) { return word == 0xffffffffu; });
        }

        // The tiles of this render that see the lens domain. No bitset when all do or the crop is not on the grid.
        [[nodiscard]] fast_lfs::rasterization::NativeLensTiles lens_tiles(
            const core::NativeLens& lens, const lfs::gpu_ops::FastParams& params, const int width, const int height,
            const cudaStream_t stream, kernels::CameraSupport& support) {
            const int full_width = params.full_image.w, full_height = params.full_image.h;
            if (lens.kind == core::ProjectionKind::Pinhole || params.tile_x % 16 != 0 || params.tile_y % 16 != 0 ||
                params.tile_x < 0 || params.tile_y < 0 || params.tile_x > full_width - width ||
                params.tile_y > full_height - height) {
                return {};
            }
            const auto view = support_camera(lens, params);
            const auto key = support_key(view);
            auto all_active = full_support_cache().find(key);
            if (all_active.value_or(false))
                return {};
            support = kernels::cache_camera_support(view, stream);
            const auto stride = static_cast<unsigned>((full_width + 15) / 16);
            if (!all_active.has_value()) {
                all_active = read_all_tiles_active(
                    support.active_tiles, static_cast<size_t>(stride) * static_cast<size_t>((full_height + 15) / 16), stream);
                if (all_active.has_value())
                    full_support_cache().store(key, *all_active);
            }
            if (all_active.value_or(false))
                return {};
            return {support.active_tiles, stride, static_cast<unsigned>(params.tile_x / 16),
                    static_cast<unsigned>(params.tile_y / 16)};
        }

        void require_rows(const core::Tensor& tensor, const core::DataType dtype, const size_t rows, const char* name) {
            if (tensor.is_valid() && (tensor.device() != core::Device::GPU || tensor.dtype() != dtype ||
                                      !tensor.is_contiguous() || tensor.numel() < rows))
                throw std::invalid_argument(std::format("FastGS {} must hold {} contiguous rows on the GPU", name, rows));
        }

        void require_weight(const float weight, const char* name) {
            if (!std::isfinite(weight) || weight < 0.0f)
                throw std::runtime_error(std::format("{} must be finite and nonnegative", name));
        }

        // Tensors are handles; an input handle still names writable storage.
        template <typename T>
        [[nodiscard]] T* data(const core::Tensor& tensor) {
            return tensor.is_valid() && tensor.numel() > 0 ? core::Tensor(tensor).ptr<T>() : nullptr;
        }

        [[nodiscard]] int rows_of(const core::Tensor& tensor) {
            return tensor.is_valid() ? checked_dim_to_int(tensor.numel(), "rows") : 0;
        }

    } // namespace

    /**
     * @brief Dumps all rasterizer input data when a crash occurs for debugging.
     *
     * Creates a directory in the CURRENT WORKING DIRECTORY with the format:
     *   crash_dump_YYYYMMDD_HHMMSS_MMM/
     *
     * Where YYYYMMDD_HHMMSS is the timestamp and MMM is milliseconds.
     *
     * The directory contains:
     *   - means.tensor         : float32 [N, 3] - Gaussian positions
     *   - raw_scales.tensor    : float32 [N, 3] - Raw scale parameters (pre-activation)
     *   - raw_rotations.tensor : float32 [N, 4] - Raw rotation quaternions (pre-normalization)
     *   - raw_opacities.tensor : float32 [N, 1] - Raw opacity values (pre-sigmoid)
     *   - sh0.tensor           : float32 [N, 3] - DC spherical harmonic coefficients
     *   - shN.tensor           : float32 [swizzled_floats] - vksplat swizzled higher-order SH
     *   - w2c.tensor           : float32 [1, 4, 4] - World-to-camera transformation matrix
     *   - cam_position.tensor  : float32 [3] - Camera position in world coordinates
     *   - params.json          : JSON file with scalar parameters and tensor shapes
     *
     * Tensor file format (.tensor):
     *   - Header: magic (4B) + version (4B) + dtype (1B) + device (1B) + rank (2B) + numel (8B)
     *   - Shape: rank * uint64 dimension values
     *   - Data: raw float32 values (always saved from CPU, regardless of original device)
     *
     * To reload tensors in code:
     *   auto tensor = lfs::core::load_tensor("crash_dump_.../means.tensor");
     *
     * @param error_msg The exception message that triggered the crash
     * @param means Gaussian positions tensor [N, 3]
     * @param raw_scales Raw scale parameters [N, 3]
     * @param raw_rotations Raw rotation quaternions [N, 4]
     * @param raw_opacities Raw opacity values [N, 1]
     * @param sh0 DC spherical harmonic coefficients [N, 3]
     * @param shN Higher-order SH coefficients in vksplat swizzled layout
     * @param w2c World-to-camera transform [1, 4, 4]
     * @param cam_position Camera position [3]
     * @param n_primitives Number of Gaussians
     * @param active_sh_bases Number of active SH bases: (sh_degree+1)^2
     * @param width Render width in pixels
     * @param height Render height in pixels
     * @param fx Focal length x
     * @param fy Focal length y
     * @param cx Principal point x (adjusted for tile offset)
     * @param cy Principal point y (adjusted for tile offset)
     * @param near_plane Near clipping plane
     * @param far_plane Far clipping plane
     */
    static void dump_crash_data(
        const std::string& error_msg,
        const core::Tensor& means,
        const core::Tensor& raw_scales,
        const core::Tensor& raw_rotations,
        const core::Tensor& raw_opacities,
        const core::Tensor& sh0,
        const core::Tensor& shN,
        const core::Tensor& w2c,
        const core::Tensor& cam_position,
        int n_primitives,
        int active_sh_bases,
        int width,
        int height,
        float fx,
        float fy,
        float cx,
        float cy,
        float near_plane,
        float far_plane) {

        // Create crash dump directory with timestamp in CURRENT WORKING DIRECTORY
        // Example: ./crash_dump_20251211_143052_847/
        auto now = std::chrono::system_clock::now();
        auto time_t_val = std::chrono::system_clock::to_time_t(now);
        auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                      now.time_since_epoch()) %
                  1000;

        std::tm tm{};
#ifdef _WIN32
        localtime_s(&tm, &time_t_val);
#else
        localtime_r(&time_t_val, &tm);
#endif
        char time_buf[64];
        std::strftime(time_buf, sizeof(time_buf), "%Y%m%d_%H%M%S", &tm);

        // Directory path is relative to cwd, e.g. "./crash_dump_20251211_143052_847"
        std::string dump_dir = std::string("crash_dump_") + time_buf + "_" + std::to_string(ms.count());
        lfs::core::native_fs::create_directories(dump_dir);

        // Log absolute path for easier debugging
        auto abs_path = std::filesystem::absolute(dump_dir);

        LOG_ERROR("Rasterizer crash! Dumping data to: {}", lfs::core::path_to_utf8(abs_path));
        LOG_ERROR("Error: {}", error_msg);

        try {
            // Dump tensors as binary .tensor files
            // Each file contains: header + shape dims + raw float32 data
            // Tensors are copied to CPU before saving if they're on GPU
            if (means.is_valid())
                core::save_tensor(means, dump_dir + "/means.tensor"); // [N, 3]
            if (raw_scales.is_valid())
                core::save_tensor(raw_scales, dump_dir + "/raw_scales.tensor"); // [N, 3]
            if (raw_rotations.is_valid())
                core::save_tensor(raw_rotations, dump_dir + "/raw_rotations.tensor"); // [N, 4]
            if (raw_opacities.is_valid())
                core::save_tensor(raw_opacities, dump_dir + "/raw_opacities.tensor"); // [N, 1]
            if (sh0.is_valid())
                core::save_tensor(sh0, dump_dir + "/sh0.tensor"); // [N, 3]
            if (shN.is_valid())
                core::save_tensor(shN, dump_dir + "/shN.tensor"); // swizzled shN
            if (w2c.is_valid())
                core::save_tensor(w2c, dump_dir + "/w2c.tensor"); // [1, 4, 4]
            if (cam_position.is_valid())
                core::save_tensor(cam_position, dump_dir + "/cam_position.tensor"); // [3]

            // Dump scalar parameters to params.json
            // This is a human-readable JSON file containing:
            // - error: The exception message
            // - n_primitives: Number of Gaussians (N)
            // - active_sh_bases: (sh_degree+1)^2, e.g., 1 for degree 0, 4 for degree 1
            // - shN_layout: storage layout of the dumped higher-order SH tensor
            // - width, height: Render dimensions in pixels
            // - fx, fy, cx, cy: Camera intrinsics
            // - near_plane, far_plane: Clipping planes
            // - *_shape: Shape of each tensor for verification
            std::ofstream params_file;
            if (lfs::core::open_file_for_write(std::filesystem::path(dump_dir) / "params.json",
                                               std::ios::out | std::ios::binary, params_file)) {
                params_file << "{\n";
                params_file << "  \"error\": \"" << error_msg << "\",\n";
                params_file << "  \"n_primitives\": " << n_primitives << ",\n";
                params_file << "  \"active_sh_bases\": " << active_sh_bases << ",\n";
                params_file << "  \"shN_layout\": \"swizzled-sh-reorder-32\",\n";
                params_file << "  \"width\": " << width << ",\n";
                params_file << "  \"height\": " << height << ",\n";
                params_file << "  \"fx\": " << fx << ",\n";
                params_file << "  \"fy\": " << fy << ",\n";
                params_file << "  \"cx\": " << cx << ",\n";
                params_file << "  \"cy\": " << cy << ",\n";
                params_file << "  \"near_plane\": " << near_plane << ",\n";
                params_file << "  \"far_plane\": " << far_plane << ",\n";
                params_file << "  \"means_shape\": [" << means.shape()[0];
                for (size_t i = 1; i < means.ndim(); ++i)
                    params_file << ", " << means.shape()[i];
                params_file << "],\n";
                params_file << "  \"raw_scales_shape\": [" << raw_scales.shape()[0];
                for (size_t i = 1; i < raw_scales.ndim(); ++i)
                    params_file << ", " << raw_scales.shape()[i];
                params_file << "],\n";
                params_file << "  \"raw_rotations_shape\": [" << raw_rotations.shape()[0];
                for (size_t i = 1; i < raw_rotations.ndim(); ++i)
                    params_file << ", " << raw_rotations.shape()[i];
                params_file << "],\n";
                params_file << "  \"raw_opacities_shape\": [" << raw_opacities.shape()[0];
                for (size_t i = 1; i < raw_opacities.ndim(); ++i)
                    params_file << ", " << raw_opacities.shape()[i];
                params_file << "],\n";
                params_file << "  \"sh0_shape\": [" << sh0.shape()[0];
                for (size_t i = 1; i < sh0.ndim(); ++i)
                    params_file << ", " << sh0.shape()[i];
                params_file << "],\n";
                params_file << "  \"shN_shape\": [" << shN.shape()[0];
                for (size_t i = 1; i < shN.ndim(); ++i)
                    params_file << ", " << shN.shape()[i];
                params_file << "],\n";
                // shN is stored in compact vksplat float4-packed swizzled layout
                // (ceil(N/32) * active_slots * 32 * 4 floats). Crash-dump consumers should
                // deswizzle via shAt(p, k) (returns a float4-slot index; multiply by 4 for the
                // float offset) before interpreting as canonical [N, K, 3].
                params_file << "  \"shN_layout\": \"swizzled-sh-reorder-32\"\n";
                params_file << "}\n";
            }

            LOG_ERROR("Crash dump complete: {}", lfs::core::path_to_utf8(abs_path));
        } catch (const std::exception& dump_error) {
            LOG_ERROR("Failed to create crash dump: {}", dump_error.what());
        }
    }

    [[nodiscard]] int degree_from_layout_bases(const uint32_t layout_bases) {
        if (layout_bases >= 16) {
            return 3;
        }
        if (layout_bases >= 9) {
            return 2;
        }
        if (layout_bases >= 4) {
            return 1;
        }
        return 0;
    }

    [[nodiscard]] lfs::gpu_ops::RasterResult raster_fail(
        std::string& slot, const lfs::gpu_ops::RasterResult::Code code, std::string text) {
        slot = std::move(text);
        return {.code = code, .has_work = false, .message = slot};
    }

    lfs::gpu_ops::RasterResult fast_ops_forward(
        lfs::gpu_ops::FastSaved& saved,
        const lfs::gpu_ops::SplatInputs& splats,
        const lfs::gpu_ops::Tensor& view,
        const lfs::gpu_ops::Tensor& camera_position,
        const lfs::gpu_ops::Tensor& bg_color,
        const lfs::gpu_ops::Tensor& bg_image,
        const lfs::gpu_ops::FastParams& params,
        const lfs::gpu_ops::RenderOutputs& outputs,
        lfs::gpu_ops::Tensor& max_screen_share) {
        auto& state = state_of(saved);
        FastCaches& caches = state.caches;
        const auto& means = splats.means;
        const auto& raw_scales = splats.raw_scales;
        const auto& raw_rotations = splats.raw_rotations;
        const auto& raw_opacities = splats.raw_opacities;
        const auto& sh0 = splats.sh0;
        const auto& shN = splats.shN;
        const auto& sh_bounds = splats.sh_value_bounds;

        const int full_width = params.full_image.w;
        const int full_height = params.full_image.h;
        const int width = (params.tile_w > 0) ? params.tile_w : full_width;
        const int height = (params.tile_h > 0) ? params.tile_h : full_height;
        const float fx = params.intrinsics.fx;
        const float fy = params.intrinsics.fy;
        const float cx_adjusted = params.intrinsics.cx - static_cast<float>(params.tile_x);
        const float cy_adjusted = params.intrinsics.cy - static_cast<float>(params.tile_y);
        const int active_sh_bases = static_cast<int>(params.sh.active_bases);
        const int sh_layout_bases = static_cast<int>(params.sh.layout_bases);
        const bool mip_filter = params.mip_filter;
        const bool render_normal = params.render_normal;
        const bool render_depth = params.render_depth;
        constexpr float near_plane = kNearPlane;
        constexpr float far_plane = kFarPlane;
        const core::NativeLens lens = params.lens ? native_lens(*params.lens) : core::NativeLens{};

        const int n_primitives = checked_dim_to_int(means.shape()[0], "n_primitives");
        if (n_primitives == 0) {
            return raster_fail(state.message, lfs::gpu_ops::RasterResult::Code::Failed,
                               "n_primitives is 0 - model has no gaussians");
        }

        for (const auto* input : std::initializer_list<const core::Tensor*>{
                 &means, &raw_scales, &raw_rotations, &raw_opacities, &sh0, &shN,
                 &bg_color, &bg_image, &view, &camera_position}) {
            if (input->is_valid())
                input->sync_to_stream(lfs::core::getCurrentCUDAStream());
        }
        const float* w2c_ptr = view.ptr<float>();
        const float* cam_position_ptr = camera_position.ptr<float>();
        // Pre-allocate output tensors (reused across iterations)
        auto& image = caches.image;
        auto& alpha = caches.alpha;
        auto& depth = caches.depth;
        auto& normal = caches.normal;
        auto& last_width = caches.width;
        auto& last_height = caches.height;

        const cudaStream_t raster_stream = lfs::core::getCurrentCUDAStream();

        // Reallocate when either the shape or owning stream changes. Calling
        // Tensor::set_stream on a cache backed by a destroyed stream would try
        // to bridge from that dead handle before re-homing it.
        if (!image.is_valid() || !alpha.is_valid() ||
            last_width != width || last_height != height ||
            image.stream() != raster_stream || alpha.stream() != raster_stream) {
            image = core::Tensor::empty_exact({3, static_cast<size_t>(height), static_cast<size_t>(width)});
            alpha = core::Tensor::empty_exact({1, static_cast<size_t>(height), static_cast<size_t>(width)});
            depth = core::Tensor();
            normal = core::Tensor();
            if (image.stream() != raster_stream)
                image.set_stream(raster_stream);
            if (alpha.stream() != raster_stream)
                alpha.set_stream(raster_stream);
            last_width = width;
            last_height = height;
        }
        if (!render_depth) {
            depth = core::Tensor();
        } else if (!depth.is_valid() || depth.stream() != raster_stream) {
            depth = core::Tensor::empty_exact({1, static_cast<size_t>(height), static_cast<size_t>(width)});
            if (depth.stream() != raster_stream)
                depth.set_stream(raster_stream);
        }
        if (!render_normal) {
            // Normal supervision can end long before the run does.
            normal = core::Tensor();
        } else if (!normal.is_valid() ||
                   normal.shape() != core::TensorShape({3, static_cast<size_t>(height), static_cast<size_t>(width)}) ||
                   normal.stream() != raster_stream) {
            normal = core::Tensor::empty_exact({3, static_cast<size_t>(height), static_cast<size_t>(width)});
            if (normal.stream() != raster_stream)
                normal.set_stream(raster_stream);
        }

        if (max_screen_share.is_valid())
            max_screen_share.set_stream(raster_stream);

        // Call forward_raw with raw pointers (no PyTorch wrappers)
        // Use adjusted cx/cy for tile rendering
        fast_lfs::rasterization::ForwardContext forward_ctx;
        kernels::CameraSupport support;
        try {
            const float* bg_image_ptr =
                has_background_image(bg_image) ? bg_image.ptr<float>() : nullptr;
            const float* bg_color_ptr =
                bg_image_ptr != nullptr
                    ? nullptr
                    : (bg_color.is_valid() && bg_color.numel() >= 3 ? bg_color.ptr<float>() : nullptr);
            // q16: Float16 codes + bounds. IEEE f16 float4-swizzle: Float16 without
            // bounds (exportable GUI). fp32: Float32 float4-swizzle.
            // Generation-checked fetch: never pass a baked exportable pointer that
            // survived a capacity grow.
            const bool shN_q16 = params.sh.storage == lfs::gpu_ops::ShStorage::Q16;
            const bool shN_f16 = params.sh.storage == lfs::gpu_ops::ShStorage::IeeeFloat16;
            const float* shN_ptr = nullptr;
            const float* shN_bounds_ptr = nullptr;
            unsigned shN_n_cells = 0u;
            if (shN_q16) {
                shN_ptr = static_cast<const float*>(lfs::core::resolve_exportable_device_ptr(shN));
                if (sh_bounds.is_valid() && sh_bounds.numel() > 0) {
                    shN_bounds_ptr = static_cast<const float*>(
                        lfs::core::resolve_exportable_device_ptr(sh_bounds));
                }
                shN_n_cells = lfs::core::sh_value_quant::n_value_cells_per_prim(
                    lfs::core::sh_rest_coefficients_for_degree(
                        degree_from_layout_bases(params.sh.layout_bases)));
            } else if (shN_f16) {
                shN_ptr = static_cast<const float*>(lfs::core::resolve_exportable_device_ptr(shN));
            } else {
                shN_ptr = shN.ptr<float>();
            }
            const unsigned shN_bits = (shN_q16 || shN_f16) ? 16u : 0u;
            const auto tiles = lens_tiles(lens, params, width, height, raster_stream, support);
            forward_ctx = fast_lfs::rasterization::forward_raw(
                means.ptr<float>(),
                raw_scales.ptr<float>(),
                raw_rotations.ptr<float>(),
                raw_opacities.ptr<float>(),
                sh0.ptr<float>(),
                shN_ptr,
                w2c_ptr,
                cam_position_ptr,
                image.ptr<float>(),
                alpha.ptr<float>(),
                render_depth ? depth.ptr<float>() : nullptr,
                render_normal ? normal.ptr<float>() : nullptr,
                bg_color_ptr,
                bg_image_ptr,
                n_primitives,
                active_sh_bases,
                sh_layout_bases,
                width,
                height,
                fx,
                fy,
                cx_adjusted, // Use adjusted cx for tile offset
                cy_adjusted, // Use adjusted cy for tile offset
                near_plane,
                far_plane,
                mip_filter,
                raster_stream,
                shN_bounds_ptr,
                shN_n_cells,
                shN_bits,
                (max_screen_share.is_valid() &&
                 max_screen_share.ndim() == 1 &&
                 max_screen_share.numel() >= static_cast<size_t>(n_primitives))
                    ? max_screen_share.ptr<float>()
                    : nullptr,
                params.dilation_scale,
                params.surface_depth,
                params.radial_sort,
                lens,
                tiles,
                params.reserve_sky_nullspace,
                params.reserve_edge_scores);
        } catch (const std::exception& e) {
            // Dump all input data for debugging
            dump_crash_data(
                e.what(),
                means,
                raw_scales,
                raw_rotations,
                raw_opacities,
                sh0,
                shN,
                view,
                camera_position,
                n_primitives,
                active_sh_bases,
                width,
                height,
                fx,
                fy,
                cx_adjusted,
                cy_adjusted,
                near_plane,
                far_plane);
            throw; // Re-throw after dumping
        } catch (...) {
            // Handle non-std::exception crashes
            dump_crash_data(
                "Unknown exception (not std::exception)",
                means,
                raw_scales,
                raw_rotations,
                raw_opacities,
                sh0,
                shN,
                view,
                camera_position,
                n_primitives,
                active_sh_bases,
                width,
                height,
                fx,
                fy,
                cx_adjusted,
                cy_adjusted,
                near_plane,
                far_plane);
            throw; // Re-throw after dumping
        }

        if (!forward_ctx.success) {
            const std::string message = forward_ctx.error_message
                                            ? forward_ctx.error_message
                                            : "unknown forward failure";
            // instance-count overflow is a bad frame, not a run-killer.
            // FailedPrecondition → trainer skips the step and continues.
            if (forward_ctx.instance_count_overflow) {
                return raster_fail(state.message, lfs::gpu_ops::RasterResult::Code::InstanceOverflow,
                                   message);
            }
            return raster_fail(
                state.message,
                forward_ctx.resource_exhausted ? lfs::gpu_ops::RasterResult::Code::ResourceExhausted
                                               : lfs::gpu_ops::RasterResult::Code::Failed,
                message);
        }

        // Take ownership before any post-forward tensor work so exceptions cannot leave
        // the arena frame active.
        CudaFastFrame ctx;
        ctx.set_forward_context(forward_ctx);
        ctx.camera_support = std::move(support);

        // Prepare context for backward
        ctx.image = image;
        ctx.alpha = alpha;
        ctx.depth = depth;
        ctx.bg_color = bg_color; // Save bg_color for alpha gradient
        ctx.bg_image = bg_image; // Save bg_image for alpha gradient

        // Save parameters (avoid re-fetching in backward)
        ctx.means = means;
        ctx.raw_scales = raw_scales;
        ctx.raw_rotations = raw_rotations;
        ctx.raw_opacities = raw_opacities;
        ctx.shN = shN;
        ctx.sh_value_bounds = sh_bounds;

        // Store camera pointers directly (tensors are managed by camera, already contiguous)
        ctx.w2c_ptr = w2c_ptr;
        ctx.cam_position_ptr = cam_position_ptr;

        ctx.active_sh_bases = active_sh_bases;
        ctx.width = width;
        ctx.height = height;
        ctx.focal_x = fx;
        ctx.focal_y = fy;
        ctx.center_x = cx_adjusted; // Store adjusted cx for backward
        ctx.center_y = cy_adjusted; // Store adjusted cy for backward
        ctx.mip_filter = mip_filter;

        outputs.image = image;
        outputs.alpha = alpha;
        outputs.depth = render_depth ? depth : core::Tensor{};
        outputs.normal = render_normal ? normal : core::Tensor{};
        state.phase_memory = fast_lfs::rasterization::phase_memory(ctx.forward_ctx);
        state.phase_memory.rows = static_cast<size_t>(n_primitives);
        state.frame = std::move(ctx);
        return {
            .code = lfs::gpu_ops::RasterResult::Code::Success,
            .has_work = state.frame.forward_ctx.n_instances > 0,
            .message = {},
        };
    }

    namespace {

        using TensorList = std::vector<const core::Tensor*>;

        TensorList bound(const std::initializer_list<const core::Tensor*> tensors) {
            TensorList list;
            for (const auto* tensor : tensors)
                if (tensor->is_valid())
                    list.push_back(tensor);
            return list;
        }

        TensorList fast_adam_inputs(const lfs::gpu_ops::BackwardAdam& adam) {
            return bound({&adam.mean_step_far_mask, &adam.splat_zones, &adam.fold.frozen, &adam.noise.visibility,
                          &adam.noise.frozen, &adam.clamp.deleted, &adam.clamp.skip, &adam.clamp.flat_skip,
                          &adam.sky.exclude, &adam.sky.render_mask, &adam.sky.backward_mask, &adam.sky.sh, &adam.sky.alpha,
                          &adam.coherence.lidar_depth, &adam.coherence.line_of_sight_block, &adam.coherence.solid_depth,
                          &adam.coherence.band_depth, &adam.coherence.valid_pixels, &adam.coherence.band_splats,
                          &adam.coherence.votes_foreground, &adam.coherence.votes_sky});
        }

        TensorList fast_adam_outputs(const lfs::gpu_ops::BackwardAdam& adam) {
            return bound({&adam.rendered_count, &adam.erank_reg_loss, &adam.dc_reg_loss, &adam.sh_rest_reg_loss,
                          &adam.scale_reg_loss, &adam.opacity_reg_loss, &adam.impact_sum, &adam.impact_peak,
                          &adam.blend_peak, &adam.color_variance_loss, &adam.grad_w2c, &adam.grad_cam_position,
                          &adam.ray_depth_state, &adam.lazy_geometry.last_step, &adam.lazy_sh_rest.last_step,
                          &adam.visibility_weight, &adam.fold.refine_weight, &adam.fold.densification_info,
                          &adam.fold.coverage_views, &adam.fold.step_peak, &adam.fold.peak, &adam.fold.renders});
        }

        // Depth, LiDAR and sky opacity terms along the rays. Off unless a weight and the map it needs are bound.
        fast_lfs::rasterization::DepthCoherenceLoss fast_depth_coherence(
            const lfs::gpu_ops::DepthCoherence& terms, const CudaFastFrame& frame, const size_t n) {
            require_weight(terms.weight, "Depth coherence weight");
            require_weight(terms.solid_weight, "LiDAR solid opacity weight");
            require_weight(terms.band_weight, "LiDAR band opacity weight");
            require_weight(terms.band_conic_scale, "LiDAR band conic scale");
            const size_t pixels = static_cast<size_t>(frame.width) * static_cast<size_t>(frame.height);
            const bool line_of_sight = terms.line_of_sight_weight > 0.0f && terms.lidar_depth.is_valid();
            const bool solid = terms.solid_weight > 0.0f && terms.solid_depth.is_valid();
            const bool band = terms.band_weight > 0.0f && terms.band_depth.is_valid();
            if (!(terms.weight > 0.0f || line_of_sight || solid || band))
                return {};
            if (terms.weight > 0.0f && (!frame.depth.is_valid() || frame.depth.numel() < pixels))
                throw std::runtime_error("Depth coherence requires forward render_depth=true");
            require_rows(terms.lidar_depth, core::DataType::Float32, pixels, "LiDAR depth");
            require_rows(terms.line_of_sight_block, core::DataType::UInt8, pixels, "LiDAR line-of-sight mask");
            require_rows(terms.solid_depth, core::DataType::Float32, pixels, "LiDAR solid depth");
            require_rows(terms.band_depth, core::DataType::Float32, pixels, "LiDAR band depth");
            require_rows(terms.valid_pixels, core::DataType::Float32, pixels, "pixel validity");
            require_rows(terms.votes_foreground, core::DataType::Int32, n, "foreground votes");
            require_rows(terms.votes_sky, core::DataType::Int32, n, "sky votes");
            core::pin_operands({&frame.depth, &frame.alpha, &terms.lidar_depth, &terms.solid_depth, &terms.band_depth});

            fast_lfs::rasterization::DepthCoherenceLoss loss;
            loss.depth_map = data<float>(frame.depth);
            loss.weight = terms.weight;
            loss.lidar_depth_map = data<float>(terms.lidar_depth);
            loss.lidar_los_block_mask = data<std::uint8_t>(terms.line_of_sight_block);
            loss.lidar_los_weight = terms.line_of_sight_weight;
            loss.lidar_solid_depth_map = data<float>(terms.solid_depth);
            loss.lidar_solid_weight = terms.solid_weight;
            loss.lidar_band_depth_map = data<float>(terms.band_depth);
            loss.lidar_band_weight = terms.band_weight;
            loss.lidar_band_conic_scale = terms.band_conic_scale;
            loss.valid_pixel_mask = data<float>(terms.valid_pixels);
            loss.lidar_solid_band_mask = data<bool>(terms.band_splats);
            loss.lidar_solid_band_mask_n = rows_of(terms.band_splats);
            loss.sky_carve_cap_center = {terms.carve_center[0], terms.carve_center[1], terms.carve_center[2]};
            loss.sky_carve_cap_radius = terms.carve_radius;
            loss.sfm_sky_vote_fg = data<int>(terms.votes_foreground);
            loss.sfm_sky_vote_sky = data<int>(terms.votes_sky);
            loss.sfm_sky_vote_n = std::min(rows_of(terms.votes_foreground), rows_of(terms.votes_sky));
            loss.lidar_depth_is_radial = terms.radial_depth;
            loss.lidar_ray_fx = terms.ray_intrinsics.fx;
            loss.lidar_ray_fy = terms.ray_intrinsics.fy;
            loss.lidar_ray_cx = terms.ray_intrinsics.cx;
            loss.lidar_ray_cy = terms.ray_intrinsics.cy;
            return loss;
        }

    } // namespace

    void fast_ops_backward(
        lfs::gpu_ops::FastSaved& saved,
        const lfs::gpu_ops::RenderGradients& gradients,
        lfs::gpu_ops::Tensor& densification,
        const lfs::gpu_ops::Tensor& error_map,
        const lfs::gpu_ops::Tensor& edge_map,
        lfs::gpu_ops::Tensor& edge_scores,
        const lfs::gpu_ops::BackwardAdam& adam,
        const DensificationType densification_type) {
        auto& state = state_of(saved);
        auto fused_adam = fast_adam_settings(adam);
        if (adam.ray_depth_state.is_valid()) {
            fused_adam.ray_depth_state = core::Tensor(adam.ray_depth_state).ptr<float>();
            fused_adam.ray_depth_n = static_cast<int>(std::min(adam.ray_depth_state.size(0), adam.groups[0].parameter.size(0)));
            fused_adam.ray_depth_lr = adam.ray_depth_lr;
            fused_adam.ray_depth_mean_lr = adam.ray_depth_mean_lr;
            fused_adam.ray_depth_far_limit = adam.ray_depth_far_limit > 0.f ? adam.ray_depth_far_limit : kFarPlane;
        }
        if (adam.grad_w2c.is_valid())
            fused_adam.enabled = true;
        const float* edge_weight = edge_map.is_valid() && edge_map.numel() > 0 ? edge_map.ptr<float>() : nullptr;
        float* edge_score = edge_scores.is_valid() && edge_scores.numel() > 0 ? edge_scores.ptr<float>() : nullptr;
        auto& caches = state.caches;
        auto& ctx = state.frame;
        const auto& grad_image = gradients.image;
        const auto& grad_alpha_extra = gradients.alpha;
        const auto& grad_depth = gradients.depth;
        const auto& grad_normal = gradients.normal;

        if (grad_image.ndim() != 3 || grad_image.shape()[0] != 3) {
            throw std::runtime_error("FastGS backward expects a [3, H, W] image gradient");
        }
        const int H = checked_dim_to_int(grad_image.shape()[1], "grad_image height");
        const int W = checked_dim_to_int(grad_image.shape()[2], "grad_image width");
        const cudaStream_t stream = lfs::core::getCurrentCUDAStream();
        ctx.completion_stream = stream;
        const auto adam_reads = fast_adam_inputs(adam);
        const auto adam_writes = fast_adam_outputs(adam);
        for (const core::Tensor* input : std::initializer_list<const core::Tensor*>{&grad_image, &grad_alpha_extra, &grad_depth, &grad_normal, &ctx.bg_image, &ctx.bg_color,
                                                                                    &ctx.image, &ctx.alpha, &ctx.depth, &error_map}) {
            if (input->is_valid())
                input->sync_to_stream(stream);
        }
        for (const auto* tensors : {&adam_reads, &adam_writes})
            for (const auto* tensor : *tensors)
                tensor->sync_to_stream(stream);
        for (const auto& group : adam.groups)
            if (group.gradient.is_valid())
                group.gradient.sync_to_stream(stream);

        fast_lfs::rasterization::ColorVarianceLoss variance;
        // Lives until the backward below is enqueued; freeing it then orders the kernel's read.
        core::Tensor pixel_weight_sum;
        if (!std::isfinite(adam.color_variance_weight) || adam.color_variance_weight < 0.0f)
            throw std::runtime_error("Color variance weight must be finite and nonnegative");
        if (adam.color_variance_weight > 0.0f) {
            if (ctx.mip_filter)
                throw std::runtime_error("Color variance does not yet support mip filtering");
            const auto& loss = adam.color_variance_loss;
            if (loss.is_valid() && (loss.numel() != 1 || loss.device() != core::Device::GPU ||
                                    loss.dtype() != core::DataType::Float32 || !loss.is_contiguous())) {
                throw std::runtime_error("Color variance loss must be a CUDA Float32 scalar");
            }
            const auto& pixel_weight = adam.color_variance_pixel_weight;
            if (pixel_weight.is_valid()) {
                if (pixel_weight.shape() != core::TensorShape{static_cast<size_t>(H), static_cast<size_t>(W)} ||
                    pixel_weight.device() != core::Device::GPU || !pixel_weight.is_contiguous() ||
                    pixel_weight.dtype() != core::DataType::Float32) {
                    throw std::runtime_error("Color variance pixel weights must be contiguous CUDA Float32 [H, W]");
                }
                pixel_weight_sum = pixel_weight.sum();
            }
            core::pin_operands({&grad_image, &loss, &pixel_weight, &pixel_weight_sum});
            if (loss.is_valid())
                loss.sync_to_stream(stream);
            variance.weight = adam.color_variance_weight;
            if (pixel_weight.is_valid()) {
                pixel_weight.sync_to_stream(stream);
                pixel_weight_sum.sync_to_stream(stream);
                variance.pixel_weight = pixel_weight.ptr<float>();
                variance.pixel_weight_sum = pixel_weight_sum.ptr<float>();
            }
            variance.loss_out = loss.is_valid() ? core::Tensor(loss).ptr<float>() : nullptr;
        }

        // The blend backward derives the background alpha gradient per pixel
        // from grad_image and the background; no [H, W] map is materialized.
        fast_lfs::rasterization::BackgroundAlphaGradient background_grad;
        if (has_background_image(ctx.bg_image)) {
            core::pin_operands({&grad_image, &ctx.bg_image});
            background_grad.bg_image = ctx.bg_image.ptr<float>();
        } else if (ctx.bg_color.is_valid() && ctx.bg_color.numel() >= 3) {
            core::pin_operands({&grad_image, &ctx.bg_color});
            background_grad.bg_color = ctx.bg_color.ptr<float>();
        }
        core::Tensor grad_alpha_extra_2d;
        if (grad_alpha_extra.is_valid() && grad_alpha_extra.numel() > 0) {
            grad_alpha_extra_2d = (grad_alpha_extra.ndim() == 3 && grad_alpha_extra.shape()[0] == 1)
                                      ? grad_alpha_extra.squeeze(0)
                                      : grad_alpha_extra;
            if (!(grad_alpha_extra_2d.ndim() == 2 &&
                  checked_dim_to_int(grad_alpha_extra_2d.shape()[0], "grad_alpha_extra height") == H &&
                  checked_dim_to_int(grad_alpha_extra_2d.shape()[1], "grad_alpha_extra width") == W &&
                  grad_alpha_extra_2d.dtype() == core::DataType::Float32)) {
                throw std::runtime_error("grad_alpha_extra must have shape [H, W] or [1, H, W]");
            }
            grad_alpha_extra_2d = grad_alpha_extra_2d.contiguous();
            background_grad.grad_alpha_extra = grad_alpha_extra_2d.ptr<float>();
        }

        core::Tensor grad_depth_2d;
        const float* grad_depth_ptr = nullptr;
        if (grad_depth.is_valid() && grad_depth.numel() > 0) {
            if (!ctx.depth.is_valid() || ctx.depth.numel() == 0)
                throw std::runtime_error("grad_depth requires forward render_depth=true");
            grad_depth_2d = grad_depth;
            if (grad_depth_2d.ndim() == 3 && grad_depth_2d.shape()[0] == 1) {
                grad_depth_2d = grad_depth_2d.squeeze(0);
            }
            if (!(grad_depth_2d.ndim() == 2 &&
                  checked_dim_to_int(grad_depth_2d.shape()[0], "grad_depth height") == H &&
                  checked_dim_to_int(grad_depth_2d.shape()[1], "grad_depth width") == W)) {
                throw std::runtime_error("grad_depth must have shape [H, W] or [1, H, W]");
            }
            if (grad_depth_2d.device() != core::Device::GPU) {
                grad_depth_2d = grad_depth_2d.gpu();
            }
            if (!grad_depth_2d.is_contiguous()) {
                grad_depth_2d = grad_depth_2d.contiguous();
            }
            grad_depth_ptr = grad_depth_2d.ptr<float>();
        }

        core::Tensor grad_normal_chw;
        const float* grad_normal_ptr = nullptr;
        if (grad_normal.is_valid() && grad_normal.numel() > 0) {
            grad_normal_chw = grad_normal;
            if (!(grad_normal_chw.ndim() == 3 &&
                  grad_normal_chw.shape()[0] == 3 &&
                  checked_dim_to_int(grad_normal_chw.shape()[1], "grad_normal height") == H &&
                  checked_dim_to_int(grad_normal_chw.shape()[2], "grad_normal width") == W)) {
                throw std::runtime_error("grad_normal must have shape [3, H, W]");
            }
            if (grad_normal_chw.device() != core::Device::GPU) {
                grad_normal_chw = grad_normal_chw.gpu();
            }
            if (!grad_normal_chw.is_contiguous()) {
                grad_normal_chw = grad_normal_chw.contiguous();
            }
            grad_normal_ptr = grad_normal_chw.ptr<float>();
        }

        const int n_primitives = checked_dim_to_int(ctx.means.shape()[0], "n_primitives");
        const auto densification_rows = kernels::densification_rows(densification, static_cast<size_t>(n_primitives));
        const bool update_densification = densification_rows.error != nullptr;
        const bool use_pixel_error_densification = update_densification &&
                                                   error_map.is_valid() &&
                                                   error_map.numel() > 0;

        core::Tensor error_map_2d;
        if (use_pixel_error_densification) {
            error_map_2d = error_map;
            if (error_map_2d.ndim() == 3 && error_map_2d.shape()[0] == 1) {
                error_map_2d = error_map_2d.squeeze(0);
            }
            assert(error_map_2d.ndim() == 2 &&
                   checked_dim_to_int(error_map_2d.shape()[0], "error_map height") == H &&
                   checked_dim_to_int(error_map_2d.shape()[1], "error_map width") == W &&
                   "error_map must have shape [H, W] or [1, H, W]");
            if (error_map_2d.device() != core::Device::GPU) {
                error_map_2d = error_map_2d.gpu();
            }
            if (!error_map_2d.is_contiguous()) {
                error_map_2d = error_map_2d.contiguous();
            }
        }

        // Only the color variance loss reads the forward image, for each pixel's
        // expected splat color; the blend backward reconstructs transmittance from
        // the tile buffers. Do not allocate a separate pre-blend cache.

        if (!fused_adam.enabled) {
            throw std::runtime_error("FastGS fused Adam state is not available");
        }

        // the backward binds shN-rest exactly like the forward
        // generation-checked resolve plus EXPLICIT representation params
        // (bounds / n_cells / bits). The fused Adam settings' sh_value_* copy is
        // enablement-gated (null through SH warmup) and gates only the update
        // path; the first ACTIVE_SH_BASES>1 backward lands on the degree-up
        // iteration, which at default cadence (interval 1000 == warmup) decoded
        // q16 u16 codes as fp32 float4-swizzle → ~3x region overread → Warp MMU
        // fault on the exportable block's committed-page edge (GUI); silent
        // garbage gradients on plain arenas (headless).
        const float* bwd_shN_ptr = nullptr;
        const float* bwd_shN_bounds_ptr = nullptr;
        unsigned bwd_shN_n_cells = 0u;
        unsigned bwd_shN_bits = 0u;
        const bool shN_q16 = ctx.sh_value_bounds.is_valid() && ctx.sh_value_bounds.numel() > 0;
        const bool shN_f16 = !shN_q16 && ctx.shN.is_valid() &&
                             ctx.shN.dtype() == core::DataType::Float16;
        if (shN_q16) {
            bwd_shN_ptr = static_cast<const float*>(lfs::core::resolve_exportable_device_ptr(ctx.shN));
            bwd_shN_bounds_ptr = static_cast<const float*>(
                lfs::core::resolve_exportable_device_ptr(ctx.sh_value_bounds));
            bwd_shN_n_cells = lfs::core::sh_value_quant::n_value_cells_per_prim(
                lfs::core::sh_rest_coefficients_for_degree(
                    degree_from_layout_bases(static_cast<uint32_t>(ctx.forward_ctx.sh_layout_bases))));
            bwd_shN_bits = 16u;
        } else if (shN_f16) {
            bwd_shN_ptr = static_cast<const float*>(lfs::core::resolve_exportable_device_ptr(ctx.shN));
            bwd_shN_bits = 16u;
        } else if (ctx.shN.is_valid()) {
            bwd_shN_ptr = ctx.shN.ptr<float>();
        }
        if (update_densification)
            densification.set_stream(stream);
        // Coverage can add up over several views, but the entropy gradient must see only the footprint of this one.
        core::Tensor view_coverage;
        if (densification_rows.weight && adam.opacity_entropy_weight > 0.0f && adam.visibility_weight.is_valid()) {
            view_coverage = adam.visibility_weight.slice(0, 0, n_primitives);
            view_coverage.zero_();
        }
        const auto depth_coherence = fast_depth_coherence(adam.coherence, ctx, static_cast<size_t>(n_primitives));
        // The rows are arena memory of this frame, so the callback runs before the backward returns them.
        struct VisibleRows {
            const std::function<void(lfs::gpu_ops::In, bool)>* callback;
            bool fuses_mrnf;
        } visible_rows{&adam.on_visible_rows, fused_adam.mrnf_fold.refine_weight != nullptr ||
                                                  fused_adam.mrnf_fold.step_peak != nullptr || fused_adam.mrnf_noise.enabled};
        fast_lfs::rasterization::PostBackwardVisibleHook visible_hook;
        if (adam.on_visible_rows) {
            visible_hook.user = &visible_rows;
            visible_hook.fn = [](void* user, const uint* indices, const size_t count, const bool sparse,
                                 const cudaStream_t backward_stream) {
                const auto& rows = *static_cast<const VisibleRows*>(user);
                const auto tensor = count > 0 ? core::Tensor::from_blob(const_cast<uint*>(indices), {count}, core::Device::GPU,
                                                                        core::DataType::UInt32, backward_stream)
                                              : core::Tensor::empty({0}, core::Device::GPU, core::DataType::UInt32);
                (*rows.callback)(tensor, sparse&& rows.fuses_mrnf);
            };
        }
        auto backward_result = fast_lfs::rasterization::backward_raw(
            view_coverage.is_valid() ? view_coverage.ptr<float>() : densification_rows.weight,
            densification_rows.error,
            use_pixel_error_densification ? error_map_2d.ptr<float>() : nullptr,
            grad_image.ptr<float>(),
            background_grad,
            grad_depth_ptr,
            grad_normal_ptr,
            ctx.image.ptr<float>(),
            ctx.alpha.ptr<float>(),
            ctx.means.ptr<float>(),
            ctx.raw_scales.ptr<float>(),
            ctx.raw_rotations.ptr<float>(),
            ctx.raw_opacities.ptr<float>(),
            bwd_shN_ptr,
            ctx.w2c_ptr,
            ctx.cam_position_ptr,
            ctx.forward_ctx,
            adam.grad_w2c.is_valid() ? core::Tensor(adam.grad_w2c).ptr<float>() : nullptr,
            adam.grad_cam_position.is_valid() ? core::Tensor(adam.grad_cam_position).ptr<float>() : nullptr,
            n_primitives,
            ctx.forward_ctx.n_visible,
            ctx.active_sh_bases,
            ctx.forward_ctx.sh_layout_bases,
            ctx.width,
            ctx.height,
            ctx.focal_x,
            ctx.focal_y,
            ctx.center_x,
            ctx.center_y,
            ctx.mip_filter,
            densification_type,
            &fused_adam,
            bwd_shN_bounds_ptr,
            bwd_shN_n_cells,
            bwd_shN_bits,
            edge_weight,
            edge_score,
            variance,
            visible_hook,
            depth_coherence);
        if (backward_result.success) {
            state.phase_memory = fast_lfs::rasterization::phase_memory(ctx.forward_ctx);
            state.phase_memory.rows = static_cast<size_t>(n_primitives);
        }
        for (const auto* output : adam_writes) {
            output->record_stream(stream);
            core::bridgeStreams(stream, output->stream());
        }

        for (const auto& group : adam.groups)
            if (group.gradient.is_valid())
                core::Tensor(group.gradient).set_stream(stream);

        ctx.mark_forward_context_released();
        state.frame = {};

        if (!backward_result.success) {
            throw std::runtime_error(std::string("Backward failed: ") + backward_result.error_message);
        }
        if (view_coverage.is_valid())
            densification.slice(0, 0, 1).squeeze(0).slice(0, 0, n_primitives).add_(view_coverage);
    }

    fast_lfs::rasterization::FusedAdamParam fast_adam_group(const lfs::gpu_ops::BackwardAdamParam& src) {
        fast_lfs::rasterization::FusedAdamParam dst;
        // Disabled groups still provide read-only parameters for regularizers.
        // The kernel's enabled flag gates parameter and optimizer-state writes.
        dst.param = static_cast<float*>(lfs::core::resolve_exportable_device_ptr(src.parameter));
        if (src.value_bits == 16 && src.sh_value_bounds.is_valid() && src.sh_value_bounds.numel() > 0) {
            dst.sh_value_bounds = static_cast<float*>(
                lfs::core::resolve_exportable_device_ptr(src.sh_value_bounds));
            dst.sh_value_bits = 16;
            dst.sh_value_n_cells = src.value_cells;
        } else if (src.value_bits == 16) {
            dst.sh_value_bits = 16;
        }
        if (src.packed_moments.is_valid() && src.packed_moments.numel() > 0) {
            dst.joint_packed = src.packed_moments.ptr<uint8_t>();
        }
        if (src.joint_bounds.is_valid() && src.joint_bounds.numel() > 0) {
            dst.joint_bounds = src.joint_bounds.ptr<float>();
        }
        dst.joint_bits = src.joint_bits;
        dst.n_primitives = src.primitives;
        if (src.frozen_mask.is_valid() && src.frozen_mask.numel() > 0) {
            dst.frozen_mask = src.frozen_mask.ptr<bool>();
            dst.frozen_mask_size = static_cast<int>(src.frozen_mask.numel());
        }
        dst.frozen_lr_scale = src.frozen_lr_scale;
        if (src.crop_damping_mask.is_valid() && src.crop_damping_mask.numel() > 0) {
            dst.crop_damping_mask = src.crop_damping_mask.ptr<bool>();
            dst.crop_damping_mask_size = static_cast<int>(src.crop_damping_mask.numel());
        }
        dst.cropbox_lr_scale = src.cropbox_lr_scale;
        dst.n_elements = src.elements;
        dst.n_attributes = src.attributes;
        dst.step_size = src.step_size;
        dst.bias_correction2_sqrt_rcp = src.bc2_sqrt_rcp;
        dst.enabled = src.enabled;
        dst.hold_invisible = src.hold_invisible;
        if (src.gradient.is_valid() && src.gradient.numel() > 0)
            dst.gradient_out = core::Tensor(src.gradient).ptr<float>();
        if (src.screen_share.is_valid() && src.screen_share.numel() > 0 &&
            src.screen_share_limit > 0.f && src.screen_share_limit < 1.f) {
            dst.screen_share_max = src.screen_share.ptr<float>();
            dst.screen_share_n = static_cast<int>(src.screen_share.numel());
            dst.screen_share_limit = src.screen_share_limit;
            dst.screen_share_penalty = src.screen_share_penalty;
        }
        return dst;
    }

    fast_lfs::rasterization::FusedAdamSettings fast_adam_settings(const lfs::gpu_ops::BackwardAdam& adam) {
        fast_lfs::rasterization::FusedAdamSettings fused;
        if (adam.impact_sum.is_valid() && adam.impact_peak.is_valid()) {
            for (const auto* output : {&adam.impact_sum, &adam.impact_peak})
                if (output->dtype() != core::DataType::Float32 || !output->is_contiguous() ||
                    output->numel() < adam.groups[0].parameter.shape()[0])
                    throw std::invalid_argument("Fast removal impact requires one contiguous float per splat");
            fused.impact_sum = core::Tensor(adam.impact_sum).ptr<float>();
            fused.impact_peak = core::Tensor(adam.impact_peak).ptr<float>();
        }
        if (adam.blend_peak.is_valid()) {
            if (adam.blend_peak.dtype() != core::DataType::Float32 || !adam.blend_peak.is_contiguous() ||
                adam.blend_peak.numel() < adam.groups[0].parameter.shape()[0])
                throw std::invalid_argument("Fast blend peak requires one contiguous float per splat");
            fused.blend_peak = core::Tensor(adam.blend_peak).ptr<float>();
        }
        fused.reg_rendered_only = adam.reg_rendered_only;
        fused.beta1 = adam.beta1;
        fused.beta2 = adam.beta2;
        fused.eps = adam.eps;
        fused.scale_reg_weight = adam.scale_reg_weight;
        fused.scale_reg_log = adam.scale_reg_log;
        fused.scale_reg_normalizer = adam.scale_reg_normalizer;
        fused.erank_reg_weight = adam.erank_reg_weight;
        fused.dc_reg_weight = adam.dc_reg_weight;
        fused.sh_rest_reg_weight = adam.sh_rest_reg_weight;
        fused.rendered_count = adam.rendered_count.is_valid() ? core::Tensor(adam.rendered_count).ptr<float>() : nullptr;
        fused.erank_reg_loss_out = adam.erank_reg_loss.is_valid() ? core::Tensor(adam.erank_reg_loss).ptr<float>() : nullptr;
        fused.dc_reg_loss_out = adam.dc_reg_loss.is_valid() ? core::Tensor(adam.dc_reg_loss).ptr<float>() : nullptr;
        fused.sh_rest_reg_loss_out = adam.sh_rest_reg_loss.is_valid() ? core::Tensor(adam.sh_rest_reg_loss).ptr<float>() : nullptr;
        fused.flatten_reg_weight = adam.flatten_reg_weight;
        fused.opacity_reg_weight = adam.opacity_reg_weight;
        if (adam.scale_reg_weight > 0.f && adam.scale_reg_loss.is_valid() && adam.scale_reg_loss.numel() > 0) {
            fused.scale_reg_loss_out = adam.scale_reg_loss.ptr<float>();
        }
        if (adam.opacity_reg_weight > 0.f && adam.opacity_reg_loss.is_valid() &&
            adam.opacity_reg_loss.numel() > 0) {
            fused.opacity_reg_loss_out = adam.opacity_reg_loss.ptr<float>();
        }
        using lfs::gpu_ops::AdamSlot;
        fused.means = fast_adam_group(adam.groups[static_cast<std::size_t>(AdamSlot::Means)]);
        fused.scaling = fast_adam_group(adam.groups[static_cast<std::size_t>(AdamSlot::Scaling)]);
        fused.rotation = fast_adam_group(adam.groups[static_cast<std::size_t>(AdamSlot::Rotation)]);
        fused.opacity = fast_adam_group(adam.groups[static_cast<std::size_t>(AdamSlot::Opacity)]);
        fused.sh0 = fast_adam_group(adam.groups[static_cast<std::size_t>(AdamSlot::Sh0)]);
        fused.shN = fast_adam_group(adam.groups[static_cast<std::size_t>(AdamSlot::ShN)]);

        fused.per_splat_mean_step = adam.per_splat_mean_step;
        fused.mean_step_median_extent = adam.mean_step_median_extent;
        if (adam.mean_step_far_mask.is_valid() && adam.mean_step_far_mask.numel() > 0 && fused.means.n_primitives > 0) {
            fused.mean_step_far_mask = adam.mean_step_far_mask.ptr<bool>();
            fused.mean_step_far_mask_n = static_cast<int>(std::min(adam.mean_step_far_mask.numel(), static_cast<size_t>(fused.means.n_primitives)));
        }
        const size_t n = adam.groups[0].parameter.is_valid() ? adam.groups[0].parameter.size(0) : 0;
        fused.sh_rest_band_weighted = adam.sh_rest_band_weighted;
        fused.value_only_geometry_grad = adam.value_only_geometry_grad;
        fused.vis_opacity_entropy_reg_weight = adam.opacity_entropy_weight;
        fused.splat_zone_flags = data<std::uint8_t>(adam.splat_zones);
        fused.splat_zone_flags_n = std::min(rows_of(adam.splat_zones), static_cast<int>(n));

        // One step counter drives the lazy tags and the stochastic rounding.
        fused.step_seed = adam.lazy_geometry.last_step.is_valid()  ? adam.lazy_geometry.current_step
                          : adam.lazy_sh_rest.last_step.is_valid() ? adam.lazy_sh_rest.current_step
                                                                   : adam.step_seed;
        const auto bind_rows = [&](const lfs::gpu_ops::LazyRows& rows, std::uint16_t*& tags, int& count) {
            if (!rows.last_step.is_valid())
                return;
            require_rows(rows.last_step, core::DataType::UInt8, 2 * n, "lazy Adam tags");
            if (rows.current_step != fused.step_seed)
                throw std::invalid_argument("FastGS lazy Adam rows must share one current step");
            tags = reinterpret_cast<std::uint16_t*>(data<std::uint8_t>(rows.last_step));
            count = checked_dim_to_int(rows.last_step.numel() / 2, "lazy Adam tags");
        };
        bind_rows(adam.lazy_geometry, fused.geom_last_step, fused.geom_last_step_n);
        bind_rows(adam.lazy_sh_rest, fused.lazy_last_step, fused.lazy_last_step_n);

        if (adam.fold.refine_weight.is_valid() || adam.fold.step_peak.is_valid()) {
            const auto& fold = adam.fold;
            for (const auto& [tensor, rows] : {std::pair{&fold.refine_weight, n}, {&fold.densification_info, 2 * n}, {&fold.coverage_views, n}, {&fold.step_peak, n}, {&fold.peak, n}, {&fold.renders, n}})
                require_rows(*tensor, core::DataType::Float32, rows, "MRNF fold rows");
            auto& dst = fused.mrnf_fold;
            dst.refine_weight = data<float>(fold.refine_weight);
            dst.densification_info = data<float>(fold.densification_info);
            dst.coverage_views = data<float>(fold.coverage_views);
            dst.frozen_mask = data<bool>(fold.frozen);
            dst.frozen_n = static_cast<size_t>(rows_of(fold.frozen));
            dst.step_peak = data<float>(fold.step_peak);
            dst.peak = data<float>(fold.peak);
            dst.renders = data<float>(fold.renders);
            dst.inv_peak_scale = fold.inverse_peak_scale;
            dst.n_primitives = n;
        }
        fused.mrnf_fold.hold_invisible_means = adam.fold.hold_invisible_means;
        if (adam.noise.enabled) {
            const auto& noise = adam.noise;
            require_rows(noise.visibility, core::DataType::Float32, n, "MRNF noise visibility");
            auto& dst = fused.mrnf_noise;
            dst.vis_count = data<float>(noise.visibility);
            dst.frozen_mask = data<bool>(noise.frozen);
            dst.frozen_mask_size = static_cast<size_t>(rows_of(noise.frozen));
            dst.lr_mean_noise_weight = noise.lr_mean_noise_weight;
            dst.median_scale = noise.median_scale;
            dst.max_logit = noise.max_logit;
            dst.seed = noise.seed;
            dst.enabled = true;
        }
        if (adam.clamp.enabled) {
            const auto& clamp = adam.clamp;
            auto& dst = fused.elongation;
            dst.enabled = true;
            dst.max_ratio = clamp.max_elongation;
            dst.min_thickness_ratio = clamp.min_thickness;
            dst.deleted_mask = data<bool>(clamp.deleted);
            dst.deleted_mask_size = static_cast<size_t>(rows_of(clamp.deleted));
            dst.skip_mask = data<bool>(clamp.skip);
            dst.skip_mask_size = static_cast<size_t>(rows_of(clamp.skip));
            dst.flat_skip_mask = data<bool>(clamp.flat_skip);
            dst.flat_skip_mask_size = static_cast<size_t>(rows_of(clamp.flat_skip));
        }
        if (adam.sky.weight > 0.f) {
            const auto& sky = adam.sky;
            require_rows(sky.sh, core::DataType::Float32, static_cast<size_t>((sky.sh_degree + 1) * (sky.sh_degree + 1) * 3),
                         "background SH");
            fused.sky_nullspace_reg_weight = sky.weight;
            fused.sky_nullspace_exclude_mask = data<bool>(sky.exclude);
            fused.sky_nullspace_exclude_mask_n = rows_of(sky.exclude);
            if (sky.render_mask.is_valid() && sky.render_mask.ndim() == 2) {
                fused.sky_fg_render_mask = data<std::uint8_t>(sky.render_mask);
                fused.sky_fg_bwd_mask = data<std::uint8_t>(sky.backward_mask);
                fused.sky_mask_h = checked_dim_to_int(sky.render_mask.size(0), "sky mask height");
                fused.sky_mask_w = checked_dim_to_int(sky.render_mask.size(1), "sky mask width");
                fused.sky_mask_x_offset = sky.mask_x;
                fused.sky_mask_y_offset = sky.mask_y;
            }
            fused.sky_sh_coeffs = data<float>(sky.sh);
            fused.sky_sh_degree = sky.sh_degree;
            fused.sky_up_x = sky.up[0];
            fused.sky_up_y = sky.up[1];
            fused.sky_up_z = sky.up[2];
            fused.sky_cap_center_x = sky.capture_center[0];
            fused.sky_cap_center_y = sky.capture_center[1];
            fused.sky_cap_center_z = sky.capture_center[2];
            fused.sky_cap_radius = sky.capture_radius;
            if (sky.alpha.is_valid() && sky.alpha.ndim() >= 2) {
                fused.sky_render_alpha = data<float>(sky.alpha);
                fused.sky_render_alpha_h = checked_dim_to_int(sky.alpha.size(sky.alpha.ndim() - 2), "sky alpha height");
                fused.sky_render_alpha_w = checked_dim_to_int(sky.alpha.size(sky.alpha.ndim() - 1), "sky alpha width");
            }
        }
        fused.enabled = false;
        for (const auto* group : {&fused.means, &fused.scaling, &fused.rotation, &fused.opacity, &fused.sh0, &fused.shN})
            fused.enabled = fused.enabled || group->enabled || group->gradient_out != nullptr;
        return fused;
    }

    void fast_settle_lazy(const lfs::gpu_ops::BackwardAdam& adam, const lfs::gpu_ops::ShParams& sh) {
        const cudaStream_t stream = lfs::core::getCurrentCUDAStream();
        for (const auto* tags : {&adam.lazy_geometry.last_step, &adam.lazy_sh_rest.last_step})
            if (tags->is_valid())
                core::Tensor(*tags).set_stream(stream);
        const auto fused = fast_adam_settings(adam);
        if (!fused.enabled || (!fused.geom_last_step && !fused.lazy_last_step))
            return;
        fast_lfs::rasterization::flush_lazy_adam_raw(
            fused, checked_dim_to_int(adam.groups[0].parameter.size(0), "n_primitives"),
            static_cast<int>(sh.active_bases), static_cast<int>(sh.layout_bases), stream);
    }

    FastGSPhaseMemory cuda_fast_phase_memory(const lfs::gpu_ops::FastSaved& saved) {
        const auto* state = state_of(saved);
        return state ? state->phase_memory : FastGSPhaseMemory{};
    }

    void fast_ops_release(lfs::gpu_ops::FastSaved& saved) noexcept {
        if (!saved.backend) {
            return;
        }
        state_of(saved).frame = {};
    }

    lfs::gpu_ops::State fast_ops_create() {
        return std::make_unique<CudaFastState>();
    }

    void fast_record_vram(
        const lfs::gpu_ops::FastSaved& saved,
        const core::Tensor& image,
        const core::Tensor& alpha,
        const bool run_gaussian_backward,
        const size_t num_primitives) {
        const auto* state = state_of(saved);
        if (state == nullptr) {
            return;
        }
        const auto& ctx = state->frame.forward_ctx;
        constexpr std::string_view scope = "rasterizer.fastgs";
        record_vram_current(scope, "forward.per_primitive_buffers", ctx.per_primitive_buffers_size);
        record_vram_current(scope, "forward.per_tile_buffers", ctx.per_tile_buffers_size);
        record_vram_current(scope, "forward.sorted_indices_live", ctx.sorted_primitive_indices_size);
        record_vram_current(scope, "forward.sort_workspace_arena", ctx.per_instance_sort_total_size, false,
                            lfs::diagnostics::VramAllocationMethod::Arena);
        record_rasterizer_arena_disclosure(scope);
        const size_t raster_arena_live = ctx.per_primitive_buffers_size + ctx.per_tile_buffers_size +
                                         ctx.per_instance_sort_total_size;
        auto& profiler = lfs::diagnostics::VramProfiler::instance();
        profiler.setGauge("vram.audit.fastgs_raster_live.required_bytes", static_cast<double>(raster_arena_live));
        profiler.setGauge("vram.audit.fastgs_raster_live.allocated_bytes", static_cast<double>(raster_arena_live));
        if (PerfBenchCollector::enabled()) {
            PerfBenchCollector::instance().set_fastgs_raster_live_bytes(raster_arena_live, 0);
        }
        record_vram_current(scope, "forward.sort_scratch_transient", 0, true);
        record_vram_current(scope, "forward.sort_total_transient", 0, true);
        record_vram_current(scope, "backward.grad_mean2d_helper", num_primitives * 2 * sizeof(float));
        record_vram_current(scope, "backward.grad_conic_helper", num_primitives * 3 * sizeof(float));
        record_vram_current(scope, "backward.fused_grad_opacity_helper",
                            run_gaussian_backward && ctx.phase_allocator ? num_primitives * sizeof(float) : 0,
                            true);
        record_vram_current(scope, "backward.fused_grad_color_helper",
                            run_gaussian_backward && ctx.phase_allocator ? num_primitives * 3 * sizeof(float) : 0,
                            true);
        record_vram_tensor(scope, "output.image", image);
        record_vram_tensor(scope, "output.alpha", alpha);
        record_vram_tensor(scope, "saved.bg_color", state->frame.bg_color);
    }

    void fast_pop_scores(const lfs::gpu_ops::FastSaved& saved, const core::Tensor& bg_color,
                         const core::Tensor& bg_image, core::Tensor& scores) {
        const auto* state = state_of(saved);
        if (state == nullptr)
            throw std::logic_error("fast raster op called without a created state");
        const auto& frame = state->frame;
        accumulate_fast_pop_scores(frame.forward_ctx, frame.means.is_valid() ? frame.means.shape()[0] : 0,
                                   static_cast<uint32_t>(frame.width), static_cast<uint32_t>(frame.height),
                                   bg_color, bg_image, scores);
    }

    void fast_release_caches(lfs::gpu_ops::FastSaved& saved) noexcept {
        if (!saved.backend) {
            return;
        }
        state_of(saved).caches = {};
    }

    const lfs::gpu_ops::FastRasterOps& cuda_fast_ops() {
        static const lfs::gpu_ops::FastRasterOps ops{
            .create = fast_ops_create,
            .color_variance = true,
            .camera_gradient = true,
            .forward = fast_ops_forward,
            .backward = fast_ops_backward,
            .release = fast_ops_release,
            .warmup = fast_lfs::rasterization::warmup_kernels,
            .record_vram = fast_record_vram,
            .release_caches = fast_release_caches,
            .pop_scores = fast_pop_scores,
            .begin_loss_phase = [](gpu_ops::FastSaved& saved) -> gpu_ops::StepScratchAllocator {
                auto allocate = fast_lfs::rasterization::begin_loss_phase(state_of(saved).frame.forward_ctx);
                return [allocate = std::move(allocate)](size_t bytes) {
                    return gpu_ops::StepScratch{.native = allocate(bytes)};
                };
            },
            .native_lens = true,
            .surface_depth = true,
            .radial_sort = true,
            .lazy_adam = true,
            .fused_mrnf = true,
            .shape_clamp = true,
            .sky_nullspace = true,
            .depth_coherence = true,
            .visible_rows = true,
            .sh_rest_band_weights = true,
            .value_only_geometry_grad = true,
            .opacity_entropy = true,
            .splat_zones = true,
            .ray_depth_far_limit = true,
            .settle_lazy = fast_settle_lazy,
            .loss_phase_available_bytes = [](const gpu_ops::FastSaved& saved) -> size_t {
                const auto* state = state_of(saved);
                return state ? fast_lfs::rasterization::loss_phase_available_bytes(state->frame.forward_ctx) : 0;
            },
        };
        return ops;
    }

    CudaFastFrameView cuda_fast_frame_view(const lfs::gpu_ops::FastSaved& saved) noexcept {
        CudaFastFrameView view;
        const auto* state = state_of(saved);
        if (state == nullptr) {
            return view;
        }
        const auto& frame = state->frame;
        view.n_instances = frame.forward_ctx.n_instances;
        view.n_visible = frame.forward_ctx.n_visible;
        view.per_tile_buffers_size = frame.forward_ctx.per_tile_buffers_size;
        view.per_instance_sort_total_size = frame.forward_ctx.per_instance_sort_total_size;
        view.frame_id = frame.forward_ctx.frame_id;
        view.completion_stream = frame.completion_stream;
        view.primitive_work_indices = frame.forward_ctx.primitive_work_indices;
        view.sorted_primitive_indices =
            static_cast<const unsigned*>(frame.forward_ctx.sorted_primitive_indices);
        view.visible_sort_scratch_size = frame.forward_ctx.visible_sort_scratch_size;
        view.tile_sort_key_bytes = frame.forward_ctx.tile_sort_key_bytes;
        view.contributor_masks = frame.forward_ctx.contributor_masks;
        view.contributor_positions = frame.forward_ctx.contributor_positions;
        view.visible_indices = frame.forward_ctx.visible_indices;
        view.sorted_indices_are_work_indices = frame.forward_ctx.sorted_indices_are_work_indices;
        view.primitive_touched = frame.forward_ctx.primitive_touched;
        view.depth_planes = static_cast<const float3*>(frame.forward_ctx.depth_planes);
        // forward_capture_view throws only outside these bounds; the scalar snapshot stays valid without it.
        const auto tiles = [&] {
            return ((static_cast<size_t>(frame.width) + 15) / 16) * ((static_cast<size_t>(frame.height) + 15) / 16);
        };
        if (frame.forward_ctx.success && frame.forward_ctx.per_tile_buffers != nullptr &&
            frame.width > 0 && frame.height > 0 && tiles() <= static_cast<size_t>(std::numeric_limits<int>::max())) {
            const auto capture =
                fast_lfs::rasterization::forward_capture_view(frame.forward_ctx, frame.width, frame.height);
            view.tile_ranges = capture.tile_ranges;
            view.last_contributors = capture.last_contributors;
        }
        return view;
    }

} // namespace lfs::training
