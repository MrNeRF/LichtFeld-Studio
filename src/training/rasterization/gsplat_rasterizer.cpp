/* SPDX-FileCopyrightText: 2025 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "gsplat_rasterizer.hpp"
#include "core/crash_handler.hpp"
#include "core/cuda/memory_arena.hpp"
#include "core/cuda/sh_layout.cuh"
#include "core/cuda_error.hpp"
#include "core/error.hpp"
#include "core/logger.hpp"
#include "core/splat_exportable_storage.hpp"
#include "core/tensor/internal/cuda_stream_context.hpp"
#include "gsplat/GeometryFeatures.h"
#include "gsplat/Ops.h"
#include "lfs/training/splat_dilation.hpp"
#include "training/kernels/densification_kernels.hpp"
#include "training/kernels/grad_alpha.hpp"
#include <algorithm>
#include <array>
#include <cassert>
#include <cstring>
#include <cuda_runtime.h>
#include <format>
#include <spdlog/spdlog.h>
#include <stdexcept>

namespace lfs::training {

    namespace {
        struct PinnedDeviceFloats {
            float* pinned = nullptr;
            size_t pinned_cap = 0;
            size_t bump = 0;

            void release() noexcept {
                if (pinned) {
                    (void)cudaFreeHost(pinned);
                    pinned = nullptr;
                    pinned_cap = 0;
                    bump = 0;
                }
            }

            ~PinnedDeviceFloats() { release(); }

            void begin_frame() {
                bump = 0;
                // K(9) + radial(6) + tangential(2) + thin-prism(4)
                ensure_pinned(32);
            }

            void ensure_pinned(size_t n) {
                if (n <= pinned_cap && pinned) {
                    return;
                }
                float* next = nullptr;
                LFS_CUDA_CHECK(cudaMallocHost(&next, n * sizeof(float)));
                if (pinned) {
                    if (bump > 0) {
                        std::memcpy(next, pinned, bump * sizeof(float));
                    }
                    (void)cudaFreeHost(pinned);
                }
                pinned = next;
                pinned_cap = n;
            }

            void copy_to(core::Tensor& dest, const float* src, size_t n, cudaStream_t stream) {
                if (n == 0) {
                    dest = {};
                    return;
                }
                ensure_pinned(bump + n);
                float* const slot = pinned + bump;
                bump += n;
                std::memcpy(slot, src, n * sizeof(float));
                if (!dest.is_valid() || dest.numel() < n) {
                    dest = core::Tensor::empty(
                        {n}, core::Device::CUDA, core::DataType::Float32);
                }
                if (dest.stream() != stream) {
                    dest.set_stream(stream);
                }
                LFS_CUDA_CHECK(cudaMemcpyAsync(
                    dest.ptr<float>(), slot, n * sizeof(float),
                    cudaMemcpyHostToDevice, stream));
            }
        };

        struct GsplatThreadLocalCaches {
            PinnedDeviceFloats staging;
            core::Tensor K;
            core::Tensor radial;
            core::Tensor tangential;
            core::Tensor thin_prism;
            core::Tensor image_chw;
            core::Tensor alpha_chw;
            core::Tensor depth_chw;
            core::Tensor camera_rays;
            core::Tensor geometry_bg;
            core::Tensor geometry_bg_image;
        };

        thread_local GsplatThreadLocalCaches gsplat_thread_caches;
    } // namespace

    std::expected<std::pair<RenderOutput, GsplatRasterizeContext>, std::string> gsplat_rasterize_forward(
        core::Camera& viewpoint_camera,
        core::SplatData& gaussian_model,
        core::Tensor& bg_color,
        int tile_x_offset,
        int tile_y_offset,
        int tile_width,
        int tile_height,
        float scaling_modifier,
        bool mip_filter,
        GsplatRenderMode render_mode,
        bool use_gut,
        const core::Tensor& bg_image,
        const GsplatTemporalSample* temporal,
        bool surface_depth) {

        // Begin arena frame for memory allocation
        auto& arena = core::GlobalArenaManager::instance().get_arena();
        uint64_t frame_id = arena.begin_frame(core::getCurrentCUDAStream());
        auto arena_allocator = arena.get_allocator(frame_id, "gsplat.forward");
        try {

            // Full image dimensions
            const uint32_t full_image_height = static_cast<uint32_t>(viewpoint_camera.image_height());
            const uint32_t full_image_width = static_cast<uint32_t>(viewpoint_camera.image_width());

            // Render dimensions (0 = full image)
            const uint32_t image_width = (tile_width > 0) ? static_cast<uint32_t>(tile_width) : full_image_width;
            const uint32_t image_height = (tile_height > 0) ? static_cast<uint32_t>(tile_height) : full_image_height;

            const float* viewmat_ptr = viewpoint_camera.world_view_transform_ptr();

            // Prepared undistortion already supplies pinhole intrinsics and undistorted images.
            // Ignore the retained camera model and coefficients to avoid applying distortion twice.
            const bool undistorted = viewpoint_camera.is_undistort_prepared();
            const ::CameraModelType camera_model = undistorted ? CameraModelType::PINHOLE : static_cast<::CameraModelType>(static_cast<int>(viewpoint_camera.camera_model_type()));

            // Build K directly from intrinsics to avoid extra CUDA->CPU->CUDA roundtrips.
            const auto [fx, fy, cx, cy] = viewpoint_camera.get_intrinsics();
            float k00 = fx;
            float k11 = fy;
            float k02 = cx - static_cast<float>(tile_x_offset);
            float k12 = cy - static_cast<float>(tile_y_offset);

            // For equirectangular cameras in tile mode, encode tile info in K matrix.
            // The CUDA kernels read these values as:
            //   K[0][0] (focal_length.x) = full_image_width
            //   K[1][1] (focal_length.y) = full_image_height
            //   K[0][2] (principal_point.x) = tile_x_offset
            //   K[1][2] (principal_point.y) = tile_y_offset
            if (camera_model == CameraModelType::EQUIRECTANGULAR) {
                k00 = static_cast<float>(full_image_width);
                k11 = static_cast<float>(full_image_height);
                k02 = static_cast<float>(tile_x_offset);
                k12 = static_cast<float>(tile_y_offset);
            }

            core::Tensor K_tensor;

            // Raw parameters: kernels apply sigmoid/exp/normalize internally.
            auto ensure_contiguous = [](core::Tensor t) -> core::Tensor {
                return t.is_contiguous() ? t : t.contiguous();
            };
            auto means = ensure_contiguous(gaussian_model.get_means());
            auto opacities = ensure_contiguous(gaussian_model.opacity_raw());
            auto scales = ensure_contiguous(gaussian_model.scaling_raw());
            auto quats = ensure_contiguous(gaussian_model.rotation_raw());
            auto sh0 = ensure_contiguous(gaussian_model.sh0());
            auto shN = ensure_contiguous(gaussian_model.shN());
            const uint32_t sh_degree = static_cast<uint32_t>(gaussian_model.get_active_sh_degree());
            const uint32_t sh_layout_degree =
                static_cast<uint32_t>(gaussian_model.get_max_sh_degree());

            // Squeeze opacities if needed
            if (opacities.ndim() == 2 && opacities.shape()[1] == 1) {
                opacities = opacities.squeeze(-1);
                if (!opacities.is_contiguous()) {
                    opacities = opacities.contiguous();
                }
            }

            core::pin_operands({&means, &opacities, &scales, &quats, &sh0, &shN});

            // Current-stream-first (the caller's guard), tensor stream as
            // fallback — matches the lib-wide rule and the begin_frame stream,
            // so a metrics-thread render lands its kernels and consumers on the
            // same stream as the arena frame.
            const cudaStream_t fwd_stream = core::getCurrentCUDAStream()
                                                ? core::getCurrentCUDAStream()
                                                : means.stream();

            TemporalRasterTensors canonical;
            if (temporal) {
                canonical = {means, quats, opacities};
                auto pose = temporal_forward_pose(means, quats, opacities, *temporal, fwd_stream);
                means = std::move(pose.means);
                quats = std::move(pose.rotations);
                opacities = std::move(pose.logits);
            }

            const std::array<float, 9> K_host = {
                k00, 0.0f, k02,
                0.0f, k11, k12,
                0.0f, 0.0f, 1.0f};
            gsplat_thread_caches.staging.begin_frame();
            gsplat_thread_caches.staging.copy_to(
                gsplat_thread_caches.K, K_host.data(), 9, fwd_stream);
            K_tensor = gsplat_thread_caches.K;

            // Get raw pointers
            const float* means_ptr = means.ptr<float>();
            const float* opacities_ptr = opacities.ptr<float>();
            const float* scales_ptr = scales.ptr<float>();
            const float* quats_ptr = quats.ptr<float>();
            const float* sh0_ptr = sh0.ptr<float>();
            const float* shN_ptr = nullptr;
            const float* sh_value_bounds = nullptr;
            if (sh_degree > 0 && shN.is_valid() && shN.numel() > 0) {
                if (gaussian_model.shN_value_quantized() &&
                    gaussian_model.shN_value_bounds().is_valid()) {
                    const auto q16 = core::resolve_q16_bind_ptrs(gaussian_model);
                    shN_ptr = q16.codes;
                    sh_value_bounds = q16.bounds;
                } else {
                    if (shN.dtype() != core::DataType::Float32) {
                        LOG_ERROR(
                            "gsplat SH-rest requires Float32 or valid q16 codes+bounds; "
                            "refusing to reinterpret non-Float32 storage");
                        throw std::runtime_error(
                            "gsplat_rasterize_forward: unsupported SH-rest storage; "
                            "expected Float32 or valid q16 codes+bounds");
                    }
                    shN_ptr = shN.ptr<float>();
                }
            }

            // Background color and image pointers
            // bg_color and bg_image are mutually exclusive - use one or the other
            const bool use_bg_image = bg_image.is_valid() && !bg_image.is_empty();
            // The kernels read the background with the strides of the rendered region.
            if (use_bg_image &&
                (bg_image.ndim() != 3 || bg_image.shape()[0] != 3 || bg_image.shape()[1] != image_height ||
                 bg_image.shape()[2] != image_width)) {
                throw std::runtime_error(std::format(
                    "gsplat_rasterize_forward: background image {} does not match the {}x{} render",
                    bg_image.shape().str(), image_width, image_height));
            }
            const float* bg_color_ptr = nullptr;
            const float* bg_image_ptr = nullptr;

            if (use_bg_image) {
                // Use per-pixel background image - passed directly to gsplat kernel
                core::pin_operands({&bg_image});
                bg_image_ptr = bg_image.ptr<float>();
            } else if (bg_color.is_valid() && bg_color.numel() > 0) {
                core::pin_operands({&bg_color});
                bg_color_ptr = bg_color.ptr<float>();
            }

            // Settings
            const float eps2d = mip_filter ? kMipFilterDilation : kSplatDilation;
            constexpr float near_plane = 0.01f;
            constexpr float far_plane = 10000.0f;
            constexpr float radius_clip = 0.0f;
            constexpr uint32_t tile_size = 16;
            const bool calc_compensations = mip_filter;
            const float* K_ptr = K_tensor.ptr<float>();

            // Distortion coefficients. CPU tensors are uploaded through the
            // persistent pinned staging (distinct slots from K). Device tensors
            // are reused as-is.
            const core::Tensor radial_dist = viewpoint_camera.radial_distortion();
            const core::Tensor tangential_dist = viewpoint_camera.tangential_distortion();
            core::Tensor radial_cuda, tangential_cuda, thin_prism_cuda;
            const float* radial_ptr = nullptr;
            const float* tangential_ptr = nullptr;
            const float* thin_prism_ptr = nullptr;

            auto upload_fixed_dist = [&](const core::Tensor& src, const size_t fixed_size,
                                         core::Tensor& dest) {
                if (!src.is_valid() || src.numel() == 0) {
                    dest = {};
                    return;
                }
                if (src.ndim() != 1 || src.dtype() != core::DataType::Float32 ||
                    src.numel() > fixed_size) {
                    throw std::runtime_error("Invalid camera distortion coefficient tensor");
                }
                const size_t copy_n = src.numel();
                if (src.device() == core::Device::CUDA && src.is_contiguous() &&
                    copy_n == fixed_size) {
                    dest = src;
                    if (dest.stream() != fwd_stream) {
                        dest.set_stream(fwd_stream);
                    }
                    return;
                }
                core::Tensor host = src;
                if (!host.is_contiguous()) {
                    host = host.contiguous();
                }
                if (host.device() != core::Device::CPU) {
                    host = host.cpu();
                }
                std::array<float, 6> padded{};
                std::memcpy(padded.data(), host.ptr<float>(), copy_n * sizeof(float));
                gsplat_thread_caches.staging.copy_to(
                    dest, padded.data(), fixed_size, fwd_stream);
            };

            if (!undistorted) {
                switch (camera_model) {
                case CameraModelType::THIN_PRISM_FISHEYE:
                    if (radial_dist.is_valid() && radial_dist.numel() > 0) {
                        if (radial_dist.numel() != 4) {
                            throw std::runtime_error(
                                "Thin-prism fisheye requires four radial coefficients");
                        }
                        upload_fixed_dist(radial_dist, 4, gsplat_thread_caches.radial);
                        radial_cuda = gsplat_thread_caches.radial;
                    }
                    if (tangential_dist.is_valid() && tangential_dist.numel() > 0) {
                        if (tangential_dist.numel() != 4) {
                            throw std::runtime_error(
                                "Thin-prism fisheye requires four tangential and prism coefficients");
                        }
                        upload_fixed_dist(tangential_dist, 4, gsplat_thread_caches.thin_prism);
                        thin_prism_cuda = gsplat_thread_caches.thin_prism;
                    }
                    break;
                case CameraModelType::FISHEYE:
                    if (radial_dist.is_valid() && radial_dist.numel() > 0) {
                        upload_fixed_dist(radial_dist, 4, gsplat_thread_caches.radial);
                        radial_cuda = gsplat_thread_caches.radial;
                    }
                    break;
                case CameraModelType::PINHOLE: {
                    if (radial_dist.is_valid() && radial_dist.numel() > 0) {
                        const size_t radial_count = radial_dist.numel();
                        if (radial_count > 3 && radial_count != 6) {
                            throw std::runtime_error(
                                "Pinhole cameras require at most three polynomial radial coefficients or six rational radial coefficients");
                        }
                        upload_fixed_dist(radial_dist, 6, gsplat_thread_caches.radial);
                        radial_cuda = gsplat_thread_caches.radial;
                    }
                    if (tangential_dist.is_valid() && tangential_dist.numel() > 0) {
                        if (tangential_dist.numel() != 2) {
                            throw std::runtime_error(
                                "Pinhole cameras require two tangential coefficients");
                        }
                        upload_fixed_dist(tangential_dist, 2, gsplat_thread_caches.tangential);
                        tangential_cuda = gsplat_thread_caches.tangential;
                    }
                    break;
                }
                default:
                    break;
                }
            }
            if (radial_cuda.is_valid() && radial_cuda.numel() > 0) {
                radial_ptr = radial_cuda.ptr<float>();
            }
            if (tangential_cuda.is_valid() && tangential_cuda.numel() > 0) {
                tangential_ptr = tangential_cuda.ptr<float>();
            }
            if (thin_prism_cuda.is_valid() && thin_prism_cuda.numel() > 0) {
                thin_prism_ptr = thin_prism_cuda.ptr<float>();
            }

            UnscentedTransformParameters ut_params;

            // Calculate buffer dimensions
            const uint32_t N = static_cast<uint32_t>(means.shape()[0]);
            const uint32_t C = 1;                                   // Single camera
            const uint32_t K = (sh_degree + 1u) * (sh_degree + 1u); // active SH coefficients including sh0
            const uint32_t H = image_height;
            const uint32_t W = image_width;
            const uint32_t num_tiles_y = (H + tile_size - 1) / tile_size;
            const uint32_t num_tiles_x = (W + tile_size - 1) / tile_size;

            // Determine channels based on render mode
            uint32_t channels = 3;
            if (render_mode == GsplatRenderMode::D || render_mode == GsplatRenderMode::ED) {
                channels = 1;
            } else if (render_mode == GsplatRenderMode::RGB_D || render_mode == GsplatRenderMode::RGB_ED) {
                channels = 4;
            } else if (render_mode == GsplatRenderMode::RGB_D_N) {
                channels = 8;
            }

            // Geometry has zero background; only RGB contributes background color.
            core::Tensor feature_bg, feature_bg_image;
            if (channels != 3) {
                auto& cached_bg = gsplat_thread_caches.geometry_bg;
                if (!cached_bg.is_valid() || cached_bg.numel() != channels)
                    cached_bg = core::Tensor::empty({channels}, core::Device::CUDA);
                feature_bg = cached_bg;
                feature_bg.set_stream(fwd_stream);
                feature_bg.zero_();
                if (channels > 1 && bg_color_ptr) {
                    LFS_CUDA_CHECK(cudaMemcpyAsync(feature_bg.ptr<float>(), bg_color_ptr, 3 * sizeof(float), cudaMemcpyDeviceToDevice, fwd_stream));
                }
                bg_color_ptr = feature_bg.ptr<float>();
                if (use_bg_image) {
                    auto& cached_bg_image = gsplat_thread_caches.geometry_bg_image;
                    const core::TensorShape shape{channels, H, W};
                    if (!cached_bg_image.is_valid() || cached_bg_image.shape() != shape)
                        cached_bg_image = core::Tensor::empty(shape, core::Device::CUDA);
                    feature_bg_image = cached_bg_image;
                    feature_bg_image.set_stream(fwd_stream);
                    feature_bg_image.zero_();
                    if (channels > 1) {
                        LFS_CUDA_CHECK(cudaMemcpyAsync(feature_bg_image.ptr<float>(), bg_image_ptr, 3ULL * H * W * sizeof(float), cudaMemcpyDeviceToDevice, fwd_stream));
                    }
                    bg_image_ptr = feature_bg_image.ptr<float>();
                }
            }

            // Calculate total memory needed (with alignment)
            auto align = [](size_t size, size_t alignment = 128) {
                return (size + alignment - 1) & ~(alignment - 1);
            };

            // Buffer sizes in bytes
            const size_t radii_size = align(C * N * 2 * sizeof(int32_t));
            const size_t means2d_size = align(C * N * 2 * sizeof(float));
            const size_t depths_size = align(C * N * sizeof(float));
            const size_t dirs_size = (sh_degree > 0) ? align(C * N * 3 * sizeof(float)) : 0;
            const size_t conics_size = align(C * N * 3 * sizeof(float));
            // The mip filter writes the compensations and, after them, the dilations.
            const size_t compensations_size = calc_compensations ? align(2 * C * N * sizeof(float)) : 0;
            const size_t tiles_per_gauss_size = align(C * N * sizeof(int32_t));
            const size_t tile_offsets_size =
                align((C * num_tiles_y * num_tiles_x + 1u) * sizeof(int32_t));
            const size_t colors_size = align(C * N * channels * sizeof(float));
            const size_t last_ids_size = align(C * H * W * sizeof(int32_t));

            const size_t total_size = radii_size + means2d_size + depths_size + dirs_size +
                                      conics_size + compensations_size + tiles_per_gauss_size +
                                      tile_offsets_size + colors_size + last_ids_size;

            // Allocate from arena
            char* blob = arena_allocator(total_size);
            if (blob == nullptr) {
                throw lfs::Exception(lfs::make_error(lfs::ErrorInit{
                    .code = lfs::ErrorCode::ResourceExhausted,
                    .domain = lfs::ErrorDomain::CUDA,
                    .user_message = "Ran out of GPU memory while rendering during training.",
                    .detail = std::format("gsplat forward arena allocation failed ({} bytes)", total_size),
                    .detection = LFS_SOURCE_SITE_CURRENT(),
                }));
            }

            // Carve out buffers (aligned)
            char* ptr = blob;
            auto* radii_ptr_out = reinterpret_cast<int32_t*>(ptr);
            ptr += radii_size;
            auto* means2d_ptr_out = reinterpret_cast<float*>(ptr);
            ptr += means2d_size;
            auto* depths_ptr_out = reinterpret_cast<float*>(ptr);
            ptr += depths_size;
            auto* dirs_ptr_out = reinterpret_cast<float*>(ptr);
            ptr += dirs_size;
            auto* conics_ptr_out = reinterpret_cast<float*>(ptr);
            ptr += conics_size;
            float* compensations_ptr_out = nullptr;
            float* dilations_ptr_out = nullptr;
            if (calc_compensations) {
                compensations_ptr_out = reinterpret_cast<float*>(ptr);
                dilations_ptr_out = compensations_ptr_out + C * N;
                ptr += compensations_size;
            }
            auto* tiles_per_gauss_ptr = reinterpret_cast<int32_t*>(ptr);
            ptr += tiles_per_gauss_size;
            auto* tile_offsets_ptr_out = reinterpret_cast<int32_t*>(ptr);
            ptr += tile_offsets_size;
            auto* colors_ptr_out = reinterpret_cast<float*>(ptr);
            ptr += colors_size;
            auto* last_ids_ptr_out = reinterpret_cast<int32_t*>(ptr);

            auto& cached_image_chw = gsplat_thread_caches.image_chw;
            auto& cached_alpha_chw = gsplat_thread_caches.alpha_chw;
            auto& cached_depth_chw = gsplat_thread_caches.depth_chw;
            const core::TensorShape image_shape = {
                static_cast<size_t>(channels), static_cast<size_t>(H), static_cast<size_t>(W)};
            if (!cached_image_chw.is_valid() || cached_image_chw.shape() != image_shape) {
                cached_image_chw = core::Tensor::empty(image_shape, core::Device::CUDA, core::DataType::Float32);
            }
            if (cached_image_chw.stream() != fwd_stream) {
                cached_image_chw.set_stream(fwd_stream);
            }
            const core::TensorShape alpha_shape = {1UL, static_cast<size_t>(H), static_cast<size_t>(W)};
            if (!cached_alpha_chw.is_valid() || cached_alpha_chw.shape() != alpha_shape) {
                cached_alpha_chw = core::Tensor::empty(alpha_shape, core::Device::CUDA, core::DataType::Float32);
            }
            if (cached_alpha_chw.stream() != fwd_stream) {
                cached_alpha_chw.set_stream(fwd_stream);
            }
            float* const render_colors_ptr_out = cached_image_chw.ptr<float>();
            float* const render_alphas_ptr_out = cached_alpha_chw.ptr<float>();

            // Setup result struct
            gsplat_lfs::RasterizeWithSHResult result{
                .render_colors = render_colors_ptr_out,
                .render_alphas = render_alphas_ptr_out,
                .radii = radii_ptr_out,
                .means2d = means2d_ptr_out,
                .depths = depths_ptr_out,
                .colors = colors_ptr_out,
                .dirs = (sh_degree > 0) ? dirs_ptr_out : nullptr,
                .conics = conics_ptr_out,
                .tiles_per_gauss = tiles_per_gauss_ptr,
                .tile_offsets = tile_offsets_ptr_out,
                .last_ids = last_ids_ptr_out,
                .compensations = compensations_ptr_out,
                .dilations = dilations_ptr_out,
                .isect_ids = nullptr,
                .flatten_ids = nullptr,
                .n_isects = 0};

            // Call raw pointer forward API
            gsplat_lfs::rasterize_from_world_with_sh_fwd(
                means_ptr,
                quats_ptr,
                scales_ptr,
                opacities_ptr,
                sh0_ptr,
                shN_ptr,
                sh_degree,
                sh_layout_degree,
                bg_color_ptr,
                bg_image_ptr, // per-pixel background image
                nullptr,      // masks
                N,
                C,
                K,
                image_width,
                image_height,
                tile_size,
                viewmat_ptr,
                nullptr, // viewmats1 (rolling shutter)
                K_ptr,
                camera_model,
                eps2d,
                near_plane,
                far_plane,
                radius_clip,
                scaling_modifier,
                calc_compensations,
                static_cast<int>(render_mode),
                ut_params,
                ShutterType::GLOBAL,
                radial_ptr,
                tangential_ptr,
                thin_prism_ptr,
                result,
                fwd_stream, sh_value_bounds, surface_depth);
            // isect_ids / flatten_ids are borrowed from the TLS VMM cache —
            // never transfer ownership or free on error paths.

            RenderOutput render_output;
            render_output.alpha = cached_alpha_chw;

            switch (render_mode) {
            case GsplatRenderMode::RGB:
                render_output.image = cached_image_chw;
                break;
            case GsplatRenderMode::D:
                render_output.depth = cached_image_chw;
                break;
            case GsplatRenderMode::ED: {
                const core::TensorShape depth_shape = {1UL, static_cast<size_t>(H), static_cast<size_t>(W)};
                if (!cached_depth_chw.is_valid() || cached_depth_chw.shape() != depth_shape ||
                    cached_depth_chw.stream() != fwd_stream) {
                    cached_depth_chw = core::Tensor::empty(depth_shape, core::Device::CUDA, core::DataType::Float32);
                    if (cached_depth_chw.stream() != fwd_stream)
                        cached_depth_chw.set_stream(fwd_stream);
                }
                render_output.depth = cached_image_chw.div(cached_alpha_chw.clamp_min(1e-10f));
                break;
            }
            case GsplatRenderMode::RGB_D_N:
                render_output.normal = cached_image_chw.slice(0, 4, 7);
                [[fallthrough]];
            case GsplatRenderMode::RGB_D:
                render_output.image = cached_image_chw.slice(0, 0, 3);
                render_output.depth = cached_image_chw.slice(0, 3, 4);
                break;
            case GsplatRenderMode::RGB_ED: {
                render_output.image = cached_image_chw.slice(0, 0, 3);
                auto accum_depth = cached_image_chw.slice(0, 3, 4);
                render_output.depth = accum_depth.div(cached_alpha_chw.clamp_min(1e-10f));
                break;
            }
            }

            // NOTE: Background image blending is now handled inside gsplat kernel directly
            // No post-blending needed - bg_image participates in compositing

            render_output.width = static_cast<int>(image_width);
            render_output.height = static_cast<int>(image_height);

            // Build context for backward - store raw pointers
            GsplatRasterizeContext ctx;
            if (channels == 8) {
                auto& rays = gsplat_thread_caches.camera_rays;
                const core::TensorShape shape{H, W, 3UL};
                if (!rays.is_valid() || rays.shape() != shape)
                    rays = core::Tensor::empty(shape, core::Device::CUDA);
                ctx.camera_rays = rays;
                ctx.camera_rays.set_stream(fwd_stream);
                gsplat_lfs::geometry_camera_rays(ctx.camera_rays.ptr<float>(), W, H, K_ptr,
                                                 camera_model, radial_ptr, tangential_ptr, thin_prism_ptr, fwd_stream);
            }

            // Store raw pointers directly (arena memory stays valid until end_frame)
            ctx.render_colors_ptr = render_colors_ptr_out;
            ctx.render_alphas_ptr = render_alphas_ptr_out;
            ctx.radii_ptr = radii_ptr_out;
            ctx.means2d_ptr = means2d_ptr_out;
            ctx.depths_ptr = depths_ptr_out;
            ctx.colors_ptr = colors_ptr_out;
            ctx.dirs_ptr = (sh_degree > 0) ? dirs_ptr_out : nullptr;
            ctx.tile_offsets_ptr = tile_offsets_ptr_out;
            ctx.last_ids_ptr = last_ids_ptr_out;
            ctx.compensations_ptr = compensations_ptr_out;
            ctx.dilations_ptr = dilations_ptr_out;
            ctx.conics_ptr = conics_ptr_out;

            // Borrowed TLS VMM pointers (valid through backward; do not free)
            ctx.isect_ids_ptr = result.isect_ids;
            ctx.flatten_ids_ptr = result.flatten_ids;
            ctx.n_isects = result.n_isects;
            ctx.batches = std::move(result.batches);
            ctx.tiles_per_gauss_ptr = tiles_per_gauss_ptr;
            ctx.n_sort = result.n_sort;

            // Save input tensors for backward (these are references, not copies)
            ctx.means = means;
            if (temporal) {
                ctx.temporal = *temporal;
                ctx.canonical = std::move(canonical);
            }
            ctx.quats = quats;
            ctx.scales = scales;
            ctx.opacities = opacities;
            ctx.sh0 = sh0;
            ctx.shN = shN;
            ctx.shN_value_bounds = gaussian_model.shN_value_bounds();
            ctx.shN_ptr = shN_ptr;
            ctx.shN_bounds_ptr = sh_value_bounds;

            // Store camera pointers
            ctx.viewmat_ptr = viewmat_ptr;
            ctx.cam_position_ptr = viewpoint_camera.cam_position_ptr();
            ctx.K_ptr = K_ptr;
            ctx.K_tensor = K_tensor;
            ctx.bg_color = channels == 3 ? bg_color : feature_bg;
            ctx.bg_image = channels == 3 ? bg_image : feature_bg_image; // Save bg_image for backward pass

            // Distortion coefficients
            ctx.radial_ptr = radial_ptr;
            ctx.tangential_ptr = tangential_ptr;
            ctx.thin_prism_ptr = thin_prism_ptr;
            ctx.radial_cuda = radial_cuda;
            ctx.tangential_cuda = tangential_cuda;
            ctx.thin_prism_cuda = thin_prism_cuda;

            // Save settings
            ctx.N = N;
            ctx.K_sh = K;
            ctx.channels = channels;
            ctx.sh_degree = sh_degree;
            ctx.sh_layout_degree = sh_layout_degree;
            ctx.image_width = image_width;
            ctx.image_height = image_height;
            ctx.tile_size = tile_size;
            ctx.tile_width = num_tiles_x;
            ctx.tile_height = num_tiles_y;
            ctx.eps2d = eps2d;
            ctx.near_plane = near_plane;
            ctx.far_plane = far_plane;
            ctx.radius_clip = radius_clip;
            ctx.scaling_modifier = scaling_modifier;
            ctx.calc_compensations = calc_compensations;
            ctx.surface_depth = surface_depth;
            ctx.render_mode = render_mode;
            ctx.camera_model = camera_model;
            ctx.frame_id = frame_id;
            ctx.stream = fwd_stream;
            ctx.render_tile_x_offset = tile_x_offset;
            ctx.render_tile_y_offset = tile_y_offset;
            ctx.render_tile_width = tile_width;
            ctx.render_tile_height = tile_height;

            return std::pair{render_output, ctx};
        } catch (const lfs::Exception& exception) {
            arena.end_frame(frame_id, core::getCurrentCUDAStream());
            auto error = exception.error();
            lfs::SmallFields fields;
            fields.add("camera", viewpoint_camera.image_name());
            throw lfs::Exception(std::move(error).with_context(
                "gsplat_rasterize_forward", LFS_SOURCE_SITE_CURRENT(), std::move(fields)));
        } catch (...) {
            // Isect buffers belong to the TLS VMM cache; only unwind the arena.
            // End on the same stream begin_frame used (same guard → same value),
            // not the streamless device-sync path, so the arena frame chain stays
            // intact for the next frame instead of falling back to a full sync.
            arena.end_frame(frame_id, core::getCurrentCUDAStream());
            throw;
        }
    }

    void gsplat_rasterize_backward(
        const GsplatRasterizeContext& ctx,
        const core::Tensor& grad_image,
        const core::Tensor& grad_alpha,
        core::SplatData& gaussian_model,
        AdamOptimizer& optimizer,
        const core::Tensor& pixel_error_map,
        const core::Tensor& edge_weight_map,
        core::Tensor edge_score_out,
        const core::Tensor& grad_depth,
        const core::Tensor& grad_normal,
        float flatten_weight,
        TemporalRasterTensors* temporal_gradient_scratch,
        bool value_only_geometry_grad) {

        // Get arena for temporary allocations
        auto& arena = core::GlobalArenaManager::instance().get_arena();
        auto arena_allocator = arena.get_allocator(ctx.frame_id, "gsplat.backward");
        // Run the backward work + arena frame release on the exact stream the
        // forward began the frame on (ctx.stream), so begin_frame and end_frame
        // chain on the same stream rather than relying on the caller's guard
        // matching. Falls back to the current/tensor stream only if unset.
        const cudaStream_t stream = ctx.stream
                                        ? ctx.stream
                                        : (core::getCurrentCUDAStream()
                                               ? core::getCurrentCUDAStream()
                                               : ctx.means.stream());
        try {
            // A caller may produce loss gradients on a different stream from
            // the saved forward context. Order every raw-pointer read explicitly.
            for (const auto* gradient : {&grad_image, &grad_alpha, &grad_depth, &grad_normal}) {
                if (gradient->is_valid() && gradient->numel() > 0) {
                    gradient->sync_to_stream(stream);
                }
            }

            const uint32_t N = ctx.N;
            const uint32_t K = ctx.K_sh;
            const uint32_t H = ctx.image_height;
            const uint32_t W = ctx.image_width;
            const uint32_t channels = ctx.channels;

            // Pixel-error densification input ([H, W] or [1, H, W])
            const auto densification_rows = gaussian_model.densification_rows(N);
            const bool update_densification_info = densification_rows.error != nullptr;
            core::Tensor error_map_2d;
            if (update_densification_info && pixel_error_map.is_valid() && pixel_error_map.numel() > 0) {
                error_map_2d = pixel_error_map;
                if (error_map_2d.ndim() == 3 && error_map_2d.shape()[0] == 1) {
                    error_map_2d = error_map_2d.squeeze(0);
                }
                assert(error_map_2d.ndim() == 2 &&
                       static_cast<uint32_t>(error_map_2d.shape()[0]) == H &&
                       static_cast<uint32_t>(error_map_2d.shape()[1]) == W &&
                       "pixel_error_map must have shape [H, W] or [1, H, W]");
                if (error_map_2d.device() != core::Device::CUDA) {
                    error_map_2d = error_map_2d.cuda();
                }
                if (!error_map_2d.is_contiguous()) {
                    error_map_2d = error_map_2d.contiguous();
                }
            }
            const float* const pixel_error_map_ptr = (update_densification_info && error_map_2d.is_valid())
                                                         ? error_map_2d.ptr<float>()
                                                         : nullptr;
            // Calculate sizes for arena allocation
            auto align = [](size_t size, size_t alignment = 128) {
                return (size + alignment - 1) & ~(alignment - 1);
            };

            const bool have_color_grad = channels == 3 && grad_image.is_valid() && grad_image.numel() > 0;
            const bool expected_depth = ctx.render_mode == GsplatRenderMode::ED || ctx.render_mode == GsplatRenderMode::RGB_ED;
            const bool have_alpha_grad = !expected_depth && grad_alpha.is_valid() && grad_alpha.numel() > 0;
            size_t v_render_colors_size = have_color_grad ? 0 : align(H * W * channels * sizeof(float));
            size_t v_render_alphas_size = have_alpha_grad ? 0 : align(H * W * sizeof(float));
            // Gaussian gradients add straight into the optimizer's gradients.
            // Stage posed gradients for the temporal chain rule, or means alone for densification.
            const bool stage_densification = densification_rows.weight != nullptr && pixel_error_map_ptr == nullptr;
            const bool stage_temporal = ctx.temporal.has_value() && N != 0;
            const bool stage_means = stage_temporal || stage_densification;
            const size_t v_means_size = stage_means ? align(N * 3 * sizeof(float)) : 0;
            const size_t v_quats_size = stage_temporal ? align(N * 4 * sizeof(float)) : 0;
            const size_t v_opacities_size = stage_temporal ? align(N * sizeof(float)) : 0;
            if (stage_temporal && !ctx.temporal->gradient.is_valid())
                throw std::invalid_argument("Temporal backward requires a motion gradient buffer");

            size_t total_bwd_size = v_render_colors_size + v_render_alphas_size + v_means_size +
                                    v_quats_size + v_opacities_size;

            char* bwd_blob = total_bwd_size > 0 ? arena_allocator(total_bwd_size) : nullptr;
            if (total_bwd_size > 0 && bwd_blob == nullptr) {
                throw lfs::Exception(lfs::make_error(lfs::ErrorInit{
                    .code = lfs::ErrorCode::ResourceExhausted,
                    .domain = lfs::ErrorDomain::CUDA,
                    .user_message = "Ran out of GPU memory during training backward.",
                    .detail = std::format("gsplat backward arena allocation failed ({} bytes)", total_bwd_size),
                    .detection = LFS_SOURCE_SITE_CURRENT(),
                }));
            }

            // Carve out backward buffers
            char* bwd_ptr = bwd_blob;
            float* v_render_colors_ptr = nullptr;
            float* v_render_alphas_ptr = nullptr;
            if (!have_color_grad) {
                v_render_colors_ptr = reinterpret_cast<float*>(bwd_ptr);
                bwd_ptr += v_render_colors_size;
            } else {
                v_render_colors_ptr = const_cast<float*>(grad_image.ptr<float>());
            }
            if (!have_alpha_grad) {
                v_render_alphas_ptr = reinterpret_cast<float*>(bwd_ptr);
                bwd_ptr += v_render_alphas_size;
            } else {
                v_render_alphas_ptr = const_cast<float*>(grad_alpha.ptr<float>());
            }
            auto& means_grad = optimizer.get_grad(ParamType::Means);
            auto& rotation_grad = optimizer.get_grad(ParamType::Rotation);
            auto& scaling_grad = optimizer.get_grad(ParamType::Scaling);
            auto& opacity_grad = optimizer.get_grad(ParamType::Opacity);
            for (auto* grad : {&means_grad, &rotation_grad, &scaling_grad, &opacity_grad}) {
                grad->set_stream(stream);
            }
            float* const v_means_ptr = stage_means ? reinterpret_cast<float*>(bwd_ptr) : means_grad.ptr<float>();
            float* const v_quats_ptr = stage_temporal ? reinterpret_cast<float*>(bwd_ptr + v_means_size) : rotation_grad.ptr<float>();
            float* const v_scales_ptr = scaling_grad.ptr<float>();
            float* const v_opacities_ptr = stage_temporal ? reinterpret_cast<float*>(bwd_ptr + v_means_size + v_quats_size) : opacity_grad.ptr<float>();

            if (total_bwd_size > 0) {
                LFS_CUDA_CHECK_MSG(
                    cudaMemsetAsync(bwd_blob, 0, total_bwd_size, stream),
                    "gsplat backward gradient arena clear");
            }

            if (channels != 3) {
                const size_t plane_bytes = static_cast<size_t>(H) * W * sizeof(float);
                auto copy_grad = [&](const core::Tensor& grad, int offset, int count) {
                    if (!grad.is_valid() || grad.numel() == 0)
                        return;
                    LFS_ASSERT_MSG(grad.numel() == static_cast<size_t>(count) * H * W && grad.is_contiguous(), "GUT geometry gradient shape mismatch");
                    core::pin_operands({&grad});
                    LFS_CUDA_CHECK(cudaMemcpyAsync(v_render_colors_ptr + static_cast<size_t>(offset) * H * W,
                                                   grad.ptr<float>(), count * plane_bytes, cudaMemcpyDeviceToDevice, stream));
                };
                if (channels > 1)
                    copy_grad(grad_image, 0, 3);
                copy_grad(grad_depth, channels == 1 ? 0 : 3, 1);
                if (channels == 8)
                    copy_grad(grad_normal, 4, 3);
                if (expected_depth) {
                    if (grad_alpha.is_valid() && grad_alpha.numel()) {
                        core::pin_operands({&grad_alpha});
                        LFS_CUDA_CHECK(cudaMemcpyAsync(v_render_alphas_ptr, grad_alpha.ptr<float>(), plane_bytes, cudaMemcpyDeviceToDevice, stream));
                    }
                    const size_t depth_offset = channels == 1 ? 0 : 3ULL * H * W;
                    gsplat_lfs::expected_depth_bwd(
                        ctx.render_colors_ptr + depth_offset, ctx.render_alphas_ptr,
                        v_render_colors_ptr + depth_offset,
                        value_only_geometry_grad ? nullptr : v_render_alphas_ptr, H * W, stream);
                }
            }
            UnscentedTransformParameters ut_params;

            // Get background color and image pointers (same as forward)
            const bool use_bg_image = ctx.bg_image.is_valid() && !ctx.bg_image.is_empty();
            const float* bg_color_ptr = nullptr;
            const float* bg_image_ptr = nullptr;

            if (use_bg_image) {
                // Use per-pixel background image
                bg_image_ptr = ctx.bg_image.ptr<float>();
            } else if (ctx.bg_color.is_valid() && ctx.bg_color.numel() > 0) {
                bg_color_ptr = ctx.bg_color.ptr<float>();
            }

            const bool edge_scoring =
                edge_weight_map.is_valid() && edge_score_out.is_valid() &&
                edge_weight_map.device() == core::Device::CUDA &&
                edge_score_out.device() == core::Device::CUDA &&
                edge_weight_map.dtype() == core::DataType::Float32 &&
                edge_score_out.dtype() == core::DataType::Float32 &&
                edge_weight_map.ndim() == 2 && edge_score_out.ndim() == 1 &&
                edge_weight_map.shape()[0] == static_cast<size_t>(H) &&
                edge_weight_map.shape()[1] == static_cast<size_t>(W) &&
                edge_score_out.numel() == static_cast<size_t>(N);
            const float* const edge_weight_map_ptr =
                edge_scoring ? edge_weight_map.ptr<float>() : nullptr;
            float* const edge_score_out_ptr =
                edge_scoring ? edge_score_out.ptr<float>() : nullptr;

            // SH gradients add straight into the optimizer's sh0 / shN
            // gradients; an [N, K, 3] staging buffer would cost 192 B per
            // Gaussian at degree 3.
            gsplat_lfs::ShGradientTarget sh_grads;
            {
                auto& sh0_grad = optimizer.get_grad(ParamType::Sh0);
                sh0_grad.set_stream(stream);
                sh_grads.sh0 = sh0_grad.ptr<float>();
                if (K > 1) {
                    auto& shN_grad = optimizer.get_grad(ParamType::ShN);
                    if (shN_grad.is_valid() && shN_grad.numel() > 0) {
                        shN_grad.set_stream(stream);
                        sh_grads.shN = shN_grad.ptr<float>();
                        sh_grads.shN_slots = lfs::core::sh_float4_slots_for_rest(
                            static_cast<std::uint32_t>(gaussian_model.max_sh_coeffs_rest()));
                    }
                }
            }

            // Call backward with raw pointers
            gsplat_lfs::rasterize_from_world_with_sh_bwd(
                ctx.means.ptr<float>(),
                ctx.quats.ptr<float>(),
                ctx.scales.ptr<float>(),
                ctx.opacities.ptr<float>(),
                ctx.sh0.ptr<float>(),
                ctx.shN_ptr,
                ctx.sh_degree,
                ctx.sh_layout_degree,
                bg_color_ptr,
                bg_image_ptr, // per-pixel background image
                nullptr,      // masks
                N,
                1, // C
                K,
                ctx.image_width,
                ctx.image_height,
                ctx.tile_size,
                ctx.viewmat_ptr,
                nullptr, // viewmats1
                ctx.K_ptr,
                ctx.camera_model,
                ctx.eps2d,
                ctx.near_plane,
                ctx.far_plane,
                ctx.radius_clip,
                ctx.scaling_modifier,
                ctx.calc_compensations,
                static_cast<int>(ctx.render_mode),
                ut_params,
                ShutterType::GLOBAL,
                ctx.radial_ptr,
                ctx.tangential_ptr,
                ctx.thin_prism_ptr,
                ctx.render_alphas_ptr,
                ctx.last_ids_ptr,
                ctx.tile_offsets_ptr,
                ctx.flatten_ids_ptr,
                // Batched contexts have no retained list; backward replays each leaf.
                static_cast<uint32_t>(ctx.n_sort),
                ctx.colors_ptr,
                ctx.dirs_ptr,
                ctx.radii_ptr,
                ctx.means2d_ptr,
                ctx.depths_ptr,
                ctx.compensations_ptr,
                ctx.dilations_ptr,
                v_render_colors_ptr,
                v_render_alphas_ptr,
                v_means_ptr,
                v_quats_ptr,
                v_scales_ptr,
                v_opacities_ptr,
                nullptr, // SH gradients: sh_grads
                densification_rows.weight,
                densification_rows.error,
                pixel_error_map_ptr,
                edge_weight_map_ptr,
                edge_score_out_ptr,
                stream, ctx.batches, ctx.tiles_per_gauss_ptr, ctx.shN_bounds_ptr, sh_grads,
                ctx.surface_depth, value_only_geometry_grad, ctx.conics_ptr);

            gsplat_lfs::flatten_scale_grad(ctx.scales.ptr<float>(), v_scales_ptr, N, flatten_weight, stream);
            if (!stage_temporal)
                optimizer.set_ray_depth_view(ctx.cam_position_ptr, ctx.far_plane);

            if (stage_temporal) {
                if (temporal_gradient_scratch) {
                    auto& scratch = *temporal_gradient_scratch;
                    if (!scratch.means.is_valid() ||
                        scratch.means.shape() != ctx.means.shape() ||
                        scratch.rotations.shape() != ctx.quats.shape() ||
                        scratch.logits.shape() != ctx.opacities.shape()) {
                        const core::CUDAStreamGuard guard(stream);
                        scratch = {core::Tensor::zeros_like(ctx.means),
                                   core::Tensor::zeros_like(ctx.quats),
                                   core::Tensor::zeros_like(ctx.opacities)};
                    }
                    for (auto* tensor : {&scratch.means, &scratch.rotations, &scratch.logits})
                        tensor->sync_to_stream(stream);
                    kernels::launch_grad_accumulate(scratch.means.ptr<float>(), v_means_ptr, N * 3, stream);
                    kernels::launch_grad_accumulate(scratch.rotations.ptr<float>(), v_quats_ptr, N * 4, stream);
                    kernels::launch_grad_accumulate(scratch.logits.ptr<float>(), v_opacities_ptr, N, stream);
                    for (auto* tensor : {&scratch.means, &scratch.rotations, &scratch.logits})
                        tensor->set_stream(stream);
                } else {
                    accumulate_temporal_gradients(ctx.canonical, *ctx.temporal,
                                                  {v_means_ptr, v_quats_ptr, v_opacities_ptr},
                                                  means_grad, rotation_grad, opacity_grad, stream);
                }
            } else if (stage_means) {
                kernels::launch_grad_accumulate(means_grad.ptr<float>(), v_means_ptr, N * 3, stream);
            }
            if (stage_densification) {
                gaussian_model._densification_info.set_stream(stream);
                kernels::launch_grad_norm_accumulate(
                    densification_rows.weight,
                    v_means_ptr,
                    N,
                    stream);
            }

            // Projection is shared by all tile batches. Publish only after the
            // complete backward succeeds, while its full-frame radii are alive.
            // Inference and strategies that do not request this metric do no work.
            auto& shares = gaussian_model._max_screen_share;
            if (optimizer.collect_projected_screen_share() &&
                shares.is_valid() && shares.numel() == N && N > 0) {
                shares.sync_to_stream(stream);
                kernels::launch_accumulate_projected_screen_share(
                    ctx.radii_ptr, ctx.means2d_ptr, shares.ptr<float>(), N, W, H, stream);
                shares.set_stream(stream);
            }

            // Isect/flatten ids stay in the TLS VMM cache for the next forward.
            // Arena still ends with the frame.
            arena.end_frame(ctx.frame_id, stream);
        } catch (...) {
            arena.end_frame(ctx.frame_id, stream);
            throw;
        }
    }

    bool release_gsplat_rasterizer_thread_local_caches() noexcept {
        gsplat_thread_caches.staging.release();
        gsplat_thread_caches.K = {};
        gsplat_thread_caches.radial = {};
        gsplat_thread_caches.tangential = {};
        gsplat_thread_caches.thin_prism = {};
        gsplat_thread_caches.image_chw = {};
        gsplat_thread_caches.alpha_chw = {};
        gsplat_thread_caches.depth_chw = {};
        gsplat_thread_caches.camera_rays = {};
        gsplat_thread_caches.geometry_bg = {};
        gsplat_thread_caches.geometry_bg_image = {};
        return !gsplat_thread_caches.K.is_valid() &&
               !gsplat_thread_caches.image_chw.is_valid() &&
               !gsplat_thread_caches.alpha_chw.is_valid() &&
               !gsplat_thread_caches.depth_chw.is_valid();
    }

    namespace {
        // main-thread TLS gsplat caches released before pool shutdown.
        const bool g_gsplat_tls_release_hook_registered = [] {
            lfs::core::register_gpu_pre_shutdown_hook([]() noexcept {
                (void)release_gsplat_rasterizer_thread_local_caches();
                (void)gsplat_lfs::release_intersect_thread_local_cache();
            });
            return true;
        }();
    } // namespace

} // namespace lfs::training
