/* SPDX-FileCopyrightText: 2025 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "gsplat_rasterizer_cuda.hpp"
#include "core/crash_handler.hpp"
#include "core/cuda/memory_arena.hpp"
#include "core/cuda_error.hpp"
#include "core/error.hpp"
#include "core/logger.hpp"
#include "core/splat_exportable_storage.hpp"
#include "core/tensor/backend/cuda/runtime/cuda_stream_context.hpp"
#include "gsplat/GeometryFeatures.h"
#include "gsplat/Ops.h"
#include "lfs/training/ops/registry.hpp"
#include "lfs/training/splat_dilation.hpp"
#include "lfs/training/vram_ledger.hpp"
#include "training/kernels/densification_kernels.hpp"
#include "training/kernels/grad_alpha.hpp"
#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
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
                        {n}, core::Device::GPU, core::DataType::Float32);
                }
                if (dest.stream() != stream) {
                    dest.set_stream(stream);
                }
                LFS_CUDA_CHECK(cudaMemcpyAsync(
                    dest.ptr<float>(), slot, n * sizeof(float),
                    cudaMemcpyHostToDevice, stream));
            }
        };

        struct GsplatCaches {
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

        struct CudaGsplatState : lfs::gpu_ops::BackendState {
            GsplatCaches caches;
            gsplat_lfs::Workspace workspace;
            GsplatRasterizeContext frame;
            bool live = false;
            ~CudaGsplatState() override {
                if (live) {
                    core::GlobalArenaManager::instance().get_arena().end_frame(frame.frame_id, frame.stream);
                }
            }
        };

        CudaGsplatState& state_of(lfs::gpu_ops::GsplatSaved& saved) {
            if (!saved.backend)
                throw std::logic_error("gsplat raster op called without a created state");
            return static_cast<CudaGsplatState&>(*saved.backend);
        }
    } // namespace

    lfs::gpu_ops::State gsplat_create() {
        return std::make_unique<CudaGsplatState>();
    }

    lfs::gpu_ops::RasterResult gsplat_forward(
        lfs::gpu_ops::GsplatSaved& saved, const lfs::gpu_ops::SplatInputs& splats,
        const core::Tensor& view, const core::Tensor& radial_dist,
        const core::Tensor& tangential_dist, const core::Tensor& bg_color,
        const core::Tensor& bg_image, const lfs::gpu_ops::GsplatParams& params,
        const lfs::gpu_ops::RenderOutputs& output) {
        auto& state = state_of(saved);
        gsplat_release(saved);
        auto& caches = state.caches;
        const auto tile_x_offset = params.tile_x;
        const auto tile_y_offset = params.tile_y;
        const auto tile_width = params.tile_w;
        const auto tile_height = params.tile_h;
        const auto scaling_modifier = params.scaling_modifier;
        const auto antialiased = params.antialiased;
        const auto render_mode = params.render_mode;
        // Begin arena frame for memory allocation
        auto& arena = core::GlobalArenaManager::instance().get_arena();
        uint64_t frame_id = arena.begin_frame(core::getCurrentCUDAStream());
        auto arena_allocator = arena.get_allocator(frame_id, "gsplat.forward");
        try {

            // Full image dimensions
            const uint32_t full_image_height = static_cast<uint32_t>(params.full_image.h);
            const uint32_t full_image_width = static_cast<uint32_t>(params.full_image.w);

            // Render dimensions (0 = full image)
            const uint32_t image_width = (tile_width > 0) ? static_cast<uint32_t>(tile_width) : full_image_width;
            const uint32_t image_height = (tile_height > 0) ? static_cast<uint32_t>(tile_height) : full_image_height;

            auto world_view_transform = view;

            const ::CameraModelType camera_model = static_cast<::CameraModelType>(params.camera_model);
            const auto [fx, fy, cx, cy] = params.intrinsics;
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
            auto means = ensure_contiguous(splats.means);
            auto opacities = ensure_contiguous(splats.raw_opacities);
            auto scales = ensure_contiguous(splats.raw_scales);
            auto quats = ensure_contiguous(splats.raw_rotations);
            auto sh0 = ensure_contiguous(splats.sh0);
            auto shN = ensure_contiguous(splats.shN);
            const uint32_t sh_degree = static_cast<uint32_t>(std::sqrt(params.sh.active_bases)) - 1;
            const uint32_t sh_layout_degree = static_cast<uint32_t>(std::sqrt(params.sh.layout_bases)) - 1;

            // Squeeze opacities if needed
            if (opacities.ndim() == 2 && opacities.shape()[1] == 1) {
                opacities = opacities.squeeze(-1);
                if (!opacities.is_contiguous()) {
                    opacities = opacities.contiguous();
                }
            }

            core::pin_operands({&means, &opacities, &scales, &quats, &sh0, &shN});

            // Camera and model inputs share the forward execution queue.
            const cudaStream_t fwd_stream = core::getCurrentCUDAStream();
            core::prepare_inputs_for_stream({&means, &opacities, &scales, &quats, &sh0, &shN, &world_view_transform}, fwd_stream);
            const float* viewmat_ptr = world_view_transform.ptr<float>();

            const std::array<float, 9> K_host = {
                k00, 0.0f, k02,
                0.0f, k11, k12,
                0.0f, 0.0f, 1.0f};
            caches.staging.begin_frame();
            caches.staging.copy_to(
                caches.K, K_host.data(), 9, fwd_stream);
            K_tensor = caches.K;

            // Get raw pointers
            const float* means_ptr = means.ptr<float>();
            const float* opacities_ptr = opacities.ptr<float>();
            const float* scales_ptr = scales.ptr<float>();
            const float* quats_ptr = quats.ptr<float>();
            const float* sh0_ptr = sh0.ptr<float>();
            const float* shN_ptr = nullptr;
            const float* sh_value_bounds = nullptr;
            core::Tensor shN_value_bounds;
            if (sh_degree > 0 && shN.is_valid() && shN.numel() > 0) {
                if (params.sh.storage == lfs::gpu_ops::ShStorage::Q16 &&
                    splats.sh_value_bounds.is_valid()) {
                    // SH evaluation and its backward read the q16 codes with their block bounds.
                    shN_value_bounds = splats.sh_value_bounds;
                    shN_value_bounds.sync_to_stream(fwd_stream);
                    shN_ptr = static_cast<const float*>(core::resolve_exportable_device_ptr(shN));
                    sh_value_bounds = static_cast<const float*>(
                        core::resolve_exportable_device_ptr(shN_value_bounds));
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
                bg_image.sync_to_stream(fwd_stream);
                core::pin_operands({&bg_image});
                bg_image_ptr = bg_image.ptr<float>();
            } else if (bg_color.is_valid() && bg_color.numel() > 0) {
                bg_color.sync_to_stream(fwd_stream);
                core::pin_operands({&bg_color});
                bg_color_ptr = bg_color.ptr<float>();
            }

            // Settings
            const float eps2d = antialiased ? kMipFilterDilation : kSplatDilation;
            constexpr float near_plane = 0.01f;
            constexpr float far_plane = 10000.0f;
            constexpr float radius_clip = 0.0f;
            constexpr uint32_t tile_size = 16;
            const bool calc_compensations = antialiased;
            const float* K_ptr = K_tensor.ptr<float>();

            // Distortion coefficients. CPU tensors are uploaded through the
            // persistent pinned staging (distinct slots from K). Device tensors
            // are reused as-is.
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
                if (src.device() == core::Device::GPU && src.is_contiguous() &&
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
                caches.staging.copy_to(
                    dest, padded.data(), fixed_size, fwd_stream);
            };

            {
                switch (camera_model) {
                case CameraModelType::THIN_PRISM_FISHEYE:
                    if (radial_dist.is_valid() && radial_dist.numel() > 0) {
                        if (radial_dist.numel() != 4) {
                            throw std::runtime_error(
                                "Thin-prism fisheye requires four radial coefficients");
                        }
                        upload_fixed_dist(radial_dist, 4, caches.radial);
                        radial_cuda = caches.radial;
                    }
                    if (tangential_dist.is_valid() && tangential_dist.numel() > 0) {
                        if (tangential_dist.numel() != 4) {
                            throw std::runtime_error(
                                "Thin-prism fisheye requires four tangential and prism coefficients");
                        }
                        upload_fixed_dist(tangential_dist, 4, caches.thin_prism);
                        thin_prism_cuda = caches.thin_prism;
                    }
                    break;
                case CameraModelType::FISHEYE:
                    if (radial_dist.is_valid() && radial_dist.numel() > 0) {
                        upload_fixed_dist(radial_dist, 4, caches.radial);
                        radial_cuda = caches.radial;
                    }
                    break;
                case CameraModelType::PINHOLE: {
                    if (radial_dist.is_valid() && radial_dist.numel() > 0) {
                        const size_t radial_count = radial_dist.numel();
                        if (radial_count > 3 && radial_count != 6) {
                            throw std::runtime_error(
                                "Pinhole cameras require at most three polynomial radial coefficients or six rational radial coefficients");
                        }
                        upload_fixed_dist(radial_dist, 6, caches.radial);
                        radial_cuda = caches.radial;
                    }
                    if (tangential_dist.is_valid() && tangential_dist.numel() > 0) {
                        if (tangential_dist.numel() != 2) {
                            throw std::runtime_error(
                                "Pinhole cameras require two tangential coefficients");
                        }
                        upload_fixed_dist(tangential_dist, 2, caches.tangential);
                        tangential_cuda = caches.tangential;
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
                auto& cached_bg = caches.geometry_bg;
                if (!cached_bg.is_valid() || cached_bg.numel() != channels)
                    cached_bg = core::Tensor::empty({channels}, core::Device::GPU);
                feature_bg = cached_bg;
                feature_bg.set_stream(fwd_stream);
                feature_bg.zero_();
                if (channels > 1 && bg_color_ptr) {
                    LFS_CUDA_CHECK(cudaMemcpyAsync(feature_bg.ptr<float>(), bg_color_ptr, 3 * sizeof(float), cudaMemcpyDeviceToDevice, fwd_stream));
                }
                bg_color_ptr = feature_bg.ptr<float>();
                if (use_bg_image) {
                    auto& cached_bg_image = caches.geometry_bg_image;
                    const core::TensorShape shape{channels, H, W};
                    if (!cached_bg_image.is_valid() || cached_bg_image.shape() != shape)
                        cached_bg_image = core::Tensor::empty(shape, core::Device::GPU);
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

            auto& cached_image_chw = caches.image_chw;
            auto& cached_alpha_chw = caches.alpha_chw;
            auto& cached_depth_chw = caches.depth_chw;
            const core::TensorShape image_shape = {
                static_cast<size_t>(channels), static_cast<size_t>(H), static_cast<size_t>(W)};
            if (!cached_image_chw.is_valid() || cached_image_chw.shape() != image_shape) {
                cached_image_chw = core::Tensor::empty(image_shape, core::Device::GPU, core::DataType::Float32);
            }
            if (cached_image_chw.stream() != fwd_stream) {
                cached_image_chw.set_stream(fwd_stream);
            }
            const core::TensorShape alpha_shape = {1UL, static_cast<size_t>(H), static_cast<size_t>(W)};
            if (!cached_alpha_chw.is_valid() || cached_alpha_chw.shape() != alpha_shape) {
                cached_alpha_chw = core::Tensor::empty(alpha_shape, core::Device::GPU, core::DataType::Float32);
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
                state.workspace,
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
                fwd_stream, sh_value_bounds);
            // isect_ids / flatten_ids are borrowed from the owner-held VMM cache —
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
                    cached_depth_chw = core::Tensor::empty(depth_shape, core::Device::GPU, core::DataType::Float32);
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
            if (channels == 8 || params.camera_rays) {
                auto& rays = caches.camera_rays;
                const core::TensorShape shape{H, W, 3UL};
                if (!rays.is_valid() || rays.shape() != shape)
                    rays = core::Tensor::empty(shape, core::Device::GPU);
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

            // Borrowed owner-held VMM pointers (valid through backward; do not free)
            ctx.isect_ids_ptr = result.isect_ids;
            ctx.flatten_ids_ptr = result.flatten_ids;
            ctx.n_isects = result.n_isects;
            ctx.batches = std::move(result.batches);
            ctx.tiles_per_gauss_ptr = tiles_per_gauss_ptr;
            ctx.n_sort = result.n_sort;

            // Save input tensors for backward (these are references, not copies)
            ctx.means = means;
            ctx.quats = quats;
            ctx.scales = scales;
            ctx.opacities = opacities;
            ctx.sh0 = sh0;
            ctx.shN = shN;
            ctx.shN_value_bounds = shN_value_bounds;
            ctx.shN_ptr = shN_ptr;
            ctx.shN_bounds_ptr = sh_value_bounds;

            // Store camera pointers
            ctx.world_view_transform = std::move(world_view_transform);
            ctx.viewmat_ptr = viewmat_ptr;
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
            ctx.layout_bases = params.sh.layout_bases;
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
            ctx.render_mode = render_mode;
            ctx.camera_model = camera_model;
            ctx.frame_id = frame_id;
            ctx.stream = fwd_stream;
            ctx.render_tile_x_offset = tile_x_offset;
            ctx.render_tile_y_offset = tile_y_offset;
            ctx.render_tile_width = tile_width;
            ctx.render_tile_height = tile_height;

            output.image = std::move(render_output.image);
            output.alpha = std::move(render_output.alpha);
            output.depth = std::move(render_output.depth);
            output.normal = std::move(render_output.normal);
            saved.camera_rays = ctx.camera_rays;
            state.frame = std::move(ctx);
            state.live = true;
            return {lfs::gpu_ops::RasterResult::Code::Success, true, {}};
        } catch (const lfs::Exception& exception) {
            arena.end_frame(frame_id, core::getCurrentCUDAStream());
            auto error = exception.error();
            lfs::SmallFields fields;
            throw lfs::Exception(std::move(error).with_context(
                "gsplat_rasterize_forward", LFS_SOURCE_SITE_CURRENT(), std::move(fields)));
        } catch (...) {
            // Isect buffers belong to the owner-held VMM cache; only unwind the arena.
            // End on the same stream begin_frame used (same guard → same value),
            // not the streamless device-sync path, so the arena frame chain stays
            // intact for the next frame instead of falling back to a full sync.
            arena.end_frame(frame_id, core::getCurrentCUDAStream());
            throw;
        }
    }

    void gsplat_backward(
        lfs::gpu_ops::GsplatSaved& saved,
        const core::Tensor& grad_image, const core::Tensor& grad_alpha,
        const lfs::gpu_ops::GsplatGradients& gradients, core::Tensor& densification,
        const core::Tensor& pixel_error_map, const core::Tensor& edge_weight_map,
        core::Tensor& edge_scores, core::Tensor& max_screen_share) {
        const auto& grad_depth = gradients.depth;
        const auto& grad_normal = gradients.normal;
        const float flatten_weight = gradients.flatten_weight;
        auto edge_score_out = edge_scores;
        auto& state = state_of(saved);
        const auto& ctx = state.frame;
        assert(state.live);
        // Get arena for temporary allocations
        auto& arena = core::GlobalArenaManager::instance().get_arena();
        auto arena_allocator = arena.get_allocator(ctx.frame_id, "gsplat.backward");
        const cudaStream_t stream = core::getCurrentCUDAStream();
        core::bridgeStreams(ctx.stream, stream);
        for (const auto* input : std::initializer_list<const core::Tensor*>{&grad_image, &grad_alpha, &ctx.means, &ctx.quats,
                                                                            &ctx.scales, &ctx.opacities, &ctx.sh0, &ctx.shN, &ctx.shN_value_bounds,
                                                                            &ctx.bg_image, &ctx.bg_color, &ctx.world_view_transform, &pixel_error_map, &edge_weight_map}) {
            if (input->is_valid())
                input->sync_to_stream(stream);
        }
        if (edge_score_out.is_valid())
            edge_score_out.set_stream(stream);
        if (densification.is_valid())
            densification.set_stream(stream);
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

            // Calculate sizes for arena allocation
            auto align = [](size_t size, size_t alignment = 128) {
                return (size + alignment - 1) & ~(alignment - 1);
            };

            const bool have_color_grad = channels == 3 && grad_image.is_valid() && grad_image.numel() > 0;
            const bool expected_depth = ctx.render_mode == GsplatRenderMode::ED || ctx.render_mode == GsplatRenderMode::RGB_ED;
            const bool have_alpha_grad = !expected_depth && grad_alpha.is_valid() && grad_alpha.numel() > 0;
            size_t v_render_colors_size = have_color_grad ? 0 : align(H * W * channels * sizeof(float));
            size_t v_render_alphas_size = have_alpha_grad ? 0 : align(H * W * sizeof(float));
            size_t v_means_size = align(N * 3 * sizeof(float));
            size_t v_quats_size = align(N * 4 * sizeof(float));
            size_t v_scales_size = align(N * 3 * sizeof(float));
            size_t v_opacities_size = align(N * sizeof(float));
            // 64-bit product: N * K * 3 passes 2^32 at 89.5M Gaussians with K = 16 (SH degree 3).
            size_t v_sh_coeffs_size = align(static_cast<size_t>(N) * K * 3 * sizeof(float));

            size_t total_bwd_size = v_render_colors_size + v_render_alphas_size +
                                    v_means_size + v_quats_size + v_scales_size +
                                    v_opacities_size + v_sh_coeffs_size;

            char* bwd_blob = arena_allocator(total_bwd_size);
            if (bwd_blob == nullptr) {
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
            auto* v_means_ptr = reinterpret_cast<float*>(bwd_ptr);
            bwd_ptr += v_means_size;
            auto* v_quats_ptr = reinterpret_cast<float*>(bwd_ptr);
            bwd_ptr += v_quats_size;
            auto* v_scales_ptr = reinterpret_cast<float*>(bwd_ptr);
            bwd_ptr += v_scales_size;
            auto* v_opacities_ptr = reinterpret_cast<float*>(bwd_ptr);
            bwd_ptr += v_opacities_size;
            auto* v_sh_coeffs_ptr = reinterpret_cast<float*>(bwd_ptr);

            LFS_CUDA_CHECK_MSG(
                cudaMemsetAsync(bwd_blob, 0, total_bwd_size, stream),
                "gsplat backward gradient arena clear");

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
                if (grad_image.is_valid() && grad_image.numel()) {
                    if (channels == 1) {
                        copy_grad(grad_image, 0, 1);
                    } else if (grad_image.numel() == static_cast<size_t>(channels) * H * W) {
                        copy_grad(grad_image, 0, channels);
                    } else {
                        copy_grad(grad_image, 0, 3);
                    }
                }
                copy_grad(grad_depth, channels == 1 ? 0 : 3, 1);
                if (channels == 8)
                    copy_grad(grad_normal, 4, 3);
                if (expected_depth) {
                    if (grad_alpha.is_valid() && grad_alpha.numel()) {
                        core::pin_operands({&grad_alpha});
                        LFS_CUDA_CHECK(cudaMemcpyAsync(v_render_alphas_ptr, grad_alpha.ptr<float>(), plane_bytes, cudaMemcpyDeviceToDevice, stream));
                    }
                    const size_t depth_offset = channels == 1 ? 0 : 3ULL * H * W;
                    gsplat_lfs::expected_depth_bwd(ctx.render_colors_ptr + depth_offset, ctx.render_alphas_ptr,
                                                   v_render_colors_ptr + depth_offset, v_render_alphas_ptr, H * W, stream);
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

            // Pixel-error densification input ([H, W] or [1, H, W])
            const bool update_densification_info =
                densification.ndim() == 2 &&
                densification.shape()[1] >= N;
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
                if (error_map_2d.device() != core::Device::GPU) {
                    error_map_2d = error_map_2d.gpu();
                }
                if (!error_map_2d.is_contiguous()) {
                    error_map_2d = error_map_2d.contiguous();
                }
            }
            float* const densification_info_ptr = update_densification_info
                                                      ? densification.ptr<float>()
                                                      : nullptr;
            const float* const pixel_error_map_ptr = (update_densification_info && error_map_2d.is_valid())
                                                         ? error_map_2d.ptr<float>()
                                                         : nullptr;
            const bool edge_scoring =
                edge_weight_map.is_valid() && edge_score_out.is_valid() &&
                edge_weight_map.device() == core::Device::GPU &&
                edge_score_out.device() == core::Device::GPU &&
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

            // Call backward with raw pointers
            gsplat_lfs::rasterize_from_world_with_sh_bwd(
                state.workspace,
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
                v_sh_coeffs_ptr,
                densification_info_ptr,
                // Error row of the [2, N] densification statistics.
                densification_info_ptr != nullptr ? densification_info_ptr + densification.shape()[1] : nullptr,
                pixel_error_map_ptr,
                edge_weight_map_ptr,
                edge_score_out_ptr,
                stream, ctx.batches, ctx.tiles_per_gauss_ptr, ctx.shN_bounds_ptr);

            gsplat_lfs::flatten_scale_grad(ctx.scales.ptr<float>(), v_scales_ptr, N, flatten_weight, stream);

            // ============ Accumulate gradients into optimizer using CUDA kernels ============
            // This avoids any tensor operations that might allocate from memory pool

            // Means: [N, 3] -> [N, 3]
            auto& means_grad = gradients.get(gradients.owner, lfs::gpu_ops::AdamSlot::Means);
            means_grad.set_stream(stream);
            kernels::launch_grad_accumulate(
                means_grad.ptr<float>(),
                v_means_ptr,
                N * 3,
                stream);

            // Scales: [N, 3] -> [N, 3]
            auto& scaling_grad = gradients.get(gradients.owner, lfs::gpu_ops::AdamSlot::Scaling);
            scaling_grad.set_stream(stream);
            kernels::launch_grad_accumulate(
                scaling_grad.ptr<float>(),
                v_scales_ptr,
                N * 3,
                stream);

            // Rotations: [N, 4] -> [N, 4]
            auto& rotation_grad = gradients.get(gradients.owner, lfs::gpu_ops::AdamSlot::Rotation);
            rotation_grad.set_stream(stream);
            kernels::launch_grad_accumulate(
                rotation_grad.ptr<float>(),
                v_quats_ptr,
                N * 4,
                stream);

            // Opacities: [N] -> [N, 1] (same memory layout)
            auto& opacity_grad = gradients.get(gradients.owner, lfs::gpu_ops::AdamSlot::Opacity);
            opacity_grad.set_stream(stream);
            kernels::launch_grad_accumulate_unsqueeze(
                opacity_grad.ptr<float>(),
                v_opacities_ptr,
                N,
                stream);

            // SH coefficients: [N, K, 3] -> sh0 [N, 1, 3] + swizzled shN.
            float* dst_shN = nullptr;
            if (K > 1) {
                auto& shN_grad = gradients.get(gradients.owner, lfs::gpu_ops::AdamSlot::ShN);
                if (shN_grad.is_valid() && shN_grad.numel() > 0) {
                    shN_grad.set_stream(stream);
                    dst_shN = shN_grad.ptr<float>();
                }
            }

            auto& sh0_grad = gradients.get(gradients.owner, lfs::gpu_ops::AdamSlot::Sh0);
            sh0_grad.set_stream(stream);
            kernels::launch_grad_accumulate_sh_swizzled(
                sh0_grad.ptr<float>(),
                dst_shN,
                v_sh_coeffs_ptr,
                N,
                K,
                static_cast<std::uint32_t>(ctx.layout_bases - 1),
                stream);

            // Accumulate gradient norms when pixel-error map is not provided
            if (update_densification_info && pixel_error_map_ptr == nullptr) {
                kernels::launch_grad_norm_accumulate(
                    densification.ptr<float>(),
                    v_means_ptr,
                    N,
                    stream);
            }

            // Projection is shared by all tile batches. Publish only after the
            // complete backward succeeds, while its full-frame radii are alive.
            // Inference and strategies that do not request this metric do no work.
            auto& shares = max_screen_share;
            if (shares.is_valid() && shares.numel() == N && N > 0) {
                shares.sync_to_stream(stream);
                kernels::launch_accumulate_projected_screen_share(
                    ctx.radii_ptr, ctx.means2d_ptr, shares.ptr<float>(), N, W, H, stream);
                shares.set_stream(stream);
            }

            // Isect/flatten ids stay in the owner-held VMM cache for the next forward.
            // Arena still ends with the frame.
            // The intersection cache and camera staging are reused by forward.
            core::bridgeStreams(stream, ctx.stream);
            arena.end_frame(ctx.frame_id, stream);
            state.live = false;
            state.frame = {};
        } catch (...) {
            // The intersection cache and camera staging are reused by forward.
            core::bridgeStreams(stream, ctx.stream);
            arena.end_frame(ctx.frame_id, stream);
            state.live = false;
            state.frame = {};
            throw;
        }
    }

    void gsplat_release(lfs::gpu_ops::GsplatSaved& saved) noexcept {
        if (!saved.backend)
            return;
        auto& state = static_cast<CudaGsplatState&>(*saved.backend);
        if (!state.live)
            return;
        const auto stream = core::getCurrentCUDAStream();
        core::bridgeStreams(state.frame.stream, stream);
        core::GlobalArenaManager::instance().get_arena().end_frame(state.frame.frame_id, stream);
        state.live = false;
        state.frame = {};
    }

    bool gsplat_release_caches(lfs::gpu_ops::GsplatSaved& saved) noexcept {
        if (!saved.backend)
            return true;
        auto& caches = static_cast<CudaGsplatState&>(*saved.backend).caches;
        caches.staging.release();
        caches.K = {};
        caches.radial = {};
        caches.tangential = {};
        caches.thin_prism = {};
        caches.image_chw = {};
        caches.alpha_chw = {};
        caches.depth_chw = {};
        caches.camera_rays = {};
        caches.geometry_bg = {};
        caches.geometry_bg_image = {};
        saved.camera_rays = {};
        const bool workspace_released = static_cast<CudaGsplatState&>(*saved.backend).workspace.release();
        return !caches.K.is_valid() && !caches.image_chw.is_valid() &&
               !caches.alpha_chw.is_valid() && !caches.depth_chw.is_valid() && workspace_released;
    }

    const GsplatRasterizeContext& cuda_gsplat_frame(const lfs::gpu_ops::GsplatSaved& saved) {
        return static_cast<const CudaGsplatState&>(*saved.backend).frame;
    }
    void gsplat_record_vram(const lfs::gpu_ops::GsplatSaved& saved,
                            const lfs::core::Tensor& image,
                            const lfs::core::Tensor& alpha,
                            const lfs::core::Tensor& gt_tile,
                            const lfs::core::Tensor& bg_tile,
                            const lfs::core::Tensor& tile_error_map) {
        if (!saved.backend)
            return;
        const auto& ctx = cuda_gsplat_frame(saved);
        constexpr std::string_view scope = "rasterizer.gsplat";
        if (auto* arena = lfs::core::GlobalArenaManager::instance().try_get_arena()) {
            std::size_t frame_bytes = 0;
            for (const auto& buffer : arena->get_frame_buffers(ctx.frame_id)) {
                frame_bytes += buffer.size;
            }
            record_vram_current(scope, "arena.frame_buffers", frame_bytes);
        }
        record_rasterizer_arena_disclosure(scope);
        record_vram_current(scope, "forward.isect_ids", static_cast<std::size_t>(ctx.n_isects) * sizeof(std::int64_t));
        record_vram_current(scope, "forward.flatten_ids", static_cast<std::size_t>(ctx.n_isects) * sizeof(std::int32_t));
        record_vram_tensor(scope, "output.image", image);
        record_vram_tensor(scope, "output.alpha", alpha);
        record_vram_tensor(scope, "camera.K_tensor", ctx.K_tensor);
        record_vram_tensor(scope, "camera.radial_cuda", ctx.radial_cuda);
        record_vram_tensor(scope, "camera.tangential_cuda", ctx.tangential_cuda);
        record_vram_tensor(scope, "camera.thin_prism_cuda", ctx.thin_prism_cuda);
        record_vram_tensor("train.inputs", "gt_tile", gt_tile);
        record_vram_tensor("train.inputs", "background_tile", bg_tile);
        record_vram_tensor("train.losses", "densification_error_map.live", tile_error_map);
    }

} // namespace lfs::training
