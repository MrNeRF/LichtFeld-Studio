/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */
#include "FromWorldRay.cuh"
#include "GeometryFeatures.h"
#include "Utils.cuh"
#include "core/cuda_error.hpp"

namespace gsplat_lfs {
    namespace {
        __global__ void expected_depth_kernel(const float* depth, const float* alpha, float* gd, float* ga, uint32_t pixels) {
            const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
            if (i >= pixels)
                return;
            const float a = fmaxf(alpha[i], 1.e-10f);
            const float g = gd[i];
            gd[i] = g / a;
            if (ga != nullptr && alpha[i] >= 1.e-10f)
                ga[i] -= g * depth[i] / (a * a);
        }
        __global__ void rays_kernel(float* rays, uint32_t w, uint32_t h, const float* K,
                                    CameraModelType model, const float* radial,
                                    const float* tangential, const float* thin_prism) {
            const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
            const size_t pixels = static_cast<size_t>(w) * h;
            __shared__ CameraUnprojPrecomp pc;
            if (threadIdx.x == 0) {
                const float identity[16] = {1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1};
                init_camera_unproj_precomp(pc, model, w, h, identity, K, radial, tangential, thin_prism);
            }
            __syncthreads();
            if (i >= pixels)
                return;
            const WorldRay ray = world_ray_precomp(pc, float(i % w) + 0.5f, float(i / w) + 0.5f);
            const float scale = model == CameraModelType::PINHOLE ? 1.f / ray.ray_dir.z : 1.f;
            for (int c = 0; c < 3; ++c)
                rays[i * 3u + static_cast<size_t>(c)] = ray.valid_flag ? ray.ray_dir[c] * scale : nanf("");
        }

        // The same rays from cached octahedral camera rays.
        __global__ void rays_from_oct_kernel(const float2* camera_rays_oct, float* rays, size_t pixels,
                                             CameraModelType model) {
            const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
            if (i >= pixels)
                return;
            const CameraRay ray = decode_camera_ray_oct(camera_rays_oct[i]);
            const float scale = model == CameraModelType::PINHOLE ? 1.f / ray.ray_dir.z : 1.f;
            for (int c = 0; c < 3; ++c)
                rays[i * 3u + static_cast<size_t>(c)] = ray.valid_flag ? ray.ray_dir[c] * scale : nanf("");
        }

        // Device scratch of launch_precompute_camera_rays_oct.
        struct UnprojPrecompScratch {
            CameraUnprojPrecomp pc;
            int32_t needs_fallback; // nonzero once the fast kernel leaves a pixel unsolved
        };

        __global__ void init_unproj_precomp_kernel(UnprojPrecompScratch* scratch, const float* K,
                                                   CameraModelType model, const float* radial,
                                                   const float* tangential, const float* thin_prism,
                                                   uint32_t w, uint32_t h) {
            const float identity[16] = {1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1};
            init_camera_unproj_precomp(scratch->pc, model, w, h, identity, K, radial, tangential, thin_prism);
            scratch->needs_fallback = 0;
        }

        // Solves every pixel that needs no iterative model solver and marks the others.
        __global__ void camera_rays_oct_fast_kernel(UnprojPrecompScratch* scratch, float2* oct_out,
                                                    uint32_t w, uint32_t pixels) {
            __shared__ CameraUnprojPrecomp pc;
            if (threadIdx.x == 0)
                pc = scratch->pc;
            __syncthreads();
            const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
            bool certified = true;
            if (i < pixels) {
                const CameraRay ray = camera_ray_precomp_fast(
                    pc, float(i % w) + 0.5f, float(i / w) + 0.5f, certified);
                oct_out[i] = certified ? encode_camera_ray_oct(ray)
                                       : make_float2(__uint_as_float(kOctUncertifiedBits), 0.f);
            }
            if (__syncthreads_or(!certified) && threadIdx.x == 0)
                scratch->needs_fallback = 1;
        }

        // Solves the marked pixels with the camera models' own solvers.
        __global__ void camera_rays_oct_fallback_kernel(const UnprojPrecompScratch* scratch, float2* oct_out,
                                                        uint32_t w, uint32_t pixels) {
            if (scratch->needs_fallback == 0)
                return;
            const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
            if (i >= pixels || __float_as_uint(oct_out[i].x) != kOctUncertifiedBits)
                return;
            oct_out[i] = encode_camera_ray_oct(
                camera_ray_precomp(scratch->pc, float(i % w) + 0.5f, float(i / w) + 0.5f));
        }

        __device__ bool tile_selected(const uint32_t tile_id, const TileRange tiles, const bool* masks) {
            if (tiles.end != UINT32_MAX && (tile_id < tiles.begin || tile_id >= tiles.end))
                return false;
            return masks == nullptr || masks[tile_id];
        }

        // Same grid as the forward kernel: one CTA per raster block, inside a single tile.
        __global__ void world_rays_fwd_kernel(const float* viewmats, const float* Ks,
                                              CameraModelType model, const float* radial,
                                              const float* tangential, const float* thin_prism,
                                              uint32_t w, uint32_t h, uint32_t tile_size,
                                              uint32_t channels, const bool* masks,
                                              float* render_colors, float* render_alphas,
                                              int32_t* last_ids, TileRange tiles) {
            const uint32_t cid = blockIdx.x;
            const uint32_t y0 = blockIdx.y * blockDim.y;
            const uint32_t x0 = blockIdx.z * blockDim.x;
            const uint32_t tile_width = (w + tile_size - 1u) / tile_size;
            const uint32_t tile_height = (h + tile_size - 1u) / tile_size;
            const uint32_t tile_id = (y0 / tile_size) * tile_width + x0 / tile_size;
            if (masks != nullptr)
                masks += static_cast<size_t>(cid) * tile_height * tile_width;
            if (!tile_selected(tile_id, tiles, masks))
                return;

            __shared__ CameraUnprojPrecomp pc;
            if (threadIdx.x == 0 && threadIdx.y == 0) {
                const uint32_t radial_stride = model == CameraModelType::PINHOLE ? 6u : 4u;
                init_camera_unproj_precomp(
                    pc, model, w, h, viewmats + cid * 16u, Ks + cid * 9u,
                    radial != nullptr ? radial + cid * radial_stride : nullptr,
                    tangential != nullptr ? tangential + cid * 2u : nullptr,
                    thin_prism != nullptr ? thin_prism + cid * 4u : nullptr);
            }
            __syncthreads();

            const uint32_t i = y0 + threadIdx.y;
            const uint32_t j = x0 + threadIdx.x;
            if (i >= h || j >= w)
                return;
            const size_t num_pix = static_cast<size_t>(w) * h;
            const size_t pix_id = static_cast<size_t>(i) * w + j;
            render_colors += static_cast<size_t>(cid) * num_pix * channels;
            render_alphas += static_cast<size_t>(cid) * num_pix;
            last_ids += static_cast<size_t>(cid) * num_pix;
            const WorldRay ray = world_ray_precomp(pc, float(j) + 0.5f, float(i) + 0.5f);
            if (channels >= 3u) {
                render_colors[pix_id] = ray.ray_dir.x;
                render_colors[num_pix + pix_id] = ray.ray_dir.y;
                render_colors[2u * num_pix + pix_id] = ray.ray_dir.z;
                render_alphas[pix_id] = ray.valid_flag ? 1.0f : 0.0f;
            } else {
                render_colors[pix_id] = ray.valid_flag ? ray.ray_dir.x : nanf("");
                render_alphas[pix_id] = ray.ray_dir.y;
                last_ids[pix_id] = __float_as_int(ray.ray_dir.z);
            }
        }

        template <bool kGlobalShutter>
        __global__ void world_rays_band_kernel(const float* viewmats0, const float* viewmats1,
                                               const float* Ks, CameraModelType model,
                                               ShutterType rs_type, const float* radial,
                                               const float* tangential, const float* thin_prism,
                                               uint32_t w, uint32_t h, uint32_t tile_size,
                                               uint32_t y_begin, uint32_t y_end, const bool* masks,
                                               float4* ray_d_out, float4* ray_o_out, TileRange tiles) {
            const uint32_t x = blockIdx.x * blockDim.x + threadIdx.x;
            const uint32_t row = blockIdx.y * blockDim.y + threadIdx.y;
            const uint32_t y = y_begin + row;
            bool selected = x < w && y < y_end;
            if (selected) {
                const uint32_t tile_width = (w + tile_size - 1u) / tile_size;
                selected = tile_selected((y / tile_size) * tile_width + x / tile_size, tiles, masks);
            }

            WorldRay ray;
            if constexpr (kGlobalShutter) {
                if (!__syncthreads_or(selected))
                    return;
                __shared__ CameraUnprojPrecomp pc;
                if (threadIdx.x == 0 && threadIdx.y == 0)
                    init_camera_unproj_precomp(pc, model, w, h, viewmats0, Ks, radial, tangential, thin_prism);
                __syncthreads();
                if (!selected)
                    return;
                ray = world_ray_precomp(pc, float(x) + 0.5f, float(y) + 0.5f);
            } else {
                if (!selected)
                    return;
                ray = from_world_pixel_ray_generic(model, rs_type, w, h, float(x) + 0.5f, float(y) + 0.5f,
                                                   viewmats0, viewmats1, Ks, 0, radial, tangential, thin_prism);
            }

            const size_t out = static_cast<size_t>(row) * w + x;
            ray_d_out[out] = make_float4(ray.ray_dir.x, ray.ray_dir.y, ray.ray_dir.z, ray.valid_flag ? 1.0f : 0.0f);
            if (ray_o_out != nullptr)
                ray_o_out[out] = make_float4(ray.ray_org.x, ray.ray_org.y, ray.ray_org.z, 0.0f);
        }

        __device__ mat3 camera_rotation(const float* v) {
            return mat3(v[0], v[4], v[8], v[1], v[5], v[9], v[2], v[6], v[10]);
        }
        __device__ int min_axis(const float* s) {
            return s[0] <= s[1] && s[0] <= s[2] ? 0 : s[1] <= s[2] ? 1
                                                                   : 2;
        }
        template <bool Backward>
        __global__ void features_kernel(const float* means, const float* quats, const float* scales,
                                        const float* views, float* features,
                                        const float* gf, float* gm, float* gq,
                                        uint32_t N, uint32_t C, uint32_t channels, CameraModelType model) {
            const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
            if (i >= N * C)
                return;
            const uint32_t g = i % N;
            const float* v = views + (i / N) * 16;
            const mat3 V = camera_rotation(v);
            const vec3 p = V * vec3(means[3 * g], means[3 * g + 1], means[3 * g + 2]) + vec3(v[3], v[7], v[11]);
            const bool radial = model != CameraModelType::PINHOLE;
            const float depth = radial ? length(p) : p.z;
            const uint32_t d = channels == 1 ? 0 : 3;
            if constexpr (!Backward) {
                features[i * channels + d] = depth;
                if (channels == 8)
                    features[i * channels + 7] = 0;
            } else {
                const vec3 dp = radial ? p / fmaxf(depth, 1.e-12f) : vec3(0, 0, 1);
                const vec3 grad = transpose(V) * dp * gf[i * channels + d];
                for (int c = 0; c < 3; ++c)
                    atomicAdd(gm + 3 * g + c, grad[c]);
            }
            if (channels == 8) {
                const vec4 q(quats[4 * g], quats[4 * g + 1], quats[4 * g + 2], quats[4 * g + 3]);
                const int axis = min_axis(scales + 3 * g);
                const vec3 normal = V * quat_to_rotmat(q)[axis];
                const float sign = dot(normal, p) > 0 ? -1.f : 1.f;
                if constexpr (!Backward) {
                    for (int c = 0; c < 3; ++c)
                        features[i * channels + 4 + c] = sign * normal[c];
                } else {
                    const vec3 gn = sign * (transpose(V) * vec3(gf[i * channels + 4], gf[i * channels + 5], gf[i * channels + 6]));
                    mat3 gR(0.f);
                    gR[axis] = gn;
                    vec4 grad(0.f);
                    quat_to_rotmat_vjp(q, gR, grad);
                    for (int c = 0; c < 4; ++c)
                        atomicAdd(gq + 4 * g + c, grad[c]);
                }
            }
        }
        __global__ void flatten_kernel(const float* s, float* gs, uint32_t N, float weight) {
            const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
            if (i >= N)
                return;
            const int a = min_axis(s + 3 * i);
            gs[3 * i + a] += weight * expf(s[3 * i + a]) / N;
        }
    } // namespace
    void geometry_features_fwd(const float* m, const float* q, const float* s, const float* v,
                               float* f, uint32_t N, uint32_t C, uint32_t channels,
                               CameraModelType model, cudaStream_t stream) {
        if (!N || !C)
            return;
        features_kernel<false><<<(N * C + 255) / 256, 256, 0, stream>>>(m, q, s, v, f, nullptr, nullptr, nullptr, N, C, channels, model);
        LFS_CUDA_LAUNCH_CHECK(stream, "gut.geometry.forward");
    }
    void geometry_features_bwd(const float* m, const float* q, const float* s, const float* v,
                               const float* gf, float* gm, float* gq,
                               uint32_t N, uint32_t C, uint32_t channels, CameraModelType model, cudaStream_t stream) {
        if (!N || !C)
            return;
        features_kernel<true><<<(N * C + 255) / 256, 256, 0, stream>>>(m, q, s, v, nullptr, gf, gm, gq, N, C, channels, model);
        LFS_CUDA_LAUNCH_CHECK(stream, "gut.geometry.backward");
    }
    void flatten_scale_grad(const float* s, float* gs, uint32_t N, float weight, cudaStream_t stream) {
        if (!N || weight <= 0.f)
            return;
        flatten_kernel<<<(N + 255) / 256, 256, 0, stream>>>(s, gs, N, weight);
        LFS_CUDA_LAUNCH_CHECK(stream, "gut.geometry.flatten");
    }
    void geometry_camera_rays(float* rays, uint32_t w, uint32_t h, const float* K,
                              CameraModelType model, const float* radial, const float* tangential,
                              const float* thin_prism, cudaStream_t stream,
                              const float2* camera_rays_oct) {
        if (!w || !h)
            return;
        const uint64_t pixels = static_cast<uint64_t>(w) * h;
        const uint32_t blocks = static_cast<uint32_t>((pixels + 255u) / 256u);
        if (camera_rays_oct != nullptr) {
            rays_from_oct_kernel<<<blocks, 256, 0, stream>>>(camera_rays_oct, rays, pixels, model);
            LFS_CUDA_LAUNCH_CHECK(stream, "gut.geometry.rays_from_oct");
            return;
        }
        rays_kernel<<<blocks, 256, 0, stream>>>(rays, w, h, K, model, radial, tangential, thin_prism);
        LFS_CUDA_LAUNCH_CHECK(stream, "gut.geometry.rays");
    }
    void launch_precompute_camera_rays_oct(const float* K, CameraModelType model, const float* radial,
                                           const float* tangential, const float* thin_prism,
                                           uint32_t w, uint32_t h, float2* oct_out, cudaStream_t stream) {
        if (!w || !h)
            return;
        LFS_ASSERT_MSG(static_cast<uint64_t>(w) * h <= static_cast<uint64_t>(INT32_MAX),
                       "gsplat image pixel count exceeds INT32_MAX");
        const uint32_t pixels = w * h;
        const uint32_t blocks = (pixels + 255u) / 256u;
        // Dedicated stream-ordered scratch avoids cross-stream hazards with the TLS ray workspace.
        ExactAsyncDeviceBuffer scratch_buf(
            sizeof(UnprojPrecompScratch), stream, "rasterizer.gsplat.ray_precomp_scratch");
        auto* const scratch = scratch_buf.as<UnprojPrecompScratch>();
        init_unproj_precomp_kernel<<<1, 1, 0, stream>>>(scratch, K, model, radial, tangential, thin_prism, w, h);
        LFS_CUDA_LAUNCH_CHECK(stream, "gsplat.camera_rays_oct.init");
        camera_rays_oct_fast_kernel<<<blocks, 256, 0, stream>>>(scratch, oct_out, w, pixels);
        LFS_CUDA_LAUNCH_CHECK(stream, "gsplat.camera_rays_oct.fast");
        // Always launched: reading needs_fallback on the host would cost a synchronization.
        camera_rays_oct_fallback_kernel<<<blocks, 256, 0, stream>>>(scratch, oct_out, w, pixels);
        LFS_CUDA_LAUNCH_CHECK(stream, "gsplat.camera_rays_oct.fallback");
    }
    void launch_precompute_world_rays_fwd(const float* viewmats, const float* Ks, CameraModelType model,
                                          const float* radial, const float* tangential, const float* thin_prism,
                                          uint32_t C, uint32_t w, uint32_t h, uint32_t tile_size,
                                          uint32_t channels, const bool* masks, float* render_colors,
                                          float* render_alphas, int32_t* last_ids, cudaStream_t stream,
                                          TileRange tiles) {
        if (!C || !w || !h)
            return;
        LFS_ASSERT_MSG(channels == 1u || channels >= 3u, "gsplat ray prepass needs one or at least three channels");
        const uint32_t block_size = (tile_size >= 16u && (tile_size % 16u) == 0u) ? 16u : tile_size;
        const dim3 threads(block_size, block_size);
        const dim3 grid(C, (h + block_size - 1u) / block_size, (w + block_size - 1u) / block_size);
        world_rays_fwd_kernel<<<grid, threads, 0, stream>>>(
            viewmats, Ks, model, radial, tangential, thin_prism, w, h, tile_size, channels, masks,
            render_colors, render_alphas, last_ids, tiles);
        LFS_CUDA_LAUNCH_CHECK(stream, "gsplat.world_rays_fwd");
    }
    void launch_precompute_world_rays_band(const float* viewmats0, const float* viewmats1, const float* Ks,
                                           CameraModelType model, ShutterType rs_type, const float* radial,
                                           const float* tangential, const float* thin_prism, uint32_t w,
                                           uint32_t h, uint32_t tile_size, uint32_t y_begin, uint32_t y_end,
                                           const bool* masks, float4* ray_d_out, float4* ray_o_out,
                                           cudaStream_t stream, TileRange tiles) {
        if (y_end > h)
            y_end = h;
        if (!w || y_begin >= y_end)
            return;
        constexpr uint32_t kBlock = 16u;
        const dim3 threads(kBlock, kBlock);
        const dim3 grid((w + kBlock - 1u) / kBlock, (y_end - y_begin + kBlock - 1u) / kBlock);
        const auto launch = [&](auto kernel) {
            kernel<<<grid, threads, 0, stream>>>(
                viewmats0, viewmats1, Ks, model, rs_type, radial, tangential, thin_prism, w, h, tile_size,
                y_begin, y_end, masks, ray_d_out, ray_o_out, tiles);
            LFS_CUDA_LAUNCH_CHECK(stream, "gsplat.world_rays_band");
        };
        if (is_global_shutter_launch(rs_type, viewmats1)) {
            launch(world_rays_band_kernel<true>);
        } else {
            LFS_ASSERT_MSG(ray_o_out != nullptr, "gsplat rolling-shutter rays need per-pixel origins");
            launch(world_rays_band_kernel<false>);
        }
    }
    void expected_depth_bwd(const float* depth, const float* alpha, float* gd, float* ga, uint32_t pixels, cudaStream_t stream) {
        if (!pixels)
            return;
        expected_depth_kernel<<<(pixels + 255) / 256, 256, 0, stream>>>(depth, alpha, gd, ga, pixels);
        LFS_CUDA_LAUNCH_CHECK(stream, "gut.geometry.expected_depth");
    }
} // namespace gsplat_lfs
