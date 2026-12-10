/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */
#include "core/cuda/splat_transform.hpp"
#include "core/cuda_error.hpp"
#include <algorithm>
#include <cstring>

namespace lfs::core::cuda {
    namespace {
        __global__ void transform_geometry(splat_transform::LinearTransform matrix,
                                           const float* scales, const float* rotations,
                                           float* out_scales, float* out_rotations,
                                           std::size_t count) {
            const std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
            if (i < count)
                splat_transform::affine_geometry(matrix, scales + 3 * i, rotations + 4 * i,
                                                 out_scales + 3 * i, out_rotations + 4 * i);
        }

        // Orders float bits as unsigned so atomicMin/atomicMax reduce floats.
        __device__ unsigned order_key(const float value) {
            const unsigned bits = __float_as_uint(value);
            return (bits & 0x80000000u) ? ~bits : bits | 0x80000000u;
        }

        float key_value(const unsigned key) {
            const unsigned bits = (key & 0x80000000u) ? key & 0x7fffffffu : ~key;
            float value;
            std::memcpy(&value, &bits, sizeof(value));
            return value;
        }

        __global__ void position_bounds(const float* means, const unsigned char* deleted,
                                        std::size_t count, unsigned* keys) {
            unsigned lo[3] = {~0u, ~0u, ~0u};
            unsigned hi[3] = {0u, 0u, 0u};
            for (std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x; i < count;
                 i += std::size_t(gridDim.x) * blockDim.x) {
                const float* p = means + 3 * i;
                if ((deleted && deleted[i]) || !isfinite(p[0]) || !isfinite(p[1]) || !isfinite(p[2]))
                    continue;
                for (int axis = 0; axis < 3; ++axis) {
                    const unsigned key = order_key(p[axis]);
                    lo[axis] = min(lo[axis], key);
                    hi[axis] = max(hi[axis], key);
                }
            }
            for (int axis = 0; axis < 3; ++axis) {
                for (int offset = 16; offset > 0; offset >>= 1) {
                    lo[axis] = min(lo[axis], __shfl_xor_sync(0xffffffffu, lo[axis], offset));
                    hi[axis] = max(hi[axis], __shfl_xor_sync(0xffffffffu, hi[axis], offset));
                }
            }
            if ((threadIdx.x & 31) == 0) {
                for (int axis = 0; axis < 3; ++axis) {
                    atomicMin(keys + axis, lo[axis]);
                    atomicMax(keys + 3 + axis, hi[axis]);
                }
            }
        }
        struct SkyboxContractionParams {
            double center[3];
            double r_c;
            double r0;
            double linear_m2s[9];
            double trans_m2s[3];
            double linear_s2m[9];
            bool is_identity;
        };

        __global__ void contract_skybox_kernel(
            float* means,
            float* scales_raw,
            float* rotations_raw,
            const unsigned char* deleted,
            unsigned char* out_moved,
            std::size_t count,
            SkyboxContractionParams params) {
            const std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
            if (i >= count)
                return;
            if (deleted && deleted[i]) {
                if (out_moved)
                    out_moved[i] = 0u;
                return;
            }
            float* const mp = means + 3 * i;
            const double mx = mp[0];
            const double my = mp[1];
            const double mz = mp[2];
            if (!isfinite(mx) || !isfinite(my) || !isfinite(mz)) {
                if (out_moved)
                    out_moved[i] = 0u;
                return;
            }

            double sx, sy, sz;
            if (params.is_identity) {
                sx = mx;
                sy = my;
                sz = mz;
            } else {
                const double* L = params.linear_m2s;
                sx = L[0] * mx + L[1] * my + L[2] * mz + params.trans_m2s[0];
                sy = L[3] * mx + L[4] * my + L[5] * mz + params.trans_m2s[1];
                sz = L[6] * mx + L[7] * my + L[8] * mz + params.trans_m2s[2];
            }
            const double dx = sx - params.center[0];
            const double dy = sy - params.center[1];
            const double dz = sz - params.center[2];
            const double r = sqrt(dx * dx + dy * dy + dz * dz);
            if (!isfinite(r) || r <= params.r0) {
                if (out_moved)
                    out_moved[i] = 0u;
                return;
            }

            const double inv_r = 1.0 / r;
            const double ux = dx * inv_r;
            const double uy = dy * inv_r;
            const double uz = dz * inv_r;
            const double delta = params.r_c - params.r0;
            const double denom = (r - params.r0) + delta;
            // Clamp slightly below r_c so float32 rounding never lands on or beyond r_c.
            const double g_raw = params.r_c - (delta * delta) / denom;
            const double g_max = params.r_c * (1.0 - 1.0e-6);
            const double g = g_raw < g_max ? g_raw : g_max;
            const double a = g * inv_r;
            const double b_raw = (delta * delta) / (denom * denom);
            const double b_min = 1.0e-12 * a;
            const double b = b_raw > b_min ? b_raw : b_min;

            const double nx = params.center[0] + g * ux;
            const double ny = params.center[1] + g * uy;
            const double nz = params.center[2] + g * uz;
            if (params.is_identity) {
                mp[0] = static_cast<float>(nx);
                mp[1] = static_cast<float>(ny);
                mp[2] = static_cast<float>(nz);
            } else {
                const double tx = nx - params.trans_m2s[0];
                const double ty = ny - params.trans_m2s[1];
                const double tz = nz - params.trans_m2s[2];
                const double* Linv = params.linear_s2m;
                mp[0] = static_cast<float>(Linv[0] * tx + Linv[1] * ty + Linv[2] * tz);
                mp[1] = static_cast<float>(Linv[3] * tx + Linv[4] * ty + Linv[5] * tz);
                mp[2] = static_cast<float>(Linv[6] * tx + Linv[7] * ty + Linv[8] * tz);
            }

            // Local skybox-frame Jacobian J = a * I + (b - a) * u * u^T.
            const double ba = b - a;
            const double J[9] = {
                a + ba * ux * ux,
                ba * ux * uy,
                ba * ux * uz,
                ba * uy * ux,
                a + ba * uy * uy,
                ba * uy * uz,
                ba * uz * ux,
                ba * uz * uy,
                a + ba * uz * uz,
            };
            splat_transform::LinearTransform linear{};
            if (params.is_identity) {
                for (int k = 0; k < 9; ++k)
                    linear.rows[k] = static_cast<float>(J[k]);
            } else {
                const double* L = params.linear_m2s;
                const double* Linv = params.linear_s2m;
                double JL[9];
                for (int r_idx = 0; r_idx < 3; ++r_idx) {
                    for (int c_idx = 0; c_idx < 3; ++c_idx) {
                        JL[3 * r_idx + c_idx] =
                            J[3 * r_idx + 0] * L[0 * 3 + c_idx] +
                            J[3 * r_idx + 1] * L[1 * 3 + c_idx] +
                            J[3 * r_idx + 2] * L[2 * 3 + c_idx];
                    }
                }
                for (int r_idx = 0; r_idx < 3; ++r_idx) {
                    for (int c_idx = 0; c_idx < 3; ++c_idx) {
                        const double v =
                            Linv[3 * r_idx + 0] * JL[0 * 3 + c_idx] +
                            Linv[3 * r_idx + 1] * JL[1 * 3 + c_idx] +
                            Linv[3 * r_idx + 2] * JL[2 * 3 + c_idx];
                        linear.rows[3 * r_idx + c_idx] = static_cast<float>(v);
                    }
                }
            }

            float* const sp = scales_raw + 3 * i;
            float* const qp = rotations_raw + 4 * i;
            float out_s[3];
            float out_q[4];
            splat_transform::affine_geometry(linear, sp, qp, out_s, out_q);
            sp[0] = out_s[0];
            sp[1] = out_s[1];
            sp[2] = out_s[2];
            qp[0] = out_q[0];
            qp[1] = out_q[1];
            qp[2] = out_q[2];
            qp[3] = out_q[3];
            if (out_moved)
                out_moved[i] = 1u;
        }
    } // namespace
    void transform_splat_geometry(const splat_transform::LinearTransform& matrix,
                                  const float* scales, const float* rotations,
                                  float* out_scales, float* out_rotations,
                                  std::size_t count, cudaStream_t stream) {
        if (!count)
            return;
        transform_geometry<<<(count + 255) / 256, 256, 0, stream>>>(
            matrix, scales, rotations, out_scales, out_rotations, count);
        LFS_CUDA_CHECK(cudaGetLastError());
    }

    bool splat_position_bounds(const float* means, const unsigned char* deleted, std::size_t count,
                               unsigned* scratch, float out_min[3], float out_max[3], cudaStream_t stream) {
        if (!count)
            return false;
        LFS_CUDA_CHECK(cudaMemsetAsync(scratch, 0xff, 3 * sizeof(unsigned), stream));
        LFS_CUDA_CHECK(cudaMemsetAsync(scratch + 3, 0, 3 * sizeof(unsigned), stream));
        const auto blocks = static_cast<unsigned>(std::min<std::size_t>((count + 255) / 256, 1024));
        position_bounds<<<blocks, 256, 0, stream>>>(means, deleted, count, scratch);
        LFS_CUDA_CHECK(cudaGetLastError());
        unsigned keys[6];
        LFS_CUDA_CHECK(cudaMemcpyAsync(keys, scratch, sizeof(keys), cudaMemcpyDeviceToHost, stream));
        LFS_CUDA_CHECK(cudaStreamSynchronize(stream));
        if (keys[0] > keys[3])
            return false;
        for (int axis = 0; axis < 3; ++axis) {
            out_min[axis] = key_value(keys[axis]);
            out_max[axis] = key_value(keys[3 + axis]);
        }
        return true;
    }

    void contract_splats_into_skybox_cuda(
        float* means,
        float* scales_raw,
        float* rotations_raw,
        const unsigned char* deleted,
        unsigned char* out_moved,
        std::size_t count,
        const float center[3],
        float r_c,
        float r0,
        const double linear_m2s[9],
        const double trans_m2s[3],
        const double linear_s2m[9],
        bool is_identity,
        cudaStream_t stream) {
        if (!count)
            return;
        SkyboxContractionParams params{};
        for (int k = 0; k < 3; ++k) {
            params.center[k] = static_cast<double>(center[k]);
            params.trans_m2s[k] = trans_m2s[k];
        }
        params.r_c = static_cast<double>(r_c);
        params.r0 = static_cast<double>(r0);
        for (int k = 0; k < 9; ++k) {
            params.linear_m2s[k] = linear_m2s[k];
            params.linear_s2m[k] = linear_s2m[k];
        }
        params.is_identity = is_identity;
        contract_skybox_kernel<<<(count + 255) / 256, 256, 0, stream>>>(
            means, scales_raw, rotations_raw, deleted, out_moved, count, params);
        LFS_CUDA_CHECK(cudaGetLastError());
    }
} // namespace lfs::core::cuda
