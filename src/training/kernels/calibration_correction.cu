// SPDX-License-Identifier: GPL-3.0-or-later
#include "../components/calibration_correction.hpp"
#include "core/cuda_error.hpp"
#include "core/memory_pressure.hpp"
#include "core/tensor/internal/cuda_event_pool.hpp"
#include "core/tensor/internal/cuda_stream_context.hpp"
#include "core/tensor/internal/stream_lifetime.hpp"
#include "kernel_stream.hpp"
#include "lfs/kernels/float_image_view.hpp"
#include "lfs/kernels/ssim.cuh"
#include "normal_loss.hpp"
#include "parent_projection.cuh"
#include <algorithm>

namespace lfs::training {
    using namespace core;
    namespace {
        using Tile = CalibrationCorrection::Tile;
        struct UnmappedTile {
            int width, height, x, y, w, h, side;
            float sx, sy;
            bool wrap;
        };
        __host__ __device__ __forceinline__ UnmappedTile make_unmapped(const Tile& t) {
            return {t.width, t.height, t.x, t.y, t.w, t.h, t.side, t.sx, t.sy, t.wrap};
        }
        constexpr int accum_threads = 256;
        constexpr int partial_size = 4 * 5 + 1; // Four corner systems and an exact residual-presence bit.
        constexpr float epsilon = .03f;
        // One solver for training and the scoring alignment; only the share of each step they take differs.
        struct Solver {
            float smoothness, prior, damping, max_pixels;
            float reach = 0; // Largest displacement as a share of the image's short side; zero is unlimited.
        };
        // A photo the scene cannot explain (occluded, defocused) must not drift without limit.
        constexpr Solver constants{.05f, .01f, .1f, 1.5f, CalibrationCorrection::kPerFrameReach};
        // Shared physical lens field: gentle pooled step and tight reach cap (~11.5 px at 3840)
        // so distortion generalizes cleanly without absorbing pose or per-frame parallax errors.
        constexpr Solver shared_constants{.08f, .015f, .15f, .25f, CalibrationCorrection::kSharedReach};

        struct Location {
            int cell;
            float u, v, x, y;
            __device__ float weight(int k) const {
                return (k & 1 ? u : 1 - u) * (k & 2 ? v : 1 - v);
            }
        };
        template <bool Mapped, class TileT>
        __device__ Location locate(const TileT t, int x, int y, const float2* row) {
            const int side = t.side, cells = side - 1;
            // An exact cell boundary must agree with the integer partition used by the reduction.
            float gx = __fdiv_rn((x + .5f) * cells, float(t.width));
            float gy = __fdiv_rn((y + .5f) * cells, float(t.height));
            float2 sensor{};
            if constexpr (Mapped) {
                sensor = detail::source_position(x + .5f, y + .5f, t.view);
                sensor.x += .5f;
                sensor.y += .5f;
                gx = cells * __saturatef(sensor.x / t.view.src_width);
                gy = cells * __saturatef(sensor.y / t.view.src_height);
            }
            const int i = min(int(gx), cells - 1), j = min(int(gy), cells - 1);
            Location p{i + j * side, gx - i, gy - j, float(x), float(y)};
            float dx = 0, dy = 0;
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const auto d = row[p.cell + (k & 1) + (k >> 1) * side];
                dx += p.weight(k) * d.x;
                dy += p.weight(k) * d.y;
            }
            if constexpr (Mapped) {
                // The controls displace sensor coordinates in milliradians. Reproject
                // the corrected ray into this chart for sampling its filter context.
                if (dx == 0 && dy == 0)
                    return p;
                const auto& lens = t.view;
                sensor.x += dx * .001f * lens.src_fx;
                sensor.y += dy * .001f * lens.src_fy;
                float3 d;
                float2 q;
                if ((!parent::periodic(lens) && (sensor.x < 0 || sensor.x > lens.src_width || sensor.y < 0 || sensor.y > lens.src_height)) ||
                    !parent::unproject(lens, sensor.x, sensor.y, t.limit, d) || parent::project(lens, d, q) <= 0) {
                    p.y = -1;
                    return p;
                }
                p.x = q.x - .5f;
                p.y = q.y - .5f;
                return p;
            }
            p.x += dx * t.sx;
            p.y += dy * t.sy;
            return p;
        }
        // A panorama continues across its left and right edge; rows, and the columns of other images, end there.
        template <class TileT>
        __device__ __forceinline__ int column(const TileT& t, int x) {
            return t.wrap ? (x % t.width + t.width) % t.width : min(max(x, 0), t.width - 1);
        }
        template <class TileT>
        __device__ __forceinline__ int line(const TileT& t, int y) {
            return min(max(y, 0), t.height - 1);
        }
        // The pixel left of and above a sample inside the photograph and the fractions towards the next ones.
        struct Source {
            int x, y;
            float u, v;
        };
        template <class TileT>
        __device__ __forceinline__ bool source(Location p, const TileT& t, Source& s) {
            if (!(p.y >= 0 && p.y <= t.height - 1))
                return false;
            float x = p.x;
            if (t.wrap) {
                if (!isfinite(x))
                    return false;
                x -= floorf(x / t.width) * t.width;
                if (x >= t.width)
                    x -= t.width;
            } else if (!(x >= 0 && x <= t.width - 1)) {
                return false;
            }
            s = {int(x), int(p.y), 0, 0};
            s.u = x - s.x;
            s.v = p.y - s.y;
            return true;
        }
        __device__ __forceinline__ float cubic(float a, float b, float c, float d, float f) {
            return b + .5f * f * ((c - a) + f * ((2 * a - 5 * b + 4 * c - d) + f * (3 * (b - c) + d - a)));
        }
        struct Maps {
            uint8_t* out_valid;
            const void* mask;
            void* out_mask;
            bool mask_float;
            const float* structure;
            float* out_structure;
            const float* edge;
            float* out_edge;
            const float *alpha, *background, *stable_background;
            bool background_image;
            float* stable;
        };
        template <class TileT>
        __device__ __forceinline__ float linear(const float* __restrict__ src, const TileT& t, Source s) {
            const int x1 = column(t, s.x + 1), y1 = line(t, s.y + 1);
            const float top = (1 - s.u) * __ldg(&src[s.y * t.width + s.x]) + s.u * __ldg(&src[s.y * t.width + x1]);
            const float bottom = (1 - s.u) * __ldg(&src[y1 * t.width + s.x]) + s.u * __ldg(&src[y1 * t.width + x1]);
            return (1 - s.v) * top + s.v * bottom;
        }
        // Catmull-Rom through precomputed 4x4 tap offsets, clamped to the 2x2 cell around the sample.
        template <class Read>
        __device__ __forceinline__ float sample_cubic_indexed(
            const int (&row_off)[4], const int (&col_off)[4], const float u, const float v, Read read) {
            float lines[4];
            float t11 = 0.f, t12 = 0.f, t21 = 0.f, t22 = 0.f;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int r = row_off[j];
                const float c0 = read(j, 0, r + col_off[0]);
                const float c1 = read(j, 1, r + col_off[1]);
                const float c2 = read(j, 2, r + col_off[2]);
                const float c3 = read(j, 3, r + col_off[3]);
                if (j == 1) {
                    t11 = c1;
                    t12 = c2;
                } else if (j == 2) {
                    t21 = c1;
                    t22 = c2;
                }
                lines[j] = cubic(c0, c1, c2, c3, u);
            }
            const float value = cubic(lines[0], lines[1], lines[2], lines[3], v);
            const float low = fminf(fminf(t11, t12), fminf(t21, t22));
            const float high = fmaxf(fmaxf(t11, t12), fmaxf(t21, t22));
            return fminf(fmaxf(value, low), high);
        }
        template <bool Mapped, bool HasAlpha, bool Inverse = false, class Pixel, class TileT>
        __global__ __launch_bounds__(256, 4) void sample(
            const TileT t, const Pixel* __restrict__ src, kernels::FloatImageView render,
            const float2* __restrict__ row, float* __restrict__ output, Maps maps) {
            extern __shared__ float2 s_row[];
            const int points = t.side * t.side;
            const int tid = static_cast<int>(threadIdx.y * blockDim.x + threadIdx.x);
            for (int i = tid; i < points; i += static_cast<int>(blockDim.x * blockDim.y))
                s_row[i] = row[i];
            __syncthreads();

            const int tx = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
            const int ty = static_cast<int>(blockIdx.y * blockDim.y + threadIdx.y);
            if (tx >= t.w || ty >= t.h)
                return;
            const int n = t.w * t.h;
            const int a = ty * t.w + tx;
            Location p{};
            if constexpr (Inverse && !Mapped) {
                // Solve p + u(p) = q via bounded fixed-point iteration so evaluation aligns
                // with forward training warps q = p + u(p) even under spatially varying fields.
                const float qx = static_cast<float>(tx + t.x);
                const float qy = static_cast<float>(ty + t.y);
                const int side = t.side;
                const int cells = side - 1;
                float px = qx;
                float py = qy;
#pragma unroll
                for (int it = 0; it < 4; ++it) {
                    const float gx = cells * __saturatef((px + 0.5f) / static_cast<float>(t.width));
                    const float gy = cells * __saturatef((py + 0.5f) / static_cast<float>(t.height));
                    const int i = min(static_cast<int>(gx), cells - 1);
                    const int j = min(static_cast<int>(gy), cells - 1);
                    const float u = gx - i;
                    const float v = gy - j;
                    const int cell = i + j * side;
                    const float2 d00 = s_row[cell];
                    const float2 d10 = s_row[cell + 1];
                    const float2 d01 = s_row[cell + side];
                    const float2 d11 = s_row[cell + side + 1];
                    const float w00 = (1.0f - u) * (1.0f - v);
                    const float w10 = u * (1.0f - v);
                    const float w01 = (1.0f - u) * v;
                    const float w11 = u * v;
                    const float dx = (w00 * d00.x + w10 * d10.x + w01 * d01.x + w11 * d11.x) * t.sx;
                    const float dy = (w00 * d00.y + w10 * d10.y + w01 * d01.y + w11 * d11.y) * t.sy;
                    px = qx - dx;
                    py = qy - dy;
                }
                p = Location{0, 0.0f, 0.0f, px, py};
            } else {
                p = locate<Mapped>(t, tx + t.x, ty + t.y, s_row);
            }
            Source s{};
            const bool valid = source(p, t, s);
            const int pixels = t.width * t.height;
            const int dest = (ty + t.y) * t.width + tx + t.x;
            constexpr float scale = sizeof(Pixel) == 1 ? 1.f / 255.f : 1.f;

            const bool exact_tap = valid && s.u == 0.f && s.v == 0.f;
            const int exact_idx = exact_tap ? (s.y * t.width + s.x) : 0;
            int row_off[4];
            int col_off[4];
            if (valid && !exact_tap) {
#pragma unroll
                for (int j = 0; j < 4; ++j)
                    row_off[j] = line(t, s.y + j - 1) * t.width;
#pragma unroll
                for (int k = 0; k < 4; ++k)
                    col_off[k] = column(t, s.x + k - 1);
            }

            if constexpr (HasAlpha) {
                if (valid) {
                    if (exact_tap) {
                        const float alpha0 = fminf(fmaxf(__ldg(&maps.alpha[exact_idx]), 0.f), 1.f);
                        const float one_minus_a = 1.f - alpha0;
                        for (int c = 0; c < 3; ++c) {
                            const Pixel* plane = src + c * pixels;
                            const float fg = static_cast<float>(__ldg(&plane[exact_idx])) * scale * alpha0;
                            const float bg = maps.background_image ? maps.background[c * pixels + dest] : maps.background[c];
                            const float value = fg + bg * one_minus_a;
                            if (maps.stable)
                                maps.stable[c * pixels + dest] = fg + maps.stable_background[c] * one_minus_a;
                            output[c * n + a] = value;
                        }
                    } else {
                        const int passes = maps.stable ? 2 : 1;
#pragma unroll 1
                        for (int c = 0; c < 3; ++c) {
                            const Pixel* plane = src + c * pixels;
#pragma unroll 1
                            for (int pass = 0; pass < passes; ++pass) {
                                const float bg = pass == 0
                                                     ? (maps.background_image ? maps.background[c * pixels + dest] : maps.background[c])
                                                     : maps.stable_background[c];
                                float lines[4];
                                float t11 = 0.f, t12 = 0.f, t21 = 0.f, t22 = 0.f;
#pragma unroll 1
                                for (int j = 0; j < 4; ++j) {
                                    const int r = row_off[j];
                                    const auto tap_over = [&](const int col) {
                                        const int idx = r + col;
                                        const float alpha = fminf(fmaxf(__ldg(&maps.alpha[idx]), 0.f), 1.f);
                                        return static_cast<float>(__ldg(&plane[idx])) * scale * alpha + bg * (1.f - alpha);
                                    };
                                    const float c0 = tap_over(col_off[0]);
                                    const float c1 = tap_over(col_off[1]);
                                    const float c2 = tap_over(col_off[2]);
                                    const float c3 = tap_over(col_off[3]);
                                    if (j == 1) {
                                        t11 = c1;
                                        t12 = c2;
                                    } else if (j == 2) {
                                        t21 = c1;
                                        t22 = c2;
                                    }
                                    lines[j] = cubic(c0, c1, c2, c3, s.u);
                                }
                                const float val = cubic(lines[0], lines[1], lines[2], lines[3], s.v);
                                const float low = fminf(fminf(t11, t12), fminf(t21, t22));
                                const float high = fmaxf(fmaxf(t11, t12), fmaxf(t21, t22));
                                const float clamped = fminf(fmaxf(val, low), high);
                                if (pass == 0)
                                    output[c * n + a] = clamped;
                                else
                                    maps.stable[c * pixels + dest] = clamped;
                            }
                        }
                    }
                } else {
                    for (int c = 0; c < 3; ++c) {
                        const float value = render.load(static_cast<size_t>(c) * n + a);
                        if (maps.stable)
                            maps.stable[c * pixels + dest] = value;
                        output[c * n + a] = value;
                    }
                }
            } else {
                for (int c = 0; c < 3; ++c) {
                    float value;
                    if (!valid) {
                        value = render.load(static_cast<size_t>(c) * n + a);
                    } else if (exact_tap) {
                        const Pixel* plane = src + c * pixels;
                        value = static_cast<float>(__ldg(&plane[exact_idx]));
                        if constexpr (sizeof(Pixel) == 1)
                            value *= 1.f / 255.f;
                    } else {
                        const Pixel* plane = src + c * pixels;
                        value = sample_cubic_indexed(row_off, col_off, s.u, s.v, [&](int, int, int idx) {
                            return static_cast<float>(__ldg(&plane[idx]));
                        });
                        if constexpr (sizeof(Pixel) == 1)
                            value *= 1.f / 255.f;
                    }
                    output[c * n + a] = value;
                }
            }

            if (maps.out_valid)
                maps.out_valid[a] = valid ? uint8_t{1} : uint8_t{0};
            if (maps.mask) {
                const int q = valid ? int(p.y + .5f) * t.width + column(t, int(s.x + s.u + .5f)) : 0;
                if (maps.mask_float)
                    static_cast<float*>(maps.out_mask)[a] = valid ? static_cast<const float*>(maps.mask)[q] : 0;
                else
                    static_cast<uint8_t*>(maps.out_mask)[a] = valid ? static_cast<const uint8_t*>(maps.mask)[q] : 0;
            }
            if (maps.structure)
                maps.out_structure[a] = valid ? linear(maps.structure, t, s) : 0;
            if (maps.edge)
                maps.out_edge[a] = valid ? linear(maps.edge, t, s) : 0;
        }

        __global__ __launch_bounds__(256, 4) void clear_outside_valid(
            const uint8_t* __restrict__ valid, float* __restrict__ grad,
            const int n, const int channels) {
            const int tid = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
            const int base = tid * 4;
            if (base >= n)
                return;
            if (base + 4 <= n && (reinterpret_cast<uintptr_t>(valid + base) & 3u) == 0u) {
                const uint32_t v4 = *reinterpret_cast<const uint32_t*>(valid + base);
                if (v4 == 0x01010101u)
                    return;
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    if (((v4 >> (k * 8)) & 0xFFu) == 0u) {
                        const int a = base + k;
                        for (int c = 0; c < channels; ++c)
                            grad[c * n + a] = 0.f;
                    }
                }
                return;
            }
            for (int k = 0; k < 4 && base + k < n; ++k) {
                const int a = base + k;
                if (!valid[a]) {
                    for (int c = 0; c < channels; ++c)
                        grad[c * n + a] = 0.f;
                }
            }
        }

        // The prior's own grid is a tile covering the whole photograph at the prior's own resolution.
        template <bool Mapped, class TileT>
        __global__ void follow_prior(const TileT t, const float2* __restrict__ row,
                                     const float* __restrict__ src, float* __restrict__ output, int channels) {
            const int n = t.w * t.h, a = blockIdx.x * blockDim.x + threadIdx.x;
            if (a >= n)
                return;
            Source s{};
            const bool inside = source(locate<Mapped>(t, a % t.w, a / t.w, row), t, s);
            if (inside && s.u == 0 && s.v == 0) {
                for (int c = 0; c < channels; ++c)
                    output[c * n + a] = src[c * n + s.y * t.w + s.x];
                return;
            }
            float sum[3]{}, total = 0;
            for (int k = 0; inside && k < 4; ++k) {
                const float w = (k & 1 ? s.u : 1 - s.u) * (k & 2 ? s.v : 1 - s.v);
                const int i = line(t, s.y + (k >> 1)) * t.w + column(t, s.x + (k & 1));
                float tap[3]{}, length = 0;
                bool finite = true;
                for (int c = 0; c < channels; ++c) {
                    tap[c] = src[c * n + i];
                    finite &= isfinite(tap[c]);
                    length += tap[c] * tap[c];
                }
                const bool valid = finite && (channels == 1 ? tap[0] > 0 : sqrtf(length) >= kernels::kNormalLossMinPriorNorm);
                if (!(w > 0 && valid))
                    continue;
                for (int c = 0; c < channels; ++c)
                    sum[c] += w * tap[c];
                total += w;
            }
            float length = 0;
            for (int c = 0; c < channels; ++c) {
                sum[c] = total > 0 ? sum[c] / total : 0;
                length += sum[c] * sum[c];
            }
            const float norm = channels == 3 && length > 0 ? rsqrtf(length) : 1.f;
            for (int c = 0; c < channels; ++c)
                output[c * n + a] = sum[c] * norm;
        }

        // Invert the local sensor Jacobian to pull image derivatives back to
        // the two control axes. Longitude differences take the shortest arc.
        __device__ float4 control_jacobian(const UndistortParams& lens, float x, float y) {
            const auto delta = [&](float2 a, float2 b) {
                float dx = a.x - b.x;
                if (parent::periodic(lens))
                    dx -= nearbyintf(dx / lens.src_width) * lens.src_width;
                return make_float2(dx / lens.src_fx, (a.y - b.y) / lens.src_fy);
            };
            const auto u = delta(detail::source_position(x + 1, y + .5f, lens), detail::source_position(x, y + .5f, lens));
            const auto v = delta(detail::source_position(x + .5f, y + 1, lens), detail::source_position(x + .5f, y, lens));
            const float det = u.x * v.y - u.y * v.x;
            const float scale = fabsf(det) > 1.e-12f ? .001f / det : 0;
            return {v.y * scale, -u.y * scale, -v.x * scale, u.x * scale};
        }

        __device__ __forceinline__ float warp_reduce_sum(float v) {
            for (int offset = 16; offset; offset /= 2)
                v += __shfl_down_sync(0xffffffffu, v, offset);
            return v;
        }

        __device__ __forceinline__ void reduce_warps_20(const float (&sums)[4][5],
                                                        float (&warps)[accum_threads / 32][20]) {
            const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
#pragma unroll
            for (int k = 0; k < 4; ++k)
#pragma unroll
                for (int f = 0; f < 5; ++f) {
                    const float v = warp_reduce_sum(sums[k][f]);
                    if (lane == 0)
                        warps[warp][k * 5 + f] = v;
                }
        }

        __device__ __forceinline__ void flush_warp_bins(float* partials, int cur_bin,
                                                        const float (&sums)[4][5], bool differs, int lane) {
            unsigned active = __ballot_sync(0xffffffffu, cur_bin >= 0);
            while (active) {
                const int target = __shfl_sync(0xffffffffu, cur_bin, __ffs(active) - 1);
                const bool mine = cur_bin == target;
                active &= ~__ballot_sync(0xffffffffu, mine);
                const bool group_differs = __any_sync(0xffffffffu, mine && differs);
                auto* dst = partials + target * partial_size;
                if (lane == 0 && group_differs)
                    atomicExch(dst + 20, 1.f);
#pragma unroll
                for (int k = 0; k < 4; ++k)
#pragma unroll
                    for (int f = 0; f < 5; ++f) {
                        const float v = warp_reduce_sum(mine ? sums[k][f] : 0.f);
                        if (lane == 0 && v != 0.f)
                            atomicAdd(dst + 5 * k + f, v);
                    }
            }
        }

        // Each block owns four corners of a single cell (unmapped) or a 32x16 tile (mapped).
        // Unmapped blocks stripe over rows by `chunks` and columns by `accum_threads` for coalesced
        // zero-div access and 100% deterministic reduction order with <= 43 KB L2-resident partials.
        template <bool Mapped, class TileT>
        __global__ __launch_bounds__(accum_threads, 4) void accumulate_tile(
            const TileT t, const float2* __restrict__ row, const float* __restrict__ image,
            kernels::FloatImageView rendered,
            const float* __restrict__ grad, const float* __restrict__ raw_grad,
            const void* __restrict__ weight, bool float_weight,
            const uint8_t* __restrict__ valid, float values, const float* __restrict__ values_dev, int margin,
            float* __restrict__ partials, int chunks, bool first) {
            extern __shared__ float2 s_row[];
            const int side = t.side;
            const int points = side * side;
            for (int i = static_cast<int>(threadIdx.x); i < points; i += accum_threads)
                s_row[i] = row[i];
            __syncthreads();
            const float scale_values = values_dev ? *values_dev : values;

            const int cells = side - 1;
            const int mx = t.w > 2 * margin ? margin : 0, my = t.h > 2 * margin ? margin : 0;
            const bool seam = t.wrap && t.w == t.width;
            const int plane_stride = t.w * t.h;
            const int lane = static_cast<int>(threadIdx.x) & 31;
            const int warp = static_cast<int>(threadIdx.x) >> 5;
            float sums[4][5]{};
            bool differs = false;

            if constexpr (!Mapped) {
                const int cell = static_cast<int>(blockIdx.y);
                const int col = cell % cells;
                const int r = cell / cells;
                const int x0 = (2 * col * t.width + cells - 1) / (2 * cells);
                const int x1 = (2 * (col + 1) * t.width + cells - 1) / (2 * cells);
                const int y0 = (2 * r * t.height + cells - 1) / (2 * cells);
                const int y1 = (2 * (r + 1) * t.height + cells - 1) / (2 * cells);

                for (int y = y0 + static_cast<int>(blockIdx.x); y < y1; y += chunks) {
                    const int yy = y - t.y;
                    if (yy <= 0 || yy >= t.h - 1)
                        continue;
                    const float gy = __fdiv_rn((y + .5f) * cells, static_cast<float>(t.height));
                    const int j = min(static_cast<int>(gy), cells - 1);
                    const float v = gy - j;
                    const float v0 = 1.f - v;
                    const int row_base = j * side;

                    for (int x = x0 + static_cast<int>(threadIdx.x); x < x1; x += accum_threads) {
                        const int xx = x - t.x;
                        if (xx < 0 || xx >= t.w || (!seam && (xx == 0 || xx == t.w - 1)))
                            continue;
                        const int a = yy * t.w + xx;
                        float w = 1.f;
                        if (weight)
                            w = float_weight ? static_cast<const float*>(weight)[a]
                                             : static_cast<float>(static_cast<const uint8_t*>(weight)[a] > 0);
                        if (!(w > 0.f))
                            continue;
                        const int left = xx == 0 ? t.w - 1 : -1;
                        const int right = xx == t.w - 1 ? 1 - t.w : 1;
                        if (valid && !(valid[a] && valid[a + left] && valid[a + right] &&
                                       valid[a - t.w] && valid[a + t.w]))
                            continue;

                        const float gx = __fdiv_rn((x + .5f) * cells, static_cast<float>(t.width));
                        const int ci_cell = min(static_cast<int>(gx), cells - 1);
                        const float u = gx - ci_cell;
                        const float u0 = 1.f - u;
                        const int cell_idx = ci_cell + row_base;
                        const float w00 = u0 * v0;
                        const float w10 = u * v0;
                        const float w01 = u0 * v;
                        const float w11 = u * v;
                        const float2 d00 = s_row[cell_idx];
                        const float2 d10 = s_row[cell_idx + 1];
                        const float2 d01 = s_row[cell_idx + side];
                        const float2 d11 = s_row[cell_idx + side + 1];
                        const Location p{
                            cell_idx, u, v,
                            static_cast<float>(x) + (w00 * d00.x + w10 * d10.x + w01 * d01.x + w11 * d11.x) * t.sx,
                            static_cast<float>(y) + (w00 * d00.y + w10 * d10.y + w01 * d01.y + w11 * d11.y) * t.sy};
                        Source s{};
                        if (!source(p, t, s))
                            continue;

                        float q0 = 0.f, q1 = 0.f, q2 = 0.f, q3 = 0.f, q4 = 0.f, ss = 0.f;
#pragma unroll
                        for (int c = 0; c < 3; ++c) {
                            const int i = c * plane_stride + a;
                            const float img_c = __ldg(&image[i]);
                            const float ix = .5f * (__ldg(&image[i + right]) - __ldg(&image[i + left]));
                            const float iy = .5f * (__ldg(&image[i + t.w]) - __ldg(&image[i - t.w]));
                            const float dx = t.sx * ix;
                            const float dy = t.sy * iy;
                            const float residual = img_c - rendered.load(static_cast<size_t>(i));
                            ss += residual * residual;
                            const float g = grad ? -epsilon * scale_values * (grad[i] + (raw_grad ? raw_grad[i] : 0.f)) : residual;
                            q0 += dx * g;
                            q1 += dy * g;
                            q2 += dx * dx;
                            q3 += dx * dy;
                            q4 += dy * dy;
                        }
                        if (!isfinite(ss))
                            continue;
                        const float rho = epsilon * rsqrtf(ss * (1.f / 3.f) + epsilon * epsilon);
                        const bool counted = xx >= mx && yy >= my && xx < t.w - mx && yy < t.h - my;
                        const float curvature = counted ? rho * w : 0.f;
                        q2 *= curvature;
                        q3 *= curvature;
                        q4 *= curvature;
                        if (!grad) {
                            const float gw = rho * w;
                            q0 *= gw;
                            q1 *= gw;
                        }
                        if (isfinite(q0) && isfinite(q1) && isfinite(q2) && isfinite(q3) && isfinite(q4)) {
                            differs |= (ss > 0.f);
                            sums[0][0] += w00 * q0;
                            sums[0][1] += w00 * q1;
                            sums[0][2] += w00 * q2;
                            sums[0][3] += w00 * q3;
                            sums[0][4] += w00 * q4;
                            sums[1][0] += w10 * q0;
                            sums[1][1] += w10 * q1;
                            sums[1][2] += w10 * q2;
                            sums[1][3] += w10 * q3;
                            sums[1][4] += w10 * q4;
                            sums[2][0] += w01 * q0;
                            sums[2][1] += w01 * q1;
                            sums[2][2] += w01 * q2;
                            sums[2][3] += w01 * q3;
                            sums[2][4] += w01 * q4;
                            sums[3][0] += w11 * q0;
                            sums[3][1] += w11 * q1;
                            sums[3][2] += w11 * q2;
                            sums[3][3] += w11 * q3;
                            sums[3][4] += w11 * q4;
                        }
                    }
                }
                __shared__ float warps[accum_threads / 32][20];
                reduce_warps_20(sums, warps);
                const bool any_difference = __syncthreads_or(differs);
                auto* block = partials + (cell * chunks + static_cast<int>(blockIdx.x)) * partial_size;
                if (threadIdx.x == 20)
                    block[20] = static_cast<float>(any_difference || (!first && block[20]));
                if (threadIdx.x < 20) {
                    float sum = 0.f;
#pragma unroll
                    for (int w_idx = 0; w_idx < accum_threads / 32; ++w_idx)
                        sum += warps[w_idx][threadIdx.x];
                    float& dst = block[threadIdx.x];
                    dst = first ? sum : dst + sum;
                }
                return;
            } else {
                const int x1 = t.x + t.w;
                const int y1 = t.y + t.h;
                int cur_bin = -1;
                // 8 warps * 2 rows = 16 rows per 32x16 block
                for (int step = 0; step < 2; ++step) {
                    const int x = t.x + static_cast<int>(blockIdx.x) * 32 + lane;
                    const int y = t.y + static_cast<int>(blockIdx.y) * 16 + warp * 2 + step;
                    int bin = -1;
                    bool px_differs = false;
                    Location p{};
                    float q[5]{};
                    if (x < x1 && y < y1) {
                        const int xx = x - t.x, yy = y - t.y;
                        if (xx >= 0 && yy >= 0 && xx < t.w && yy < t.h &&
                            (seam || (xx > 0 && xx < t.w - 1)) && yy > 0 && yy < t.h - 1) {
                            const int a = yy * t.w + xx;
                            p = locate<true>(t, x, y, s_row);
                            Source s{};
                            float w = 1.f;
                            if (weight)
                                w = float_weight ? static_cast<const float*>(weight)[a]
                                                 : static_cast<float>(static_cast<const uint8_t*>(weight)[a] > 0);
                            const int left = xx == 0 ? t.w - 1 : -1, right = xx == t.w - 1 ? 1 - t.w : 1;
                            const bool valid_stencil = !valid || (valid[a] && valid[a + left] && valid[a + right] &&
                                                                  valid[a - t.w] && valid[a + t.w]);
                            if (w > 0.f && valid_stencil && source(p, t, s)) {
                                const float4 jac = control_jacobian(t.view, p.x, p.y);
                                float ss = 0.f;
#pragma unroll 1
                                for (int c = 0; c < 3; ++c) {
                                    const int i = c * plane_stride + a;
                                    const float img_c = __ldg(&image[i]);
                                    const float ix = .5f * (__ldg(&image[i + right]) - __ldg(&image[i + left]));
                                    const float iy = .5f * (__ldg(&image[i + t.w]) - __ldg(&image[i - t.w]));
                                    const float dx = jac.x * ix + jac.y * iy;
                                    const float dy = jac.z * ix + jac.w * iy;
                                    const float residual = img_c - rendered.load(static_cast<size_t>(i));
                                    ss += residual * residual;
                                    const float g = grad ? -epsilon * scale_values * (grad[i] + (raw_grad ? raw_grad[i] : 0.f)) : residual;
                                    q[0] += dx * g;
                                    q[1] += dy * g;
                                    q[2] += dx * dx;
                                    q[3] += dx * dy;
                                    q[4] += dy * dy;
                                }
                                if (isfinite(ss)) {
                                    const float rho = epsilon * rsqrtf(ss * (1.f / 3.f) + epsilon * epsilon);
                                    const bool counted = xx >= mx && yy >= my && xx < t.w - mx && yy < t.h - my;
                                    const float curvature = counted ? rho * w : 0.f;
                                    for (int f = 2; f < 5; ++f)
                                        q[f] *= curvature;
                                    if (!grad)
                                        for (int f = 0; f < 2; ++f)
                                            q[f] *= rho * w;
                                    if (isfinite(q[0]) && isfinite(q[1]) && isfinite(q[2]) && isfinite(q[3]) && isfinite(q[4])) {
                                        px_differs = ss > 0.f;
                                        bin = p.cell - p.cell / side;
                                    }
                                }
                            }
                        }
                    }
                    if (__any_sync(0xffffffffu, bin >= 0 && cur_bin >= 0 && bin != cur_bin)) {
                        flush_warp_bins(partials, cur_bin, sums, differs, lane);
                        cur_bin = -1;
                        differs = false;
#pragma unroll
                        for (int k = 0; k < 4; ++k)
#pragma unroll
                            for (int f = 0; f < 5; ++f)
                                sums[k][f] = 0.f;
                    }
                    if (bin >= 0) {
                        cur_bin = bin;
                        differs |= px_differs;
#pragma unroll
                        for (int k = 0; k < 4; ++k)
#pragma unroll
                            for (int f = 0; f < 5; ++f)
                                sums[k][f] += p.weight(k) * q[f];
                    }
                }
                __shared__ float warps[accum_threads / 32][20];
                __shared__ int warp_bin[accum_threads / 32];
                const unsigned active = __ballot_sync(0xffffffffu, cur_bin >= 0);
                const int first_bin = active ? __shfl_sync(0xffffffffu, cur_bin, __ffs(active) - 1) : -1;
                if (lane == 0)
                    warp_bin[warp] = first_bin;
                __syncthreads();
                int common = -1;
                for (int w_idx = 0; w_idx < accum_threads / 32; ++w_idx)
                    if (warp_bin[w_idx] >= 0) {
                        common = warp_bin[w_idx];
                        break;
                    }
                if (__syncthreads_and(common >= 0 && (cur_bin < 0 || cur_bin == common))) {
                    reduce_warps_20(sums, warps);
                    const bool any_difference = __syncthreads_or(differs);
                    auto* dst = partials + common * partial_size;
                    if (threadIdx.x == 20 && any_difference)
                        atomicExch(dst + 20, 1.f);
                    if (threadIdx.x < 20) {
                        float sum = 0.f;
#pragma unroll
                        for (int w_idx = 0; w_idx < accum_threads / 32; ++w_idx)
                            sum += warps[w_idx][threadIdx.x];
                        if (sum != 0.f)
                            atomicAdd(dst + threadIdx.x, sum);
                    }
                } else {
                    flush_warp_bins(partials, cur_bin, sums, differs, lane);
                }
            }
        }
        __global__ void fold_partials_into_shared(const float* __restrict__ src_partials,
                                                  float* __restrict__ dst_shared,
                                                  const int chunks,
                                                  const bool reset) {
            const int cell = static_cast<int>(blockIdx.x);
            const int idx = static_cast<int>(threadIdx.x);
            if (idx >= partial_size)
                return;
            float* dst = dst_shared + cell * partial_size;
            if (idx < 20) {
                float sum = 0.f;
                for (int j = 0; j < chunks; ++j)
                    sum += src_partials[(cell * chunks + j) * partial_size + idx];
                dst[idx] = reset ? sum : (dst[idx] + sum);
            } else {
                bool differs = !reset && (dst[20] != 0.f);
                for (int j = 0; j < chunks; ++j)
                    differs |= (src_partials[(cell * chunks + j) * partial_size + 20] != 0.f);
                dst[20] = differs ? 1.f : 0.f;
            }
        }
        template <bool RemoveMeanShift>
        __global__ void update_row(float2* row, const float* partials, int chunks, Tile t, Solver solver, float step) {
            const int side = t.side, cells = side - 1, points = side * side;
            const int i = threadIdx.x, x = i % side, y = i / side;
            extern __shared__ float2 shared[];
            float2* old = shared;
            float* trace = reinterpret_cast<float*>(old + points);
            float q[5]{};
            bool differs = false;
            for (int k = 0; k < 4; ++k) {
                int cx = x - (k & 1);
                const int cy = y - (k >> 1);
                // A panorama's first and last control column are one longitude: both gather the cells on either side.
                if ((t.wrap || parent::periodic(t.view)) && cx < 0)
                    cx = cells - 1;
                if ((t.wrap || parent::periodic(t.view)) && cx == cells)
                    cx = 0;
                if (cx < 0 || cx >= cells || cy < 0 || cy >= cells)
                    continue;
                for (int j = 0; j < chunks; ++j) {
                    const auto* block = partials + ((cy * cells + cx) * chunks + j) * partial_size;
                    differs |= block[20] != 0;
                    for (int f = 0; f < 5; ++f)
                        q[f] += block[k * 5 + f];
                }
            }
            old[i] = row[i];
            trace[i] = q[2] + q[4];
            if (!__syncthreads_or(differs)) {
                // Equal images can leave roundoff in a windowed loss derivative.
                q[0] = q[1] = 0;
            }
            float mean = 0;
            for (int j = 0; j < points; ++j)
                mean += trace[j];
            mean /= 2 * points;
            if (!(mean > 0 && isfinite(mean)))
                return;
            float2 lap{};
            int degree = 0;
            // A panorama's seam column has the column across the seam as its outer neighbour.
            const int seam = t.wrap || parent::periodic(t.view) ? cells - 1 : 0;
            const int offsets[4] = {x > 0 ? -1 : seam, x < cells ? 1 : -seam, y > 0 ? -side : 0, y < cells ? side : 0};
            for (int offset : offsets)
                if (offset) {
                    lap.x += old[i].x - old[i + offset].x;
                    lap.y += old[i].y - old[i + offset].y;
                    ++degree;
                }
            const float diagonal = mean * (2 * degree * solver.smoothness + solver.prior + solver.damping);
            const float a = q[2] + diagonal, b = q[3], c = q[4] + diagonal, det = a * c - b * b;
            const float gx = q[0] + mean * (solver.smoothness * lap.x + solver.prior * old[i].x);
            const float gy = q[1] + mean * (solver.smoothness * lap.y + solver.prior * old[i].y);
            float2 next_val = old[i];
            const float limit = solver.reach * min(t.width, t.height);
            if (det > 0) {
                const float dx = (c * gx - b * gy) / det, dy = (a * gy - b * gx) / det;
                const float length = hypotf(dx * t.sx, dy * t.sy);
                if (isfinite(length)) {
                    const float scale = step * (length > solver.max_pixels ? solver.max_pixels / length : 1.f);
                    float2 moved = make_float2(old[i].x - scale * dx, old[i].y - scale * dy);
                    const float reach = hypotf(moved.x * t.sx, moved.y * t.sy);
                    if (limit > 0 && reach > limit)
                        moved = make_float2(moved.x * (limit / reach), moved.y * (limit / reach));
                    next_val = moved;
                }
            }
            if constexpr (RemoveMeanShift) {
                // Project out constant angular shift so shared lens correction stays orthogonal
                // to rigid camera rotation and shared inter-lens extrinsics, then apply one uniform
                // scale factor if needed so both zero-mean and reach-limit invariants hold simultaneously.
                __syncthreads();
                old[i] = next_val;
                __syncthreads();
                float mx = 0.f, my = 0.f;
                for (int j = 0; j < points; ++j) {
                    mx += old[j].x;
                    my += old[j].y;
                }
                mx /= points;
                my /= points;
                next_val.x -= mx;
                next_val.y -= my;
                __syncthreads();
                old[i] = next_val;
                __syncthreads();
                if (limit > 0.f) {
                    float max_reach = 0.f;
                    for (int j = 0; j < points; ++j)
                        max_reach = fmaxf(max_reach, hypotf(old[j].x * t.sx, old[j].y * t.sy));
                    if (max_reach > limit) {
                        const float uniform_scale = limit / max_reach;
                        next_val = make_float2(next_val.x * uniform_scale, next_val.y * uniform_scale);
                    }
                }
                row[i] = next_val;
            } else {
                if (det > 0)
                    row[i] = next_val;
            }
        }
        void reserve(Tensor& buffer, TensorShape shape, DataType dtype = DataType::Float32) {
            const auto stream = getCurrentCUDAStream();
            if (!buffer.is_valid() || buffer.shape() != shape || buffer.dtype() != dtype)
                buffer = Tensor::empty(shape, Device::CUDA, dtype);
            else if (buffer.stream() != stream) {
                buffer.sync_to_stream(stream);
                buffer.set_stream(stream);
            }
        }
        int chunks_for(Tile t) {
            const int cells = t.side - 1;
            if (t.view.view)
                return 1;
            const int cell_px = ((t.width + cells - 1) / cells) * ((t.height + cells - 1) / cells);
            return std::clamp((cell_px + 2047) / 2048, 1, 8);
        }
    } // namespace

    Tensor CalibrationCorrection::warp(int slot, float fx, float fy, int x, int y, const Tensor& photo, const Tensor& render,
                                       Tensor& mask, Tensor& structure, Tensor& edge, bool first_tile, const Composite* composite,
                                       bool wrap, const UndistortParams* view) {
        return sample_image(slot, fx * .001f, fy * .001f, x, y, photo, render, mask, structure, edge, first_tile, composite, wrap, view);
    }

    Tensor CalibrationCorrection::apply_shared_to_render(const int photo_slot, const float fx, const float fy,
                                                         const Tensor& render, const bool wrap) const {
        if (!is_shared() || !field_.is_valid() || !render.is_valid() ||
            render.device() != Device::CUDA || render.ndim() != 3 || render.shape()[0] != 3) {
            return render;
        }
        const int resolved_slot = slot_for(photo_slot);
        if (resolved_slot < 0 || static_cast<size_t>(resolved_slot) >= field_.shape()[0]) {
            return render;
        }
        if (shared_slot_is_zero(resolved_slot)) {
            return render;
        }
        const auto h = render.shape()[1];
        const auto w = render.shape()[2];
        if (h == 0 || w == 0) {
            return render;
        }
        const auto stream = getCurrentCUDAStream();
        Tensor src = render;
        if (src.dtype() != DataType::Float32) {
            src = src.to(DataType::Float32);
        }
        if (!src.is_contiguous()) {
            src = src.contiguous();
        }
        src.sync_to_stream(stream);
        field_.sync_to_stream(stream);
        const int side = static_cast<int>(field_.shape()[1]);
        const int points = side * side;
        Tensor out = Tensor::empty({3, h, w}, Device::CUDA, DataType::Float32);
        const UnmappedTile tile{
            static_cast<int>(w), static_cast<int>(h), 0, 0,
            static_cast<int>(w), static_cast<int>(h), side,
            fx * 0.001f, fy * 0.001f, wrap};
        const Maps maps{};
        const float2* row = reinterpret_cast<const float2*>(field_.ptr<float>()) + resolved_slot * points;
        const dim3 sample_block(32, 8);
        const dim3 sample_grid(static_cast<unsigned>((w + 31) / 32), static_cast<unsigned>((h + 7) / 8));
        const size_t row_smem = static_cast<size_t>(points) * sizeof(float2);
        sample<false, false, true><<<sample_grid, sample_block, row_smem, stream>>>(
            tile, src.ptr<float>(), kernels::FloatImageView(src), row, out.ptr<float>(), maps);
        LFS_CUDA_LAUNCH_CHECK(stream, "training.calibration.apply_shared_to_render");
        return out;
    }

    Tensor CalibrationCorrection::apply_shared_to_target(const int photo_slot, const float fx, const float fy,
                                                         const Tensor& photo, Tensor& weight_inout,
                                                         const bool wrap) const {
        if (!is_shared() || !field_.is_valid() || !photo.is_valid() ||
            photo.device() != Device::CUDA || photo.ndim() != 3 || photo.shape()[0] != 3) {
            return photo;
        }
        const int resolved_slot = slot_for(photo_slot);
        if (resolved_slot < 0 || static_cast<size_t>(resolved_slot) >= field_.shape()[0]) {
            return photo;
        }
        if (shared_slot_is_zero(resolved_slot)) {
            return photo;
        }
        const auto h = photo.shape()[1];
        const auto w = photo.shape()[2];
        if (h == 0 || w == 0) {
            return photo;
        }
        const auto stream = getCurrentCUDAStream();
        Tensor src = photo;
        if (src.dtype() != DataType::Float32) {
            src = src.to(DataType::Float32);
        }
        if (!src.is_contiguous()) {
            src = src.contiguous();
        }
        src.sync_to_stream(stream);
        field_.sync_to_stream(stream);
        const int side = static_cast<int>(field_.shape()[1]);
        const int points = side * side;
        Tensor out = Tensor::empty({3, h, w}, Device::CUDA, DataType::Float32);
        Tensor valid_u8 = Tensor::empty({h, w}, Device::CUDA, DataType::UInt8);
        Maps maps{};
        maps.out_valid = valid_u8.ptr<uint8_t>();
        Tensor weight_src;
        Tensor weight_out;
        if (weight_inout.is_valid() && weight_inout.device() == Device::CUDA &&
            weight_inout.numel() == h * w) {
            weight_src = weight_inout.dtype() == DataType::Float32
                             ? (weight_inout.is_contiguous() ? weight_inout : weight_inout.contiguous())
                             : weight_inout.to(DataType::Float32).contiguous();
            weight_src.sync_to_stream(stream);
            weight_out = Tensor::empty({h, w}, Device::CUDA, DataType::Float32);
            maps.mask = weight_src.ptr<float>();
            maps.out_mask = weight_out.ptr<float>();
            maps.mask_float = true;
        }
        const UnmappedTile tile{
            static_cast<int>(w), static_cast<int>(h), 0, 0,
            static_cast<int>(w), static_cast<int>(h), side,
            fx * 0.001f, fy * 0.001f, wrap};
        const float2* row = reinterpret_cast<const float2*>(field_.ptr<float>()) + resolved_slot * points;
        const dim3 sample_block(32, 8);
        const dim3 sample_grid(static_cast<unsigned>((w + 31) / 32), static_cast<unsigned>((h + 7) / 8));
        const size_t row_smem = static_cast<size_t>(points) * sizeof(float2);
        sample<false, false><<<sample_grid, sample_block, row_smem, stream>>>(
            tile, src.ptr<float>(), kernels::FloatImageView(src), row, out.ptr<float>(), maps);
        LFS_CUDA_LAUNCH_CHECK(stream, "training.calibration.apply_shared_to_target");
        if (weight_out.is_valid()) {
            weight_inout = (weight_out * valid_u8.to(DataType::Float32)).contiguous();
        } else {
            weight_inout = valid_u8.to(DataType::Float32).contiguous();
        }
        return out;
    }

    Tensor CalibrationCorrection::sample_image(int slot, float sx, float sy, int x, int y, const Tensor& photo, const Tensor& render,
                                               Tensor& mask, Tensor& structure, Tensor& edge, bool first_tile,
                                               const Composite* composite, bool wrap, const UndistortParams* view) {
        const auto stream = getCurrentCUDAStream();
        LFS_ASSERT(photo.is_valid() && render.is_valid() &&
                   photo.device() == Device::CUDA && render.device() == Device::CUDA &&
                   photo.ndim() == 3 && photo.shape()[0] == 3 &&
                   render.ndim() == 3 && render.shape()[0] == 3 &&
                   (photo.dtype() == DataType::Float32 || photo.dtype() == DataType::UInt8) &&
                   (render.dtype() == DataType::Float32 || render.dtype() == DataType::Float16));
        (void)photo.data_ptr();
        (void)render.data_ptr();
        const int resolved_slot = slot_for(slot);
        const int side = field_.shape()[1], points = side * side;
        const auto w = render.shape()[2], h = render.shape()[1];
        LFS_ASSERT(resolved_slot >= 0 && size_t(resolved_slot) < field_.shape()[0] && x >= 0 && y >= 0 &&
                   w > 0 && h > 0 && x + w <= photo.shape()[2] && y + h <= photo.shape()[1] &&
                   photo.is_contiguous() && render.is_contiguous());
        tile_ = {int(photo.shape()[2]), int(photo.shape()[1]), x, y, int(w), int(h), side, sx, sy, wrap};
        if (view) {
            tile_.view = *view;
            tile_.limit = fisheye_radial_limit(view->distortion);
        }
        slot_ = resolved_slot;
        first_tile_ = first_tile;
        field_.sync_to_stream(stream);
        if (field_.stream() != stream)
            field_.set_stream(stream);
        photo.sync_to_stream(stream);
        render.sync_to_stream(stream);
        reserve(image_, {3, h, w});
        reserve(validity_, {h, w}, DataType::UInt8);
        Maps maps{};
        maps.out_valid = validity_.ptr<uint8_t>();
        if (composite) {
            LFS_ASSERT(composite->alpha->is_contiguous() && composite->alpha->numel() * 3 == photo.numel() &&
                       (composite->background->numel() == 3 || composite->background->numel() == photo.numel()));
            composite->alpha->sync_to_stream(stream);
            composite->background->sync_to_stream(stream);
            maps.alpha = composite->alpha->ptr<float>();
            maps.background = composite->background->ptr<float>();
            maps.background_image = composite->background->numel() != 3;
            if (composite->stable) {
                composite->stable_background->sync_to_stream(stream);
                if (composite->stable->stream() != stream)
                    composite->stable->set_stream(stream);
                maps.stable_background = composite->stable_background->ptr<float>();
                maps.stable = composite->stable->ptr<float>();
            }
        }
        if (mask.is_valid()) {
            mask.sync_to_stream(stream);
            reserve(mask_, {h, w}, mask.dtype());
            maps.mask = mask.data_ptr();
            maps.out_mask = mask_.data_ptr();
            maps.mask_float = mask.dtype() == DataType::Float32;
        }
        if (structure.is_valid()) {
            structure.sync_to_stream(stream);
            reserve(structure_, {h, w});
            maps.structure = structure.ptr<float>();
            maps.out_structure = structure_.ptr<float>();
        }
        if (edge.is_valid()) {
            edge.sync_to_stream(stream);
            reserve(edge_, {h, w});
            maps.edge = edge.ptr<float>();
            maps.out_edge = edge_.ptr<float>();
        }
        const float2* row = reinterpret_cast<const float2*>(field_.ptr<float>()) + resolved_slot * points;
        const dim3 sample_block(32, 8);
        const dim3 sample_grid(static_cast<unsigned>((w + 31) / 32), static_cast<unsigned>((h + 7) / 8));
        const size_t row_smem = static_cast<size_t>(points) * sizeof(float2);
        const auto launch_sample = [&]<bool HasAlpha>(auto src) {
            if (view) {
                sample<true, HasAlpha><<<sample_grid, sample_block, row_smem, stream>>>(
                    tile_, src, kernels::FloatImageView(render), row, image_.ptr<float>(), maps);
                LFS_CUDA_LAUNCH_CHECK(stream, "training.calibration.sample");
            } else {
                sample<false, HasAlpha><<<sample_grid, sample_block, row_smem, stream>>>(
                    make_unmapped(tile_), src, kernels::FloatImageView(render), row, image_.ptr<float>(), maps);
                LFS_CUDA_LAUNCH_CHECK(stream, "training.calibration.sample");
            }
        };
        const auto dispatch = [&](auto src) {
            if (maps.alpha)
                launch_sample.template operator()<true>(src);
            else
                launch_sample.template operator()<false>(src);
        };
        if (photo.dtype() == DataType::UInt8)
            dispatch(photo.ptr<uint8_t>());
        else
            dispatch(photo.ptr<float>());
        if (maps.mask)
            mask = mask_;
        if (maps.structure)
            structure = structure_;
        if (maps.edge)
            edge = edge_;
        return image_;
    }

    void CalibrationCorrection::accumulate(const Tensor& render, const Tensor& gradient, const Tensor& weight, float values,
                                           int margin, const kernels::DecoupledRawGradient* raw,
                                           const std::function<char*(size_t)>& scratch, const float* values_dev) {
        const auto stream = getCurrentCUDAStream();
        const int side = tile_.side, cells = side - 1, points = side * side;
        const int chunks = chunks_for(tile_);
        const Tensor* full = &gradient;
        const float* raw_grad_ptr = nullptr;
        std::optional<cudaStream_t> precomputed_producer_stream;
        std::optional<cudaStream_t> copied_gradient_producer_stream;
        Tensor scratch_sum;
        if (raw && gradient.is_valid()) {
            if (raw->precomputed.is_valid()) {
                LFS_ASSERT(raw->precomputed.device() == Device::CUDA);
                (void)raw->precomputed.data_ptr();
                LFS_ASSERT(raw->precomputed.is_contiguous() &&
                           raw->precomputed.dtype() == DataType::Float32 &&
                           raw->precomputed.numel() == gradient.numel());
                precomputed_producer_stream = raw->precomputed.stream();
                raw->precomputed.sync_to_stream(stream);
                raw_grad_ptr = raw->precomputed.ptr<float>();
            } else {
                // The target enters both parts of the decoupled loss, so its gradient is their sum.
                Tensor* sum = &gradient_;
                if (scratch) {
                    const size_t bytes = gradient.numel() * sizeof(float);
                    char* const memory = scratch(bytes);
                    if (!memory)
                        throw MemoryAllocationError(AllocationFailure{
                            .requested_bytes = bytes,
                            .label = "training.loss_step_scratch",
                            .operation = "calibration.gradient"});
                    scratch_sum = Tensor::from_blob(memory, gradient.shape(), Device::CUDA, DataType::Float32, stream);
                    sum = &scratch_sum;
                } else {
                    reserve(gradient_, gradient.shape());
                }
                copied_gradient_producer_stream = gradient.stream();
                gradient.sync_to_stream(stream);
                sum->copy_from(gradient);
                kernels::accumulate_decoupled_raw_gradient(*raw, *sum);
                full = sum;
            }
        }
        reserve(partials_, {size_t(cells * cells), size_t(chunks), partial_size});
        const auto field_producer_stream = field_.stream();
        const auto image_producer_stream = image_.stream();
        const std::optional<cudaStream_t> validity_producer_stream =
            validity_.is_valid() ? std::optional<cudaStream_t>(validity_.stream()) : std::nullopt;
        field_.sync_to_stream(stream);
        LFS_ASSERT(image_.is_valid() && image_.device() == Device::CUDA);
        image_.sync_to_stream(stream);
        const float2* row = reinterpret_cast<const float2*>(field_.ptr<float>()) + slot_ * points;
        const uint8_t* valid_ptr = nullptr;
        if (validity_.is_valid() && validity_.numel() == size_t(tile_.w) * size_t(tile_.h)) {
            validity_.sync_to_stream(stream);
            valid_ptr = validity_.ptr<uint8_t>();
        }
        LFS_ASSERT(render.is_valid() && render.device() == Device::CUDA &&
                   render.ndim() == 3 && render.shape()[0] == 3 &&
                   render.shape()[1] == size_t(tile_.h) && render.shape()[2] == size_t(tile_.w) &&
                   (render.dtype() == DataType::Float32 || render.dtype() == DataType::Float16));
        (void)render.data_ptr();
        LFS_ASSERT(render.is_contiguous());
        const auto render_producer_stream = render.stream();
        render.sync_to_stream(stream);
        std::optional<cudaStream_t> full_producer_stream;
        if (full->is_valid()) {
            (void)full->data_ptr();
            LFS_ASSERT(full->device() == Device::CUDA && full->dtype() == DataType::Float32 &&
                       full->is_contiguous() && full->numel() == size_t(3) * size_t(tile_.h) * size_t(tile_.w));
            full_producer_stream = full->stream();
            full->sync_to_stream(stream);
        }
        std::optional<cudaStream_t> weight_producer_stream;
        if (weight.is_valid()) {
            (void)weight.data_ptr();
            LFS_ASSERT(weight.device() == Device::CUDA && weight.is_contiguous() &&
                       (weight.dtype() == DataType::Float32 || weight.dtype() == DataType::UInt8 ||
                        weight.dtype() == DataType::Bool) &&
                       weight.numel() == size_t(tile_.h) * size_t(tile_.w));
            weight_producer_stream = weight.stream();
            weight.sync_to_stream(stream);
        }
        const size_t row_smem = static_cast<size_t>(points) * sizeof(float2);
        if (tile_.view.view) {
            if (first_tile_)
                partials_.fill_(0.f, stream);
            accumulate_tile<true><<<dim3((tile_.w + 31) / 32, (tile_.h + 15) / 16), accum_threads, row_smem, stream>>>(
                tile_, row, image_.ptr<float>(), kernels::FloatImageView(render),
                full->is_valid() ? full->ptr<float>() : nullptr, raw_grad_ptr,
                weight.is_valid() ? weight.data_ptr() : nullptr,
                weight.is_valid() && weight.dtype() == DataType::Float32,
                valid_ptr, values, values_dev, margin, partials_.ptr<float>(), chunks, first_tile_);
            LFS_CUDA_LAUNCH_CHECK(stream, "training.calibration.accumulate");
        } else {
            accumulate_tile<false><<<dim3(chunks, cells * cells), accum_threads, row_smem, stream>>>(
                make_unmapped(tile_), row, image_.ptr<float>(), kernels::FloatImageView(render),
                full->is_valid() ? full->ptr<float>() : nullptr, raw_grad_ptr,
                weight.is_valid() ? weight.data_ptr() : nullptr,
                weight.is_valid() && weight.dtype() == DataType::Float32,
                valid_ptr, values, values_dev, margin, partials_.ptr<float>(), chunks, first_tile_);
            LFS_CUDA_LAUNCH_CHECK(stream, "training.calibration.accumulate");
        }
        auto bridge_back = [&](const cudaStream_t producer_stream) {
            if (producer_stream != stream && !core::is_stream_retired(producer_stream) &&
                !core::bridgeStreams(stream, producer_stream)) {
                throw std::runtime_error("CUDA calibration stream synchronization failed");
            }
        };
        bridge_back(field_producer_stream);
        bridge_back(image_producer_stream);
        bridge_back(render_producer_stream);
        if (validity_producer_stream)
            bridge_back(*validity_producer_stream);
        if (full->is_valid())
            kernels::record_borrowed_loss_view_use(*full, stream, full_producer_stream);
        if (copied_gradient_producer_stream)
            kernels::record_borrowed_loss_view_use(gradient, stream, copied_gradient_producer_stream);
        if (weight_producer_stream)
            bridge_back(*weight_producer_stream);
        if (raw && raw->precomputed.is_valid())
            kernels::record_borrowed_loss_view_use(raw->precomputed, stream, precomputed_producer_stream);
    }

    void CalibrationCorrection::clear_outside(Tensor& gradient) const {
        const auto stream = getCurrentCUDAStream();
        const int n = tile_.w * tile_.h;
        const int channels = (gradient.numel() == size_t(n)) ? 1 : 3;
        LFS_ASSERT(gradient.is_valid() && gradient.device() == Device::CUDA);
        (void)gradient.data_ptr();
        LFS_ASSERT(gradient.is_contiguous() && gradient.dtype() == DataType::Float32 &&
                   gradient.numel() == size_t(channels * n));
        LFS_ASSERT(validity_.is_valid() && validity_.numel() == size_t(n));
        const auto gradient_producer_stream = gradient.stream();
        const auto validity_producer_stream = validity_.stream();
        gradient.sync_to_stream(stream);
        if (gradient.stream() != stream)
            gradient.set_stream(stream);
        validity_.sync_to_stream(stream);
        const int vec_n = (n + 3) / 4;
        clear_outside_valid<<<(vec_n + 255) / 256, 256, 0, stream>>>(
            validity_.ptr<uint8_t>(), gradient.ptr<float>(), n, channels);
        LFS_CUDA_LAUNCH_CHECK(stream, "training.calibration.clear_outside");
        kernels::record_borrowed_loss_view_use(gradient, stream, gradient_producer_stream);
        if (validity_producer_stream != stream && !core::is_stream_retired(validity_producer_stream) &&
            !core::bridgeStreams(stream, validity_producer_stream)) {
            throw std::runtime_error("CUDA calibration clear_outside stream synchronization failed");
        }
    }

    Tensor CalibrationCorrection::follow(const Tensor& prior, bool normal) const {
        const auto stream = getCurrentCUDAStream();
        const int channels = normal ? 3 : 1, points = tile_.side * tile_.side;
        const auto& shape = prior.shape();
        LFS_ASSERT(prior.is_valid() && prior.device() == Device::CUDA && prior.dtype() == DataType::Float32);
        (void)prior.data_ptr();
        LFS_ASSERT(prior.is_contiguous() &&
                   shape.rank() >= 2 && prior.numel() == size_t(channels) * shape[shape.rank() - 1] * shape[shape.rank() - 2]);
        const int w = int(shape[shape.rank() - 1]), h = int(shape[shape.rank() - 2]);
        // The field is read at the prior's own pixel centres, its displacement scaled to the prior's pixels.
        Tile t{w, h, 0, 0, w, h, tile_.side, tile_.sx * w / tile_.width, tile_.sy * h / tile_.height, tile_.wrap};
        if (tile_.view.view) {
            t.view = tile_.view;
            t.limit = tile_.limit;
            t.view.dst_fx *= float(w) / tile_.width;
            t.view.dst_cx *= float(w) / tile_.width;
            t.view.dst_fy *= float(h) / tile_.height;
            t.view.dst_cy *= float(h) / tile_.height;
            t.view.dst_width = w;
            t.view.dst_height = h;
        }
        const auto field_producer_stream = field_.stream();
        field_.sync_to_stream(stream);
        prior.sync_to_stream(stream);
        auto output = Tensor::empty(shape, Device::CUDA);
        output.set_stream(stream);
        const float2* row = reinterpret_cast<const float2*>(field_.ptr<float>()) + slot_ * points;
        if (tile_.view.view) {
            follow_prior<true><<<(w * h + 255) / 256, 256, 0, stream>>>(t, row, prior.ptr<float>(), output.ptr<float>(), channels);
            LFS_CUDA_LAUNCH_CHECK(stream, "training.calibration.follow_prior");
        } else {
            follow_prior<false><<<(w * h + 255) / 256, 256, 0, stream>>>(
                make_unmapped(t), row, prior.ptr<float>(), output.ptr<float>(), channels);
            LFS_CUDA_LAUNCH_CHECK(stream, "training.calibration.follow_prior");
        }
        if (field_producer_stream != stream && !core::is_stream_retired(field_producer_stream) &&
            !core::bridgeStreams(stream, field_producer_stream)) {
            throw std::runtime_error("CUDA calibration field stream synchronization failed");
        }
        return output;
    }

    void CalibrationCorrection::update(const float scale) {
        if (!(scale > 0.f))
            return;
        const auto stream = getCurrentCUDAStream();
        const int points = tile_.side * tile_.side;
        LFS_ASSERT(partials_.is_valid() && partials_.device() == Device::CUDA);
        const auto partials_producer_stream = partials_.stream();
        partials_.sync_to_stream(stream);
        field_.sync_to_stream(stream);
        if (field_.stream() != stream)
            field_.set_stream(stream);
        auto row = reinterpret_cast<float2*>(field_.ptr<float>()) + slot_ * points;
        if (is_shared()) {
            const int cells = tile_.side - 1;
            const int cell_count = cells * cells;
            const size_t lens_slots = field_.shape()[0];
            reserve(shared_partials_, {lens_slots, static_cast<size_t>(cell_count), partial_size});
            const size_t slot_idx = static_cast<size_t>(slot_);
            if (shared_accum_count_.size() != lens_slots)
                shared_accum_count_.assign(lens_slots, 0);
            if (shared_slot_zero_.size() != lens_slots)
                shared_slot_zero_.assign(lens_slots, 1u);
            const bool reset = (shared_accum_count_[slot_idx] == 0);
            float* dst_slot = shared_partials_.ptr<float>() + slot_idx * static_cast<size_t>(cell_count) * partial_size;
            fold_partials_into_shared<<<cell_count, 32, 0, stream>>>(
                partials_.ptr<float>(), dst_slot, chunks_for(tile_), reset);
            LFS_CUDA_LAUNCH_CHECK(stream, "training.calibration.fold_shared");
            if (++shared_accum_count_[slot_idx] >= shared_batch_size_) {
                update_row<true><<<1, points, 3 * points * sizeof(float), stream>>>(
                    row, dst_slot, 1, tile_, shared_constants, step_ * scale);
                LFS_CUDA_LAUNCH_CHECK(stream, "training.calibration.update_shared");
                shared_accum_count_[slot_idx] = 0;
                shared_slot_zero_[slot_idx] = 0u;
                last_updated_shared_slot_ = static_cast<int>(slot_idx);
            }
        } else {
            update_row<false><<<1, points, 3 * points * sizeof(float), stream>>>(
                row, partials_.ptr<float>(), chunks_for(tile_), tile_, constants, step_ * scale);
            LFS_CUDA_LAUNCH_CHECK(stream, "training.calibration.update");
        }
        if (partials_producer_stream != stream && !core::is_stream_retired(partials_producer_stream) &&
            !core::bridgeStreams(stream, partials_producer_stream)) {
            throw std::runtime_error("CUDA calibration partials stream synchronization failed");
        }
    }

    bool CalibrationCorrection::download_shared_slot_and_weights(
        const int slot,
        std::array<float, 2 * grid * grid>& delta_u_mrad,
        std::array<float, grid * grid>& control_weights) const {
        delta_u_mrad.fill(0.0f);
        control_weights.fill(0.0f);
        if (!is_shared() || !field_.is_valid() || slot < 0 ||
            static_cast<size_t>(slot) >= field_.shape()[0]) {
            return false;
        }
        const auto stream = getCurrentCUDAStream();
        field_.sync_to_stream(stream);
        constexpr int points = grid * grid;
        const float* row = field_.ptr<float>() + static_cast<size_t>(slot) * static_cast<size_t>(2 * points);
        LFS_CUDA_CHECK(cudaMemcpyAsync(
            delta_u_mrad.data(), row, static_cast<size_t>(2 * points) * sizeof(float),
            cudaMemcpyDeviceToHost, stream));

        constexpr int cells = grid - 1;
        constexpr int cell_count = cells * cells;
        std::array<float, cell_count * partial_size> host_partials{};
        const bool have_partials =
            shared_partials_.is_valid() &&
            shared_partials_.ndim() == 3 &&
            static_cast<size_t>(slot) < shared_partials_.shape()[0] &&
            shared_partials_.shape()[1] == static_cast<size_t>(cell_count) &&
            shared_partials_.shape()[2] == static_cast<size_t>(partial_size);
        if (have_partials) {
            shared_partials_.sync_to_stream(stream);
            const float* src_slot =
                shared_partials_.ptr<float>() +
                static_cast<size_t>(slot) * static_cast<size_t>(cell_count * partial_size);
            LFS_CUDA_CHECK(cudaMemcpyAsync(
                host_partials.data(), src_slot, host_partials.size() * sizeof(float),
                cudaMemcpyDeviceToHost, stream));
        }
        LFS_CUDA_CHECK(cudaStreamSynchronize(stream));

        if (have_partials) {
            for (int i = 0; i < points; ++i) {
                const int x = i % grid;
                const int y = i / grid;
                float trace = 0.0f;
                for (int k = 0; k < 4; ++k) {
                    const int cx = x - (k & 1);
                    const int cy = y - (k >> 1);
                    if (cx < 0 || cx >= cells || cy < 0 || cy >= cells)
                        continue;
                    const float* block = host_partials.data() + (cy * cells + cx) * partial_size;
                    const float q2 = block[k * 5 + 2];
                    const float q4 = block[k * 5 + 4];
                    if (std::isfinite(q2) && std::isfinite(q4))
                        trace += std::max(0.0f, q2 + q4);
                }
                control_weights[static_cast<size_t>(i)] = trace;
            }
        } else {
            control_weights.fill(1.0f);
        }
        return true;
    }

    void CalibrationCorrection::zero_shared_slot(const int slot) {
        if (!is_shared() || !field_.is_valid() || slot < 0 ||
            static_cast<size_t>(slot) >= field_.shape()[0]) {
            return;
        }
        const auto stream = getCurrentCUDAStream();
        field_.sync_to_stream(stream);
        if (field_.stream() != stream)
            field_.set_stream(stream);
        constexpr int points = grid * grid;
        float* row = field_.ptr<float>() + static_cast<size_t>(slot) * static_cast<size_t>(2 * points);
        LFS_CUDA_CHECK(cudaMemsetAsync(
            row, 0, static_cast<size_t>(2 * points) * sizeof(float), stream));
        if (shared_slot_zero_.size() != field_.shape()[0])
            shared_slot_zero_.assign(field_.shape()[0], 0u);
        shared_slot_zero_[static_cast<size_t>(slot)] = 1u;
    }
} // namespace lfs::training
