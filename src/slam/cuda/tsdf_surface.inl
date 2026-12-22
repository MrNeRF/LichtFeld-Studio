// SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
// SPDX-License-Identifier: GPL-3.0-or-later

namespace tsdf_detail {

    constexpr uint64_t kEmptyKey = ~uint64_t{0};
    constexpr int kPendingSlot = -1;
    constexpr int kOverflowSlot = -2;
    constexpr int kBrickDim = 8;
    constexpr int kBrickVoxels = kBrickDim * kBrickDim * kBrickDim; // 512
    constexpr int kMaxAdaptiveLevels = 4;
    constexpr float kMaxWeight = 200.0f;
    constexpr float kMinIncidenceCos = 0.22f;
    constexpr float kFreeSpaceWeightScale = 0.30f;
    constexpr float kMinNormalAgreement = 0.80f;
    constexpr float kMinGradSignalSq = 1e-6f;
    constexpr float kMinAccNormalSq = 1e-6f;

    enum OverflowCode : int {
        kNoOverflow = 0,
        kPayloadOverflow = 1,
        kTableOverflow = 2,
        kCoordOverflow = 3,
    };

    struct Frame {
        float rotation[9]; // camera-to-world (column-major, matches View::rotation)
        float center[3];
        float fx, fy, cx, cy;
        int width, height;
        int physical_image;
        int monocular;
        const float* depth;
        const float* edge_weight;
        const float* normal;     // camera-space [H, W, 3]
        const float* confidence; // optional: 1.0 = MVS-verified, 0 = unrefined, -1 = contradicted
        const uint8_t* rgb;      // [H, W, 3]
        const uint8_t* sky_mask; // optional confirmed-sky mask
    };

    __device__ __forceinline__ uint32_t encode_oct_unit(float3 v) {
        const float l1 = fabsf(v.x) + fabsf(v.y) + fabsf(v.z);
        if (!(l1 > 1e-8f) || !isfinite(l1))
            return 0u;
        v.x /= l1;
        v.y /= l1;
        v.z /= l1;
        if (v.z < 0.0f) {
            const float ox = (1.0f - fabsf(v.y)) * (v.x >= 0.0f ? 1.0f : -1.0f);
            const float oy = (1.0f - fabsf(v.x)) * (v.y >= 0.0f ? 1.0f : -1.0f);
            v.x = ox;
            v.y = oy;
        }
        const int ix = max(0, min(65535, __float2int_rn((v.x * 0.5f + 0.5f) * 65535.0f)));
        const int iy = max(0, min(65535, __float2int_rn((v.y * 0.5f + 0.5f) * 65535.0f)));
        return (static_cast<uint32_t>(ix) & 0xFFFFu) | (static_cast<uint32_t>(iy) << 16);
    }

    __device__ __forceinline__ float3 decode_oct_unit(const uint32_t code) {
        float x = (static_cast<float>(code & 0xFFFFu) / 65535.0f) * 2.0f - 1.0f;
        float y = (static_cast<float>(code >> 16) / 65535.0f) * 2.0f - 1.0f;
        float z = 1.0f - fabsf(x) - fabsf(y);
        if (z < 0.0f) {
            const float ox = (1.0f - fabsf(y)) * (x >= 0.0f ? 1.0f : -1.0f);
            const float oy = (1.0f - fabsf(x)) * (y >= 0.0f ? 1.0f : -1.0f);
            x = ox;
            y = oy;
        }
        const float n2 = x * x + y * y + z * z;
        return (n2 > 1e-12f && isfinite(n2)) ? mul(make_float3(x, y, z), rsqrtf(n2))
                                             : make_float3(0.0f, 0.0f, 1.0f);
    }

    __device__ __forceinline__ float3 rot_c2w(const Frame& f, const float3 p) {
        const float* r = f.rotation;
        return make_float3(r[0] * p.x + r[3] * p.y + r[6] * p.z,
                           r[1] * p.x + r[4] * p.y + r[7] * p.z,
                           r[2] * p.x + r[5] * p.y + r[8] * p.z);
    }

    __device__ __forceinline__ float3 rot_w2c(const Frame& f, const float3 p) {
        const float* r = f.rotation;
        return make_float3(r[0] * p.x + r[1] * p.y + r[2] * p.z,
                           r[3] * p.x + r[4] * p.y + r[5] * p.z,
                           r[6] * p.x + r[7] * p.y + r[8] * p.z);
    }

    __device__ __forceinline__ int3 voxel_of(const float3 p, const float3 origin, const float voxel_size) {
        return make_int3(static_cast<int>(floorf((p.x - origin.x) / voxel_size)),
                         static_cast<int>(floorf((p.y - origin.y) / voxel_size)),
                         static_cast<int>(floorf((p.z - origin.z) / voxel_size)));
    }

    __device__ __forceinline__ float3 voxel_center(const int3 v, const float3 origin, const float voxel_size) {
        return make_float3(origin.x + (static_cast<float>(v.x) + 0.5f) * voxel_size,
                           origin.y + (static_cast<float>(v.y) + 0.5f) * voxel_size,
                           origin.z + (static_cast<float>(v.z) + 0.5f) * voxel_size);
    }

    __device__ __forceinline__ int3 brick_of(const int3 v) {
        return make_int3(v.x >> 3, v.y >> 3, v.z >> 3);
    }

    __device__ __forceinline__ int local_index(const int3 v) {
        return ((v.z & 7) * kBrickDim + (v.y & 7)) * kBrickDim + (v.x & 7);
    }

    __device__ __forceinline__ bool coord_in_range(const int3 b) {
        constexpr int kLimit = 1 << 19;
        return b.x >= -kLimit && b.x < kLimit &&
               b.y >= -kLimit && b.y < kLimit &&
               b.z >= -kLimit && b.z < kLimit;
    }

    __device__ __forceinline__ uint64_t pack_key(const int3 b, const int level) {
        const auto p = [](const int v) {
            return static_cast<uint64_t>(static_cast<uint32_t>(v + (1 << 19)) & 0xFFFFFu);
        };
        return (static_cast<uint64_t>(level) << 60) | (p(b.x) << 40) | (p(b.y) << 20) | p(b.z);
    }

    __device__ __forceinline__ size_t hash_key(uint64_t k, const size_t mask) {
        k ^= k >> 33;
        k *= 0xff51afd7ed558ccdULL;
        k ^= k >> 33;
        k *= 0xc4ceb9fe1a85ec53ULL;
        k ^= k >> 33;
        return static_cast<size_t>(k) & mask;
    }

    __device__ __forceinline__ int lookup_slot(const uint64_t* keys, const int* slots,
                                               const size_t cap, const uint64_t key) {
        const size_t mask = cap - 1;
        size_t h = hash_key(key, mask);
        for (size_t probe = 0; probe < cap; ++probe) {
            const uint64_t cur = keys[h];
            if (cur == key)
                return slots[h];
            if (cur == kEmptyKey)
                return -1;
            h = (h + 1) & mask;
        }
        return -1;
    }

    __device__ __forceinline__ int insert_brick_no_wait(uint64_t* keys, int* slots, const size_t cap,
                                                        int* demanded, int* overflow_code,
                                                        int4* locations, const int max_bricks,
                                                        const int3 brick, const int level) {
        if (!coord_in_range(brick)) {
            atomicMax(overflow_code, static_cast<int>(kCoordOverflow));
            return -1;
        }
        if (atomicOr(overflow_code, 0) != kNoOverflow)
            return -1;
        const uint64_t key = pack_key(brick, level);
        const size_t mask = cap - 1;
        size_t h = hash_key(key, mask);
        for (size_t probe = 0; probe < cap; ++probe) {
            auto* kptr = reinterpret_cast<unsigned long long*>(&keys[h]);
            const auto old = atomicCAS(kptr, static_cast<unsigned long long>(kEmptyKey),
                                       static_cast<unsigned long long>(key));
            if (old == key)
                return 0;
            if (old == kEmptyKey) {
                const int slot = atomicAdd(demanded, 1);
                if (slot >= max_bricks) {
                    atomicExch(&slots[h], kOverflowSlot);
                    atomicMax(overflow_code, static_cast<int>(kPayloadOverflow));
                    return -1;
                }
                locations[slot] = make_int4(brick.x, brick.y, brick.z, level);
                __threadfence();
                atomicExch(&slots[h], slot);
                return slot;
            }
            h = (h + 1) & mask;
        }
        atomicMax(overflow_code, static_cast<int>(kTableOverflow));
        return -1;
    }

    __device__ __forceinline__ int adaptive_level(const float depth, const float fx, const float fy,
                                                  const float base_voxel, const float res_factor,
                                                  const int max_levels) {
        if (max_levels <= 1)
            return 0;
        const float focal = 0.5f * (fabsf(fx) + fabsf(fy));
        if (!(focal > 0.0f))
            return 0;
        const float desired = res_factor * depth / focal;
        const float ratio = fmaxf(desired / base_voxel, 1.0f);
        const int lvl = static_cast<int>(floorf(log2f(ratio) + 0.5f));
        return max(0, min(lvl, max_levels - 1));
    }

    // Continuous depth-edge weight in [0, 1] suppressing silhouette bleeding while preserving
    // smooth planar surfaces (floors, ceilings, walls).
    __global__ void compute_edge_weights_kernel(const float* depth, float* edge_w,
                                                const int width, const int height) {
        const int idx = blockIdx.x * blockDim.x + threadIdx.x;
        const int total = width * height;
        if (idx >= total)
            return;
        const int x = idx % width;
        const int y = idx / width;
        const float z = depth[idx];
        if (!(z > 0.0f) || !isfinite(z) || x < 1 || y < 1 || x >= width - 1 || y >= height - 1) {
            edge_w[idx] = 0.0f;
            return;
        }
        const float zl = depth[idx - 1];
        const float zr = depth[idx + 1];
        const float zu = depth[idx - width];
        const float zd = depth[idx + width];
        if (!(zl > 0.0f) || !(zr > 0.0f) || !(zu > 0.0f) || !(zd > 0.0f)) {
            edge_w[idx] = 0.0f;
            return;
        }
        const float inv_z = 1.0f / z;
        const float g = fmaxf(fmaxf(fabsf(zl - z), fabsf(zr - z)),
                              fmaxf(fabsf(zu - z), fabsf(zd - z))) *
                        inv_z;
        if (g > 0.085f) {
            edge_w[idx] = 0.0f;
            return;
        }
        edge_w[idx] = fminf(1.0f, 0.030f / fmaxf(g, 1e-6f));
    }

    __global__ void allocate_bricks_kernel(const Frame* frames, const int frame_count,
                                           const float3 origin,
                                           const float base_voxel, const float base_trunc,
                                           const float max_dist, const float res_factor,
                                           const int max_levels,
                                           uint64_t* keys, int* slots, const size_t cap,
                                           int* demanded, int* overflow_code,
                                           int4* locations, const int max_bricks) {
        const int fi = static_cast<int>(blockIdx.y);
        if (fi >= frame_count || atomicOr(overflow_code, 0) != kNoOverflow)
            return;
        const Frame f = frames[fi];
        const int px = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
        const int total = f.width * f.height;
        if (px >= total)
            return;
        const float z = f.depth[px];
        if (!(z > 0.0f) || !isfinite(z) || z > max_dist)
            return;
        if (f.edge_weight && f.edge_weight[px] < 0.20f)
            return;
        if (f.confidence && f.confidence[px] < -0.5f)
            return;
        const int level = adaptive_level(z, f.fx, f.fy, base_voxel, res_factor, max_levels);
        const float scale = static_cast<float>(1 << level);
        const float vs = base_voxel * scale;
        const float tr = base_trunc * scale;
        const int x = px % f.width;
        const int y = px / f.width;
        const float3 dir_cam = make_float3((static_cast<float>(x) - f.cx) / f.fx,
                                           (static_cast<float>(y) - f.cy) / f.fy, 1.0f);
        const float ray_len = sqrtf(dot(dir_cam, dir_cam));
        const float z_step = vs / fmaxf(ray_len, 1.0f);
        const float3 dir_world = rot_c2w(f, dir_cam);
        const float3 cam = make_float3(f.center[0], f.center[1], f.center[2]);
        int3 last_brk = make_int3(INT_MAX, INT_MAX, INT_MAX);
        for (float off = -tr; off <= tr + 1e-5f; off += z_step) {
            const float d = z + off;
            if (!(d > 0.0f))
                continue;
            const float3 pt = add(cam, mul(dir_world, d));
            const int3 brk = brick_of(voxel_of(pt, origin, vs));
            if (brk.x == last_brk.x && brk.y == last_brk.y && brk.z == last_brk.z)
                continue;
            last_brk = brk;
            if (insert_brick_no_wait(keys, slots, cap, demanded, overflow_code, locations, max_bricks, brk, level) < 0 &&
                atomicOr(overflow_code, 0) != kNoOverflow)
                return;
        }
    }

    constexpr int kMaxTsdfBatchViews = 24;

    __global__ void integrate_batch_kernel(const Frame* frames, const int frame_count,
                                           const float3 origin,
                                           const float base_voxel, const float base_trunc,
                                           const float max_dist, const int brick_count,
                                           const int4* locations,
                                           float* tsdf, float* weight, uint16_t* surface_obs,
                                           uint8_t* carve_obs,
                                           float3* normal_sum, float3* color_sum, float* color_w) {
        __shared__ Frame s_frames[kMaxTsdfBatchViews];
        if (threadIdx.x < static_cast<unsigned>(frame_count))
            s_frames[threadIdx.x] = frames[threadIdx.x];
        __syncthreads();

        const int linear = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
        const int total = brick_count * kBrickVoxels;
        if (linear >= total)
            return;
        const int slot = linear / kBrickVoxels;
        const int local = linear - slot * kBrickVoxels;
        const int4 loc = locations[slot];
        const float scale = static_cast<float>(1 << loc.w);
        const float vs = base_voxel * scale;
        const float tr = base_trunc * scale;
        const int3 v = make_int3(loc.x * kBrickDim + (local & 7),
                                 loc.y * kBrickDim + ((local >> 3) & 7),
                                 loc.z * kBrickDim + (local >> 6));
        const float3 pw = voxel_center(v, origin, vs);

        float acc_tsdf = tsdf[linear];
        float acc_w = weight[linear];
        uint16_t obs = surface_obs[linear];
        uint8_t c_obs = carve_obs[linear];
        float3 acc_n = normal_sum[linear];
        float3 acc_c = color_sum[linear];
        float acc_cw = color_w[linear];

        int fi = 0;
        while (fi < frame_count) {
            const int phys = s_frames[fi].physical_image;
            int group_end = fi + 1;
            while (group_end < frame_count && s_frames[group_end].physical_image == phys)
                ++group_end;

            bool has_surf = false;
            float best_surf_w = 0.0f;
            float best_surf_tsdf = 0.0f;
            float3 best_surf_n = make_float3(0.0f, 0.0f, 0.0f);
            float3 best_surf_rgb = make_float3(0.0f, 0.0f, 0.0f);
            bool has_carve = false;
            float best_carve_w = 0.0f;

            for (int gj = fi; gj < group_end; ++gj) {
                const Frame& f = s_frames[gj];
                const float3 cam = make_float3(f.center[0], f.center[1], f.center[2]);
                const float3 rel = sub(pw, cam);
                const float3 pc = rot_w2c(f, rel);
                if (!(pc.z > 0.05f) || pc.z > max_dist)
                    continue;
                const int u = __float2int_rn(f.fx * pc.x / pc.z + f.cx);
                const int w = __float2int_rn(f.fy * pc.y / pc.z + f.cy);
                if (u < 1 || w < 1 || u >= f.width - 1 || w >= f.height - 1)
                    continue;
                const int px = w * f.width + u;
                const float obs_z = f.depth[px];
                if (!(obs_z > 0.0f) || !isfinite(obs_z)) {
                    // Confirmed sky carves floating ghosts in free space.
                    if (f.sky_mask && carve_confirmed_sky(f.sky_mask, f.width, f.height, u, w, 3)) {
                        const float sky_w = 0.35f / fmaxf(pc.z * pc.z, 0.04f);
                        if (!has_carve || sky_w > best_carve_w) {
                            has_carve = true;
                            best_carve_w = sky_w;
                        }
                    }
                    continue;
                }
                if (obs_z > max_dist)
                    continue;
                const float conf = f.confidence ? f.confidence[px] : 0.0f;
                if (conf < -0.5f)
                    continue; // MVS-contradicted pixel: neither deposit nor carve.
                const float sdf = obs_z - pc.z;
                if (sdf < -tr)
                    continue;

                const float ew = f.edge_weight ? f.edge_weight[px] : 1.0f;
                if (sdf > tr) {
                    // Free-space evidence with 3x3 minimum-depth pole guard so 1-px pose jitter
                    // cannot erode thin poles, railings, or sharp doorframes.
                    const float min_clear = fmaxf(tr, 0.06f * pc.z);
                    if (sdf <= min_clear)
                        continue;
                    const float guard_z = pc.z * 1.04f;
                    bool clear3x3 = true;
                    for (int dy = -1; dy <= 1 && clear3x3; ++dy) {
                        const int row = (w + dy) * f.width + u;
                        for (int dx = -1; dx <= 1; ++dx) {
                            const float dn = f.depth[row + dx];
                            if (!(dn > guard_z)) {
                                clear3x3 = false;
                                break;
                            }
                        }
                    }
                    if (!clear3x3)
                        continue;
                    const float mvs_free = (conf == 1.0f) ? 1.6f : 0.70f;
                    const float free_w = kFreeSpaceWeightScale * mvs_free * fmaxf(ew, 0.25f) /
                                         fmaxf(pc.z * pc.z, 0.04f);
                    if (!has_carve || free_w > best_carve_w) {
                        has_carve = true;
                        best_carve_w = free_w;
                    }
                    continue;
                }

                // Inside [-tr, +tr] surface band.
                if (ew <= 0.05f)
                    continue;
                float3 n_world = make_float3(0.0f, 0.0f, 0.0f);
                float incidence = 1.0f;
                if (f.normal) {
                    float3 nc = read3(f.normal + 3 * px);
                    const float nlen2 = dot(nc, nc);
                    if (!isfinite(nlen2) || nlen2 < 0.25f)
                        continue;
                    nc = mul(nc, rsqrtf(nlen2));
                    if (dot(nc, pc) > 0.0f)
                        nc = mul(nc, -1.0f);
                    const float p_len2 = dot(pc, pc);
                    if (!(p_len2 > 1e-10f))
                        continue;
                    incidence = fminf(fmaxf(-dot(nc, pc) * rsqrtf(p_len2), 0.0f), 1.0f);
                    n_world = rot_c2w(f, nc);
                }
                if (incidence < kMinIncidenceCos)
                    continue;

                const float mvs_w = (conf == 1.0f) ? 4.0f : 0.75f;
                const float quality = mvs_w * (incidence * sqrtf(incidence)) * ew;
                const float obs_w = quality / fmaxf(pc.z * pc.z, 0.04f);
                if (!has_surf || obs_w > best_surf_w) {
                    has_surf = true;
                    best_surf_w = obs_w;
                    best_surf_tsdf = sdf / tr;
                    best_surf_n = n_world;
                    best_surf_rgb = make_float3(f.rgb[3 * px] * (1.0f / 255.0f),
                                                f.rgb[3 * px + 1] * (1.0f / 255.0f),
                                                f.rgb[3 * px + 2] * (1.0f / 255.0f));
                }
            }

            if (has_surf) {
                const float denom = acc_w + best_surf_w;
                if (denom > 0.0f) {
                    acc_tsdf = (acc_tsdf * acc_w + best_surf_tsdf * best_surf_w) / denom;
                    acc_w = fminf(denom, kMaxWeight);
                    if (obs < UINT16_MAX) {
                        acc_n = add(acc_n, best_surf_n);
                        acc_c = add(acc_c, mul(best_surf_rgb, best_surf_w));
                        acc_cw += best_surf_w;
                        ++obs;
                    }
                }
            } else if (has_carve) {
                const float denom = acc_w + best_carve_w;
                if (denom > 0.0f) {
                    acc_tsdf = (acc_tsdf * acc_w + best_carve_w) / denom;
                    acc_w = fminf(denom, kMaxWeight);
                    if (c_obs < UINT8_MAX)
                        ++c_obs;
                }
            }
            fi = group_end;
        }

        tsdf[linear] = acc_tsdf;
        weight[linear] = acc_w;
        surface_obs[linear] = obs;
        carve_obs[linear] = c_obs;
        normal_sum[linear] = acc_n;
        color_sum[linear] = acc_c;
        color_w[linear] = acc_cw;
    }

    __device__ __forceinline__ bool find_voxel(const float3 world_pos, const float3 origin,
                                               const int preferred_level,
                                               const int max_levels, const float base_voxel,
                                               const uint64_t* keys, const int* slots, const size_t cap,
                                               const float* tsdf, const float* weight,
                                               float* out_tsdf, float3* out_center, int* out_level) {
        for (int dist = 0; dist < kMaxAdaptiveLevels; ++dist) {
            for (int dir = -1; dir <= 1; dir += 2) {
                if (dist == 0 && dir > 0)
                    continue;
                const int lvl = preferred_level + dist * dir;
                if (lvl < 0 || lvl >= max_levels)
                    continue;
                const float vs = base_voxel * static_cast<float>(1 << lvl);
                const int3 v = voxel_of(world_pos, origin, vs);
                const int3 b = brick_of(v);
                if (!coord_in_range(b))
                    continue;
                const int s = lookup_slot(keys, slots, cap, pack_key(b, lvl));
                if (s < 0)
                    continue;
                const int lin = s * kBrickVoxels + local_index(v);
                if (!(weight[lin] > 0.0f))
                    continue;
                *out_tsdf = tsdf[lin];
                *out_center = voxel_center(v, origin, vs);
                *out_level = lvl;
                return true;
            }
        }
        return false;
    }

    __global__ void mark_zero_crossings_kernel(const int brick_count, const float3 origin,
                                               const float base_voxel,
                                               const int max_levels, const uint16_t min_obs,
                                               const int check_normal_agreement,
                                               const uint64_t* keys, const int* slots, const size_t cap,
                                               const int4* locations, const float* tsdf,
                                               const float* weight, const uint16_t* surface_obs,
                                               const float3* normal_sum, int* keep) {
        const int linear = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
        const int total = brick_count * kBrickVoxels;
        if (linear >= total)
            return;
        keep[linear] = 0;
        const uint16_t obs = surface_obs[linear];
        if (obs < min_obs || !(weight[linear] > 0.0f))
            return;
        const float cur = tsdf[linear];
        if (cur < 0.0f || cur >= 0.95f)
            return;
        if (check_normal_agreement) {
            const float3 nsum = normal_sum[linear];
            const float agree = sqrtf(dot(nsum, nsum)) / static_cast<float>(obs);
            if (!isfinite(agree) || agree < kMinNormalAgreement)
                return;
        }

        const int slot = linear / kBrickVoxels;
        const int local = linear - slot * kBrickVoxels;
        const int4 loc = locations[slot];
        const uint16_t req_obs = (loc.w > 0 && min_obs >= 2) ? static_cast<uint16_t>(min_obs + 1) : min_obs;
        if (obs < req_obs)
            return;
        const float vs = base_voxel * static_cast<float>(1 << loc.w);
        const int3 v = make_int3(loc.x * kBrickDim + (local & 7),
                                 loc.y * kBrickDim + ((local >> 3) & 7),
                                 loc.z * kBrickDim + (local >> 6));
        const float3 center = voxel_center(v, origin, vs);

        for (int axis = 0; axis < 3; ++axis) {
            for (int sign = -1; sign <= 1; sign += 2) {
                float3 np = center;
                if (axis == 0)
                    np.x += static_cast<float>(sign) * vs;
                else if (axis == 1)
                    np.y += static_cast<float>(sign) * vs;
                else
                    np.z += static_cast<float>(sign) * vs;
                float nt = 0.0f;
                float3 nc;
                int nl = -1;
                if (find_voxel(np, origin, loc.w, max_levels, base_voxel, keys, slots, cap, tsdf, weight, &nt, &nc, &nl) &&
                    nt < 0.0f) {
                    keep[linear] = 1;
                    return;
                }
            }
        }
    }

    // Deduplicate coarser zero-crossings strictly against accepted finer crossings (run sequentially
    // from src_level = 0 to max_levels - 2; level check precedes keep[linear] read so read/write
    // levels are strictly disjoint and race-free).
    __global__ void suppress_coarser_crossings_kernel(const int brick_count, const int src_level,
                                                      const int max_levels,
                                                      const uint64_t* keys, const int* slots, const size_t cap,
                                                      const int4* locations, int* keep) {
        const int linear = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
        const int total = brick_count * kBrickVoxels;
        if (linear >= total)
            return;
        const int slot = linear / kBrickVoxels;
        const int4 loc = locations[slot];
        if (loc.w != src_level)
            return;
        if (keep[linear] == 0)
            return;
        const int local = linear - slot * kBrickVoxels;
        const int3 v = make_int3(loc.x * kBrickDim + (local & 7),
                                 loc.y * kBrickDim + ((local >> 3) & 7),
                                 loc.z * kBrickDim + (local >> 6));
        for (int clvl = src_level + 1; clvl < max_levels; ++clvl) {
            const int shift = clvl - src_level;
            const int3 cv = make_int3(v.x >> shift, v.y >> shift, v.z >> shift);
            const int3 cb = brick_of(cv);
            if (!coord_in_range(cb))
                continue;
            const int cs = lookup_slot(keys, slots, cap, pack_key(cb, clvl));
            if (cs < 0)
                continue;
            atomicExch(&keep[cs * kBrickVoxels + local_index(cv)], 0);
        }
    }

    __global__ void gather_tsdf_points_kernel(const int brick_count, const float3 origin,
                                              const float base_voxel,
                                              const float base_trunc, const int max_levels,
                                              const uint64_t* keys, const int* slots, const size_t cap,
                                              const int4* locations, const float* tsdf,
                                              const float* weight, const uint16_t* surface_obs,
                                              const float3* normal_sum, const float3* color_sum,
                                              const float* color_w, const int* offsets,
                                              float3* out_points, float3* out_normals,
                                              float3* out_colors, int* out_voxels) {
        const int linear = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
        const int total = brick_count * kBrickVoxels;
        if (linear >= total || offsets[linear + 1] == offsets[linear])
            return;
        const int dst = offsets[linear];
        const int slot = linear / kBrickVoxels;
        const int local = linear - slot * kBrickVoxels;
        const int4 loc = locations[slot];
        const float scale = static_cast<float>(1 << loc.w);
        const float vs = base_voxel * scale;
        const float tr = base_trunc * scale;
        const int3 v = make_int3(loc.x * kBrickDim + (local & 7),
                                 loc.y * kBrickDim + ((local >> 3) & 7),
                                 loc.z * kBrickDim + (local >> 6));
        const float cur = tsdf[linear];
        const float3 center = voxel_center(v, origin, vs);

        float neg_t[3] = {0.0f, 0.0f, 0.0f};
        float pos_t[3] = {0.0f, 0.0f, 0.0f};
        bool stencil_ok = true;
        const float cur_sdf = cur * tr;
        float best_neg_sdf = 0.0f;
        float3 best_neg_center = center;
        bool crossing = false;
        for (int axis = 0; axis < 3; ++axis) {
            for (int sign = -1; sign <= 1; sign += 2) {
                float3 np = center;
                if (axis == 0)
                    np.x += static_cast<float>(sign) * vs;
                else if (axis == 1)
                    np.y += static_cast<float>(sign) * vs;
                else
                    np.z += static_cast<float>(sign) * vs;
                float nt = 0.0f;
                float3 nc;
                int nl = -1;
                if (!find_voxel(np, origin, loc.w, max_levels, base_voxel, keys, slots, cap, tsdf, weight, &nt, &nc, &nl)) {
                    stencil_ok = false;
                    continue;
                }
                if (nl == loc.w)
                    (sign < 0 ? neg_t : pos_t)[axis] = nt;
                else
                    stencil_ok = false;
                if (nt < 0.0f) {
                    const float n_sdf = nt * (base_trunc * static_cast<float>(1 << nl));
                    if (!crossing || n_sdf < best_neg_sdf) {
                        crossing = true;
                        best_neg_sdf = n_sdf;
                        best_neg_center = nc;
                    }
                }
            }
        }
        const float alpha = crossing ? fminf(fmaxf(cur_sdf / (cur_sdf - best_neg_sdf), 0.0f), 1.0f) : 0.0f;
        out_points[dst] = add(center, mul(sub(best_neg_center, center), alpha));

        const float inv_obs = 1.0f / static_cast<float>(surface_obs[linear]);
        const float3 acc_n = mul(normal_sum[linear], inv_obs);
        const float acc_n2 = dot(acc_n, acc_n);
        const bool acc_ok = isfinite(acc_n2) && acc_n2 > kMinAccNormalSq;
        const float3 n_acc = acc_ok ? mul(acc_n, rsqrtf(acc_n2)) : make_float3(0.0f, 0.0f, 1.0f);

        const float3 grad = make_float3((pos_t[0] - neg_t[0]) * 0.5f,
                                        (pos_t[1] - neg_t[1]) * 0.5f,
                                        (pos_t[2] - neg_t[2]) * 0.5f);
        const float g2 = dot(grad, grad);
        const bool grad_ok = stencil_ok && isfinite(g2) && g2 > kMinGradSignalSq;
        float3 final_n = n_acc;
        if (grad_ok) {
            float3 n_grad = mul(grad, rsqrtf(g2));
            if (acc_ok && dot(n_grad, n_acc) < 0.0f)
                n_grad = mul(n_grad, -1.0f);
            if (acc_ok) {
                const float g_conf = fminf(fmaxf(tr * sqrtf(g2) / vs, 0.0f), 1.0f);
                const float3 blended = add(mul(n_acc, 1.0f - g_conf), mul(n_grad, g_conf));
                const float b2 = dot(blended, blended);
                final_n = (isfinite(b2) && b2 > 1e-12f) ? mul(blended, rsqrtf(b2)) : n_acc;
            } else {
                final_n = n_grad;
            }
        }
        out_normals[dst] = final_n;

        const float cw = color_w[linear];
        const float inv_cw = cw > 1e-8f ? (1.0f / cw) : 0.0f;
        const float3 c = mul(color_sum[linear], inv_cw);
        out_colors[dst] = make_float3(fminf(fmaxf(c.x, 0.0f), 1.0f),
                                      fminf(fmaxf(c.y, 0.0f), 1.0f),
                                      fminf(fmaxf(c.z, 0.0f), 1.0f));
        out_voxels[dst] = linear;
    }

    __global__ void sample_existing_distances_kernel(const float3* points, const size_t count,
                                                     const size_t stride, const size_t samples,
                                                     const float3 origin, float* out_dist) {
        const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
        if (i >= samples)
            return;
        const size_t idx = min(count - 1, i * stride);
        const float3 d = sub(points[idx], origin);
        const float dist = sqrtf(dot(d, d));
        out_dist[i] = isfinite(dist) ? dist : 0.0f;
    }

    // Record per-voxel independent free-space carving status for existing points before TSDF
    // voxel buffers are freed. Requires strict-majority free-space carving evidence (>= 2 carving
    // observations and carve_obs > surface_obs) so uncarved positive-side surface voxels are never
    // mistakenly deleted when extraction does not emit a crossing.
    __global__ void mark_existing_carved_empty_kernel(const float3* existing_points, const size_t count,
                                                      const float3 origin, const float base_voxel,
                                                      const int max_levels,
                                                      const uint64_t* keys, const int* slots, const size_t cap,
                                                      const float* tsdf, const uint16_t* surface_obs,
                                                      const uint8_t* carve_obs,
                                                      uint8_t* carved_empty) {
        const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
        if (i >= count)
            return;
        const float3 p = existing_points[i];
        if (!isfinite(p.x) || !isfinite(p.y) || !isfinite(p.z)) {
            carved_empty[i] = 1;
            return;
        }
        uint8_t empty = 0;
        for (int lvl = 0; lvl < max_levels; ++lvl) {
            const float vs = base_voxel * static_cast<float>(1 << lvl);
            const int3 v = voxel_of(p, origin, vs);
            const int3 b = brick_of(v);
            if (!coord_in_range(b))
                continue;
            const int s0 = lookup_slot(keys, slots, cap, pack_key(b, lvl));
            if (s0 < 0)
                continue;
            const int lin = s0 * kBrickVoxels + local_index(v);
            const uint8_t c_obs = carve_obs[lin];
            if (c_obs >= 2 && static_cast<uint16_t>(c_obs) > surface_obs[lin] && tsdf[lin] > 0.35f) {
                empty = 1;
                break;
            }
        }
        carved_empty[i] = empty;
    }

    __global__ void mark_surviving_voxels_kernel(const int* extracted_voxels, const int* keep_offsets,
                                                 const int count, uint32_t* surviving_bits) {
        const int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
        if (i >= count)
            return;
        if (keep_offsets && keep_offsets[i + 1] == keep_offsets[i])
            return;
        const int lin = extracted_voxels[i];
        if (lin >= 0)
            atomicOr(&surviving_bits[lin >> 5], 1u << (lin & 31));
    }

    // Preserve validated existing geometry outside surviving TSDF voxel neighborhoods (3x3x3 around
    // surviving crossings only) and outside independently validated TSDF free-space carving.
    __global__ void mark_preserved_outside_tsdf_kernel(const float3* existing_points, const uint8_t* carved_empty,
                                                       const size_t count, const float3 origin,
                                                       const float base_voxel, const int max_levels,
                                                       const uint64_t* keys, const int* slots, const size_t cap,
                                                       const uint32_t* surviving_bits, int* keep_existing) {
        const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
        if (i >= count)
            return;
        if (carved_empty[i] != 0) {
            keep_existing[i] = 0;
            return;
        }
        const float3 p = existing_points[i];
        if (!isfinite(p.x) || !isfinite(p.y) || !isfinite(p.z)) {
            keep_existing[i] = 0;
            return;
        }
        for (int lvl = 0; lvl < max_levels; ++lvl) {
            const float vs = base_voxel * static_cast<float>(1 << lvl);
            const int3 v = voxel_of(p, origin, vs);
            for (int dz = -1; dz <= 1; ++dz) {
                for (int dy = -1; dy <= 1; ++dy) {
                    for (int dx = -1; dx <= 1; ++dx) {
                        const int3 nv = make_int3(v.x + dx, v.y + dy, v.z + dz);
                        const int3 nb = brick_of(nv);
                        if (!coord_in_range(nb))
                            continue;
                        const int sn = lookup_slot(keys, slots, cap, pack_key(nb, lvl));
                        if (sn < 0)
                            continue;
                        const int lin = sn * kBrickVoxels + local_index(nv);
                        if ((surviving_bits[lin >> 5] & (1u << (lin & 31))) != 0u) {
                            keep_existing[i] = 0;
                            return;
                        }
                    }
                }
            }
        }
        keep_existing[i] = 1;
    }

    constexpr int kMaxTrackedSupRays = 32;

    __device__ __forceinline__ void insert_sup_ray(uint32_t* rays, uint8_t& count, const float3 ray) {
        float max_dot = -2.0f;
        for (int k = 0; k < count; ++k) {
            const float d = dot(ray, decode_oct_unit(rays[k]));
            if (d > max_dot)
                max_dot = d;
        }
        // Only deduplicate essentially identical rays (~0.08 deg) so no distinct supporting view
        // is discarded before the 32-ray cap.
        if (max_dot >= 0.999999f)
            return;
        const uint32_t enc = encode_oct_unit(ray);
        if (count < kMaxTrackedSupRays) {
            rays[count++] = enc;
            return;
        }
        // Greedy dispersion fallback only if >32 distinct supporting rays fall inside a <15 deg cone.
        float closest_pair_dot = -2.0f;
        int replace_idx = -1;
        for (int a = 0; a < kMaxTrackedSupRays; ++a) {
            const float3 ra = decode_oct_unit(rays[a]);
            for (int b = a + 1; b < kMaxTrackedSupRays; ++b) {
                const float d = dot(ra, decode_oct_unit(rays[b]));
                if (d > closest_pair_dot) {
                    closest_pair_dot = d;
                    replace_idx = b;
                }
            }
        }
        if (replace_idx >= 0 && max_dot < closest_pair_dot)
            rays[replace_idx] = enc;
    }

    __device__ __forceinline__ bool check_clear_5x5(const Frame& f, const int u, const int w, const float pc_z) {
        for (int dy = -2; dy <= 2; ++dy) {
            const int row = (w + dy) * f.width + u;
            for (int dx = -2; dx <= 2; ++dx) {
                const int np = row + dx;
                if (f.confidence && f.confidence[np] < -0.5f)
                    return false;
                const float dn = f.depth[np];
                if (dn > 0.0f && dn < pc_z * 1.15f)
                    return false;
            }
        }
        return true;
    }

    // Pass 4a: Collect physical-photograph support/see-through counts and supporting rays.
    __global__ void tsdf_wide_parallax_collect_kernel(const float3* points, const int count,
                                                      const Frame* frames, const int frame_count,
                                                      const float base_voxel, const float max_dist,
                                                      uint32_t* sup_rays_all, uint8_t* sup_counts,
                                                      uint8_t* wide_sup, uint16_t* total_sup_out,
                                                      uint8_t* has_mvs_sup_out,
                                                      uint16_t* total_past_out, int* need_veto_pass) {
        __shared__ Frame s_frames[kMaxTsdfBatchViews];
        if (threadIdx.x < static_cast<unsigned>(frame_count))
            s_frames[threadIdx.x] = frames[threadIdx.x];
        __syncthreads();

        const int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
        if (i >= count)
            return;
        const float3 p = points[i];
        uint32_t* sup_rays = sup_rays_all + static_cast<size_t>(i) * kMaxTrackedSupRays;
        uint8_t sn = sup_counts[i];
        uint8_t has_wide = wide_sup[i];
        uint16_t total_sup = total_sup_out[i];
        uint16_t total_past = total_past_out[i];
        uint8_t has_mvs = has_mvs_sup_out[i];

        int fi = 0;
        while (fi < frame_count) {
            const int phys = s_frames[fi].physical_image;
            int group_end = fi + 1;
            while (group_end < frame_count && s_frames[group_end].physical_image == phys)
                ++group_end;

            bool phys_sup = false;
            bool phys_mvs = false;
            float3 phys_sup_ray = make_float3(0.0f, 0.0f, 1.0f);
            bool phys_past = false;

            for (int gj = fi; gj < group_end; ++gj) {
                const Frame& f = s_frames[gj];
                if (f.monocular)
                    continue;
                const float3 cam = make_float3(f.center[0], f.center[1], f.center[2]);
                const float3 rel = sub(p, cam);
                const float3 pc = rot_w2c(f, rel);
                if (!(pc.z > 0.05f) || pc.z > max_dist)
                    continue;
                const int u = __float2int_rn(f.fx * pc.x / pc.z + f.cx);
                const int w = __float2int_rn(f.fy * pc.y / pc.z + f.cy);
                if (u < 2 || w < 2 || u >= f.width - 2 || w >= f.height - 2)
                    continue;
                const int px = w * f.width + u;
                const float obs_z = f.depth[px];
                if (!(obs_z > 0.0f) || !isfinite(obs_z))
                    continue;
                const float conf = f.confidence ? f.confidence[px] : 0.0f;
                if (conf < -0.5f)
                    continue;
                const float rel_len2 = dot(rel, rel);
                if (!(rel_len2 > 1e-10f) || !isfinite(rel_len2))
                    continue;
                const float3 ray = mul(rel, rsqrtf(rel_len2));

                const float sup_band = fmaxf(0.06f * pc.z, 2.0f * base_voxel);
                if (fabsf(obs_z - pc.z) <= sup_band) {
                    phys_sup = true;
                    phys_sup_ray = ray;
                    if (conf == 1.0f)
                        phys_mvs = true;
                    break;
                }
                if (!phys_past && obs_z > pc.z * 1.15f && check_clear_5x5(f, u, w, pc.z))
                    phys_past = true;
            }

            if (phys_sup) {
                if (total_sup < UINT16_MAX)
                    ++total_sup;
                if (phys_mvs)
                    has_mvs = 1;
                if (!has_wide) {
                    for (int k = 0; k < sn; ++k) {
                        if (dot(phys_sup_ray, decode_oct_unit(sup_rays[k])) < kWideParallaxCos) {
                            has_wide = 1;
                            break;
                        }
                    }
                    if (!has_wide)
                        insert_sup_ray(sup_rays, sn, phys_sup_ray);
                }
            } else if (phys_past) {
                if (total_past < UINT16_MAX)
                    ++total_past;
            }
            fi = group_end;
        }
        sup_counts[i] = sn;
        wide_sup[i] = has_wide;
        total_sup_out[i] = total_sup;
        total_past_out[i] = total_past;
        has_mvs_sup_out[i] = has_mvs;
        if (!has_wide && total_past > 0 && sn > 0)
            atomicExch(need_veto_pass, 1);
    }

    // Pass 4b: Order-independent per-source veto testing EVERY unobstructed see-past view
    // directly against every stored supporting ray without compressing contradictory rays.
    __global__ void tsdf_wide_parallax_veto_pass_kernel(const float3* points, const int count,
                                                        const Frame* frames, const int frame_count,
                                                        const float base_voxel, const float max_dist,
                                                        const uint32_t* sup_rays_all, const uint8_t* sup_counts,
                                                        const uint8_t* wide_sup, const uint16_t* total_past_arr,
                                                        uint32_t* sup_vetoed_mask) {
        __shared__ Frame s_frames[kMaxTsdfBatchViews];
        if (threadIdx.x < static_cast<unsigned>(frame_count))
            s_frames[threadIdx.x] = frames[threadIdx.x];
        __syncthreads();

        const int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
        if (i >= count)
            return;
        if (wide_sup[i] != 0 || total_past_arr[i] == 0)
            return;
        const uint8_t sn = sup_counts[i];
        if (sn == 0)
            return;
        const uint32_t all_mask = (sn >= 32) ? ~uint32_t{0} : ((uint32_t{1} << sn) - 1u);
        uint32_t veto_mask = sup_vetoed_mask[i];
        if ((veto_mask & all_mask) == all_mask)
            return;

        const float3 p = points[i];
        const uint32_t* sup_rays = sup_rays_all + static_cast<size_t>(i) * kMaxTrackedSupRays;

        int fi = 0;
        while (fi < frame_count) {
            const int phys = s_frames[fi].physical_image;
            int group_end = fi + 1;
            while (group_end < frame_count && s_frames[group_end].physical_image == phys)
                ++group_end;

            bool phys_sup = false;
            bool phys_past = false;
            float3 phys_past_ray = make_float3(0.0f, 0.0f, 1.0f);

            for (int gj = fi; gj < group_end; ++gj) {
                const Frame& f = s_frames[gj];
                if (f.monocular)
                    continue;
                const float3 cam = make_float3(f.center[0], f.center[1], f.center[2]);
                const float3 rel = sub(p, cam);
                const float3 pc = rot_w2c(f, rel);
                if (!(pc.z > 0.05f) || pc.z > max_dist)
                    continue;
                const int u = __float2int_rn(f.fx * pc.x / pc.z + f.cx);
                const int w = __float2int_rn(f.fy * pc.y / pc.z + f.cy);
                if (u < 2 || w < 2 || u >= f.width - 2 || w >= f.height - 2)
                    continue;
                const int px = w * f.width + u;
                const float obs_z = f.depth[px];
                if (!(obs_z > 0.0f) || !isfinite(obs_z))
                    continue;
                if (f.confidence && f.confidence[px] < -0.5f)
                    continue;
                const float sup_band = fmaxf(0.06f * pc.z, 2.0f * base_voxel);
                if (fabsf(obs_z - pc.z) <= sup_band) {
                    phys_sup = true;
                    break;
                }
                if (!phys_past && obs_z > pc.z * 1.15f && check_clear_5x5(f, u, w, pc.z)) {
                    const float rel_len2 = dot(rel, rel);
                    if (rel_len2 > 1e-10f && isfinite(rel_len2)) {
                        phys_past = true;
                        phys_past_ray = mul(rel, rsqrtf(rel_len2));
                    }
                }
            }

            if (!phys_sup && phys_past) {
                for (int si = 0; si < sn; ++si) {
                    if ((veto_mask & (uint32_t{1} << si)) != 0u)
                        continue;
                    if (dot(decode_oct_unit(sup_rays[si]), phys_past_ray) < kWideParallaxCos)
                        veto_mask |= (uint32_t{1} << si);
                }
                if ((veto_mask & all_mask) == all_mask)
                    break;
            }
            fi = group_end;
        }
        sup_vetoed_mask[i] = veto_mask;
    }

    __global__ void build_tsdf_keep_kernel(const uint8_t* sup_counts, const uint8_t* wide_sup,
                                           const uint16_t* total_sup_arr, const uint8_t* has_mvs_sup_arr,
                                           const uint16_t* total_past_arr, const uint32_t* sup_vetoed_mask,
                                           const int count, int* keep) {
        const int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
        if (i >= count)
            return;
        const uint16_t total_sup = total_sup_arr[i];
        const uint16_t total_past = total_past_arr[i];
        const uint16_t min_see = has_mvs_sup_arr[i] ? uint16_t{3} : uint16_t{2};
        // Rule 1: Strict-majority unobstructed see-through rejection (matches initial fusion).
        if (total_past >= min_see && total_past > total_sup) {
            keep[i] = 0;
            return;
        }
        // Rule 2: Order-independent per-source wide-parallax rejection (matches initial fusion).
        if (wide_sup[i] != 0 || total_past == 0) {
            keep[i] = 1;
            return;
        }
        const uint8_t sn = sup_counts[i];
        if (sn == 0) {
            keep[i] = 0;
            return;
        }
        const uint32_t all_mask = (sn >= 32) ? ~uint32_t{0} : ((uint32_t{1} << sn) - 1u);
        keep[i] = ((sup_vetoed_mask[i] & all_mask) == all_mask) ? 0 : 1;
    }

    __global__ void compact_point_cloud_kernel(const float3* src_p, const float3* src_n, const float3* src_c,
                                               const int* offsets, const size_t count, const int dst_base,
                                               float3* dst_p, float3* dst_n, float3* dst_c) {
        const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
        if (i >= count || offsets[i + 1] == offsets[i])
            return;
        const int dst = dst_base + offsets[i];
        dst_p[dst] = src_p[i];
        dst_n[dst] = src_n[i];
        dst_c[dst] = src_c[i];
    }

} // namespace tsdf_detail

// Adaptive 4-level sparse-brick TSDF finalization with MVS-weighted inverse-square integration,
// continuous free-space & sky carving, resultant-length normal agreement, accepted-crossing
// deduplication, wide-parallax visibility consistency, bounded VRAM/OOM fallback, and
// preservation of validated geometry outside TSDF coverage.
bool build_tsdf_surface(DepthFusionResult& result, std::span<const DepthFusionInput> inputs,
                        const float scene_span, const cudaStream_t stream, std::stop_token stop) {
    using namespace tsdf_detail;
    if (inputs.size() < 2 || !(scene_span > 0.0f) || !std::isfinite(scene_span))
        return false;
    size_t max_view_pixels = 0;
    bool any_non_monocular = false;
    for (const auto& v : inputs) {
        if (v.width < 8 || v.height < 8 || !(v.fx > 0.0f && v.fy > 0.0f))
            return false;
        max_view_pixels = std::max(max_view_pixels, size_t(v.width) * size_t(v.height));
        any_non_monocular |= !v.monocular;
    }

    // Center brick coordinates on the mean camera position so arbitrary world-space offsets
    // never overflow the 20-bit signed brick coordinate range.
    double ox = 0.0, oy = 0.0, oz = 0.0;
    for (const auto& v : inputs) {
        ox += v.center[0];
        oy += v.center[1];
        oz += v.center[2];
    }
    const double inv_n = 1.0 / static_cast<double>(inputs.size());
    const float3 origin = make_float3(static_cast<float>(ox * inv_n),
                                      static_cast<float>(oy * inv_n),
                                      static_cast<float>(oz * inv_n));

    // Derive integration depth range from validated scene depths (both sampled input depth maps
    // and existing validated cloud points) rather than camera-center trajectory span alone, so
    // short trajectories inside large rooms never clip distant walls or ceilings.
    float validated_depth = 0.0f;
    {
        std::vector<float> depth_samples;
        std::vector<float> mvs_samples;
        constexpr size_t kMaxProbeViews = 48;
        const size_t view_step = std::max<size_t>(1, inputs.size() / kMaxProbeViews);
        depth_samples.reserve(kMaxProbeViews * 512);
        mvs_samples.reserve(kMaxProbeViews * 256);
        for (size_t vi = 0; vi < inputs.size() && !stop.stop_requested(); vi += view_step) {
            const auto& in = inputs[vi];
            auto depth_cpu = carve_cpu_depth(in);
            if (!depth_cpu.is_valid())
                continue;
            const size_t pixels = size_t(in.width) * size_t(in.height);
            const float* zptr = depth_cpu.ptr<float>();
            const float* cptr =
                (in.confidence.is_valid() && in.confidence.device() == Device::CPU &&
                 in.confidence.is_contiguous() && in.confidence.dtype() == DataType::Float32 &&
                 in.confidence.numel() == pixels)
                    ? in.confidence.ptr<float>()
                    : nullptr;
            const size_t pstep = std::max<size_t>(1, pixels / 512);
            for (size_t p = pstep / 2; p < pixels; p += pstep) {
                const float z = zptr[p];
                if (!(z > 0.05f) || !std::isfinite(z))
                    continue;
                if (cptr && cptr[p] < -0.5f)
                    continue;
                depth_samples.push_back(z);
                if (cptr && cptr[p] == 1.0f)
                    mvs_samples.push_back(z);
            }
        }
        auto quantile = [](std::vector<float>& vals, double q) -> float {
            if (vals.empty())
                return 0.0f;
            const size_t idx = std::min(vals.size() - 1, size_t(q * double(vals.size() - 1)));
            std::nth_element(vals.begin(), vals.begin() + idx, vals.end());
            return vals[idx];
        };
        const float p99_input = quantile(depth_samples, 0.99);
        const float p995_mvs = quantile(mvs_samples, 0.995);
        float p99_existing = 0.0f;
        const size_t existing_count =
            (result.points.is_valid() && result.points.device() == Device::CUDA &&
             result.points.dtype() == DataType::Float32 && result.points.is_contiguous() &&
             result.points.ndim() == 2 && result.points.shape()[1] == 3)
                ? result.points.shape()[0]
                : 0;
        if (existing_count > 0 && !stop.stop_requested()) {
            try {
                const size_t sample_stride = std::max<size_t>(1, existing_count / 32768);
                const size_t samples = (existing_count + sample_stride - 1) / sample_stride;
                auto dist_gpu = Tensor::empty({samples}, Device::CUDA, DataType::Float32);
                home_cuda(dist_gpu, stream);
                sample_existing_distances_kernel<<<unsigned((samples + 255) / 256), 256, 0, stream>>>(
                    reinterpret_cast<const float3*>(result.points.data_ptr()), existing_count,
                    sample_stride, samples, origin, dist_gpu.ptr<float>());
                check(cudaGetLastError());
                auto dist_cpu = dist_gpu.to(Device::CPU).contiguous();
                check(cudaStreamSynchronize(stream));
                std::vector<float> dists;
                dists.reserve(samples);
                const float* dp = dist_cpu.ptr<float>();
                for (size_t i = 0; i < samples; ++i)
                    if (dp[i] > 0.05f && std::isfinite(dp[i]))
                        dists.push_back(dp[i]);
                p99_existing = quantile(dists, 0.99);
            } catch (const std::exception&) {
                // LFS-CENSUS-OK(empty-catch): Fall back cleanly to input depth quantiles on transient error.
                (void)cudaGetLastError();
            }
        }
        validated_depth = std::max({p99_input, p995_mvs, p99_existing});
    }
    if (stop.stop_requested())
        return false;

    const float effective_span = std::max(scene_span, validated_depth);
    float base_voxel = std::max(effective_span / 800.0f, 1e-4f);
    const float max_dist = std::max({2.5f * scene_span, 1.35f * validated_depth, 20.0f * base_voxel});

    // Group rectified cube faces by physical photograph (timestamp, lens_index) BEFORE VRAM
    // budgeting so overlapping faces from one photograph are never split across batches.
    std::vector<int> physical_ids(inputs.size(), 0);
    std::map<std::pair<double, int>, int> physical_images;
    std::vector<size_t> physical_group_sizes;
    int next_physical_image = 0;
    for (size_t i = 0; i < inputs.size(); ++i) {
        const auto& v = inputs[i];
        if (std::isfinite(v.timestamp)) {
            const auto [entry, inserted] =
                physical_images.emplace(std::make_pair(v.timestamp, v.lens_index), next_physical_image);
            if (inserted) {
                ++next_physical_image;
                physical_group_sizes.push_back(0);
            }
            physical_ids[i] = entry->second;
            ++physical_group_sizes[size_t(entry->second)];
        } else {
            physical_ids[i] = next_physical_image++;
            physical_group_sizes.push_back(1);
        }
    }
    size_t max_phys_group_size = 1;
    for (const size_t gs : physical_group_sizes)
        max_phys_group_size = std::max(max_phys_group_size, gs);
    if (max_phys_group_size > static_cast<size_t>(kMaxTsdfBatchViews)) {
        LOG_WARN("TSDF surface skipped: physical photograph group size %zu exceeds batch limit %d",
                 max_phys_group_size, kMaxTsdfBatchViews);
        return false;
    }
    std::vector<size_t> ordered_inputs(inputs.size());
    std::iota(ordered_inputs.begin(), ordered_inputs.end(), size_t{0});
    std::stable_sort(ordered_inputs.begin(), ordered_inputs.end(),
                     [&](const size_t a, const size_t b) { return physical_ids[a] < physical_ids[b]; });

    // Account for true peak TSDF VRAM: voxel payloads (42 B * 512 = 21.5 KiB/brick) + hash table
    // + Thrust scan + output tensors (~30 KiB/brick), minus per-batch upload and safety reserves.
    constexpr size_t kBytesPerBrick = 30720;
    constexpr int kMinBricks = 1024;
    constexpr int kMaxBricks = 120000;
    const size_t max_view_upload_bytes = std::max<size_t>(1, max_view_pixels * 28);

    core::Tensor::trim_memory_pool();
    size_t free_vram = 0, total_vram = 0;
    int max_bricks = 48000;
    size_t batch_views = static_cast<size_t>(kMaxTsdfBatchViews);
    if (cudaMemGetInfo(&free_vram, &total_vram) == cudaSuccess && free_vram > 0) {
        const size_t upload_cap = std::min<size_t>(128ull << 20, free_vram / 8);
        const size_t fit_views = upload_cap / max_view_upload_bytes;
        batch_views = std::clamp<size_t>(fit_views, max_phys_group_size,
                                         static_cast<size_t>(kMaxTsdfBatchViews));
        const size_t upload_reserve = batch_views * max_view_upload_bytes + (64ull << 20);
        const size_t safety_reserve = std::max<size_t>(128ull << 20, free_vram / 4);
        if (free_vram <= upload_reserve + safety_reserve) {
            LOG_WARN("TSDF surface skipped: insufficient free VRAM (%.1f MiB) for %zu-view physical group",
                     double(free_vram) / double(1ull << 20), max_phys_group_size);
            return false;
        }
        const size_t budget_bytes = free_vram - upload_reserve - safety_reserve;
        const size_t budget_bricks = budget_bytes / kBytesPerBrick;
        if (budget_bricks < static_cast<size_t>(kMinBricks)) {
            LOG_WARN("TSDF surface skipped: VRAM budget fits only %zu bricks (< %d); retaining initial surface",
                     budget_bricks, kMinBricks);
            return false;
        }
        max_bricks = static_cast<int>(std::clamp<size_t>(budget_bricks, kMinBricks, kMaxBricks));
    }
    constexpr float kResFactor = 1.45f;

    const auto fill_frame_meta = [](Frame& f, const DepthFusionInput& in) {
        for (int a = 0; a < 3; ++a) {
            f.center[a] = in.center[a];
            for (int b = 0; b < 3; ++b)
                f.rotation[3 * a + b] = in.rotation[a][b];
        }
        f.fx = in.fx;
        f.fy = in.fy;
        f.cx = in.cx;
        f.cy = in.cy;
        f.width = in.width;
        f.height = in.height;
        f.monocular = in.monocular ? 1 : 0;
    };

    // Outer retry loop handles GPU allocation failures gracefully by halving brick/batch budget
    // and coarsening voxel resolution before falling back to the existing validated cloud.
    for (int oom_try = 0; oom_try < 3 && !stop.stop_requested(); ++oom_try) {
        try {
            size_t table_cap = 2048;
            while (table_cap < size_t(max_bricks) * 2)
                table_cap <<= 1;

            auto table_keys = Tensor::empty({table_cap}, Device::CUDA, DataType::Int64);
            auto table_slots = Tensor::empty({table_cap}, Device::CUDA, DataType::Int32);
            auto demanded_gpu = Tensor::empty({1}, Device::CUDA, DataType::Int32);
            auto overflow_gpu = Tensor::empty({1}, Device::CUDA, DataType::Int32);
            auto locations_gpu = Tensor::empty({size_t(max_bricks) * 4}, Device::CUDA, DataType::Int32);
            home_cuda(table_keys, stream);
            home_cuda(table_slots, stream);
            home_cuda(demanded_gpu, stream);
            home_cuda(overflow_gpu, stream);
            home_cuda(locations_gpu, stream);

            int brick_count = 0;
            float base_trunc = 3.5f * base_voxel;
            bool alloc_ok = false;
            for (int attempt = 0; attempt < 6 && !stop.stop_requested(); ++attempt) {
                base_trunc = 3.5f * base_voxel;
                check(cudaMemsetAsync(table_keys.data_ptr(), 0xFF, table_keys.bytes(), stream));
                check(cudaMemsetAsync(table_slots.data_ptr(), 0xFF, table_slots.bytes(), stream)); // -1 (kPendingSlot)
                check(cudaMemsetAsync(demanded_gpu.data_ptr(), 0, demanded_gpu.bytes(), stream));
                check(cudaMemsetAsync(overflow_gpu.data_ptr(), 0, overflow_gpu.bytes(), stream));

                for (size_t begin = 0; begin < inputs.size() && !stop.stop_requested(); begin += batch_views) {
                    const size_t end = std::min(inputs.size(), begin + batch_views);
                    std::vector<Frame> batch_frames;
                    std::vector<Tensor> uploads;
                    std::vector<Tensor> cpu_keep;
                    batch_frames.reserve(end - begin);
                    uploads.reserve((end - begin) * 3);
                    cpu_keep.reserve((end - begin) * 2);
                    int max_pixels = 0;
                    for (size_t i = begin; i < end; ++i) {
                        const auto& in = inputs[i];
                        auto depth_cpu = carve_cpu_depth(in);
                        if (!depth_cpu.is_valid())
                            continue;
                        const int pixels = in.width * in.height;
                        max_pixels = std::max(max_pixels, pixels);
                        Frame f{};
                        fill_frame_meta(f, in);
                        cpu_keep.push_back(depth_cpu);
                        uploads.push_back(depth_cpu.to(Device::CUDA, stream));
                        home_cuda(uploads.back(), stream);
                        f.depth = uploads.back().ptr<float>();
                        uploads.push_back(Tensor::empty({size_t(pixels)}, Device::CUDA, DataType::Float32));
                        home_cuda(uploads.back(), stream);
                        float* ew_ptr = uploads.back().ptr<float>();
                        compute_edge_weights_kernel<<<(pixels + 255) / 256, 256, 0, stream>>>(
                            f.depth, ew_ptr, in.width, in.height);
                        check(cudaGetLastError());
                        f.edge_weight = ew_ptr;
                        if (in.confidence.is_valid() && in.confidence.dtype() == DataType::Float32 &&
                            in.confidence.numel() == size_t(pixels)) {
                            auto conf_cpu = in.confidence.device() == Device::CPU ? in.confidence.contiguous()
                                                                                  : in.confidence.cpu().contiguous();
                            cpu_keep.push_back(conf_cpu);
                            uploads.push_back(conf_cpu.to(Device::CUDA, stream));
                            home_cuda(uploads.back(), stream);
                            f.confidence = uploads.back().ptr<float>();
                        }
                        batch_frames.push_back(f);
                    }
                    if (batch_frames.empty())
                        continue;
                    auto frames_cpu = Tensor::empty({batch_frames.size() * sizeof(Frame)}, Device::CPU, DataType::UInt8);
                    std::memcpy(frames_cpu.ptr<uint8_t>(), batch_frames.data(), batch_frames.size() * sizeof(Frame));
                    auto frames_gpu = frames_cpu.to(Device::CUDA, stream);
                    home_cuda(frames_gpu, stream);
                    const dim3 grid(unsigned((max_pixels + 255) / 256), unsigned(batch_frames.size()));
                    allocate_bricks_kernel<<<grid, 256, 0, stream>>>(
                        reinterpret_cast<const Frame*>(frames_gpu.data_ptr()), int(batch_frames.size()),
                        origin, base_voxel, base_trunc, max_dist, kResFactor, kMaxAdaptiveLevels,
                        reinterpret_cast<uint64_t*>(table_keys.data_ptr()), table_slots.ptr<int>(), table_cap,
                        demanded_gpu.ptr<int>(), overflow_gpu.ptr<int>(),
                        reinterpret_cast<int4*>(locations_gpu.data_ptr()), max_bricks);
                    check(cudaGetLastError());
                    int batch_overflow = 0;
                    check(cudaMemcpyAsync(&batch_overflow, overflow_gpu.data_ptr(), sizeof(int), cudaMemcpyDeviceToHost, stream));
                    check(cudaStreamSynchronize(stream));
                    if (batch_overflow != kNoOverflow)
                        break;
                }
                int demanded = 0, overflow = 0;
                check(cudaMemcpyAsync(&demanded, demanded_gpu.data_ptr(), sizeof(int), cudaMemcpyDeviceToHost, stream));
                check(cudaMemcpyAsync(&overflow, overflow_gpu.data_ptr(), sizeof(int), cudaMemcpyDeviceToHost, stream));
                check(cudaStreamSynchronize(stream));
                if (overflow == kNoOverflow && demanded > 0 && demanded <= max_bricks) {
                    brick_count = demanded;
                    alloc_ok = true;
                    break;
                }
                if (demanded == 0)
                    return false;
                base_voxel *= 1.30f;
            }
            if (!alloc_ok || stop.stop_requested())
                return false;

            const size_t total_voxels = size_t(brick_count) * kBrickVoxels;
            auto tsdf_gpu = Tensor::full({total_voxels}, 1.0f, Device::CUDA, DataType::Float32);
            auto weight_gpu = Tensor::zeros({total_voxels}, Device::CUDA, DataType::Float32);
            auto obs_gpu = Tensor::zeros({total_voxels * sizeof(uint16_t)}, Device::CUDA, DataType::UInt8);
            auto normal_sum_gpu = Tensor::zeros({total_voxels, 3}, Device::CUDA, DataType::Float32);
            auto color_sum_gpu = Tensor::zeros({total_voxels, 3}, Device::CUDA, DataType::Float32);
            auto color_w_gpu = Tensor::zeros({total_voxels}, Device::CUDA, DataType::Float32);
            auto carve_obs_gpu = Tensor::zeros({total_voxels}, Device::CUDA, DataType::UInt8);
            home_cuda(tsdf_gpu, stream);
            home_cuda(weight_gpu, stream);
            home_cuda(obs_gpu, stream);
            home_cuda(carve_obs_gpu, stream);
            home_cuda(normal_sum_gpu, stream);
            home_cuda(color_sum_gpu, stream);
            home_cuda(color_w_gpu, stream);

            // Pass 2: Deterministic 1-thread-per-voxel integration across frame batches without
            // splitting faces belonging to the same physical photograph across batch boundaries.
            bool integrated_any_normals = false;
            bool integrated_missing_normals = false;
            const unsigned voxel_blocks = unsigned((total_voxels + 255) / 256);
            for (size_t begin = 0; begin < ordered_inputs.size() && !stop.stop_requested();) {
                const size_t batch_begin = begin;
                size_t end = batch_begin;
                while (end < ordered_inputs.size()) {
                    const int phys = physical_ids[ordered_inputs[end]];
                    size_t group_end = end + 1;
                    while (group_end < ordered_inputs.size() && physical_ids[ordered_inputs[group_end]] == phys)
                        ++group_end;
                    if (end > batch_begin && (group_end - batch_begin) > batch_views)
                        break;
                    end = group_end;
                }
                begin = end;
                std::vector<Frame> batch_frames;
                std::vector<Tensor> uploads;
                std::vector<Tensor> cpu_keep;
                batch_frames.reserve(end - batch_begin);
                uploads.reserve((end - batch_begin) * 6);
                cpu_keep.reserve((end - batch_begin) * 5);
                for (size_t oi = batch_begin; oi < end; ++oi) {
                    const size_t i = ordered_inputs[oi];
                    const auto& in = inputs[i];
                    const size_t pixels = size_t(in.width) * size_t(in.height);
                    Tensor depth_cpu = in.depth;
                    Tensor normal_cpu = in.normal;
                    if (in.materialize_depth_normal) {
                        auto planes = in.materialize_depth_normal();
                        depth_cpu = std::move(planes.first);
                        normal_cpu = std::move(planes.second);
                    }
                    if (!depth_cpu.is_valid() || depth_cpu.dtype() != DataType::Float32 || depth_cpu.numel() != pixels)
                        continue;
                    depth_cpu = depth_cpu.device() == Device::CPU ? depth_cpu.contiguous() : depth_cpu.cpu().contiguous();
                    auto rgb_cpu = carve_cpu_rgb(in);
                    if (!rgb_cpu.is_valid())
                        continue;

                    Frame f{};
                    fill_frame_meta(f, in);
                    f.physical_image = physical_ids[i];
                    cpu_keep.push_back(depth_cpu);
                    uploads.push_back(depth_cpu.to(Device::CUDA, stream));
                    home_cuda(uploads.back(), stream);
                    f.depth = uploads.back().ptr<float>();

                    uploads.push_back(Tensor::empty({pixels}, Device::CUDA, DataType::Float32));
                    home_cuda(uploads.back(), stream);
                    float* ew_ptr = uploads.back().ptr<float>();
                    compute_edge_weights_kernel<<<unsigned((pixels + 255) / 256), 256, 0, stream>>>(
                        f.depth, ew_ptr, in.width, in.height);
                    check(cudaGetLastError());
                    f.edge_weight = ew_ptr;

                    if (normal_cpu.is_valid() && normal_cpu.dtype() == DataType::Float32 && normal_cpu.numel() == pixels * 3) {
                        normal_cpu = normal_cpu.device() == Device::CPU ? normal_cpu.contiguous() : normal_cpu.cpu().contiguous();
                        cpu_keep.push_back(normal_cpu);
                        uploads.push_back(normal_cpu.to(Device::CUDA, stream));
                        home_cuda(uploads.back(), stream);
                        f.normal = uploads.back().ptr<float>();
                        integrated_any_normals = true;
                    } else {
                        integrated_missing_normals = true;
                    }
                    cpu_keep.push_back(rgb_cpu);
                    uploads.push_back(rgb_cpu.to(Device::CUDA, stream));
                    home_cuda(uploads.back(), stream);
                    f.rgb = uploads.back().ptr<uint8_t>();

                    if (in.confidence.is_valid() && in.confidence.dtype() == DataType::Float32 &&
                        in.confidence.numel() == pixels) {
                        auto conf_cpu = in.confidence.device() == Device::CPU ? in.confidence.contiguous()
                                                                              : in.confidence.cpu().contiguous();
                        cpu_keep.push_back(conf_cpu);
                        uploads.push_back(conf_cpu.to(Device::CUDA, stream));
                        home_cuda(uploads.back(), stream);
                        f.confidence = uploads.back().ptr<float>();
                    }
                    auto sky_cpu = carve_cpu_sky_mask(in);
                    if (sky_cpu.is_valid()) {
                        cpu_keep.push_back(sky_cpu);
                        uploads.push_back(sky_cpu.to(Device::CUDA, stream));
                        home_cuda(uploads.back(), stream);
                        f.sky_mask = uploads.back().ptr<uint8_t>();
                    }
                    batch_frames.push_back(f);
                }
                if (batch_frames.empty())
                    continue;
                auto frames_cpu = Tensor::empty({batch_frames.size() * sizeof(Frame)}, Device::CPU, DataType::UInt8);
                std::memcpy(frames_cpu.ptr<uint8_t>(), batch_frames.data(), batch_frames.size() * sizeof(Frame));
                auto frames_gpu = frames_cpu.to(Device::CUDA, stream);
                home_cuda(frames_gpu, stream);
                integrate_batch_kernel<<<voxel_blocks, 256, 0, stream>>>(
                    reinterpret_cast<const Frame*>(frames_gpu.data_ptr()), int(batch_frames.size()),
                    origin, base_voxel, base_trunc, max_dist, brick_count,
                    reinterpret_cast<const int4*>(locations_gpu.data_ptr()),
                    tsdf_gpu.ptr<float>(), weight_gpu.ptr<float>(), reinterpret_cast<uint16_t*>(obs_gpu.data_ptr()),
                    carve_obs_gpu.ptr<uint8_t>(),
                    reinterpret_cast<float3*>(normal_sum_gpu.data_ptr()),
                    reinterpret_cast<float3*>(color_sum_gpu.data_ptr()),
                    color_w_gpu.ptr<float>());
                check(cudaGetLastError());
                check(cudaStreamSynchronize(stream));
            }
            if (stop.stop_requested())
                return false;

            // Pass 3a: Mark all candidate zero-crossings independently across levels.
            const uint16_t min_obs = next_physical_image >= 8 ? uint16_t{2} : uint16_t{1};
            auto offsets_gpu = Tensor::zeros({total_voxels + 1}, Device::CUDA, DataType::Int32);
            home_cuda(offsets_gpu, stream);
            const int check_normals = (integrated_any_normals && !integrated_missing_normals) ? 1 : 0;
            mark_zero_crossings_kernel<<<voxel_blocks, 256, 0, stream>>>(
                brick_count, origin, base_voxel, kMaxAdaptiveLevels, min_obs, check_normals,
                reinterpret_cast<const uint64_t*>(table_keys.data_ptr()), table_slots.ptr<int>(), table_cap,
                reinterpret_cast<const int4*>(locations_gpu.data_ptr()),
                tsdf_gpu.ptr<float>(), weight_gpu.ptr<float>(), reinterpret_cast<const uint16_t*>(obs_gpu.data_ptr()),
                reinterpret_cast<const float3*>(normal_sum_gpu.data_ptr()), offsets_gpu.ptr<int>());
            check(cudaGetLastError());

            // Pass 3b: Deduplicate coarser crossings strictly against accepted finer crossings.
            for (int src_lvl = 0; src_lvl < kMaxAdaptiveLevels - 1; ++src_lvl) {
                suppress_coarser_crossings_kernel<<<voxel_blocks, 256, 0, stream>>>(
                    brick_count, src_lvl, kMaxAdaptiveLevels,
                    reinterpret_cast<const uint64_t*>(table_keys.data_ptr()), table_slots.ptr<int>(), table_cap,
                    reinterpret_cast<const int4*>(locations_gpu.data_ptr()), offsets_gpu.ptr<int>());
                check(cudaGetLastError());
            }

            // Record per-voxel free-space carving status for existing points BEFORE freeing TSDF
            // volumetric fields; actual coverage preservation runs AFTER wide-parallax filtering.
            const size_t existing_count =
                (result.points.is_valid() && result.normals.is_valid() && result.colors.is_valid() &&
                 result.points.device() == Device::CUDA && result.normals.device() == Device::CUDA &&
                 result.colors.device() == Device::CUDA &&
                 result.points.dtype() == DataType::Float32 && result.normals.dtype() == DataType::Float32 &&
                 result.colors.dtype() == DataType::Float32 &&
                 result.points.is_contiguous() && result.normals.is_contiguous() && result.colors.is_contiguous() &&
                 result.points.ndim() == 2 && result.points.shape()[1] == 3 &&
                 result.normals.ndim() == 2 && result.normals.shape()[0] == result.points.shape()[0] &&
                 result.normals.shape()[1] == 3 &&
                 result.colors.ndim() == 2 && result.colors.shape()[0] == result.points.shape()[0] &&
                 result.colors.shape()[1] == 3)
                    ? result.points.shape()[0]
                    : 0;
            Tensor existing_carved_empty;
            if (existing_count > 0) {
                existing_carved_empty = Tensor::zeros({existing_count}, Device::CUDA, DataType::UInt8);
                home_cuda(existing_carved_empty, stream);
                mark_existing_carved_empty_kernel<<<unsigned((existing_count + 255) / 256), 256, 0, stream>>>(
                    reinterpret_cast<const float3*>(result.points.data_ptr()), existing_count,
                    origin, base_voxel, kMaxAdaptiveLevels,
                    reinterpret_cast<const uint64_t*>(table_keys.data_ptr()), table_slots.ptr<int>(), table_cap,
                    tsdf_gpu.ptr<float>(), reinterpret_cast<const uint16_t*>(obs_gpu.data_ptr()),
                    carve_obs_gpu.ptr<uint8_t>(), existing_carved_empty.ptr<uint8_t>());
                check(cudaGetLastError());
            }

            auto off_ptr = thrust::device_pointer_cast(offsets_gpu.ptr<int>());
            thrust::exclusive_scan(thrust::cuda::par.on(stream), off_ptr, off_ptr + total_voxels + 1, off_ptr);
            int extracted = 0;
            check(cudaMemcpyAsync(&extracted, offsets_gpu.ptr<int>() + total_voxels, sizeof(int),
                                  cudaMemcpyDeviceToHost, stream));
            check(cudaStreamSynchronize(stream));
            if (extracted < 64 || stop.stop_requested())
                return false;

            auto points = Tensor::empty({size_t(extracted), 3}, Device::CUDA, DataType::Float32);
            auto normals = Tensor::empty({size_t(extracted), 3}, Device::CUDA, DataType::Float32);
            auto colors = Tensor::empty({size_t(extracted), 3}, Device::CUDA, DataType::Float32);
            auto extracted_voxels = Tensor::empty({size_t(extracted)}, Device::CUDA, DataType::Int32);
            home_cuda(points, stream);
            home_cuda(normals, stream);
            home_cuda(colors, stream);
            home_cuda(extracted_voxels, stream);
            gather_tsdf_points_kernel<<<voxel_blocks, 256, 0, stream>>>(
                brick_count, origin, base_voxel, base_trunc, kMaxAdaptiveLevels,
                reinterpret_cast<const uint64_t*>(table_keys.data_ptr()), table_slots.ptr<int>(), table_cap,
                reinterpret_cast<const int4*>(locations_gpu.data_ptr()),
                tsdf_gpu.ptr<float>(), weight_gpu.ptr<float>(), reinterpret_cast<const uint16_t*>(obs_gpu.data_ptr()),
                reinterpret_cast<const float3*>(normal_sum_gpu.data_ptr()),
                reinterpret_cast<const float3*>(color_sum_gpu.data_ptr()),
                color_w_gpu.ptr<float>(), offsets_gpu.ptr<int>(),
                reinterpret_cast<float3*>(points.data_ptr()),
                reinterpret_cast<float3*>(normals.data_ptr()),
                reinterpret_cast<float3*>(colors.data_ptr()),
                extracted_voxels.ptr<int>());
            check(cudaGetLastError());
            check(cudaStreamSynchronize(stream));

            // Release heavy volumetric TSDF fields immediately; keep compact brick hash (keys/slots)
            // only until post-filter surviving-voxel preservation finishes.
            tsdf_gpu = {};
            weight_gpu = {};
            obs_gpu = {};
            carve_obs_gpu = {};
            normal_sum_gpu = {};
            color_sum_gpu = {};
            color_w_gpu = {};
            offsets_gpu = {};
            locations_gpu = {};

            // Pass 4: Order-independent per-source wide-parallax and strict-majority see-through
            // visibility filter grouped by physical photograph.
            Tensor tsdf_keep_offsets;
            int kept_tsdf = extracted;
            if (any_non_monocular && inputs.size() >= 3 && !stop.stop_requested()) {
                auto sup_rays_gpu = Tensor::zeros({size_t(extracted) * kMaxTrackedSupRays}, Device::CUDA, DataType::Int32);
                auto sup_counts_gpu = Tensor::zeros({size_t(extracted)}, Device::CUDA, DataType::UInt8);
                auto wide_sup_gpu = Tensor::zeros({size_t(extracted)}, Device::CUDA, DataType::UInt8);
                auto total_sup_gpu = Tensor::zeros({size_t(extracted) * sizeof(uint16_t)}, Device::CUDA, DataType::UInt8);
                auto has_mvs_sup_gpu = Tensor::zeros({size_t(extracted)}, Device::CUDA, DataType::UInt8);
                auto total_past_gpu = Tensor::zeros({size_t(extracted) * sizeof(uint16_t)}, Device::CUDA, DataType::UInt8);
                auto need_veto_gpu = Tensor::zeros({1}, Device::CUDA, DataType::Int32);
                home_cuda(sup_rays_gpu, stream);
                home_cuda(sup_counts_gpu, stream);
                home_cuda(wide_sup_gpu, stream);
                home_cuda(total_sup_gpu, stream);
                home_cuda(has_mvs_sup_gpu, stream);
                home_cuda(total_past_gpu, stream);
                home_cuda(need_veto_gpu, stream);
                const unsigned pt_blocks = unsigned((extracted + 255) / 256);

                auto run_non_mono_batches = [&](auto&& launch_batch) {
                    for (size_t begin = 0; begin < ordered_inputs.size() && !stop.stop_requested();) {
                        const size_t batch_begin = begin;
                        size_t end = batch_begin;
                        while (end < ordered_inputs.size()) {
                            const int phys = physical_ids[ordered_inputs[end]];
                            size_t group_end = end + 1;
                            while (group_end < ordered_inputs.size() && physical_ids[ordered_inputs[group_end]] == phys)
                                ++group_end;
                            if (end > batch_begin && (group_end - batch_begin) > batch_views)
                                break;
                            end = group_end;
                        }
                        begin = end;
                        std::vector<Frame> batch_frames;
                        std::vector<Tensor> uploads;
                        std::vector<Tensor> cpu_keep;
                        batch_frames.reserve(end - batch_begin);
                        uploads.reserve((end - batch_begin) * 2);
                        cpu_keep.reserve((end - batch_begin) * 2);
                        for (size_t oi = batch_begin; oi < end; ++oi) {
                            const size_t i = ordered_inputs[oi];
                            const auto& in = inputs[i];
                            if (in.monocular)
                                continue;
                            auto depth_cpu = carve_cpu_depth(in);
                            if (!depth_cpu.is_valid())
                                continue;
                            const size_t pixels = size_t(in.width) * size_t(in.height);
                            Frame f{};
                            fill_frame_meta(f, in);
                            f.physical_image = physical_ids[i];
                            cpu_keep.push_back(depth_cpu);
                            uploads.push_back(depth_cpu.to(Device::CUDA, stream));
                            home_cuda(uploads.back(), stream);
                            f.depth = uploads.back().ptr<float>();
                            if (in.confidence.is_valid() && in.confidence.dtype() == DataType::Float32 &&
                                in.confidence.numel() == pixels) {
                                auto conf_cpu = in.confidence.device() == Device::CPU ? in.confidence.contiguous()
                                                                                      : in.confidence.cpu().contiguous();
                                cpu_keep.push_back(conf_cpu);
                                uploads.push_back(conf_cpu.to(Device::CUDA, stream));
                                home_cuda(uploads.back(), stream);
                                f.confidence = uploads.back().ptr<float>();
                            }
                            batch_frames.push_back(f);
                        }
                        if (batch_frames.empty())
                            continue;
                        auto frames_cpu = Tensor::empty({batch_frames.size() * sizeof(Frame)}, Device::CPU, DataType::UInt8);
                        std::memcpy(frames_cpu.ptr<uint8_t>(), batch_frames.data(), batch_frames.size() * sizeof(Frame));
                        auto frames_gpu = frames_cpu.to(Device::CUDA, stream);
                        home_cuda(frames_gpu, stream);
                        launch_batch(reinterpret_cast<const Frame*>(frames_gpu.data_ptr()), int(batch_frames.size()));
                        check(cudaGetLastError());
                        check(cudaStreamSynchronize(stream));
                    }
                };

                // Pass 4a: collect supporting rays and support/see-through counts.
                run_non_mono_batches([&](const Frame* frames_ptr, const int frame_count) {
                    tsdf_wide_parallax_collect_kernel<<<pt_blocks, 256, 0, stream>>>(
                        reinterpret_cast<const float3*>(points.data_ptr()), extracted,
                        frames_ptr, frame_count, base_voxel, max_dist,
                        reinterpret_cast<uint32_t*>(sup_rays_gpu.data_ptr()), sup_counts_gpu.ptr<uint8_t>(),
                        wide_sup_gpu.ptr<uint8_t>(), reinterpret_cast<uint16_t*>(total_sup_gpu.data_ptr()),
                        has_mvs_sup_gpu.ptr<uint8_t>(),
                        reinterpret_cast<uint16_t*>(total_past_gpu.data_ptr()),
                        need_veto_gpu.ptr<int>());
                });
                if (stop.stop_requested())
                    return false;

                int need_veto = 0;
                check(cudaMemcpyAsync(&need_veto, need_veto_gpu.ptr<int>(), sizeof(int),
                                      cudaMemcpyDeviceToHost, stream));
                check(cudaStreamSynchronize(stream));

                auto sup_vetoed_gpu = Tensor::zeros({size_t(extracted)}, Device::CUDA, DataType::Int32);
                home_cuda(sup_vetoed_gpu, stream);
                if (need_veto != 0 && !stop.stop_requested()) {
                    // Pass 4b: test every unobstructed see-past view directly against every supporting ray.
                    run_non_mono_batches([&](const Frame* frames_ptr, const int frame_count) {
                        tsdf_wide_parallax_veto_pass_kernel<<<pt_blocks, 256, 0, stream>>>(
                            reinterpret_cast<const float3*>(points.data_ptr()), extracted,
                            frames_ptr, frame_count, base_voxel, max_dist,
                            reinterpret_cast<const uint32_t*>(sup_rays_gpu.data_ptr()), sup_counts_gpu.ptr<uint8_t>(),
                            wide_sup_gpu.ptr<uint8_t>(), reinterpret_cast<const uint16_t*>(total_past_gpu.data_ptr()),
                            reinterpret_cast<uint32_t*>(sup_vetoed_gpu.data_ptr()));
                    });
                }
                if (stop.stop_requested())
                    return false;

                tsdf_keep_offsets = Tensor::zeros({size_t(extracted) + 1}, Device::CUDA, DataType::Int32);
                home_cuda(tsdf_keep_offsets, stream);
                build_tsdf_keep_kernel<<<pt_blocks, 256, 0, stream>>>(
                    sup_counts_gpu.ptr<uint8_t>(), wide_sup_gpu.ptr<uint8_t>(),
                    reinterpret_cast<const uint16_t*>(total_sup_gpu.data_ptr()), has_mvs_sup_gpu.ptr<uint8_t>(),
                    reinterpret_cast<const uint16_t*>(total_past_gpu.data_ptr()),
                    reinterpret_cast<const uint32_t*>(sup_vetoed_gpu.data_ptr()),
                    extracted, tsdf_keep_offsets.ptr<int>());
                check(cudaGetLastError());
                auto kp_ptr = thrust::device_pointer_cast(tsdf_keep_offsets.ptr<int>());
                thrust::exclusive_scan(thrust::cuda::par.on(stream), kp_ptr, kp_ptr + extracted + 1, kp_ptr);
                check(cudaMemcpyAsync(&kept_tsdf, tsdf_keep_offsets.ptr<int>() + extracted,
                                      sizeof(int), cudaMemcpyDeviceToHost, stream));
                check(cudaStreamSynchronize(stream));
            }

            if (kept_tsdf < 64 || stop.stop_requested())
                return false;

            // Mark surviving extracted voxels (post wide-parallax filter) and preserve existing
            // validated points outside their 3x3x3 voxel neighborhoods and outside carved free space.
            Tensor existing_offsets_gpu;
            int preserved_existing = 0;
            if (existing_count > 0) {
                const size_t bit_words = (total_voxels + 31) / 32;
                auto surviving_bits = Tensor::zeros({bit_words}, Device::CUDA, DataType::Int32);
                home_cuda(surviving_bits, stream);
                mark_surviving_voxels_kernel<<<unsigned((extracted + 255) / 256), 256, 0, stream>>>(
                    extracted_voxels.ptr<int>(),
                    tsdf_keep_offsets.is_valid() ? tsdf_keep_offsets.ptr<int>() : nullptr,
                    extracted, reinterpret_cast<uint32_t*>(surviving_bits.data_ptr()));
                check(cudaGetLastError());
                existing_offsets_gpu = Tensor::zeros({existing_count + 1}, Device::CUDA, DataType::Int32);
                home_cuda(existing_offsets_gpu, stream);
                mark_preserved_outside_tsdf_kernel<<<unsigned((existing_count + 255) / 256), 256, 0, stream>>>(
                    reinterpret_cast<const float3*>(result.points.data_ptr()),
                    existing_carved_empty.ptr<uint8_t>(), existing_count,
                    origin, base_voxel, kMaxAdaptiveLevels,
                    reinterpret_cast<const uint64_t*>(table_keys.data_ptr()), table_slots.ptr<int>(), table_cap,
                    reinterpret_cast<const uint32_t*>(surviving_bits.data_ptr()),
                    existing_offsets_gpu.ptr<int>());
                check(cudaGetLastError());
                auto ex_ptr = thrust::device_pointer_cast(existing_offsets_gpu.ptr<int>());
                thrust::exclusive_scan(thrust::cuda::par.on(stream), ex_ptr, ex_ptr + existing_count + 1, ex_ptr);
                check(cudaMemcpyAsync(&preserved_existing, existing_offsets_gpu.ptr<int>() + existing_count,
                                      sizeof(int), cudaMemcpyDeviceToHost, stream));
                check(cudaStreamSynchronize(stream));
            }
            extracted_voxels = {};
            existing_carved_empty = {};
            table_keys = {};
            table_slots = {};

            const int final_count = kept_tsdf + preserved_existing;
            if (preserved_existing == 0 && kept_tsdf == extracted) {
                result.points = std::move(points);
                result.normals = std::move(normals);
                result.colors = std::move(colors);
            } else {
                auto final_points = Tensor::empty({size_t(final_count), 3}, Device::CUDA, DataType::Float32);
                auto final_normals = Tensor::empty({size_t(final_count), 3}, Device::CUDA, DataType::Float32);
                auto final_colors = Tensor::empty({size_t(final_count), 3}, Device::CUDA, DataType::Float32);
                home_cuda(final_points, stream);
                home_cuda(final_normals, stream);
                home_cuda(final_colors, stream);
                if (kept_tsdf == extracted) {
                    const size_t bytes = size_t(extracted) * sizeof(float3);
                    check(cudaMemcpyAsync(final_points.data_ptr(), points.data_ptr(), bytes, cudaMemcpyDeviceToDevice, stream));
                    check(cudaMemcpyAsync(final_normals.data_ptr(), normals.data_ptr(), bytes, cudaMemcpyDeviceToDevice, stream));
                    check(cudaMemcpyAsync(final_colors.data_ptr(), colors.data_ptr(), bytes, cudaMemcpyDeviceToDevice, stream));
                } else {
                    compact_point_cloud_kernel<<<unsigned((extracted + 255) / 256), 256, 0, stream>>>(
                        reinterpret_cast<const float3*>(points.data_ptr()),
                        reinterpret_cast<const float3*>(normals.data_ptr()),
                        reinterpret_cast<const float3*>(colors.data_ptr()),
                        tsdf_keep_offsets.ptr<int>(), size_t(extracted), 0,
                        reinterpret_cast<float3*>(final_points.data_ptr()),
                        reinterpret_cast<float3*>(final_normals.data_ptr()),
                        reinterpret_cast<float3*>(final_colors.data_ptr()));
                    check(cudaGetLastError());
                }
                if (preserved_existing > 0) {
                    compact_point_cloud_kernel<<<unsigned((existing_count + 255) / 256), 256, 0, stream>>>(
                        reinterpret_cast<const float3*>(result.points.data_ptr()),
                        reinterpret_cast<const float3*>(result.normals.data_ptr()),
                        reinterpret_cast<const float3*>(result.colors.data_ptr()),
                        existing_offsets_gpu.ptr<int>(), existing_count, kept_tsdf,
                        reinterpret_cast<float3*>(final_points.data_ptr()),
                        reinterpret_cast<float3*>(final_normals.data_ptr()),
                        reinterpret_cast<float3*>(final_colors.data_ptr()));
                    check(cudaGetLastError());
                }
                check(cudaStreamSynchronize(stream));
                result.points = std::move(final_points);
                result.normals = std::move(final_normals);
                result.colors = std::move(final_colors);
            }
            result.voxel_size = base_voxel;
            result.output_count = final_count;
            result.surface_consolidation.enabled = true;
            result.surface_consolidation.points = final_count;
            result.surface_consolidation.carving_views = inputs.size();
            return true;
        } catch (const std::exception& error) {
            if (!is_allocation_exception(error))
                throw;
            (void)cudaGetLastError();
            core::Tensor::trim_memory_pool();
            if (oom_try + 1 < 3 && (max_bricks > kMinBricks || batch_views > max_phys_group_size) &&
                !stop.stop_requested()) {
                max_bricks = std::max(kMinBricks, max_bricks / 2);
                batch_views = std::max(max_phys_group_size, batch_views / 2);
                base_voxel *= 1.35f;
                LOG_WARN("TSDF allocation failed (%s); retrying at max_bricks=%d, voxel=%.4f",
                         error.what(), max_bricks, base_voxel);
                continue;
            }
            LOG_WARN("TSDF surface skipped after allocation failure (%s); retaining initial fused surface",
                     error.what());
            return false;
        }
    }
    return false;
}
