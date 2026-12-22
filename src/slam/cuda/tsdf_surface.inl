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
        const float* depth;
        const float* edge_weight;
        const float* normal;     // camera-space [H, W, 3]
        const float* confidence; // optional: 1.0 = MVS-verified, 0 = unrefined, -1 = contradicted
        const uint8_t* rgb;      // [H, W, 3]
        const uint8_t* sky_mask; // optional confirmed-sky mask
    };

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
                              fmaxf(fabsf(zu - z), fabsf(zd - z))) * inv_z;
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
                }
            }
            fi = group_end;
        }

        tsdf[linear] = acc_tsdf;
        weight[linear] = acc_w;
        surface_obs[linear] = obs;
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

    __device__ __forceinline__ bool has_finer_surface(const float3 world_pos, const float3 origin,
                                                      const int my_level,
                                                      const float base_voxel, const uint16_t min_obs,
                                                      const uint64_t* keys, const int* slots, const size_t cap,
                                                      const float* tsdf, const uint16_t* surface_obs) {
        for (int lvl = my_level - 1; lvl >= 0; --lvl) {
            const float vs = base_voxel * static_cast<float>(1 << lvl);
            const int3 v = voxel_of(world_pos, origin, vs);
            const int3 b = brick_of(v);
            if (!coord_in_range(b))
                continue;
            const int s = lookup_slot(keys, slots, cap, pack_key(b, lvl));
            if (s < 0)
                continue;
            const int lin = s * kBrickVoxels + local_index(v);
            if (surface_obs[lin] >= min_obs && fabsf(tsdf[lin]) < 0.95f)
                return true;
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
        // Suppress duplicate coarse-level extractions where a finer brick covers the same surface.
        if (loc.w > 0 && has_finer_surface(center, origin, loc.w, base_voxel, min_obs, keys, slots, cap, tsdf, surface_obs))
            return;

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

    __global__ void gather_tsdf_points_kernel(const int brick_count, const float3 origin,
                                              const float base_voxel,
                                              const float base_trunc, const int max_levels,
                                              const uint64_t* keys, const int* slots, const size_t cap,
                                              const int4* locations, const float* tsdf,
                                              const float* weight, const uint16_t* surface_obs,
                                              const float3* normal_sum, const float3* color_sum,
                                              const float* color_w, const int* offsets,
                                              float3* out_points, float3* out_normals, float3* out_colors) {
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
    }

} // namespace tsdf_detail

// Adaptive 4-level sparse-brick TSDF finalization with MVS-weighted inverse-square integration,
// continuous free-space & sky carving, resultant-length normal agreement, and sub-voxel zero-crossing
// extraction. Produces a single-sheet geometric manifold with straight floors, ceilings, and walls.
bool build_tsdf_surface(DepthFusionResult& result, std::span<const DepthFusionInput> inputs,
                        const float scene_span, const cudaStream_t stream, std::stop_token stop) {
    using namespace tsdf_detail;
    if (inputs.size() < 2 || !(scene_span > 0.0f) || !std::isfinite(scene_span))
        return false;
    for (const auto& v : inputs) {
        if (v.width < 8 || v.height < 8 || !(v.fx > 0.0f && v.fy > 0.0f))
            return false;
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

    // Dynamically size brick capacity to available free VRAM (bounded to [32k, 120k] bricks,
    // ~19 KB per brick) so fine architectural detail never needlessly coarsens on large scenes.
    size_t free_vram = 0, total_vram = 0;
    int max_bricks = 48000;
    if (cudaMemGetInfo(&free_vram, &total_vram) == cudaSuccess && free_vram > 0) {
        constexpr size_t kBytesPerBrick = size_t(kBrickVoxels) * 40; // tsdf+w+obs+nrm+col+cw+offsets
        const size_t budget_bytes = free_vram / 4;
        max_bricks = static_cast<int>(std::clamp<size_t>(budget_bytes / kBytesPerBrick, 32000, 120000));
    }
    size_t table_cap = 131072;
    while (table_cap < size_t(max_bricks) * 2)
        table_cap <<= 1;
    constexpr size_t kBatchViews = static_cast<size_t>(kMaxTsdfBatchViews);
    constexpr float kResFactor = 1.45f;

    // Start finer than span/520 so narrow corridors utilize available bricks; lock-free overflow
    // retry coarsens smoothly on wide multi-room scenes.
    float base_voxel = std::max(scene_span / 800.0f, 1e-4f);
    const float max_dist = std::max(2.5f * scene_span, 20.0f * base_voxel);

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
    };

    int brick_count = 0;
    float base_trunc = 3.5f * base_voxel;
    bool alloc_ok = false;
    for (int attempt = 0; attempt < 5 && !stop.stop_requested(); ++attempt) {
        base_trunc = 3.5f * base_voxel;
        check(cudaMemsetAsync(table_keys.data_ptr(), 0xFF, table_keys.bytes(), stream));
        check(cudaMemsetAsync(table_slots.data_ptr(), 0xFF, table_slots.bytes(), stream)); // -1 (kPendingSlot)
        check(cudaMemsetAsync(demanded_gpu.data_ptr(), 0, demanded_gpu.bytes(), stream));
        check(cudaMemsetAsync(overflow_gpu.data_ptr(), 0, overflow_gpu.bytes(), stream));

        for (size_t begin = 0; begin < inputs.size() && !stop.stop_requested(); begin += kBatchViews) {
            const size_t end = std::min(inputs.size(), begin + kBatchViews);
            std::vector<Frame> batch_frames;
            std::vector<Tensor> uploads;
            std::vector<Tensor> cpu_keep;
            batch_frames.reserve(end - begin);
            uploads.reserve((end - begin) * 3);
            cpu_keep.reserve(end - begin);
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
    home_cuda(tsdf_gpu, stream);
    home_cuda(weight_gpu, stream);
    home_cuda(obs_gpu, stream);
    home_cuda(normal_sum_gpu, stream);
    home_cuda(color_sum_gpu, stream);
    home_cuda(color_w_gpu, stream);

    // Group rectified cube faces by physical photograph (timestamp, lens_index) so overlapping
    // faces from one photograph never establish independent multi-view support or double-weight.
    std::vector<int> physical_ids(inputs.size(), 0);
    std::map<std::pair<double, int>, int> physical_images;
    int next_physical_image = 0;
    for (size_t i = 0; i < inputs.size(); ++i) {
        const auto& v = inputs[i];
        if (std::isfinite(v.timestamp)) {
            const auto [entry, inserted] =
                physical_images.emplace(std::make_pair(v.timestamp, v.lens_index), next_physical_image);
            if (inserted)
                ++next_physical_image;
            physical_ids[i] = entry->second;
        } else {
            physical_ids[i] = next_physical_image++;
        }
    }
    std::vector<size_t> ordered_inputs(inputs.size());
    std::iota(ordered_inputs.begin(), ordered_inputs.end(), size_t{0});
    std::stable_sort(ordered_inputs.begin(), ordered_inputs.end(),
                     [&](const size_t a, const size_t b) { return physical_ids[a] < physical_ids[b]; });

    // Pass 2: Deterministic 1-thread-per-voxel integration across frame batches without splitting
    // faces belonging to the same physical photograph across batch boundaries.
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
            if (end > batch_begin && (group_end - batch_begin) > kBatchViews)
                break;
            if ((group_end - batch_begin) > kBatchViews) {
                end = batch_begin + kBatchViews;
                break;
            }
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
            reinterpret_cast<float3*>(normal_sum_gpu.data_ptr()),
            reinterpret_cast<float3*>(color_sum_gpu.data_ptr()),
            color_w_gpu.ptr<float>());
        check(cudaGetLastError());
        check(cudaStreamSynchronize(stream));
    }
    if (stop.stop_requested())
        return false;

    // Pass 3: Zero-crossing marking & compaction with finest-level deduplication.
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
    home_cuda(points, stream);
    home_cuda(normals, stream);
    home_cuda(colors, stream);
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
        reinterpret_cast<float3*>(colors.data_ptr()));
    check(cudaGetLastError());
    check(cudaStreamSynchronize(stream));

    result.points = std::move(points);
    result.normals = std::move(normals);
    result.colors = std::move(colors);
    result.voxel_size = base_voxel;
    result.output_count = extracted;
    result.surface_consolidation.enabled = true;
    result.surface_consolidation.points = extracted;
    result.surface_consolidation.carving_views = inputs.size();
    return true;
}
