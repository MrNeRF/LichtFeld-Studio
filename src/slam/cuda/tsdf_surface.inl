// SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
// SPDX-License-Identifier: GPL-3.0-or-later

namespace tsdf_detail {

    constexpr uint64_t kEmptyKey = ~uint64_t{0};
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
        float median_depth;
        const float* depth;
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

    __device__ __forceinline__ uint64_t split_by_3_20bit(const uint32_t a) {
        uint64_t x = static_cast<uint64_t>(a & 0xFFFFFu);
        x = (x | (x << 32)) & 0x001F00000000FFFFULL;
        x = (x | (x << 16)) & 0x001F0000FF0000FFULL;
        x = (x | (x << 8)) & 0x100F00F00F00F00FULL;
        x = (x | (x << 4)) & 0x10C30C30C30C30C3ULL;
        x = (x | (x << 2)) & 0x1249249249249249ULL;
        return x;
    }

    // Bijective 62-bit spatial Morton key (level in bits [61:60], 20-bit brick xyz interleaved in [59:0]).
    __device__ __forceinline__ uint64_t morton_brick_key(const int4 loc) {
        const uint32_t ux = static_cast<uint32_t>(loc.x + (1 << 19)) & 0xFFFFFu;
        const uint32_t uy = static_cast<uint32_t>(loc.y + (1 << 19)) & 0xFFFFFu;
        const uint32_t uz = static_cast<uint32_t>(loc.z + (1 << 19)) & 0xFFFFFu;
        return (static_cast<uint64_t>(loc.w & 3) << 60) |
               (split_by_3_20bit(ux) << 2) | (split_by_3_20bit(uy) << 1) | split_by_3_20bit(uz);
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

    __device__ __forceinline__ int read_overflow_relaxed(int* overflow_code) {
        return cuda::atomic_ref<int, cuda::thread_scope_device>(*overflow_code)
            .load(cuda::memory_order_relaxed);
    }

    __device__ __forceinline__ int insert_brick_no_wait(uint64_t* keys, const size_t cap,
                                                        int* demanded, int* overflow_code,
                                                        int4* locations, const int max_bricks,
                                                        const int3 brick, const int level,
                                                        const uint64_t key) {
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
                    atomicMax(overflow_code, static_cast<int>(kPayloadOverflow));
                    return -1;
                }
                locations[slot] = make_int4(brick.x, brick.y, brick.z, level);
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
    // smooth planar surfaces (floors, ceilings, walls). Checks image bounds before loading neighbors.
    __device__ __forceinline__ float depth_edge_weight(const float* depth, const int idx,
                                                       const int x, const int y,
                                                       const int width, const int height,
                                                       const float z) {
        if (!(z > 0.0f) || !isfinite(z) || x < 1 || y < 1 || x >= width - 1 || y >= height - 1)
            return 0.0f;
        const float zl = depth[idx - 1];
        const float zr = depth[idx + 1];
        const float zu = depth[idx - width];
        const float zd = depth[idx + width];
        if (!(zl > 0.0f) || !(zr > 0.0f) || !(zu > 0.0f) || !(zd > 0.0f))
            return 0.0f;
        const float inv_z = 1.0f / z;
        const float g = fmaxf(fmaxf(fabsf(zl - z), fabsf(zr - z)),
                              fmaxf(fabsf(zu - z), fabsf(zd - z))) *
                        inv_z;
        if (g > 0.085f)
            return 0.0f;
        return fminf(1.0f, 0.030f / fmaxf(g, 1e-6f));
    }

    // Conservative 6-plane frustum vs world-space AABB test using projected half-extents.
    // Returns false only on finite, strict separation outside the frustum; uncertain cases return true.
    __device__ __forceinline__ bool plane_separates_aabb(const Frame& f, const float3 c_cam,
                                                         const float3 half_ext,
                                                         const float3 n_cam, const float d_offset) {
        const float3 n_w = rot_c2w(f, n_cam);
        const float val = dot(n_cam, c_cam) + d_offset;
        const float rad = fabsf(n_w.x) * half_ext.x + fabsf(n_w.y) * half_ext.y + fabsf(n_w.z) * half_ext.z;
        const float c_mag = fabsf(c_cam.x) + fabsf(c_cam.y) + fabsf(c_cam.z) +
                            half_ext.x + half_ext.y + half_ext.z;
        const float n_mag = fabsf(n_cam.x) + fabsf(n_cam.y) + fabsf(n_cam.z);
        const float eps = 1e-4f * (n_mag * c_mag + fabsf(d_offset)) + 1e-4f;
        return isfinite(val) && isfinite(rad) && isfinite(eps) && (val + rad < -eps);
    }

    __device__ __forceinline__ bool aabb_intersects_frustum(const Frame& f, const float3 bmin, const float3 bmax,
                                                            const float min_u, const float max_u,
                                                            const float min_v, const float max_v,
                                                            const float max_dist) {
        constexpr float kFltEps = 1.1920929e-7f;
        const float3 cam = make_float3(f.center[0], f.center[1], f.center[2]);
        // Subtract camera center before computing midpoint/half-extent and pad half-extents for
        // world-scale FP32 rounding so large coordinate offsets can never falsely cull valid voxels.
        const float3 lo = sub(bmin, cam);
        const float3 hi = sub(bmax, cam);
        const float3 pad = make_float3(
            16.0f * kFltEps * (fabsf(bmin.x) + fabsf(bmax.x) + fabsf(cam.x)),
            16.0f * kFltEps * (fabsf(bmin.y) + fabsf(bmax.y) + fabsf(cam.y)),
            16.0f * kFltEps * (fabsf(bmin.z) + fabsf(bmax.z) + fabsf(cam.z)));
        const float3 c_rel = make_float3(0.5f * (lo.x + hi.x), 0.5f * (lo.y + hi.y), 0.5f * (lo.z + hi.z));
        const float3 half_ext = make_float3(0.5f * (hi.x - lo.x) + pad.x,
                                            0.5f * (hi.y - lo.y) + pad.y,
                                            0.5f * (hi.z - lo.z) + pad.z);
        if (!isfinite(c_rel.x) || !isfinite(c_rel.y) || !isfinite(c_rel.z) ||
            !isfinite(half_ext.x) || !isfinite(half_ext.y) || !isfinite(half_ext.z))
            return true;
        const float3 c_cam = rot_w2c(f, c_rel);
        if (!isfinite(c_cam.x) || !isfinite(c_cam.y) || !isfinite(c_cam.z))
            return true;

        if (plane_separates_aabb(f, c_cam, half_ext, make_float3(0.0f, 0.0f, 1.0f), -0.05f))
            return false;
        if (plane_separates_aabb(f, c_cam, half_ext, make_float3(0.0f, 0.0f, -1.0f), max_dist))
            return false;
        if (plane_separates_aabb(f, c_cam, half_ext, make_float3(f.fx, 0.0f, f.cx - min_u), 0.0f))
            return false;
        if (plane_separates_aabb(f, c_cam, half_ext, make_float3(-f.fx, 0.0f, max_u - f.cx), 0.0f))
            return false;
        if (plane_separates_aabb(f, c_cam, half_ext, make_float3(0.0f, f.fy, f.cy - min_v), 0.0f))
            return false;
        if (plane_separates_aabb(f, c_cam, half_ext, make_float3(0.0f, -f.fy, max_v - f.cy), 0.0f))
            return false;
        return true;
    }

    __global__ void allocate_bricks_kernel(const Frame* frames, const int frame_count,
                                           const float3 origin,
                                           const float base_voxel, const float base_trunc,
                                           const float max_dist, const float res_factor,
                                           const int max_levels,
                                           uint64_t* keys, const size_t cap,
                                           int* demanded, int* overflow_code,
                                           int4* locations, const int max_bricks) {
        __shared__ int s_overflow;
        if (threadIdx.x == 0)
            s_overflow = read_overflow_relaxed(overflow_code);
        __syncthreads();
        const int fi = static_cast<int>(blockIdx.y);
        if (fi >= frame_count || s_overflow != kNoOverflow)
            return;
        const Frame f = frames[fi];
        const int px = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
        const int total = f.width * f.height;
        if (px >= total)
            return;
        const float z = f.depth[px];
        if (!(z > 0.0f) || !isfinite(z) || z > max_dist)
            return;
        if (f.confidence && f.confidence[px] < -0.5f)
            return;
        const int x = px % f.width;
        const int y = px / f.width;
        if (depth_edge_weight(f.depth, px, x, y, f.width, f.height, z) < 0.20f)
            return;
        const int level = adaptive_level(z, f.fx, f.fy, base_voxel, res_factor, max_levels);
        const float scale = static_cast<float>(1 << level);
        const float vs = base_voxel * scale;
        const float tr = base_trunc * scale;
        const float3 dir_cam = make_float3((static_cast<float>(x) - f.cx) / f.fx,
                                           (static_cast<float>(y) - f.cy) / f.fy, 1.0f);
        const float ray_len = sqrtf(dot(dir_cam, dir_cam));
        const float z_step = vs / fmaxf(ray_len, 1.0f);
        const float3 dir_world = rot_c2w(f, dir_cam);
        const float3 cam = make_float3(f.center[0], f.center[1], f.center[2]);
        int3 last_brk = make_int3(INT_MAX, INT_MAX, INT_MAX);
        const int lane = static_cast<int>(threadIdx.x & 31u);
        for (float off = -tr; off <= tr + 1e-5f; off += z_step) {
            const float d = z + off;
            if (!(d > 0.0f))
                continue;
            const float3 pt = add(cam, mul(dir_world, d));
            const int3 brk = brick_of(voxel_of(pt, origin, vs));
            if (brk.x == last_brk.x && brk.y == last_brk.y && brk.z == last_brk.z)
                continue;
            last_brk = brk;
            if (!coord_in_range(brk)) {
                atomicMax(overflow_code, static_cast<int>(kCoordOverflow));
                return;
            }
            const uint64_t key = pack_key(brk, level);
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 700
            const unsigned same = __match_any_sync(__activemask(), key);
            if (__ffs(static_cast<int>(same)) - 1 != lane)
                continue;
#endif
            if (insert_brick_no_wait(keys, cap, demanded, overflow_code, locations, max_bricks,
                                     brk, level, key) < 0)
                return;
        }
    }

    __global__ void compute_brick_morton_keys_kernel(const int4* locations, const int brick_count,
                                                     uint64_t* out_morton_keys) {
        const int slot = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
        if (slot >= brick_count)
            return;
        out_morton_keys[slot] = morton_brick_key(locations[slot]);
    }

    __global__ void remap_table_slots_kernel(const int4* locations, const int brick_count,
                                             const uint64_t* table_keys, int* table_slots,
                                             const size_t cap) {
        const int slot = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
        if (slot >= brick_count)
            return;
        const int4 loc = locations[slot];
        const uint64_t key = pack_key(make_int3(loc.x, loc.y, loc.z), loc.w);
        const size_t mask = cap - 1;
        size_t h = hash_key(key, mask);
        for (size_t probe = 0; probe < cap; ++probe) {
            const uint64_t cur = table_keys[h];
            if (cur == key) {
                table_slots[h] = slot;
                return;
            }
            if (cur == kEmptyKey)
                return;
            h = (h + 1) & mask;
        }
    }

    constexpr int kMaxTsdfBatchViews = 24;

    // One 256-thread block per 8^3 brick (sequential 2-voxel loop per thread): cooperatively tests
    // the brick AABB against all <=24 batch frames and exits early before touching any of the 7
    // global voxel arrays whenever no frame in the batch sees the brick.
    __global__ void integrate_batch_kernel(const Frame* frames, const int frame_count,
                                           const float3 origin,
                                           const float base_voxel, const float base_trunc,
                                           const float max_dist, const int brick_count,
                                           const int4* locations,
                                           float* tsdf, float* weight, uint16_t* surface_obs,
                                           uint8_t* carve_obs,
                                           float3* normal_sum, float3* color_sum, float* color_w) {
        __shared__ Frame s_frames[kMaxTsdfBatchViews];
        __shared__ int4 s_loc;
        __shared__ uint32_t s_active_mask;

        const int slot = static_cast<int>(blockIdx.x);
        if (slot >= brick_count)
            return;

        if (threadIdx.x < static_cast<unsigned>(frame_count))
            s_frames[threadIdx.x] = frames[threadIdx.x];
        if (threadIdx.x == 0)
            s_loc = locations[slot];
        __syncthreads();

        const int4 loc = s_loc;
        const float scale = static_cast<float>(1 << loc.w);
        const float vs = base_voxel * scale;
        const float tr = base_trunc * scale;

        if (threadIdx.x < 32u) {
            bool visible = false;
            if (threadIdx.x < static_cast<unsigned>(frame_count)) {
                const float3 bmin = make_float3(origin.x + static_cast<float>(loc.x * kBrickDim) * vs,
                                                origin.y + static_cast<float>(loc.y * kBrickDim) * vs,
                                                origin.z + static_cast<float>(loc.z * kBrickDim) * vs);
                const float span = static_cast<float>(kBrickDim) * vs;
                const float3 bmax = make_float3(bmin.x + span, bmin.y + span, bmin.z + span);
                const Frame& f = s_frames[threadIdx.x];
                visible = aabb_intersects_frustum(f, bmin, bmax, 0.5f, static_cast<float>(f.width) - 1.5f,
                                                  0.5f, static_cast<float>(f.height) - 1.5f, max_dist);
            }
            const uint32_t mask = __ballot_sync(0xFFFFFFFFu, visible);
            if (threadIdx.x == 0)
                s_active_mask = mask;
        }
        __syncthreads();

        const uint32_t active_mask = s_active_mask;
        if (active_mask == 0u)
            return;

        const int base_linear = slot * kBrickVoxels;
        for (int half = 0; half < 2; ++half) {
            const int local = static_cast<int>(threadIdx.x) + half * 256;
            const int linear = base_linear + local;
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

            uint32_t rem = active_mask;
            while (rem != 0u) {
                const int first_fi = __ffs(static_cast<int>(rem)) - 1;
                const int phys = s_frames[first_fi].physical_image;

                bool has_surf = false;
                float best_surf_w = 0.0f;
                float best_surf_tsdf = 0.0f;
                float3 best_surf_n = make_float3(0.0f, 0.0f, 0.0f);
                float3 best_surf_rgb = make_float3(0.0f, 0.0f, 0.0f);
                bool has_carve = false;
                float best_carve_w = 0.0f;

                while (rem != 0u) {
                    const int gj = __ffs(static_cast<int>(rem)) - 1;
                    if (s_frames[gj].physical_image != phys)
                        break;
                    rem &= (rem - 1u);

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
                        const float ew = depth_edge_weight(f.depth, px, u, w, f.width, f.height, obs_z);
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
                    const float ew = depth_edge_weight(f.depth, px, u, w, f.width, f.height, obs_z);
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
            }

            tsdf[linear] = acc_tsdf;
            weight[linear] = acc_w;
            surface_obs[linear] = obs;
            carve_obs[linear] = c_obs;
            normal_sum[linear] = acc_n;
            color_sum[linear] = acc_c;
            color_w[linear] = acc_cw;
        }
    }

    __device__ __forceinline__ bool find_voxel(const float3 world_pos, const float3 origin,
                                               const int preferred_level,
                                               const int3 current_brick, const int current_slot,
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
                const bool same = (lvl == preferred_level &&
                                   b.x == current_brick.x &&
                                   b.y == current_brick.y &&
                                   b.z == current_brick.z);
                const int s = same ? current_slot : lookup_slot(keys, slots, cap, pack_key(b, lvl));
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
        const int3 cur_brick = make_int3(loc.x, loc.y, loc.z);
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
                if (find_voxel(np, origin, loc.w, cur_brick, slot, max_levels, base_voxel,
                               keys, slots, cap, tsdf, weight, &nt, &nc, &nl) &&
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
                                              float3* out_colors, int* out_voxels, uint8_t* out_levels) {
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
        const int3 cur_brick = make_int3(loc.x, loc.y, loc.z);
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
                if (!find_voxel(np, origin, loc.w, cur_brick, slot, max_levels, base_voxel,
                                keys, slots, cap, tsdf, weight, &nt, &nc, &nl)) {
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
        out_levels[dst] = static_cast<uint8_t>(loc.w);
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

    __global__ void mark_surviving_voxels_kernel(const int* extracted_voxels, const uint8_t* extracted_levels,
                                                 const int* keep_offsets, const int count,
                                                 uint32_t* surviving_bits, unsigned long long* level_counts) {
        const int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
        if (i >= count)
            return;
        if (keep_offsets && keep_offsets[i + 1] == keep_offsets[i])
            return;
        if (surviving_bits) {
            const int lin = extracted_voxels[i];
            if (lin >= 0)
                atomicOr(&surviving_bits[lin >> 5], 1u << (lin & 31));
        }
        if (level_counts) {
            const int lvl = static_cast<int>(extracted_levels[i]);
            if (lvl >= 0 && lvl < kMaxAdaptiveLevels)
                atomicAdd(&level_counts[lvl], 1ull);
        }
    }

    // Preserve validated existing geometry outside surviving TSDF voxel neighborhoods (3x3x3 around
    // surviving crossings only) and outside independently validated TSDF free-space carving.
    // Enumerates only the 1..8 distinct 8^3 bricks intersecting the 3x3x3 neighborhood per level.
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
            const int3 vmin = make_int3(v.x - 1, v.y - 1, v.z - 1);
            const int3 vmax = make_int3(v.x + 1, v.y + 1, v.z + 1);
            const int3 bmin = brick_of(vmin);
            const int3 bmax = brick_of(vmax);
            for (int bz = bmin.z; bz <= bmax.z; ++bz) {
                const int vz_lo = max(vmin.z, bz * kBrickDim);
                const int vz_hi = min(vmax.z, bz * kBrickDim + (kBrickDim - 1));
                for (int by = bmin.y; by <= bmax.y; ++by) {
                    const int vy_lo = max(vmin.y, by * kBrickDim);
                    const int vy_hi = min(vmax.y, by * kBrickDim + (kBrickDim - 1));
                    for (int bx = bmin.x; bx <= bmax.x; ++bx) {
                        const int3 nb = make_int3(bx, by, bz);
                        if (!coord_in_range(nb))
                            continue;
                        const int sn = lookup_slot(keys, slots, cap, pack_key(nb, lvl));
                        if (sn < 0)
                            continue;
                        const int vx_lo = max(vmin.x, bx * kBrickDim);
                        const int vx_hi = min(vmax.x, bx * kBrickDim + (kBrickDim - 1));
                        const int base_lin = sn * kBrickVoxels;
                        for (int vz = vz_lo; vz <= vz_hi; ++vz) {
                            const int z_off = (vz & 7) * kBrickDim * kBrickDim;
                            for (int vy = vy_lo; vy <= vy_hi; ++vy) {
                                const int yz_off = z_off + (vy & 7) * kBrickDim;
                                for (int vx = vx_lo; vx <= vx_hi; ++vx) {
                                    const int lin = base_lin + yz_off + (vx & 7);
                                    if ((surviving_bits[lin >> 5] & (1u << (lin & 31))) != 0u) {
                                        keep_existing[i] = 0;
                                        return;
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        keep_existing[i] = 1;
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

    // Pass 4a: Collect exact per-physical-photograph support (with MVS & source-relative far-field
    // flags), see-through (8%/10% non-grazing), and unobstructed 5x5 wide-past bitsets with zero
    // lossy ray compression or face-order dependence. Uses block-AABB frustum culling over
    // Morton-ordered extracted points to skip invisible frames without skipping any physical face.
    __global__ void tsdf_visibility_collect_kernel(const float3* points, const float3* normals,
                                                   const int count,
                                                   const Frame* frames, const int frame_count,
                                                   const float base_voxel, const float max_dist,
                                                   const int bit_words,
                                                   uint32_t* sup_bits, uint32_t* sup_mvs_bits,
                                                   uint32_t* sup_far_bits,
                                                   uint32_t* see08_bits, uint32_t* see10_bits,
                                                   uint32_t* wide_past_bits) {
        __shared__ Frame s_frames[kMaxTsdfBatchViews];
        __shared__ float3 s_min[256];
        __shared__ float3 s_max[256];
        __shared__ uint32_t s_active_mask;

        if (threadIdx.x < static_cast<unsigned>(frame_count))
            s_frames[threadIdx.x] = frames[threadIdx.x];

        const int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
        const bool valid = (i < count);
        float3 p = make_float3(0.0f, 0.0f, 0.0f);
        if (valid) {
            p = points[i];
            s_min[threadIdx.x] = p;
            s_max[threadIdx.x] = p;
        } else {
            s_min[threadIdx.x] = make_float3(FLT_MAX, FLT_MAX, FLT_MAX);
            s_max[threadIdx.x] = make_float3(-FLT_MAX, -FLT_MAX, -FLT_MAX);
        }
        __syncthreads();

        for (unsigned stride = 128u; stride > 0u; stride >>= 1u) {
            if (threadIdx.x < stride) {
                const float3 omin = s_min[threadIdx.x + stride];
                const float3 omax = s_max[threadIdx.x + stride];
                s_min[threadIdx.x] = make_float3(fminf(s_min[threadIdx.x].x, omin.x),
                                                 fminf(s_min[threadIdx.x].y, omin.y),
                                                 fminf(s_min[threadIdx.x].z, omin.z));
                s_max[threadIdx.x] = make_float3(fmaxf(s_max[threadIdx.x].x, omax.x),
                                                 fmaxf(s_max[threadIdx.x].y, omax.y),
                                                 fmaxf(s_max[threadIdx.x].z, omax.z));
            }
            __syncthreads();
        }

        if (threadIdx.x < 32u) {
            bool visible = false;
            if (threadIdx.x < static_cast<unsigned>(frame_count)) {
                const Frame& f = s_frames[threadIdx.x];
                if (!f.monocular) {
                    visible = aabb_intersects_frustum(f, s_min[0], s_max[0],
                                                      1.5f, static_cast<float>(f.width) - 2.5f,
                                                      1.5f, static_cast<float>(f.height) - 2.5f, max_dist);
                }
            }
            const uint32_t mask = __ballot_sync(0xFFFFFFFFu, visible);
            if (threadIdx.x == 0)
                s_active_mask = mask;
        }
        __syncthreads();

        const uint32_t active_mask = s_active_mask;
        if (!valid || active_mask == 0u)
            return;

        const float3 nrm = normals[i];
        const size_t base_word = static_cast<size_t>(i) * static_cast<size_t>(bit_words);

        uint32_t rem = active_mask;
        while (rem != 0u) {
            const int first_fi = __ffs(static_cast<int>(rem)) - 1;
            const int phys = s_frames[first_fi].physical_image;

            bool phys_sup = false;
            bool phys_mvs = false;
            bool phys_far = false;
            bool phys_see08 = false;
            bool phys_see10 = false;
            bool phys_wide_past = false;

            // Evaluate every active face in the physical photograph deterministically (no early break)
            // so overlapping rectified faces yield identical results regardless of input order.
            while (rem != 0u) {
                const int gj = __ffs(static_cast<int>(rem)) - 1;
                if (s_frames[gj].physical_image != phys)
                    break;
                rem &= (rem - 1u);

                const Frame& f = s_frames[gj];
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

                const float view_scale = (f.median_depth > 1e-4f && isfinite(f.median_depth)) ? f.median_depth : 1.0f;
                const bool far_obs = obs_z >= 1.5f * view_scale;
                const float sup_band = fmaxf(0.06f * pc.z, 2.0f * base_voxel);
                if (fabsf(obs_z - pc.z) <= sup_band) {
                    phys_sup = true;
                    if (conf == 1.0f)
                        phys_mvs = true;
                    if (far_obs)
                        phys_far = true;
                    continue;
                }
                if (obs_z > pc.z * 1.08f) {
                    const float ray_cos = fabsf(dot(nrm, rel) * rsqrtf(rel_len2));
                    if (isfinite(ray_cos) && ray_cos >= 0.30f) {
                        phys_see08 = true;
                        if (obs_z > pc.z * 1.10f)
                            phys_see10 = true;
                    }
                    if (!phys_wide_past && obs_z > pc.z * 1.15f && check_clear_5x5(f, u, w, pc.z))
                        phys_wide_past = true;
                }
            }

            const size_t w_idx = base_word + static_cast<size_t>(phys >> 5);
            const uint32_t bit = uint32_t{1} << (phys & 31);
            if (phys_sup) {
                sup_bits[w_idx] |= bit;
                if (phys_mvs)
                    sup_mvs_bits[w_idx] |= bit;
                if (phys_far)
                    sup_far_bits[w_idx] |= bit;
            } else {
                if (phys_see08)
                    see08_bits[w_idx] |= bit;
                if (phys_see10)
                    see10_bits[w_idx] |= bit;
                if (phys_wide_past)
                    wide_past_bits[w_idx] |= bit;
            }
        }
    }

    // Pass 4b: Exact FP32, zero-compression, order-independent per-source visibility decision
    // matching initial fusion's source-relative far-field see-through and wide-parallax rules.
    __global__ void build_tsdf_keep_kernel(const float3* points, const float3* phys_centers,
                                           const int count, const int bit_words,
                                           const uint32_t* sup_bits, const uint32_t* sup_mvs_bits,
                                           const uint32_t* sup_far_bits,
                                           const uint32_t* see08_bits, const uint32_t* see10_bits,
                                           const uint32_t* wide_past_bits, int* keep) {
        const int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
        if (i >= count)
            return;
        const size_t base = static_cast<size_t>(i) * static_cast<size_t>(bit_words);
        int total_sup = 0;
        int total_see08 = 0;
        int total_see10 = 0;
        int total_wide_past = 0;
        for (int w = 0; w < bit_words; ++w) {
            total_sup += __popc(sup_bits[base + w]);
            total_see08 += __popc(see08_bits[base + w]);
            total_see10 += __popc(see10_bits[base + w]);
            total_wide_past += __popc(wide_past_bits[base + w]);
        }

        if (total_sup == 0) {
            keep[i] = (total_see08 >= 2 || total_wide_past > 0) ? 0 : 1;
            return;
        }

        const int other_sup = total_sup - 1;
        const float3 p = points[i];
        bool any_surviving = false;
        for (int ws = 0; ws < bit_words && !any_surviving; ++ws) {
            uint32_t sm = sup_bits[base + ws];
            const uint32_t mvs_word = sup_mvs_bits[base + ws];
            const uint32_t far_word = sup_far_bits[base + ws];
            while (sm != 0u) {
                const int b = __ffs(static_cast<int>(sm)) - 1;
                const uint32_t s_bit = uint32_t{1} << b;
                sm &= (sm - 1u);

                // Rule 1: Source-relative strict-majority see-through (matching depth_fusion.cu:285-289, 453-470, 598-604).
                const bool s_mvs = (mvs_word & s_bit) != 0u;
                const bool s_far = (far_word & s_bit) != 0u;
                const int see_count = s_far ? total_see10 : total_see08;
                const int min_see = (s_mvs || s_far) ? 3 : 2;
                if (see_count >= min_see && see_count > other_sup)
                    continue;

                // Rule 2: Exact FP32 per-source wide-parallax check across all supporting/wide-past pairs.
                if (total_wide_past == 0) {
                    any_surviving = true;
                    break;
                }
                const int s_id = (ws << 5) + b;
                const float3 rs_raw = sub(p, phys_centers[s_id]);
                const float rs2 = dot(rs_raw, rs_raw);
                if (!(rs2 > 1e-10f) || !isfinite(rs2))
                    continue;
                const float3 ray_s = mul(rs_raw, rsqrtf(rs2));

                bool has_wide_sup = false;
                for (int w2 = 0; w2 < bit_words && !has_wide_sup; ++w2) {
                    uint32_t m2 = sup_bits[base + w2];
                    while (m2 != 0u) {
                        const int b2 = __ffs(static_cast<int>(m2)) - 1;
                        m2 &= (m2 - 1u);
                        const int s2_id = (w2 << 5) + b2;
                        if (s2_id == s_id)
                            continue;
                        const float3 r2_raw = sub(p, phys_centers[s2_id]);
                        const float r2_2 = dot(r2_raw, r2_raw);
                        if (!(r2_2 > 1e-10f) || !isfinite(r2_2))
                            continue;
                        if (dot(ray_s, mul(r2_raw, rsqrtf(r2_2))) < kWideParallaxCos) {
                            has_wide_sup = true;
                            break;
                        }
                    }
                }
                if (has_wide_sup) {
                    any_surviving = true;
                    break;
                }

                bool has_wide_past = false;
                for (int wp = 0; wp < bit_words && !has_wide_past; ++wp) {
                    uint32_t pm = wide_past_bits[base + wp];
                    while (pm != 0u) {
                        const int bp = __ffs(static_cast<int>(pm)) - 1;
                        pm &= (pm - 1u);
                        const int p_id = (wp << 5) + bp;
                        const float3 rp_raw = sub(p, phys_centers[p_id]);
                        const float rp2 = dot(rp_raw, rp_raw);
                        if (!(rp2 > 1e-10f) || !isfinite(rp2))
                            continue;
                        if (dot(ray_s, mul(rp_raw, rsqrtf(rp2))) < kWideParallaxCos) {
                            has_wide_past = true;
                            break;
                        }
                    }
                }
                if (!has_wide_past) {
                    any_surviving = true;
                    break;
                }
            }
        }
        keep[i] = any_surviving ? 1 : 0;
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

    // Bounded parallel worker helper writing deterministically into pre-sized output slots.
    template <typename Fn>
    void parallel_for_index(const size_t count, const size_t max_threads, Fn&& fn) {
        if (count == 0)
            return;
        const size_t hw = std::max<size_t>(1, std::thread::hardware_concurrency());
        const size_t threads = std::min({count, max_threads, hw});
        if (threads <= 1) {
            for (size_t i = 0; i < count; ++i)
                fn(i);
            return;
        }
        std::atomic<size_t> next_idx{0};
        std::mutex err_mutex;
        std::exception_ptr first_err;
        {
            std::vector<std::jthread> workers;
            workers.reserve(threads);
            for (size_t t = 0; t < threads; ++t) {
                workers.emplace_back([&] {
                    while (true) {
                        const size_t i = next_idx.fetch_add(1, std::memory_order_relaxed);
                        if (i >= count)
                            break;
                        try {
                            fn(i);
                        } catch (...) {
                            std::lock_guard<std::mutex> lock(err_mutex);
                            if (!first_err)
                                first_err = std::current_exception();
                        }
                    }
                });
            }
        }
        if (first_err)
            std::rethrow_exception(first_err);
    }

    // RAII page-locked host scalar ensuring cudaMemcpyAsync D2H overflow snapshots stay non-blocking.
    struct PinnedHostInt {
        int* ptr = nullptr;
        bool pinned = false;

        PinnedHostInt() = default;
        PinnedHostInt(const PinnedHostInt&) = delete;
        PinnedHostInt& operator=(const PinnedHostInt&) = delete;
        PinnedHostInt(PinnedHostInt&& other) noexcept
            : ptr(std::exchange(other.ptr, nullptr)), pinned(std::exchange(other.pinned, false)) {}
        PinnedHostInt& operator=(PinnedHostInt&& other) noexcept {
            if (this != &other) {
                reset();
                ptr = std::exchange(other.ptr, nullptr);
                pinned = std::exchange(other.pinned, false);
            }
            return *this;
        }
        ~PinnedHostInt() { reset(); }

        void init(const int initial_value) {
            if (!ptr) {
                if (cudaHostAlloc(reinterpret_cast<void**>(&ptr), sizeof(int), cudaHostAllocDefault) == cudaSuccess &&
                    ptr != nullptr) {
                    pinned = true;
                } else {
                    (void)cudaGetLastError();
                    ptr = new int(initial_value);
                    pinned = false;
                }
            }
            *ptr = initial_value;
        }

        void reset() noexcept {
            if (!ptr)
                return;
            if (pinned)
                (void)cudaFreeHost(ptr);
            else
                delete ptr;
            ptr = nullptr;
            pinned = false;
        }

        int* get() noexcept { return ptr; }
        int load() const noexcept { return ptr ? *ptr : kNoOverflow; }
        void store(const int v) noexcept {
            if (ptr)
                *ptr = v;
        }
    };

    // Event-guarded upload slot keeping CPU/GPU tensors alive until the async kernel completes,
    // allowing CPU materialization of batch N+1 to overlap GPU execution of batch N.
    struct UploadSlot {
        std::vector<Tensor> uploads;
        std::vector<Tensor> cpu_keep;
        Tensor frames_cpu;
        Tensor frames_gpu;
        PinnedHostInt overflow_snapshot;
        cudaEvent_t done = nullptr;
        bool busy = false;

        UploadSlot() = default;
        UploadSlot(const UploadSlot&) = delete;
        UploadSlot& operator=(const UploadSlot&) = delete;
        UploadSlot(UploadSlot&& other) noexcept
            : uploads(std::move(other.uploads)),
              cpu_keep(std::move(other.cpu_keep)),
              frames_cpu(std::move(other.frames_cpu)),
              frames_gpu(std::move(other.frames_gpu)),
              overflow_snapshot(std::move(other.overflow_snapshot)),
              done(std::exchange(other.done, nullptr)),
              busy(std::exchange(other.busy, false)) {}

        void init() {
            if (!done)
                check(cudaEventCreateWithFlags(&done, cudaEventDisableTiming));
            overflow_snapshot.init(kNoOverflow);
        }

        void wait_and_clear() {
            if (busy && done) {
                check(cudaEventSynchronize(done));
                busy = false;
            }
            uploads.clear();
            cpu_keep.clear();
            frames_cpu = {};
            frames_gpu = {};
        }

        void record(const cudaStream_t stream) {
            if (done) {
                check(cudaEventRecord(done, stream));
                busy = true;
            }
        }

        ~UploadSlot() {
            if (done)
                (void)cudaEventDestroy(done);
        }
    };

    struct StreamDrainGuard {
        cudaStream_t stream = nullptr;
        ~StreamDrainGuard() {
            // Unconditionally drain stream (including default stream nullptr) before earlier-declared
            // upload slots and host staging owners are destroyed during normal exit or unwinding.
            (void)cudaStreamSynchronize(stream);
        }
    };

    inline bool view_has_rgb_source(const DepthFusionInput& in) {
        if (static_cast<bool>(in.materialize_rgb))
            return true;
        if (in.width <= 0 || in.height <= 0)
            return false;
        const size_t pixels = size_t(in.width) * size_t(in.height);
        return in.rgb.is_valid() && in.rgb.dtype() == DataType::UInt8 && in.rgb.numel() == pixels * 3;
    }

    inline bool view_has_cuda_eager_tensor(const DepthFusionInput& in) {
        return (in.depth.is_valid() && in.depth.device() == Device::CUDA) ||
               (in.normal.is_valid() && in.normal.device() == Device::CUDA) ||
               (in.rgb.is_valid() && in.rgb.device() == Device::CUDA) ||
               (in.confidence.is_valid() && in.confidence.device() == Device::CUDA);
    }

} // namespace tsdf_detail

// Adaptive 4-level sparse-brick TSDF finalization with canonical Morton brick ordering,
// block-per-brick frustum culling, inline edge weighting, MVS-weighted inverse-square integration,
// continuous free-space & sky carving, resultant-length normal agreement, accepted-crossing
// deduplication, wide-parallax visibility consistency, bounded parallel CPU materialization with
// adaptive double-buffered async uploads, and preservation of validated geometry outside TSDF coverage.
bool build_tsdf_surface(DepthFusionResult& result, std::span<const DepthFusionInput> inputs,
                        const float scene_span, const cudaStream_t stream, std::stop_token stop) {
    using namespace tsdf_detail;
    if (inputs.size() < 2 || !(scene_span > 0.0f) || !std::isfinite(scene_span))
        return false;

    const auto t_start = std::chrono::steady_clock::now();
    auto elapsed_ms = [](const auto from, const auto to) {
        return std::chrono::duration<double, std::milli>(to - from).count();
    };

    // Check view validity and RGB eligibility BEFORE any depth probing, pool trimming, or CUDA work.
    // Only RGB-capable views participate in TSDF brick allocation & integration so depth-only views
    // cannot consume brick budget or trigger TSDF on depth-only carving workloads.
    // Without the separate edge_weight plane, max per-view integration upload is 24 B/pixel
    // (depth 4 + normal 12 + rgb 3 + conf 4 + sky 1) plus frame metadata.
    constexpr size_t kMaxBytesPerViewPixel = 24;
    std::vector<size_t> eligible_views;
    eligible_views.reserve(inputs.size());
    std::vector<size_t> view_upload_bytes(inputs.size(), 0);
    bool any_non_monocular = false;
    bool any_cuda_eager = false;
    for (size_t i = 0; i < inputs.size(); ++i) {
        const auto& v = inputs[i];
        if (!view_has_rgb_source(v))
            continue;
        if (v.width < 8 || v.height < 8 || !(v.fx > 0.0f && v.fy > 0.0f))
            return false;
        const size_t pixels = size_t(v.width) * size_t(v.height);
        if (pixels > (std::numeric_limits<size_t>::max() - sizeof(Frame)) / kMaxBytesPerViewPixel)
            return false;
        eligible_views.push_back(i);
        view_upload_bytes[i] = pixels * kMaxBytesPerViewPixel + sizeof(Frame);
        any_non_monocular |= !v.monocular;
        any_cuda_eager |= view_has_cuda_eager_tensor(v);
    }
    if (eligible_views.size() < 2)
        return false;

    // Group eligible views by physical photograph (timestamp, lens_index) BEFORE VRAM budgeting
    // so overlapping rectified faces from one photograph are never split across batches.
    std::vector<int> physical_ids(inputs.size(), -1);
    std::map<std::pair<double, int>, int> physical_images;
    std::vector<size_t> physical_group_sizes;
    std::vector<size_t> physical_group_bytes;
    std::vector<float3> physical_centers;
    int next_physical_image = 0;
    for (const size_t i : eligible_views) {
        const auto& v = inputs[i];
        if (std::isfinite(v.timestamp)) {
            const auto [entry, inserted] =
                physical_images.emplace(std::make_pair(v.timestamp, v.lens_index), next_physical_image);
            if (inserted) {
                ++next_physical_image;
                physical_group_sizes.push_back(0);
                physical_group_bytes.push_back(0);
                physical_centers.push_back(make_float3(v.center.x, v.center.y, v.center.z));
            }
            const size_t gid = size_t(entry->second);
            physical_ids[i] = entry->second;
            ++physical_group_sizes[gid];
            if (view_upload_bytes[i] > std::numeric_limits<size_t>::max() - physical_group_bytes[gid])
                return false;
            physical_group_bytes[gid] += view_upload_bytes[i];
        } else {
            physical_ids[i] = next_physical_image++;
            physical_group_sizes.push_back(1);
            physical_group_bytes.push_back(view_upload_bytes[i]);
            physical_centers.push_back(make_float3(v.center.x, v.center.y, v.center.z));
        }
    }
    if (next_physical_image < 2)
        return false;

    size_t max_phys_group_size = 1;
    size_t max_phys_group_bytes = 0;
    for (size_t g = 0; g < physical_group_sizes.size(); ++g) {
        max_phys_group_size = std::max(max_phys_group_size, physical_group_sizes[g]);
        max_phys_group_bytes = std::max(max_phys_group_bytes, physical_group_bytes[g]);
    }
    if (max_phys_group_size > static_cast<size_t>(kMaxTsdfBatchViews)) {
        LOG_WARN("TSDF surface skipped: physical photograph group size %zu exceeds batch limit %d",
                 max_phys_group_size, kMaxTsdfBatchViews);
        return false;
    }

    std::vector<size_t> ordered_inputs = eligible_views;
    std::stable_sort(ordered_inputs.begin(), ordered_inputs.end(),
                     [&](const size_t a, const size_t b) { return physical_ids[a] < physical_ids[b]; });

    const auto build_physical_batches = [&](const size_t max_batch_bytes, const size_t max_batch_views) {
        std::vector<std::pair<size_t, size_t>> batches;
        for (size_t begin = 0; begin < ordered_inputs.size();) {
            const size_t batch_begin = begin;
            size_t end = batch_begin;
            size_t batch_bytes = 0;
            while (end < ordered_inputs.size()) {
                const int phys = physical_ids[ordered_inputs[end]];
                size_t group_end = end + 1;
                while (group_end < ordered_inputs.size() && physical_ids[ordered_inputs[group_end]] == phys)
                    ++group_end;
                const size_t group_bytes = physical_group_bytes[size_t(phys)];
                if (end > batch_begin &&
                    ((group_end - batch_begin) > max_batch_views || batch_bytes + group_bytes > max_batch_bytes))
                    break;
                batch_bytes += group_bytes;
                end = group_end;
            }
            batches.emplace_back(batch_begin, end);
            begin = end;
        }
        return batches;
    };

    // Enforce the upload cap and VRAM budget BEFORE depth probing so oversized or OOM captures
    // exit immediately without paying CPU decode cost.
    // Account for true peak TSDF VRAM: voxel payloads (39 B * 512 = 19.97 KiB/brick) + hash table
    // + Thrust scan + output tensors (~30 KiB/brick), minus unified upload and safety reserves.
    constexpr size_t kBytesPerBrick = 30720;
    constexpr int kMinBricks = 1024;
    constexpr int kMaxBricks = 120000;

    core::Tensor::trim_memory_pool();
    size_t free_vram = 0, total_vram = 0;
    const bool have_mem_info = (cudaMemGetInfo(&free_vram, &total_vram) == cudaSuccess && free_vram > 0);
    const size_t upload_cap =
        have_mem_info ? std::min<size_t>(128ull << 20, free_vram / 8) : (128ull << 20);
    if (max_phys_group_bytes > upload_cap) {
        LOG_WARN("TSDF surface skipped: physical photograph group upload (%.1f MiB) exceeds %.1f MiB cap",
                 double(max_phys_group_bytes) / double(1ull << 20),
                 double(upload_cap) / double(1ull << 20));
        return false;
    }
    size_t upload_slots_count = (2 * max_phys_group_bytes <= upload_cap) ? 2u : 1u;
    size_t slot_byte_cap = upload_cap / upload_slots_count;
    size_t peak_batch_bytes = max_phys_group_bytes;
    for (const auto [b0, b1] : build_physical_batches(slot_byte_cap, static_cast<size_t>(kMaxTsdfBatchViews))) {
        size_t bytes = 0;
        for (size_t k = b0; k < b1; ++k)
            bytes += view_upload_bytes[ordered_inputs[k]];
        peak_batch_bytes = std::max(peak_batch_bytes, bytes);
    }
    int max_bricks = 48000;
    if (have_mem_info) {
        const size_t upload_reserve = upload_slots_count * peak_batch_bytes + (64ull << 20);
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

    // Center brick coordinates on the mean camera position so arbitrary world-space offsets
    // never overflow the 20-bit signed brick coordinate range.
    double ox = 0.0, oy = 0.0, oz = 0.0;
    for (const size_t i : eligible_views) {
        ox += inputs[i].center[0];
        oy += inputs[i].center[1];
        oz += inputs[i].center[2];
    }
    const double inv_n = 1.0 / static_cast<double>(eligible_views.size());
    const float3 origin = make_float3(static_cast<float>(ox * inv_n),
                                      static_cast<float>(oy * inv_n),
                                      static_cast<float>(oz * inv_n));

    // Derive integration depth range from validated scene depths (sampled input depth maps +
    // existing validated cloud) rather than camera trajectory span alone, so short trajectories
    // inside large rooms never clip distant walls or ceilings.
    const size_t cpu_threads = any_cuda_eager ? 1u : 6u;
    float validated_depth = 0.0f;
    {
        constexpr size_t kMaxProbeViews = 48;
        const size_t view_step = std::max<size_t>(1, eligible_views.size() / kMaxProbeViews);
        std::vector<size_t> probe_indices;
        probe_indices.reserve(kMaxProbeViews);
        for (size_t k = 0; k < eligible_views.size(); k += view_step)
            probe_indices.push_back(eligible_views[k]);

        std::vector<std::vector<float>> per_view_depth(probe_indices.size());
        std::vector<std::vector<float>> per_view_mvs(probe_indices.size());
        parallel_for_index(probe_indices.size(), cpu_threads, [&](const size_t slot) {
            if (stop.stop_requested())
                return;
            const auto& in = inputs[probe_indices[slot]];
            auto depth_cpu = carve_cpu_depth(in);
            if (!depth_cpu.is_valid())
                return;
            const size_t pixels = size_t(in.width) * size_t(in.height);
            const float* zptr = depth_cpu.ptr<float>();
            const float* cptr =
                (in.confidence.is_valid() && in.confidence.device() == Device::CPU &&
                 in.confidence.is_contiguous() && in.confidence.dtype() == DataType::Float32 &&
                 in.confidence.numel() == pixels)
                    ? in.confidence.ptr<float>()
                    : nullptr;
            auto& ds = per_view_depth[slot];
            auto& ms = per_view_mvs[slot];
            ds.reserve(512);
            if (cptr)
                ms.reserve(256);
            const size_t pstep = std::max<size_t>(1, pixels / 512);
            for (size_t p = pstep / 2; p < pixels; p += pstep) {
                const float z = zptr[p];
                if (!(z > 0.05f) || !std::isfinite(z))
                    continue;
                if (cptr && cptr[p] < -0.5f)
                    continue;
                ds.push_back(z);
                if (cptr && cptr[p] == 1.0f)
                    ms.push_back(z);
            }
        });
        std::vector<float> depth_samples;
        std::vector<float> mvs_samples;
        for (size_t s = 0; s < probe_indices.size(); ++s) {
            depth_samples.insert(depth_samples.end(), per_view_depth[s].begin(), per_view_depth[s].end());
            mvs_samples.insert(mvs_samples.end(), per_view_mvs[s].begin(), per_view_mvs[s].end());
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
            } catch (const std::exception& error) {
                if (!is_allocation_exception(error))
                    throw;
                (void)cudaGetLastError();
                core::Tensor::trim_memory_pool();
                LOG_WARN("TSDF existing-cloud distance sampling skipped after allocation failure (%s)",
                         error.what());
            }
        }
        validated_depth = std::max({p99_input, p995_mvs, p99_existing});
    }
    if (stop.stop_requested())
        return false;
    const auto t_after_probe = std::chrono::steady_clock::now();

    const float effective_span = std::max(scene_span, validated_depth);
    float base_voxel = std::max(effective_span / 800.0f, 1e-4f);
    const float max_dist = std::max({2.5f * scene_span, 1.35f * validated_depth, 20.0f * base_voxel});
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

    // Outer retry loop handles GPU allocation failures gracefully: first drops double buffering /
    // shrinks batch byte cap before coarsening voxel resolution, retaining the existing cloud on failure.
    for (int oom_try = 0; oom_try < 3 && !stop.stop_requested(); ++oom_try) {
        try {
            // Declare upload_slots BEFORE drain_guard so LIFO unwinding always drains stream first.
            std::vector<UploadSlot> upload_slots(upload_slots_count);
            for (auto& s : upload_slots)
                s.init();
            StreamDrainGuard drain_guard{stream};

            const auto phys_batches =
                build_physical_batches(slot_byte_cap, static_cast<size_t>(kMaxTsdfBatchViews));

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

            // Pass 1: Allocate active bricks across RGB-capable views with parallel CPU depth decode
            // and 1-batch async overflow lookahead when double-buffered.
            const auto t_alloc_start = std::chrono::steady_clock::now();
            int brick_count = 0;
            float base_trunc = 3.5f * base_voxel;
            bool alloc_ok = false;
            for (int attempt = 0; attempt < 6 && !stop.stop_requested(); ++attempt) {
                base_trunc = 3.5f * base_voxel;
                for (auto& s : upload_slots) {
                    s.wait_and_clear();
                    s.overflow_snapshot.store(kNoOverflow);
                }
                check(cudaMemsetAsync(table_keys.data_ptr(), 0xFF, table_keys.bytes(), stream));
                check(cudaMemsetAsync(demanded_gpu.data_ptr(), 0, demanded_gpu.bytes(), stream));
                check(cudaMemsetAsync(overflow_gpu.data_ptr(), 0, overflow_gpu.bytes(), stream));

                struct AllocRecord {
                    bool valid = false;
                    size_t input_idx = 0;
                    Tensor depth;
                    Tensor conf;
                };
                for (size_t bi = 0; bi < phys_batches.size() && !stop.stop_requested(); ++bi) {
                    auto& slot = upload_slots[bi % upload_slots.size()];
                    slot.wait_and_clear();
                    if (slot.overflow_snapshot.load() != kNoOverflow)
                        break;

                    const auto [batch_begin, batch_end] = phys_batches[bi];
                    const size_t n = batch_end - batch_begin;
                    std::vector<AllocRecord> recs(n);
                    parallel_for_index(n, cpu_threads, [&](const size_t k) {
                        const size_t i = ordered_inputs[batch_begin + k];
                        const auto& in = inputs[i];
                        auto depth_cpu = carve_cpu_depth(in);
                        if (!depth_cpu.is_valid())
                            return;
                        recs[k].valid = true;
                        recs[k].input_idx = i;
                        recs[k].depth = std::move(depth_cpu);
                        const size_t pixels = size_t(in.width) * size_t(in.height);
                        if (in.confidence.is_valid() && in.confidence.dtype() == DataType::Float32 &&
                            in.confidence.numel() == pixels) {
                            recs[k].conf = in.confidence.device() == Device::CPU ? in.confidence.contiguous()
                                                                                 : in.confidence.cpu().contiguous();
                        }
                    });

                    std::vector<Frame> batch_frames;
                    batch_frames.reserve(n);
                    slot.uploads.reserve(n * 2);
                    slot.cpu_keep.reserve(n * 2);
                    int max_pixels = 0;
                    for (auto& rec : recs) {
                        if (!rec.valid)
                            continue;
                        const auto& in = inputs[rec.input_idx];
                        const int pixels = in.width * in.height;
                        max_pixels = std::max(max_pixels, pixels);
                        Frame f{};
                        fill_frame_meta(f, in);
                        slot.cpu_keep.push_back(std::move(rec.depth));
                        slot.uploads.push_back(slot.cpu_keep.back().to(Device::CUDA, stream));
                        home_cuda(slot.uploads.back(), stream);
                        f.depth = slot.uploads.back().ptr<float>();
                        if (rec.conf.is_valid()) {
                            slot.cpu_keep.push_back(std::move(rec.conf));
                            slot.uploads.push_back(slot.cpu_keep.back().to(Device::CUDA, stream));
                            home_cuda(slot.uploads.back(), stream);
                            f.confidence = slot.uploads.back().ptr<float>();
                        }
                        batch_frames.push_back(f);
                    }
                    if (batch_frames.empty())
                        continue;
                    slot.frames_cpu = Tensor::empty({batch_frames.size() * sizeof(Frame)}, Device::CPU, DataType::UInt8);
                    std::memcpy(slot.frames_cpu.ptr<uint8_t>(), batch_frames.data(),
                                batch_frames.size() * sizeof(Frame));
                    slot.frames_gpu = slot.frames_cpu.to(Device::CUDA, stream);
                    home_cuda(slot.frames_gpu, stream);
                    const dim3 grid(unsigned((max_pixels + 255) / 256), unsigned(batch_frames.size()));
                    allocate_bricks_kernel<<<grid, 256, 0, stream>>>(
                        reinterpret_cast<const Frame*>(slot.frames_gpu.data_ptr()), int(batch_frames.size()),
                        origin, base_voxel, base_trunc, max_dist, kResFactor, kMaxAdaptiveLevels,
                        reinterpret_cast<uint64_t*>(table_keys.data_ptr()), table_cap,
                        demanded_gpu.ptr<int>(), overflow_gpu.ptr<int>(),
                        reinterpret_cast<int4*>(locations_gpu.data_ptr()), max_bricks);
                    check(cudaGetLastError());
                    check(cudaMemcpyAsync(slot.overflow_snapshot.get(), overflow_gpu.data_ptr(), sizeof(int),
                                          cudaMemcpyDeviceToHost, stream));
                    slot.record(stream);
                }
                for (auto& s : upload_slots)
                    s.wait_and_clear();

                int demanded = 0, overflow = 0;
                check(cudaMemcpyAsync(&demanded, demanded_gpu.data_ptr(), sizeof(int), cudaMemcpyDeviceToHost, stream));
                check(cudaMemcpyAsync(&overflow, overflow_gpu.data_ptr(), sizeof(int), cudaMemcpyDeviceToHost, stream));
                check(cudaStreamSynchronize(stream));
                if (overflow == kNoOverflow && demanded > 0 && demanded <= max_bricks) {
                    brick_count = demanded;
                    alloc_ok = true;
                    break;
                }
                if (overflow == kNoOverflow && demanded == 0)
                    return false;
                base_voxel *= 1.30f;
            }
            if (!alloc_ok || stop.stop_requested())
                return false;
            const auto t_after_alloc = std::chrono::steady_clock::now();

            // Canonicalize occupied brick slots by unique 62-bit 3D Morton key before integration
            // so output geometry is 100% deterministic and Pass 4 point blocks have tight AABBs.
            {
                check(cudaMemsetAsync(table_slots.data_ptr(), 0xFF, table_slots.bytes(), stream));
                auto morton_keys_gpu = Tensor::empty({size_t(brick_count)}, Device::CUDA, DataType::Int64);
                home_cuda(morton_keys_gpu, stream);
                const unsigned brick_blocks = unsigned((brick_count + 255) / 256);
                compute_brick_morton_keys_kernel<<<brick_blocks, 256, 0, stream>>>(
                    reinterpret_cast<const int4*>(locations_gpu.data_ptr()), brick_count,
                    reinterpret_cast<uint64_t*>(morton_keys_gpu.data_ptr()));
                check(cudaGetLastError());
                auto mk_ptr = thrust::device_pointer_cast(reinterpret_cast<uint64_t*>(morton_keys_gpu.data_ptr()));
                auto loc_ptr = thrust::device_pointer_cast(reinterpret_cast<int4*>(locations_gpu.data_ptr()));
                thrust::sort_by_key(thrust::cuda::par.on(stream), mk_ptr, mk_ptr + brick_count, loc_ptr);
                remap_table_slots_kernel<<<brick_blocks, 256, 0, stream>>>(
                    reinterpret_cast<const int4*>(locations_gpu.data_ptr()), brick_count,
                    reinterpret_cast<const uint64_t*>(table_keys.data_ptr()), table_slots.ptr<int>(), table_cap);
                check(cudaGetLastError());
            }
            const auto t_after_sort = std::chrono::steady_clock::now();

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

            // Pass 2: Deterministic block-per-brick frustum-culled integration with bounded parallel
            // CPU materialization overlapped against GPU execution via alternating upload slots.
            bool integrated_any_normals = false;
            bool integrated_missing_normals = false;
            std::vector<float> view_median_depths(inputs.size(), -1.0f);
            struct IntegRecord {
                bool valid = false;
                bool has_normal = false;
                size_t input_idx = 0;
                float median_depth = -1.0f;
                Tensor depth;
                Tensor normal;
                Tensor rgb;
                Tensor conf;
                Tensor sky;
            };
            for (size_t bi = 0; bi < phys_batches.size() && !stop.stop_requested(); ++bi) {
                const auto [batch_begin, batch_end] = phys_batches[bi];
                const size_t n = batch_end - batch_begin;
                std::vector<IntegRecord> recs(n);
                parallel_for_index(n, cpu_threads, [&](const size_t k) {
                    const size_t i = ordered_inputs[batch_begin + k];
                    const auto& in = inputs[i];
                    const size_t pixels = size_t(in.width) * size_t(in.height);
                    Tensor depth_cpu;
                    Tensor normal_cpu;
                    if (in.materialize_depth_normal) {
                        auto planes = in.materialize_depth_normal();
                        depth_cpu = std::move(planes.first);
                        normal_cpu = std::move(planes.second);
                    } else {
                        depth_cpu = carve_cpu_depth(in);
                        normal_cpu = in.normal;
                    }
                    if (!depth_cpu.is_valid() || depth_cpu.dtype() != DataType::Float32 || depth_cpu.numel() != pixels)
                        return;
                    depth_cpu = depth_cpu.device() == Device::CPU ? depth_cpu.contiguous() : depth_cpu.cpu().contiguous();
                    auto rgb_cpu = carve_cpu_rgb(in);
                    if (!rgb_cpu.is_valid())
                        return;
                    recs[k].valid = true;
                    recs[k].input_idx = i;
                    if (!in.monocular)
                        recs[k].median_depth = compute_view_median_depth(depth_cpu);
                    recs[k].depth = std::move(depth_cpu);
                    if (normal_cpu.is_valid() && normal_cpu.dtype() == DataType::Float32 &&
                        normal_cpu.numel() == pixels * 3) {
                        recs[k].normal = normal_cpu.device() == Device::CPU ? normal_cpu.contiguous()
                                                                            : normal_cpu.cpu().contiguous();
                        recs[k].has_normal = true;
                    }
                    recs[k].rgb = std::move(rgb_cpu);
                    if (in.confidence.is_valid() && in.confidence.dtype() == DataType::Float32 &&
                        in.confidence.numel() == pixels) {
                        recs[k].conf = in.confidence.device() == Device::CPU ? in.confidence.contiguous()
                                                                             : in.confidence.cpu().contiguous();
                    }
                    auto sky_cpu = carve_cpu_sky_mask(in);
                    if (sky_cpu.is_valid())
                        recs[k].sky = std::move(sky_cpu);
                });

                auto& slot = upload_slots[bi % upload_slots.size()];
                slot.wait_and_clear();
                std::vector<Frame> batch_frames;
                batch_frames.reserve(n);
                slot.uploads.reserve(n * 5);
                slot.cpu_keep.reserve(n * 5);
                for (auto& rec : recs) {
                    if (!rec.valid)
                        continue;
                    const size_t i = rec.input_idx;
                    const auto& in = inputs[i];
                    if (rec.median_depth >= 0.0f && view_median_depths[i] < 0.0f)
                        view_median_depths[i] = rec.median_depth;
                    Frame f{};
                    fill_frame_meta(f, in);
                    f.physical_image = physical_ids[i];

                    slot.cpu_keep.push_back(std::move(rec.depth));
                    slot.uploads.push_back(slot.cpu_keep.back().to(Device::CUDA, stream));
                    home_cuda(slot.uploads.back(), stream);
                    f.depth = slot.uploads.back().ptr<float>();

                    if (rec.has_normal) {
                        slot.cpu_keep.push_back(std::move(rec.normal));
                        slot.uploads.push_back(slot.cpu_keep.back().to(Device::CUDA, stream));
                        home_cuda(slot.uploads.back(), stream);
                        f.normal = slot.uploads.back().ptr<float>();
                        integrated_any_normals = true;
                    } else {
                        integrated_missing_normals = true;
                    }

                    slot.cpu_keep.push_back(std::move(rec.rgb));
                    slot.uploads.push_back(slot.cpu_keep.back().to(Device::CUDA, stream));
                    home_cuda(slot.uploads.back(), stream);
                    f.rgb = slot.uploads.back().ptr<uint8_t>();

                    if (rec.conf.is_valid()) {
                        slot.cpu_keep.push_back(std::move(rec.conf));
                        slot.uploads.push_back(slot.cpu_keep.back().to(Device::CUDA, stream));
                        home_cuda(slot.uploads.back(), stream);
                        f.confidence = slot.uploads.back().ptr<float>();
                    }
                    if (rec.sky.is_valid()) {
                        slot.cpu_keep.push_back(std::move(rec.sky));
                        slot.uploads.push_back(slot.cpu_keep.back().to(Device::CUDA, stream));
                        home_cuda(slot.uploads.back(), stream);
                        f.sky_mask = slot.uploads.back().ptr<uint8_t>();
                    }
                    batch_frames.push_back(f);
                }
                if (batch_frames.empty())
                    continue;
                slot.frames_cpu = Tensor::empty({batch_frames.size() * sizeof(Frame)}, Device::CPU, DataType::UInt8);
                std::memcpy(slot.frames_cpu.ptr<uint8_t>(), batch_frames.data(),
                            batch_frames.size() * sizeof(Frame));
                slot.frames_gpu = slot.frames_cpu.to(Device::CUDA, stream);
                home_cuda(slot.frames_gpu, stream);
                integrate_batch_kernel<<<unsigned(brick_count), 256, 0, stream>>>(
                    reinterpret_cast<const Frame*>(slot.frames_gpu.data_ptr()), int(batch_frames.size()),
                    origin, base_voxel, base_trunc, max_dist, brick_count,
                    reinterpret_cast<const int4*>(locations_gpu.data_ptr()),
                    tsdf_gpu.ptr<float>(), weight_gpu.ptr<float>(), reinterpret_cast<uint16_t*>(obs_gpu.data_ptr()),
                    carve_obs_gpu.ptr<uint8_t>(),
                    reinterpret_cast<float3*>(normal_sum_gpu.data_ptr()),
                    reinterpret_cast<float3*>(color_sum_gpu.data_ptr()),
                    color_w_gpu.ptr<float>());
                check(cudaGetLastError());
                slot.record(stream);
            }
            for (auto& s : upload_slots)
                s.wait_and_clear();
            if (stop.stop_requested())
                return false;
            const auto t_after_integ = std::chrono::steady_clock::now();

            // Pass 3a: Mark all candidate zero-crossings independently across levels.
            const unsigned voxel_blocks = unsigned((total_voxels + 255) / 256);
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
            auto extracted_levels = Tensor::empty({size_t(extracted)}, Device::CUDA, DataType::UInt8);
            home_cuda(points, stream);
            home_cuda(normals, stream);
            home_cuda(colors, stream);
            home_cuda(extracted_voxels, stream);
            home_cuda(extracted_levels, stream);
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
                extracted_voxels.ptr<int>(), extracted_levels.ptr<uint8_t>());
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
            const auto t_after_extract = std::chrono::steady_clock::now();

            // Pass 4: Exact FP32, zero-compression, order-independent per-source visibility filter
            // matching initial fusion's source-relative far-field see-through and wide-parallax rules.
            Tensor tsdf_keep_offsets;
            int kept_tsdf = extracted;
            if (any_non_monocular && next_physical_image >= 3 && !stop.stop_requested()) {
                const int bit_words = (next_physical_image + 31) / 32;
                const size_t bytes_per_point = size_t(bit_words) * 6 * sizeof(uint32_t);
                size_t pass4_free = 0, pass4_total = 0;
                size_t pass4_budget = 256ull << 20;
                if (cudaMemGetInfo(&pass4_free, &pass4_total) == cudaSuccess && pass4_free > 0)
                    pass4_budget = std::min<size_t>(256ull << 20, pass4_free / 3);
                const int max_chunk = std::max(1, extracted);
                const size_t budget_pts = std::max<size_t>(1, pass4_budget / std::max<size_t>(1, bytes_per_point));
                const int point_chunk = std::clamp<int>(
                    static_cast<int>(std::min<size_t>(budget_pts, static_cast<size_t>(max_chunk))),
                    1, max_chunk);

                auto sup_bits_gpu = Tensor::empty({size_t(point_chunk) * size_t(bit_words)}, Device::CUDA, DataType::Int32);
                auto sup_mvs_bits_gpu = Tensor::empty({size_t(point_chunk) * size_t(bit_words)}, Device::CUDA, DataType::Int32);
                auto sup_far_bits_gpu = Tensor::empty({size_t(point_chunk) * size_t(bit_words)}, Device::CUDA, DataType::Int32);
                auto see08_bits_gpu = Tensor::empty({size_t(point_chunk) * size_t(bit_words)}, Device::CUDA, DataType::Int32);
                auto see10_bits_gpu = Tensor::empty({size_t(point_chunk) * size_t(bit_words)}, Device::CUDA, DataType::Int32);
                auto wide_past_bits_gpu = Tensor::empty({size_t(point_chunk) * size_t(bit_words)}, Device::CUDA, DataType::Int32);
                auto phys_centers_cpu =
                    Tensor::empty({physical_centers.size() * sizeof(float3)}, Device::CPU, DataType::UInt8);
                std::memcpy(phys_centers_cpu.ptr<uint8_t>(), physical_centers.data(),
                            physical_centers.size() * sizeof(float3));
                auto phys_centers_gpu = phys_centers_cpu.to(Device::CUDA, stream);
                tsdf_keep_offsets = Tensor::zeros({size_t(extracted) + 1}, Device::CUDA, DataType::Int32);
                home_cuda(sup_bits_gpu, stream);
                home_cuda(sup_mvs_bits_gpu, stream);
                home_cuda(sup_far_bits_gpu, stream);
                home_cuda(see08_bits_gpu, stream);
                home_cuda(see10_bits_gpu, stream);
                home_cuda(wide_past_bits_gpu, stream);
                home_cuda(phys_centers_gpu, stream);
                home_cuda(tsdf_keep_offsets, stream);

                struct VisRecord {
                    bool valid = false;
                    size_t input_idx = 0;
                    float median_depth = -1.0f;
                    Tensor depth;
                    Tensor conf;
                };
                for (int pt_begin = 0; pt_begin < extracted && !stop.stop_requested(); pt_begin += point_chunk) {
                    const int chunk_count = std::min(point_chunk, extracted - pt_begin);
                    const size_t chunk_bit_bytes = size_t(chunk_count) * size_t(bit_words) * sizeof(uint32_t);
                    check(cudaMemsetAsync(sup_bits_gpu.data_ptr(), 0, chunk_bit_bytes, stream));
                    check(cudaMemsetAsync(sup_mvs_bits_gpu.data_ptr(), 0, chunk_bit_bytes, stream));
                    check(cudaMemsetAsync(sup_far_bits_gpu.data_ptr(), 0, chunk_bit_bytes, stream));
                    check(cudaMemsetAsync(see08_bits_gpu.data_ptr(), 0, chunk_bit_bytes, stream));
                    check(cudaMemsetAsync(see10_bits_gpu.data_ptr(), 0, chunk_bit_bytes, stream));
                    check(cudaMemsetAsync(wide_past_bits_gpu.data_ptr(), 0, chunk_bit_bytes, stream));
                    const unsigned pt_blocks = unsigned((chunk_count + 255) / 256);
                    const float3* chunk_pts = reinterpret_cast<const float3*>(points.data_ptr()) + pt_begin;
                    const float3* chunk_nrms = reinterpret_cast<const float3*>(normals.data_ptr()) + pt_begin;

                    for (size_t bi = 0; bi < phys_batches.size() && !stop.stop_requested(); ++bi) {
                        const auto [batch_begin, batch_end] = phys_batches[bi];
                        const size_t n = batch_end - batch_begin;
                        std::vector<VisRecord> recs(n);
                        parallel_for_index(n, cpu_threads, [&](const size_t k) {
                            const size_t i = ordered_inputs[batch_begin + k];
                            const auto& in = inputs[i];
                            if (in.monocular)
                                return;
                            auto depth_cpu = carve_cpu_depth(in);
                            if (!depth_cpu.is_valid())
                                return;
                            recs[k].valid = true;
                            recs[k].input_idx = i;
                            recs[k].median_depth = view_median_depths[i] >= 0.0f
                                                       ? view_median_depths[i]
                                                       : compute_view_median_depth(depth_cpu);
                            recs[k].depth = std::move(depth_cpu);
                            const size_t pixels = size_t(in.width) * size_t(in.height);
                            if (in.confidence.is_valid() && in.confidence.dtype() == DataType::Float32 &&
                                in.confidence.numel() == pixels) {
                                recs[k].conf = in.confidence.device() == Device::CPU ? in.confidence.contiguous()
                                                                                     : in.confidence.cpu().contiguous();
                            }
                        });

                        auto& slot = upload_slots[bi % upload_slots.size()];
                        slot.wait_and_clear();
                        std::vector<Frame> batch_frames;
                        batch_frames.reserve(n);
                        slot.uploads.reserve(n * 2);
                        slot.cpu_keep.reserve(n * 2);
                        for (auto& rec : recs) {
                            if (!rec.valid)
                                continue;
                            const size_t i = rec.input_idx;
                            const auto& in = inputs[i];
                            if (view_median_depths[i] < 0.0f)
                                view_median_depths[i] = rec.median_depth;
                            Frame f{};
                            fill_frame_meta(f, in);
                            f.physical_image = physical_ids[i];
                            f.median_depth = rec.median_depth;
                            slot.cpu_keep.push_back(std::move(rec.depth));
                            slot.uploads.push_back(slot.cpu_keep.back().to(Device::CUDA, stream));
                            home_cuda(slot.uploads.back(), stream);
                            f.depth = slot.uploads.back().ptr<float>();
                            if (rec.conf.is_valid()) {
                                slot.cpu_keep.push_back(std::move(rec.conf));
                                slot.uploads.push_back(slot.cpu_keep.back().to(Device::CUDA, stream));
                                home_cuda(slot.uploads.back(), stream);
                                f.confidence = slot.uploads.back().ptr<float>();
                            }
                            batch_frames.push_back(f);
                        }
                        if (batch_frames.empty())
                            continue;
                        slot.frames_cpu = Tensor::empty({batch_frames.size() * sizeof(Frame)}, Device::CPU, DataType::UInt8);
                        std::memcpy(slot.frames_cpu.ptr<uint8_t>(), batch_frames.data(),
                                    batch_frames.size() * sizeof(Frame));
                        slot.frames_gpu = slot.frames_cpu.to(Device::CUDA, stream);
                        home_cuda(slot.frames_gpu, stream);
                        tsdf_visibility_collect_kernel<<<pt_blocks, 256, 0, stream>>>(
                            chunk_pts, chunk_nrms, chunk_count,
                            reinterpret_cast<const Frame*>(slot.frames_gpu.data_ptr()),
                            int(batch_frames.size()), base_voxel, max_dist, bit_words,
                            reinterpret_cast<uint32_t*>(sup_bits_gpu.data_ptr()),
                            reinterpret_cast<uint32_t*>(sup_mvs_bits_gpu.data_ptr()),
                            reinterpret_cast<uint32_t*>(sup_far_bits_gpu.data_ptr()),
                            reinterpret_cast<uint32_t*>(see08_bits_gpu.data_ptr()),
                            reinterpret_cast<uint32_t*>(see10_bits_gpu.data_ptr()),
                            reinterpret_cast<uint32_t*>(wide_past_bits_gpu.data_ptr()));
                        check(cudaGetLastError());
                        slot.record(stream);
                    }
                    for (auto& s : upload_slots)
                        s.wait_and_clear();
                    if (stop.stop_requested())
                        return false;

                    build_tsdf_keep_kernel<<<pt_blocks, 256, 0, stream>>>(
                        chunk_pts, reinterpret_cast<const float3*>(phys_centers_gpu.data_ptr()),
                        chunk_count, bit_words,
                        reinterpret_cast<const uint32_t*>(sup_bits_gpu.data_ptr()),
                        reinterpret_cast<const uint32_t*>(sup_mvs_bits_gpu.data_ptr()),
                        reinterpret_cast<const uint32_t*>(sup_far_bits_gpu.data_ptr()),
                        reinterpret_cast<const uint32_t*>(see08_bits_gpu.data_ptr()),
                        reinterpret_cast<const uint32_t*>(see10_bits_gpu.data_ptr()),
                        reinterpret_cast<const uint32_t*>(wide_past_bits_gpu.data_ptr()),
                        tsdf_keep_offsets.ptr<int>() + pt_begin);
                    check(cudaGetLastError());
                }
                auto kp_ptr = thrust::device_pointer_cast(tsdf_keep_offsets.ptr<int>());
                thrust::exclusive_scan(thrust::cuda::par.on(stream), kp_ptr, kp_ptr + extracted + 1, kp_ptr);
                check(cudaMemcpyAsync(&kept_tsdf, tsdf_keep_offsets.ptr<int>() + extracted,
                                      sizeof(int), cudaMemcpyDeviceToHost, stream));
                check(cudaStreamSynchronize(stream));
            }
            const auto t_after_vis = std::chrono::steady_clock::now();

            if (kept_tsdf < 64 || stop.stop_requested())
                return false;

            // Count surviving extracted points per adaptive level and preserve existing validated
            // points outside surviving 3x3x3 voxel neighborhoods and outside carved free space.
            auto level_counts_gpu = Tensor::zeros({size_t(kMaxAdaptiveLevels) * sizeof(unsigned long long)},
                                                  Device::CUDA, DataType::UInt8);
            home_cuda(level_counts_gpu, stream);
            Tensor existing_offsets_gpu;
            int preserved_existing = 0;
            if (existing_count > 0) {
                const size_t bit_words = (total_voxels + 31) / 32;
                auto surviving_bits = Tensor::zeros({bit_words}, Device::CUDA, DataType::Int32);
                home_cuda(surviving_bits, stream);
                mark_surviving_voxels_kernel<<<unsigned((extracted + 255) / 256), 256, 0, stream>>>(
                    extracted_voxels.ptr<int>(), extracted_levels.ptr<uint8_t>(),
                    tsdf_keep_offsets.is_valid() ? tsdf_keep_offsets.ptr<int>() : nullptr,
                    extracted, reinterpret_cast<uint32_t*>(surviving_bits.data_ptr()),
                    reinterpret_cast<unsigned long long*>(level_counts_gpu.data_ptr()));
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
            } else {
                mark_surviving_voxels_kernel<<<unsigned((extracted + 255) / 256), 256, 0, stream>>>(
                    extracted_voxels.ptr<int>(), extracted_levels.ptr<uint8_t>(),
                    tsdf_keep_offsets.is_valid() ? tsdf_keep_offsets.ptr<int>() : nullptr,
                    extracted, nullptr,
                    reinterpret_cast<unsigned long long*>(level_counts_gpu.data_ptr()));
                check(cudaGetLastError());
            }
            std::array<unsigned long long, kMaxAdaptiveLevels> level_counts_host{};
            check(cudaMemcpyAsync(level_counts_host.data(), level_counts_gpu.data_ptr(),
                                  sizeof(level_counts_host), cudaMemcpyDeviceToHost, stream));
            check(cudaStreamSynchronize(stream));
            extracted_voxels = {};
            extracted_levels = {};
            level_counts_gpu = {};
            existing_carved_empty = {};
            table_keys = {};
            table_slots = {};

            const int final_count = kept_tsdf + preserved_existing;
            if (stop.stop_requested())
                return false;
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
                if (stop.stop_requested())
                    return false;
                result.points = std::move(final_points);
                result.normals = std::move(final_normals);
                result.colors = std::move(final_colors);
            }
            const auto t_end = std::chrono::steady_clock::now();
            result.voxel_size = base_voxel;
            result.output_count = final_count;
            result.surface_consolidation.enabled = true;
            result.surface_consolidation.points = final_count;
            result.surface_consolidation.carving_views = eligible_views.size();
            for (int lvl = 0; lvl < kMaxAdaptiveLevels; ++lvl)
                result.surface_consolidation.tsdf_level_points[size_t(lvl)] =
                    static_cast<size_t>(level_counts_host[size_t(lvl)]);
            LOG_DEBUG(
                "TSDF surface: %d bricks (vs=%.4fm, %zu views, %d phys, slots=%zu) -> %d extracted / %d kept + %d preserved = %d pts "
                "[probe=%.1fms alloc=%.1fms sort=%.1fms integ=%.1fms extract=%.1fms vis=%.1fms preserve=%.1fms total=%.1fms]",
                brick_count, base_voxel, eligible_views.size(), next_physical_image, upload_slots_count,
                extracted, kept_tsdf, preserved_existing, final_count,
                elapsed_ms(t_start, t_after_probe), elapsed_ms(t_alloc_start, t_after_alloc),
                elapsed_ms(t_after_alloc, t_after_sort), elapsed_ms(t_after_sort, t_after_integ),
                elapsed_ms(t_after_integ, t_after_extract), elapsed_ms(t_after_extract, t_after_vis),
                elapsed_ms(t_after_vis, t_end), elapsed_ms(t_start, t_end));
            return true;
        } catch (const std::exception& error) {
            if (!is_allocation_exception(error))
                throw;
            (void)cudaGetLastError();
            core::Tensor::trim_memory_pool();
            if (oom_try + 1 < 3 && !stop.stop_requested()) {
                if (upload_slots_count > 1) {
                    upload_slots_count = 1;
                    LOG_WARN("TSDF allocation failed (%s); retrying with single upload slot (max_bricks=%d, voxel=%.4f)",
                             error.what(), max_bricks, base_voxel);
                    continue;
                }
                if (max_bricks > kMinBricks || slot_byte_cap > max_phys_group_bytes) {
                    max_bricks = std::max(kMinBricks, max_bricks / 2);
                    slot_byte_cap = std::max(max_phys_group_bytes, slot_byte_cap / 2);
                    base_voxel *= 1.35f;
                    LOG_WARN("TSDF allocation failed (%s); retrying at max_bricks=%d, voxel=%.4f",
                             error.what(), max_bricks, base_voxel);
                    continue;
                }
            }
            LOG_WARN("TSDF surface skipped after allocation failure (%s); retaining initial fused surface",
                     error.what());
            return false;
        }
    }
    return false;
}
