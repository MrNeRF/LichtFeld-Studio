
// ===========================================================================
// Collision voxelization kernels, ported 1:1 from src/core/cuda/collision_voxelization.cu.
// Runs on the Metal 4 compute queue alongside kernels.metal and export.metal.

constant uint kCollisionMaxRegions = 1048576u;
constant ulong kCollisionBrickKeyMask = (1UL << 57) - 1UL;

struct CollisionBrickMetal {
    ulong morton;
    ulong mask;
};

struct CollisionGaussianMetal {
    float center[3];
    float opacity;
    float inverse[9];
    float extent[3];
    int min[3];
    int max[3];
};

struct CollisionBvhNodeMetal {
    float min[3];
    float max[3];
    uint left;
    uint right;
    uint begin;
    uint count;
};

struct CollisionRegionMetal {
    int x;
    int y;
    int z;
};

struct CollisionGridMetal {
    float origin[3];
    float size;
    int dims[3];
    float cutoff_ge;
    float cutoff_hi;
    float cutoff_lo;
};

// Error-free TwoSum (requires #pragma METAL fp contract(off) + safe math).
static float2 collision_df64_add(float2 a, float b) {
    const float s = a.x + b;
    const float v = s - a.x;
    const float e = (a.x - (s - v)) + (b - v);
    const float lo = a.y + e;
    const float hi = s + lo;
    return float2(hi, lo - (hi - s));
}

static bool collision_df64_lt(float2 a, float2 b) {
    return a.x < b.x || (a.x == b.x && a.y < b.y);
}

static bool collision_df64_ge(float2 a, float2 b) {
    return a.x > b.x || (a.x == b.x && a.y >= b.y);
}

static ulong collision_morton_encode(uint x, uint y, uint z) {
    return morton_spread(x) | (morton_spread(y) << 1) | (morton_spread(z) << 2);
}

static uint collision_morton_coordinate(float position, float low, float multiplier) {
    constexpr uint axis_max = (1u << 21) - 1u;
    const float normalized = (position - low) * multiplier;
    return normalized <= 0.0f ? 0u : normalized >= float(axis_max) ? axis_max : uint(normalized);
}

static int collision_region_comp(CollisionRegionMetal p, int a) {
    return a == 0 ? p.x : (a == 1 ? p.y : p.z);
}

static bool collision_overlaps(CollisionBvhNodeMetal node, CollisionRegionMetal p, int n, CollisionGridMetal grid) {
    for (int a = 0; a < 3; ++a) {
        const float pa = float(collision_region_comp(p, a));
        if (node.min[a] >= grid.origin[a] + (pa + float(n)) * grid.size ||
            node.max[a] <= grid.origin[a] + pa * grid.size) {
            return false;
        }
    }
    return true;
}

// Conservative region proofs matching CUDA collision_voxelization.cu:
// - solid=false: upper bound on max density anywhere in region (prunes empty subtrees)
// - solid=true:  lower bound on min density across region (collapses uniform solid subtrees)
template <bool solid>
static bool collision_region_bound(CollisionRegionMetal p, int n, CollisionGridMetal grid,
                                   device const CollisionGaussianMetal* gs, uint gs_count,
                                   device const CollisionBvhNodeMetal* nodes) {
    if (solid) {
        for (int a = 0; a < 3; ++a) {
            if (collision_region_comp(p, a) + n > grid.dims[a])
                return false;
        }
    }
    uint stack[32];
    int top = 0;
    stack[top++] = 0u;
    float density = 0.0f;
    const float minimum_support = (float(n) * grid.size * 0.5f) * 0.99999f;
    const float solid_threshold = grid.cutoff_hi * 1.001f + 1e-5f;
    while (top > 0) {
        const CollisionBvhNodeMetal node = nodes[stack[--top]];
        if (!collision_overlaps(node, p, n, grid))
            continue;
        if (solid) {
            if (as_type<float>(node.count != 0u ? node.left : node.begin) < minimum_support)
                continue;
        }
        if (node.count == 0u) {
            stack[top++] = node.left;
            stack[top++] = node.right;
            continue;
        }
        const uint row_end = min(gs_count, node.begin + node.count);
        for (uint i = node.begin; i < row_end; ++i) {
            const CollisionGaussianMetal g = gs[i];
            if (g.opacity <= 0.0f)
                continue;
            float d[3];
            float h[3];
            bool supported = true;
            for (int a = 0; a < 3; ++a) {
                if (solid) {
                    const float middle = grid.origin[a] + (float(collision_region_comp(p, a)) + float(n) * 0.5f) * grid.size;
                    d[a] = middle - g.center[a];
                    h[a] = float(n) * grid.size * 0.5f +
                           (fabs(middle) + fabs(grid.origin[a]) + fabs(g.center[a]) + 1.0f) * 2e-6f;
                    supported = supported && (fabs(d[a]) + h[a] <= g.extent[a]);
                } else {
                    const int low = collision_region_comp(p, a);
                    const int high = min(low + n, grid.dims[a]);
                    supported = supported && (low < g.max[a] && high > g.min[a]);
                    const float middle = grid.origin[a] + (float(low) + float(high)) * (grid.size * 0.5f);
                    d[a] = middle - g.center[a];
                    h[a] = float(high - low) * grid.size * 0.5f +
                           (fabs(middle) + fabs(grid.origin[a]) + fabs(g.center[a]) + 1.0f) * 1e-6f;
                }
            }
            if (!supported)
                continue;
            float distance = 0.0f;
            for (int a = 0; a < 3; ++a) {
                const float q = g.inverse[a] * d[0] + g.inverse[a + 3] * d[1] + g.inverse[a + 6] * d[2];
                const float r = fabs(g.inverse[a]) * h[0] + fabs(g.inverse[a + 3]) * h[1] + fabs(g.inverse[a + 6]) * h[2];
                const float axis_distance = solid
                                                ? fabs(q) + r + (fabs(q) + r + 1.0f) * 2e-6f
                                                : fmax(fabs(q) - (r + fabs(q) * 1e-6f), 0.0f);
                distance += axis_distance * axis_distance;
            }
            if (solid) {
                // Conservative downward reserve; failed proofs fall back to exact brick evaluation.
                const float term = g.opacity * exp(-0.5f * distance) * 0.99998f;
                const float next = density + term;
                density = next > 0.0f ? as_type<float>(as_type<uint>(next) - 1u) : 0.0f;
                if (density > solid_threshold)
                    return true;
            } else {
                density += g.opacity * exp(-0.5f * distance) + 1e-6f;
                if (density >= grid.cutoff_ge)
                    return true;
            }
        }
    }
    return false;
}

// ---------------------------------------------------------------------------
// 1. collision_prepare

struct CollisionPrepareParams {
    device const float* means;
    device const float* scales;
    device const float* rotations;
    device const float* opacity;
    device const uchar* deleted;
    device CollisionGaussianMetal* output;
    device float* metrics;
    device atomic_uint* errors;
    float transform[16]; // column-major mat4
    uint count;
    uint has_deleted;
};

kernel void collision_prepare(constant CollisionPrepareParams& p [[buffer(0)]],
                              uint row [[thread_position_in_grid]]) {
    if (row >= p.count)
        return;

    CollisionGaussianMetal g{};
    if (p.has_deleted != 0u && p.deleted[row] != 0u) {
        p.output[row] = g;
        p.metrics[3u * row + 0u] = NAN;
        p.metrics[3u * row + 1u] = NAN;
        p.metrics[3u * row + 2u] = NAN;
        return;
    }

    const float qw = p.rotations[4u * row + 0u];
    const float qx = p.rotations[4u * row + 1u];
    const float qy = p.rotations[4u * row + 2u];
    const float qz = p.rotations[4u * row + 3u];
    const float qdot = qw * qw + qx * qx + qy * qy + qz * qz;

    // Exact GLM mat3_cast(quat(w, x, y, z)) columns.
    const float qxx = qx * qx;
    const float qyy = qy * qy;
    const float qzz = qz * qz;
    const float qxz = qx * qz;
    const float qxy = qx * qy;
    const float qyz = qy * qz;
    const float qwx = qw * qx;
    const float qwy = qw * qy;
    const float qwz = qw * qz;

    const float3 r0(1.0f - 2.0f * (qyy + qzz), 2.0f * (qxy + qwz), 2.0f * (qxz - qwy));
    const float3 r1(2.0f * (qxy - qwz), 1.0f - 2.0f * (qxx + qzz), 2.0f * (qyz + qwx));
    const float3 r2(2.0f * (qxz + qwy), 2.0f * (qyz - qwx), 1.0f - 2.0f * (qxx + qyy));

    const float3 t0(p.transform[0], p.transform[1], p.transform[2]);
    const float3 t1(p.transform[4], p.transform[5], p.transform[6]);
    const float3 t2(p.transform[8], p.transform[9], p.transform[10]);
    const float3 t3(p.transform[12], p.transform[13], p.transform[14]);

    const float s0 = p.scales[3u * row + 0u];
    const float s1 = p.scales[3u * row + 1u];
    const float s2 = p.scales[3u * row + 2u];

    const float3 a0 = (t0 * r0.x + t1 * r0.y + t2 * r0.z) * s0;
    const float3 a1 = (t0 * r1.x + t1 * r1.y + t2 * r1.z) * s1;
    const float3 a2 = (t0 * r2.x + t1 * r2.y + t2 * r2.z) * s2;

    const float mx = p.means[3u * row + 0u];
    const float my = p.means[3u * row + 1u];
    const float mz = p.means[3u * row + 2u];
    const float3 center = t0 * mx + t1 * my + t2 * mz + t3;

    const float op = p.opacity[row];
    g.center[0] = center.x;
    g.center[1] = center.y;
    g.center[2] = center.z;
    g.extent[0] = 3.0f * length(float3(a0.x, a1.x, a2.x));
    g.extent[1] = 3.0f * length(float3(a0.y, a1.y, a2.y));
    g.extent[2] = 3.0f * length(float3(a0.z, a1.z, a2.z));

    bool nonfinite = !isfinite(op) || !isfinite(qdot) || qdot <= 0.0f;
    const float sc[3] = {s0, s1, s2};
    for (int a = 0; a < 3; ++a) {
        if (!isfinite(g.center[a]) || !isfinite(g.extent[a]) || !isfinite(sc[a]) || sc[a] <= 0.0f) {
            nonfinite = true;
        }
    }

    // Column-normalized cofactor inversion preserves full float32 precision on razor-thin splats
    // without float64 arithmetic or cross-product underflow.
    const float l0 = length(a0);
    const float l1 = length(a1);
    const float l2 = length(a2);
    bool valid = !nonfinite && op > 0.0f && l0 > 0.0f && l1 > 0.0f && l2 > 0.0f &&
                 isfinite(l0) && isfinite(l1) && isfinite(l2);

    float log_area = NAN;
    float log_thick = NAN;
    float log_vol = NAN;

    if (valid) {
        const float3 u0 = a0 / l0;
        const float3 u1 = a1 / l1;
        const float3 u2 = a2 / l2;
        const float3 c0 = cross(u1, u2);
        const float3 c1 = cross(u2, u0);
        const float3 c2 = cross(u0, u1);
        const float det_u = dot(u0, c0);
        const float a01 = length(c2);
        const float a02 = length(c1);
        const float a12 = length(c0);
        if (fabs(det_u) > 0.0f && (a01 > 0.0f || a02 > 0.0f || a12 > 0.0f)) {
            const float3 inv0 = c0 / (det_u * l0);
            const float3 inv1 = c1 / (det_u * l1);
            const float3 inv2 = c2 / (det_u * l2);
            // Column-major storage matching glm::mat3(inverse): inverse[col * 3 + row].
            g.inverse[0] = inv0.x; g.inverse[3] = inv0.y; g.inverse[6] = inv0.z;
            g.inverse[1] = inv1.x; g.inverse[4] = inv1.y; g.inverse[7] = inv1.z;
            g.inverse[2] = inv2.x; g.inverse[5] = inv2.y; g.inverse[8] = inv2.z;
            for (int a = 0; a < 9; ++a) {
                if (!isfinite(g.inverse[a])) {
                    nonfinite = true;
                    valid = false;
                }
            }
            if (valid) {
                const float ll0 = log(l0);
                const float ll1 = log(l1);
                const float ll2 = log(l2);
                float max_la = -INFINITY;
                if (a01 > 0.0f) max_la = fmax(max_la, log(a01) + ll0 + ll1);
                if (a02 > 0.0f) max_la = fmax(max_la, log(a02) + ll0 + ll2);
                if (a12 > 0.0f) max_la = fmax(max_la, log(a12) + ll1 + ll2);
                const float log_det = log(fabs(det_u)) + ll0 + ll1 + ll2;
                log_area = max_la;
                log_thick = log_det - max_la;
                log_vol = log_det / 3.0f;
            }
        } else {
            valid = false;
        }
    }

    if (nonfinite) {
        atomic_store_explicit(p.errors, 1u, memory_order_relaxed);
        valid = false;
    }
    if (!valid) {
        for (int a = 0; a < 9; ++a)
            g.inverse[a] = 0.0f;
    }

    g.opacity = valid ? op : 0.0f;
    p.output[row] = g;
    p.metrics[3u * row + 0u] = valid ? log_area : NAN;
    p.metrics[3u * row + 1u] = valid ? log_thick : NAN;
    p.metrics[3u * row + 2u] = valid ? log_vol : NAN;
}

// ---------------------------------------------------------------------------
// 2. collision_filter

struct CollisionFilterParams {
    device CollisionGaussianMetal* gs;
    device float* metrics;
    device float* bounds;
    uint n;
    float area_limit;
    float thickness;
    float volume;
    float thin_guard;
};

kernel void collision_filter(constant CollisionFilterParams& p [[buffer(0)]],
                             uint i [[thread_position_in_grid]]) {
    if (i >= p.n)
        return;
    CollisionGaussianMetal g = p.gs[i];
    const float m0 = p.metrics[3u * i + 0u];
    const float m1 = p.metrics[3u * i + 1u];
    const float m2 = p.metrics[3u * i + 2u];
    if (m0 > p.area_limit || m1 > p.thickness || (m2 > p.volume && m1 > p.thin_guard))
        g.opacity = 0.0f;
    if (g.opacity == 0.0f)
        p.metrics[3u * i + 0u] = NAN;
    p.gs[i].opacity = g.opacity;
    const ulong n = ulong(p.n);
    for (uint a = 0; a < 3; ++a) {
        p.bounds[ulong(a) * n + i] = g.opacity != 0.0f ? g.center[a] - g.extent[a] : INFINITY;
        p.bounds[ulong(a + 3u) * n + i] = g.opacity != 0.0f ? g.center[a] + g.extent[a] : -INFINITY;
    }
}

// ---------------------------------------------------------------------------
// 3. collision_keys & collision_gather

struct CollisionKeysParams {
    device const CollisionGaussianMetal* gs;
    device ulong* morton;
    device int* order;
    float low[3];
    float mul[3];
    uint n;
    uint padding;
};

kernel void collision_keys(constant CollisionKeysParams& p [[buffer(0)]],
                           uint i [[thread_position_in_grid]]) {
    if (i >= p.n)
        return;
    const CollisionGaussianMetal g = p.gs[i];
    p.morton[i] = g.opacity != 0.0f
                      ? collision_morton_encode(
                            collision_morton_coordinate(g.center[0], p.low[0], p.mul[0]),
                            collision_morton_coordinate(g.center[1], p.low[1], p.mul[1]),
                            collision_morton_coordinate(g.center[2], p.low[2], p.mul[2]))
                      : ~0UL;
    p.order[i] = int(i);
}

struct CollisionGatherParams {
    device const CollisionGaussianMetal* source;
    device CollisionGaussianMetal* dest;
    device const int* order;
    uint n;
    uint padding;
};

kernel void collision_gather(constant CollisionGatherParams& p [[buffer(0)]],
                             uint i [[thread_position_in_grid]]) {
    if (i >= p.n)
        return;
    p.dest[i] = p.source[uint(p.order[i])];
}

// ---------------------------------------------------------------------------
// 4. collision_leaf_bounds & collision_parent_bounds

struct CollisionLeafBoundsParams {
    device const CollisionGaussianMetal* gs;
    device CollisionBvhNodeMetal* nodes;
    uint n;
    uint leaves;
    float cell;
    uint padding;
};

kernel void collision_leaf_bounds(constant CollisionLeafBoundsParams& p [[buffer(0)]],
                                  uint i [[thread_position_in_grid]]) {
    if (i >= p.leaves)
        return;
    CollisionBvhNodeMetal node{};
    node.begin = i * 8u;
    const uint row_end = min(p.n, node.begin + 8u);
    node.count = max(1u, row_end > node.begin ? row_end - node.begin : 0u);
    float support = 0.0f;
    for (int a = 0; a < 3; ++a) {
        node.min[a] = INFINITY;
        node.max[a] = -INFINITY;
    }
    for (uint row = node.begin; row < row_end; ++row) {
        const CollisionGaussianMetal g = p.gs[row];
        if (g.opacity == 0.0f)
            continue;
        support = fmax(support, fmin(g.extent[0], fmin(g.extent[1], g.extent[2])));
        for (int a = 0; a < 3; ++a) {
            node.min[a] = fmin(node.min[a], g.center[a] - g.extent[a] - p.cell * 0.5f);
            node.max[a] = fmax(node.max[a], g.center[a] + g.extent[a] + p.cell * 0.5f);
        }
    }
    node.left = as_type<uint>(support);
    p.nodes[p.leaves - 1u + i] = node;
}

struct CollisionParentBoundsParams {
    device CollisionBvhNodeMetal* nodes;
    uint first;
    uint padding;
};

kernel void collision_parent_bounds(constant CollisionParentBoundsParams& p [[buffer(0)]],
                                    uint row [[thread_position_in_grid]]) {
    if (row >= p.first)
        return;
    const uint index = p.first - 1u + row;
    const CollisionBvhNodeMetal a = p.nodes[2u * index + 1u];
    const CollisionBvhNodeMetal b = p.nodes[2u * index + 2u];
    CollisionBvhNodeMetal node{};
    node.left = 2u * index + 1u;
    node.right = 2u * index + 2u;
    node.count = 0u;
    const float sup_a = as_type<float>(a.count != 0u ? a.left : a.begin);
    const float sup_b = as_type<float>(b.count != 0u ? b.left : b.begin);
    node.begin = as_type<uint>(fmax(sup_a, sup_b));
    for (int axis = 0; axis < 3; ++axis) {
        node.min[axis] = fmin(a.min[axis], b.min[axis]);
        node.max[axis] = fmax(a.max[axis], b.max[axis]);
    }
    p.nodes[index] = node;
}

// ---------------------------------------------------------------------------
// 5. collision_eligible

struct CollisionEligibleParams {
    device const CollisionGaussianMetal* gs;
    device const CollisionBvhNodeMetal* nodes;
    device uchar* keep;
    uint n;
    float cutoff_ge;
    float cutoff_hi;
    float cutoff_lo;
    float cell;
};

kernel void collision_eligible(constant CollisionEligibleParams& p [[buffer(0)]],
                               uint i [[thread_position_in_grid]]) {
    if (i >= p.n)
        return;
    const CollisionGaussianMetal g = p.gs[i];
    if (g.opacity > 0.0f && g.opacity >= p.cutoff_ge) {
        p.keep[i] = 1u;
        return;
    }
    const float2 cutoff(p.cutoff_hi, p.cutoff_lo);
    float2 upper(0.0f, 0.0f);
    uint visited = 0u;
    uint contributors = 0u;
    uint stack[32];
    int top = 1;
    stack[0] = 0u;
    while (g.opacity > 0.0f && top > 0 && collision_df64_lt(upper, cutoff)) {
        if (++visited > 256u) {
            p.keep[i] = 1u;
            return;
        }
        const CollisionBvhNodeMetal node = p.nodes[stack[--top]];
        bool overlap = true;
        for (int a = 0; a < 3; ++a) {
            overlap = overlap && (node.min[a] < g.center[a] + g.extent[a] + p.cell * 0.5f &&
                                  node.max[a] > g.center[a] - g.extent[a] - p.cell * 0.5f);
        }
        if (!overlap)
            continue;
        if (node.count == 0u) {
            stack[top++] = node.left;
            stack[top++] = node.right;
            continue;
        }
        const uint row_end = min(p.n, node.begin + node.count);
        for (uint j = node.begin; j < row_end; ++j) {
            const CollisionGaussianMetal gj = p.gs[j];
            bool hit = true;
            for (int a = 0; a < 3; ++a) {
                hit = hit && (fabs(gj.center[a] - g.center[a]) <= gj.extent[a] + g.extent[a] + p.cell * 1.00001f);
            }
            if (hit) {
                upper = collision_df64_add(upper, gj.opacity);
                ++contributors;
            }
        }
    }
    // Bound positive float summation error independently of traversal order.
    const float err_pad = upper.x * (2.0f * float(contributors) * FLT_EPSILON);
    const float2 upper_padded = collision_df64_add(upper, err_pad);
    p.keep[i] = (g.opacity > 0.0f && collision_df64_ge(upper_padded, cutoff)) ? 1u : 0u;
}

// ---------------------------------------------------------------------------
// 6. collision_grid_indices

struct CollisionGridIndicesParams {
    device CollisionGaussianMetal* gs;
    device float* bounds;
    device const uchar* keep;
    CollisionGridMetal grid;
    uint n;
    uint has_keep;
};

kernel void collision_grid_indices(constant CollisionGridIndicesParams& p [[buffer(0)]],
                                   uint i [[thread_position_in_grid]]) {
    if (i >= p.n)
        return;
    CollisionGaussianMetal g = p.gs[i];
    if (p.has_keep != 0u && p.keep[i] == 0u)
        g.opacity = 0.0f;
    const ulong n = ulong(p.n);
    for (int a = 0; a < 3; ++a) {
        p.bounds[ulong(a) * n + i] = g.opacity != 0.0f ? g.center[a] - g.extent[a] : INFINITY;
        p.bounds[ulong(a + 3) * n + i] = g.opacity != 0.0f ? g.center[a] + g.extent[a] : -INFINITY;
        if (p.has_keep == 0u) {
            g.min[a] = g.opacity != 0.0f
                           ? int(fmax(0.0f, floor((g.center[a] - g.extent[a] - p.grid.origin[a]) / p.grid.size - 0.5f)))
                           : 0;
            g.max[a] = g.opacity != 0.0f
                           ? int(fmin(float(p.grid.dims[a]),
                                      ceil((g.center[a] + g.extent[a] - p.grid.origin[a]) / p.grid.size + 0.5f)))
                           : 0;
        }
    }
    p.gs[i] = g;
}

// ---------------------------------------------------------------------------
// 7. collision_split_regions

struct CollisionSplitRegionsParams {
    device const CollisionRegionMetal* input;
    device const CollisionGaussianMetal* gs;
    device const CollisionBvhNodeMetal* nodes;
    device CollisionRegionMetal* output;
    device CollisionBrickMetal* solids;
    device atomic_uint* counts; // [0] = output_count, [1] = solid_count
    CollisionGridMetal grid;
    uint offset;
    uint count;
    int size;
    uint gs_count;
};

kernel void collision_split_regions(constant CollisionSplitRegionsParams& p [[buffer(0)]],
                                    uint i [[thread_position_in_grid]]) {
    if (i >= p.count * 8u)
        return;
    const CollisionRegionMetal parent = p.input[p.offset + (i >> 3)];
    const int child = int(i & 7u);
    const int half_size = p.size / 2;
    const CollisionRegionMetal reg{
        parent.x + (child & 1) * half_size,
        parent.y + ((child >> 1) & 1) * half_size,
        parent.z + ((child >> 2) & 1) * half_size};

    if (!collision_region_bound<false>(reg, half_size, p.grid, p.gs, p.gs_count, p.nodes))
        return;

    if (half_size <= 128 && collision_region_bound<true>(reg, half_size, p.grid, p.gs, p.gs_count, p.nodes)) {
        const uint row = atomic_fetch_add_explicit(p.counts + 1, 1u, memory_order_relaxed);
        if (row < kCollisionMaxRegions) {
            uint exponent = 0u;
            for (int edge = half_size; edge > 4; edge /= 2)
                ++exponent;
            p.solids[row] = CollisionBrickMetal{
                collision_morton_encode(uint(reg.x >> 2), uint(reg.y >> 2), uint(reg.z >> 2)) |
                    (ulong(exponent) << 57),
                ~0UL};
        }
        return;
    }

    const uint base = atomic_fetch_add_explicit(p.counts, 1u, memory_order_relaxed);
    if (base < kCollisionMaxRegions)
        p.output[base] = reg;
}

// ---------------------------------------------------------------------------
// 8. collision_evaluate_bricks (64 threads per threadgroup = one 4x4x4 brick)

struct CollisionEvaluateBricksParams {
    device const CollisionRegionMetal* regions;
    device const CollisionGaussianMetal* gs;
    device const CollisionBvhNodeMetal* nodes;
    device CollisionBrickMetal* output;
    device atomic_uint* counts; // [0] = brick_count, [1] = mixed_count
    CollisionGridMetal grid;
    uint offset;
    uint gs_count;
};

kernel void collision_evaluate_bricks(constant CollisionEvaluateBricksParams& p [[buffer(0)]],
                                      uint gid [[threadgroup_position_in_grid]],
                                      uint lane [[thread_position_in_threadgroup]],
                                      uint simd_idx [[simdgroup_index_in_threadgroup]],
                                      uint simds [[simdgroups_per_threadgroup]]) {
    const CollisionRegionMetal tile = p.regions[p.offset + gid];
    const CollisionRegionMetal reg{
        tile.x + int(lane & 3u),
        tile.y + int((lane >> 2) & 3u),
        tile.z + int(lane >> 4)};

    float density = 0.0f;
    bool occupied = false;
    if (reg.x < p.grid.dims[0] && reg.y < p.grid.dims[1] && reg.z < p.grid.dims[2]) {
        const float half_cell = p.grid.size * 0.5f;
        const float cx = fma(float(reg.x) + 0.5f, p.grid.size, p.grid.origin[0]);
        const float cy = fma(float(reg.y) + 0.5f, p.grid.size, p.grid.origin[1]);
        const float cz = fma(float(reg.z) + 0.5f, p.grid.size, p.grid.origin[2]);
        const float lo_x = cx - half_cell, hi_x = cx + half_cell;
        const float lo_y = cy - half_cell, hi_y = cy + half_cell;
        const float lo_z = cz - half_cell, hi_z = cz + half_cell;

        uint stack[32];
        int top = 0;
        stack[top++] = 0u;
        while (top > 0 && !occupied) {
            const CollisionBvhNodeMetal node = p.nodes[stack[--top]];
            if (!collision_overlaps(node, reg, 1, p.grid))
                continue;
            if (node.count == 0u) {
                stack[top++] = node.left;
                stack[top++] = node.right;
                continue;
            }
            const uint row_end = min(p.gs_count, node.begin + node.count);
            for (uint i = node.begin; i < row_end; ++i) {
                const CollisionGaussianMetal g = p.gs[i];
                if (g.opacity <= 0.0f)
                    continue;
                if (fabs(cx - g.center[0]) > g.extent[0] + half_cell ||
                    fabs(cy - g.center[1]) > g.extent[1] + half_cell ||
                    fabs(cz - g.center[2]) > g.extent[2] + half_cell) {
                    continue;
                }
                const float dx = fmin(fmax(g.center[0], lo_x), hi_x) - g.center[0];
                const float dy = fmin(fmax(g.center[1], lo_y), hi_y) - g.center[1];
                const float dz = fmin(fmax(g.center[2], lo_z), hi_z) - g.center[2];
                const float q0 = g.inverse[0] * dx + g.inverse[3] * dy + g.inverse[6] * dz;
                const float q1 = g.inverse[1] * dx + g.inverse[4] * dy + g.inverse[7] * dz;
                const float q2 = g.inverse[2] * dx + g.inverse[5] * dy + g.inverse[8] * dz;
                density += g.opacity * exp(-0.5f * (q0 * q0 + q1 * q1 + q2 * q2));
                if (density > 0.0f && density >= p.grid.cutoff_ge) {
                    occupied = true;
                    break;
                }
            }
        }
    }

    const uint lo_bit = (occupied && lane < 32u) ? (1u << lane) : 0u;
    const uint hi_bit = (occupied && lane >= 32u) ? (1u << (lane - 32u)) : 0u;
    const uint lo_sum = simd_sum(lo_bit);
    const uint hi_sum = simd_sum(hi_bit);
    threadgroup uint shared_lo[8];
    threadgroup uint shared_hi[8];
    if (simd_is_first()) {
        shared_lo[simd_idx] = lo_sum;
        shared_hi[simd_idx] = hi_sum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (lane == 0u) {
        uint m0 = 0u;
        uint m1 = 0u;
        for (uint s = 0u; s < simds; ++s) {
            m0 |= shared_lo[s];
            m1 |= shared_hi[s];
        }
        if ((m0 | m1) != 0u) {
            const uint row = atomic_fetch_add_explicit(p.counts, 1u, memory_order_relaxed);
            if (m0 != 0xffffffffu || m1 != 0xffffffffu)
                atomic_fetch_add_explicit(p.counts + 1, 1u, memory_order_relaxed);
            p.output[row] = CollisionBrickMetal{
                collision_morton_encode(uint(tile.x >> 2), uint(tile.y >> 2), uint(tile.z >> 2)),
                ulong(m0) | (ulong(m1) << 32)};
        }
    }
}

// ---------------------------------------------------------------------------
// 9. Brick sorting helpers (used with export_radix from export.metal)

struct CollisionBrickKeysParams {
    device const CollisionBrickMetal* bricks;
    device ulong* keys;
    device int* order;
    uint n;
    uint padding;
};

kernel void collision_brick_keys(constant CollisionBrickKeysParams& p [[buffer(0)]],
                                 uint i [[thread_position_in_grid]]) {
    if (i >= p.n)
        return;
    p.keys[i] = p.bricks[i].morton & kCollisionBrickKeyMask;
    p.order[i] = int(i);
}

struct CollisionGatherBricksParams {
    device const CollisionBrickMetal* source;
    device CollisionBrickMetal* dest;
    device const int* order;
    uint n;
    uint padding;
};

kernel void collision_gather_bricks(constant CollisionGatherBricksParams& p [[buffer(0)]],
                                    uint i [[thread_position_in_grid]]) {
    if (i >= p.n)
        return;
    p.dest[i] = p.source[uint(p.order[i])];
}
