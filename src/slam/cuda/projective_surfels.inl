// SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
// SPDX-License-Identifier: GPL-3.0-or-later

// One candidate per image stratum. The stored ray parameter is camera Z.
// Projecting along that ray keeps color registered even after depth correction.
struct RaySurfel {
    float3 point, normal, color;
};

__global__ void projective_surfels(const View* views, int src, int stride, int cols,
                                   int count, RaySurfel* output, int* keep) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count)
        return;
    keep[i] = 0;
    const auto& v = views[src];
    // Shift the sampling lattice between views to avoid repeated aliasing.
    const int x = 2 + (i % cols) * stride + src % stride;
    const int y = 2 + (i / cols) * stride + (src / stride) % stride;
    if (x >= v.width - 2 || y >= v.height - 2)
        return;
    const int p = y * v.width + x;
    const float z = v.depth[p];
    if (!(z > 0 && isfinite(z)))
        return;
    const float dx = (x - v.cx) / v.fx, dy = (y - v.cy) / v.fy;
    const float3 ray = rotate(v, make_float3(dx, dy, 1.f));
    const float3 center = read3(v.center);
    const float3 world = add(center, mul(ray, z));
    const float l = v.depth[p - 2], r = v.depth[p + 2];
    const float t = v.depth[p - 2 * v.width], b = v.depth[p + 2 * v.width];
    const float jump = fmaxf(fmaxf(fabsf(l - z), fabsf(r - z)), fmaxf(fabsf(t - z), fabsf(b - z)));
    if (!(jump < .045f * z))
        return;
    const float3 tx = make_float3((r + l) * 2.f / v.fx + (r - l) * dx, (r - l) * dy, r - l);
    const float3 ty = make_float3((b - t) * dx, (b + t) * 2.f / v.fy + (b - t) * dy, b - t);
    const float3 n = rotate(v, cross(ty, tx));
    const float incidence = -dot(n, ray) * rsqrtf(dot(n, n) * dot(ray, ray));
    if (!(incidence > .16f))
        return;

    const float conf = v.confidence ? v.confidence[p] : 0.f;
    const float3 color = make_float3(v.rgb[3 * p], v.rgb[3 * p + 1], v.rgb[3 * p + 2]);
    const float3 from_v = sub(world, center);
    const float from_v_len2 = dot(from_v, from_v);
    float total = conf == 1.f ? 2.f : 1.f;
    float correction = 0;
    int support = 0, parallax_support = 0, free_space = 0, tight = 0;
    for (int k = 0; k < v.count; ++k) {
        const auto& o = views[v.neighbors[k]];
        if (o.physical_image == v.physical_image)
            continue;
        const float3 o_center = read3(o.center);
        const float3 from_o = sub(world, o_center);
        const float3 q = inverse_rotate(o, from_o);
        if (!(q.z > 0))
            continue;
        const int u = __float2int_rn(o.fx * q.x / q.z + o.cx);
        const int w = __float2int_rn(o.fy * q.y / q.z + o.cy);
        if (u < 1 || w < 1 || u >= o.width - 1 || w >= o.height - 1)
            continue;
        const int op = w * o.width + u;
        const float d = o.depth[op];
        if (!(d > 0 && isfinite(d))) {
            if (carve_confirmed_sky(o.sky_mask, o.width, o.height, u, w, 3))
                ++free_space;
            continue;
        }
        const float rel = (d - q.z) / q.z;
        if (rel > .06f) {
            ++free_space;
            continue;
        }
        if (rel < -.06f)
            continue; // occluded
        const float slope = inverse_rotate(o, ray).z;
        if (slope < .35f)
            continue;
        const float denom = from_v_len2 * dot(from_o, from_o);
        const float parallax_cos = (denom > 1e-12f && isfinite(denom)) ? (dot(from_v, from_o) * rsqrtf(denom)) : 1.f;
        const bool has_parallax = parallax_cos < 0.99975f; // >= ~1.28 deg
        const float3 other = make_float3(o.rgb[3 * op], o.rgb[3 * op + 1], o.rgb[3 * op + 2]);
        const float3 delta = sub(other, color);
        const float photo = dot(delta, delta) / (3.f * 35.f * 35.f);
        const float parallax_w = has_parallax ? 1.f : 0.25f;
        const float weight = parallax_w / (1.f + photo + 1000.f * rel * rel);
        correction += weight * (d - q.z) / slope;
        total += weight;
        if (photo < 4.f) {
            ++support;
            if (has_parallax)
                ++parallax_support;
        }
        if (has_parallax && fabsf(rel) < .025f && photo < 1.5f)
            ++tight;
    }
    if (free_space >= 2 && free_space > parallax_support)
        return;
    // In weakly constrained regions retain a coarser surface only when locally smooth
    // with zero free-space conflict and non-contradicted MVS confidence.
    if (!tight && parallax_support < 2) {
        if (free_space || conf < -.5f || jump > .025f * z || incidence < .30f)
            return;
        if (support < 1 && conf < .5f)
            return;
        if ((i % cols) % 3 || (i / cols) % 3)
            return;
    } else if (conf < -.5f && tight < 2) {
        return;
    }
    output[i] = {add(center, mul(ray, z + correction / total)),
                 mul(n, rsqrtf(dot(n, n))), mul(color, 1.f / 255.f)};
    keep[i] = 1;
}

__global__ void compact_surfels(const RaySurfel* samples, const int* offsets, int count,
                                float3* points, float3* normals, float3* colors) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count || offsets[i + 1] == offsets[i])
        return;
    const int dst = offsets[i];
    points[dst] = samples[i].point;
    normals[dst] = samples[i].normal;
    colors[dst] = samples[i].color;
}

// The hash volume remains available for previews. For final monocular output
// compact strata in camera and pixel order, independent of atomic insertion
// order and of which images were resident during live integration.
bool build_projective_surface(DepthFusionResult& result, std::span<const DepthFusionInput> inputs,
                              float span, cudaStream_t stream, std::stop_token stop) {
    size_t pixels = 0;
    for (const auto& v : inputs) {
        if (!v.monocular || v.width < 8 || v.height < 8 || !(v.fx > 0 && v.fy > 0))
            return false;
        pixels += size_t(v.width) * v.height;
    }
    // Keep uploads below 1 GiB and bound temporary surfel storage.
    if (inputs.size() < 3 || pixels > 90'000'000)
        return false;
    const int stride = std::max(2, int(std::ceil(std::sqrt(double(pixels) / 5'000'000.0))));
    std::vector<View> host;
    fill_host(host, inputs, span);
    std::vector<Tensor> uploads;
    std::vector<Tensor> cpu_keep;
    uploads.reserve(4 * inputs.size());
    cpu_keep.reserve(3 * inputs.size());
    size_t count = 0;
    for (size_t i = 0; i < inputs.size(); ++i) {
        if (stop.stop_requested())
            return false;
        auto& v = host[i];
        auto depth = carve_cpu_depth(inputs[i]);
        auto rgb = carve_cpu_rgb(inputs[i]);
        if (!depth.is_valid() || !rgb.is_valid())
            return false;
        cpu_keep.push_back(depth);
        uploads.push_back(depth.to(Device::CUDA, stream));
        home_cuda(uploads.back(), stream);
        v.depth = uploads.back().ptr<float>();
        cpu_keep.push_back(rgb);
        uploads.push_back(rgb.to(Device::CUDA, stream));
        home_cuda(uploads.back(), stream);
        v.rgb = uploads.back().ptr<uint8_t>();
        auto sky_mask = carve_cpu_sky_mask(inputs[i]);
        if (sky_mask.is_valid()) {
            cpu_keep.push_back(sky_mask);
            uploads.push_back(sky_mask.to(Device::CUDA, stream));
            home_cuda(uploads.back(), stream);
            v.sky_mask = uploads.back().ptr<uint8_t>();
        } else {
            v.sky_mask = nullptr;
        }
        if (inputs[i].confidence.is_valid()) {
            uploads.push_back(inputs[i].confidence.to(Device::CUDA, stream));
            home_cuda(uploads.back(), stream);
            v.confidence = uploads.back().ptr<float>();
        }
        v.normal = nullptr;
        count += size_t(v.width / stride + 1) * (v.height / stride + 1);
    }
    auto cameras = Tensor::empty({host.size() * sizeof(View)}, Device::CUDA, DataType::UInt8);
    auto work = Tensor::empty({count * sizeof(RaySurfel)}, Device::CUDA, DataType::UInt8);
    auto indices = Tensor::zeros({count + 1}, Device::CUDA, DataType::Int32);
    home_cuda(cameras, stream);
    home_cuda(work, stream);
    home_cuda(indices, stream);
    check(cudaMemcpyAsync(cameras.data_ptr(), host.data(), host.size() * sizeof(View), cudaMemcpyHostToDevice, stream));
    auto* samples = reinterpret_cast<RaySurfel*>(work.data_ptr());
    auto* offsets = indices.ptr<int>();
    int base = 0;
    for (size_t i = 0; i < host.size(); ++i) {
        const int cols = host[i].width / stride + 1;
        const int n = cols * (host[i].height / stride + 1);
        projective_surfels<<<(n + 255) / 256, 256, 0, stream>>>(
            reinterpret_cast<const View*>(cameras.data_ptr()), int(i), stride, cols, n,
            samples + base, offsets + base);
        check(cudaGetLastError());
        base += n;
    }
    auto first = thrust::device_pointer_cast(offsets);
    thrust::exclusive_scan(thrust::cuda::par.on(stream), first, first + count + 1, first);
    int retained = 0;
    check(cudaMemcpyAsync(&retained, offsets + count, sizeof(int), cudaMemcpyDeviceToHost, stream));
    check(cudaStreamSynchronize(stream));
    if (retained < 256 || stop.stop_requested())
        return false;
    auto points = Tensor::empty({size_t(retained), 3}, Device::CUDA);
    auto colors = Tensor::empty({size_t(retained), 3}, Device::CUDA);
    auto normals = Tensor::empty({size_t(retained), 3}, Device::CUDA);
    home_cuda(points, stream);
    home_cuda(colors, stream);
    home_cuda(normals, stream);
    compact_surfels<<<(count + 255) / 256, 256, 0, stream>>>(
        samples, offsets, int(count), reinterpret_cast<float3*>(points.data_ptr()),
        reinterpret_cast<float3*>(normals.data_ptr()), reinterpret_cast<float3*>(colors.data_ptr()));
    check(cudaGetLastError());
    check(cudaStreamSynchronize(stream));
    result.points = std::move(points);
    result.colors = std::move(colors);
    result.normals = std::move(normals);
    result.output_count = retained;
    result.surface_consolidation.enabled = true;
    result.surface_consolidation.points = retained;
    result.surface_consolidation.carving_views = inputs.size();
    return true;
}
