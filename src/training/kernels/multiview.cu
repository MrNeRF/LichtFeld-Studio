// SPDX-License-Identifier: GPL-3.0-or-later
#include "core/cuda_error.hpp"
#include "kernel_stream.hpp"
#include "multiview.hpp"
#include "parent_projection.cuh"
#include <stdexcept>

namespace lfs::training {
    using namespace core;
    namespace {
        template <typename T>
        struct Planes {
            T *rgb, *raw, *alpha, *depth, *normal, *coverage;
        };
        struct Charts {
            UndistortParams lens[6];
            Planes<const float> data[6];
            int count;
            float limit;
        };

        struct Footprint {
            int indices[4], stride;
            float weights[4];

            __device__ bool prepare(const UndistortParams& p, float2 xy, float limit) {
                const int w = p.dst_width, h = p.dst_height;
                stride = w * h;
                const float x = xy.x - .5f, y = xy.y - .5f;
                float sum = 0;
                for (int k = 0; k < 4; ++k) {
                    const int i = int(floorf(x)) + (k & 1), j = int(floorf(y)) + (k >> 1);
                    weights[k] = 0;
                    if (i < 0 || j < 0 || i >= w || j >= h)
                        continue;
                    if (!parent::periodic(p)) {
                        const auto q = detail::source_position(i + .5f, j + .5f, p);
                        if (q.x < -.5f || q.x >= p.src_width - .5f || q.y < -.5f || q.y >= p.src_height - .5f ||
                            !(parent::density(p, parent::ray(p, i + .5f, j + .5f), limit) > 0))
                            continue;
                    }
                    indices[k] = j * w + i;
                    weights[k] = (1 - fabsf(x - i)) * (1 - fabsf(y - j));
                    sum += weights[k];
                }
                if (!(sum > 0))
                    return false;
                for (float& wgt : weights)
                    wgt /= sum;
                return true;
            }

            __device__ float sample(const float* values, int channel = 0) const {
                float value = 0;
                for (int k = 0; k < 4; ++k)
                    if (weights[k] > 0)
                        value += weights[k] * values[channel * stride + indices[k]];
                return value;
            }
        };

        __global__ void stitch(Charts charts, Planes<float> out, uint8_t* mask, float* stats) {
            stats += blockIdx.x * 6;
            const auto& src = charts.lens[0];
            const int n = src.src_width * src.src_height;
            const int i = blockIdx.x * blockDim.x + threadIdx.x;
            if (i >= n)
                return;
            float3 d;
            if (!parent::unproject(src, i % src.src_width + .5f, i / src.src_width + .5f, charts.limit, d)) {
                atomicAdd(stats + 5, 1.f);
                return;
            }
            atomicAdd(stats + 3, 1.f);
            float best = 0, rgb[6][3], raw[6][3];
            int count = 0;
            for (int j = 0; j < charts.count; ++j) {
                const auto& p = charts.lens[j];
                const auto data = charts.data[j];
                float2 q;
                const float z = parent::project(p, d, q);
                const int w = p.dst_width, h = p.dst_height;
                if (z <= 0 || q.x < 0 || q.y < 0 || q.x >= w || q.y >= h)
                    continue;
                Footprint taps{};
                if (!taps.prepare(p, q, charts.limit))
                    continue;
                for (int c = 0; c < 3; ++c) {
                    rgb[count][c] = taps.sample(data.rgb, c);
                    raw[count][c] = data.raw ? taps.sample(data.raw, c) : rgb[count][c];
                }
                for (int k = 0; k < count; ++k) {
                    float er = 0, ec = 0;
                    for (int c = 0; c < 3; ++c) {
                        er += fabsf(raw[count][c] - raw[k][c]);
                        ec += fabsf(rgb[count][c] - rgb[k][c]);
                    }
                    atomicAdd(stats, 1.f);
                    atomicAdd(stats + 1, er);
                    atomicAdd(stats + 2, ec);
                }
                if (parent::dominates(z, best)) {
                    best = z;
                    mask[i] = 1;
                    if (out.coverage && data.coverage)
                        out.coverage[i] = float(taps.sample(data.coverage) >= .5f);
                    for (int c = 0; c < 3; ++c) {
                        out.rgb[c * n + i] = rgb[count][c];
                        if (out.raw)
                            out.raw[c * n + i] = raw[count][c];
                        if (out.normal && data.normal) {
                            float value = 0;
                            for (int m = 0; m < 3; ++m)
                                value += p.view_rotation[3 * c + m] * taps.sample(data.normal, m);
                            out.normal[c * n + i] = value;
                        }
                    }
                    if (out.alpha && data.alpha)
                        out.alpha[i] = taps.sample(data.alpha);
                    if (out.depth && data.depth)
                        out.depth[i] = taps.sample(data.depth) / z;
                }
                ++count;
            }
            if (count)
                atomicAdd(stats + 4, 1.f);
        }
    } // namespace

    namespace {
        __global__ void integrate(Charts charts, int face, float scale, int x0, int y0, int width, int height,
                                  float* validity, float* measure, float2* uv) {
            const int i = blockIdx.x * blockDim.x + threadIdx.x;
            if (i >= width * height)
                return;
            const auto& p = charts.lens[face];
            const float x = x0 + i % width + .5f, y = y0 + i / width + .5f;
            const auto d = parent::ray(p, x, y);
            const auto q = detail::source_position(x, y, p);
            const float u = (q.x + .5f) / p.src_width, v = (q.y + .5f) / p.src_height;
            const float density = parent::density(p, d, charts.limit);
            const bool valid = density > 0 && (parent::periodic(p) || (u >= 0 && u < 1 && v >= 0 && v < 1));
            if (validity)
                validity[i] = float(valid);
            if (uv)
                uv[i] = {parent::periodic(p) ? u - floorf(u) : __saturatef(u), __saturatef(v)};
            const float cosine = rsqrtf(d.x * d.x + d.y * d.y + d.z * d.z);
            const float share = valid ? parent::ownership(charts.lens, charts.count, face, d) : 0;
            measure[i] = share * density * scale * cosine * cosine * cosine / (p.dst_fx * p.dst_fy);
        }
    } // namespace

    FaceWeights face_weights(std::span<const UndistortParams> lenses, int index, float domain_area,
                             int x, int y, int width, int height) {
        if (lenses.empty() || lenses.size() > 6 || size_t(index) >= lenses.size())
            throw std::invalid_argument("Invalid parent lens group");
        Charts charts{};
        for (const auto& lens : lenses)
            charts.lens[charts.count++] = lens;
        const auto& p = lenses[index];
        charts.limit = fisheye_radial_limit(p.distortion);
        const size_t h = height, w = width;
        FaceWeights result;
        result.periodic = parent::periodic(p);
        result.measure = Tensor::empty({h, w}, Device::CUDA);
        float scale = 1;
        if (domain_area > 0) {
            result.validity = Tensor::empty({h, w}, Device::CUDA);
            result.uv = Tensor::empty({h, w, 2}, Device::CUDA);
            // Uniform face draws estimate a single photograph integral.
            scale = float(width) * height * charts.count / domain_area;
        }
        auto stream = getCurrentCUDAStream();
        integrate<<<(w * h + 255) / 256, 256, 0, stream>>>(charts, index, scale, x, y, width, height,
                                                           result.validity.is_valid() ? result.validity.ptr<float>() : nullptr, result.measure.ptr<float>(),
                                                           result.uv.is_valid() ? reinterpret_cast<float2*>(result.uv.ptr<float>()) : nullptr);
        LFS_CUDA_LAUNCH_CHECK(stream, "training.face_weights");
        return result;
    }

    float parent_domain_area(std::span<const UndistortParams> lenses) {
        auto total = Tensor::zeros({1}, Device::CUDA);
        for (size_t i = 0; i < lenses.size(); ++i) {
            const auto& p = lenses[i];
            total = total + face_weights(lenses, i, 0, 0, 0, p.dst_width, p.dst_height).measure.sum();
        }
        const float area = total.item<float>();
        if (!(area > 0))
            throw std::invalid_argument("Empty calibrated camera domain");
        return area;
    }

    SourceImage stitch_faces(std::span<const FaceImage> images) {
        if (images.empty() || images.size() > 6)
            throw std::invalid_argument("Invalid number of pinhole views");
        Charts charts{};
        const auto& first = images.front();
        const auto& p = first.lens;
        charts.limit = fisheye_radial_limit(p.distortion);
        auto stream = getCurrentCUDAStream();
        const auto validate_plane = [](const Tensor& t, size_t c, size_t fh, size_t fw, const char* name) {
            if (!t.is_valid())
                return;
            if (t.device() != Device::CUDA || t.dtype() != DataType::Float32 || !t.is_contiguous())
                throw std::invalid_argument(std::string("stitch_faces: invalid device/dtype/contiguity for ") + name);
            const bool shape_ok = c == 3
                                      ? (t.ndim() == 3 && t.shape()[0] == 3 && t.shape()[1] == fh && t.shape()[2] == fw)
                                      : ((t.ndim() == 2 && t.shape()[0] == fh && t.shape()[1] == fw) ||
                                         (t.ndim() == 3 && t.shape()[0] == 1 && t.shape()[1] == fh && t.shape()[2] == fw));
            if (!shape_ok)
                throw std::invalid_argument(std::string("stitch_faces: mismatched shape for ") + name);
        };
        const auto ptr = [&](auto& t) -> decltype(t.template ptr<float>()) {
            if (!t.is_valid())
                return nullptr;
            t.sync_to_stream(stream);
            return t.template ptr<float>();
        };
        const bool has_raw = first.raw.is_valid();
        const bool has_alpha = first.alpha.is_valid();
        const bool has_depth = first.depth.is_valid();
        const bool has_normal = first.normal.is_valid();
        const bool has_coverage = first.coverage.is_valid();
        for (const auto& image : images) {
            const size_t fh = static_cast<size_t>(image.lens.dst_height);
            const size_t fw = static_cast<size_t>(image.lens.dst_width);
            if (!image.rgb.is_valid())
                throw std::invalid_argument("stitch_faces: missing rgb plane");
            if (image.raw.is_valid() != has_raw || image.alpha.is_valid() != has_alpha ||
                image.depth.is_valid() != has_depth || image.normal.is_valid() != has_normal ||
                image.coverage.is_valid() != has_coverage)
                throw std::invalid_argument("stitch_faces: inconsistent optional planes across siblings");
            validate_plane(image.rgb, 3, fh, fw, "rgb");
            validate_plane(image.raw, 3, fh, fw, "raw");
            validate_plane(image.alpha, 1, fh, fw, "alpha");
            validate_plane(image.depth, 1, fh, fw, "depth");
            validate_plane(image.normal, 3, fh, fw, "normal");
            validate_plane(image.coverage, 1, fh, fw, "coverage");
            const int j = charts.count++;
            charts.lens[j] = image.lens;
            charts.data[j] = {ptr(image.rgb), ptr(image.raw), ptr(image.alpha), ptr(image.depth), ptr(image.normal), ptr(image.coverage)};
        }
        const size_t h = p.src_height, w = p.src_width;
        SourceImage result;
        result.rgb = Tensor::zeros({3, h, w}, Device::CUDA);
        if (has_raw)
            result.raw = Tensor::zeros({3, h, w}, Device::CUDA);
        if (has_alpha)
            result.alpha = Tensor::zeros({h, w}, Device::CUDA);
        if (has_depth)
            result.depth = Tensor::zeros({h, w}, Device::CUDA);
        if (has_normal)
            result.normal = Tensor::zeros({3, h, w}, Device::CUDA);
        if (has_coverage)
            result.coverage = Tensor::zeros({h, w}, Device::CUDA);
        result.validity = Tensor::zeros({h, w}, Device::CUDA, DataType::UInt8);
        auto stats = Tensor::zeros({(w * h + 255) / 256, 6}, Device::CUDA);
        const Planes<float> out{ptr(result.rgb), ptr(result.raw), ptr(result.alpha), ptr(result.depth), ptr(result.normal), ptr(result.coverage)};
        stitch<<<(w * h + 255) / 256, 256, 0, stream>>>(charts, out, result.validity.ptr<uint8_t>(), stats.ptr<float>());
        LFS_CUDA_LAUNCH_CHECK(stream, "training.stitch");
        const auto cpu = stats.sum({0}).cpu();
        const auto* s = cpu.ptr<float>();
        result.pairs = s[0];
        result.raw_error = s[1];
        result.corrected_error = s[2];
        result.valid_rays = s[3];
        result.covered = s[4];
        result.rejected_rays = s[5];
        return result;
    }
} // namespace lfs::training
