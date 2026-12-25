// SPDX-License-Identifier: GPL-3.0-or-later
#include "core/cuda_error.hpp"
#include "kernel_stream.hpp"
#include "multiview.hpp"
#include "parent_projection.cuh"
#include <cfloat>
#include <limits>
#include <stdexcept>
#include <string>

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
        constexpr int kStatsWidth = 13;
        constexpr size_t kThreadsPerBlock = 256;

        void validate_lens(const UndistortParams& lens, const int source_width,
                           const int source_height, const char* operation) {
            const auto finite_positive = [](const float value) {
                return value > 0 && value <= FLT_MAX;
            };
            const auto finite = [](const float value) {
                return value >= -FLT_MAX && value <= FLT_MAX;
            };
            if (!finite_positive(lens.src_fx) || !finite_positive(lens.src_fy) ||
                !finite_positive(lens.dst_fx) || !finite_positive(lens.dst_fy) ||
                !finite(lens.src_cx) || !finite(lens.src_cy) ||
                !finite(lens.dst_cx) || !finite(lens.dst_cy) ||
                lens.src_width <= 0 || lens.src_height <= 0 ||
                lens.dst_width <= 0 || lens.dst_height <= 0 ||
                lens.src_width != source_width || lens.src_height != source_height) {
                throw std::invalid_argument(std::string(operation) + ": invalid lens calibration");
            }
        }

        void validate_lens_group(const std::span<const UndistortParams> lenses,
                                 const char* operation) {
            if (lenses.empty() || lenses.size() > 6)
                throw std::invalid_argument("Invalid parent lens group");
            const int source_width = lenses.front().src_width;
            const int source_height = lenses.front().src_height;
            for (const auto& lens : lenses)
                validate_lens(lens, source_width, source_height, operation);
        }

        size_t checked_launch_blocks(const int width, const int height, const char* operation) {
            if (width <= 0 || height <= 0)
                throw std::invalid_argument(std::string(operation) + ": invalid output grid");
            const size_t pixels = static_cast<size_t>(width) * static_cast<size_t>(height);
            const size_t blocks = (pixels + kThreadsPerBlock - 1) / kThreadsPerBlock;
            if (blocks > static_cast<size_t>((std::numeric_limits<int>::max)()))
                throw std::invalid_argument(std::string(operation) + ": launch grid exceeds CUDA grid x limit");
            return blocks;
        }

        struct Footprint {
            size_t indices[4], stride;
            float weights[4];

            __device__ bool prepare(const UndistortParams& p, float2 xy, float limit) {
                const int w = p.dst_width, h = p.dst_height;
                stride = static_cast<size_t>(w) * static_cast<size_t>(h);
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
                    indices[k] = static_cast<size_t>(j) * static_cast<size_t>(w) + static_cast<size_t>(i);
                    weights[k] = (1 - fabsf(x - i)) * (1 - fabsf(y - j));
                    sum += weights[k];
                }
                if (!(sum > 0))
                    return false;
                for (float& wgt : weights)
                    wgt /= sum;
                return true;
            }

            __device__ float sample(const float* values, size_t channel = 0) const {
                float value = 0;
                for (int k = 0; k < 4; ++k)
                    if (weights[k] > 0)
                        value += weights[k] * values[channel * stride + indices[k]];
                return value;
            }
        };

        __global__ void stitch(Charts charts, Planes<float> out, uint8_t* mask,
                               const float* evaluation_mask, float* stats) {
            stats += static_cast<size_t>(blockIdx.x) * kStatsWidth;
            const auto& src = charts.lens[0];
            const size_t source_width = static_cast<size_t>(src.src_width);
            const size_t n = source_width * static_cast<size_t>(src.src_height);
            const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
            if (i >= n)
                return;
            float3 d;
            if (!parent::unproject(src, static_cast<float>(i % source_width) + .5f,
                                   static_cast<float>(i / source_width) + .5f, charts.limit, d)) {
                atomicAdd(stats + 5, 1.f);
                return;
            }
            atomicAdd(stats + 3, 1.f);
            float best = 0, rgb[6][3], raw[6][3];
            float blend_rgb[3] = {}, blend_raw[3] = {}, blend_normal[3] = {};
            float blend_alpha = 0, blend_depth = 0, blend_weight = 0;
            const float inv_norm = 1.f / sqrtf(d.x * d.x + d.y * d.y + d.z * d.z);
            int count = 0;
            for (int j = 0; j < charts.count; ++j) {
                const auto& p = charts.lens[j];
                const auto data = charts.data[j];
                float2 q;
                const float z = parent::project(p, d, q);
                if (!parent::projection_in_chart(p, z, q))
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
                if (evaluation_mask && evaluation_mask[i] > .5f) {
                    for (int k = 0; k < count; ++k) {
                        atomicAdd(stats + 6, 1.f);
                        for (int c = 0; c < 3; ++c) {
                            atomicAdd(stats + 7 + c, fabsf(raw[count][c] - raw[k][c]));
                            atomicAdd(stats + 10 + c, fabsf(rgb[count][c] - rgb[k][c]));
                        }
                    }
                }
                const float weight = parent::chart_support(p, q, z * inv_norm);
                const bool contributes = weight > 0 && weight <= FLT_MAX;
                const bool dominant = parent::dominates(z, best);
                const bool sample_auxiliary = dominant || contributes;
                float rotated_normal[3] = {};
                if (sample_auxiliary && out.normal && data.normal) {
                    for (int c = 0; c < 3; ++c)
                        for (int m = 0; m < 3; ++m)
                            rotated_normal[c] += p.view_rotation[3 * c + m] * taps.sample(data.normal, m);
                }
                const float sampled_alpha = sample_auxiliary && out.alpha && data.alpha ? taps.sample(data.alpha) : 0;
                const float sampled_radial_depth = sample_auxiliary && out.depth && data.depth ? taps.sample(data.depth) / z : 0;
                if (dominant) {
                    best = z;
                    mask[i] = 1;
                    if (out.coverage && data.coverage)
                        out.coverage[i] = float(taps.sample(data.coverage) >= .5f);
                    for (int c = 0; c < 3; ++c) {
                        out.rgb[static_cast<size_t>(c) * n + i] = rgb[count][c];
                        if (out.raw)
                            out.raw[static_cast<size_t>(c) * n + i] = raw[count][c];
                        if (out.normal && data.normal)
                            out.normal[static_cast<size_t>(c) * n + i] = rotated_normal[c];
                    }
                    if (out.alpha && data.alpha)
                        out.alpha[i] = sampled_alpha;
                    if (out.depth && data.depth)
                        out.depth[i] = sampled_radial_depth;
                }
                if (contributes) {
                    blend_weight += weight;
                    for (int c = 0; c < 3; ++c) {
                        blend_rgb[c] += weight * rgb[count][c];
                        blend_raw[c] += weight * raw[count][c];
                        if (out.normal && data.normal)
                            blend_normal[c] += weight * rotated_normal[c];
                    }
                    if (out.alpha && data.alpha)
                        blend_alpha += weight * sampled_alpha;
                    if (out.depth && data.depth)
                        blend_depth += weight * sampled_radial_depth;
                }
                ++count;
            }
            if (blend_weight > 0) {
                for (int c = 0; c < 3; ++c) {
                    out.rgb[static_cast<size_t>(c) * n + i] = blend_rgb[c] / blend_weight;
                    if (out.raw)
                        out.raw[static_cast<size_t>(c) * n + i] = blend_raw[c] / blend_weight;
                }
                if (out.alpha)
                    out.alpha[i] = blend_alpha / blend_weight;
                if (out.depth)
                    out.depth[i] = blend_depth / blend_weight;
                if (out.normal) {
                    const float x = blend_normal[0] / blend_weight;
                    const float y = blend_normal[1] / blend_weight;
                    const float z = blend_normal[2] / blend_weight;
                    const float norm = sqrtf(x * x + y * y + z * z);
                    constexpr float kMeanNormalNormEpsilon = 1.e-8f;
                    if (norm > kMeanNormalNormEpsilon && norm <= FLT_MAX) {
                        out.normal[i] = x / norm;
                        out.normal[n + i] = y / norm;
                        out.normal[2 * n + i] = z / norm;
                    } else {
                        out.normal[i] = 0;
                        out.normal[n + i] = 0;
                        out.normal[2 * n + i] = 0;
                    }
                }
            }
            if (count)
                atomicAdd(stats + 4, 1.f);
        }
    } // namespace

    namespace {
        __global__ void integrate(Charts charts, int face, float scale, int x0, int y0, int width, int height,
                                  float* validity, float* measure, float2* uv) {
            const size_t output_width = static_cast<size_t>(width);
            const size_t pixels = output_width * static_cast<size_t>(height);
            const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
            if (i >= pixels)
                return;
            const auto& p = charts.lens[face];
            const float x = static_cast<float>(x0) + static_cast<float>(i % output_width) + .5f;
            const float y = static_cast<float>(y0) + static_cast<float>(i / output_width) + .5f;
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

    namespace {
        __global__ void lens_rays(float* rays, uint8_t* validity, const UndistortParams lens, const float limit,
                                  const int x0, const int y0, const int width, const int height) {
            const size_t output_width = static_cast<size_t>(width);
            const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
            if (i >= output_width * static_cast<size_t>(height))
                return;
            float3 d;
            const bool valid = parent::unproject(lens, static_cast<float>(x0) + static_cast<float>(i % output_width) + .5f,
                                                 static_cast<float>(y0) + static_cast<float>(i / output_width) + .5f,
                                                 limit, d);
            if (validity)
                validity[i] = valid;
            if (!rays)
                return;
            if (!valid)
                d = make_float3(nanf(""), nanf(""), nanf(""));
            else if (lens.model_type == core::CameraModelType::PINHOLE)
                d = make_float3(d.x / d.z, d.y / d.z, 1.f);
            rays[3 * i] = d.x;
            rays[3 * i + 1] = d.y;
            rays[3 * i + 2] = d.z;
        }
    } // namespace

    void launch_lens_rays(float* rays, uint8_t* validity, const UndistortParams& lens, const float limit, const int x,
                          const int y, const int width, const int height, cudaStream_t stream) {
        if (width <= 0 || height <= 0)
            return;
        const size_t blocks = (static_cast<size_t>(width) * static_cast<size_t>(height) + kThreadsPerBlock - 1) /
                              kThreadsPerBlock;
        lens_rays<<<static_cast<unsigned int>(blocks), static_cast<unsigned int>(kThreadsPerBlock), 0, stream>>>(
            rays, validity, lens, limit, x, y, width, height);
        LFS_CUDA_LAUNCH_CHECK(stream, "training.lens_rays");
    }

    FaceWeights face_weights(std::span<const UndistortParams> lenses, int index, float domain_area,
                             int x, int y, int width, int height) {
        validate_lens_group(lenses, "face_weights");
        if (index < 0 || static_cast<size_t>(index) >= lenses.size())
            throw std::invalid_argument("Invalid parent lens group");
        const size_t blocks = checked_launch_blocks(width, height, "face_weights");
        Charts charts{};
        for (const auto& lens : lenses)
            charts.lens[charts.count++] = lens;
        const auto& p = lenses[index];
        charts.limit = fisheye_radial_limit(p.distortion);
        const size_t h = static_cast<size_t>(height);
        const size_t w = static_cast<size_t>(width);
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
        integrate<<<static_cast<unsigned int>(blocks), static_cast<unsigned int>(kThreadsPerBlock), 0, stream>>>(
            charts, index, scale, x, y, width, height,
            result.validity.is_valid() ? result.validity.ptr<float>() : nullptr, result.measure.ptr<float>(),
            result.uv.is_valid() ? reinterpret_cast<float2*>(result.uv.ptr<float>()) : nullptr);
        LFS_CUDA_LAUNCH_CHECK(stream, "training.face_weights");
        return result;
    }

    float parent_domain_area(std::span<const UndistortParams> lenses) {
        auto total = Tensor::zeros({1}, Device::CUDA);
        for (size_t i = 0; i < lenses.size(); ++i) {
            const auto& p = lenses[i];
            total = total + face_weights(lenses, static_cast<int>(i), 0, 0, 0, p.dst_width, p.dst_height).measure.sum();
        }
        const float area = total.item<float>();
        if (!(area > 0))
            throw std::invalid_argument("Empty calibrated camera domain");
        return area;
    }

    SourceImage stitch_faces(std::span<const FaceImage> images, const Tensor& evaluation_mask) {
        if (images.empty() || images.size() > 6)
            throw std::invalid_argument("Invalid number of pinhole views");
        const auto& first = images.front();
        const auto& p = first.lens;
        for (const auto& image : images)
            validate_lens(image.lens, p.src_width, p.src_height, "stitch_faces");
        const size_t blocks = checked_launch_blocks(p.src_width, p.src_height, "stitch_faces");
        Charts charts{};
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
        const size_t h = static_cast<size_t>(p.src_height);
        const size_t w = static_cast<size_t>(p.src_width);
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
        Tensor seam_mask;
        const bool mask_shape_ok = evaluation_mask.ndim() == 2
                                       ? evaluation_mask.shape() == TensorShape({h, w})
                                       : evaluation_mask.ndim() == 3 && evaluation_mask.shape() == TensorShape({1, h, w});
        const bool mask_dtype_ok = evaluation_mask.dtype() == DataType::UInt8 ||
                                   evaluation_mask.dtype() == DataType::Bool ||
                                   evaluation_mask.dtype() == DataType::Float32;
        if (evaluation_mask.is_valid() && evaluation_mask.device() == Device::CUDA &&
            mask_shape_ok && mask_dtype_ok) {
            seam_mask = evaluation_mask.to(DataType::Float32).contiguous();
            seam_mask.sync_to_stream(stream);
        }
        auto stats = Tensor::zeros({blocks, static_cast<size_t>(kStatsWidth)}, Device::CUDA);
        const Planes<float> out{ptr(result.rgb), ptr(result.raw), ptr(result.alpha), ptr(result.depth), ptr(result.normal), ptr(result.coverage)};
        stitch<<<static_cast<unsigned int>(blocks), static_cast<unsigned int>(kThreadsPerBlock), 0, stream>>>(
            charts, out, result.validity.ptr<uint8_t>(),
            seam_mask.is_valid() ? seam_mask.ptr<float>() : nullptr, stats.ptr<float>());
        LFS_CUDA_LAUNCH_CHECK(stream, "training.stitch");
        const auto cpu = stats.sum({0}).cpu();
        const auto* s = cpu.ptr<float>();
        result.pairs = s[0];
        result.raw_error = s[1];
        result.corrected_error = s[2];
        result.valid_rays = s[3];
        result.covered = s[4];
        result.rejected_rays = s[5];
        result.masked_pairs = s[6];
        for (int c = 0; c < 3; ++c) {
            result.masked_raw_error[c] = s[7 + c];
            result.masked_corrected_error[c] = s[10 + c];
        }
        return result;
    }
} // namespace lfs::training
