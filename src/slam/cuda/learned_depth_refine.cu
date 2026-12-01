/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */
#include "learned_depth_refine.cuh"
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <core/crash_handler.hpp>
#include <core/tensor/internal/cuda_stream_context.hpp>
#include <cstring>
#include <cuda_runtime.h>
#include <limits>
#include <mutex>
#include <stdexcept>
#include <vector>

namespace lfs::slam {
    namespace {
        using core::DataType;
        using core::Device;
        using core::Tensor;
        constexpr int kMaximumSources = 8;
        constexpr int kPatchRadius = 5;
        constexpr float kNccVarianceFloor = 1e-5f;

        struct Pose {
            float Q[9], t[3], reference_intrinsics[4], source_intrinsics[4];
        };
        struct Best {
            float depth, cost, curve_mean;
            int index;
        };
        struct ReferenceStatistics {
            float mean, variance, weight, center;
        };
        struct LayeredTexture {
            cudaArray_t array = nullptr;
            cudaTextureObject_t object = 0;
            int width = 0;
            int height = 0;
            int layers = 0;

            void reset() noexcept {
                if (!core::gpu_process_teardown_started()) {
                    if (object)
                        (void)cudaDestroyTextureObject(object);
                    if (array)
                        (void)cudaFreeArray(array);
                }
                object = 0;
                array = nullptr;
                width = height = layers = 0;
            }
            ~LayeredTexture() { reset(); }
            LayeredTexture() = default;
            LayeredTexture(const LayeredTexture&) = delete;
            LayeredTexture& operator=(const LayeredTexture&) = delete;
            LayeredTexture(LayeredTexture&& other) noexcept
                : array(other.array), object(other.object), width(other.width), height(other.height), layers(other.layers) {
                other.array = nullptr;
                other.object = 0;
                other.width = other.height = other.layers = 0;
            }
            LayeredTexture& operator=(LayeredTexture&& other) noexcept {
                if (this != &other) {
                    reset();
                    array = other.array;
                    object = other.object;
                    width = other.width;
                    height = other.height;
                    layers = other.layers;
                    other.array = nullptr;
                    other.object = 0;
                    other.width = other.height = other.layers = 0;
                }
                return *this;
            }
        };

        std::mutex g_layered_texture_mutex;
        std::vector<LayeredTexture> g_layered_texture_cache;

        void teardownLayeredTextures() noexcept {
            std::lock_guard lock(g_layered_texture_mutex);
            g_layered_texture_cache.clear();
        }

        const bool g_layered_texture_teardown_registered = [] {
            core::register_gpu_pre_shutdown_hook(teardownLayeredTextures);
            return true;
        }();

        LayeredTexture& acquireLayeredTextureLocked(int width, int height, int required_layers) {
            (void)g_layered_texture_teardown_registered;
            for (auto& entry : g_layered_texture_cache) {
                if (entry.width == width && entry.height == height && entry.layers >= required_layers)
                    return entry;
            }
            constexpr size_t kMaxCachedTextures = 4;
            LayeredTexture* slot = nullptr;
            for (auto& entry : g_layered_texture_cache) {
                if (entry.width == width && entry.height == height) {
                    slot = &entry;
                    break;
                }
            }
            if (!slot) {
                if (g_layered_texture_cache.size() >= kMaxCachedTextures)
                    g_layered_texture_cache.erase(g_layered_texture_cache.begin());
                g_layered_texture_cache.emplace_back();
                slot = &g_layered_texture_cache.back();
            }
            slot->reset();
            const int alloc_layers = std::max(required_layers, kMaximumSources + 1);
            cudaChannelFormatDesc channel = cudaCreateChannelDesc<unsigned char>();
            if (const cudaError_t err = cudaMalloc3DArray(&slot->array, &channel, make_cudaExtent(width, height, alloc_layers), cudaArrayLayered);
                err != cudaSuccess)
                throw std::runtime_error(cudaGetErrorString(err));
            cudaResourceDesc resource{};
            resource.resType = cudaResourceTypeArray;
            resource.res.array.array = slot->array;
            cudaTextureDesc descriptor{};
            descriptor.addressMode[0] = descriptor.addressMode[1] = cudaAddressModeBorder;
            descriptor.filterMode = cudaFilterModeLinear;
            descriptor.readMode = cudaReadModeNormalizedFloat;
            if (const cudaError_t err = cudaCreateTextureObject(&slot->object, &resource, &descriptor, nullptr);
                err != cudaSuccess) {
                slot->reset();
                throw std::runtime_error(cudaGetErrorString(err));
            }
            slot->width = width;
            slot->height = height;
            slot->layers = alloc_layers;
            return *slot;
        }

        struct StreamCompletion {
            cudaStream_t stream;
            ~StreamCompletion() { (void)cudaStreamSynchronize(stream); }
        };

        void check(cudaError_t error) {
            if (error != cudaSuccess)
                throw std::runtime_error(cudaGetErrorString(error));
        }

        void require_rgb(const LearnedDepthRefineSource& source, int width, int height) {
            if (source.width != width || source.height != height || !source.rgb.is_valid() ||
                !source.rgb.is_contiguous() || source.rgb.dtype() != DataType::UInt8 ||
                (source.rgb.device() != Device::CPU && source.rgb.device() != Device::CUDA) ||
                source.rgb.ndim() != 3 || source.rgb.shape()[0] != size_t(height) ||
                source.rgb.shape()[1] != size_t(width) || source.rgb.shape()[2] != 3)
                throw std::invalid_argument("Learned depth refinement requires matching HWC RGB images");
            if (!std::isfinite(source.fx) || !std::isfinite(source.fy) || source.fx <= 0 || source.fy <= 0 ||
                !std::isfinite(source.cx) || !std::isfinite(source.cy))
                throw std::invalid_argument("Learned depth refinement requires finite camera intrinsics");
            for (int i = 0; i < 3; ++i) {
                if (!std::isfinite(source.center[i]))
                    throw std::invalid_argument("Nonfinite refinement camera center");
                for (int j = 0; j < 3; ++j)
                    if (!std::isfinite(source.rotation[i][j]))
                        throw std::invalid_argument("Nonfinite refinement camera rotation");
            }
        }

        void require_mask(const LearnedDepthRefineSource& source, int width, int height) {
            if (!source.valid_mask.is_valid())
                return;
            if (!source.valid_mask.is_contiguous() || source.valid_mask.dtype() != DataType::UInt8 ||
                (source.valid_mask.device() != Device::CPU && source.valid_mask.device() != Device::CUDA) ||
                source.valid_mask.ndim() != 2 || source.valid_mask.shape()[0] != size_t(height) ||
                source.valid_mask.shape()[1] != size_t(width))
                throw std::invalid_argument("Learned depth refinement requires matching HW uint8 exposure masks or none");
        }

        void require_options(const LearnedDepthRefineOptions& options) {
            if (!std::isfinite(options.depth_band_min) || !std::isfinite(options.depth_band_max) ||
                options.depth_band_min <= 0 || options.depth_band_max <= options.depth_band_min ||
                (options.candidate_count != 9 && options.candidate_count != 17 && options.candidate_count != 33) || options.patch_size != 11 ||
                !std::isfinite(options.agreement_ratio) || options.agreement_ratio <= 1 ||
                !std::isfinite(options.cost_gate) || options.cost_gate <= 0 ||
                !std::isfinite(options.curve_margin) || options.curve_margin <= 0 ||
                options.minimum_agreeing_sources < 1 || options.minimum_agreeing_sources > kMaximumSources ||
                options.sigma_spatial != 5.f || options.sigma_color != .2f ||
                options.variance_floor != kNccVarianceFloor)
                throw std::invalid_argument("Invalid learned depth refinement options");
        }

        __device__ float bilateral_weight(int row_difference, int column_difference, float color_a, float color_b) {
            constexpr float spatial_normalization = 1.f / (2.f * 5.f * 5.f);
            constexpr float color_normalization = 1.f / (2.f * .2f * .2f);
            const float color_difference = color_a - color_b;
            return expf(-(float(row_difference * row_difference + column_difference * column_difference) * spatial_normalization +
                          color_difference * color_difference * color_normalization));
        }

        __device__ bool valid_seed(int pixel, int width, int height, const float* seed, const float* normal) {
            const int x = pixel % width, y = pixel / width;
            const float* n = normal + 3 * pixel;
            const float normal_squared = n[0] * n[0] + n[1] * n[1] + n[2] * n[2];
            return isfinite(seed[pixel]) && seed[pixel] > 0 && isfinite(normal_squared) && normal_squared > 1e-10f &&
                   x >= kPatchRadius && x < width - kPatchRadius && y >= kPatchRadius && y < height - kPatchRadius;
        }

        __global__ void pack_gray(const uint8_t* rgb, uint8_t* gray, int width, int height, int layer) {
            const int x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y * blockDim.y + threadIdx.y;
            if (x >= width || y >= height)
                return;
            const size_t pixel = size_t(y) * width + x;
            const auto* value = rgb + 3 * pixel;
            gray[size_t(layer) * width * height + pixel] = uint8_t((299 * int(value[0]) + 587 * int(value[1]) + 114 * int(value[2]) + 500) / 1000);
        }

        __device__ const uint8_t* exposure_layer(const uint8_t* masks, int layer, int pixels) {
            return masks ? masks + size_t(layer) * pixels : nullptr;
        }

        __device__ bool exposure_pixel_valid(const uint8_t* mask, int width, int height, int x, int y) {
            return !mask || (x >= 0 && y >= 0 && x < width && y < height && mask[size_t(y) * width + x] != 0);
        }

        // Exact nonzero-weight bilinear taps for tex2D at (u+0.5, v+0.5) with linear filtering.
        __device__ bool exposure_bilinear_valid(const uint8_t* mask, int width, int height, float u, float v) {
            if (!mask)
                return true;
            const int x0 = int(floorf(u));
            const int y0 = int(floorf(v));
            const float fu = u - float(x0);
            const float fv = v - float(y0);
            if (!exposure_pixel_valid(mask, width, height, x0, y0))
                return false;
            if (fu != 0.f && !exposure_pixel_valid(mask, width, height, x0 + 1, y0))
                return false;
            if (fv != 0.f && !exposure_pixel_valid(mask, width, height, x0, y0 + 1))
                return false;
            if (fu != 0.f && fv != 0.f && !exposure_pixel_valid(mask, width, height, x0 + 1, y0 + 1))
                return false;
            return true;
        }

        __device__ bool exposure_reference_patch_valid(const uint8_t* mask, int width, int height, int x, int y) {
            if (!mask)
                return true;
            for (int dy = -kPatchRadius; dy <= kPatchRadius; ++dy)
                for (int dx = -kPatchRadius; dx <= kPatchRadius; ++dx)
                    if (!exposure_pixel_valid(mask, width, height, x + dx, y + dy))
                        return false;
            return true;
        }

        __global__ void prepare_reference(cudaTextureObject_t images, int width, int height, ReferenceStatistics* statistics,
                                          const uint8_t* masks) {
            const int pixel = blockIdx.x * blockDim.x + threadIdx.x;
            const int pixels = width * height;
            if (pixel >= pixels)
                return;
            const int x = pixel % width, y = pixel / width;
            const float center = tex2DLayered<float>(images, x + .5f, y + .5f, 0);
            if (!exposure_reference_patch_valid(exposure_layer(masks, 0, pixels), width, height, x, y)) {
                statistics[pixel] = {0.f, 0.f, 1.f, center};
                return;
            }
            float sum = 0, weight_sum = 0;
            for (int dy = -kPatchRadius; dy <= kPatchRadius; ++dy)
                for (int dx = -kPatchRadius; dx <= kPatchRadius; ++dx) {
                    const float value = tex2DLayered<float>(images, x + dx + .5f, y + dy + .5f, 0);
                    const float weight = bilateral_weight(dy, dx, center, value);
                    const float centered = value - center;
                    sum += weight * centered;
                    weight_sum += weight;
                }
            sum /= weight_sum;
            float variance = 0;
            for (int dy = -kPatchRadius; dy <= kPatchRadius; ++dy)
                for (int dx = -kPatchRadius; dx <= kPatchRadius; ++dx) {
                    const float value = tex2DLayered<float>(images, x + dx + .5f, y + dy + .5f, 0);
                    const float weight = bilateral_weight(dy, dx, center, value);
                    const float centered = (value - center) - sum;
                    variance += weight * centered * centered;
                }
            statistics[pixel] = {sum, variance / weight_sum, weight_sum, center};
        }

        __device__ float ncc_cost(cudaTextureObject_t images, const Pose& pose, const ReferenceStatistics& reference,
                                  int source, int pixel, int width, int height, float depth, const float* normal,
                                  const uint8_t* masks, LearnedDepthRefineNccPatch* patch = nullptr) {
            if (reference.variance < kNccVarianceFloor && !patch)
                return 2.f;
            const int x = pixel % width, y = pixel / width;
            const float rx = (x - pose.reference_intrinsics[2]) / pose.reference_intrinsics[0];
            const float ry = (y - pose.reference_intrinsics[3]) / pose.reference_intrinsics[1];
            const float d0 = depth * (normal[0] * rx + normal[1] * ry + normal[2]);
            float A[9], homography[9];
#pragma unroll
            for (int i = 0; i < 3; ++i)
                for (int j = 0; j < 3; ++j)
                    A[3 * i + j] = pose.Q[3 * i + j] * d0 + pose.t[i] * normal[j];
#pragma unroll
            for (int j = 0; j < 3; ++j) {
                homography[j] = pose.source_intrinsics[0] * A[j] + pose.source_intrinsics[2] * A[6 + j];
                homography[3 + j] = pose.source_intrinsics[1] * A[3 + j] + pose.source_intrinsics[3] * A[6 + j];
                homography[6 + j] = A[6 + j];
            }
            float source_sum = 0, source_square_sum = 0, cross_sum = 0;
            const float center = tex2DLayered<float>(images, x + .5f, y + .5f, 0);
            const float center_denominator = homography[6] * rx + homography[7] * ry + homography[8];
            const float center_u = (homography[0] * rx + homography[1] * ry + homography[2]) / center_denominator;
            const float center_v = (homography[3] * rx + homography[4] * ry + homography[5]) / center_denominator;
            if (!(center_u >= 0.f && center_u <= width - 1.f && center_v >= 0.f && center_v <= height - 1.f))
                return 2.f;
            const int pixels = width * height;
            const uint8_t* source_mask = exposure_layer(masks, source + 1, pixels);
            // prepare_reference already censors any unmeasured reference tap.
            if (!exposure_bilinear_valid(source_mask, width, height, center_u, center_v))
                return 2.f;
            const float source_center = tex2DLayered<float>(images, center_u + .5f, center_v + .5f, source + 1);
            for (int pass = 0; pass < 2; ++pass) {
                for (int dy = -kPatchRadius; dy <= kPatchRadius; ++dy)
                    for (int dx = -kPatchRadius; dx <= kPatchRadius; ++dx) {
                        const float qx = rx + dx / pose.reference_intrinsics[0], qy = ry + dy / pose.reference_intrinsics[1];
                        const float denominator = normal[0] * qx + normal[1] * qy + normal[2];
                        const float source_denominator = homography[6] * qx + homography[7] * qy + homography[8];
                        if (fabsf(denominator) < 1e-7f || !(d0 / denominator > 0) || !(source_denominator / denominator > 0))
                            return 2.f;
                        const float u = (homography[0] * qx + homography[1] * qy + homography[2]) / source_denominator;
                        const float v = (homography[3] * qx + homography[4] * qy + homography[5]) / source_denominator;
                        if (!(u >= 0.f && u <= width - 1.f && v >= 0.f && v <= height - 1.f))
                            return 2.f;
                        if (!exposure_bilinear_valid(source_mask, width, height, u, v))
                            return 2.f;
                        const float reference_value = tex2DLayered<float>(images, x + dx + .5f, y + dy + .5f, 0);
                        const float source_value = tex2DLayered<float>(images, u + .5f, v + .5f, source + 1);
                        const float weight = bilateral_weight(dy, dx, center, reference_value);
                        if (pass == 0) {
                            source_sum += weight * (source_value - source_center);
                            if (patch) {
                                const int sample = (dy + kPatchRadius) * 11 + dx + kPatchRadius;
                                patch->reference[sample] = reference_value;
                                patch->source[sample] = source_value;
                                patch->weight[sample] = weight;
                            }
                        } else {
                            const float reference_centered = (reference_value - reference.center) - reference.mean;
                            const float source_centered = (source_value - source_center) - source_sum;
                            source_square_sum += weight * source_centered * source_centered;
                            cross_sum += weight * reference_centered * source_centered;
                        }
                    }
                if (pass == 0)
                    source_sum /= reference.weight;
            }
            if (patch)
                patch->valid_geometry = true;
            cross_sum /= reference.weight;
            const float source_variance = source_square_sum / reference.weight;
            if (reference.variance < kNccVarianceFloor || source_variance < kNccVarianceFloor)
                return 2.f;
            return fminf(2.f, fmaxf(0.f, 1.f - cross_sum /
                                                   sqrtf(reference.variance * source_variance)));
        }

        __global__ void exhaustive(cudaTextureObject_t images, const Pose* poses, const ReferenceStatistics* statistics,
                                   const float* levels, const float* seed, const float* domain_seed, const float* normal,
                                   int width, int height, int source_count, int candidate_levels, float domain_min, float domain_max,
                                   Best* best, float* curves, unsigned long long* counters, const uint8_t* masks,
                                   const int* diagnostic_indices, LearnedDepthRefineNccPatch* patches) {
            const int pixel = blockIdx.x * blockDim.x + threadIdx.x, source = blockIdx.y;
            const int pixels = width * height;
            if (pixel >= pixels)
                return;
            const bool valid = valid_seed(pixel, width, height, seed, normal);
            if (source == 0 && valid)
                atomicAdd(counters + 1, 1ull);
            float total = 0;
            Best winner{seed[pixel], 2.f, 2.f, 17};
            for (int candidate = 0; candidate < candidate_levels; ++candidate) {
                LearnedDepthRefineNccPatch* patch = nullptr;
                if (diagnostic_indices && diagnostic_indices[pixel] >= 0)
                    patch = patches + (size_t(diagnostic_indices[pixel]) * source_count + source) * candidate_levels + candidate;
                const float depth = fminf(domain_max * domain_seed[pixel], fmaxf(domain_min * domain_seed[pixel], seed[pixel] * expf(levels[candidate])));
                const float value = valid ? ncc_cost(images, poses[source], statistics[pixel], source, pixel, width, height,
                                                     depth, normal + 3 * pixel, masks, patch)
                                          : 2.f;
                curves[(source * candidate_levels + candidate) * pixels + pixel] = value;
                total += value;
                if (value < winner.cost || (value == winner.cost && fabsf(levels[candidate]) < fabsf(logf(winner.depth / seed[pixel]))))
                    winner = {depth, value, 0.f, candidate};
            }
            winner.curve_mean = total / candidate_levels;
            best[source * pixels + pixel] = winner;
        }

        __global__ void propagate(cudaTextureObject_t images, const Pose* poses, const ReferenceStatistics* statistics,
                                  const float* levels, const float* seed, const float* domain_seed, const float* normal,
                                  int width, int height, const Best* input, Best* output, int source_count, int candidate_levels,
                                  int direction, float depth_band_min, float depth_band_max, const uint8_t* masks) {
            const int pixel = blockIdx.x * blockDim.x + threadIdx.x, source = blockIdx.y;
            const int pixels = width * height;
            if (pixel >= pixels)
                return;
            Best winner = input[source * pixels + pixel];
            const int x = pixel % width, y = pixel / width;
            const int nx = x + (direction == 2 ? -1 : direction == 3 ? 1
                                                                     : 0);
            const int ny = y + (direction == 0 ? -1 : direction == 1 ? 1
                                                                     : 0);
            if (valid_seed(pixel, width, height, seed, normal) && nx >= 0 && nx < width && ny >= 0 && ny < height) {
                const int neighbor = ny * width + nx;
                const float proposal = input[source * pixels + neighbor].depth;
                if (isfinite(proposal) && proposal >= depth_band_min * domain_seed[pixel] && proposal <= depth_band_max * domain_seed[pixel]) {
                    const float cost = ncc_cost(images, poses[source], statistics[pixel], source, pixel, width, height,
                                                proposal, normal + 3 * pixel, masks);
                    if (cost < winner.cost)
                        winner = {proposal, cost, winner.curve_mean, candidate_levels + direction};
                }
            }
            output[source * pixels + pixel] = winner;
        }

        __device__ float summed_curve(const float* curves, int pixel, int candidate, int source_bits, int source_count,
                                      int candidate_levels, int pixels, const uint32_t* source_order) {
            float result = 0;
            for (int rank = 0; rank < source_count; ++rank) {
                const int source = source_order[rank];
                if (source_bits & (1 << source))
                    result += curves[(source * candidate_levels + candidate) * pixels + pixel];
            }
            return result;
        }

        __global__ void agreement_gate(cudaTextureObject_t images, const Pose* poses, const ReferenceStatistics* statistics,
                                       const float* levels, const float* seed, const float* domain_seed, const Best* best, const float* curves,
                                       const uint32_t* source_ids, int source_count, int candidate_levels, int minimum_agreeing_sources,
                                       int width, int height, float depth_band_min, float depth_band_max, float agreement_ratio, float cost_gate,
                                       float curve_margin, float* refined, float* confidence, const float* seed_normal,
                                       float* output_normal, unsigned long long* counters, uint32_t* winning_masks,
                                       uint32_t* witness_pairs, float* summed_costs, const uint8_t* masks) {
            const int pixel = blockIdx.x * blockDim.x + threadIdx.x, pixels = width * height;
            if (pixel >= pixels)
                return;
            const uint32_t* source_order = source_ids + source_count;
            int winning_bits = 0, winning_count = 0, winning_canonical_bits = 0;
            float winning_cost = std::numeric_limits<float>::max();
            // Enumerate and reduce by immutable view identity. Output bit masks
            // still refer to the caller's original source slots.
            for (int canonical_bits = 1; canonical_bits < (1 << source_count); ++canonical_bits) {
                const int count = __popc(canonical_bits);
                if (count < minimum_agreeing_sources)
                    continue;
                int bits = 0;
                float low = std::numeric_limits<float>::max(), high = 0, total_cost = 0, margin = 2.f;
                bool valid = true;
                for (int rank = 0; rank < source_count; ++rank)
                    if (canonical_bits & (1 << rank)) {
                        const int source = source_order[rank];
                        bits |= 1 << source;
                        const Best current = best[source * pixels + pixel];
                        valid = valid && current.cost < cost_gate && isfinite(current.depth) &&
                                current.depth > depth_band_min * domain_seed[pixel] && current.depth < depth_band_max * domain_seed[pixel];
                        low = fminf(low, current.depth);
                        high = fmaxf(high, current.depth);
                        total_cost += current.cost;
                        margin = fminf(margin, current.curve_mean - current.cost);
                    }
                if (!valid || high > agreement_ratio * low || margin < curve_margin)
                    continue;
                if (count > winning_count || (count == winning_count && total_cost / count < winning_cost) ||
                    (count == winning_count && total_cost / count == winning_cost && canonical_bits < winning_canonical_bits)) {
                    winning_bits = bits;
                    winning_canonical_bits = canonical_bits;
                    winning_count = count;
                    winning_cost = total_cost / count;
                }
            }
            float depth = seed[pixel];
            uint32_t witness_pair = 0;
            float witness_cost = std::numeric_limits<float>::infinity();
            if (winning_bits) {
                float sum = 0;
                for (int rank = 0; rank < source_count; ++rank) {
                    const int source = source_order[rank];
                    if (winning_bits & (1 << source))
                        sum += best[source * pixels + pixel].depth;
                }
                depth = sum / winning_count;
                const float coordinate = logf(depth / seed[pixel]);
                int center = 0;
                float distance = std::numeric_limits<float>::max();
                for (int candidate = 0; candidate < candidate_levels; ++candidate)
                    if (fabsf(levels[candidate] - coordinate) < distance) {
                        distance = fabsf(levels[candidate] - coordinate);
                        center = candidate;
                    }
                if (center == 0 || center == candidate_levels - 1) {
                    winning_bits = 0;
                    atomicAdd(counters + 2, 1ull);
                } else {
                    const float left = levels[center - 1], middle = levels[center], right = levels[center + 1];
                    const float a = summed_curve(curves, pixel, center - 1, winning_bits, source_count, candidate_levels, pixels, source_order);
                    const float b = summed_curve(curves, pixel, center, winning_bits, source_count, candidate_levels, pixels, source_order);
                    const float c = summed_curve(curves, pixel, center + 1, winning_bits, source_count, candidate_levels, pixels, source_order);
                    const float slope_left = (b - a) / (middle - left), slope_right = (c - b) / (right - middle);
                    const float curvature = (slope_right - slope_left) / (right - left);
                    if (b <= a && b <= c && curvature > 1e-7f) {
                        const float vertex = fminf(right, fmaxf(left, .5f * (left + middle - slope_left / curvature)));
                        depth = seed[pixel] * expf(vertex);
                    }
                }
                depth = fminf(depth_band_max * domain_seed[pixel], fmaxf(depth_band_min * domain_seed[pixel], depth));
                // The published depth may differ from every source's discrete
                // minimum after averaging and interpolation. Validate and store
                // each witness cost at this actual depth.
                float final_costs[kMaximumSources];
                for (int source = 0; source < kMaximumSources; ++source)
                    final_costs[source] = 2.f;
                for (int source = 0; source < source_count; ++source)
                    if (winning_bits & (1 << source)) {
                        const float cost = ncc_cost(images, poses[source], statistics[pixel], source, pixel, width, height,
                                                    depth, seed_normal + 3 * pixel, masks);
                        final_costs[source] = cost;
                        if (!(isfinite(cost) && cost < cost_gate &&
                              best[source * pixels + pixel].curve_mean - cost >= curve_margin))
                            winning_bits &= ~(1 << source);
                    }
                if (__popc(winning_bits) < minimum_agreeing_sources ||
                    !(depth > depth_band_min * domain_seed[pixel] && depth < depth_band_max * domain_seed[pixel]))
                    winning_bits = 0;
                uint32_t best_lo = 0xffffffffu, best_hi = 0xffffffffu;
                for (int first = 0; first < source_count; ++first)
                    if (winning_bits & (1 << first))
                        for (int second = first + 1; second < source_count; ++second)
                            if (winning_bits & (1 << second)) {
                                const float cost = final_costs[first] + final_costs[second];
                                if (!isfinite(cost))
                                    continue;
                                const uint32_t id_a = source_ids[first], id_b = source_ids[second];
                                const uint32_t lo = id_a < id_b ? id_a : id_b;
                                const uint32_t hi = id_a < id_b ? id_b : id_a;
                                const uint32_t pair = uint32_t(1u << first) | uint32_t(1u << second);
                                // Equal photometric sums must not depend on the current list order.
                                if (cost < witness_cost ||
                                    (cost == witness_cost && (lo < best_lo || (lo == best_lo && hi < best_hi)))) {
                                    witness_pair = pair;
                                    witness_cost = cost;
                                    best_lo = lo;
                                    best_hi = hi;
                                }
                            }
                if (__popc(witness_pair) != 2)
                    winning_bits = 0;
            }
            const bool supported = winning_bits != 0 && __popc(witness_pair) == 2 && isfinite(depth) && depth > 0 &&
                                   isfinite(witness_cost);
            if (!supported) {
                winning_bits = 0;
                witness_pair = 0;
                witness_cost = std::numeric_limits<float>::infinity();
            }
            refined[pixel] = supported ? depth : seed[pixel];
            confidence[pixel] = supported ? 1.f : 0.f;
            if (winning_masks)
                winning_masks[pixel] = unsigned(winning_bits);
            witness_pairs[pixel] = witness_pair;
            summed_costs[pixel] = witness_cost;
            for (int source = 0; source < source_count; ++source) {
                const Best current = best[source * pixels + pixel];
                const size_t offset = 3 + 4 * size_t(source);
                if (isfinite(current.depth) && current.depth > 0 && current.cost < 2.f)
                    atomicAdd(counters + offset, 1ull);
                if (current.cost < cost_gate)
                    atomicAdd(counters + offset + 1, 1ull);
                if (current.cost < cost_gate && current.curve_mean - current.cost >= curve_margin)
                    atomicAdd(counters + offset + 2, 1ull);
                if (winning_bits & (1 << source))
                    atomicAdd(counters + offset + 3, 1ull);
            }
            for (int c = 0; c < 3; ++c)
                output_normal[3 * pixel + c] = seed_normal[3 * pixel + c];
            if (supported)
                atomicAdd(counters, 1ull);
        }

    } // namespace

    LearnedDepthRefineSeedChange learnedDepthRefineSeedChange(
        std::span<const float> revision_depth, std::span<const float> seed_depth,
        std::span<const float> accepted_depth, int width, int height) {
        LearnedDepthRefineSeedChange result;
        if (width <= 0 || height <= 0 || accepted_depth.size() != size_t(width) * height ||
            revision_depth.size() != accepted_depth.size() || seed_depth.size() != accepted_depth.size()) {
            result.revise = result.changed = true;
            return result;
        }
        const auto positive = [](float z) { return std::isfinite(z) && z > 0; };
        size_t domain_changes = 0;
        bool same_domain = true;
        for (size_t i = 0; i < accepted_depth.size(); ++i) {
            domain_changes += positive(revision_depth[i]) != positive(accepted_depth[i]);
            same_domain = same_domain && positive(seed_depth[i]) == positive(accepted_depth[i]);
            result.changed = result.changed || std::memcmp(&seed_depth[i], &accepted_depth[i], sizeof(float)) != 0;
        }
        result.revise = double(domain_changes) > .005 * accepted_depth.size();
        double low = std::numeric_limits<double>::infinity(), high = 0;
        for (int row = 0; row < 32; ++row)
            for (int column = 0; column < 32; ++column) {
                const size_t i = size_t(row * height / 32) * width + column * width / 32;
                const double current = accepted_depth[i], anchor = revision_depth[i];
                if (positive(anchor) && positive(current))
                    result.revise = result.revise || std::abs(current - anchor) > .01 * anchor;
                else if (positive(anchor) != positive(current))
                    result.revise = true;
                if (positive(seed_depth[i]) && positive(current)) {
                    const double ratio = current / seed_depth[i];
                    low = std::min(low, ratio);
                    high = std::max(high, ratio);
                }
            }
        result.pure_scale = same_domain && high > 0 && high <= low * 1.001;
        if (result.pure_scale)
            result.rescale = .5 * (low + high);
        return result;
    }

    bool learnedDepthRefineCameraMatches(const LearnedDepthRefineSource& witness,
                                         const LearnedDepthRefineSource& current, float median_depth) {
        if (witness.width != current.width || witness.height != current.height ||
            witness.fx != current.fx || witness.fy != current.fy || witness.cx != current.cx || witness.cy != current.cy)
            return false;
        const glm::dmat3 delta = glm::transpose(glm::dmat3(witness.rotation)) * glm::dmat3(current.rotation);
        const glm::dvec3 skew(delta[1][2] - delta[2][1], delta[2][0] - delta[0][2], delta[0][1] - delta[1][0]);
        const double angle = std::atan2(glm::length(skew), delta[0][0] + delta[1][1] + delta[2][2] - 1.);
        const double max_f = std::max(1.0, std::max(double(witness.fx), double(witness.fy)));
        const double pixel_angle = std::max(1e-4, 0.25 / max_f);
        return std::abs(angle) < pixel_angle &&
               glm::length(glm::dvec3(current.center) - glm::dvec3(witness.center)) < pixel_angle * median_depth;
    }

    bool learnedDepthRefineImageMatches(const LearnedDepthRefineSource& witness,
                                        const LearnedDepthRefineSource& current) {
        if (witness.keyframe_id != current.keyframe_id || witness.lens_index != current.lens_index ||
            !(witness.timestamp == current.timestamp || (std::isnan(witness.timestamp) && std::isnan(current.timestamp))) ||
            witness.rgb_revision != current.rgb_revision)
            return false;
        const auto mask_matches = [](const LearnedDepthRefineSource& a, const LearnedDepthRefineSource& b) {
            if (a.valid_mask.is_valid() && b.valid_mask.is_valid())
                return a.valid_mask.data_ptr() == b.valid_mask.data_ptr();
            if (a.valid_mask.is_valid() || b.valid_mask.is_valid())
                return a.mask_hash != 0 && a.mask_hash == b.mask_hash;
            return a.mask_hash == b.mask_hash;
        };
        if (!mask_matches(witness, current))
            return false;
        if (witness.rgb.is_valid() && current.rgb.is_valid())
            return witness.rgb.data_ptr() == current.rgb.data_ptr();
        return !witness.rgb.is_valid() && witness.rgb_hash != 0 && current.rgb_hash != 0 &&
               witness.rgb_hash == current.rgb_hash;
    }

    bool learnedDepthRefineRelativeCameraMatches(const LearnedDepthRefineSource& reference_witness,
                                                 const LearnedDepthRefineSource& source_witness, const LearnedDepthRefineSource& reference,
                                                 const LearnedDepthRefineSource& source, float median_depth) {
        auto saved = source_witness, current = source;
        saved.rotation = glm::transpose(reference_witness.rotation) * source_witness.rotation;
        saved.center = glm::transpose(reference_witness.rotation) * (source_witness.center - reference_witness.center);
        current.rotation = glm::transpose(reference.rotation) * source.rotation;
        current.center = glm::transpose(reference.rotation) * (source.center - reference.center);
        return learnedDepthRefineCameraMatches(saved, current, median_depth);
    }

    glm::vec4 learnedDepthRefineScaleIntrinsics(const LearnedDepthRefineSource& source, float scale_x, float scale_y) {
        return {scale_x * source.fx, scale_y * source.fy, scale_x * (source.cx + .5f) - .5f,
                scale_y * (source.cy + .5f) - .5f};
    }

    std::vector<LearnedDepthRefineSelection> selectLearnedDepthSources(
        const LearnedDepthRefineSource& reference, std::span<const float> seed_depth,
        std::span<const LearnedDepthRefineSource> sources, LearnedDepthRefineSelectionStats* stats,
        LearnedDepthRefineSelectionCache* cache, int maximum_sources, bool timestamp_diverse) {
        if (stats)
            *stats = {};
        if (reference.width <= 0 || reference.height <= 0 ||
            seed_depth.size() != size_t(reference.width) * reference.height)
            throw std::invalid_argument("Invalid refinement source selection dimensions");
        if (maximum_sources < 1 || maximum_sources > kMaximumSources)
            throw std::invalid_argument("Invalid learned depth refinement source count");
        LearnedDepthRefineSelectionCache temporary;
        if (!cache)
            cache = &temporary;
        if (!(cache->median > 0)) {
            std::vector<float> positive;
            for (float z : seed_depth)
                if (std::isfinite(z) && z > 0)
                    positive.push_back(z);
            if (positive.empty())
                return {};
            const auto middle = positive.begin() + positive.size() / 2;
            std::nth_element(positive.begin(), middle, positive.end());
            cache->median = *middle;
        }
        const float median = cache->median;
        const glm::vec4 reference_intrinsics(reference.fx, reference.fy, reference.cx, reference.cy);
        if (cache->reference_intrinsics != reference_intrinsics) {
            cache->pairs.clear();
            cache->reference_intrinsics = reference_intrinsics;
        }
        if (stats)
            stats->median_seed_depth = median;
        const auto same_image = [](const LearnedDepthRefineSource& a, const LearnedDepthRefineSource& b) {
            return a.keyframe_id == b.keyframe_id ||
                   (std::isfinite(a.timestamp) && std::isfinite(b.timestamp) &&
                    a.timestamp == b.timestamp && a.lens_index == b.lens_index);
        };
        const auto same_timestamp = [](const LearnedDepthRefineSource& a, const LearnedDepthRefineSource& b) {
            return std::isfinite(a.timestamp) && std::isfinite(b.timestamp) && a.timestamp == b.timestamp;
        };
        std::vector<LearnedDepthRefineSelection> candidates;
        std::vector<size_t> physical_candidates;
        if (stats) {
            for (const auto& source : sources)
                if (source.width == reference.width && source.height == reference.height)
                    ++stats->pool_faces;
            for (size_t index = 0; index < sources.size(); ++index) {
                const auto& source = sources[index];
                if (source.width != reference.width || source.height != reference.height)
                    continue;
                if (std::none_of(physical_candidates.begin(), physical_candidates.end(), [&](size_t previous) {
                        return same_image(source, sources[previous]);
                    }))
                    physical_candidates.push_back(index);
                if (source.rgb.is_valid())
                    ++stats->pool_rgb_resident;
            }
            stats->pool_physical_images = physical_candidates.size();
            physical_candidates.clear();
        }
        for (size_t index = 0; index < sources.size(); ++index) {
            const auto& source = sources[index];
            if (source.width != reference.width || source.height != reference.height)
                continue;
            if (same_image(reference, source)) {
                if (stats)
                    ++stats->rejected_same_physical;
                continue;
            }
            const float baseline = glm::length(source.center - reference.center), fraction = baseline / median;
            if (stats) {
                ++stats->candidates;
                if (std::none_of(physical_candidates.begin(), physical_candidates.end(), [&](size_t previous) { return same_image(source, sources[previous]); })) {
                    physical_candidates.push_back(index);
                    ++stats->physical_candidates;
                } else
                    ++stats->rejected_same_physical;
                if (source.timestamp == reference.timestamp && source.lens_index != reference.lens_index)
                    stats->stereo_baseline = baseline;
            }
            if (!std::isfinite(fraction) || fraction < .05f || fraction > .45f) {
                if (stats) {
                    if (!std::isfinite(fraction) || fraction < .05f)
                        ++stats->rejected_baseline_small;
                    else
                        ++stats->rejected_baseline_large;
                }
                continue;
            }
            const glm::mat3 rotation = glm::transpose(source.rotation) * reference.rotation;
            const glm::vec3 translation = glm::transpose(source.rotation) * (reference.center - source.center);
            const glm::vec4 intrinsics(source.fx, source.fy, source.cx, source.cy);
            auto pair = std::find_if(cache->pairs.begin(), cache->pairs.end(), [&](const auto& entry) { return entry.id == source.keyframe_id; });
            float overlap = 0;
            if (pair != cache->pairs.end() && pair->rotation == rotation && pair->translation == translation && pair->intrinsics == intrinsics) {
                overlap = pair->overlap;
            } else {
                size_t valid = 0, overlapping = 0;
                for (int row = 0; row < 32; ++row)
                    for (int column = 0; column < 32; ++column) {
                        const int x = column * reference.width / 32, y = row * reference.height / 32;
                        const float z = seed_depth[size_t(y) * reference.width + x];
                        if (!std::isfinite(z) || z <= 0)
                            continue;
                        ++valid;
                        const glm::vec3 point((x - reference.cx) * z / reference.fx, (y - reference.cy) * z / reference.fy, z);
                        const auto world = reference.rotation * point + reference.center;
                        const auto local = glm::transpose(source.rotation) * (world - source.center);
                        if (!(local.z > 0))
                            continue;
                        const float u = source.fx * local.x / local.z + source.cx, v = source.fy * local.y / local.z + source.cy;
                        if (u >= 0 && v >= 0 && u < source.width && v < source.height)
                            ++overlapping;
                    }
                overlap = valid ? float(overlapping) / valid : 0;
                LearnedDepthRefineSelectionCache::Pair entry{source.keyframe_id, rotation, translation, intrinsics, overlap};
                if (pair == cache->pairs.end())
                    cache->pairs.push_back(entry);
                else
                    *pair = entry;
            }
            if (overlap >= .10f)
                candidates.push_back({index, baseline, fraction, overlap, overlap * std::min(fraction, .25f) / .25f});
            else if (stats)
                ++stats->rejected_overlap;
        }
        std::sort(candidates.begin(), candidates.end(), [&](const auto& a, const auto& b) {
            return a.score != b.score ? a.score > b.score : sources[a.source_index].keyframe_id < sources[b.source_index].keyframe_id;
        });
        std::vector<LearnedDepthRefineSelection> selected;
        const auto physical_selected = [&](const auto& candidate) {
            return std::any_of(selected.begin(), selected.end(), [&](const auto& previous) {
                return same_image(sources[candidate.source_index], sources[previous.source_index]);
            });
        };
        const auto timestamp_selected = [&](const auto& candidate) {
            return std::any_of(selected.begin(), selected.end(), [&](const auto& previous) {
                return same_timestamp(sources[candidate.source_index], sources[previous.source_index]);
            });
        };
        const auto append_if_unused = [&](const auto& candidate) {
            if (selected.size() < size_t(maximum_sources) && !physical_selected(candidate))
                selected.push_back(candidate);
        };
        const size_t first_slots = std::min<size_t>(maximum_sources, 3);
        if (timestamp_diverse) {
            for (const auto& candidate : candidates)
                if (selected.size() < first_slots && !physical_selected(candidate) && !timestamp_selected(candidate))
                    selected.push_back(candidate);
            for (const auto& candidate : candidates)
                if (selected.size() < first_slots)
                    append_if_unused(candidate);
            for (const auto& candidate : candidates)
                if (selected.size() < size_t(maximum_sources) && !physical_selected(candidate) && !timestamp_selected(candidate))
                    selected.push_back(candidate);
            for (const auto& candidate : candidates)
                if (selected.size() < size_t(maximum_sources))
                    append_if_unused(candidate);
        } else {
            for (const auto& candidate : candidates)
                append_if_unused(candidate);
        }
        if (stats) {
            stats->eligible = selected.size();
            stats->eligible_legacy_baseline = std::count_if(selected.begin(), selected.end(), [](const auto& candidate) { return candidate.baseline_fraction >= .10f; });
            stats->eligible_candidates = candidates.size();
        }
        return selected;
    }

    LearnedDepthRefineResult refineLearnedDepthFlat(const LearnedDepthRefineSource& reference,
                                                    std::span<const float> seed_depth,
                                                    std::span<const float> domain_depth,
                                                    std::span<const float> seed_normal_span,
                                                    std::span<const LearnedDepthRefineSource> sources,
                                                    const LearnedDepthRefineOptions& options, cudaStream_t stream,
                                                    float domain_band_min, float domain_band_max,
                                                    bool need_full_outputs = true) {
        const auto began = std::chrono::steady_clock::now();
        require_options(options);
        if (reference.width <= 2 * kPatchRadius || reference.height <= 2 * kPatchRadius ||
            seed_depth.size() != size_t(reference.width) * reference.height ||
            domain_depth.size() != seed_depth.size() ||
            seed_normal_span.size() != seed_depth.size() * 3 || sources.empty() || sources.size() > kMaximumSources ||
            options.minimum_agreeing_sources > int(sources.size()))
            throw std::invalid_argument("Invalid learned depth refinement dimensions or source count");
        if (std::any_of(options.diagnostic_pixels.begin(), options.diagnostic_pixels.end(),
                        [&](size_t pixel) { return pixel >= seed_depth.size(); }))
            throw std::invalid_argument("Invalid learned depth refinement diagnostic pixel");
        if (options.collect_ncc_patches) {
            auto pixels = options.diagnostic_pixels;
            std::sort(pixels.begin(), pixels.end());
            if (std::adjacent_find(pixels.begin(), pixels.end()) != pixels.end())
                throw std::invalid_argument("NCC patch diagnostics require distinct pixels");
        }
        require_rgb(reference, reference.width, reference.height);
        require_mask(reference, reference.width, reference.height);
        for (const auto& source : sources) {
            require_rgb(source, reference.width, reference.height);
            require_mask(source, reference.width, reference.height);
        }
        const size_t pixels = seed_depth.size();
        if (pixels > size_t(std::numeric_limits<int>::max()))
            throw std::invalid_argument("Refinement image is too large");

        std::vector<Tensor> inputs;
        inputs.reserve(sources.size() + 1);
        auto upload_rgb = [&](const Tensor& rgb) {
            inputs.push_back(rgb.to(Device::CUDA, stream));
            inputs.back().set_stream(stream);
            return inputs.back().ptr<uint8_t>();
        };
        const int width = reference.width, height = reference.height, source_count = int(sources.size());
        const auto* reference_rgb = upload_rgb(reference.rgb);
        std::vector<const uint8_t*> source_rgb;
        for (const auto& source : sources)
            source_rgb.push_back(upload_rgb(source.rgb));
        Tensor mask_device;
        const uint8_t* device_masks = nullptr;
        const bool any_mask = reference.valid_mask.is_valid() ||
                              std::any_of(sources.begin(), sources.end(),
                                          [](const LearnedDepthRefineSource& source) { return source.valid_mask.is_valid(); });
        if (any_mask) {
            auto host_masks = Tensor::empty({size_t(source_count + 1) * pixels}, Device::CPU, DataType::UInt8);
            std::fill_n(host_masks.ptr<uint8_t>(), host_masks.numel(), uint8_t(255));
            const auto copy_mask = [&](const Tensor& mask, int layer) {
                if (!mask.is_valid())
                    return;
                const Tensor cpu = mask.device() == Device::CPU ? mask.contiguous() : mask.to(Device::CPU, stream).contiguous();
                // Explicit-stream downloads are asynchronous. Host packing
                // must wait before reading a CUDA mask's downloaded bytes.
                if (mask.device() == Device::CUDA)
                    check(cudaStreamSynchronize(stream));
                std::memcpy(host_masks.ptr<uint8_t>() + size_t(layer) * pixels, cpu.ptr<uint8_t>(), pixels);
            };
            copy_mask(reference.valid_mask, 0);
            for (int source = 0; source < source_count; ++source)
                copy_mask(sources[source].valid_mask, source + 1);
            mask_device = host_masks.to(Device::CUDA, stream);
            mask_device.set_stream(stream);
            device_masks = mask_device.ptr<uint8_t>();
        }
        auto seed = Tensor::from_vector(std::vector<float>(seed_depth.begin(), seed_depth.end()),
                                        {size_t(height), size_t(width)}, Device::CPU)
                        .to(Device::CUDA, stream);
        auto domain_seed = Tensor::from_vector(std::vector<float>(domain_depth.begin(), domain_depth.end()),
                                               {size_t(height), size_t(width)}, Device::CPU)
                               .to(Device::CUDA, stream);
        auto seed_normal = Tensor::from_vector(std::vector<float>(seed_normal_span.begin(), seed_normal_span.end()),
                                               {size_t(height), size_t(width), 3}, Device::CPU)
                               .to(Device::CUDA, stream);
        seed.set_stream(stream);
        domain_seed.set_stream(stream);
        seed_normal.set_stream(stream);
        auto gray = Tensor::empty({size_t(source_count + 1) * pixels}, Device::CUDA, DataType::UInt8);
        gray.set_stream(stream);
        const dim3 pack_block(16, 16), pack_grid((width + 15) / 16, (height + 15) / 16);
        pack_gray<<<pack_grid, pack_block, 0, stream>>>(reference_rgb, gray.ptr<uint8_t>(), width, height, 0);
        for (int source = 0; source < source_count; ++source)
            pack_gray<<<pack_grid, pack_block, 0, stream>>>(source_rgb[source], gray.ptr<uint8_t>(), width, height, source + 1);
        check(cudaGetLastError());

        // Raw asynchronous downloads are not owned by Tensor's stream tracker.
        // Keep their destinations alive until the completion guard has run.
        unsigned long long host_counters[3]{};
        std::vector<unsigned long long> host_source_counters;
        std::unique_lock texture_lock(g_layered_texture_mutex);
        LayeredTexture& texture = acquireLayeredTextureLocked(width, height, source_count + 1);
        StreamCompletion completion{stream};
        cudaMemcpy3DParms copy{};
        copy.srcPtr = make_cudaPitchedPtr(gray.data_ptr(), size_t(width), size_t(width), size_t(height));
        copy.dstArray = texture.array;
        copy.extent = make_cudaExtent(width, height, source_count + 1);
        copy.kind = cudaMemcpyDeviceToDevice;
        check(cudaMemcpy3DAsync(&copy, stream));

        std::vector<float> host_levels;
        const int candidate_levels = options.candidate_count + 1;
        host_levels.reserve(candidate_levels);
        // Local search around seed_depth. Domain clamps/gates use domain_band_* * domain_depth.
        const float low = std::log(options.depth_band_min), high = std::log(options.depth_band_max);
        for (int i = 0; i < options.candidate_count; ++i)
            host_levels.push_back(low + (high - low) * i / float(options.candidate_count - 1));
        host_levels.push_back(0.f);
        std::sort(host_levels.begin(), host_levels.end());
        auto levels = Tensor::from_vector(host_levels, {size_t(candidate_levels)}, Device::CPU).to(Device::CUDA, stream);
        levels.set_stream(stream);

        std::vector<Pose> host_poses(source_count);
        for (int source = 0; source < source_count; ++source) {
            const auto& view = sources[source];
            auto& pose = host_poses[source];
            pose.reference_intrinsics[0] = reference.fx;
            pose.reference_intrinsics[1] = reference.fy;
            pose.reference_intrinsics[2] = reference.cx;
            pose.reference_intrinsics[3] = reference.cy;
            pose.source_intrinsics[0] = view.fx;
            pose.source_intrinsics[1] = view.fy;
            pose.source_intrinsics[2] = view.cx;
            pose.source_intrinsics[3] = view.cy;
            const glm::mat3 Q = glm::transpose(view.rotation) * reference.rotation;
            const glm::vec3 translation = glm::transpose(view.rotation) * (reference.center - view.center);
            for (int row = 0; row < 3; ++row)
                for (int column = 0; column < 3; ++column)
                    pose.Q[3 * row + column] = Q[column][row];
            for (int axis = 0; axis < 3; ++axis)
                pose.t[axis] = translation[axis];
        }
        auto poses_cpu = Tensor::empty({sizeof(Pose) * size_t(source_count)}, Device::CPU, DataType::UInt8);
        std::memcpy(poses_cpu.data_ptr(), host_poses.data(), poses_cpu.bytes());
        auto poses = poses_cpu.to(Device::CUDA, stream);
        poses.set_stream(stream);
        auto source_ids_cpu = Tensor::empty({size_t(2 * source_count)}, Device::CPU, DataType::UInt32);
        auto* source_order = source_ids_cpu.ptr<uint32_t>() + source_count;
        for (int source = 0; source < source_count; ++source) {
            source_ids_cpu.ptr<uint32_t>()[source] = sources[source].keyframe_id;
            source_order[source] = source;
        }
        // Unidentified API fixtures retain their input order; real selected
        // sources have distinct keyframe IDs and a canonical order.
        std::stable_sort(source_order, source_order + source_count, [&](uint32_t a, uint32_t b) {
            return sources[a].keyframe_id < sources[b].keyframe_id;
        });
        auto source_ids = source_ids_cpu.to(Device::CUDA, stream);
        source_ids.set_stream(stream);
        auto statistics = Tensor::empty({pixels * sizeof(ReferenceStatistics)}, Device::CUDA, DataType::UInt8);
        auto curves = Tensor::empty({size_t(source_count) * candidate_levels * pixels}, Device::CUDA);
        auto best_a = Tensor::empty({size_t(source_count) * pixels * sizeof(Best)}, Device::CUDA, DataType::UInt8);
        auto best_b = Tensor::empty({size_t(source_count) * pixels * sizeof(Best)}, Device::CUDA, DataType::UInt8);
        auto refined = Tensor::empty({pixels}, Device::CUDA);
        auto output_normal = Tensor::empty({3 * pixels}, Device::CUDA);
        auto confidence = Tensor::empty({pixels}, Device::CUDA);
        const size_t counter_count = 3 + 4 * size_t(source_count);
        auto counters = Tensor::zeros({counter_count}, Device::CUDA, DataType::Int64);
        Tensor diagnostic_indices, ncc_patches;
        if (options.collect_ncc_patches && !options.diagnostic_pixels.empty()) {
            std::vector<int> indices(pixels, -1);
            for (size_t i = 0; i < options.diagnostic_pixels.size(); ++i)
                indices[options.diagnostic_pixels[i]] = int(i);
            diagnostic_indices = Tensor::from_vector(indices, {pixels}, Device::CPU).to(Device::CUDA, stream);
            ncc_patches = Tensor::zeros({options.diagnostic_pixels.size() * source_count * candidate_levels * sizeof(LearnedDepthRefineNccPatch)},
                                        Device::CUDA, DataType::UInt8);
            diagnostic_indices.set_stream(stream);
            ncc_patches.set_stream(stream);
        }
        Tensor winning_masks;
        if (!options.diagnostic_pixels.empty())
            winning_masks = Tensor::empty({pixels}, Device::CUDA, DataType::UInt32);
        auto witness_pairs = Tensor::empty({pixels}, Device::CUDA, DataType::UInt32);
        auto summed_costs = Tensor::empty({pixels}, Device::CUDA);
        for (auto* tensor : {&statistics, &curves, &best_a, &best_b, &refined, &output_normal, &confidence, &counters, &witness_pairs, &summed_costs})
            tensor->set_stream(stream);
        if (winning_masks.is_valid())
            winning_masks.set_stream(stream);
        const int pixel_count = int(pixels);
        prepare_reference<<<(pixel_count + 255) / 256, 256, 0, stream>>>(texture.object, width, height,
                                                                         static_cast<ReferenceStatistics*>(statistics.data_ptr()),
                                                                         device_masks);
        check(cudaGetLastError());
        dim3 search_grid((pixel_count + 255) / 256, source_count);
        exhaustive<<<search_grid, 256, 0, stream>>>(texture.object, static_cast<Pose*>(poses.data_ptr()),
                                                    static_cast<ReferenceStatistics*>(statistics.data_ptr()),
                                                    levels.ptr<float>(), seed.ptr<float>(), domain_seed.ptr<float>(), seed_normal.ptr<float>(), width, height, source_count,
                                                    candidate_levels, domain_band_min, domain_band_max,
                                                    static_cast<Best*>(best_a.data_ptr()), curves.ptr<float>(), static_cast<unsigned long long*>(counters.data_ptr()),
                                                    device_masks, diagnostic_indices.is_valid() ? diagnostic_indices.ptr<int>() : nullptr,
                                                    ncc_patches.is_valid() ? static_cast<LearnedDepthRefineNccPatch*>(ncc_patches.data_ptr()) : nullptr);
        check(cudaGetLastError());
        Best* current = static_cast<Best*>(best_a.data_ptr());
        Best* next = static_cast<Best*>(best_b.data_ptr());
        for (int direction = 0; direction < 4; ++direction) {
            propagate<<<search_grid, 256, 0, stream>>>(texture.object, static_cast<Pose*>(poses.data_ptr()),
                                                       static_cast<ReferenceStatistics*>(statistics.data_ptr()),
                                                       levels.ptr<float>(), seed.ptr<float>(), domain_seed.ptr<float>(), seed_normal.ptr<float>(), width, height, current, next, source_count,
                                                       candidate_levels, direction, domain_band_min, domain_band_max, device_masks);
            check(cudaGetLastError());
            std::swap(current, next);
        }
        agreement_gate<<<(pixel_count + 255) / 256, 256, 0, stream>>>(texture.object, static_cast<Pose*>(poses.data_ptr()),
                                                                      static_cast<ReferenceStatistics*>(statistics.data_ptr()),
                                                                      levels.ptr<float>(), seed.ptr<float>(), domain_seed.ptr<float>(), current,
                                                                      curves.ptr<float>(), source_ids.ptr<uint32_t>(), source_count, candidate_levels,
                                                                      options.minimum_agreeing_sources, width, height, domain_band_min,
                                                                      domain_band_max, options.agreement_ratio, options.cost_gate, options.curve_margin, refined.ptr<float>(),
                                                                      confidence.ptr<float>(), seed_normal.ptr<float>(), output_normal.ptr<float>(),
                                                                      static_cast<unsigned long long*>(counters.data_ptr()),
                                                                      winning_masks.is_valid() ? winning_masks.ptr<uint32_t>() : nullptr,
                                                                      witness_pairs.ptr<uint32_t>(), summed_costs.ptr<float>(), device_masks);
        check(cudaGetLastError());
        check(cudaMemcpyAsync(host_counters, counters.data_ptr(), sizeof(host_counters), cudaMemcpyDeviceToHost, stream));
        if (options.collect_diagnostics) {
            host_source_counters.resize(counter_count - 3);
            check(cudaMemcpyAsync(host_source_counters.data(),
                                  static_cast<const unsigned long long*>(counters.data_ptr()) + 3,
                                  host_source_counters.size() * sizeof(unsigned long long), cudaMemcpyDeviceToHost, stream));
        }
        Tensor best_cpu, curves_cpu, winning_masks_cpu, ncc_patches_cpu;
        if (!options.diagnostic_pixels.empty()) {
            const auto* best_storage = current == static_cast<Best*>(best_a.data_ptr()) ? &best_a : &best_b;
            best_cpu = best_storage->to(Device::CPU, stream);
            curves_cpu = curves.to(Device::CPU, stream);
            winning_masks_cpu = winning_masks.to(Device::CPU, stream);
            if (ncc_patches.is_valid())
                ncc_patches_cpu = ncc_patches.to(Device::CPU, stream);
        }
        auto depth_cpu = refined.to(Device::CPU, stream);
        auto confidence_cpu = confidence.to(Device::CPU, stream);
        Tensor normal_cpu, witness_pairs_cpu, summed_costs_cpu;
        if (need_full_outputs) {
            normal_cpu = output_normal.to(Device::CPU, stream);
            witness_pairs_cpu = witness_pairs.to(Device::CPU, stream);
            summed_costs_cpu = summed_costs.to(Device::CPU, stream);
        }
        check(cudaStreamSynchronize(stream));
        LearnedDepthRefineResult result;
        result.depth = depth_cpu.reshape({height, width}).contiguous();
        result.confidence = confidence_cpu.reshape({height, width}).contiguous();
        result.supported = size_t(host_counters[0]);
        result.evaluated = size_t(host_counters[1]);
        result.censored_band_edge = size_t(host_counters[2]);
        if (need_full_outputs) {
            result.normal = normal_cpu.reshape({height, width, 3}).contiguous();
            result.witness_pairs.assign(witness_pairs_cpu.ptr<uint32_t>(), witness_pairs_cpu.ptr<uint32_t>() + pixels);
            result.summed_costs.assign(summed_costs_cpu.ptr<float>(), summed_costs_cpu.ptr<float>() + pixels);
        }
        if (options.collect_diagnostics) {
            result.source_gates.resize(source_count);
            for (int source = 0; source < source_count; ++source) {
                const size_t offset = 4 * size_t(source);
                result.source_gates[source] = {size_t(host_source_counters[offset]), size_t(host_source_counters[offset + 1]),
                                               size_t(host_source_counters[offset + 2]), size_t(host_source_counters[offset + 3])};
            }
        }
        if (!options.diagnostic_pixels.empty()) {
            const auto* best_values = reinterpret_cast<const Best*>(best_cpu.data_ptr());
            const auto* curves_values = curves_cpu.ptr<float>();
            const auto* winning_values = winning_masks_cpu.ptr<uint32_t>();
            result.pixel_diagnostics.reserve(options.diagnostic_pixels.size());
            for (size_t i = 0; i < options.diagnostic_pixels.size(); ++i) {
                const size_t pixel = options.diagnostic_pixels[i];
                LearnedDepthRefinePixelDiagnostics diagnostic;
                diagnostic.pixel = pixel;
                diagnostic.winning_bits = winning_values[pixel];
                diagnostic.sources.resize(source_count);
                for (int source = 0; source < source_count; ++source) {
                    const auto& value = best_values[source * pixels + pixel];
                    auto& output = diagnostic.sources[source];
                    output.depth = value.depth;
                    output.cost = value.cost;
                    output.curve_mean = value.curve_mean;
                    output.curve.resize(candidate_levels);
                    for (int candidate = 0; candidate < candidate_levels; ++candidate)
                        output.curve[candidate] = curves_values[(source * candidate_levels + candidate) * pixels + pixel];
                    if (ncc_patches_cpu.is_valid()) {
                        const auto* patches = static_cast<const LearnedDepthRefineNccPatch*>(ncc_patches_cpu.data_ptr()) +
                                              (i * source_count + source) * candidate_levels;
                        output.patches.assign(patches, patches + candidate_levels);
                    }
                }
                result.pixel_diagnostics.push_back(std::move(diagnostic));
            }
        }
        result.seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - began).count();
        return result;
    }

    namespace {
        Tensor resize_rgb(const Tensor& input, int width, int height) {
            const auto source = input.cpu().contiguous();
            const int source_width = int(source.shape()[1]), source_height = int(source.shape()[0]);
            auto output = Tensor::empty({size_t(height), size_t(width), 3}, Device::CPU, DataType::UInt8);
            const auto* in = source.ptr<uint8_t>();
            auto* out = output.ptr<uint8_t>();
            for (int y = 0; y < height; ++y)
                for (int x = 0; x < width; ++x) {
                    const int sx = std::min(source_width - 1, std::max(0, int((x + .5f) * source_width / width)));
                    const int sy = std::min(source_height - 1, std::max(0, int((y + .5f) * source_height / height)));
                    std::memcpy(out + 3 * (size_t(y) * width + x), in + 3 * (size_t(sy) * source_width + sx), 3);
                }
            return output;
        }

        Tensor resize_mask(const Tensor& input, int source_width, int source_height, int width, int height) {
            const auto source = input.cpu().contiguous();
            if (source.dtype() != DataType::UInt8 || source.ndim() != 2 ||
                int(source.shape()[0]) != source_height || int(source.shape()[1]) != source_width)
                throw std::invalid_argument("Learned depth refinement requires matching HW uint8 exposure masks or none");
            auto output = Tensor::empty({size_t(height), size_t(width)}, Device::CPU, DataType::UInt8);
            const auto* in = source.ptr<uint8_t>();
            auto* out = output.ptr<uint8_t>();
            for (int y = 0; y < height; ++y)
                for (int x = 0; x < width; ++x) {
                    const int sx = std::min(source_width - 1, std::max(0, int((x + .5f) * source_width / width)));
                    const int sy = std::min(source_height - 1, std::max(0, int((y + .5f) * source_height / height)));
                    out[size_t(y) * width + x] = in[size_t(sy) * source_width + sx];
                }
            return output;
        }

        std::vector<float> resize_field(std::span<const float> input, int source_width, int source_height, int width, int height,
                                        int channels) {
            if (source_width == width && source_height == height)
                return std::vector<float>(input.begin(), input.end());
            std::vector<float> output(size_t(width) * height * channels);
            for (int y = 0; y < height; ++y)
                for (int x = 0; x < width; ++x) {
                    const int sx = std::min(source_width - 1, std::max(0, int((x + .5f) * source_width / width)));
                    const int sy = std::min(source_height - 1, std::max(0, int((y + .5f) * source_height / height)));
                    for (int channel = 0; channel < channels; ++channel)
                        output[(size_t(y) * width + x) * channels + channel] = input[(size_t(sy) * source_width + sx) * channels + channel];
                }
            return output;
        }

        LearnedDepthRefineSource scale_source(const LearnedDepthRefineSource& source, int width, int height) {
            if (source.width == width && source.height == height)
                return source;
            auto result = source;
            const float sx = float(width) / source.width, sy = float(height) / source.height;
            result.rgb = resize_rgb(source.rgb, width, height);
            if (source.valid_mask.is_valid())
                result.valid_mask = resize_mask(source.valid_mask, source.width, source.height, width, height);
            result.width = width;
            result.height = height;
            const auto intrinsics = learnedDepthRefineScaleIntrinsics(source, sx, sy);
            result.fx = intrinsics.x;
            result.fy = intrinsics.y;
            result.cx = intrinsics.z;
            result.cy = intrinsics.w;
            return result;
        }

        std::vector<float> upsample_field(std::span<const float> input, int source_width, int source_height, int width, int height,
                                          int channels) {
            return resize_field(input, source_width, source_height, width, height, channels);
        }

        void apply_pyramid_search_band(LearnedDepthRefineOptions& level_options, int size) {
            level_options.pyramid = false;
            if (size == 128) {
                level_options.candidate_count = 33;
                level_options.depth_band_min = .84f;
                level_options.depth_band_max = 1.16f;
            } else if (size == 256) {
                level_options.candidate_count = 17;
                level_options.depth_band_min = .96f;
                level_options.depth_band_max = 1.04f;
            } else {
                level_options.candidate_count = 9;
                level_options.depth_band_min = .985f;
                level_options.depth_band_max = 1.015f;
            }
        }

        void publish_native_pyramid(LearnedDepthRefineResult& result, std::span<const float> seed_depth,
                                    std::span<const float> seed_normal, const LearnedDepthRefineOptions& options,
                                    int width, int height) {
            const size_t pixels = seed_depth.size();
            auto* depth = result.depth.ptr<float>();
            auto* confidence = result.confidence.ptr<float>();
            result.witness_pairs.resize(pixels);
            result.summed_costs.resize(pixels);
            result.supported = 0;
            for (size_t i = 0; i < pixels; ++i) {
                const float lo = options.depth_band_min * seed_depth[i];
                const float hi = options.depth_band_max * seed_depth[i];
                const bool keep = confidence[i] == 1.f && std::isfinite(depth[i]) && depth[i] > 0 &&
                                  std::isfinite(seed_depth[i]) && seed_depth[i] > 0 && depth[i] > lo && depth[i] < hi;
                if (!keep) {
                    depth[i] = seed_depth[i];
                    confidence[i] = 0.f;
                    result.witness_pairs[i] = 0;
                    result.summed_costs[i] = std::numeric_limits<float>::infinity();
                } else
                    ++result.supported;
            }
            result.normal = Tensor::from_vector(std::vector<float>(seed_normal.begin(), seed_normal.end()),
                                                {size_t(height), size_t(width), 3}, Device::CPU);
        }
    } // namespace

    LearnedDepthRefineResult refineLearnedDepth(const LearnedDepthRefineSource& reference,
                                                std::span<const float> seed_depth,
                                                std::span<const float> seed_normal,
                                                std::span<const LearnedDepthRefineSource> sources,
                                                const LearnedDepthRefineOptions& options, cudaStream_t stream) {
        if (!options.pyramid)
            return refineLearnedDepthFlat(reference, seed_depth, seed_depth, seed_normal, sources, options, stream,
                                          options.depth_band_min, options.depth_band_max);
        require_options(options);
        if (reference.width <= 2 * kPatchRadius || reference.height <= 2 * kPatchRadius ||
            seed_depth.size() != size_t(reference.width) * reference.height ||
            seed_normal.size() != seed_depth.size() * 3 || sources.empty() || sources.size() > kMaximumSources ||
            options.minimum_agreeing_sources > int(sources.size()))
            throw std::invalid_argument("Invalid learned depth refinement dimensions or source count");
        if (std::any_of(options.diagnostic_pixels.begin(), options.diagnostic_pixels.end(),
                        [&](size_t pixel) { return pixel >= seed_depth.size(); }))
            throw std::invalid_argument("Invalid learned depth refinement diagnostic pixel");
        require_rgb(reference, reference.width, reference.height);
        require_mask(reference, reference.width, reference.height);
        for (const auto& source : sources) {
            require_rgb(source, reference.width, reference.height);
            require_mask(source, reference.width, reference.height);
        }
        if (seed_depth.size() > size_t(std::numeric_limits<int>::max()))
            throw std::invalid_argument("Refinement image is too large");
        const int maximum_dimension = std::max(reference.width, reference.height);
        const std::array<int, 3> sizes{128, 256, 512};
        LearnedDepthRefineResult result;
        std::vector<float> previous_depth, previous_confidence;
        int previous_width = 0, previous_height = 0;
        const auto began = std::chrono::steady_clock::now();
        for (const int size : sizes) {
            if (size > maximum_dimension)
                continue;
            const float scale = float(size) / maximum_dimension;
            const int width = std::max(11, int(std::lround(reference.width * scale)));
            const int height = std::max(11, int(std::lround(reference.height * scale)));
            const bool is_native = width == reference.width && height == reference.height;
            std::vector<float> level_domain_buf;
            std::span<const float> level_domain = seed_depth;
            if (!is_native) {
                level_domain_buf = resize_field(seed_depth, reference.width, reference.height, width, height, 1);
                level_domain = level_domain_buf;
            }
            std::vector<float> level_seed(level_domain.begin(), level_domain.end());
            if (!previous_depth.empty()) {
                const auto proposal = upsample_field(previous_depth, previous_width, previous_height, width, height, 1);
                const auto support = upsample_field(previous_confidence, previous_width, previous_height, width, height, 1);
                for (size_t i = 0; i < level_seed.size(); ++i)
                    if (support[i] == 1.f && std::isfinite(proposal[i]) && proposal[i] > 0)
                        level_seed[i] = proposal[i];
            }
            LearnedDepthRefineOptions level_options = options;
            apply_pyramid_search_band(level_options, size);
            if (!is_native)
                level_options.diagnostic_pixels.clear();
            if (is_native) {
                result = refineLearnedDepthFlat(reference, level_seed, seed_depth, seed_normal, sources, level_options,
                                                stream, options.depth_band_min, options.depth_band_max, true);
            } else {
                const auto level_reference = scale_source(reference, width, height);
                std::vector<float> level_normal = resize_field(seed_normal, reference.width, reference.height, width, height, 3);
                std::vector<LearnedDepthRefineSource> level_sources;
                level_sources.reserve(sources.size());
                for (const auto& source : sources)
                    level_sources.push_back(scale_source(source, width, height));
                result = refineLearnedDepthFlat(level_reference, level_seed, level_domain, level_normal, level_sources,
                                                level_options, stream, options.depth_band_min, options.depth_band_max, false);
            }
            previous_depth.assign(result.depth.ptr<float>(), result.depth.ptr<float>() + result.depth.numel());
            previous_confidence.assign(result.confidence.ptr<float>(), result.confidence.ptr<float>() + result.confidence.numel());
            previous_width = width;
            previous_height = height;
        }
        if (previous_depth.empty())
            return refineLearnedDepthFlat(reference, seed_depth, seed_depth, seed_normal, sources, options, stream,
                                          options.depth_band_min, options.depth_band_max, true);
        if (previous_width != reference.width || previous_height != reference.height) {
            const auto proposal = upsample_field(previous_depth, previous_width, previous_height, reference.width, reference.height, 1);
            const auto support = upsample_field(previous_confidence, previous_width, previous_height, reference.width, reference.height, 1);
            std::vector<float> native_seed(seed_depth.begin(), seed_depth.end());
            for (size_t i = 0; i < native_seed.size(); ++i)
                if (support[i] == 1.f && std::isfinite(proposal[i]) && proposal[i] > 0 &&
                    std::isfinite(seed_depth[i]) && seed_depth[i] > 0)
                    native_seed[i] = proposal[i];
            LearnedDepthRefineOptions native_options = options;
            apply_pyramid_search_band(native_options, 512);
            result = refineLearnedDepthFlat(reference, native_seed, seed_depth, seed_normal, sources, native_options, stream,
                                            options.depth_band_min, options.depth_band_max, true);
        }
        publish_native_pyramid(result, seed_depth, seed_normal, options, reference.width, reference.height);
        result.seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - began).count();
        return result;
    }

    void releaseLearnedDepthRefineGpuCache() noexcept {
        teardownLayeredTextures();
    }

} // namespace lfs::slam
