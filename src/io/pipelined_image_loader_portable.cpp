/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "core/image_codecs.hpp"
#include "core/image_exr.hpp"
#include "core/image_io.hpp"
#include "core/logger.hpp"
#include "core/path_utils.hpp"
#include "core/shared_image_ops.hpp"
#include "core/tensor_image.hpp"
#include "io/pipelined_image_loader.hpp"
#include "masked_image_fill.hpp"
#include "pipelined_image_loader_detail.hpp"
#include "video/cube_lut_tensor.hpp"

#include <stb_image.h>
#include <zstd.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <memory>
#include <mutex>
#include <new>
#include <stdexcept>
#include <string>
#include <utility>

namespace lfs::io {

    using namespace loader_detail;

    namespace {

        using lfs::core::DataType;
        using lfs::core::Device;
        using lfs::core::Tensor;
        using lfs::core::TensorShape;

        constexpr float UINT8_SCALE = 1.0f / 255.0f;
        constexpr float UINT16_SCALE = 1.0f / 65535.0f;

        using ReleaseFn = void (*)(void*);

        TensorShape image_shape(const int height, const int width, const int channels) {
            if (channels == 1)
                return TensorShape({static_cast<size_t>(height), static_cast<size_t>(width)});
            return TensorShape({static_cast<size_t>(height), static_cast<size_t>(width),
                                static_cast<size_t>(channels)});
        }

        // Takes ownership of a decoder allocation of 8-bit samples.
        Tensor host_uint8(void* const data, TensorShape shape, const ReleaseFn release) {
            return Tensor::from_external_owner(data, std::move(shape), Device::CPU, DataType::UInt8,
                                               std::shared_ptr<void>(data, release));
        }

        // Takes ownership of decoded interleaved 8-bit samples and returns them
        // planar, so the device copy needs no transpose.
        Tensor host_uint8_planar(void* const data, const int height, const int width, const int channels,
                                 const ReleaseFn release) {
            const std::unique_ptr<void, ReleaseFn> owner(data, release);
            const size_t pixels = static_cast<size_t>(height) * static_cast<size_t>(width);
            const auto c = static_cast<size_t>(channels);
            auto planar = Tensor::empty_pageable_host(
                TensorShape({c, static_cast<size_t>(height), static_cast<size_t>(width)}), DataType::UInt8);
            const auto* const src = static_cast<const uint8_t*>(data);
            auto* const dst = planar.ptr<uint8_t>();
            for (size_t ch = 0; ch < c; ++ch) {
                uint8_t* const plane = dst + ch * pixels;
                for (size_t i = 0; i < pixels; ++i)
                    plane[i] = src[i * c + ch];
            }
            return planar;
        }

        // 16-bit samples have no tensor dtype; Int32 holds them exactly.
        Tensor host_uint16(void* const data, TensorShape shape, const ReleaseFn release) {
            const std::unique_ptr<void, ReleaseFn> owner(data, release);
            auto widened = Tensor::empty_pageable_host(std::move(shape), DataType::Int32);
            std::copy_n(static_cast<const uint16_t*>(data), widened.numel(), widened.ptr<int32_t>());
            return widened;
        }

        // Upload slots are reused only after the previous copy completed.
        Tensor to_device(lfs::core::TensorUpload& upload, const Tensor& host) {
            upload.wait();
            auto device = Tensor::empty(host.shape(), Device::GPU, host.dtype());
            upload.enqueue(device, host);
            // The upload retains its source; GPU consumers follow the
            // destination timeline without blocking this decode worker.
            return device;
        }

        Tensor float_to_uint8(const Tensor& image) {
            return image.clamp(0.0f, 1.0f).mul(255.0f).add(0.5f).to(DataType::UInt8).contiguous();
        }

        // The Int32 samples a 16-bit image is rounded to.
        Tensor to_uint16_grid(const Tensor& image) {
            return image.clamp(0.0f, 1.0f).mul(65535.0f).add(0.5f).to(DataType::Int32);
        }

        // Converts a float image decoded with decode_params_for(params) and only then rounds it to the
        // requested format. Returns the 16-bit grid of a rounded float image, for a lossless cache.
        Tensor apply_requested_input_lut(Tensor& image, const LoadParams& params) {
            if (!params.input_lut)
                return {};
            video::applyCubeLut(image, *params.input_lut);
            if (params.output_uint8) {
                image = float_to_uint8(image);
                return {};
            }
            if (params.decode_float)
                return {};
            auto grid = to_uint16_grid(image);
            image = grid.to(DataType::Float32).div(65535.0f);
            return grid;
        }

        lfs::core::UndistortParams undistort_for(const lfs::core::UndistortParams& params,
                                                 const Tensor& image,
                                                 const int resize_factor, const int max_width) {
            const size_t rank = image.ndim();
            return lfs::core::prepare_undistort_params(
                params,
                static_cast<int>(image.shape()[rank - 1]),
                static_cast<int>(image.shape()[rank - 2]),
                resize_factor, max_width);
        }

        constexpr std::array<uint8_t, 8> PNG_SIGNATURE{137, 80, 78, 71, 13, 10, 26, 10};

        bool is_png(const std::vector<uint8_t>& bytes) {
            return bytes.size() >= PNG_SIGNATURE.size() && std::equal(PNG_SIGNATURE.begin(), PNG_SIGNATURE.end(), bytes.begin());
        }

        // A lossless prepared PNG's 16-bit samples as Int32 [planes, H, W]: the first planes of the
        // RGB the decoder expands gray to. An image whose RGB samples exceed max_bytes is rejected
        // before they are allocated.
        Tensor decode_prepared_png(const std::vector<uint8_t>& bytes, const size_t planes, const size_t max_bytes) {
            constexpr size_t channels = 3;
            if (!is_png(bytes))
                throw std::runtime_error("invalid prepared PNG bytes");
            struct BoundedPixels {
                size_t limit;
                std::vector<uint16_t> values;
            } pixels{max_bytes, {}};
            lfs::core::image_codecs::DecodeTarget target;
            target.channels = channels;
            target.sample_type = lfs::core::image_codecs::SampleType::UInt16;
            target.user = &pixels;
            target.allocate = [](size_t size, void* user) -> void* {
                auto& buffer = *static_cast<BoundedPixels*>(user);
                if (size > buffer.limit)
                    return nullptr;
                buffer.values.resize(size / sizeof(uint16_t));
                return buffer.values.data();
            };
            lfs::core::image_codecs::Probe decoded;
            std::string error;
            if (!lfs::core::image_codecs::decode_memory_to_buffer(bytes.data(), bytes.size(), target, decoded, error))
                throw std::runtime_error("invalid prepared PNG bytes: " + error);
            const size_t plane = size_t(decoded.width) * size_t(decoded.height);
            if (decoded.width <= 0 || decoded.height <= 0 || pixels.values.size() != plane * channels)
                throw std::runtime_error("invalid prepared PNG layout");
            auto host = Tensor::empty_pageable_host({planes, size_t(decoded.height), size_t(decoded.width)}, DataType::Int32);
            auto* dst = host.ptr<int32_t>();
            for (size_t i = 0; i < plane; ++i)
                for (size_t ch = 0; ch < planes; ++ch)
                    dst[ch * plane + i] = pixels.values[i * channels + ch];
            return host;
        }

        // Inversion precedes binarization; threshold compares with >=.
        Tensor finish_mask(Tensor mask, const MaskParams& params) {
            const auto backend = lfs::core::gpu_backend_of(mask).value_or(lfs::core::default_gpu_backend());
            const auto* const ops = lfs::core::shared_image_ops(backend);
            if (params.invert && ops && ops->mask)
                ops->mask(mask, lfs::gpu_ops::MaskTransform::Invert, 0.0f);
            if (params.threshold > 0.0f && ops && ops->mask)
                ops->mask(mask, lfs::gpu_ops::MaskTransform::Threshold, params.threshold);
            else
                mask = mask.clamp(0.0f, 1.0f);
            return mask.contiguous();
        }

        struct DecodedRgba {
            Tensor rgb;
            Tensor alpha;      // Float32 [H, W] on the 16-bit grid,
            Tensor alpha_grid; // whose Int32 samples a lossless cache keeps.
        };

        // `source` is decode_params_for(params): an input LUT gets the colors at full precision.
        // A fill classifies the source alpha, then the resized alpha, and the warped alpha after a warp.
        DecodedRgba decode_rgba(const std::filesystem::path& path,
                                const LoadParams& params,
                                const LoadParams& source,
                                const bool decode_16bit,
                                const bool decode_float,
                                const lfs::core::MaskSampling alpha_sampling,
                                const bool alpha_is_transparency,
                                const MaskedImageFill* const fill = nullptr) {
            if (params.sharpen.enabled())
                throw std::invalid_argument("Sharpening training images needs the CUDA image loader");
            const auto rgba = load_rgba_image_cpu_decoded(path, params.undistort ? 1 : params.resize_factor,
                                                          params.undistort ? 0 : params.max_width, nullptr,
                                                          decode_16bit, !alpha_is_transparency, fill,
                                                          params.undistort ? lfs::core::MaskSampling::Continuous : alpha_sampling,
                                                          false, decode_float);
            Tensor rgb = rgba.slice(0, 0, 3).contiguous();
            if (source.output_uint8)
                rgb = float_to_uint8(rgb);
            Tensor alpha = rgba.slice(0, 3, 4).squeeze(0).contiguous();
            if (params.undistort) {
                if (source.output_uint8)
                    rgb = rgb.to(DataType::Float32).div(255.0f);
                const auto scaled = undistort_for(*params.undistort, alpha, params.resize_factor, params.max_width);
                rgb = lfs::core::undistort_image(rgb.contiguous(), scaled, nullptr);
                alpha = lfs::core::undistort_mask_area(alpha.contiguous(), scaled, nullptr, alpha_sampling);
                if (source.output_uint8)
                    rgb = float_to_uint8(rgb);
                if (fill) {
                    MaskedImageFill warped = *fill;
                    warped.alpha = false;
                    warped.mask = alpha;
                    warped.resize_factor = 1;
                    warped.max_width = 0;
                    fill_masked_planar_image(rgb, warped);
                }
            }
            apply_requested_input_lut(rgb, params);
            auto alpha_grid = to_uint16_grid(alpha);
            alpha = alpha_grid.to(DataType::Float32).div(65535.0f);
            return {rgb.contiguous(), alpha, alpha_grid};
        }

        // Run-local lossless storage of the prepared tensor. The normal/depth flag
        // supplies the channel count. A resized integer prior uses the same 16-bit
        // sample grid as the other loader, while float depth retains its range.
        using PriorDimensions = std::array<uint32_t, 2>;
        std::shared_ptr<std::vector<uint8_t>> encode_prior_cache(const Tensor& prior, bool quantize, bool normal) {
            auto stored = prior;
            if (quantize) {
                if (normal)
                    stored = stored.mul(0.5f).add(0.5f);
                stored = stored.clamp(0.0f, 1.0f).mul(65535.0f).add(0.5f).to(DataType::Int32).to(DataType::Float32).mul(UINT16_SCALE);
                if (normal)
                    stored = stored.mul(2.0f).sub(1.0f);
            }
            const auto host = stored.contiguous().to_pageable_host();
            const PriorDimensions dims{uint32_t(host.size(host.ndim() - 2)), uint32_t(host.size(host.ndim() - 1))};
            auto bytes = std::make_shared<std::vector<uint8_t>>(sizeof(dims) + ZSTD_compressBound(host.bytes()));
            std::memcpy(bytes->data(), dims.data(), sizeof(dims));
            const auto written = ZSTD_compress(bytes->data() + sizeof(dims), bytes->size() - sizeof(dims),
                                               host.data_ptr(), host.bytes(), 1);
            if (ZSTD_isError(written))
                throw std::runtime_error(ZSTD_getErrorName(written));
            bytes->resize(sizeof(dims) + written);
            bytes->shrink_to_fit();
            return bytes;
        }

        Tensor decode_prior_cache(const std::vector<uint8_t>& bytes, bool normal, lfs::core::TensorUpload& upload) {
            PriorDimensions dims{};
            if (bytes.size() <= sizeof(dims))
                throw std::runtime_error("Truncated prior cache");
            std::memcpy(dims.data(), bytes.data(), sizeof(dims));
            const auto [height, width] = dims;
            const uint64_t pixels = uint64_t(width) * height;
            const auto* payload = bytes.data() + sizeof(dims);
            const size_t size = bytes.size() - sizeof(dims);
            if (!pixels || pixels > INT32_MAX || ZSTD_getFrameContentSize(payload, size) != pixels * (normal ? 3 : 1) * sizeof(float))
                throw std::runtime_error("Invalid prior cache dimensions");
            auto host = Tensor::empty_pageable_host(normal ? TensorShape{3, height, width} : TensorShape{height, width}, DataType::Float32);
            if (ZSTD_decompress(host.data_ptr(), host.bytes(), payload, size) != host.bytes())
                throw std::runtime_error("Invalid prior cache payload");
            return to_device(upload, host);
        }

        // Normal maps store v = n * 0.5 + 0.5, optionally through the sRGB display transform.
        Tensor decode_normal_prior(const Tensor& samples,
                                   const float scale,
                                   const bool srgb,
                                   const bool flip_yz,
                                   const std::array<float, 9>* world_to_camera) {
            Tensor encoded = samples.permute({2, 0, 1}).to(DataType::Float32).mul(scale);
            if (srgb) {
                encoded = Tensor::where(encoded.le(0.04045f),
                                        encoded.div(12.92f),
                                        encoded.add(0.055f).div(1.055f).pow(2.4f));
            }
            encoded = encoded.mul(2.0f).sub(1.0f);
            Tensor x = encoded.slice(0, 0, 1);
            Tensor y = encoded.slice(0, 1, 2);
            Tensor z = encoded.slice(0, 2, 3);
            if (flip_yz) {
                y = y.neg();
                z = z.neg();
            }
            if (world_to_camera) {
                const auto& m = *world_to_camera;
                const auto row = [&](const size_t r) {
                    return x.mul(m[r * 3]).add(y.mul(m[r * 3 + 1])).add(z.mul(m[r * 3 + 2]));
                };
                return Tensor::cat({row(0), row(1), row(2)}, 0).contiguous();
            }
            return Tensor::cat({x, y, z}, 0).contiguous();
        }

    } // namespace

    bool PipelinedImageLoader::uses_portable_prepared_cache(const LoadParams& params) const {
        if (!params.undistort || params.skip_blob_cache || params.masked_fill)
            return false;
        if (!caches_losslessly(params) && !params.decode_float)
            return true;
        if (params.output_uint8)
            return false;
        if (params.undistort->dst_width <= 0 || params.undistort->dst_height <= 0)
            return false;
        const auto grid = lfs::core::compute_undistort_grid(*params.undistort, params.resize_factor, params.max_width);
        const size_t sample_bytes = params.decode_float ? sizeof(float) : sizeof(uint16_t);
        // Bound the extra interleaved RGB staging image as well as encoded extent.
        // Large outputs keep the original path rather than repeatedly building
        // an optional cache that may exhaust its byte limit.
        return grid.width > 0 && grid.height > 0 &&
               uint64_t(grid.width) * uint64_t(grid.height) <= PORTABLE_CACHE_MAX_BYTES / (3 * sample_bytes);
    }

    void PipelinedImageLoader::warn_portable_cache_failure(const std::string_view message) {
        if (!portable_cache_warning_logged_.exchange(true))
            LOG_WARN("[PipelinedImageLoader] Optional prepared image cache unavailable: {}; continuing with source image preparation", message);
    }

    void PipelinedImageLoader::cache_portable_prepared_image(
        const std::string& key, const Tensor& image, const size_t max_output_bytes, const bool lossless) {
        // Cache failure must never replace or invalidate the already prepared image.
        try {
            if (!running_.load(std::memory_order_acquire))
                return;
            if (lossless && image.dtype() == DataType::Int32) {
                if (image.ndim() != 3 || (image.shape()[0] != 3 && image.shape()[0] != 1))
                    throw std::runtime_error("prepared PNG cache expects UInt16 RGB or gray");
                const auto pixels = image.to_pageable_host();
                const size_t channels = pixels.shape()[0];
                const size_t width = pixels.shape()[2], height = pixels.shape()[1], plane = width * height;
                std::vector<uint16_t> interleaved(pixels.numel());
                const auto* src = pixels.ptr<int32_t>();
                for (size_t i = 0; i < plane; ++i)
                    for (size_t ch = 0; ch < channels; ++ch) {
                        const auto value = src[ch * plane + i];
                        if (value < 0 || value > 65535)
                            throw std::runtime_error("prepared PNG cache sample is outside the UInt16 grid");
                        interleaved[i * channels + ch] = static_cast<uint16_t>(value);
                    }
                lfs::core::image_codecs::PngEncodeOptions options;
                options.compression_level = 3;
                options.max_output_bytes = max_output_bytes;
                std::vector<uint8_t> bytes;
                const auto status = lfs::core::image_codecs::encode_png_memory(
                    {reinterpret_cast<const uint8_t*>(interleaved.data()), interleaved.size() * sizeof(uint16_t)},
                    static_cast<int>(width), static_cast<int>(height), static_cast<int>(channels), 16,
                    width * channels * sizeof(uint16_t), bytes, options);
                if (!status) {
                    LOG_DEBUG("[PipelinedImageLoader] Optional prepared image cache PNG encoding failed for {}: {}", key, status.error().detail());
                    warn_portable_cache_failure(status.error().detail());
                    return;
                }
                if (!running_.load(std::memory_order_acquire))
                    return;
                bytes.shrink_to_fit();
                put_in_jpeg_cache(key, std::make_shared<std::vector<uint8_t>>(std::move(bytes)));
                return;
            }
            if (lossless) {
                if (image.dtype() != DataType::Float32 || image.ndim() != 3 || image.shape()[0] != 3)
                    throw std::runtime_error("prepared EXR cache expects Float32 RGB");
                // Explicit decode_float requests retain their native values.
                // Training currently uses the UInt16 grid branch above.
                const auto pixels = image.to_pageable_host();
                const size_t width = pixels.shape()[2], height = pixels.shape()[1];
                const size_t plane = width * height;
                std::vector<float> interleaved(pixels.numel());
                const auto* src = pixels.ptr<float>();
                for (size_t i = 0; i < plane; ++i)
                    for (size_t ch = 0; ch < 3; ++ch)
                        interleaved[i * 3 + ch] = src[ch * plane + i];
                lfs::core::image_codecs::ExrEncodeOptions options;
                options.precision = lfs::core::image_codecs::ExrSampleType::Float;
                options.cancelled = [this] { return !running_.load(std::memory_order_acquire); };
                std::vector<uint8_t> bytes;
                const auto status = lfs::core::image_codecs::encode_exr_memory(
                    {static_cast<int>(width), static_cast<int>(height), 3, width * 3 * sizeof(float), {reinterpret_cast<const uint8_t*>(interleaved.data()), interleaved.size() * sizeof(float)}},
                    bytes, options, max_output_bytes);
                if (!status) {
                    if (status.error().code() == lfs::ErrorCode::Cancelled)
                        return;
                    LOG_DEBUG("[PipelinedImageLoader] Optional prepared image cache EXR encoding failed for {}: {}", key, status.error().detail());
                    warn_portable_cache_failure(status.error().detail());
                    return;
                }
                bytes.shrink_to_fit();
                put_in_jpeg_cache(key, std::make_shared<std::vector<uint8_t>>(std::move(bytes)));
                return;
            }
            // Match the existing derived RGB cache: truncate normalized floats
            // to bytes and preserve full chroma at the configured JPEG quality.
            auto pixels = (image.dtype() == DataType::UInt8
                               ? image
                               : image.mul(255.0f).clamp(0.0f, 255.0f).to(DataType::UInt8))
                              .to_pageable_host();
            const size_t width = pixels.shape()[2], height = pixels.shape()[1];
            const size_t plane = width * height;
            std::vector<uint8_t> interleaved(pixels.numel());
            const auto* src = pixels.ptr<uint8_t>();
            for (size_t i = 0; i < plane; ++i)
                for (size_t ch = 0; ch < 3; ++ch)
                    interleaved[i * 3 + ch] = src[ch * plane + i];
            lfs::core::image_codecs::JpegEncodeOptions options;
            options.quality = config_.cache_jpeg_quality;
            options.full_chroma = true;
            options.max_output_bytes = max_output_bytes;
            std::vector<uint8_t> bytes;
            const auto status = lfs::core::image_codecs::encode_jpeg_memory(
                interleaved, static_cast<int>(width), static_cast<int>(height), 3,
                width * 3, bytes, options);
            if (!status) {
                LOG_DEBUG("[PipelinedImageLoader] Optional prepared image cache JPEG encoding failed for {}: {}", key, status.error().detail());
                warn_portable_cache_failure(status.error().detail());
                return;
            }
            bytes.shrink_to_fit();
            put_in_jpeg_cache(key, std::make_shared<std::vector<uint8_t>>(std::move(bytes)));
        } catch (const std::exception& e) {
            LOG_DEBUG("[PipelinedImageLoader] Optional prepared image cache store failed for {}: {}", key, e.what());
            warn_portable_cache_failure(e.what());
        }
    }

    // The prepared-image policy: lossy JPEG for 8-bit, PNG16 for 16-bit samples and input LUT results, nothing
    // for float decodes, the bytes of either of those, or requests that skip the blob cache.
    bool PipelinedImageLoader::caches_portable_filled_rgb(const LoadParams& params) const {
        return !params.skip_blob_cache && !params.decode_float && !(caches_losslessly(params) && params.output_uint8);
    }

    void PipelinedImageLoader::cache_portable_filled_rgb(const std::string& key, const Tensor& image,
                                                         const LoadParams& params) {
        if (!caches_losslessly(params)) {
            cache_portable_prepared_image(key, image);
            return;
        }
        // The staging bound of prepared warps.
        if (image.shape()[1] * image.shape()[2] > PORTABLE_CACHE_MAX_BYTES / (3 * sizeof(uint16_t)))
            return;
        Tensor grid;
        try {
            grid = to_uint16_grid(image);
        } catch (const std::exception& e) {
            LOG_DEBUG("[PipelinedImageLoader] Optional prepared image cache store failed for {}: {}", key, e.what());
            warn_portable_cache_failure(e.what());
            return;
        }
        cache_portable_prepared_image(key, grid, PORTABLE_PNG_CACHE_MAX_BYTES, true);
    }

    lfs::core::Tensor PipelinedImageLoader::decode_portable_filled_rgb(const std::vector<uint8_t>& bytes,
                                                                       const LoadParams& params,
                                                                       lfs::core::TensorUpload& upload) {
        {
            std::lock_guard stats_lock(stats_mutex_);
            ++stats_.cpu_decode_calls;
        }
        if (is_png(bytes))
            return to_device(upload, decode_prepared_png(bytes, 3, PORTABLE_CACHE_MAX_BYTES)).to(DataType::Float32).div(65535.0f);
        auto [data, width, height, channels] = lfs::core::load_image_from_memory(bytes.data(), bytes.size(), 1, 0);
        if (!data)
            throw std::runtime_error("invalid prepared JPEG bytes");
        const auto host = host_uint8_planar(data, height, width, channels, lfs::core::free_image);
        if (channels != 3)
            throw std::runtime_error("prepared JPEG is not RGB");
        auto image = to_device(upload, host);
        return params.output_uint8 ? image : image.to(DataType::Float32).mul(UINT8_SCALE);
    }

    lfs::core::Tensor PipelinedImageLoader::decode_portable_alpha(const std::vector<uint8_t>& bytes, const size_t width,
                                                                  const size_t height, lfs::core::TensorUpload& upload) {
        const auto samples = decode_prepared_png(bytes, 1, width * height * 3 * sizeof(uint16_t));
        if (samples.shape()[1] != height || samples.shape()[2] != width)
            throw std::runtime_error("prepared alpha does not match its image");
        // The cold alpha divides the same samples on the GPU.
        return to_device(upload, samples).to(DataType::Float32).div(65535.0f).squeeze(0).contiguous();
    }

    lfs::core::Tensor PipelinedImageLoader::decode_portable_rgb(
        const std::filesystem::path& path,
        const LoadParams& params,
        lfs::core::TensorUpload& upload,
        const std::vector<uint8_t>* const encoded) {
        // Sharpening runs in the CUDA loader only; training setup rejects it on other backends.
        if (params.sharpen.enabled())
            throw std::invalid_argument("Sharpening training images needs the CUDA image loader");
        {
            std::lock_guard stats_lock(stats_mutex_);
            ++stats_.cpu_decode_calls;
        }
        // Preserve the existing lossy JPEG policy for 8-bit RGB. High-precision
        // Quantized results use PNG16, explicit floats EXR; evaluation and mask filling bypass.
        std::string prepared_key;
        const bool lossless_cache = caches_losslessly(params) || params.decode_float;
        if (uses_portable_prepared_cache(params)) {
            try {
                prepared_key = make_cache_key(path, params);
                const auto cached = prepared_key.empty() ? nullptr : load_cached_jpeg_blob(prepared_key, params);
                if (cached) {
                    const auto grid = lfs::core::compute_undistort_grid(*params.undistort, params.resize_factor, params.max_width);
                    Tensor host;
                    if (lossless_cache && !params.decode_float) {
                        host = decode_prepared_png(*cached, 3, size_t(grid.width) * grid.height * 3 * sizeof(uint16_t));
                        if (host.shape()[2] != size_t(grid.width) || host.shape()[1] != size_t(grid.height))
                            throw std::runtime_error("prepared PNG dimensions do not match the requested warp");
                    } else if (lossless_cache) {
                        lfs::core::image_codecs::Image decoded;
                        std::string error;
                        const size_t decoded_limit = size_t(grid.width) * grid.height * 4 * sizeof(float);
                        if (!lfs::core::image_codecs::decode_exr_memory(*cached, decoded, error, 1, decoded_limit))
                            throw std::runtime_error("invalid prepared EXR bytes: " + error);
                        if (decoded.width != grid.width || decoded.height != grid.height || decoded.channels != 4 ||
                            decoded.sample_type != lfs::core::image_codecs::SampleType::Float32)
                            throw std::runtime_error("prepared EXR layout does not match the requested warp");
                        host = Tensor::empty_pageable_host({3, size_t(grid.height), size_t(grid.width)}, DataType::Float32);
                        auto* dst = host.ptr<float>();
                        const size_t plane = size_t(grid.width) * grid.height;
                        for (size_t i = 0; i < plane; ++i)
                            for (size_t ch = 0; ch < 3; ++ch) {
                                std::memcpy(dst + ch * plane + i, decoded.data.data() + (i * 4 + ch) * sizeof(float), sizeof(float));
                                // Our encoder only accepts finite samples. A
                                // nonfinite cached value cannot be its output.
                                if (!std::isfinite(dst[ch * plane + i]))
                                    throw std::runtime_error("prepared EXR contains a nonfinite sample");
                            }
                    } else {
                        auto [data, width, height, channels] = lfs::core::load_image_from_memory(cached->data(), cached->size(), 1, 0);
                        if (!data)
                            throw std::runtime_error("invalid prepared JPEG bytes");
                        host = host_uint8_planar(data, height, width, channels, lfs::core::free_image);
                        if (channels != 3 || width != grid.width || height != grid.height)
                            throw std::runtime_error("prepared JPEG dimensions do not match the requested warp");
                    }
                    auto image = to_device(upload, host);
                    if (lossless_cache && !params.decode_float)
                        image = image.to(DataType::Float32).div(65535.0f);
                    else if (!lossless_cache && !params.output_uint8)
                        image = image.to(DataType::Float32).mul(UINT8_SCALE);
                    {
                        std::lock_guard stats_lock(stats_mutex_);
                        ++stats_.hot_path_hits;
                    }
                    // The upload retains only this small prepared CPU image;
                    // consumers follow its fence without blocking this worker.
                    return image;
                }
            } catch (const std::exception& e) {
                LOG_DEBUG("[PipelinedImageLoader] Optional prepared image cache read failed for {}: {}", lfs::core::path_to_utf8(path), e.what());
                if (!prepared_key.empty())
                    invalidate_cache_entry(prepared_key);
                warn_portable_cache_failure(e.what());
            }
        }
        if (params.input_lut)
            warn_about_8bit_input_lut(path, warned_8bit_input_lut_);
        // An input LUT gets the image at full precision. The bytes of a JPEG hold all of its precision.
        auto source = decode_params_for(params);
        if (params.input_lut && encoded && !params.masked_fill)
            source.decode_16bit = params.decode_16bit;
        const auto finished = [&](Tensor image) {
            apply_requested_input_lut(image, params);
            return image;
        };
        const bool float_decode = decodes_float(path, source);
        // A masked fill must be applied to the original samples before any resize.
        if (!source.undistort && !float_decode && (!encoded || source.masked_fill))
            return finished(load_rgb_decoded_ahead(path, source, decodes_16bit(source)));
        Tensor host;
        if (float_decode || (source.undistort && decodes_16bit(source))) {
            auto ahead = take_decoded_ahead(path, HostDecodeKind::Float32);
            auto [data, width, height, channels] = ahead
                                                       ? std::tuple{static_cast<float*>(ahead->data.release()), ahead->width, ahead->height, ahead->channels}
                                                       : lfs::core::load_image_float(path);
            if (!data)
                throw std::runtime_error("Failed to decode image: " + lfs::core::path_to_utf8(path));
            const std::unique_ptr<float, decltype(&lfs::core::free_image_float)> owner(data, lfs::core::free_image_float);
            host = Tensor::from_blob(data, {static_cast<size_t>(height), static_cast<size_t>(width), static_cast<size_t>(channels)}, lfs::core::Device::CPU, DataType::Float32).clone();
            if (channels <= 2) {
                auto gray = host.slice(2, 0, 1);
                host = Tensor::cat({gray, gray, gray}, 2);
            } else if (channels == 4) {
                host = host.slice(2, 0, 3);
            }
            if (source.masked_fill) {
                host = host.contiguous();
                fill_masked_image_host(host, false, *source.masked_fill);
            }
            host = host.permute({2, 0, 1}).contiguous();
        } else if (decodes_16bit(source)) {
            auto [data, width, height, channels] = lfs::core::load_image_u16(path, source.resize_factor, source.max_width);
            if (!data)
                throw std::runtime_error("Failed to decode image: " + lfs::core::path_to_utf8(path));
            host = host_uint16(data, image_shape(height, width, channels), lfs::core::free_image)
                       .permute({2, 0, 1})
                       .contiguous();
        } else {
            auto ahead = source.undistort ? take_decoded_ahead(path, HostDecodeKind::UInt8) : std::nullopt;
            auto [data, width, height, channels] =
                ahead ? std::tuple{static_cast<unsigned char*>(ahead->data.release()), ahead->width, ahead->height, ahead->channels}
                : encoded != nullptr
                    ? lfs::core::load_image_from_memory(encoded->data(), encoded->size(), 1, 0)
                    : lfs::core::load_image(path, 1, 0);
            if (!data)
                throw std::runtime_error("Failed to decode image: " + lfs::core::path_to_utf8(path));
            std::unique_ptr<void, ReleaseFn> owner(data, lfs::core::free_image);
            // Only a full-resolution warp source gets here with a fill.
            if (source.masked_fill)
                fill_masked_image_host(data, width, height, channels, false, *source.masked_fill);

            if (!source.undistort) {
                const auto [target_w, target_h] = lfs::core::resized_image_dimensions(width, height, source.resize_factor, source.max_width);
                if (target_w != width || target_h != height) {
                    // A JPEG served from the compressed source cache follows the same
                    // Lanczos-2 filter and byte rounding as a freshly decoded image.
                    auto pixels = to_device(upload, host_uint8(owner.release(), image_shape(height, width, channels), lfs::core::free_image));
                    const auto* ops = lfs::core::shared_image_ops(config_.backend);
                    auto resized = ops->resize(pixels, target_h, target_w, lfs::gpu_ops::Resample::LanczosRGB, 2);
                    if (!source.output_uint8)
                        return finished(std::move(resized));
                    auto result = Tensor::empty(resized.shape(), Device::GPU, DataType::UInt8);
                    ops->convert(resized, result, lfs::gpu_ops::ImageConversion::F32CHWToU8CHW,
                                 target_h, target_w, channels, {});
                    return result;
                }
            }
            // Planar bytes avoid a second device image and a per-step GPU transpose.
            host = host_uint8_planar(owner.release(), height, width, channels, lfs::core::free_image);
        }
        // One undistortion warp at a time: a full-resolution warp can keep the GPU busy
        // for a second or more, and everything submitted later, the viewer's frames
        // included, waits behind all queued warps. CPU decoding stays parallel.
        std::unique_lock<std::mutex> warp_lock;
        if (source.undistort)
            warp_lock = std::unique_lock(portable_warp_mutex_);
        Tensor image = to_device(upload, host);
        if (!source.undistort && float_decode) {
            const auto [target_width, target_height] = lfs::core::resized_image_dimensions(static_cast<int>(image.shape()[2]), static_cast<int>(image.shape()[1]), source.resize_factor, source.max_width);
            if (target_width != static_cast<int>(image.shape()[2]) || target_height != static_cast<int>(image.shape()[1]))
                image = lfs::core::shared_image_ops(config_.backend)->resize(image, target_height, target_width, lfs::gpu_ops::Resample::LanczosFloatCHW, 2);
            if (source.output_uint8)
                image = float_to_uint8(image);
        } else if (!source.undistort && decodes_16bit(source)) {
            image = image.to(DataType::Float32).mul(UINT16_SCALE);
            if (source.output_uint8)
                image = float_to_uint8(image);
        } else if (!source.undistort && !source.output_uint8) {
            image = image.to(DataType::Float32).mul(UINT8_SCALE);
        }

        Tensor cache_grid;
        if (source.undistort) {
            const bool restore_uint8 = source.output_uint8;
            image = lfs::core::undistort_image(
                image.contiguous(), undistort_for(*source.undistort, image, source.resize_factor, source.max_width), nullptr);
            if (restore_uint8)
                image = float_to_uint8(image);
            else if (!source.decode_float) {
                const auto quantized = to_uint16_grid(image);
                if (!prepared_key.empty() && lossless_cache)
                    cache_grid = quantized;
                image = quantized.to(DataType::Float32).div(65535.0f);
            }
        }
        if (auto grid = apply_requested_input_lut(image, params); grid.is_valid() && !prepared_key.empty())
            cache_grid = std::move(grid);
        image = image.contiguous();
        if (warp_lock.owns_lock()) {
            // Hold the permit until the warp and its full-resolution source retire
            // (cache hits return above), and let the next warp start while this
            // image is encoded for the cache.
            lfs::core::TensorCompletion ready;
            ready.include(image);
            ready.wait();
            upload.wait();
            warp_lock.unlock();
        }
        if (!prepared_key.empty()) {
            // PNG can expand incompressible UInt16 rows. Keep the staging bound,
            // but allow 25% encoded headroom for filter bytes, deflate and chunks.
            const size_t encoded_limit = cache_grid.is_valid() ? PORTABLE_PNG_CACHE_MAX_BYTES
                                                               : PORTABLE_CACHE_MAX_BYTES;
            cache_portable_prepared_image(prepared_key, cache_grid.is_valid() ? cache_grid : image, encoded_limit, lossless_cache);
        }
        return image;
    }

    lfs::core::Tensor PipelinedImageLoader::upload_portable_decoded_u8(
        const std::shared_ptr<const DecodedU8Frame>& frame, lfs::core::TensorUpload& upload) {
        // The upload reads the cached bytes and keeps the frame until it has completed.
        return to_device(upload, Tensor::from_external_owner(
                                     const_cast<uint8_t*>(frame->pixels.get()), frame->shape(), Device::CPU,
                                     DataType::UInt8, std::const_pointer_cast<DecodedU8Frame>(frame)));
    }

    void PipelinedImageLoader::capture_portable_decoded_u8(const PrefetchedImage& item, const Tensor& image) {
        if (!item.keeps_decoded_u8 || image.dtype() != DataType::UInt8 || image.ndim() != 3 || image.shape()[0] != 3 ||
            !admits_decoded_u8_frame(item.cache_key, item.params, image.bytes(), item.loader_generation))
            return;
        try {
            const auto host = std::make_shared<const Tensor>(image.contiguous().to_pageable_host());
            put_in_decoded_u8_cache(
                item.cache_key,
                std::make_shared<DecodedU8Frame>(DecodedU8Frame{
                    .height = host->shape()[1],
                    .width = host->shape()[2],
                    .pixels = std::shared_ptr<const uint8_t[]>(host, host->ptr<uint8_t>())}),
                item.loader_generation);
        } catch (const std::exception& e) {
            LOG_DEBUG("[PipelinedImageLoader] Decoded uint8 cache capture skipped for {}: {}", item.cache_key, e.what());
        }
    }

    // The prepared mask on its byte grid, as Float32 [H, W].
    lfs::core::Tensor PipelinedImageLoader::load_portable_mask(const PrefetchedImage& item, const LoadParams& params) {
        const auto* const ops = lfs::core::shared_image_ops(config_.backend);
        const bool three_class = item.mask_params.sampling == lfs::core::MaskSampling::ThreeClass;
        Tensor mask = load_mask_image_cpu_decoded(item.path, {}).squeeze(0);
        mask = combine_extra_masks(std::move(mask), item.extra_mask_paths, item.mask_params, nullptr);
        const int height = static_cast<int>(mask.shape()[0]);
        const int width = static_cast<int>(mask.shape()[1]);
        if (item.undistort) {
            // The warp classifies three-class source samples itself.
            const auto scaled = undistort_for(*item.undistort, mask, params.resize_factor, params.max_width);
            mask = lfs::core::undistort_mask_area(mask.contiguous(), scaled, nullptr, item.mask_params.sampling);
        } else if (const auto [target_w, target_h] = sidecar_target_size(item, width, height); three_class) {
            mask = lfs::core::resize_three_class_mask(mask.contiguous(), target_h, target_w, nullptr);
        } else if (target_w != width || target_h != height) {
            mask = ops->resize(mask.contiguous(), target_h, target_w, lfs::gpu_ops::Resample::LanczosGray, 2);
        }
        mask = mask.contiguous();
        ops->mask(mask, lfs::gpu_ops::MaskTransform::QuantizeByteGrid, 0.0f);
        return mask;
    }

    // The source-grid mask of a masked fill, on the host: a mask file before an in-memory mask,
    // combined with the camera's extra masks.
    lfs::core::Tensor PipelinedImageLoader::load_portable_fill_mask(const PrefetchedImage& item,
                                                                    lfs::core::TensorUpload& upload) {
        Tensor mask = item.rgb_mask_path ? load_fill_mask(*item.rgb_mask_path) : *item.rgb_mask;
        if (!mask.is_valid() || item.extra_mask_paths.empty())
            return mask;
        if (mask.ndim() == 3)
            mask = mask.squeeze(mask.shape()[0] == 1 ? 0 : 2);
        const auto* const ops = lfs::core::shared_image_ops(config_.backend);
        const size_t height = mask.shape()[0], width = mask.shape()[1];
        if (mask.device() == Device::CPU)
            mask = to_device(upload, mask.contiguous());
        if (mask.dtype() == DataType::UInt8) {
            auto normalized = Tensor::empty(mask.shape(), Device::GPU, DataType::Float32);
            ops->convert(mask.contiguous(), normalized, lfs::gpu_ops::ImageConversion::MaskU8HWToF32HW, height, width, 1, {});
            mask = std::move(normalized);
        } else if (mask.dtype() != DataType::Float32) {
            mask = mask.to(DataType::Float32);
        }
        mask = combine_extra_masks(std::move(mask), item.extra_mask_paths, item.mask_params, nullptr).contiguous();
        // A TIFF keeps more precision than the byte grid of the prepared sidecar mask.
        if ((item.rgb_mask_path && is_tiff_mask_path(*item.rgb_mask_path)) ||
            std::ranges::any_of(item.extra_mask_paths, is_tiff_mask_path))
            ops->mask(mask, lfs::gpu_ops::MaskTransform::QuantizeByteGrid, 0.0f);
        return mask.cpu();
    }

    void PipelinedImageLoader::portable_process_thread_func() {
        const lfs::core::GpuBackendScope backend(config_.backend);
        // A worker upload must not order unrelated prefetched images against
        // the legacy training queue. Consumers follow each image storage fence.
        std::unique_ptr<lfs::core::TensorWorkQueue> queue;
        std::unique_ptr<lfs::core::TensorWorkQueue::Scope> queue_scope;
        if (config_.backend == lfs::core::GpuBackend::Vulkan) {
            queue = std::make_unique<lfs::core::TensorWorkQueue>(config_.backend);
            queue_scope = std::make_unique<lfs::core::TensorWorkQueue::Scope>(*queue);
        }
        lfs::core::TensorUpload upload;
        // An image records the decoder's time per image for the prefetch target, as the CUDA workers record a
        // batch's time per image: its preparation time divided by the images in preparation at once. The time
        // alone grows with the images in preparation, so it would raise the recommendation with the depth it sets.
        struct ImageDecodeTimer {
            explicit ImageDecodeTimer(PipelinedImageLoader& owner)
                : loader(owner),
                  decoding(owner.host_image_decodes_.fetch_add(1, std::memory_order_relaxed) + 1) {
                output_queue_wait = {};
            }
            ~ImageDecodeTimer() {
                loader.host_image_decodes_.fetch_sub(1, std::memory_order_relaxed);
                // Waiting for training to take an image says nothing about decode speed.
                const auto busy = std::chrono::steady_clock::now() - start - output_queue_wait;
                loader.record_decode_latency(std::chrono::duration<double, std::milli>(busy).count() /
                                             static_cast<double>(decoding));
            }
            PipelinedImageLoader& loader;
            const size_t decoding;
            const std::chrono::steady_clock::time_point start = std::chrono::steady_clock::now();
        };
        while (running_) {
            PrefetchedImage item;
            try {
                item = cold_queue_.pop();
            } catch (const std::runtime_error&) {
                break;
            }
            std::optional<ImageDecodeTimer> decode_timer;
            if (!item.is_mask && !item.is_depth && !item.is_normal)
                decode_timer.emplace(*this);
            LoadParams params = item.params;
            params.undistort = item.undistort;
            std::optional<MaskedImageFill> fill;
            const auto alpha_key = [&] {
                return alpha_cache_key(item.path, item.params, item.alpha_mask_params.sampling, item.alpha_is_transparency);
            };

            const auto fail = [&](const std::string& failure) {
                if (item.alpha_as_mask) {
                    try {
                        auto image = decode_portable_rgb(item.path, params, upload);
                        {
                            std::lock_guard<std::mutex> lock(pending_pairs_mutex_);
                            if (auto it = pending_pairs_.find(item.sequence_id);
                                it != pending_pairs_.end() &&
                                it->second.loader_generation == item.loader_generation) {
                                it->second.mask_failed = true;
                                it->second.mask_expected = false;
                            }
                        }
                        try_complete_pair(item.sequence_id, item.loader_generation, std::move(image),
                                          std::nullopt);
                    } catch (const std::exception& e) {
                        LOG_ERROR("[PipelinedImageLoader] RGB fallback also failed {}: {}",
                                  lfs::core::path_to_utf8(item.path), e.what());
                        publish_image_failure(item.sequence_id, item.loader_generation, item.path, e.what());
                    } catch (...) {
                        LOG_ERROR("[PipelinedImageLoader] RGB fallback also failed {}",
                                  lfs::core::path_to_utf8(item.path));
                        publish_image_failure(item.sequence_id, item.loader_generation, item.path,
                                              "non-standard image loader exception");
                    }
                } else if (item.is_mask || item.is_depth || item.is_normal) {
                    std::unique_lock<std::mutex> lock(pending_pairs_mutex_);
                    const auto kind = item.is_mask    ? SidecarKind::Mask
                                      : item.is_depth ? SidecarKind::Depth
                                                      : SidecarKind::Normal;
                    fail_sidecar_locked(item.sequence_id, item.loader_generation, kind, item.path, failure, lock);
                } else {
                    publish_image_failure(item.sequence_id, item.loader_generation, item.path, failure);
                }
            };

            try {
                if (item.is_cache_hit && (item.is_normal || item.is_depth)) {
                    try {
                        auto prior = decode_prior_cache(*item.jpeg_data, item.is_normal, upload);
                        if (item.is_normal && !item.prior_own_size)
                            prior = lfs::core::shared_image_ops(config_.backend)->resize(prior, int(prior.size(1)), int(prior.size(2)), lfs::gpu_ops::Resample::NormalPrior, 2);
                        if (item.is_depth)
                            try_complete_pair(item.sequence_id, item.loader_generation, {}, {}, std::move(prior));
                        else
                            try_complete_pair(item.sequence_id, item.loader_generation, {}, {}, {}, std::move(prior));
                        continue;
                    } catch (const std::exception& e) {
                        LOG_DEBUG("Prepared prior cache read failed for {}: {}", item.cache_key, e.what());
                        invalidate_cache_entry(item.cache_key);
                        warn_portable_cache_failure(e.what());
                    }
                } else if (item.is_cache_hit) {
                    // Finished uint8 RGB, or masked RGB prepared on an earlier visit, with its alpha for an alpha mask.
                    Tensor rgb, alpha;
                    try {
                        rgb = item.decoded_u8 ? upload_portable_decoded_u8(item.decoded_u8, upload)
                                              : decode_portable_filled_rgb(*item.jpeg_data, params, upload);
                        if (item.alpha_as_mask)
                            alpha = decode_portable_alpha(*item.alpha_data, rgb.shape()[2], rgb.shape()[1], upload);
                    } catch (const std::exception& e) {
                        // A damaged entry is dropped, and the source is prepared again below.
                        LOG_DEBUG("[PipelinedImageLoader] Optional prepared image cache read failed for {}: {}",
                                  lfs::core::path_to_utf8(item.path), e.what());
                        decoded_u8_cache_.erase(item.cache_key);
                        item.decoded_u8.reset();
                        if (item.jpeg_data)
                            invalidate_cache_entry(item.cache_key);
                        item.jpeg_data.reset();
                        if (item.alpha_as_mask)
                            invalidate_cache_entry(alpha_key());
                        warn_portable_cache_failure(e.what());
                        rgb = {};
                    }
                    if (rgb.is_valid()) {
                        capture_portable_decoded_u8(item, rgb);
                        try_complete_pair(item.sequence_id, item.loader_generation, std::move(rgb),
                                          item.alpha_as_mask ? std::optional{finish_mask(std::move(alpha), item.alpha_mask_params)}
                                                             : std::nullopt);
                        continue;
                    }
                }
                if (item.alpha_as_mask) {
                    if (item.fill_masked_rgb)
                        fill.emplace(MaskedImageFill{.alpha = true,
                                                     .invert = item.alpha_mask_params.invert,
                                                     .threshold = item.alpha_mask_params.threshold,
                                                     .keep_high_band = item.mask_keep_high_band});
                    if (params.input_lut)
                        warn_about_8bit_input_lut(item.path, warned_8bit_input_lut_);
                    const auto source = decode_params_for(params);
                    auto rgba = decode_rgba(item.path, params, source, decodes_16bit(source), decodes_float(item.path, source),
                                            item.alpha_mask_params.sampling, item.alpha_is_transparency,
                                            fill ? &*fill : nullptr);
                    if (item.caches_filled_rgb) {
                        cache_portable_filled_rgb(item.cache_key, rgba.rgb, params);
                        cache_portable_prepared_image(alpha_key(), rgba.alpha_grid.unsqueeze(0),
                                                      PORTABLE_PNG_CACHE_MAX_BYTES, true);
                    }
                    capture_portable_decoded_u8(item, rgba.rgb);
                    try_complete_pair(item.sequence_id, item.loader_generation, std::move(rgba.rgb),
                                      finish_mask(std::move(rgba.alpha), item.alpha_mask_params));
                } else if (item.is_mask) {
                    Tensor mask = load_portable_mask(item, params);
                    // The waiting RGB refills its output grid with these byte-grid values.
                    if (item.mask_source_promise)
                        item.mask_source_promise->set_value(mask.cpu());
                    try_complete_pair(item.sequence_id, item.loader_generation, std::nullopt,
                                      finish_mask(std::move(mask), item.mask_params));
                } else if (item.is_depth || item.is_normal) {
                    const int channels = item.is_depth ? 1 : 3;
                    const auto file = load_prior_samples(item.path, channels);
                    const bool sixteen_bit = file.type == PriorSamples::Type::UInt16;
                    const int width = file.width, height = file.height;
                    const auto shape = image_shape(height, width, channels);
                    Tensor samples = sixteen_bit ? host_uint16(file.data.get(), shape, [](void*) {})
                                                 : Tensor::from_external_owner(
                                                       file.data.get(), shape, Device::CPU,
                                                       file.type == PriorSamples::Type::UInt8 ? DataType::UInt8 : DataType::Float32,
                                                       file.data);
                    samples = to_device(upload, samples);

                    const auto [target_w, target_h] = sidecar_target_size(item, width, height);
                    Tensor prior;
                    if (item.is_depth) {
                        prior = samples.dtype() == DataType::Float32 ? samples
                                : sixteen_bit                        ? samples.to(DataType::Float32).mul(UINT16_SCALE)
                                                                     : samples.to(DataType::Float32).div(255.0f);
                    } else {
                        prior = decode_normal_prior(samples, samples.dtype() == DataType::Float32 ? 1.0f : sixteen_bit ? UINT16_SCALE
                                                                                                                       : UINT8_SCALE,
                                                    item.normal_srgb, item.normal_flip_yz,
                                                    item.normal_transform_world_to_camera ? &item.normal_world_to_camera
                                                                                          : nullptr);
                    }
                    const auto resize_prior = [this, &item](const Tensor& input, const int height, const int width) {
                        return lfs::core::shared_image_ops(config_.backend)->resize(input.contiguous(), height, width, item.is_depth ? lfs::gpu_ops::Resample::DepthPrior : lfs::gpu_ops::Resample::NormalPrior, 2);
                    };
                    if (!item.prior_own_size)
                        prior = resize_prior(prior, target_h, target_w);
                    if (item.undistort) {
                        const auto scaled = undistort_for(*item.undistort, prior, params.resize_factor, params.max_width);
                        if (item.is_depth) {
                            prior = lfs::core::undistort_depth_area(prior, scaled, nullptr);
                        } else {
                            prior = lfs::core::undistort_normal_area(prior, scaled, nullptr);
                        }
                    }
                    const size_t rank = prior.ndim();
                    if (!item.prior_own_size && item.aux_target_width > 0 && item.aux_target_height > 0 &&
                        (static_cast<int>(prior.shape()[rank - 1]) != item.aux_target_width ||
                         static_cast<int>(prior.shape()[rank - 2]) != item.aux_target_height)) {
                        prior = resize_prior(prior, item.aux_target_height, item.aux_target_width);
                    }
                    prior = prior.contiguous();
                    try {
                        const bool quantize = !item.prior_own_size &&
                                              (item.is_normal || samples.dtype() != DataType::Float32 || lfs::core::image_quantization_step(item.path) != 0.0f);
                        if (!item.skip_sidecar_cache && !item.params.skip_blob_cache)
                            put_in_jpeg_cache(item.cache_key, encode_prior_cache(prior, quantize, item.is_normal));
                    } catch (const std::exception& e) {
                        LOG_DEBUG("Prepared prior cache write failed for {}: {}", item.cache_key, e.what());
                        warn_portable_cache_failure(e.what());
                    }
                    if (item.is_depth) {
                        try_complete_pair(item.sequence_id, item.loader_generation, std::nullopt,
                                          std::nullopt, std::move(prior));
                    } else {
                        try_complete_pair(item.sequence_id, item.loader_generation, std::nullopt,
                                          std::nullopt, std::nullopt, std::move(prior));
                    }
                } else {
                    if (item.fill_masked_rgb && (item.rgb_mask_path || item.rgb_mask)) {
                        auto source_mask = load_portable_fill_mask(item, upload);
                        if (source_mask.is_valid()) {
                            fill.emplace(MaskedImageFill{.mask = std::move(source_mask),
                                                         .invert = item.mask_params.invert,
                                                         .threshold = item.mask_params.threshold,
                                                         .keep_high_band = item.mask_keep_high_band});
                            params.masked_fill = &*fill;
                        }
                    }
                    // jpeg_data holds the source's own bytes: prepared images were delivered above.
                    auto image = decode_portable_rgb(item.path, params, upload, item.jpeg_data.get());
                    if (fill) {
                        // As CUDA, refill the output grid: with the sidecar's prepared mask when it
                        // was decoded alongside, else with the source mask where the grids agree.
                        MaskedImageFill output = *fill;
                        if (item.rgb_mask_source.valid()) {
                            try {
                                output.mask = item.rgb_mask_source.get();
                            } catch (const std::exception& e) {
                                LOG_DEBUG("[PipelinedImageLoader] Output-grid fill keeps the source mask of {}: {}",
                                          lfs::core::path_to_utf8(item.path), e.what());
                            }
                        }
                        fill_masked_planar_image(image, output);
                    }
                    if (item.caches_filled_rgb)
                        cache_portable_filled_rgb(item.cache_key, image, params);
                    capture_portable_decoded_u8(item, image);
                    try_complete_pair(item.sequence_id, item.loader_generation, std::move(image),
                                      std::nullopt);
                }
            } catch (const std::exception& e) {
                LOG_WARN("[PipelinedImageLoader] Host processing failed {}: {}",
                         lfs::core::path_to_utf8(item.path), e.what());
                fail(e.what());
            } catch (...) {
                LOG_WARN("[PipelinedImageLoader] Host processing failed {}",
                         lfs::core::path_to_utf8(item.path));
                fail("non-standard image loader exception");
            }
        }
    }

} // namespace lfs::io
