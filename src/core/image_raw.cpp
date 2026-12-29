/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */
#include "image_raw.hpp"
#include "core/native_fs.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <exception>
#include <fstream>
#include <iterator>
#include <libraw/libraw.h>
#include <memory>
#include <semaphore>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace lfs::core::image_codecs {
    namespace {
        // A 50 MP demosaic needs well over 1 GiB. The training loader starts many
        // decode threads for non-JPEG datasets, so bound how many run at once.
        constexpr unsigned MAX_CONCURRENT_RAW_DECODES = 8;
        std::counting_semaphore<MAX_CONCURRENT_RAW_DECODES>& decode_slots() {
            static std::counting_semaphore<MAX_CONCURRENT_RAW_DECODES> slots{
                std::clamp(std::thread::hardware_concurrency() / 4, 2u, MAX_CONCURRENT_RAW_DECODES)};
            return slots;
        }
        struct DecodeSlot {
            DecodeSlot() { decode_slots().acquire(); }
            ~DecodeSlot() { decode_slots().release(); }
            DecodeSlot(const DecodeSlot&) = delete;
            DecodeSlot& operator=(const DecodeSlot&) = delete;
        };

        bool checked(const int status, std::string& error) {
            if (status == LIBRAW_SUCCESS)
                return true;
            error = std::string("Camera RAW: ") + LibRaw::strerror(status);
            return false;
        }

        // Several LibRaw decoders ignore short reads, so a half-copied file would decode into
        // garbage and report success. Count what they asked for past the end of the file.
        class RawFile final : public LibRaw_buffer_datastream {
        public:
            explicit RawFile(const std::vector<std::uint8_t>& bytes)
                : LibRaw_buffer_datastream(bytes.data(), bytes.size()) {}
            int read(void* target, const std::size_t size, const std::size_t count) override {
                const auto left = static_cast<std::size_t>(std::max<INT64>(LibRaw_buffer_datastream::size() - tell(), 0));
                if (const auto wanted = size * count; wanted > left)
                    missing_ += wanted - left;
                return LibRaw_buffer_datastream::read(target, size, count);
            }
            int get_char() override {
                const int value = LibRaw_buffer_datastream::get_char();
                if (value < 0)
                    ++missing_;
                return value;
            }
            // Valid files are over-read by at most a decoder's buffer.
            [[nodiscard]] bool truncated() const { return missing_ > MAX_OVERREAD_BYTES; }
            void restart_count() { missing_ = 0; }

        private:
            static constexpr std::size_t MAX_OVERREAD_BYTES = 256 * 1024;
            std::size_t missing_ = 0;
        };

        bool read_file(const std::filesystem::path& path, std::vector<std::uint8_t>& bytes, std::string& error) {
            std::ifstream file(native_fs::native_path(path), std::ios::binary | std::ios::ate);
            const auto size = file ? static_cast<std::streamoff>(file.tellg()) : std::streamoff{-1};
            if (size <= 0) {
                error = "Camera RAW: cannot read the file";
                return false;
            }
            bytes.resize(static_cast<std::size_t>(size));
            file.seekg(0);
            if (!file.read(reinterpret_cast<char*>(bytes.data()), size)) {
                error = "Camera RAW: cannot read the file";
                return false;
            }
            return true;
        }

        // Decodes from stream when given; metadata readers let LibRaw open the file and read only its headers.
        bool open(LibRaw& raw, const std::filesystem::path& path, std::string& error, RawFile* const stream = nullptr) {
            auto& params = raw.imgdata.params;
            params.output_bps = 16;
            params.output_color = 1; // sRGB primaries
            params.gamm[0] = 1.0 / 2.4;
            params.gamm[1] = 12.92;
            params.use_camera_wb = 1;
            params.no_auto_bright = 1;
            // The default rescales white to each photo's own brightest sample, which would
            // give the views of one scene different exposures.
            params.adjust_maximum_thr = 0.0f;
            params.user_flip = 0;
            // Without a usable camera white balance, fall back to the fixed daylight one.
            // The default is a gray-world estimate that differs between photos.
            raw.imgdata.rawparams.options |= LIBRAW_RAWOPTIONS_CAMERAWB_FALLBACK_TO_DAYLIGHT;
            const int status = stream ? raw.open_datastream(stream)
                                      : raw.open_file(native_fs::native_path(path).c_str());
            if (!checked(status, error))
                return false;
            if (raw.imgdata.idata.raw_count < 1) {
                error = "Camera RAW: file contains no sensor image";
                return false;
            }
            return true;
        }

        // The crop the camera applies to its own JPEG, where the file records one.
        void apply_camera_crop(LibRaw& raw) {
            // The second entry holds an in-camera aspect ratio such as 16:9 and takes precedence.
            raw.adjust_to_raw_inset_crop(3);
        }

        // Fix the white level per camera setting rather than per photo.
        void set_white_level(LibRaw& raw, const unsigned nominal_white) {
            auto& color = raw.imgdata.color;
            unsigned white = color.maximum;
            if (color.fnorm > 0.0f) {
                // Floating-point DNG samples were scaled by the brightest one in this file.
                white = static_cast<unsigned>(std::clamp(std::max(nominal_white, 1u) * double(color.fnorm), 1.0, 65535.0));
            } else if (const auto maker = raw.imgdata.idata.maker_index;
                       raw.imgdata.idata.dng_version == 0 &&
                       (maker == LIBRAW_CAMERAMAKER_Canon || maker == LIBRAW_CAMERAMAKER_Sony ||
                        maker == LIBRAW_CAMERAMAKER_Nikon)) {
                // LibRaw's nominal level can lie above the real clipping point, which tints blown
                // highlights magenta. Canon and Sony record the level where the sensor stays linear;
                // for Nikon LibRaw supplies a fixed estimate.
                const auto& linear = color.linear_max;
                const auto lowest = static_cast<unsigned>(*std::min_element(std::begin(linear), std::end(linear)));
                if (lowest > color.maximum / 2 && lowest < color.maximum)
                    white = lowest;
            }
            // dcraw_process() starts from the copy kept with the raw data and subtracts black from it.
            color.maximum = white;
            raw.imgdata.rawdata.color.maximum = white;
        }

        // Half-size output averages each 2x2 Bayer cell and needs no demosaic.
        // Rotated sensors and non-square pixels change the output size after this check.
        bool half_size_suffices(LibRaw& raw, const int max_width) {
            const auto& sizes = raw.imgdata.sizes;
            return max_width > 0 && !raw.is_fuji_rotated() && std::abs(sizes.pixel_aspect - 1.0) < 0.005 &&
                   raw.imgdata.idata.filters > 1000 && raw.imgdata.idata.colors == 3 &&
                   sizes.width % 2 == 0 && sizes.height % 2 == 0 && // LibRaw leaves a partial last cell black
                   std::max(sizes.width, sizes.height) / 2 >= max_width;
        }

        template <typename Function>
        bool guarded(std::string& error, Function&& function) {
            try {
                return function();
            } catch (const std::exception& exception) {
                // LFS-CENSUS-OK(empty-catch): the decoder failure is returned to the caller through error.
                error = std::string("Camera RAW: ") + exception.what();
            } catch (...) {
                // LFS-CENSUS-OK(empty-catch): the decoder failure is returned to the caller through error.
                error = "Camera RAW: decoder failure";
            }
            return false;
        }

        struct FreeProcessed {
            void operator()(libraw_processed_image_t* image) const { LibRaw::dcraw_clear_mem(image); }
        };
        using Processed = std::unique_ptr<libraw_processed_image_t, FreeProcessed>;

        // max_width > 0 allows a half-size decode that is still at least that large.
        Processed process(const std::filesystem::path& path, std::string& error, const int max_width = 0,
                          Probe* const halved_from = nullptr) {
            const DecodeSlot slot;
            std::vector<std::uint8_t> bytes;
            if (!read_file(path, bytes, error))
                return {};
            RawFile file(bytes); // Both outlive raw, which reads through them.
            const auto raw = std::make_unique<LibRaw>();
            if (!open(*raw, path, error, &file))
                return {};
            auto& color = raw->imgdata.color;
            // Floating-point DNG samples end at 1.0 unless the file says otherwise. LibRaw assumes
            // the integer maximum, which would scale every sample down to zero.
            if (raw->imgdata.idata.dng_version != 0 && raw->is_floating_point() && color.dng_levels.dng_whitelevel[0] == 0)
                color.maximum = 1;
            const unsigned nominal_white = color.maximum;
            file.restart_count();
            if (!checked(raw->unpack(), error))
                return {};
            if (file.truncated()) {
                error = "Camera RAW: the file is truncated";
                return {};
            }
            // unpack() measures black in the masked border, so the crop has to come afterwards.
            apply_camera_crop(*raw);
            set_white_level(*raw, nominal_white);
            raw->imgdata.params.half_size = half_size_suffices(*raw, max_width);
            if (halved_from && raw->imgdata.params.half_size)
                *halved_from = {raw->imgdata.sizes.width, raw->imgdata.sizes.height, 3, SampleType::UInt16};
            if (!checked(raw->dcraw_process(), error))
                return {};
            int status = LIBRAW_SUCCESS;
            Processed image(raw->dcraw_make_mem_image(&status));
            if (!image) {
                checked(status == LIBRAW_SUCCESS ? LIBRAW_UNSPECIFIED_ERROR : status, error);
                return {};
            }
            if (image->type != LIBRAW_IMAGE_BITMAP || image->bits != 16 || (image->colors != 1 && image->colors != 3) ||
                image->data_size < std::size_t{image->width} * image->height * image->colors * 2) {
                error = "Camera RAW: unexpected decoder output";
                return {};
            }
            return image;
        }

        // Always RGB, so probing and decoding agree for monochrome sensors too.
        template <typename T, typename Convert>
        void copy_rgb(const libraw_processed_image_t& image, T* output, Convert&& convert) {
            const auto* source = reinterpret_cast<const std::uint16_t*>(image.data);
            const std::size_t pixels = std::size_t{image.width} * image.height;
            const std::size_t channels = image.colors;
            for (std::size_t i = 0; i < pixels; ++i)
                for (std::size_t c = 0; c < 3; ++c)
                    output[i * 3 + c] = convert(source[i * channels + (channels == 1 ? 0 : c)]);
        }
    } // namespace

    bool probe_raw(const std::filesystem::path& path, Probe& result, std::string& error) {
        return guarded(error, [&] {
            const auto raw = std::make_unique<LibRaw>();
            if (!open(*raw, path, error))
                return false;
            apply_camera_crop(*raw);
            if (!checked(raw->adjust_sizes_info_only(), error))
                return false;
            const auto& sizes = raw->imgdata.sizes;
            if (sizes.iwidth == 0 || sizes.iheight == 0) {
                error = "Camera RAW: invalid image dimensions";
                return false;
            }
            result = {sizes.iwidth, sizes.iheight, 3, SampleType::UInt16};
            return true;
        });
    }

    bool decode_raw(const std::filesystem::path& path, Image& result, std::string& error) {
        return guarded(error, [&] {
            const auto image = process(path, error);
            if (!image)
                return false;
            Image decoded{image->width, image->height, 3, SampleType::UInt16, {}};
            decoded.data.resize(std::size_t{image->width} * image->height * 3 * sizeof(std::uint16_t));
            copy_rgb(*image, reinterpret_cast<std::uint16_t*>(decoded.data.data()), [](const std::uint16_t v) { return v; });
            result = std::move(decoded);
            return true;
        });
    }

    bool decode_raw_to_buffer(const std::filesystem::path& path, DecodeTarget& target, Probe& result, std::string& error) {
        return guarded(error, [&] {
            if (target.channels != 0 && target.channels != 3) {
                error = "Camera RAW: only RGB output is supported";
                return false;
            }
            Probe halved_from;
            const auto image = process(path, error, target.max_width, &halved_from);
            if (!image)
                return false;
            const std::size_t sample_bytes = target.sample_type == SampleType::UInt8    ? 1
                                             : target.sample_type == SampleType::UInt16 ? 2
                                                                                        : 4;
            if (!target.data && target.allocate)
                target.data = target.allocate(std::size_t{image->width} * image->height * 3 * sample_bytes, target.user);
            if (!target.data) {
                error = "Camera RAW: no output buffer";
                return false;
            }
            switch (target.sample_type) {
            case SampleType::UInt8:
                copy_rgb(*image, static_cast<std::uint8_t*>(target.data),
                         [](const std::uint16_t v) { return static_cast<std::uint8_t>((v + 128u) / 257u); });
                break;
            case SampleType::UInt16:
                copy_rgb(*image, static_cast<std::uint16_t*>(target.data), [](const std::uint16_t v) { return v; });
                break;
            case SampleType::Float32:
                copy_rgb(*image, static_cast<float*>(target.data),
                         [](const std::uint16_t v) { return static_cast<float>(v) / 65535.0f; });
                break;
            }
            if (halved_from.width > 0) {
                if (target.footprint_x)
                    *target.footprint_x = {.source = halved_from.width, .scale = 2, .block = 2};
                if (target.footprint_y)
                    *target.footprint_y = {.source = halved_from.height, .scale = 2, .block = 2};
            }
            result = {image->width, image->height, 3, target.sample_type};
            return true;
        });
    }

    bool read_raw_preview_jpeg(const std::filesystem::path& path, std::vector<std::uint8_t>& jpeg, std::string& error) {
        return guarded(error, [&] {
            const auto raw = std::make_unique<LibRaw>();
            if (!open(*raw, path, error) || !checked(raw->unpack_thumb(), error))
                return false;
            const auto& thumbnail = raw->imgdata.thumbnail;
            if (thumbnail.tformat != LIBRAW_THUMBNAIL_JPEG || !thumbnail.thumb || thumbnail.tlength == 0) {
                error = "Camera RAW: no embedded JPEG preview";
                return false;
            }
            const auto* bytes = reinterpret_cast<const std::uint8_t*>(thumbnail.thumb);
            jpeg.assign(bytes, bytes + thumbnail.tlength);
            return true;
        });
    }

    bool read_raw_exposure(const std::filesystem::path& path, RawExposure& exposure, std::string& error) {
        return guarded(error, [&] {
            const auto raw = std::make_unique<LibRaw>();
            if (!open(*raw, path, error))
                return false;
            const auto& other = raw->imgdata.other;
            exposure = {other.shutter, other.aperture, other.iso_speed, other.timestamp};
            return true;
        });
    }
} // namespace lfs::core::image_codecs
