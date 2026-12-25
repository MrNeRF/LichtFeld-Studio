/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "asog_stream.hpp"
#include <algorithm>
#include <bit>
#include <cmath>
#include <limits>
#include <zlib.h>

namespace lfs::io::asog {
    EncodedStream encode_stream(std::string name, size_t rows, size_t channels,
                                std::span<const int64_t> row_major) {
        if (!rows || !channels || rows > row_major.size() / channels || rows * channels != row_major.size())
            throw std::runtime_error("Invalid ASOG stream dimensions for encoding");
        const bool signed_values = std::ranges::any_of(row_major, [](int64_t value) { return value < 0; });
        const auto encode = [&](int64_t value) {
            const auto bits = static_cast<uint64_t>(value);
            return signed_values ? (bits << 1) ^ (value < 0 ? UINT64_MAX : UINT64_C(0)) : bits;
        };
        uint64_t max_encoded = 0;
        for (const auto value : row_major)
            max_encoded = std::max(max_encoded, encode(value));
        const size_t planes = std::max<size_t>(1, (std::bit_width(max_encoded) + 7) / 8);
        if (row_major.size() > std::numeric_limits<uLong>::max() / planes)
            throw std::runtime_error("ASOG stream is too large to encode");
        std::vector<std::byte> raw(row_major.size() * planes);
        for (size_t row = 0; row < rows; ++row) {
            for (size_t channel = 0; channel < channels; ++channel) {
                const auto value = encode(row_major[row * channels + channel]);
                for (size_t plane = 0; plane < planes; ++plane)
                    raw[(plane * channels + channel) * rows + row] = static_cast<std::byte>((value >> (8 * plane)) & 0xff);
            }
        }
        auto bound = compressBound(static_cast<uLong>(raw.size()));
        if (bound < raw.size())
            throw std::runtime_error("ASOG compressed stream size overflows");
        EncodedStream result;
        result.bytes.resize(bound);
        if (compress2(reinterpret_cast<Bytef*>(result.bytes.data()), &bound,
                      reinterpret_cast<const Bytef*>(raw.data()), static_cast<uLong>(raw.size()), Z_DEFAULT_COMPRESSION) != Z_OK)
            throw std::runtime_error("Cannot compress ASOG stream");
        result.bytes.resize(bound);
        result.descriptor = {{"name", std::move(name)}, {"count", rows}, {"channels", channels}, {"planes", planes}, {"delta", false}, {"zigzag", signed_values}, {"byteLength", result.bytes.size()}};
        return result;
    }

    MotionQuantization MotionQuantization::parse(const nlohmann::json& manifest) {
        const auto& duration = manifest.at("logsigma");
        const auto& motion = manifest.at("motion");
        const auto positive = [](const nlohmann::json& object, const char* field) {
            const auto value = object.at(field).get<double>();
            if (!std::isfinite(value) || value <= 0.0)
                throw std::runtime_error(std::string("Invalid ASOG motion parameter: ") + field);
            return value;
        };
        const auto minimum = duration.at("min").get<double>();
        const auto maximum = duration.at("max").get<double>();
        const auto bits = duration.at("bits");
        const auto samples = motion.at("mref_samples");
        if (!std::isfinite(minimum) || !std::isfinite(maximum) || minimum > maximum ||
            !bits.is_number_unsigned() || bits < 1 || bits > 32 ||
            !samples.is_number_unsigned() || samples < 2 || samples > 1024)
            throw std::runtime_error("Invalid ASOG duration or motion sampling parameters");
        return {positive(manifest.at("mu"), "scale"), minimum, maximum, bits.get<unsigned>(),
                positive(motion, "qp") / 1000.0, positive(motion, "qa") / 1000.0,
                positive(motion, "sm"), positive(motion, "midO"), positive(motion, "midG"),
                positive(motion, "r_min"), samples.get<size_t>()};
    }

    Motion decode_motion(const MotionQuantization& q, const QuantizedMotion& encoded,
                         const std::array<double, 3>& center) {
        const auto levels = (uint64_t{1} << q.duration_bits) - 1;
        if (encoded.duration < 0 || static_cast<uint64_t>(encoded.duration) > levels)
            throw std::runtime_error("ASOG duration index is out of range");
        Motion result;
        result.center = encoded.center / q.center_scale;
        result.log_duration = std::lerp(q.duration_min, q.duration_max, static_cast<double>(encoded.duration) / levels);
        const double life = q.support_scale * std::exp(result.log_duration);
        if (!std::isfinite(result.center) || !std::isfinite(life) || life <= 0.0)
            throw std::runtime_error("ASOG motion has an invalid time or duration");
        for (size_t axis = 0; axis < 3; ++axis)
            result.anchor[axis] = encoded.anchor[axis] * q.anchor_step;
        const auto radius = std::hypot(center[0] - result.anchor[0], center[1] - result.anchor[1],
                                       center[2] - result.anchor[2]);
        const auto step = q.position_step / std::max(radius, q.minimum_radius);
        std::array<double, 9> scaled_rotation;
        for (size_t i = 0; i < scaled_rotation.size(); ++i) {
            scaled_rotation[i] = encoded.rotation[i] * step * (i / 3 == 1 ? q.middle_rotation : 1.0);
            result.rotation[i] = scaled_rotation[i] / life;
        }
        double reference = std::numeric_limits<double>::infinity();
        for (size_t sample = 0; sample < q.reference_samples; ++sample) {
            const double t = static_cast<double>(sample) / (q.reference_samples - 1);
            const double u = 1.0 - t;
            std::array<double, 3> angular{};
            for (size_t axis = 0; axis < 3; ++axis)
                angular[axis] = u * u * scaled_rotation[axis] + 2.0 * u * t * scaled_rotation[axis + 3] +
                                t * t * scaled_rotation[axis + 6];
            reference = std::min(reference, std::hypot(angular[0], angular[1], angular[2]));
        }
        const auto translation_step = std::max(reference, 1e-9) * q.position_step / life / life;
        for (size_t i = 0; i < result.axial_dot.size(); ++i)
            result.axial_dot[i] = encoded.translation[i] * translation_step * (i > 0 && i < 4 ? q.middle_translation : 1.0);
        const auto finite = [](double value) { return std::isfinite(value); };
        if (!std::ranges::all_of(result.anchor, finite) || !std::ranges::all_of(result.rotation, finite) ||
            !std::ranges::all_of(result.axial_dot, finite))
            throw std::runtime_error("Decoded ASOG motion contains non-finite coefficients");
        return result;
    }

    namespace {
        size_t row_count(const nlohmann::json& object) {
            const auto& count = object.at("count");
            if (!count.is_number_unsigned() || count == 0 || count.get<uint64_t>() > INT32_MAX)
                throw std::runtime_error("Invalid ASOG row count");
            return count.get<size_t>();
        }
    } // namespace

    animated::Container open(std::istream& input) {
        auto file = animated::Container::open(input, {'A', 'S', 'O', 'G'}, 0, 0);
        const auto& header = file.header;
        const auto& manifest = file.manifest;
        if (header.manifest_offset != 64 || header.payload_offset % 64 || header.alignment || header.reserved ||
            manifest.at("format") != "asog")
            throw std::runtime_error("Invalid ASOG container");
        const auto& version = manifest.at("version");
        if (!version.is_number_integer() || (version != 1 && version != 2))
            throw std::runtime_error("Unsupported ASOG manifest version");
        return file;
    }

    std::vector<StreamBlock> stream_blocks(const animated::Container& file) {
        const auto& manifest = file.manifest;
        const auto payload_size = file.header.payload_bytes;
        auto remaining = row_count(manifest);
        // Even a single byte plane per row needs this much Deflate input.
        // The divisor is deliberately above Deflate's worst-case ratio.
        if ((remaining + 2047) / 2048 > payload_size)
            throw std::runtime_error("ASOG row count exceeds the payload expansion bound");
        const auto& shared = manifest.at("streams");
        if (!shared.is_array())
            throw std::runtime_error("Invalid ASOG stream list");
        if (manifest.at("version") == 1)
            return {{remaining, 0, payload_size, &shared}};
        const auto& segments = manifest.at("segments");
        if (!segments.is_array())
            throw std::runtime_error("Invalid ASOG segment index");
        std::vector<StreamBlock> blocks;
        uint64_t previous_end = 0;
        for (const auto& segment : segments) {
            const auto rows = row_count(segment);
            const auto& offset = segment.at("byteOffset");
            const auto& length = segment.at("byteLength");
            const auto& streams = segment.at("streams");
            if (!offset.is_number_unsigned() || !length.is_number_unsigned() || !streams.is_array() ||
                rows > remaining || offset.get<uint64_t>() < previous_end || length == 0 ||
                !animated::fits(offset.get<uint64_t>(), length.get<uint64_t>(), payload_size))
                throw std::runtime_error("Invalid ASOG segment extent or row count");
            const auto& clips = segment.at("clips");
            if (!clips.is_array() || clips.empty())
                throw std::runtime_error("ASOG segment has no clip assignments");
            blocks.push_back({rows, offset.get<uint64_t>(), length.get<uint64_t>(), &streams, &clips});
            previous_end = blocks.back().offset + blocks.back().length;
            remaining -= rows;
        }
        if (remaining)
            throw std::runtime_error("ASOG segments do not cover the declared row count");
        return blocks;
    }

    Stream Stream::parse(const nlohmann::json& descriptor, size_t rows, size_t channels,
                         uint64_t payload_offset, uint64_t payload_length) {
        const auto read_uint = [&](const char* key) {
            const auto& value = descriptor.at(key);
            if (!value.is_number_unsigned())
                throw std::runtime_error(std::string("Invalid ASOG stream field: ") + key);
            return value.get<uint64_t>();
        };
        const auto planes = read_uint("planes");
        const auto offset = read_uint("byteOffset");
        const auto length = read_uint("byteLength");
        if (!rows || !channels || !planes || planes > 8 ||
            read_uint("count") != rows || read_uint("channels") != channels ||
            rows > std::numeric_limits<uLong>::max() / channels / planes ||
            !length || length > std::numeric_limits<uLong>::max() ||
            (static_cast<uint64_t>(rows) * channels * planes + 2047) / 2048 > length ||
            offset < payload_offset || !animated::fits(offset - payload_offset, length, payload_length))
            throw std::runtime_error("Invalid ASOG stream dimensions or payload range");
        return {rows, channels, static_cast<size_t>(planes), descriptor.at("delta").get<bool>(),
                descriptor.at("zigzag").get<bool>(), offset, length};
    }

    std::vector<std::byte> Stream::inflate(std::istream& input, const animated::Container& file) const {
        std::vector<std::byte> compressed(static_cast<size_t>(length));
        file.read(input, offset, compressed);
        std::vector<std::byte> decoded(rows * channels * planes);
        auto source_size = static_cast<uLong>(compressed.size());
        auto decoded_size = static_cast<uLongf>(decoded.size());
        const auto status = uncompress2(reinterpret_cast<Bytef*>(decoded.data()), &decoded_size,
                                        reinterpret_cast<const Bytef*>(compressed.data()), &source_size);
        if (status != Z_OK || decoded_size != decoded.size() || source_size != compressed.size())
            throw std::runtime_error("ASOG zlib stream does not match the declared input and output lengths");
        return decoded;
    }

    int64_t Stream::value(std::span<const std::byte> bytes, size_t row, size_t channel, int64_t previous) const {
        uint64_t encoded = 0;
        for (size_t plane = 0; plane < planes; ++plane)
            encoded |= uint64_t{std::to_integer<uint8_t>(bytes[(plane * channels + channel) * rows + row])} << (8 * plane);
        if (!zigzag && encoded > uint64_t{INT64_MAX})
            throw std::runtime_error("Unsigned ASOG stream value exceeds the supported integer range");
        const auto decoded = zigzag
                                 ? static_cast<int64_t>(encoded >> 1) ^ -static_cast<int64_t>(encoded & 1)
                                 : static_cast<int64_t>(encoded);
        if (!delta)
            return decoded;
        if ((decoded > 0 && previous > INT64_MAX - decoded) ||
            (decoded < 0 && previous < INT64_MIN - decoded))
            throw std::runtime_error("ASOG delta stream overflows the integer range");
        return previous + decoded;
    }
} // namespace lfs::io::asog
