// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once

#include "animated_splat_container.hpp"
#include "io/loader.hpp"

#include <cmath>
#include <glm/gtc/packing.hpp>
#include <vector>

namespace lfs::io::trigsbin {
    std::shared_ptr<core::SplatData> load(std::istream& input, const LoadOptions& options);
    inline constexpr std::array<char, 8> magic{'T', 'R', 'I', 'G', 'S', 'B', 'I', 'N'};

    inline animated::Container open(std::istream& input) {
        auto file = animated::Container::open(input, magic, 1, 64);
        const auto& m = file.manifest;
        if (m.at("format") != "trigs.runtime" || m.at("version") != 1)
            throw std::runtime_error("Unsupported TRiGS runtime manifest");
        if (!m.at("clips").is_array() || m.at("clips").empty())
            throw std::runtime_error("Missing TRiGS clip");
        const auto& t = m.at("timeline");
        const auto fps = t.at("frameRate").get<double>();
        if (!std::isfinite(fps) || fps <= 0 || !t.at("totalFrames").is_number_unsigned() ||
            t.at("totalFrames") == 0)
            throw std::runtime_error("Invalid TRiGS timeline");
        return file;
    }

    // Group descriptors are authoritative. Multiple clips may legally refer to
    // the same tensor storage, especially for static backgrounds.
    struct Attribute {
        uint64_t offset;
        size_t count;
        size_t width;
    };

    inline Attribute attribute(const animated::Container& file, const nlohmann::json& descriptor,
                               std::span<const size_t> expected_shape) {
        const auto& shape = descriptor.at("shape");
        if (!shape.is_array() || shape.size() != expected_shape.size())
            throw std::runtime_error("Invalid TRiGS tensor rank");
        const auto& dtype = descriptor.at("dtype");
        const size_t width = dtype == "float32" ? 4 : dtype == "float16" ? 2
                                                  : dtype == "uint8"     ? 1
                                                                         : 0;
        if (!width || descriptor.value("layout", std::string("C")) != "C" ||
            descriptor.value("storage", std::string("raw")) != "raw" || descriptor.value("buffer", 0) != 0)
            throw std::runtime_error("Unsupported TRiGS tensor encoding");
        size_t count = 1;
        for (size_t i = 0; i < shape.size(); ++i) {
            if (!shape[i].is_number_unsigned() || shape[i] != expected_shape[i] ||
                (count && expected_shape[i] > file.header.payload_bytes / width / count))
                throw std::runtime_error("Invalid TRiGS tensor shape");
            count *= expected_shape[i];
        }
        const auto& offset = descriptor.at("byteOffset");
        if (!offset.is_number_unsigned() || descriptor.at("byteLength") != count * width ||
            !animated::fits(offset.get<uint64_t>(), count * width, file.header.payload_bytes))
            throw std::runtime_error("Invalid TRiGS tensor range");
        return {offset.get<uint64_t>(), count, width};
    }

    inline void read_attribute(std::istream& stream, const animated::Container& file,
                               const Attribute& source, std::span<float> values) {
        const auto [offset, count, width] = source;
        if (values.size() != count)
            throw std::runtime_error("Invalid TRiGS attribute destination");
        if (width == sizeof(float)) {
            file.read(stream, offset, std::as_writable_bytes(values));
        } else {
            // Convert in fixed-size blocks, without keeping a second full attribute array.
            std::array<uint16_t, 8192> packed{};
            for (size_t i = 0; i < count;) {
                const auto n = std::min(packed.size(), count - i);
                file.read(stream, offset + i * width,
                          std::as_writable_bytes(std::span(packed)).first(n * width));
                for (size_t j = 0; j < n; ++j)
                    values[i + j] = width == 2 ? glm::unpackHalf1x16(packed[j])
                                               : reinterpret_cast<const unsigned char*>(packed.data())[j];
                i += n;
            }
        }
        if (!std::ranges::all_of(values, [](float v) { return std::isfinite(v); }))
            throw std::runtime_error("Non-finite TRiGS attribute");
    }
} // namespace lfs::io::trigsbin
