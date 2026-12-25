/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include "animated_splat_container.hpp"
#include <vector>

namespace lfs::io::asog {
    // The inflated bytes are plane-major, then channel-major, then row-major.
    // Consumers read rows without materializing a second array of int64 values.
    struct Stream {
        size_t rows{};
        size_t channels{};
        size_t planes{};
        bool delta{};
        bool zigzag{};
        uint64_t offset{};
        uint64_t length{};

        static Stream parse(const nlohmann::json& descriptor, size_t rows, size_t channels,
                            uint64_t payload_offset, uint64_t payload_length);

        [[nodiscard]] std::vector<std::byte> inflate(std::istream& input, const animated::Container& file) const;
        [[nodiscard]] int64_t value(std::span<const std::byte> bytes, size_t row, size_t channel,
                                    int64_t previous) const;
    };

    struct StreamBlock {
        size_t rows{};
        uint64_t offset{};
        uint64_t length{};
        const nlohmann::json* descriptors{};
        const nlohmann::json* clips{};
    };

    [[nodiscard]] animated::Container open(std::istream& input);
    // The returned blocks borrow the manifest stored by the container.
    [[nodiscard]] std::vector<StreamBlock> stream_blocks(const animated::Container& file);

    struct EncodedStream {
        nlohmann::json descriptor;
        std::vector<std::byte> bytes;
    };

    [[nodiscard]] EncodedStream encode_stream(std::string name, size_t rows, size_t channels,
                                              std::span<const int64_t> row_major);

    struct MotionQuantization {
        double center_scale{}, duration_min{}, duration_max{};
        unsigned duration_bits{};
        double position_step{}, anchor_step{}, support_scale{}, middle_rotation{}, middle_translation{}, minimum_radius{};
        size_t reference_samples{};

        static MotionQuantization parse(const nlohmann::json& manifest);
    };

    struct QuantizedMotion {
        int64_t center{}, duration{};
        std::array<int64_t, 3> anchor{};
        std::array<int64_t, 9> rotation{};
        std::array<int64_t, 5> translation{};
    };

    struct Motion {
        double center{}, log_duration{};
        std::array<double, 3> anchor{};
        std::array<double, 9> rotation{};
        std::array<double, 5> axial_dot{};
    };

    [[nodiscard]] Motion decode_motion(const MotionQuantization& quantization, const QuantizedMotion& encoded,
                                       const std::array<double, 3>& center);
} // namespace lfs::io::asog
