/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */
#pragma once

#include "core/tensor.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <random>
#include <vector>

// Host views of packed joint Adam moments, for tests that compare backends or ways to step.
namespace parity_ext {
    using lfs::core::DataType;
    using lfs::core::Device;
    using lfs::core::Tensor;

    inline std::vector<float> uniform(size_t n, float lo, float hi, uint32_t seed) {
        std::mt19937 rng(seed);
        std::uniform_real_distribution<float> distribution(lo, hi);
        std::vector<float> values(n);
        for (float& v : values)
            v = distribution(rng);
        return values;
    }
    inline Tensor gpu(const std::vector<float>& values, const lfs::core::TensorShape& shape) {
        return Tensor::from_vector(values, shape, Device::GPU);
    }
    inline std::vector<float> host(const Tensor& t) {
        return t.is_valid() ? t.to(DataType::Float32).cpu().to_vector() : std::vector<float>{};
    }
    inline std::vector<std::byte> bytes(const Tensor& t) {
        const auto c = t.cpu().contiguous();
        const auto* data = static_cast<const std::byte*>(c.data_ptr());
        return {data, data + c.bytes()};
    }

    inline constexpr size_t kShCells = 48; // SH degree 3 in float4 slots
    // Row of a cell in the slots of SH-rest, 32 rows to a tile.
    inline size_t sh_row(size_t cell) { return cell / (32 * kShCells) * 32 + cell / 4 % 32; }

    // (u, log s) of every cell, decoded with its block's bounds. `width` 0 is SH-rest with 8-bit codes, otherwise the
    // values per row of a group with 16-bit codes.
    inline std::vector<float> decode_moments(const Tensor& packed, const Tensor& bounds, size_t rows, size_t width) {
        const auto codes = bytes(packed);
        const auto mm = host(bounds);
        const size_t cells = codes.size() / (width == 0 ? 2 : 4);
        std::vector<float> result(cells * 2, 0.f);
        for (size_t cell = 0; cell < cells; ++cell) {
            const size_t row = width == 0 ? sh_row(cell) : cell / width;
            if (row >= rows)
                continue;
            const float* b = &mm[row / 256 * 4];
            float u, s;
            if (width == 0) {
                u = float(uint8_t(codes[cell * 2])) / 255.f;
                s = float(uint8_t(codes[cell * 2 + 1])) / 255.f;
            } else {
                uint16_t pair[2];
                std::memcpy(pair, &codes[cell * 4], 4);
                u = float(pair[0]) / 65535.f;
                s = float(pair[1]) / 65535.f;
            }
            result[cell * 2] = b[0] + (b[1] - b[0]) * u;
            result[cell * 2 + 1] = b[2] + (b[3] - b[2]) * s;
        }
        return result;
    }

    // Q16 SH-rest values, 45 codes per row in tiles of 32 rows.
    inline std::vector<float> decode_q16(const Tensor& codes, const Tensor& bounds, size_t rows) {
        constexpr size_t cells = 45;
        const auto packed = bytes(codes);
        const auto mm = host(bounds);
        std::vector<float> values(rows * cells);
        for (size_t row = 0; row < rows; ++row)
            for (size_t c = 0; c < cells; ++c) {
                uint16_t code;
                std::memcpy(&code, &packed[(row / 32 * 32 * cells + c * 32 + row % 32) * 2], 2);
                const float* b = &mm[row / 256 * 2];
                values[row * cells + c] = b[0] + (b[1] - b[0]) * (float(code) / 65535.f);
            }
        return values;
    }

    struct Difference {
        double largest = 0, mean = 0;
        size_t above = 0, count = 0; // values that differ by more than the limit
    };
    inline Difference compare(const std::vector<float>& a, const std::vector<float>& b, double limit) {
        Difference d{.count = a.size()};
        if (a.size() != b.size())
            return {.largest = INFINITY, .mean = INFINITY, .above = std::max(a.size(), b.size()), .count = a.size()};
        for (size_t i = 0; i < a.size(); ++i) {
            const double diff = std::abs(double(a[i]) - double(b[i]));
            if (!(diff <= limit))
                ++d.above;
            d.largest = std::max(d.largest, diff);
            d.mean += diff / double(a.size());
        }
        return d;
    }
} // namespace parity_ext
