/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <span>
#include <stdexcept>
#include <vector>

namespace lfs::slam {

    inline constexpr size_t kRootSiftDim = 128;
    inline constexpr int32_t kRootSiftQuantScale = 512;
    inline constexpr int32_t kRootSiftQuantNormSq = kRootSiftQuantScale * kRootSiftQuantScale;

    struct Point2f {
        float x = 0.0f;
        float y = 0.0f;
    };

    struct Keypoint {
        Point2f pt{};
        float size = 0.0f;
        float angle = -1.0f;
        float response = 0.0f;
        int octave = 0;
        int class_id = -1;

        Keypoint() = default;
        Keypoint(float x, float y, float sz, float ang = -1.0f, float resp = 0.0f, int oct = 0, int cls = -1)
            : pt{x, y}, size(sz), angle(ang), response(resp), octave(oct), class_id(cls) {}
    };

    // Contiguous row-major [rows, 128] RootSIFT descriptor storage holding both
    // unit-norm float32 rows and 512x-quantized uint8 rows for fast CPU/GPU matching.
    class DescriptorMatrix {
    public:
        int rows = 0;
        int cols = 128;

        DescriptorMatrix() = default;
        DescriptorMatrix(size_t num_rows, size_t num_cols = kRootSiftDim)
            : rows(static_cast<int>(num_rows)),
              cols(static_cast<int>(num_cols)),
              float_data_(num_rows * num_cols, 0.0f) {}

        [[nodiscard]] bool empty() const { return rows <= 0 || cols <= 0; }
        [[nodiscard]] size_t size() const { return rows > 0 ? static_cast<size_t>(rows) : 0; }

        float* floatRow(size_t r) { return float_data_.data() + r * static_cast<size_t>(cols); }
        const float* floatRow(size_t r) const { return float_data_.data() + r * static_cast<size_t>(cols); }
        float* floatData() { return float_data_.empty() ? nullptr : float_data_.data(); }
        const float* floatData() const { return float_data_.empty() ? nullptr : float_data_.data(); }

        void quantize() {
            const size_t total = static_cast<size_t>(std::max(0, rows)) * static_cast<size_t>(std::max(0, cols));
            uint8_data_.resize(total);
            for (size_t i = 0; i < total; ++i) {
                const float scaled = std::lround(float_data_[i] * static_cast<float>(kRootSiftQuantScale));
                uint8_data_[i] = static_cast<uint8_t>(std::clamp(scaled, 0.0f, 255.0f));
            }
        }

        void ensureQuantized() const {
            const size_t expected = static_cast<size_t>(std::max(0, rows)) * static_cast<size_t>(std::max(0, cols));
            if (uint8_data_.size() == expected && (expected > 0 || float_data_.empty()))
                return;
            const size_t total = float_data_.size();
            uint8_data_.resize(total);
            for (size_t i = 0; i < total; ++i) {
                const float scaled = std::lround(float_data_[i] * static_cast<float>(kRootSiftQuantScale));
                uint8_data_[i] = static_cast<uint8_t>(std::clamp(scaled, 0.0f, 255.0f));
            }
        }

        const uint8_t* uint8Row(size_t r) const {
            ensureQuantized();
            return uint8_data_.data() + r * static_cast<size_t>(cols);
        }

        std::span<const uint8_t> uint8Bytes() const {
            ensureQuantized();
            return uint8_data_;
        }

        void setQuantizedOnly(size_t num_rows, std::vector<uint8_t> bytes) {
            rows = static_cast<int>(num_rows);
            cols = static_cast<int>(kRootSiftDim);
            float_data_.clear();
            float_data_.shrink_to_fit();
            uint8_data_ = std::move(bytes);
        }

        // Convert to compact uint8-only storage (128 B/descriptor instead of 640 B).
        void compactToQuantized() {
            ensureQuantized();
            float_data_.clear();
            float_data_.shrink_to_fit();
            uint8_data_.shrink_to_fit();
        }

        [[nodiscard]] bool hasFloat() const { return !float_data_.empty(); }

        [[nodiscard]] size_t memoryBytes() const {
            return float_data_.capacity() * sizeof(float) + uint8_data_.capacity() * sizeof(uint8_t);
        }

    private:
        std::vector<float> float_data_;
        mutable std::vector<uint8_t> uint8_data_;
    };

    using QuantizedDesc = std::array<uint8_t, kRootSiftDim>;

    inline int32_t dotUint8x128(const uint8_t* a, const uint8_t* b) {
        int32_t acc0 = 0, acc1 = 0, acc2 = 0, acc3 = 0;
        for (size_t i = 0; i < kRootSiftDim; i += 4) {
            acc0 += int32_t(a[i + 0]) * int32_t(b[i + 0]);
            acc1 += int32_t(a[i + 1]) * int32_t(b[i + 1]);
            acc2 += int32_t(a[i + 2]) * int32_t(b[i + 2]);
            acc3 += int32_t(a[i + 3]) * int32_t(b[i + 3]);
        }
        return (acc0 + acc1) + (acc2 + acc3);
    }

    inline float angularDistanceFromUint8Dot(int32_t dot) {
        const float cos_val = std::clamp(static_cast<float>(dot) / static_cast<float>(kRootSiftQuantNormSq), -1.0f, 1.0f);
        return std::acos(cos_val);
    }

    inline float l2DistanceFromUint8Dot(int32_t dot) {
        const float cos_val = std::clamp(static_cast<float>(dot) / static_cast<float>(kRootSiftQuantNormSq), -1.0f, 1.0f);
        return std::sqrt(std::max(0.0f, 2.0f - 2.0f * cos_val));
    }

} // namespace lfs::slam
