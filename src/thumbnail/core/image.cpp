/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "image.hpp"

#include "limits.hpp"

#include <algorithm>
#include <cmath>
#include <limits>

namespace lfs::thumbnail {

    std::pair<uint32_t, uint32_t> computeFitSize(
        const uint32_t src_w, const uint32_t src_h, const uint32_t max_side) noexcept {
        if (src_w == 0u || src_h == 0u) {
            return {0u, 0u};
        }
        const uint32_t clamped = std::clamp(max_side, kMinOutputSide, kMaxOutputSide);
        if (src_w <= clamped && src_h <= clamped) {
            return {src_w, src_h};
        }
        if (src_w >= src_h) {
            const uint64_t scaled =
                (static_cast<uint64_t>(src_h) * static_cast<uint64_t>(clamped) + src_w / 2u) / src_w;
            const uint32_t dst_h = std::clamp(static_cast<uint32_t>(scaled), 1u, clamped);
            return {clamped, dst_h};
        }
        const uint64_t scaled =
            (static_cast<uint64_t>(src_w) * static_cast<uint64_t>(clamped) + src_h / 2u) / src_h;
        const uint32_t dst_w = std::clamp(static_cast<uint32_t>(scaled), 1u, clamped);
        return {dst_w, clamped};
    }

    RgbaImage downscalePremultBox(const RgbaImage& src, const uint32_t max_side) {
        if (src.width == 0u || src.height == 0u) {
            return {};
        }
        uint64_t expected_pixels = 0;
        uint64_t expected_bytes = 0;
        if (!checkedMul(src.width, src.height, expected_pixels) ||
            !checkedMul(expected_pixels, 4ull, expected_bytes) ||
            expected_bytes != static_cast<uint64_t>(src.rgba.size())) {
            return {};
        }

        const auto [dst_w, dst_h] = computeFitSize(src.width, src.height, max_side);
        if (dst_w == 0u || dst_h == 0u) {
            return {};
        }
        if (dst_w == src.width && dst_h == src.height) {
            return src;
        }

        uint64_t dst_pixels = 0;
        uint64_t dst_bytes = 0;
        if (!checkedMul(dst_w, dst_h, dst_pixels) ||
            !checkedMul(dst_pixels, 4ull, dst_bytes) ||
            dst_bytes > static_cast<uint64_t>(std::numeric_limits<size_t>::max())) {
            return {};
        }

        RgbaImage dst{};
        dst.width = dst_w;
        dst.height = dst_h;
        dst.rgba.resize(static_cast<size_t>(dst_bytes));

        const double scale_x = static_cast<double>(src.width) / static_cast<double>(dst_w);
        const double scale_y = static_cast<double>(src.height) / static_cast<double>(dst_h);
        constexpr double kInv255 = 1.0 / 255.0;

        auto toByte = [](const double v) noexcept -> uint8_t {
            const double clamped = std::clamp(v, 0.0, 1.0);
            return static_cast<uint8_t>(std::lround(clamped * 255.0));
        };

        for (uint32_t dy = 0; dy < dst_h; ++dy) {
            const double y0 = static_cast<double>(dy) * scale_y;
            const double y1 = static_cast<double>(dy + 1u) * scale_y;
            const uint32_t iy_begin = static_cast<uint32_t>(std::floor(y0));
            const uint32_t iy_end = std::min(src.height, static_cast<uint32_t>(std::ceil(y1)));

            uint8_t* dst_row = dst.rgba.data() + static_cast<size_t>(dy) * dst_w * 4u;

            for (uint32_t dx = 0; dx < dst_w; ++dx) {
                const double x0 = static_cast<double>(dx) * scale_x;
                const double x1 = static_cast<double>(dx + 1u) * scale_x;
                const uint32_t ix_begin = static_cast<uint32_t>(std::floor(x0));
                const uint32_t ix_end = std::min(src.width, static_cast<uint32_t>(std::ceil(x1)));

                double sum_r = 0.0;
                double sum_g = 0.0;
                double sum_b = 0.0;
                double sum_a = 0.0;
                double sum_w = 0.0;

                for (uint32_t sy = iy_begin; sy < iy_end; ++sy) {
                    const double wy =
                        std::min(static_cast<double>(sy + 1u), y1) -
                        std::max(static_cast<double>(sy), y0);
                    if (wy <= 0.0) {
                        continue;
                    }
                    const uint8_t* src_row = src.rgba.data() + static_cast<size_t>(sy) * src.width * 4u;
                    for (uint32_t sx = ix_begin; sx < ix_end; ++sx) {
                        const double wx =
                            std::min(static_cast<double>(sx + 1u), x1) -
                            std::max(static_cast<double>(sx), x0);
                        if (wx <= 0.0) {
                            continue;
                        }
                        const double w = wx * wy;
                        const uint8_t* px = src_row + static_cast<size_t>(sx) * 4u;
                        const double a = static_cast<double>(px[3]) * kInv255;
                        const double wa = w * a;
                        sum_r += wa * (static_cast<double>(px[0]) * kInv255);
                        sum_g += wa * (static_cast<double>(px[1]) * kInv255);
                        sum_b += wa * (static_cast<double>(px[2]) * kInv255);
                        sum_a += wa;
                        sum_w += w;
                    }
                }

                uint8_t* out_px = dst_row + static_cast<size_t>(dx) * 4u;
                const double out_a = (sum_w > 0.0) ? (sum_a / sum_w) : 0.0;
                const uint8_t a_byte = toByte(out_a);
                if (a_byte == 0u || sum_a <= 1e-12) {
                    out_px[0] = 0u;
                    out_px[1] = 0u;
                    out_px[2] = 0u;
                    out_px[3] = 0u;
                } else {
                    out_px[0] = toByte(sum_r / sum_a);
                    out_px[1] = toByte(sum_g / sum_a);
                    out_px[2] = toByte(sum_b / sum_a);
                    out_px[3] = a_byte;
                }
            }
        }

        return dst;
    }

} // namespace lfs::thumbnail
