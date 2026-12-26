/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */
#pragma once

#include "core/logger.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <vector>

namespace lfs::io::sog {
    std::vector<float> cluster_codebook(const float* values, size_t count);

    inline constexpr float OPACITY_MAX_V3 = (255.0f / 204.0f) * (255.0f / 204.0f); // 1.5625
    inline constexpr float SCALE_IMPORTANCE_V3 = 0.25f;

    inline float inverse_log_transform(float value) {
        float sign = value >= 0 ? 1.0f : -1.0f;
        return sign * (std::exp(std::abs(value)) - 1.0f);
    }

    // SOG v3 quadratic opacity encoding: byte = clamp(floor(sqrt(a) * 204 + 0.5), 0, 255).
    // Matches JS Math.round(Math.sqrt(a) * 204); exact at a=0 -> 0, a=1 -> 204, a>=1.5625 -> 255.
    inline uint8_t encode_opacity_v3(float alpha) {
        if (!(alpha > 0.0f) || !std::isfinite(alpha))
            return 0;
        const double q = std::floor(std::sqrt(static_cast<double>(alpha)) * 204.0 + 0.5);
        return static_cast<uint8_t>(std::clamp(q, 0.0, 255.0));
    }

    // SOG v3 quadratic opacity decoding: a = (byte / 204)^2.
    inline float decode_opacity_v3(uint8_t byte) {
        const float x = static_cast<float>(byte) / 204.0f;
        return x * x;
    }

    // SOG v3 24-bit exponential map quaternion encoding (input [w, x, y, z], output RGBA with A=255).
    // Identity (1, 0, 0, 0) encodes exactly as (128, 128, 128, 255).
    // Rescales by max component magnitude before computing Euclidean norm so both tiny nonzero
    // (e.g. 1e-13) and huge finite quaternions normalize safely without underflow or overflow.
    inline std::array<uint8_t, 4> encode_quat_expmap(float w, float x, float y, float z) {
        constexpr double kInvHalfPi = 2.0 / 3.14159265358979323846;
        if (!std::isfinite(w) || !std::isfinite(x) || !std::isfinite(y) || !std::isfinite(z)) {
            return {128, 128, 128, 255};
        }
        double qw = static_cast<double>(w);
        double qx = static_cast<double>(x);
        double qy = static_cast<double>(y);
        double qz = static_cast<double>(z);
        const double max_abs = std::max({std::abs(qw), std::abs(qx), std::abs(qy), std::abs(qz)});
        if (!(max_abs > 0.0)) {
            return {128, 128, 128, 255};
        }
        qw /= max_abs;
        qx /= max_abs;
        qy /= max_abs;
        qz /= max_abs;
        const double inv_len = ((qw < 0.0) ? -1.0 : 1.0) / std::sqrt(qw * qw + qx * qx + qy * qy + qz * qz);
        qw *= inv_len;
        qx *= inv_len;
        qy *= inv_len;
        qz *= inv_len;
        const double vlen = std::sqrt(qx * qx + qy * qy + qz * qz);
        const double scale = (vlen > 1e-12) ? (kInvHalfPi * std::atan2(vlen, qw) / vlen) : kInvHalfPi;
        const auto to_byte = [](double p) -> uint8_t {
            // Matches JS Math.round(p * 127 + 128) = floor(p * 127 + 128.5).
            const double q = std::floor(p * 127.0 + 128.5);
            return static_cast<uint8_t>(std::clamp(q, 0.0, 255.0));
        };
        return {to_byte(qx * scale), to_byte(qy * scale), to_byte(qz * scale), 255};
    }

    // SOG v3 24-bit exponential map quaternion decoding -> returns [x, y, z, w] matching unpack_quaternion.
    inline std::array<float, 4> decode_quat_expmap(uint8_t r, uint8_t g, uint8_t b) {
        constexpr double kHalfPi = 3.14159265358979323846 * 0.5;
        const double px = static_cast<double>(static_cast<int>(r) - 128) / 127.0;
        const double py = static_cast<double>(static_cast<int>(g) - 128) / 127.0;
        const double pz = static_cast<double>(static_cast<int>(b) - 128) / 127.0;
        const double len = std::sqrt(px * px + py * py + pz * pz);
        if (len < 1e-12) {
            return {0.0f, 0.0f, 0.0f, 1.0f};
        }
        const double half_angle = len * kHalfPi;
        const double w = std::cos(half_angle);
        const double s = std::sin(half_angle) / len;
        return {
            static_cast<float>(px * s),
            static_cast<float>(py * s),
            static_cast<float>(pz * s),
            static_cast<float>(w)};
    }

    // SOG v2 smallest-three quaternion packing with rounding (input [w, x, y, z]).
    inline std::array<uint8_t, 4> pack_quaternion_v2(float w, float x, float y, float z) {
        if (!std::isfinite(w) || !std::isfinite(x) || !std::isfinite(y) || !std::isfinite(z)) {
            return {128, 128, 128, 252};
        }
        double q[4] = {static_cast<double>(w), static_cast<double>(x),
                       static_cast<double>(y), static_cast<double>(z)};
        const double max_abs = std::max({std::abs(q[0]), std::abs(q[1]), std::abs(q[2]), std::abs(q[3])});
        if (!(max_abs > 0.0)) {
            return {128, 128, 128, 252};
        }
        for (double& c : q)
            c /= max_abs;
        const double len = std::sqrt(q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]);
        for (double& c : q)
            c /= len;
        int max_comp = 0;
        for (int j = 1; j < 4; ++j) {
            if (std::abs(q[j]) > std::abs(q[max_comp]))
                max_comp = j;
        }
        if (q[max_comp] < 0.0) {
            for (double& c : q)
                c = -c;
        }
        constexpr double kSqrt2 = 1.41421356237309504880;
        for (double& c : q)
            c *= kSqrt2;
        static constexpr int kIdxTable[4][3] = {{1, 2, 3}, {0, 2, 3}, {0, 1, 3}, {0, 1, 2}};
        const int* idx = kIdxTable[max_comp];
        const auto quant = [](double v) -> uint8_t {
            const double qv = std::floor((v * 0.5 + 0.5) * 255.0 + 0.5);
            return static_cast<uint8_t>(std::clamp(qv, 0.0, 255.0));
        };
        return {
            quant(q[idx[0]]),
            quant(q[idx[1]]),
            quant(q[idx[2]]),
            static_cast<uint8_t>(252 + max_comp)};
    }

    inline std::array<float, 4> unpack_quaternion(
        uint8_t a, uint8_t b, uint8_t c, uint8_t type) {

        // Determine which component was largest during packing
        int largest = type - 252; // 0=w, 1=x, 2=y, 3=z
        if (largest < 0 || largest > 3) {
            LOG_WARN("Invalid quaternion type: {}, defaulting to w", type);
            largest = 0;
        }

        // Unpack the three stored components with sqrt(2) scaling
        constexpr float sqrt2 = 1.41421356237f;
        float v0 = (a / 255.0f - 0.5f) * sqrt2;
        float v1 = (b / 255.0f - 0.5f) * sqrt2;
        float v2 = (c / 255.0f - 0.5f) * sqrt2;

        // Reconstruct the largest component
        float largest_val = std::sqrt(std::clamp(1.0f - (v0 * v0 + v1 * v1 + v2 * v2), 0.0f, 1.0f));

        // Build the quaternion [x, y, z, w] based on what was packed
        std::array<float, 4> quat; // [x, y, z, w]

        if (largest == 0) {
            quat[0] = v0;          // x
            quat[1] = v1;          // y
            quat[2] = v2;          // z
            quat[3] = largest_val; // w
        } else if (largest == 1) {
            quat[0] = largest_val; // x
            quat[1] = v1;          // y
            quat[2] = v2;          // z
            quat[3] = v0;          // w
        } else if (largest == 2) {
            quat[0] = v1;          // x
            quat[1] = largest_val; // y
            quat[2] = v2;          // z
            quat[3] = v0;          // w
        } else {
            quat[0] = v1;          // x
            quat[1] = v2;          // y
            quat[2] = largest_val; // z
            quat[3] = v0;          // w
        }

        // Normalize quaternion
        float len = std::sqrt(quat[0] * quat[0] + quat[1] * quat[1] +
                              quat[2] * quat[2] + quat[3] * quat[3]);
        if (len > 0) {
            for (auto& v : quat)
                v /= len;
        }

        return quat; // Returns [x, y, z, w]
    }

} // namespace lfs::io::sog
