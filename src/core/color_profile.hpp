/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include "core/export.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>

namespace lfs::core::color_profile {

    // Bounded, zero-dependency RGB color-space converter targeting sRGB (Rec.709 D65).
    // Supports ICC v2/v4 matrix+TRC profiles (including ProPhoto RGB / ROMM RGB,
    // Display P3, Adobe RGB) as well as CIE xy chromaticity + gamma descriptors.
    class LFS_IMAGE_CODECS_API ColorTransform {
    public:
        // Parse an embedded ICC v2/v4 RGB matrix+TRC profile and build a transform to sRGB.
        // Returns std::nullopt when the profile is malformed, non-RGB, unsupported, or already sRGB.
        [[nodiscard]] static std::optional<ColorTransform> fromIccProfile(
            std::span<const std::uint8_t> icc_bytes);

        // Build a transform from CIE 1931 xy primaries and white point (+ optional encoding gamma).
        // Set source_is_linear=true for linear scene-referred inputs (e.g. OpenEXR).
        // Returns std::nullopt when chromaticities are invalid or already match Rec.709/sRGB.
        [[nodiscard]] static std::optional<ColorTransform> fromChromaticities(
            double rx, double ry,
            double gx, double gy,
            double bx, double by,
            double wx, double wy,
            double encoding_gamma = 2.2,
            bool source_is_linear = false);

        // Exact ProPhoto RGB (ROMM RGB, ISO 22028-2) -> sRGB transform.
        [[nodiscard]] static ColorTransform proPhotoToSrgb();

        // In-place pixel conversion for interleaved RGB (channels==3) or RGBA (channels==4, alpha preserved).
        void convertU8(std::uint8_t* pixels, std::size_t pixel_count, int channels) const;
        void convertU16(std::uint16_t* pixels, std::size_t pixel_count, int channels) const;
        // For Float32 inputs: when source_is_linear_ is true (EXR), applies the linear 3x3 matrix only
        // and preserves HDR values above 1.0 without sRGB OETF re-encoding.
        // When source_is_linear_ is false, decodes TRC, converts primaries, and applies sRGB OETF.
        void convertFloat(float* pixels, std::size_t pixel_count, int channels) const;

        [[nodiscard]] const std::array<float, 9>& matrixToLinearSrgb() const noexcept {
            return matrix_to_linear_srgb_;
        }

    private:
        enum class TrcKind : std::uint8_t {
            Identity = 0,
            Gamma,
            RommRgb,
            Srgb,
            Parametric,
            Lut16,
        };

        struct TrcCurve {
            TrcKind kind = TrcKind::Identity;
            double g = 1.0;
            double a = 1.0;
            double b = 0.0;
            double c = 0.0;
            double d = 0.0;
            double e = 0.0;
            double f = 0.0;
            int para_type = 0;
            std::array<float, 256> lut_u8{};
            // Sparse or full 16-bit table copied from ICC curv tag (size <= 65536).
            // Stored as raw uint16 entries in [0, 65535].
            const std::uint16_t* raw_table_unused = nullptr;
            std::size_t table_size = 0;
        };

        // Internal heap storage for arbitrary ICC curv LUTs while keeping ColorTransform movable.
        struct CurveTable {
            TrcKind kind = TrcKind::Identity;
            double g = 1.0;
            double a = 1.0;
            double b = 0.0;
            double c = 0.0;
            double d = 0.0;
            double e = 0.0;
            double f = 0.0;
            int para_type = 0;
            std::array<float, 256> lut_u8{};
            std::array<float, 1025> lut_1025{};
            bool has_lut_1025 = false;

            [[nodiscard]] float eval(double x) const noexcept;
            void buildLuts();
        };

        std::array<CurveTable, 3> trc_{};
        std::array<float, 9> matrix_to_linear_srgb_{
            1.0f, 0.0f, 0.0f,
            0.0f, 1.0f, 0.0f,
            0.0f, 0.0f, 1.0f};
        bool source_is_linear_ = false;
    };

    // Bounded RIFF scanner that extracts the ICCP chunk payload from a WebP file buffer, if present.
    [[nodiscard]] LFS_IMAGE_CODECS_API std::span<const std::uint8_t> extractWebpIccChunk(
        std::span<const std::uint8_t> webp_bytes) noexcept;

} // namespace lfs::core::color_profile
