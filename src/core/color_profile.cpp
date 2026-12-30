/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "color_profile.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <string>
#include <vector>

namespace lfs::core::color_profile {

    namespace {

        constexpr std::size_t kMaxIccProfileBytes = 16u * 1024u * 1024u;
        constexpr std::uint32_t kMaxIccTagCount = 256u;
        constexpr std::uint32_t kMaxCurvEntries = 65536u;

        // Standard CIE D50 (ICC PCS) and D65 (sRGB / Rec.709) white points.
        constexpr std::array<double, 3> kWhiteD50{0.96422, 1.00000, 0.82521};
        constexpr std::array<double, 3> kWhiteD65{0.95047, 1.00000, 1.08883};

        // Bradford cone response matrix and its inverse.
        constexpr std::array<double, 9> kBradford{
            0.8951000,
            0.2664000,
            -0.1614000,
            -0.7502000,
            1.7135000,
            0.0367000,
            0.0389000,
            -0.0685000,
            1.0296000,
        };
        constexpr std::array<double, 9> kBradfordInv{
            0.9869929055,
            -0.1470542564,
            0.1599626517,
            0.4323052697,
            0.5183602715,
            0.0492912282,
            -0.0085286646,
            0.0400428217,
            0.9684866958,
        };

        // CIE XYZ (D65) -> Linear sRGB (Rec.709).
        constexpr std::array<double, 9> kXyzD65ToLinearSrgb{
            3.2404542,
            -1.5371385,
            -0.4985314,
            -0.9692660,
            1.8760108,
            0.0415560,
            0.0556434,
            -0.2040259,
            1.0572252,
        };

        // ICC PCS XYZ (D50) -> Linear sRGB (D65 via Bradford adaptation).
        constexpr std::array<double, 9> kPcsD50ToLinearSrgb{
            3.1338561,
            -1.6168667,
            -0.4906146,
            -0.9787684,
            1.9161415,
            0.0334540,
            0.0719453,
            -0.2289914,
            1.4052427,
        };

        // ROMM RGB (ProPhoto RGB) -> ICC PCS XYZ (D50) per ISO 22028-2.
        constexpr std::array<double, 9> kProPhotoToPcsD50{
            0.7976749,
            0.1351917,
            0.0313534,
            0.2880402,
            0.7118741,
            0.0000857,
            0.0000000,
            0.0000000,
            0.8252100,
        };

        std::array<double, 9> matMul3(const std::array<double, 9>& a, const std::array<double, 9>& b) noexcept {
            std::array<double, 9> out{};
            for (int r = 0; r < 3; ++r) {
                for (int c = 0; c < 3; ++c) {
                    out[r * 3 + c] = a[r * 3 + 0] * b[0 * 3 + c] +
                                     a[r * 3 + 1] * b[1 * 3 + c] +
                                     a[r * 3 + 2] * b[2 * 3 + c];
                }
            }
            return out;
        }

        std::array<double, 3> matVec3(const std::array<double, 9>& m, const std::array<double, 3>& v) noexcept {
            return {
                m[0] * v[0] + m[1] * v[1] + m[2] * v[2],
                m[3] * v[0] + m[4] * v[1] + m[5] * v[2],
                m[6] * v[0] + m[7] * v[1] + m[8] * v[2],
            };
        }

        std::optional<std::array<double, 9>> matInv3(const std::array<double, 9>& m) noexcept {
            const double c00 = m[4] * m[8] - m[5] * m[7];
            const double c01 = -(m[3] * m[8] - m[5] * m[6]);
            const double c02 = m[3] * m[7] - m[4] * m[6];
            const double det = m[0] * c00 + m[1] * c01 + m[2] * c02;
            if (!std::isfinite(det) || std::abs(det) <= 1e-12)
                return std::nullopt;
            const double inv = 1.0 / det;
            return std::array<double, 9>{
                c00 * inv,
                -(m[1] * m[8] - m[2] * m[7]) * inv,
                (m[1] * m[5] - m[2] * m[4]) * inv,
                c01 * inv,
                (m[0] * m[8] - m[2] * m[6]) * inv,
                -(m[0] * m[5] - m[2] * m[3]) * inv,
                c02 * inv,
                -(m[0] * m[7] - m[1] * m[6]) * inv,
                (m[0] * m[4] - m[1] * m[3]) * inv,
            };
        }

        std::optional<std::array<double, 9>> bradfordAdaptation(
            const std::array<double, 3>& src_white,
            const std::array<double, 3>& dst_white) noexcept {
            const auto src_cone = matVec3(kBradford, src_white);
            const auto dst_cone = matVec3(kBradford, dst_white);
            if (std::abs(src_cone[0]) < 1e-9 || std::abs(src_cone[1]) < 1e-9 || std::abs(src_cone[2]) < 1e-9)
                return std::nullopt;
            const std::array<double, 9> diag{
                dst_cone[0] / src_cone[0],
                0.0,
                0.0,
                0.0,
                dst_cone[1] / src_cone[1],
                0.0,
                0.0,
                0.0,
                dst_cone[2] / src_cone[2],
            };
            return matMul3(kBradfordInv, matMul3(diag, kBradford));
        }

        std::uint16_t readBe16(const std::uint8_t* p) noexcept {
            return static_cast<std::uint16_t>((static_cast<std::uint16_t>(p[0]) << 8) | p[1]);
        }

        std::uint32_t readBe32(const std::uint8_t* p) noexcept {
            return (static_cast<std::uint32_t>(p[0]) << 24) |
                   (static_cast<std::uint32_t>(p[1]) << 16) |
                   (static_cast<std::uint32_t>(p[2]) << 8) |
                   static_cast<std::uint32_t>(p[3]);
        }

        double readS15Fixed16(const std::uint8_t* p) noexcept {
            const auto raw = static_cast<std::int32_t>(readBe32(p));
            return static_cast<double>(raw) / 65536.0;
        }

        constexpr std::uint32_t fourcc(const char a, const char b, const char c, const char d) noexcept {
            return (static_cast<std::uint32_t>(static_cast<std::uint8_t>(a)) << 24) |
                   (static_cast<std::uint32_t>(static_cast<std::uint8_t>(b)) << 16) |
                   (static_cast<std::uint32_t>(static_cast<std::uint8_t>(c)) << 8) |
                   static_cast<std::uint32_t>(static_cast<std::uint8_t>(d));
        }

        inline double srgbEotf(const double x) noexcept {
            const double c = std::clamp(x, 0.0, 1.0);
            if (c <= 0.04045)
                return c / 12.92;
            return std::pow((c + 0.055) / 1.055, 2.4);
        }

        inline double rommRgbEotf(const double x) noexcept {
            const double c = std::clamp(x, 0.0, 1.0);
            // ISO 22028-2 ROMM RGB EOTF: linear toe Et = 16/512 = 1/32, gamma = 1.8.
            if (c < (16.0 / 512.0))
                return c / 16.0;
            return std::pow(c, 1.8);
        }

        inline float srgbOetfExact(const float x) noexcept {
            const float c = std::clamp(x, 0.0f, 1.0f);
            if (c <= 0.0031308f)
                return c * 12.92f;
            return 1.055f * std::pow(c, 1.0f / 2.4f) - 0.055f;
        }

        // Fast OETF lookup table (4096 bins with linear interpolation, < 2e-6 max error).
        struct SrgbOetfLut {
            static constexpr int kBins = 4096;
            std::array<float, kBins + 1> table{};

            SrgbOetfLut() {
                for (int i = 0; i <= kBins; ++i) {
                    table[static_cast<std::size_t>(i)] =
                        srgbOetfExact(static_cast<float>(i) / static_cast<float>(kBins));
                }
            }

            [[nodiscard]] inline float encode(const float linear) const noexcept {
                if (!std::isfinite(linear))
                    return (std::isinf(linear) && linear > 0.0f) ? 1.0f : 0.0f;
                if (linear <= 0.0f)
                    return 0.0f;
                if (linear >= 1.0f)
                    return 1.0f;
                if (linear <= 0.0031308f)
                    return linear * 12.92f;
                const float pos = linear * static_cast<float>(kBins);
                const int idx = std::clamp(static_cast<int>(pos), 0, kBins - 1);
                const float frac = pos - static_cast<float>(idx);
                const float v0 = table[static_cast<std::size_t>(idx)];
                const float v1 = table[static_cast<std::size_t>(idx + 1)];
                return v0 + (v1 - v0) * frac;
            }
        };

        const SrgbOetfLut& srgbOetfLut() noexcept {
            static const SrgbOetfLut lut;
            return lut;
        }

        bool matrixIsNearIdentity(const std::array<double, 9>& m, const double tol = 0.015) noexcept {
            for (int r = 0; r < 3; ++r) {
                for (int c = 0; c < 3; ++c) {
                    const double target = (r == c) ? 1.0 : 0.0;
                    if (std::abs(m[r * 3 + c] - target) > tol)
                        return false;
                }
            }
            return true;
        }

        bool parseXyzTag(std::span<const std::uint8_t> tag, std::array<double, 3>& out) noexcept {
            if (tag.size() < 20 || readBe32(tag.data()) != fourcc('X', 'Y', 'Z', ' '))
                return false;
            out[0] = readS15Fixed16(tag.data() + 8);
            out[1] = readS15Fixed16(tag.data() + 12);
            out[2] = readS15Fixed16(tag.data() + 16);
            return std::isfinite(out[0]) && std::isfinite(out[1]) && std::isfinite(out[2]);
        }

        bool isFiniteMatrix(const std::array<double, 9>& m) noexcept {
            for (const double v : m) {
                if (!std::isfinite(v))
                    return false;
            }
            return true;
        }

    } // namespace

    float ColorTransform::CurveTable::eval(const double x_in) const noexcept {
        if (!std::isfinite(x_in))
            return (std::isinf(x_in) && x_in > 0.0) ? 1.0f : 0.0f;
        const double x = std::clamp(x_in, 0.0, 1.0);
        switch (kind) {
        case TrcKind::Identity:
            return static_cast<float>(x);
        case TrcKind::Gamma:
            return static_cast<float>(std::pow(x, g));
        case TrcKind::RommRgb:
            return static_cast<float>(rommRgbEotf(x));
        case TrcKind::Srgb:
            return static_cast<float>(srgbEotf(x));
        case TrcKind::Parametric: {
            double y = x;
            switch (para_type) {
            case 0:
                y = std::pow(x, g);
                break;
            case 1:
                y = (a > 0.0 && x >= -b / a) ? std::pow(std::max(0.0, a * x + b), g) : 0.0;
                break;
            case 2:
                y = (a > 0.0 && x >= -b / a) ? (std::pow(std::max(0.0, a * x + b), g) + c) : c;
                break;
            case 3:
                y = (x >= d) ? std::pow(std::max(0.0, a * x + b), g) : (c * x);
                break;
            case 4:
                y = (x >= d) ? (std::pow(std::max(0.0, a * x + b), g) + e) : (c * x + f);
                break;
            default:
                y = x;
                break;
            }
            if (!std::isfinite(y))
                return 0.0f;
            return static_cast<float>(std::clamp(y, 0.0, 1.0));
        }
        case TrcKind::Lut16: {
            if (!has_lut_1025)
                return static_cast<float>(x);
            const double pos = x * 1024.0;
            if (!std::isfinite(pos))
                return 0.0f;
            const int idx = std::clamp(static_cast<int>(pos), 0, 1023);
            const double frac = pos - static_cast<double>(idx);
            const float v0 = lut_1025[static_cast<std::size_t>(idx)];
            const float v1 = lut_1025[static_cast<std::size_t>(idx + 1)];
            return v0 + static_cast<float>(frac) * (v1 - v0);
        }
        }
        return static_cast<float>(x);
    }

    void ColorTransform::CurveTable::buildLuts() {
        for (int i = 0; i < 256; ++i) {
            lut_u8[static_cast<std::size_t>(i)] = eval(static_cast<double>(i) / 255.0);
        }
        if (!has_lut_1025) {
            for (int i = 0; i <= 1024; ++i) {
                lut_1025[static_cast<std::size_t>(i)] = eval(static_cast<double>(i) / 1024.0);
            }
            has_lut_1025 = true;
        }
    }

    ColorTransform ColorTransform::proPhotoToSrgb() {
        ColorTransform xform;
        const auto m = matMul3(kPcsD50ToLinearSrgb, kProPhotoToPcsD50);
        for (std::size_t i = 0; i < 9; ++i)
            xform.matrix_to_linear_srgb_[i] = static_cast<float>(m[i]);
        for (auto& curve : xform.trc_) {
            curve.kind = TrcKind::RommRgb;
            curve.buildLuts();
        }
        xform.source_is_linear_ = false;
        return xform;
    }

    std::optional<ColorTransform> ColorTransform::fromIccProfile(
        const std::span<const std::uint8_t> icc) {
        if (icc.size() < 132 || icc.size() > kMaxIccProfileBytes)
            return std::nullopt;

        // Verify ICC magic ('acsp') and RGB -> XYZ PCS matrix profile.
        if (readBe32(icc.data() + 36) != fourcc('a', 'c', 's', 'p'))
            return std::nullopt;
        if (readBe32(icc.data() + 16) != fourcc('R', 'G', 'B', ' '))
            return std::nullopt;
        if (readBe32(icc.data() + 20) != fourcc('X', 'Y', 'Z', ' '))
            return std::nullopt;

        const std::uint32_t tag_count = readBe32(icc.data() + 128);
        if (tag_count == 0 || tag_count > kMaxIccTagCount)
            return std::nullopt;
        if (132u + static_cast<std::size_t>(tag_count) * 12u > icc.size())
            return std::nullopt;

        auto find_tag = [&](const std::uint32_t sig) -> std::span<const std::uint8_t> {
            for (std::uint32_t i = 0; i < tag_count; ++i) {
                const std::uint8_t* entry = icc.data() + 132u + static_cast<std::size_t>(i) * 12u;
                if (readBe32(entry) != sig)
                    continue;
                const std::uint32_t offset = readBe32(entry + 4);
                const std::uint32_t size = readBe32(entry + 8);
                if (offset <= icc.size() && size <= icc.size() - offset)
                    return icc.subspan(offset, size);
                return {};
            }
            return {};
        };

        std::array<double, 3> r_xyz{}, g_xyz{}, b_xyz{};
        if (!parseXyzTag(find_tag(fourcc('r', 'X', 'Y', 'Z')), r_xyz) ||
            !parseXyzTag(find_tag(fourcc('g', 'X', 'Y', 'Z')), g_xyz) ||
            !parseXyzTag(find_tag(fourcc('b', 'X', 'Y', 'Z')), b_xyz)) {
            return std::nullopt;
        }

        // Columns are rXYZ, gXYZ, bXYZ in ICC PCS D50 space.
        const std::array<double, 9> rgb_to_pcs_d50{
            r_xyz[0],
            g_xyz[0],
            b_xyz[0],
            r_xyz[1],
            g_xyz[1],
            b_xyz[1],
            r_xyz[2],
            g_xyz[2],
            b_xyz[2],
        };
        const auto rgb_to_linear_srgb = matMul3(kPcsD50ToLinearSrgb, rgb_to_pcs_d50);
        if (!isFiniteMatrix(rgb_to_linear_srgb))
            return std::nullopt;

        const auto parse_trc = [&](const std::uint32_t sig, CurveTable& out) -> bool {
            const auto tag = find_tag(sig);
            if (tag.size() < 12)
                return false;
            const std::uint32_t type = readBe32(tag.data());
            if (type == fourcc('c', 'u', 'r', 'v')) {
                const std::uint32_t count = readBe32(tag.data() + 8);
                if (count > kMaxCurvEntries)
                    return false;
                if (12u + static_cast<std::size_t>(count) * 2u > tag.size())
                    return false;
                if (count == 0) {
                    out.kind = TrcKind::Identity;
                } else if (count == 1) {
                    const std::uint16_t u8f8 = readBe16(tag.data() + 12);
                    const double gamma = static_cast<double>(u8f8) / 256.0;
                    if (!(gamma > 0.0) || !std::isfinite(gamma))
                        return false;
                    out.kind = TrcKind::Gamma;
                    out.g = gamma;
                } else {
                    out.kind = TrcKind::Lut16;
                    out.has_lut_1025 = true;
                    const double max_idx = static_cast<double>(count - 1);
                    for (int i = 0; i <= 1024; ++i) {
                        const double pos = (static_cast<double>(i) / 1024.0) * max_idx;
                        const std::uint32_t i0 = std::min(count - 1, static_cast<std::uint32_t>(pos));
                        const std::uint32_t i1 = std::min(count - 1, i0 + 1u);
                        const double frac = pos - static_cast<double>(i0);
                        const double v0 = static_cast<double>(readBe16(tag.data() + 12u + i0 * 2u)) / 65535.0;
                        const double v1 = static_cast<double>(readBe16(tag.data() + 12u + i1 * 2u)) / 65535.0;
                        out.lut_1025[static_cast<std::size_t>(i)] =
                            static_cast<float>(std::clamp(v0 + (v1 - v0) * frac, 0.0, 1.0));
                    }
                }
                out.buildLuts();
                return true;
            }
            if (type == fourcc('p', 'a', 'r', 'a')) {
                const std::uint16_t func_type = readBe16(tag.data() + 8);
                static constexpr std::array<std::size_t, 5> kParamCount{1, 3, 4, 5, 7};
                if (func_type >= kParamCount.size())
                    return false;
                const std::size_t n_params = kParamCount[func_type];
                if (12u + n_params * 4u > tag.size())
                    return false;
                out.kind = TrcKind::Parametric;
                out.para_type = static_cast<int>(func_type);
                out.g = readS15Fixed16(tag.data() + 12);
                if (n_params >= 3) {
                    out.a = readS15Fixed16(tag.data() + 16);
                    out.b = readS15Fixed16(tag.data() + 20);
                }
                if (n_params >= 4)
                    out.c = readS15Fixed16(tag.data() + 24);
                if (n_params >= 5)
                    out.d = readS15Fixed16(tag.data() + 28);
                if (n_params >= 7) {
                    out.e = readS15Fixed16(tag.data() + 32);
                    out.f = readS15Fixed16(tag.data() + 36);
                }
                if (!std::isfinite(out.g) || !(out.g > 0.0))
                    return false;
                out.buildLuts();
                return true;
            }
            return false;
        };

        ColorTransform xform;
        if (!parse_trc(fourcc('r', 'T', 'R', 'C'), xform.trc_[0]) ||
            !parse_trc(fourcc('g', 'T', 'R', 'C'), xform.trc_[1]) ||
            !parse_trc(fourcc('b', 'T', 'R', 'C'), xform.trc_[2])) {
            return std::nullopt;
        }

        // Fast no-op check: if both primaries and TRC already match sRGB, skip conversion
        // so standard sRGB images stay bit-exact with zero overhead.
        if (matrixIsNearIdentity(rgb_to_linear_srgb, 0.015)) {
            bool trc_is_srgb = true;
            constexpr std::array<double, 6> kProbes{0.05, 0.1, 0.25, 0.5, 0.75, 0.9};
            for (int c = 0; c < 3 && trc_is_srgb; ++c) {
                for (const double x : kProbes) {
                    if (std::abs(static_cast<double>(xform.trc_[static_cast<std::size_t>(c)].eval(x)) -
                                 srgbEotf(x)) > 0.015) {
                        trc_is_srgb = false;
                        break;
                    }
                }
            }
            if (trc_is_srgb)
                return std::nullopt;
        }

        for (std::size_t i = 0; i < 9; ++i)
            xform.matrix_to_linear_srgb_[i] = static_cast<float>(rgb_to_linear_srgb[i]);
        xform.source_is_linear_ = false;
        return xform;
    }

    std::optional<ColorTransform> ColorTransform::fromChromaticities(
        const double rx, const double ry,
        const double gx, const double gy,
        const double bx, const double by,
        const double wx, const double wy,
        const double encoding_gamma,
        const bool source_is_linear) {
        if (!std::isfinite(rx) || !std::isfinite(ry) ||
            !std::isfinite(gx) || !std::isfinite(gy) ||
            !std::isfinite(bx) || !std::isfinite(by) ||
            !std::isfinite(wx) || !std::isfinite(wy) ||
            std::abs(ry) <= 1e-6 || std::abs(gy) <= 1e-6 || std::abs(by) <= 1e-6 || wy <= 1e-6) {
            return std::nullopt;
        }

        const std::array<double, 9> primaries{
            rx / ry,
            gx / gy,
            bx / by,
            1.0,
            1.0,
            1.0,
            (1.0 - rx - ry) / ry,
            (1.0 - gx - gy) / gy,
            (1.0 - bx - by) / by,
        };
        const auto inv_primaries = matInv3(primaries);
        if (!inv_primaries)
            return std::nullopt;

        const std::array<double, 3> white_xyz{wx / wy, 1.0, (1.0 - wx - wy) / wy};
        const auto scales = matVec3(*inv_primaries, white_xyz);
        // Each scale is the luminance of a primary, so it takes the sign of its y. The blue
        // primary of ACES2065-1 (AP0) is imaginary with y = -0.077.
        if (!(scales[0] / ry > 0.0) || !(scales[1] / gy > 0.0) || !(scales[2] / by > 0.0))
            return std::nullopt;

        const std::array<double, 9> rgb_to_xyz{
            primaries[0] * scales[0],
            primaries[1] * scales[1],
            primaries[2] * scales[2],
            primaries[3] * scales[0],
            primaries[4] * scales[1],
            primaries[5] * scales[2],
            primaries[6] * scales[0],
            primaries[7] * scales[1],
            primaries[8] * scales[2],
        };

        const auto adapt = bradfordAdaptation(white_xyz, kWhiteD65);
        if (!adapt)
            return std::nullopt;

        const auto rgb_to_linear_srgb = matMul3(kXyzD65ToLinearSrgb, matMul3(*adapt, rgb_to_xyz));
        if (!isFiniteMatrix(rgb_to_linear_srgb))
            return std::nullopt;

        const bool near_srgb_matrix = matrixIsNearIdentity(rgb_to_linear_srgb, 0.015);
        if (source_is_linear && near_srgb_matrix)
            return std::nullopt;

        const bool is_prophoto_primaries =
            std::abs(rx - 0.7347) < 0.01 && std::abs(ry - 0.2653) < 0.01 &&
            std::abs(gx - 0.1596) < 0.01 && std::abs(gy - 0.8404) < 0.01;

        ColorTransform xform;
        for (std::size_t i = 0; i < 9; ++i)
            xform.matrix_to_linear_srgb_[i] = static_cast<float>(rgb_to_linear_srgb[i]);
        xform.source_is_linear_ = source_is_linear;

        if (!source_is_linear) {
            const double gamma = (std::isfinite(encoding_gamma) && encoding_gamma > 0.1 && encoding_gamma < 10.0)
                                     ? encoding_gamma
                                     : 2.2;
            const bool near_srgb_gamma = std::abs(gamma - 2.2) < 0.08;
            if (near_srgb_matrix && near_srgb_gamma)
                return std::nullopt;

            for (auto& curve : xform.trc_) {
                if (is_prophoto_primaries && std::abs(gamma - 1.8) < 0.08) {
                    curve.kind = TrcKind::RommRgb;
                } else {
                    curve.kind = TrcKind::Gamma;
                    curve.g = gamma;
                }
                curve.buildLuts();
            }
        }
        return xform;
    }

    void ColorTransform::convertU8(std::uint8_t* pixels, const std::size_t pixel_count, const int channels) const {
        if (!pixels || pixel_count == 0 || (channels != 3 && channels != 4))
            return;
        const auto& m = matrix_to_linear_srgb_;
        const auto& lut_r = trc_[0].lut_u8;
        const auto& lut_g = trc_[1].lut_u8;
        const auto& lut_b = trc_[2].lut_u8;
        const auto& oetf = srgbOetfLut();

        for (std::size_t i = 0; i < pixel_count; ++i) {
            auto* p = pixels + i * static_cast<std::size_t>(channels);
            const float lr = lut_r[p[0]];
            const float lg = lut_g[p[1]];
            const float lb = lut_b[p[2]];

            const float sr = oetf.encode(m[0] * lr + m[1] * lg + m[2] * lb);
            const float sg = oetf.encode(m[3] * lr + m[4] * lg + m[5] * lb);
            const float sb = oetf.encode(m[6] * lr + m[7] * lg + m[8] * lb);

            p[0] = static_cast<std::uint8_t>(std::clamp(static_cast<int>(sr * 255.0f + 0.5f), 0, 255));
            p[1] = static_cast<std::uint8_t>(std::clamp(static_cast<int>(sg * 255.0f + 0.5f), 0, 255));
            p[2] = static_cast<std::uint8_t>(std::clamp(static_cast<int>(sb * 255.0f + 0.5f), 0, 255));
        }
    }

    void ColorTransform::convertU16(std::uint16_t* pixels, const std::size_t pixel_count, const int channels) const {
        if (!pixels || pixel_count == 0 || (channels != 3 && channels != 4))
            return;
        const auto& m = matrix_to_linear_srgb_;
        const auto& oetf = srgbOetfLut();

        // Use 1025-entry piecewise-linear EOTF LUT for fast, accurate 16-bit decoding.
        const auto eval_u16 = [](const CurveTable& curve, const std::uint16_t v) noexcept -> float {
            const float pos = static_cast<float>(v) * (1024.0f / 65535.0f);
            const int idx = std::min(1023, static_cast<int>(pos));
            const float frac = pos - static_cast<float>(idx);
            const float v0 = curve.lut_1025[static_cast<std::size_t>(idx)];
            const float v1 = curve.lut_1025[static_cast<std::size_t>(idx + 1)];
            return v0 + (v1 - v0) * frac;
        };

        for (std::size_t i = 0; i < pixel_count; ++i) {
            auto* p = pixels + i * static_cast<std::size_t>(channels);
            const float lr = eval_u16(trc_[0], p[0]);
            const float lg = eval_u16(trc_[1], p[1]);
            const float lb = eval_u16(trc_[2], p[2]);

            const float sr = oetf.encode(m[0] * lr + m[1] * lg + m[2] * lb);
            const float sg = oetf.encode(m[3] * lr + m[4] * lg + m[5] * lb);
            const float sb = oetf.encode(m[6] * lr + m[7] * lg + m[8] * lb);

            p[0] = static_cast<std::uint16_t>(std::clamp(static_cast<int>(sr * 65535.0f + 0.5f), 0, 65535));
            p[1] = static_cast<std::uint16_t>(std::clamp(static_cast<int>(sg * 65535.0f + 0.5f), 0, 65535));
            p[2] = static_cast<std::uint16_t>(std::clamp(static_cast<int>(sb * 65535.0f + 0.5f), 0, 65535));
        }
    }

    void ColorTransform::convertFloat(float* pixels, const std::size_t pixel_count, const int channels) const {
        if (!pixels || pixel_count == 0 || (channels != 3 && channels != 4))
            return;
        const auto& m = matrix_to_linear_srgb_;

        if (source_is_linear_) {
            for (std::size_t i = 0; i < pixel_count; ++i) {
                auto* p = pixels + i * static_cast<std::size_t>(channels);
                const float r = std::isfinite(p[0]) ? p[0] : 0.0f;
                const float g = std::isfinite(p[1]) ? p[1] : 0.0f;
                const float b = std::isfinite(p[2]) ? p[2] : 0.0f;
                p[0] = m[0] * r + m[1] * g + m[2] * b;
                p[1] = m[3] * r + m[4] * g + m[5] * b;
                p[2] = m[6] * r + m[7] * g + m[8] * b;
            }
            return;
        }

        const auto& oetf = srgbOetfLut();
        for (std::size_t i = 0; i < pixel_count; ++i) {
            auto* p = pixels + i * static_cast<std::size_t>(channels);
            const float lr = trc_[0].eval(static_cast<double>(p[0]));
            const float lg = trc_[1].eval(static_cast<double>(p[1]));
            const float lb = trc_[2].eval(static_cast<double>(p[2]));
            p[0] = oetf.encode(m[0] * lr + m[1] * lg + m[2] * lb);
            p[1] = oetf.encode(m[3] * lr + m[4] * lg + m[5] * lb);
            p[2] = oetf.encode(m[6] * lr + m[7] * lg + m[8] * lb);
        }
    }

    std::span<const std::uint8_t> extractWebpIccChunk(
        const std::span<const std::uint8_t> webp) noexcept {
        if (webp.size() < 20 ||
            std::memcmp(webp.data(), "RIFF", 4) != 0 ||
            std::memcmp(webp.data() + 8, "WEBP", 4) != 0) {
            return {};
        }
        std::size_t offset = 12;
        constexpr int kMaxChunks = 64;
        for (int chunk = 0; chunk < kMaxChunks && offset + 8 <= webp.size(); ++chunk) {
            const std::uint32_t chunk_size =
                static_cast<std::uint32_t>(webp[offset + 4]) |
                (static_cast<std::uint32_t>(webp[offset + 5]) << 8) |
                (static_cast<std::uint32_t>(webp[offset + 6]) << 16) |
                (static_cast<std::uint32_t>(webp[offset + 7]) << 24);
            const std::size_t payload_offset = offset + 8;
            if (chunk_size > webp.size() - payload_offset)
                return {};
            if (std::memcmp(webp.data() + offset, "ICCP", 4) == 0) {
                return webp.subspan(payload_offset, chunk_size);
            }
            const std::size_t padded = static_cast<std::size_t>(chunk_size) + (chunk_size & 1u);
            if (padded > webp.size() - payload_offset)
                return {};
            offset = payload_offset + padded;
        }
        return {};
    }

} // namespace lfs::core::color_profile
