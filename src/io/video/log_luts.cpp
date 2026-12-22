/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "io/video/log_luts.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <mutex>
#include <stdexcept>
#include <string>
#include <vector>

namespace lfs::io::video {

    namespace {
        constexpr int kLatticeSize = 33;

        using Matrix = std::array<std::array<double, 3>, 3>;

        // CIE 1931 xy of red, green and blue. Every gamut here has a D65 white point.
        struct Primaries {
            std::array<double, 2> r, g, b;
        };

        constexpr Primaries kRec709{{0.640, 0.330}, {0.300, 0.600}, {0.150, 0.060}};
        constexpr Primaries kRec2020{{0.708, 0.292}, {0.170, 0.797}, {0.131, 0.046}};
        constexpr Primaries kSGamut3Cine{{0.766, 0.275}, {0.225, 0.800}, {0.089, -0.087}};
        constexpr Primaries kVGamut{{0.730, 0.280}, {0.165, 0.840}, {0.100, -0.030}};
        constexpr Primaries kDGamut{{0.71, 0.31}, {0.21, 0.88}, {0.09, -0.08}};
        // Protune Native, as published in the ACES OpenColorIO configuration.
        constexpr Primaries kGoProNative{{0.69848, 0.19303}, {0.32956, 1.02460}, {0.10844, -0.03468}};

        // GoPro Labs: L = (base^v - 1) / (base - 1) with 1.0 at sensor clipping. Its nominal
        // metering places middle grey 1.8 stops low, which the exposure gain restores.
        double decodeGoPro(const double base, const double v) {
            return (std::pow(base, v) - 1.0) / (base - 1.0) * std::exp2(1.8);
        }
        double decodeGpLog(const double v) { return decodeGoPro(400.0, v); }
        double decodeGpLog2(const double v) { return decodeGoPro(600.0, v); }

        // Sony, Technical Summary for S-Gamut3.Cine/S-Log3 and S-Gamut3/S-Log3.
        double decodeSLog3(const double v) {
            const double code = v * 1023.0;
            return code >= 171.2102946929 ? std::pow(10.0, (code - 420.0) / 261.5) * (0.18 + 0.01) - 0.01
                                          : (code - 95.0) * 0.01125 / (171.2102946929 - 95.0);
        }

        // Panasonic, V-Log/V-Gamut Reference Manual.
        double decodeVLog(const double v) {
            return v < 0.181 ? (v - 0.125) / 5.6 : std::pow(10.0, (v - 0.598206) / 0.241514) - 0.00873;
        }

        // DJI, White Paper on D-Log and D-Gamut.
        double decodeDLog(const double v) {
            return v <= 0.14 ? (v - 0.0929) / 6.025
                             : (std::pow(10.0, 3.89616 * v - 2.27752) - 0.0108) / 0.9892;
        }

        // DJI has not published D-Log M. It spends about twice as many codes per stop as D-Log, so
        // D-Log would double the contrast. This is black at 0 and 18% grey at 0.414 on a plain log
        // curve, whose one free constant follows the exposure series of Osmo cameras measured in
        // https://github.com/jens-krause/dlogm-dctl to about a third of a stop.
        double decodeDLogM(const double v) {
            constexpr double a = 35.0;
            return (std::pow(1.0 + a * 0.18, v / 0.414) - 1.0) / a;
        }

        // Apple, Apple Log Profile White Paper.
        double decodeAppleLog(const double v) {
            constexpr double r0 = -0.05641088;
            constexpr double rt = 0.01;
            constexpr double c = 47.28711236;
            constexpr double pt = c * (rt - r0) * (rt - r0);
            if (v >= pt)
                return std::exp2((v - 0.69336945) / 0.08550479) - 0.00964052;
            return v >= 0.0 ? std::sqrt(v / c) + r0 : r0;
        }

        struct Definition {
            LogProfile profile;
            double (*decode)(double);
            Primaries primaries;
        };

        constexpr std::array kDefinitions{
            Definition{{"gopro-gplog2", "GoPro GP-Log2"}, decodeGpLog2, kRec2020},
            Definition{{"gopro-gplog", "GoPro GP-Log"}, decodeGpLog, kGoProNative},
            // Sony, Technical Summary, Q4: S-Log3 is recorded in full range.
            Definition{{.id = "sony-slog3", .name = "Sony S-Log3 / S-Gamut3.Cine", .full_range = true}, decodeSLog3, kSGamut3Cine},
            Definition{{"panasonic-vlog", "Panasonic V-Log"}, decodeVLog, kVGamut},
            Definition{{"dji-dlog", "DJI D-Log"}, decodeDLog, kDGamut},
            Definition{{"dji-dlog-m", "DJI D-Log M", true}, decodeDLogM, kDGamut},
            Definition{{"apple-log", "Apple Log"}, decodeAppleLog, kRec2020},
        };

        constexpr auto kProfiles = [] {
            std::array<LogProfile, kDefinitions.size()> profiles{};
            std::ranges::transform(kDefinitions, profiles.begin(), &Definition::profile);
            return profiles;
        }();

        size_t requireProfile(const std::string_view id) {
            const auto found = std::ranges::find(kProfiles, id, &LogProfile::id);
            if (found == kProfiles.end())
                throw std::invalid_argument("Unknown built-in Log profile: " + std::string(id));
            return static_cast<size_t>(found - kProfiles.begin());
        }

        Matrix inverse(const Matrix& m) {
            Matrix out{};
            for (int row = 0; row < 3; ++row) {
                for (int column = 0; column < 3; ++column) {
                    const int a = (column + 1) % 3, b = (column + 2) % 3;
                    const int c = (row + 1) % 3, d = (row + 2) % 3;
                    out[row][column] = m[a][c] * m[b][d] - m[a][d] * m[b][c];
                }
            }
            const double determinant = m[0][0] * out[0][0] + m[0][1] * out[1][0] + m[0][2] * out[2][0];
            for (auto& row : out)
                for (double& value : row)
                    value /= determinant;
            return out;
        }

        std::array<double, 3> multiply(const Matrix& m, const std::array<double, 3>& v) {
            std::array<double, 3> out{};
            for (int row = 0; row < 3; ++row)
                out[row] = m[row][0] * v[0] + m[row][1] * v[1] + m[row][2] * v[2];
            return out;
        }

        Matrix rgbToXyz(const Primaries& primaries) {
            constexpr std::array<double, 3> white{0.3127 / 0.3290, 1.0, (1.0 - 0.3127 - 0.3290) / 0.3290};
            Matrix matrix{};
            const std::array columns{primaries.r, primaries.g, primaries.b};
            for (int column = 0; column < 3; ++column) {
                const auto [x, y] = columns[column];
                matrix[0][column] = x;
                matrix[1][column] = y;
                matrix[2][column] = 1.0 - x - y;
            }
            const auto gains = multiply(inverse(matrix), white);
            for (auto& row : matrix)
                for (int column = 0; column < 3; ++column)
                    row[column] *= gains[column];
            return matrix;
        }

        // Rec.709 camera curve with a smooth shoulder, so highlights roll off instead of clipping.
        // Values up to the knee, middle grey included, are reproduced exactly.
        float encodeDisplay(const double linear) {
            constexpr double knee = 0.6;
            const double x = std::max(linear, 0.0);
            const double y = x <= knee ? x : 1.0 - (1.0 - knee) * std::exp((knee - x) / (1.0 - knee));
            return static_cast<float>(y < 0.018 ? 4.5 * y : 1.099 * std::pow(y, 0.45) - 0.099);
        }

        std::shared_ptr<const CubeLut> bake(const Definition& definition) {
            std::array<double, kLatticeSize> linear{};
            for (int i = 0; i < kLatticeSize; ++i)
                linear[i] = definition.decode(static_cast<double>(i) / (kLatticeSize - 1));
            const Matrix to_xyz = rgbToXyz(definition.primaries);
            const Matrix from_xyz = inverse(rgbToXyz(kRec709));
            std::vector<float> rgb;
            rgb.reserve(static_cast<size_t>(kLatticeSize) * kLatticeSize * kLatticeSize * 3);
            for (int b = 0; b < kLatticeSize; ++b)
                for (int g = 0; g < kLatticeSize; ++g)
                    for (int r = 0; r < kLatticeSize; ++r)
                        for (const double value : multiply(from_xyz, multiply(to_xyz, {linear[r], linear[g], linear[b]})))
                            rgb.push_back(encodeDisplay(value));
            return CubeLut::create(kLatticeSize, rgb);
        }
    } // namespace

    std::span<const LogProfile> logProfiles() noexcept { return kProfiles; }

    const LogProfile* findLogProfile(const std::string_view id) noexcept {
        const auto found = std::ranges::find(kProfiles, id, &LogProfile::id);
        return found == kProfiles.end() ? nullptr : &*found;
    }

    double decodeLogValue(const std::string_view id, const double code) {
        return kDefinitions[requireProfile(id)].decode(code);
    }

    std::shared_ptr<const CubeLut> logProfileLut(const std::string_view id) {
        static std::array<std::once_flag, kDefinitions.size()> flags;
        static std::array<std::shared_ptr<const CubeLut>, kDefinitions.size()> luts;
        const size_t index = requireProfile(id);
        std::call_once(flags[index], [&] { luts[index] = bake(kDefinitions[index]); });
        return luts[index];
    }

} // namespace lfs::io::video
