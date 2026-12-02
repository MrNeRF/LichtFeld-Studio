/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include "core/temporal_splat_row.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <numeric>

namespace lfs::app {
    namespace motion_fit {
        inline double dot(const auto& a, const auto& b) {
            return std::inner_product(a.begin(), a.end(), b.begin(), 0.0);
        }

        // Orthogonalize columns directly, without forming a Gram matrix
        // whose condition number would be the square of the original.
        inline void orthogonalize(auto& columns, auto rotate_basis) {
            for (int sweep = 0; sweep < 24; ++sweep) {
                bool rotated = false;
                for (size_t i = 0; i < columns.size(); ++i) {
                    for (size_t j = i + 1; j < columns.size(); ++j) {
                        auto& a = columns[i];
                        auto& b = columns[j];
                        const double aa = dot(a, a), bb = dot(b, b), ab = dot(a, b);
                        if (std::abs(ab) <= 1e-14 * std::sqrt(aa) * std::sqrt(bb))
                            continue;
                        const double tau = (bb - aa) / (2 * ab);
                        const double t = std::copysign(1.0, tau) / (std::abs(tau) + std::hypot(1.0, tau));
                        const double c = 1 / std::hypot(1.0, t), s = c * t;
                        const auto rotate = [&](double& x, double& y) {
                            const double original_x = x;
                            x = c * x - s * y;
                            y = s * original_x + c * y;
                        };
                        for (size_t k = 0; k < a.size(); ++k)
                            rotate(a[k], b[k]);
                        rotate_basis(i, j, rotate);
                        rotated = true;
                    }
                }
                if (!rotated)
                    break;
            }
        }

        inline auto with_linear_controls(const core::TemporalSplatRow& row, const std::array<double, 9>& linear) {
            auto result = row;
            result[2] = 0;
            std::fill_n(result.begin() + 9, 3, 0.0);
            for (size_t j = 0; j < 3; ++j)
                std::copy_n(linear.begin() + 3 * j, 3, result.begin() + 15 + j * 6);
            return result;
        }

        inline double singular_cutoff(const auto& columns) {
            double max_norm = 0;
            for (const auto& column : columns)
                max_norm = std::max(max_norm, dot(column, column));
            return max_norm * 1e-24;
        }
    } // namespace motion_fit

    // Solve omega(t) dot nu(t) = g(t) in Bernstein form. M^T has five columns.
    inline core::TemporalSplatRow fit_axial_motion(const core::TemporalSplatRow& row) {
        using namespace motion_fit;
        std::array<std::array<double, 9>, 5> columns{};
        std::array<double, 5> rhs{};
        constexpr std::array c2{1.0, 2.0, 1.0};
        constexpr std::array c4{1.0, 4.0, 6.0, 4.0, 1.0};
        for (size_t i = 0; i < 3; ++i)
            for (size_t j = 0; j < 3; ++j)
                for (size_t axis = 0; axis < 3; ++axis)
                    columns[i + j][3 * j + axis] = (row[6 + axis] + row[12 + 6 * i + axis]) *
                                                   c2[i] * c2[j] / c4[i + j];
        for (size_t i = 0; i < rhs.size(); ++i)
            rhs[i] = row[core::axial_quartic_slots[i]];
        double scale = 0;
        for (const auto& column : columns)
            for (const auto value : column)
                scale = std::max(scale, std::abs(value));
        if (scale > 0) {
            for (auto& column : columns)
                for (auto& value : column)
                    value /= scale;
            for (auto& value : rhs)
                value /= scale;
        }
        orthogonalize(columns, [&](size_t i, size_t j, const auto& rotate) { rotate(rhs[i], rhs[j]); });
        std::array<double, 9> linear{};
        const double cutoff = singular_cutoff(columns);
        for (size_t i = 0; i < columns.size(); ++i) {
            const double norm = dot(columns[i], columns[i]);
            if (norm > cutoff)
                for (size_t k = 0; k < linear.size(); ++k)
                    linear[k] += columns[i][k] * (rhs[i] / norm);
        }
        return with_linear_controls(row, linear);
    }

    // Below the TRiGS angular threshold the full linear velocity is used.
    // Fit displacement samples with that rule, including the ASOG zero-axis
    // case. The converter subsequently checks the real evaluator and float32.
    inline core::TemporalSplatRow fit_sampled_axial_motion(const core::TemporalSplatRow& row,
                                                           double begin, double end) {
        using namespace motion_fit;
        constexpr size_t samples = 65;
        std::array<std::array<double, samples * 3>, 9> columns{};
        std::array<double, samples * 3> target{};
        const double duration = std::max(1e-300, std::exp(row[1]));
        for (size_t i = 0; i < samples; ++i) {
            const double elapsed = std::lerp(begin, end, static_cast<double>(i) / (samples - 1)) - row[0];
            const double t = std::clamp(0.5 + 0.25 * elapsed / duration, 0.0, 1.0);
            const double u = 1.0 - t;
            const std::array basis{u * u, 2 * t * u, t * t};
            std::array<double, 3> omega{};
            for (size_t axis = 0; axis < 3; ++axis) {
                omega[axis] = row[6 + axis];
                for (size_t j = 0; j < 3; ++j)
                    omega[axis] += basis[j] * row[12 + 6 * j + axis];
            }
            const double norm = dot(omega, omega);
            const std::array quartic{u * u * u * u, 4 * t * u * u * u, 6 * t * t * u * u, 4 * t * t * t * u, t * t * t * t};
            double axial = 0;
            for (size_t k = 0; k < quartic.size(); ++k)
                axial += quartic[k] * row[core::axial_quartic_slots[k]];
            for (size_t axis = 0; axis < 3; ++axis) {
                const size_t k = 3 * i + axis;
                target[k] = elapsed * axial * omega[axis] / std::max(norm, 1e-24);
                for (size_t j = 0; j < 3; ++j)
                    for (size_t l = 0; l < 3; ++l)
                        columns[3 * j + l][k] = elapsed * basis[j] *
                                                (norm >= 1e-8 ? omega[axis] * omega[l] / norm : static_cast<double>(axis == l));
            }
        }
        std::array<std::array<double, 9>, 9> basis{};
        for (size_t i = 0; i < basis.size(); ++i)
            basis[i][i] = 1;
        orthogonalize(columns, [&](size_t i, size_t j, const auto& rotate) {
            for (size_t k = 0; k < basis.size(); ++k)
                rotate(basis[i][k], basis[j][k]);
        });
        std::array<double, 9> linear{};
        const double cutoff = singular_cutoff(columns);
        for (size_t i = 0; i < columns.size(); ++i) {
            const double norm = dot(columns[i], columns[i]);
            if (norm > cutoff) {
                const double coefficient = dot(columns[i], target) / norm;
                for (size_t k = 0; k < linear.size(); ++k)
                    linear[k] += coefficient * basis[i][k];
            }
        }
        return with_linear_controls(row, linear);
    }
} // namespace lfs::app
