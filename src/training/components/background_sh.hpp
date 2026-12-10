/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include "core/tensor.hpp"

#include <array>
#include <cstdint>
#include <iosfwd>
#include <memory>
#include <vector>

namespace lfs::core {
    class Camera;
}

namespace lfs::training {

    struct BackgroundSHConfig {
        float lr_dc = 0.005f;
        float lr_rest = 0.0015f;
        float beta1 = 0.9f;
        float beta2 = 0.999f;
        float eps = 1e-8f;
        // Convex regularizers folded into the Adam step: anchor to c_init, spherical Laplacian,
        // 64-sample 4pi positivity floor, and soft lower-cap neutral anchor.
        float lambda_anc = 1.0e-4f;
        float lambda_lap = 2.0e-5f;
        float lambda_floor = 5.0e-3f;
        float floor_min = 0.05f;
        float lambda_lower_soft = 5.0e-5f;
        float lower_target = 0.20f;
    };

    struct BackgroundSHMask {
        lfs::core::Tensor mask;            // [H, W] or [1, H, W]: Float32 in [0, 1] or UInt8
        lfs::core::Tensor sky_fg_bwd_mask; // optional [H, W] UInt8: 0 = verified open sky, != 0 = FG/HOLD (backward only)
        bool segment_and_ignore = false;
    };

    struct ParallaxViewInput {
        std::array<double, 9> rotation_w2c{};
        std::array<double, 3> cam_center{};
        double fx = 0.0;
        double fy = 0.0;
        double cx = 0.0;
        double cy = 0.0;
        int model = 0; // lfs::core::CameraModelType
        int width = 0;
        int height = 0;
        std::vector<float> rgb_hwc; // [height * width * 3] float32 in [0, 1]
    };

    struct ParallaxFitSummary {
        int views_used = 0;
        int stage1_bins = 0;
        int stage2_bins = 0;
        float stage1_sky_fraction = 0.0f;
        float stage2_sky_fraction = 0.0f;
        bool closed_scene = true;
        bool narrow_sky = false;
    };

    // Real spherical-harmonics skybox up to degree 3 (16 RGB coefficients) fitted with Adam.
    class BackgroundSH {
    public:
        static constexpr int kMaxDegree = 3;

        struct DecodedRecord {
            int degree = kMaxDegree;
            std::int64_t step = 0;
            lfs::core::Tensor values_cpu; // [3, K, 3] CPU Float32 contiguous
            lfs::core::Tensor c_init_cpu; // [K, 3] CPU Float32 contiguous
            std::array<float, 3> up_axis{0.0f, -1.0f, 0.0f};
        };

        struct State {
            int degree = kMaxDegree;
            std::int64_t step = 0;
            lfs::core::Tensor values;   // [3, K, 3] CUDA: coeffs, exp_avg, exp_avg_sq
            lfs::core::Tensor grad;     // [K, 3] CUDA
            lfs::core::Tensor c_init;   // [K, 3] CUDA warm-start anchor
            lfs::core::Tensor y_sphere; // [64, K] CUDA uniform 4pi Fibonacci SH basis
            std::array<float, 3> up_axis{0.0f, -1.0f, 0.0f};
            bool closed_black = false;
        };

        explicit BackgroundSH(int degree = kMaxDegree, BackgroundSHConfig config = {});

        ParallaxFitSummary fit_parallax_prior(const std::vector<std::shared_ptr<lfs::core::Camera>>& cameras);
        ParallaxFitSummary fit_parallax_prior_from_views(const std::vector<ParallaxViewInput>& views);

        void render(const lfs::core::Camera& camera, lfs::core::Tensor& out,
                    const BackgroundSHMask* mask = nullptr,
                    const lfs::core::Tensor& kept_background = {}) const;

        void backward(const lfs::core::Camera& camera, const lfs::core::Tensor& grad_image,
                      const lfs::core::Tensor& alpha, const BackgroundSHMask* mask = nullptr);

        void step();
        void zero_grad();
        void reset();
        // Initializes an active, learnable uniform SH prior above the black-lock threshold
        // (used when the user explicitly requests a skybox on a scene with weak/undetected sky).
        void initialize_neutral_learnable(const std::array<float, 3>& rgb = {0.5f, 0.5f, 0.5f});

        [[nodiscard]] int degree() const noexcept { return degree_; }
        [[nodiscard]] int num_coeffs() const noexcept { return (degree_ + 1) * (degree_ + 1); }
        [[nodiscard]] std::int64_t step_count() const noexcept { return step_; }
        [[nodiscard]] const BackgroundSHConfig& config() const noexcept { return config_; }
        [[nodiscard]] const lfs::core::Tensor& values() const noexcept { return values_; }
        [[nodiscard]] const lfs::core::Tensor& grad() const noexcept { return grad_; }
        [[nodiscard]] const lfs::core::Tensor& c_init() const noexcept { return c_init_; }
        [[nodiscard]] const lfs::core::Tensor& y_sphere() const noexcept { return y_sphere_; }
        [[nodiscard]] const std::array<float, 3>& up_axis() const noexcept { return up_axis_; }
        [[nodiscard]] bool is_closed_black() const noexcept { return closed_black_; }

        [[nodiscard]] std::vector<float> coefficient_values() const;
        void set_coefficient_values(const std::vector<float>& coefficients);
        void set_prior_anchor(const std::vector<float>& c_init, const std::array<float, 3>& up_axis);

        void serialize(std::ostream& os) const;
        [[nodiscard]] static DecodedRecord deserialize_record(std::istream& is);
        [[nodiscard]] static State state_from_record(DecodedRecord&& record);
        [[nodiscard]] static State deserialize(std::istream& is);
        void adopt(State&& state) noexcept;

    private:
        int degree_ = kMaxDegree;
        std::int64_t step_ = 0;
        BackgroundSHConfig config_{};
        lfs::core::Tensor values_;
        lfs::core::Tensor grad_;
        lfs::core::Tensor c_init_;
        lfs::core::Tensor y_sphere_;
        std::array<float, 3> up_axis_{0.0f, -1.0f, 0.0f};
        bool closed_black_ = false;
    };

} // namespace lfs::training
