/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */
#pragma once

#include "core/error.hpp"
#include "core/export.hpp"
#include "core/nn/ops.hpp"
#include "core/nn/weight_file.hpp"
#include "core/tensor.hpp"

#include <array>
#include <filesystem>
#include <string>
#include <unordered_map>
#include <vector>

namespace lfs::core::nn::models {

    enum class AnyCalibCameraModel {
        SimplePinhole,
        Pinhole,
        SimpleRadial,
        SimpleKannalaBrandt,
    };

    struct AnyCalibConfig {
        int patch_size = 14;
        int embed_dim = 1024;
        int num_blocks = 24;
        int num_heads = 16;
        int head_dim = 64;
        int mlp_hidden_dim = 4096;
        int pos_grid = 37;
        float norm_eps = 1e-6f;
        float position_offset = 0.1f;
        bool position_antialias = false;
        std::array<int, 4> tap_indices = {4, 11, 17, 23};

        std::array<int, 4> post_process_channels = {128, 256, 512, 1024};
        int dim_dhat = 256;
        int up_factor = 7;

        int target_resolution = 102400;
        int edge_divisible_by = 14;
        double ar_min = 0.5;
        double ar_max = 2.0;

        DataType compute_dtype = DataType::Float16;
        bool fp32_transformer_state = true;
    };

    struct AnyCalibFitOptions {
        AnyCalibCameraModel model = AnyCalibCameraModel::SimplePinhole;
        bool fix_principal_point = false;
        std::array<double, 2> fixed_cxcy = {0.0, 0.0}; // in original image pixel coords; <=0 uses W/2, H/2
        int num_radial_coeffs = 2;                     // 1 or 2 for SimpleRadial; 4 for SimpleKannalaBrandt
        int max_gn_iters = 10;
        double max_fov_deg = 170.0;
    };

    struct AnyCalibIntrinsics {
        AnyCalibCameraModel model = AnyCalibCameraModel::SimplePinhole;
        int image_width = 0;
        int image_height = 0;
        double fx = 0.0;
        double fy = 0.0;
        double cx = 0.0;
        double cy = 0.0;
        std::array<double, 4> distortion = {0.0, 0.0, 0.0, 0.0};
        int num_distortion = 0;
        double vfov_deg = 0.0;
        double hfov_deg = 0.0;
        double rms_angular_error_deg = 0.0;
        bool valid = false;
    };

    struct AnyCalibOutputs {
        Tensor rays;           // [1, Ht, Wt, 3] FP32 unit bearing vectors at pred_size
        Tensor tangent_coords; // [1, Ht, Wt, 2] FP32 tangent coordinates at z=(0,0,1)
        int pred_height = 0;
        int pred_width = 0;
        int orig_height = 0;
        int orig_width = 0;
        double scale_x = 1.0;
        double scale_y = 1.0;
        double shift_x = 0.0;
        double shift_y = 0.0;
        AnyCalibIntrinsics intrinsics;
    };

    class LFS_CORE_API AnyCalib {
    public:
        ~AnyCalib();
        AnyCalib(AnyCalib&&) noexcept = default;
        AnyCalib& operator=(AnyCalib&&) noexcept = default;
        AnyCalib(const AnyCalib&) = delete;
        AnyCalib& operator=(const AnyCalib&) = delete;

        static lfs::Result<AnyCalib> load(const std::filesystem::path& weights_path,
                                          Device device = Device::CUDA);
        static lfs::Result<AnyCalib> load(const WeightFile& file,
                                          Device device = Device::CUDA);

        lfs::Result<AnyCalibOutputs> forward(const Tensor& rgb,
                                             const AnyCalibFitOptions& fit = {}) const;

        static lfs::Result<AnyCalibIntrinsics> fit_camera(const Tensor& rays,
                                                          int orig_width,
                                                          int orig_height,
                                                          double scale_x,
                                                          double scale_y,
                                                          double shift_x,
                                                          double shift_y,
                                                          const AnyCalibFitOptions& fit = {});

        const AnyCalibConfig& config() const { return config_; }

    private:
        AnyCalib() = default;

        const Tensor& w(std::string_view name) const;
        Tensor ensure_workspace(std::size_t bytes, const Tensor& like) const;
        Tensor conv1x1(const Tensor& x, std::string_view weight, std::string_view bias) const;
        Tensor conv3x3(const Tensor& x, std::string_view weight, std::string_view bias,
                       Activation activation = Activation::None) const;
        Tensor gemm_nn(const Tensor& x, std::string_view weight, std::string_view bias,
                       Activation activation = Activation::None) const;
        Tensor transformer_norm(const Tensor& x, const Tensor& weight, const Tensor& bias) const;
        Tensor rcu(const Tensor& x, std::string_view prefix) const;

        AnyCalibConfig config_;
        Device device_ = Device::CUDA;
        mutable std::unordered_map<std::string, Tensor> weights_;
        mutable std::unordered_map<std::string, Tensor> weight_taps_;
        mutable Tensor workspace_;
        mutable cudaStream_t weights_stream_ = nullptr;
        mutable bool weights_stream_set_ = false;
    };

} // namespace lfs::core::nn::models
