#pragma once
#include "core/parameters.hpp"
namespace lfs::training {
    // The lidar anchor is a metric depth term of its own.
    inline bool training_depth_priors_enabled(const lfs::core::param::OptimizationParameters& opt) {
        return opt.use_depth_loss &&
               (opt.depth_loss_weight > 0.0f || (opt.use_lidar_priors && opt.lidar_depth_weight > 0.0f));
    }

    inline bool training_normal_priors_enabled(const lfs::core::param::OptimizationParameters& opt) {
        return opt.use_normal_loss && opt.normal_loss_weight > 0.0f;
    }

    // DA3 writes normalized [0.02, 1.0] integer depth PNGs, which are relative rather
    // than metric meters; only auto-generate depth in metric mode when LiDAR priors
    // will fit a per-view metric anchor to those monocular maps.
    inline bool training_depth_auto_generate_enabled(const lfs::core::param::OptimizationParameters& opt) {
        return opt.depth_auto_generate &&
               (!lfs::core::param::is_metric_depth_mode(opt.depth_loss_mode) || opt.use_lidar_priors);
    }

} // namespace lfs::training
