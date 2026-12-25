/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include "training/trainer.hpp"

#include <functional>

namespace lfs::vis::detail {

    inline bool dispatch_skysphere_training_notice(
        const lfs::training::Trainer::SkyboxNotice notice,
        const std::function<void()>& post_weak_detection) {
        if (notice != lfs::training::Trainer::SkyboxNotice::WeakDetectionNeutral || !post_weak_detection)
            return false;
        post_weak_detection();
        return true;
    }

} // namespace lfs::vis::detail
