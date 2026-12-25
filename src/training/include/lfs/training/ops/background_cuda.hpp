/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include "lfs/training/ops/background.hpp"

namespace lfs::training {
    const gpu_ops::BackgroundOps& cuda_background_ops();
} // namespace lfs::training
