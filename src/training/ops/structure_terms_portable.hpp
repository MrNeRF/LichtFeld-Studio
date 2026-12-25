/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include "lfs/training/ops/structure.hpp"

namespace lfs::training {

    // The structure losses in ops/structure_terms.slang, on the backend that holds the image: the measured weight and
    // gradient residual, the residual's value alone, the Haar detail loss and the contrast deficit.
    void add_portable_structure_terms(gpu_ops::StructureOps& ops);

} // namespace lfs::training
