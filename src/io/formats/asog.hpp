/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include "io/loader.hpp"
#include <iosfwd>

namespace lfs::io::asog {
    std::shared_ptr<core::SplatData> load(std::istream& input, const LoadOptions& options);
}
