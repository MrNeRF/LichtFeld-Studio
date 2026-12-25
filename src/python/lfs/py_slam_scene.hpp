/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */
#pragma once
#include <nanobind/nanobind.h>
namespace lfs::python {
    void register_slam_scene(nanobind::module_& module);
}
