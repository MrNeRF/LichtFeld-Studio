/* SPDX-License-Identifier: GPL-3.0-or-later */
#pragma once
#include <nanobind/nanobind.h>
namespace lfs::python {
    void register_slam_playback(nanobind::module_&);
}
