/*
 * Copyright 2016, Simula Research Laboratory
 *
 * This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at http://mozilla.org/MPL/2.0/.
 */
#pragma once

#define POPSIFT_IS_DEFINED(F)   F() == 1
#define POPSIFT_IS_UNDEFINED(F) F() == 0

// LichtFeld requires CUDA 12+, so synchronized shuffle intrinsics are always
// available. Keep the deterministic scale filter compiled in for diagnostics,
// although sfm-extract performs its final total ordering after download.
#define POPSIFT_HAVE_SHFL_DOWN_SYNC() 1
#define POPSIFT_DISABLE_GRID_FILTER() 0
