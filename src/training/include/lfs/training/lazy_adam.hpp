/* SPDX-FileCopyrightText: 2025 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include <cstdint>

#ifdef __CUDACC__
#define LFS_LAZY_ADAM_HD __host__ __device__
#else
#define LFS_LAZY_ADAM_HD
#endif

// Lazy joint Adam: a row without a gradient is left alone and catches up in closed form when it next
// contributes or before anything reads the whole model. Every row keeps the step it was last brought up to
// as a u16: 0 means "never stepped", step s >= 1 is stored as 1 + (s - 1) % 65535. FastGS, 3DGUT and the
// host all read and write these buffers, so this file holds the only definition of the format.
namespace lfs::training::lazy_adam {

    inline constexpr std::uint32_t kStepPeriod = 65535u;
    // A row that waited longer is treated as if it had waited this long; its moments are zero by then.
    inline constexpr std::uint32_t kMaxPendingSteps = 4096u;

    [[nodiscard]] LFS_LAZY_ADAM_HD constexpr std::uint16_t encode_lazy_step(const std::uint32_t step) noexcept {
        return step == 0u ? std::uint16_t{0}
                          : static_cast<std::uint16_t>(1u + ((step - 1u) % kStepPeriod));
    }

    // Steps from the stored step to current_step; 0 for a row that never stepped.
    [[nodiscard]] LFS_LAZY_ADAM_HD constexpr std::uint32_t lazy_step_distance(
        const std::uint16_t stored, const std::uint32_t current_step) noexcept {
        if (stored == 0u)
            return 0u;
        const std::uint32_t prev = stored;
        const std::uint32_t cur = encode_lazy_step(current_step);
        return cur >= prev ? cur - prev : kStepPeriod - prev + cur;
    }

} // namespace lfs::training::lazy_adam

#undef LFS_LAZY_ADAM_HD
