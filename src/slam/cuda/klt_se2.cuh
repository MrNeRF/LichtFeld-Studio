/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */
#pragma once

#include <array>
#include <core/tensor.hpp>
#include <cstddef>
#include <cstdint>
#include <cuda_runtime.h>
#include <memory>
#include <span>
#include <vector>

namespace lfs::slam::cuda {

    struct GrayPyramidU8 {
        static constexpr int kLevels = 4;
        std::array<core::Tensor, kLevels> levels; // Contiguous CUDA UInt8 [H_l, W_l]
        int width = 0;
        int height = 0;

        [[nodiscard]] bool valid() const noexcept {
            if (width <= 0 || height <= 0)
                return false;
            for (const auto& t : levels) {
                if (!t.is_valid() || t.device() != core::Device::CUDA ||
                    t.dtype() != core::DataType::UInt8 || t.ndim() != 2 || !t.is_contiguous()) {
                    return false;
                }
            }
            return true;
        }

        void reset() noexcept {
            for (auto& t : levels)
                t = {};
            width = 0;
            height = 0;
        }
    };

    struct KltPointInput {
        float prev_x = 0.0f;
        float prev_y = 0.0f;
        float init_x = 0.0f;
        float init_y = 0.0f;
        float init_theta = 0.0f;
    };

    struct KltPointResult {
        float x = 0.0f;
        float y = 0.0f;
        float fb_err = 0.0f;
        uint32_t valid = 0u;
    };

    struct KltSe2Options {
        int max_iterations = 5;
        float exit_step_px = 0.05f;
        float max_fb_err_px = 0.35f;
        float min_grad_det = 1e-8f;
        int max_pyramid_level = GrayPyramidU8::kLevels - 1;
    };

    // Reusable CUDA buffers and dedicated stream for zero-allocation per-frame KLT.
    class KltSe2Workspace {
    public:
        KltSe2Workspace();
        ~KltSe2Workspace();
        KltSe2Workspace(const KltSe2Workspace&) = delete;
        KltSe2Workspace& operator=(const KltSe2Workspace&) = delete;

        [[nodiscard]] cudaStream_t stream() const noexcept;
        void synchronize() const;
        void ensureCapacity(size_t max_points);

        struct Impl;
        [[nodiscard]] Impl& impl() noexcept { return *impl_; }

    private:
        std::unique_ptr<Impl> impl_;
    };

    // Builds a 4-level packed uint8 grayscale pyramid (L0 = full res, L1 = 1/2, L2 = 1/4, L3 = 1/8)
    // directly on GPU from an HWC uint8 RGB or 2D uint8 grayscale tensor (CPU or CUDA).
    // When sync is false on a contiguous CUDA input tensor (or on a CPU input backed by a non-null
    // KltSe2Workspace), kernels remain asynchronous on `stream` and the caller must keep `image`
    // (for CUDA inputs) or `workspace` alive until `stream` is synchronized (e.g. by a subsequent
    // trackKltSe2ForwardBackward call on the same workspace stream).
    void buildGrayPyramidU8(const core::Tensor& image, GrayPyramidU8& out, cudaStream_t stream = nullptr,
                            bool sync = true, KltSe2Workspace* workspace = nullptr);

    // Single-launch half-warp register-resident fused forward+backward SE(2) pyramidal KLT tracker.
    // Tracks 48-point circular mean-normalized patches from prev_pyr to curr_pyr seeded at
    // (init_x, init_y), followed by an unseeded backward verification pass curr_pyr -> prev_pyr.
    void trackKltSe2ForwardBackward(const GrayPyramidU8& prev_pyr,
                                    const GrayPyramidU8& curr_pyr,
                                    std::span<const KltPointInput> inputs,
                                    std::vector<KltPointResult>& outputs,
                                    const KltSe2Options& opts = {},
                                    KltSe2Workspace* workspace = nullptr);

} // namespace lfs::slam::cuda
