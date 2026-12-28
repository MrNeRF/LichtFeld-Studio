/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include "strategies/telemetry.cuh"
#include "telemetry_sink.hpp"
#include "trainer.hpp"

namespace lfs::training {
    class TrainerTelemetry {
    public:
        explicit TrainerTelemetry(Trainer& trainer);
        ~TrainerTelemetry();
        void finish(std::string_view status);
        void resume(int iter);
        void milestones(int iter, bool controller, bool popspa);
        void timing(double ms);
        void evaluate(const EvalMetrics& metrics);
        void cameras(int iter, const Trainer::CameraLossHeatmapState* heatmap,
                     std::span<const kernels::CameraLossRecord> losses, const std::vector<CaptureSession>& sessions);
        [[nodiscard]] bool recording() const { return sink->is_recording(); }
        [[nodiscard]] int64_t wall_ms() const;
        std::shared_ptr<TrainingTelemetrySink> sink;
        size_t reorders = 0;

        TrainerTelemetry* begin_view(bool first);
        void term(LossTerm id, const core::Tensor& tensor);
        void accumulate(float weight);
        bool submit(Trainer::LossReadbackSlot& slot, int iter, const core::Tensor& total,
                    const core::Tensor& region, bool controller, size_t count);
        void harvest(const Trainer::LossReadbackSlot& slot);

    private:
        struct Sample {
            uint32_t valid = 0;
            int64_t ms = 0;
            bool hardware = false;
            TelemetryScalars scalars;
        };
        Trainer& t;
        std::array<Sample, Trainer::LOSS_RING> samples_;
        std::array<core::Tensor, loss_count> terms_;
        core::Tensor packed_;
        uint32_t valid_ = 0;
        bool sampling_ = false;
        std::array<double, 100> times_{};
        size_t ticks_ = 0, sky_ = 0, seeds_ = 0;
        int sh_ = 0;
        float scale_ = 1;
        int64_t hardware_ms_ = -5000;
        bool popspa_ = false, controller_ = false, resumed_ = false;
    };
} // namespace lfs::training
