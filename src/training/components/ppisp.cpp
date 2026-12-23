/* SPDX-FileCopyrightText: 2025 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "ppisp.hpp"
#include "config_serialization.hpp"
#include "core/camera.hpp"
#include "core/cuda_error.hpp"
#include "core/image_io.hpp"
#include "core/logger.hpp"
#include "core/path_utils.hpp"
#include "core/tensor/internal/cuda_stream_context.hpp"
#include "core/tensor/internal/tensor_serialization.hpp"
#include "lfs/kernels/ssim.cuh"
#include "mask_policy.hpp"
#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <format>
#include <limits>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace lfs::training {

    namespace {
        constexpr uint32_t CHECKPOINT_MAGIC = 0x4C465050; // "LFPP"
        constexpr uint32_t CHECKPOINT_MIN_VERSION = 2;
        // Always write v4 so older builds (supported range 2..4) can read PPISP directly;
        // sparse per-frame Adam step tensors are persisted in an optional trailing checkpoint block.
        constexpr uint32_t CHECKPOINT_VERSION = 4;
        constexpr uint32_t SPARSE_STEPS_MAGIC = 0x4C465053; // "LFPS"
        constexpr uint32_t SPARSE_STEPS_VERSION = 1;
        constexpr uint32_t VIGNETTING_STEPS_MAGIC = 0x4C465056; // "LFPV"
        constexpr uint32_t VIGNETTING_STEPS_VERSION = 1;
        constexpr uint32_t CONFIG_SCHEMA_VERSION = 3;
        constexpr uint32_t CONFIG_SCHEMA_V1_BYTES = 76;
        constexpr uint32_t CONFIG_SCHEMA_V2_BYTES = 80;
        constexpr uint32_t CONFIG_SCHEMA_V3_BYTES = 100;

        struct LegacyConfigV2 {
            double lr;
            double beta1;
            double beta2;
            double eps;
            int warmup_steps;
            double warmup_start_factor;
            double final_lr_factor;
            float exposure_mean;
            float vig_center;
            float vig_channel;
            float vig_non_pos;
            float color_mean;
            float crf_channel;
        };

        void validate_chw_tensor(const lfs::core::Tensor& tensor, const bool allow_fp16, const char* op) {
            LFS_ASSERT_MSG(tensor.is_valid() && tensor.device() == lfs::core::Device::CUDA,
                           std::format("{}: expects valid CUDA tensor", op));
            const bool dtype_ok = tensor.dtype() == lfs::core::DataType::Float32 ||
                                  (allow_fp16 && tensor.dtype() == lfs::core::DataType::Float16);
            LFS_ASSERT_MSG(dtype_ok,
                           std::format("{}: expects {}", op, allow_fp16 ? "Float32 or Float16" : "Float32"));
            const auto& shape = tensor.shape();
            LFS_ASSERT_MSG(shape.rank() == 3 && shape[0] == 3 && shape[1] > 0 && shape[2] > 0,
                           std::format("{}: expects non-empty [3,H,W] CHW tensor", op));
            LFS_ASSERT_MSG(
                shape[1] <= static_cast<size_t>(std::numeric_limits<int>::max()) &&
                    shape[2] <= static_cast<size_t>(std::numeric_limits<int>::max()) &&
                    shape[1] <= (static_cast<size_t>(std::numeric_limits<int>::max()) / 3u) / shape[2],
                std::format("{}: image dimensions exceed supported RGB range", op));
        }

        void serialize_config(std::ostream& os, const PPISP::Config& config) {
            using config_serialization_detail::write_little_endian;

            // Schema v1 is append-only. Bump the schema version and append fields;
            // payload size lets older readers skip the suffix and retain defaults.
            write_little_endian(os, CONFIG_SCHEMA_VERSION, "PPISP config schema");
            write_little_endian(os, CONFIG_SCHEMA_V3_BYTES, "PPISP config size");
            write_little_endian(os, config.lr, "PPISP config lr");
            write_little_endian(os, config.beta1, "PPISP config beta1");
            write_little_endian(os, config.beta2, "PPISP config beta2");
            write_little_endian(os, config.eps, "PPISP config eps");
            write_little_endian(os, static_cast<int32_t>(config.warmup_steps), "PPISP config warmup_steps");
            write_little_endian(os, config.warmup_start_factor, "PPISP config warmup_start_factor");
            write_little_endian(os, config.final_lr_factor, "PPISP config final_lr_factor");
            write_little_endian(os, config.exposure_mean, "PPISP config exposure_mean");
            write_little_endian(os, config.vig_center, "PPISP config vig_center");
            write_little_endian(os, config.vig_channel, "PPISP config vig_channel");
            write_little_endian(os, config.vig_non_pos, "PPISP config vig_non_pos");
            write_little_endian(os, config.color_mean, "PPISP config color_mean");
            write_little_endian(os, config.crf_channel, "PPISP config crf_channel");
            write_little_endian(os, static_cast<int32_t>(config.train_crf ? 1 : 0), "PPISP config train_crf");
            write_little_endian(os, static_cast<int32_t>(config.sparse_frame_adam ? 1 : 0),
                                "PPISP config sparse_frame_adam");
            write_little_endian(os, config.exposure_lr_scale, "PPISP config exposure_lr_scale");
            write_little_endian(os, config.color_lr_scale, "PPISP config color_lr_scale");
        }

        [[nodiscard]] PPISP::Config deserialize_config(std::istream& is) {
            using config_serialization_detail::read_little_endian;

            const uint32_t schema_version = read_little_endian<uint32_t>(is, "PPISP config schema");
            const uint32_t payload_bytes = read_little_endian<uint32_t>(is, "PPISP config size");
            if (schema_version == 0) {
                config_serialization_detail::throw_config_data_loss(
                    "PPISP config schema", "version must be positive");
            }
            if (payload_bytes < CONFIG_SCHEMA_V1_BYTES ||
                payload_bytes > config_serialization_detail::MAX_CONFIG_PAYLOAD_BYTES) {
                config_serialization_detail::throw_config_data_loss(
                    "PPISP config size", "payload size is out of bounds");
            }

            PPISP::Config config{};
            config.lr = read_little_endian<double>(is, "PPISP config lr");
            config.beta1 = read_little_endian<double>(is, "PPISP config beta1");
            config.beta2 = read_little_endian<double>(is, "PPISP config beta2");
            config.eps = read_little_endian<double>(is, "PPISP config eps");
            config.warmup_steps = read_little_endian<int32_t>(is, "PPISP config warmup_steps");
            config.warmup_start_factor =
                read_little_endian<double>(is, "PPISP config warmup_start_factor");
            config.final_lr_factor = read_little_endian<double>(is, "PPISP config final_lr_factor");
            config.exposure_mean = read_little_endian<float>(is, "PPISP config exposure_mean");
            config.vig_center = read_little_endian<float>(is, "PPISP config vig_center");
            config.vig_channel = read_little_endian<float>(is, "PPISP config vig_channel");
            config.vig_non_pos = read_little_endian<float>(is, "PPISP config vig_non_pos");
            config.color_mean = read_little_endian<float>(is, "PPISP config color_mean");
            config.crf_channel = read_little_endian<float>(is, "PPISP config crf_channel");
            uint32_t consumed = CONFIG_SCHEMA_V1_BYTES;
            if (payload_bytes >= CONFIG_SCHEMA_V2_BYTES) {
                const int32_t train_crf = read_little_endian<int32_t>(is, "PPISP config train_crf");
                config.train_crf = train_crf != 0;
                consumed = CONFIG_SCHEMA_V2_BYTES;
            }
            if (payload_bytes >= CONFIG_SCHEMA_V3_BYTES) {
                const int32_t sparse_frame_adam =
                    read_little_endian<int32_t>(is, "PPISP config sparse_frame_adam");
                config.sparse_frame_adam = sparse_frame_adam != 0;
                config.exposure_lr_scale =
                    read_little_endian<double>(is, "PPISP config exposure_lr_scale");
                config.color_lr_scale =
                    read_little_endian<double>(is, "PPISP config color_lr_scale");
                consumed = CONFIG_SCHEMA_V3_BYTES;
            }
            config_serialization_detail::skip_bytes(
                is, payload_bytes - consumed, "PPISP config");
            return config;
        }

        [[nodiscard]] PPISP::Config deserialize_legacy_config(std::istream& is) {
            static_assert(std::is_standard_layout_v<LegacyConfigV2>);
            static_assert(sizeof(LegacyConfigV2) == 80);
            static_assert(offsetof(LegacyConfigV2, lr) == 0);
            static_assert(offsetof(LegacyConfigV2, beta1) == 8);
            static_assert(offsetof(LegacyConfigV2, beta2) == 16);
            static_assert(offsetof(LegacyConfigV2, eps) == 24);
            static_assert(offsetof(LegacyConfigV2, warmup_steps) == 32);
            static_assert(offsetof(LegacyConfigV2, warmup_start_factor) == 40);
            static_assert(offsetof(LegacyConfigV2, final_lr_factor) == 48);
            static_assert(offsetof(LegacyConfigV2, exposure_mean) == 56);
            static_assert(offsetof(LegacyConfigV2, vig_center) == 60);
            static_assert(offsetof(LegacyConfigV2, vig_channel) == 64);
            static_assert(offsetof(LegacyConfigV2, vig_non_pos) == 68);
            static_assert(offsetof(LegacyConfigV2, color_mean) == 72);
            static_assert(offsetof(LegacyConfigV2, crf_channel) == 76);

            LegacyConfigV2 legacy{};
            lfs::core::serialization_detail::read_exact(
                is, &legacy, sizeof(legacy), "legacy PPISP configuration");
            return {
                .lr = legacy.lr,
                .beta1 = legacy.beta1,
                .beta2 = legacy.beta2,
                .eps = legacy.eps,
                .warmup_steps = legacy.warmup_steps,
                .warmup_start_factor = legacy.warmup_start_factor,
                .final_lr_factor = legacy.final_lr_factor,
                .exposure_mean = legacy.exposure_mean,
                .vig_center = legacy.vig_center,
                .vig_channel = legacy.vig_channel,
                .vig_non_pos = legacy.vig_non_pos,
                .color_mean = legacy.color_mean,
                .crf_channel = legacy.crf_channel,
            };
        }

        void serialize_int_map(std::ostream& os, const std::unordered_map<int, int>& m) {
            const auto size = static_cast<uint32_t>(m.size());
            os.write(reinterpret_cast<const char*>(&size), sizeof(size));
            for (const auto& [k, v] : m) {
                os.write(reinterpret_cast<const char*>(&k), sizeof(k));
                os.write(reinterpret_cast<const char*>(&v), sizeof(v));
            }
        }

        std::unordered_map<int, int> deserialize_int_map(
            std::istream& is,
            const uint32_t max_size,
            const std::string_view name) {
            uint32_t size = 0;
            lfs::core::serialization_detail::read_exact(is, &size, sizeof(size), name);
            if (size > max_size)
                throw std::runtime_error("Invalid PPISP checkpoint: map exceeds entry budget");
            std::unordered_map<int, int> result;
            result.reserve(size);
            for (uint32_t i = 0; i < size; ++i) {
                int key = 0, value = 0;
                lfs::core::serialization_detail::read_exact(is, &key, sizeof(key), name);
                lfs::core::serialization_detail::read_exact(is, &value, sizeof(value), name);
                if (!result.emplace(key, value).second)
                    throw std::runtime_error("Invalid PPISP checkpoint: duplicate map key");
            }
            return result;
        }
    } // namespace

    PPISP::PPISP(int total_iterations, Config config)
        : config_(config),
          current_lr_(config.warmup_steps > 0 ? config.lr * config.warmup_start_factor : config.lr),
          initial_lr_(config.lr),
          total_iterations_(total_iterations) {
    }

    void PPISP::register_frame(int uid, int camera_id) {
        assert(!finalized_ && "Cannot register frames after finalize()");
        assert(!is_known_frame(uid) && "Duplicate frame UID");

        if (!is_known_camera(camera_id)) {
            camera_id_to_idx_[camera_id] = static_cast<int>(camera_id_to_idx_.size());
        }
        uid_to_frame_idx_[uid] = static_cast<int>(uid_to_frame_idx_.size());
        uid_to_camera_id_[uid] = camera_id;
    }

    void PPISP::finalize() {
        assert(!finalized_ && "Already finalized");
        assert(!uid_to_frame_idx_.empty() && "No frames registered");
        assert(!camera_id_to_idx_.empty() && "No cameras registered");

        num_cameras_ = static_cast<int>(camera_id_to_idx_.size());
        num_frames_ = static_cast<int>(uid_to_frame_idx_.size());

        allocate_tensors();
        finalized_ = true;

        LOG_DEBUG("PPISP: {} cameras, {} frames, lr={:.2e}", num_cameras_, num_frames_, config_.lr);
    }

    void PPISP::seed_exposure(const std::vector<std::pair<int, float>>& uid_ev) {
        assert(finalized_ && "Must call finalize() before seed_exposure()");
        if (uid_ev.empty() || num_frames_ <= 0) {
            return;
        }

        double sum = 0.0;
        int n = 0;
        for (const auto& [uid, ev] : uid_ev) {
            if (!std::isfinite(ev) || !is_known_frame(uid)) {
                continue;
            }
            sum += static_cast<double>(ev);
            ++n;
        }
        if (n == 0) {
            return;
        }
        const float mean = static_cast<float>(sum / static_cast<double>(n));

        auto host = exposure_params_.cpu();
        float* const ptr = host.ptr<float>();
        auto ws_host = exposure_warm_started_.cpu();
        int32_t* const ws_ptr = ws_host.ptr<int32_t>();
        for (const auto& [uid, ev] : uid_ev) {
            if (!std::isfinite(ev)) {
                continue;
            }
            const auto it = uid_to_frame_idx_.find(uid);
            if (it == uid_to_frame_idx_.end()) {
                continue;
            }
            ptr[it->second] = std::clamp(0.5f * (ev - mean), -16.0f, 16.0f); // PPISP_MIN/MAX_EXPOSURE_EV
            ws_ptr[it->second] = 1;
            if (static_cast<size_t>(it->second) < warm_start_attempts_.size()) {
                warm_start_attempts_[static_cast<size_t>(it->second)] = 255;
            }
        }
        exposure_params_.copy_from(host);
        exposure_warm_started_.copy_from(ws_host);
    }

    void PPISP::warm_start_exposure_from_render(int uid, const lfs::core::Tensor& raw_rgb,
                                                const lfs::core::Tensor& gt_rgb, const lfs::core::Tensor& alpha,
                                                const lfs::core::Tensor& mask, const lfs::core::Tensor& roi_weight,
                                                bool segment_and_ignore, kernels::AppearanceGradientGate gate,
                                                float damping, float max_abs_ev) {
        if (!finalized_ || !is_known_frame(uid) || !raw_rgb.is_valid() || !gt_rgb.is_valid()) {
            return;
        }
        const int frame_idx = translate_frame(uid);
        if (frame_idx < 0 || static_cast<size_t>(frame_idx) >= warm_start_attempts_.size()) {
            return;
        }
        if (warm_start_attempts_[static_cast<size_t>(frame_idx)] >= 5) {
            return;
        }
        if (raw_rgb.ndim() != 3 || raw_rgb.shape()[0] != 3 || gt_rgb.ndim() != 3 || gt_rgb.shape()[0] != 3 ||
            raw_rgb.shape()[1] != gt_rgb.shape()[1] || raw_rgb.shape()[2] != gt_rgb.shape()[2] ||
            raw_rgb.device() != lfs::core::Device::CUDA || gt_rgb.device() != lfs::core::Device::CUDA ||
            raw_rgb.dtype() != lfs::core::DataType::Float32) {
            return;
        }
        const int h = static_cast<int>(raw_rgb.shape()[1]);
        const int w = static_cast<int>(raw_rgb.shape()[2]);
        const int num_pixels = h * w;
        if (num_pixels <= 0) {
            return;
        }
        LFS_ASSERT_MSG(kernels::appearance_gradient_gate_valid(gate, w, h),
                       "PPISP warm-start appearance gate is incomplete");

        const auto raw_contig = raw_rgb.is_contiguous() ? raw_rgb : raw_rgb.contiguous();
        const auto gt_contig = gt_rgb.is_contiguous() ? gt_rgb : gt_rgb.contiguous();

        lfs::core::Tensor alpha_contig;
        const float* alpha_ptr = nullptr;
        if (alpha.is_valid() && alpha.numel() == static_cast<size_t>(num_pixels) &&
            alpha.device() == lfs::core::Device::CUDA && alpha.dtype() == lfs::core::DataType::Float32) {
            alpha_contig = alpha.is_contiguous() ? alpha : alpha.contiguous();
            alpha_ptr = alpha_contig.ptr<float>();
        }

        lfs::core::Tensor mask_contig;
        const float* mask_f32_ptr = nullptr;
        const uint8_t* mask_u8_ptr = nullptr;
        if (mask.is_valid() && mask.numel() == static_cast<size_t>(num_pixels) &&
            mask.device() == lfs::core::Device::CUDA) {
            mask_contig = mask.is_contiguous() ? mask : mask.contiguous();
            if (mask_contig.dtype() == lfs::core::DataType::Float32) {
                mask_f32_ptr = mask_contig.ptr<float>();
            } else if (mask_contig.dtype() == lfs::core::DataType::UInt8 ||
                       mask_contig.dtype() == lfs::core::DataType::Bool) {
                mask_u8_ptr = mask_contig.ptr<uint8_t>();
            }
        }

        lfs::core::Tensor roi_contig;
        const float* roi_ptr = nullptr;
        if (roi_weight.is_valid() && roi_weight.numel() == static_cast<size_t>(num_pixels) &&
            roi_weight.device() == lfs::core::Device::CUDA &&
            roi_weight.dtype() == lfs::core::DataType::Float32) {
            roi_contig = roi_weight.is_contiguous() ? roi_weight : roi_weight.contiguous();
            roi_ptr = roi_contig.ptr<float>();
        }

        const int min_valid_pixels =
            std::max(64, std::min(num_pixels / 4, std::max(4096, num_pixels / 20)));
        ++warm_start_attempts_[static_cast<size_t>(frame_idx)];

        const cudaStream_t stream = raw_contig.stream();
        if (gt_contig.dtype() == lfs::core::DataType::UInt8) {
            kernels::launch_ppisp_warm_start_exposure_u8(
                raw_contig.ptr<float>(), gt_contig.ptr<uint8_t>(), alpha_ptr, mask_f32_ptr, mask_u8_ptr, roi_ptr,
                segment_and_ignore, exposure_params_.ptr<float>(), exposure_warm_started_.ptr<int32_t>(),
                exposure_steps_.ptr<int32_t>(), frame_idx, num_pixels, w, min_valid_pixels, damping, max_abs_ev, stream,
                gate);
        } else if (gt_contig.dtype() == lfs::core::DataType::Float32) {
            kernels::launch_ppisp_warm_start_exposure_f32(
                raw_contig.ptr<float>(), gt_contig.ptr<float>(), alpha_ptr, mask_f32_ptr, mask_u8_ptr, roi_ptr,
                segment_and_ignore, exposure_params_.ptr<float>(), exposure_warm_started_.ptr<int32_t>(),
                exposure_steps_.ptr<int32_t>(), frame_idx, num_pixels, w, min_valid_pixels, damping, max_abs_ev, stream,
                gate);
        }
    }

    bool PPISP::is_known_frame(int uid) const { return uid_to_frame_idx_.find(uid) != uid_to_frame_idx_.end(); }

    bool PPISP::rename_frames(const std::unordered_map<int, int>& renamed) {
        std::unordered_map<int, int> frames, cameras;
        for (const auto& [uid, frame] : uid_to_frame_idx_) {
            const auto it = renamed.find(uid);
            const int id = it == renamed.end() ? uid : it->second;
            if (!frames.emplace(id, frame).second)
                return false;
            cameras.emplace(id, uid_to_camera_id_.at(uid));
        }
        uid_to_frame_idx_ = std::move(frames);
        uid_to_camera_id_ = std::move(cameras);
        return true;
    }

    bool PPISP::is_known_camera(int camera_id) const {
        return camera_id_to_idx_.find(camera_id) != camera_id_to_idx_.end();
    }

    int PPISP::camera_for_frame(int uid) const {
        auto it = uid_to_camera_id_.find(uid);
        LFS_ASSERT_MSG(it != uid_to_camera_id_.end(), "PPISP: unknown frame UID");
        return it->second;
    }

    int PPISP::camera_index(int camera_id) const { return translate_camera(camera_id); }

    int PPISP::translate_camera(int camera_id) const {
        auto it = camera_id_to_idx_.find(camera_id);
        LFS_ASSERT_MSG(it != camera_id_to_idx_.end(), "PPISP: unknown camera_id");
        return it->second;
    }

    int PPISP::translate_frame(int uid) const {
        auto it = uid_to_frame_idx_.find(uid);
        LFS_ASSERT_MSG(it != uid_to_frame_idx_.end(), "PPISP: unknown frame UID");
        return it->second;
    }

    void PPISP::allocate_tensors() {
        assert(num_cameras_ > 0 && "num_cameras must be positive");
        assert(num_frames_ > 0 && "num_frames must be positive");

        // Allocate exposure params [num_frames]
        exposure_params_ = lfs::core::Tensor::zeros({static_cast<size_t>(num_frames_)}, lfs::core::Device::CUDA);
        exposure_exp_avg_ = lfs::core::Tensor::zeros({static_cast<size_t>(num_frames_)}, lfs::core::Device::CUDA);
        exposure_exp_avg_sq_ = lfs::core::Tensor::zeros({static_cast<size_t>(num_frames_)}, lfs::core::Device::CUDA);
        exposure_grad_ = lfs::core::Tensor::zeros({static_cast<size_t>(num_frames_)}, lfs::core::Device::CUDA);

        // Allocate vignetting params [num_cameras * 3 * 5]
        size_t vig_size = static_cast<size_t>(num_cameras_) * 3 * 5;
        vignetting_params_ = lfs::core::Tensor::zeros({vig_size}, lfs::core::Device::CUDA);
        vignetting_exp_avg_ = lfs::core::Tensor::zeros({vig_size}, lfs::core::Device::CUDA);
        vignetting_exp_avg_sq_ = lfs::core::Tensor::zeros({vig_size}, lfs::core::Device::CUDA);
        vignetting_grad_ = lfs::core::Tensor::zeros({vig_size}, lfs::core::Device::CUDA);

        // Allocate color params [num_frames * 8]
        size_t color_size = static_cast<size_t>(num_frames_) * 8;
        color_params_ = lfs::core::Tensor::zeros({color_size}, lfs::core::Device::CUDA);
        color_exp_avg_ = lfs::core::Tensor::zeros({color_size}, lfs::core::Device::CUDA);
        color_exp_avg_sq_ = lfs::core::Tensor::zeros({color_size}, lfs::core::Device::CUDA);
        color_grad_ = lfs::core::Tensor::zeros({color_size}, lfs::core::Device::CUDA);

        // Allocate CRF params [num_cameras * 3 * 4]
        size_t crf_size = static_cast<size_t>(num_cameras_) * 3 * 4;
        crf_params_ = lfs::core::Tensor::zeros({crf_size}, lfs::core::Device::CUDA);
        crf_exp_avg_ = lfs::core::Tensor::zeros({crf_size}, lfs::core::Device::CUDA);
        crf_exp_avg_sq_ = lfs::core::Tensor::zeros({crf_size}, lfs::core::Device::CUDA);
        crf_grad_ = lfs::core::Tensor::zeros({crf_size}, lfs::core::Device::CUDA);

        vig_reg_loss_ = lfs::core::Tensor::zeros({1}, lfs::core::Device::CUDA);
        exposure_steps_ = lfs::core::Tensor::zeros(
            {static_cast<size_t>(num_frames_)}, lfs::core::Device::CUDA, lfs::core::DataType::Int32);
        color_steps_ = lfs::core::Tensor::zeros(
            {color_size}, lfs::core::Device::CUDA, lfs::core::DataType::Int32);
        exposure_warm_started_ = lfs::core::Tensor::zeros(
            {static_cast<size_t>(num_frames_)}, lfs::core::Device::CUDA, lfs::core::DataType::Int32);
        warm_start_attempts_.assign(static_cast<size_t>(num_frames_), 0);

        // Scratch buffers for backward_with_controller_params
        ctrl_bwd_exposure_ = lfs::core::Tensor::zeros({1}, lfs::core::Device::CUDA);
        ctrl_bwd_color_ = lfs::core::Tensor::zeros({8}, lfs::core::Device::CUDA);
        ctrl_bwd_vignetting_ = lfs::core::Tensor::zeros({vig_size}, lfs::core::Device::CUDA);
        ctrl_bwd_crf_ = lfs::core::Tensor::zeros({crf_size}, lfs::core::Device::CUDA);
        ctrl_bwd_output_ = lfs::core::Tensor::empty({9}, lfs::core::Device::CUDA);

        kernels::launch_ppisp_init_identity(exposure_params_.ptr<float>(), vignetting_params_.ptr<float>(),
                                            color_params_.ptr<float>(), crf_params_.ptr<float>(), num_cameras_,
                                            num_frames_, nullptr);

        init_runtime_tensors();
    }

    void PPISP::init_runtime_tensors() {
        override_exposure_ = lfs::core::Tensor::zeros({1}, lfs::core::Device::CUDA);
        override_color_ = lfs::core::Tensor::zeros({8}, lfs::core::Device::CUDA);
        identity_color_ = lfs::core::Tensor::zeros({8}, lfs::core::Device::CUDA);

        // ZCA pinv block-diagonal matrix for color mean regularization
        // 8x8 block-diagonal: [Blue 2x2, Red 2x2, Green 2x2, Neutral 2x2]
        // From Python: _COLOR_PINV_BLOCK_DIAG
        // clang-format off
        color_pinv_block_diag_ = lfs::core::Tensor::from_vector({
            // Blue block
            0.0480542f, -0.0043631f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f,
            -0.0043631f, 0.0481283f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f,
            // Red block
            0.0f, 0.0f, 0.0580570f, -0.0179872f, 0.0f, 0.0f, 0.0f, 0.0f,
            0.0f, 0.0f, -0.0179872f, 0.0431061f, 0.0f, 0.0f, 0.0f, 0.0f,
            // Green block
            0.0f, 0.0f, 0.0f, 0.0f, 0.0433336f, -0.0180537f, 0.0f, 0.0f,
            0.0f, 0.0f, 0.0f, 0.0f, -0.0180537f, 0.0580500f, 0.0f, 0.0f,
            // Neutral block
            0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0128369f, -0.0034654f,
            0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, -0.0034654f, 0.0128158f,
        }, {8, 8}, lfs::core::Device::CUDA);
        // clang-format on
    }

    lfs::core::Tensor PPISP::apply_forward(const lfs::core::Tensor& rgb, int camera_idx, int frame_idx,
                                           const float* exposure, const float* color, int num_frames,
                                           const PPISPRegion& region, const lfs::core::DataType output_dtype,
                                           const bool clamp_01) {
        validate_chw_tensor(rgb, /*allow_fp16=*/true, "PPISP::apply");
        LFS_ASSERT_MSG(output_dtype == lfs::core::DataType::Float32 || output_dtype == lfs::core::DataType::Float16,
                       "PPISP::apply expects Float32 or Float16 output");

        const auto& shape = rgb.shape();
        const int h = static_cast<int>(shape[1]);
        const int w = static_cast<int>(shape[2]);
        const int full_h = region.full_height > 0 ? region.full_height : h;
        LFS_ASSERT_MSG(region.y_offset >= 0 && h <= full_h && region.y_offset <= full_h - h,
                       "PPISP region out of bounds");

        const cudaStream_t stream = lfs::core::getCurrentCUDAStream();
        const auto rgb_contig = rgb.contiguous();
        rgb_contig.sync_to_stream(stream);
        vignetting_params_.sync_to_stream(stream);
        crf_params_.sync_to_stream(stream);
        auto output = lfs::core::Tensor::empty({3, shape[1], shape[2]}, lfs::core::Device::CUDA, output_dtype);

        kernels::launch_ppisp_forward_chw_region(exposure, vignetting_params_.ptr<float>(), color,
                                                 crf_params_.ptr<float>(), kernels::FloatImageView(rgb_contig),
                                                 kernels::MutableFloatImageView(output), h, w,
                                                 region.y_offset, full_h, num_cameras_, num_frames, camera_idx,
                                                 frame_idx, stream, clamp_01);

        return output;
    }

    lfs::core::Tensor PPISP::apply(const lfs::core::Tensor& rgb, int camera_id, int uid, const PPISPRegion& region,
                                   const lfs::core::DataType output_dtype, const bool clamp_01) {
        assert(finalized_ && "Must call finalize() before apply()");
        const int camera_idx = translate_camera(camera_id);
        const int frame_idx = translate_frame(uid);
        const cudaStream_t stream = lfs::core::getCurrentCUDAStream();
        exposure_params_.sync_to_stream(stream);
        color_params_.sync_to_stream(stream);
        return apply_forward(rgb, camera_idx, frame_idx, exposure_params_.ptr<float>(), color_params_.ptr<float>(),
                             num_frames_, region, output_dtype, clamp_01);
    }

    void PPISP::apply_in_place(lfs::core::Tensor& rgb, int camera_id, int uid, const PPISPRegion& region,
                               const bool clamp_01) {
        assert(finalized_ && "Must call finalize() before apply_in_place()");
        validate_chw_tensor(rgb, /*allow_fp16=*/true, "PPISP::apply_in_place");
        (void)rgb.data_ptr();
        LFS_ASSERT_MSG(rgb.is_contiguous(), "PPISP::apply_in_place expects contiguous CUDA CHW tensor");
        const int camera_idx = translate_camera(camera_id);
        const int frame_idx = translate_frame(uid);
        const int h = static_cast<int>(rgb.shape()[1]);
        const int w = static_cast<int>(rgb.shape()[2]);
        const int full_h = region.full_height > 0 ? region.full_height : h;
        LFS_ASSERT_MSG(region.y_offset >= 0 && h <= full_h && region.y_offset <= full_h - h,
                       "PPISP region out of bounds");

        const cudaStream_t stream = lfs::core::getCurrentCUDAStream();
        rgb.sync_to_stream(stream);
        if (rgb.stream() != stream)
            rgb.set_stream(stream);
        exposure_params_.sync_to_stream(stream);
        vignetting_params_.sync_to_stream(stream);
        color_params_.sync_to_stream(stream);
        crf_params_.sync_to_stream(stream);

        kernels::launch_ppisp_forward_chw_region(exposure_params_.ptr<float>(), vignetting_params_.ptr<float>(),
                                                 color_params_.ptr<float>(), crf_params_.ptr<float>(),
                                                 kernels::FloatImageView(rgb), kernels::MutableFloatImageView(rgb),
                                                 h, w, region.y_offset, full_h, num_cameras_, num_frames_, camera_idx,
                                                 frame_idx, stream, clamp_01);
    }

    lfs::core::Tensor PPISP::apply_interpolated_frames(const lfs::core::Tensor& rgb, int camera_id,
                                                       int left_uid, int right_uid, float fraction) {
        return apply_interpolated_frames(rgb, camera_id, left_uid, right_uid, fraction, 0.0f);
    }

    std::vector<std::pair<int, float>> PPISP::frame_exposures_by_uid() const {
        const auto values = exposure_params_.cpu().contiguous().to_vector();
        std::vector<std::pair<int, float>> result;
        result.reserve(uid_to_frame_idx_.size());
        for (const auto& [uid, index] : uid_to_frame_idx_)
            result.emplace_back(uid, values.at(index));
        std::sort(result.begin(), result.end());
        return result;
    }

    lfs::core::Tensor PPISP::apply_interpolated_frames(const lfs::core::Tensor& rgb, int camera_id,
                                                       int left_uid, int right_uid, float fraction, float exposure_delta) {
        assert(finalized_ && fraction >= 0.0f && fraction <= 1.0f);
        assert(exposure_params_.shape().rank() == 1 && exposure_params_.shape()[0] == static_cast<size_t>(num_frames_));
        assert(color_params_.shape().rank() == 1 && color_params_.shape()[0] == static_cast<size_t>(num_frames_ * 8));
        assert(is_known_frame(left_uid) && is_known_frame(right_uid) && is_known_camera(camera_id));
        assert(rgb.ndim() == 3 && rgb.shape()[0] == 3 && rgb.is_contiguous());
        assert(rgb.device() == lfs::core::Device::CUDA && rgb.dtype() == lfs::core::DataType::Float32);
        if (left_uid == right_uid && exposure_delta == 0.0f)
            return apply(rgb, camera_id, left_uid);
        const int left = translate_frame(left_uid);
        const int right = translate_frame(right_uid);
        auto exposure = exposure_params_.slice(0, left, left + 1) * (1.0f - fraction) +
                        exposure_params_.slice(0, right, right + 1) * fraction;
        if (exposure_delta != 0.0f)
            exposure = exposure + exposure_delta;
        auto color = color_params_.slice(0, left * 8, left * 8 + 8) * (1.0f - fraction) +
                     color_params_.slice(0, right * 8, right * 8 + 8) * fraction;
        const cudaStream_t stream = lfs::core::getCurrentCUDAStream();
        if (exposure.stream() != stream)
            exposure.set_stream(stream);
        if (color.stream() != stream)
            color.set_stream(stream);
        return apply_forward(rgb, translate_camera(camera_id), 0, exposure.ptr<float>(), color.ptr<float>(), 1, {});
    }

    lfs::core::Tensor PPISP::apply_with_exposure(const lfs::core::Tensor& rgb, int camera_id, float exposure_ev,
                                                 const PPISPRegion& region) {
        assert(finalized_ && "Must call finalize() before apply_with_exposure()");
        const int camera_idx = translate_camera(camera_id);
        const float clamped = std::clamp(exposure_ev, -16.0f, 16.0f); // PPISP_MIN/MAX_EXPOSURE_EV
        const cudaStream_t stream = lfs::core::getCurrentCUDAStream();
        if (override_exposure_.stream() != stream)
            override_exposure_.set_stream(stream);
        override_exposure_.fill_(clamped);
        identity_color_.sync_to_stream(stream);
        return apply_forward(rgb, camera_idx, 0, override_exposure_.ptr<float>(), identity_color_.ptr<float>(), 1,
                             region);
    }

    lfs::core::Tensor PPISP::apply_with_exposure_and_overrides(const lfs::core::Tensor& rgb, int camera_id,
                                                               float exposure_ev,
                                                               const PPISPRenderOverrides& ov,
                                                               const PPISPRegion& region) {
        LFS_ASSERT_MSG(finalized_, "Must call finalize() before apply_with_exposure_and_overrides()");
        validate_chw_tensor(rgb, /*allow_fp16=*/false, "PPISP::apply_with_exposure_and_overrides");
        const int camera_idx = translate_camera(camera_id);

        const auto& shape = rgb.shape();
        const int h = static_cast<int>(shape[1]);
        const int w = static_cast<int>(shape[2]);
        const int full_h = region.full_height > 0 ? region.full_height : h;
        LFS_ASSERT_MSG(region.y_offset >= 0 && h <= full_h && region.y_offset <= full_h - h,
                       "PPISP region out of bounds");

        const cudaStream_t stream = lfs::core::getCurrentCUDAStream();
        const auto rgb_contig = rgb.contiguous();
        rgb_contig.sync_to_stream(stream);
        auto output = lfs::core::Tensor::empty({3, shape[1], shape[2]}, lfs::core::Device::CUDA);

        const float clamped = std::clamp(exposure_ev + ov.exposure_offset, -16.0f, 16.0f);
        if (override_exposure_.stream() != stream)
            override_exposure_.set_stream(stream);
        override_exposure_.fill_(clamped);

        constexpr float COLOR_SCALE = 12.0f;
        constexpr float WB_SCALE = 24.0f;
        std::array<float, 8> color{};
        color[0] = ov.color_blue_x * COLOR_SCALE;
        color[1] = ov.color_blue_y * COLOR_SCALE;
        color[2] = ov.color_red_x * COLOR_SCALE;
        color[3] = ov.color_red_y * COLOR_SCALE;
        color[4] = ov.color_green_x * COLOR_SCALE;
        color[5] = ov.color_green_y * COLOR_SCALE;
        color[6] = ov.wb_temperature * WB_SCALE;
        color[7] = ov.wb_tint * WB_SCALE;
        if (override_color_.stream() != stream)
            override_color_.set_stream(stream);
        LFS_CUDA_CHECK(cudaMemcpyAsync(override_color_.ptr<float>(), color.data(), color.size() * sizeof(float),
                                       cudaMemcpyHostToDevice, stream));

        auto vignetting_modified = vignetting_params_.clone();
        if (vignetting_modified.stream() != stream)
            vignetting_modified.set_stream(stream);
        {
            auto vig_cpu = vignetting_modified.cpu();
            float* vig_ptr = vig_cpu.ptr<float>();
            const float mult = ov.vignette_enabled ? ov.vignette_strength : 0.0f;
            for (int ch = 0; ch < 3; ++ch) {
                const size_t base = static_cast<size_t>(camera_idx) * 15 + static_cast<size_t>(ch) * 5;
                vig_ptr[base + 2] *= mult;
                vig_ptr[base + 3] *= mult;
                vig_ptr[base + 4] *= mult;
            }
            const size_t copy_offset = static_cast<size_t>(camera_idx) * 15;
            std::array<float, 15> vig_slice{};
            std::memcpy(vig_slice.data(), vig_ptr + copy_offset, vig_slice.size() * sizeof(float));
            LFS_CUDA_CHECK(cudaMemcpyAsync(
                vignetting_modified.ptr<float>() + copy_offset, vig_slice.data(), vig_slice.size() * sizeof(float),
                cudaMemcpyHostToDevice, stream));
        }

        auto crf_modified = crf_params_.clone();
        if (crf_modified.stream() != stream)
            crf_modified.set_stream(stream);
        {
            auto crf_cpu = crf_modified.cpu();
            float* crf_ptr = crf_cpu.ptr<float>();
            const float gamma_offsets[3] = {ov.gamma_red, ov.gamma_green, ov.gamma_blue};
            const float log_gamma_mult = std::log(ov.gamma_multiplier);
            for (int ch = 0; ch < 3; ++ch) {
                const size_t base = static_cast<size_t>(camera_idx) * 12 + static_cast<size_t>(ch) * 4;
                crf_ptr[base + 0] += ov.crf_toe;
                crf_ptr[base + 1] += ov.crf_shoulder;
                crf_ptr[base + 2] += log_gamma_mult + gamma_offsets[ch];
            }
            const size_t copy_offset = static_cast<size_t>(camera_idx) * 12;
            std::array<float, 12> crf_slice{};
            std::memcpy(crf_slice.data(), crf_ptr + copy_offset, crf_slice.size() * sizeof(float));
            LFS_CUDA_CHECK(cudaMemcpyAsync(
                crf_modified.ptr<float>() + copy_offset, crf_slice.data(), crf_slice.size() * sizeof(float),
                cudaMemcpyHostToDevice, stream));
        }

        kernels::launch_ppisp_forward_chw_region(override_exposure_.ptr<float>(), vignetting_modified.ptr<float>(),
                                                 override_color_.ptr<float>(), crf_modified.ptr<float>(),
                                                 rgb_contig.ptr<float>(), output.ptr<float>(), h, w, region.y_offset,
                                                 full_h, num_cameras_, 1, camera_idx, 0, stream);
        return output;
    }

    lfs::core::Tensor PPISP::apply_with_controller_params(const lfs::core::Tensor& rgb,
                                                          const lfs::core::Tensor& controller_params,
                                                          int camera_idx,
                                                          const PPISPRegion& region,
                                                          const lfs::core::DataType output_dtype) {
        LFS_ASSERT_MSG(controller_params.is_valid() && controller_params.device() == lfs::core::Device::CUDA &&
                           controller_params.dtype() == lfs::core::DataType::Float32 &&
                           controller_params.shape().rank() == 2 && controller_params.shape()[0] == 1 &&
                           controller_params.shape()[1] == 9,
                       "PPISP::apply_with_controller_params expects CUDA Float32 [1,9] controller_params");
        LFS_ASSERT_MSG(camera_idx >= 0 && camera_idx < num_cameras_,
                       "PPISP::apply_with_controller_params camera_idx out of range");

        validate_chw_tensor(rgb, /*allow_fp16=*/true, "PPISP::apply_with_controller_params");
        LFS_ASSERT_MSG(output_dtype == lfs::core::DataType::Float32 || output_dtype == lfs::core::DataType::Float16,
                       "PPISP::apply_with_controller_params expects Float32 or Float16 output");

        const auto& shape = rgb.shape();
        const int h = static_cast<int>(shape[1]);
        const int w = static_cast<int>(shape[2]);
        const int full_h = region.full_height > 0 ? region.full_height : h;
        LFS_ASSERT_MSG(region.y_offset >= 0 && h <= full_h && region.y_offset <= full_h - h,
                       "PPISP region out of bounds");

        // Extract exposure (index 0) and color params (indices 1-8) from controller output
        auto exposure_temp = controller_params.slice(1, 0, 1).reshape({1}).contiguous();
        auto color_temp = controller_params.slice(1, 1, 9).reshape({8}).contiguous();

        const cudaStream_t stream = lfs::core::getCurrentCUDAStream();
        const auto rgb_contig = rgb.contiguous();
        exposure_temp.sync_to_stream(stream);
        color_temp.sync_to_stream(stream);
        rgb_contig.sync_to_stream(stream);
        vignetting_params_.sync_to_stream(stream);
        crf_params_.sync_to_stream(stream);

        auto output = lfs::core::Tensor::empty({3, shape[1], shape[2]}, lfs::core::Device::CUDA, output_dtype);

        // Use controller-predicted exposure and color, but existing vignetting and CRF from camera
        kernels::launch_ppisp_forward_chw_region(exposure_temp.ptr<float>(), vignetting_params_.ptr<float>(),
                                                 color_temp.ptr<float>(), crf_params_.ptr<float>(),
                                                 kernels::FloatImageView(rgb_contig),
                                                 kernels::MutableFloatImageView(output), h, w, region.y_offset, full_h,
                                                 num_cameras_, 1, camera_idx, 0, stream);

        return output;
    }

    lfs::core::Tensor PPISP::apply_with_controller_params_and_overrides(const lfs::core::Tensor& rgb,
                                                                        const lfs::core::Tensor& controller_params,
                                                                        int camera_idx,
                                                                        const PPISPRenderOverrides& ov,
                                                                        const PPISPRegion& region) {
        LFS_ASSERT_MSG(controller_params.is_valid() && controller_params.device() == lfs::core::Device::CUDA &&
                           controller_params.dtype() == lfs::core::DataType::Float32 &&
                           controller_params.shape().rank() == 2 && controller_params.shape()[0] == 1 &&
                           controller_params.shape()[1] == 9,
                       "PPISP::apply_with_controller_params_and_overrides expects CUDA Float32 [1,9] controller_params");
        LFS_ASSERT_MSG(camera_idx >= 0 && camera_idx < num_cameras_,
                       "PPISP::apply_with_controller_params_and_overrides camera_idx out of range");
        validate_chw_tensor(rgb, /*allow_fp16=*/false, "PPISP::apply_with_controller_params_and_overrides");

        const auto& shape = rgb.shape();
        const int h = static_cast<int>(shape[1]);
        const int w = static_cast<int>(shape[2]);
        const int full_h = region.full_height > 0 ? region.full_height : h;
        LFS_ASSERT_MSG(region.y_offset >= 0 && h <= full_h && region.y_offset <= full_h - h,
                       "PPISP region out of bounds");

        const cudaStream_t stream = lfs::core::getCurrentCUDAStream();
        const auto rgb_contig = rgb.contiguous();
        rgb_contig.sync_to_stream(stream);
        controller_params.sync_to_stream(stream);
        auto output = lfs::core::Tensor::empty({3, shape[1], shape[2]}, lfs::core::Device::CUDA);

        // Extract and modify exposure from controller output
        auto exposure_temp = controller_params.slice(1, 0, 1).reshape({1}).clone();
        if (exposure_temp.stream() != stream)
            exposure_temp.set_stream(stream);
        if (ov.exposure_offset != 0.0f) {
            auto exp_cpu = exposure_temp.cpu();
            const float exp_val = exp_cpu.ptr<float>()[0] + ov.exposure_offset;
            LFS_CUDA_CHECK(cudaMemcpyAsync(
                exposure_temp.ptr<float>(), &exp_val, sizeof(float), cudaMemcpyHostToDevice, stream));
        }

        // Color params [b.x, b.y, r.x, r.y, g.x, g.y, n.x, n.y] - latent space, scaled for ZCA transform
        constexpr float COLOR_SCALE = 12.0f;
        constexpr float WB_SCALE = 24.0f;
        auto color_temp = controller_params.slice(1, 1, 9).reshape({8}).clone();
        if (color_temp.stream() != stream)
            color_temp.set_stream(stream);
        {
            auto color_cpu = color_temp.cpu();
            std::array<float, 8> p{};
            std::memcpy(p.data(), color_cpu.ptr<float>(), p.size() * sizeof(float));
            p[0] += ov.color_blue_x * COLOR_SCALE;
            p[1] += ov.color_blue_y * COLOR_SCALE;
            p[2] += ov.color_red_x * COLOR_SCALE;
            p[3] += ov.color_red_y * COLOR_SCALE;
            p[4] += ov.color_green_x * COLOR_SCALE;
            p[5] += ov.color_green_y * COLOR_SCALE;
            p[6] += ov.wb_temperature * WB_SCALE;
            p[7] += ov.wb_tint * WB_SCALE;
            LFS_CUDA_CHECK(cudaMemcpyAsync(
                color_temp.ptr<float>(), p.data(), p.size() * sizeof(float), cudaMemcpyHostToDevice, stream));
        }

        // Vignetting: multiply alpha coefficients by strength (or zero if disabled)
        auto vignetting_modified = vignetting_params_.clone();
        if (vignetting_modified.stream() != stream)
            vignetting_modified.set_stream(stream);
        {
            auto vig_cpu = vignetting_modified.cpu();
            float* vig_ptr = vig_cpu.ptr<float>();
            const float mult = ov.vignette_enabled ? ov.vignette_strength : 0.0f;
            for (int ch = 0; ch < 3; ++ch) {
                const size_t base = static_cast<size_t>(camera_idx) * 15 + static_cast<size_t>(ch) * 5;
                vig_ptr[base + 2] *= mult;
                vig_ptr[base + 3] *= mult;
                vig_ptr[base + 4] *= mult;
            }
            const size_t copy_offset = static_cast<size_t>(camera_idx) * 15;
            std::array<float, 15> vig_slice{};
            std::memcpy(vig_slice.data(), vig_ptr + copy_offset, vig_slice.size() * sizeof(float));
            LFS_CUDA_CHECK(cudaMemcpyAsync(
                vignetting_modified.ptr<float>() + copy_offset, vig_slice.data(), vig_slice.size() * sizeof(float),
                cudaMemcpyHostToDevice, stream));
        }

        // CRF params [toe, shoulder, gamma, center] per channel
        auto crf_modified = crf_params_.clone();
        if (crf_modified.stream() != stream)
            crf_modified.set_stream(stream);
        {
            auto crf_cpu = crf_modified.cpu();
            float* crf_ptr = crf_cpu.ptr<float>();
            const float gamma_offsets[3] = {ov.gamma_red, ov.gamma_green, ov.gamma_blue};
            const float log_gamma_mult = std::log(ov.gamma_multiplier);
            for (int ch = 0; ch < 3; ++ch) {
                const size_t base = static_cast<size_t>(camera_idx) * 12 + static_cast<size_t>(ch) * 4;
                crf_ptr[base + 0] += ov.crf_toe;
                crf_ptr[base + 1] += ov.crf_shoulder;
                crf_ptr[base + 2] += log_gamma_mult + gamma_offsets[ch];
            }
            const size_t copy_offset = static_cast<size_t>(camera_idx) * 12;
            std::array<float, 12> crf_slice{};
            std::memcpy(crf_slice.data(), crf_ptr + copy_offset, crf_slice.size() * sizeof(float));
            LFS_CUDA_CHECK(cudaMemcpyAsync(
                crf_modified.ptr<float>() + copy_offset, crf_slice.data(), crf_slice.size() * sizeof(float),
                cudaMemcpyHostToDevice, stream));
        }

        kernels::launch_ppisp_forward_chw_region(exposure_temp.ptr<float>(), vignetting_modified.ptr<float>(),
                                                 color_temp.ptr<float>(), crf_modified.ptr<float>(),
                                                 rgb_contig.ptr<float>(), output.ptr<float>(), h, w, region.y_offset,
                                                 full_h, num_cameras_, 1, camera_idx, 0, stream);

        return output;
    }

    lfs::core::Tensor PPISP::apply_with_overrides(const lfs::core::Tensor& rgb, int camera_id, int uid,
                                                  const PPISPRenderOverrides& ov, const PPISPRegion& region) {
        LFS_ASSERT_MSG(finalized_, "Must call finalize() before apply_with_overrides()");
        validate_chw_tensor(rgb, /*allow_fp16=*/false, "PPISP::apply_with_overrides");
        const int camera_idx = translate_camera(camera_id);
        const int frame_idx = translate_frame(uid);

        const auto& shape = rgb.shape();
        const int h = static_cast<int>(shape[1]);
        const int w = static_cast<int>(shape[2]);
        const int full_h = region.full_height > 0 ? region.full_height : h;
        LFS_ASSERT_MSG(region.y_offset >= 0 && h <= full_h && region.y_offset <= full_h - h,
                       "PPISP region out of bounds");

        const cudaStream_t stream = lfs::core::getCurrentCUDAStream();
        const auto rgb_contig = rgb.contiguous();
        rgb_contig.sync_to_stream(stream);
        auto output = lfs::core::Tensor::empty({3, shape[1], shape[2]}, lfs::core::Device::CUDA);

        // Exposure: add offset to learned value
        auto exposure_modified = exposure_params_.clone();
        if (exposure_modified.stream() != stream)
            exposure_modified.set_stream(stream);
        if (ov.exposure_offset != 0.0f) {
            auto exp_cpu = exposure_modified.slice(0, frame_idx, frame_idx + 1).cpu();
            const float exp_val = exp_cpu.ptr<float>()[0] + ov.exposure_offset;
            LFS_CUDA_CHECK(cudaMemcpyAsync(
                exposure_modified.ptr<float>() + frame_idx, &exp_val, sizeof(float),
                cudaMemcpyHostToDevice, stream));
        }

        // Vignetting: multiply alpha coefficients by strength (or zero if disabled)
        auto vignetting_modified = vignetting_params_.clone();
        if (vignetting_modified.stream() != stream)
            vignetting_modified.set_stream(stream);
        {
            auto vig_cpu = vignetting_modified.cpu();
            float* vig_ptr = vig_cpu.ptr<float>();
            const float mult = ov.vignette_enabled ? ov.vignette_strength : 0.0f;
            for (int ch = 0; ch < 3; ++ch) {
                const size_t base = static_cast<size_t>(camera_idx) * 15 + static_cast<size_t>(ch) * 5;
                vig_ptr[base + 2] *= mult;
                vig_ptr[base + 3] *= mult;
                vig_ptr[base + 4] *= mult;
            }
            const size_t copy_offset = static_cast<size_t>(camera_idx) * 15;
            std::array<float, 15> vig_slice{};
            std::memcpy(vig_slice.data(), vig_ptr + copy_offset, vig_slice.size() * sizeof(float));
            LFS_CUDA_CHECK(cudaMemcpyAsync(
                vignetting_modified.ptr<float>() + copy_offset, vig_slice.data(), vig_slice.size() * sizeof(float),
                cudaMemcpyHostToDevice, stream));
        }

        // Color params [b.x, b.y, r.x, r.y, g.x, g.y, n.x, n.y] - latent space, scaled for ZCA transform
        constexpr float COLOR_SCALE = 12.0f;
        constexpr float WB_SCALE = 24.0f;
        auto color_modified = color_params_.clone();
        if (color_modified.stream() != stream)
            color_modified.set_stream(stream);
        {
            auto color_cpu = color_modified.cpu();
            float* p = color_cpu.ptr<float>();
            const size_t base = static_cast<size_t>(frame_idx) * 8;
            p[base + 0] += ov.color_blue_x * COLOR_SCALE;
            p[base + 1] += ov.color_blue_y * COLOR_SCALE;
            p[base + 2] += ov.color_red_x * COLOR_SCALE;
            p[base + 3] += ov.color_red_y * COLOR_SCALE;
            p[base + 4] += ov.color_green_x * COLOR_SCALE;
            p[base + 5] += ov.color_green_y * COLOR_SCALE;
            p[base + 6] += ov.wb_temperature * WB_SCALE;
            p[base + 7] += ov.wb_tint * WB_SCALE;
            std::array<float, 8> color_slice{};
            std::memcpy(color_slice.data(), p + base, color_slice.size() * sizeof(float));
            LFS_CUDA_CHECK(cudaMemcpyAsync(
                color_modified.ptr<float>() + base, color_slice.data(), color_slice.size() * sizeof(float),
                cudaMemcpyHostToDevice, stream));
        }

        // CRF params [toe, shoulder, gamma, center] per channel
        auto crf_modified = crf_params_.clone();
        if (crf_modified.stream() != stream)
            crf_modified.set_stream(stream);
        {
            auto crf_cpu = crf_modified.cpu();
            float* crf_ptr = crf_cpu.ptr<float>();
            const float gamma_offsets[3] = {ov.gamma_red, ov.gamma_green, ov.gamma_blue};
            const float log_gamma_mult = std::log(ov.gamma_multiplier);
            for (int ch = 0; ch < 3; ++ch) {
                const size_t base = static_cast<size_t>(camera_idx) * 12 + static_cast<size_t>(ch) * 4;
                crf_ptr[base + 0] += ov.crf_toe;
                crf_ptr[base + 1] += ov.crf_shoulder;
                crf_ptr[base + 2] += log_gamma_mult + gamma_offsets[ch];
            }
            const size_t copy_offset = static_cast<size_t>(camera_idx) * 12;
            std::array<float, 12> crf_slice{};
            std::memcpy(crf_slice.data(), crf_ptr + copy_offset, crf_slice.size() * sizeof(float));
            LFS_CUDA_CHECK(cudaMemcpyAsync(
                crf_modified.ptr<float>() + copy_offset, crf_slice.data(), crf_slice.size() * sizeof(float),
                cudaMemcpyHostToDevice, stream));
        }

        kernels::launch_ppisp_forward_chw_region(exposure_modified.ptr<float>(), vignetting_modified.ptr<float>(),
                                                 color_modified.ptr<float>(), crf_modified.ptr<float>(),
                                                 rgb_contig.ptr<float>(), output.ptr<float>(), h, w, region.y_offset,
                                                 full_h, num_cameras_, num_frames_, camera_idx, frame_idx, stream);

        return output;
    }

    lfs::core::Tensor PPISP::backward(const lfs::core::Tensor& rgb, const lfs::core::Tensor& grad_output, int camera_id,
                                      int uid) {
        assert(finalized_ && "Must call finalize() before backward()");
        const int camera_idx = translate_camera(camera_id);
        const int frame_idx = translate_frame(uid);

        validate_chw_tensor(rgb, /*allow_fp16=*/true, "PPISP::backward");
        validate_chw_tensor(grad_output, /*allow_fp16=*/false, "PPISP::backward grad_output");
        LFS_ASSERT_MSG(grad_output.shape() == rgb.shape(), "PPISP::backward grad_output shape must match rgb");

        const auto& shape = rgb.shape();
        const int h = static_cast<int>(shape[1]);
        const int w = static_cast<int>(shape[2]);

        const cudaStream_t stream = lfs::core::getCurrentCUDAStream();
        const auto rgb_contig = rgb.contiguous();
        const auto grad_contig = grad_output.contiguous();
        if (grad_contig.data_ptr() != grad_output.data_ptr()) {
            kernels::record_borrowed_loss_view_use(grad_output, grad_contig.stream(), grad_output.stream());
        }
        rgb_contig.sync_to_stream(stream);
        grad_contig.sync_to_stream(stream);
        for (const auto* in : {&exposure_params_, &vignetting_params_, &color_params_, &crf_params_}) {
            in->sync_to_stream(stream);
        }
        for (auto* grad : {&exposure_grad_, &vignetting_grad_, &color_grad_, &crf_grad_}) {
            if (grad->stream() != stream) {
                grad->sync_to_stream(stream);
                grad->set_stream(stream);
            }
        }

        auto grad_rgb = lfs::core::Tensor::empty({3, shape[1], shape[2]}, lfs::core::Device::CUDA);

        kernels::launch_ppisp_backward_chw(
            exposure_params_.ptr<float>(), vignetting_params_.ptr<float>(), color_params_.ptr<float>(),
            crf_params_.ptr<float>(), kernels::FloatImageView(rgb_contig), grad_contig.ptr<float>(),
            exposure_grad_.ptr<float>(), vignetting_grad_.ptr<float>(), color_grad_.ptr<float>(),
            crf_grad_.ptr<float>(), grad_rgb.ptr<float>(), h, w, num_cameras_, num_frames_, camera_idx, frame_idx,
            stream, /*restoring_highlight_clamp=*/true);
        kernels::record_borrowed_loss_view_use(grad_contig, stream, grad_contig.stream());

        return grad_rgb;
    }

    void PPISP::backward_in_place(const lfs::core::Tensor& rgb, lfs::core::Tensor& grad, int camera_id, int uid,
                                  kernels::AppearanceGradientGate gate) {
        assert(finalized_ && "Must call finalize() before backward_in_place()");
        validate_chw_tensor(rgb, /*allow_fp16=*/true, "PPISP::backward_in_place");
        validate_chw_tensor(grad, /*allow_fp16=*/false, "PPISP::backward_in_place grad");
        LFS_ASSERT_MSG(grad.shape() == rgb.shape(), "PPISP::backward_in_place grad shape must match rgb");
        (void)grad.data_ptr();
        LFS_ASSERT_MSG(grad.is_contiguous(), "PPISP::backward_in_place expects contiguous grad");
        const int camera_idx = translate_camera(camera_id);
        const int frame_idx = translate_frame(uid);

        const auto& shape = rgb.shape();
        LFS_ASSERT_MSG(
            kernels::appearance_gradient_gate_valid(gate, static_cast<int>(shape[2]), static_cast<int>(shape[1])),
            "PPISP appearance gate is incomplete");

        const cudaStream_t stream = lfs::core::getCurrentCUDAStream();
        const auto rgb_contig = rgb.contiguous();
        const auto grad_producer_stream = grad.stream();
        rgb_contig.sync_to_stream(stream);
        grad.sync_to_stream(stream);
        for (const auto* in : {&exposure_params_, &vignetting_params_, &color_params_, &crf_params_}) {
            in->sync_to_stream(stream);
        }
        for (auto* out : {&grad, &exposure_grad_, &vignetting_grad_, &color_grad_, &crf_grad_}) {
            if (out->stream() != stream)
                out->set_stream(stream);
        }

        kernels::launch_ppisp_backward_chw(
            exposure_params_.ptr<float>(), vignetting_params_.ptr<float>(), color_params_.ptr<float>(),
            crf_params_.ptr<float>(), kernels::FloatImageView(rgb_contig), grad.ptr<float>(),
            exposure_grad_.ptr<float>(), vignetting_grad_.ptr<float>(), color_grad_.ptr<float>(),
            crf_grad_.ptr<float>(), grad.ptr<float>(), static_cast<int>(shape[1]), static_cast<int>(shape[2]),
            num_cameras_, num_frames_, camera_idx, frame_idx, stream, /*restoring_highlight_clamp=*/true, gate);
        kernels::record_borrowed_loss_view_use(grad, stream, grad_producer_stream);
    }

    lfs::core::Tensor PPISP::backward_with_controller_params(const lfs::core::Tensor& rgb,
                                                             const lfs::core::Tensor& grad_output,
                                                             const lfs::core::Tensor& controller_params,
                                                             int camera_idx) {
        assert(finalized_ && "Must call finalize() before backward_with_controller_params()");
        LFS_ASSERT_MSG(controller_params.is_valid() && controller_params.device() == lfs::core::Device::CUDA &&
                           controller_params.dtype() == lfs::core::DataType::Float32 &&
                           controller_params.shape().rank() == 2 && controller_params.shape()[0] == 1 &&
                           controller_params.shape()[1] == 9,
                       "PPISP::backward_with_controller_params expects CUDA Float32 [1,9] controller_params");
        LFS_ASSERT_MSG(camera_idx >= 0 && camera_idx < num_cameras_,
                       "PPISP::backward_with_controller_params camera_idx out of range");

        validate_chw_tensor(rgb, /*allow_fp16=*/true, "PPISP::backward_with_controller_params");
        validate_chw_tensor(grad_output, /*allow_fp16=*/false, "PPISP::backward_with_controller_params grad_output");
        LFS_ASSERT_MSG(grad_output.shape() == rgb.shape(),
                       "PPISP::backward_with_controller_params grad_output shape must match rgb");

        const auto& shape = rgb.shape();
        const size_t h = shape[1];
        const size_t w = shape[2];

        // Lazy-resize rgb scratch buffer if image dimensions changed
        if (h != ctrl_bwd_rgb_h_ || w != ctrl_bwd_rgb_w_) {
            ctrl_bwd_rgb_ = lfs::core::Tensor::empty({3, h, w}, lfs::core::Device::CUDA);
            ctrl_bwd_rgb_h_ = h;
            ctrl_bwd_rgb_w_ = w;
        }

        auto exposure_temp = controller_params.slice(1, 0, 1).reshape({1}).contiguous();
        auto color_temp = controller_params.slice(1, 1, 9).reshape({8}).contiguous();

        // Zero preallocated gradient scratch buffers on the active CUDA stream
        // (ColorPPISPParams requires 8-byte alignment, so keep exposure/color scratch separate).
        const cudaStream_t stream = lfs::core::getCurrentCUDAStream();
        const auto rgb_contig = rgb.contiguous();
        const auto grad_contig = grad_output.contiguous();
        if (grad_contig.data_ptr() != grad_output.data_ptr()) {
            kernels::record_borrowed_loss_view_use(grad_output, grad_contig.stream(), grad_output.stream());
        }
        exposure_temp.sync_to_stream(stream);
        color_temp.sync_to_stream(stream);
        rgb_contig.sync_to_stream(stream);
        grad_contig.sync_to_stream(stream);
        vignetting_params_.sync_to_stream(stream);
        crf_params_.sync_to_stream(stream);
        for (auto* buffer : {&ctrl_bwd_exposure_, &ctrl_bwd_color_, &ctrl_bwd_vignetting_,
                             &ctrl_bwd_crf_, &ctrl_bwd_rgb_, &ctrl_bwd_output_}) {
            if (buffer->stream() != stream) {
                buffer->sync_to_stream(stream);
                buffer->set_stream(stream);
            }
        }
        LFS_CUDA_CHECK(cudaMemsetAsync(ctrl_bwd_exposure_.ptr<float>(), 0, sizeof(float), stream));
        LFS_CUDA_CHECK(cudaMemsetAsync(ctrl_bwd_color_.ptr<float>(), 0, 8 * sizeof(float), stream));
        LFS_CUDA_CHECK(cudaMemsetAsync(
            ctrl_bwd_vignetting_.ptr<float>(), 0, ctrl_bwd_vignetting_.numel() * sizeof(float), stream));
        LFS_CUDA_CHECK(cudaMemsetAsync(
            ctrl_bwd_crf_.ptr<float>(), 0, ctrl_bwd_crf_.numel() * sizeof(float), stream));

        kernels::launch_ppisp_backward_chw(exposure_temp.ptr<float>(), vignetting_params_.ptr<float>(),
                                           color_temp.ptr<float>(), crf_params_.ptr<float>(),
                                           kernels::FloatImageView(rgb_contig), grad_contig.ptr<float>(),
                                           ctrl_bwd_exposure_.ptr<float>(), ctrl_bwd_vignetting_.ptr<float>(),
                                           ctrl_bwd_color_.ptr<float>(), ctrl_bwd_crf_.ptr<float>(),
                                           ctrl_bwd_rgb_.ptr<float>(), static_cast<int>(h), static_cast<int>(w),
                                           num_cameras_, 1, camera_idx, 0, stream);
        kernels::record_borrowed_loss_view_use(grad_contig, stream, grad_contig.stream());

        // Assemble [exposure(1), color(8)] -> [9] via D2D copy into preallocated output
        LFS_CUDA_CHECK(cudaMemcpyAsync(
            ctrl_bwd_output_.ptr<float>(), ctrl_bwd_exposure_.ptr<float>(), sizeof(float),
            cudaMemcpyDeviceToDevice, stream));
        LFS_CUDA_CHECK(cudaMemcpyAsync(
            ctrl_bwd_output_.ptr<float>() + 1, ctrl_bwd_color_.ptr<float>(), 8 * sizeof(float),
            cudaMemcpyDeviceToDevice, stream));

        return ctrl_bwd_output_.reshape({1, 9});
    }

    namespace {
        // Smooth L1 loss (Huber loss): 0.5*x^2/beta if |x| < beta, else |x| - 0.5*beta
        inline float smooth_l1(float x, float beta) {
            const float abs_x = std::abs(x);
            if (abs_x < beta) {
                return 0.5f * x * x / beta;
            }
            return abs_x - 0.5f * beta;
        }

        // Gradient of smooth L1: x/beta if |x| < beta, else sign(x)
        inline float smooth_l1_grad(float x, float beta) {
            const float abs_x = std::abs(x);
            if (abs_x < beta) {
                return x / beta;
            }
            return (x > 0.0f) ? 1.0f : -1.0f;
        }
    } // namespace

    lfs::core::Tensor PPISP::reg_loss_gpu() {
        const bool skip_mean = config_.exposure_mean <= 0.0f && config_.color_mean <= 0.0f;
        const bool skip_crf = !config_.train_crf || config_.crf_channel <= 0.0f;
        if (skip_mean && skip_crf) {
            const cudaStream_t stream = lfs::core::getCurrentCUDAStream();
            if (vig_reg_loss_.stream() != stream)
                vig_reg_loss_.set_stream(stream);
            LFS_CUDA_CHECK(cudaMemsetAsync(
                vig_reg_loss_.ptr<float>(), 0, sizeof(float), stream));
            if (vignetting_steps()) {
                vignetting_params_.sync_to_stream(stream);
                kernels::launch_ppisp_vignetting_reg(
                    vignetting_params_.ptr<float>(), nullptr, vig_reg_loss_.ptr<float>(),
                    num_cameras_, config_.vig_center, config_.vig_channel, config_.vig_non_pos,
                    kVignettingMagnitudeRatio * config_.vig_non_pos, stream,
                    vig_radius_weighted_reg_ ? vig_bound_r2_ : 0.0f);
            }
            return vig_reg_loss_;
        }

        // Compute regularization on CPU (small params, avoid kernel overhead)
        // Transfer to CPU, compute, return GPU scalar for gradient flow
        auto exposure_cpu = exposure_params_.cpu();
        auto vignetting_cpu = vignetting_params_.cpu();
        auto color_cpu = color_params_.cpu();
        auto crf_cpu = crf_params_.cpu();

        const float* exp_ptr = exposure_cpu.ptr<float>();
        const float* vig_ptr = vignetting_cpu.ptr<float>();
        const float* color_ptr = color_cpu.ptr<float>();
        const float* crf_ptr = crf_cpu.ptr<float>();

        float total_loss = 0.0f;

        // 1. Exposure mean regularization: smooth_l1(mean(exposure), beta=0.1)
        if (config_.exposure_mean > 0.0f) {
            float exp_sum = 0.0f;
            for (int i = 0; i < num_frames_; ++i) {
                exp_sum += exp_ptr[i];
            }
            const float exp_mean = exp_sum / static_cast<float>(num_frames_);
            total_loss += config_.exposure_mean * smooth_l1(exp_mean, 0.1f);
        }

        const bool vignetting_steps = this->vignetting_steps();
        // Vignetting layout: [num_cameras * 3 * 5] = [cam][channel][cx, cy, alpha0, alpha1, alpha2]
        // 2. Vignetting center loss: mean(cx^2 + cy^2)
        if (vignetting_steps && config_.vig_center > 0.0f) {
            float vig_center_sum = 0.0f;
            for (int cam = 0; cam < num_cameras_; ++cam) {
                for (int ch = 0; ch < 3; ++ch) {
                    size_t base = static_cast<size_t>(cam) * 15 + static_cast<size_t>(ch) * 5;
                    float cx = vig_ptr[base + 0];
                    float cy = vig_ptr[base + 1];
                    vig_center_sum += cx * cx + cy * cy;
                }
            }
            total_loss += config_.vig_center * vig_center_sum / static_cast<float>(num_cameras_ * 3);
        }

        // 3. Vignetting non-positivity mean(relu(alphas)) and magnitude mean((alphas * rp)^2)
        if (vignetting_steps && config_.vig_non_pos > 0.0f) {
            float vig_non_pos_sum = 0.0f;
            float vig_magnitude_sum = 0.0f;
            const float mag_r2 = vig_radius_weighted_reg_ ? vig_bound_r2_ : 0.0f;
            for (int cam = 0; cam < num_cameras_; ++cam) {
                for (int ch = 0; ch < 3; ++ch) {
                    size_t base = static_cast<size_t>(cam) * 15 + static_cast<size_t>(ch) * 5;
                    float rp = (mag_r2 > 0.0f) ? mag_r2 : 1.0f;
                    for (int a = 0; a < 3; ++a) {
                        float alpha = vig_ptr[base + 2 + a];
                        const float scaled = alpha * rp;
                        vig_magnitude_sum += scaled * scaled;
                        if (alpha > 0.0f) {
                            vig_non_pos_sum += alpha;
                        }
                        if (mag_r2 > 0.0f)
                            rp *= mag_r2;
                    }
                }
            }
            total_loss += config_.vig_non_pos * (vig_non_pos_sum + kVignettingMagnitudeRatio * vig_magnitude_sum) /
                          static_cast<float>(num_cameras_ * 3 * 3);
        }

        // 4. Vignetting channel variance: mean(var(vig, dim=channel))
        if (vignetting_steps && config_.vig_channel > 0.0f) {
            float vig_var_sum = 0.0f;
            for (int cam = 0; cam < num_cameras_; ++cam) {
                // For each of the 5 param indices, compute variance across 3 channels
                for (int p = 0; p < 5; ++p) {
                    float vals[3];
                    for (int ch = 0; ch < 3; ++ch) {
                        size_t idx = static_cast<size_t>(cam) * 15 + static_cast<size_t>(ch) * 5 + p;
                        vals[ch] = vig_ptr[idx];
                    }
                    float mean = (vals[0] + vals[1] + vals[2]) / 3.0f;
                    float var = 0.0f;
                    for (int ch = 0; ch < 3; ++ch) {
                        float diff = vals[ch] - mean;
                        var += diff * diff;
                    }
                    var /= 3.0f; // unbiased=False
                    vig_var_sum += var;
                }
            }
            total_loss += config_.vig_channel * vig_var_sum / static_cast<float>(num_cameras_ * 5);
        }

        // 5. Color mean regularization: smooth_l1(mean(color @ pinv, dim=0), beta=0.005)
        if (config_.color_mean > 0.0f) {
            auto pinv_cpu = color_pinv_block_diag_.cpu();
            const float* pinv_ptr = pinv_cpu.ptr<float>();

            // Compute color_offsets = color_params @ pinv (matrix multiply [num_frames, 8] @ [8, 8])
            // Then compute mean across frames for each of 8 outputs
            float color_mean_offsets[8] = {0.0f};
            for (int f = 0; f < num_frames_; ++f) {
                for (int j = 0; j < 8; ++j) {
                    float dot = 0.0f;
                    for (int k = 0; k < 8; ++k) {
                        dot += color_ptr[f * 8 + k] * pinv_ptr[k * 8 + j];
                    }
                    color_mean_offsets[j] += dot;
                }
            }
            for (int j = 0; j < 8; ++j) {
                color_mean_offsets[j] /= static_cast<float>(num_frames_);
            }

            // smooth_l1 for each mean offset
            float color_loss = 0.0f;
            for (int j = 0; j < 8; ++j) {
                color_loss += smooth_l1(color_mean_offsets[j], 0.005f);
            }
            total_loss += config_.color_mean * color_loss / 8.0f;
        }

        // 6. CRF channel variance: mean(var(crf, dim=channel))
        // CRF layout: [num_cameras * 3 * 4] = [cam][channel][toe, shoulder, gamma, center]
        if (config_.train_crf && config_.crf_channel > 0.0f) {
            float crf_var_sum = 0.0f;
            for (int cam = 0; cam < num_cameras_; ++cam) {
                // For each of the 4 param indices, compute variance across 3 channels
                for (int p = 0; p < 4; ++p) {
                    float vals[3];
                    for (int ch = 0; ch < 3; ++ch) {
                        size_t idx = static_cast<size_t>(cam) * 12 + static_cast<size_t>(ch) * 4 + p;
                        vals[ch] = crf_ptr[idx];
                    }
                    float mean = (vals[0] + vals[1] + vals[2]) / 3.0f;
                    float var = 0.0f;
                    for (int ch = 0; ch < 3; ++ch) {
                        float diff = vals[ch] - mean;
                        var += diff * diff;
                    }
                    var /= 3.0f; // unbiased=False
                    crf_var_sum += var;
                }
            }
            total_loss += config_.crf_channel * crf_var_sum / static_cast<float>(num_cameras_ * 4);
        }

        // Return as GPU scalar
        auto loss = lfs::core::Tensor::full({1}, total_loss, lfs::core::Device::CUDA);
        return loss;
    }

    void PPISP::reg_backward() {
        const bool skip_mean = config_.exposure_mean <= 0.0f && config_.color_mean <= 0.0f;
        const bool skip_crf = !config_.train_crf || config_.crf_channel <= 0.0f;
        if (skip_mean && skip_crf) {
            if (vignetting_steps()) {
                const cudaStream_t stream = lfs::core::getCurrentCUDAStream();
                vignetting_params_.sync_to_stream(stream);
                if (vignetting_grad_.stream() != stream)
                    vignetting_grad_.set_stream(stream);
                kernels::launch_ppisp_vignetting_reg(
                    vignetting_params_.ptr<float>(), vignetting_grad_.ptr<float>(), nullptr,
                    num_cameras_, config_.vig_center, config_.vig_channel, config_.vig_non_pos,
                    kVignettingMagnitudeRatio * config_.vig_non_pos, stream,
                    vig_radius_weighted_reg_ ? vig_bound_r2_ : 0.0f);
            }
            return;
        }

        // Compute regularization gradients on CPU (matching reg_loss_gpu)
        auto exposure_cpu = exposure_params_.cpu();
        auto vignetting_cpu = vignetting_params_.cpu();
        auto color_cpu = color_params_.cpu();
        auto crf_cpu = crf_params_.cpu();

        const float* exp_ptr = exposure_cpu.ptr<float>();
        const float* vig_ptr = vignetting_cpu.ptr<float>();
        const float* color_ptr = color_cpu.ptr<float>();
        const float* crf_ptr = crf_cpu.ptr<float>();

        // Allocate gradient buffers
        std::vector<float> exp_grad(num_frames_, 0.0f);
        std::vector<float> vig_grad(num_cameras_ * 3 * 5, 0.0f);
        std::vector<float> color_grad(num_frames_ * 8, 0.0f);
        std::vector<float> crf_grad(num_cameras_ * 3 * 4, 0.0f);

        // 1. Exposure mean gradient
        if (config_.exposure_mean > 0.0f) {
            float exp_sum = 0.0f;
            for (int i = 0; i < num_frames_; ++i) {
                exp_sum += exp_ptr[i];
            }
            const float exp_mean = exp_sum / static_cast<float>(num_frames_);
            const float grad_mean = smooth_l1_grad(exp_mean, 0.1f);
            const float grad_per_elem = config_.exposure_mean * grad_mean / static_cast<float>(num_frames_);
            for (int i = 0; i < num_frames_; ++i) {
                exp_grad[i] += grad_per_elem;
            }
        }

        const bool vignetting_steps = this->vignetting_steps();
        // 2. Vignetting center gradient: d/d(cx,cy) of (cx^2 + cy^2) = 2*cx, 2*cy
        if (vignetting_steps && config_.vig_center > 0.0f) {
            const float scale = config_.vig_center * 2.0f / static_cast<float>(num_cameras_ * 3);
            for (int cam = 0; cam < num_cameras_; ++cam) {
                for (int ch = 0; ch < 3; ++ch) {
                    size_t base = static_cast<size_t>(cam) * 15 + static_cast<size_t>(ch) * 5;
                    vig_grad[base + 0] += scale * vig_ptr[base + 0]; // d/d(cx)
                    vig_grad[base + 1] += scale * vig_ptr[base + 1]; // d/d(cy)
                }
            }
        }

        // 3. Vignetting non-positivity and magnitude gradient: relu'(alpha) + ratio * 2 * alpha * rp^2
        if (vignetting_steps && config_.vig_non_pos > 0.0f) {
            const float scale = config_.vig_non_pos / static_cast<float>(num_cameras_ * 3 * 3);
            const float mag_r2 = vig_radius_weighted_reg_ ? vig_bound_r2_ : 0.0f;
            for (int cam = 0; cam < num_cameras_; ++cam) {
                for (int ch = 0; ch < 3; ++ch) {
                    size_t base = static_cast<size_t>(cam) * 15 + static_cast<size_t>(ch) * 5;
                    float rp = (mag_r2 > 0.0f) ? mag_r2 : 1.0f;
                    for (int a = 0; a < 3; ++a) {
                        const float alpha = vig_ptr[base + 2 + a];
                        vig_grad[base + 2 + a] += scale * kVignettingMagnitudeRatio * 2.0f * alpha * rp * rp;
                        if (alpha > 0.0f) {
                            vig_grad[base + 2 + a] += scale;
                        }
                        if (mag_r2 > 0.0f)
                            rp *= mag_r2;
                    }
                }
            }
        }

        // 4. Vignetting channel variance gradient
        if (vignetting_steps && config_.vig_channel > 0.0f) {
            const float scale = config_.vig_channel / static_cast<float>(num_cameras_ * 5);
            for (int cam = 0; cam < num_cameras_; ++cam) {
                for (int p = 0; p < 5; ++p) {
                    float vals[3];
                    size_t idxs[3];
                    for (int ch = 0; ch < 3; ++ch) {
                        idxs[ch] = static_cast<size_t>(cam) * 15 + static_cast<size_t>(ch) * 5 + p;
                        vals[ch] = vig_ptr[idxs[ch]];
                    }
                    float mean = (vals[0] + vals[1] + vals[2]) / 3.0f;
                    // d/d(x_i) of var = 2*(x_i - mean) / n
                    for (int ch = 0; ch < 3; ++ch) {
                        vig_grad[idxs[ch]] += scale * 2.0f * (vals[ch] - mean) / 3.0f;
                    }
                }
            }
        }

        // 5. Color mean gradient
        if (config_.color_mean > 0.0f) {
            auto pinv_cpu = color_pinv_block_diag_.cpu();
            const float* pinv_ptr = pinv_cpu.ptr<float>();

            // First compute mean offsets (same as forward)
            float color_mean_offsets[8] = {0.0f};
            for (int f = 0; f < num_frames_; ++f) {
                for (int j = 0; j < 8; ++j) {
                    float dot = 0.0f;
                    for (int k = 0; k < 8; ++k) {
                        dot += color_ptr[f * 8 + k] * pinv_ptr[k * 8 + j];
                    }
                    color_mean_offsets[j] += dot;
                }
            }
            for (int j = 0; j < 8; ++j) {
                color_mean_offsets[j] /= static_cast<float>(num_frames_);
            }

            // Gradient of smooth_l1
            float grad_offsets[8];
            for (int j = 0; j < 8; ++j) {
                grad_offsets[j] = config_.color_mean * smooth_l1_grad(color_mean_offsets[j], 0.005f) / 8.0f;
            }

            // Chain rule: d/d(color) = grad_offsets @ pinv^T / num_frames
            for (int f = 0; f < num_frames_; ++f) {
                for (int k = 0; k < 8; ++k) {
                    float grad = 0.0f;
                    for (int j = 0; j < 8; ++j) {
                        grad += grad_offsets[j] * pinv_ptr[k * 8 + j];
                    }
                    color_grad[f * 8 + k] += grad / static_cast<float>(num_frames_);
                }
            }
        }

        // 6. CRF channel variance gradient
        if (config_.train_crf && config_.crf_channel > 0.0f) {
            const float scale = config_.crf_channel / static_cast<float>(num_cameras_ * 4);
            for (int cam = 0; cam < num_cameras_; ++cam) {
                for (int p = 0; p < 4; ++p) {
                    float vals[3];
                    size_t idxs[3];
                    for (int ch = 0; ch < 3; ++ch) {
                        idxs[ch] = static_cast<size_t>(cam) * 12 + static_cast<size_t>(ch) * 4 + p;
                        vals[ch] = crf_ptr[idxs[ch]];
                    }
                    float mean = (vals[0] + vals[1] + vals[2]) / 3.0f;
                    for (int ch = 0; ch < 3; ++ch) {
                        crf_grad[idxs[ch]] += scale * 2.0f * (vals[ch] - mean) / 3.0f;
                    }
                }
            }
        }

        // Add gradients to GPU gradient buffers (accumulate)
        auto exp_grad_tensor = lfs::core::Tensor::from_vector(exp_grad, {static_cast<size_t>(num_frames_)},
                                                              lfs::core::Device::CUDA);
        auto vig_grad_tensor = lfs::core::Tensor::from_vector(vig_grad, {vig_grad.size()},
                                                              lfs::core::Device::CUDA);
        auto color_grad_tensor = lfs::core::Tensor::from_vector(color_grad, {color_grad.size()},
                                                                lfs::core::Device::CUDA);
        auto crf_grad_tensor = lfs::core::Tensor::from_vector(crf_grad, {crf_grad.size()},
                                                              lfs::core::Device::CUDA);

        // Accumulate into existing gradients
        exposure_grad_ = exposure_grad_.add(exp_grad_tensor);
        vignetting_grad_ = vignetting_grad_.add(vig_grad_tensor);
        color_grad_ = color_grad_.add(color_grad_tensor);
        crf_grad_ = crf_grad_.add(crf_grad_tensor);
    }

    void PPISP::optimizer_step() {
        float bc1_rcp, bc2_sqrt_rcp;
        compute_bias_corrections(bc1_rcp, bc2_sqrt_rcp);

        const float lr = static_cast<float>(current_lr_);
        const float beta1 = static_cast<float>(config_.beta1);
        const float beta2 = static_cast<float>(config_.beta2);
        const float eps = static_cast<float>(config_.eps);

        const bool sparse = config_.sparse_frame_adam && exposure_steps_.is_valid() && color_steps_.is_valid();
        const float exp_lr_scale = static_cast<float>(config_.exposure_lr_scale);
        const float col_lr_scale = static_cast<float>(config_.color_lr_scale);

        const cudaStream_t stream = lfs::core::getCurrentCUDAStream();
        const auto rehome = [stream](lfs::core::Tensor& t) {
            if (t.is_valid() && t.stream() != stream)
                t.set_stream(stream);
        };
        for (auto* t : {&exposure_params_, &exposure_exp_avg_, &exposure_exp_avg_sq_, &exposure_grad_,
                        &color_params_, &color_exp_avg_, &color_exp_avg_sq_, &color_grad_}) {
            rehome(*t);
        }
        if (sparse) {
            rehome(exposure_steps_);
            rehome(color_steps_);
        }

        kernels::PPISPAdamGroup crf_group{};
        if (config_.train_crf) {
            for (auto* t : {&crf_params_, &crf_exp_avg_, &crf_exp_avg_sq_, &crf_grad_}) {
                rehome(*t);
            }
            crf_group = {crf_params_.ptr<float>(), crf_exp_avg_.ptr<float>(), crf_exp_avg_sq_.ptr<float>(),
                         crf_grad_.ptr<float>(), static_cast<int>(crf_params_.numel()), nullptr, 1.0f};
        }
        kernels::launch_ppisp_adam_update_batched(
            {exposure_params_.ptr<float>(), exposure_exp_avg_.ptr<float>(), exposure_exp_avg_sq_.ptr<float>(),
             exposure_grad_.ptr<float>(), static_cast<int>(exposure_params_.numel()),
             sparse ? exposure_steps_.ptr<int32_t>() : nullptr, exp_lr_scale},
            {},
            {color_params_.ptr<float>(), color_exp_avg_.ptr<float>(), color_exp_avg_sq_.ptr<float>(),
             color_grad_.ptr<float>(), static_cast<int>(color_params_.numel()),
             sparse ? color_steps_.ptr<int32_t>() : nullptr, col_lr_scale},
            crf_group, lr, beta1, beta2, bc1_rcp, bc2_sqrt_rcp, eps, stream);

        if (vignetting_steps()) {
            for (auto* t : {&vignetting_params_, &vignetting_exp_avg_, &vignetting_exp_avg_sq_, &vignetting_grad_}) {
                rehome(*t);
            }
            // Bias correction tracks actual vignetting updates so late-enabled or re-enabled
            // vignetting starts at step 1 instead of jumping with the global optimizer clock.
            if (vignetting_update_count_ < kMaxOptimizerSteps)
                ++vignetting_update_count_;
            const double steps = static_cast<double>(vignetting_update_count_);
            const float vig_bc1_rcp = static_cast<float>(1.0 / (1.0 - std::pow(config_.beta1, steps)));
            const float vig_bc2_sqrt_rcp = static_cast<float>(1.0 / std::sqrt(1.0 - std::pow(config_.beta2, steps)));
            kernels::launch_ppisp_vignetting_step(
                vignetting_params_.ptr<float>(), vignetting_exp_avg_.ptr<float>(),
                vignetting_exp_avg_sq_.ptr<float>(), vignetting_grad_.ptr<float>(), num_cameras_, lr, beta1, beta2,
                vig_bc1_rcp, vig_bc2_sqrt_rcp, eps, vig_bound_r2_, vig_min_falloff_, stream,
                vig_include_center_offset_);
        }
    }

    void PPISP::zero_grad() {
        const cudaStream_t stream = lfs::core::getCurrentCUDAStream();
        for (auto* grad : {&exposure_grad_, &vignetting_grad_, &color_grad_, &crf_grad_}) {
            if (grad->stream() != stream)
                grad->set_stream(stream);
        }
        LFS_CUDA_CHECK(cudaMemsetAsync(
            exposure_grad_.ptr<float>(), 0, exposure_grad_.numel() * sizeof(float), stream));
        LFS_CUDA_CHECK(cudaMemsetAsync(
            vignetting_grad_.ptr<float>(), 0, vignetting_grad_.numel() * sizeof(float), stream));
        LFS_CUDA_CHECK(cudaMemsetAsync(
            color_grad_.ptr<float>(), 0, color_grad_.numel() * sizeof(float), stream));
        LFS_CUDA_CHECK(cudaMemsetAsync(
            crf_grad_.ptr<float>(), 0, crf_grad_.numel() * sizeof(float), stream));
    }

    void PPISP::scheduler_step() {
        if (step_ < kMaxOptimizerSteps)
            ++step_;

        if (step_ <= config_.warmup_steps) {
            const double progress = static_cast<double>(step_) / config_.warmup_steps;
            const double scale = config_.warmup_start_factor + (1.0 - config_.warmup_start_factor) * progress;
            current_lr_ = initial_lr_ * scale;
        } else {
            const double gamma =
                std::pow(config_.final_lr_factor, 1.0 / (total_iterations_ - config_.warmup_steps));
            current_lr_ = initial_lr_ * std::pow(gamma, step_ - config_.warmup_steps);
        }
    }

    void PPISP::project_mean() {
        assert(finalized_);
        assert(exposure_params_.is_valid());
        assert(color_params_.is_valid());
        assert(exposure_params_.ndim() == 1);
        assert(static_cast<int>(exposure_params_.shape()[0]) == num_frames_);
        assert(color_params_.numel() == static_cast<size_t>(num_frames_) * 8);
        if (num_frames_ <= 0)
            return;

        kernels::launch_ppisp_project_mean(
            exposure_params_.ptr<float>(), color_params_.ptr<float>(), num_frames_, nullptr);
    }

    float PPISP::mean_exposure_ev() const {
        assert(finalized_);
        if (num_frames_ <= 0)
            return 0.0f;
        auto exposure_cpu = exposure_params_.cpu();
        const float* exp_ptr = exposure_cpu.ptr<float>();
        float exp_sum = 0.0f;
        for (int i = 0; i < num_frames_; ++i) {
            exp_sum += exp_ptr[i];
        }
        return exp_sum / static_cast<float>(num_frames_);
    }

    float PPISP::max_abs_color_offset_mean() const {
        assert(finalized_);
        if (num_frames_ <= 0)
            return 0.0f;
        auto color_cpu = color_params_.cpu();
        auto pinv_cpu = color_pinv_block_diag_.cpu();
        const float* color_ptr = color_cpu.ptr<float>();
        const float* pinv_ptr = pinv_cpu.ptr<float>();
        float color_mean_offsets[8] = {0.0f};
        for (int f = 0; f < num_frames_; ++f) {
            for (int j = 0; j < 8; ++j) {
                float dot = 0.0f;
                for (int k = 0; k < 8; ++k) {
                    dot += color_ptr[f * 8 + k] * pinv_ptr[k * 8 + j];
                }
                color_mean_offsets[j] += dot;
            }
        }
        float max_abs = 0.0f;
        for (int j = 0; j < 8; ++j) {
            color_mean_offsets[j] /= static_cast<float>(num_frames_);
            max_abs = std::max(max_abs, std::abs(color_mean_offsets[j]));
        }
        return max_abs;
    }

    void PPISP::log_eval_diagnostics() const {
        if (!finalized_)
            return;
        float mean_ev = 0.0f;
        float std_ev = 0.0f;
        float min_ev = 0.0f;
        float max_ev = 0.0f;
        if (num_frames_ > 0) {
            auto exp_cpu = exposure_params_.cpu();
            const float* const exp_ptr = exp_cpu.ptr<float>();
            double sum = 0.0;
            min_ev = exp_ptr[0];
            max_ev = exp_ptr[0];
            for (int i = 0; i < num_frames_; ++i) {
                const float v = exp_ptr[i];
                sum += static_cast<double>(v);
                min_ev = std::min(min_ev, v);
                max_ev = std::max(max_ev, v);
            }
            const double mean = sum / static_cast<double>(num_frames_);
            double var_sum = 0.0;
            for (int i = 0; i < num_frames_; ++i) {
                const double d = static_cast<double>(exp_ptr[i]) - mean;
                var_sum += d * d;
            }
            mean_ev = static_cast<float>(mean);
            std_ev = static_cast<float>(std::sqrt(var_sum / static_cast<double>(num_frames_)));
        }
        LOG_INFO("PPISP drift: mean_exposure_ev={:.6f} std={:.4f} min={:.4f} max={:.4f} max_abs_color_offset_mean={:.6f}",
                 mean_ev, std_ev, min_ev, max_ev, max_abs_color_offset_mean());

        auto vig_cpu = vignetting_params_.cpu();
        auto crf_cpu = crf_params_.cpu();
        const float* vig_ptr = vig_cpu.ptr<float>();
        const float* crf_ptr = crf_cpu.ptr<float>();
        auto bounded_positive = [](float raw, float min_value) {
            const float value = std::min(32.0f, std::isfinite(raw) ? raw : 0.0f);
            return min_value + std::max(value, 0.0f) + std::log(1.0f + std::exp(-std::fabs(value)));
        };
        auto decode_center = [](float raw) {
            const float x = std::isfinite(raw) ? raw : 0.0f;
            const float sig = (x >= 0.0f)
                                  ? 1.0f / (1.0f + std::exp(-x))
                                  : std::exp(x) / (1.0f + std::exp(x));
            constexpr float eps = 1.0e-4f;
            return std::min(1.0f - eps, std::max(eps, sig));
        };
        const auto camera_ids = ordered_camera_ids();
        for (int cam = 0; cam < num_cameras_; ++cam) {
            const int camera_id = camera_ids[static_cast<size_t>(cam)];
            std::string vig_str;
            std::string crf_str;
            for (int ch = 0; ch < 3; ++ch) {
                const size_t vbase = static_cast<size_t>(cam) * 15 + static_cast<size_t>(ch) * 5;
                const size_t cbase = static_cast<size_t>(cam) * 12 + static_cast<size_t>(ch) * 4;
                vig_str += std::format(" ch{}:(cx={:.4f},cy={:.4f},a0={:.4f},a1={:.4f},a2={:.4f})",
                                       ch, vig_ptr[vbase + 0], vig_ptr[vbase + 1],
                                       vig_ptr[vbase + 2], vig_ptr[vbase + 3], vig_ptr[vbase + 4]);
                crf_str += std::format(" ch{}:(toe={:.4f},shoulder={:.4f},gamma={:.4f},center={:.4f})",
                                       ch,
                                       bounded_positive(crf_ptr[cbase + 0], 0.3f),
                                       bounded_positive(crf_ptr[cbase + 1], 0.3f),
                                       bounded_positive(crf_ptr[cbase + 2], 0.1f),
                                       decode_center(crf_ptr[cbase + 3]));
            }
            LOG_INFO("PPISP camera {} vignetting{} CRF{}", camera_id, vig_str, crf_str);
        }
    }

    std::vector<int> PPISP::ordered_camera_ids() const {
        assert(finalized_ && "Must call finalize() before ordered_camera_ids()");
        std::vector<int> ordered(static_cast<size_t>(num_cameras_));
        for (const auto& [camera_id, idx] : camera_id_to_idx_) {
            assert(idx >= 0 && idx < num_cameras_ && "Invalid camera index");
            ordered[static_cast<size_t>(idx)] = camera_id;
        }
        return ordered;
    }

    int PPISP::majority_camera_id() const {
        assert(finalized_ && !camera_id_to_idx_.empty());
        std::unordered_map<int, int> counts;
        counts.reserve(camera_id_to_idx_.size());
        for (const auto& [uid, camera_id] : uid_to_camera_id_) {
            (void)uid;
            ++counts[camera_id];
        }
        int best_id = camera_id_to_idx_.begin()->first;
        int best_count = -1;
        for (const auto& [camera_id, count] : counts) {
            if (count > best_count || (count == best_count && camera_id < best_id)) {
                best_count = count;
                best_id = camera_id;
            }
        }
        return best_id;
    }

    std::expected<void, std::string> PPISP::copy_inference_weights_from(
        const PPISP& source,
        const std::vector<int>& source_frame_indices,
        const std::vector<int>& source_camera_indices) {

        if (!finalized_) {
            return std::unexpected("Target PPISP must be finalized before importing inference weights");
        }
        if (!source.isFinalized()) {
            return std::unexpected("Source PPISP must be finalized before importing inference weights");
        }
        if (static_cast<int>(source_frame_indices.size()) != num_frames_) {
            return std::unexpected("Frame mapping size does not match target PPISP frame count");
        }
        if (static_cast<int>(source_camera_indices.size()) != num_cameras_) {
            return std::unexpected("Camera mapping size does not match target PPISP camera count");
        }

        auto validate_index_range = [](const std::vector<int>& indices, const int upper_bound, const char* label)
            -> std::expected<void, std::string> {
            for (size_t i = 0; i < indices.size(); ++i) {
                if (indices[i] < 0 || indices[i] >= upper_bound) {
                    return std::unexpected(std::string(label) + " mapping contains out-of-range index at position " +
                                           std::to_string(i));
                }
            }
            return {};
        };

        if (auto result = validate_index_range(source_frame_indices, source.num_frames_, "Frame"); !result) {
            return result;
        }
        if (auto result = validate_index_range(source_camera_indices, source.num_cameras_, "Camera"); !result) {
            return result;
        }

        const auto frame_indices = lfs::core::Tensor::from_vector(
                                       source_frame_indices,
                                       {source_frame_indices.size()},
                                       lfs::core::Device::CUDA)
                                       .to(lfs::core::DataType::Int32);
        const auto camera_indices = lfs::core::Tensor::from_vector(
                                        source_camera_indices,
                                        {source_camera_indices.size()},
                                        lfs::core::Device::CUDA)
                                        .to(lfs::core::DataType::Int32);

        exposure_params_ = source.exposure_params_.index_select(0, frame_indices).contiguous();
        color_params_ = source.color_params_.reshape({source.num_frames_, 8})
                            .index_select(0, frame_indices)
                            .reshape({num_frames_ * 8})
                            .contiguous();

        constexpr int VIGNETTING_PARAM_COUNT = 15;
        constexpr int CRF_PARAM_COUNT = 12;

        vignetting_params_ = source.vignetting_params_.reshape({source.num_cameras_, VIGNETTING_PARAM_COUNT})
                                 .index_select(0, camera_indices)
                                 .reshape({num_cameras_ * VIGNETTING_PARAM_COUNT})
                                 .contiguous();
        crf_params_ = source.crf_params_.reshape({source.num_cameras_, CRF_PARAM_COUNT})
                          .index_select(0, camera_indices)
                          .reshape({num_cameras_ * CRF_PARAM_COUNT})
                          .contiguous();

        exposure_exp_avg_.zero_();
        exposure_exp_avg_sq_.zero_();
        exposure_grad_.zero_();
        vignetting_exp_avg_.zero_();
        vignetting_exp_avg_sq_.zero_();
        vignetting_grad_.zero_();
        color_exp_avg_.zero_();
        color_exp_avg_sq_.zero_();
        color_grad_.zero_();
        crf_exp_avg_.zero_();
        crf_exp_avg_sq_.zero_();
        crf_grad_.zero_();
        if (exposure_steps_.is_valid()) {
            exposure_steps_.zero_();
        }
        if (color_steps_.is_valid()) {
            color_steps_.zero_();
        }
        exposure_warm_started_ = lfs::core::Tensor::ones(
            {static_cast<size_t>(num_frames_)}, lfs::core::Device::CUDA, lfs::core::DataType::Int32);
        warm_start_attempts_.assign(static_cast<size_t>(num_frames_), 255);
        step_ = 0;
        vignetting_update_count_ = 0;
        current_lr_ = config_.warmup_steps > 0 ? initial_lr_ * config_.warmup_start_factor : initial_lr_;

        return {};
    }

    void PPISP::serialize(std::ostream& os) const {
        os.write(reinterpret_cast<const char*>(&CHECKPOINT_MAGIC), sizeof(CHECKPOINT_MAGIC));
        os.write(reinterpret_cast<const char*>(&CHECKPOINT_VERSION), sizeof(CHECKPOINT_VERSION));

        os.write(reinterpret_cast<const char*>(&num_cameras_), sizeof(num_cameras_));
        os.write(reinterpret_cast<const char*>(&num_frames_), sizeof(num_frames_));
        serialize_config(os, config_);
        os.write(reinterpret_cast<const char*>(&step_), sizeof(step_));
        os.write(reinterpret_cast<const char*>(&current_lr_), sizeof(current_lr_));
        os.write(reinterpret_cast<const char*>(&initial_lr_), sizeof(initial_lr_));
        os.write(reinterpret_cast<const char*>(&total_iterations_), sizeof(total_iterations_));

        os << exposure_params_ << exposure_exp_avg_ << exposure_exp_avg_sq_;
        os << vignetting_params_ << vignetting_exp_avg_ << vignetting_exp_avg_sq_;
        os << color_params_ << color_exp_avg_ << color_exp_avg_sq_;
        os << crf_params_ << crf_exp_avg_ << crf_exp_avg_sq_;

        serialize_int_map(os, camera_id_to_idx_);
        serialize_int_map(os, uid_to_frame_idx_);
        serialize_int_map(os, uid_to_camera_id_);

        const uint8_t has_exif = exif_exposure_mean_.has_value() ? 1 : 0;
        os.write(reinterpret_cast<const char*>(&has_exif), sizeof(has_exif));
        if (has_exif) {
            const float mean = *exif_exposure_mean_;
            os.write(reinterpret_cast<const char*>(&mean), sizeof(mean));
        }
    }

    bool PPISP::has_sparse_step_state() const noexcept {
        return finalized_ && config_.sparse_frame_adam &&
               exposure_steps_.is_valid() && color_steps_.is_valid() &&
               exposure_steps_.numel() == static_cast<size_t>(num_frames_) &&
               color_steps_.numel() == static_cast<size_t>(num_frames_) * 8;
    }

    void PPISP::serialize_sparse_steps(std::ostream& os) const {
        os.write(reinterpret_cast<const char*>(&SPARSE_STEPS_MAGIC), sizeof(SPARSE_STEPS_MAGIC));
        os.write(reinterpret_cast<const char*>(&SPARSE_STEPS_VERSION), sizeof(SPARSE_STEPS_VERSION));
        os << exposure_steps_ << color_steps_;
    }

    void PPISP::deserialize_sparse_steps(std::istream& is) {
        uint32_t magic = 0;
        uint32_t version = 0;
        lfs::core::serialization_detail::read_exact(is, &magic, sizeof(magic), "PPISP sparse steps magic");
        lfs::core::serialization_detail::read_exact(is, &version, sizeof(version), "PPISP sparse steps version");
        if (magic != SPARSE_STEPS_MAGIC || version != SPARSE_STEPS_VERSION) {
            throw std::runtime_error("Unsupported PPISP sparse steps block");
        }
        lfs::core::Tensor exp_steps;
        lfs::core::Tensor col_steps;
        is >> exp_steps >> col_steps;
        const size_t exp_size = static_cast<size_t>(num_frames_);
        const size_t col_size = static_cast<size_t>(num_frames_) * 8;
        if (!exp_steps.is_valid() || exp_steps.dtype() != lfs::core::DataType::Int32 ||
            exp_steps.ndim() != 1 || exp_steps.numel() != exp_size ||
            !col_steps.is_valid() || col_steps.dtype() != lfs::core::DataType::Int32 ||
            col_steps.ndim() != 1 || col_steps.numel() != col_size) {
            throw std::runtime_error("Invalid PPISP sparse steps tensor shape or dtype");
        }
        const auto exp_cpu = exp_steps.cpu().contiguous();
        const auto col_cpu = col_steps.cpu().contiguous();
        const auto validate_steps = [](const lfs::core::Tensor& steps_cpu) {
            const auto* ptr = steps_cpu.ptr<int32_t>();
            for (size_t i = 0; i < steps_cpu.numel(); ++i) {
                if (ptr[i] < 0 || static_cast<int64_t>(ptr[i]) > kMaxOptimizerSteps)
                    throw std::runtime_error("Invalid PPISP sparse step count out of bounds");
            }
        };
        validate_steps(exp_cpu);
        validate_steps(col_cpu);
        exposure_steps_ = exp_cpu.cuda();
        color_steps_ = col_cpu.cuda();
    }

    bool PPISP::has_vignetting_step_state() const noexcept {
        return finalized_ && vignetting_update_count_ > 0;
    }

    void PPISP::serialize_vignetting_steps(std::ostream& os) const {
        os.write(reinterpret_cast<const char*>(&VIGNETTING_STEPS_MAGIC), sizeof(VIGNETTING_STEPS_MAGIC));
        os.write(reinterpret_cast<const char*>(&VIGNETTING_STEPS_VERSION), sizeof(VIGNETTING_STEPS_VERSION));
        os.write(reinterpret_cast<const char*>(&vignetting_update_count_), sizeof(vignetting_update_count_));
    }

    void PPISP::deserialize_vignetting_steps(std::istream& is) {
        uint32_t magic = 0;
        uint32_t version = 0;
        int64_t count = 0;
        lfs::core::serialization_detail::read_exact(is, &magic, sizeof(magic), "PPISP vignetting steps magic");
        lfs::core::serialization_detail::read_exact(is, &version, sizeof(version), "PPISP vignetting steps version");
        lfs::core::serialization_detail::read_exact(is, &count, sizeof(count), "PPISP vignetting steps count");
        if (magic != VIGNETTING_STEPS_MAGIC || version != VIGNETTING_STEPS_VERSION ||
            count < 0 || count > kMaxOptimizerSteps) {
            throw std::runtime_error("Unsupported or invalid PPISP vignetting steps block");
        }
        vignetting_update_count_ = count;
    }

    void PPISP::deserialize(std::istream& is) {
        uint32_t magic = 0, version = 0;
        lfs::core::serialization_detail::read_exact(is, &magic, sizeof(magic), "PPISP magic");
        lfs::core::serialization_detail::read_exact(is, &version, sizeof(version), "PPISP version");

        if (magic != CHECKPOINT_MAGIC) {
            throw std::runtime_error("Invalid PPISP checkpoint");
        }
        if (version < CHECKPOINT_MIN_VERSION || version > CHECKPOINT_VERSION) {
            config_serialization_detail::throw_unsupported_component_version(
                "PPISP", version, CHECKPOINT_MIN_VERSION, CHECKPOINT_VERSION);
        }

        int num_cameras = 0;
        int num_frames = 0;
        Config config{};
        int64_t step = 0;
        double current_lr = 0.0;
        double initial_lr = 0.0;
        int total_iterations = 0;
        lfs::core::serialization_detail::read_exact(is, &num_cameras, sizeof(num_cameras), "PPISP camera count");
        lfs::core::serialization_detail::read_exact(is, &num_frames, sizeof(num_frames), "PPISP frame count");
        config = version == CHECKPOINT_MIN_VERSION
                     ? deserialize_legacy_config(is)
                     : deserialize_config(is);
        lfs::core::serialization_detail::read_exact(is, &step, sizeof(step), "PPISP step");
        lfs::core::serialization_detail::read_exact(is, &current_lr, sizeof(current_lr), "PPISP learning rate");
        lfs::core::serialization_detail::read_exact(is, &initial_lr, sizeof(initial_lr), "PPISP initial learning rate");
        lfs::core::serialization_detail::read_exact(is, &total_iterations, sizeof(total_iterations), "PPISP iteration count");
        const std::array regularization_weights{
            config.exposure_mean,
            config.vig_center,
            config.vig_channel,
            config.vig_non_pos,
            config.color_mean,
            config.crf_channel,
        };
        if (num_cameras <= 0 || num_frames <= 0 || num_cameras > 10'000'000 || num_frames > 10'000'000 ||
            step < 0 || step > kMaxOptimizerSteps || total_iterations <= 0 ||
            !std::isfinite(current_lr) || current_lr < 0.0 ||
            !std::isfinite(initial_lr) || initial_lr < 0.0 ||
            !std::isfinite(config.lr) || config.lr < 0.0 ||
            !std::isfinite(config.beta1) || config.beta1 < 0.0 || config.beta1 >= 1.0 ||
            !std::isfinite(config.beta2) || config.beta2 < 0.0 || config.beta2 >= 1.0 ||
            !std::isfinite(config.eps) || config.eps <= 0.0 || config.warmup_steps < 0 ||
            !std::isfinite(config.warmup_start_factor) || config.warmup_start_factor < 0.0 ||
            !std::isfinite(config.final_lr_factor) || config.final_lr_factor <= 0.0 ||
            !std::isfinite(config.exposure_lr_scale) || config.exposure_lr_scale < 0.0 ||
            !std::isfinite(config.color_lr_scale) || config.color_lr_scale < 0.0 ||
            std::ranges::any_of(regularization_weights, [](const float weight) { return !std::isfinite(weight) || weight < 0.0f; })) {
            throw std::runtime_error("Invalid PPISP checkpoint state");
        }

        const size_t exposure_size = static_cast<size_t>(num_frames);
        const size_t vig_size = static_cast<size_t>(num_cameras) * 3 * 5;
        const size_t color_size = static_cast<size_t>(num_frames) * 8;
        const size_t crf_size = static_cast<size_t>(num_cameras) * 3 * 4;
        lfs::core::Tensor exposure_params, exposure_exp_avg, exposure_exp_avg_sq;
        lfs::core::Tensor vignetting_params, vignetting_exp_avg, vignetting_exp_avg_sq;
        lfs::core::Tensor color_params, color_exp_avg, color_exp_avg_sq;
        lfs::core::Tensor crf_params, crf_exp_avg, crf_exp_avg_sq;
        is >> exposure_params >> exposure_exp_avg >> exposure_exp_avg_sq;
        is >> vignetting_params >> vignetting_exp_avg >> vignetting_exp_avg_sq;
        is >> color_params >> color_exp_avg >> color_exp_avg_sq;
        is >> crf_params >> crf_exp_avg >> crf_exp_avg_sq;

        const auto require_vector = [](const lfs::core::Tensor& tensor,
                                       const size_t size,
                                       const std::string_view name) {
            if (!tensor.is_valid() || tensor.dtype() != lfs::core::DataType::Float32 ||
                tensor.ndim() != 1 || tensor.numel() != size) {
                throw std::runtime_error("Invalid PPISP checkpoint tensor: " + std::string(name));
            }
        };
        require_vector(exposure_params, exposure_size, "exposure params");
        require_vector(exposure_exp_avg, exposure_size, "exposure exp_avg");
        require_vector(exposure_exp_avg_sq, exposure_size, "exposure exp_avg_sq");
        require_vector(vignetting_params, vig_size, "vignetting params");
        require_vector(vignetting_exp_avg, vig_size, "vignetting exp_avg");
        require_vector(vignetting_exp_avg_sq, vig_size, "vignetting exp_avg_sq");
        require_vector(color_params, color_size, "color params");
        require_vector(color_exp_avg, color_size, "color exp_avg");
        require_vector(color_exp_avg_sq, color_size, "color exp_avg_sq");
        require_vector(crf_params, crf_size, "crf params");
        require_vector(crf_exp_avg, crf_size, "crf exp_avg");
        require_vector(crf_exp_avg_sq, crf_size, "crf exp_avg_sq");

        const auto require_finite = [](lfs::core::Tensor& tensor, const std::string_view name) {
            try {
                tensor.assert_finite();
            } catch (const lfs::core::TensorError&) {
                throw std::runtime_error("Invalid PPISP checkpoint tensor values: " + std::string(name));
            }
        };
        require_finite(exposure_params, "exposure params");
        require_finite(exposure_exp_avg, "exposure exp_avg");
        require_finite(exposure_exp_avg_sq, "exposure exp_avg_sq");
        require_finite(vignetting_params, "vignetting params");
        require_finite(vignetting_exp_avg, "vignetting exp_avg");
        require_finite(vignetting_exp_avg_sq, "vignetting exp_avg_sq");
        require_finite(color_params, "color params");
        require_finite(color_exp_avg, "color exp_avg");
        require_finite(color_exp_avg_sq, "color exp_avg_sq");
        require_finite(crf_params, "crf params");
        require_finite(crf_exp_avg, "crf exp_avg");
        require_finite(crf_exp_avg_sq, "crf exp_avg_sq");

        auto camera_id_to_idx = deserialize_int_map(is, static_cast<uint32_t>(num_cameras), "PPISP camera map");
        auto uid_to_frame_idx = deserialize_int_map(is, static_cast<uint32_t>(num_frames), "PPISP frame map");
        auto uid_to_camera_id = deserialize_int_map(is, static_cast<uint32_t>(num_frames), "PPISP frame-camera map");
        std::optional<float> exif_mean;
        if (version >= 4) {
            uint8_t has_exif = 0;
            lfs::core::serialization_detail::read_exact(is, &has_exif, sizeof(has_exif), "PPISP exif mean flag");
            if (has_exif) {
                float mean = 0.0f;
                lfs::core::serialization_detail::read_exact(is, &mean, sizeof(mean), "PPISP exif mean");
                if (std::isfinite(mean)) {
                    exif_mean = mean;
                }
            }
        }
        const int32_t fallback_step = static_cast<int32_t>(std::min<int64_t>(step, 1'000'000));
        lfs::core::Tensor exposure_steps = lfs::core::Tensor::full(
            {exposure_size}, static_cast<float>(fallback_step),
            lfs::core::Device::CUDA, lfs::core::DataType::Int32);
        lfs::core::Tensor color_steps = lfs::core::Tensor::full(
            {color_size}, static_cast<float>(fallback_step),
            lfs::core::Device::CUDA, lfs::core::DataType::Int32);
        if (camera_id_to_idx.size() != static_cast<size_t>(num_cameras) ||
            uid_to_frame_idx.size() != static_cast<size_t>(num_frames) ||
            uid_to_camera_id.size() != static_cast<size_t>(num_frames)) {
            throw std::runtime_error("Invalid PPISP checkpoint map cardinality");
        }
        std::vector<bool> seen_cameras(static_cast<size_t>(num_cameras));
        for (const auto& [_, index] : camera_id_to_idx) {
            if (index < 0 || index >= num_cameras || seen_cameras[static_cast<size_t>(index)])
                throw std::runtime_error("Invalid PPISP checkpoint camera map");
            seen_cameras[static_cast<size_t>(index)] = true;
        }
        std::vector<bool> seen_frames(static_cast<size_t>(num_frames));
        for (const auto& [uid, index] : uid_to_frame_idx) {
            if (index < 0 || index >= num_frames || seen_frames[static_cast<size_t>(index)] ||
                !uid_to_camera_id.contains(uid) || !camera_id_to_idx.contains(uid_to_camera_id.at(uid))) {
                throw std::runtime_error("Invalid PPISP checkpoint frame map");
            }
            seen_frames[static_cast<size_t>(index)] = true;
        }

        const auto vig_sq_cpu = vignetting_exp_avg_sq.device() == lfs::core::Device::CPU
                                    ? vignetting_exp_avg_sq.contiguous()
                                    : vignetting_exp_avg_sq.cpu().contiguous();
        const float* vig_sq_ptr = vig_sq_cpu.ptr<float>();
        const bool has_vig_moments = std::any_of(
            vig_sq_ptr, vig_sq_ptr + vig_size, [](const float v) { return v > 0.0f; });

        exposure_params = exposure_params.cuda();
        exposure_exp_avg = exposure_exp_avg.cuda();
        exposure_exp_avg_sq = exposure_exp_avg_sq.cuda();
        vignetting_params = vignetting_params.cuda();
        vignetting_exp_avg = vignetting_exp_avg.cuda();
        vignetting_exp_avg_sq = vignetting_exp_avg_sq.cuda();
        color_params = color_params.cuda();
        color_exp_avg = color_exp_avg.cuda();
        color_exp_avg_sq = color_exp_avg_sq.cuda();
        crf_params = crf_params.cuda();
        crf_exp_avg = crf_exp_avg.cuda();
        crf_exp_avg_sq = crf_exp_avg_sq.cuda();

        auto exposure_grad = lfs::core::Tensor::zeros({exposure_size}, lfs::core::Device::CUDA);
        auto vignetting_grad = lfs::core::Tensor::zeros({vig_size}, lfs::core::Device::CUDA);
        auto color_grad = lfs::core::Tensor::zeros({color_size}, lfs::core::Device::CUDA);
        auto crf_grad = lfs::core::Tensor::zeros({crf_size}, lfs::core::Device::CUDA);
        auto ctrl_bwd_exposure = lfs::core::Tensor::zeros({1}, lfs::core::Device::CUDA);
        auto ctrl_bwd_color = lfs::core::Tensor::zeros({8}, lfs::core::Device::CUDA);
        auto ctrl_bwd_vignetting = lfs::core::Tensor::zeros({vig_size}, lfs::core::Device::CUDA);
        auto ctrl_bwd_crf = lfs::core::Tensor::zeros({crf_size}, lfs::core::Device::CUDA);
        auto ctrl_bwd_output = lfs::core::Tensor::empty({9}, lfs::core::Device::CUDA);
        auto vig_reg_loss = lfs::core::Tensor::zeros({1}, lfs::core::Device::CUDA);
        auto exposure_warm_started = lfs::core::Tensor::ones(
            {exposure_size}, lfs::core::Device::CUDA, lfs::core::DataType::Int32);

        num_cameras_ = num_cameras;
        num_frames_ = num_frames;
        config_ = config;
        step_ = step;
        current_lr_ = current_lr;
        initial_lr_ = initial_lr;
        total_iterations_ = total_iterations;
        vignetting_update_count_ = has_vig_moments ? std::max<int64_t>(1, step_ - vignetting_start_step()) : 0;
        exposure_params_ = std::move(exposure_params);
        exposure_exp_avg_ = std::move(exposure_exp_avg);
        exposure_exp_avg_sq_ = std::move(exposure_exp_avg_sq);
        vignetting_params_ = std::move(vignetting_params);
        vignetting_exp_avg_ = std::move(vignetting_exp_avg);
        vignetting_exp_avg_sq_ = std::move(vignetting_exp_avg_sq);
        color_params_ = std::move(color_params);
        color_exp_avg_ = std::move(color_exp_avg);
        color_exp_avg_sq_ = std::move(color_exp_avg_sq);
        crf_params_ = std::move(crf_params);
        crf_exp_avg_ = std::move(crf_exp_avg);
        crf_exp_avg_sq_ = std::move(crf_exp_avg_sq);
        camera_id_to_idx_ = std::move(camera_id_to_idx);
        uid_to_frame_idx_ = std::move(uid_to_frame_idx);
        uid_to_camera_id_ = std::move(uid_to_camera_id);
        exif_exposure_mean_ = exif_mean;
        exposure_grad_ = std::move(exposure_grad);
        vignetting_grad_ = std::move(vignetting_grad);
        color_grad_ = std::move(color_grad);
        crf_grad_ = std::move(crf_grad);
        ctrl_bwd_exposure_ = std::move(ctrl_bwd_exposure);
        ctrl_bwd_color_ = std::move(ctrl_bwd_color);
        ctrl_bwd_vignetting_ = std::move(ctrl_bwd_vignetting);
        ctrl_bwd_crf_ = std::move(ctrl_bwd_crf);
        ctrl_bwd_output_ = std::move(ctrl_bwd_output);
        vig_reg_loss_ = std::move(vig_reg_loss);
        exposure_steps_ = std::move(exposure_steps);
        color_steps_ = std::move(color_steps);
        exposure_warm_started_ = std::move(exposure_warm_started);
        warm_start_attempts_.assign(exposure_size, 255);
        ctrl_bwd_rgb_h_ = 0;
        ctrl_bwd_rgb_w_ = 0;

        init_runtime_tensors();
        finalized_ = true;
    }

    void PPISP::adopt_checkpoint_state(PPISP& loaded) noexcept {
        std::swap(exposure_params_, loaded.exposure_params_);
        std::swap(exposure_exp_avg_, loaded.exposure_exp_avg_);
        std::swap(exposure_exp_avg_sq_, loaded.exposure_exp_avg_sq_);
        std::swap(exposure_grad_, loaded.exposure_grad_);
        std::swap(vignetting_params_, loaded.vignetting_params_);
        std::swap(vignetting_exp_avg_, loaded.vignetting_exp_avg_);
        std::swap(vignetting_exp_avg_sq_, loaded.vignetting_exp_avg_sq_);
        std::swap(vignetting_grad_, loaded.vignetting_grad_);
        std::swap(color_params_, loaded.color_params_);
        std::swap(color_exp_avg_, loaded.color_exp_avg_);
        std::swap(color_exp_avg_sq_, loaded.color_exp_avg_sq_);
        std::swap(color_grad_, loaded.color_grad_);
        std::swap(crf_params_, loaded.crf_params_);
        std::swap(crf_exp_avg_, loaded.crf_exp_avg_);
        std::swap(crf_exp_avg_sq_, loaded.crf_exp_avg_sq_);
        std::swap(crf_grad_, loaded.crf_grad_);
        std::swap(override_exposure_, loaded.override_exposure_);
        std::swap(override_color_, loaded.override_color_);
        std::swap(identity_color_, loaded.identity_color_);
        std::swap(color_pinv_block_diag_, loaded.color_pinv_block_diag_);
        std::swap(ctrl_bwd_exposure_, loaded.ctrl_bwd_exposure_);
        std::swap(ctrl_bwd_color_, loaded.ctrl_bwd_color_);
        std::swap(ctrl_bwd_vignetting_, loaded.ctrl_bwd_vignetting_);
        std::swap(ctrl_bwd_crf_, loaded.ctrl_bwd_crf_);
        std::swap(ctrl_bwd_rgb_, loaded.ctrl_bwd_rgb_);
        std::swap(ctrl_bwd_output_, loaded.ctrl_bwd_output_);
        std::swap(ctrl_bwd_rgb_h_, loaded.ctrl_bwd_rgb_h_);
        std::swap(ctrl_bwd_rgb_w_, loaded.ctrl_bwd_rgb_w_);
        std::swap(vig_reg_loss_, loaded.vig_reg_loss_);
        std::swap(exposure_steps_, loaded.exposure_steps_);
        std::swap(color_steps_, loaded.color_steps_);
        std::swap(exposure_warm_started_, loaded.exposure_warm_started_);
        warm_start_attempts_.swap(loaded.warm_start_attempts_);
        std::swap(config_, loaded.config_);
        std::swap(step_, loaded.step_);
        std::swap(vignetting_update_count_, loaded.vignetting_update_count_);
        std::swap(current_lr_, loaded.current_lr_);
        std::swap(initial_lr_, loaded.initial_lr_);
        std::swap(total_iterations_, loaded.total_iterations_);
        std::swap(num_cameras_, loaded.num_cameras_);
        std::swap(num_frames_, loaded.num_frames_);
        camera_id_to_idx_.swap(loaded.camera_id_to_idx_);
        uid_to_frame_idx_.swap(loaded.uid_to_frame_idx_);
        uid_to_camera_id_.swap(loaded.uid_to_camera_id_);
        std::swap(finalized_, loaded.finalized_);
        std::swap(exif_exposure_mean_, loaded.exif_exposure_mean_);
    }

    void PPISP::serialize_inference(std::ostream& os) const {
        constexpr uint32_t INFERENCE_MAGIC = 0x4C465049; // "LFPI" - PPISP Inference
        constexpr uint32_t INFERENCE_VERSION = 1;

        os.write(reinterpret_cast<const char*>(&INFERENCE_MAGIC), sizeof(INFERENCE_MAGIC));
        os.write(reinterpret_cast<const char*>(&INFERENCE_VERSION), sizeof(INFERENCE_VERSION));

        os.write(reinterpret_cast<const char*>(&num_cameras_), sizeof(num_cameras_));
        os.write(reinterpret_cast<const char*>(&num_frames_), sizeof(num_frames_));

        os << exposure_params_;
        os << vignetting_params_;
        os << color_params_;
        os << crf_params_;
    }

    void PPISP::deserialize_inference(std::istream& is) {
        constexpr uint32_t INFERENCE_MAGIC = 0x4C465049;
        constexpr uint32_t INFERENCE_VERSION = 1;

        uint32_t magic, version;
        is.read(reinterpret_cast<char*>(&magic), sizeof(magic));
        is.read(reinterpret_cast<char*>(&version), sizeof(version));

        if (magic != INFERENCE_MAGIC) {
            throw std::runtime_error("Invalid PPISP inference file");
        }
        if (version != INFERENCE_VERSION) {
            throw std::runtime_error("Unsupported PPISP inference version");
        }

        is.read(reinterpret_cast<char*>(&num_cameras_), sizeof(num_cameras_));
        is.read(reinterpret_cast<char*>(&num_frames_), sizeof(num_frames_));

        is >> exposure_params_;
        is >> vignetting_params_;
        is >> color_params_;
        is >> crf_params_;

        exposure_params_ = exposure_params_.cuda();
        vignetting_params_ = vignetting_params_.cuda();
        color_params_ = color_params_.cuda();
        crf_params_ = crf_params_.cuda();

        camera_id_to_idx_.clear();
        uid_to_frame_idx_.clear();
        uid_to_camera_id_.clear();
        for (int i = 0; i < num_cameras_; ++i) {
            camera_id_to_idx_[i] = i;
        }
        for (int i = 0; i < num_frames_; ++i) {
            uid_to_frame_idx_[i] = i;
            uid_to_camera_id_[i] = 0;
        }
        init_runtime_tensors();
        if (!vig_reg_loss_.is_valid()) {
            vig_reg_loss_ = lfs::core::Tensor::zeros({1}, lfs::core::Device::CUDA);
        }
        exposure_steps_ = lfs::core::Tensor::zeros(
            {static_cast<size_t>(num_frames_)}, lfs::core::Device::CUDA, lfs::core::DataType::Int32);
        color_steps_ = lfs::core::Tensor::zeros(
            {static_cast<size_t>(num_frames_) * 8}, lfs::core::Device::CUDA, lfs::core::DataType::Int32);
        exposure_warm_started_ = lfs::core::Tensor::ones(
            {static_cast<size_t>(num_frames_)}, lfs::core::Device::CUDA, lfs::core::DataType::Int32);
        warm_start_attempts_.assign(static_cast<size_t>(num_frames_), 255);
        finalized_ = true;
    }

    ResolvedFisheyeDimensions resolve_fisheye_training_dimensions(
        const lfs::core::Camera& cam, const int resize_factor, const int max_width) {
        const bool valid_resize_factor =
            resize_factor == -1 || resize_factor == 1 ||
            resize_factor == 2 || resize_factor == 4 || resize_factor == 8;
        if (!valid_resize_factor || max_width < 0)
            return {cam.image_width(), cam.image_height(), false};

        const auto source = cam.source_state();
        if (source.undistort_prepared)
            return {cam.image_width(), cam.image_height(), false};

        int src_w = 0;
        int src_h = 0;
        if (source.source_image_width > 0 && source.source_image_height > 0) {
            src_w = source.source_image_width;
            src_h = source.source_image_height;
        } else if (source.has_image && !source.image_path.empty()) {
            try {
                const auto [w, h, channels] = lfs::core::get_image_info(source.image_path);
                if (w > 0 && h > 0) {
                    src_w = w;
                    src_h = h;
                }
            } catch (const std::exception&) {
                // LFS-CENSUS-OK(empty-catch): Leave dimensions uncertain to trigger conservative rectangular bounds.
            }
        } else if (source.camera_width > 0 && source.camera_height > 0) {
            src_w = source.camera_width;
            src_h = source.camera_height;
        }

        if (src_w <= 0 || src_h <= 0)
            return {cam.image_width(), cam.image_height(), false};

        const auto [target_w, target_h] =
            lfs::core::resized_image_dimensions(src_w, src_h, resize_factor, max_width);
        if (target_w <= 0 || target_h <= 0)
            return {cam.image_width(), cam.image_height(), false};
        if (cam.image_size_loaded() &&
            (cam.image_width() != target_w || cam.image_height() != target_h)) {
            return {target_w, target_h, false};
        }
        return {target_w, target_h, true};
    }

    float measure_mask_aperture_bound_r2(const lfs::core::Tensor& mask,
                                         const int cam_w, const int cam_h,
                                         const bool invert_mask,
                                         const float active_threshold,
                                         const bool assume_resized) {
        if (cam_w <= 0 || cam_h <= 0)
            return PPISP::kVignettingBoundR2;
        const float min_dim = static_cast<float>(std::min(cam_w, cam_h));
        const float max_dim = static_cast<float>(std::max(cam_w, cam_h));
        const float aspect = min_dim / max_dim;
        const float rect_r2 = 0.25f * (1.0f + aspect * aspect);
        if (!mask.is_valid() || mask.numel() == 0)
            return rect_r2;

        lfs::core::Tensor cpu = (mask.device() == lfs::core::Device::CPU) ? mask : mask.cpu();
        if (!cpu.is_contiguous())
            cpu = cpu.contiguous();

        int mh = 0, mw = 0, channels = 1;
        bool channels_first = false;
        if (cpu.ndim() == 2) {
            mh = static_cast<int>(cpu.shape()[0]);
            mw = static_cast<int>(cpu.shape()[1]);
        } else if (cpu.ndim() == 3) {
            if (cpu.shape()[0] == 1 || cpu.shape()[0] == 3 || cpu.shape()[0] == 4) {
                channels_first = true;
                channels = static_cast<int>(cpu.shape()[0]);
                mh = static_cast<int>(cpu.shape()[1]);
                mw = static_cast<int>(cpu.shape()[2]);
            } else if (cpu.shape()[2] == 1 || cpu.shape()[2] == 3 || cpu.shape()[2] == 4) {
                mh = static_cast<int>(cpu.shape()[0]);
                mw = static_cast<int>(cpu.shape()[1]);
                channels = static_cast<int>(cpu.shape()[2]);
            } else {
                return rect_r2;
            }
        } else {
            return rect_r2;
        }
        if (mw <= 0 || mh <= 0)
            return rect_r2;

        const size_t plane = static_cast<size_t>(mh) * static_cast<size_t>(mw);
        const auto dtype = cpu.dtype();
        const uint8_t* u8_ptr = (dtype == lfs::core::DataType::UInt8) ? cpu.ptr<uint8_t>() : nullptr;
        const float* f32_ptr = (dtype == lfs::core::DataType::Float32) ? cpu.ptr<float>() : nullptr;
        const bool* b_ptr = (dtype == lfs::core::DataType::Bool) ? cpu.ptr<bool>() : nullptr;
        if (!u8_ptr && !f32_ptr && !b_ptr)
            return rect_r2;

        // Conservatively classify a pixel as active if any channel is non-masked.
        // When the mask will be Lanczos-resized to (cam_w, cam_h) during training, Lanczos
        // overshoot can lift sub-threshold nonzero weights above the threshold, so treat ANY
        // nonzero weight as active and pad by Lanczos-2 support (2 output pixels).
        const bool will_resize = assume_resized || (mw != cam_w || mh != cam_h);
        const float thresh = will_resize ? 0.0f : std::clamp(active_threshold, 0.0f, 1.0f);
        const auto is_active = [&](const int y, const int x) -> bool {
            const size_t pix = static_cast<size_t>(y) * static_cast<size_t>(mw) + static_cast<size_t>(x);
            for (int c = 0; c < channels; ++c) {
                const size_t idx = channels_first
                                       ? (static_cast<size_t>(c) * plane + pix)
                                       : (pix * static_cast<size_t>(channels) + static_cast<size_t>(c));
                if (u8_ptr) {
                    const float raw = static_cast<float>(u8_ptr[idx]) * (1.0f / 255.0f);
                    const float val = invert_mask ? (1.0f - raw) : raw;
                    const bool active = thresh > 0.0f
                                            ? (val >= thresh - 1e-6f)
                                            : (invert_mask ? (u8_ptr[idx] < 255u) : (u8_ptr[idx] > 0u));
                    if (active)
                        return true;
                } else if (f32_ptr) {
                    const float v = f32_ptr[idx];
                    if (!std::isfinite(v))
                        return true;
                    const float val = invert_mask ? (1.0f - v) : v;
                    const bool active = thresh > 0.0f ? (val >= thresh - 1e-6f) : (val > 0.0f);
                    if (active)
                        return true;
                } else if (b_ptr) {
                    const bool active = invert_mask ? !b_ptr[idx] : b_ptr[idx];
                    if (active)
                        return true;
                }
            }
            return false;
        };

        const float sx = static_cast<float>(cam_w) / max_dim;
        const float sy = static_cast<float>(cam_h) / max_dim;
        const float inv_mw = 1.0f / static_cast<float>(mw);
        const float inv_mh = 1.0f / static_cast<float>(mh);
        const float pad_denom_x = static_cast<float>(std::max(1, std::min(cam_w, mw)));
        const float pad_denom_y = static_cast<float>(std::max(1, std::min(cam_h, mh)));
        const float pad_x = will_resize ? (0.5f * inv_mw + 2.0f / pad_denom_x) : (0.5f * inv_mw);
        const float pad_y = will_resize ? (0.5f * inv_mh + 2.0f / pad_denom_y) : (0.5f * inv_mh);

        float max_r2 = 0.0f;
        for (int y = 0; y < mh; ++y) {
            int x_lo = 0;
            while (x_lo < mw && !is_active(y, x_lo))
                ++x_lo;
            if (x_lo >= mw)
                continue;
            int x_hi = mw - 1;
            while (x_hi > x_lo && !is_active(y, x_hi))
                --x_hi;
            const float dy = (std::abs((static_cast<float>(y) + 0.5f) * inv_mh - 0.5f) + pad_y) * sy;
            const float dy2 = dy * dy;
            for (const int x : {x_lo, x_hi}) {
                const float dx = (std::abs((static_cast<float>(x) + 0.5f) * inv_mw - 0.5f) + pad_x) * sx;
                max_r2 = std::max(max_r2, dx * dx + dy2);
            }
        }
        if (!(max_r2 > 0.0f) || !std::isfinite(max_r2))
            return rect_r2;
        return std::min(rect_r2, max_r2);
    }

    float compute_fisheye_aperture_bound_r2(const std::vector<const lfs::core::Camera*>& cams,
                                            const FisheyeMaskAperturePolicy& mask_policy,
                                            const int resize_factor, const int max_width) {
        // Only probe disk mask files when every camera shares a small set of masks (e.g. static
        // lens masks); otherwise use conservative rectangular corner bounds without startup I/O.
        constexpr size_t kMaxMeasuredMaskFiles = 64;
        std::unordered_set<std::string> unique_mask_files;
        bool can_probe_disk_masks = mask_policy.shrinks_aperture;
        if (can_probe_disk_masks) {
            for (const auto* cam : cams) {
                if (!cam || cam->has_in_memory_mask())
                    continue;
                for (const auto& path : cam->all_mask_paths()) {
                    unique_mask_files.insert(lfs::core::path_to_utf8(path));
                    if (unique_mask_files.size() > kMaxMeasuredMaskFiles) {
                        can_probe_disk_masks = false;
                        break;
                    }
                }
                if (!can_probe_disk_masks)
                    break;
            }
        }

        const auto mask_will_resize = [&](const int mw, const int mh) -> bool {
            if (mw <= 0 || mh <= 0)
                return false;
            const auto [rw, rh] = lfs::core::resized_image_dimensions(mw, mh, resize_factor, max_width);
            return rw != mw || rh != mh;
        };
        const auto tensor_mask_dims = [](const lfs::core::Tensor& t) -> std::pair<int, int> {
            if (!t.is_valid() || t.numel() == 0)
                return {0, 0};
            if (t.ndim() == 2)
                return {static_cast<int>(t.shape()[1]), static_cast<int>(t.shape()[0])};
            if (t.ndim() == 3) {
                if (t.shape()[0] == 1 || t.shape()[0] == 3 || t.shape()[0] == 4)
                    return {static_cast<int>(t.shape()[2]), static_cast<int>(t.shape()[1])};
                if (t.shape()[2] == 1 || t.shape()[2] == 3 || t.shape()[2] == 4)
                    return {static_cast<int>(t.shape()[1]), static_cast<int>(t.shape()[0])};
            }
            return {0, 0};
        };

        std::unordered_map<std::string, float> measured_file_r2;
        float max_bound_r2 = 0.25f;
        for (const auto* cam : cams) {
            if (!cam)
                continue;
            const auto dims = resolve_fisheye_training_dimensions(*cam, resize_factor, max_width);
            if (!dims.certain || dims.width <= 0 || dims.height <= 0) {
                // Training dimensions are uncertain (e.g. unprobed/missing image or unsupported
                // resize factor): fall back conservatively to the full square rectangular bound.
                max_bound_r2 = std::max(max_bound_r2, 0.50f);
                continue;
            }
            const int w = dims.width;
            const int h = dims.height;
            const float min_dim = static_cast<float>(std::min(w, h));
            const float max_dim = static_cast<float>(std::max(w, h));
            const float aspect = min_dim / max_dim;
            const float rect_r2 = 0.25f * (1.0f + aspect * aspect);
            float cam_r2 = rect_r2;

            if (mask_policy.shrinks_aperture && cam->has_mask()) {
                const auto probe_disk_mask_r2 = [&](const std::vector<std::filesystem::path>& paths) -> float {
                    if (paths.empty())
                        return rect_r2;
                    std::string key;
                    for (size_t pi = 0; pi < paths.size(); ++pi) {
                        if (pi > 0)
                            key += ';';
                        key += lfs::core::path_to_utf8(paths[pi]);
                    }
                    key += "|" + std::to_string(w) + "x" + std::to_string(h) +
                           "|" + std::to_string(resize_factor) + "|" + std::to_string(max_width);
                    if (const auto it = measured_file_r2.find(key); it != measured_file_r2.end())
                        return it->second;

                    float probed_r2 = rect_r2;
                    try {
                        lfs::core::Tensor combined_mask;
                        int mw = 0, mh = 0;
                        const auto pixel_luma = [](const unsigned char* raw, const size_t idx, const int mc) -> uint8_t {
                            const size_t base = idx * static_cast<size_t>(mc);
                            if (mc >= 3) {
                                // Match cache_image_loader.cpp BT.601 integer grayscale conversion.
                                return static_cast<uint8_t>(
                                    (77 * static_cast<int>(raw[base]) + 150 * static_cast<int>(raw[base + 1]) +
                                     29 * static_cast<int>(raw[base + 2])) >>
                                    8);
                            }
                            return raw[base];
                        };
                        for (const auto& path : paths) {
                            auto [raw, cw, ch, mc] = lfs::core::load_image(path);
                            const std::unique_ptr<unsigned char, decltype(&lfs::core::free_image)> guard(
                                raw, lfs::core::free_image);
                            if (!raw || cw <= 0 || ch <= 0 || (mc != 1 && mc != 3 && mc != 4)) {
                                combined_mask = lfs::core::Tensor{};
                                break;
                            }
                            if (!combined_mask.is_valid()) {
                                mw = cw;
                                mh = ch;
                                combined_mask = lfs::core::Tensor::empty(
                                    {static_cast<size_t>(mh), static_cast<size_t>(mw), 1},
                                    lfs::core::Device::CPU, lfs::core::DataType::UInt8);
                                uint8_t* dst = combined_mask.ptr<uint8_t>();
                                const size_t n = static_cast<size_t>(mw) * static_cast<size_t>(mh);
                                for (size_t idx = 0; idx < n; ++idx)
                                    dst[idx] = pixel_luma(raw, idx, mc);
                            } else if (cw == mw && ch == mh) {
                                uint8_t* dst = combined_mask.ptr<uint8_t>();
                                const size_t n = static_cast<size_t>(mw) * static_cast<size_t>(mh);
                                for (size_t idx = 0; idx < n; ++idx) {
                                    const uint8_t v = pixel_luma(raw, idx, mc);
                                    dst[idx] = mask_policy.invert ? std::max(dst[idx], v) : std::min(dst[idx], v);
                                }
                            } else {
                                auto single_t = lfs::core::Tensor::empty(
                                    {static_cast<size_t>(ch), static_cast<size_t>(cw), 1},
                                    lfs::core::Device::CPU, lfs::core::DataType::UInt8);
                                uint8_t* sdst = single_t.ptr<uint8_t>();
                                const size_t n = static_cast<size_t>(cw) * static_cast<size_t>(ch);
                                for (size_t idx = 0; idx < n; ++idx)
                                    sdst[idx] = pixel_luma(raw, idx, mc);
                                probed_r2 = std::min(
                                    probed_r2,
                                    measure_mask_aperture_bound_r2(
                                        single_t, w, h, mask_policy.invert, mask_policy.active_threshold,
                                        mask_will_resize(cw, ch)));
                            }
                        }
                        if (combined_mask.is_valid()) {
                            probed_r2 = std::min(
                                probed_r2,
                                measure_mask_aperture_bound_r2(
                                    combined_mask, w, h, mask_policy.invert, mask_policy.active_threshold,
                                    mask_will_resize(mw, mh)));
                        }
                    } catch (const std::exception&) {
                        // LFS-CENSUS-OK(empty-catch): Fall back conservatively to rectangular bounds.
                    }
                    measured_file_r2.emplace(key, probed_r2);
                    return probed_r2;
                };

                if (cam->has_in_memory_mask()) {
                    const auto raw_mask = cam->raw_mask_tensor();
                    const auto [mw, mh] = tensor_mask_dims(raw_mask);
                    cam_r2 = measure_mask_aperture_bound_r2(
                        raw_mask, w, h, mask_policy.invert, mask_policy.active_threshold,
                        mask_will_resize(mw, mh));
                    if (can_probe_disk_masks) {
                        if (const auto extras = cam->extra_mask_paths(); !extras.empty())
                            cam_r2 = std::min(cam_r2, probe_disk_mask_r2(extras));
                    }
                } else if (can_probe_disk_masks) {
                    cam_r2 = probe_disk_mask_r2(cam->all_mask_paths());
                }
            }
            max_bound_r2 = std::max(max_bound_r2, cam_r2);
        }
        return max_bound_r2;
    }

} // namespace lfs::training
