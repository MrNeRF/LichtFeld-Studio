/* SPDX-FileCopyrightText: 2025 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "core/checkpoint_format.hpp"
#include "core/logger.hpp"
#include "core/native_fs.hpp"
#include "core/path_utils.hpp"
#include "tensor/internal/tensor_serialization.hpp"
#include <cmath>
#include <cstring>
#include <fstream>
#include <nlohmann/json.hpp>
#include <stdexcept>
#include <utility>

namespace lfs::core {

    static TemporalSplatRow decode_v5_temporal_row(const void* packed) {
        const auto* bytes = static_cast<const unsigned char*>(packed);
        TemporalSplatRow row;
        std::memcpy(row.data() + 3, bytes, 27 * sizeof(double));
        std::memcpy(row.data(), bytes + 27 * sizeof(double), 2 * sizeof(double));
        row[2] = bytes[29 * sizeof(double)];
        return row;
    }

    void read_temporal_checkpoint_block(std::istream& stream, size_t count, uint32_t version,
                                        const std::function<void(size_t, std::span<const TemporalSplatRow>)>& consume) {
        const bool legacy = version == CHECKPOINT_VERSION_HAS_TEMPORAL_MOTION;
        if (!legacy && version != CHECKPOINT_VERSION_PORTABLE_TEMPORAL_ROWS)
            throw std::runtime_error("Unsupported temporal checkpoint version");
        if (legacy)
            serialization_detail::expect_serialized_tensor(stream, TensorShape{count, 60}, DataType::Int32);
        serialization_detail::require_remaining_bytes(stream, uint64_t{count} * sizeof(TemporalSplatRow), "temporal checkpoint block");
        std::array<TemporalSplatRow, 128> buffer;
        for (size_t start = 0; start < count; start += buffer.size()) {
            auto rows = std::span(buffer).first(std::min(buffer.size(), count - start));
            serialization_detail::read_exact(stream, rows.data(), rows.size_bytes(), "temporal checkpoint rows");
            for (auto& row : rows) {
                if (legacy)
                    row = decode_v5_temporal_row(row.data());
                if (!valid_temporal_splat_row(row))
                    throw std::runtime_error("Invalid temporal checkpoint row " + std::to_string(start + (&row - rows.data())));
            }
            consume(start, rows);
        }
    }

    namespace {

        std::expected<CheckpointHeader, std::string> open_and_validate(
            const std::filesystem::path& path, std::ifstream& file) {

            if (!open_file_for_read(path, std::ios::binary, file)) {
                return std::unexpected("Failed to open: " + path_to_utf8(path));
            }

            std::error_code size_error;
            const auto file_size = native_fs::file_size(path, size_error);
            if (size_error) {
                return std::unexpected("Failed to inspect checkpoint size: " + size_error.message());
            }

            CheckpointHeader header{};
            file.read(reinterpret_cast<char*>(&header), sizeof(header));
            if (!file)
                return std::unexpected("Invalid checkpoint: truncated header");
            if (auto validation = validate_checkpoint_header(header, file_size); !validation)
                return std::unexpected(validation.error());
            return header;
        }

        std::expected<void, std::string> position_model_stream(
            std::istream& file, const CheckpointHeader& header, const CheckpointModelUse use) {
            if (use == CheckpointModelUse::StaticAsset && has_flag(header.flags, CheckpointFlags::HAS_TEMPORAL_MOTION))
                return std::unexpected("Temporal checkpoints require a trainer that restores motion");
            uint32_t type_len = 0;
            file.read(reinterpret_cast<char*>(&type_len), sizeof(type_len));
            if (!file)
                return std::unexpected("Invalid checkpoint: truncated strategy name length");
            if (type_len == 0 || type_len > MAX_CHECKPOINT_STRATEGY_NAME_BYTES)
                return std::unexpected("Invalid checkpoint: strategy name length is out of bounds");

            const auto name_offset = file.tellg();
            if (name_offset == std::streampos(-1))
                return std::unexpected("Invalid checkpoint: cannot locate strategy name");
            if (header.params_json_size > 0 &&
                (static_cast<uint64_t>(name_offset) > header.params_json_offset ||
                 type_len > header.params_json_offset - static_cast<uint64_t>(name_offset))) {
                return std::unexpected("Invalid checkpoint: strategy name overlaps parameter JSON");
            }
            file.seekg(static_cast<std::streamoff>(type_len), std::ios::cur);
            if (!file)
                return std::unexpected("Invalid checkpoint: truncated strategy name");
            return {};
        }

        CheckpointHeaderLoadResult read_and_validate(
            std::istream& file,
            const uint64_t file_size) {
            CheckpointHeader header{};
            file.read(reinterpret_cast<char*>(&header), sizeof(header));
            if (!file)
                return std::unexpected("Invalid checkpoint: truncated header");
            if (auto validation = validate_checkpoint_header(header, file_size);
                !validation) {
                return std::unexpected(validation.error());
            }
            return header;
        }

        nlohmann::json read_checkpoint_params_json_object(
            std::istream& stream,
            const CheckpointHeader& header) {
            if (header.params_json_size == 0) {
                return nlohmann::json::object();
            }
            stream.seekg(static_cast<std::streamoff>(header.params_json_offset));
            if (!stream) {
                throw std::runtime_error("Invalid checkpoint: cannot seek to parameter JSON");
            }
            std::string params_str(header.params_json_size, '\0');
            serialization_detail::read_exact(stream, params_str.data(), params_str.size(), "checkpoint parameters");
            return params_str.empty() ? nlohmann::json::object() : nlohmann::json::parse(params_str);
        }

        bool extract_checkpoint_antialiased(const nlohmann::json& params_json) {
            if (!params_json.is_object()) {
                throw std::runtime_error("Invalid checkpoint parameters: root must be an object");
            }
            if (const auto explicit_aa = params_json.find("antialiased"); explicit_aa != params_json.end()) {
                if (!explicit_aa->is_boolean()) {
                    throw std::runtime_error("Invalid checkpoint parameters: antialiased must be a boolean");
                }
                return explicit_aa->get<bool>();
            }
            const nlohmann::json* opt = &params_json;
            if (const auto it = params_json.find("optimization"); it != params_json.end()) {
                if (!it->is_object()) {
                    throw std::runtime_error("Invalid checkpoint parameters: optimization must be an object");
                }
                opt = &(*it);
            }
            if (const auto gut = opt->find("gut"); gut != opt->end()) {
                if (!gut->is_boolean()) {
                    throw std::runtime_error("Invalid checkpoint parameters: gut must be a boolean");
                }
                if (gut->get<bool>() && !opt->contains("calibration_correction")) {
                    // Released builds through v0.5.4.2 trained GUT without mip filtering
                    // even when mip_filter was enabled. v0.5.4.3+ (which serialize
                    // calibration_correction) apply mip_filter to GUT.
                    return false;
                }
            }
            if (const auto mip = opt->find("mip_filter"); mip != opt->end()) {
                if (!mip->is_boolean()) {
                    throw std::runtime_error("Invalid checkpoint parameters: mip_filter must be a boolean");
                }
                return mip->get<bool>();
            }
            return false;
        }

    } // namespace

    std::expected<void, std::string> validate_checkpoint_header(
        const CheckpointHeader& header,
        const uint64_t file_size) {
        if (file_size < sizeof(CheckpointHeader))
            return std::unexpected("Invalid checkpoint: truncated header");
        if (file_size > MAX_CHECKPOINT_FILE_BYTES)
            return std::unexpected("Invalid checkpoint: file exceeds byte budget");
        if (header.magic != CHECKPOINT_MAGIC)
            return std::unexpected("Invalid checkpoint: wrong magic");
        if (header.version < CHECKPOINT_MIN_SUPPORTED_VERSION ||
            header.version > CHECKPOINT_VERSION)
            return std::unexpected("Unsupported version: " + std::to_string(header.version));
        if (header.iteration < 0)
            return std::unexpected("Invalid checkpoint: iteration must be nonnegative");
        if (header.num_gaussians > MAX_CHECKPOINT_GAUSSIANS)
            return std::unexpected("Invalid checkpoint: Gaussian count exceeds budget");
        if (header.sh_degree < 0 || header.sh_degree > 3)
            return std::unexpected("Invalid checkpoint: unsupported SH degree");

        auto known_flags = static_cast<uint32_t>(CheckpointFlags::HAS_BILATERAL_GRID) |
                           static_cast<uint32_t>(CheckpointFlags::HAS_PPISP) |
                           static_cast<uint32_t>(CheckpointFlags::HAS_PPISP_CONTROLLER);
        if (header.version >= CHECKPOINT_VERSION_HAS_SPARSITY) {
            known_flags |= static_cast<uint32_t>(CheckpointFlags::HAS_SPARSITY);
        }
        if (header.version >= CHECKPOINT_VERSION_HAS_POPSPA)
            known_flags |= static_cast<uint32_t>(CheckpointFlags::HAS_POPSPA);
        if (header.version >= CHECKPOINT_VERSION_FIELDWISE_CONFIGS)
            known_flags |= static_cast<uint32_t>(CheckpointFlags::HAS_CALIBRATION_CORRECTION);
        if (header.version >= CHECKPOINT_VERSION_HAS_TEMPORAL_MOTION)
            known_flags |= static_cast<uint32_t>(CheckpointFlags::HAS_TEMPORAL_MOTION);
        if ((static_cast<uint32_t>(header.flags) & ~known_flags) != 0)
            return std::unexpected("Invalid checkpoint: unknown feature flags");
        if (has_flag(header.flags, CheckpointFlags::HAS_SPARSITY) && has_flag(header.flags, CheckpointFlags::HAS_POPSPA))
            return std::unexpected("Invalid checkpoint: mutually exclusive sparsity features");

        if (has_flag(header.flags, CheckpointFlags::HAS_TEMPORAL_MOTION) &&
            header.flags != CheckpointFlags::HAS_TEMPORAL_MOTION) {
            return std::unexpected("Invalid checkpoint: temporal motion has incompatible feature flags");
        }

        if (header.params_json_size > MAX_CHECKPOINT_JSON_BYTES)
            return std::unexpected("Invalid checkpoint: parameter JSON exceeds byte budget");
        if (header.params_json_size > 0) {
            if (header.params_json_offset < sizeof(CheckpointHeader) ||
                header.params_json_offset > file_size ||
                header.params_json_size > file_size - header.params_json_offset) {
                return std::unexpected("Invalid checkpoint: parameter JSON range is outside the file");
            }
        }
        return {};
    }

    std::expected<CheckpointHeader, std::string> load_checkpoint_header(
        const std::filesystem::path& path) {

        try {
            std::ifstream file;
            return open_and_validate(path, file);
        } catch (const std::exception& e) {
            return std::unexpected(std::string("Read header failed: ") + e.what());
        }
    }

    CheckpointHeaderLoadResult load_checkpoint_header(
        std::istream& stream,
        const uint64_t file_size) {
        try {
            return read_and_validate(stream, file_size);
        } catch (const std::exception& e) {
            return std::unexpected(std::string("Read header failed: ") + e.what());
        }
    }

    std::expected<SplatData, std::string> load_checkpoint_splat_data(
        const std::filesystem::path& path,
        SplatTensorAllocator tensor_allocator, const CheckpointModelUse use) {

        try {
            std::ifstream file;
            auto header = open_and_validate(path, file);
            if (!header) {
                return std::unexpected(header.error());
            }

            if (auto skip_result = position_model_stream(file, *header, use); !skip_result)
                return std::unexpected(skip_result.error());

            SplatData splat;
            splat.deserialize(file, std::move(tensor_allocator));
            if (static_cast<uint64_t>(splat.size()) != header->num_gaussians)
                return std::unexpected("Invalid checkpoint: model count does not match header");
            if (splat.get_max_sh_degree() != header->sh_degree)
                return std::unexpected("Invalid checkpoint: model SH degree does not match header");

            const auto params_json = read_checkpoint_params_json_object(file, *header);
            splat.set_antialiased(extract_checkpoint_antialiased(params_json));

            LOG_DEBUG("SplatData loaded: {} Gaussians, iter {}", header->num_gaussians, header->iteration);
            return splat;

        } catch (const std::exception& e) {
            return std::unexpected(std::string("Load SplatData failed: ") + e.what());
        }
    }

    CheckpointSplatDataLoadResult load_checkpoint_splat_data(
        std::istream& stream,
        const uint64_t file_size,
        SplatTensorAllocator tensor_allocator, const CheckpointModelUse use,
        std::vector<TemporalSplatRow>* playback_rows, std::optional<TemporalSplatTimeRange>* playback_range) {
        try {
            auto header = read_and_validate(stream, file_size);
            if (!header) {
                return std::unexpected(header.error());
            }
            if (auto skip_result = position_model_stream(stream, *header, (playback_rows && has_flag(header->flags, CheckpointFlags::HAS_TEMPORAL_MOTION)) ? CheckpointModelUse::RestoreTraining : use);
                !skip_result) {
                return std::unexpected(skip_result.error());
            }

            SplatData splat;
            splat.deserialize(stream, std::move(tensor_allocator));
            if (static_cast<uint64_t>(splat.size()) != header->num_gaussians)
                return std::unexpected("Invalid checkpoint: model count does not match header");
            if (splat.get_max_sh_degree() != header->sh_degree)
                return std::unexpected("Invalid checkpoint: model SH degree does not match header");

            const auto model_end = stream.tellg();
            const auto params_json = read_checkpoint_params_json_object(stream, *header);
            splat.set_antialiased(extract_checkpoint_antialiased(params_json));

            if (playback_rows || playback_range) {
                std::vector<TemporalSplatRow> rows;
                std::optional<TemporalSplatTimeRange> range;
                if (has_flag(header->flags, CheckpointFlags::HAS_TEMPORAL_MOTION)) {
                    // Motion and both Adam moments precede the parameter JSON. In v5
                    // each array additionally carries a rank-two tensor envelope.
                    const bool legacy = header->version == CHECKPOINT_VERSION_HAS_TEMPORAL_MOTION;
                    const uint64_t bytes = uint64_t{header->num_gaussians} * sizeof(TemporalSplatRow);
                    const uint64_t block = bytes + (legacy ? sizeof(TensorFileHeader) + 2 * sizeof(uint64_t) : 0);
                    if (model_end < 0 || header->params_json_offset > file_size || header->params_json_offset < 3 * block ||
                        header->params_json_offset - 3 * block < static_cast<uint64_t>(model_end))
                        return std::unexpected("Invalid checkpoint: truncated temporal motion block");
                    uint64_t motion_offset = header->params_json_offset - 3 * block;
                    // v5 and original v6 files use the fixed trailer. New v6
                    // writers also record the actual cursor and training times.
                    if (const auto it = params_json.find("temporal_playback"); it != params_json.end()) {
                        if (!it->is_object() ||
                            !it->contains("motion_offset") || !it->at("motion_offset").is_number_unsigned() ||
                            !it->contains("first_seconds") || !it->at("first_seconds").is_number() ||
                            !it->contains("last_seconds") || !it->at("last_seconds").is_number())
                            return std::unexpected("Invalid checkpoint: malformed temporal playback metadata");
                        const auto recorded_offset = it->at("motion_offset").get<uint64_t>();
                        if (recorded_offset < static_cast<uint64_t>(model_end) ||
                            recorded_offset > header->params_json_offset ||
                            header->params_json_offset - recorded_offset < 3 * block)
                            return std::unexpected("Invalid checkpoint: inconsistent temporal motion offset");
                        motion_offset = recorded_offset;
                        const double first_sec = it->at("first_seconds").get<double>();
                        const double last_sec = it->at("last_seconds").get<double>();
                        if (!std::isfinite(first_sec) || !std::isfinite(last_sec))
                            return std::unexpected("Invalid checkpoint: non-finite temporal capture range");
                        range = TemporalSplatTimeRange{first_sec, last_sec};
                        if (!range->valid())
                            return std::unexpected("Invalid checkpoint: invalid temporal capture range");
                    }
                    if (playback_rows) {
                        stream.seekg(static_cast<std::streamoff>(motion_offset));
                        rows.reserve(header->num_gaussians);
                        read_temporal_checkpoint_block(stream, header->num_gaussians, header->version,
                                                       [&](size_t, std::span<const TemporalSplatRow> batch) { rows.insert(rows.end(), batch.begin(), batch.end()); });
                    }
                }
                if (playback_range)
                    *playback_range = range;
                if (playback_rows)
                    *playback_rows = std::move(rows);
            }

            LOG_DEBUG("SplatData loaded from bounded CKPT: {} Gaussians, iter {}",
                      header->num_gaussians, header->iteration);
            return splat;
        } catch (const std::exception& e) {
            return std::unexpected(std::string("Load SplatData failed: ") + e.what());
        }
    }

    std::expected<param::TrainingParameters, std::string> load_checkpoint_params(
        const std::filesystem::path& path) {

        try {
            std::ifstream file;
            auto header = open_and_validate(path, file);
            if (!header) {
                return std::unexpected(header.error());
            }

            param::TrainingParameters params;
            if (header->params_json_size > 0) {
                file.seekg(static_cast<std::streamoff>(header->params_json_offset));
                std::string params_str(header->params_json_size, '\0');
                file.read(params_str.data(), static_cast<std::streamsize>(header->params_json_size));
                if (!file)
                    return std::unexpected("Invalid checkpoint: truncated parameter JSON");

                params = parse_checkpoint_params_json(params_str);
            }

            params.temporal_training = has_flag(header->flags, CheckpointFlags::HAS_TEMPORAL_MOTION);
            if (params.optimization.max_cap < 0)
                return std::unexpected("Invalid checkpoint parameters: max_cap must be nonnegative");
            if (static_cast<uint64_t>(params.optimization.max_cap) > MAX_CHECKPOINT_GAUSSIANS)
                return std::unexpected("Invalid checkpoint parameters: max_cap exceeds checkpoint limit");
            if (const auto validation_error = params.optimization.validate(); !validation_error.empty())
                return std::unexpected("Invalid checkpoint parameters: " + validation_error);
            if (const auto validation_error = params.dataset.validate(); !validation_error.empty())
                return std::unexpected("Invalid checkpoint dataset parameters: " + validation_error);
            if (!(params.freeze_lr_scale >= 0.0f && params.freeze_lr_scale <= 1.0f))
                return std::unexpected("Invalid checkpoint parameters: freeze_lr_scale must be within [0, 1]");
            LOG_DEBUG("Params loaded from checkpoint: {}", path_to_utf8(params.dataset.data_path));
            return params;

        } catch (const std::exception& e) {
            return std::unexpected(std::string("Load params failed: ") + e.what());
        }
    }

    CheckpointParametersLoadResult load_checkpoint_params(
        std::istream& stream,
        const uint64_t file_size) {
        try {
            auto header = read_and_validate(stream, file_size);
            if (!header) {
                return std::unexpected(header.error());
            }

            param::TrainingParameters params;
            if (header->params_json_size > 0) {
                stream.seekg(static_cast<std::streamoff>(header->params_json_offset));
                std::string params_str(header->params_json_size, '\0');
                stream.read(params_str.data(),
                            static_cast<std::streamsize>(header->params_json_size));
                if (!stream)
                    return std::unexpected("Invalid checkpoint: truncated parameter JSON");
                params = parse_checkpoint_params_json(params_str);
            }

            params.temporal_training = has_flag(header->flags, CheckpointFlags::HAS_TEMPORAL_MOTION);
            if (params.optimization.max_cap < 0)
                return std::unexpected("Invalid checkpoint parameters: max_cap must be nonnegative");
            if (static_cast<uint64_t>(params.optimization.max_cap) > MAX_CHECKPOINT_GAUSSIANS)
                return std::unexpected("Invalid checkpoint parameters: max_cap exceeds checkpoint limit");
            if (const auto validation_error = params.optimization.validate(); !validation_error.empty())
                return std::unexpected("Invalid checkpoint parameters: " + validation_error);
            if (const auto validation_error = params.dataset.validate(); !validation_error.empty())
                return std::unexpected("Invalid checkpoint dataset parameters: " + validation_error);
            if (!(params.freeze_lr_scale >= 0.0f && params.freeze_lr_scale <= 1.0f))
                return std::unexpected("Invalid checkpoint parameters: freeze_lr_scale must be within [0, 1]");
            return params;
        } catch (const std::exception& e) {
            return std::unexpected(std::string("Load params failed: ") + e.what());
        }
    }

    param::TrainingParameters parse_checkpoint_params_json(
        const std::string_view json_text,
        param::TrainingParameters base_params) {
        const auto params_json = nlohmann::json::parse(json_text);
        const auto validate_splat_composition = [](const param::TrainingParameters& params) {
            if (!params.add_splat_paths.empty() && !params.add_splat_freeze.empty() &&
                params.add_splat_paths.size() != params.add_splat_freeze.size()) {
                throw std::runtime_error(
                    "Invalid checkpoint parameters: add_splat_freeze count does not match add_splat_paths");
            }
        };
        base_params.depth_anchor_seed_v1.reset();
        if (const auto seed = params_json.find("depth_anchor_seed_v1"); seed != params_json.end()) {
            if (!seed->is_number_unsigned())
                throw std::runtime_error("Invalid checkpoint parameters: depth_anchor_seed_v1 must be unsigned");
            base_params.depth_anchor_seed_v1 = seed->get<std::uint64_t>();
        }
        if (!params_json.contains("optimization")) {
            base_params.optimization = param::OptimizationParameters::from_json(params_json);
            validate_splat_composition(base_params);
            return base_params;
        }

        base_params.optimization = param::OptimizationParameters::from_json(params_json["optimization"]);
        if (params_json.contains("dataset")) {
            base_params.dataset = param::DatasetConfig::from_json(params_json["dataset"]);
        }
        if (params_json.contains("init_path")) {
            base_params.init_path = params_json["init_path"].get<std::string>();
        }
        if (params_json.contains("server")) {
            base_params.server = param::ServerConfig::from_json(params_json["server"]);
        }
        if (params_json.contains("exclude_frozen_add_splats_from_export")) {
            base_params.exclude_frozen_add_splats_from_export =
                params_json["exclude_frozen_add_splats_from_export"].get<bool>();
        }
        if (params_json.contains("freeze_lr_scale")) {
            base_params.freeze_lr_scale = params_json["freeze_lr_scale"].get<float>();
        }
        if (params_json.contains("disabled_camera_uids")) {
            base_params.disabled_camera_uids = params_json["disabled_camera_uids"].get<std::vector<int>>();
        }

        const auto utf8_to_paths = [](const nlohmann::json& array) {
            std::vector<std::filesystem::path> paths;
            paths.reserve(array.size());
            for (const auto& entry : array) {
                paths.push_back(utf8_to_path(entry.get<std::string>()));
            }
            return paths;
        };
        if (params_json.contains("view_paths")) {
            base_params.view_paths = utf8_to_paths(params_json["view_paths"]);
        }
        if (params_json.contains("import_cameras_path")) {
            base_params.import_cameras_path =
                utf8_to_path(params_json["import_cameras_path"].get<std::string>());
        }
        if (params_json.contains("add_splat_paths")) {
            base_params.add_splat_paths = utf8_to_paths(params_json["add_splat_paths"]);
            base_params.add_splats_applied = true;
        }
        if (params_json.contains("add_splat_freeze")) {
            base_params.add_splat_freeze = params_json["add_splat_freeze"].get<std::vector<bool>>();
        }
        validate_splat_composition(base_params);
        return base_params;
    }

    bool parse_checkpoint_antialiased_json(const std::string_view json_text) {
        if (json_text.empty()) {
            return false;
        }
        return extract_checkpoint_antialiased(nlohmann::json::parse(json_text));
    }

} // namespace lfs::core
