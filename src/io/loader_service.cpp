/* SPDX-FileCopyrightText: 2025 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "io/loader_service.hpp"
#include "core/logger.hpp"
#include "core/native_fs.hpp"
#include "core/path_utils.hpp"
#include "core/sh_value_quant.hpp"
#include "core/splat_data.hpp"
#include "io/error.hpp"
#include "io/formats/rad.hpp"
#include "io/loaders/animated_splat_loader.hpp"
#include "io/loaders/blender_loader.hpp"
#include "io/loaders/checkpoint_loader.hpp"
#include "io/loaders/colmap_loader.hpp"
#include "io/loaders/lcc2_loader.hpp"
#include "io/loaders/mesh_loader.hpp"
#include "io/loaders/opf_loader.hpp"
#include "io/loaders/ply_loader.hpp"
#include "io/loaders/rad_loader.hpp"
#include "io/loaders/sogs_loader.hpp"
#include "io/loaders/spz_loader.hpp"
#include "io/loaders/ssog_loader.hpp"
#include "io/loaders/usd_loader.hpp"

#include <algorithm>
#include <cstdlib>
#include <format>
#include <string>

namespace lfs::io {

    LoaderService::LoaderService()
        : registry_(std::make_unique<DataLoaderRegistry>()) {

        // Register default loaders
        registry_->registerLoader(std::make_unique<PLYLoader>());
        registry_->registerLoader(std::make_unique<AnimatedSplatLoader>());
        registry_->registerLoader(std::make_unique<SogLoader>());
        registry_->registerLoader(std::make_unique<SsogLoader>());
        registry_->registerLoader(std::make_unique<Lcc2Loader>());
        registry_->registerLoader(std::make_unique<SpzLoader>());
        registry_->registerLoader(std::make_unique<USDLoader>());
        registry_->registerLoader(std::make_unique<RadLoader>());
        registry_->registerLoader(std::make_unique<CheckpointLoader>());
        registry_->registerLoader(std::make_unique<ColmapLoader>());
        registry_->registerLoader(std::make_unique<BlenderLoader>());
        registry_->registerLoader(std::make_unique<OpfLoader>());
        registry_->registerLoader(std::make_unique<MeshLoader>());

        LOG_DEBUG("LoaderService initialized with {} loaders", registry_->size());
    }

    namespace {
        [[nodiscard]] bool splat_tensor_renderer_ready(const lfs::core::Tensor& tensor) {
            if (!tensor.is_valid() || tensor.numel() == 0) {
                return true; // empty/absent — nothing to migrate
            }
            // Match what the Vulkan splat renderer actually binds (vksplat requires this kind).
            return tensor.is_external_storage() &&
                   tensor.external_storage_kind() == "vulkan_external_buffer";
        }

        [[nodiscard]] bool pagedRadGpuResidencyRequested(const lfs::core::SplatData& model) {
            return lfs::io::rad_paged_load_recommended(model);
        }
    } // namespace

    bool splatTensorsRendererReady(const lfs::core::SplatData& model) {
        const bool base_ready =
            splat_tensor_renderer_ready(model.means_raw()) &&
            splat_tensor_renderer_ready(model.sh0_raw()) &&
            splat_tensor_renderer_ready(model.scaling_raw()) &&
            splat_tensor_renderer_ready(model.rotation_raw()) &&
            splat_tensor_renderer_ready(model.opacity_raw()) &&
            splat_tensor_renderer_ready(model.shN_raw());
        return base_ready &&
               (!model.shN_value_quantized() ||
                splat_tensor_renderer_ready(model.shN_value_bounds()));
    }

    Result<void> migrateSplatTensorsToAllocator(lfs::core::SplatData& model,
                                                const SplatTensorAllocator& allocator) {
        if (!allocator) {
            return {};
        }
        if (pagedRadGpuResidencyRequested(model)) {
            model.set_tensor_allocator(allocator);
            LOG_INFO("RAD paged LOD active: skipping full renderer-storage migration (chunks={})",
                     model.lod_tree->chunk_count());
            return {};
        }
        try {
            const bool shN_is_float16 = model.shN_raw().is_valid() &&
                                        model.shN_raw().dtype() == lfs::core::DataType::Float16;
            if (!lfs::core::sh_value_quant::enabled() && shN_is_float16) {
                const size_t capacity = model.means_raw().is_valid()
                                            ? std::max(model.means_raw().capacity(), static_cast<size_t>(model.size()))
                                            : static_cast<size_t>(model.size());
                if (model.shN_value_quantized()) {
                    model.shN_set_from_canonical(model.shN_canonical(), capacity);
                } else {
                    model.shN_raw() = model.shN_raw().to(lfs::core::DataType::Float32);
                }
            }
            if (splatTensorsRendererReady(model)) {
                model.set_tensor_allocator(allocator);
                return {};
            }

            const auto copy_to_allocator =
                [&](const lfs::core::Tensor& source, const std::string_view name) -> lfs::core::Tensor {
                lfs::core::Tensor source_contiguous = source.is_contiguous() ? source : source.contiguous();
                const auto& shape = source_contiguous.shape();
                const size_t capacity = shape.rank() > 0 ? shape[0] : source_contiguous.numel();
                lfs::core::Tensor dst = allocator(shape, capacity, source_contiguous.dtype(), name);
                dst.set_name(std::string{name});
                dst.copy_from(source_contiguous);
                return dst;
            };

            const auto migrate_and_release =
                [&](lfs::core::Tensor& source, const std::string_view name) -> lfs::core::Tensor {
                lfs::core::Tensor dst = copy_to_allocator(source, name);
                source = lfs::core::Tensor{};
                return dst;
            };

            const int max_sh = model.get_max_sh_degree();
            const int active_sh = model.get_active_sh_degree();
            const float scene_scale = model.get_scene_scale();
            const bool antialiased = model.is_antialiased();
            const bool shN_q16 = model.shN_value_quantized();
            const bool encode_q16 = lfs::core::sh_value_quant::enabled() && !shN_q16;
            lfs::core::Tensor deleted = model.has_deleted_mask() ? std::move(model.deleted()) : lfs::core::Tensor{};

            // Migrate the largest tensor (shN) first and release each source
            // tensor immediately after copying to cut peak migration VRAM.
            lfs::core::Tensor shN;
            lfs::core::Tensor shN_bounds;
            if (model.shN_raw().is_valid() && model.shN_raw().numel() > 0) {
                if (encode_q16) {
                    // Keep the source float/f16 workspace; encode into allocator
                    // q16 after the migrate so we do not import a full-size float
                    // rest buffer just to throw it away.
                    shN = std::move(model.shN_raw());
                } else {
                    shN = migrate_and_release(model.shN_raw(), "SplatData.shN");
                }
            }
            if (shN_q16) {
                shN_bounds = copy_to_allocator(
                    model.shN_value_bounds(), "SplatData.shN_value_bounds");
            }
            lfs::core::Tensor means = migrate_and_release(model.means_raw(), "SplatData.means");
            lfs::core::Tensor sh0 = migrate_and_release(model.sh0_raw(), "SplatData.sh0");
            lfs::core::Tensor scaling = migrate_and_release(model.scaling_raw(), "SplatData.scaling");
            lfs::core::Tensor rotation = migrate_and_release(model.rotation_raw(), "SplatData.rotation");
            lfs::core::Tensor opacity = migrate_and_release(model.opacity_raw(), "SplatData.opacity");
            lfs::core::SplatData migrated(max_sh,
                                          std::move(means),
                                          std::move(sh0),
                                          std::move(shN),
                                          std::move(scaling),
                                          std::move(rotation),
                                          std::move(opacity),
                                          scene_scale,
                                          lfs::core::SplatData::ShNLayout::Swizzled);
            migrated.set_active_sh_degree(active_sh, std::move(shN_bounds));
            migrated.set_antialiased(antialiased);
            if (deleted.is_valid()) {
                migrated.deleted() = std::move(deleted);
                migrated.refresh_deleted_count();
            }
            auto lod_tree = std::move(model.lod_tree);
            migrated.temporal_rows = std::move(model.temporal_rows);
            migrated.temporal_time_range = model.temporal_time_range;
            migrated.playback_timeline = std::move(model.playback_timeline);
            model = std::move(migrated);
            model.lod_tree = std::move(lod_tree);
            model.set_tensor_allocator(allocator);
            if (encode_q16) {
                (void)model.apply_shN_value_quant();
            }
            lfs::core::Tensor::trim_memory_pool();
        } catch (const std::exception& e) {
            return make_error(ErrorCode::CORRUPTED_DATA,
                              std::format("Failed to migrate splat tensors to renderer storage: {}", e.what()));
        }
        return {};
    }

    Result<LoadResult> LoaderService::load(
        const std::filesystem::path& path,
        const LoadOptions& options) {

        // Check if path exists first
        std::error_code ec;
        if (!lfs::core::native_fs::exists(path, ec)) {
            return make_error(ErrorCode::PATH_NOT_FOUND, "", path);
        }

        // An explicitly timed COLMAP capture keeps its selected calibration
        // even if the directory also contains files from another dataset loader.
        std::optional<ColmapLoader> timed_colmap;
        auto* loader = options.colmap_timed_observations.empty()
                           ? registry_->findLoader(path)
                           : static_cast<IDataLoader*>(&timed_colmap.emplace());
        if (!loader) {
            // Build user-friendly error message
            const bool is_directory = lfs::core::native_fs::is_directory(path, ec);
            const std::string path_type = is_directory ? "folder" : "file";
            const std::string filename = lfs::core::path_to_utf8(path.filename());

            std::string message;
            if (is_directory) {
                message = std::format(
                    "The folder '{}' is not a recognized dataset.\n\n"
                    "For COLMAP datasets, ensure the folder contains:\n"
                    "  - cameras.bin (or cameras.txt)\n"
                    "  - images.bin (or images.txt)\n"
                    "  - An 'images' folder with your photos\n\n"
                    "For NeRF/Blender datasets, ensure the folder contains:\n"
                    "  - transforms.json (or transforms_train.json)\n\n"
                    "For OPF datasets, ensure the folder contains:\n"
                    "  - A .opf project file (e.g. project.opf)",
                    filename);
            } else {
                auto ext = lfs::core::path_to_utf8(path.extension());
                message = std::format(
                    "Cannot open '{}' - unsupported file format.\n\n"
                    "Supported formats:\n"
                    "  - SSOG (.ssog, lod-meta.json): bundle or directory\n"
                    "  - Gaussian Splat files: .ply, .sog, .spz, .rad, .usd, .usda, .usdc, .usdz\n"
                    "  - Mesh files: .obj, .fbx, .gltf, .glb, .stl, .dae\n"
                    "  - Training checkpoints: .resume\n"
                    "  - NeRF transforms: .json\n"
                    "  - OPF photogrammetry projects: .opf",
                    filename);
            }

            LOG_ERROR("Unsupported format: {} ({})", lfs::core::path_to_utf8(path), path_type);
            return make_error(ErrorCode::UNSUPPORTED_FORMAT, message, path);
        }

        // Perform the load - let the loader return proper errors
        auto result = loader->load(path, options);

        // Guarantee a renderer-ready model regardless of the format's decoder: formats that
        // don't honor splat_tensor_allocator (SOG, SPZ, ...) land in plain CUDA storage, which
        // the Vulkan splat renderer rejects. This migrates them in one place; PLY/checkpoint are
        // already external, so it's a no-op for them.
        if (result && options.splat_tensor_allocator) {
            if (auto* splat = std::get_if<std::shared_ptr<SplatData>>(&result->data); splat && *splat) {
                if (auto migrated = migrateSplatTensorsToAllocator(**splat, options.splat_tensor_allocator);
                    !migrated) {
                    return std::unexpected(migrated.error());
                }
            }
            if (result->environment) {
                if (auto migrated = migrateSplatTensorsToAllocator(*result->environment, options.splat_tensor_allocator);
                    !migrated) {
                    LOG_WARN("Environment not loaded: {}", migrated.error().format());
                    result->environment.reset();
                }
            }
        }
        return result;
    }

    std::vector<std::string> LoaderService::getAvailableLoaders() const {
        std::vector<std::string> names;
        for (const auto& info : registry_->getLoaderInfo()) {
            names.push_back(info.name);
        }
        return names;
    }

    std::vector<std::string> LoaderService::getSupportedExtensions() const {
        return registry_->getAllSupportedExtensions();
    }

} // namespace lfs::io
