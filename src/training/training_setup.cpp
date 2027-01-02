/* SPDX-FileCopyrightText: 2025 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#define GLM_ENABLE_EXPERIMENTAL

#include "training_setup.hpp"
#include "components/background_sh.hpp"
#include "components/camera_pose_refinement.hpp"
#include "components/temporal_capture.hpp"
#include "components/temporal_motion_state.hpp"
#include "core/camera_training.hpp"
#include "core/cuda/sh_layout.cuh"
#include "core/error.hpp"
#include "core/events.hpp"
#include "core/file_extensions.hpp"
#include "core/logger.hpp"
#include "core/mesh_data.hpp"
#include "core/native_fs.hpp"
#include "core/path_utils.hpp"
#include "core/point_cloud.hpp"
#include "core/provenance.hpp"
#include "core/scene.hpp"
#include "core/sh_value_quant.hpp"
#include "core/shareable_allocation_limit.hpp"
#include "core/skybox_shell.hpp"
#include "core/source_site.hpp"
#include "core/splat_data.hpp"
#include "core/splat_data_transform.hpp"
#include "dataset.hpp"
#include "io/cache_image_loader.hpp"
#include "io/exporter.hpp"
#include "io/filesystem_utils.hpp"
#include "io/formats/colmap.hpp"
#include "io/loader.hpp"
#include "io/project_document.hpp"
#include "io/temporal_ply.hpp"
#include "lfs/training/sh_value_storage.hpp"
#include "noise_infill.hpp"
#include "normal_auto_generate.hpp"
#include "rendering/mesh2splat.hpp"
#include "strategies/istrategy.hpp"
#include "strategies/strategy_utils.hpp"
#include "trainer.hpp"
#include <algorithm>
#include <cassert>
#include <charconv>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <exception>
#include <filesystem>
#include <format>
#include <glm/gtc/matrix_transform.hpp>
#include <glm/gtx/euler_angles.hpp>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <numeric>
#include <optional>
#include <random>
#include <set>
#include <unordered_set>
#include <variant>

namespace lfs::training {

    int effectiveEvaluationStride(const core::param::TrainingParameters& params, const size_t camera_count) {
        const int requested = std::max(1, params.dataset.test_every);
        if (!params.optimization.holds_out_eval_images() || params.overrides.has_dataset_key("test_every") ||
            camera_count <= 512)
            return requested;

        constexpr size_t max_auto_eval_images = 64;
        const int stride = static_cast<int>((camera_count + max_auto_eval_images - 1) / max_auto_eval_images);
        if (stride <= requested)
            return requested;
        LOG_INFO("Large dataset ({} photos): auto-scaling default test_every {} -> {} (~{} eval images; pass --test-every to override)",
                 camera_count, requested, stride, (camera_count + static_cast<size_t>(stride) - 1) / static_cast<size_t>(stride));
        return stride;
    }

    void assignEvaluationSplit(const core::param::TrainingParameters& params,
                               std::span<const std::shared_ptr<core::Camera>> cameras,
                               const std::optional<int> explicit_stride) {
        const bool hold_out = params.optimization.holds_out_eval_images();
        // All lenses of a multi-lens exposure follow the first photograph of that exposure in sort order.
        std::vector<size_t> owner(cameras.size(), cameras.size());
        if (hold_out) {
            for (const auto& grp : rig_exposure_groups(cameras.size(), [&](size_t i) -> std::string_view {
                     return cameras[i]->image_name();
                 })) {
                const size_t first = *std::min_element(grp.begin(), grp.end());
                for (const size_t idx : grp) {
                    if (idx > first)
                        owner[idx] = first;
                }
            }
        }
        const size_t stride = explicit_stride ? static_cast<size_t>(std::max(1, *explicit_stride))
                                              : static_cast<size_t>(effectiveEvaluationStride(params, cameras.size()));
        size_t frame = 0;
        for (size_t i = 0; i < cameras.size(); ++i) {
            if (owner[i] < i)
                cameras[i]->set_split(cameras[owner[i]]->split());
            else
                cameras[i]->set_split(hold_out && frame++ % stride == 0 ? core::CameraSplit::Eval : core::CameraSplit::Train);
        }
    }

    namespace {
        // The model local training continues from. A transient training model
        // is only a preview (e.g. a model trained elsewhere) that is never
        // saved, so training starts from the dataset instead.
        lfs::core::SplatData* localTrainingModel(lfs::core::Scene& scene) {
            const auto* node = scene.getNodeByUuid(scene.getTrainingModelNodeUuid());
            return node && node->transient ? nullptr : scene.getTrainingModel();
        }

        std::shared_ptr<lfs::core::PointCloud> createRandomPointCloud(const lfs::core::param::TrainingParameters& params) {
            const auto N = static_cast<size_t>(params.optimization.init_num_pts);
            const float extent = params.optimization.init_extent;
            auto positions = (lfs::core::Tensor::rand({N, 3}, lfs::core::Device::CPU) * 2.0f - 1.0f) * extent;
            auto colors = lfs::core::Tensor::randint({N, 3}, 0, 256, lfs::core::Device::CPU, lfs::core::DataType::UInt8);
            return std::make_shared<lfs::core::PointCloud>(positions, colors);
        }

        int effectiveMinTrackLengthForLoad(const lfs::core::param::TrainingParameters& params) {
            if (params.dataset.min_track_length > 0 &&
                params.init_path.has_value() &&
                !params.init_path->empty()) {
                LOG_WARN(
                    "min-track-length cannot be used with --init-ply; COLMAP sparse point filtering will not be applied because initialization uses '{}'",
                    *params.init_path);
                return 0;
            }
            return params.dataset.min_track_length;
        }

        std::vector<int> randomChoosePointCloud(lfs::core::PointCloud& point_cloud,
                                                const int target_count,
                                                const int seed = 0,
                                                const bool preserve_row_order = false) {
            const int64_t source_count = point_cloud.size();
            if (target_count <= 0 || source_count <= 0 ||
                static_cast<int64_t>(target_count) >= source_count) {
                return {};
            }

            const std::size_t n = static_cast<std::size_t>(source_count);
            const std::size_t k = static_cast<std::size_t>(target_count);
            std::vector<int> selected_indices;
            selected_indices.reserve(k);
            std::mt19937 rng(seed);
            if (k * 4 < n) {
                // O(K) sparse partial Fisher-Yates avoids allocating O(N) index arrays on 50M+ clouds.
                std::unordered_map<std::size_t, std::size_t> swapped;
                swapped.reserve(k * 2);
                for (std::size_t i = 0; i < k; ++i) {
                    std::uniform_int_distribution<std::size_t> dist(i, n - 1);
                    const std::size_t j = dist(rng);
                    const auto it_j = swapped.find(j);
                    const std::size_t val_j = it_j != swapped.end() ? it_j->second : j;
                    const auto it_i = swapped.find(i);
                    const std::size_t val_i = it_i != swapped.end() ? it_i->second : i;
                    swapped[j] = val_i;
                    selected_indices.push_back(static_cast<int>(val_j));
                }
            } else {
                std::vector<int> all_indices(n);
                std::iota(all_indices.begin(), all_indices.end(), 0);
                for (std::size_t i = 0; i < k; ++i) {
                    std::uniform_int_distribution<std::size_t> dist(i, n - 1);
                    std::swap(all_indices[i], all_indices[dist(rng)]);
                }
                selected_indices.assign(all_indices.begin(), all_indices.begin() + static_cast<std::ptrdiff_t>(k));
            }
            if (preserve_row_order) {
                std::sort(selected_indices.begin(), selected_indices.end());
            }

            lfs::core::Tensor indices_cpu;
            lfs::core::Tensor indices_cuda;
            const auto indices_for = [&](const lfs::core::Device device) -> const lfs::core::Tensor& {
                if (device == lfs::core::Device::CUDA) {
                    if (!indices_cuda.is_valid()) {
                        indices_cuda = lfs::core::Tensor::from_vector(
                            selected_indices, lfs::core::TensorShape({k}), lfs::core::Device::CUDA);
                    }
                    return indices_cuda;
                }
                if (!indices_cpu.is_valid()) {
                    indices_cpu = lfs::core::Tensor::from_vector(
                        selected_indices, lfs::core::TensorShape({k}), lfs::core::Device::CPU);
                }
                return indices_cpu;
            };

            auto select_rows = [&](lfs::core::Tensor& tensor) {
                if (!tensor.is_valid() || tensor.numel() == 0 || tensor.ndim() == 0 ||
                    static_cast<int64_t>(tensor.size(0)) != source_count) {
                    return;
                }
                tensor = tensor.index_select(0, indices_for(tensor.device())).contiguous();
            };

            select_rows(point_cloud.means);
            select_rows(point_cloud.colors);
            select_rows(point_cloud.normals);
            select_rows(point_cloud.sh0);
            select_rows(point_cloud.shN);
            select_rows(point_cloud.opacity);
            select_rows(point_cloud.scaling);
            select_rows(point_cloud.rotation);
            return selected_indices;
        }

        lfs::io::CentralizeDataset parse_centralize(const std::string& s) {
            if (s == "by_pointcloud")
                return lfs::io::CentralizeDataset::ByPointCloud;
            if (s == "by_cameras")
                return lfs::io::CentralizeDataset::ByCameras;
            return lfs::io::CentralizeDataset::Off;
        }

        void applyTrainingSHDegree(lfs::core::SplatData& splat, const int target_degree) {
            const int before = splat.get_max_sh_degree();
            if (splat.set_sh_degree(target_degree)) {
                LOG_INFO("Adjusted training model SH degree: {} -> {}", before, splat.get_max_sh_degree());
            }
            if (splat.get_max_sh_degree() > 0 && splat.get_active_sh_degree() != 0) {
                splat.set_active_sh_degree(0);
            }
        }

        std::optional<float> computeSceneScaleFromPositions(
            const lfs::core::Tensor& positions,
            const lfs::core::Tensor& scene_center) {
            if (!positions.is_valid() || positions.ndim() != 2 ||
                positions.size(0) == 0 || positions.size(1) < 3 ||
                !scene_center.is_valid() || scene_center.numel() < 3) {
                return std::nullopt;
            }

            const auto center = scene_center.to(positions.device());
            const auto dists = positions.sub(center).norm(2.0f, {1}, false);
            if (!dists.is_valid() || dists.size(0) == 0) {
                return std::nullopt;
            }

            const auto sorted_dists = dists.sort(0, false);
            return sorted_dists.first[dists.size(0) / 2].item();
        }

        void recomputeInitSplatSceneScale(
            lfs::core::SplatData& model,
            const lfs::core::Tensor& scene_center,
            const std::filesystem::path& init_file) {
            const auto scene_scale = computeSceneScaleFromPositions(model.means_raw(), scene_center);
            if (!scene_scale) {
                LOG_WARN("Could not compute scene scale for init splat {}; keeping {}",
                         lfs::core::path_to_utf8(init_file.filename()),
                         model.get_scene_scale());
                return;
            }

            const float previous_scale = model.get_scene_scale();
            model.set_scene_scale(*scene_scale);
            LOG_INFO("Computed init scene scale from {}: {} -> {}",
                     lfs::core::path_to_utf8(init_file.filename()),
                     previous_scale,
                     *scene_scale);
        }

        constexpr float kShC0 = 0.28209479177387814f;

        lfs::Error initFileError(std::string message) {
            return lfs::make_error(lfs::ErrorInit{
                .code = lfs::ErrorCode::InvalidArgument,
                .domain = lfs::ErrorDomain::Training,
                .user_message = std::move(message),
                .detection = LFS_SOURCE_SITE_CURRENT(),
            });
        }

        bool isPlainPointCloudPly(const std::filesystem::path& path) {
            return lfs::core::path_to_utf8(path.extension()) == ".ply" && !lfs::io::is_gaussian_splat_ply(path) &&
                   !lfs::io::is_mesh_file(path);
        }

        std::optional<std::filesystem::path> gaussianSplatInitPath(
            const lfs::core::param::TrainingParameters& params) {
            if (!params.init_path.has_value() || params.init_path->empty()) {
                return std::nullopt;
            }
            const std::filesystem::path init_file = lfs::core::utf8_to_path(*params.init_path);
            if (isPlainPointCloudPly(init_file)) {
                return std::nullopt;
            }
            return init_file;
        }

        std::shared_ptr<lfs::core::PointCloud> pointCloudPreviewFromSplat(
            const lfs::core::SplatData& splat) {
            const auto n = static_cast<size_t>(splat.size());
            auto means = splat.means_raw().is_valid()
                             ? splat.means_raw().cpu().contiguous()
                             : lfs::core::Tensor::zeros({n, 3}, lfs::core::Device::CPU);
            auto colors = lfs::core::Tensor::zeros({n, 3}, lfs::core::Device::CPU, lfs::core::DataType::UInt8);
            if (n > 0 && colors.data_ptr() != nullptr) {
                std::memset(colors.data_ptr(), 255, n * 3);
            }

            const auto& sh0 = splat.sh0_raw();
            if (n > 0 && sh0.is_valid() && sh0.numel() > 0) {
                try {
                    auto rgb = (sh0.cpu().slice(1, 0, 1).squeeze(1) * kShC0 + 0.5f)
                                   .clamp(0.0f, 1.0f)
                                   .contiguous();
                    if (rgb.is_valid() && rgb.ndim() == 2 &&
                        static_cast<size_t>(rgb.size(0)) == n && rgb.size(1) == 3 &&
                        rgb.dtype() == lfs::core::DataType::Float32 && rgb.ptr<float>() != nullptr) {
                        const float* src = rgb.ptr<float>();
                        auto* dst = static_cast<uint8_t*>(colors.data_ptr());
                        for (size_t i = 0; i < n * 3; ++i) {
                            const float scaled = src[i] * 255.0f;
                            dst[i] = static_cast<uint8_t>(
                                scaled < 0.0f ? 0.0f : (scaled > 255.0f ? 255.0f : scaled + 0.5f));
                        }
                    }
                } catch (const std::exception& e) {
                    LOG_WARN("Could not derive PointCloud colors from SH0: {}", e.what());
                }
            }

            return std::make_shared<lfs::core::PointCloud>(std::move(means), std::move(colors));
        }

        // Mesh colors are linear, the point cloud stores display values: same 2.2 encode as the mesh viewer.
        std::shared_ptr<lfs::core::PointCloud> pointCloudPreviewFromMesh(const lfs::core::MeshData& mesh) {
            assert(mesh.vertices.ndim() == 2 && mesh.vertices.size(1) == 3);
            const auto n = static_cast<size_t>(mesh.vertex_count());
            auto means = mesh.vertices.cpu().contiguous();
            auto colors = mesh.has_colors()
                              ? (mesh.colors.cpu().slice(1, 0, 3).clamp(0.0f, 1.0f).pow(1.0f / 2.2f) * 255.0f + 0.5f)
                                    .to(lfs::core::DataType::UInt8)
                                    .contiguous()
                              : lfs::core::Tensor::full({n, 3}, 255.0f, lfs::core::Device::CPU,
                                                        lfs::core::DataType::UInt8);
            assert(colors.size(0) == n && colors.size(1) == 3);
            return std::make_shared<lfs::core::PointCloud>(std::move(means), std::move(colors));
        }

        // Mesh2Splat emits one splat per texel of a square raster over the mesh bounds, so the
        // count grows with the square of the resolution. Refitting the resolution keeps the
        // whole surface covered within the budget, where dropping random splats leaves holes.
        lfs::Result<std::unique_ptr<lfs::core::SplatData>> splatsFromInitMesh(
            const lfs::core::MeshData& mesh,
            const std::filesystem::path& init_file,
            const int resolution,
            const int64_t budget) {
            lfs::core::Mesh2SplatOptions options;
            options.resolution_target = resolution;
            auto converted = lfs::rendering::mesh_to_splat(mesh, options);
            while (converted && budget > 0 && static_cast<int64_t>((*converted)->size()) > budget &&
                   options.resolution_target > lfs::core::Mesh2SplatOptions::kMinResolution) {
                const double shrink = std::sqrt(static_cast<double>(budget) / static_cast<double>((*converted)->size()));
                const int fitted_resolution = std::clamp(static_cast<int>(options.resolution_target * shrink),
                                                         lfs::core::Mesh2SplatOptions::kMinResolution,
                                                         options.resolution_target - 1);
                LOG_INFO("Mesh init: {} splats at resolution {} exceed the budget of {}, converting at resolution {}",
                         (*converted)->size(), options.resolution_target, budget, fitted_resolution);
                options.resolution_target = fitted_resolution;
                converted.value().reset();
                converted = lfs::rendering::mesh_to_splat(mesh, options);
            }
            if (!converted) {
                return initFileError(std::format("Failed to convert mesh '{}' to splats: {}",
                                                 lfs::core::path_to_utf8(init_file), converted.error()));
            }
            LOG_INFO("Mesh init: {} splats from {} triangles in {} (resolution {})",
                     (*converted)->size(), mesh.face_count(), lfs::core::path_to_utf8(init_file.filename()),
                     options.resolution_target);
            return std::move(*converted);
        }

        void warnIfMeshResolutionIgnored(const lfs::core::param::OptimizationParameters& opt) {
            if (opt.init_mesh_resolution != lfs::core::Mesh2SplatOptions{}.resolution_target) {
                LOG_WARN("init_mesh_resolution {} is ignored: it only applies when the init file is a mesh",
                         opt.init_mesh_resolution);
            }
        }

        // The init mesh is parsed once, by the import worker or the preview, and kept until training
        // start converts it; a changed write time means the file was edited in between.
        class PendingInitMesh {
        public:
            void keep(const std::filesystem::path& path, std::shared_ptr<lfs::core::MeshData> mesh) {
                std::lock_guard lock(mutex_);
                path_ = path;
                write_time_ = writeTime(path);
                mesh_ = std::move(mesh);
            }

            void clear() { keep({}, nullptr); }

            [[nodiscard]] std::shared_ptr<lfs::core::MeshData> peek(const std::filesystem::path& path) {
                std::lock_guard lock(mutex_);
                return matches(path) ? mesh_ : nullptr;
            }

            [[nodiscard]] std::shared_ptr<lfs::core::MeshData> take(const std::filesystem::path& path) {
                std::lock_guard lock(mutex_);
                const bool match = matches(path);
                auto mesh = std::move(mesh_);
                return match ? mesh : nullptr;
            }

        private:
            [[nodiscard]] bool matches(const std::filesystem::path& path) const {
                const auto now = writeTime(path);
                return mesh_ && path == path_ && (!now || now == write_time_);
            }

            static std::optional<std::filesystem::file_time_type> writeTime(const std::filesystem::path& path) {
                std::error_code error;
                const auto time = lfs::core::native_fs::last_write_time(path, error);
                return error ? std::nullopt : std::optional{time};
            }

            std::mutex mutex_;
            std::filesystem::path path_;
            std::optional<std::filesystem::file_time_type> write_time_;
            std::shared_ptr<lfs::core::MeshData> mesh_;
        };

        PendingInitMesh& pendingInitMesh() {
            static PendingInitMesh pending;
            return pending;
        }

        lfs::Result<std::shared_ptr<lfs::core::PointCloud>>
        loadInitReplacementPointCloud(const std::filesystem::path& init_file, const bool keep_mesh = false) {
            const auto filename = lfs::core::path_to_utf8(init_file.filename());
            const auto path_utf8 = lfs::core::path_to_utf8(init_file);

            if (const auto pending = keep_mesh ? pendingInitMesh().peek(init_file) : nullptr) {
                LOG_INFO("Init {} points from mesh vertices of {} (preview)", pending->vertex_count(), filename);
                return pointCloudPreviewFromMesh(*pending);
            }

            if (isPlainPointCloudPly(init_file)) {
                auto pc_result = lfs::io::load_ply_point_cloud(init_file);
                if (!pc_result) {
                    return initFileError(
                        std::format("Failed to load '{}': {}", path_utf8, pc_result.error()));
                }
                if (pc_result->size() <= 0) {
                    return initFileError(std::format("'{}' contains no points", path_utf8));
                }
                LOG_INFO("Init {} points from {} (replaces points3D)", pc_result->size(), filename);
                return std::make_shared<lfs::core::PointCloud>(std::move(*pc_result));
            }

            auto loader = lfs::io::Loader::create();
            auto init_result = loader->load(init_file);
            if (!init_result) {
                return initFileError(std::format(
                    "Failed to load '{}': {}", path_utf8, init_result.error().format()));
            }

            if (const auto* mesh_ptr = std::get_if<std::shared_ptr<lfs::core::MeshData>>(&init_result->data);
                mesh_ptr && *mesh_ptr) {
                auto preview = pointCloudPreviewFromMesh(**mesh_ptr);
                if (keep_mesh)
                    pendingInitMesh().keep(init_file, *mesh_ptr);
                LOG_INFO("Init {} points from mesh vertices of {} (preview)", preview->size(), filename);
                return preview;
            }

            auto* splat_ptr = std::get_if<std::shared_ptr<lfs::core::SplatData>>(&init_result->data);
            if (!splat_ptr || !*splat_ptr) {
                return initFileError(std::format("'{}': invalid SplatData", path_utf8));
            }

            if ((*splat_ptr)->playback_timeline)
                return initFileError("A splat with a clip schedule cannot initialize training");
            auto preview = pointCloudPreviewFromSplat(**splat_ptr);
            if (!preview || preview->size() <= 0) {
                return initFileError(std::format("'{}' contains no points", path_utf8));
            }
            LOG_INFO("Init {} points from splat {} (preview)", preview->size(), filename);
            return preview;
        }

        glm::vec3 centralizedDatasetOrigin(const std::optional<lfs::io::ImportGeoreference>& georeference) {
            if (!georeference) {
                return glm::vec3{0.0f};
            }
            using Provenance = lfs::io::ImportWorldOriginProvenance;
            if (georeference->world_origin_provenance != Provenance::CentralizeByCameras &&
                georeference->world_origin_provenance != Provenance::CentralizeByPointCloud) {
                return glm::vec3{0.0f};
            }
            const auto& origin = georeference->world_origin;
            return {static_cast<float>(origin[0]), static_cast<float>(origin[1]), static_cast<float>(origin[2])};
        }

        void centerInitializationMeans(lfs::core::Tensor& means, const glm::vec3& origin) {
            if (origin == glm::vec3{0.0f}) {
                return;
            }
            const auto shift = lfs::core::Tensor::from_vector(
                std::vector<float>{origin.x, origin.y, origin.z}, {3}, means.device());
            means = means - shift;
        }

        lfs::Result<void> attachDatasetPointCloud(
            const lfs::core::param::TrainingParameters& params,
            lfs::core::Scene& scene,
            const lfs::core::NodeId dataset_id,
            const lfs::io::LoadedScene& data,
            const bool verbose) {
            std::shared_ptr<lfs::core::PointCloud> point_cloud;
            if (!params.init_path.has_value() || params.init_path->empty()) {
                pendingInitMesh().clear();
            }
            if (params.init_path.has_value() && !params.init_path->empty()) {
                auto loaded = loadInitReplacementPointCloud(lfs::core::utf8_to_path(*params.init_path), true);
                if (!loaded) {
                    return lfs::Status::failure(loaded.error());
                }
                point_cloud = std::move(*loaded);
                centerInitializationMeans(point_cloud->means, scene.getTrainingDataOrigin());
            } else if (data.point_cloud && data.point_cloud->size() > 0) {
                point_cloud = data.point_cloud;
            } else {
                LOG_WARN("No sparse points available; using random initialization with {} points and extent {}",
                         params.optimization.init_num_pts, params.optimization.init_extent);
                point_cloud = createRandomPointCloud(params);
                if (verbose) {
                    LOG_INFO("Adding {} random points to scene", point_cloud->size());
                }
            }

            scene.setInitialPointCloud(point_cloud);
            scene.addPointCloud("PointCloud", point_cloud, dataset_id);
            return {};
        }

        bool evalMaskNeedsInitialPoints(const lfs::core::param::TrainingParameters& params) {
            return params.optimization.enable_eval &&
                   lfs::core::param::is_eval_mask_points(params.optimization.eval_mask);
        }

        TrainingModelGraphInstall makeGraphInstall(const TrainingModelGraphCapture& context,
                                                   std::unique_ptr<lfs::core::SplatData> model) {
            TrainingModelGraphInstall install;
            install.model = std::move(model);
            install.parent_id = context.parent_id;
            install.point_cloud_node_id = context.point_cloud_node_id;
            install.node_transform = context.node_transform;
            install.roi_identity = context.roi_identity;
            install.has_preserved_cropbox = context.has_preserved_cropbox;
            install.preserved_cropbox_data = context.preserved_cropbox_data;
            install.preserved_cropbox_transform = context.preserved_cropbox_transform;
            install.preserved_crop_polygon = context.preserved_crop_polygon;
            install.preserved_crop_polygon_transform = context.preserved_crop_polygon_transform;
            return install;
        }

        std::expected<TrainingModelGraphInstall, std::string> loadGaussianInitModel(
            const lfs::core::param::TrainingParameters& params,
            lfs::core::Scene& scene,
            const std::filesystem::path& init_file,
            const TrainingModelGraphCapture* graph_capture,
            const int64_t added_splat_count) {
            std::unique_ptr<lfs::core::SplatData> model;
            auto mesh = pendingInitMesh().take(init_file);
            if (!mesh) {
                auto loader = lfs::io::Loader::create();
                auto init_result = loader->load(init_file);
                if (!init_result) {
                    return std::unexpected(std::string(initFileError(std::format(
                                                                         "Failed to load '{}': {}",
                                                                         lfs::core::path_to_utf8(init_file),
                                                                         init_result.error().format()))
                                                           .user_message()));
                }
                if (auto* mesh_ptr = std::get_if<std::shared_ptr<lfs::core::MeshData>>(&init_result->data);
                    mesh_ptr && *mesh_ptr) {
                    mesh = std::move(*mesh_ptr);
                } else {
                    auto* splat_ptr = std::get_if<std::shared_ptr<lfs::core::SplatData>>(&init_result->data);
                    if (!splat_ptr || !*splat_ptr) {
                        return std::unexpected(std::string(initFileError(std::format(
                                                                             "'{}': invalid SplatData",
                                                                             lfs::core::path_to_utf8(init_file)))
                                                               .user_message()));
                    }
                    warnIfMeshResolutionIgnored(params.optimization);
                    if ((*splat_ptr)->playback_timeline)
                        return std::unexpected("A splat with a clip schedule cannot initialize training");
                    model = std::make_unique<lfs::core::SplatData>(std::move(**splat_ptr));
                }
            }
            if (mesh) {
                const int max_cap = params.optimization.max_cap;
                auto converted = splatsFromInitMesh(*mesh, init_file, params.optimization.init_mesh_resolution,
                                                    max_cap > 0 ? max_cap - added_splat_count : 0);
                if (!converted) {
                    return std::unexpected(std::string(converted.error().user_message()));
                }
                model = std::move(*converted);
            }

            centerInitializationMeans(model->means(), graph_capture
                                                          ? graph_capture->training_data_origin
                                                          : scene.getTrainingDataOrigin());
            const lfs::core::Tensor scene_center =
                graph_capture
                    ? graph_capture->scene_center
                    : scene.getSceneCenter();
            recomputeInitSplatSceneScale(*model, scene_center, init_file);
            applyTrainingSHDegree(*model, params.optimization.sh_degree);
            LOG_INFO("Loaded {} gaussians from {} (sh={})",
                     model->size(),
                     lfs::core::path_to_utf8(init_file.filename()),
                     model->get_max_sh_degree());

            return makeGraphInstall(graph_capture ? *graph_capture : captureTrainingModelGraph(scene),
                                    std::move(model));
        }

        std::expected<std::unique_ptr<lfs::core::SplatData>, std::string> loadAddedSplat(
            const std::filesystem::path& path,
            const int target_degree) {
            auto loader = lfs::io::Loader::create();
            auto load_result = loader->load(path);
            if (!load_result) {
                return std::unexpected(std::format("Failed to load added splat '{}': {}",
                                                   lfs::core::path_to_utf8(path),
                                                   load_result.error().format()));
            }

            auto* splat_ptr = std::get_if<std::shared_ptr<lfs::core::SplatData>>(&load_result->data);
            if (!splat_ptr || !*splat_ptr) {
                return std::unexpected(std::format("'{}' is not a supported splat file",
                                                   lfs::core::path_to_utf8(path)));
            }

            if ((*splat_ptr)->playback_timeline)
                return std::unexpected("A splat with a clip schedule cannot be added to training");
            auto model = std::make_unique<lfs::core::SplatData>(std::move(**splat_ptr));
            applyTrainingSHDegree(*model, target_degree);
            LOG_INFO("Loaded added splat {}: {} Gaussians (sh={})",
                     lfs::core::path_to_utf8(path.filename()),
                     model->size(),
                     model->get_max_sh_degree());
            return std::move(model);
        }

        // Replaces `model` by `parts` merged in their order. It keeps the model's scene scale so the means LR stays tied to
        // the dataset scale.
        [[nodiscard]] bool replaceWithMerged(
            lfs::core::SplatData& model,
            const std::vector<std::pair<const lfs::core::SplatData*, glm::mat4>>& parts,
            std::vector<lfs::core::SplatData::FrozenRange> frozen_ranges,
            const int sh_degree) {
            auto merged = lfs::core::Scene::mergeSplatsWithTransforms(parts);
            if (!merged) {
                return false;
            }
            lfs::core::SplatData merged_with_base_scale(
                merged->get_max_sh_degree(),
                std::move(merged->means_raw()),
                std::move(merged->sh0_raw()),
                std::move(merged->shN_raw()),
                std::move(merged->scaling_raw()),
                std::move(merged->rotation_raw()),
                std::move(merged->opacity_raw()),
                model.get_scene_scale(),
                lfs::core::SplatData::ShNLayout::Swizzled);
            merged_with_base_scale.set_active_sh_degree(merged->get_active_sh_degree());
            merged_with_base_scale.set_antialiased(merged->is_antialiased());
            applyTrainingSHDegree(merged_with_base_scale, sh_degree);
            merged_with_base_scale.set_frozen_ranges(std::move(frozen_ranges));
            model = std::move(merged_with_base_scale);
            return true;
        }

        // Noise guided splatting: the noise infill of the mesh's interior leads the model, frozen. Frozen rows are never
        // removed and compaction keeps the order, so the noise stays rows [0, count).
        lfs::Result<void> prependNoiseInfill(
            const lfs::core::param::TrainingParameters& params,
            lfs::core::SplatData& model,
            const glm::vec3& dataset_origin) {
            const auto& opt = params.optimization;
            // A scored model needs no noise of its own: with --eval-green-infill the evaluator builds its own.
            if (opt.noise_infill_mesh.empty() || params.evaluate_only || noise_infill_rows(model) > 0) {
                return {};
            }
            auto noise = load_noise_infill(lfs::core::utf8_to_path(opt.noise_infill_mesh),
                                           {dataset_origin.x, dataset_origin.y, dataset_origin.z});
            if (!noise) {
                return lfs::Result<void>::failure(std::move(noise.error()));
            }
            if (noise_infill_start_iteration(opt) > 0) {
                noise->opacity_raw().fill_(kHiddenOpacity);
            }
            const size_t count = static_cast<size_t>(noise->size());
            std::vector<lfs::core::SplatData::FrozenRange> frozen_ranges{{0, count}};
            for (const auto& range : model.frozen_ranges()) {
                frozen_ranges.push_back({range.start + count, range.count});
            }
            if (!replaceWithMerged(model, {{&*noise, glm::mat4{1.0f}}, {&model, glm::mat4{1.0f}}},
                                   std::move(frozen_ranges), opt.sh_degree)) {
                return lfs::Result<void>::failure(initFileError("Failed to merge the noise infill into the training model"));
            }
            return {};
        }

        lfs::Result<std::vector<std::unique_ptr<lfs::core::SplatData>>> loadAddedSplats(
            const lfs::core::param::TrainingParameters& params) {
            std::vector<std::unique_ptr<lfs::core::SplatData>> added;
            if (params.add_splats_applied)
                return added;
            for (const auto& path : params.add_splat_paths) {
                auto splat = loadAddedSplat(path, params.optimization.sh_degree);
                if (!splat)
                    return initFileError(std::move(splat.error()));
                added.push_back(std::move(*splat));
            }
            return added;
        }

        std::expected<void, std::string> appendAddedSplats(
            const lfs::core::param::TrainingParameters& params,
            lfs::core::SplatData& model,
            const glm::vec3& dataset_origin,
            std::vector<std::unique_ptr<lfs::core::SplatData>> preloaded = {}) {
            if (params.add_splat_paths.empty() || params.add_splats_applied) {
                return {};
            }

            applyTrainingSHDegree(model, params.optimization.sh_degree);

            const size_t base_count = static_cast<size_t>(model.size());
            size_t added_count = 0;
            size_t frozen_count = 0;
            std::vector<lfs::core::SplatData::FrozenRange> frozen_ranges = model.frozen_ranges();
            std::vector<std::unique_ptr<lfs::core::SplatData>> owned_added_splats;
            owned_added_splats.reserve(params.add_splat_paths.size());

            std::vector<std::pair<const lfs::core::SplatData*, glm::mat4>> splats;
            splats.reserve(params.add_splat_paths.size() + 1);
            splats.emplace_back(&model, glm::mat4{1.0f});

            for (size_t i = 0; i < params.add_splat_paths.size(); ++i) {
                std::unique_ptr<lfs::core::SplatData> added;
                if (i < preloaded.size()) {
                    added = std::move(preloaded[i]);
                } else {
                    auto loaded = loadAddedSplat(params.add_splat_paths[i], params.optimization.sh_degree);
                    if (!loaded) {
                        return std::unexpected(loaded.error());
                    }
                    added = std::move(*loaded);
                }
                centerInitializationMeans(added->means(), dataset_origin);

                const size_t count = static_cast<size_t>(added->size());
                if (i < params.add_splat_freeze.size() && params.add_splat_freeze[i] && count > 0) {
                    frozen_ranges.push_back({base_count + added_count, count});
                    frozen_count += count;
                }
                added_count += count;
                splats.emplace_back(added.get(), glm::mat4{1.0f});
                owned_added_splats.push_back(std::move(added));
            }

            const size_t merged_count = base_count + added_count;
            const int max_cap = params.optimization.max_cap;
            if (max_cap > 0 && merged_count > static_cast<size_t>(max_cap)) {
                return std::unexpected(std::format(
                    "Added splats contain {} Gaussians for a total of {}, exceeding --max-cap {}. "
                    "Increase --max-cap or add fewer splats.",
                    added_count, merged_count, max_cap));
            }

            if (!replaceWithMerged(model, splats, std::move(frozen_ranges), params.optimization.sh_degree)) {
                return std::unexpected("Failed to merge added splats into training model");
            }

            LOG_INFO("Added {} splat file{} to training model: {} + {} -> {} Gaussians",
                     params.add_splat_paths.size(),
                     params.add_splat_paths.size() == 1 ? "" : "s",
                     base_count,
                     added_count,
                     model.size());
            if (frozen_count > 0) {
                LOG_INFO("Marked {} added Gaussian{} as frozen",
                         frozen_count,
                         frozen_count == 1 ? "" : "s");
            }
            return {};
        }

        [[nodiscard]] bool isAllocatorBackedTrainingTensorReady(const lfs::core::Tensor& tensor,
                                                                const size_t required_capacity) {
            if (!tensor.is_valid() || tensor.numel() == 0) {
                return required_capacity == 0;
            }
            if (!tensor.is_external_storage() || tensor.capacity() < required_capacity) {
                return false;
            }
            const auto kind = tensor.external_storage_kind();
            return kind == "vulkan_external_buffer" || kind == "splat.exportable";
        }

        std::expected<void, std::string> migrateTrainingModelToAllocatorImpl(
            const lfs::core::param::TrainingParameters& params,
            lfs::core::SplatData& model,
            const lfs::core::SplatTensorAllocator& tensor_allocator,
            const bool force_reallocation) {
            if (!tensor_allocator) {
                return {};
            }

            const size_t n = static_cast<size_t>(model.size());

            // exportable blocks commit live-N + headroom, not max_cap.
            // Requiring capacity >= max_cap made readiness always fail (allocator
            // clamps to the committed row budget), so every strategy step rebuilt
            // SplatData and wiped capacity_ensure → densify abort.
            //
            // Kind note: CUDA-only views use "splat.exportable"; the GUI interop
            // allocator tags the same clamped VMM block as "vulkan_external_buffer".
            // Treat both as live-N when committed capacity is below max_cap.
            const size_t configured_max =
                params.optimization.max_cap > 0
                    ? std::max<size_t>(static_cast<size_t>(params.optimization.max_cap), n)
                    : 0;
            const auto means_kind =
                model.means_raw().is_valid() ? model.means_raw().external_storage_kind()
                                             : std::string{};
            const bool exportable_or_interop =
                means_kind == "splat.exportable" || means_kind == "vulkan_external_buffer";
            const bool exportable_live_n =
                model.means_raw().is_valid() && model.means_raw().is_external_storage() &&
                exportable_or_interop && model.means_raw().capacity() > 0 &&
                (configured_max == 0 || model.means_raw().capacity() < configured_max);
            // For exportable live-N: stay on the current committed capacity (growth
            // is capacity_ensure's job). For other external kinds: target max_cap.
            const size_t target_capacity =
                exportable_live_n
                    ? std::max<size_t>(model.means_raw().capacity(), n)
                    : (configured_max > 0
                           ? configured_max
                           : std::max<size_t>(model.means_raw().capacity(), n));
            const auto layout_rest = static_cast<std::uint32_t>(model.max_sh_coeffs_rest());
            // Exportable/GUI path stores pad-dropped q16 codes; headless non-exportable
            // may still be float4-swizzle until quant. Size the readiness check from
            const bool shN_is_q16 = model.shN_value_quantized();
            // Single-buffer design: q16 is steady-state (always-commit). Densify
            // may hold a barrier-transient float workspace outside the exportable
            // block under render_mutex exclusive. Treat that float as migrate-ready
            // so ensureModel never remigrates/re-encodes mid-barrier.
            // commit restores q16 before the barrier ends.
            const bool shN_float_densify_workspace =
                layout_rest > 0 && model.shN_raw().is_valid() &&
                model.shN_raw().dtype() == lfs::core::DataType::Float32 && !shN_is_q16;
            const size_t target_shN_capacity =
                layout_rest == 0
                    ? 0
                    : (shN_is_q16
                           ? lfs::core::sh_value_quant::sh_value_u16_count(target_capacity, layout_rest)
                           : lfs::core::sh_swizzled_float_count(target_capacity, layout_rest));
            const size_t target_bounds_capacity =
                shN_is_q16 ? lfs::core::sh_value_quant::n_bounds_for_prims(target_capacity) * 2u
                           : 0;

            const bool shN_ready =
                target_shN_capacity == 0 || shN_float_densify_workspace ||
                isAllocatorBackedTrainingTensorReady(model.shN_raw(), target_shN_capacity);
            const bool bounds_ready =
                target_bounds_capacity == 0 || shN_float_densify_workspace ||
                isAllocatorBackedTrainingTensorReady(model.shN_value_bounds(),
                                                     target_bounds_capacity);

            const bool already_allocator_backed =
                isAllocatorBackedTrainingTensorReady(model.means_raw(), target_capacity) &&
                isAllocatorBackedTrainingTensorReady(model.sh0_raw(), target_capacity) &&
                isAllocatorBackedTrainingTensorReady(model.scaling_raw(), target_capacity) &&
                isAllocatorBackedTrainingTensorReady(model.rotation_raw(), target_capacity) &&
                isAllocatorBackedTrainingTensorReady(model.opacity_raw(), target_capacity) &&
                shN_ready && bounds_ready;
            if (already_allocator_backed && !force_reallocation) {
                model.set_tensor_allocator(tensor_allocator);
                return {};
            }

            try {
                // model = move(migrated) replaces private hooks; transfer densify grow.
                auto capacity_ensure = model.release_capacity_ensure();

                const int max_sh = model.get_max_sh_degree();
                const int active_sh = model.get_active_sh_degree();
                const float scene_scale = model.get_scene_scale();
                const bool antialiased = model.is_antialiased();
                auto frozen_ranges = model.frozen_ranges();
                lfs::core::Tensor deleted = model.has_deleted_mask() ? model.deleted() : lfs::core::Tensor{};
                lfs::core::Tensor densification_info = model._densification_info;
                lfs::core::Tensor max_screen_share = model._max_screen_share;

                const auto copy_param =
                    [&](const lfs::core::Tensor& source,
                        const lfs::core::TensorShape& shape,
                        const size_t capacity,
                        const std::string_view name) -> lfs::core::Tensor {
                    lfs::core::Tensor source_cuda = source.device() == lfs::core::Device::CUDA
                                                        ? source
                                                        : source.cuda();
                    if (!source_cuda.is_contiguous()) {
                        source_cuda = source_cuda.contiguous();
                    }
                    lfs::core::Tensor dst = tensor_allocator(
                        shape,
                        capacity,
                        source_cuda.dtype(),
                        name);
                    dst.set_name(std::string{name});
                    dst.copy_from(source_cuda);
                    return dst;
                };

                lfs::core::Tensor means = copy_param(
                    model.means_raw(), model.means_raw().shape(), target_capacity, "SplatData.means");
                lfs::core::Tensor sh0 = copy_param(
                    model.sh0_raw(), model.sh0_raw().shape(), target_capacity, "SplatData.sh0");
                lfs::core::Tensor scaling = copy_param(
                    model.scaling_raw(), model.scaling_raw().shape(), target_capacity, "SplatData.scaling");
                lfs::core::Tensor rotation = copy_param(
                    model.rotation_raw(), model.rotation_raw().shape(), target_capacity, "SplatData.rotation");
                lfs::core::Tensor opacity = copy_param(
                    model.opacity_raw(), model.opacity_raw().shape(), target_capacity, "SplatData.opacity");

                lfs::core::Tensor shN;
                lfs::core::Tensor shN_bounds;
                bool need_q16_encode = false;
                if (layout_rest > 0 && model.shN_raw().is_valid() && model.shN_raw().numel() > 0) {
                    const size_t float_cap =
                        lfs::core::sh_swizzled_float_count(target_capacity, layout_rest);
                    const size_t q16_cap =
                        lfs::core::sh_value_quant::sh_value_u16_count(target_capacity, layout_rest);
                    const size_t bounds_cap =
                        lfs::core::sh_value_quant::n_bounds_for_prims(target_capacity) * 2u;

                    if (model.shN_value_quantized()) {
                        // Pad-dropped q16 codes + bounds → exportable/view target.
                        shN = copy_param(
                            model.shN_raw(), model.shN_raw().shape(), q16_cap, "SplatData.shN");
                        if (model.shN_value_bounds().is_valid() &&
                            model.shN_value_bounds().numel() > 0) {
                            shN_bounds = copy_param(
                                model.shN_value_bounds(),
                                model.shN_value_bounds().shape(),
                                bounds_cap,
                                "SplatData.shN_value_bounds");
                        }
                    } else {
                        // Try float topology install. Real SplatExportableStorage
                        // forces Float16 and clamps capacity to q16 cells — and rejects
                        // the swizzled float shape outright when live-N cells exceed the
                        // pad-dropped region — detect that and re-encode instead of
                        // bitcasting float into half.
                        lfs::core::Tensor src_float = model.shN_raw();
                        if (src_float.device() != lfs::core::Device::CUDA) {
                            src_float = src_float.cuda();
                        }
                        if (!src_float.is_contiguous()) {
                            src_float = src_float.contiguous();
                        }
                        lfs::core::Tensor installed;
                        try {
                            installed = tensor_allocator(src_float.shape(),
                                                         float_cap,
                                                         lfs::core::DataType::Float32,
                                                         "SplatData.shN");
                        } catch (const lfs::core::ShareableAllocationLimitError& error) {
                            LOG_INFO("Float shN install rejected by shareable allocation limit ({}); "
                                     "re-encoding to q16 instead",
                                     error.what());
                        } catch (const std::exception& error) {
                            // Exportable q16 region rejects the swizzled float shape when
                            // live-N cells exceed the pad-dropped capacity; same fallback
                            // as the Float16/clamp detection below.
                            LOG_DEBUG("Float shN install rejected by allocator ({}); "
                                      "re-encoding to q16 instead",
                                      error.what());
                        }
                        const bool landed_in_q16_exportable =
                            !installed.is_valid() ||
                            installed.dtype() == lfs::core::DataType::Float16 ||
                            installed.capacity() < float_cap;
                        if (landed_in_q16_exportable) {
                            shN = std::move(src_float);
                            need_q16_encode = true;
                        } else {
                            installed.set_name("SplatData.shN");
                            installed.copy_from(src_float);
                            shN = std::move(installed);
                        }
                    }
                }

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
                if (densification_info.is_valid()) {
                    migrated._densification_info = std::move(densification_info);
                }
                if (max_screen_share.is_valid()) {
                    migrated._max_screen_share = std::move(max_screen_share);
                }
                migrated.set_frozen_ranges(std::move(frozen_ranges));
                migrated.temporal_rows = std::move(model.temporal_rows);
                migrated.temporal_time_range = model.temporal_time_range;
                migrated.playback_timeline = std::move(model.playback_timeline);
                model = std::move(migrated);
                model.set_tensor_allocator(tensor_allocator);
                if (capacity_ensure) {
                    model.set_capacity_ensure(std::move(capacity_ensure));
                }
                // Encode float/f16 rest into exportable q16 when the target block
                // is pad-dropped (probe above detected Float16-clamped ShN).
                // Single-buffer: cold migrate and any force rebuild land q16.
                if (need_q16_encode && model.shN_raw().is_valid() &&
                    !model.shN_value_quantized()) {
                    (void)lfs::training::sh_value::apply_shN_value_quant(model);
                }
                lfs::core::Tensor::trim_memory_pool();
            } catch (const std::exception& e) {
                return std::unexpected(std::format(
                    "Failed to migrate training SplatData to Vulkan-external storage: {}",
                    e.what()));
            }

            return {};
        }
    } // namespace

    std::expected<void, std::string> migrateTrainingModelToAllocator(
        const lfs::core::param::TrainingParameters& params,
        lfs::core::SplatData& model,
        const lfs::core::SplatTensorAllocator& tensor_allocator,
        const bool force_reallocation) {
        return migrateTrainingModelToAllocatorImpl(params, model, tensor_allocator, force_reallocation);
    }

    static lfs::io::Result<lfs::io::LoadResult> loadTrainingDataWithSeedPolicy(
        const lfs::core::param::TrainingParameters& params,
        const std::stop_token stop,
        const bool allow_random_seed,
        const bool load_seed_points = true,
        const std::span<const lfs::io::ColmapTimedObservation> colmap_observations = {}) {

        auto data_loader = lfs::io::Loader::create();

        const auto& data_path = params.dataset.data_path;
        lfs::io::LoadOptions load_options{
            .resize_factor = params.dataset.resize_factor,
            .max_width = params.dataset.max_width,
            .images_folder = params.dataset.images,
            .min_track_length = effectiveMinTrackLengthForLoad(params),
            .validate_only = false,
            .load_masks = params.optimization.mask_mode != lfs::core::param::MaskMode::None,
            .load_depths = training_depth_priors_enabled(params.optimization),
            .load_normals = training_normal_priors_enabled(params.optimization) || params.optimization.enable_eval,
            .normal_auto_generate = params.optimization.normal_auto_generate,
            .depth_auto_generate = training_depth_auto_generate_enabled(params.optimization),
            .centralize = parse_centralize(params.dataset.centralize_dataset),
            .progress = [&data_path](float percentage, const std::string& message) {
                LOG_DEBUG("[{:5.1f}%] {}", percentage, message);
                lfs::core::events::state::DatasetLoadProgress{
                    .path = data_path,
                    .progress = percentage,
                    .step = message}
                    .emit(); },
            .allow_random_seed = allow_random_seed,
            .load_seed_points = load_seed_points,
            .colmap_timed_observations = {colmap_observations.begin(), colmap_observations.end()},
            .camera_masks = params.dataset.camera_masks};
        if (stop.stop_possible())
            load_options.cancel_requested = [stop] { return stop.stop_requested(); };

        LOG_INFO("Loading dataset from: {}", lfs::core::path_to_utf8(params.dataset.data_path));
        auto result = data_loader->load(params.dataset.data_path, load_options);
        return result;
    }

    lfs::io::Result<lfs::io::LoadResult> loadTrainingData(
        const lfs::core::param::TrainingParameters& params, const std::stop_token stop) {
        return loadTrainingDataWithSeedPolicy(params, stop, true);
    }

    static std::expected<std::vector<TemporalTrainingFrame>, lfs::Error> loadSynchronizedColmapCapture(
        const core::param::TrainingParameters& params,
        const std::span<const TemporalCaptureFrame> frames,
        const std::stop_token stop, const bool load_seed_points) {
        const auto& capture = *frames.front().colmap;
        const auto& root = frames.front().dataset;
        const auto invalid = [](std::string message) {
            return std::unexpected(lfs::make_error({.code = lfs::ErrorCode::InvalidArgument,
                                                    .domain = lfs::ErrorDomain::Training,
                                                    .user_message = std::move(message),
                                                    .detection = LFS_SOURCE_SITE_CURRENT()}));
        };
        const auto cancelled = [] {
            return std::unexpected(lfs::make_error({.code = lfs::ErrorCode::Cancelled,
                                                    .domain = lfs::ErrorDomain::Training,
                                                    .user_message = "Capture loading cancelled",
                                                    .detection = LFS_SOURCE_SITE_CURRENT()}));
        };
        if (capture.cameras.size() > static_cast<std::size_t>(std::numeric_limits<int>::max()) / frames.size())
            return invalid("Synchronized COLMAP observation count exceeds the supported range");

        const auto relative_images = core::utf8_to_path(params.dataset.images);
        const auto image_root = root / relative_images;
        std::vector<lfs::io::ColmapTimedObservation> observations;
        observations.reserve(capture.cameras.size() * frames.size());
        std::vector<std::uint64_t> reference_numbers;
        std::vector<std::filesystem::path> seed_stems;
        for (const auto& camera : capture.cameras) {
            if (stop.stop_requested())
                return cancelled();
            const auto directory = core::utf8_to_path(camera);
            const auto folder = image_root / directory;
            std::error_code ec;
            auto entries = core::native_fs::directory_iterator(folder, ec);
            if (ec)
                return invalid(std::format("Cannot list COLMAP camera '{}' in '{}'", camera, core::path_to_utf8(folder)));
            std::map<std::uint64_t, std::filesystem::path> images;
            for (const auto end = std::filesystem::directory_iterator{}; entries != end; entries.increment(ec)) {
                if (ec)
                    break;
                if (stop.stop_requested())
                    return cancelled();
                const auto& entry = *entries;
                if (!lfs::io::is_image_file(entry.path()))
                    continue;
                if (!core::native_fs::entry_is_regular_file(folder, entry))
                    return invalid(std::format("COLMAP observation '{}' is not a regular file", core::path_to_utf8(entry.path())));
                const auto filename = entry.path().filename();
                const auto stem = core::path_to_utf8(filename.stem());
                std::uint64_t number = 0;
                const auto [number_end, error] = std::from_chars(stem.data(), stem.data() + stem.size(), number);
                if (error != std::errc{} || number_end != stem.data() + stem.size() ||
                    !images.emplace(number, filename).second)
                    return invalid(std::format("Invalid or duplicate numbered image '{}' for COLMAP camera '{}'",
                                               core::path_to_utf8(filename), camera));
            }
            if (ec)
                return invalid(std::format("Cannot list all images for COLMAP camera '{}': {}", camera, ec.message()));
            if (images.size() != capture.frame_count)
                return invalid(std::format("COLMAP camera '{}' has {} images for {} timestamps",
                                           camera, images.size(), capture.frame_count));

            const bool first_camera = reference_numbers.empty();
            std::size_t index = 0;
            auto active = frames.begin();
            for (const auto& [number, filename] : images) {
                if (first_camera) {
                    if (!reference_numbers.empty() && number - reference_numbers.back() != 1)
                        return invalid(std::format("COLMAP camera '{}' has a gap before image {}", camera, number));
                    reference_numbers.push_back(number);
                } else if (reference_numbers[index] != number) {
                    return invalid(std::format("COLMAP camera '{}' has image {} where image {} is expected",
                                               camera, number, reference_numbers[index]));
                }
                if (active != frames.end() && static_cast<std::size_t>(active->frame) == index) {
                    const auto relative_image = (directory / filename).generic_u8string();
                    observations.push_back({camera, {relative_image.begin(), relative_image.end()}, active->seconds});
                    if (first_camera)
                        seed_stems.push_back(filename.stem());
                    ++active;
                }
                ++index;
            }
            if (active != frames.end())
                return invalid(std::format("COLMAP camera '{}' could not resolve capture index {}", camera, active->frame));
        }

        std::vector<std::pair<std::size_t, std::filesystem::path>> timed_seeds;
        if (load_seed_points) {
            for (std::size_t i = 0; i < seed_stems.size(); ++i) {
                if (stop.stop_requested())
                    return cancelled();
                auto seed = root / "pcds" / seed_stems[i];
                seed += ".ply";
                if (core::native_fs::is_regular_file(seed))
                    timed_seeds.emplace_back(i, std::move(seed));
            }
        }

        auto colmap_params = params;
        colmap_params.dataset.data_path = root;
        colmap_params.dataset.centralize_dataset = "off";
        auto loaded = loadTrainingDataWithSeedPolicy(colmap_params, stop, false,
                                                     load_seed_points && timed_seeds.empty(), observations);
        if (!loaded)
            return std::unexpected(lfs::io::to_lfs_error(loaded.error(), LFS_SOURCE_SITE_CURRENT()));
        auto* capture_scene = std::get_if<lfs::io::LoadedScene>(&loaded->data);
        if (loaded->georeference)
            return invalid("Synchronized COLMAP requires a local coordinate system shared by cameras and timed seeds");
        if (!capture_scene || capture_scene->cameras.size() != observations.size())
            return invalid("COLMAP calibration did not resolve every synchronized observation");
        for (const auto& warning : loaded->warnings)
            LOG_WARN("Synchronized COLMAP: {}", warning);

        std::vector<TemporalTrainingFrame> result;
        result.reserve(frames.size());
        for (const auto& frame : frames)
            result.push_back({frame.frame, frame.seconds, {}, loaded->images_have_alpha});
        for (auto& camera : capture_scene->cameras) {
            if (stop.stop_requested())
                return cancelled();
            if (!camera || !camera->has_image() || !camera->capture_seconds())
                return invalid("A synchronized COLMAP observation has no image or capture time");
            auto target = std::ranges::lower_bound(result, *camera->capture_seconds(), {}, &TemporalTrainingFrame::seconds);
            if (target == result.end() || target->seconds != *camera->capture_seconds())
                return invalid("A synchronized COLMAP observation has an unexpected capture time");
            target->capture.cameras.push_back(std::move(camera));
        }
        if (!load_seed_points)
            return result;

        const auto available_ram = lfs::io::get_available_physical_memory();
        const uint64_t seed_ram_budget =
            available_ram ? std::max<uint64_t>(available_ram / 4, uint64_t{512} << 20) : 0;
        uint64_t loaded_seed_bytes = 0;
        for (const auto& [index, seed] : timed_seeds) {
            if (stop.stop_requested())
                return cancelled();
            auto points = lfs::io::load_ply_point_cloud(seed, lfs::io::LoadOptions{
                                                                  .cancel_requested = [stop] { return stop.stop_requested(); }});
            if (stop.stop_requested())
                return cancelled();
            if (!points)
                return invalid(std::format("Cannot load synchronized COLMAP seed '{}': {}",
                                           core::path_to_utf8(seed), points.error()));
            const uint64_t cloud_bytes =
                (points->means.is_valid() ? points->means.bytes() : 0) +
                (points->colors.is_valid() ? points->colors.bytes() : 0);
            if (seed_ram_budget && cloud_bytes > seed_ram_budget - loaded_seed_bytes) {
                return std::unexpected(lfs::make_error({
                    .code = lfs::ErrorCode::ResourceExhausted,
                    .domain = lfs::ErrorDomain::Training,
                    .user_message = std::format(
                        "Synchronized COLMAP timed seeds exceed the host memory budget ({:.1f} MiB limit)",
                        static_cast<double>(seed_ram_budget) / (1024.0 * 1024.0)),
                    .detection = LFS_SOURCE_SITE_CURRENT(),
                }));
            }
            loaded_seed_bytes += cloud_bytes;
            result[index].capture.point_cloud = std::make_shared<core::PointCloud>(std::move(*points));
        }
        if (timed_seeds.empty())
            result.front().capture.point_cloud = std::move(capture_scene->point_cloud);
        return result;
    }

    static std::expected<std::vector<TemporalTrainingFrame>, lfs::Error> loadTemporalCapture(
        const lfs::core::param::TrainingParameters& params,
        const std::span<const TemporalCaptureFrame> frames,
        const std::stop_token stop, const bool load_seed_points = true) {
        if (!frames.empty() && frames.front().colmap)
            return loadSynchronizedColmapCapture(params, frames, stop, load_seed_points);

        auto frame_params = params;
        frame_params.dataset.centralize_dataset = "off";
        std::vector<TemporalTrainingFrame> result;
        result.reserve(frames.size());
        for (const auto& frame : frames) {
            if (stop.stop_requested())
                return std::unexpected(lfs::make_error({.code = lfs::ErrorCode::Cancelled,
                                                        .domain = lfs::ErrorDomain::Training,
                                                        .user_message = "Capture loading cancelled",
                                                        .detection = LFS_SOURCE_SITE_CURRENT()}));
            frame_params.dataset.data_path = frame.dataset;
            auto loaded = loadTrainingDataWithSeedPolicy(frame_params, stop, false, load_seed_points);
            if (!loaded)
                return std::unexpected(lfs::io::to_lfs_error(loaded.error(), LFS_SOURCE_SITE_CURRENT())
                                           .with_context(std::format("Load temporal frame {}", frame.frame), LFS_SOURCE_SITE_CURRENT()));
            for (const auto& warning : loaded->warnings)
                LOG_WARN("Temporal frame {}: {}", frame.frame, warning);
            auto* capture = std::get_if<lfs::io::LoadedScene>(&loaded->data);
            if (!capture || capture->cameras.empty() || loaded->georeference ||
                std::ranges::any_of(capture->cameras, [](const auto& camera) { return !camera->has_image(); }))
                return std::unexpected(lfs::make_error({.code = lfs::ErrorCode::InvalidArgument,
                                                        .domain = lfs::ErrorDomain::Training,
                                                        .user_message = std::format("Frame {} requires a complete multiview dataset in the shared world", frame.frame),
                                                        .detection = LFS_SOURCE_SITE_CURRENT()}));
            result.push_back({frame.frame, frame.seconds, std::move(*capture), loaded->images_have_alpha});
        }
        return result;
    }

    std::expected<std::vector<TemporalTrainingFrame>, lfs::Error> loadTemporalTrainingCapture(
        const lfs::core::param::TrainingParameters& params,
        const std::span<const TemporalCaptureFrame> frames,
        const std::stop_token stop) {
        return loadTemporalCapture(params, frames, stop);
    }

    static std::unexpected<lfs::Error> temporalObservationError(std::string message, const core::SourceSite site = LFS_SOURCE_SITE_CURRENT()) {
        return std::unexpected(lfs::make_error({
            .code = lfs::ErrorCode::FailedPrecondition,
            .domain = lfs::ErrorDomain::Training,
            .user_message = std::move(message),
            .detection = site,
        }));
    }

    std::expected<std::vector<TemporalTrainingFrame>, lfs::Error> loadSelectedTemporalTrainingCapture(
        const core::param::TrainingParameters& params,
        const std::vector<std::shared_ptr<core::Camera>>& active,
        const bool load_seed_points,
        const std::stop_token stop) {
        const auto& path = params.dataset.data_path;
        auto frames = read_temporal_capture(path, path.parent_path());
        if (!frames)
            return std::unexpected(std::move(frames.error()));

        std::map<double, std::map<std::filesystem::path, core::Camera*>> observations;
        for (const auto& camera : active) {
            if (!camera || !camera->has_image())
                continue;
            const auto seconds = core::temporalObservationTime(camera.get());
            if (!seconds)
                return std::unexpected(seconds.error());
            if (!observations[*seconds].emplace(camera->image_path(), camera.get()).second)
                return temporalObservationError(std::format("Duplicate active camera '{}' at {} seconds",
                                                            core::path_to_utf8(camera->image_path()), *seconds));
        }
        std::erase_if(*frames, [&](const auto& frame) { return !observations.contains(frame.seconds); });
        if (frames->size() != observations.size()) {
            for (const auto& [seconds, cameras] : observations) {
                if (!std::ranges::binary_search(*frames, seconds, {}, &TemporalCaptureFrame::seconds))
                    return temporalObservationError(std::format("Capture time {} for '{}' is absent from the manifest",
                                                                seconds, core::path_to_utf8(cameras.begin()->first)));
            }
        }
        if (frames->size() < 2)
            return temporalObservationError("Temporal training requires active cameras at two or more capture times");
        auto captures = loadTemporalCapture(params, *frames, stop, load_seed_points);
        if (!captures)
            return captures;
        const bool sync_scene_camera_masks =
            params.overrides.has_dataset_key("camera_masks") || !params.dataset.camera_masks.empty();
        std::vector<std::pair<core::Camera*, std::vector<std::filesystem::path>>> synced_scene_extras;
        for (auto& frame : *captures) {
            auto& selected = observations.at(frame.seconds);
            std::multimap<std::string, core::Camera*> by_name;
            for (const auto& [path, camera] : selected)
                by_name.emplace(camera->image_name(), camera);
            std::unordered_set<const core::Camera*> matched;
            for (auto& camera : frame.capture.cameras) {
                core::Camera* saved = nullptr;
                if (const auto it = selected.find(camera->image_path()); it != selected.end()) {
                    saved = it->second;
                } else {
                    const auto [first, last] = by_name.equal_range(camera->image_name());
                    for (auto it = first; it != last; ++it) {
                        if (io::paths_equivalent_or_lexically_equal(it->second->image_path(), camera->image_path())) {
                            if (saved)
                                return temporalObservationError(std::format("Ambiguous camera '{}' in frame {}", camera->image_name(), frame.frame));
                            saved = it->second;
                        }
                    }
                }
                if (!saved) {
                    camera.reset();
                    continue;
                }
                if (!matched.insert(saved).second)
                    return temporalObservationError(std::format("Repeated camera '{}' in frame {}", camera->image_name(), frame.frame));
                const auto& scene_camera = *saved;
                if (!scene_camera.mask_path().empty()) {
                    camera->set_mask_path(scene_camera.mask_path(), scene_camera.mask_asset_uuid(),
                                          scene_camera.mask_asset_owner());
                }
                if (sync_scene_camera_masks) {
                    synced_scene_extras.emplace_back(saved, camera->extra_mask_paths());
                } else if (auto extras = scene_camera.extra_mask_paths(); !extras.empty()) {
                    camera->set_extra_mask_paths(std::move(extras));
                }
                if (scene_camera.has_in_memory_mask())
                    camera->set_mask_tensor(scene_camera.raw_mask_tensor());
            }
            std::erase(frame.capture.cameras, nullptr);
            for (const auto& [path, camera] : selected) {
                if (!matched.contains(camera))
                    return temporalObservationError(std::format("Active camera '{}' is absent from capture frame {} ({} seconds)",
                                                                core::path_to_utf8(path), frame.frame, frame.seconds));
            }
        }
        for (auto& [scene_cam, extras] : synced_scene_extras) {
            scene_cam->set_extra_mask_paths(std::move(extras));
        }
        return captures;
    }

    static std::shared_ptr<core::Camera> makeTemporalTrainingCamera(core::Camera&& source, const int uid,
                                                                    const double seconds) {
        auto camera = std::make_shared<core::Camera>(std::move(source), uid);
        camera->set_split(core::CameraSplit::Train);
        camera->set_capture_seconds(seconds);
        return camera;
    }

    lfs::io::Result<lfs::io::LoadResult> loadTemporalDatasetPreview(
        const lfs::core::param::TrainingParameters& params, const std::stop_token stop) {
        const auto& path = params.dataset.data_path;
        const auto invalid = [&path](const lfs::Error& error) {
            return lfs::io::make_error(lfs::io::ErrorCode::INVALID_DATASET,
                                       lfs::format_for_developer(error), path);
        };
        const auto frames = read_temporal_capture(path, path.parent_path());
        if (!frames)
            return invalid(frames.error());
        auto captures = loadTemporalCapture(params, *frames, stop, false);
        if (!captures) {
            if (stop.stop_requested())
                return lfs::io::make_error(lfs::io::ErrorCode::CANCELLED, "Temporal preview load cancelled", path);
            return invalid(captures.error());
        }

        lfs::io::LoadedScene dataset;
        bool images_have_alpha = false;
        int uid = 0;
        for (auto& frame : *captures) {
            if (stop.stop_requested())
                return lfs::io::make_error(lfs::io::ErrorCode::CANCELLED, "Temporal preview load cancelled", path);
            images_have_alpha |= frame.images_have_alpha;
            std::set<std::string> frame_views;
            for (auto& camera : frame.capture.cameras) {
                if (!camera || uid == std::numeric_limits<int>::max() ||
                    !frame_views.insert(camera->image_name()).second)
                    return lfs::io::make_error(lfs::io::ErrorCode::INVALID_DATASET,
                                               std::format("Invalid or duplicate view at capture time {} s ({})", frame.seconds,
                                                           camera ? camera->image_name() : "<missing camera>"),
                                               path);
                dataset.cameras.push_back(makeTemporalTrainingCamera(std::move(*camera), uid++, frame.seconds));
            }
        }
        return lfs::io::LoadResult{
            .data = std::move(dataset),
            .scene_center = core::Tensor::zeros({3}, core::Device::CPU),
            .images_have_alpha = images_have_alpha,
            .loader_used = "Temporal capture",
        };
    }

    std::expected<TemporalTrainingInput, lfs::Error> prepareTemporalTrainingInput(
        const core::param::TrainingParameters& params,
        std::vector<TemporalTrainingFrame>&& captures,
        const std::stop_token stop) {
        using namespace lfs::core;
        const auto failure = [](std::string message, lfs::ErrorCode code = lfs::ErrorCode::InvalidArgument) {
            return std::unexpected(lfs::make_error({.code = code,
                                                    .domain = lfs::ErrorDomain::Training,
                                                    .user_message = std::move(message),
                                                    .detection = LFS_SOURCE_SITE_CURRENT()}));
        };
        if (captures.size() < 2 || params.optimization.random)
            return failure("Temporal initialization needs at least two capture times and observed seed points");

        struct SeedCohort {
            std::size_t end_row;
            double seconds;
        };
        std::vector<SeedCohort> cohorts;
        std::vector<Tensor> positions, colors;
        std::size_t seed_count = 0;
        std::size_t view_count = 0;
        bool images_have_alpha = false;
        double previous_time = -1.0;
        constexpr auto index_limit = static_cast<std::size_t>(std::numeric_limits<int>::max());
        for (const auto& frame : captures) {
            if (stop.stop_requested())
                return failure("Temporal initialization cancelled", lfs::ErrorCode::Cancelled);
            if (!std::isfinite(frame.seconds) || frame.seconds < 0.0 || frame.seconds <= previous_time ||
                frame.capture.cameras.empty() || frame.capture.cameras.size() > index_limit - view_count)
                return failure("Invalid camera count or timestamp in the temporal capture");
            previous_time = frame.seconds;
            view_count += frame.capture.cameras.size();
            images_have_alpha |= frame.images_have_alpha;
            const auto& source = frame.capture.point_cloud;
            if (!source || source->size() == 0)
                continue;
            const auto count = static_cast<std::size_t>(source->size());
            if (count > index_limit - seed_count || !source->colors.is_valid() ||
                source->colors.shape() != source->means.shape() || source->means.ndim() != 2 ||
                source->means.size(1) != 3)
                return failure(std::format("Invalid seed point cloud in frame {}", frame.frame));
            PointCloud cloud{source->means.cpu(), source->colors.cpu()};
            cloud.normalize_colors();
            positions.push_back(std::move(cloud.means));
            colors.push_back(std::move(cloud.colors));
            seed_count += count;
            cohorts.push_back({seed_count, frame.seconds});
        }
        if (cohorts.empty())
            return failure("The temporal capture contains no observed seed points");

        PointCloud points{Tensor::cat(positions, 0), Tensor::cat(colors, 0)};
        const auto selected = randomChoosePointCloud(points, params.optimization.max_cap, 0, true);
        std::vector<std::size_t> cohort_ends;
        for (const auto& cohort : cohorts) {
            const auto end = selected.empty() ? cohort.end_row
                                              : static_cast<std::size_t>(std::lower_bound(
                                                                             selected.begin(), selected.end(), static_cast<int>(cohort.end_row)) -
                                                                         selected.begin());
            if (end > (cohort_ends.empty() ? 0 : cohort_ends.back()))
                cohort_ends.push_back(end);
        }
        const auto scene_center = points.means.mean({0});
        auto model = init_model_from_pointcloud(params, scene_center, points, params.optimization.max_cap,
                                                {}, cohort_ends);
        if (!model)
            return std::unexpected(std::move(model.error()));
        if (model->size() != static_cast<std::size_t>(points.size()) ||
            !std::isfinite(model->get_scene_scale()) || model->get_scene_scale() <= 0.f)
            return failure("The temporal seed points must span a nondegenerate scene");

        TemporalTrainingInput prepared;
        prepared.motion.reserve(model->size());
        const auto anchor_rows = points.means.contiguous();
        const auto* xyz = anchor_rows.ptr<float>();
        for (std::size_t i = 0; i < model->size(); ++i) {
            const auto original = selected.empty() ? i : static_cast<std::size_t>(selected[i]);
            const auto cohort = std::upper_bound(cohorts.begin(), cohorts.end(), original,
                                                 [](std::size_t row, const SeedCohort& group) {
                                                     return row < group.end_row;
                                                 });
            // Uniform TRiGS initialization uses the interval between seed cohorts.
            const double interval = cohorts.size() == 1           ? captures.back().seconds - captures.front().seconds
                                    : cohort + 1 != cohorts.end() ? (cohort + 1)->seconds - cohort->seconds
                                                                  : cohort->seconds - (cohort - 1)->seconds;
            prepared.motion.push_back({.anchor = {xyz[3 * i], xyz[3 * i + 1], xyz[3 * i + 2]},
                                       .center_seconds = cohort->seconds,
                                       .log_duration = std::log(interval)});
        }

        prepared.scene = std::make_unique<Scene>();
        prepared.scene->setSceneCenter(scene_center);
        prepared.scene->setImagesHaveAlpha(images_have_alpha);
        const auto group = prepared.scene->addCameraGroup("Training", NULL_NODE, view_count);
        int uid = 0;
        for (auto& frame : captures) {
            if (stop.stop_requested())
                return failure("Temporal initialization cancelled", lfs::ErrorCode::Cancelled);
            for (auto& source : frame.capture.cameras) {
                if (!source || !source->has_image())
                    return failure(std::format("Missing training observation in frame {}", frame.frame));
                auto camera = makeTemporalTrainingCamera(std::move(*source), uid++, frame.seconds);
                prepared.scene->addCamera(camera->image_name(), group, camera);
            }
        }
        if (const auto installed = installTrainingModel(*prepared.scene, {.model = std::make_unique<SplatData>(std::move(*model))}); !installed)
            return failure(installed.error());
        return prepared;
    }

    static lfs::Result<core::Tensor> readTemporalMotion(const Trainer& trainer) {
        const auto& strategy = trainer.get_strategy();
        const auto* temporal = dynamic_cast<const ITemporalTrainingStrategy*>(&strategy);
        if (!temporal || !temporal->temporal_motion())
            return lfs::make_error({
                .code = lfs::ErrorCode::FailedPrecondition,
                .domain = lfs::ErrorDomain::Training,
                .user_message = "Temporal splat data is unavailable",
                .detection = LFS_SOURCE_SITE_CURRENT(),
            });

        return temporal->temporal_motion()->sample(0).motion.cpu();
    }

    lfs::Result<std::vector<core::TemporalSplatRow>> captureTemporalSplatRows(const Trainer& trainer) {
        auto motion = readTemporalMotion(trainer);
        if (!motion)
            return std::move(motion.error());
        std::vector<core::TemporalSplatRow> rows(motion->size(0));
        for (size_t i = 0; i < rows.size(); ++i)
            rows[i] = encode_temporal_motion_row(motion->ptr<std::int32_t>(), i);
        return rows;
    }

    lfs::Status exportTemporalTrainingModel(
        const Trainer& trainer, const std::filesystem::path& path) {
        const auto range = trainer.temporal_observation_range();
        if (!range)
            return lfs::Status::failure(lfs::make_error({.code = lfs::ErrorCode::FailedPrecondition,
                                                         .domain = lfs::ErrorDomain::Training,
                                                         .user_message = "Temporal export requires initialized capture observations",
                                                         .detection = LFS_SOURCE_SITE_CURRENT()}));
        auto motion = readTemporalMotion(trainer);
        if (!motion)
            return lfs::Status::failure(std::move(motion.error()));
        const auto& strategy = trainer.get_strategy();
        const auto n = motion->size(0);
        using namespace lfs::io::project;
        const auto* source = motion->ptr<std::int32_t>();
        return io::save_temporal_ply(strategy.get_model(), path, *range, n,
                                     [source](size_t i) { return encode_temporal_motion_row(source, i); });
    }

    std::expected<void, std::string> loadTrainingDataIntoScene(
        const lfs::core::param::TrainingParameters& params,
        lfs::core::Scene& scene) {
        if (params.temporal_training) {
            const auto& path = params.dataset.data_path;
            auto frames = read_temporal_capture(path, path.parent_path());
            if (!frames)
                return std::unexpected(lfs::format_for_developer(frames.error()));
            auto captures = loadTemporalCapture(params, *frames, {}, false);
            if (!captures)
                return std::unexpected(lfs::format_for_developer(captures.error()));
            size_t observations = 0;
            for (const auto& frame : *captures)
                observations += frame.capture.cameras.size();
            const auto group = scene.addCameraGroup("Training", core::NULL_NODE, observations);
            int uid = 0;
            for (auto& frame : *captures) {
                for (auto& source : frame.capture.cameras) {
                    auto camera = makeTemporalTrainingCamera(std::move(*source), uid++, frame.seconds);
                    scene.addCamera(camera->image_name(), group, camera);
                }
            }
            return {};
        }
        auto load_result = loadTrainingData(params);
        if (!load_result) {
            return std::unexpected(std::format("Failed to load dataset: {}", load_result.error().format()));
        }

        return std::visit([&](auto&& data) -> std::expected<void, std::string> {
            using T = std::decay_t<decltype(data)>;

            if constexpr (std::is_same_v<T, std::shared_ptr<lfs::core::SplatData>>) {
                auto model = std::make_unique<lfs::core::SplatData>(std::move(*data));
                applyTrainingSHDegree(*model, params.optimization.sh_degree);
                const auto model_id = scene.addSplat("loaded_model", std::move(model));
                if (model_id == lfs::core::NULL_NODE) {
                    return std::unexpected("Failed to add loaded training model to scene");
                }
                scene.setTrainingModelNode(model_id);
                LOG_INFO("Loaded PLY directly into scene");
                return {};

            } else if constexpr (std::is_same_v<T, lfs::io::LoadedScene>) {
                scene.setSceneCenter(load_result->scene_center);
                scene.setTrainingDataOrigin(centralizedDatasetOrigin(load_result->georeference));
                scene.setImagesHaveAlpha(load_result->images_have_alpha);

                // Build dataset hierarchy in scene graph
                std::string dataset_name = lfs::core::path_to_utf8(params.dataset.data_path.filename());
                if (dataset_name.empty()) {
                    dataset_name = lfs::core::path_to_utf8(params.dataset.data_path.parent_path().filename());
                }
                if (dataset_name.empty()) {
                    dataset_name = "Dataset";
                }

                const auto dataset_id = scene.addDataset(dataset_name);

                if (auto attached = attachDatasetPointCloud(params, scene, dataset_id, data, true);
                    !attached) {
                    return std::unexpected(std::string(attached.error().user_message()));
                }

                auto cameras = data.cameras;
                const bool hold_out = params.optimization.holds_out_eval_images();
                if (hold_out && !params.resume_checkpoint) {
                    std::sort(cameras.begin(), cameras.end(), [](const auto& lhs, const auto& rhs) {
                        if (lhs->image_name() != rhs->image_name())
                            return lhs->image_name() < rhs->image_name();
                        return lhs->uid() < rhs->uid();
                    });
                }

                assignEvaluationSplit(params, cameras);
                size_t train_count = 0, val_count = 0, mask_count = 0;
                for (const auto& camera : cameras) {
                    camera->split() == core::CameraSplit::Eval ? ++val_count : ++train_count;
                    if (camera->has_mask())
                        ++mask_count;
                }

                const auto cameras_group_id = scene.addGroup("Cameras", dataset_id);

                const auto train_cameras_id = scene.addCameraGroup(
                    "Training",
                    cameras_group_id,
                    train_count);

                for (size_t i = 0; i < cameras.size(); ++i) {
                    if (cameras[i]->split() == core::CameraSplit::Train) {
                        scene.addCamera(cameras[i]->image_name(), train_cameras_id, cameras[i]);
                    }
                }

                if (hold_out && val_count > 0) {
                    const auto val_cameras_id = scene.addCameraGroup(
                        "Validation",
                        cameras_group_id,
                        val_count);

                    for (size_t i = 0; i < cameras.size(); ++i) {
                        if (cameras[i]->split() == core::CameraSplit::Eval) {
                            scene.addCamera(cameras[i]->image_name(), val_cameras_id, cameras[i]);
                        }
                    }
                }

                const std::unordered_set<int> disabled_uids(params.disabled_camera_uids.begin(),
                                                            params.disabled_camera_uids.end());
                for (const auto* node : scene.getNodes()) {
                    if (node->type == lfs::core::NodeType::CAMERA && node->camera &&
                        disabled_uids.contains(node->camera->uid())) {
                        scene.setCameraTrainingEnabled(node->id, false);
                    }
                }

                LOG_INFO("Loaded dataset '{}' into scene: {} train{} cameras{}",
                         dataset_name, train_count,
                         hold_out ? std::format(" + {} val", val_count) : "",
                         mask_count > 0 ? std::format(" ({} with masks)", mask_count) : "");
                return {};

            } else if constexpr (std::is_same_v<T, std::shared_ptr<lfs::core::MeshData>>) {
                assert(data && "MeshData must not be null");
                std::string mesh_name = lfs::core::path_to_utf8(params.dataset.data_path.stem());
                if (mesh_name.empty())
                    mesh_name = "mesh";
                scene.addMesh(mesh_name, data);
                LOG_INFO("Loaded mesh '{}' into scene", mesh_name);
                return {};

            } else {
                return std::unexpected("Unknown data type returned from loader");
            }
        },
                          load_result->data);
    }

    void preloadInitMesh(const lfs::core::param::TrainingParameters& params) {
        if (!params.init_path.has_value() || params.init_path->empty()) {
            return;
        }
        const auto init_file = lfs::core::utf8_to_path(*params.init_path);
        if (!lfs::io::is_mesh_file(init_file)) {
            return;
        }
        auto loaded = lfs::io::Loader::create()->load(init_file);
        if (auto* mesh = loaded ? std::get_if<std::shared_ptr<lfs::core::MeshData>>(&loaded->data) : nullptr;
            mesh && *mesh) {
            pendingInitMesh().keep(init_file, std::move(*mesh));
        }
    }

    lfs::Result<std::shared_ptr<lfs::core::PointCloud>> loadInitialPointCloud(
        const lfs::core::param::TrainingParameters& params, const glm::vec3& training_origin) {
        if (params.init_path.has_value() && !params.init_path->empty()) {
            auto loaded = loadInitReplacementPointCloud(lfs::core::utf8_to_path(*params.init_path));
            if (loaded)
                centerInitializationMeans((*loaded)->means, training_origin);
            return loaded;
        }

        const lfs::io::LoadOptions load_options{
            .resize_factor = params.dataset.resize_factor,
            .max_width = params.dataset.max_width,
            .images_folder = params.dataset.images,
            .min_track_length = effectiveMinTrackLengthForLoad(params),
            .centralize = parse_centralize(params.dataset.centralize_dataset)};
        const auto data_path = lfs::core::path_to_utf8(params.dataset.data_path);
        auto load_result = lfs::io::Loader::create()->load(params.dataset.data_path, load_options);
        if (!load_result)
            return initFileError(std::format("Failed to load '{}': {}", data_path, load_result.error().format()));
        const auto* loaded = std::get_if<lfs::io::LoadedScene>(&load_result->data);
        if (!loaded || !loaded->point_cloud || loaded->point_cloud->size() <= 0)
            return initFileError(std::format("'{}' has no sparse points and no --init file was given", data_path));
        return loaded->point_cloud;
    }

    TrainingModelGraphCapture captureTrainingModelGraph(lfs::core::Scene& scene) {
        TrainingModelGraphCapture context;
        context.training_model = localTrainingModel(scene);
        context.scene_center = scene.getSceneCenter();
        context.training_data_origin = scene.getTrainingDataOrigin();
        if (const auto* node = scene.getDatasetPointCloudNode()) {
            context.point_cloud_node_id = node->id;
            context.parent_id = node->parent_id;
            context.node_transform = node->transform();
            context.point_cloud = *node->point_cloud;
        }
        if (context.point_cloud_node_id == lfs::core::NULL_NODE) {
            return context;
        }

        const auto local_to_point_cloud = [&](const lfs::core::SceneNode& volume) {
            return volume.parent_id == context.point_cloud_node_id
                       ? volume.transform()
                       : glm::inverse(scene.getWorldTransform(context.point_cloud_node_id)) *
                             scene.getWorldTransform(volume.id);
        };
        if (const auto* polygon_node = scene.getNodeById(scene.getCropForRole(context.point_cloud_node_id, lfs::core::CropRole::Primary, lfs::core::NodeType::CROP_POLYGON));
            polygon_node && polygon_node->crop_polygon) {
            context.roi_identity = PreservedRoiIdentity{polygon_node->uuid, polygon_node->name, polygon_node->visible, polygon_node->locked};
            context.preserved_crop_polygon = *polygon_node->crop_polygon;
            context.preserved_crop_polygon_transform = local_to_point_cloud(*polygon_node);
        }

        const lfs::core::NodeId cropbox_id = scene.getCropForRole(context.point_cloud_node_id, lfs::core::CropRole::Primary, lfs::core::NodeType::CROPBOX);
        if (cropbox_id == lfs::core::NULL_NODE) {
            return context;
        }
        const auto* cropbox_node = scene.getNodeById(cropbox_id);
        if (!cropbox_node || !cropbox_node->cropbox) {
            return context;
        }
        context.roi_identity = PreservedRoiIdentity{cropbox_node->uuid, cropbox_node->name, cropbox_node->visible, cropbox_node->locked};
        context.preserved_cropbox_data = *cropbox_node->cropbox;
        context.preserved_cropbox_transform = local_to_point_cloud(*cropbox_node);
        context.has_preserved_cropbox = true;
        return context;
    }

    std::expected<std::optional<TrainingModelGraphInstall>, std::string> prepareTrainingModel(
        const lfs::core::param::TrainingParameters& params,
        lfs::core::Scene& scene,
        lfs::core::SplatTensorAllocator tensor_allocator,
        const TrainingModelGraphCapture* graph_capture) {

        const glm::vec3 dataset_origin = graph_capture
                                             ? graph_capture->training_data_origin
                                             : scene.getTrainingDataOrigin();
        const auto finalize_new_model = [&](lfs::core::SplatData& model)
            -> std::expected<void, std::string> {
            applyTrainingSHDegree(model, params.optimization.sh_degree);
            if (auto result = appendAddedSplats(params, model, dataset_origin); !result) {
                return result;
            }
            if (auto result = prependNoiseInfill(params, model, dataset_origin); !result) {
                return std::unexpected(std::string(result.error().user_message()));
            }
            if (auto result = migrateTrainingModelToAllocator(params, model, tensor_allocator); !result) {
                return result;
            }
            return {};
        };

        const bool has_training_model =
            graph_capture ? graph_capture->training_model != nullptr : localTrainingModel(scene) != nullptr;
        if (!has_training_model) {
            if (const auto init_file = gaussianSplatInitPath(params)) {
                auto added = loadAddedSplats(params);
                if (!added) {
                    return std::unexpected(std::string(added.error().user_message()));
                }
                int64_t added_count = 0;
                for (const auto& splat : *added)
                    added_count += static_cast<int64_t>(splat->size());
                auto loaded = loadGaussianInitModel(params, scene, *init_file, graph_capture, added_count);
                if (!loaded) {
                    return std::unexpected(std::move(loaded.error()));
                }
                if (auto result = appendAddedSplats(params, *loaded->model, dataset_origin, std::move(*added)); !result) {
                    return std::unexpected(std::move(result.error()));
                }
                const int max_cap = params.optimization.max_cap;
                if (max_cap > 0 && loaded->model->size() > max_cap) {
                    LOG_WARN("Max cap ({}) is less than initial splat count ({}), randomly selecting {} splats",
                             max_cap, loaded->model->size(), max_cap);
                    lfs::core::random_choose(*loaded->model, max_cap);
                }
                if (auto result = prependNoiseInfill(params, *loaded->model, dataset_origin); !result) {
                    return std::unexpected(std::string(result.error().user_message()));
                }
                if (auto result = migrateTrainingModelToAllocator(
                        params, *loaded->model, tensor_allocator);
                    !result) {
                    return std::unexpected(std::move(result.error()));
                }
                loaded->keep_initial_point_cloud = evalMaskNeedsInitialPoints(params);
                return std::optional<TrainingModelGraphInstall>{std::move(*loaded)};
            }
        }

        if (auto* model = graph_capture ? graph_capture->training_model : localTrainingModel(scene)) {
            applyTrainingSHDegree(*model, params.optimization.sh_degree);
            if (auto result = appendAddedSplats(params, *model, dataset_origin); !result) {
                return std::unexpected(std::move(result.error()));
            }

            const int max_cap = with_noise_outside_cap(params.optimization, model).max_cap;
            if (max_cap > 0 && model->size() > max_cap) {
                LOG_WARN("Max cap ({}) is less than initial splat count ({}), randomly selecting {} splats",
                         max_cap, model->size(), max_cap);
                lfs::core::random_choose(*model, max_cap);
            }
            if (auto result = prependNoiseInfill(params, *model, dataset_origin); !result) {
                return std::unexpected(std::string(result.error().user_message()));
            }

            if (auto result = migrateTrainingModelToAllocator(params, *model, tensor_allocator); !result) {
                return std::unexpected(std::move(result.error()));
            }
            if (!graph_capture) {
                scene.syncTrainingModelTopology(static_cast<size_t>(model->size()));
                scene.notifyMutation(lfs::core::Scene::MutationType::MODEL_CHANGED);
            }
            return std::optional<TrainingModelGraphInstall>{};
        }

        const TrainingModelGraphCapture owned_capture =
            graph_capture ? TrainingModelGraphCapture{} : captureTrainingModelGraph(scene);
        const TrainingModelGraphCapture& context = graph_capture ? *graph_capture : owned_capture;
        warnIfMeshResolutionIgnored(params.optimization);
        const lfs::core::PointCloud* point_cloud =
            context.point_cloud ? &*context.point_cloud : nullptr;
        lfs::core::PointCloud point_cloud_to_use;
        const int max_cap = params.optimization.max_cap;

        if (point_cloud && point_cloud->size() > 0) {
            // An enabled crop box previews the region and supplies ROI weights.
            // Only an explicit Apply removes seed points before training.
            point_cloud_to_use = *point_cloud;
        } else {
            LOG_WARN("No sparse points available; using random initialization with {} points and extent {}",
                     params.optimization.init_num_pts, params.optimization.init_extent);
            point_cloud_to_use = *createRandomPointCloud(params);
        }

        if (!params.optimization.random && max_cap > 0) {
            // In LiDAR profile, keep the full dense LiDAR cloud on scene.getInitialPointCloud() for
            // LidarPriorProjector / LidarSolidField, while reserving ~50% of max_cap for MRNF growth
            // and Zone-B far-field reconstruction instead of saturating the cap at step 0-800.
            const int seed_cap = params.optimization.use_lidar_priors
                                     ? std::max(1, max_cap / 2)
                                     : max_cap;
            if (point_cloud_to_use.size() > static_cast<int64_t>(seed_cap)) {
                if (params.optimization.use_lidar_priors) {
                    LOG_INFO("LiDAR init: seeding {} / {} surfels into model (reserving {} slots of max_cap={} for growth; full cloud kept for LiDAR priors)",
                             seed_cap, point_cloud_to_use.size(), max_cap - seed_cap, max_cap);
                } else {
                    LOG_WARN("Max cap ({}) is less than initial point count ({}), "
                             "sampling point cloud before training tensor allocation",
                             max_cap, point_cloud_to_use.size());
                }
                randomChoosePointCloud(point_cloud_to_use, seed_cap);
            }
        }

        lfs::core::Tensor scene_center = context.scene_center;
        if (!scene_center.is_valid() || scene_center.numel() == 0) {
            LOG_WARN("No scene center from loader, computing from point cloud");
            if (point_cloud_to_use.size() > 0) {
                auto mean = point_cloud_to_use.means.mean({0});
                scene_center = mean.as_device(max_cap > 0 ? lfs::core::Device::CPU : lfs::core::Device::CUDA);
            } else {
                scene_center = lfs::core::Tensor::zeros({3}, lfs::core::Device::CPU);
            }
        } else {
            scene_center = scene_center.as_device(max_cap > 0 ? lfs::core::Device::CPU : lfs::core::Device::CUDA);
        }

        auto splat_result = lfs::core::init_model_from_pointcloud(
            params, scene_center, point_cloud_to_use, max_cap, tensor_allocator);

        if (!splat_result) {
            return std::unexpected(std::format("Failed to initialize model: {}", splat_result.error()));
        }

        if (max_cap > 0 && max_cap < static_cast<int>(splat_result->size())) {
            LOG_WARN("Max cap ({}) is less than initial splat count ({}), randomly selecting {} splats",
                     max_cap, splat_result->size(), max_cap);
            lfs::core::random_choose(*splat_result, max_cap);
        }

        auto model = std::make_unique<lfs::core::SplatData>(std::move(*splat_result));
        if (auto result = finalize_new_model(*model); !result) {
            return std::unexpected(std::move(result.error()));
        }
        if (params.init_path.has_value() && !params.init_path->empty()) {
            LOG_INFO("Init {} gaussians from {} (sh={})",
                     model->size(),
                     lfs::core::path_to_utf8(lfs::core::utf8_to_path(*params.init_path).filename()),
                     model->get_max_sh_degree());
        } else {
            LOG_INFO("Created training model with {} gaussians", model->size());
        }
        auto install = makeGraphInstall(context, std::move(model));
        // The skysphere takes its SfM support from the whole reconstruction, not the max_cap seed sample, so a
        // resume rebuilds the same support.
        install.keep_initial_point_cloud =
            evalMaskNeedsInitialPoints(params) || params.optimization.use_lidar_priors ||
            params.optimization.bg_mode == lfs::core::param::BackgroundMode::Skysphere ||
            point_cloud_to_use.has_surface_seeds ||
            point_cloud_to_use.tracked_sfm_cloud != nullptr;
        return std::optional<TrainingModelGraphInstall>{std::move(install)};
    }

    std::expected<void, std::string> installTrainingModel(
        lfs::core::Scene& scene,
        TrainingModelGraphInstall&& install) {
        if (!install.model) {
            return std::unexpected("Training model install is missing splat data");
        }

        if (install.point_cloud_node_id != lfs::core::NULL_NODE) {
            if (const auto* pc_node = scene.getNodeById(install.point_cloud_node_id)) {
                auto initial_point_cloud = install.keep_initial_point_cloud ? scene.getInitialPointCloud() : nullptr;
                scene.removeNode(pc_node->name, false);
                if (initial_point_cloud)
                    scene.setInitialPointCloud(std::move(initial_point_cloud));
            }
        }

        const lfs::core::NodeId model_id =
            scene.addSplat("Model", std::move(install.model), install.parent_id);
        if (model_id == lfs::core::NULL_NODE) {
            return std::unexpected("Failed to add training model to scene");
        }
        if (install.node_transform != glm::mat4{1.0f}) {
            scene.setNodeTransform(model_id, install.node_transform);
        }
        scene.setTrainingModelNode(model_id);
        if (install.roi_identity && (install.has_preserved_cropbox || install.preserved_crop_polygon)) {
            lfs::core::Scene::RestoreNodeDesc desc;
            desc.uuid = install.roi_identity->uuid;
            desc.name = install.roi_identity->name;
            desc.parent = model_id;
            desc.visible = install.roi_identity->visible;
            desc.locked = install.roi_identity->locked;
            if (install.has_preserved_cropbox) {
                desc.type = lfs::core::NodeType::CROPBOX;
                desc.local_transform = install.preserved_cropbox_transform;
                desc.cropbox = std::make_unique<lfs::core::CropBoxData>(install.preserved_cropbox_data);
            } else {
                desc.type = lfs::core::NodeType::CROP_POLYGON;
                desc.local_transform = install.preserved_crop_polygon_transform;
                desc.crop_polygon = std::make_unique<lfs::core::CropPolygonData>(*install.preserved_crop_polygon);
            }
            if (scene.restoreNodeWithUuid(std::move(desc)) == lfs::core::NULL_NODE)
                return std::unexpected("Failed to preserve the training ROI in the scene");
            return {};
        }
        if (install.has_preserved_cropbox) {
            const lfs::core::NodeId model_cropbox_id = scene.addCropBox("Model_cropbox", model_id);
            if (model_cropbox_id != lfs::core::NULL_NODE) {
                scene.setCropBoxData(model_cropbox_id, install.preserved_cropbox_data);
                scene.setNodeTransform(model_cropbox_id, install.preserved_cropbox_transform);
            }
        }
        if (install.preserved_crop_polygon) {
            static_cast<void>(scene.addCropPolygon("Model_crop_polygon", model_id, *install.preserved_crop_polygon,
                                                   install.preserved_crop_polygon_transform));
        }
        return {};
    }

    lfs::Status applyTrainingCropBox(
        const lfs::core::param::TrainingParameters& params,
        lfs::core::Scene& scene) {
        if (!params.cropbox) {
            return {};
        }
        const auto* model = scene.getNodeByUuid(scene.getTrainingModelNodeUuid());
        if (!model) {
            return lfs::Status::failure(lfs::make_error(lfs::ErrorInit{
                .code = lfs::ErrorCode::FailedPrecondition,
                .domain = lfs::ErrorDomain::Training,
                .user_message = "--cropbox needs the training model in the scene",
                .detection = LFS_SOURCE_SITE_CURRENT(),
            }));
        }
        lfs::core::NodeId cropbox_id = scene.getCropForRole(model->id, lfs::core::CropRole::Primary, lfs::core::NodeType::CROPBOX);
        if (cropbox_id == lfs::core::NULL_NODE) {
            cropbox_id = scene.addCropBox("Model_cropbox", model->id);
        }
        if (cropbox_id == lfs::core::NULL_NODE) {
            return lfs::Status::failure(lfs::make_error(lfs::ErrorInit{
                .code = lfs::ErrorCode::Internal,
                .domain = lfs::ErrorDomain::Training,
                .user_message = "Failed to add the --cropbox region of interest to the training model",
                .detection = LFS_SOURCE_SITE_CURRENT(),
            }));
        }
        const auto& box = *params.cropbox;
        lfs::core::CropBoxData data = scene.getCropBoxData(cropbox_id) ? *scene.getCropBoxData(cropbox_id)
                                                                       : lfs::core::CropBoxData{};
        data.min = {box[0], box[1], box[2]};
        data.max = {box[3], box[4], box[5]};
        data.inverse = false;
        data.enabled = true;
        LOG_INFO("Region of interest: crop box ({}, {}, {}) to ({}, {}, {})", box[0], box[1], box[2], box[3], box[4],
                 box[5]);
        glm::mat4 transform{1.0f};
        if (params.cropbox_rotation) {
            // Rx * Ry * Rz about the dataset's axes, the frame of the corners, turning the box about its centre.
            const auto& degrees = *params.cropbox_rotation;
            transform = glm::translate(glm::mat4{1.0f}, (data.min + data.max) * 0.5f) *
                        glm::eulerAngleXYZ(glm::radians(degrees[0]), glm::radians(degrees[1]), glm::radians(degrees[2]));
            data.max = (data.max - data.min) * 0.5f;
            data.min = -data.max;
            LOG_INFO("Region of interest: crop box turned by ({}, {}, {}) degrees about its centre", degrees[0],
                     degrees[1], degrees[2]);
        }
        scene.setCropBoxData(cropbox_id, data);
        scene.setNodeTransform(cropbox_id, transform);
        return {};
    }

    std::expected<void, std::string> initializeTrainingModel(
        const lfs::core::param::TrainingParameters& params,
        lfs::core::Scene& scene,
        lfs::core::SplatTensorAllocator tensor_allocator) {
        auto prepared = prepareTrainingModel(params, scene, std::move(tensor_allocator));
        if (!prepared) {
            return std::unexpected(std::move(prepared.error()));
        }
        if (!*prepared) {
            return {};
        }
        if (auto installed = installTrainingModel(scene, std::move(**prepared)); !installed) {
            return installed;
        }
        if (auto applied = applyTrainingCropBox(params, scene); !applied) {
            return std::unexpected(std::string(applied.error().user_message()));
        }
        return {};
    }

    std::vector<lfs::core::param::CameraMaskSpec> discoverCameraMasks(
        const lfs::core::param::TrainingParameters& params,
        const lfs::core::param::ExplicitTrainingOverrides& overrides,
        const std::stop_token stop) {
        const bool masking_off = overrides.has_optimization_key("mask_mode") &&
                                 params.optimization.mask_mode == lfs::core::param::MaskMode::None;
        if (params.temporal_training || params.dataset_project || !params.dataset.camera_masks.empty() ||
            overrides.has_dataset_key("camera_masks") || masking_off ||
            lfs::io::Loader::getDatasetType(params.dataset.data_path) != lfs::io::DatasetType::COLMAP)
            return {};
        lfs::io::LoadOptions options;
        if (stop.stop_possible())
            options.cancel_requested = [stop] { return stop.stop_requested(); };
        return lfs::io::discover_colmap_camera_masks(params.dataset.data_path, params.dataset.images, options);
    }

    std::expected<void, std::string> validateDatasetPath(
        const lfs::core::param::TrainingParameters& params) {

        if (params.temporal_training) {
            if (!core::native_fs::is_regular_file(params.dataset.data_path))
                return std::unexpected("Temporal training requires a readable capture manifest");
            return {};
        }
        auto data_loader = lfs::io::Loader::create();

        lfs::io::LoadOptions load_options{
            .resize_factor = params.dataset.resize_factor,
            .max_width = params.dataset.max_width,
            .images_folder = params.dataset.images,
            .min_track_length = params.dataset.min_track_length,
            .validate_only = true,
            .load_masks = params.optimization.mask_mode != lfs::core::param::MaskMode::None,
            .load_depths = training_depth_priors_enabled(params.optimization),
            .load_normals = training_normal_priors_enabled(params.optimization),
            .normal_auto_generate = params.optimization.normal_auto_generate,
            .depth_auto_generate = training_depth_auto_generate_enabled(params.optimization),
            .camera_masks = params.dataset.camera_masks};

        auto result = data_loader->load(params.dataset.data_path, load_options);
        if (!result) {
            return std::unexpected(result.error().format());
        }
        return {};
    }

    std::expected<void, std::string> applyLoadResultToScene(
        const lfs::core::param::TrainingParameters& params,
        lfs::core::Scene& scene,
        lfs::io::LoadResult&& load_result,
        const lfs::core::CameraSplitByIdentity* const split) {

        return std::visit([&](auto&& data) -> std::expected<void, std::string> {
            using T = std::decay_t<decltype(data)>;

            if constexpr (std::is_same_v<T, std::shared_ptr<lfs::core::SplatData>>) {
                auto model = std::make_unique<lfs::core::SplatData>(std::move(*data));
                applyTrainingSHDegree(*model, params.optimization.sh_degree);
                const auto model_id = scene.addSplat("loaded_model", std::move(model));
                if (model_id == lfs::core::NULL_NODE) {
                    return std::unexpected("Failed to add loaded training model to scene");
                }
                scene.setTrainingModelNode(model_id);
                return {};

            } else if constexpr (std::is_same_v<T, lfs::io::LoadedScene>) {
                if (params.temporal_training) {
                    for (const auto& camera : data.cameras) {
                        if (auto time = core::temporalObservationTime(camera.get()); !time)
                            return std::unexpected(std::string(time.error().user_message()));
                    }
                }
                scene.setSceneCenter(load_result.scene_center);
                scene.setTrainingDataOrigin(centralizedDatasetOrigin(load_result.georeference));
                scene.setImagesHaveAlpha(load_result.images_have_alpha);

                const auto& source = params.dataset.data_path;
                const auto dataset_folder = params.temporal_training ? source.parent_path() : source;
                std::string dataset_name = lfs::core::path_to_utf8(dataset_folder.filename());
                if (dataset_name.empty()) {
                    dataset_name = lfs::core::path_to_utf8(dataset_folder.parent_path().filename());
                }
                if (dataset_name.empty()) {
                    dataset_name = "Dataset";
                }

                const auto dataset_id = scene.addDataset(dataset_name);

                if (params.temporal_training) {
                    std::map<double, std::size_t> frame_numbers;
                    std::map<std::string, std::vector<std::shared_ptr<core::Camera>>> views;
                    for (auto& camera : data.cameras) {
                        frame_numbers.try_emplace(camera->capture_seconds().value(), frame_numbers.size() + 1);
                        views[camera->image_name()].push_back(std::move(camera));
                    }
                    for (auto& [name, observations] : views) {
                        const auto group = scene.addCameraGroup(name, dataset_id, observations.size());
                        for (auto& observation : observations) {
                            const auto frame = frame_numbers.at(observation->capture_seconds().value());
                            scene.addCamera(std::format("{} [{:04}]", name, frame), group, std::move(observation));
                        }
                    }
                    return {};
                }

                if (auto attached = attachDatasetPointCloud(params, scene, dataset_id, data, false);
                    !attached) {
                    return std::unexpected(std::string(attached.error().user_message()));
                }

                auto cameras = data.cameras;
                const bool hold_out = params.optimization.holds_out_eval_images();
                if (hold_out && (!params.resume_checkpoint || split)) {
                    std::stable_sort(cameras.begin(), cameras.end(), [](const auto& lhs, const auto& rhs) {
                        return core::CameraReloadIdentities::less(*lhs, *rhs);
                    });
                }
                std::vector<lfs::core::CameraSplit> kept_split;
                if (hold_out && split && split->size() == cameras.size()) {
                    lfs::core::CameraReloadIdentities identities;
                    for (const auto& camera : cameras) {
                        const auto found = split->find(identities.next(*camera, camera->image_path()));
                        if (found == split->end()) {
                            kept_split.clear();
                            break;
                        }
                        kept_split.push_back(found->second);
                    }
                }
                const bool keep_split = !kept_split.empty();
                if (!keep_split)
                    assignEvaluationSplit(params, cameras);

                size_t train_count = 0, val_count = 0, mask_count = 0;
                for (size_t i = 0; i < cameras.size(); ++i) {
                    if (keep_split)
                        cameras[i]->set_split(kept_split[i]);
                    cameras[i]->split() == core::CameraSplit::Eval ? ++val_count : ++train_count;
                    if (cameras[i]->has_mask())
                        ++mask_count;
                }

                const auto cameras_group_id = scene.addGroup("Cameras", dataset_id);
                const auto train_cameras_id = scene.addCameraGroup(
                    "Training", cameras_group_id, train_count);

                for (const auto& camera : cameras) {
                    if (camera->split() == lfs::core::CameraSplit::Train)
                        scene.addCamera(camera->image_name(), train_cameras_id, camera);
                }

                if (val_count > 0) {
                    const auto val_cameras_id = scene.addCameraGroup(
                        "Validation", cameras_group_id, val_count);
                    for (const auto& camera : cameras) {
                        if (camera->split() == lfs::core::CameraSplit::Eval)
                            scene.addCamera(camera->image_name(), val_cameras_id, camera);
                    }
                }

                LOG_INFO("Dataset '{}': {} train{} cameras{}",
                         dataset_name, train_count,
                         hold_out ? std::format(" + {} val", val_count) : "",
                         mask_count > 0 ? std::format(" ({} masked)", mask_count) : "");
                return {};

            } else if constexpr (std::is_same_v<T, std::shared_ptr<lfs::core::MeshData>>) {
                assert(data && "MeshData must not be null");
                std::string mesh_name = lfs::core::path_to_utf8(params.dataset.data_path.stem());
                if (mesh_name.empty())
                    mesh_name = "mesh";
                scene.addMesh(mesh_name, data);
                LOG_INFO("Loaded mesh '{}' into scene", mesh_name);
                return {};

            } else {
                return std::unexpected("Unknown data type from loader");
            }
        },
                          load_result.data);
    }

    std::expected<ProjectCheckpointTrainer, std::string>
    installTrainerFromProjectCheckpoint(
        lfs::core::Scene& scene,
        const lfs::io::project::ProjectDocument& document,
        const lfs::core::Uuid& checkpoint_uuid,
        const lfs::core::param::TrainingParameters& params,
        const std::string_view source_name,
        const int expected_iteration,
        const std::optional<lfs::io::project::RecoverySession>&
            recovery_session,
        lfs::core::SplatTensorAllocator tensor_allocator) {
        if (params.dataset.data_path.empty()) {
            return std::unexpected(
                "Project checkpoint has no dataset path");
        }
        if (!lfs::core::native_fs::exists(
                params.dataset.data_path)) {
            return std::unexpected(std::format(
                "Dataset path does not exist: {}",
                lfs::core::path_to_utf8(
                    params.dataset.data_path)));
        }

        auto trainer = std::make_unique<Trainer>(scene);
        auto source_nodes = document.scene_graph().nodes();
        if (!source_nodes) {
            return std::unexpected(std::format(
                "Failed to read project scene graph for snapshot bindings: {}",
                lfs::format_for_developer(source_nodes.error())));
        }
        lfs::io::project::ScenePayloadBindings snapshot_bindings;
        const auto training_uuid = scene.getTrainingModelNodeUuid();
        for (const auto& node : *source_nodes) {
            if (node.uuid != training_uuid && node.payload) {
                snapshot_bindings.emplace(node.uuid, *node.payload);
            }
        }
        trainer->set_project_snapshot_payload_bindings(
            std::move(snapshot_bindings));
        if (recovery_session) {
            trainer->set_recovery_session(*recovery_session);
        }
        if (!params.python_scripts.empty()) {
            trainer->set_python_scripts(params.python_scripts);
        }
        if (tensor_allocator) {
            trainer->setSplatTensorAllocator(
                std::move(tensor_allocator));
        }
        lfs::core::SplatData preloaded_model;
        lfs::core::SplatData* preloaded_model_ptr = nullptr;
        if (auto* hydrated = scene.getTrainingModel();
            hydrated && hydrated->size() > 0) {
            preloaded_model = hydrated->clone();
            preloaded_model.set_frozen_ranges(hydrated->frozen_ranges());
            preloaded_model_ptr = &preloaded_model;
        }
        std::vector<std::shared_ptr<core::Camera>> capture_cameras;
        if (params.temporal_training) {
            auto captures = loadSelectedTemporalTrainingCapture(params, scene.getActiveCameras(), false);
            if (!captures)
                return std::unexpected(lfs::format_for_developer(captures.error()));
            int uid = 0;
            for (auto& frame : *captures) {
                for (auto& camera : frame.capture.cameras)
                    capture_cameras.push_back(makeTemporalTrainingCamera(std::move(*camera), uid++, frame.seconds));
            }
        }
        if (const auto initialized =
                trainer->initialize(params, std::move(capture_cameras));
            !initialized) {
            return std::unexpected(std::format(
                "Failed to initialize trainer from project: {}",
                initialized.error()));
        }
        const auto* checkpoint =
            document.find_checkpoint(checkpoint_uuid);
        if (!checkpoint) {
            return std::unexpected(
                "Project CKPT handle disappeared");
        }
        std::optional<CheckpointLoadResult> restored;
        auto visited = checkpoint->visit_stream(
            [&](std::istream& source,
                const std::uint64_t bytes)
                -> lfs::Result<void> {
                restored = trainer->load_checkpoint(
                    source, bytes, source_name,
                    preloaded_model_ptr,
                    /*scene_poses_from_checkpoint=*/true);
                return {};
            });
        if (!visited) {
            return std::unexpected(std::format(
                "Failed to stream project CKPT: {}",
                lfs::format_for_developer(visited.error())));
        }
        if (!restored || !*restored) {
            return std::unexpected(std::format(
                "Failed to restore project trainer state: {}",
                restored ? restored->error()
                         : "CKPT visitor did not run"));
        }
        // A metadata save can change PRMS after the last CKPT was captured.
        // Explicit command-line overrides still take precedence on resume.
        auto resumed_params = trainer->getParams();
        // Retain the effective folder and rebased/overridden camera masks used to hydrate cameras.
        resumed_params.dataset.images = params.dataset.images;
        resumed_params.dataset.camera_masks = params.dataset.camera_masks;
        if (!params.overrides.has_optimization_key("keep_all_checkpoints")) {
            auto retention = document.parameters().checkpoint_retention(
                resumed_params.optimization.strategy, resumed_params.optimization.keep_all_checkpoints);
            if (!retention)
                return std::unexpected(lfs::format_for_developer(retention.error()));
            resumed_params.optimization.keep_all_checkpoints = *retention;
        }
        trainer->setParams(resumed_params);
        const int restored_iteration = **restored;
        if (restored_iteration != expected_iteration ||
            trainer->get_current_iteration() !=
                expected_iteration) {
            return std::unexpected(std::format(
                "Project resume iteration mismatch: "
                "display={} trainer={} expected={}",
                restored_iteration,
                trainer->get_current_iteration(),
                expected_iteration));
        }
        return ProjectCheckpointTrainer{
            .trainer = std::move(trainer),
            .iteration = restored_iteration,
        };
    }

    void grant_headless_project_saves(
        Trainer& trainer,
        const lfs::core::param::TrainingParameters& params,
        const std::filesystem::path& destination,
        std::optional<std::filesystem::path> source_path) {
        if (destination.empty() &&
            params.dataset.output_path.empty()) {
            LOG_WARN(
                "Headless project saves not granted: no output path is set");
            return;
        }
        trainer.set_live_project_snapshot(
            destination.empty()
                ? params.dataset.project_file()
                : destination,
            {}, std::move(source_path));
        trainer.set_trainer_project_save_policy({
            .on_completion = true,
            .on_stop_or_error = true,
            .at_step_boundaries = true,
        });
    }

    namespace {
        const char* final_export_extension(const lfs::core::param::OutputFormat format) {
            using lfs::core::param::OutputFormat;
            switch (format) {
            case OutputFormat::PLY: return ".ply";
            case OutputFormat::SOG: return ".sog";
            case OutputFormat::SSOG: return ".ssog";
            case OutputFormat::SPZ: return ".spz";
            case OutputFormat::GLB: return ".glb";
            case OutputFormat::HTML: return ".html";
            case OutputFormat::USD: return ".usd";
            case OutputFormat::USDA: return ".usda";
            case OutputFormat::USDC: return ".usdc";
            case OutputFormat::RAD: return ".rad";
            case OutputFormat::LICHT: return ".licht";
            default: return ".ply";
            }
            return ".ply";
        }

        lfs::io::Result<void> save_final_splat(const lfs::core::SplatData& splat,
                                               const std::filesystem::path& output,
                                               const lfs::core::param::OutputFormat format,
                                               const lfs::core::ProvenanceStamp& provenance,
                                               const lfs::core::param::TrainingParameters& params) {
            using lfs::core::param::OutputFormat;
            switch (format) {
            case OutputFormat::PLY:
                return lfs::io::save_ply(splat, {.output_path = output, .binary = true, .provenance = provenance});
            case OutputFormat::SSOG:
                return lfs::io::save_ssog(splat, {.output_path = output,
                                                  .version = params.sog_version,
                                                  .lod_levels = params.lod_levels,
                                                  .lod_ratio = params.lod_ratio,
                                                  .chunk_count_k = params.lod_chunk_count,
                                                  .chunk_extent = params.lod_chunk_extent,
                                                  .chunk_min_k = params.lod_chunk_min,
                                                  .kmeans_iterations = params.sog_iterations,
                                                  .provenance = provenance});
            case OutputFormat::SOG:
                return lfs::io::save_sog(splat, {.output_path = output, .version = params.sog_version, .kmeans_iterations = params.sog_iterations, .provenance = provenance});
            case OutputFormat::SPZ:
                return lfs::io::save_spz(splat, {.output_path = output, .version = 4, .provenance = provenance});
            case OutputFormat::GLB:
                return lfs::io::save_spz(splat, {.output_path = output, .provenance = provenance, .glb = true});
            case OutputFormat::HTML: {
                std::optional<glm::vec3> bg_color;
                if (params.optimization.bg_mode == lfs::core::param::BackgroundMode::SolidColor) {
                    const auto& train_bg = params.optimization.bg_color;
                    bg_color = glm::vec3(train_bg[0], train_bg[1], train_bg[2]);
                }
                return lfs::io::export_html(splat, {.output_path = output,
                                                    .kmeans_iterations = 10,
                                                    .provenance = provenance,
                                                    .background_color = bg_color});
            }
            case OutputFormat::USD:
            case OutputFormat::USDA:
            case OutputFormat::USDC:
                return lfs::io::save_usd(splat, {.output_path = output, .provenance = provenance});
            case OutputFormat::RAD:
                return lfs::io::save_rad(splat, {.output_path = output, .provenance = provenance});
            case OutputFormat::LICHT:
            default:
                return std::unexpected(lfs::io::make_error(
                    lfs::io::ErrorCode::UNSUPPORTED_FORMAT,
                    "Unsupported final training splat export format",
                    output));
            }
        }
    } // namespace

    lfs::Result<std::optional<lfs::core::SplatData>> exclude_frozen_rows(const lfs::core::SplatData& model) {
        if (!model.has_frozen_ranges())
            return std::optional<lfs::core::SplatData>{};
        const auto rows = static_cast<size_t>(model.size());
        auto keep = make_frozen_mask(model, rows, model.means().device()).logical_not();
        assert(keep.ndim() == 1 && keep.numel() == rows);
        if (model.deleted_mask_matches_size())
            keep = keep.logical_and(model.deleted().logical_not());
        auto kept = lfs::core::extract_by_mask(model, keep);
        if (kept.size() == 0) {
            return lfs::make_error(lfs::ErrorInit{
                .code = lfs::ErrorCode::FailedPrecondition,
                .domain = lfs::ErrorDomain::Training,
                .user_message = "Final export failed: every row is a frozen added splat.",
                .detail = "--exclude-export leaves no rows to export",
                .detection = LFS_SOURCE_SITE_CURRENT(),
            });
        }
        return std::optional<lfs::core::SplatData>{std::move(kept)};
    }

    lfs::Status with_final_export_model(const Trainer& trainer,
                                        const lfs::core::param::TrainingParameters& params,
                                        const std::function<lfs::Status(const lfs::core::SplatData&)>& use) {
        const auto& trained = trainer.get_strategy().get_model();
        std::optional<lfs::core::SplatData> without_frozen;
        if (params.exclude_frozen_add_splats_from_export ||
            trainer.getParams().exclude_frozen_add_splats_from_export) {
            auto kept = exclude_frozen_rows(trained);
            if (!kept)
                return lfs::Status::failure(std::move(kept).error());
            without_frozen = std::move(*kept);
        } else {
            without_frozen = without_noise_infill(trained);
        }
        const auto& unfrozen = without_frozen ? *without_frozen : trained;
        // A stopped run keeps every splat so it can resume; its exports still hold only the crop box.
        std::optional<lfs::core::SplatData> cropped;
        if (const auto cropbox = trainer.export_cropbox()) {
            cropped = crop_copy_to_training_cropbox(unfrozen, *cropbox);
            if (cropped && cropped->size() == 0) {
                return lfs::Status::failure(lfs::make_error(lfs::ErrorInit{
                    .code = lfs::ErrorCode::FailedPrecondition,
                    .domain = lfs::ErrorDomain::Training,
                    .user_message = "Final export failed: no splat lies inside the crop box or polygon.",
                    .detail = "--crop leaves no rows to export",
                    .detection = LFS_SOURCE_SITE_CURRENT(),
                }));
            }
            if (cropped)
                LOG_INFO("Exporting the splats inside the crop box: {} of {}", cropped->size(), unfrozen.visible_count());
        }
        return use(cropped ? *cropped : unfrozen);
    }

    static lfs::Status write_final_splats(const Trainer& trainer,
                                          const lfs::core::param::TrainingParameters& params,
                                          const lfs::core::SplatData& model) {
        const std::filesystem::path out_dir = params.dataset.output_path;
        const std::string stem = params.dataset.output_name.empty()
                                     ? std::format("splat_{}", trainer.get_current_iteration())
                                     : params.dataset.output_stem();

        lfs::core::ProvenanceStamp stamp = params.include_provenance
                                               ? lfs::core::make_provenance_stamp()
                                               : lfs::core::make_minimal_provenance_stamp();
        if (params.include_provenance) {
            stamp.iteration = trainer.get_current_iteration();
            stamp.strategy = params.optimization.strategy;
        }

        std::unique_ptr<lfs::core::SplatData> skybox_shell;
        std::optional<lfs::core::SplatData> skybox_fitted_model;
        const auto effective_opt = trainer.getParams().optimization;
        if (effective_opt.export_sky_shell &&
            trainer.skybox_active() &&
            effective_opt.bg_mode == lfs::core::param::BackgroundMode::Skysphere) {
            if (const auto skybox = trainer.skybox_snapshot();
                skybox && lfs::core::skybox_snapshot_is_non_black(*skybox)) {
                try {
                    const auto shell_opts = trainer.export_shell_options();
                    skybox_shell = lfs::core::build_skybox_shell_splat_data(*skybox, &model, shell_opts);
                    if (skybox_shell) {
                        try {
                            auto bounds = lfs::core::compute_skybox_shell_bounds_from_shell(*skybox_shell);
                            if (!bounds) {
                                LOG_WARN("Final export fell back to analytic skybox bounds after shell sphere fit failed");
                                const auto fallback = lfs::core::compute_skybox_shell_bounds(&model, shell_opts, skybox.get());
                                if (fallback.valid())
                                    bounds = fallback;
                            }
                            if (bounds)
                                skybox_fitted_model = lfs::core::with_splats_inside_skybox(model, *bounds);
                        } catch (const std::exception& e) {
                            LOG_ERROR("Final export keeps unfitted splats outside skybox: {}", e.what());
                        }
                    }
                } catch (const std::exception& e) {
                    LOG_ERROR("Failed to prepare skybox background for export; continuing with model export: {}", e.what());
                    skybox_shell.reset();
                    skybox_fitted_model.reset();
                }
            }
        }
        const auto& export_model = skybox_fitted_model ? *skybox_fitted_model : model;

        std::string failed;
        for (const auto format : params.export_formats) {
            const std::filesystem::path path = out_dir / (stem + final_export_extension(format));
            const std::string file = lfs::core::path_to_utf8(path);
            try {
                if (const auto result = save_final_splat(export_model, path, format, stamp, params); !result) {
                    LOG_ERROR("Failed to export final splat to {}: {}", file, result.error().message);
                    failed += failed.empty() ? file : ", " + file;
                    continue;
                }
                LOG_INFO("Exported final splat: {}", file);
            } catch (const std::exception& e) {
                LOG_ERROR("Failed to export final splat to {}: {}", file, e.what());
                failed += failed.empty() ? file : ", " + file;
            }
        }
        if (skybox_shell) {
            const std::string bg_stem = params.dataset.output_name.empty()
                                            ? std::format("skysphere_{}", trainer.get_current_iteration())
                                            : params.dataset.output_stem() + "_skysphere";
            for (const auto format : params.export_formats) {
                const std::filesystem::path bg_path = out_dir / (bg_stem + final_export_extension(format));
                const std::string bg_file = lfs::core::path_to_utf8(bg_path);
                try {
                    if (const auto result = save_final_splat(*skybox_shell, bg_path, format, stamp, params); !result) {
                        LOG_ERROR("Failed to export skysphere background to {}: {}", bg_file, result.error().message);
                        failed += failed.empty() ? bg_file : ", " + bg_file;
                        continue;
                    }
                    LOG_INFO("Exported skysphere background: {}", bg_file);
                } catch (const std::exception& e) {
                    LOG_ERROR("Failed to export skysphere background to {}: {}", bg_file, e.what());
                    failed += failed.empty() ? bg_file : ", " + bg_file;
                }
            }
        }
        if (failed.empty()) {
            return {};
        }
        return lfs::Status::failure(lfs::make_error(lfs::ErrorInit{
            .code = lfs::ErrorCode::Internal,
            .domain = lfs::ErrorDomain::IO,
            .user_message = "Final export failed.",
            .detail = std::format("Final export failed for {}", failed),
            .detection = LFS_SOURCE_SITE_CURRENT(),
        }));
    }

    lfs::Status export_final_splats(const Trainer& trainer,
                                    const lfs::core::param::TrainingParameters& params) {
        if (params.export_formats.empty()) {
            return {};
        }
        const auto* temporal = dynamic_cast<const ITemporalTrainingStrategy*>(&trainer.get_strategy());
        if (temporal && temporal->temporal_motion()) {
            if (std::ranges::any_of(params.export_formats, [](const auto format) { return format != core::param::OutputFormat::PLY; }))
                return lfs::Status::failure(lfs::make_error({
                    .code = lfs::ErrorCode::InvalidArgument,
                    .domain = lfs::ErrorDomain::Training,
                    .user_message = "Temporal training supports PLY as its optional splat export format",
                    .detection = LFS_SOURCE_SITE_CURRENT(),
                }));
            const auto stem = params.dataset.output_name.empty()
                                  ? std::format("splat_{}", trainer.get_current_iteration())
                                  : params.dataset.output_stem();
            return exportTemporalTrainingModel(trainer, params.dataset.output_path / (stem + ".ply"));
        }
        return with_final_export_model(trainer, params, [&](const lfs::core::SplatData& model) {
            return write_final_splats(trainer, params, model);
        });
    }

} // namespace lfs::training
