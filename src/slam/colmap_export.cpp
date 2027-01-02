/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */
#include "colmap_export.hpp"
#include "bounded_image_writer.hpp"
#include "calibration.hpp"
#include "cuda/video_preprocess.cuh"
#include "depth.hpp"
#include "io/sharpness_score.hpp"
#include "operator_mask.hpp"
#include "osmo_metadata.hpp"
#include "rig_video.hpp"
#include "video.hpp"
#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <core/camera.hpp>
#include <core/camera_selection_algorithms.hpp>
#include <core/camera_types.h>
#include <core/camera_views.hpp>
#include <core/event_bridge/localization_manager.hpp>
#include <core/image_io.hpp>
#include <core/logger.hpp>
#include <core/native_fs.hpp>
#include <core/nn/ops.hpp>
#include <core/path_utils.hpp>
#include <core/point_cloud.hpp>
#include <core/progress.hpp>
#include <core/tensor_spatial_ops.hpp>
#include <cstdint>
#include <cstring>
#include <cuda_runtime_api.h>
#include <filesystem>
#include <format>
#include <fstream>
#include <functional>
#include <glm/gtc/quaternion.hpp>
#include <glm/gtc/type_ptr.hpp>
#include <io/atomic_output.hpp>
#include <io/cache_image_loader.hpp>
#include <io/camera_mask_resolver.hpp>
#include <io/colmap_writer.hpp>
#include <io/cuda/morton_encoding.hpp>
#include <io/exporter.hpp>
#include <io/loaders/loader_utils.hpp>
#include <limits>
#include <map>
#include <mutex>
#include <nlohmann/json.hpp>
#include <numeric>
#include <optional>
#include <queue>
#include <set>
#include <span>
#include <stdexcept>
#include <string>
#include <tbb/blocked_range.h>
#include <tbb/parallel_for.h>
#include <tbb/task_arena.h>
#include <thread>
#include <tuple>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace lfs::slam {
    namespace {
        struct VideoExtractGroup {
            std::filesystem::path video_path;
            int stream_index = -1;
            std::vector<size_t> indices;
        };
        using VideoExtractGroups = std::map<std::pair<std::string, int>, VideoExtractGroup>;

        std::vector<uint8_t> resizeMaskNearestU8(
            const uint8_t* src, const int sw, const int sh, const int dw, const int dh) {
            std::vector<uint8_t> out(static_cast<size_t>(dw) * static_cast<size_t>(dh), 255);
            if (!src || sw <= 0 || sh <= 0 || dw <= 0 || dh <= 0)
                return out;
            if (sw == dw && sh == dh) {
                std::copy_n(src, out.size(), out.begin());
                return out;
            }
            for (int y = 0; y < dh; ++y) {
                const int sy = std::min(sh - 1, (y * sh) / dh);
                const uint8_t* srow = src + static_cast<size_t>(sy) * static_cast<size_t>(sw);
                uint8_t* drow = out.data() + static_cast<size_t>(y) * static_cast<size_t>(dw);
                for (int x = 0; x < dw; ++x) {
                    const int sx = std::min(sw - 1, (x * sw) / dw);
                    drow[x] = srow[sx] ? 255 : 0;
                }
            }
            return out;
        }

        constexpr int kExportErodeRadius = 4;

        core::Tensor erodeMaskBoundaryU8(const uint8_t* src, const int w, const int h) {
            if (!src || w <= 0 || h <= 0)
                return {};
            const size_t width = static_cast<size_t>(w);
            auto out = core::Tensor::empty_unpinned({size_t(h), width}, core::DataType::UInt8);
            auto* dst = out.ptr<uint8_t>();
            // A minimum is nonzero exactly when the entire window is valid.
            // Reduce contiguous rows into one padded scanline, then the columns.
            // Padding with 255 clips the window at the image boundary.
            constexpr int radius = kExportErodeRadius;
            std::vector<uint8_t> vertical(width + 2 * radius, 255);
            auto* center = vertical.data() + radius;
            for (int y = 0; y < h; ++y) {
                const int first = std::max(0, y - radius);
                const int last = std::min(h - 1, y + radius);
                std::memcpy(center, src + size_t(first) * width, width);
                for (int sy = first + 1; sy <= last; ++sy) {
                    const auto* row = src + size_t(sy) * width;
                    for (size_t x = 0; x < width; ++x)
                        center[x] = std::min(center[x], row[x]);
                }
                auto* row = dst + size_t(y) * width;
                for (size_t x = 0; x < width; ++x) {
                    uint8_t minimum = vertical[x];
                    for (int k = 1; k <= 2 * radius; ++k)
                        minimum = std::min(minimum, vertical[x + k]);
                    row[x] = minimum ? 255 : 0;
                }
            }
            return out;
        }

        struct ColmapCameraKey {
            int32_t model_id = 1;
            uint64_t width = 0;
            uint64_t height = 0;
            int shutter_cw_turns = 0;
            std::vector<double> params;

            bool operator<(const ColmapCameraKey& other) const {
                if (model_id != other.model_id)
                    return model_id < other.model_id;
                if (width != other.width)
                    return width < other.width;
                if (height != other.height)
                    return height < other.height;
                if (shutter_cw_turns != other.shutter_cw_turns)
                    return shutter_cw_turns < other.shutter_cw_turns;
                return params < other.params;
            }
        };

        struct ColmapImage {
            uint32_t id = 0;
            uint32_t camera_id = 0;
            std::array<double, 4> qvec{};
            std::array<double, 3> tvec{};
            std::string name;
            std::filesystem::path source_video_path;
            std::filesystem::path source_image_path;
            std::filesystem::path staged_path;
            std::filesystem::path source_mask_path;
            int64_t source_pts = std::numeric_limits<int64_t>::min();
            double timestamp = 0.0;
            double timeline_timestamp = 0.0;
            uint32_t source_video_index = 0;
            bool virtual_view = false;
            bool starts_segment = false;
            int video_stream_index = -1;
            unsigned lens_index = 0;
            int rotate_cw_turns = 0;
            glm::dvec3 omega_camera{0.0};
            glm::dvec3 velocity_camera{0.0};
            bool has_omega_camera = false;
            bool has_velocity_camera = false;
            bool omega_from_gyro = false;
            core::Tensor valid_mask;
            core::Tensor secondary_valid_mask;
            // Per-frame layers over valid_mask, rendered only while the mask file is written.
            std::shared_ptr<const CaptureMaskSpec> capture_masks;
            std::optional<CaptureMaskSpec::AutomaticMask> refined_operator;
            uint64_t source_frame_index = 0;
            int source_width = 0;
            int source_height = 0;
            std::vector<io::ColmapBinaryPoint2D> source_points2D;

            [[nodiscard]] bool hasValidMask() const {
                return valid_mask.is_valid() || secondary_valid_mask.is_valid() || capture_masks;
            }
        };

        void attachValidMasks(ColmapImage& img, const CameraSample& sample) {
            const auto usable = [](const core::Tensor& mask) {
                return mask.is_valid() && mask.ndim() == 2 && mask.dtype() == core::DataType::UInt8 &&
                       mask.shape()[0] > 0 && mask.shape()[1] > 0;
            };
            if (usable(sample.native_valid_mask))
                img.valid_mask = sample.native_valid_mask;
            if (usable(sample.depth_valid_mask) &&
                (!img.valid_mask.is_valid() || sample.depth_valid_mask.data_ptr() != img.valid_mask.data_ptr()))
                img.secondary_valid_mask = sample.depth_valid_mask;
            img.source_width = sample.source_image_width;
            img.source_height = sample.source_image_height;
            if (sample.capture_masks && img.source_width > 0 && img.source_height > 0) {
                img.capture_masks = sample.capture_masks;
                img.source_frame_index = sample.source_frame_index;
            }
        }

        struct MaskCacheKey {
            const void* primary = nullptr;
            const void* secondary = nullptr;
            int rotate_cw_turns = 0;
            int width = 0;
            int height = 0;
            bool operator==(const MaskCacheKey&) const = default;
        };

        struct MaskCacheKeyHash {
            size_t operator()(const MaskCacheKey& k) const noexcept {
                size_t h = std::hash<const void*>{}(k.primary);
                h ^= std::hash<const void*>{}(k.secondary) + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
                h ^= std::hash<int>{}(k.rotate_cw_turns) + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
                h ^= std::hash<int>{}(k.width) + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
                h ^= std::hash<int>{}(k.height) + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
                return h;
            }
        };

        core::Tensor rotateImageU8Clockwise(const core::Tensor& src, int cw_turns);

        core::Tensor materializeCombinedValidMask(const ColmapImage& img) {
            core::Tensor base =
                img.capture_masks
                    ? img.capture_masks->composeNativeValidMask(img.lens_index, img.source_frame_index,
                                                                img.source_width, img.source_height, img.valid_mask,
                                                                img.refined_operator ? &*img.refined_operator : nullptr)
                    : img.valid_mask;
            if (img.secondary_valid_mask.is_valid()) {
                if (!base.is_valid()) {
                    base = img.secondary_valid_mask;
                } else if (base.data_ptr() != img.secondary_valid_mask.data_ptr()) {
                    base = composeBinaryValidMasks(base, img.secondary_valid_mask);
                }
            }
            if (base.is_valid() && img.rotate_cw_turns)
                base = rotateImageU8Clockwise(base, img.rotate_cw_turns);
            return base;
        }

        bool canExportDepthPointCloud(const Snapshot& state) {
            if (state.depth_surface_stale)
                return false;
            if (state.map_warp_epoch != state.depth_warp_epoch)
                return false;
            return state.depth_points.is_valid() && state.depth_points.ndim() == 2 &&
                   state.depth_points.shape()[1] == 3 && state.depth_points.shape()[0] >= 1000;
        }

        core::Tensor renderCpuMask(const core::Tensor& base, const int width, const int height) {
            const auto mask = base.as_device(core::Device::CPU).contiguous();
            const auto* pixels = mask.ptr<uint8_t>();
            if (!std::memchr(pixels, 0, mask.numel()))
                return {};
            const int mask_height = static_cast<int>(mask.shape()[0]);
            const int mask_width = static_cast<int>(mask.shape()[1]);
            if (width == mask_width && height == mask_height)
                return erodeMaskBoundaryU8(pixels, width, height);
            const auto resized = resizeMaskNearestU8(pixels, mask_width, mask_height, width, height);
            return erodeMaskBoundaryU8(resized.data(), width, height);
        }

        // Erode at output size so JPEG ringing across the boundary stays masked.
        // An empty tensor means every pixel is valid.
        core::Tensor renderValidMask(const ColmapImage& img, const int width, const int height) {
            const auto combined = materializeCombinedValidMask(img);
            if (!combined.is_valid())
                return {};
            if (combined.device() == core::Device::CUDA && combined.ndim() == 2 &&
                combined.shape()[0] == size_t(height) && combined.shape()[1] == size_t(width)) {
                const auto eroded = core::erode_binary_mask_u8(combined, kExportErodeRadius).as_device(core::Device::CPU);
                if (!std::memchr(eroded.ptr<uint8_t>(), 0, eroded.numel()))
                    return {};
                return eroded;
            }
            return renderCpuMask(combined, width, height);
        }

        struct ExportedCameraMaskEntry {
            uint32_t camera_id = 0;
            std::string selector;
            std::filesystem::path file;
        };

        core::Tensor renderStaticCameraMask(const ColmapImage& rep, const size_t src_lens,
                                            const int width, const int height) {
            core::Tensor base =
                rep.capture_masks
                    ? rep.capture_masks->composeStaticLensValidMask(
                          src_lens, rep.source_width, rep.source_height, rep.valid_mask)
                    : rep.valid_mask;
            if (!base.is_valid())
                return {};
            if (rep.rotate_cw_turns)
                base = rotateImageU8Clockwise(base, rep.rotate_cw_turns);
            return renderCpuMask(base, width, height);
        }

        bool imageHasOnlyStaticCameraMask(const ColmapImage& img, const bool camera_has_static_mask) {
            if (!camera_has_static_mask)
                return false;
            if (!img.source_mask_path.empty() || img.secondary_valid_mask.is_valid())
                return false;
            if (!img.capture_masks)
                return true;
            const size_t src_lens = img.capture_masks->sourceLensFor(img.lens_index, img.source_frame_index);
            return !img.capture_masks->hasDynamicMaskForFrame(img.lens_index, img.source_frame_index) &&
                   !img.capture_masks->hasStaticOverrideForLens(src_lens);
        }

        struct ExportedStaticCameraMasks {
            std::vector<ExportedCameraMaskEntry> entries;
            std::unordered_map<uint32_t, ExportedCameraMaskEntry> by_camera_id;
        };

        void throwIfExportCancelled(const std::stop_token& stop) {
            if (stop.stop_requested())
                throw core::OperationCancelled();
        }

        void writeExportMaskManifest(const std::filesystem::path& dir_path,
                                     const std::vector<ExportedCameraMaskEntry>& entries, bool strict_write) {
            // Reopening the folder finds the masks and their cameras through this list.
            std::vector<core::param::CameraMaskSpec> manifest;
            manifest.reserve(entries.size());
            for (const auto& entry : entries)
                manifest.push_back({.camera = entry.selector, .file = entry.file});
            if (const auto written = lfs::io::write_camera_masks_manifest(dir_path, manifest); !written) {
                if (strict_write)
                    throw std::runtime_error(LOCF("capture.export_mask_write_failed",
                                                  core::path_to_utf8(dir_path / lfs::io::CAMERA_MASKS_MANIFEST)));
                LOG_WARN("In-memory handoff could not write the static camera mask list: {}", written.error().message);
            }
        }

        template <typename MetaFn, typename DirFn>
        ExportedStaticCameraMasks exportStaticCameraMasksForCameras(
            const Snapshot& state,
            const std::vector<ColmapImage>& images,
            MetaFn&& camera_meta,
            DirFn&& ensure_camera_masks_dir,
            const bool strict_write,
            const std::stop_token& stop = {}) {
            throwIfExportCancelled(stop);
            ExportedStaticCameraMasks out;
            struct GroupInfo {
                int width = 0;
                int height = 0;
                bool uniform = true;
                std::vector<size_t> indices;
            };
            std::map<uint32_t, GroupInfo> groups;
            for (size_t i = 0; i < images.size(); ++i) {
                if ((i & 255u) == 0u)
                    throwIfExportCancelled(stop);
                const auto [cam_id, w, h] = camera_meta(i);
                if (cam_id == 0 || w <= 0 || h <= 0)
                    continue;
                auto& g = groups[cam_id];
                if (g.indices.empty()) {
                    g.width = w;
                    g.height = h;
                } else if (g.width != w || g.height != h) {
                    g.uniform = false;
                }
                g.indices.push_back(i);
            }
            if (groups.empty())
                return out;

            std::unordered_map<unsigned, size_t> lens_group_counts;
            std::unordered_map<uint32_t, std::optional<unsigned>> group_lens;
            for (const auto& [cam_id, g] : groups) {
                if (!g.uniform || g.indices.empty())
                    continue;
                const unsigned first_lens = images[g.indices[0]].lens_index;
                const bool same_lens = std::all_of(g.indices.begin(), g.indices.end(), [&](const size_t idx) {
                    return images[idx].lens_index == first_lens;
                });
                if (same_lens) {
                    group_lens[cam_id] = first_lens;
                    ++lens_group_counts[first_lens];
                }
            }

            bool dir_created = false;
            std::filesystem::path dir_path;
            const bool single_camera = groups.size() == 1;
            for (const auto& [cam_id, g] : groups) {
                throwIfExportCancelled(stop);
                if (!g.uniform || g.indices.empty())
                    continue;
                const auto& rep = images[g.indices[0]];
                const auto resolved_src_lens = [](const ColmapImage& img) -> size_t {
                    return img.capture_masks
                               ? img.capture_masks->sourceLensFor(img.lens_index, img.source_frame_index)
                               : size_t(img.lens_index);
                };
                const size_t rep_src_lens = resolved_src_lens(rep);
                const void* rep_valid_ptr = rep.valid_mask.is_valid() ? rep.valid_mask.data_ptr() : nullptr;
                const CaptureMaskSpec* rep_spec = rep.capture_masks.get();
                bool static_uniform = true;
                for (size_t k = 1; k < g.indices.size(); ++k) {
                    const auto& other = images[g.indices[k]];
                    const void* other_valid_ptr = other.valid_mask.is_valid() ? other.valid_mask.data_ptr() : nullptr;
                    if (other.rotate_cw_turns != rep.rotate_cw_turns ||
                        other_valid_ptr != rep_valid_ptr ||
                        other.capture_masks.get() != rep_spec ||
                        resolved_src_lens(other) != rep_src_lens) {
                        static_uniform = false;
                        break;
                    }
                }
                if (!static_uniform)
                    continue;
                const core::Tensor rendered = renderStaticCameraMask(rep, rep_src_lens, g.width, g.height);
                throwIfExportCancelled(stop);
                if (!rendered.is_valid())
                    continue;

                if (!dir_created) {
                    dir_path = ensure_camera_masks_dir();
                    lfs::core::native_fs::create_directories(dir_path);
                    dir_created = true;
                }
                std::string filename;
                if (state.lens_count >= 2 && group_lens.contains(cam_id) && group_lens[cam_id].has_value() &&
                    lens_group_counts[*group_lens[cam_id]] == 1) {
                    filename = std::format("lens{}.png", *group_lens[cam_id] + 1);
                } else {
                    filename = std::format("camera_{}.png", cam_id);
                }
                const auto dest = dir_path / core::utf8_to_path(filename);
                if (!core::save_png(dest, static_cast<const uint8_t*>(rendered.data_ptr()), g.width, g.height, 1, 8, 1)) {
                    if (strict_write)
                        throw std::runtime_error(LOCF("capture.export_mask_write_failed", core::path_to_utf8(dest)));
                    LOG_WARN("In-memory handoff could not write static camera mask '{}'; falling back to per-frame masks",
                             core::path_to_utf8(dest));
                    continue;
                }
                ExportedCameraMaskEntry entry{
                    .camera_id = cam_id,
                    .selector = single_camera ? std::string{} : std::to_string(cam_id),
                    .file = dest,
                };
                out.entries.push_back(entry);
                out.by_camera_id.emplace(cam_id, std::move(entry));
            }
            return out;
        }

        struct FrameMaskJob {
            size_t image = 0;
            int width = 0;
            int height = 0;
            std::filesystem::path path;
            std::shared_ptr<core::Camera> fallback_camera;
        };

        // Per-frame masks are never shared between images, so they are rendered concurrently.
        void writeFrameMasks(const std::vector<ColmapImage>& images, const std::vector<FrameMaskJob>& jobs,
                             const std::function<void()>& on_written = {},
                             const bool allow_in_memory_fallback = false,
                             const std::stop_token& stop = {}) {
            throwIfExportCancelled(stop);
            if (jobs.empty())
                return;
            const size_t budget = NativeVideoExtractWorkerPlan::cpuBudget(std::thread::hardware_concurrency());
            const size_t mask_threads = std::max<size_t>(1, std::min<size_t>(budget > 2 ? budget - 2 : budget, 16));
            tbb::task_arena arena(static_cast<int>(mask_threads));
            arena.execute([&] {
                tbb::parallel_for(size_t{0}, jobs.size(), [&](const size_t i) {
                    if (stop.stop_requested())
                        return;
                    const auto& job = jobs[i];
                    auto mask = renderValidMask(images[job.image], job.width, job.height);
                    if (stop.stop_requested())
                        return;
                    if (!mask.is_valid()) {
                        mask = core::Tensor::empty_unpinned({size_t(job.height), size_t(job.width)},
                                                            core::DataType::UInt8);
                        std::memset(mask.ptr<uint8_t>(), 255, mask.numel());
                    }
                    if (!core::save_png(job.path, mask.ptr<uint8_t>(), job.width, job.height, 1, 8, 1)) {
                        if (allow_in_memory_fallback && job.fallback_camera) {
                            job.fallback_camera->set_mask_path({});
                            job.fallback_camera->set_mask_tensor(std::move(mask));
                            LOG_WARN("In-memory handoff could not write frame mask '{}'; preserved mask in memory",
                                     core::path_to_utf8(job.path));
                        } else {
                            throw std::runtime_error("Cannot write mask " + core::path_to_utf8(job.path));
                        }
                    }
                    if (on_written && !stop.stop_requested())
                        on_written();
                });
            });
            throwIfExportCancelled(stop);
        }

        core::Tensor nativeLensView(const core::Tensor& frame, const Snapshot& state, const unsigned lens) {
            if (!state.packed_fisheye)
                return frame;
            const auto& packed = *state.packed_fisheye;
            return splitPackedFisheye(frame, packed.layout, packed.reverse_lenses).at(lens).contiguous();
        }

        using ExportUndistortion = std::vector<std::vector<core::PinholeView>>;
        ExportUndistortion planExportUndistortion(const std::vector<io::ColmapBinaryCameraRecord>& cameras,
                                                  const std::stop_token& stop = {});

        void undistortExportedDataset(
            const std::filesystem::path& images_dir,
            const std::filesystem::path& masks_dir,
            std::vector<ColmapImage>& images,
            const ExportUndistortion& maps,
            std::vector<io::ColmapBinaryCameraRecord>& cameras,
            const DatasetExportProgress& progress,
            std::vector<ExportedCameraMaskEntry>& camera_masks,
            const std::stop_token& stop = {});

        struct ColmapPoint3D {
            uint64_t id = 0;
            uint64_t source_landmark_id = 0;
            std::array<double, 3> xyz{};
            std::array<float, 3> normal{};
            bool has_normal = false;
            float reflectivity = 0.0f;
            bool has_reflectivity = false;
            std::array<uint8_t, 3> rgb{166, 166, 166};
            double error = 0.0;
            std::vector<io::ColmapBinaryTrackElement> track;
        };

        uint64_t packVoxelKey(const int64_t ix, const int64_t iy, const int64_t iz) noexcept {
            const uint64_t ux = static_cast<uint64_t>(ix + (1LL << 20)) & 0x1FFFFFULL;
            const uint64_t uy = static_cast<uint64_t>(iy + (1LL << 20)) & 0x1FFFFFULL;
            const uint64_t uz = static_cast<uint64_t>(iz + (1LL << 20)) & 0x1FFFFFULL;
            return (ux << 42) | (uy << 21) | uz;
        }

        // Core geometry- and confidence-aware pruning operating on aligned ColmapPoint3D candidates
        // with optional per-point confidence scores (e.g. from track length & parallax).
        struct PruneCandidateMetrics {
            size_t flat_pruned = 0;
            size_t budget_pruned = 0;
        };

        std::vector<size_t> selectGeometryAwareIndices(
            const std::vector<ColmapPoint3D>& candidates,
            const std::vector<float>& confidence_boost,
            const glm::dvec3& ref_centroid,
            const double scene_ref_radius,
            const PointCloudPruneOptions& opts,
            PruneCandidateMetrics* out_metrics = nullptr,
            const std::stop_token& stop = {}) {
            throwIfExportCancelled(stop);
            const size_t n = candidates.size();
            const auto all_idx = [n] {
                std::vector<size_t> indices(n);
                std::iota(indices.begin(), indices.end(), size_t{0});
                return indices;
            };
            if (n == 0)
                return all_idx();
            if (!opts.enable_geometry_pruning) {
                if (opts.target_max_points > 0 && n > opts.target_max_points) {
                    std::vector<size_t> strided;
                    strided.reserve(opts.target_max_points);
                    for (size_t k = 0; k < opts.target_max_points; ++k) {
                        if ((k & 4095u) == 0u)
                            throwIfExportCancelled(stop);
                        const size_t idx = std::min(
                            n - 1,
                            static_cast<size_t>((double(k) * double(n)) / double(opts.target_max_points)));
                        strided.push_back(idx);
                    }
                    if (out_metrics)
                        out_metrics->budget_pruned = n - strided.size();
                    return strided;
                }
                return all_idx();
            }
            // Small clouds (or clouds already within an explicit budget) are preserved intact.
            if (opts.target_max_points > 0 && n <= opts.target_max_points)
                return all_idx();
            if (opts.target_max_points == 0 && n <= 256)
                return all_idx();

            const double ref_r = std::max(1e-3, scene_ref_radius);
            const double coarse_cell = std::max(1e-4, ref_r * std::clamp(opts.flat_redundancy_voxel_ratio, 1e-4, 0.25));
            const double fine_cell = std::max(1e-4, ref_r * std::clamp(opts.detail_voxel_ratio, 1e-4, 0.1));
            const double inv_coarse = 1.0 / coarse_cell;
            const double inv_fine = 1.0 / fine_cell;

            struct CoarseVoxelStats {
                uint32_t count = 0;
                uint32_t normal_count = 0;
                double sum_nx = 0.0, sum_ny = 0.0, sum_nz = 0.0;
                double sum_r = 0.0, sum_g = 0.0, sum_b = 0.0;
                double sum_r2 = 0.0, sum_g2 = 0.0, sum_b2 = 0.0;
            };

            std::vector<uint64_t> coarse_keys(n);
            std::unordered_map<uint64_t, CoarseVoxelStats> coarse_map;
            coarse_map.reserve(n / 2 + 64);
            for (size_t i = 0; i < n; ++i) {
                if ((i & 2047u) == 0u)
                    throwIfExportCancelled(stop);
                const auto& pt = candidates[i];
                const int64_t ix = static_cast<int64_t>(std::floor((pt.xyz[0] - ref_centroid.x) * inv_coarse));
                const int64_t iy = static_cast<int64_t>(std::floor((pt.xyz[1] - ref_centroid.y) * inv_coarse));
                const int64_t iz = static_cast<int64_t>(std::floor((pt.xyz[2] - ref_centroid.z) * inv_coarse));
                const uint64_t key = packVoxelKey(ix, iy, iz);
                coarse_keys[i] = key;
                auto& v = coarse_map[key];
                ++v.count;
                if (pt.has_normal) {
                    ++v.normal_count;
                    v.sum_nx += double(pt.normal[0]);
                    v.sum_ny += double(pt.normal[1]);
                    v.sum_nz += double(pt.normal[2]);
                }
                const double r = double(pt.rgb[0]) / 255.0;
                const double g = double(pt.rgb[1]) / 255.0;
                const double b = double(pt.rgb[2]) / 255.0;
                v.sum_r += r;
                v.sum_g += g;
                v.sum_b += b;
                v.sum_r2 += r * r;
                v.sum_g2 += g * g;
                v.sum_b2 += b * b;
            }

            // Tiered geometry/confidence scoring:
            //   tier 2: primary representative of a non-flat (high-curvature / high-texture) fine voxel
            //   tier 1: primary representative of a flat planar coarse voxel
            //   tier 0: redundant intra-voxel duplicates (pruned when uncapped; lowest priority under budget)
            struct RankedPoint {
                size_t idx = 0;
                uint8_t tier = 0;
                float score = 0.0f;
            };
            std::vector<RankedPoint> ranked(n);
            std::unordered_map<uint64_t, std::pair<size_t, float>> best_flat_rep;
            best_flat_rep.reserve(coarse_map.size());
            std::unordered_map<uint64_t, std::pair<size_t, float>> best_detail_rep;
            best_detail_rep.reserve(n / 2 + 64);

            for (size_t i = 0; i < n; ++i) {
                if ((i & 2047u) == 0u)
                    throwIfExportCancelled(stop);
                const auto& pt = candidates[i];
                const auto& cv = coarse_map[coarse_keys[i]];
                const double inv_cnt = 1.0 / double(std::max<uint32_t>(1u, cv.count));
                float coherence = 0.5f;
                if (cv.normal_count >= 2) {
                    const double nlen = std::sqrt(cv.sum_nx * cv.sum_nx + cv.sum_ny * cv.sum_ny + cv.sum_nz * cv.sum_nz);
                    coherence = static_cast<float>(std::clamp(nlen / double(cv.normal_count), 0.0, 1.0));
                }
                const double mr = cv.sum_r * inv_cnt;
                const double mg = cv.sum_g * inv_cnt;
                const double mb = cv.sum_b * inv_cnt;
                const double var_rgb = std::max(0.0, cv.sum_r2 * inv_cnt - mr * mr) +
                                       std::max(0.0, cv.sum_g2 * inv_cnt - mg * mg) +
                                       std::max(0.0, cv.sum_b2 * inv_cnt - mb * mb);
                const float rgb_std = static_cast<float>(std::sqrt(var_rgb / 3.0));
                const float curvature = std::clamp(1.0f - coherence, 0.0f, 1.0f);
                const double dist = std::sqrt((pt.xyz[0] - ref_centroid.x) * (pt.xyz[0] - ref_centroid.x) +
                                              (pt.xyz[1] - ref_centroid.y) * (pt.xyz[1] - ref_centroid.y) +
                                              (pt.xyz[2] - ref_centroid.z) * (pt.xyz[2] - ref_centroid.z));
                const float rel_dist = static_cast<float>(dist / ref_r);
                const float conf = i < confidence_boost.size() ? confidence_boost[i] : 1.0f;
                const float base_score = (0.35f + 2.2f * curvature + 1.4f * rgb_std) * conf;
                const float score = base_score / (1.0f + 0.12f * rel_dist);
                ranked[i] = RankedPoint{i, 0, score};

                const bool is_flat_redundant =
                    cv.count >= 3 && cv.normal_count >= 2 &&
                    coherence >= opts.flat_normal_cos_threshold &&
                    rgb_std < opts.flat_color_std_threshold;
                if (is_flat_redundant) {
                    auto [it, ins] = best_flat_rep.try_emplace(coarse_keys[i], std::make_pair(i, conf));
                    if (!ins && conf > it->second.second)
                        it->second = {i, conf};
                } else {
                    const int64_t fx = static_cast<int64_t>(std::floor((pt.xyz[0] - ref_centroid.x) * inv_fine));
                    const int64_t fy = static_cast<int64_t>(std::floor((pt.xyz[1] - ref_centroid.y) * inv_fine));
                    const int64_t fz = static_cast<int64_t>(std::floor((pt.xyz[2] - ref_centroid.z) * inv_fine));
                    const uint64_t fkey = packVoxelKey(fx, fy, fz);
                    auto [it, ins] = best_detail_rep.try_emplace(fkey, std::make_pair(i, conf));
                    if (!ins && conf > it->second.second)
                        it->second = {i, conf};
                }
            }

            throwIfExportCancelled(stop);
            size_t primary_count = 0;
            for (const auto& [k, rep] : best_flat_rep) {
                (void)k;
                ranked[rep.first].tier = 1;
                ++primary_count;
            }
            for (const auto& [k, rep] : best_detail_rep) {
                (void)k;
                if (ranked[rep.first].tier == 0)
                    ++primary_count;
                ranked[rep.first].tier = 2;
            }
            throwIfExportCancelled(stop);

            std::vector<size_t> kept;
            if (opts.target_max_points == 0) {
                // Geometry-driven uncapped mode: drop all tier-0 intra-voxel flat/dense duplicates.
                kept.reserve(primary_count);
                for (const auto& rp : ranked) {
                    if (rp.tier > 0)
                        kept.push_back(rp.idx);
                }
                if (out_metrics && n > kept.size())
                    out_metrics->flat_pruned = n - kept.size();
            } else {
                // Budget-constrained mode: preserve a structural floor of tier-1 flat surface
                // representatives so flat walls/floors/desks are never wiped out to zero when
                // tier-2 fine detail alone exceeds target_max_points, while still dedicating
                // >= 80% of the budget to corners/edges/textured detail.
                const auto score_better = [](const RankedPoint& a, const RankedPoint& b) {
                    if (a.score != b.score)
                        return a.score > b.score;
                    return a.idx < b.idx;
                };
                const auto rank_better = [&](const RankedPoint& a, const RankedPoint& b) {
                    if (a.tier != b.tier)
                        return a.tier > b.tier;
                    return score_better(a, b);
                };

                size_t tier1_count = 0;
                size_t tier2_count = 0;
                for (const auto& rp : ranked) {
                    if (rp.tier == 1)
                        ++tier1_count;
                    else if (rp.tier == 2)
                        ++tier2_count;
                }

                kept.reserve(opts.target_max_points);
                if (primary_count > opts.target_max_points && tier1_count > 0 && tier2_count > 0) {
                    const size_t min_tier1_floor =
                        std::min(tier1_count, std::max<size_t>(1, (opts.target_max_points * 20) / 100));
                    const size_t tier2_quota =
                        std::min(tier2_count, opts.target_max_points - min_tier1_floor);
                    const size_t tier1_quota =
                        std::min(tier1_count, opts.target_max_points - tier2_quota);

                    std::vector<RankedPoint> t2_pts, t1_pts;
                    t2_pts.reserve(tier2_count);
                    t1_pts.reserve(tier1_count);
                    for (const auto& rp : ranked) {
                        if (rp.tier == 2)
                            t2_pts.push_back(rp);
                        else if (rp.tier == 1)
                            t1_pts.push_back(rp);
                    }
                    if (t2_pts.size() > tier2_quota) {
                        std::nth_element(
                            t2_pts.begin(),
                            t2_pts.begin() + static_cast<std::ptrdiff_t>(tier2_quota),
                            t2_pts.end(),
                            score_better);
                    }
                    if (t1_pts.size() > tier1_quota) {
                        std::nth_element(
                            t1_pts.begin(),
                            t1_pts.begin() + static_cast<std::ptrdiff_t>(tier1_quota),
                            t1_pts.end(),
                            score_better);
                    }
                    for (size_t k = 0; k < tier2_quota; ++k)
                        kept.push_back(t2_pts[k].idx);
                    for (size_t k = 0; k < tier1_quota; ++k)
                        kept.push_back(t1_pts[k].idx);
                } else {
                    std::nth_element(
                        ranked.begin(),
                        ranked.begin() + static_cast<std::ptrdiff_t>(opts.target_max_points),
                        ranked.end(),
                        rank_better);
                    for (size_t k = 0; k < opts.target_max_points; ++k)
                        kept.push_back(ranked[k].idx);
                }
                if (out_metrics) {
                    out_metrics->flat_pruned = n > primary_count ? (n - primary_count) : 0;
                    out_metrics->budget_pruned = primary_count > opts.target_max_points
                                                     ? (primary_count - opts.target_max_points)
                                                     : 0;
                }
            }

            throwIfExportCancelled(stop);
            std::sort(kept.begin(), kept.end());
            return kept;
        }

        // Dense fusion rows all have unit confidence. Stable Morton ordering of
        // integer cell coordinates picks the first input row on equal confidence.
        // Keep the confidence-weighted sparse path in selectGeometryAwareIndices.
        namespace seed {
            using core::DataType;
            using core::Device;
            using core::Tensor;

            Tensor rotateRows(const Tensor& xyz, const glm::dmat3& rotation) {
                if (rotation == glm::dmat3(1.0))
                    return xyz;
                // GLM columns are the rows of the right-hand matrix for row vectors.
                std::vector<float> matrix;
                matrix.reserve(9);
                for (int c = 0; c < 3; ++c)
                    for (int r = 0; r < 3; ++r)
                        matrix.push_back(float(rotation[c][r]));
                return xyz.matmul(Tensor::from_vector(matrix, {3, 3}, xyz.device()));
            }

            Tensor row(const glm::dvec3& v) {
                return Tensor::from_vector({float(v.x), float(v.y), float(v.z)}, {1, 3}, Device::CUDA);
            }

            double radius98(const Tensor& xyz, const Tensor& center, size_t samples, size_t min_valid) {
                const size_t n = xyz.shape()[0];
                const auto sample = xyz.slice(0, 0, n, std::max<size_t>(1, n / samples)).contiguous();
                // The radial quantile cannot be inferred from three axial quantiles.
                const auto r2 = sample.sub(center).square().sum(1);
                const std::array<float, 1> q98{0.98f};
                const auto bounds = core::compute_1d_quantiles(r2, q98, 0);
                return bounds.valid && bounds.valid_count >= min_valid && !bounds.values.empty()
                           ? std::sqrt(std::max(1e-6, double(bounds.values[0])))
                           : 0.0;
            }

            struct Groups {
                Tensor order;
                Tensor first;
            };

            Groups groupCells(const Tensor& relative, double cell) {
                const auto cells = relative.mul(float(1.0 / cell)).floor().contiguous();
                const auto order = io::morton_sort_indices_for_positions(cells);
                if (!order.is_valid())
                    throw std::runtime_error("Failed to group training seed voxels");
                const size_t n = order.numel();
                if (n == 1)
                    return {order, Tensor::ones_bool({1})};
                const auto sorted = cells.index_select(0, order);
                const auto starts = sorted.slice(0, 1, n).ne(sorted.slice(0, 0, n - 1)).any(1);
                return {order, Tensor::cat({Tensor::ones_bool({1}), starts}, 0)};
            }

            // Select by descending score and original row index. Use the sorted
            // threshold only, since the device sort need not be stable on ties.
            Tensor best(const Tensor& eligible, const Tensor& scores, size_t count, size_t quota) {
                if (quota >= count)
                    return eligible;
                if (!quota)
                    return Tensor::zeros_bool(eligible.shape());
                const auto values = core::compact_rows_by_mask(scores, eligible);
                const auto sorted = values.sort(0, true).first;
                const float cutoff = sorted.slice(0, quota - 1, quota).item<float>();
                const auto higher = eligible.logical_and(scores.gt(cutoff));
                const auto ties = eligible.logical_and(scores.eq(cutoff));
                const auto remaining = int(quota) - int(higher.sum().item<int64_t>());
                return higher.logical_or(ties.logical_and(ties.as_dtype(DataType::Int32).cumsum().le(remaining)));
            }

            Tensor selectedRows(const Tensor& mask) {
                auto indices = Tensor::empty({mask.numel()}, Device::CUDA, DataType::Int32);
                auto count = Tensor::empty({1}, Device::CUDA, DataType::Int32);
                core::flagged_indices_async(mask, indices, count);
                return indices.slice(0, 0, size_t(count.item<int>()));
            }

            Tensor geometryMask(const Tensor& relative, const Tensor& rgb, const Tensor& normals,
                                double radius, const PointCloudPruneOptions& opts, PruneCandidateMetrics& metrics,
                                const std::stop_token& stop) {
                const size_t n = relative.shape()[0];
                const double coarse = std::max(1e-4, radius * std::clamp(opts.flat_redundancy_voxel_ratio, 1e-4, 0.25));
                const double fine = std::max(1e-4, radius * std::clamp(opts.detail_voxel_ratio, 1e-4, 0.1));
                Tensor flat, flat_rep, scores;
                {
                    const auto groups = groupCells(relative, coarse);
                    const auto sorted_ids = groups.first.as_dtype(DataType::Int32).cumsum().sub(1);
                    const size_t bins = size_t(sorted_ids.slice(0, n - 1, n).item<int>()) + 1;
                    auto ids = Tensor::empty({n}, Device::CUDA, DataType::Int32);
                    ids.scatter_(0, groups.order, sorted_ids);
                    throwIfExportCancelled(stop);
                    auto stats = Tensor::zeros({bins, 11});
                    {
                        const auto color = rgb.as_dtype(DataType::Float32).div(255.f);
                        const auto normal_count = normals.square().sum(1, true).gt(0.f).as_dtype(DataType::Float32);
                        const auto fields = Tensor::cat({Tensor::ones({n, 1}), normal_count, normals, color, color.square()}, 1);
                        stats.index_add_(0, ids, fields);
                    }
                    const auto counts = stats.slice(1, 0, 1).contiguous();
                    const auto nc = stats.slice(1, 1, 2).contiguous();
                    const auto coherence = Tensor::where(
                        nc.ge(2.f), stats.slice(1, 2, 5).square().sum(1, true).sqrt().div(nc.maximum(1.f)).clamp(0.f, 1.f),
                        Tensor::full({1}, 0.5f));
                    const auto means = stats.slice(1, 5, 8).div(counts);
                    const auto variance = stats.slice(1, 8, 11).div(counts).sub(means.square()).maximum(0.f);
                    const auto deviation = variance.sum(1, true).div(3.f).sqrt();
                    const auto planar = counts.ge(3.f).logical_and(nc.ge(2.f)).logical_and(coherence.ge(opts.flat_normal_cos_threshold)).logical_and(deviation.lt(opts.flat_color_std_threshold));
                    flat = planar.squeeze(1).index_select(0, ids);
                    const auto reps = core::compact_rows_by_mask(groups.order, groups.first);
                    flat_rep = Tensor::zeros_bool({n});
                    flat_rep.scatter_(0, reps, planar.squeeze(1));
                    if (opts.target_max_points) {
                        const auto base = coherence.mul(-2.2f).add(2.55f).add(deviation.mul(1.4f));
                        scores = base.squeeze(1).index_select(0, ids).div(relative.square().sum(1).sqrt().mul(float(0.12 / radius)).add(1.f));
                    }
                }
                throwIfExportCancelled(stop);
                auto detail_rep = Tensor::zeros_bool({n});
                {
                    const auto detail = selectedRows(flat.logical_not());
                    if (detail.numel()) {
                        const auto groups = groupCells(relative.index_select(0, detail), fine);
                        const auto first = core::compact_rows_by_mask(groups.order, groups.first);
                        detail_rep.scatter_(0, detail.index_select(0, first), 1.f);
                    }
                }
                const size_t nf = size_t(flat_rep.sum().item<int64_t>());
                const size_t nd = size_t(detail_rep.sum().item<int64_t>());
                const size_t budget = opts.target_max_points;
                metrics.flat_pruned = n - nf - nd;
                const auto primary = flat_rep.logical_or(detail_rep);
                if (!budget || budget == nf + nd)
                    return primary;
                if (budget > nf + nd)
                    return primary.logical_or(best(primary.logical_not(), scores, n - nf - nd, budget - nf - nd));
                metrics.budget_pruned = nf + nd - budget;
                const size_t floor = std::min(nf, std::max<size_t>(1, budget * 20 / 100));
                const size_t details = std::min(nd, budget - floor);
                return best(detail_rep, scores, nd, details).logical_or(best(flat_rep, scores, nf, budget - details));
            }

            Tensor uniformRows(size_t n, size_t keep) {
                std::vector<int> rows(keep);
                for (size_t i = 0; i < keep; ++i)
                    rows[i] = int(double(i) * double(n) / double(keep));
                return Tensor::from_vector(rows, {keep}, Device::CUDA);
            }

            struct DenseResult {
                PrunedPointCloud cloud;
                double radius = 0;
                double cutoff_sq = std::numeric_limits<double>::infinity();
            };

            // The public pruning API returns CPU tensors. Handoff keeps the same
            // selection resident, downloading only when serializing a sparse model.
            std::optional<DenseResult> pruneCuda(
                const Tensor& xyz, const Tensor& colors, const Tensor& normals, const PointCloudPruneOptions& options,
                const glm::dmat3& alignment, const glm::dvec3* camera_center, double span,
                const std::stop_token& stop = {}) {
                const size_t total = xyz.shape()[0];
                if (xyz.device() != Device::CUDA || total > size_t(std::numeric_limits<int>::max()) / 3)
                    return std::nullopt;
                // Reserve headroom for Morton sort, attributes, and voxel reductions.
                size_t free_bytes = 0, device_bytes = 0;
                if (cudaMemGetInfo(&free_bytes, &device_bytes) != cudaSuccess ||
                    total > free_bytes / (options.enable_geometry_pruning ? 256 : 96))
                    return std::nullopt;

                DenseResult result;
                auto& out = result.cloud;
                out.input_points = total;
                auto positions = rotateRows(xyz.contiguous(), alignment);
                auto valid = positions.isfinite().all(1);
                Tensor center;
                if (camera_center) {
                    center = row(*camera_center);
                    if (total >= 200)
                        result.radius = radius98(positions, center, 8192, 64);
                    if (result.radius > 0) {
                        const double cutoff = std::max({8.0 * result.radius, 6.0 * span, 1e-3});
                        result.cutoff_sq = cutoff * cutoff;
                        valid = valid.logical_and(positions.sub(center).square().sum(1).le(float(result.cutoff_sq)));
                    }
                }
                auto rows = selectedRows(valid);
                size_t n = rows.numel();
                if (!n)
                    return result;
                if (!options.enable_geometry_pruning && options.target_max_points && n > options.target_max_points) {
                    rows = rows.index_select(0, uniformRows(n, options.target_max_points));
                    out.budget_points_pruned = n - rows.numel();
                    n = rows.numel();
                }
                throwIfExportCancelled(stop);
                out.means = n == total ? positions : positions.index_select(0, rows);
                const auto gather = [&](const Tensor& data) {
                    const auto dense = data.as_device(Device::CUDA).contiguous();
                    return n == total ? dense : dense.index_select(0, rows);
                };
                const auto zero = Tensor::zeros({1});
                if (colors.is_valid() && colors.shape() == xyz.shape() && colors.dtype() == DataType::UInt8) {
                    out.colors = gather(colors);
                } else if (colors.is_valid() && colors.shape() == xyz.shape() && colors.dtype() == DataType::Float32) {
                    const auto rgb = gather(colors);
                    out.colors = Tensor::where(rgb.isfinite(), rgb.clamp(0.f, 1.f), zero)
                                     .mul(255.f)
                                     .add(0.5f)
                                     .floor()
                                     .as_dtype(DataType::UInt8);
                } else {
                    out.colors = Tensor::full({n, 3}, 166.f, Device::CUDA, DataType::UInt8);
                }
                if (normals.is_valid() && normals.shape() == xyz.shape() && normals.dtype() == DataType::Float32) {
                    const auto rotated = rotateRows(gather(normals), alignment);
                    const auto length = rotated.square().sum(1, true).sqrt();
                    const auto good = length.isfinite().logical_and(length.gt(1e-4f));
                    if (!camera_center || good.any().item<bool>())
                        out.normals = Tensor::where(good, rotated.div(length.maximum(1e-4f)), zero);
                }
                const size_t limit = options.target_max_points ? options.target_max_points : 256;
                if (options.enable_geometry_pruning && n > limit) {
                    if (!camera_center) {
                        center = out.means.mean(0, true);
                        result.radius = radius98(out.means, center, 4096, 1);
                    }
                    const double radius = std::max({result.radius, span, camera_center ? 1e-2 : 1e-3});
                    const auto relative = out.means.sub(center);
                    // Morton coordinates must distinguish adjacent integer cells on all axes.
                    const auto bounds = core::compute_finite_xyz_minmax(relative);
                    const double cell = std::max(1e-4, radius * std::clamp(
                                                                    std::min(options.flat_redundancy_voxel_ratio, options.detail_voxel_ratio), 1e-4, 0.1));
                    if (!bounds.valid || bounds.valid_count != n)
                        return std::nullopt;
                    for (size_t axis = 0; axis < 3; ++axis)
                        if (std::max(std::abs(bounds.min[axis]), std::abs(bounds.max[axis])) > cell * 500000)
                            return std::nullopt;
                    PruneCandidateMetrics metrics;
                    const auto mask = geometryMask(relative, out.colors,
                                                   out.normals.is_valid() ? out.normals : Tensor::zeros({n, 3}),
                                                   radius, options, metrics, stop);
                    const std::array planes{out.means, out.colors, out.normals};
                    auto compact = core::compact_rows_multi_by_mask(planes, mask);
                    out.means = std::move(compact[0]);
                    out.colors = std::move(compact[1]);
                    out.normals = std::move(compact[2]);
                    out.flat_points_pruned = metrics.flat_pruned;
                    out.budget_points_pruned = metrics.budget_pruned;
                } else if (camera_center && n == total) {
                    // Even an unfiltered handoff must own its writable seed rows.
                    if (out.means.data_ptr() == xyz.data_ptr())
                        out.means = out.means.clone();
                    if (colors.is_valid() && out.colors.data_ptr() == colors.data_ptr())
                        out.colors = out.colors.clone();
                }
                out.output_points = out.means.shape()[0];
                return result;
            }

            void prependHostRows(const PrunedPointCloud& dense, std::vector<ColmapPoint3D>& points,
                                 const std::stop_token& stop) {
                if (!dense.output_points)
                    return;
                const auto xyz = dense.means.as_device(Device::CPU);
                const auto rgb = dense.colors.as_device(Device::CPU);
                const auto normals = dense.normals.is_valid() ? dense.normals.as_device(Device::CPU) : Tensor{};
                const auto* positions = xyz.ptr<float>();
                const auto* colors = rgb.ptr<uint8_t>();
                const auto* directions = normals.is_valid() ? normals.ptr<float>() : nullptr;
                points.insert(points.begin(), dense.output_points, ColmapPoint3D{});
                for (size_t i = 0; i < dense.output_points; ++i) {
                    if ((i & 4095u) == 0u)
                        throwIfExportCancelled(stop);
                    auto& point = points[i];
                    std::copy_n(positions + 3 * i, 3, point.xyz.begin());
                    std::copy_n(colors + 3 * i, 3, point.rgb.begin());
                    if (directions) {
                        std::copy_n(directions + 3 * i, 3, point.normal.begin());
                        point.has_normal = point.normal != std::array<float, 3>{};
                    }
                }
            }

        } // namespace seed

        bool isPathInsideOrEqual(const std::filesystem::path& candidate,
                                 const std::filesystem::path& target_dir) {
            auto part = candidate.begin();
            for (const auto& target : target_dir) {
                if (part == candidate.end())
                    return false;
#ifdef _WIN32
                if (CompareStringOrdinal(part->c_str(), -1, target.c_str(), -1, TRUE) != CSTR_EQUAL)
#else
                if (*part != target)
#endif
                    return false;
                ++part;
            }
            return true;
        }

        void clearDirectoryEntries(const std::filesystem::path& dir) {
            std::error_code ec;
            if (!lfs::core::native_fs::is_directory(dir, ec))
                return;
            for (const auto& entry : lfs::core::native_fs::directory_iterator(dir, ec)) {
                std::error_code rm_ec;
                lfs::core::native_fs::remove_all(entry.path(), rm_ec);
            }
        }

        void savePointCloudPly(const std::filesystem::path& path,
                               const std::vector<ColmapPoint3D>& points,
                               const bool include_normals,
                               const bool include_reflectivity = false,
                               const std::stop_token& stop = {}) {
            throwIfExportCancelled(stop);
            const size_t n = points.size();
            auto means = core::Tensor::empty({n, 3}, core::Device::CPU, core::DataType::Float32);
            auto colors = core::Tensor::empty({n, 3}, core::Device::CPU, core::DataType::UInt8);
            core::Tensor normals;
            if (include_normals)
                normals = core::Tensor::empty({n, 3}, core::Device::CPU, core::DataType::Float32);
            core::Tensor reflectivity;
            if (include_reflectivity)
                reflectivity = core::Tensor::empty({n}, core::Device::CPU, core::DataType::Float32);

            float* m_ptr = means.ptr<float>();
            uint8_t* c_ptr = colors.ptr<uint8_t>();
            float* n_ptr = include_normals ? normals.ptr<float>() : nullptr;
            float* r_ptr = include_reflectivity ? reflectivity.ptr<float>() : nullptr;
            for (size_t i = 0; i < n; ++i) {
                if ((i & 4095u) == 0u)
                    throwIfExportCancelled(stop);
                const auto& pt = points[i];
                m_ptr[3 * i + 0] = static_cast<float>(pt.xyz[0]);
                m_ptr[3 * i + 1] = static_cast<float>(pt.xyz[1]);
                m_ptr[3 * i + 2] = static_cast<float>(pt.xyz[2]);
                c_ptr[3 * i + 0] = pt.rgb[0];
                c_ptr[3 * i + 1] = pt.rgb[1];
                c_ptr[3 * i + 2] = pt.rgb[2];
                if (n_ptr) {
                    n_ptr[3 * i + 0] = pt.has_normal ? pt.normal[0] : 0.0f;
                    n_ptr[3 * i + 1] = pt.has_normal ? pt.normal[1] : 0.0f;
                    n_ptr[3 * i + 2] = pt.has_normal ? pt.normal[2] : 0.0f;
                }
                if (r_ptr) {
                    r_ptr[i] = pt.has_reflectivity ? pt.reflectivity : 0.0f;
                }
            }

            throwIfExportCancelled(stop);
            core::PointCloud pc(std::move(means), std::move(colors));
            if (include_normals)
                pc.normals = std::move(normals);
            if (include_reflectivity)
                pc.reflectivity = std::move(reflectivity);
            io::PlySaveOptions save_opts{.output_path = path, .binary = true};
            if (stop.stop_possible()) {
                save_opts.progress_callback = [&stop](float, const std::string&) {
                    return !stop.stop_requested();
                };
            }
            const auto res = io::save_ply(pc, save_opts);
            throwIfExportCancelled(stop);
            if (!res)
                throw std::runtime_error(res.error().format());
        }

        bool matrixFinite(const glm::dmat3& m) {
            for (int c = 0; c < 3; ++c)
                for (int r = 0; r < 3; ++r)
                    if (!std::isfinite(m[c][r]))
                        return false;
            return true;
        }

        bool vectorFinite(const glm::dvec3& v) {
            return std::isfinite(v.x) && std::isfinite(v.y) && std::isfinite(v.z);
        }

        struct DatasetPlacement {
            glm::dmat3 rotation{1.0};
            glm::dvec3 translation{0.0};
            double scale = 1.0;
            bool active = false;

            explicit DatasetPlacement(const std::optional<glm::dmat4>& transform) {
                if (!transform || *transform == glm::dmat4(1.0))
                    return;
                const auto& m = *transform;
                const auto invalid = [] { throw std::invalid_argument(LOC("capture.err_dataset_transform")); };
                for (int c = 0; c < 4; ++c)
                    for (int r = 0; r < 4; ++r)
                        if (!std::isfinite(m[c][r]))
                            invalid();
                constexpr double tolerance = 1e-4;
                if (std::abs(m[0][3]) > tolerance || std::abs(m[1][3]) > tolerance ||
                    std::abs(m[2][3]) > tolerance || std::abs(m[3][3] - 1.0) > tolerance)
                    invalid();
                const glm::dmat3 linear(m);
                scale = glm::length(linear[0]);
                if (!std::isfinite(scale) || scale <= 1e-8)
                    invalid();
                for (int i = 0; i < 3; ++i) {
                    const double length = glm::length(linear[i]);
                    if (!std::isfinite(length) || std::abs(length / scale - 1.0) > tolerance)
                        invalid();
                    rotation[i] = linear[i] / length;
                }
                if (std::abs(glm::dot(rotation[0], rotation[1])) > tolerance ||
                    std::abs(glm::dot(rotation[0], rotation[2])) > tolerance ||
                    std::abs(glm::dot(rotation[1], rotation[2])) > tolerance ||
                    std::abs(glm::determinant(rotation) - 1.0) > tolerance)
                    invalid();
                // Scene node matrices are float; restore an orthonormal rotation
                // before producing COLMAP's rigid camera poses.
                rotation = glm::mat3_cast(glm::normalize(glm::quat_cast(rotation)));
                translation = glm::dvec3(m[3]);
                active = true;
            }

            [[nodiscard]] glm::dvec3 point(const glm::dvec3& value) const {
                return active ? scale * (rotation * value) + translation : value;
            }

            void apply(ColmapImage& image) const {
                if (!active)
                    return;
                const glm::dmat3 R = glm::mat3_cast(glm::dquat(image.qvec[0], image.qvec[1], image.qvec[2], image.qvec[3]));
                const glm::dvec3 t(image.tvec[0], image.tvec[1], image.tvec[2]);
                const glm::dmat3 placed_R = R * glm::transpose(rotation);
                const glm::dvec3 placed_t = scale * t - placed_R * translation;
                const auto q = glm::normalize(glm::quat_cast(placed_R));
                image.qvec = {q.w, q.x, q.y, q.z};
                image.tvec = {placed_t.x, placed_t.y, placed_t.z};
                if (image.has_velocity_camera)
                    image.velocity_camera *= scale;
            }

            void apply(std::vector<ColmapPoint3D>& points) const {
                if (!active)
                    return;
                for (auto& pt : points) {
                    const auto p = point(glm::dvec3(pt.xyz[0], pt.xyz[1], pt.xyz[2]));
                    pt.xyz = {p.x, p.y, p.z};
                    if (pt.has_normal) {
                        const glm::dvec3 n = rotation * glm::dvec3(pt.normal[0], pt.normal[1], pt.normal[2]);
                        pt.normal = {static_cast<float>(n.x), static_cast<float>(n.y), static_cast<float>(n.z)};
                    }
                }
            }
        };

        size_t appendSparseSupplement(const Snapshot& state,
                                      const glm::dmat3& alignment,
                                      const glm::dvec3& camera_centroid,
                                      const double camera_span,
                                      const double dense_p98,
                                      const double max_distance_sq,
                                      const bool hybrid,
                                      const size_t total_budget,
                                      const size_t sparse_budget,
                                      bool& output_has_normals,
                                      std::vector<ColmapPoint3D>& points,
                                      const std::stop_token& stop = {},
                                      const core::Tensor* dense_cuda = nullptr,
                                      const std::unordered_map<uint64_t, uint32_t>* exported_obs_counts = nullptr) {
            throwIfExportCancelled(stop);
            if (sparse_budget == 0 || !state.points.is_valid() || state.points.ndim() != 2 ||
                state.points.shape()[1] != 3 || state.points.shape()[0] == 0 ||
                state.points.dtype() != core::DataType::Float32) {
                return 0;
            }

            const double scene_ref = std::max({dense_p98, camera_span, 1e-2});
            const double inv_occ_cell = 1.0 / std::max(1e-3, 0.012 * scene_ref);
            const double inv_cluster_cell = 1.0 / std::max(4e-3, 0.12 * scene_ref);
            const double sparse_max_radius = dense_p98 > 0.0
                                                 ? std::max(12.0 * dense_p98, 20.0 * camera_span)
                                                 : (std::isfinite(max_distance_sq)
                                                        ? std::sqrt(max_distance_sq)
                                                        : std::numeric_limits<double>::infinity());
            const double sparse_max_distance_sq =
                std::isfinite(sparse_max_radius) ? sparse_max_radius * sparse_max_radius : max_distance_sq;
            const double min_interior_distance_sq =
                camera_span > 1e-3 ? (0.55 * camera_span) * (0.55 * camera_span) : 0.0;
            const bool have_gravity_up = state.gravity_alignment.available && state.gravity_leveling;

            std::unordered_set<uint64_t> dense_voxels;
            core::Tensor covered;
            if (!hybrid && dense_cuda && dense_cuda->is_valid()) {
                const auto center = seed::row(camera_centroid);
                core::TensorVoxelOccupancy grid;
                grid.reset(dense_cuda->shape()[0], float(inv_occ_cell), core::Device::CUDA);
                grid.insert_points(dense_cuda->sub(center));
                if (!grid.had_overflow()) {
                    const auto sparse = seed::rotateRows(state.points.as_device(core::Device::CUDA), alignment);
                    covered = grid.query_occupied(sparse.sub(center)).as_device(core::Device::CPU);
                } else {
                    const auto dense_cpu = dense_cuda->as_device(core::Device::CPU).contiguous();
                    const float* dp = dense_cpu.ptr<float>();
                    const size_t dn = dense_cpu.shape()[0];
                    dense_voxels.reserve(dn / 4 + 16);
                    for (size_t di = 0; di < dn; ++di) {
                        if ((di & 4095u) == 0u)
                            throwIfExportCancelled(stop);
                        dense_voxels.insert(packVoxelKey(
                            static_cast<int64_t>(std::floor((double(dp[di * 3 + 0]) - camera_centroid.x) * inv_occ_cell)),
                            static_cast<int64_t>(std::floor((double(dp[di * 3 + 1]) - camera_centroid.y) * inv_occ_cell)),
                            static_cast<int64_t>(std::floor((double(dp[di * 3 + 2]) - camera_centroid.z) * inv_occ_cell))));
                    }
                }
            }
            const auto* occupied = covered.is_valid() ? covered.ptr<uint8_t>() : nullptr;
            if (!hybrid)
                dense_voxels.reserve(points.size() / 4 + 16);
            for (size_t pi = 0; !hybrid && pi < points.size(); ++pi) {
                if ((pi & 4095u) == 0u)
                    throwIfExportCancelled(stop);
                const auto& point = points[pi];
                dense_voxels.insert(packVoxelKey(
                    static_cast<int64_t>(std::floor((point.xyz[0] - camera_centroid.x) * inv_occ_cell)),
                    static_cast<int64_t>(std::floor((point.xyz[1] - camera_centroid.y) * inv_occ_cell)),
                    static_cast<int64_t>(std::floor((point.xyz[2] - camera_centroid.z) * inv_occ_cell))));
            }

            const auto sparse_points_cpu = state.points.as_device(core::Device::CPU).contiguous();
            const size_t sparse_count = sparse_points_cpu.shape()[0];
            const float* sparse_points = sparse_points_cpu.ptr<float>();
            const bool have_colors = state.colors.is_valid() && state.colors.ndim() == 2 &&
                                     state.colors.shape()[0] == sparse_count && state.colors.shape()[1] == 3;
            const auto colors_cpu = have_colors ? state.colors.as_device(core::Device::CPU).contiguous() : core::Tensor{};
            const float* colors_f32 =
                have_colors && colors_cpu.dtype() == core::DataType::Float32 ? colors_cpu.ptr<float>() : nullptr;
            const uint8_t* colors_u8 =
                have_colors && colors_cpu.dtype() == core::DataType::UInt8 ? colors_cpu.ptr<uint8_t>() : nullptr;
            const bool have_normals = state.point_normals.is_valid() && state.point_normals.ndim() == 2 &&
                                      state.point_normals.shape()[0] == sparse_count &&
                                      state.point_normals.shape()[1] == 3 &&
                                      state.point_normals.dtype() == core::DataType::Float32;
            const auto normals_cpu = have_normals ? state.point_normals.as_device(core::Device::CPU).contiguous() : core::Tensor{};
            const float* normals_f32 = have_normals ? normals_cpu.ptr<float>() : nullptr;
            const bool have_tracks = state.point_track_lengths.is_valid() &&
                                     state.point_track_lengths.ndim() == 1 &&
                                     state.point_track_lengths.shape()[0] == sparse_count &&
                                     state.point_track_lengths.dtype() == core::DataType::Int32;
            const auto tracks_cpu = have_tracks ? state.point_track_lengths.as_device(core::Device::CPU).contiguous() : core::Tensor{};
            const int32_t* tracks_i32 = have_tracks ? tracks_cpu.ptr<int32_t>() : nullptr;
            const bool have_parallax = state.point_parallax_deg.is_valid() &&
                                       state.point_parallax_deg.ndim() == 1 &&
                                       state.point_parallax_deg.shape()[0] == sparse_count &&
                                       state.point_parallax_deg.dtype() == core::DataType::Float32;
            const auto parallax_cpu = have_parallax ? state.point_parallax_deg.as_device(core::Device::CPU).contiguous() : core::Tensor{};
            const float* parallax_f32 = have_parallax ? parallax_cpu.ptr<float>() : nullptr;

            struct SparseCandidate {
                uint64_t landmark_id = 0;
                uint32_t exported_obs = 0;
                glm::dvec3 position;
                std::array<float, 3> normal;
                bool normal_valid = false;
                std::array<uint8_t, 3> rgb;
                int64_t cluster_x;
                int64_t cluster_y;
                int64_t cluster_z;
            };
            const auto* sparse_point_ids =
                (state.point_ids && state.point_ids->size() == sparse_count) ? state.point_ids.get() : nullptr;
            std::vector<SparseCandidate> candidates;
            candidates.reserve(sparse_count);
            std::unordered_map<uint64_t, uint32_t> cluster_counts;
            cluster_counts.reserve(sparse_count / 2 + 16);
            for (size_t index = 0; index < sparse_count; ++index) {
                if ((index & 2047u) == 0u)
                    throwIfExportCancelled(stop);
                const int32_t track_length = tracks_i32 ? tracks_i32[index] : 0;
                const float parallax = parallax_f32 ? parallax_f32[index] : 0.0f;
                // Two-frame matches and near-zero parallax seed floaters; far background keeps long tracks.
                if (tracks_i32 && track_length < 3)
                    continue;
                if (parallax_f32 && (!std::isfinite(parallax) || parallax < 0.75f))
                    continue;

                const float raw_x = sparse_points[3 * index + 0];
                const float raw_y = sparse_points[3 * index + 1];
                const float raw_z = sparse_points[3 * index + 2];
                if (!std::isfinite(raw_x) || !std::isfinite(raw_y) || !std::isfinite(raw_z))
                    continue;
                const glm::dvec3 position = alignment * glm::dvec3(raw_x, raw_y, raw_z);
                if (!vectorFinite(position))
                    continue;
                const glm::dvec3 from_camera_centroid = position - camera_centroid;
                const double distance_sq = glm::dot(from_camera_centroid, from_camera_centroid);
                if (distance_sq > sparse_max_distance_sq)
                    continue;

                double distance = 0.0;
                double sin_elevation = 0.0;
                if (have_gravity_up) {
                    distance = std::sqrt(std::max(1e-12, distance_sq));
                    sin_elevation = (-from_camera_centroid.y) / distance;
                }

                // Hybrid export and multi-view tracked sparse landmarks (>=3 exported views, Astra SLAM P0.1)
                // keep every clean measured landmark; untracked points remain uncovered exterior background only.
                const uint64_t cand_lm_id = sparse_point_ids ? (*sparse_point_ids)[index] : 0;
                uint32_t exp_obs = 0;
                if (exported_obs_counts != nullptr && cand_lm_id != 0) {
                    if (const auto oit = exported_obs_counts->find(cand_lm_id); oit != exported_obs_counts->end())
                        exp_obs = oit->second;
                }
                const bool multi_view_tracked = (exp_obs >= 3u);
                if (!hybrid && !multi_view_tracked) {
                    if (min_interior_distance_sq > 0.0 && distance_sq < min_interior_distance_sq)
                        continue;
                    const int64_t occupancy_x =
                        static_cast<int64_t>(std::floor(from_camera_centroid.x * inv_occ_cell));
                    const int64_t occupancy_y =
                        static_cast<int64_t>(std::floor(from_camera_centroid.y * inv_occ_cell));
                    const int64_t occupancy_z =
                        static_cast<int64_t>(std::floor(from_camera_centroid.z * inv_occ_cell));
                    if ((occupied && occupied[index]) ||
                        (!dense_voxels.empty() &&
                         dense_voxels.contains(packVoxelKey(occupancy_x, occupancy_y, occupancy_z))))
                        continue;
                }

                // Map points keep their {0.65, 0.65, 0.65} default until a thumbnail measures them.
                constexpr std::array<uint8_t, 3> kUnmeasuredRgb{166, 166, 166};
                std::array<uint8_t, 3> rgb = kUnmeasuredRgb;
                if (colors_f32) {
                    for (int channel = 0; channel < 3; ++channel) {
                        const float value = colors_f32[3 * index + channel];
                        const float clamped = std::isfinite(value) ? std::clamp(value, 0.0f, 1.0f) : 0.0f;
                        rgb[channel] = static_cast<uint8_t>(std::lround(clamped * 255.0f));
                    }
                } else if (colors_u8) {
                    rgb = {colors_u8[3 * index + 0], colors_u8[3 * index + 1], colors_u8[3 * index + 2]};
                }
                // Bright overcast, blue sky and weakly triangulated far grey haze above the horizon are sky,
                // not geometry; light buildings near the horizon, mountains below it and well-triangulated
                // distant ridges are kept.
                if (have_gravity_up) {
                    const int red = int(rgb[0]);
                    const int green = int(rgb[1]);
                    const int blue = int(rgb[2]);
                    const int min_color = std::min({red, green, blue});
                    const int max_color = std::max({red, green, blue});
                    const int mean_color = (red + green + blue) / 3;
                    const bool sky_bright =
                        mean_color >= 215 && min_color >= 200 && (max_color - min_color) <= 40;
                    const bool sky_blue = blue >= 170 && blue >= red + 20 && blue >= green + 8;
                    const bool grey_cloud =
                        mean_color >= 135 && min_color >= 115 && (max_color - min_color) <= 45;
                    const bool blue_haze = blue >= 130 && blue >= red + 10 && blue >= green + 8;
                    const bool measured_color = (colors_f32 || colors_u8) && rgb != kUnmeasuredRgb;
                    const bool beyond_dense_extent = dense_p98 > 0.0 && distance > 2.0 * dense_p98;
                    const bool elevated = sin_elevation > 0.08;
                    const bool weak_geometry = (tracks_i32 || parallax_f32)
                                                   ? (tracks_i32 && track_length <= 4) ||
                                                         (parallax_f32 && parallax < 2.5f)
                                                   : distance > 4.0 * dense_p98;
                    const bool far_haze = measured_color && beyond_dense_extent && elevated && weak_geometry &&
                                          (grey_cloud || blue_haze);
                    if ((sky_bright && sin_elevation > 0.30) ||
                        (sky_blue && sin_elevation > 0.24) || far_haze) {
                        continue;
                    }
                }

                std::array<float, 3> output_normal{0.0f, 0.0f, 1.0f};
                bool normal_valid = false;
                if (normals_f32) {
                    const float normal_x = normals_f32[3 * index + 0];
                    const float normal_y = normals_f32[3 * index + 1];
                    const float normal_z = normals_f32[3 * index + 2];
                    if (std::isfinite(normal_x) && std::isfinite(normal_y) && std::isfinite(normal_z)) {
                        const glm::dvec3 rotated_normal = alignment * glm::dvec3(normal_x, normal_y, normal_z);
                        const double normal_length = glm::length(rotated_normal);
                        if (std::isfinite(normal_length) && normal_length > 1e-4) {
                            output_normal = {static_cast<float>(rotated_normal.x / normal_length),
                                             static_cast<float>(rotated_normal.y / normal_length),
                                             static_cast<float>(rotated_normal.z / normal_length)};
                            normal_valid = true;
                        }
                    }
                }
                if (!normal_valid) {
                    const glm::dvec3 toward_camera = camera_centroid - position;
                    const double toward_camera_length = glm::length(toward_camera);
                    if (std::isfinite(toward_camera_length) && toward_camera_length > 1e-6) {
                        output_normal = {static_cast<float>(toward_camera.x / toward_camera_length),
                                         static_cast<float>(toward_camera.y / toward_camera_length),
                                         static_cast<float>(toward_camera.z / toward_camera_length)};
                    }
                }

                const int64_t cluster_x =
                    static_cast<int64_t>(std::floor(from_camera_centroid.x * inv_cluster_cell));
                const int64_t cluster_y =
                    static_cast<int64_t>(std::floor(from_camera_centroid.y * inv_cluster_cell));
                const int64_t cluster_z =
                    static_cast<int64_t>(std::floor(from_camera_centroid.z * inv_cluster_cell));
                ++cluster_counts[packVoxelKey(cluster_x, cluster_y, cluster_z)];
                candidates.push_back({cand_lm_id, exp_obs, position, output_normal, normal_valid, rgb,
                                      cluster_x, cluster_y, cluster_z});
            }

            std::vector<SparseCandidate> accepted;
            accepted.reserve(candidates.size());
            for (size_t ci = 0; ci < candidates.size(); ++ci) {
                if ((ci & 2047u) == 0u)
                    throwIfExportCancelled(stop);
                const auto& candidate = candidates[ci];
                if (candidate.exported_obs >= 4u) {
                    accepted.push_back(candidate);
                    continue;
                }
                uint32_t neighbors = 0;
                for (int64_t dz = -1; dz <= 1 && neighbors < 2; ++dz)
                    for (int64_t dy = -1; dy <= 1 && neighbors < 2; ++dy)
                        for (int64_t dx = -1; dx <= 1 && neighbors < 2; ++dx)
                            if (const auto it = cluster_counts.find(packVoxelKey(
                                    candidate.cluster_x + dx, candidate.cluster_y + dy, candidate.cluster_z + dz));
                                it != cluster_counts.end()) {
                                neighbors += it->second;
                            }
                if (neighbors >= 2)
                    accepted.push_back(candidate);
            }

            size_t append_count = std::min(accepted.size(), sparse_budget);
            if (total_budget > 0)
                append_count = std::min(append_count, total_budget);
            if (append_count == 0)
                return 0;

            // Prioritize landmarks with the strongest multi-view exported observation support (>=3 views)
            // before strided background anchors so SfmFreeSpaceCarver and Depth AbsRel receive the full
            // measured multiview graph (Astra SLAM P0.1).
            size_t tracked_priority_count = 0;
            if (exported_obs_counts != nullptr) {
                std::stable_sort(accepted.begin(), accepted.end(),
                                 [](const SparseCandidate& a, const SparseCandidate& b) {
                                     const bool ta = a.exported_obs >= 3u;
                                     const bool tb = b.exported_obs >= 3u;
                                     if (ta != tb)
                                         return ta;
                                     if (ta && a.exported_obs != b.exported_obs)
                                         return a.exported_obs > b.exported_obs;
                                     return false;
                                 });
                while (tracked_priority_count < accepted.size() &&
                       accepted[tracked_priority_count].exported_obs >= 3u) {
                    ++tracked_priority_count;
                }
            }

            if (total_budget > 0 && points.size() > total_budget - append_count) {
                const size_t dense_keep = total_budget - append_count;
                const size_t dense_count = points.size();
                for (size_t index = 0; index < dense_keep; ++index) {
                    const size_t source = std::min(
                        dense_count - 1,
                        static_cast<size_t>((static_cast<double>(index) * static_cast<double>(dense_count)) /
                                            static_cast<double>(dense_keep)));
                    points[index] = points[source];
                }
                points.resize(dense_keep);
            }

            const size_t take_tracked = std::min(tracked_priority_count, append_count);
            const size_t take_bg = append_count - take_tracked;
            const size_t avail_bg = accepted.size() - tracked_priority_count;
            for (size_t index = 0; index < append_count; ++index) {
                size_t source = 0;
                if (index < take_tracked) {
                    source = index;
                } else {
                    const size_t bg_idx = index - take_tracked;
                    source = tracked_priority_count +
                             (take_bg >= avail_bg
                                  ? bg_idx
                                  : std::min(avail_bg - 1,
                                             static_cast<size_t>((static_cast<double>(bg_idx) *
                                                                  static_cast<double>(avail_bg)) /
                                                                 static_cast<double>(take_bg))));
                }
                const auto& candidate = accepted[source];
                ColmapPoint3D point;
                point.source_landmark_id = candidate.landmark_id;
                point.xyz = {candidate.position.x, candidate.position.y, candidate.position.z};
                point.rgb = candidate.rgb;
                point.normal = candidate.normal;
                if (candidate.normal_valid)
                    output_has_normals = true;
                point.has_normal = candidate.normal_valid || output_has_normals;
                points.push_back(point);
            }
            return append_count;
        }

        size_t writeVisualZoneBSidecarPly(const Snapshot& state,
                                          const glm::dmat3& R_align,
                                          const std::vector<ColmapPoint3D>& lidar_points,
                                          const std::filesystem::path& sparse_dir,
                                          const DatasetPlacement& placement,
                                          const std::stop_token& stop = {}) {
            throwIfExportCancelled(stop);
            if (!state.visual_points.is_valid() || state.visual_points.ndim() != 2 ||
                state.visual_points.shape()[1] != 3 || state.visual_points.shape()[0] == 0 ||
                state.visual_points.dtype() != core::DataType::Float32) {
                return 0;
            }
            // Build 0.25m spatial set of exported LiDAR points so sidecar only holds non-LiDAR landmarks.
            auto pack_key = [](const double x, const double y, const double z) -> uint64_t {
                const int64_t ix = static_cast<int64_t>(std::floor(x * 4.0));
                const int64_t iy = static_cast<int64_t>(std::floor(y * 4.0));
                const int64_t iz = static_cast<int64_t>(std::floor(z * 4.0));
                const uint64_t ux = static_cast<uint64_t>(ix + (1LL << 20)) & 0x1FFFFFULL;
                const uint64_t uy = static_cast<uint64_t>(iy + (1LL << 20)) & 0x1FFFFFULL;
                const uint64_t uz = static_cast<uint64_t>(iz + (1LL << 20)) & 0x1FFFFFULL;
                return (ux << 42) | (uy << 21) | uz;
            };
            std::unordered_set<uint64_t> lidar_voxels;
            lidar_voxels.reserve(lidar_points.size() / 2 + 16);
            for (size_t pi = 0; pi < lidar_points.size(); ++pi) {
                if ((pi & 4095u) == 0u)
                    throwIfExportCancelled(stop);
                const auto& pt = lidar_points[pi];
                lidar_voxels.insert(pack_key(pt.xyz[0], pt.xyz[1], pt.xyz[2]));
            }
            const auto vpts_cpu = state.visual_points.as_device(core::Device::CPU).contiguous();
            const size_t vn = vpts_cpu.shape()[0];
            const float* vp = vpts_cpu.ptr<float>();
            const bool have_vc = state.visual_colors.is_valid() && state.visual_colors.ndim() == 2 &&
                                 state.visual_colors.shape()[0] == vn && state.visual_colors.shape()[1] == 3;
            const auto vcols_cpu = have_vc ? state.visual_colors.as_device(core::Device::CPU).contiguous() : core::Tensor{};
            const uint8_t* vc_u8 = (have_vc && vcols_cpu.dtype() == core::DataType::UInt8) ? vcols_cpu.ptr<uint8_t>() : nullptr;
            const float* vc_f32 = (have_vc && vcols_cpu.dtype() == core::DataType::Float32) ? vcols_cpu.ptr<float>() : nullptr;
            std::vector<ColmapPoint3D> visual_exported;
            visual_exported.reserve(vn);
            for (size_t k = 0; k < vn; ++k) {
                if ((k & 4095u) == 0u)
                    throwIfExportCancelled(stop);
                const float rx = vp[3 * k + 0];
                const float ry = vp[3 * k + 1];
                const float rz = vp[3 * k + 2];
                if (!std::isfinite(rx) || !std::isfinite(ry) || !std::isfinite(rz))
                    continue;
                const glm::dvec3 p_out = R_align * glm::dvec3(rx, ry, rz);
                if (!vectorFinite(p_out))
                    continue;
                if (lidar_voxels.contains(pack_key(p_out.x, p_out.y, p_out.z)))
                    continue;
                ColmapPoint3D pt;
                pt.id = static_cast<uint64_t>(visual_exported.size() + 1);
                pt.xyz = {p_out.x, p_out.y, p_out.z};
                if (vc_u8) {
                    pt.rgb = {vc_u8[3 * k + 0], vc_u8[3 * k + 1], vc_u8[3 * k + 2]};
                } else if (vc_f32) {
                    for (int ch = 0; ch < 3; ++ch) {
                        const float v = vc_f32[3 * k + ch];
                        const float clamped = std::isfinite(v) ? std::clamp(v, 0.f, 1.f) : 0.f;
                        pt.rgb[ch] = static_cast<uint8_t>(std::lround(clamped * 255.f));
                    }
                }
                visual_exported.push_back(pt);
            }
            if (!visual_exported.empty()) {
                throwIfExportCancelled(stop);
                placement.apply(visual_exported);
                savePointCloudPly(sparse_dir / "points3D_visual.ply", visual_exported, false, false, stop);
            }
            return visual_exported.size();
        }

        std::vector<uint8_t> readExistingJpegExifApp1(const std::filesystem::path& jpeg_path) {
            std::ifstream in;
            if (!core::open_file_for_read(jpeg_path, std::ios::binary, in))
                return {};
            if (in.get() != 0xFF || in.get() != 0xD8)
                return {};
            // APP1 normally follows SOI or JFIF. Read just the marker headers and
            // the matching payload, without reading the start of the image scan.
            while (in.get() == 0xFF) {
                int marker = in.get();
                while (marker == 0xFF)
                    marker = in.get();
                if (marker <= 0 || marker == 0xD9 || marker == 0xDA)
                    break;
                if (marker == 0x01 || (marker >= 0xD0 && marker <= 0xD7))
                    continue;
                const int hi = in.get();
                const int lo = in.get();
                if (hi < 0 || lo < 0)
                    break;
                const int length = hi * 256 + lo;
                if (length < 2)
                    break;
                if (marker != 0xE1 || length < 8) {
                    in.ignore(length - 2);
                    continue;
                }
                std::vector<uint8_t> segment(size_t(length) + 2);
                segment[0] = 0xFF;
                segment[1] = 0xE1;
                segment[2] = uint8_t(hi);
                segment[3] = uint8_t(lo);
                if (!in.read(reinterpret_cast<char*>(segment.data() + 4), length - 2))
                    break;
                if (std::memcmp(segment.data() + 4, "Exif\0\0", 6) == 0)
                    return segment;
            }
            return {};
        }

        bool isJpegExtension(const std::filesystem::path& path) {
            auto ext = core::path_to_utf8(path.extension());
            std::transform(ext.begin(), ext.end(), ext.begin(),
                           [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
            return ext == ".jpg" || ext == ".jpeg";
        }

        size_t nativeImageWriterCount() {
            // Balance parallel JPEG encoding with hardware/software video decoding.
            const size_t budget = NativeVideoExtractWorkerPlan::cpuBudget(std::thread::hardware_concurrency());
            return std::min<size_t>(10, std::max<size_t>(2, budget / 2));
        }

        struct OsmoExifPlan {
            std::vector<std::vector<uint8_t>> app1;
            // Only staged JPEGs need a second pass. Keep their original indices across image renumbering.
            std::vector<std::pair<size_t, std::filesystem::path>> staged;
        };

        OsmoExifPlan buildOsmoExifPlan(const std::vector<ColmapImage>& images,
                                       const VideoExtractGroups& video_extract_groups,
                                       const std::function<std::filesystem::path(size_t)>& staged_path,
                                       const std::stop_token& stop) {
            OsmoExifPlan plan;
            plan.app1.resize(images.size());
            // Merge streams and staged frames so DBGI enrichment sees all requested PTS in one pass.
            std::map<std::filesystem::path, std::vector<size_t>> by_video;
            for (const auto& [key, group] : video_extract_groups) {
                (void)key;
                throwIfExportCancelled(stop);
                for (const size_t idx : group.indices) {
                    const auto& img = images[idx];
                    if (img.source_image_path.empty() && isJpegExtension(core::utf8_to_path(img.name)))
                        by_video[group.video_path].push_back(idx);
                }
            }
            std::error_code ec;
            for (size_t i = 0; i < images.size(); ++i) {
                const auto& img = images[i];
                if (!img.source_image_path.empty() || img.source_video_path.empty())
                    continue;
                auto dest = staged_path(i);
                ec.clear();
                if (dest.empty() || !isJpegExtension(dest) || !core::native_fs::is_regular_file(dest, ec) || ec)
                    continue;
                by_video[img.source_video_path].push_back(i);
                plan.staged.emplace_back(i, std::move(dest));
            }
            for (const auto& [video, indices] : by_video) {
                throwIfExportCancelled(stop);
                ec.clear();
                if (!core::native_fs::is_regular_file(video, ec) || ec)
                    continue;
                auto exposures = osmo::read_exposure_track(video, -1, stop);
                if (exposures.empty())
                    continue;
                std::vector<int64_t> target_pts;
                target_pts.reserve(indices.size());
                for (const size_t idx : indices) {
                    if (images[idx].source_pts != std::numeric_limits<int64_t>::min())
                        target_pts.push_back(images[idx].source_pts);
                }
                if (!target_pts.empty()) {
                    std::sort(target_pts.begin(), target_pts.end());
                    target_pts.erase(std::unique(target_pts.begin(), target_pts.end()), target_pts.end());
                    osmo::enrich_exposure_with_dbgi(video, target_pts, exposures, stop);
                }
                tbb::parallel_for(size_t{0}, indices.size(), [&](const size_t i) {
                    if (stop.stop_requested())
                        return;
                    const size_t idx = indices[i];
                    const auto& img = images[idx];
                    const auto exp = osmo::lookup_exposure(exposures, img.timestamp, img.source_pts);
                    if (exp)
                        plan.app1[idx] = osmo::build_exif_app1_segment(*exp, static_cast<int>(img.lens_index));
                });
                throwIfExportCancelled(stop);
            }
            return plan;
        }

        void injectOsmoExifForExportedImages(const OsmoExifPlan& plan, const std::stop_token& stop) {
            if (plan.staged.empty())
                return;
            std::atomic<size_t> injected{0};
            tbb::parallel_for(size_t{0}, plan.staged.size(), [&](const size_t i) {
                if (stop.stop_requested())
                    return;
                const auto& [idx, path] = plan.staged[i];
                const auto& app1 = plan.app1[idx];
                if (app1.empty() || readExistingJpegExifApp1(path) == app1)
                    return;
                if (osmo::inject_jpeg_exif_app1(path, app1))
                    injected.fetch_add(1, std::memory_order_relaxed);
            });
            throwIfExportCancelled(stop);
            if (const size_t count = injected.load(std::memory_order_relaxed); count > 0)
                LOG_INFO("Injected Osmo EXIF exposure metadata into {}/{} staged JPEG(s)", count, plan.staged.size());
        }

        void stageImageFile(const std::filesystem::path& source, const std::filesystem::path& destination,
                            const bool allow_hardlink = true) {
            std::error_code ec;
            if (lfs::core::native_fs::equivalent(source, destination, ec))
                return;
            ec.clear();
            if (lfs::core::native_fs::exists(destination, ec))
                lfs::core::native_fs::remove(destination, ec);
            ec.clear();
            if (allow_hardlink && !lfs::core::native_fs::is_symlink(source, ec) && !ec) {
                lfs::core::native_fs::create_hard_link(source, destination, ec);
                if (!ec)
                    return;
            }
            ec.clear();
            lfs::core::native_fs::copy_file(source, destination,
                                            std::filesystem::copy_options::overwrite_existing, ec);
            if (ec)
                throw std::runtime_error(std::format("Cannot stage image '{}' to '{}': {}",
                                                     core::path_to_utf8(source),
                                                     core::path_to_utf8(destination),
                                                     ec.message()));
        }

        void stageAllValidMask(const std::filesystem::path& destination, const int width, const int height,
                               std::unordered_map<uint64_t, std::filesystem::path>& cache,
                               const bool allow_hardlink = true) {
            const uint64_t key = (uint64_t(uint32_t(width)) << 32) | uint32_t(height);
            if (const auto it = cache.find(key); it != cache.end()) {
                stageImageFile(it->second, destination, allow_hardlink);
                return;
            }
            const std::vector<uint8_t> full_valid(static_cast<size_t>(width) * static_cast<size_t>(height), 255);
            if (!core::save_png(destination, full_valid.data(), width, height, 1, 8, 1))
                throw std::runtime_error(LOCF("capture.export_mask_write_failed", core::path_to_utf8(destination)));
            cache.emplace(key, destination);
        }

        template <typename Fn>
        void runParallelExtractJobs(const size_t job_count, const size_t max_workers, Fn&& fn) {
            if (job_count == 0)
                return;
            const size_t workers = std::min(job_count, std::max<size_t>(1, max_workers));
            if (workers <= 1) {
                for (size_t i = 0; i < job_count; ++i)
                    fn(i, std::stop_token{});
                return;
            }
            std::atomic<size_t> next_job{0};
            std::mutex err_mutex;
            std::exception_ptr first_error;
            std::stop_source stop_source;
            std::vector<std::jthread> threads;
            threads.reserve(workers);
            for (size_t w = 0; w < workers; ++w) {
                threads.emplace_back([&] {
                    const auto token = stop_source.get_token();
                    while (!token.stop_requested()) {
                        const size_t idx = next_job.fetch_add(1, std::memory_order_relaxed);
                        if (idx >= job_count)
                            break;
                        try {
                            fn(idx, token);
                        } catch (const std::exception& e) {
                            LOG_ERROR("Parallel video frame extraction worker failed on group {}: {}", idx, e.what());
                            std::lock_guard lock(err_mutex);
                            if (!first_error)
                                first_error = std::current_exception();
                            stop_source.request_stop();
                            break;
                        } catch (...) {
                            LOG_ERROR("Parallel video frame extraction worker failed on group {} with unknown error", idx);
                            std::lock_guard lock(err_mutex);
                            if (!first_error)
                                first_error = std::current_exception();
                            stop_source.request_stop();
                            break;
                        }
                    }
                });
            }
            threads.clear();
            if (first_error)
                std::rethrow_exception(first_error);
        }

        VideoColorMatrix parseColorMatrix(const std::string& mode) {
            if (mode == "bt709")
                return VideoColorMatrix::BT709;
            if (mode == "bt601")
                return VideoColorMatrix::BT601;
            return VideoColorMatrix::SoftwareDefault;
        }

        int normalizedClockwiseTurns(const int display_rotation_cw) {
            const int angle = ((display_rotation_cw % 360) + 360) % 360;
            if (angle == 90)
                return 1;
            if (angle == 180)
                return 2;
            if (angle == 270)
                return 3;
            return 0;
        }

        glm::dmat3 displayFromSensorRotation(const int cw_turns) {
            // One 90 deg clockwise display turn maps sensor pixel (u, v) to (H - 1 - v, u),
            // which corresponds to camera-frame coordinates (x', y', z') = (-y, x, z).
            glm::dmat3 step(0.0);
            step[0] = glm::dvec3(0.0, 1.0, 0.0);
            step[1] = glm::dvec3(-1.0, 0.0, 0.0);
            step[2] = glm::dvec3(0.0, 0.0, 1.0);
            glm::dmat3 result(1.0);
            for (int i = 0; i < cw_turns; ++i)
                result = step * result;
            return result;
        }

        glm::dmat3 expSO3Glm(const glm::dvec3& w) {
            const double th2 = glm::dot(w, w);
            double a = 1.0;
            double b = 0.5;
            if (th2 > 1e-12) {
                const double th = std::sqrt(th2);
                a = std::sin(th) / th;
                b = (1.0 - std::cos(th)) / th2;
            }
            glm::dmat3 R(1.0);
            R[0][0] = 1.0 + b * (w.x * w.x - th2);
            R[1][0] = b * w.x * w.y - a * w.z;
            R[2][0] = b * w.x * w.z + a * w.y;
            R[0][1] = b * w.x * w.y + a * w.z;
            R[1][1] = 1.0 + b * (w.y * w.y - th2);
            R[2][1] = b * w.y * w.z - a * w.x;
            R[0][2] = b * w.x * w.z - a * w.y;
            R[1][2] = b * w.y * w.z + a * w.x;
            R[2][2] = 1.0 + b * (w.z * w.z - th2);
            return R;
        }

        glm::dvec3 logSO3Glm(const glm::dmat3& R) {
            const double tr = R[0][0] + R[1][1] + R[2][2];
            const double cos_th = std::clamp(0.5 * (tr - 1.0), -1.0, 1.0);
            const double th = std::acos(cos_th);
            if (th < 1e-8)
                return 0.5 * glm::dvec3(R[1][2] - R[2][1], R[2][0] - R[0][2], R[0][1] - R[1][0]);
            const double sin_th = std::sin(th);
            if (std::abs(sin_th) < 1e-8) {
                const glm::dquat q = glm::normalize(glm::quat_cast(R));
                const glm::dvec3 axis(q.x, q.y, q.z);
                const double an = glm::length(axis);
                return an > 1e-12 ? (th * (axis / an)) : glm::dvec3(0.0);
            }
            const double scale = th / (2.0 * sin_th);
            return scale * glm::dvec3(R[1][2] - R[2][1], R[2][0] - R[0][2], R[0][1] - R[1][0]);
        }

        std::array<double, 2> rollingShutterFraction(const double readout_s, const int rotate_cw_turns) {
            const glm::dvec3 scan = displayFromSensorRotation(rotate_cw_turns) * glm::dvec3(0.0, readout_s, 0.0);
            return {scan.x, scan.y};
        }

        core::ShutterType rollingShutterTypeFromFraction(const std::array<double, 2>& fraction) {
            if (std::abs(fraction[0]) <= 1e-9 && std::abs(fraction[1]) <= 1e-9)
                return core::ShutterType::GLOBAL;
            if (std::abs(fraction[1]) >= std::abs(fraction[0])) {
                return fraction[1] >= 0.0 ? core::ShutterType::ROLLING_TOP_TO_BOTTOM
                                          : core::ShutterType::ROLLING_BOTTOM_TO_TOP;
            }
            return fraction[0] >= 0.0 ? core::ShutterType::ROLLING_LEFT_TO_RIGHT
                                      : core::ShutterType::ROLLING_RIGHT_TO_LEFT;
        }

        const char* rollingShutterTypeName(const core::ShutterType type) {
            switch (type) {
            case core::ShutterType::ROLLING_TOP_TO_BOTTOM:
                return "ROLLING_TOP_TO_BOTTOM";
            case core::ShutterType::ROLLING_BOTTOM_TO_TOP:
                return "ROLLING_BOTTOM_TO_TOP";
            case core::ShutterType::ROLLING_LEFT_TO_RIGHT:
                return "ROLLING_LEFT_TO_RIGHT";
            case core::ShutterType::ROLLING_RIGHT_TO_LEFT:
                return "ROLLING_RIGHT_TO_LEFT";
            case core::ShutterType::GLOBAL:
            default:
                return "GLOBAL";
            }
        }

        void attachRollingShutterMotion(ColmapImage& img,
                                        const CameraSample& sample,
                                        const glm::dmat3& R_disp_from_sens) {
            img.timeline_timestamp = sample.timestamp;
            img.source_video_index = sample.source_video_index;
            img.starts_segment = sample.starts_segment;
            if (sample.has_omega_camera && vectorFinite(sample.omega_camera)) {
                img.omega_camera = R_disp_from_sens * sample.omega_camera;
                img.has_omega_camera = true;
                img.omega_from_gyro = sample.omega_from_gyro;
            }
            if (sample.has_velocity_camera && vectorFinite(sample.velocity_camera)) {
                img.velocity_camera = R_disp_from_sens * sample.velocity_camera;
                img.has_velocity_camera = true;
            }
        }

        bool isLiveSample(const Snapshot& state, uint32_t id) {
            return id == UINT32_MAX || (state.lens_count == 2 && id == UINT32_MAX - 1);
        }

        constexpr int64_t kExposureToleranceMs = 2;

        void fillMissingRollingShutterKinematics(std::vector<ColmapImage>& images,
                                                 const Snapshot& state,
                                                 std::span<const CameraSample> pool) {
            if (images.size() < 2)
                return;

            // Selection, missing media or decoding can drop the restart frame. A
            // keyframe-only export also needs breaks between its surviving views.
            using Track = std::pair<uint32_t, unsigned>; // clip, lens
            struct Restart {
                double timestamp;
                int64_t source_pts;
            };
            std::map<Track, std::vector<Restart>> restarts;
            const auto collect = [&](const auto& sample, unsigned lens) {
                if (sample.starts_segment && std::isfinite(sample.timestamp))
                    restarts[{sample.source_video_index, lens}].push_back({sample.timestamp, sample.source_pts});
            };
            for (const auto& sample : pool) {
                if (!isLiveSample(state, sample.id))
                    collect(sample, sample.lens_index);
            }
            if (state.lens_count == 1) {
                // Visit the shared history directly, without copying all poses or their media.
                if (state.trajectory_history) {
                    state.trajectory_history->from(0, [&](uint64_t, const TrackedCameraPose* pose, uint64_t) {
                        if (pose)
                            collect(*pose, 0);
                    });
                }
                for (const auto& sample : state.trajectory)
                    collect(sample, sample.lens_index);
            }

            std::map<std::pair<Track, std::string>, std::vector<size_t>> groups;
            for (size_t i = 0; i < images.size(); ++i) {
                const auto& img = images[i];
                groups[{{img.source_video_index, img.lens_index}, core::path_to_utf8(img.source_video_path)}].push_back(i);
            }
            constexpr double kMinDt = 1e-4;
            constexpr double kMaxDt = 1.5;
            for (auto& [key, idxs] : groups) {
                if (idxs.size() < 2)
                    continue;
                std::stable_sort(idxs.begin(), idxs.end(), [&](const size_t a, const size_t b) {
                    return images[a].timeline_timestamp < images[b].timeline_timestamp;
                });
                if (const auto it = restarts.find(key.first); it != restarts.end()) {
                    for (const auto& restart : it->second) {
                        auto first = std::lower_bound(idxs.begin(), idxs.end(), restart.timestamp, [&](size_t i, double t) {
                            return images[i].timeline_timestamp < t;
                        });
                        // A matched keyframe can precede its trajectory timestamp slightly.
                        // Never move the break back onto a different known exposure.
                        if (first != idxs.begin() && (first == idxs.end() || images[*first].timeline_timestamp > restart.timestamp)) {
                            const auto& prev = images[*(first - 1)];
                            const bool have_pts = prev.source_pts != INT64_MIN && restart.source_pts != INT64_MIN;
                            if (have_pts ? prev.source_pts == restart.source_pts
                                         : std::llround(restart.timestamp * 1000.0) - std::llround(prev.timeline_timestamp * 1000.0) <= kExposureToleranceMs)
                                --first;
                        }
                        if (first != idxs.end())
                            images[*first].starts_segment = true;
                    }
                }

                const size_t n = idxs.size();
                std::vector<glm::dmat3> Rs(n);
                std::vector<glm::dvec3> Cs(n);
                for (size_t k = 0; k < n; ++k) {
                    const auto& im = images[idxs[k]];
                    Rs[k] = glm::mat3_cast(glm::dquat(im.qvec[0], im.qvec[1], im.qvec[2], im.qvec[3]));
                    Cs[k] = -(glm::transpose(Rs[k]) * glm::dvec3(im.tvec[0], im.tvec[1], im.tvec[2]));
                }
                for (size_t k = 0; k < n; ++k) {
                    auto& cur = images[idxs[k]];
                    if (cur.has_omega_camera && cur.has_velocity_camera)
                        continue;
                    const bool has_prev =
                        k > 0 && !cur.starts_segment &&
                        (cur.timeline_timestamp - images[idxs[k - 1]].timeline_timestamp) >= kMinDt &&
                        (cur.timeline_timestamp - images[idxs[k - 1]].timeline_timestamp) <= kMaxDt;
                    const bool has_next =
                        k + 1 < n && !images[idxs[k + 1]].starts_segment &&
                        (images[idxs[k + 1]].timeline_timestamp - cur.timeline_timestamp) >= kMinDt &&
                        (images[idxs[k + 1]].timeline_timestamp - cur.timeline_timestamp) <= kMaxDt;
                    size_t a = k;
                    size_t b = k;
                    if (has_prev && has_next &&
                        (images[idxs[k + 1]].timeline_timestamp - images[idxs[k - 1]].timeline_timestamp) <= kMaxDt) {
                        a = k - 1;
                        b = k + 1;
                    } else if (has_prev) {
                        a = k - 1;
                        b = k;
                    } else if (has_next) {
                        a = k;
                        b = k + 1;
                    }
                    if (a == b)
                        continue;
                    const double dt = images[idxs[b]].timeline_timestamp - images[idxs[a]].timeline_timestamp;
                    if (dt < kMinDt)
                        continue;
                    if (!cur.has_velocity_camera) {
                        const glm::dvec3 v_world = (Cs[b] - Cs[a]) / dt;
                        const glm::dvec3 v_cam = Rs[k] * v_world;
                        if (vectorFinite(v_cam)) {
                            cur.velocity_camera = v_cam;
                            cur.has_velocity_camera = true;
                        }
                    }
                    if (!cur.has_omega_camera) {
                        const glm::dvec3 w_cam = logSO3Glm(Rs[a] * glm::transpose(Rs[b])) / dt;
                        if (vectorFinite(w_cam)) {
                            cur.omega_camera = w_cam;
                            cur.has_omega_camera = true;
                            cur.omega_from_gyro = false;
                        }
                    }
                }
            }
        }

        struct RollingShutterViewRecord {
            uint32_t image_id = 0;
            uint32_t camera_id = 0;
            std::string name;
            std::array<double, 4> qvec{};
            std::array<double, 3> tvec{};
            glm::dvec3 omega_camera{0.0};
            glm::dvec3 velocity_camera{0.0};
            bool has_omega_camera = false;
            bool has_velocity_camera = false;
            bool omega_from_gyro = false;
            int rotate_cw_turns = 0;
        };

        void writeRollingShutterSidecar(const std::filesystem::path& sparse_dir,
                                        const double readout_s,
                                        const double residual_reduction,
                                        const std::vector<io::ColmapBinaryCameraRecord>& cameras,
                                        const std::vector<RollingShutterViewRecord>& views,
                                        const std::stop_token& stop = {}) {
            throwIfExportCancelled(stop);
            const auto path = sparse_dir / "rolling-shutter.json";
            if (!std::isfinite(readout_s) || std::abs(readout_s) <= 1e-6 || cameras.empty() || views.empty()) {
                std::error_code ec;
                lfs::core::native_fs::remove(path, ec);
                return;
            }

            std::unordered_map<uint32_t, int> cam_cw_turns;
            cam_cw_turns.reserve(cameras.size());
            for (const auto& v : views)
                cam_cw_turns.try_emplace(v.camera_id, v.rotate_cw_turns);

            const double clean_reduction = std::isfinite(residual_reduction) ? residual_reduction : 0.0;
            nlohmann::json cameras_json = nlohmann::json::array();
            for (const auto& cam : cameras) {
                const auto it = cam_cw_turns.find(cam.camera_id);
                if (it == cam_cw_turns.end())
                    continue;
                const auto fraction = rollingShutterFraction(readout_s, it->second);
                const auto stype = rollingShutterTypeFromFraction(fraction);
                if (stype == core::ShutterType::GLOBAL)
                    continue;
                cameras_json.push_back({
                    {"camera_id", int(cam.camera_id)},
                    {"width", cam.width},
                    {"height", cam.height},
                    {"shutter_type", rollingShutterTypeName(stype)},
                    {"fraction_frame_step", {fraction[0], fraction[1]}},
                    {"readout_seconds", {fraction[0], fraction[1]}},
                    {"residual_reduction", clean_reduction},
                    {"motion_time_unit", "second"},
                });
            }
            if (cameras_json.empty())
                return;

            const double span = std::abs(readout_s);
            nlohmann::json views_json = nlohmann::json::array();
            for (const auto& v : views) {
                if ((views_json.size() & 255u) == 0u)
                    throwIfExportCancelled(stop);
                const glm::dmat3 R0 = glm::mat3_cast(glm::dquat(v.qvec[0], v.qvec[1], v.qvec[2], v.qvec[3]));
                const glm::dvec3 t0(v.tvec[0], v.tvec[1], v.tvec[2]);
                const glm::dvec3 c0 = -(glm::transpose(R0) * t0);
                const glm::dvec3 omega_c =
                    (v.has_omega_camera && vectorFinite(v.omega_camera)) ? v.omega_camera : glm::dvec3(0.0);
                const glm::dvec3 vel_c =
                    (v.has_velocity_camera && vectorFinite(v.velocity_camera)) ? v.velocity_camera : glm::dvec3(0.0);
                const glm::dvec3 vel_w = glm::transpose(R0) * vel_c;
                const auto pose_at = [&](const double dt) {
                    const glm::dmat3 R = expSO3Glm(-omega_c * dt) * R0;
                    const glm::dvec3 C = c0 + vel_w * dt;
                    const glm::dvec3 t = -(R * C);
                    glm::dquat q = glm::normalize(glm::quat_cast(R));
                    return nlohmann::json{
                        {"qvec", {q.w, q.x, q.y, q.z}},
                        {"tvec", {t.x, t.y, t.z}},
                    };
                };
                views_json.push_back({
                    {"image_id", int(v.image_id)},
                    {"name", v.name},
                    {"camera_id", int(v.camera_id)},
                    {"angular_rate_source", v.omega_from_gyro ? "gyro" : (v.has_omega_camera ? "sequence" : "none")},
                    {"omega_camera", {omega_c.x, omega_c.y, omega_c.z}},
                    {"velocity_camera", {vel_c.x, vel_c.y, vel_c.z}},
                    {"pose_start", pose_at(-0.5 * span)},
                    {"pose_end", pose_at(0.5 * span)},
                });
            }

            const nlohmann::json doc{
                {"version", 1},
                {"pose_convention", "world_to_camera_colmap"},
                {"sparse_observation_convention", "raw_sensor"},
                {"cameras", std::move(cameras_json)},
                {"views", std::move(views_json)},
            };

            io::ScopedAtomicOutputFile atomic_out(path);
            std::ofstream out;
            if (!core::open_file_for_write(atomic_out.temp_path(), std::ios::binary | std::ios::trunc, out))
                throw std::runtime_error(std::format("Cannot open '{}' for writing", core::path_to_utf8(path)));
            out << doc.dump(2) << '\n';
            out.flush();
            if (!out)
                throw std::runtime_error(std::format("Failed writing '{}'", core::path_to_utf8(path)));
            out.close();
            if (const auto res = atomic_out.commit(); !res)
                throw std::runtime_error(res.error().format());
            LOG_INFO("Wrote rolling-shutter sidecar '{}' (readout={:+.2f} ms, {} view(s))",
                     core::path_to_utf8(path), readout_s * 1e3, views.size());
        }

        core::Tensor rotateImageU8Clockwise(const core::Tensor& src, const int cw_turns) {
            if (cw_turns <= 0 || !src.is_valid())
                return src;
            const auto cpu = src.as_device(core::Device::CPU).contiguous();
            if (cpu.dtype() != core::DataType::UInt8 || (cpu.ndim() != 2 && cpu.ndim() != 3))
                throw std::runtime_error("Display rotation requires a 2D or 3D CPU uint8 tensor");
            const size_t h = cpu.shape()[0];
            const size_t w = cpu.shape()[1];
            const size_t c = cpu.ndim() == 3 ? cpu.shape()[2] : size_t{1};
            const size_t dst_h = (cw_turns & 1) ? w : h;
            const size_t dst_w = (cw_turns & 1) ? h : w;
            core::Tensor dst = cpu.ndim() == 3
                                   ? core::Tensor::empty({dst_h, dst_w, c}, core::Device::CPU, core::DataType::UInt8)
                                   : core::Tensor::empty({dst_h, dst_w}, core::Device::CPU, core::DataType::UInt8);
            const uint8_t* sptr = cpu.ptr<uint8_t>();
            uint8_t* dptr = dst.ptr<uint8_t>();
            for (size_t y = 0; y < h; ++y) {
                for (size_t x = 0; x < w; ++x) {
                    size_t dx = x, dy = y;
                    if (cw_turns == 1) {
                        dx = h - 1 - y;
                        dy = x;
                    } else if (cw_turns == 2) {
                        dx = w - 1 - x;
                        dy = h - 1 - y;
                    } else if (cw_turns == 3) {
                        dx = y;
                        dy = w - 1 - x;
                    }
                    std::copy_n(sptr + (y * w + x) * c, c, dptr + (dy * dst_w + dx) * c);
                }
            }
            return dst;
        }

        core::Tensor loadExportRgb(const std::filesystem::path& source) {
            auto [data, w, h, c] = core::load_image(source);
            const std::unique_ptr<unsigned char, decltype(&core::free_image)> pixels(data, core::free_image);
            if (!data || w <= 0 || h <= 0 || c != 3) {
                throw std::runtime_error("Cannot load RGB image: " + core::path_to_utf8(source));
            }
            auto tensor = core::Tensor::empty({size_t(h), size_t(w), size_t{3}}, core::Device::CPU, core::DataType::UInt8);
            std::copy_n(data, size_t(w) * size_t(h) * size_t{3}, tensor.ptr<uint8_t>());
            return tensor;
        }

        // Both dataset paths receive the chosen native lens before rotation or undistortion.
        // Consume decoder output immediately; only staged inputs need a file read.
        class ExportOperatorMasks {
        public:
            ExportOperatorMasks(const Snapshot& state, const DatasetFrameSelectionOptions& selection, std::stop_token stop)
                : stop_(stop) {
                if (!selection.exact_operator_masks)
                    return;
                if (state.lens_count != 2 || (state.operator_mask_status != OperatorMaskStatus::Masked &&
                                              state.operator_mask_status != OperatorMaskStatus::Partial))
                    throw std::invalid_argument("Per-frame operator masks require a tracked dual-fisheye operator");
                refiner_.emplace(stop_);
            }

            void apply(ColmapImage& image, const core::Tensor& rgb, const std::filesystem::path& path = {}) {
                if (!refiner_ || !image.capture_masks)
                    return;
                throwIfExportCancelled(stop_);
                const auto prompt = image.capture_masks->operatorPrompt(image.lens_index, image.source_frame_index);
                if (!prompt.is_valid())
                    return;
                image.refined_operator = refiner_->refine(image.source_frame_index, prompt,
                                                          rgb.is_valid() ? rgb : loadExportRgb(path), stop_);
                throwIfExportCancelled(stop_);
                ++attempts_;
                if (!image.refined_operator)
                    ++fallbacks_;
            }

            void finish() {
                refiner_.reset();
                if (attempts_)
                    LOG_INFO("Operator masks: refined {} of {} off-grid images, retained {} tracked masks",
                             attempts_.load() - fallbacks_.load(), attempts_.load(), fallbacks_.load());
            }

        private:
            std::stop_token stop_;
            std::optional<OperatorMaskRefiner> refiner_;
            std::atomic<size_t> attempts_{0}, fallbacks_{0};
        };

        void rotateImageFileClockwise(const std::filesystem::path& source,
                                      const std::filesystem::path& destination,
                                      const int cw_turns,
                                      const int quality = 95) {
            const auto tensor = loadExportRgb(source);
            core::save_image_u8(destination, rotateImageU8Clockwise(tensor, cw_turns), quality);
        }

        struct SpatialCameraSnapshot {
            bool pose_valid = false;
            glm::vec3 center{0.0f};
            glm::vec3 forward{0.0f, 0.0f, 1.0f};
            float fov = 1.1f;
        };

        float computeTensorSharpness(const core::Tensor& rgb) {
            return computeOpticalSharpness(rgb);
        }

        float computeImageFileSharpness(const std::filesystem::path& path) {
            if (path.empty())
                return 0.0f;
            try {
                auto [data, w, h, c] = core::load_image(path);
                if (!data)
                    return 0.0f;
                float score = 0.0f;
                if (w >= 3 && h >= 3 && c == 3) {
                    score = computeOpticalSharpness(data, w, h);
                }
                core::free_image(data);
                return score;
            } catch (const std::exception& e) {
                LOG_WARN("Frame sharpness skipped unreadable image '{}': {}", core::path_to_utf8(path), e.what());
                return 0.0f;
            }
        }

        float estimateMedianSceneDepth(const core::Tensor& points,
                                       const std::vector<SpatialCameraSnapshot>& cameras) {
            if (!points.is_valid() || points.device() != core::Device::CPU || !points.is_contiguous() ||
                points.dtype() != core::DataType::Float32 || points.ndim() != 2 ||
                points.shape()[1] != 3 || points.shape()[0] < 16) {
                return 0.0f;
            }
            std::vector<glm::vec3> cam_centers;
            cam_centers.reserve(64);
            const size_t n_cams = cameras.size();
            const size_t cam_stride = std::max<size_t>(1, n_cams / 64);
            for (size_t i = 0; i < n_cams && cam_centers.size() < 64; i += cam_stride) {
                if (cameras[i].pose_valid)
                    cam_centers.push_back(cameras[i].center);
            }
            if (cam_centers.empty())
                return 0.0f;

            const auto* pts = points.ptr<float>();
            const size_t n_pts = points.shape()[0];
            const size_t pt_stride = std::max<size_t>(1, n_pts / 512);
            std::vector<float> nearest_dists;
            nearest_dists.reserve(512);
            for (size_t i = 0; i < n_pts && nearest_dists.size() < 512; i += pt_stride) {
                const glm::vec3 p(pts[i * 3 + 0], pts[i * 3 + 1], pts[i * 3 + 2]);
                if (!std::isfinite(p.x) || !std::isfinite(p.y) || !std::isfinite(p.z))
                    continue;
                float best_d2 = std::numeric_limits<float>::infinity();
                for (const auto& c : cam_centers) {
                    const glm::vec3 d = p - c;
                    const float d2 = glm::dot(d, d);
                    if (d2 < best_d2)
                        best_d2 = d2;
                }
                if (std::isfinite(best_d2) && best_d2 > 1e-8f)
                    nearest_dists.push_back(std::sqrt(best_d2));
            }
            if (nearest_dists.size() < 8)
                return 0.0f;
            const size_t mid = nearest_dists.size() / 2;
            std::nth_element(nearest_dists.begin(), nearest_dists.begin() + static_cast<std::ptrdiff_t>(mid),
                             nearest_dists.end());
            return nearest_dists[mid];
        }

        float estimateSampleFovRad(const Snapshot& state, const CameraSample& sample) {
            if (sample.colmap_model_id == static_cast<int>(core::CameraModelType::EQUIRECTANGULAR))
                return std::numbers::pi_v<float>;
            // Never return pi (full-sphere omnidirectional) for individual fisheye lenses;
            // omnidirectional 360 rigs are detected explicitly from multi-lens viewing directions.
            if (std::isfinite(sample.theta_max_rad) && sample.theta_max_rad > 0.1)
                return static_cast<float>(std::clamp(2.0 * sample.theta_max_rad, 0.45, 2.95));
            const int w = sample.image_width > 0 ? sample.image_width
                                                 : (sample.colmap_width > 0 ? sample.colmap_width : state.image_width);
            double fx = sample.fx > 0.0 ? sample.fx : state.fx;
            if (fx <= 0.0 && !sample.colmap_params.empty() && sample.colmap_params[0] > 0.0)
                fx = sample.colmap_params[0];
            const bool is_fisheye_lens =
                !sample.depth_rectified &&
                (sample.colmap_model_id == 5 || sample.colmap_model_id == 10 || state.fisheye);
            if (w > 0 && fx > 0.0) {
                const double fov = is_fisheye_lens ? (double(w) / fx) : (2.0 * std::atan(0.5 * double(w) / fx));
                if (std::isfinite(fov))
                    return static_cast<float>(std::clamp(fov, 0.45, is_fisheye_lens ? 2.95 : 2.4));
            }
            if (is_fisheye_lens)
                return 2.35f;
            if (state.lens_count >= 2 && !sample.depth_rectified)
                return 2.0f;
            return 1.1f;
        }

        struct ResolvedSampleVideo {
            std::filesystem::path path;
            bool is_per_clip = false;
        };

        bool hasMultipleSourceVideos(const Snapshot& state) {
            return state.video_count > 1 || state.source_video_paths.size() > 1;
        }

        ResolvedSampleVideo resolveSampleVideo(const Snapshot& state,
                                               uint32_t clip_index,
                                               const std::filesystem::path& explicit_path) {
            if (state.equirectangular)
                return {};
            if (!explicit_path.empty())
                return {explicit_path, true};
            if (clip_index < state.source_video_paths.size() && !state.source_video_paths[clip_index].empty())
                return {state.source_video_paths[clip_index], true};
            if (hasMultipleSourceVideos(state))
                return {};
            return {state.source_video_path, false};
        }

        ResolvedSampleVideo resolveSampleVideo(const Snapshot& state, const CameraSample& sample) {
            return resolveSampleVideo(state, sample.source_video_index, sample.source_video_path);
        }

        std::vector<const CameraSample*> collectEligibleExportSamples(
            const Snapshot& state,
            const std::vector<CameraSample>& display_cameras,
            bool require_panorama_faces = false) {
            std::unordered_map<std::string, bool> file_exists_cache;
            const auto file_exists_cached = [&](const std::filesystem::path& p) -> bool {
                if (p.empty())
                    return false;
                const std::string key = core::path_to_utf8(p);
                if (const auto it = file_exists_cache.find(key); it != file_exists_cache.end())
                    return it->second;
                std::error_code ec;
                const bool exists = lfs::core::native_fs::is_regular_file(p, ec);
                file_exists_cache.emplace(key, exists);
                return exists;
            };

            std::vector<const CameraSample*> candidates;
            if (state.equirectangular) {
                for (const auto& c : display_cameras) {
                    if (isLiveSample(state, c.id))
                        continue;
                    if (file_exists_cached(c.source_image_path)) {
                        candidates.push_back(&c);
                    } else if (require_panorama_faces) {
                        throw std::runtime_error(LOC("capture.err_panorama_faces_missing"));
                    }
                }
                if (require_panorama_faces && candidates.empty())
                    throw std::runtime_error(LOC("capture.err_panorama_faces_missing"));
                return candidates;
            }
            if (state.lens_count == 2) {
                for (const auto& c : display_cameras) {
                    if (isLiveSample(state, c.id))
                        continue;
                    if (c.colmap_model_id > 0 && !c.colmap_params.empty() &&
                        (file_exists_cached(c.source_image_path) || file_exists_cached(c.image_path) ||
                         file_exists_cached(resolveSampleVideo(state, c).path))) {
                        candidates.push_back(&c);
                    }
                }
                if (candidates.size() < 2) {
                    candidates.clear();
                    for (const auto& c : depthCameraSamples(state)) {
                        if (c.depth_rectified && file_exists_cached(c.image_path))
                            candidates.push_back(&c);
                    }
                }
            } else {
                for (const auto& c : display_cameras) {
                    if (isLiveSample(state, c.id))
                        continue;
                    if (file_exists_cached(c.source_image_path) || file_exists_cached(c.image_path) ||
                        file_exists_cached(resolveSampleVideo(state, c).path)) {
                        candidates.push_back(&c);
                    }
                }
            }
            return candidates;
        }

        // Builds the post-hoc export candidate pool. For monocular captures whose tracked
        // trajectory carries media metadata (source_pts or source_image_path), merges BA-refined
        // keyframes with all BA-resolved tracked frames so users can select post-hoc at lsfm-like
        // default density (~2 fps) or any custom image count (even above SLAM keyframe count),
        // picking the sharpest frame in every neighborhood. Falls back cleanly to displayCameras()
        // for dual-lens rigs or snapshots without tracked media metadata.
        std::vector<CameraSample> gatherExportSamples(
            const Snapshot& state,
            const DatasetFrameSelectionOptions& options) {
            const auto& display_cameras = state.displayCameras();
            if (!options.enabled || !options.use_tracked_trajectory)
                return display_cameras;
            if (!state.tracked_rig_cameras.empty())
                return state.tracked_rig_cameras;
            if (state.lens_count != 1)
                return display_cameras;

            const auto traj = state.trajectorySamples();
            if (traj.size() <= display_cameras.size())
                return display_cameras;

            std::unordered_map<std::string, bool> file_exists_cache;
            const auto file_exists_cached = [&](const std::filesystem::path& p) -> bool {
                if (p.empty())
                    return false;
                const std::string key = core::path_to_utf8(p);
                if (const auto it = file_exists_cache.find(key); it != file_exists_cache.end())
                    return it->second;
                std::error_code ec;
                const bool exists = lfs::core::native_fs::is_regular_file(p, ec);
                file_exists_cache.emplace(key, exists);
                return exists;
            };

            // Verify that trajectory samples actually carry media pointers (PTS/video or image path).
            size_t extractable_traj = 0;
            for (const auto& t : traj) {
                if (!matrixFinite(t.rotation) || !vectorFinite(t.center))
                    continue;
                const bool has_img = !t.source_image_path.empty() && file_exists_cached(t.source_image_path);
                const auto vp = resolveSampleVideo(state, t.source_video_index, t.source_video_path).path;
                const bool has_vid = (t.source_pts != std::numeric_limits<int64_t>::min()) && file_exists_cached(vp);
                if (has_img || has_vid)
                    ++extractable_traj;
            }
            if (extractable_traj < 2)
                return display_cameras;

            // Index non-live keyframes by clip template, (clip, source_pts), and (clip, ms timestamp).
            std::unordered_map<uint32_t, const CameraSample*> clip_template;
            std::map<std::pair<uint32_t, int64_t>, size_t> kf_by_pts;
            std::map<std::pair<uint32_t, int64_t>, size_t> kf_by_ms;
            std::vector<const CameraSample*> kfs;
            kfs.reserve(display_cameras.size());
            for (const auto& c : display_cameras) {
                if (isLiveSample(state, c.id))
                    continue;
                const size_t kidx = kfs.size();
                kfs.push_back(&c);
                clip_template.emplace(c.source_video_index, &c);
                if (c.source_pts != std::numeric_limits<int64_t>::min())
                    kf_by_pts.emplace(std::make_pair(c.source_video_index, c.source_pts), kidx);
                const int64_t ms = static_cast<int64_t>(std::llround(c.timestamp * 1000.0));
                kf_by_ms.emplace(std::make_pair(c.source_video_index, ms), kidx);
            }

            std::vector<uint8_t> kf_used(kfs.size(), 0);
            std::vector<CameraSample> pool;
            pool.reserve(traj.size() + kfs.size());

            for (size_t ti = 0; ti < traj.size(); ++ti) {
                const auto& t = traj[ti];
                if (!matrixFinite(t.rotation) || !vectorFinite(t.center))
                    continue;
                const auto vp = resolveSampleVideo(state, t.source_video_index, t.source_video_path).path;
                const bool has_img = !t.source_image_path.empty() && file_exists_cached(t.source_image_path);
                const bool has_vid = (t.source_pts != std::numeric_limits<int64_t>::min()) && file_exists_cached(vp);
                if (!has_img && !has_vid)
                    continue;

                std::optional<size_t> matched_kf;
                if (t.source_pts != std::numeric_limits<int64_t>::min()) {
                    if (const auto it = kf_by_pts.find({t.source_video_index, t.source_pts}); it != kf_by_pts.end())
                        matched_kf = it->second;
                }
                if (!matched_kf) {
                    const int64_t ms = static_cast<int64_t>(std::llround(t.timestamp * 1000.0));
                    for (int64_t dms = -kExposureToleranceMs; dms <= kExposureToleranceMs; ++dms) {
                        if (const auto it = kf_by_ms.find({t.source_video_index, ms + dms}); it != kf_by_ms.end()) {
                            matched_kf = it->second;
                            break;
                        }
                    }
                }
                if (matched_kf && !kf_used[*matched_kf]) {
                    kf_used[*matched_kf] = 1;
                    CameraSample s = *kfs[*matched_kf];
                    s.starts_segment = s.starts_segment || t.starts_segment;
                    if (s.sharpness < 0.0f && t.sharpness >= 0.0f)
                        s.sharpness = t.sharpness;
                    pool.push_back(std::move(s));
                    continue;
                }

                CameraSample s = t;
                // Deterministic non-colliding ID for non-keyframe tracked frames.
                s.id = 0x80000000u | (static_cast<uint32_t>(ti) & 0x7FFFFFFFu);
                s.is_slam_keyframe = false;
                if (s.source_video_path.empty())
                    s.source_video_path = vp;
                if (const auto tit = clip_template.find(s.source_video_index); tit != clip_template.end()) {
                    const auto* tmpl = tit->second;
                    if (s.source_video_path.empty())
                        s.source_video_path = tmpl->source_video_path;
                    s.video_stream_index = tmpl->video_stream_index;
                    if (s.source_image_width <= 0)
                        s.source_image_width = tmpl->source_image_width;
                    if (s.source_image_height <= 0)
                        s.source_image_height = tmpl->source_image_height;
                    if (s.source_display_rotation < 0)
                        s.source_display_rotation = tmpl->source_display_rotation;
                    s.image_width = tmpl->image_width;
                    s.image_height = tmpl->image_height;
                    s.fx = tmpl->fx;
                    s.fy = tmpl->fy;
                    s.cx = tmpl->cx;
                    s.cy = tmpl->cy;
                    s.colmap_model_id = tmpl->colmap_model_id;
                    s.colmap_params = tmpl->colmap_params;
                    s.colmap_width = tmpl->colmap_width;
                    s.colmap_height = tmpl->colmap_height;
                    if (!s.native_valid_mask.is_valid() && tmpl->native_valid_mask.is_valid())
                        s.native_valid_mask = tmpl->native_valid_mask;
                    if (s.source_video_index < state.source_clocks.size()) {
                        s.capture_masks = state.capture_masks;
                        s.source_frame_index = state.source_clocks[s.source_video_index].at(s.source_local_timestamp);
                    }
                }
                pool.push_back(std::move(s));
            }

            // Include any surviving keyframes not already represented in trajectory.
            for (size_t k = 0; k < kfs.size(); ++k) {
                if (!kf_used[k])
                    pool.push_back(*kfs[k]);
            }
            std::stable_sort(pool.begin(), pool.end(), [](const CameraSample& a, const CameraSample& b) {
                if (a.source_video_index != b.source_video_index)
                    return a.source_video_index < b.source_video_index;
                return a.timestamp < b.timestamp;
            });
            return pool;
        }

        std::vector<CameraSample> buildExportCandidatePool(
            const Snapshot& state,
            const DatasetFrameSelectionOptions& options) {
            auto pool = gatherExportSamples(state, options);
            // Only a split recording can have the same exposure in two merged submaps.
            const auto& merge = state.submap_merge_summary;
            if (!merge.valid || merge.submaps_merged < 2 || state.lens_count != 1 ||
                state.equirectangular || hasMultipleSourceVideos(state))
                return pool;

            // Keep the first occurrence in pool order, preferring the refined keyframe.
            // The processing trajectory retains both worker poses for the overlap.
            using Exposure = std::tuple<uint32_t, int, int64_t>;
            std::map<Exposure, size_t> exposures;
            size_t count = 0;
            for (auto& sample : pool) {
                if (sample.id != UINT32_MAX && sample.source_image_path.empty() &&
                    sample.source_pts != std::numeric_limits<int64_t>::min()) {
                    const auto [it, inserted] = exposures.emplace(
                        Exposure{sample.source_video_index, sample.video_stream_index, sample.source_pts}, count);
                    if (!inserted) {
                        auto& kept = pool[it->second];
                        const bool starts_segment = kept.starts_segment || sample.starts_segment;
                        if (sample.is_slam_keyframe && !kept.is_slam_keyframe)
                            kept = std::move(sample);
                        kept.starts_segment = starts_segment;
                        continue;
                    }
                }
                if (&sample != &pool[count])
                    pool[count] = std::move(sample);
                ++count;
            }
            pool.resize(count);
            return pool;
        }

        float computeTrajectoryPathLength(const std::vector<SpatialCameraSnapshot>& cameras,
                                          const std::vector<bool>& starts_segment,
                                          float& out_scene_radius) {
            std::vector<float> steps;
            steps.reserve(cameras.size());
            glm::dvec3 centroid(0.0);
            size_t valid_n = 0;
            for (size_t i = 0; i < cameras.size(); ++i) {
                if (!cameras[i].pose_valid)
                    continue;
                centroid += glm::dvec3(cameras[i].center);
                ++valid_n;
                if (i > 0 && cameras[i - 1].pose_valid && !starts_segment[i]) {
                    const float d = glm::distance(cameras[i].center, cameras[i - 1].center);
                    if (std::isfinite(d) && d > 1e-6f)
                        steps.push_back(d);
                }
            }
            out_scene_radius = 1.0f;
            if (valid_n >= 2) {
                centroid /= double(valid_n);
                std::vector<float> radii;
                radii.reserve(valid_n);
                for (const auto& c : cameras) {
                    if (c.pose_valid)
                        radii.push_back(static_cast<float>(glm::length(glm::dvec3(c.center) - centroid)));
                }
                if (!radii.empty()) {
                    std::sort(radii.begin(), radii.end());
                    out_scene_radius = std::max(radii[radii.size() / 2] * 2.0f, 1e-4f);
                }
            }
            if (steps.empty())
                return 0.0f;
            auto sorted_steps = steps;
            std::sort(sorted_steps.begin(), sorted_steps.end());
            const float med_step = std::max(sorted_steps[sorted_steps.size() / 2], 1e-5f);
            const float jump_cap = 5.0f * med_step;
            double total = 0.0;
            for (const float d : steps) {
                if (d <= jump_cap)
                    total += double(d);
            }
            return static_cast<float>(total);
        }

        // Length of the trajectory that covers new ground. A step is skipped when an earlier pass
        // already came within `radius` of it looking the same way, so repeated laps count once while a
        // path that never returns keeps its full length.
        float computeCoveredPathLength(const std::vector<SpatialCameraSnapshot>& cameras,
                                       const std::vector<bool>& starts_segment,
                                       const float path_length,
                                       const float radius) {
            if (!(radius > 0.0f) || !std::isfinite(radius) || !(path_length > 0.0f))
                return path_length;
            constexpr float kSimilarDirectionCos = 0.70710678f; // 45 deg
            // Frames this close along the path are the same pass, not a revisit.
            const double min_arc_separation = 3.0 * double(radius);
            std::vector<float> steps(cameras.size(), 0.0f);
            std::vector<float> sorted_steps;
            sorted_steps.reserve(cameras.size());
            for (size_t i = 1; i < cameras.size(); ++i) {
                if (!cameras[i].pose_valid || !cameras[i - 1].pose_valid || starts_segment[i])
                    continue;
                const float d = glm::distance(cameras[i].center, cameras[i - 1].center);
                if (std::isfinite(d) && d > 1e-6f) {
                    steps[i] = d;
                    sorted_steps.push_back(d);
                }
            }
            if (sorted_steps.empty())
                return path_length;
            const auto mid = sorted_steps.begin() + static_cast<std::ptrdiff_t>(sorted_steps.size() / 2);
            std::nth_element(sorted_steps.begin(), mid, sorted_steps.end());
            const float jump_cap = 5.0f * std::max(*mid, 1e-5f);

            struct Visit {
                SpatialCameraSnapshot snap;
                double arc;
            };
            using GridCell = core::camera_selection::CameraSelectionGridCell;
            using GridHash = core::camera_selection::CameraSelectionGridCellHash;
            std::unordered_map<GridCell, std::vector<Visit>, GridHash> grid;
            const auto cell_for = [radius](const glm::vec3& pt) {
                return GridCell{static_cast<int>(std::floor(pt.x / radius)),
                                static_cast<int>(std::floor(pt.y / radius)),
                                static_cast<int>(std::floor(pt.z / radius))};
            };
            const auto visited_before = [&](const SpatialCameraSnapshot& camera, const double arc) {
                const auto cell = cell_for(camera.center);
                for (int dx = -1; dx <= 1; ++dx)
                    for (int dy = -1; dy <= 1; ++dy)
                        for (int dz = -1; dz <= 1; ++dz) {
                            const auto it = grid.find({cell.x + dx, cell.y + dy, cell.z + dz});
                            if (it == grid.end())
                                continue;
                            for (const auto& visit : it->second) {
                                if (arc - visit.arc >= min_arc_separation &&
                                    glm::distance(visit.snap.center, camera.center) < radius &&
                                    core::camera_selection::camera_selection_direction_cos(visit.snap, camera) >=
                                        kSimilarDirectionCos)
                                    return true;
                            }
                        }
                return false;
            };

            double arc = 0.0;
            double covered = 0.0;
            double last_visit_arc = -std::numeric_limits<double>::infinity();
            SpatialCameraSnapshot last_snap{true, glm::vec3(0.0f), glm::vec3(0.0f), 0.0f};
            for (size_t i = 0; i < cameras.size(); ++i) {
                if (!cameras[i].pose_valid)
                    continue;
                const float step = steps[i] <= jump_cap ? steps[i] : 0.0f;
                if (starts_segment[i])
                    arc += min_arc_separation;
                arc += double(step);
                if (step > 0.0f && !visited_before(cameras[i], arc))
                    covered += double(step);
                // Thin the record so long pauses do not pile up in one cell.
                if (arc - last_visit_arc >= 0.25 * double(radius) ||
                    core::camera_selection::camera_selection_direction_cos(last_snap, cameras[i]) < 0.97f) {
                    grid[cell_for(cameras[i].center)].push_back({cameras[i], arc});
                    last_visit_arc = arc;
                    last_snap = cameras[i];
                }
            }
            return covered > 0.0 ? std::min(path_length, static_cast<float>(covered)) : path_length;
        }
    } // namespace

    float computeOpticalSharpness(const uint8_t* rgb, const int w, const int h) {
        if (!rgb || w < 3 || h < 3)
            return 0.0f;
        // Use a 2px-strided 4-neighbor Laplacian on high-resolution frames (>=960 px) so single-pixel
        // sensor/JPEG noise does not mask motion blur while retaining crisp multi-pixel edge response.
        const int step = std::max(w, h) >= 960 ? 2 : 1;
        if (w <= 2 * step || h <= 2 * step)
            return 0.0f;
        const std::ptrdiff_t row_stride = static_cast<std::ptrdiff_t>(w) * 3;
        const std::ptrdiff_t y_step_bytes = row_stride * step;
        const std::ptrdiff_t x_step_bytes = static_cast<std::ptrdiff_t>(step) * 3;
        double sum_sq = 0.0;
        uint64_t count = 0;
        for (int y = step; y < h - step; y += step) {
            const uint8_t* row = rgb + static_cast<std::ptrdiff_t>(y) * row_stride + 1; // green channel
            uint64_t row_sq = 0;
            uint64_t row_cnt = 0;
            for (int x = step; x < w - step; x += step) {
                const uint8_t* p = row + static_cast<std::ptrdiff_t>(x) * 3;
                const int lap = 4 * int(p[0]) - int(p[-y_step_bytes]) - int(p[y_step_bytes]) -
                                int(p[-x_step_bytes]) - int(p[x_step_bytes]);
                row_sq += static_cast<uint64_t>(lap * lap);
                ++row_cnt;
            }
            sum_sq += static_cast<double>(row_sq);
            count += row_cnt;
        }
        return count > 0 ? static_cast<float>(std::sqrt(sum_sq / static_cast<double>(count))) : 0.0f;
    }

    float computeOpticalSharpness(const core::Tensor& rgb) {
        if (!rgb.is_valid() || rgb.ndim() != 3 || rgb.shape()[2] != 3 || rgb.dtype() != core::DataType::UInt8)
            return 0.0f;
        const int h = static_cast<int>(rgb.shape()[0]);
        const int w = static_cast<int>(rgb.shape()[1]);
        if (w < 3 || h < 3)
            return 0.0f;
        if (rgb.device() == core::Device::CUDA) {
            const auto gpu = rgb.is_contiguous() ? rgb : rgb.contiguous();
            return cuda::optical_sharpness_rgb_u8(gpu, nullptr);
        }
        const auto cpu = rgb.is_contiguous() ? rgb : rgb.contiguous();
        const uint8_t* ptr = cpu.is_valid() ? cpu.ptr<uint8_t>() : nullptr;
        return ptr ? computeOpticalSharpness(ptr, w, h) : 0.0f;
    }

    std::vector<CameraSample> collectDatasetCandidateCameras(
        const Snapshot& state,
        const bool use_tracked_trajectory) {
        DatasetFrameSelectionOptions opts;
        opts.enabled = true;
        opts.use_tracked_trajectory = use_tracked_trajectory;
        const auto candidate_storage = buildExportCandidatePool(state, opts);
        const auto eligible = collectEligibleExportSamples(state, candidate_storage);
        std::vector<CameraSample> result;
        result.reserve(eligible.size());
        for (const auto* s : eligible)
            result.push_back(*s);
        return result;
    }

    DatasetFrameProposal proposeDatasetKeyframes(
        const Snapshot& state,
        const DatasetFrameSelectionOptions& options,
        std::unordered_map<uint32_t, float>* sharpness_cache,
        const DatasetExportProgress& progress,
        const std::stop_token stop) {
        throwIfExportCancelled(stop);
        DatasetFrameProposal proposal;
        const auto candidate_storage = buildExportCandidatePool(state, options);
        const auto candidates = collectEligibleExportSamples(state, candidate_storage);
        if (candidates.empty())
            return proposal;

        struct ExposureUnit {
            std::vector<const CameraSample*> samples;
            float sharpness = 0.0f;
            float rs_shear_rad = 0.0f;
            bool is_keyframe = false;
            bool starts_segment = false;
            uint32_t clip_index = 0;
            double timestamp = 0.0;
            SpatialCameraSnapshot spatial;
            size_t chrono_index = 0;
        };

        std::vector<ExposureUnit> units;
        const bool group_rig_pairs =
            state.lens_count >= 2 && !candidates.empty() && !candidates.front()->depth_rectified;
        if (group_rig_pairs) {
            bool synced_multi_video_rig = false;
            {
                bool all_match_lens = true;
                uint32_t max_vid = 0;
                for (const auto* s : candidates) {
                    if (s->source_video_index != s->lens_index) {
                        all_match_lens = false;
                        break;
                    }
                    max_vid = std::max(max_vid, s->source_video_index);
                }
                synced_multi_video_rig = all_match_lens && max_vid >= 1;
            }
            std::map<std::pair<uint32_t, uint64_t>, size_t> pair_to_unit;
            for (const auto* s : candidates) {
                const uint32_t unit_clip = synced_multi_video_rig ? 0u : s->source_video_index;
                const auto key = std::make_pair(unit_clip, s->pair_index);
                auto [it, ins] = pair_to_unit.emplace(key, units.size());
                if (ins) {
                    ExposureUnit u;
                    u.chrono_index = units.size();
                    u.clip_index = unit_clip;
                    u.timestamp = s->timestamp;
                    u.starts_segment = s->starts_segment;
                    units.push_back(std::move(u));
                }
                units[it->second].samples.push_back(s);
                units[it->second].is_keyframe = units[it->second].is_keyframe || s->is_slam_keyframe;
            }
        } else {
            units.reserve(candidates.size());
            for (const auto* s : candidates) {
                ExposureUnit u;
                u.samples.push_back(s);
                u.chrono_index = units.size();
                u.clip_index = s->source_video_index;
                u.timestamp = s->timestamp;
                u.starts_segment = s->starts_segment;
                u.is_keyframe = s->is_slam_keyframe;
                units.push_back(std::move(u));
            }
        }

        proposal.total_keyframes = units.size();
        // A synchronized exposure can span several videos, or several lenses in one video.
        proposal.proposed_by_clip.resize(std::max(size_t{1}, state.source_video_paths.size()));
        std::vector<size_t> last_exposure(proposal.proposed_by_clip.size(), units.size());
        const auto count_clip = [&](const ExposureUnit& unit) {
            for (const auto* sample : unit.samples) {
                const auto clip = sample->source_video_index;
                if (clip < last_exposure.size() && last_exposure[clip] != unit.chrono_index) {
                    ++proposal.proposed_by_clip[clip];
                    last_exposure[clip] = unit.chrono_index;
                }
            }
        };
        proposal.total_tracked_frames = units.size();

        // Estimate active video duration across clips to compute lsfm-comparable default image count (~2 fps).
        double tracked_duration_sec = 0.0;
        {
            std::map<uint32_t, std::pair<double, double>> clip_span;
            for (const auto& u : units) {
                if (!std::isfinite(u.timestamp))
                    continue;
                auto [it, ins] = clip_span.emplace(u.clip_index, std::make_pair(u.timestamp, u.timestamp));
                if (!ins) {
                    it->second.first = std::min(it->second.first, u.timestamp);
                    it->second.second = std::max(it->second.second, u.timestamp);
                }
            }
            for (const auto& [cid, span] : clip_span) {
                (void)cid;
                if (span.second > span.first)
                    tracked_duration_sec += (span.second - span.first);
            }
        }
        const bool has_video_source = !state.source_video_path.empty() || !state.source_video_paths.empty();
        const bool is_video_capture = has_video_source && tracked_duration_sec > 0.5;
        const bool overlap_only_requested =
            options.spatial_select && options.target_max_frames == 0 &&
            (options.target_export_fps < 0.0f ||
             (options.target_export_fps == 0.0f && options.default_export_fps <= 0.0f));
        const bool explicit_fps = std::isfinite(options.target_export_fps) && options.target_export_fps > 0.0f;
        const float export_fps = explicit_fps
                                     ? std::clamp(options.target_export_fps, 0.1f, 30.0f)
                                     : std::clamp(options.default_export_fps, 0.1f, 30.0f);
        size_t auto_target = 0;
        if (!overlap_only_requested && is_video_capture && units.size() > 2) {
            const double raw_count = std::max(2.0, std::round(tracked_duration_sec * double(export_fps)));
            auto_target = std::clamp<size_t>(
                static_cast<size_t>(raw_count),
                std::min<size_t>(units.size(), 2),
                units.size());
        }
        proposal.auto_target_frames = auto_target;
        proposal.tracked_duration_sec = is_video_capture ? tracked_duration_sec : 0.0;

        if (!options.enabled || units.size() <= 2) {
            proposal.proposed_keyframes = units.size();
            proposal.selected_camera_ids.reserve(candidates.size());
            for (const auto& u : units) {
                count_clip(u);
                for (const auto* s : u.samples)
                    proposal.selected_camera_ids.push_back(s->id);
            }
            return proposal;
        }

        // Evaluate COMBINED sharpness on every uncached candidate sample (reusing precomputed
        // per-frame tracking sharpness first for zero-I/O post-hoc selection, then cache,
        // in-memory RGB tensors, persisted files, and batched native video decode).
        std::vector<float> sample_scores(candidates.size(), -1.0f);
        std::vector<size_t> uncached_indices;
        uncached_indices.reserve(candidates.size());
        for (size_t i = 0; i < candidates.size(); ++i) {
            if (candidates[i]->sharpness >= 0.0f) {
                sample_scores[i] = candidates[i]->sharpness;
                if (sharpness_cache)
                    (*sharpness_cache)[candidates[i]->id] = sample_scores[i];
                continue;
            }
            const uint32_t id = candidates[i]->id;
            if (sharpness_cache) {
                if (const auto it = sharpness_cache->find(id); it != sharpness_cache->end() && it->second >= 0.0f) {
                    sample_scores[i] = it->second;
                    continue;
                }
            }
            uncached_indices.push_back(i);
        }

        if (!uncached_indices.empty()) {
            const size_t total_uncached = uncached_indices.size();
            std::mutex progress_mutex;
            size_t scored_count = 0;
            const auto report_prep = [&](const size_t done) {
                if (progress)
                    progress(DatasetExportPhase::Preparing, done, total_uncached);
            };
            report_prep(0);

            const auto file_exists = [](const std::filesystem::path& p) {
                if (p.empty())
                    return false;
                std::error_code ec;
                return lfs::core::native_fs::is_regular_file(p, ec);
            };
            std::vector<size_t> need_video_indices;
            std::mutex video_idx_mutex;
            tbb::parallel_for(
                tbb::blocked_range<size_t>(0, uncached_indices.size()),
                [&](const tbb::blocked_range<size_t>& r) {
                    for (size_t k = r.begin(); k < r.end(); ++k) {
                        if (stop.stop_requested())
                            return;
                        const size_t idx = uncached_indices[k];
                        const auto* s = candidates[idx];
                        float score = 0.0f;
                        if (s->image_rgb.is_valid()) {
                            score = computeTensorSharpness(s->image_rgb);
                        } else if (s->physical_rgb.is_valid()) {
                            score = computeTensorSharpness(s->physical_rgb);
                        } else if (file_exists(s->image_path)) {
                            score = computeImageFileSharpness(s->image_path);
                        } else if (file_exists(s->source_image_path)) {
                            score = computeImageFileSharpness(s->source_image_path);
                        } else {
                            std::lock_guard lock(video_idx_mutex);
                            need_video_indices.push_back(idx);
                            continue;
                        }
                        sample_scores[idx] = score;
                        if (progress) {
                            std::lock_guard lock(progress_mutex);
                            report_prep(++scored_count);
                        }
                    }
                });

            throwIfExportCancelled(stop);
            if (!need_video_indices.empty()) {
                std::map<std::pair<std::string, int>, VideoExtractGroup> groups;
                for (const size_t idx : need_video_indices) {
                    const auto* s = candidates[idx];
                    const auto [vp, is_per_clip] = resolveSampleVideo(state, *s);
                    (void)is_per_clip;
                    if (!file_exists(vp)) {
                        sample_scores[idx] = 0.0f;
                        if (progress) {
                            std::lock_guard lock(progress_mutex);
                            report_prep(++scored_count);
                        }
                        continue;
                    }
                    const auto gk = std::make_pair(core::path_to_utf8(vp), s->video_stream_index);
                    auto& g = groups[gk];
                    if (g.video_path.empty()) {
                        g.video_path = vp;
                        g.stream_index = s->video_stream_index;
                    }
                    g.indices.push_back(idx);
                }
                const VideoColorMatrix cm = parseColorMatrix(state.source_color_matrix);
                std::vector<NativeVideoExtractBatch> batches;
                batches.reserve(groups.size());
                for (const auto& [gk, g] : groups) {
                    (void)gk;
                    NativeVideoExtractBatch batch;
                    batch.source = g.video_path;
                    batch.video_stream_index =
                        g.stream_index >= 0 ? std::optional<int>(g.stream_index) : std::nullopt;
                    batch.requests.reserve(g.indices.size());
                    for (const size_t idx : g.indices) {
                        const auto* s = candidates[idx];
                        const auto [vp, is_per_clip] = resolveSampleVideo(state, *s);
                        (void)vp;
                        const double ts = (is_per_clip && s->source_local_timestamp >= 0.0)
                                              ? s->source_local_timestamp
                                              : s->timestamp;
                        batch.requests.push_back({uint64_t(idx), ts, s->source_pts});
                    }
                    batches.push_back(std::move(batch));
                }
                try {
                    extractNativeVideoBatches(
                        std::move(batches), cm,
                        [&](uint64_t user_id, const core::Tensor& rgb_frame) {
                            if (stop.stop_requested())
                                return;
                            const size_t idx = size_t(user_id);
                            if (idx < sample_scores.size()) {
                                sample_scores[idx] = computeTensorSharpness(
                                    nativeLensView(rgb_frame, state, candidates[idx]->lens_index));
                            }
                            if (progress && !stop.stop_requested()) {
                                std::lock_guard lock(progress_mutex);
                                report_prep(++scored_count);
                            }
                        },
                        stop, state.packed_fisheye.has_value(), /*keep_decoded_device=*/true, 0,
                        state.tracking_color, state.resolved_video_colors);
                } catch (const core::OperationCancelled&) {
                    throw;
                } catch (const std::exception& e) {
                    LOG_WARN("Frame sharpness fallback extraction failed: {}", e.what());
                }
                throwIfExportCancelled(stop);
            }
            report_prep(total_uncached);

            if (sharpness_cache) {
                for (const size_t idx : uncached_indices) {
                    if (sample_scores[idx] >= 0.0f)
                        (*sharpness_cache)[candidates[idx]->id] = sample_scores[idx];
                }
            }
        }

        // Map sample pointers -> scores and populate per-unit sharpness & spatial pose.
        std::unordered_map<const CameraSample*, float> ptr_score;
        ptr_score.reserve(candidates.size());
        for (size_t i = 0; i < candidates.size(); ++i)
            ptr_score[candidates[i]] = std::max(0.0f, sample_scores[i]);

        std::vector<float> valid_unit_scores;
        valid_unit_scores.reserve(units.size());
        for (auto& u : units) {
            float sum = 0.0f;
            size_t cnt = 0;
            for (const auto* s : u.samples) {
                const float sc = ptr_score[s];
                if (sc > 0.0f) {
                    sum += sc;
                    ++cnt;
                }
            }
            u.sharpness = cnt > 0 ? (sum / float(cnt)) : 0.0f;
            if (u.sharpness > 0.0f)
                valid_unit_scores.push_back(u.sharpness);

            const CameraSample* rep = u.samples.front();
            for (const auto* s : u.samples) {
                if (s->lens_index == 0) {
                    rep = s;
                    break;
                }
            }
            if (matrixFinite(rep->rotation) && vectorFinite(rep->center)) {
                u.spatial.pose_valid = true;
                // Use the rig centroid across valid lenses so rotating a multi-lens rig in place
                // does not create spurious lens-offset translation.
                glm::dvec3 center_sum(0.0);
                size_t valid_centers = 0;
                std::vector<glm::dvec3> lens_fwds;
                lens_fwds.reserve(u.samples.size());
                for (const auto* s : u.samples) {
                    if (matrixFinite(s->rotation) && vectorFinite(s->center)) {
                        center_sum += s->center;
                        ++valid_centers;
                        const glm::dvec3 f = s->rotation[2];
                        const double fl = glm::length(f);
                        if (std::isfinite(fl) && fl > 1e-9)
                            lens_fwds.push_back(f / fl);
                    }
                }
                u.spatial.center = valid_centers > 0
                                       ? glm::vec3(center_sum / double(valid_centers))
                                       : glm::vec3(rep->center);
                glm::dvec3 fwd = rep->rotation[2]; // +Z optical forward in world coordinates
                const double flen = glm::length(fwd);
                u.spatial.forward =
                    (std::isfinite(flen) && flen > 1e-9) ? glm::vec3(fwd / flen) : glm::vec3(0.0f, 0.0f, 1.0f);
                // Detect full-sphere 360 rigs (back-to-back dual-fisheye, 6-face cubemap rigs, etc.)
                // via opposing lens viewing directions combined with wide/fisheye or >=4-lens surround
                // coverage so 2-lens narrow-FOV opposing pinhole rigs are not treated as 360 spheres.
                size_t wide_lens_count = 0;
                for (const auto* s : u.samples) {
                    if (matrixFinite(s->rotation) && vectorFinite(s->center) &&
                        estimateSampleFovRad(state, *s) >= 2.0f) {
                        ++wide_lens_count;
                    }
                }
                // Full-sphere 360 coverage requires either >= 2 wide-FOV opposing lenses (e.g.
                // back-to-back dual-fisheye) or >= 6 surround faces (e.g. cubemap rig); forward-facing
                // stereo fisheye or 2-lens narrow rigs are never classified as omnidirectional.
                const bool supports_360_coverage =
                    wide_lens_count >= 2 || lens_fwds.size() >= 6;
                bool omnidirectional_rig = false;
                if (supports_360_coverage) {
                    for (size_t a = 0; a < lens_fwds.size() && !omnidirectional_rig; ++a) {
                        for (size_t b = a + 1; b < lens_fwds.size(); ++b) {
                            if (glm::dot(lens_fwds[a], lens_fwds[b]) < -0.5) {
                                omnidirectional_rig = true;
                                break;
                            }
                        }
                    }
                }
                u.spatial.fov = omnidirectional_rig ? std::numbers::pi_v<float>
                                                    : estimateSampleFovRad(state, *rep);
            }
        }

        if (!valid_unit_scores.empty()) {
            std::sort(valid_unit_scores.begin(), valid_unit_scores.end());
            proposal.median_sharpness = valid_unit_scores[valid_unit_scores.size() / 2];
        }

        // Compute per-unit rolling-shutter rotational shear ||omega_camera|| * |readout_s| so
        // curation prefers calm low-shear frames over rapidly panning frames when RS is active.
        const double abs_rs_readout_s =
            std::isfinite(state.rolling_shutter_readout_s) ? std::abs(state.rolling_shutter_readout_s) : 0.0;
        if (abs_rs_readout_s > 1e-6) {
            const auto rep_sample = [](const ExposureUnit& u) -> const CameraSample* {
                const CameraSample* rep = u.samples.front();
                for (const auto* s : u.samples) {
                    if (s->lens_index == 0)
                        return s;
                }
                return rep;
            };
            for (size_t i = 0; i < units.size(); ++i) {
                double omega_norm = 0.0;
                bool has_omega = false;
                for (const auto* s : units[i].samples) {
                    if (s->has_omega_camera && vectorFinite(s->omega_camera)) {
                        omega_norm = std::max(omega_norm, glm::length(s->omega_camera));
                        has_omega = true;
                    }
                }
                if (!has_omega) {
                    const CameraSample* cur = rep_sample(units[i]);
                    if (matrixFinite(cur->rotation)) {
                        constexpr double kMinDt = 1e-4;
                        constexpr double kMaxDt = 1.5;
                        const bool has_prev =
                            i > 0 && !units[i].starts_segment && units[i - 1].clip_index == units[i].clip_index &&
                            (units[i].timestamp - units[i - 1].timestamp) >= kMinDt &&
                            (units[i].timestamp - units[i - 1].timestamp) <= kMaxDt &&
                            matrixFinite(rep_sample(units[i - 1])->rotation);
                        const bool has_next =
                            i + 1 < units.size() && !units[i + 1].starts_segment &&
                            units[i + 1].clip_index == units[i].clip_index &&
                            (units[i + 1].timestamp - units[i].timestamp) >= kMinDt &&
                            (units[i + 1].timestamp - units[i].timestamp) <= kMaxDt &&
                            matrixFinite(rep_sample(units[i + 1])->rotation);
                        size_t a = i;
                        size_t b = i;
                        if (has_prev && has_next && (units[i + 1].timestamp - units[i - 1].timestamp) <= kMaxDt) {
                            a = i - 1;
                            b = i + 1;
                        } else if (has_prev) {
                            a = i - 1;
                            b = i;
                        } else if (has_next) {
                            a = i;
                            b = i + 1;
                        }
                        if (a != b) {
                            const double dt = units[b].timestamp - units[a].timestamp;
                            const glm::dmat3 R_rel =
                                glm::transpose(rep_sample(units[a])->rotation) * rep_sample(units[b])->rotation;
                            const double w = glm::length(logSO3Glm(R_rel)) / dt;
                            if (std::isfinite(w))
                                omega_norm = w;
                        }
                    }
                }
                if (std::isfinite(omega_norm) && omega_norm > 0.0)
                    units[i].rs_shear_rad = static_cast<float>(omega_norm * abs_rs_readout_s);
            }
        }
        const auto rs_calm_factor = [&](const size_t ui) -> float {
            if (!(abs_rs_readout_s > 1e-6) || units[ui].rs_shear_rad <= 0.0f)
                return 1.0f;
            constexpr float kHalfWeightShearRad = 0.010f;
            const float x = units[ui].rs_shear_rad / kHalfWeightShearRad;
            return std::max(0.25f, 1.0f / (1.0f + x * x));
        };

        // Compute a step-preserving local reference sharpness per unit within each continuous
        // clip/segment so dark indoor corridors and smooth rooms are evaluated against their own
        // lighting/texture neighborhood rather than being wiped out by bright sunlit outdoors.
        std::vector<float> local_ref(units.size(), proposal.median_sharpness);
        if (proposal.median_sharpness > 0.0f && !units.empty()) {
            constexpr size_t kLocalHalfWin = 15;
            constexpr size_t kMinSideSamples = 5;
            std::vector<float> left_buf;
            std::vector<float> right_buf;
            std::vector<float> full_buf;
            left_buf.reserve(kLocalHalfWin + 1);
            right_buf.reserve(kLocalHalfWin + 1);
            full_buf.reserve(2 * kLocalHalfWin + 1);
            const auto median_of = [](std::vector<float>& buf) -> float {
                const size_t mid = buf.size() / 2;
                std::nth_element(buf.begin(), buf.begin() + static_cast<std::ptrdiff_t>(mid), buf.end());
                return buf[mid];
            };
            size_t seg_lo = 0;
            while (seg_lo < units.size()) {
                size_t seg_hi = seg_lo + 1;
                while (seg_hi < units.size() &&
                       units[seg_hi].clip_index == units[seg_lo].clip_index &&
                       !units[seg_hi].starts_segment) {
                    ++seg_hi;
                }
                for (size_t i = seg_lo; i < seg_hi; ++i) {
                    const size_t win_lo = i > seg_lo + kLocalHalfWin ? (i - kLocalHalfWin) : seg_lo;
                    const size_t win_hi = std::min(seg_hi, i + kLocalHalfWin + 1);
                    left_buf.clear();
                    right_buf.clear();
                    full_buf.clear();
                    for (size_t k = win_lo; k < win_hi; ++k) {
                        const float s = units[k].sharpness;
                        if (s <= 0.0f)
                            continue;
                        full_buf.push_back(s);
                        if (k <= i)
                            left_buf.push_back(s);
                        if (k >= i)
                            right_buf.push_back(s);
                    }
                    if (left_buf.size() >= kMinSideSamples && right_buf.size() >= kMinSideSamples) {
                        // Taking min(trailing, leading) preserves sharp frames right up to an
                        // indoor/outdoor doorway while still rejecting genuine motion-blur dips.
                        local_ref[i] = std::min(median_of(left_buf), median_of(right_buf));
                    } else if (full_buf.size() >= kMinSideSamples) {
                        local_ref[i] = median_of(full_buf);
                    } else {
                        local_ref[i] = proposal.median_sharpness;
                    }
                }
                seg_lo = seg_hi;
            }
        }

        // Step 1: Reject genuine motion-blurred frames relative to their local trajectory
        // neighborhood, plus a gentle global floor for dead/lens-covered frames.
        std::vector<size_t> sharp_unit_indices;
        sharp_unit_indices.reserve(units.size());
        if (options.sharp_only && proposal.median_sharpness > 0.0f && options.min_sharpness_ratio > 0.0f) {
            const float ratio = std::clamp(options.min_sharpness_ratio, 0.0f, 1.5f);
            const float global_safety_floor = 0.10f * ratio * proposal.median_sharpness;
            std::vector<uint8_t> kept(units.size(), 0);
            for (size_t i = 0; i < units.size(); ++i) {
                if (units[i].sharpness <= 0.0f)
                    continue;
                const float ref_s = local_ref[i] > 0.0f ? local_ref[i] : proposal.median_sharpness;
                if (units[i].sharpness < ratio * ref_s)
                    continue;
                if (units[i].sharpness < global_safety_floor)
                    continue;
                kept[i] = 1;
            }

            // Step 1.5: Trajectory coverage guarantee. Even under extended soft/low-light stretches
            // or aggressive sharpness sliders, never leave a multi-meter or wide-turn spatial gap
            // (including orphaned trajectory starts/ends) with zero surviving frames.
            if (units.size() >= 12) {
                std::vector<SpatialCameraSnapshot> all_spatial;
                std::vector<bool> all_starts;
                all_spatial.reserve(units.size());
                all_starts.reserve(units.size());
                for (const auto& u : units) {
                    all_spatial.push_back(u.spatial);
                    all_starts.push_back(u.starts_segment);
                }
                float scene_radius = 1.0f;
                (void)computeTrajectoryPathLength(all_spatial, all_starts, scene_radius);

                std::vector<float> step_dists;
                step_dists.reserve(units.size());
                for (size_t i = 1; i < units.size(); ++i) {
                    if (units[i].clip_index != units[i - 1].clip_index || units[i].starts_segment)
                        continue;
                    if (!units[i].spatial.pose_valid || !units[i - 1].spatial.pose_valid)
                        continue;
                    const float d = glm::distance(units[i].spatial.center, units[i - 1].spatial.center);
                    if (std::isfinite(d) && d > 1e-6f)
                        step_dists.push_back(d);
                }
                if (!step_dists.empty()) {
                    const size_t mid = step_dists.size() / 2;
                    std::nth_element(step_dists.begin(),
                                     step_dists.begin() + static_cast<std::ptrdiff_t>(mid),
                                     step_dists.end());
                    const float med_step = std::max(step_dists[mid], 1e-5f);
                    const float max_gap_dist = std::max({5.0f * med_step, 0.06f * scene_radius, 1e-4f});
                    constexpr float kMaxGapAngleRad = 0.78539816f; // 45 deg

                    const auto step_between = [&](size_t a, size_t b) -> std::pair<float, float> {
                        if (!units[a].spatial.pose_valid || !units[b].spatial.pose_valid)
                            return {0.0f, 0.0f};
                        const float d = glm::distance(units[a].spatial.center, units[b].spatial.center);
                        const float dot = std::clamp(
                            glm::dot(units[a].spatial.forward, units[b].spatial.forward), -1.0f, 1.0f);
                        const float ang = std::acos(dot);
                        return {std::isfinite(d) ? d : 0.0f, std::isfinite(ang) ? ang : 0.0f};
                    };

                    size_t seg_lo = 0;
                    while (seg_lo < units.size()) {
                        size_t seg_hi = seg_lo + 1;
                        while (seg_hi < units.size() &&
                               units[seg_hi].clip_index == units[seg_lo].clip_index &&
                               !units[seg_hi].starts_segment) {
                            ++seg_hi;
                        }
                        size_t k = seg_lo;
                        while (k < seg_hi) {
                            if (kept[k] || !units[k].spatial.pose_valid) {
                                ++k;
                                continue;
                            }
                            const size_t r_lo = k;
                            while (k < seg_hi && !kept[k] && units[k].spatial.pose_valid)
                                ++k;
                            const size_t r_hi = k - 1;
                            const size_t anchor_lo =
                                (r_lo > seg_lo && units[r_lo - 1].spatial.pose_valid) ? (r_lo - 1) : r_lo;
                            const size_t anchor_hi =
                                (r_hi + 1 < seg_hi && units[r_hi + 1].spatial.pose_valid) ? (r_hi + 1) : r_hi;

                            float run_dist = 0.0f;
                            float run_ang = 0.0f;
                            for (size_t m = anchor_lo + 1; m <= anchor_hi; ++m) {
                                const auto [sd, sa] = step_between(m - 1, m);
                                run_dist += sd;
                                run_ang += sa;
                            }
                            if (run_dist <= max_gap_dist && run_ang <= kMaxGapAngleRad)
                                continue;

                            size_t bin_lo = r_lo;
                            size_t prev = anchor_lo;
                            float acc_d = 0.0f;
                            float acc_a = 0.0f;
                            for (size_t m = r_lo; m <= r_hi; ++m) {
                                const auto [sd, sa] = step_between(prev, m);
                                acc_d += sd;
                                acc_a += sa;
                                prev = m;

                                float tail_d = 0.0f;
                                float tail_a = 0.0f;
                                if (m == r_hi && anchor_hi != r_hi) {
                                    const auto [td, ta] = step_between(r_hi, anchor_hi);
                                    tail_d = td;
                                    tail_a = ta;
                                }
                                const bool hit_budget = (acc_d >= max_gap_dist || acc_a >= kMaxGapAngleRad);
                                const bool hit_tail = (m == r_hi) &&
                                                      ((acc_d + tail_d) > 0.6f * max_gap_dist ||
                                                       (acc_a + tail_a) > 0.6f * kMaxGapAngleRad);
                                if (hit_budget || hit_tail) {
                                    size_t best_m = bin_lo;
                                    float best_s = -1.0f;
                                    for (size_t q = bin_lo; q <= m; ++q) {
                                        const float q_score = units[q].sharpness * rs_calm_factor(q);
                                        if (q_score > best_s) {
                                            best_s = q_score;
                                            best_m = q;
                                        }
                                    }
                                    kept[best_m] = 1;
                                    bin_lo = m + 1;
                                    acc_d = 0.0f;
                                    acc_a = 0.0f;
                                }
                            }
                        }
                        seg_lo = seg_hi;
                    }
                }
            }

            for (size_t i = 0; i < units.size(); ++i) {
                if (kept[i])
                    sharp_unit_indices.push_back(i);
            }
            if (sharp_unit_indices.size() < 2) {
                sharp_unit_indices.resize(units.size());
                std::iota(sharp_unit_indices.begin(), sharp_unit_indices.end(), size_t{0});
                std::stable_sort(sharp_unit_indices.begin(), sharp_unit_indices.end(), [&](size_t a, size_t b) {
                    return units[a].sharpness > units[b].sharpness;
                });
                sharp_unit_indices.resize(std::min<size_t>(2, sharp_unit_indices.size()));
            }
        } else {
            sharp_unit_indices.resize(units.size());
            std::iota(sharp_unit_indices.begin(), sharp_unit_indices.end(), size_t{0});
        }
        proposal.blurry_rejected =
            units.size() > sharp_unit_indices.size() ? (units.size() - sharp_unit_indices.size()) : 0;

        const auto local_sharpness_ratio = [&](size_t ui) -> float {
            const float ref_s = local_ref[ui] > 1e-6f ? local_ref[ui] : proposal.median_sharpness;
            if (ref_s <= 1e-6f)
                return units[ui].sharpness;
            return units[ui].sharpness / ref_s;
        };

        // Step 2: FPS-invariant spatial-angular selection + lsfm-comparable Auto / user-specified count.
        // - When the user specifies target_max_frames > 0, pick exactly min(target_max_frames, sharp_count)
        //   sharpest, maximally-spread views via greedy min-max-overlap farthest-view sampling.
        // - When target_max_frames == 0 (Auto) on a video capture, target lsfm's default ~2 fps count
        //   with FPS-invariant spatial spacing and max_overlap_pct stopping (avoids padding stationary pauses).
        // - When target_max_frames == 0 on photo sequences / non-video snapshots, deduplicate with distinct_ordered.
        std::vector<size_t> selected_unit_indices;
        const size_t sharp_count = sharp_unit_indices.size();
        const bool explicit_target = options.target_max_frames > 0;
        const bool overlap_only_mode = overlap_only_requested && sharp_count > 2;
        const size_t desired_budget =
            explicit_target
                ? std::clamp<size_t>(options.target_max_frames, std::min<size_t>(sharp_count, 2), sharp_count)
                : (overlap_only_mode
                       ? sharp_count
                       : (auto_target > 0 ? std::clamp<size_t>(auto_target, std::min<size_t>(sharp_count, 2), sharp_count)
                                          : 0));

        if (desired_budget > 0 && sharp_count > 2) {
            if (options.spatial_select) {
                std::vector<SpatialCameraSnapshot> all_spatial;
                std::vector<bool> all_starts;
                all_spatial.reserve(units.size());
                all_starts.reserve(units.size());
                for (const auto& u : units) {
                    all_spatial.push_back(u.spatial);
                    all_starts.push_back(u.starts_segment);
                }
                float scene_radius = 1.0f;
                const float path_len = computeTrajectoryPathLength(all_spatial, all_starts, scene_radius);
                const float auto_stop_overlap = std::clamp(options.max_overlap_pct, 1.0f, 100.0f);
                float ref_spacing = 1e-5f;
                if (overlap_only_mode) {
                    // Pure geometric overlap-driven mode (FPS-invariant, no FPS cap): derive baseline
                    // scale from median camera-to-scene depth so 1.5 * ref_spacing ≈ 0.5 * depth
                    // (80% overlap -> ~0.25*D, 70% -> ~0.33*D, 50% -> ~0.50*D, 30% -> ~0.76*D).
                    const float median_depth = estimateMedianSceneDepth(state.points, all_spatial);
                    if (median_depth > 1e-4f) {
                        ref_spacing = std::max(median_depth / 3.0f, 1e-4f);
                    } else {
                        const float covered_len =
                            computeCoveredPathLength(all_spatial, all_starts, path_len, std::max(0.05f * scene_radius, 1e-4f));
                        ref_spacing = std::max({0.18f * scene_radius, 0.02f * covered_len, 1e-5f});
                    }
                } else {
                    // Scale ref_spacing by 0.55 so target spacing lands comfortably below the 70% Auto overlap
                    // cutoff (~40%) while stationary pauses (~100%) still terminate immediately. Space the
                    // budget over ground covered, not distance travelled: spreading it over N laps of the same
                    // route would make every lap after the first look redundant and leave the budget unfilled.
                    const float budget = std::max<float>(float(desired_budget), 1.0f);
                    const float covered_len = computeCoveredPathLength(
                        all_spatial, all_starts, path_len, 1.5f * 0.55f * path_len / budget);
                    const float min_spacing_ratio = std::min(0.004f, 0.5f / budget);
                    ref_spacing = std::max({
                        0.55f * covered_len / budget,
                        scene_radius * min_spacing_ratio,
                        1e-5f,
                    });
                }
                const float overlap_reach =
                    auto_stop_overlap < 99.9f
                        ? 1.5f * ref_spacing *
                              std::sqrt(std::max(0.0f, 100.0f / std::max(auto_stop_overlap, 1.0f) - 1.0f)) * 1.05f
                        : 0.0f;
                const float cutoff_dist = std::max(6.0f * ref_spacing, overlap_reach);
                const float cutoff_dist_sq = cutoff_dist * cutoff_dist;

                std::vector<SpatialCameraSnapshot> cams;
                std::vector<float> base_bonus;
                cams.reserve(sharp_count);
                base_bonus.reserve(sharp_count);
                size_t seed = 0;
                float best_seed_score = -1.0f;
                for (size_t i = 0; i < sharp_count; ++i) {
                    const size_t ui = sharp_unit_indices[i];
                    const auto& u = units[ui];
                    cams.push_back(u.spatial);
                    const float norm_s =
                        (std::clamp(local_sharpness_ratio(ui), 0.0f, 1.5f) / 1.5f) * rs_calm_factor(ui);
                    const float kf_bonus = u.is_keyframe ? 0.15f : 0.0f;
                    base_bonus.push_back(6.0f * norm_s + kf_bonus);
                    const float seed_score = norm_s + (u.is_keyframe ? 0.02f : 0.0f);
                    if (seed_score > best_seed_score) {
                        best_seed_score = seed_score;
                        seed = i;
                    }
                }

                std::vector<uint8_t> chosen(sharp_count, 0);
                std::vector<float> max_ov(sharp_count, 0.0f);
                std::vector<size_t> budgeted;
                budgeted.reserve(desired_budget);

                if (sharp_count > 1024) {
                    // Spatial hash grid + lazy min-heap keeps live scrubbing < 15 ms on 20k+ frame captures.
                    using GridCell = core::camera_selection::CameraSelectionGridCell;
                    using GridHash = core::camera_selection::CameraSelectionGridCellHash;
                    const float cell_size = std::max(cutoff_dist, 1e-5f);
                    const auto cell_for = [cell_size](const glm::vec3& pt) {
                        return GridCell{
                            static_cast<int>(std::floor(pt.x / cell_size)),
                            static_cast<int>(std::floor(pt.y / cell_size)),
                            static_cast<int>(std::floor(pt.z / cell_size))};
                    };
                    std::unordered_map<GridCell, std::vector<size_t>, GridHash> grid;
                    grid.reserve(sharp_count);
                    for (size_t i = 0; i < sharp_count; ++i) {
                        if (cams[i].pose_valid)
                            grid[cell_for(cams[i].center)].push_back(i);
                        else
                            max_ov[i] = 100.0f;
                    }
                    struct HeapEntry {
                        float cost;
                        size_t idx;
                        bool operator>(const HeapEntry& o) const {
                            return cost != o.cost ? (cost > o.cost) : (idx > o.idx);
                        }
                    };
                    std::priority_queue<HeapEntry, std::vector<HeapEntry>, std::greater<HeapEntry>> heap;
                    for (size_t i = 0; i < sharp_count; ++i)
                        heap.push({max_ov[i] - base_bonus[i], i});

                    auto add_choice_fast = [&](size_t idx) {
                        chosen[idx] = 1;
                        budgeted.push_back(sharp_unit_indices[idx]);
                        const auto& ci = cams[idx];
                        if (!ci.pose_valid)
                            return;
                        const auto c0 = cell_for(ci.center);
                        for (int dx = -1; dx <= 1; ++dx)
                            for (int dy = -1; dy <= 1; ++dy)
                                for (int dz = -1; dz <= 1; ++dz) {
                                    const auto it = grid.find({c0.x + dx, c0.y + dy, c0.z + dz});
                                    if (it == grid.end())
                                        continue;
                                    for (const size_t j : it->second) {
                                        if (chosen[j])
                                            continue;
                                        const glm::vec3 d = cams[j].center - ci.center;
                                        if (glm::dot(d, d) > cutoff_dist_sq)
                                            continue;
                                        const float ov = core::camera_selection::camera_selection_overlap(cams[j], ci, ref_spacing);
                                        if (ov > max_ov[j]) {
                                            max_ov[j] = ov;
                                            heap.push({max_ov[j] - base_bonus[j], j});
                                        }
                                    }
                                }
                    };

                    add_choice_fast(seed);
                    size_t heap_iters = 0;
                    while (budgeted.size() < desired_budget && !heap.empty()) {
                        if ((++heap_iters & 255u) == 0u)
                            throwIfExportCancelled(stop);
                        const auto top = heap.top();
                        heap.pop();
                        const size_t j = top.idx;
                        if (chosen[j])
                            continue;
                        const float cur_cost = max_ov[j] - base_bonus[j];
                        if (top.cost + 1e-5f < cur_cost)
                            continue;
                        if (!explicit_target && budgeted.size() >= 2) {
                            // Since base_bonus >= 0, top.cost >= auto_stop_overlap guarantees every
                            // remaining entry also has max_ov >= auto_stop_overlap. Otherwise skip
                            // ineligible sharper frames so valid lower-overlap candidates are still visited.
                            if (top.cost >= auto_stop_overlap)
                                break;
                            if (max_ov[j] >= auto_stop_overlap)
                                continue;
                        }
                        add_choice_fast(j);
                    }
                } else {
                    auto add_choice = [&](size_t idx) {
                        chosen[idx] = 1;
                        budgeted.push_back(sharp_unit_indices[idx]);
                        const auto& ci = cams[idx];
                        if (!ci.pose_valid)
                            return;
                        for (size_t j = 0; j < sharp_count; ++j) {
                            if (chosen[j])
                                continue;
                            const auto& cj = cams[j];
                            if (!cj.pose_valid) {
                                max_ov[j] = 100.0f;
                                continue;
                            }
                            const glm::vec3 d = cj.center - ci.center;
                            const float d2 = glm::dot(d, d);
                            if (d2 > cutoff_dist_sq && max_ov[j] >= 6.0f)
                                continue;
                            const float ov = core::camera_selection::camera_selection_overlap(cj, ci, ref_spacing);
                            if (ov > max_ov[j])
                                max_ov[j] = ov;
                        }
                    };
                    add_choice(seed);
                    while (budgeted.size() < desired_budget) {
                        throwIfExportCancelled(stop);
                        size_t best_j = sharp_count;
                        float best_cost = std::numeric_limits<float>::infinity();
                        const bool enforce_overlap = !explicit_target && budgeted.size() >= 2;
                        for (size_t j = 0; j < sharp_count; ++j) {
                            if (chosen[j])
                                continue;
                            if (enforce_overlap && max_ov[j] >= auto_stop_overlap)
                                continue;
                            const float cost = max_ov[j] - base_bonus[j];
                            if (cost < best_cost) {
                                best_cost = cost;
                                best_j = j;
                            }
                        }
                        if (best_j == sharp_count)
                            break;
                        add_choice(best_j);
                    }
                }
                selected_unit_indices = std::move(budgeted);
            } else {
                // Non-spatial mode with target count: pick the sharpest frame in each temporal bin
                // (mirrors lsfm's sharpest-in-window sampling).
                if (sharp_count <= desired_budget) {
                    selected_unit_indices = sharp_unit_indices;
                } else {
                    selected_unit_indices.reserve(desired_budget);
                    for (size_t b = 0; b < desired_budget; ++b) {
                        const size_t lo = (b * sharp_count) / desired_budget;
                        const size_t hi = std::max(lo + 1, ((b + 1) * sharp_count) / desired_budget);
                        size_t best_idx = sharp_unit_indices[lo];
                        float best_s = units[best_idx].sharpness * rs_calm_factor(best_idx);
                        for (size_t k = lo + 1; k < hi && k < sharp_count; ++k) {
                            const size_t ui = sharp_unit_indices[k];
                            const float u_score = units[ui].sharpness * rs_calm_factor(ui);
                            if (u_score > best_s) {
                                best_s = u_score;
                                best_idx = ui;
                            }
                        }
                        selected_unit_indices.push_back(best_idx);
                    }
                }
            }
        } else if (options.spatial_select && sharp_count > 2) {
            std::vector<SpatialCameraSnapshot> sub_cams;
            sub_cams.reserve(sharp_count);
            for (const size_t ui : sharp_unit_indices)
                sub_cams.push_back(units[ui].spatial);

            std::vector<size_t> sharp_order(sharp_count);
            std::iota(sharp_order.begin(), sharp_order.end(), size_t{0});
            std::stable_sort(sharp_order.begin(), sharp_order.end(), [&](size_t a, size_t b) {
                const float sa = local_sharpness_ratio(sharp_unit_indices[a]) * rs_calm_factor(sharp_unit_indices[a]);
                const float sb = local_sharpness_ratio(sharp_unit_indices[b]) * rs_calm_factor(sharp_unit_indices[b]);
                return sa != sb ? (sa > sb) : (sharp_unit_indices[a] < sharp_unit_indices[b]);
            });

            const float overlap_pct = std::clamp(options.max_overlap_pct, 0.0f, 100.0f);
            auto picked_local = core::camera_selection::distinct_ordered(
                sub_cams, sharp_order, overlap_pct, [&stop] { return stop.stop_requested(); }, [](float) {});
            throwIfExportCancelled(stop);
            if (picked_local.size() < 2) {
                picked_local.clear();
                picked_local.push_back(sharp_order[0]);
                if (sharp_order.size() > 1)
                    picked_local.push_back(sharp_order[1]);
            }
            selected_unit_indices.reserve(picked_local.size());
            for (const size_t li : picked_local)
                selected_unit_indices.push_back(sharp_unit_indices[li]);
        } else {
            selected_unit_indices = sharp_unit_indices;
        }

        proposal.spatial_rejected =
            sharp_unit_indices.size() > selected_unit_indices.size()
                ? (sharp_unit_indices.size() - selected_unit_indices.size())
                : 0;
        std::sort(selected_unit_indices.begin(), selected_unit_indices.end());
        proposal.proposed_keyframes = selected_unit_indices.size();
        proposal.selected_camera_ids.reserve(selected_unit_indices.size() * (group_rig_pairs ? 2 : 1));
        for (const size_t ui : selected_unit_indices) {
            count_clip(units[ui]);
            for (const auto* s : units[ui].samples)
                proposal.selected_camera_ids.push_back(s->id);
        }
        return proposal;
    }

    void attachSparseObservations(ColmapImage& img,
                                  const CameraSample& sample,
                                  const Snapshot& state,
                                  const int sensor_width,
                                  const int sensor_height) {
        if (!sample.sparse_observations || sample.sparse_observations->observations.empty() ||
            sensor_width <= 0 || sensor_height <= 0)
            return;
        const auto& src = *sample.sparse_observations;
        const int obs_w =
            src.width > 0 ? src.width : (sample.image_width > 0 ? sample.image_width : state.image_width);
        const int obs_h =
            src.height > 0 ? src.height : (sample.image_height > 0 ? sample.image_height : state.image_height);
        if (obs_w <= 0 || obs_h <= 0)
            return;
        const double sx = double(sensor_width) / double(obs_w);
        const double sy = double(sensor_height) / double(obs_h);
        img.source_points2D.reserve(src.observations.size());
        for (const auto& obs : src.observations) {
            if (obs.landmark_id == 0 || !std::isfinite(obs.x) || !std::isfinite(obs.y))
                continue;
            // Convert 0-indexed pixel-center coordinate to COLMAP corner-based pixel coordinate.
            double x = (obs.x + 0.5) * sx;
            double y = (obs.y + 0.5) * sy;
            int rw = sensor_width;
            int rh = sensor_height;
            for (int turn = 0; turn < img.rotate_cw_turns; ++turn) {
                const double old_x = x;
                x = double(rh) - y;
                y = old_x;
                std::swap(rw, rh);
            }
            if (!std::isfinite(x) || !std::isfinite(y) ||
                x < 0.0 || y < 0.0 || x > double(rw) || y > double(rh))
                continue;
            img.source_points2D.push_back(io::ColmapBinaryPoint2D{
                .x = x,
                .y = y,
                .point3D_id = obs.landmark_id,
            });
        }
    }

    bool projectColmapCameraPoint(const io::ColmapBinaryCameraRecord& cam,
                                  const glm::dvec3& pc,
                                  double& out_x,
                                  double& out_y) {
        if (!vectorFinite(pc))
            return false;
        const auto& p = cam.params;
        const int m = cam.model_id;
        if (m == 5 || m == 8 || m == 9 || m == 10) {
            const double r2 = pc.x * pc.x + pc.y * pc.y;
            const double n2 = r2 + pc.z * pc.z;
            if (!(n2 > 1e-12))
                return false;
            const double r = std::sqrt(r2);
            const double theta = std::atan2(r, pc.z);
            const double t2 = theta * theta;
            const double t4 = t2 * t2;
            const double t6 = t4 * t2;
            const double t8 = t4 * t4;
            if (m == 5 && p.size() >= 8) {
                const double td = theta * (1.0 + p[4] * t2 + p[5] * t4 + p[6] * t6 + p[7] * t8);
                const double s = r > 1e-10 ? (td / r) : 1.0 / std::max(1e-10, pc.z);
                out_x = p[0] * (s * pc.x) + p[2];
                out_y = p[1] * (s * pc.y) + p[3];
                return std::isfinite(out_x) && std::isfinite(out_y);
            }
            if (m == 8 && p.size() >= 4) {
                const double td = theta * (1.0 + p[3] * t2);
                const double s = r > 1e-10 ? (td / r) : 1.0 / std::max(1e-10, pc.z);
                out_x = p[0] * (s * pc.x) + p[1];
                out_y = p[0] * (s * pc.y) + p[2];
                return std::isfinite(out_x) && std::isfinite(out_y);
            }
            if (m == 9 && p.size() >= 5) {
                const double td = theta * (1.0 + p[3] * t2 + p[4] * t4);
                const double s = r > 1e-10 ? (td / r) : 1.0 / std::max(1e-10, pc.z);
                out_x = p[0] * (s * pc.x) + p[1];
                out_y = p[0] * (s * pc.y) + p[2];
                return std::isfinite(out_x) && std::isfinite(out_y);
            }
            if (m == 10 && p.size() >= 12) {
                const double s = r > 1e-10 ? (theta / r) : 1.0 / std::max(1e-10, pc.z);
                const double ux = s * pc.x;
                const double uy = s * pc.y;
                const double u2 = ux * ux + uy * uy;
                const double u4 = u2 * u2;
                const double u6 = u4 * u2;
                const double u8 = u4 * u4;
                const double rad = 1.0 + p[4] * u2 + p[5] * u4 + p[8] * u6 + p[9] * u8;
                const double dx = ux * rad + 2.0 * p[6] * ux * uy + p[7] * (u2 + 2.0 * ux * ux) + p[10] * u2;
                const double dy = uy * rad + p[6] * (u2 + 2.0 * uy * uy) + 2.0 * p[7] * ux * uy + p[11] * u2;
                out_x = p[0] * dx + p[2];
                out_y = p[1] * dy + p[3];
                return std::isfinite(out_x) && std::isfinite(out_y);
            }
            return false;
        }
        if (!(pc.z > 1e-8))
            return false;
        const double ux = pc.x / pc.z;
        const double uy = pc.y / pc.z;
        const double r2 = ux * ux + uy * uy;
        if (m == 0 && p.size() >= 3) {
            out_x = p[0] * ux + p[1];
            out_y = p[0] * uy + p[2];
            return std::isfinite(out_x) && std::isfinite(out_y);
        }
        if (m == 1 && p.size() >= 4) {
            out_x = p[0] * ux + p[2];
            out_y = p[1] * uy + p[3];
            return std::isfinite(out_x) && std::isfinite(out_y);
        }
        if (m == 2 && p.size() >= 4) {
            const double rad = 1.0 + p[3] * r2;
            out_x = p[0] * ux * rad + p[1];
            out_y = p[0] * uy * rad + p[2];
            return std::isfinite(out_x) && std::isfinite(out_y);
        }
        if (m == 3 && p.size() >= 5) {
            const double rad = 1.0 + p[3] * r2 + p[4] * r2 * r2;
            out_x = p[0] * ux * rad + p[1];
            out_y = p[0] * uy * rad + p[2];
            return std::isfinite(out_x) && std::isfinite(out_y);
        }
        if (m == 4 && p.size() >= 8) {
            const double rad = 1.0 + p[4] * r2 + p[5] * r2 * r2;
            const double dx = ux * rad + 2.0 * p[6] * ux * uy + p[7] * (r2 + 2.0 * ux * ux);
            const double dy = uy * rad + p[6] * (r2 + 2.0 * uy * uy) + 2.0 * p[7] * ux * uy;
            out_x = p[0] * dx + p[2];
            out_y = p[1] * dy + p[3];
            return std::isfinite(out_x) && std::isfinite(out_y);
        }
        if (m == 6 && p.size() >= 12) {
            const double r4 = r2 * r2;
            const double r6 = r4 * r2;
            const double num = 1.0 + p[4] * r2 + p[5] * r4 + p[8] * r6;
            const double den = 1.0 + p[9] * r2 + p[10] * r4 + p[11] * r6;
            if (std::abs(den) < 1e-8)
                return false;
            const double rad = num / den;
            const double dx = ux * rad + 2.0 * p[6] * ux * uy + p[7] * (r2 + 2.0 * ux * ux);
            const double dy = uy * rad + p[6] * (r2 + 2.0 * uy * uy) + 2.0 * p[7] * ux * uy;
            out_x = p[0] * dx + p[2];
            out_y = p[1] * dy + p[3];
            return std::isfinite(out_x) && std::isfinite(out_y);
        }
        return false;
    }

    // Inverts a COLMAP camera projection to recover the measured viewing ray from an actual
    // measured 2D pixel coordinate (p2d.x, p2d.y). Used to transform real measured observations
    // into undistorted export domains WITHOUT ever reprojecting the 3D landmark itself.
    bool unprojectColmapCameraPixel(const io::ColmapBinaryCameraRecord& cam,
                                    const double target_x,
                                    const double target_y,
                                    glm::dvec3& out_ray) {
        if (!std::isfinite(target_x) || !std::isfinite(target_y))
            return false;
        const auto& p = cam.params;
        const int m = cam.model_id;
        const bool is_fisheye = (m == 5 || m == 8 || m == 9 || m == 10);
        double fx = 0.0, fy = 0.0, cx = 0.0, cy = 0.0;
        if (m == 0 || m == 2 || m == 3 || m == 8 || m == 9) {
            if (p.size() < 3)
                return false;
            fx = fy = p[0];
            cx = p[1];
            cy = p[2];
        } else {
            if (p.size() < 4)
                return false;
            fx = p[0];
            fy = p[1];
            cx = p[2];
            cy = p[3];
        }
        if (!(fx > 1e-6) || !(fy > 1e-6))
            return false;

        double u = (target_x - cx) / fx;
        double v = (target_y - cy) / fy;
        if (m == 0 || m == 1) {
            out_ray = glm::normalize(glm::dvec3(u, v, 1.0));
            return true;
        }

        auto eval_ray = [&](const double a, const double b) -> glm::dvec3 {
            if (is_fisheye) {
                const double th = std::hypot(a, b);
                if (th < 1e-10)
                    return glm::dvec3(a, b, 1.0);
                const double s = std::sin(th) / th;
                return glm::dvec3(a * s, b * s, std::cos(th));
            }
            return glm::dvec3(a, b, 1.0);
        };

        if (is_fisheye) {
            const double r = std::hypot(u, v);
            if (r > 1.55) {
                const double scale = 1.55 / r;
                u *= scale;
                v *= scale;
            }
        }

        constexpr double kEps = 1e-6;
        for (int iter = 0; iter < 16; ++iter) {
            double px = 0.0, py = 0.0;
            if (!projectColmapCameraPoint(cam, eval_ray(u, v), px, py))
                return false;
            const double rx = px - target_x;
            const double ry = py - target_y;
            if (rx * rx + ry * ry < 1e-12)
                break;
            double px_du = 0.0, py_du = 0.0, px_dv = 0.0, py_dv = 0.0;
            if (!projectColmapCameraPoint(cam, eval_ray(u + kEps, v), px_du, py_du) ||
                !projectColmapCameraPoint(cam, eval_ray(u, v + kEps), px_dv, py_dv))
                return false;
            const double j00 = (px_du - px) / kEps;
            const double j10 = (py_du - py) / kEps;
            const double j01 = (px_dv - px) / kEps;
            const double j11 = (py_dv - py) / kEps;
            const double det = j00 * j11 - j01 * j10;
            if (!std::isfinite(det) || std::abs(det) < 1e-12)
                return false;
            const double du = -(j11 * rx - j01 * ry) / det;
            const double dv = -(-j10 * rx + j00 * ry) / det;
            if (!std::isfinite(du) || !std::isfinite(dv))
                return false;
            const double step_norm = std::hypot(du, dv);
            const double clamp_scale = step_norm > 0.25 ? (0.25 / step_norm) : 1.0;
            u += du * clamp_scale;
            v += dv * clamp_scale;
            if (is_fisheye) {
                const double th = std::hypot(u, v);
                if (th > 2.2)
                    return false;
            }
        }

        const glm::dvec3 ray = eval_ray(u, v);
        double chk_x = 0.0, chk_y = 0.0;
        if (!projectColmapCameraPoint(cam, ray, chk_x, chk_y))
            return false;
        if (std::hypot(chk_x - target_x, chk_y - target_y) > 1e-2)
            return false;
        out_ray = glm::normalize(ray);
        return vectorFinite(out_ray);
    }

    void populateBidirectionalColmapTracks(
        const std::vector<io::ColmapBinaryCameraRecord>& cameras,
        const std::vector<ColmapImage>& source_images,
        std::vector<io::ColmapBinaryImageRecord>& image_records,
        std::vector<ColmapPoint3D>& exported_points,
        const std::vector<uint8_t>& undistorted_flags = {},
        const std::vector<io::ColmapBinaryCameraRecord>* pre_undistort_cameras = nullptr,
        const double rolling_shutter_readout_s = 0.0) {
        if (source_images.size() != image_records.size() || exported_points.empty())
            return;
        std::unordered_map<uint64_t, size_t> landmark_to_idx;
        landmark_to_idx.reserve(exported_points.size());
        for (size_t i = 0; i < exported_points.size(); ++i) {
            exported_points[i].track.clear();
            exported_points[i].error = 0.0;
            if (exported_points[i].source_landmark_id != 0)
                landmark_to_idx.try_emplace(exported_points[i].source_landmark_id, i);
        }
        if (landmark_to_idx.empty())
            return;

        std::unordered_map<uint32_t, const io::ColmapBinaryCameraRecord*> cam_by_id;
        cam_by_id.reserve(cameras.size());
        for (const auto& c : cameras)
            cam_by_id.emplace(c.camera_id, &c);
        std::unordered_map<uint32_t, const io::ColmapBinaryCameraRecord*> src_cam_by_id;
        if (pre_undistort_cameras) {
            src_cam_by_id.reserve(pre_undistort_cameras->size());
            for (const auto& c : *pre_undistort_cameras)
                src_cam_by_id.emplace(c.camera_id, &c);
        }

        constexpr double kMaxExportObsReprojPx = 12.0;
        std::vector<double> err_sum(exported_points.size(), 0.0);
        std::vector<size_t> err_cnt(exported_points.size(), 0);
        size_t total_obs = 0;
        size_t rejected_obs = 0;
        size_t images_with_obs = 0;
        struct BestObs {
            size_t order = 0;
            double u = 0.0;
            double v = 0.0;
            double reproj = std::numeric_limits<double>::infinity();
        };
        std::unordered_map<size_t, BestObs> best_in_image;
        std::vector<std::pair<size_t, BestObs>> accepted_in_image;

        for (size_t i = 0; i < source_images.size(); ++i) {
            auto& img_rec = image_records[i];
            img_rec.points2D.clear();
            const auto& src_obs = source_images[i].source_points2D;
            if (src_obs.empty())
                continue;
            const auto cit = cam_by_id.find(img_rec.camera_id);
            const io::ColmapBinaryCameraRecord* cam = cit != cam_by_id.end() ? cit->second : nullptr;
            if (!cam || cam->width == 0 || cam->height == 0)
                continue;
            const auto scit = src_cam_by_id.find(img_rec.camera_id);
            const io::ColmapBinaryCameraRecord* src_cam = scit != src_cam_by_id.end() ? scit->second : nullptr;
            const bool is_undistorted = i < undistorted_flags.size() && undistorted_flags[i] != 0;
            const glm::dquat q(img_rec.qvec[0], img_rec.qvec[1], img_rec.qvec[2], img_rec.qvec[3]);
            const glm::dmat3 R_w2c = glm::mat3_cast(q);
            const glm::dvec3 t_w2c(img_rec.tvec[0], img_rec.tvec[1], img_rec.tvec[2]);
            const glm::dvec3 c0 = -(glm::transpose(R_w2c) * t_w2c);
            const io::ColmapBinaryCameraRecord* timing_cam = is_undistorted ? src_cam : cam;
            const bool eval_rs =
                timing_cam != nullptr && timing_cam->width > 0 && timing_cam->height > 0 &&
                std::isfinite(rolling_shutter_readout_s) && std::abs(rolling_shutter_readout_s) > 1e-6 &&
                (source_images[i].has_omega_camera || source_images[i].has_velocity_camera);
            const auto rs_fraction =
                eval_rs ? rollingShutterFraction(rolling_shutter_readout_s, source_images[i].rotate_cw_turns)
                        : std::array<double, 2>{0.0, 0.0};
            const glm::dvec3 rs_omega_c =
                (eval_rs && source_images[i].has_omega_camera && vectorFinite(source_images[i].omega_camera))
                    ? source_images[i].omega_camera
                    : glm::dvec3(0.0);
            const glm::dvec3 rs_vel_w =
                (eval_rs && source_images[i].has_velocity_camera && vectorFinite(source_images[i].velocity_camera))
                    ? (glm::transpose(R_w2c) * source_images[i].velocity_camera)
                    : glm::dvec3(0.0);

            best_in_image.clear();
            best_in_image.reserve(src_obs.size());
            for (size_t oi = 0; oi < src_obs.size(); ++oi) {
                const auto& p2d = src_obs[oi];
                const auto pit = landmark_to_idx.find(p2d.point3D_id);
                if (pit == landmark_to_idx.end())
                    continue;
                const size_t pt_idx = pit->second;

                double u = p2d.x;
                double v = p2d.y;
                if (is_undistorted) {
                    // Transform the ACTUAL MEASURED distorted 2D pixel through the source lens inverse
                    // into the exported undistorted camera domain — NEVER reproject the 3D landmark!
                    if (!src_cam) {
                        ++rejected_obs;
                        continue;
                    }
                    glm::dvec3 measured_ray(0.0);
                    if (!unprojectColmapCameraPixel(*src_cam, p2d.x, p2d.y, measured_ray) ||
                        !(measured_ray.z > 1e-6)) {
                        ++rejected_obs;
                        continue;
                    }
                    double undist_x = 0.0, undist_y = 0.0;
                    if (!projectColmapCameraPoint(*cam, measured_ray, undist_x, undist_y)) {
                        ++rejected_obs;
                        continue;
                    }
                    u = undist_x;
                    v = undist_y;
                }
                if (!std::isfinite(u) || !std::isfinite(v) ||
                    u < 0.0 || v < 0.0 || u >= double(cam->width) || v >= double(cam->height)) {
                    ++rejected_obs;
                    continue;
                }
                const auto& pt = exported_points[pt_idx];
                const glm::dvec3 pw(pt.xyz[0], pt.xyz[1], pt.xyz[2]);
                glm::dvec3 pc;
                if (eval_rs) {
                    // Always evaluate row capture time from the original distorted sensor pixel
                    // (p2d.x, p2d.y) in source sensor dimensions, even when exporting undistorted views (Astra P1.20).
                    const double dt = rs_fraction[0] * (p2d.x / double(timing_cam->width) - 0.5) +
                                      rs_fraction[1] * (p2d.y / double(timing_cam->height) - 0.5);
                    const glm::dmat3 R_rs = expSO3Glm(-rs_omega_c * dt) * R_w2c;
                    const glm::dvec3 C_rs = c0 + rs_vel_w * dt;
                    pc = R_rs * (pw - C_rs);
                } else {
                    pc = R_w2c * pw + t_w2c;
                }
                double proj_x = 0.0, proj_y = 0.0;
                const bool projected = projectColmapCameraPoint(*cam, pc, proj_x, proj_y);
                if (!projected) {
                    ++rejected_obs;
                    continue;
                }
                const double reproj = std::hypot(u - proj_x, v - proj_y);
                if (!std::isfinite(reproj) || reproj > kMaxExportObsReprojPx) {
                    ++rejected_obs;
                    continue;
                }
                auto [it, inserted] = best_in_image.emplace(pt_idx, BestObs{oi, u, v, reproj});
                if (!inserted && reproj < it->second.reproj) {
                    it->second = BestObs{oi, u, v, reproj};
                }
            }
            if (best_in_image.empty())
                continue;
            accepted_in_image.clear();
            accepted_in_image.reserve(best_in_image.size());
            for (const auto& entry : best_in_image)
                accepted_in_image.push_back(entry);
            std::sort(accepted_in_image.begin(), accepted_in_image.end(),
                      [](const auto& a, const auto& b) { return a.second.order < b.second.order; });
            img_rec.points2D.reserve(accepted_in_image.size());
            for (const auto& [pt_idx, obs] : accepted_in_image) {
                const auto& pt = exported_points[pt_idx];
                const uint32_t point2D_idx = static_cast<uint32_t>(img_rec.points2D.size());
                img_rec.points2D.push_back(io::ColmapBinaryPoint2D{
                    .x = obs.u,
                    .y = obs.v,
                    .point3D_id = pt.id,
                });
                exported_points[pt_idx].track.push_back(io::ColmapBinaryTrackElement{
                    .image_id = img_rec.image_id,
                    .point2D_idx = point2D_idx,
                });
                err_sum[pt_idx] += obs.reproj;
                ++err_cnt[pt_idx];
                ++total_obs;
            }
            if (!img_rec.points2D.empty())
                ++images_with_obs;
        }

        size_t tracked_sparse = 0;
        size_t untracked_sparse = 0;
        size_t dense_points = 0;
        for (size_t i = 0; i < exported_points.size(); ++i) {
            if (exported_points[i].source_landmark_id != 0) {
                if (!exported_points[i].track.empty())
                    ++tracked_sparse;
                else
                    ++untracked_sparse;
            } else {
                ++dense_points;
            }
            if (err_cnt[i] > 0)
                exported_points[i].error = err_sum[i] / double(err_cnt[i]);
        }
        if (total_obs > 0 || rejected_obs > 0) {
            LOG_INFO("COLMAP export: populated {} valid bidirectional 2D observations across {} images "
                     "({} tracked sparse, {} untracked sparse, {} dense, {} rejected invalid/outlier obs)",
                     total_obs, images_with_obs, tracked_sparse, untracked_sparse, dense_points, rejected_obs);
        }
    }

    static io::ColmapBinaryImageRecord sparseImageRecord(const ColmapImage& image, const uint32_t camera_id) {
        return {.image_id = image.id, .camera_id = camera_id, .qvec = image.qvec, .tvec = image.tvec, .name = image.name};
    }

    static void writeSparseModel(const std::filesystem::path& sparse_dir,
                                 const std::vector<io::ColmapBinaryCameraRecord>& cameras,
                                 const std::vector<io::ColmapBinaryImageRecord>& images,
                                 const std::vector<ColmapPoint3D>& points, const bool binary,
                                 const bool has_normals, const bool has_reflectivity,
                                 const std::stop_token& stop = {}) {
        throwIfExportCancelled(stop);
        lfs::core::native_fs::create_directories(sparse_dir);
        const auto point_at = [&](const size_t index) {
            if ((index & 2047u) == 0u)
                throwIfExportCancelled(stop);
            const auto& pt = points[index];
            return io::ColmapBinaryPoint3DRecord{
                .point3D_id = pt.id,
                .xyz = pt.xyz,
                .rgb = pt.rgb,
                .error = pt.error,
                .track = pt.track,
            };
        };
        if (binary) {
            throwIfExportCancelled(stop);
            if (const auto res = io::write_colmap_cameras_binary(sparse_dir / "cameras.bin", cameras); !res)
                throw std::runtime_error(res.error().format());
            throwIfExportCancelled(stop);
            if (const auto res = io::write_colmap_images_binary(sparse_dir / "images.bin", images); !res)
                throw std::runtime_error(res.error().format());
            throwIfExportCancelled(stop);
            if (const auto res = io::write_colmap_points3D_binary(sparse_dir / "points3D.bin", points.size(), point_at); !res)
                throw std::runtime_error(res.error().format());
        } else {
            throwIfExportCancelled(stop);
            io::write_colmap_sparse_text(sparse_dir, cameras, images, points.size(), point_at);
        }

        throwIfExportCancelled(stop);
        if (!points.empty() && (has_normals || has_reflectivity)) {
            savePointCloudPly(sparse_dir / "points3D.ply", points, has_normals,
                              has_reflectivity, stop);
        }
    }

    static void validateExportDestination(
        const Snapshot& state,
        const std::filesystem::path& output_dir,
        const bool reject_root_redirect,
        const std::span<const std::filesystem::path> extra_protected_sources = {},
        const std::stop_token& stop = {}) {
        throwIfExportCancelled(stop);
        if (output_dir.empty())
            throw std::invalid_argument("COLMAP export output directory is empty");
        const auto absolute = [](const std::filesystem::path& path) {
            std::error_code error;
            auto result = lfs::core::native_fs::display_path(
                std::filesystem::absolute(lfs::core::native_fs::native_path(path), error));
            if (error)
                throw std::filesystem::filesystem_error("Cannot resolve export path", path, error);
            return result;
        };
        auto root = absolute(output_dir).lexically_normal();
        while (root.has_relative_path() && root.filename().empty())
            root = root.parent_path();
        const auto reject_redirect = [](const std::filesystem::path& path) {
#ifdef _WIN32
            const auto native = lfs::core::native_fs::native_path(path);
            const auto attributes = GetFileAttributesW(native.c_str());
            bool redirected = false;
            if (attributes == INVALID_FILE_ATTRIBUTES) {
                const DWORD err = GetLastError();
                if (err != ERROR_FILE_NOT_FOUND && err != ERROR_PATH_NOT_FOUND)
                    throw std::filesystem::filesystem_error(
                        "Cannot inspect export path", path, std::error_code(static_cast<int>(err), std::system_category()));
            } else if (attributes & FILE_ATTRIBUTE_REPARSE_POINT) {
                WIN32_FIND_DATAW entry{};
                const auto search = FindFirstFileW(native.c_str(), &entry);
                if (search == INVALID_HANDLE_VALUE)
                    throw std::filesystem::filesystem_error(
                        "Cannot inspect export path", path, std::error_code(GetLastError(), std::system_category()));
                FindClose(search);
                // Cloud placeholders use reparse tags too, but do not redirect this name.
                redirected = IsReparseTagNameSurrogate(entry.dwReserved0);
            }
#else
            std::error_code error;
            const bool redirected = lfs::core::native_fs::is_symlink(path, error);
            if (error && error != std::errc::no_such_file_or_directory && error != std::errc::not_a_directory)
                throw std::filesystem::filesystem_error("Cannot inspect export path", path, error);
#endif
            if (redirected)
                throw std::runtime_error(LOCF("capture.export_redirected_destination", core::path_to_utf8(path)));
        };
        if (reject_root_redirect)
            reject_redirect(root);
        const std::array targets{root / "images", root / "masks", root / "camera_masks", root / "sparse"};
        std::array<std::filesystem::path, targets.size()> resolved_targets;
        for (size_t i = 0; i < targets.size(); ++i) {
            reject_redirect(targets[i]);
            resolved_targets[i] = lfs::core::native_fs::weakly_canonical(targets[i]);
        }
        reject_redirect(root / "sparse" / "0");
        std::unordered_set<std::filesystem::path> checked;
        const auto check = [&](const std::filesystem::path& source) {
            if (source.empty() || !checked.insert(source).second)
                return;
            auto absolute_source = absolute(source);
            auto logical_source = absolute_source.lexically_normal();
            while (logical_source.has_relative_path() && logical_source.filename().empty())
                logical_source = logical_source.parent_path();
            const auto resolved_source = lfs::core::native_fs::weakly_canonical(logical_source);
            std::error_code dir_ec;
            const bool source_is_dir = lfs::core::native_fs::is_directory(resolved_source, dir_ec) && !dir_ec;
            for (size_t i = 0; i < targets.size(); ++i) {
                const auto logical_target = targets[i].lexically_normal();
                const bool overlaps =
                    isPathInsideOrEqual(logical_source, logical_target) ||
                    isPathInsideOrEqual(resolved_source, resolved_targets[i]) ||
                    (source_is_dir &&
                     (isPathInsideOrEqual(logical_target, logical_source) ||
                      isPathInsideOrEqual(resolved_targets[i], resolved_source)));
                if (overlaps) {
                    throw std::runtime_error(std::format(
                        "Refusing to export COLMAP dataset into '{}': output directory overlaps input/staged file '{}'",
                        core::path_to_utf8(output_dir), core::path_to_utf8(source)));
                }
            }
        };
        const auto check_samples = [&](const auto& samples) {
            size_t count = 0;
            for (const auto& sample : samples) {
                if ((++count & 255u) == 0u)
                    throwIfExportCancelled(stop);
                check(sample.source_image_path);
                check(sample.source_mask_path);
                check(sample.source_video_path);
                check(sample.image_path);
            }
        };
        check(state.source_video_path);
        for (const auto& source : state.source_video_paths)
            check(source);
        for (const auto& source : extra_protected_sources)
            check(source);
        check_samples(state.displayCameras());
        check_samples(depthCameraSamples(state));
        check_samples(state.tracked_rig_cameras);
        check_samples(state.trajectory);
        if (state.trajectory_history) {
            for (const auto& pose : *state.trajectory_history) {
                check(pose.source_image_path);
                check(pose.source_mask_path);
            }
        }
    }

    void validateDatasetExportDestination(const Snapshot& state,
                                          const std::filesystem::path& output_dir,
                                          const std::span<const std::filesystem::path> extra_protected_sources) {
        validateExportDestination(state, output_dir, true, extra_protected_sources);
    }

    namespace {
        [[nodiscard]] bool videoColorDiffersFromTracking(
            const Snapshot& state, const ColmapImage& image,
            const io::video::VideoColorOptions& requested_color,
            const bool has_explicit_override) {
            if (image.source_video_path.empty() || !has_explicit_override)
                return false;
            const auto requested = requested_color.forPath(image.source_video_path);
            if (state.resolved_video_colors) {
                if (const auto tracking_resolved =
                        state.resolved_video_colors->find(image.source_video_path, image.video_stream_index);
                    tracking_resolved && tracking_resolved->settled()) {
                    const auto requested_resolved =
                        io::video::resolveVideoColor(requested, tracking_resolved->source());
                    return requested_resolved.fingerprint != tracking_resolved->fingerprint;
                }
            }
            return !(requested.mode == io::video::VideoColorMode::Original &&
                     state.tracking_color.forPath(image.source_video_path).mode == io::video::VideoColorMode::Original);
        }

        [[nodiscard]] bool panoramaColorDiffersFromTracking(
            const Snapshot& state,
            const io::video::VideoColorOptions& requested_color) {
            const std::filesystem::path panorama_source =
                !state.source_video_path.empty()
                    ? state.source_video_path
                    : (!state.source_video_paths.empty() ? state.source_video_paths.front()
                                                         : std::filesystem::path{});
            const auto requested_options = requested_color.forPath(panorama_source);
            const bool both_original =
                requested_options.mode == io::video::VideoColorMode::Original &&
                state.tracking_color.forPath(panorama_source).mode == io::video::VideoColorMode::Original;
            if (state.resolved_video_colors && !panorama_source.empty()) {
                if (const auto tracked = state.resolved_video_colors->find(panorama_source, -1)) {
                    const auto requested =
                        io::video::resolveVideoColor(requested_options, tracked->source());
                    return requested.fingerprint != tracked->fingerprint;
                }
                const auto normalized = io::video::normalizeVideoColorPath(panorama_source);
                bool matched_any = false;
                for (const auto& [key, tracked] : state.resolved_video_colors->entries()) {
                    if (key.path != normalized)
                        continue;
                    if (!tracked.settled())
                        return !both_original;
                    matched_any = true;
                    const auto requested =
                        io::video::resolveVideoColor(requested_options, tracked.source());
                    if (requested.fingerprint != tracked.fingerprint)
                        return true;
                }
                if (matched_any)
                    return false;
            }
            return !both_original;
        }

        [[nodiscard]] std::shared_ptr<const io::video::VideoStreamColorTable> buildExportResolvedColorTable(
            const Snapshot& state,
            const io::video::VideoColorOptions& requested_color,
            const bool has_explicit_override) {
            if (!state.resolved_video_colors)
                return nullptr;
            if (!has_explicit_override)
                return state.resolved_video_colors;
            std::map<io::video::VideoColorStreamKey, io::video::ResolvedVideoColor> entries;
            for (const auto& [key, tracked] : state.resolved_video_colors->entries()) {
                if (key.stream_index < 0)
                    continue;
                entries.emplace(key, io::video::resolveVideoColor(requested_color.forPath(key.path), tracked.source()));
            }
            return std::make_shared<const io::video::VideoStreamColorTable>(
                io::video::VideoStreamColorTable::fromResolved(entries));
        }
    } // namespace

    void exportColmapDataset(const Snapshot& state,
                             const std::filesystem::path& output_dir,
                             const size_t max_points,
                             const DatasetFrameSelectionOptions& frame_selection,
                             std::unordered_map<uint32_t, float>* sharpness_cache,
                             const DatasetExportOptions& options,
                             std::vector<core::param::CameraMaskSpec>* out_camera_masks) {
        const std::stop_token& stop = options.stop;
        throwIfExportCancelled(stop);
        ExportOperatorMasks operator_masks(state, frame_selection, stop);
        const DatasetPlacement placement(options.output_transform);
        const auto report = [&](DatasetExportPhase phase, size_t done = 0, size_t total = 0) {
            if (options.progress && !stop.stop_requested())
                options.progress(phase, done, total);
        };
        const bool has_explicit_color_override = options.color.has_value();
        const io::video::VideoColorOptions requested_color = options.color.value_or(state.tracking_color);
        io::video::validateVideoColorOptions(requested_color);
        const auto export_resolved_colors =
            buildExportResolvedColorTable(state, requested_color, has_explicit_color_override);
        report(DatasetExportPhase::Preparing);

        if (output_dir.empty())
            throw std::invalid_argument("COLMAP export output directory is empty");

        const auto file_exists = [](const std::filesystem::path& p) {
            if (p.empty())
                return false;
            std::error_code ec;
            return lfs::core::native_fs::is_regular_file(p, ec);
        };
        std::unordered_map<std::string, bool> file_exists_cache;
        const auto file_exists_cached = [&](const std::filesystem::path& p) -> bool {
            if (p.empty())
                return false;
            const std::string key = core::path_to_utf8(p);
            if (const auto it = file_exists_cache.find(key); it != file_exists_cache.end())
                return it->second;
            const bool exists = file_exists(p);
            file_exists_cache.emplace(key, exists);
            return exists;
        };
        const bool multi_video = hasMultipleSourceVideos(state);
        const auto candidate_storage = buildExportCandidatePool(state, frame_selection);
        auto candidates = collectEligibleExportSamples(state, candidate_storage, /*require_panorama_faces=*/true);
        if (state.lens_count == 2 && candidates.empty()) {
            throw std::runtime_error(
                "Dual-lens COLMAP export requires calibrated lens views; run SLAM reconstruction first");
        }
        if (frame_selection.enabled && candidates.size() > 2) {
            const auto proposal = proposeDatasetKeyframes(state, frame_selection, sharpness_cache, options.progress, stop);
            std::unordered_set<uint32_t> keep_ids(
                proposal.selected_camera_ids.begin(), proposal.selected_camera_ids.end());
            std::vector<const CameraSample*> filtered;
            filtered.reserve(proposal.selected_camera_ids.size());
            for (const auto* s : candidates) {
                if (keep_ids.contains(s->id))
                    filtered.push_back(s);
            }
            if (filtered.size() >= 2) {
                LOG_INFO("COLMAP export: frame selection kept {} / {} frames (auto_target={}, {} blurry, {} spatially redundant skipped; median sharpness {:.2f})",
                         proposal.proposed_keyframes, proposal.total_keyframes, proposal.auto_target_frames,
                         proposal.blurry_rejected, proposal.spatial_rejected, proposal.median_sharpness);
                candidates = std::move(filtered);
            }
        }

        const glm::dmat3 R_align = state.outputAlignment();
        std::map<ColmapCameraKey, uint32_t> camera_ids;
        std::vector<io::ColmapBinaryCameraRecord> cameras;
        std::vector<ColmapImage> images;
        std::unordered_set<std::string> seen_names;
        images.reserve(candidates.size());

        for (const auto* sample : candidates) {
            if (!matrixFinite(sample->rotation) || !vectorFinite(sample->center))
                continue;

            const auto resolved_video = resolveSampleVideo(state, *sample);
            const std::filesystem::path& sample_video_path = resolved_video.path;
            const bool sample_have_video = file_exists_cached(sample_video_path);
            int width = 0;
            int height = 0;
            int sensor_width = 0;
            int sensor_height = 0;
            const int sample_disp_rot =
                sample->source_display_rotation >= 0 ? sample->source_display_rotation : state.display_rotation;
            const int sample_cw_turns =
                (!sample->depth_rectified && state.lens_count != 2) ? normalizedClockwiseTurns(sample_disp_rot) : 0;
            ColmapCameraKey key;
            if (sample->colmap_model_id > 0 && !sample->colmap_params.empty() &&
                sample->colmap_width > 0 && sample->colmap_height > 0) {
                width = sensor_width = sample->colmap_width;
                height = sensor_height = sample->colmap_height;
                key.model_id = sample->colmap_model_id;
                key.params = sample->colmap_params;
                if (sample_cw_turns > 0) {
                    const bool single_focal =
                        key.model_id == 0 || key.model_id == 2 || key.model_id == 3 ||
                        key.model_id == 8 || key.model_id == 9;
                    const bool dual_focal =
                        key.model_id == 1 || key.model_id == 4 || key.model_id == 5 ||
                        key.model_id == 6 || key.model_id == 7 || key.model_id == 10;
                    const bool has_tangential_67 =
                        (key.model_id == 4 || key.model_id == 6 || key.model_id == 10) && key.params.size() >= 8;
                    if (single_focal && key.params.size() >= 3) {
                        for (int turn = 0; turn < sample_cw_turns; ++turn) {
                            const double old_cx = key.params[1];
                            key.params[1] = double(height) - key.params[2];
                            key.params[2] = old_cx;
                            std::swap(width, height);
                        }
                    } else if (dual_focal && key.params.size() >= 4) {
                        for (int turn = 0; turn < sample_cw_turns; ++turn) {
                            const double old_cx = key.params[2];
                            key.params[2] = double(height) - key.params[3];
                            key.params[3] = old_cx;
                            std::swap(key.params[0], key.params[1]);
                            std::swap(width, height);
                            if (has_tangential_67) {
                                const double old_p1 = key.params[6];
                                key.params[6] = key.params[7];
                                key.params[7] = -old_p1;
                            }
                        }
                    } else {
                        continue;
                    }
                }
                key.width = static_cast<uint64_t>(width);
                key.height = static_cast<uint64_t>(height);
            } else {
                const int base_w = sample->image_width > 0 ? sample->image_width : state.image_width;
                const int base_h = sample->image_height > 0 ? sample->image_height : state.image_height;
                if (base_w <= 0 || base_h <= 0)
                    continue;

                const int sample_src_w =
                    sample->source_image_width > 0 ? sample->source_image_width : state.source_image_width;
                const int sample_src_h =
                    sample->source_image_height > 0 ? sample->source_image_height : state.source_image_height;
                const bool upgrade_mono_native =
                    !sample->depth_rectified &&
                    (sample_have_video || file_exists(sample->source_image_path)) &&
                    sample_src_w > 0 && sample_src_h > 0 &&
                    (sample_src_w > base_w || sample_src_h > base_h);
                width = sensor_width = upgrade_mono_native ? sample_src_w : base_w;
                height = sensor_height = upgrade_mono_native ? sample_src_h : base_h;

                double fx = 0.0, fy = 0.0, cx = 0.0, cy = 0.0;
                int intr_w = base_w, intr_h = base_h;
                if (sample->fx > 0.0 && sample->fy > 0.0) {
                    fx = sample->fx;
                    fy = sample->fy;
                    cx = sample->cx;
                    cy = sample->cy;
                    intr_w = sample->image_width > 0 ? sample->image_width : base_w;
                    intr_h = sample->image_height > 0 ? sample->image_height : base_h;
                } else if (state.fx > 0.0 && state.fy > 0.0) {
                    fx = state.fx;
                    fy = state.fy;
                    cx = state.cx;
                    cy = state.cy;
                    intr_w = state.image_width > 0 ? state.image_width : base_w;
                    intr_h = state.image_height > 0 ? state.image_height : base_h;
                } else {
                    continue;
                }
                if (intr_w <= 0 || intr_h <= 0)
                    continue;
                const double sx = double(width) / double(intr_w);
                const double sy = double(height) / double(intr_h);
                fx *= sx;
                fy *= sy;
                // Convert SLAM's 0-indexed pixel-center principal point to COLMAP's corner-based convention
                // and scale cleanly to native output dimensions.
                double colmap_cx = (cx + 0.5) * sx;
                double colmap_cy = (cy + 0.5) * sy;
                double p1 = state.tangential_distortion[0];
                double p2 = state.tangential_distortion[1];
                for (int turn = 0; turn < sample_cw_turns; ++turn) {
                    const double old_cx = colmap_cx;
                    colmap_cx = double(height) - colmap_cy;
                    colmap_cy = old_cx;
                    std::swap(fx, fy);
                    std::swap(width, height);
                    const double old_p1 = p1;
                    p1 = p2;
                    p2 = -old_p1;
                }
                if (!std::isfinite(fx) || !std::isfinite(fy) || !std::isfinite(colmap_cx) || !std::isfinite(colmap_cy) ||
                    !(fx > 0.0) || !(fy > 0.0))
                    continue;

                key.width = static_cast<uint64_t>(width);
                key.height = static_cast<uint64_t>(height);
                if (sample->depth_rectified) {
                    key.model_id = 1; // PINHOLE
                    key.params = {fx, fy, colmap_cx, colmap_cy};
                } else if (state.fisheye) {
                    key.model_id = 5; // OPENCV_FISHEYE
                    key.params = {fx, fy, colmap_cx, colmap_cy,
                                  state.radial_distortion[0], state.radial_distortion[1],
                                  state.radial_distortion[2], state.radial_distortion[3]};
                } else {
                    const bool has_k3 = std::abs(state.radial_distortion[2]) > 1e-12;
                    const bool has_distortion =
                        std::abs(state.radial_distortion[0]) > 1e-12 ||
                        std::abs(state.radial_distortion[1]) > 1e-12 ||
                        has_k3 || std::abs(p1) > 1e-12 || std::abs(p2) > 1e-12;
                    if (has_k3) {
                        key.model_id = 6; // FULL_OPENCV: fx, fy, cx, cy, k1, k2, p1, p2, k3, k4, k5, k6
                        key.params = {fx, fy, colmap_cx, colmap_cy,
                                      state.radial_distortion[0], state.radial_distortion[1],
                                      p1, p2,
                                      state.radial_distortion[2], 0.0, 0.0, 0.0};
                    } else if (has_distortion) {
                        key.model_id = 4; // OPENCV
                        key.params = {fx, fy, colmap_cx, colmap_cy,
                                      state.radial_distortion[0], state.radial_distortion[1],
                                      p1, p2};
                    } else {
                        key.model_id = 1; // PINHOLE
                        key.params = {fx, fy, colmap_cx, colmap_cy};
                    }
                }
            }

            std::string filename;
            if (state.lens_count >= 2 && !sample->depth_rectified) {
                std::string ext = ".jpg";
                if (!sample->source_image_path.empty() && sample->source_image_path.has_extension())
                    ext = core::path_to_utf8(sample->source_image_path.extension());
                filename = multi_video
                               ? std::format("clip{:02}_rig_{:012}_lens{}{}",
                                             sample->source_video_index, sample->pair_index, sample->lens_index + 1, ext)
                               : std::format("rig_{:012}_lens{}{}", sample->pair_index, sample->lens_index + 1, ext);
            } else if (!sample->image_path.empty()) {
                filename = core::path_to_utf8(sample->image_path.filename());
            } else if (!sample->source_image_path.empty()) {
                filename = core::path_to_utf8(sample->source_image_path.filename());
            } else {
                const uint64_t ts_us = static_cast<uint64_t>(std::llround(std::max(0.0, sample->timestamp) * 1e6));
                const uint64_t stem_id = sample->id >= 0x80000000u ? ts_us : uint64_t(sample->id);
                filename = multi_video
                               ? std::format("clip{:02}_frame_{:012}.jpg", sample->source_video_index, stem_id)
                               : std::format("frame_{:012}.jpg", stem_id);
            }
            if (multi_video && !filename.empty()) {
                const std::string clip_prefix = std::format("clip{:02}_", sample->source_video_index);
                if (!filename.starts_with(clip_prefix))
                    filename = clip_prefix + filename;
            }
            if (!filename.empty() && seen_names.contains(filename)) {
                filename = std::format("frame_{:012}_{}.jpg",
                                       static_cast<uint64_t>(std::llround(std::max(0.0, sample->timestamp) * 1e6)),
                                       sample->id);
            }
            if (filename.empty() || !seen_names.insert(filename).second)
                continue;

            const glm::dmat3 R_disp_from_sens = displayFromSensorRotation(sample_cw_turns);
            const glm::dmat3 R_c2w_out = R_align * sample->rotation * glm::transpose(R_disp_from_sens);
            const glm::dvec3 C_out = R_align * sample->center;
            const glm::dmat3 R_w2c = glm::transpose(R_c2w_out);
            const glm::dvec3 t_w2c = -(R_w2c * C_out);
            glm::dquat q = glm::quat_cast(R_w2c);
            const double q_norm = std::sqrt(q.w * q.w + q.x * q.x + q.y * q.y + q.z * q.z);
            if (!std::isfinite(q_norm) || q_norm < 1e-12 || !vectorFinite(t_w2c))
                continue;
            q.w /= q_norm;
            q.x /= q_norm;
            q.y /= q_norm;
            q.z /= q_norm;

            const bool export_has_rs =
                std::isfinite(state.rolling_shutter_readout_s) && std::abs(state.rolling_shutter_readout_s) > 1e-6;
            if (export_has_rs)
                key.shutter_cw_turns = sample_cw_turns;
            auto [it, inserted] = camera_ids.emplace(key, static_cast<uint32_t>(cameras.size() + 1));
            if (inserted) {
                cameras.push_back(io::ColmapBinaryCameraRecord{it->second, key.model_id, key.width, key.height, key.params});
            }

            ColmapImage img;
            img.id = static_cast<uint32_t>(images.size() + 1);
            img.camera_id = it->second;
            img.qvec = {q.w, q.x, q.y, q.z};
            img.tvec = {t_w2c.x, t_w2c.y, t_w2c.z};
            img.name = filename;
            img.source_video_path = sample_video_path;
            img.source_image_path = sample->source_image_path;
            img.staged_path = sample->image_path;
            img.source_mask_path = sample->source_mask_path;
            img.source_pts = sample->source_pts;
            img.timestamp =
                (resolved_video.is_per_clip && sample->source_local_timestamp >= 0.0)
                    ? sample->source_local_timestamp
                    : sample->timestamp;
            img.video_stream_index = sample->video_stream_index;
            img.lens_index = sample->lens_index;
            img.rotate_cw_turns = sample_cw_turns;
            attachRollingShutterMotion(img, *sample, R_disp_from_sens);
            attachValidMasks(img, *sample);
            attachSparseObservations(img, *sample, state, sensor_width, sensor_height);
            images.push_back(std::move(img));
        }

        if (images.size() < 2)
            throw std::runtime_error(std::format(
                "Cannot export COLMAP dataset: only {} valid keyframe image(s) available (need at least 2)",
                images.size()));

        if (state.equirectangular && has_explicit_color_override &&
            panoramaColorDiffersFromTracking(state, requested_color)) {
            throw std::runtime_error(
                "Cannot override video color conversion when exporting equirectangular panorama views; "
                "re-run reconstruction with the desired color setting");
        }

        // Compute one unified materialization plan before clearing any destination directories so
        // geometry checks, color-compatibility checks, and HDR stream preflight match execution 1:1.
        enum class ExportImageAction : uint8_t {
            CopySourceImage,
            CopyStagedImage,
            ExtractFromVideo,
            SkipMissing,
        };
        std::vector<ExportImageAction> materialization_plan(images.size(), ExportImageAction::SkipMissing);
        VideoExtractGroups video_extract_groups;

        for (size_t idx = 0; idx < images.size(); ++idx) {
            throwIfExportCancelled(stop);
            const auto& img = images[idx];
            if (file_exists(img.source_image_path)) {
                materialization_plan[idx] = ExportImageAction::CopySourceImage;
                continue;
            }
            const auto& cam = cameras[img.camera_id - 1];
            const int expected_w = static_cast<int>(cam.width);
            const int expected_h = static_cast<int>(cam.height);
            const int expected_raw_w = (img.rotate_cw_turns % 2 != 0) ? expected_h : expected_w;
            const int expected_raw_h = (img.rotate_cw_turns % 2 != 0) ? expected_w : expected_h;
            const bool sample_have_video = file_exists(img.source_video_path);
            const bool color_mismatch =
                videoColorDiffersFromTracking(state, img, requested_color, has_explicit_color_override);
            if (color_mismatch && !sample_have_video) {
                throw std::runtime_error(
                    "Cannot export COLMAP dataset with a different video color conversion: source video '" +
                    core::path_to_utf8(img.source_video_path) + "' is unavailable for re-extraction");
            }
            bool staged_is_native = false;
            if (!color_mismatch && file_exists(img.staged_path)) {
                if (!sample_have_video && img.source_video_path.empty()) {
                    staged_is_native = true;
                } else if (!sample_have_video) {
                    int iw = 0;
                    int ih = 0;
                    try {
                        const auto [w, h, ic] = core::get_image_info(img.staged_path);
                        (void)ic;
                        iw = w;
                        ih = h;
                    } catch (const std::exception& e) {
                        throw std::runtime_error(std::format(
                            "Cannot export COLMAP dataset: staged image '{}' could not be inspected ({}) and source video '{}' is unavailable",
                            core::path_to_utf8(img.staged_path), e.what(), core::path_to_utf8(img.source_video_path)));
                    }
                    if (iw != expected_raw_w || ih != expected_raw_h) {
                        throw std::runtime_error(std::format(
                            "Cannot export COLMAP dataset: staged image '{}' ({}x{}) does not match camera geometry ({}x{}) and source video '{}' is unavailable",
                            core::path_to_utf8(img.staged_path), iw, ih, expected_raw_w, expected_raw_h,
                            core::path_to_utf8(img.source_video_path)));
                    }
                    staged_is_native = true;
                } else if (!img.rotate_cw_turns) {
                    try {
                        const auto [iw, ih, ic] = core::get_image_info(img.staged_path);
                        (void)ic;
                        staged_is_native = (iw == expected_raw_w && ih == expected_raw_h);
                    } catch (const std::exception& e) {
                        LOG_WARN("COLMAP export could not inspect staged image '{}': {}",
                                 core::path_to_utf8(img.staged_path), e.what());
                        staged_is_native = false;
                    }
                }
            }
            if (staged_is_native) {
                materialization_plan[idx] = ExportImageAction::CopyStagedImage;
            } else if (sample_have_video) {
                materialization_plan[idx] = ExportImageAction::ExtractFromVideo;
                const auto group_key = std::make_pair(core::path_to_utf8(img.source_video_path), img.video_stream_index);
                auto& group = video_extract_groups[group_key];
                if (group.video_path.empty()) {
                    group.video_path = img.source_video_path;
                    group.stream_index = img.video_stream_index;
                }
                group.indices.push_back(idx);
            }
        }
        for (const auto& [group_key, group] : video_extract_groups) {
            throwIfExportCancelled(stop);
            (void)group_key;
            const std::optional<int> stream_opt =
                group.stream_index >= 0 ? std::optional<int>(group.stream_index) : std::nullopt;
            preflightVideoColorStream(group.video_path, stream_opt, requested_color, export_resolved_colors);
        }

        const auto undistortion = options.undistort ? planExportUndistortion(cameras, stop) : ExportUndistortion{};
        const auto images_dir = output_dir / "images";
        const auto masks_dir = output_dir / "masks";
        const auto camera_masks_dir = output_dir / "camera_masks";
        const auto sparse_dir = output_dir / "sparse" / "0";
        // Direct export historically accepts a root alias. Managed children may
        // still be cleared, so reject redirects there and check resolved overlaps.
        validateExportDestination(state, output_dir, false, {}, stop);
        throwIfExportCancelled(stop);
        clearDirectoryEntries(images_dir);
        clearDirectoryEntries(masks_dir);
        clearDirectoryEntries(camera_masks_dir);
        clearDirectoryEntries(sparse_dir);
        {
            std::error_code ec;
            lfs::core::native_fs::remove(masks_dir, ec);
            lfs::core::native_fs::remove(camera_masks_dir, ec);
        }
        lfs::core::native_fs::create_directories(images_dir);
        lfs::core::native_fs::create_directories(sparse_dir);

        // Execute the preflighted materialization plan.
        throwIfExportCancelled(stop);
        size_t materialized = 0;
        report(DatasetExportPhase::Images, 0, images.size());
        std::vector<uint8_t> image_materialized(images.size(), 0);
        for (size_t idx = 0; idx < images.size(); ++idx) {
            throwIfExportCancelled(stop);
            const auto& img = images[idx];
            const auto dest = images_dir / core::utf8_to_path(img.name);
            if (materialization_plan[idx] == ExportImageAction::CopySourceImage) {
                operator_masks.apply(images[idx], {}, img.source_image_path);
                if (img.rotate_cw_turns)
                    rotateImageFileClockwise(img.source_image_path, dest, img.rotate_cw_turns);
                else
                    stageImageFile(img.source_image_path, dest, /*allow_hardlink=*/false);
                image_materialized[idx] = 1;
                report(DatasetExportPhase::Images, ++materialized, images.size());
            } else if (materialization_plan[idx] == ExportImageAction::CopyStagedImage) {
                operator_masks.apply(images[idx], {}, img.staged_path);
                if (img.rotate_cw_turns)
                    rotateImageFileClockwise(img.staged_path, dest, img.rotate_cw_turns);
                else
                    stageImageFile(img.staged_path, dest);
                image_materialized[idx] = 1;
                report(DatasetExportPhase::Images, ++materialized, images.size());
            }
        }

        auto exif = buildOsmoExifPlan(
            images, video_extract_groups,
            [&](const size_t idx) {
                return image_materialized[idx] ? images_dir / core::utf8_to_path(images[idx].name)
                                               : std::filesystem::path{};
            },
            stop);
        const auto handoff_extract_start = std::chrono::steady_clock::now();
        if (!video_extract_groups.empty()) {
            const VideoColorMatrix cm = parseColorMatrix(state.source_color_matrix);
            const size_t num_writers = nativeImageWriterCount();
            const size_t max_in_flight = std::min<size_t>(16, num_writers * 2);
            BoundedImageWriter writer(num_writers, max_in_flight, /*quality=*/95, stop);
            std::vector<NativeVideoExtractBatch> batches;
            batches.reserve(video_extract_groups.size());
            for (const auto& [group_key, group] : video_extract_groups) {
                (void)group_key;
                NativeVideoExtractBatch batch;
                batch.source = group.video_path;
                batch.video_stream_index =
                    group.stream_index >= 0 ? std::optional<int>(group.stream_index) : std::nullopt;
                batch.requests.reserve(group.indices.size());
                for (const size_t idx : group.indices)
                    batch.requests.push_back({uint64_t(idx), images[idx].timestamp, images[idx].source_pts});
                LOG_INFO("COLMAP export: extracting {} native-resolution frame(s) from stream {} of '{}'",
                         batch.requests.size(), group.stream_index, core::path_to_utf8(group.video_path.filename()));
                batches.push_back(std::move(batch));
            }
            std::mutex progress_mutex;
            extractNativeVideoBatches(
                std::move(batches), cm,
                [&](uint64_t user_id, const core::Tensor& rgb_frame) {
                    if (stop.stop_requested())
                        return;
                    const size_t idx = size_t(user_id);
                    if (idx >= images.size() || !rgb_frame.is_valid())
                        return;
                    const auto lens_rgb = nativeLensView(rgb_frame, state, images[idx].lens_index);
                    operator_masks.apply(images[idx], lens_rgb);
                    const auto oriented = images[idx].rotate_cw_turns
                                              ? rotateImageU8Clockwise(lens_rgb, images[idx].rotate_cw_turns)
                                              : lens_rgb;
                    writer.push(images_dir / core::utf8_to_path(images[idx].name), oriented, std::move(exif.app1[idx]));
                    image_materialized[idx] = 1;
                    std::lock_guard lock(progress_mutex);
                    ++materialized;
                    report(DatasetExportPhase::Images, materialized, images.size());
                },
                stop, state.packed_fisheye.has_value(), /*keep_decoded_device=*/false, num_writers,
                requested_color, export_resolved_colors);
            writer.finish();
            throwIfExportCancelled(stop);
            writer.rethrowIfError();
            report(DatasetExportPhase::Images, materialized, images.size());
            const double extract_s = std::chrono::duration<double>(
                                         std::chrono::steady_clock::now() - handoff_extract_start)
                                         .count();
            LOG_INFO("COLMAP export: materialized {} native image(s) in {:.2f}s", materialized, extract_s);
        }
        operator_masks.finish();

        // Filter out any unmaterialized frames (e.g., corrupted EOF video packet) and renumber ids cleanly.
        {
            std::vector<ColmapImage> kept;
            kept.reserve(images.size());
            for (size_t idx = 0; idx < images.size(); ++idx) {
                throwIfExportCancelled(stop);
                if (!image_materialized[idx])
                    continue;
                if (!file_exists(images_dir / core::utf8_to_path(images[idx].name)))
                    continue;
                auto img = std::move(images[idx]);
                img.id = static_cast<uint32_t>(kept.size() + 1);
                kept.push_back(std::move(img));
            }
            images = std::move(kept);
        }

        if (images.size() < 2)
            throw std::runtime_error(std::format(
                "Cannot export COLMAP dataset: only {} native image(s) materialized on disk (need at least 2)",
                images.size()));

        injectOsmoExifForExportedImages(exif, stop);

        // Export standalone static per-camera masks (e.g. lens circle/rim, static paint, Stage 3
        // camera masks) into camera_masks/ so Training Parameters and CLI --camera-mask can use
        // them directly without duplicating per-image static files.
        auto exported_static_masks = exportStaticCameraMasksForCameras(
            state, images,
            [&](const size_t idx) -> std::tuple<uint32_t, int, int> {
                const auto& img = images[idx];
                const auto& cam = cameras[img.camera_id - 1];
                return {img.camera_id, static_cast<int>(cam.width), static_cast<int>(cam.height)};
            },
            [&] { return camera_masks_dir; },
            /*strict_write=*/true, stop);

        // Materialize native masks lazily (O(1) temporary RAM): prefer direct source_mask_path
        // (zero re-encode) when no secondary valid_mask is attached, else cache generated mask PNGs
        // by shared (primary, secondary, rotation) buffer identity.
        std::unordered_map<MaskCacheKey, std::filesystem::path, MaskCacheKeyHash> mask_cache;
        bool created_masks_dir = false;
        const bool report_masks = options.progress && std::any_of(images.begin(), images.end(), [](const ColmapImage& img) {
                                      return !img.source_mask_path.empty() || img.hasValidMask();
                                  });
        size_t completed_masks = 0;
        std::mutex mask_progress_mutex;
        const auto advance_mask_progress = [&] {
            if (!report_masks)
                return;
            const std::lock_guard lock(mask_progress_mutex);
            ++completed_masks;
            report(DatasetExportPhase::Masks, std::min(completed_masks, images.size()), images.size());
        };
        if (report_masks)
            report(DatasetExportPhase::Masks, 0, images.size());
        std::vector<FrameMaskJob> frame_masks;
        for (const auto& img : images) {
            throwIfExportCancelled(stop);
            const auto& cam = cameras[img.camera_id - 1];
            const int target_w = static_cast<int>(cam.width);
            const int target_h = static_cast<int>(cam.height);
            const auto mask_name = core::utf8_to_path(img.name).stem().concat(".png");
            if (const auto static_it = exported_static_masks.by_camera_id.find(img.camera_id);
                static_it != exported_static_masks.by_camera_id.end() &&
                imageHasOnlyStaticCameraMask(img, true)) {
                if (!created_masks_dir) {
                    lfs::core::native_fs::create_directories(masks_dir);
                    created_masks_dir = true;
                }
                stageImageFile(static_it->second.file, masks_dir / mask_name);
                advance_mask_progress();
                continue;
            }
            const bool has_tensor_mask = img.hasValidMask();
            bool source_handled = false;
            if (!img.source_mask_path.empty() && file_exists(img.source_mask_path)) {
                const auto mask_dest = masks_dir / mask_name;
                std::string ext = core::path_to_utf8(img.source_mask_path.extension());
                std::transform(ext.begin(), ext.end(), ext.begin(), [](unsigned char c) { return char(std::tolower(c)); });
                bool direct_ok = false;
                if (ext == ".png" && !img.rotate_cw_turns && !has_tensor_mask) {
                    direct_ok = true;
                    try {
                        const auto [mw, mh, mc] = core::get_image_info(img.source_mask_path);
                        (void)mc;
                        if (mw > 0 && mh > 0 && target_w > 0 && target_h > 0)
                            direct_ok = (mw == target_w && mh == target_h);
                    } catch (const std::exception&) {
                        // LFS-CENSUS-OK(empty-catch): Preserve zero-copy staging for stub/unprobeable PNG masks.
                    }
                }
                if (direct_ok) {
                    if (!created_masks_dir) {
                        lfs::core::native_fs::create_directories(masks_dir);
                        created_masks_dir = true;
                    }
                    stageImageFile(img.source_mask_path, mask_dest, /*allow_hardlink=*/false);
                    source_handled = true;
                } else {
                    unsigned char* data = nullptr;
                    int mw = 0, mh = 0, mc = 0;
                    try {
                        std::tie(data, mw, mh, mc) = core::load_image(img.source_mask_path);
                    } catch (const std::exception& e) {
                        LOG_WARN("COLMAP export could not decode source mask '{}': {}; preserving capture mask layer if available",
                                 core::path_to_utf8(img.source_mask_path), e.what());
                        data = nullptr;
                    }
                    if (data && mw > 0 && mh > 0) {
                        auto gray_t = core::Tensor::empty({size_t(mh), size_t(mw)}, core::Device::CPU, core::DataType::UInt8);
                        uint8_t* gray = gray_t.ptr<uint8_t>();
                        for (size_t i = 0; i < size_t(mw) * size_t(mh); ++i)
                            gray[i] = data[i * size_t(mc)] > 127 ? 255 : 0;
                        core::free_image(data);
                        auto oriented = img.rotate_cw_turns ? rotateImageU8Clockwise(gray_t, img.rotate_cw_turns) : gray_t;
                        if (has_tensor_mask) {
                            const auto combined_valid = materializeCombinedValidMask(img);
                            if (combined_valid.is_valid())
                                oriented = composeBinaryValidMasks(oriented, combined_valid);
                        }
                        if (!created_masks_dir) {
                            lfs::core::native_fs::create_directories(masks_dir);
                            created_masks_dir = true;
                        }
                        const int omh = static_cast<int>(oriented.shape()[0]);
                        const int omw = static_cast<int>(oriented.shape()[1]);
                        if (target_w > 0 && target_h > 0 && (omw != target_w || omh != target_h)) {
                            const auto resized = resizeMaskNearestU8(oriented.ptr<uint8_t>(), omw, omh, target_w, target_h);
                            if (!core::save_png(mask_dest, resized.data(), target_w, target_h, 1, 8, 1))
                                throw std::runtime_error("Cannot write mask " + core::path_to_utf8(mask_dest));
                        } else if (!core::save_png(mask_dest, oriented.ptr<uint8_t>(), omw, omh, 1, 8, 1)) {
                            throw std::runtime_error("Cannot write mask " + core::path_to_utf8(mask_dest));
                        }
                        source_handled = true;
                    } else if (data) {
                        core::free_image(data);
                        LOG_WARN("COLMAP export decoded empty source mask '{}'; preserving capture mask layer if available",
                                 core::path_to_utf8(img.source_mask_path));
                    }
                }
            }
            if (source_handled) {
                advance_mask_progress();
                continue;
            }
            if (!has_tensor_mask)
                continue;
            if (img.capture_masks) {
                if (!created_masks_dir) {
                    lfs::core::native_fs::create_directories(masks_dir);
                    created_masks_dir = true;
                }
                frame_masks.push_back({size_t(&img - images.data()), target_w, target_h, masks_dir / mask_name, nullptr});
                continue;
            }
            const MaskCacheKey key{
                img.valid_mask.is_valid() ? img.valid_mask.data_ptr() : nullptr,
                img.secondary_valid_mask.is_valid() ? img.secondary_valid_mask.data_ptr() : nullptr,
                img.rotate_cw_turns, target_w, target_h};
            auto cached = mask_cache.find(key);
            if (cached != mask_cache.end()) {
                if (!cached->second.empty()) {
                    stageImageFile(cached->second, masks_dir / mask_name);
                    advance_mask_progress();
                }
                continue;
            }
            const auto out_mask = renderValidMask(img, target_w, target_h);
            if (!out_mask.is_valid()) {
                mask_cache.emplace(key, std::filesystem::path{});
                continue;
            }
            if (!created_masks_dir) {
                lfs::core::native_fs::create_directories(masks_dir);
                created_masks_dir = true;
            }
            const auto mask_dest = masks_dir / mask_name;
            if (!core::save_png(mask_dest, out_mask.ptr<uint8_t>(), target_w, target_h, 1, 8, 1))
                throw std::runtime_error("Cannot write mask " + core::path_to_utf8(mask_dest));
            mask_cache.emplace(key, mask_dest);
            advance_mask_progress();
        }
        writeFrameMasks(images, frame_masks, advance_mask_progress, false, stop);

        // If any exported view required a validity mask, also emit an all-valid (255) mask
        // for full-FOV views (e.g., rectified front cube faces) so masked evaluation includes 100% of views.
        if (created_masks_dir) {
            std::unordered_map<uint64_t, std::filesystem::path> white_mask_cache;
            for (const auto& img : images) {
                throwIfExportCancelled(stop);
                const auto mask_name = core::utf8_to_path(img.name).stem().concat(".png");
                const auto mask_dest = masks_dir / mask_name;
                std::error_code ec;
                if (lfs::core::native_fs::exists(mask_dest, ec))
                    continue;
                const auto& cam = cameras[img.camera_id - 1];
                stageAllValidMask(mask_dest, static_cast<int>(cam.width), static_cast<int>(cam.height), white_mask_cache);
                advance_mask_progress();
            }
        }
        if (report_masks) {
            const std::lock_guard lock(mask_progress_mutex);
            if (completed_masks < images.size()) {
                completed_masks = images.size();
                report(DatasetExportPhase::Masks, images.size(), images.size());
            }
        }

        std::vector<ColmapPoint3D> exported_points;
        const bool use_depth = canExportDepthPointCloud(state);
        const core::Tensor& raw_points = use_depth ? state.depth_points : state.points;
        const core::Tensor& raw_colors = use_depth ? state.depth_colors : state.colors;
        const core::Tensor& raw_normals = use_depth ? state.depth_normals : state.point_normals;
        const core::Tensor& raw_reflectivity = use_depth ? state.depth_reflectivity : core::Tensor{};
        bool exported_any_normals = false;
        bool exported_any_reflectivity = false;

        // Compute exported camera bounding centroid & span to reject distant sky/air floaters.
        glm::dvec3 cam_centroid(0.0);
        glm::dvec3 cam_min(std::numeric_limits<double>::infinity());
        glm::dvec3 cam_max(-std::numeric_limits<double>::infinity());
        std::vector<glm::dvec3> cam_centers;
        cam_centers.reserve(images.size());
        for (const auto& img : images) {
            const glm::dquat q(img.qvec[0], img.qvec[1], img.qvec[2], img.qvec[3]);
            const glm::dmat3 R_w2c = glm::mat3_cast(q);
            const glm::dvec3 t_w2c(img.tvec[0], img.tvec[1], img.tvec[2]);
            const glm::dvec3 C = -(glm::transpose(R_w2c) * t_w2c);
            cam_centers.push_back(C);
            cam_centroid += C;
            cam_min = glm::min(cam_min, C);
            cam_max = glm::max(cam_max, C);
        }
        double cam_span = 0.0;
        if (!cam_centers.empty()) {
            cam_centroid /= static_cast<double>(cam_centers.size());
            const double span_len = glm::length(cam_max - cam_min);
            if (std::isfinite(span_len) && span_len > 0.0)
                cam_span = span_len;
        }

        const bool has_rolling_shutter =
            std::isfinite(state.rolling_shutter_readout_s) && std::abs(state.rolling_shutter_readout_s) > 1e-6;
        if (has_rolling_shutter)
            fillMissingRollingShutterKinematics(images, state, candidate_storage);
        // Use physical photographs for motion and scene bounds before expanding virtual views.
        const auto pre_undistort_cameras = cameras;
        if (!undistortion.empty())
            undistortExportedDataset(images_dir, masks_dir, images, undistortion, cameras, options.progress,
                                     exported_static_masks.entries, stop);
        throwIfExportCancelled(stop);
        if (!exported_static_masks.entries.empty())
            writeExportMaskManifest(camera_masks_dir, exported_static_masks.entries, true);
        if (out_camera_masks) {
            out_camera_masks->clear();
            out_camera_masks->reserve(exported_static_masks.entries.size());
            for (const auto& entry : exported_static_masks.entries) {
                out_camera_masks->push_back(core::param::CameraMaskSpec{
                    .camera = entry.selector,
                    .file = entry.file,
                });
            }
        }

        report(DatasetExportPhase::Writing);
        const bool valid_points = raw_points.is_valid() && raw_points.ndim() == 2 && raw_points.shape()[1] == 3 &&
                                  raw_points.shape()[0] > 0 && raw_points.dtype() == core::DataType::Float32;
        const bool is_lidar_cloud = use_depth && (state.visual_points.is_valid() || state.lidar_rmse_m > 0.0);
        const bool visual_hybrid_export = use_depth && !is_lidar_cloud && max_points >= 100'000 &&
                                          state.points.is_valid() && state.points.ndim() == 2 &&
                                          state.points.shape()[1] == 3 && state.points.shape()[0] >= 500;
        // Disk export honors the caller's budget, independently of the training seed budget.
        PointCloudPruneOptions prune_opts;
        prune_opts.target_max_points = max_points;
        if (visual_hybrid_export) {
            prune_opts.flat_redundancy_voxel_ratio = 0.0022;
            prune_opts.detail_voxel_ratio = 0.0018;
        }
        if (is_lidar_cloud)
            prune_opts.enable_geometry_pruning = false;
        double max_dist_sq = std::numeric_limits<double>::infinity();
        double dense_p98_r = 0.0;
        std::optional<seed::DenseResult> device;
        if (valid_points && use_depth && !is_lidar_cloud && !raw_reflectivity.is_valid())
            device = seed::pruneCuda(raw_points, raw_colors, raw_normals, prune_opts, R_align,
                                     &cam_centroid, cam_span, stop);
        if (device) {
            dense_p98_r = device->radius;
            max_dist_sq = device->cutoff_sq;
            exported_any_normals = device->cloud.normals.is_valid();
            seed::prependHostRows(device->cloud, exported_points, stop);
            device.reset();
        } else if (valid_points) {
            const auto points_cpu = raw_points.as_device(core::Device::CPU).contiguous();
            const size_t total = points_cpu.shape()[0];
            const bool have_colors = raw_colors.is_valid() && raw_colors.ndim() == 2 &&
                                     raw_colors.shape()[0] == total && raw_colors.shape()[1] == 3;
            const auto colors_cpu = have_colors ? raw_colors.as_device(core::Device::CPU).contiguous() : core::Tensor{};
            const bool have_normals = raw_normals.is_valid() && raw_normals.ndim() == 2 &&
                                      raw_normals.shape()[0] == total && raw_normals.shape()[1] == 3 &&
                                      raw_normals.dtype() == core::DataType::Float32;
            const auto normals_cpu = have_normals ? raw_normals.as_device(core::Device::CPU).contiguous() : core::Tensor{};
            const bool have_reflectivity = raw_reflectivity.is_valid() && raw_reflectivity.ndim() == 1 &&
                                           raw_reflectivity.shape()[0] == total &&
                                           (raw_reflectivity.dtype() == core::DataType::Float32 ||
                                            raw_reflectivity.dtype() == core::DataType::UInt8);
            const auto refl_cpu = have_reflectivity ? raw_reflectivity.as_device(core::Device::CPU).contiguous() : core::Tensor{};
            const float* r_f32 =
                (have_reflectivity && refl_cpu.dtype() == core::DataType::Float32) ? refl_cpu.ptr<float>() : nullptr;
            const uint8_t* r_u8 =
                (have_reflectivity && refl_cpu.dtype() == core::DataType::UInt8) ? refl_cpu.ptr<uint8_t>() : nullptr;
            const bool colors_f32 = have_colors && colors_cpu.dtype() == core::DataType::Float32;
            const bool colors_u8 = have_colors && colors_cpu.dtype() == core::DataType::UInt8;
            const bool have_tracks = !use_depth && state.point_track_lengths.is_valid() &&
                                     state.point_track_lengths.ndim() == 1 &&
                                     state.point_track_lengths.shape()[0] == total &&
                                     state.point_track_lengths.dtype() == core::DataType::Int32;
            const auto trk_cpu = have_tracks ? state.point_track_lengths.as_device(core::Device::CPU).contiguous() : core::Tensor{};
            const int32_t* trk_i32 = have_tracks ? trk_cpu.ptr<int32_t>() : nullptr;
            const bool have_parallax = !use_depth && state.point_parallax_deg.is_valid() &&
                                       state.point_parallax_deg.ndim() == 1 &&
                                       state.point_parallax_deg.shape()[0] == total &&
                                       state.point_parallax_deg.dtype() == core::DataType::Float32;
            const auto par_cpu = have_parallax ? state.point_parallax_deg.as_device(core::Device::CPU).contiguous() : core::Tensor{};
            const float* par_f32 = have_parallax ? par_cpu.ptr<float>() : nullptr;

            const float* p_ptr = points_cpu.ptr<float>();
            const float* c_f32 = colors_f32 ? colors_cpu.ptr<float>() : nullptr;
            const uint8_t* c_u8 = colors_u8 ? colors_cpu.ptr<uint8_t>() : nullptr;
            const float* n_f32 = have_normals ? normals_cpu.ptr<float>() : nullptr;

            // Estimate robust 98th-percentile distance from camera centroid to prune extreme far floaters.
            if (total >= 200) {
                const size_t sample_step = std::max<size_t>(1, total / 8192);
                std::vector<double> dists;
                dists.reserve(8192);
                for (size_t idx = 0; idx < total; idx += sample_step) {
                    const float rx = p_ptr[3 * idx + 0];
                    const float ry = p_ptr[3 * idx + 1];
                    const float rz = p_ptr[3 * idx + 2];
                    if (!std::isfinite(rx) || !std::isfinite(ry) || !std::isfinite(rz))
                        continue;
                    const glm::dvec3 p_out = R_align * glm::dvec3(rx, ry, rz);
                    const glm::dvec3 d = p_out - cam_centroid;
                    dists.push_back(glm::dot(d, d));
                }
                if (dists.size() >= 64) {
                    const size_t p98_idx = std::min(dists.size() - 1, size_t(0.98 * double(dists.size() - 1)));
                    std::nth_element(dists.begin(), dists.begin() + p98_idx, dists.end());
                    const double p98_r = std::sqrt(std::max(1e-6, dists[p98_idx]));
                    dense_p98_r = p98_r;
                    if (use_depth) {
                        // Scale-invariant far cutoff relative to dense p98 radius and camera span
                        // (preserves distant background structures while pruning runaway infinity floaters).
                        const double cutoff = std::max(8.0 * p98_r, std::max(6.0 * cam_span, 1e-3));
                        max_dist_sq = cutoff * cutoff;
                    }
                }
            }

            // Collect valid candidates and apply geometry/confidence-aware pruning instead of blind striding.
            throwIfExportCancelled(stop);
            const auto* raw_point_ids =
                (!use_depth && state.point_ids && state.point_ids->size() == total) ? state.point_ids.get() : nullptr;
            std::vector<ColmapPoint3D> candidates;
            std::vector<float> confidence_boost;
            candidates.reserve(total);
            confidence_boost.reserve(total);
            for (size_t idx = 0; idx < total; ++idx) {
                if ((idx & 2047u) == 0u)
                    throwIfExportCancelled(stop);
                const float rx = p_ptr[3 * idx + 0];
                const float ry = p_ptr[3 * idx + 1];
                const float rz = p_ptr[3 * idx + 2];
                if (!std::isfinite(rx) || !std::isfinite(ry) || !std::isfinite(rz))
                    continue;
                const glm::dvec3 p_out = R_align * glm::dvec3(rx, ry, rz);
                if (!vectorFinite(p_out))
                    continue;
                const glm::dvec3 dc = p_out - cam_centroid;
                if (glm::dot(dc, dc) > max_dist_sq)
                    continue;

                ColmapPoint3D pt;
                pt.source_landmark_id = raw_point_ids ? (*raw_point_ids)[idx] : 0;
                pt.xyz = {p_out.x, p_out.y, p_out.z};
                if (n_f32) {
                    const float nx = n_f32[3 * idx + 0];
                    const float ny = n_f32[3 * idx + 1];
                    const float nz = n_f32[3 * idx + 2];
                    if (std::isfinite(nx) && std::isfinite(ny) && std::isfinite(nz)) {
                        const glm::dvec3 n_out = R_align * glm::dvec3(nx, ny, nz);
                        const double n_len = glm::length(n_out);
                        if (std::isfinite(n_len) && n_len > 1e-4) {
                            pt.normal = {
                                static_cast<float>(n_out.x / n_len),
                                static_cast<float>(n_out.y / n_len),
                                static_cast<float>(n_out.z / n_len),
                            };
                            pt.has_normal = true;
                            exported_any_normals = true;
                        }
                    }
                }
                if (r_f32) {
                    const float rv = r_f32[idx];
                    if (std::isfinite(rv)) {
                        pt.reflectivity = std::clamp(rv, 0.0f, 1.0f);
                        pt.has_reflectivity = true;
                        exported_any_reflectivity = true;
                    }
                } else if (r_u8) {
                    pt.reflectivity = static_cast<float>(r_u8[idx]) * (1.0f / 255.0f);
                    pt.has_reflectivity = true;
                    exported_any_reflectivity = true;
                }
                if (c_f32) {
                    for (int ch = 0; ch < 3; ++ch) {
                        const float v = c_f32[3 * idx + ch];
                        const float clamped = std::isfinite(v) ? std::clamp(v, 0.f, 1.f) : 0.f;
                        pt.rgb[ch] = static_cast<uint8_t>(std::lround(clamped * 255.f));
                    }
                } else if (c_u8) {
                    pt.rgb = {c_u8[3 * idx + 0], c_u8[3 * idx + 1], c_u8[3 * idx + 2]};
                }
                float conf = 1.0f;
                if (trk_i32 || par_f32) {
                    const float t_term = trk_i32 ? std::log2(1.0f + float(std::max<int32_t>(1, trk_i32[idx]))) : 1.0f;
                    const float p_term =
                        par_f32 && std::isfinite(par_f32[idx]) ? std::clamp(par_f32[idx] / 10.0f, 0.25f, 2.5f) : 1.0f;
                    conf = 1.0f + 0.5f * t_term * p_term;
                }
                candidates.push_back(pt);
                confidence_boost.push_back(conf);
            }

            const double scene_ref_r = std::max({dense_p98_r, cam_span, 1e-2});
            PruneCandidateMetrics pmetrics;
            const auto kept_indices = selectGeometryAwareIndices(
                candidates, confidence_boost, cam_centroid, scene_ref_r, prune_opts, &pmetrics, stop);
            throwIfExportCancelled(stop);
            exported_points.reserve(kept_indices.size() + (visual_hybrid_export ? 32768 : 0));
            for (size_t ki = 0; ki < kept_indices.size(); ++ki) {
                if ((ki & 4095u) == 0u)
                    throwIfExportCancelled(stop);
                auto pt = candidates[kept_indices[ki]];
                pt.id = static_cast<uint64_t>(exported_points.size() + 1);
                exported_points.push_back(pt);
            }
            if (pmetrics.flat_pruned > 0 || pmetrics.budget_pruned > 0) {
                LOG_INFO("COLMAP export: geometry-aware pruning kept {} / {} points ({} flat-redundant, {} budget-ranked)",
                         exported_points.size(), candidates.size(), pmetrics.flat_pruned, pmetrics.budget_pruned);
            }
        }

        // Supplement visual-SLAM dense clouds with multi-view triangulated sparse landmarks
        // (preserving all well-observed tracked sparse landmarks for SfmFreeSpaceCarver and
        // held-out depth evaluation, Astra SLAM P0.1). Skipped completely for LiDAR clouds.
        if (valid_points && use_depth && !is_lidar_cloud) {
            std::unordered_map<uint64_t, uint32_t> exported_obs_counts;
            std::unordered_set<uint64_t> seen_in_img;
            for (const auto& img : images) {
                if (img.source_points2D.empty())
                    continue;
                seen_in_img.clear();
                for (const auto& p2d : img.source_points2D) {
                    if (p2d.point3D_id != 0 && seen_in_img.insert(p2d.point3D_id).second) {
                        ++exported_obs_counts[p2d.point3D_id];
                    }
                }
            }
            size_t tracked_ge3 = 0;
            for (const auto& [_, cnt] : exported_obs_counts) {
                if (cnt >= 3u)
                    ++tracked_ge3;
            }
            const size_t tracked_cap = std::min<size_t>(250'000, std::max<size_t>(60'000, tracked_ge3 + 30'000));
            const size_t sparse_budget =
                (max_points == 0)
                    ? tracked_cap
                    : (visual_hybrid_export
                           ? std::min(max_points / 2, tracked_cap)
                           : std::min(max_points / 2, std::max<size_t>(25'000, max_points / 4)));
            const size_t supplemented = appendSparseSupplement(
                state, R_align, cam_centroid, cam_span, dense_p98_r, max_dist_sq,
                visual_hybrid_export, max_points, sparse_budget,
                exported_any_normals, exported_points, stop, nullptr,
                exported_obs_counts.empty() ? nullptr : &exported_obs_counts);
            if (supplemented > 0) {
                LOG_INFO("COLMAP export: supplemented {} sparse landmarks ({} with >=3 exported view obs)",
                         supplemented, tracked_ge3);
            }
        }
        for (size_t index = 0; index < exported_points.size(); ++index)
            exported_points[index].id = static_cast<uint64_t>(index + 1);

        // The sidecar de-duplicates against the unplaced LiDAR points, just as
        // geometry pruning above works in the original metric output coordinates.
        throwIfExportCancelled(stop);
        if (use_depth && state.visual_points.is_valid()) {
            const size_t n_vis = writeVisualZoneBSidecarPly(state, R_align, exported_points, sparse_dir, placement, stop);
            if (n_vis > 0) {
                LOG_INFO("COLMAP export: wrote {} Zone-B visual landmarks to points3D_visual.ply", n_vis);
            }
        }
        throwIfExportCancelled(stop);
        std::vector<io::ColmapBinaryImageRecord> image_records;
        image_records.reserve(images.size());
        std::vector<RollingShutterViewRecord> rs_views;
        if (has_rolling_shutter)
            rs_views.reserve(images.size());
        for (auto& img : images) {
            placement.apply(img);
            image_records.push_back(sparseImageRecord(img, img.camera_id));
            // A reprojected row no longer corresponds to one sensor readout time.
            // Match Camera::make_pinhole_view and retain the mid-exposure pose only.
            if (has_rolling_shutter && !img.virtual_view) {
                rs_views.push_back(RollingShutterViewRecord{
                    .image_id = img.id,
                    .camera_id = img.camera_id,
                    .name = img.name,
                    .qvec = img.qvec,
                    .tvec = img.tvec,
                    .omega_camera = img.omega_camera,
                    .velocity_camera = img.velocity_camera,
                    .has_omega_camera = img.has_omega_camera,
                    .has_velocity_camera = img.has_velocity_camera,
                    .omega_from_gyro = img.omega_from_gyro,
                    .rotate_cw_turns = img.rotate_cw_turns,
                });
            }
        }
        placement.apply(exported_points);
        std::vector<uint8_t> undistorted_flags;
        if (!undistortion.empty()) {
            undistorted_flags.resize(images.size(), 0);
            for (size_t i = 0; i < images.size(); ++i) {
                if (!images[i].virtual_view &&
                    images[i].camera_id >= 1 && images[i].camera_id <= undistortion.size() &&
                    !undistortion[images[i].camera_id - 1].empty()) {
                    undistorted_flags[i] = 1;
                }
            }
        }
        populateBidirectionalColmapTracks(cameras, images, image_records, exported_points,
                                          undistorted_flags, &pre_undistort_cameras,
                                          state.rolling_shutter_readout_s);
        writeSparseModel(sparse_dir, cameras, image_records, exported_points, options.binary,
                         exported_any_normals, exported_any_reflectivity, stop);
        writeRollingShutterSidecar(sparse_dir, state.rolling_shutter_readout_s,
                                   state.rolling_shutter_residual_reduction, cameras, rs_views, stop);
    }

    PrunedPointCloud prunePointCloudGeometryAware(
        const core::Tensor& points_f32,
        const core::Tensor& colors,
        const core::Tensor& normals_f32,
        const core::Tensor& track_lengths_i32,
        const core::Tensor& parallax_deg_f32,
        const PointCloudPruneOptions& options) {
        PrunedPointCloud out;
        if (!points_f32.is_valid() || points_f32.ndim() != 2 || points_f32.shape()[1] != 3 ||
            points_f32.shape()[0] == 0 || points_f32.dtype() != core::DataType::Float32) {
            return out;
        }
        if (!track_lengths_i32.is_valid() && !parallax_deg_f32.is_valid()) {
            if (auto device = seed::pruneCuda(points_f32, colors, normals_f32, options, glm::dmat3(1.0), nullptr, 0)) {
                auto& cloud = device->cloud;
                if (cloud.output_points) {
                    cloud.means = cloud.means.as_device(core::Device::CPU);
                    cloud.colors = cloud.colors.as_device(core::Device::CPU);
                    if (cloud.normals.is_valid())
                        cloud.normals = cloud.normals.as_device(core::Device::CPU);
                }
                return std::move(cloud);
            }
        }
        const auto pts_cpu = points_f32.as_device(core::Device::CPU).contiguous();
        const size_t total = pts_cpu.shape()[0];
        out.input_points = total;

        const bool have_colors = colors.is_valid() && colors.ndim() == 2 &&
                                 colors.shape()[0] == total && colors.shape()[1] == 3;
        const auto cols_cpu = have_colors ? colors.as_device(core::Device::CPU).contiguous() : core::Tensor{};
        const float* c_f32 = (have_colors && cols_cpu.dtype() == core::DataType::Float32) ? cols_cpu.ptr<float>() : nullptr;
        const uint8_t* c_u8 = (have_colors && cols_cpu.dtype() == core::DataType::UInt8) ? cols_cpu.ptr<uint8_t>() : nullptr;

        const bool have_normals = normals_f32.is_valid() && normals_f32.ndim() == 2 &&
                                  normals_f32.shape()[0] == total && normals_f32.shape()[1] == 3 &&
                                  normals_f32.dtype() == core::DataType::Float32;
        const auto nrms_cpu = have_normals ? normals_f32.as_device(core::Device::CPU).contiguous() : core::Tensor{};
        const float* n_ptr = have_normals ? nrms_cpu.ptr<float>() : nullptr;

        const bool have_tracks = track_lengths_i32.is_valid() && track_lengths_i32.ndim() == 1 &&
                                 track_lengths_i32.shape()[0] == total &&
                                 track_lengths_i32.dtype() == core::DataType::Int32;
        const auto trk_cpu = have_tracks ? track_lengths_i32.as_device(core::Device::CPU).contiguous() : core::Tensor{};
        const int32_t* t_ptr = have_tracks ? trk_cpu.ptr<int32_t>() : nullptr;

        const bool have_parallax = parallax_deg_f32.is_valid() && parallax_deg_f32.ndim() == 1 &&
                                   parallax_deg_f32.shape()[0] == total &&
                                   parallax_deg_f32.dtype() == core::DataType::Float32;
        const auto par_cpu = have_parallax ? parallax_deg_f32.as_device(core::Device::CPU).contiguous() : core::Tensor{};
        const float* par_ptr = have_parallax ? par_cpu.ptr<float>() : nullptr;

        const float* p_ptr = pts_cpu.ptr<float>();
        std::vector<ColmapPoint3D> cands;
        std::vector<float> confs;
        cands.reserve(total);
        confs.reserve(total);
        glm::dvec3 centroid(0.0);
        for (size_t i = 0; i < total; ++i) {
            const float x = p_ptr[3 * i + 0];
            const float y = p_ptr[3 * i + 1];
            const float z = p_ptr[3 * i + 2];
            if (!std::isfinite(x) || !std::isfinite(y) || !std::isfinite(z))
                continue;
            ColmapPoint3D pt;
            pt.xyz = {double(x), double(y), double(z)};
            centroid += glm::dvec3(x, y, z);
            if (n_ptr) {
                const float nx = n_ptr[3 * i + 0];
                const float ny = n_ptr[3 * i + 1];
                const float nz = n_ptr[3 * i + 2];
                const float nl = std::sqrt(nx * nx + ny * ny + nz * nz);
                if (std::isfinite(nl) && nl > 1e-4f) {
                    pt.normal = {nx / nl, ny / nl, nz / nl};
                    pt.has_normal = true;
                }
            }
            if (c_f32) {
                for (int ch = 0; ch < 3; ++ch) {
                    const float v = std::isfinite(c_f32[3 * i + ch]) ? std::clamp(c_f32[3 * i + ch], 0.0f, 1.0f) : 0.0f;
                    pt.rgb[ch] = static_cast<uint8_t>(std::lround(v * 255.0f));
                }
            } else if (c_u8) {
                pt.rgb = {c_u8[3 * i + 0], c_u8[3 * i + 1], c_u8[3 * i + 2]};
            }
            float conf = 1.0f;
            if (t_ptr || par_ptr) {
                const float tt = t_ptr ? std::log2(1.0f + float(std::max<int32_t>(1, t_ptr[i]))) : 1.0f;
                const float pt_v =
                    par_ptr && std::isfinite(par_ptr[i]) ? std::clamp(par_ptr[i] / 10.0f, 0.25f, 2.5f) : 1.0f;
                conf = 1.0f + 0.5f * tt * pt_v;
            }
            cands.push_back(pt);
            confs.push_back(conf);
        }
        if (cands.empty())
            return out;
        centroid /= double(cands.size());
        std::vector<double> r2s;
        const size_t step = std::max<size_t>(1, cands.size() / 4096);
        r2s.reserve(4096);
        for (size_t i = 0; i < cands.size(); i += step) {
            const glm::dvec3 d(cands[i].xyz[0] - centroid.x, cands[i].xyz[1] - centroid.y, cands[i].xyz[2] - centroid.z);
            r2s.push_back(glm::dot(d, d));
        }
        const size_t p98 = std::min(r2s.size() - 1, size_t(0.98 * double(r2s.size() - 1)));
        std::nth_element(r2s.begin(), r2s.begin() + static_cast<std::ptrdiff_t>(p98), r2s.end());
        const double scene_ref_r = std::sqrt(std::max(1e-6, r2s[p98]));

        PruneCandidateMetrics metrics;
        const auto kept = selectGeometryAwareIndices(cands, confs, centroid, scene_ref_r, options, &metrics);
        const size_t m = kept.size();
        out.output_points = m;
        out.flat_points_pruned = metrics.flat_pruned;
        out.budget_points_pruned = metrics.budget_pruned;

        out.means = core::Tensor::empty({m, 3}, core::Device::CPU, core::DataType::Float32);
        out.colors = core::Tensor::empty({m, 3}, core::Device::CPU, core::DataType::UInt8);
        if (have_normals)
            out.normals = core::Tensor::empty({m, 3}, core::Device::CPU, core::DataType::Float32);

        float* mp = out.means.ptr<float>();
        uint8_t* cp = out.colors.ptr<uint8_t>();
        float* np = have_normals ? out.normals.ptr<float>() : nullptr;
        for (size_t k = 0; k < m; ++k) {
            const auto& pt = cands[kept[k]];
            mp[3 * k + 0] = static_cast<float>(pt.xyz[0]);
            mp[3 * k + 1] = static_cast<float>(pt.xyz[1]);
            mp[3 * k + 2] = static_cast<float>(pt.xyz[2]);
            cp[3 * k + 0] = pt.rgb[0];
            cp[3 * k + 1] = pt.rgb[1];
            cp[3 * k + 2] = pt.rgb[2];
            if (np) {
                np[3 * k + 0] = pt.has_normal ? pt.normal[0] : 0.0f;
                np[3 * k + 1] = pt.has_normal ? pt.normal[1] : 0.0f;
                np[3 * k + 2] = pt.has_normal ? pt.normal[2] : 0.0f;
            }
        }
        return out;
    }

    namespace {
        struct DecodedColmapModel {
            float fx = 0.0f;
            float fy = 0.0f;
            float cx = 0.0f;
            float cy = 0.0f;
            core::Tensor radial;
            core::Tensor tangential;
            core::CameraModelType type = core::CameraModelType::PINHOLE;
        };

        DecodedColmapModel decodeColmapCameraParams(const io::ColmapBinaryCameraRecord& cam,
                                                    const bool require_supported_model = false) {
            DecodedColmapModel d;
            const auto& p = cam.params;
            auto make_f32_vec = [](const std::vector<float>& v) {
                bool nonzero = false;
                for (float x : v)
                    nonzero |= (x != 0.0f);
                return nonzero ? core::Tensor::from_vector(v, {v.size()}, core::Device::CPU)
                               : core::Tensor::empty({0}, core::Device::CPU);
            };
            switch (cam.model_id) {
            case 0: // SIMPLE_PINHOLE
                d.fx = d.fy = float(p[0]);
                d.cx = float(p[1]);
                d.cy = float(p[2]);
                d.radial = core::Tensor::empty({0}, core::Device::CPU);
                d.tangential = core::Tensor::empty({0}, core::Device::CPU);
                d.type = core::CameraModelType::PINHOLE;
                break;
            case 1: // PINHOLE
                d.fx = float(p[0]);
                d.fy = float(p[1]);
                d.cx = float(p[2]);
                d.cy = float(p[3]);
                d.radial = core::Tensor::empty({0}, core::Device::CPU);
                d.tangential = core::Tensor::empty({0}, core::Device::CPU);
                d.type = core::CameraModelType::PINHOLE;
                break;
            case 2: // SIMPLE_RADIAL
                d.fx = d.fy = float(p[0]);
                d.cx = float(p[1]);
                d.cy = float(p[2]);
                d.radial = make_f32_vec({float(p[3])});
                d.tangential = core::Tensor::empty({0}, core::Device::CPU);
                d.type = core::CameraModelType::PINHOLE;
                break;
            case 3: // RADIAL
                d.fx = d.fy = float(p[0]);
                d.cx = float(p[1]);
                d.cy = float(p[2]);
                d.radial = make_f32_vec({float(p[3]), float(p[4])});
                d.tangential = core::Tensor::empty({0}, core::Device::CPU);
                d.type = core::CameraModelType::PINHOLE;
                break;
            case 4: // OPENCV
                d.fx = float(p[0]);
                d.fy = float(p[1]);
                d.cx = float(p[2]);
                d.cy = float(p[3]);
                d.radial = make_f32_vec({float(p[4]), float(p[5])});
                d.tangential = make_f32_vec({float(p[6]), float(p[7])});
                d.type = core::CameraModelType::PINHOLE;
                break;
            case 5: // OPENCV_FISHEYE
                d.fx = float(p[0]);
                d.fy = float(p[1]);
                d.cx = float(p[2]);
                d.cy = float(p[3]);
                d.radial = core::Tensor::from_vector(
                    {float(p[4]), float(p[5]), float(p[6]), float(p[7])}, {4}, core::Device::CPU);
                d.tangential = core::Tensor::empty({0}, core::Device::CPU);
                d.type = core::CameraModelType::FISHEYE;
                break;
            case 6: // FULL_OPENCV
                d.fx = float(p[0]);
                d.fy = float(p[1]);
                d.cx = float(p[2]);
                d.cy = float(p[3]);
                d.radial = make_f32_vec({float(p[4]), float(p[5]), float(p[8]), float(p[9]), float(p[10]), float(p[11])});
                d.tangential = make_f32_vec({float(p[6]), float(p[7])});
                d.type = core::CameraModelType::PINHOLE;
                break;
            case 10: // THIN_PRISM_FISHEYE
                d.fx = float(p[0]);
                d.fy = float(p[1]);
                d.cx = float(p[2]);
                d.cy = float(p[3]);
                d.radial = core::Tensor::from_vector(
                    {float(p[4]), float(p[5]), float(p[8]), float(p[9])}, {4}, core::Device::CPU);
                d.tangential = core::Tensor::from_vector(
                    {float(p[6]), float(p[7]), float(p[10]), float(p[11])}, {4}, core::Device::CPU);
                d.type = core::CameraModelType::THIN_PRISM_FISHEYE;
                break;
            default:
                if (require_supported_model)
                    throw std::runtime_error(std::format("Unsupported COLMAP camera model {}", cam.model_id));
                d.fx = p.size() >= 1 ? float(p[0]) : float(cam.width);
                d.fy = p.size() >= 2 ? float(p[1]) : d.fx;
                d.cx = p.size() >= 3 ? float(p[2]) : 0.5f * float(cam.width);
                d.cy = p.size() >= 4 ? float(p[3]) : 0.5f * float(cam.height);
                d.radial = core::Tensor::empty({0}, core::Device::CPU);
                d.tangential = core::Tensor::empty({0}, core::Device::CPU);
                d.type = core::CameraModelType::PINHOLE;
                break;
            }
            return d;
        }
        void undistortExportedImage(const std::filesystem::path& path,
                                    const std::vector<core::PinholeView>& views,
                                    const std::vector<std::filesystem::path>& targets, bool mask,
                                    const std::stop_token& stop) {
            const auto& params = views.front().params;
            throwIfExportCancelled(stop);
            auto input = mask ? io::load_mask_image_cpu_decoded(path, {})
                              : io::load_rgb_image_cpu_decoded(path, {});
            throwIfExportCancelled(stop);
            if (input.shape()[1] != size_t(params.src_height) || input.shape()[2] != size_t(params.src_width)) {
                if (!mask)
                    throw std::runtime_error("Image does not match the COLMAP camera grid: " + core::path_to_utf8(path));
                input = core::nn::resize2d(input.unsqueeze(0), params.src_height, params.src_width,
                                           core::nn::ResizeMode::Nearest, core::nn::CoordTransform::Asymmetric)
                            .squeeze(0);
            }

            // Preserve any EXIF APP1 exposure tags across undistortion re-encoding.
            const auto saved_exif = (!mask && isJpegExtension(path))
                                        ? readExistingJpegExifApp1(path)
                                        : std::vector<uint8_t>{};
            for (size_t i = 0; i < views.size(); ++i) {
                throwIfExportCancelled(stop);
                const auto& view = views[i].params;
                auto output = mask ? core::undistort_mask_area(input, view, input.stream())
                                   : core::undistort_image(input, view, input.stream());
                // Staged originals can be hard links. Publish the replacement as a new file.
                io::ScopedAtomicOutputFile staged(targets[i], io::AtomicOutputTempName::PreserveExtension);
                core::save_image(staged.temp_path(), std::move(output));
                if (!saved_exif.empty())
                    (void)osmo::inject_jpeg_exif_app1(staged.temp_path(), saved_exif);
                throwIfExportCancelled(stop);
                if (auto committed = staged.commit(); !committed)
                    throw std::runtime_error(committed.error().format());
            }
            if (views.size() > 1)
                core::native_fs::remove(path);
        }

        ExportUndistortion planExportUndistortion(const std::vector<io::ColmapBinaryCameraRecord>& cameras,
                                                  const std::stop_token& stop) {
            ExportUndistortion maps(cameras.size());
            for (size_t i = 0; i < cameras.size(); ++i) {
                throwIfExportCancelled(stop);
                const auto& camera = cameras[i];
                if (camera.model_id == 0 || camera.model_id == 1)
                    continue;
                if (camera.model_id != 2 && camera.model_id != 3 && camera.model_id != 4 &&
                    camera.model_id != 5 && camera.model_id != 6 && camera.model_id != 10)
                    throw std::runtime_error(std::format("Cannot undistort COLMAP camera model {}", camera.model_id));

                const auto lens = decodeColmapCameraParams(camera);
                if (camera.model_id == 5 || camera.model_id == 10) {
                    const core::Camera source(core::Tensor::eye(3, core::Device::CPU),
                                              core::Tensor::zeros({3}, core::Device::CPU), lens.fx, lens.fy, lens.cx, lens.cy,
                                              lens.radial, lens.tangential, lens.type, "", {}, {}, int(camera.width), int(camera.height), 0, camera.camera_id);
                    maps[i] = core::plan_camera_views_default(source);
                    if (!maps[i].empty())
                        continue;
                }
                const auto params = core::compute_undistort_params(
                    lens.fx, lens.fy, lens.cx, lens.cy, int(camera.width), int(camera.height),
                    lens.radial, lens.tangential, lens.type);
                if (params.crop_solve_failed)
                    throw std::runtime_error(std::format("Cannot find a valid undistortion crop for camera {}", camera.camera_id));
                maps[i].push_back({params, ""});
            }
            return maps;
        }

        void undistortExportedDataset(
            const std::filesystem::path& images_dir,
            const std::filesystem::path& masks_dir,
            std::vector<ColmapImage>& images,
            const ExportUndistortion& maps,
            std::vector<io::ColmapBinaryCameraRecord>& cameras,
            const DatasetExportProgress& progress,
            std::vector<ExportedCameraMaskEntry>& camera_masks,
            const std::stop_token& stop) {
            throwIfExportCancelled(stop);
            std::vector<uint32_t> first_id(maps.size());
            bool split = false;
            for (size_t i = 0; i < maps.size(); ++i) {
                const auto& views = maps[i];
                first_id[i] = static_cast<uint32_t>(cameras.size() + 1);
                split |= views.size() > 1;
                for (size_t j = 0; j < views.size(); ++j) {
                    const auto& p = views[j].params;
                    const auto id = j == 0 ? uint32_t(i + 1) : uint32_t(cameras.size() + 1);
                    io::ColmapBinaryCameraRecord camera{id, 1, uint64_t(p.dst_width), uint64_t(p.dst_height), {p.dst_fx, p.dst_fy, p.dst_cx, p.dst_cy}};
                    if (j == 0)
                        cameras[i] = std::move(camera);
                    else
                        cameras.push_back(std::move(camera));
                }
            }
            const auto viewId = [&](uint32_t id, size_t j) {
                return j == 0 ? id : uint32_t(first_id[id - 1] + j - 1);
            };
            std::unordered_set<std::string> stems;
            const auto reserveStem = [&](std::string stem) {
                std::transform(stem.begin(), stem.end(), stem.begin(),
                               [](unsigned char ch) { return static_cast<char>(std::tolower(ch)); });
                return stems.insert(std::move(stem)).second;
            };
            size_t total = 0;
            for (const auto& image : images) {
                if (split)
                    reserveStem(core::path_to_utf8(core::utf8_to_path(image.name).stem()));
                if (!maps[image.camera_id - 1].empty())
                    ++total;
            }
            size_t done = 0;
            if (progress && total && !stop.stop_requested())
                progress(DatasetExportPhase::Undistort, 0, total);
            std::vector<ColmapImage> expanded;
            for (auto& image : images) {
                throwIfExportCancelled(stop);
                const auto& views = maps[image.camera_id - 1];
                if (views.empty()) {
                    if (split)
                        expanded.push_back(std::move(image));
                    continue;
                }
                const auto name = core::utf8_to_path(image.name);
                const auto mask_path = masks_dir / name.stem().concat(".png");
                std::vector<std::filesystem::path> outputs, masks;
                for (size_t j = 0; j < views.size(); ++j) {
                    auto dest = name;
                    if (views.size() > 1) {
                        auto stem = core::path_to_utf8(name.stem()) + views[j].suffix;
                        while (!reserveStem(stem))
                            stem += "_";
                        dest = core::utf8_to_path(stem);
                        dest += name.extension();
                    }
                    outputs.push_back(images_dir / dest);
                    masks.push_back(masks_dir / dest.stem().concat(".png"));
                    if (!split)
                        continue;
                    if (views.size() == 1) {
                        expanded.push_back(std::move(image));
                        continue;
                    }
                    auto& out = expanded.emplace_back();
                    out.virtual_view = true;
                    out.name = core::path_to_utf8(dest);
                    out.camera_id = viewId(image.camera_id, j);
                    // The planner stores view-to-source row-major. GLM reads its transpose.
                    const glm::dmat3 rotation(glm::make_mat3(views[j].params.view_rotation));
                    const auto& q = image.qvec;
                    const auto r = glm::normalize(glm::quat_cast(rotation) * glm::dquat(q[0], q[1], q[2], q[3]));
                    out.qvec = {r.w, r.x, r.y, r.z};
                    const auto t = rotation * glm::make_vec3(image.tvec.data());
                    out.tvec = {t.x, t.y, t.z};
                }
                undistortExportedImage(images_dir / name, views, outputs, false, stop);
                if (core::native_fs::is_regular_file(mask_path))
                    undistortExportedImage(mask_path, views, masks, true, stop);
                if (progress && !stop.stop_requested())
                    progress(DatasetExportPhase::Undistort, ++done, total);
            }
            if (split) {
                images = std::move(expanded);
                for (size_t i = 0; i < images.size(); ++i)
                    images[i].id = static_cast<uint32_t>(i + 1);
            }
            std::vector<ExportedCameraMaskEntry> entries;
            for (const auto& entry : camera_masks) {
                const auto& views = maps.at(entry.camera_id - 1);
                if (views.size() <= 1) {
                    if (!views.empty())
                        undistortExportedImage(entry.file, views, {entry.file}, true, stop);
                    entries.push_back(entry);
                    continue;
                }
                std::vector<std::filesystem::path> targets;
                for (size_t j = 0; j < views.size(); ++j) {
                    const auto id = viewId(entry.camera_id, j);
                    const auto file = entry.file.parent_path() / std::format("view_{}.png", id);
                    targets.push_back(file);
                    entries.push_back({id, std::to_string(id), file});
                }
                undistortExportedImage(entry.file, views, targets, true, stop);
            }
            camera_masks = std::move(entries);
        }
    } // namespace

    InMemoryHandoffResult buildLoadedSceneFromSnapshot(
        const Snapshot& state,
        const std::filesystem::path& image_cache_dir,
        const PointCloudPruneOptions& prune_options,
        const DatasetFrameSelectionOptions& frame_selection,
        std::unordered_map<uint32_t, float>* sharpness_cache,
        const DatasetExportProgress& progress, const bool persist_dataset,
        const std::optional<glm::dmat4>& output_transform,
        const std::stop_token stop) {
        throwIfExportCancelled(stop);
        ExportOperatorMasks operator_masks(state, frame_selection, stop);
        const DatasetPlacement placement(output_transform);
        if (persist_dataset) {
            std::error_code ec;
            if (image_cache_dir.empty() ||
                lfs::core::native_fs::directory_iterator(image_cache_dir, ec) != std::filesystem::directory_iterator{} ||
                ec) {
                throw std::invalid_argument("Persistent SLAM handoff requires an empty staging directory");
            }
        }
        const auto began = std::chrono::steady_clock::now();
        const auto report = [&](DatasetExportPhase phase, size_t done = 0, size_t total = 0) {
            if (progress && !stop.stop_requested())
                progress(phase, done, total);
        };
        report(DatasetExportPhase::Preparing);
        const auto file_exists = [](const std::filesystem::path& p) {
            if (p.empty())
                return false;
            std::error_code ec;
            return lfs::core::native_fs::is_regular_file(p, ec);
        };

        std::map<std::filesystem::path, bool> video_files;
        const auto video_exists = [&](const std::filesystem::path& path) {
            const auto [it, inserted] = video_files.try_emplace(path);
            if (inserted)
                it->second = file_exists(path);
            return it->second;
        };
        const bool multi_video = hasMultipleSourceVideos(state);
        const auto candidate_storage = buildExportCandidatePool(state, frame_selection);
        auto candidates = collectEligibleExportSamples(state, candidate_storage, /*require_panorama_faces=*/true);
        if (frame_selection.enabled && candidates.size() > 2) {
            const auto proposal = proposeDatasetKeyframes(state, frame_selection, sharpness_cache, progress, stop);
            std::unordered_set<uint32_t> keep_ids(
                proposal.selected_camera_ids.begin(), proposal.selected_camera_ids.end());
            std::vector<const CameraSample*> filtered;
            filtered.reserve(proposal.selected_camera_ids.size());
            for (const auto* s : candidates) {
                if (keep_ids.contains(s->id))
                    filtered.push_back(s);
            }
            if (filtered.size() >= 2) {
                LOG_INFO("In-memory SLAM handoff: frame selection kept {} / {} frames (auto_target={}, {} blurry, {} spatially redundant skipped; median sharpness {:.2f})",
                         proposal.proposed_keyframes, proposal.total_keyframes, proposal.auto_target_frames,
                         proposal.blurry_rejected, proposal.spatial_rejected, proposal.median_sharpness);
                candidates = std::move(filtered);
            }
        }

        const glm::dmat3 R_align = state.outputAlignment();
        std::map<ColmapCameraKey, uint32_t> camera_ids;
        std::vector<io::ColmapBinaryCameraRecord> cam_records;
        std::vector<ColmapImage> images;
        std::unordered_set<std::string> seen_names;
        const auto stem_less = [](const std::filesystem::path& a, const std::filesystem::path& b) {
#ifdef _WIN32
            return CompareStringOrdinal(a.c_str(), -1, b.c_str(), -1, TRUE) == CSTR_LESS_THAN;
#else
            return std::lexicographical_compare(a.native().begin(), a.native().end(),
                                                b.native().begin(), b.native().end(),
                                                [](unsigned char lhs, unsigned char rhs) {
                                                    return std::tolower(lhs) < std::tolower(rhs);
                                                });
#endif
        };
        std::set<std::filesystem::path, decltype(stem_less)> seen_stems(stem_less);
        images.reserve(candidates.size());

        for (const auto* sample : candidates) {
            if (!matrixFinite(sample->rotation) || !vectorFinite(sample->center))
                continue;
            const auto sample_video_path = resolveSampleVideo(state, *sample).path;
            const bool sample_have_video = video_exists(sample_video_path);
            int width = 0, height = 0, sensor_width = 0, sensor_height = 0;
            const int sample_disp_rot =
                sample->source_display_rotation >= 0 ? sample->source_display_rotation : state.display_rotation;
            const int sample_cw_turns =
                (!sample->depth_rectified && state.lens_count != 2) ? normalizedClockwiseTurns(sample_disp_rot) : 0;

            ColmapCameraKey key;
            if (sample->colmap_model_id > 0 && !sample->colmap_params.empty() &&
                sample->colmap_width > 0 && sample->colmap_height > 0) {
                width = sensor_width = sample->colmap_width;
                height = sensor_height = sample->colmap_height;
                key.model_id = sample->colmap_model_id;
                key.params = sample->colmap_params;
                if (sample_cw_turns > 0) {
                    const bool single_focal =
                        key.model_id == 0 || key.model_id == 2 || key.model_id == 3 ||
                        key.model_id == 8 || key.model_id == 9;
                    const bool dual_focal =
                        key.model_id == 1 || key.model_id == 4 || key.model_id == 5 ||
                        key.model_id == 6 || key.model_id == 7 || key.model_id == 10;
                    const bool has_tangential_67 =
                        (key.model_id == 4 || key.model_id == 6 || key.model_id == 10) && key.params.size() >= 8;
                    if (single_focal && key.params.size() >= 3) {
                        for (int turn = 0; turn < sample_cw_turns; ++turn) {
                            const double old_cx = key.params[1];
                            key.params[1] = double(height) - key.params[2];
                            key.params[2] = old_cx;
                            std::swap(width, height);
                        }
                    } else if (dual_focal && key.params.size() >= 4) {
                        for (int turn = 0; turn < sample_cw_turns; ++turn) {
                            const double old_cx = key.params[2];
                            key.params[2] = double(height) - key.params[3];
                            key.params[3] = old_cx;
                            std::swap(key.params[0], key.params[1]);
                            std::swap(width, height);
                            if (has_tangential_67) {
                                const double old_p1 = key.params[6];
                                key.params[6] = key.params[7];
                                key.params[7] = -old_p1;
                            }
                        }
                    } else {
                        continue;
                    }
                }
                key.width = static_cast<uint64_t>(width);
                key.height = static_cast<uint64_t>(height);
            } else {
                const int base_w = sample->image_width > 0 ? sample->image_width : state.image_width;
                const int base_h = sample->image_height > 0 ? sample->image_height : state.image_height;
                if (base_w <= 0 || base_h <= 0)
                    continue;

                const int sample_src_w =
                    sample->source_image_width > 0 ? sample->source_image_width : state.source_image_width;
                const int sample_src_h =
                    sample->source_image_height > 0 ? sample->source_image_height : state.source_image_height;
                const bool upgrade_mono_native =
                    !sample->depth_rectified &&
                    (sample_have_video || file_exists(sample->source_image_path)) &&
                    sample_src_w > 0 && sample_src_h > 0 &&
                    (sample_src_w > base_w || sample_src_h > base_h);
                width = sensor_width = upgrade_mono_native ? sample_src_w : base_w;
                height = sensor_height = upgrade_mono_native ? sample_src_h : base_h;

                double fx = 0.0, fy = 0.0, cx = 0.0, cy = 0.0;
                int intr_w = base_w, intr_h = base_h;
                if (sample->fx > 0.0 && sample->fy > 0.0) {
                    fx = sample->fx;
                    fy = sample->fy;
                    cx = sample->cx;
                    cy = sample->cy;
                    intr_w = sample->image_width > 0 ? sample->image_width : base_w;
                    intr_h = sample->image_height > 0 ? sample->image_height : base_h;
                } else if (state.fx > 0.0 && state.fy > 0.0) {
                    fx = state.fx;
                    fy = state.fy;
                    cx = state.cx;
                    cy = state.cy;
                    intr_w = state.image_width > 0 ? state.image_width : base_w;
                    intr_h = state.image_height > 0 ? state.image_height : base_h;
                } else {
                    continue;
                }
                if (intr_w <= 0 || intr_h <= 0)
                    continue;
                const double sx = double(width) / double(intr_w);
                const double sy = double(height) / double(intr_h);
                fx *= sx;
                fy *= sy;
                double colmap_cx = (cx + 0.5) * sx;
                double colmap_cy = (cy + 0.5) * sy;
                double p1 = state.tangential_distortion[0];
                double p2 = state.tangential_distortion[1];
                for (int turn = 0; turn < sample_cw_turns; ++turn) {
                    const double old_cx = colmap_cx;
                    colmap_cx = double(height) - colmap_cy;
                    colmap_cy = old_cx;
                    std::swap(fx, fy);
                    std::swap(width, height);
                    const double old_p1 = p1;
                    p1 = p2;
                    p2 = -old_p1;
                }
                if (!std::isfinite(fx) || !std::isfinite(fy) || !std::isfinite(colmap_cx) || !std::isfinite(colmap_cy) ||
                    !(fx > 0.0) || !(fy > 0.0))
                    continue;
                key.width = static_cast<uint64_t>(width);
                key.height = static_cast<uint64_t>(height);
                if (sample->depth_rectified) {
                    key.model_id = 1;
                    key.params = {fx, fy, colmap_cx, colmap_cy};
                } else if (state.fisheye) {
                    key.model_id = 5;
                    key.params = {fx, fy, colmap_cx, colmap_cy,
                                  state.radial_distortion[0], state.radial_distortion[1],
                                  state.radial_distortion[2], state.radial_distortion[3]};
                } else {
                    const bool has_k3 = std::abs(state.radial_distortion[2]) > 1e-12;
                    const bool has_dist =
                        std::abs(state.radial_distortion[0]) > 1e-12 ||
                        std::abs(state.radial_distortion[1]) > 1e-12 ||
                        has_k3 || std::abs(p1) > 1e-12 || std::abs(p2) > 1e-12;
                    if (has_k3) {
                        key.model_id = 6; // FULL_OPENCV
                        key.params = {fx, fy, colmap_cx, colmap_cy,
                                      state.radial_distortion[0], state.radial_distortion[1],
                                      p1, p2,
                                      state.radial_distortion[2], 0.0, 0.0, 0.0};
                    } else if (has_dist) {
                        key.model_id = 4;
                        key.params = {fx, fy, colmap_cx, colmap_cy,
                                      state.radial_distortion[0], state.radial_distortion[1], p1, p2};
                    } else {
                        key.model_id = 1;
                        key.params = {fx, fy, colmap_cx, colmap_cy};
                    }
                }
            }

            std::string filename;
            if (state.lens_count >= 2 && !sample->depth_rectified) {
                std::string ext = ".jpg";
                if (!sample->source_image_path.empty() && sample->source_image_path.has_extension())
                    ext = core::path_to_utf8(sample->source_image_path.extension());
                filename = multi_video
                               ? std::format("clip{:02}_rig_{:012}_lens{}{}",
                                             sample->source_video_index, sample->pair_index, sample->lens_index + 1, ext)
                               : std::format("rig_{:012}_lens{}{}", sample->pair_index, sample->lens_index + 1, ext);
            } else if (!sample->image_path.empty()) {
                filename = core::path_to_utf8(sample->image_path.filename());
            } else if (!sample->source_image_path.empty()) {
                filename = core::path_to_utf8(sample->source_image_path.filename());
            } else {
                const uint64_t ts_us = static_cast<uint64_t>(std::llround(std::max(0.0, sample->timestamp) * 1e6));
                const uint64_t stem_id = sample->id >= 0x80000000u ? ts_us : uint64_t(sample->id);
                filename = multi_video
                               ? std::format("clip{:02}_frame_{:012}.jpg", sample->source_video_index, stem_id)
                               : std::format("frame_{:012}.jpg", stem_id);
            }
            if (multi_video) {
                const std::string prefix = std::format("clip{:02}_", sample->source_video_index);
                if (!filename.starts_with(prefix))
                    filename = prefix + filename;
            }
            if (persist_dataset && !filename.empty()) {
                auto named = core::utf8_to_path(filename);
                if (file_exists(sample->source_image_path) && sample->source_image_path.has_extension())
                    named.replace_extension(sample->source_image_path.extension());
                const auto stem = named.stem();
                const auto extension = named.extension();
                for (size_t suffix = 2; !seen_stems.insert(named.stem()).second; ++suffix) {
                    named = stem;
                    named += core::utf8_to_path(std::format("_{}", suffix));
                    named += extension;
                }
                filename = core::path_to_utf8(named);
            }
            if (!filename.empty() && seen_names.contains(filename)) {
                filename = std::format("frame_{:012}_{}.jpg",
                                       static_cast<uint64_t>(std::llround(std::max(0.0, sample->timestamp) * 1e6)),
                                       sample->id);
            }
            if (filename.empty() || !seen_names.insert(filename).second)
                continue;

            const glm::dmat3 R_disp_from_sens = displayFromSensorRotation(sample_cw_turns);
            const glm::dmat3 R_c2w_out = R_align * sample->rotation * glm::transpose(R_disp_from_sens);
            const glm::dvec3 C_out = R_align * sample->center;
            const glm::dmat3 R_w2c = glm::transpose(R_c2w_out);
            const glm::dvec3 t_w2c = -(R_w2c * C_out);
            glm::dquat q = glm::quat_cast(R_w2c);
            const double q_norm = std::sqrt(q.w * q.w + q.x * q.x + q.y * q.y + q.z * q.z);
            if (!std::isfinite(q_norm) || q_norm < 1e-12 || !vectorFinite(t_w2c))
                continue;
            q.w /= q_norm;
            q.x /= q_norm;
            q.y /= q_norm;
            q.z /= q_norm;

            const bool handoff_has_rs =
                std::isfinite(state.rolling_shutter_readout_s) && std::abs(state.rolling_shutter_readout_s) > 1e-6;
            if (handoff_has_rs)
                key.shutter_cw_turns = sample_cw_turns;
            auto [it, inserted] = camera_ids.emplace(key, static_cast<uint32_t>(cam_records.size() + 1));
            if (inserted)
                cam_records.push_back(io::ColmapBinaryCameraRecord{it->second, key.model_id, key.width, key.height, key.params});

            ColmapImage img;
            img.id = static_cast<uint32_t>(images.size() + 1);
            img.camera_id = it->second;
            img.qvec = {q.w, q.x, q.y, q.z};
            img.tvec = {t_w2c.x, t_w2c.y, t_w2c.z};
            img.name = filename;
            img.source_video_path = sample_video_path;
            img.source_image_path = sample->source_image_path;
            img.staged_path = sample->image_path;
            img.source_mask_path = sample->source_mask_path;
            img.source_pts = sample->source_pts;
            img.timestamp = sample->source_local_timestamp >= 0.0 ? sample->source_local_timestamp : sample->timestamp;
            img.video_stream_index = sample->video_stream_index;
            img.lens_index = sample->lens_index;
            img.rotate_cw_turns = sample_cw_turns;
            attachRollingShutterMotion(img, *sample, R_disp_from_sens);
            attachValidMasks(img, *sample);
            attachSparseObservations(img, *sample, state, sensor_width, sensor_height);
            images.push_back(std::move(img));
        }

        if (images.size() < 2) {
            throw std::runtime_error(std::format(
                "Cannot build in-memory 3DGS dataset: only {} valid keyframe image(s) available (need at least 2)",
                images.size()));
        }

        InMemoryHandoffResult result;
        std::filesystem::path cache_dir = image_cache_dir;
        bool cache_created = false;
        static std::atomic<uint64_t> handoff_serial{0};
        auto ensure_cache_dir = [&]() -> const std::filesystem::path& {
            if (cache_dir.empty()) {
                const auto stamp = static_cast<uint64_t>(
                    std::chrono::steady_clock::now().time_since_epoch().count());
                const uint64_t seq = handoff_serial.fetch_add(1, std::memory_order_relaxed);
                cache_dir = lfs::core::native_fs::temp_directory_path() /
                            std::format("lichtfeld_slam_handoff_{}_{}", stamp, seq);
            }
            if (!cache_created) {
                lfs::core::native_fs::create_directories(cache_dir);
                cache_created = true;
            }
            return cache_dir;
        };

        // Pass 1: resolve full-resolution image paths. Never pass a low-res GUI frustum
        // preview thumbnail (staged_path) when native frames can be extracted from source_video_path!
        std::vector<std::filesystem::path> resolved_image_paths(images.size());
        std::vector<int> resolved_widths(images.size(), 0);
        std::vector<int> resolved_heights(images.size(), 0);
        VideoExtractGroups video_extract_groups;
        size_t materialized = 0;
        report(DatasetExportPhase::Images, 0, images.size());

        for (size_t i = 0; i < images.size(); ++i) {
            throwIfExportCancelled(stop);
            const auto& img = images[i];
            const auto& cam_rec = cam_records[img.camera_id - 1];
            const int expected_w = static_cast<int>(cam_rec.width);
            const int expected_h = static_cast<int>(cam_rec.height);
            const int expected_raw_w = (img.rotate_cw_turns % 2 != 0) ? expected_h : expected_w;
            const int expected_raw_h = (img.rotate_cw_turns % 2 != 0) ? expected_w : expected_h;

            if (file_exists(img.source_image_path)) {
                throwIfExportCancelled(stop);
                operator_masks.apply(images[i], {}, img.source_image_path);
                if (img.rotate_cw_turns == 0) {
                    resolved_image_paths[i] = img.source_image_path;
                } else {
                    const auto dest = ensure_cache_dir() / "images" / core::utf8_to_path(img.name);
                    lfs::core::native_fs::create_directories(dest.parent_path());
                    rotateImageFileClockwise(img.source_image_path, dest, img.rotate_cw_turns);
                    resolved_image_paths[i] = dest;
                }
                report(DatasetExportPhase::Images, ++materialized, images.size());
                continue;
            }

            const bool sample_have_video = video_exists(img.source_video_path);
            bool staged_is_native = false;
            int staged_w = 0, staged_h = 0;
            const bool have_staged = file_exists(img.staged_path);
            if (have_staged) {
                try {
                    const auto [iw, ih, ic] = core::get_image_info(img.staged_path);
                    (void)ic;
                    staged_w = iw;
                    staged_h = ih;
                    if (!sample_have_video && img.source_video_path.empty()) {
                        staged_is_native = (iw > 0 && ih > 0);
                    } else {
                        staged_is_native = (iw == expected_raw_w && ih == expected_raw_h);
                    }
                } catch (const std::exception& e) {
                    LOG_WARN("In-memory handoff could not inspect staged image '{}': {}",
                             core::path_to_utf8(img.staged_path), e.what());
                    staged_is_native = false;
                }
            }
            if (!staged_is_native && !sample_have_video && !img.source_video_path.empty() &&
                have_staged) {
                throw std::runtime_error(std::format(
                    "Cannot build in-memory 3DGS dataset: staged image '{}' ({}x{}) does not match camera geometry ({}x{}) and source video '{}' is unavailable",
                    core::path_to_utf8(img.staged_path), staged_w, staged_h, expected_raw_w, expected_raw_h,
                    core::path_to_utf8(img.source_video_path)));
            }

            if (staged_is_native) {
                throwIfExportCancelled(stop);
                operator_masks.apply(images[i], {}, img.staged_path);
                if (img.rotate_cw_turns == 0) {
                    resolved_image_paths[i] = img.staged_path;
                    resolved_widths[i] = staged_w;
                    resolved_heights[i] = staged_h;
                } else {
                    const auto dest = ensure_cache_dir() / "images" / core::utf8_to_path(img.name);
                    lfs::core::native_fs::create_directories(dest.parent_path());
                    rotateImageFileClockwise(img.staged_path, dest, img.rotate_cw_turns);
                    resolved_image_paths[i] = dest;
                    resolved_widths[i] = (img.rotate_cw_turns % 2 != 0) ? staged_h : staged_w;
                    resolved_heights[i] = (img.rotate_cw_turns % 2 != 0) ? staged_w : staged_h;
                }
                report(DatasetExportPhase::Images, ++materialized, images.size());
            } else if (sample_have_video) {
                const auto group_key = std::make_pair(core::path_to_utf8(img.source_video_path), img.video_stream_index);
                auto& group = video_extract_groups[group_key];
                if (group.video_path.empty()) {
                    group.video_path = img.source_video_path;
                    group.stream_index = img.video_stream_index;
                }
                group.indices.push_back(i);
            }
        }

        // Pass 2: materialize native-resolution video frames into the handoff cache (still zero COLMAP/PLY I/O).
        throwIfExportCancelled(stop);
        auto exif = buildOsmoExifPlan(
            images, video_extract_groups,
            [&](const size_t idx) { return resolved_image_paths[idx]; }, stop);
        const auto handoff_extract_start = std::chrono::steady_clock::now();
        if (!video_extract_groups.empty()) {
            const auto images_dir = ensure_cache_dir() / "images";
            lfs::core::native_fs::create_directories(images_dir);
            const VideoColorMatrix cm = parseColorMatrix(state.source_color_matrix);
            const size_t num_writers = nativeImageWriterCount();
            const size_t max_in_flight = std::min<size_t>(16, num_writers * 2);
            BoundedImageWriter writer(num_writers, max_in_flight, /*quality=*/95, stop);
            std::vector<NativeVideoExtractBatch> batches;
            batches.reserve(video_extract_groups.size());
            for (const auto& [group_key, group] : video_extract_groups) {
                (void)group_key;
                NativeVideoExtractBatch batch;
                batch.source = group.video_path;
                batch.video_stream_index =
                    group.stream_index >= 0 ? std::optional<int>(group.stream_index) : std::nullopt;
                batch.requests.reserve(group.indices.size());
                for (const size_t idx : group.indices)
                    batch.requests.push_back({uint64_t(idx), images[idx].timestamp, images[idx].source_pts});
                LOG_INFO("In-memory handoff: extracting {} native-resolution frame(s) from stream {} of '{}'",
                         batch.requests.size(), group.stream_index, core::path_to_utf8(group.video_path.filename()));
                batches.push_back(std::move(batch));
            }
            std::mutex progress_mutex;
            extractNativeVideoBatches(
                std::move(batches), cm,
                [&](uint64_t user_id, const core::Tensor& rgb_frame) {
                    if (stop.stop_requested())
                        return;
                    const size_t idx = size_t(user_id);
                    if (idx >= images.size() || !rgb_frame.is_valid())
                        return;
                    const auto lens_rgb = nativeLensView(rgb_frame, state, images[idx].lens_index);
                    operator_masks.apply(images[idx], lens_rgb);
                    const auto oriented = images[idx].rotate_cw_turns
                                              ? rotateImageU8Clockwise(lens_rgb, images[idx].rotate_cw_turns)
                                              : lens_rgb;
                    const auto dest = images_dir / core::utf8_to_path(images[idx].name);
                    resolved_image_paths[idx] = dest;
                    resolved_heights[idx] = static_cast<int>(oriented.shape()[0]);
                    resolved_widths[idx] = static_cast<int>(oriented.shape()[1]);
                    writer.push(dest, oriented, std::move(exif.app1[idx]));
                    std::lock_guard lock(progress_mutex);
                    ++materialized;
                    report(DatasetExportPhase::Images, materialized, images.size());
                },
                stop, state.packed_fisheye.has_value(), /*keep_decoded_device=*/false, num_writers,
                state.tracking_color, state.resolved_video_colors);
            writer.finish();
            throwIfExportCancelled(stop);
            writer.rethrowIfError();
            report(DatasetExportPhase::Images, materialized, images.size());
            const double extract_s = std::chrono::duration<double>(
                                         std::chrono::steady_clock::now() - handoff_extract_start)
                                         .count();
            LOG_INFO("In-memory handoff: materialized {} native image(s) in {:.2f}s", materialized, extract_s);
        }
        operator_masks.finish();

        injectOsmoExifForExportedImages(exif, stop);

        std::vector<std::shared_ptr<core::Camera>> out_cameras;
        out_cameras.reserve(images.size());
        std::vector<size_t> out_image_indices;
        out_image_indices.reserve(images.size());
        std::vector<io::ColmapBinaryCameraRecord> persistent_cameras;
        std::vector<io::ColmapBinaryImageRecord> persistent_images;
        std::vector<ColmapImage> persistent_src_images;
        std::vector<RollingShutterViewRecord> persistent_rs_views;
        std::map<std::tuple<uint32_t, int, int>, uint32_t> persistent_camera_ids;
        const bool has_rolling_shutter =
            std::isfinite(state.rolling_shutter_readout_s) && std::abs(state.rolling_shutter_readout_s) > 1e-6;
        if (has_rolling_shutter)
            fillMissingRollingShutterKinematics(images, state, candidate_storage);
        io::UndistortionCache undistortions;
        glm::dvec3 cam_centroid(0.0);
        glm::dvec3 cam_min(std::numeric_limits<double>::infinity());
        glm::dvec3 cam_max(-std::numeric_limits<double>::infinity());
        std::unordered_map<MaskCacheKey, std::filesystem::path, MaskCacheKeyHash> mask_cache;
        const bool report_masks = progress && std::any_of(images.begin(), images.end(), [](const ColmapImage& img) {
                                      return !img.source_mask_path.empty() || img.hasValidMask();
                                  });
        size_t handoff_completed_masks = 0;
        std::mutex handoff_mask_progress_mutex;
        const auto advance_handoff_mask_progress = [&] {
            if (!report_masks)
                return;
            const std::lock_guard lock(handoff_mask_progress_mutex);
            ++handoff_completed_masks;
            report(DatasetExportPhase::Masks, std::min(handoff_completed_masks, images.size()), images.size());
        };
        std::vector<FrameMaskJob> frame_masks;
        if (report_masks)
            report(DatasetExportPhase::Masks, 0, images.size());

        // Resolve final image dimensions and unified output camera IDs up front so in-memory
        // cameras, persisted COLMAP cameras.bin/images.bin, and exported camera_masks/ selectors
        // always share the exact same camera IDs even if an early frame fails to materialize or
        // images under the same base camera_id differ in dimensions.
        std::vector<uint8_t> image_ready(images.size(), 0);
        std::vector<uint32_t> resolved_camera_ids(images.size(), 0);
        std::map<std::tuple<uint32_t, int, int>, uint32_t> unified_camera_ids;
        for (size_t i = 0; i < images.size(); ++i) {
            throwIfExportCancelled(stop);
            const auto& img = images[i];
            const auto& cam_rec = cam_records[img.camera_id - 1];
            const auto& resolved_image_path = resolved_image_paths[i];
            if (resolved_image_path.empty() || !file_exists(resolved_image_path))
                continue;
            int actual_w = resolved_widths[i];
            int actual_h = resolved_heights[i];
            if (actual_w <= 0 || actual_h <= 0) {
                try {
                    const auto [iw, ih, ic] = core::get_image_info(resolved_image_path);
                    (void)ic;
                    actual_w = iw;
                    actual_h = ih;
                } catch (const std::exception& e) {
                    if (persist_dataset)
                        throw std::runtime_error(std::format("Cannot inspect image '{}': {}",
                                                             core::path_to_utf8(resolved_image_path), e.what()));
                    LOG_WARN("In-memory handoff could not inspect resolved image '{}': {}",
                             core::path_to_utf8(resolved_image_path), e.what());
                    actual_w = static_cast<int>(cam_rec.width);
                    actual_h = static_cast<int>(cam_rec.height);
                }
            }
            if (actual_w <= 0 || actual_h <= 0)
                continue;
            resolved_widths[i] = actual_w;
            resolved_heights[i] = actual_h;
            const auto [cam_it, _] = unified_camera_ids.try_emplace(
                std::tuple{img.camera_id, actual_w, actual_h},
                static_cast<uint32_t>(unified_camera_ids.size() + 1));
            resolved_camera_ids[i] = cam_it->second;
            image_ready[i] = 1;
        }

        const auto exported_static_masks = exportStaticCameraMasksForCameras(
            state, images,
            [&](const size_t idx) -> std::tuple<uint32_t, int, int> {
                if (!image_ready[idx])
                    return {0u, 0, 0};
                return {resolved_camera_ids[idx], resolved_widths[idx], resolved_heights[idx]};
            },
            [&] { return ensure_cache_dir() / "camera_masks"; },
            /*strict_write=*/persist_dataset, stop);
        if (!exported_static_masks.entries.empty())
            writeExportMaskManifest(exported_static_masks.entries.front().file.parent_path(), exported_static_masks.entries, persist_dataset);
        result.camera_masks.reserve(exported_static_masks.entries.size());
        for (const auto& entry : exported_static_masks.entries) {
            result.camera_masks.push_back(core::param::CameraMaskSpec{
                .camera = entry.selector,
                .file = entry.file,
            });
        }

        for (size_t i = 0; i < images.size(); ++i) {
            throwIfExportCancelled(stop);
            if (!image_ready[i])
                continue;
            auto& img = images[i];
            const uint32_t output_camera_id = resolved_camera_ids[i];
            const auto& cam_rec = cam_records[img.camera_id - 1];
            auto& resolved_image_path = resolved_image_paths[i];
            const int actual_w = resolved_widths[i];
            const int actual_h = resolved_heights[i];

            auto decoded = decodeColmapCameraParams(cam_rec, persist_dataset);
            if (actual_w != static_cast<int>(cam_rec.width) || actual_h != static_cast<int>(cam_rec.height)) {
                const double sx = double(actual_w) / std::max(1.0, double(cam_rec.width));
                const double sy = double(actual_h) / std::max(1.0, double(cam_rec.height));
                decoded.fx *= sx;
                decoded.fy *= sy;
                decoded.cx *= sx;
                decoded.cy *= sy;
            }

            std::string published_name = img.name;
            if (persist_dataset) {
                auto named = core::utf8_to_path(img.name);
                named.replace_extension(resolved_image_path.extension());
                published_name = core::path_to_utf8(named);
                if (!img.source_mask_path.empty() && !file_exists(img.source_mask_path))
                    throw std::runtime_error(std::format("{}: {}", LOC("io.mask_decode_failed"),
                                                         core::path_to_utf8(img.source_mask_path)));
            }

            // Materialize mask lazily (O(1) temporary RAM) guaranteeing exact mask_w == actual_w && mask_h == actual_h.
            std::filesystem::path resolved_mask_path;
            core::Tensor in_memory_mask;
            const auto static_cam_it = exported_static_masks.by_camera_id.find(output_camera_id);
            const bool has_exported_static_camera_mask = static_cam_it != exported_static_masks.by_camera_id.end();
            const bool static_only_camera_mask =
                has_exported_static_camera_mask && imageHasOnlyStaticCameraMask(img, true);
            const auto mask_path = [&] {
                const auto directory = ensure_cache_dir() / "masks";
                lfs::core::native_fs::create_directories(directory);
                return directory / core::utf8_to_path(img.name).stem().concat(".png");
            };
            bool deferred_frame_mask = false;
            bool mask_written_now = false;
            bool source_handled = false;
            const bool has_tensor_mask = img.hasValidMask();
            if (static_only_camera_mask) {
                if (persist_dataset) {
                    const auto masks_dir = ensure_cache_dir() / "masks";
                    lfs::core::native_fs::create_directories(masks_dir);
                    const auto disk_mask = masks_dir / core::utf8_to_path(img.name).stem().concat(".png");
                    stageImageFile(static_cam_it->second.file, disk_mask, /*allow_hardlink=*/false);
                }
                ++result.mask_count;
                mask_written_now = true;
                source_handled = true;
            } else if (!img.source_mask_path.empty() && file_exists(img.source_mask_path)) {
                std::string ext = core::path_to_utf8(img.source_mask_path.extension());
                std::transform(ext.begin(), ext.end(), ext.begin(), [](unsigned char c) { return char(std::tolower(c)); });
                bool direct_ok = false;
                if (ext == ".png" && img.rotate_cw_turns == 0 && !has_tensor_mask) {
                    if (persist_dataset) {
                        // Decode pixel payload so corrupt/truncated same-size PNGs cannot pass header checks.
                        auto [data, mw, mh, mc] = core::load_image(img.source_mask_path);
                        (void)mc;
                        if (!data || mw <= 0 || mh <= 0) {
                            if (data)
                                core::free_image(data);
                            throw std::runtime_error(std::format("{}: {}", LOC("io.mask_decode_failed"),
                                                                 core::path_to_utf8(img.source_mask_path)));
                        }
                        core::free_image(data);
                        direct_ok = (mw == actual_w && mh == actual_h);
                    } else {
                        try {
                            const auto [mw, mh, mc] = core::get_image_info(img.source_mask_path);
                            (void)mc;
                            direct_ok = (mw == actual_w && mh == actual_h);
                        } catch (const std::exception& e) {
                            LOG_WARN("In-memory handoff could not inspect source mask '{}': {}",
                                     core::path_to_utf8(img.source_mask_path), e.what());
                            direct_ok = false;
                        }
                    }
                }
                if (direct_ok) {
                    resolved_mask_path = img.source_mask_path;
                    ++result.mask_count;
                    mask_written_now = true;
                    source_handled = true;
                } else {
                    unsigned char* data = nullptr;
                    int mw = 0, mh = 0, mc = 0;
                    try {
                        std::tie(data, mw, mh, mc) = core::load_image(img.source_mask_path);
                    } catch (const std::exception& e) {
                        if (persist_dataset)
                            throw std::runtime_error(std::format("{}: {} ({})", LOC("io.mask_decode_failed"),
                                                                 core::path_to_utf8(img.source_mask_path), e.what()));
                        LOG_WARN("In-memory handoff could not decode source mask '{}': {}; preserving capture mask layer if available",
                                 core::path_to_utf8(img.source_mask_path), e.what());
                        data = nullptr;
                    }
                    if (data && mw > 0 && mh > 0) {
                        auto gray_t = core::Tensor::empty({size_t(mh), size_t(mw)}, core::Device::CPU, core::DataType::UInt8);
                        uint8_t* gray = gray_t.ptr<uint8_t>();
                        for (size_t k = 0; k < size_t(mw) * size_t(mh); ++k)
                            gray[k] = data[k * size_t(mc)] > 127 ? 255 : 0;
                        core::free_image(data);
                        auto oriented = img.rotate_cw_turns ? rotateImageU8Clockwise(gray_t, img.rotate_cw_turns) : gray_t;
                        if (has_tensor_mask) {
                            const auto combined_valid = materializeCombinedValidMask(img);
                            if (combined_valid.is_valid())
                                oriented = composeBinaryValidMasks(oriented, combined_valid);
                        }
                        const int omw = static_cast<int>(oriented.shape()[1]);
                        const int omh = static_cast<int>(oriented.shape()[0]);
                        const auto resized = resizeMaskNearestU8(oriented.ptr<uint8_t>(), omw, omh, actual_w, actual_h);
                        resolved_mask_path = mask_path();
                        if (core::save_png(resolved_mask_path, resized.data(), actual_w, actual_h, 1, 8, 1)) {
                            ++result.mask_count;
                            mask_written_now = true;
                            source_handled = true;
                        } else if (persist_dataset) {
                            throw std::runtime_error(LOCF("capture.export_mask_write_failed",
                                                          core::path_to_utf8(resolved_mask_path)));
                        } else {
                            // Preserve the composed mask in memory if cache disk write fails.
                            in_memory_mask = core::Tensor::empty(
                                {static_cast<size_t>(actual_h), static_cast<size_t>(actual_w)},
                                core::Device::CPU, core::DataType::UInt8);
                            std::memcpy(in_memory_mask.ptr<uint8_t>(), resized.data(), resized.size());
                            LOG_WARN("In-memory handoff could not write composed mask '{}'; preserved mask in memory",
                                     core::path_to_utf8(resolved_mask_path));
                            resolved_mask_path.clear();
                            ++result.mask_count;
                            mask_written_now = true;
                            source_handled = true;
                        }
                    } else if (data) {
                        core::free_image(data);
                        if (persist_dataset)
                            throw std::runtime_error(std::format("{}: {}", LOC("io.mask_decode_failed"),
                                                                 core::path_to_utf8(img.source_mask_path)));
                        LOG_WARN("In-memory handoff decoded empty source mask '{}'; preserving capture mask layer if available",
                                 core::path_to_utf8(img.source_mask_path));
                    }
                }
            }
            if (!source_handled && img.capture_masks) {
                resolved_mask_path = mask_path();
                deferred_frame_mask = true;
                ++result.mask_count;
            } else if (!source_handled && has_tensor_mask) {
                const MaskCacheKey key{
                    img.valid_mask.is_valid() ? img.valid_mask.data_ptr() : nullptr,
                    img.secondary_valid_mask.is_valid() ? img.secondary_valid_mask.data_ptr() : nullptr,
                    img.rotate_cw_turns, actual_w, actual_h};
                auto cached = mask_cache.find(key);
                if (cached != mask_cache.end()) {
                    if (!cached->second.empty()) {
                        resolved_mask_path = cached->second;
                        ++result.mask_count;
                        mask_written_now = true;
                    }
                } else {
                    const auto mask = renderValidMask(img, actual_w, actual_h);
                    if (!mask.is_valid()) {
                        mask_cache[key] = std::filesystem::path{};
                    } else {
                        resolved_mask_path = mask_path();
                        if (core::save_png(resolved_mask_path, mask.ptr<uint8_t>(), actual_w, actual_h, 1, 8, 1)) {
                            mask_cache[key] = resolved_mask_path;
                            ++result.mask_count;
                            mask_written_now = true;
                        } else if (persist_dataset) {
                            throw std::runtime_error(LOCF("capture.export_mask_write_failed",
                                                          core::path_to_utf8(resolved_mask_path)));
                        } else {
                            in_memory_mask = mask;
                            LOG_WARN("In-memory handoff could not write capture mask '{}'; preserved mask in memory",
                                     core::path_to_utf8(resolved_mask_path));
                            resolved_mask_path.clear();
                            ++result.mask_count;
                            mask_written_now = true;
                        }
                    }
                }
            }

            if (persist_dataset) {
                throwIfExportCancelled(stop);
                const auto& root = ensure_cache_dir();
                const auto image_dir = root / "images";
                lfs::core::native_fs::create_directories(image_dir);
                const auto image_path = image_dir / core::utf8_to_path(published_name);
                stageImageFile(resolved_image_path, image_path, /*allow_hardlink=*/false);
                resolved_image_path = image_path;
                if (!resolved_mask_path.empty() && !deferred_frame_mask) {
                    const auto masks_dir = root / "masks";
                    lfs::core::native_fs::create_directories(masks_dir);
                    const auto mask_path = masks_dir / core::utf8_to_path(img.name).stem().concat(".png");
                    stageImageFile(resolved_mask_path, mask_path, /*allow_hardlink=*/false);
                    resolved_mask_path = mask_path;
                }
            }

            const glm::dquat q(img.qvec[0], img.qvec[1], img.qvec[2], img.qvec[3]);
            const glm::dvec3 C = -(glm::transpose(glm::mat3_cast(q)) * glm::dvec3(img.tvec[0], img.tvec[1], img.tvec[2]));
            cam_centroid += C;
            cam_min = glm::min(cam_min, C);
            cam_max = glm::max(cam_max, C);

            placement.apply(img);
            const glm::dmat3 R_w2c = glm::mat3_cast(glm::dquat(img.qvec[0], img.qvec[1], img.qvec[2], img.qvec[3]));
            const glm::dvec3 t_w2c(img.tvec[0], img.tvec[1], img.tvec[2]);
            auto R_tensor = core::Tensor::empty({3, 3}, core::Device::CPU, core::DataType::Float32);
            auto T_tensor = core::Tensor::empty({3}, core::Device::CPU, core::DataType::Float32);
            float* rptr = R_tensor.ptr<float>();
            float* tptr = T_tensor.ptr<float>();
            for (int r = 0; r < 3; ++r) {
                for (int c = 0; c < 3; ++c)
                    rptr[r * 3 + c] = static_cast<float>(R_w2c[c][r]); // glm is column-major -> row-major tensor
                tptr[r] = static_cast<float>(t_w2c[r]);
            }

            auto cam_obj = std::make_shared<core::Camera>(
                R_tensor,
                T_tensor,
                decoded.fx, decoded.fy,
                decoded.cx, decoded.cy,
                decoded.radial,
                decoded.tangential,
                decoded.type,
                published_name,
                resolved_image_path,
                resolved_mask_path,
                actual_w,
                actual_h,
                static_cast<int>(out_cameras.size()),
                static_cast<int>(output_camera_id));
            cam_obj->set_source_image_dimensions(actual_w, actual_h);
            undistortions.adopt(*cam_obj);
            if (has_rolling_shutter) {
                const auto fraction = rollingShutterFraction(state.rolling_shutter_readout_s, img.rotate_cw_turns);
                const auto shutter_type = rollingShutterTypeFromFraction(fraction);
                if (shutter_type != core::ShutterType::GLOBAL) {
                    const float span_s = static_cast<float>(std::abs(state.rolling_shutter_readout_s));
                    const glm::dvec3 omega_c =
                        (img.has_omega_camera && vectorFinite(img.omega_camera)) ? img.omega_camera : glm::dvec3(0.0);
                    const glm::dvec3 vel_c =
                        (img.has_velocity_camera && vectorFinite(img.velocity_camera)) ? img.velocity_camera
                                                                                       : glm::dvec3(0.0);
                    const std::array<float, 3> omega_cam{
                        static_cast<float>(omega_c.x), static_cast<float>(omega_c.y), static_cast<float>(omega_c.z)};
                    const std::array<float, 3> vel_cam{
                        static_cast<float>(vel_c.x), static_cast<float>(vel_c.y), static_cast<float>(vel_c.z)};
                    const std::array<float, 3> omega_dt{
                        omega_cam[0] * span_s, omega_cam[1] * span_s, omega_cam[2] * span_s};
                    const std::array<float, 3> vel_dt{
                        vel_cam[0] * span_s, vel_cam[1] * span_s, vel_cam[2] * span_s};
                    cam_obj->set_rolling_shutter(shutter_type, omega_dt, vel_dt, span_s, omega_cam, vel_cam);
                    cam_obj->set_sfm_observation_convention(core::Camera::SfmObservationConvention::RawSensor);
                }
            }
            if (has_exported_static_camera_mask)
                cam_obj->set_extra_mask_paths({static_cam_it->second.file});
            if (in_memory_mask.is_valid())
                cam_obj->set_mask_tensor(std::move(in_memory_mask));
            if (deferred_frame_mask)
                frame_masks.push_back({i, actual_w, actual_h, resolved_mask_path, cam_obj});
            if (persist_dataset) {
                const auto [camera_it, inserted] = persistent_camera_ids.try_emplace(
                    std::tuple{img.camera_id, actual_w, actual_h},
                    output_camera_id);
                if (inserted)
                    persistent_cameras.push_back(io::make_colmap_binary_camera_record(*cam_obj, output_camera_id));
                auto& record = persistent_images.emplace_back(sparseImageRecord(img, output_camera_id));
                record.name = published_name;
                persistent_src_images.push_back(img);
                if (actual_w > 0 && actual_h > 0 && cam_rec.width > 0 && cam_rec.height > 0 &&
                    (uint64_t(actual_w) != cam_rec.width || uint64_t(actual_h) != cam_rec.height)) {
                    const double sx = double(actual_w) / double(cam_rec.width);
                    const double sy = double(actual_h) / double(cam_rec.height);
                    for (auto& pt2d : persistent_src_images.back().source_points2D) {
                        pt2d.x *= sx;
                        pt2d.y *= sy;
                    }
                }
                if (has_rolling_shutter) {
                    persistent_rs_views.push_back(RollingShutterViewRecord{
                        .image_id = record.image_id,
                        .camera_id = output_camera_id,
                        .name = published_name,
                        .qvec = img.qvec,
                        .tvec = img.tvec,
                        .omega_camera = img.omega_camera,
                        .velocity_camera = img.velocity_camera,
                        .has_omega_camera = img.has_omega_camera,
                        .has_velocity_camera = img.has_velocity_camera,
                        .omega_from_gyro = img.omega_from_gyro,
                        .rotate_cw_turns = img.rotate_cw_turns,
                    });
                }
            }
            out_cameras.push_back(std::move(cam_obj));
            out_image_indices.push_back(i);
            if (mask_written_now)
                advance_handoff_mask_progress();
        }
        const auto handoff_masks_start = std::chrono::steady_clock::now();
        writeFrameMasks(images, frame_masks, advance_handoff_mask_progress,
                        /*allow_in_memory_fallback=*/!persist_dataset, stop);
        if (!frame_masks.empty()) {
            const double masks_s = std::chrono::duration<double>(
                                       std::chrono::steady_clock::now() - handoff_masks_start)
                                       .count();
            LOG_INFO("In-memory handoff: wrote {} frame mask(s) in {:.2f}s", frame_masks.size(), masks_s);
        }

        if (persist_dataset && result.mask_count > 0) {
            const auto masks_dir = ensure_cache_dir() / "masks";
            std::unordered_map<uint64_t, std::filesystem::path> white_mask_cache;
            for (const auto& camera : out_cameras) {
                throwIfExportCancelled(stop);
                if (camera->has_mask())
                    continue;
                auto mask_name = core::utf8_to_path(camera->image_name()).filename().replace_extension(".png");
                const auto mask_dest = masks_dir / mask_name;
                stageAllValidMask(mask_dest, camera->camera_width(), camera->camera_height(),
                                  white_mask_cache, /*allow_hardlink=*/false);
                camera->set_mask_path(mask_dest);
                ++result.mask_count;
                advance_handoff_mask_progress();
            }
        }
        throwIfExportCancelled(stop);
        if (report_masks) {
            const std::lock_guard lock(handoff_mask_progress_mutex);
            if (handoff_completed_masks < images.size()) {
                handoff_completed_masks = images.size();
                report(DatasetExportPhase::Masks, images.size(), images.size());
            }
        }

        if (out_cameras.size() < 2) {
            throw std::runtime_error(
                "In-memory SLAM handoff requires at least 2 persisted keyframe images; use disk COLMAP export instead");
        }
        report(DatasetExportPhase::Writing);
        cam_centroid /= double(out_cameras.size());
        const double cam_span = (out_cameras.size() >= 2 && vectorFinite(cam_min) && vectorFinite(cam_max))
                                    ? glm::length(cam_max - cam_min)
                                    : 0.0;

        // Build geometry/confidence-pruned PointCloud directly in memory (zero PLY/BIN round-trip!),
        // matching exportColmapDataset()'s far-floater cutoff and sparse background landmark supplementation.
        const bool use_depth = canExportDepthPointCloud(state);
        const core::Tensor& raw_points = use_depth ? state.depth_points : state.points;
        const core::Tensor& raw_colors = use_depth ? state.depth_colors : state.colors;
        const core::Tensor& raw_normals = use_depth ? state.depth_normals : state.point_normals;
        const core::Tensor& raw_reflectivity = use_depth ? state.depth_reflectivity : core::Tensor{};
        const core::Tensor& raw_tracks = use_depth ? core::Tensor{} : state.point_track_lengths;
        const core::Tensor& raw_parallax = use_depth ? core::Tensor{} : state.point_parallax_deg;

        auto pc = std::make_shared<core::PointCloud>();
        if (raw_points.is_valid() && raw_points.ndim() == 2 && raw_points.shape()[1] == 3 &&
            raw_points.shape()[0] > 0 && raw_points.dtype() == core::DataType::Float32) {
            // For visual-only (non-LiDAR) in-memory 3DGS handoff, build a balanced hybrid seed:
            // ALL clean multi-view triangulated SfM landmarks (exact foreground + complete far
            // background) plus a bounded set of geometry-ranked training seeds.
            // Metric LiDAR clouds are already uniformly voxelized (3.5cm near / 8cm far): bypass
            // relative-span flat pruning so large outdoor scans never decimate flat ground/walls to
            // meter-scale gaps, and default to kDefaultColmapExportMaxPoints matching disk export.
            PointCloudPruneOptions effective_prune_options = prune_options;
            const bool is_lidar_cloud =
                use_depth && (state.visual_points.is_valid() || state.lidar_rmse_m > 0.0);
            if (is_lidar_cloud) {
                effective_prune_options.enable_geometry_pruning = false;
                if (effective_prune_options.target_max_points == 0)
                    effective_prune_options.target_max_points = kDefaultColmapExportMaxPoints;
            }
            const bool visual_dense_auto_seed =
                use_depth && !is_lidar_cloud &&
                prune_options.enable_geometry_pruning && prune_options.target_max_points == 0;
            if (visual_dense_auto_seed) {
                constexpr size_t kTrainingSeedBudget = 360'000;
                effective_prune_options.target_max_points = kTrainingSeedBudget;
                effective_prune_options.flat_redundancy_voxel_ratio = 0.0022;
                effective_prune_options.detail_voxel_ratio = 0.0018;
            }

            std::optional<seed::DenseResult> device;
            if (use_depth && !is_lidar_cloud && !raw_reflectivity.is_valid())
                device = seed::pruneCuda(raw_points, raw_colors, raw_normals, effective_prune_options,
                                         R_align, &cam_centroid, cam_span, stop);

            // With resident dense seeds, selected only holds the sparse supplement
            // until a persistent export explicitly needs the complete host model.
            std::vector<ColmapPoint3D> selected;
            bool any_normals = false;
            bool any_reflectivity = false;
            double max_dist_sq = std::numeric_limits<double>::infinity();
            double dense_p98_r = 0.0;
            if (device) {
                dense_p98_r = device->radius;
                max_dist_sq = device->cutoff_sq;
                any_normals = device->cloud.normals.is_valid();
            } else {
                const auto p_cpu = raw_points.as_device(core::Device::CPU).contiguous();
                const size_t n_pts = p_cpu.shape()[0];
                const float* p_ptr = p_cpu.ptr<float>();

                const bool have_colors = raw_colors.is_valid() && raw_colors.ndim() == 2 &&
                                         raw_colors.shape()[0] == n_pts && raw_colors.shape()[1] == 3;
                const auto cols_cpu = have_colors ? raw_colors.as_device(core::Device::CPU).contiguous() : core::Tensor{};
                const float* c_f32 = (have_colors && cols_cpu.dtype() == core::DataType::Float32) ? cols_cpu.ptr<float>() : nullptr;
                const uint8_t* c_u8 = (have_colors && cols_cpu.dtype() == core::DataType::UInt8) ? cols_cpu.ptr<uint8_t>() : nullptr;

                const bool have_normals = raw_normals.is_valid() && raw_normals.ndim() == 2 &&
                                          raw_normals.shape()[0] == n_pts && raw_normals.shape()[1] == 3 &&
                                          raw_normals.dtype() == core::DataType::Float32;
                const auto nrms_cpu = have_normals ? raw_normals.as_device(core::Device::CPU).contiguous() : core::Tensor{};
                const float* n_f32 = have_normals ? nrms_cpu.ptr<float>() : nullptr;

                const bool have_reflectivity = raw_reflectivity.is_valid() && raw_reflectivity.ndim() == 1 &&
                                               raw_reflectivity.shape()[0] == n_pts &&
                                               (raw_reflectivity.dtype() == core::DataType::Float32 ||
                                                raw_reflectivity.dtype() == core::DataType::UInt8);
                const auto refl_cpu = have_reflectivity ? raw_reflectivity.as_device(core::Device::CPU).contiguous() : core::Tensor{};
                const float* r_f32 =
                    (have_reflectivity && refl_cpu.dtype() == core::DataType::Float32) ? refl_cpu.ptr<float>() : nullptr;
                const uint8_t* r_u8 =
                    (have_reflectivity && refl_cpu.dtype() == core::DataType::UInt8) ? refl_cpu.ptr<uint8_t>() : nullptr;

                const bool have_tracks = raw_tracks.is_valid() && raw_tracks.ndim() == 1 &&
                                         raw_tracks.shape()[0] == n_pts &&
                                         raw_tracks.dtype() == core::DataType::Int32;
                const auto trk_cpu = have_tracks ? raw_tracks.as_device(core::Device::CPU).contiguous() : core::Tensor{};
                const int32_t* trk_i32 = have_tracks ? trk_cpu.ptr<int32_t>() : nullptr;

                const bool have_parallax = raw_parallax.is_valid() && raw_parallax.ndim() == 1 &&
                                           raw_parallax.shape()[0] == n_pts &&
                                           raw_parallax.dtype() == core::DataType::Float32;
                const auto par_cpu = have_parallax ? raw_parallax.as_device(core::Device::CPU).contiguous() : core::Tensor{};
                const float* par_f32 = have_parallax ? par_cpu.ptr<float>() : nullptr;

                if (n_pts >= 200) {
                    const size_t sample_step = std::max<size_t>(1, n_pts / 8192);
                    std::vector<double> dists;
                    dists.reserve(8192);
                    for (size_t idx = 0; idx < n_pts; idx += sample_step) {
                        const float rx = p_ptr[3 * idx + 0];
                        const float ry = p_ptr[3 * idx + 1];
                        const float rz = p_ptr[3 * idx + 2];
                        if (!std::isfinite(rx) || !std::isfinite(ry) || !std::isfinite(rz))
                            continue;
                        const glm::dvec3 p_out = R_align * glm::dvec3(rx, ry, rz);
                        const glm::dvec3 d = p_out - cam_centroid;
                        dists.push_back(glm::dot(d, d));
                    }
                    if (dists.size() >= 64) {
                        const size_t p98_idx = std::min(dists.size() - 1, size_t(0.98 * double(dists.size() - 1)));
                        std::nth_element(dists.begin(), dists.begin() + static_cast<std::ptrdiff_t>(p98_idx), dists.end());
                        dense_p98_r = std::sqrt(std::max(1e-6, dists[p98_idx]));
                        if (use_depth) {
                            const double cutoff = std::max(8.0 * dense_p98_r, std::max(6.0 * cam_span, 1e-3));
                            max_dist_sq = cutoff * cutoff;
                        }
                    }
                }

                const auto* handoff_point_ids =
                    (!use_depth && state.point_ids && state.point_ids->size() == n_pts) ? state.point_ids.get() : nullptr;
                std::vector<ColmapPoint3D> candidates;
                std::vector<float> confidence_boost;
                candidates.reserve(n_pts);
                confidence_boost.reserve(n_pts);
                for (size_t idx = 0; idx < n_pts; ++idx) {
                    if ((idx & 2047u) == 0u)
                        throwIfExportCancelled(stop);
                    const float rx = p_ptr[3 * idx + 0];
                    const float ry = p_ptr[3 * idx + 1];
                    const float rz = p_ptr[3 * idx + 2];
                    if (!std::isfinite(rx) || !std::isfinite(ry) || !std::isfinite(rz))
                        continue;
                    const glm::dvec3 p_out = R_align * glm::dvec3(rx, ry, rz);
                    if (!vectorFinite(p_out))
                        continue;
                    const glm::dvec3 dc = p_out - cam_centroid;
                    if (glm::dot(dc, dc) > max_dist_sq)
                        continue;

                    ColmapPoint3D pt;
                    pt.source_landmark_id = handoff_point_ids ? (*handoff_point_ids)[idx] : 0;
                    pt.xyz = {p_out.x, p_out.y, p_out.z};
                    if (n_f32) {
                        const float nx = n_f32[3 * idx + 0];
                        const float ny = n_f32[3 * idx + 1];
                        const float nz = n_f32[3 * idx + 2];
                        if (std::isfinite(nx) && std::isfinite(ny) && std::isfinite(nz)) {
                            const glm::dvec3 n_out = R_align * glm::dvec3(nx, ny, nz);
                            const double n_len = glm::length(n_out);
                            if (std::isfinite(n_len) && n_len > 1e-4) {
                                pt.normal = {static_cast<float>(n_out.x / n_len),
                                             static_cast<float>(n_out.y / n_len),
                                             static_cast<float>(n_out.z / n_len)};
                                pt.has_normal = true;
                                any_normals = true;
                            }
                        }
                    }
                    if (r_f32) {
                        const float rv = r_f32[idx];
                        if (std::isfinite(rv)) {
                            pt.reflectivity = std::clamp(rv, 0.0f, 1.0f);
                            pt.has_reflectivity = true;
                            any_reflectivity = true;
                        }
                    } else if (r_u8) {
                        pt.reflectivity = static_cast<float>(r_u8[idx]) * (1.0f / 255.0f);
                        pt.has_reflectivity = true;
                        any_reflectivity = true;
                    }
                    if (c_f32) {
                        for (int ch = 0; ch < 3; ++ch) {
                            const float v = c_f32[3 * idx + ch];
                            const float clamped = std::isfinite(v) ? std::clamp(v, 0.f, 1.f) : 0.f;
                            pt.rgb[ch] = static_cast<uint8_t>(std::lround(clamped * 255.f));
                        }
                    } else if (c_u8) {
                        pt.rgb = {c_u8[3 * idx + 0], c_u8[3 * idx + 1], c_u8[3 * idx + 2]};
                    }
                    float conf = 1.0f;
                    if (trk_i32 || par_f32) {
                        const float t_term = trk_i32 ? std::log2(1.0f + float(std::max<int32_t>(1, trk_i32[idx]))) : 1.0f;
                        const float p_term =
                            par_f32 && std::isfinite(par_f32[idx]) ? std::clamp(par_f32[idx] / 10.0f, 0.25f, 2.5f) : 1.0f;
                        conf = 1.0f + 0.5f * t_term * p_term;
                    }
                    candidates.push_back(pt);
                    confidence_boost.push_back(conf);
                }

                const double scene_ref_r = std::max({dense_p98_r, cam_span, 1e-2});
                PruneCandidateMetrics pmetrics;
                const auto kept_indices = selectGeometryAwareIndices(
                    candidates, confidence_boost, cam_centroid, scene_ref_r, effective_prune_options, &pmetrics, stop);
                throwIfExportCancelled(stop);
                selected.reserve(kept_indices.size() + 32768);
                for (size_t ki = 0; ki < kept_indices.size(); ++ki) {
                    if ((ki & 4095u) == 0u)
                        throwIfExportCancelled(stop);
                    selected.push_back(candidates[kept_indices[ki]]);
                }
                if (is_lidar_cloud) {
                    LOG_INFO("In-memory SLAM handoff: kept {} / {} metric LiDAR surfels (uniform stride)",
                             selected.size(), candidates.size());
                    if (state.visual_points.is_valid() && state.visual_points.ndim() == 2 &&
                        state.visual_points.shape()[1] == 3 && state.visual_points.shape()[0] > 0) {
                        const auto sparse_dir = ensure_cache_dir() / "sparse" / "0";
                        lfs::core::native_fs::create_directories(sparse_dir);
                        const size_t n_vis = writeVisualZoneBSidecarPly(state, R_align, selected, sparse_dir, placement, stop);
                        if (n_vis > 0) {
                            LOG_INFO("In-memory SLAM handoff: wrote {} Zone-B visual landmarks to points3D_visual.ply",
                                     n_vis);
                        }
                    }
                }
            }

            // Supplement dense depth clouds with tracked multi-view sparse landmarks and uncovered
            // background anchors (Astra SLAM P0.1). Skipped completely for LiDAR clouds.
            if (use_depth && !is_lidar_cloud) {
                std::unordered_map<uint64_t, uint32_t> inmem_obs_counts;
                std::unordered_set<uint64_t> seen_in_img;
                for (const size_t img_idx : out_image_indices) {
                    const auto& img = images[img_idx];
                    if (img.source_points2D.empty())
                        continue;
                    seen_in_img.clear();
                    for (const auto& p2d : img.source_points2D) {
                        if (p2d.point3D_id != 0 && seen_in_img.insert(p2d.point3D_id).second) {
                            ++inmem_obs_counts[p2d.point3D_id];
                        }
                    }
                }
                size_t tracked_ge3 = 0;
                for (const auto& [_, cnt] : inmem_obs_counts) {
                    if (cnt >= 3u)
                        ++tracked_ge3;
                }
                const size_t tracked_cap = std::min<size_t>(250'000, std::max<size_t>(60'000, tracked_ge3 + 30'000));
                const size_t max_budget = prune_options.target_max_points;
                const size_t sparse_budget =
                    max_budget == 0
                        ? (visual_dense_auto_seed ? tracked_cap : std::numeric_limits<size_t>::max())
                        : std::min(max_budget / 2, std::max<size_t>(25'000, max_budget / 4));
                const size_t supplemented = appendSparseSupplement(
                    state, R_align, cam_centroid, cam_span, dense_p98_r, max_dist_sq,
                    visual_dense_auto_seed, max_budget, sparse_budget, any_normals, selected, stop,
                    device ? &device->cloud.means : nullptr,
                    inmem_obs_counts.empty() ? nullptr : &inmem_obs_counts);
                if (supplemented > 0) {
                    LOG_INFO("In-memory SLAM handoff: supplemented {} sparse landmarks ({} with >=3 exported view obs)",
                             supplemented, tracked_ge3);
                }
            }

            throwIfExportCancelled(stop);
            placement.apply(selected);
            throwIfExportCancelled(stop);
            // Attach explicit-ID measured SfM observations directly to in-memory training cameras
            // using the exact out_image_indices mapping so skipped images stay aligned.
            std::vector<uint32_t> tracked_obs_counts;
            if (!is_lidar_cloud && !selected.empty() && out_cameras.size() == out_image_indices.size()) {
                std::unordered_map<uint64_t, size_t> lm_to_sel;
                lm_to_sel.reserve(selected.size());
                for (size_t k = 0; k < selected.size(); ++k) {
                    if (selected[k].source_landmark_id != 0)
                        lm_to_sel.try_emplace(selected[k].source_landmark_id, k);
                }
                if (!lm_to_sel.empty()) {
                    tracked_obs_counts.assign(selected.size(), 0u);
                    constexpr double kMaxInMemObsReprojPx = 12.0;
                    size_t inmem_obs_total = 0;
                    size_t inmem_obs_rejected = 0;
                    size_t inmem_cams_obs = 0;
                    struct BestInMemObs {
                        size_t order = 0;
                        double u = 0.0;
                        double v = 0.0;
                        double reproj = std::numeric_limits<double>::infinity();
                    };
                    std::unordered_map<size_t, BestInMemObs> best_sel;
                    std::vector<std::pair<size_t, BestInMemObs>> accepted_sel;
                    for (size_t ci = 0; ci < out_cameras.size(); ++ci) {
                        const size_t img_idx = out_image_indices[ci];
                        const auto& img = images[img_idx];
                        const auto& src_obs = img.source_points2D;
                        if (src_obs.empty() || !out_cameras[ci])
                            continue;
                        const auto& cam_ptr = out_cameras[ci];
                        const auto& src_cam = cam_records[img.camera_id - 1];
                        if (src_cam.width == 0 || src_cam.height == 0)
                            continue;
                        const double sx = (cam_ptr->image_width() > 0)
                                              ? double(cam_ptr->image_width()) / double(src_cam.width)
                                              : 1.0;
                        const double sy = (cam_ptr->image_height() > 0)
                                              ? double(cam_ptr->image_height()) / double(src_cam.height)
                                              : 1.0;
                        const glm::dquat q(img.qvec[0], img.qvec[1], img.qvec[2], img.qvec[3]);
                        const glm::dmat3 R_w2c = glm::mat3_cast(q);
                        const glm::dvec3 t_w2c(img.tvec[0], img.tvec[1], img.tvec[2]);
                        const glm::dvec3 c0 = -(glm::transpose(R_w2c) * t_w2c);
                        const bool eval_rs =
                            has_rolling_shutter && (img.has_omega_camera || img.has_velocity_camera);
                        const auto rs_fraction =
                            eval_rs ? rollingShutterFraction(state.rolling_shutter_readout_s, img.rotate_cw_turns)
                                    : std::array<double, 2>{0.0, 0.0};
                        const glm::dvec3 rs_omega_c =
                            (eval_rs && img.has_omega_camera && vectorFinite(img.omega_camera))
                                ? img.omega_camera
                                : glm::dvec3(0.0);
                        const glm::dvec3 rs_vel_w =
                            (eval_rs && img.has_velocity_camera && vectorFinite(img.velocity_camera))
                                ? (glm::transpose(R_w2c) * img.velocity_camera)
                                : glm::dvec3(0.0);
                        best_sel.clear();
                        best_sel.reserve(src_obs.size());
                        for (size_t oi = 0; oi < src_obs.size(); ++oi) {
                            const auto& p2d = src_obs[oi];
                            const auto it = lm_to_sel.find(p2d.point3D_id);
                            if (it == lm_to_sel.end())
                                continue;
                            if (!std::isfinite(p2d.x) || !std::isfinite(p2d.y) ||
                                p2d.x < 0.0 || p2d.y < 0.0 ||
                                p2d.x >= double(src_cam.width) || p2d.y >= double(src_cam.height)) {
                                ++inmem_obs_rejected;
                                continue;
                            }
                            const auto& pt = selected[it->second];
                            const glm::dvec3 pw(pt.xyz[0], pt.xyz[1], pt.xyz[2]);
                            glm::dvec3 pc;
                            if (eval_rs) {
                                const double dt = rs_fraction[0] * (p2d.x / double(src_cam.width) - 0.5) +
                                                  rs_fraction[1] * (p2d.y / double(src_cam.height) - 0.5);
                                const glm::dmat3 R_rs = expSO3Glm(-rs_omega_c * dt) * R_w2c;
                                const glm::dvec3 C_rs = c0 + rs_vel_w * dt;
                                pc = R_rs * (pw - C_rs);
                            } else {
                                pc = R_w2c * pw + t_w2c;
                            }
                            double proj_x = 0.0, proj_y = 0.0;
                            if (!projectColmapCameraPoint(src_cam, pc, proj_x, proj_y)) {
                                ++inmem_obs_rejected;
                                continue;
                            }
                            const double reproj = std::hypot((p2d.x - proj_x) * sx, (p2d.y - proj_y) * sy);
                            if (!std::isfinite(reproj) || reproj > kMaxInMemObsReprojPx) {
                                ++inmem_obs_rejected;
                                continue;
                            }
                            auto [bit, inserted] = best_sel.emplace(
                                it->second, BestInMemObs{oi, p2d.x * sx, p2d.y * sy, reproj});
                            if (!inserted && reproj < bit->second.reproj) {
                                bit->second = BestInMemObs{oi, p2d.x * sx, p2d.y * sy, reproj};
                            }
                        }
                        if (best_sel.empty())
                            continue;
                        accepted_sel.clear();
                        accepted_sel.reserve(best_sel.size());
                        for (const auto& entry : best_sel)
                            accepted_sel.push_back(entry);
                        std::sort(accepted_sel.begin(), accepted_sel.end(),
                                  [](const auto& a, const auto& b) { return a.second.order < b.second.order; });
                        std::vector<core::Camera::SfmObservation> cam_obs;
                        std::vector<std::int64_t> cam_pids;
                        cam_obs.reserve(accepted_sel.size());
                        cam_pids.reserve(accepted_sel.size());
                        for (const auto& [sel_idx, obs] : accepted_sel) {
                            const auto& pt = selected[sel_idx];
                            ++tracked_obs_counts[sel_idx];
                            cam_obs.push_back(core::Camera::SfmObservation{
                                static_cast<float>(obs.u),
                                static_cast<float>(obs.v),
                                static_cast<float>(pt.xyz[0]),
                                static_cast<float>(pt.xyz[1]),
                                static_cast<float>(pt.xyz[2]),
                            });
                            cam_pids.push_back(static_cast<std::int64_t>(pt.source_landmark_id));
                        }
                        if (!cam_obs.empty()) {
                            inmem_obs_total += cam_obs.size();
                            ++inmem_cams_obs;
                            cam_ptr->set_sfm_observations(std::move(cam_obs), std::move(cam_pids));
                            cam_ptr->set_sfm_observation_convention(core::Camera::SfmObservationConvention::RawSensor);
                        }
                    }
                    if (inmem_obs_total > 0 || inmem_obs_rejected > 0) {
                        LOG_INFO("In-memory SLAM handoff: attached {} valid measured SfM observations across {} cameras "
                                 "({} rejected invalid/outlier obs)",
                                 inmem_obs_total, inmem_cams_obs, inmem_obs_rejected);
                    }
                }
            }
            const size_t m = selected.size();
            if (m > 0) {
                pc->means = core::Tensor::empty({m, 3}, core::Device::CPU, core::DataType::Float32);
                pc->colors = core::Tensor::empty({m, 3}, core::Device::CPU, core::DataType::UInt8);
                if (any_normals)
                    pc->normals = core::Tensor::empty({m, 3}, core::Device::CPU, core::DataType::Float32);
                if (any_reflectivity)
                    pc->reflectivity = core::Tensor::empty({m}, core::Device::CPU, core::DataType::Float32);
                float* mp = pc->means.ptr<float>();
                uint8_t* cp = pc->colors.ptr<uint8_t>();
                float* np = any_normals ? pc->normals.ptr<float>() : nullptr;
                float* rp = any_reflectivity ? pc->reflectivity.ptr<float>() : nullptr;
                for (size_t k = 0; k < m; ++k) {
                    if ((k & 4095u) == 0u)
                        throwIfExportCancelled(stop);
                    const auto& pt = selected[k];
                    mp[3 * k + 0] = static_cast<float>(pt.xyz[0]);
                    mp[3 * k + 1] = static_cast<float>(pt.xyz[1]);
                    mp[3 * k + 2] = static_cast<float>(pt.xyz[2]);
                    cp[3 * k + 0] = pt.rgb[0];
                    cp[3 * k + 1] = pt.rgb[1];
                    cp[3 * k + 2] = pt.rgb[2];
                    if (np) {
                        np[3 * k + 0] = pt.has_normal ? pt.normal[0] : 0.0f;
                        np[3 * k + 1] = pt.has_normal ? pt.normal[1] : 0.0f;
                        np[3 * k + 2] = pt.has_normal ? pt.normal[2] : 0.0f;
                    }
                    if (rp) {
                        rp[k] = pt.has_reflectivity ? pt.reflectivity : 0.0f;
                    }
                }
            }
            result.point_count = m;
            if (use_depth && !is_lidar_cloud && !tracked_obs_counts.empty()) {
                const size_t total_points = m + (device ? device->cloud.output_points : 0u);
                std::vector<size_t> tracked_indices;
                tracked_indices.reserve(m);
                for (size_t k = 0; k < m; ++k) {
                    if (tracked_obs_counts[k] >= 2u)
                        tracked_indices.push_back(k);
                }
                if (tracked_indices.size() >= 3u && tracked_indices.size() < total_points) {
                    auto tracked_pc = std::make_shared<core::PointCloud>();
                    const size_t nt = tracked_indices.size();
                    tracked_pc->means = core::Tensor::empty({nt, 3}, core::Device::CPU, core::DataType::Float32);
                    tracked_pc->colors = core::Tensor::empty({nt, 3}, core::Device::CPU, core::DataType::UInt8);
                    float* tm = tracked_pc->means.ptr<float>();
                    uint8_t* tc = tracked_pc->colors.ptr<uint8_t>();
                    for (size_t ti = 0; ti < nt; ++ti) {
                        const auto& pt = selected[tracked_indices[ti]];
                        tm[3 * ti + 0] = static_cast<float>(pt.xyz[0]);
                        tm[3 * ti + 1] = static_cast<float>(pt.xyz[1]);
                        tm[3 * ti + 2] = static_cast<float>(pt.xyz[2]);
                        tc[3 * ti + 0] = pt.rgb[0];
                        tc[3 * ti + 1] = pt.rgb[1];
                        tc[3 * ti + 2] = pt.rgb[2];
                    }
                    LOG_INFO("In-memory SLAM handoff ({} tracked + {} untracked): retained {} tracked landmarks "
                             "for transactional volumetric TSDF seeding",
                             nt, total_points - nt, nt);
                    pc->tracked_sfm_cloud = std::move(tracked_pc);
                }
            }
            if (device && device->cloud.output_points) {
                auto& dense = device->cloud;
                const size_t budget = prune_options.target_max_points;
                if (budget && dense.output_points + m > budget) {
                    const auto rows = seed::uniformRows(dense.output_points, budget - m);
                    dense.means = dense.means.index_select(0, rows);
                    dense.colors = dense.colors.index_select(0, rows);
                    if (any_normals && dense.normals.is_valid())
                        dense.normals = dense.normals.index_select(0, rows);
                    dense.output_points = rows.numel();
                }
                if (placement.active) {
                    dense.means = seed::rotateRows(dense.means, placement.rotation).mul(float(placement.scale)).add(seed::row(placement.translation));
                    if (any_normals && dense.normals.is_valid())
                        dense.normals = seed::rotateRows(dense.normals, placement.rotation);
                }
                const auto combine = [m](const core::Tensor& resident, const core::Tensor& extra) {
                    if (!m)
                        return resident;
                    return core::Tensor::cat({resident, extra.as_device(core::Device::CUDA)}, 0);
                };
                pc->means = combine(dense.means, pc->means);
                pc->colors = combine(dense.colors, pc->colors);
                if (any_normals) {
                    if (!dense.normals.is_valid())
                        dense.normals = core::Tensor::zeros({dense.output_points, 3}, core::Device::CUDA, core::DataType::Float32);
                    pc->normals = combine(dense.normals, pc->normals);
                }
                result.point_count += dense.output_points;
                if (persist_dataset)
                    seed::prependHostRows(dense, selected, stop);
            }
            if (persist_dataset && !selected.empty()) {
                for (size_t i = 0; i < selected.size(); ++i)
                    selected[i].id = static_cast<uint64_t>(i + 1);
                populateBidirectionalColmapTracks(persistent_cameras, persistent_src_images,
                                                  persistent_images, selected, {}, nullptr,
                                                  state.rolling_shutter_readout_s);
                const auto sparse_dir = ensure_cache_dir() / "sparse" / "0";
                writeSparseModel(sparse_dir, persistent_cameras, persistent_images,
                                 selected, true, any_normals, any_reflectivity, stop);
                writeRollingShutterSidecar(sparse_dir, state.rolling_shutter_readout_s,
                                           state.rolling_shutter_residual_reduction,
                                           persistent_cameras, persistent_rs_views, stop);
            }
        }

        if (persist_dataset && result.point_count == 0) {
            const auto sparse_dir = ensure_cache_dir() / "sparse" / "0";
            writeSparseModel(sparse_dir, persistent_cameras, persistent_images,
                             {}, true, false, false, stop);
            writeRollingShutterSidecar(sparse_dir, state.rolling_shutter_readout_s,
                                       state.rolling_shutter_residual_reduction,
                                       persistent_cameras, persistent_rs_views, stop);
        }

        throwIfExportCancelled(stop);
        const auto placed_centroid = placement.point(cam_centroid);
        auto scene_center = core::Tensor::from_vector(
            {static_cast<float>(placed_centroid.x), static_cast<float>(placed_centroid.y), static_cast<float>(placed_centroid.z)},
            {3}, core::Device::CPU);

        result.camera_count = out_cameras.size();
        result.staging_root = cache_created ? cache_dir : out_cameras.front()->image_path().parent_path();
        result.load_result = io::LoadResult{
            .data = io::LoadedScene{
                .cameras = std::move(out_cameras),
                .point_cloud = std::move(pc),
            },
            .scene_center = std::move(scene_center),
            .images_have_alpha = false,
            .loader_used = "slam_in_memory",
            .load_time = std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - began),
            .warnings = {},
        };
        return result;
    }
} // namespace lfs::slam
