/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "core/camera.hpp"
#include "core/camera_lens_geometry.hpp"
#include "core/crop_polygon.hpp"
#include "core/environment_math.hpp"
#include "core/executable_path.hpp"
#include "core/image_codecs.hpp"
#include "core/image_io.hpp"
#include "core/logger.hpp"
#include "core/native_fs.hpp"
#include "core/path_utils.hpp"
#include "core/point_cloud.hpp"
#include "core/splat_data.hpp"
#include "core/splat_data_transform.hpp"
#include "core/tensor.hpp"
#include "core/tensor_backend.hpp"
#include "core/tensor_filters.hpp"
#include "core/tensor_spatial.hpp"
#include "environment_image.hpp"
#include "image_layout.hpp"
#include "point_cloud_style.hpp"
#include "selection_ops.hpp"
#if LFS_HAS_CUDA
#include "rasterizer/cuda/point_cloud_raster.cuh"
#endif
#include "rendering/coordinate_conventions.hpp"
#include "rendering/rendering.hpp"
#include "screen_overlay_renderer.hpp"
#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#if LFS_HAS_CUDA
#include <cuda_runtime.h>
#endif
#include <filesystem>
#include <format>
#include <glm/gtc/constants.hpp>
#include <glm/gtc/type_ptr.hpp>
#include <limits>
#include <mutex>
#include <stdexcept>
#include <tbb/blocked_range.h>
#include <tbb/parallel_for.h>
#include <vector>

namespace lfs::rendering {
    namespace envmath = lfs::core::envmath;

    namespace {
        struct RasterImageResult {
            Tensor image;
            Tensor depth;
            std::optional<ViewerBackend> viewer_backend;
            bool valid = false;
            bool flip_y = false;
            float far_plane = DEFAULT_FAR_PLANE;
            bool orthographic = false;
        };

        struct EnvironmentImageCache {
            std::mutex mutex;
            std::shared_ptr<const EnvironmentImage> image;
        };

        [[nodiscard]] EnvironmentImageCache& environmentImageCache() {
            static EnvironmentImageCache cache;
            return cache;
        }

        [[nodiscard]] std::filesystem::path resolveEnvironmentPath(const std::filesystem::path& requested) {
            if (requested.empty() || requested.is_absolute()) {
                return requested;
            }
            if (lfs::core::native_fs::exists(requested)) {
                return requested;
            }

            const std::array candidates{
                lfs::core::getAssetsDir() / requested,
                lfs::core::getRuntimeDir() / requested,
                lfs::core::getRuntimeDir() / "assets" / requested,
            };
            for (const auto& candidate : candidates) {
                if (lfs::core::native_fs::exists(candidate)) {
                    return candidate;
                }
            }
            return lfs::core::getAssetsDir() / requested;
        }

    } // namespace

    std::expected<std::shared_ptr<const EnvironmentImage>, std::string>
    loadEnvironmentImageShared(const std::filesystem::path& environment_path) {
        const auto resolved_path = resolveEnvironmentPath(environment_path);
        auto& cache = environmentImageCache();
        std::lock_guard lock(cache.mutex);
        if (cache.image && cache.image->valid() && cache.image->path == resolved_path) {
            return cache.image;
        }

        cache.image.reset();
        if (resolved_path.empty()) {
            return std::unexpected("Environment map path is empty");
        }
        const std::string path_utf8 = lfs::core::path_to_utf8(resolved_path);
        if (!lfs::core::native_fs::exists(resolved_path)) {
            return std::unexpected(std::format("Environment map not found: {}", path_utf8));
        }

        auto [source, width, height, channels] = lfs::core::load_image_float(resolved_path);
        if (!source)
            return std::unexpected(std::format("Failed to read environment map {}", path_utf8));
        if (width <= 0 || height <= 0 || channels <= 0) {
            lfs::core::free_image_float(source);
            return std::unexpected(std::format("Invalid environment map dimensions for {}", path_utf8));
        }
        const int read_channels = channels >= 3 ? 3 : 1;

        auto image = std::make_shared<EnvironmentImage>();
        image->path = resolved_path;
        image->width = width;
        image->height = height;
        if (read_channels == 3) {
            if (channels == 3) {
                image->pixels.assign(source, source + static_cast<size_t>(width) * height * 3);
            } else {
                const size_t pixel_count =
                    static_cast<size_t>(width) * static_cast<size_t>(height);
                image->pixels.resize(pixel_count * 3u);
                for (size_t pixel = 0; pixel < pixel_count; ++pixel) {
                    image->pixels[pixel * 3u + 0u] = source[pixel * channels + 0u];
                    image->pixels[pixel * 3u + 1u] = source[pixel * channels + 1u];
                    image->pixels[pixel * 3u + 2u] = source[pixel * channels + 2u];
                }
            }
        } else {
            const size_t pixel_count =
                static_cast<size_t>(width) * static_cast<size_t>(height);
            image->pixels.resize(pixel_count * 3u);
            for (size_t pixel = 0; pixel < pixel_count; ++pixel) {
                const float value = source[pixel * channels];
                image->pixels[pixel * 3u + 0u] = value;
                image->pixels[pixel * 3u + 1u] = value;
                image->pixels[pixel * 3u + 2u] = value;
            }
        }
        lfs::core::free_image_float(source);

        cache.image = image;
        LOG_INFO("Loaded tensor environment map {}", path_utf8);
        return image;
    }

    void probeEnvironmentImage(const std::filesystem::path& environment_path) {
        const auto resolved_path = resolveEnvironmentPath(environment_path);
        if (resolved_path.empty())
            throw std::runtime_error("Environment map path is empty");
        auto extension = lfs::core::path_to_utf8(resolved_path.extension());
        std::transform(extension.begin(), extension.end(), extension.begin(),
                       [](const unsigned char value) { return static_cast<char>(std::tolower(value)); });
        if (extension == ".hdr") {
            if (!lfs::core::image_codecs::radiance_scanlines_complete(resolved_path)) {
                const auto path_utf8 = lfs::core::path_to_utf8(resolved_path);
                throw std::runtime_error(lfs::core::native_fs::exists(resolved_path)
                                             ? std::format("Environment map pixel data is incomplete: {}", path_utf8)
                                             : std::format("Environment map not found: {}", path_utf8));
            }
            return;
        }
        const auto [width, height, channels] = lfs::core::probe_image_info(resolved_path);
        if (width <= 0 || height <= 0 || channels <= 0)
            throw std::runtime_error("Invalid environment map dimensions");
    }

    std::expected<EnvironmentImage, std::string> loadEnvironmentImage(
        const std::filesystem::path& environment_path) {
        auto image = loadEnvironmentImageShared(environment_path);
        if (!image) {
            return std::unexpected(image.error());
        }
        return **image;
    }

    void releaseEnvironmentImageCache() {
        auto& cache = environmentImageCache();
        std::lock_guard lock(cache.mutex);
        cache.image.reset();
    }

    namespace {

        [[nodiscard]] glm::vec3 sampleEnvironmentBilinear(const EnvironmentImage& image,
                                                          const float u,
                                                          const float v) {
            if (!image.valid()) {
                return glm::vec3(0.0f);
            }
            const auto fetch = [&](const int px, const int py) -> envmath::Vec3 {
                const size_t index =
                    (static_cast<size_t>(py) * static_cast<size_t>(image.width) + static_cast<size_t>(px)) * 3u;
                return {image.pixels[index + 0], image.pixels[index + 1], image.pixels[index + 2]};
            };
            const auto color = envmath::sampleEnvironmentBilinear(fetch, u, v, image.width, image.height);
            return {color.x, color.y, color.z};
        }

        [[nodiscard]] glm::vec3 environmentDirectionForPixel(
            const FrameView& frame_view,
            const int x,
            const int y,
            const bool equirectangular_view) {
            const float width = static_cast<float>(std::max(frame_view.size.x, 1));
            const float height = static_cast<float>(std::max(frame_view.size.y, 1));

            float focal_x = 0.0f;
            float focal_y = 0.0f;
            float center_x = width * 0.5f;
            float center_y = height * 0.5f;
            if (frame_view.intrinsics_override.has_value() && !frame_view.orthographic) {
                const auto& intrinsics = *frame_view.intrinsics_override;
                focal_x = intrinsics.focal_x;
                focal_y = intrinsics.focal_y;
                center_x = intrinsics.center_x;
                center_y = intrinsics.center_y;
            } else {
                const auto focal = computePixelFocalLengths(frame_view.size, frame_view.focal_length_mm);
                focal_x = focal.first;
                focal_y = focal.second;
            }

            const auto dir = envmath::environmentWorldDirection(
                static_cast<float>(x),
                static_cast<float>(y),
                width,
                height,
                equirectangular_view,
                focal_x,
                focal_y,
                center_x,
                center_y,
                &frame_view.rotation[0][0],
                frame_view.orthographic);
            return {dir.x, dir.y, dir.z};
        }

        Result<std::vector<float>> renderEnvironmentBackground(
            const VideoCompositeFrameRequest& request,
            const int width,
            const int height) {
            const size_t pixel_count = static_cast<size_t>(width) * static_cast<size_t>(height);
            std::vector<float> image(3 * pixel_count, 0.0f);

            if (!request.environment.enabled) {
                for (size_t i = 0; i < pixel_count; ++i) {
                    image[i] = request.background_color.r;
                    image[pixel_count + i] = request.background_color.g;
                    image[2 * pixel_count + i] = request.background_color.b;
                }
                return image;
            }

            const float exposure = std::exp2(request.environment.exposure);
            const float rotation = glm::radians(request.environment.rotation_degrees);
            if (request.environment.skybox_sh) {
                const auto& snapshot = *request.environment.skybox_sh;
                const glm::mat3& world_to_data = request.environment.skybox_world_to_data;
                for (int y = 0; y < height; ++y) {
                    for (int x = 0; x < width; ++x) {
                        const glm::vec3 world_dir = environmentDirectionForPixel(
                            request.frame_view, x, y, request.environment.equirectangular);
                        const auto rotated = envmath::rotateAroundY(
                            {world_dir.x, world_dir.y, world_dir.z}, rotation);
                        const glm::vec3 data_dir = glm::normalize(
                            world_to_data * glm::vec3(rotated.x, rotated.y, rotated.z));
                        const auto rgb = lfs::core::eval_skybox_sh_rgb(
                            snapshot, data_dir.x, data_dir.y, data_dir.z);
                        const size_t pixel =
                            static_cast<size_t>(y) * static_cast<size_t>(width) + static_cast<size_t>(x);
                        image[pixel] = std::max(rgb[0] * exposure, 0.0f);
                        image[pixel_count + pixel] = std::max(rgb[1] * exposure, 0.0f);
                        image[2 * pixel_count + pixel] = std::max(rgb[2] * exposure, 0.0f);
                    }
                }
                return image;
            }

            auto environment = loadEnvironmentImageShared(request.environment.map_path);
            if (!environment) {
                return std::unexpected(environment.error());
            }

            for (int y = 0; y < height; ++y) {
                for (int x = 0; x < width; ++x) {
                    glm::vec3 world_dir = environmentDirectionForPixel(
                        request.frame_view, x, y, request.environment.equirectangular);
                    const auto rotated = envmath::rotateAroundY({world_dir.x, world_dir.y, world_dir.z}, rotation);
                    const auto uv = envmath::equirectUvForDirection(envmath::normalized(rotated));

                    const glm::vec3 hdr = sampleEnvironmentBilinear(**environment, uv.u, uv.v);
                    const auto color = envmath::shadeEnvironmentRadiance({hdr.x, hdr.y, hdr.z}, exposure);

                    const size_t pixel = static_cast<size_t>(y) * static_cast<size_t>(width) + static_cast<size_t>(x);
                    image[pixel] = color.x;
                    image[pixel_count + pixel] = color.y;
                    image[2 * pixel_count + pixel] = color.z;
                }
            }
            return image;
        }

        [[nodiscard]] FrameMetadata makePointCloudFrameMetadata(
            const RasterImageResult& result,
            const FrameView& frame_view) {
            const float near_plane = effectiveNearPlane(frame_view.orthographic, frame_view.near_plane);
            const float far_plane = effectiveFarPlane(frame_view.far_plane);
            return FrameMetadata{
                .viewer_backend = result.viewer_backend,
                .depth_panels = {FramePanelMetadata{
                    .depth = result.depth.is_valid() ? std::make_shared<Tensor>(result.depth) : nullptr,
                    .start_position = 0.0f,
                    .end_position = 1.0f,
                    .pixel_geometry = {
                        .storage_size = frame_view.size,
                        .full_raster_size = frame_view.cameraSize(),
                        .storage_origin = frame_view.subregion_origin,
                    },
                    .near_plane = near_plane,
                    .far_plane = far_plane,
                    .orthographic = frame_view.orthographic,
                    .depth_is_ndc = false,
                    .exact_depth = result.depth.is_valid(),
                }},
                .depth_panel_count = 1,
                .valid = result.valid,
                .flip_y = result.flip_y,
                .near_plane = near_plane,
                .far_plane = far_plane,
                .orthographic = result.orthographic};
        }

        [[nodiscard]] std::optional<glm::mat4> cameraVisualizerTransform(
            const lfs::core::Camera& camera,
            const glm::mat4& scene_transform) {
            auto rotation_tensor = camera.R();
            auto translation_tensor = camera.T();
            if (!rotation_tensor.is_valid() || !translation_tensor.is_valid()) {
                return std::nullopt;
            }
            if (rotation_tensor.device() != lfs::core::Device::CPU) {
                rotation_tensor = rotation_tensor.cpu();
            }
            if (translation_tensor.device() != lfs::core::Device::CPU) {
                translation_tensor = translation_tensor.cpu();
            }
            if (rotation_tensor.dtype() != lfs::core::DataType::Float32 ||
                translation_tensor.dtype() != lfs::core::DataType::Float32 ||
                rotation_tensor.numel() < 9 || translation_tensor.numel() < 3) {
                return std::nullopt;
            }

            glm::mat4 world_to_camera(1.0f);
            const float* const rotation = rotation_tensor.ptr<float>();
            const float* const translation = translation_tensor.ptr<float>();
            if (!rotation || !translation) {
                return std::nullopt;
            }
            for (int row = 0; row < 3; ++row) {
                for (int col = 0; col < 3; ++col) {
                    world_to_camera[col][row] = rotation[row * 3 + col];
                }
                world_to_camera[3][row] = translation[row];
            }

            return scene_transform * glm::inverse(world_to_camera) * DATA_TO_VISUALIZER_CAMERA_AXES_4;
        }

        [[nodiscard]] std::vector<glm::vec3> cameraFrustumWorldPoints(
            const lfs::core::Camera& camera,
            const glm::mat4& visualizer_camera_to_world,
            const float scale) {
            std::vector<glm::vec3> points;
            // Picking must follow the calibrated camera lens geometry, not the
            // resolution selected for loading training images. Undistortion updates
            // these calibration dimensions and FoVy together; training downscaling
            // only changes the operational decode dimensions.
            const int calibration_width = camera.camera_width();
            const int calibration_height = camera.camera_height();
            if (calibration_width <= 0 || calibration_height <= 0 || scale <= 0.0f) {
                return points;
            }

            const auto model_type = camera.camera_model_type();
            const bool requires_fov =
                model_type != lfs::core::CameraModelType::EQUIRECTANGULAR &&
                model_type != lfs::core::CameraModelType::ORTHO;
            if (requires_fov && camera.FoVy() <= 0.0f) {
                return points;
            }

            const lfs::core::CameraLensSpec spec = lfs::core::computeCameraLensSpec(camera);
            const glm::mat4 model =
                lfs::core::cameraLensModelMatrix(spec, visualizer_camera_to_world, scale);
            const std::uint32_t edge_count = lfs::core::cameraLensEdgeCount(spec.shape);
            points.reserve(static_cast<std::size_t>(edge_count) * 2u);
            for (std::uint32_t edge = 0; edge < edge_count; ++edge) {
                glm::vec3 local_a(0.0f);
                glm::vec3 local_b(0.0f);
                bool is_arrow = false;
                if (!lfs::core::cameraLensEdgeLocal(spec, edge, local_a, local_b, is_arrow)) {
                    break;
                }
                points.push_back(glm::vec3(model * glm::vec4(local_a, 1.0f)));
                points.push_back(glm::vec3(model * glm::vec4(local_b, 1.0f)));
            }
            return points;
        }

        [[nodiscard]] float pointSegmentDistance(
            const glm::vec2& point,
            const glm::vec2& a,
            const glm::vec2& b) {
            const glm::vec2 ab = b - a;
            const float denom = glm::dot(ab, ab);
            if (denom <= 1e-6f) {
                return glm::length(point - a);
            }
            const float t = std::clamp(glm::dot(point - a, ab) / denom, 0.0f, 1.0f);
            return glm::length(point - (a + ab * t));
        }

        [[nodiscard]] std::optional<glm::vec2> projectFrustumPoint(
            const glm::vec3& world_point,
            const CameraFrustumPickRequest& request) {
            const auto projected = projectWorldPoint(
                request.viewport.rotation,
                request.viewport.translation,
                request.viewport.size,
                world_point,
                request.viewport.focal_length_mm,
                request.viewport.orthographic,
                request.viewport.ortho_scale);
            if (!projected) {
                return std::nullopt;
            }

            const float scale_x = request.viewport_size.x /
                                  static_cast<float>(std::max(request.viewport.size.x, 1));
            const float scale_y = request.viewport_size.y /
                                  static_cast<float>(std::max(request.viewport.size.y, 1));
            return glm::vec2(
                request.viewport_pos.x + projected->x * scale_x,
                request.viewport_pos.y + projected->y * scale_y);
        }

        // Screen segment of a frustum edge, clipped as frustum.vert draws it: a perspective
        // edge crossing the eye plane keeps its visible part, an orthographic edge is never
        // clipped there. Empty when nothing of the edge can be drawn.
        [[nodiscard]] std::optional<std::pair<glm::vec2, glm::vec2>> projectFrustumEdge(
            glm::vec3 world_a,
            glm::vec3 world_b,
            const CameraFrustumPickRequest& request) {
            if (!request.viewport.orthographic) {
                constexpr float kMinViewZ = -1e-4f;
                const glm::mat3 world_to_view = glm::transpose(request.viewport.rotation);
                const glm::vec3 view_a = world_to_view * (world_a - request.viewport.translation);
                const glm::vec3 view_b = world_to_view * (world_b - request.viewport.translation);
                const bool a_behind = view_a.z >= kMinViewZ;
                const bool b_behind = view_b.z >= kMinViewZ;
                if (a_behind && b_behind)
                    return std::nullopt;
                if (a_behind != b_behind) {
                    // Step just inside the plane so the clipped endpoint still projects.
                    constexpr float kClipViewZ = 2.0f * kMinViewZ;
                    const float t = (kClipViewZ - view_a.z) / (view_b.z - view_a.z);
                    const glm::vec3 clipped = world_a + (world_b - world_a) * std::clamp(t, 0.0f, 1.0f);
                    (a_behind ? world_a : world_b) = clipped;
                }
            }
            const auto a = projectFrustumPoint(world_a, request);
            const auto b = projectFrustumPoint(world_b, request);
            if (!a || !b)
                return std::nullopt;
            return std::pair{*a, *b};
        }

        // GPU copies of a host point cloud, kept while its buffer and content revision stay the same.
        struct PointCloudCache {
            struct Upload {
                Tensor tensor;
                const void* source = nullptr;
                std::size_t count = 0;
                lfs::core::DataType dtype = lfs::core::DataType::Float32;
                std::uint64_t revision = 0;
            };
            Upload positions;
            Upload colors;
            Tensor packed_scratch; // CUDA raster only
        };

        // `source` dense on the GPU, as Float32 or, with keep_bytes, as its UInt8 values.
        // Revision 0 means unknown content, which is uploaded every time.
        [[nodiscard]] Tensor pointCloudInput(const Tensor& source, const bool keep_bytes,
                                             PointCloudCache::Upload* const slot, const std::uint64_t revision) {
            const auto prepared = [&] {
                const bool usable = source.dtype() == lfs::core::DataType::Float32 ||
                                    (keep_bytes && source.dtype() == lfs::core::DataType::UInt8);
                const Tensor values = usable ? source : source.to(lfs::core::DataType::Float32);
                return values.is_contiguous() ? values : values.contiguous();
            };
            if (source.device() == lfs::core::Device::GPU)
                return prepared();
            const bool cacheable = slot && revision != 0;
            const auto count = static_cast<std::size_t>(source.size(0));
            if (cacheable && slot->tensor.is_valid() && slot->source == source.data_ptr() && slot->count == count &&
                slot->dtype == source.dtype() && slot->revision == revision &&
                lfs::core::gpu_backend_of(slot->tensor) == lfs::core::default_gpu_backend())
                return slot->tensor;
            Tensor uploaded = prepared().gpu();
            if (cacheable)
                *slot = {.tensor = uploaded, .source = source.data_ptr(), .count = count, .dtype = source.dtype(), .revision = revision};
            return uploaded;
        }

        // Bool [N], set for the points inside the depth filter. `transforms` are column-major.
        [[nodiscard]] Tensor pointsInDepthFilter(const PointCloudRenderRequest& request, const Tensor& positions,
                                                 const Tensor& transforms, const Tensor& transform_indices) {
            const auto& volume = *request.filters.view_volume;
            auto inside = Tensor::ones({static_cast<std::size_t>(positions.size(0))}, lfs::core::Device::GPU,
                                       lfs::core::DataType::Bool);
            Tensor row_major;
            if (transforms.is_valid())
                row_major = transforms.reshape({-1, 4, 4}).permute({0, 2, 1}).contiguous();
            const Tensor* const matrices = row_major.is_valid() ? &row_major : nullptr;
            const Tensor* const indices = transform_indices.is_valid() ? &transform_indices : nullptr;
            if (const auto& window = request.filters.screen_window) {
                using Model = lfs::core::PointProjectionModel;
                const auto& frame = request.frame_view;
                const glm::ivec2 size = frame.cameraSize();
                const auto intrinsics = frame.containment_intrinsics.value_or(frame.getCameraIntrinsics());
                std::array<float, 9> rotation{};
                std::copy_n(glm::value_ptr(frame.rotation), 9, rotation.begin());
                const auto model = frame.orthographic               ? Model::Orthographic
                                   : request.render.equirectangular ? Model::Equirectangular
                                                                    : Model::Pinhole;
                filter_selection_by_screen_window(
                    inside, positions, rotation, {frame.translation.x, frame.translation.y, frame.translation.z},
                    model, size.x, size.y, intrinsics.focal_x, intrinsics.focal_y, intrinsics.center_x,
                    intrinsics.center_y, frame.ortho_scale, -volume.max.z, -volume.min.z, window->scale_x,
                    window->scale_y, window->offset_x, window->offset_y, matrices, indices);
                return inside;
            }
            const auto upload = [](const float* const values, const std::vector<std::size_t>& shape, const std::size_t count) {
                return Tensor::from_vector(std::vector<float>(values, values + count), lfs::core::TensorShape(shape),
                                           lfs::core::Device::GPU);
            };
            const auto to_local = upload(glm::value_ptr(volume.transform), {4, 4}, 16);
            const auto low = upload(glm::value_ptr(volume.min), {3}, 3);
            const auto high = upload(glm::value_ptr(volume.max), {3}, 3);
            lfs::core::filter_points(inside, &positions,
                                     {.transforms = matrices,
                                      .indices = indices,
                                      .box_transform = &to_local,
                                      .box_min = &low,
                                      .box_max = &high});
            return inside;
        }

        Result<RasterImageResult> renderTensorPointCloud(
            const Tensor& positions_source,
            const Tensor& colors_source,
            const PointCloudRenderRequest& request,
            const Tensor* const deleted_mask_source,
            PointCloudCache* const cache = nullptr,
            const std::uint64_t content_revision = 0) {
            if (request.frame_view.size.x <= 0 || request.frame_view.size.y <= 0) {
                return std::unexpected("Invalid viewport dimensions");
            }
            const auto width_pixels = static_cast<std::size_t>(request.frame_view.size.x);
            const auto height_pixels = static_cast<std::size_t>(request.frame_view.size.y);
            if (width_pixels > std::numeric_limits<std::size_t>::max() / height_pixels) {
                return std::unexpected("Viewport dimensions overflow pixel count");
            }
            if (!positions_source.is_valid() || positions_source.ndim() != 2 || positions_source.size(1) != 3) {
                return std::unexpected("Point cloud positions must have shape [N, 3]");
            }
            if (!colors_source.is_valid() || colors_source.ndim() != 2 || colors_source.size(1) != 3 ||
                colors_source.size(0) != positions_source.size(0)) {
                return std::unexpected("Point cloud colors must have shape [N, 3]");
            }
            if (deleted_mask_source && deleted_mask_source->is_valid() &&
                deleted_mask_source->numel() != positions_source.size(0)) {
                return std::unexpected("Point cloud deleted mask must match point count");
            }

            const std::uint64_t revision =
                request.scene.data_revision != 0 ? request.scene.data_revision : content_revision;
            const Tensor positions_cuda =
                pointCloudInput(positions_source, false, cache ? &cache->positions : nullptr, revision);
            // UInt8 colors stay bytes on the GPU: a quarter of the upload and memory of Float32.
            Tensor colors_cuda = pointCloudInput(colors_source, true, cache ? &cache->colors : nullptr, revision);

            Tensor transform_indices_cuda;
            if (request.scene.transform_indices && request.scene.transform_indices->is_valid() &&
                request.scene.transform_indices->numel() == positions_source.size(0)) {
                transform_indices_cuda = *request.scene.transform_indices;
                if (transform_indices_cuda.dtype() != lfs::core::DataType::Int32) {
                    transform_indices_cuda = transform_indices_cuda.to(lfs::core::DataType::Int32);
                }
                if (transform_indices_cuda.device() != lfs::core::Device::GPU) {
                    transform_indices_cuda = transform_indices_cuda.gpu();
                }
                transform_indices_cuda = transform_indices_cuda.contiguous();
            }

            const std::vector<glm::mat4>* const transforms_ptr = request.scene.model_transforms;
            const std::vector<glm::mat4> empty_transforms;
            const auto& transforms = transforms_ptr ? *transforms_ptr : empty_transforms;

            Tensor transforms_cuda;
            if (!transforms.empty()) {
                std::vector<float> transforms_host(transforms.size() * 16);
                for (size_t i = 0; i < transforms.size(); ++i) {
                    const float* m = glm::value_ptr(transforms[i]);
                    std::copy(m, m + 16, transforms_host.begin() + static_cast<std::ptrdiff_t>(i * 16));
                }
                transforms_cuda = Tensor::from_vector(
                                      transforms_host,
                                      {transforms.size(), static_cast<size_t>(16)},
                                      lfs::core::Device::CPU)
                                      .gpu()
                                      .contiguous();
            }

            Tensor visibility_cuda;
            if (!request.scene.node_visibility_mask.empty()) {
                std::vector<int> mask_host(request.scene.node_visibility_mask.size());
                for (size_t i = 0; i < mask_host.size(); ++i) {
                    mask_host[i] = request.scene.node_visibility_mask[i] ? 1 : 0;
                }
                visibility_cuda = Tensor::from_vector(
                                      mask_host,
                                      {mask_host.size()},
                                      lfs::core::Device::CPU)
                                      .gpu()
                                      .to(lfs::core::DataType::UInt8)
                                      .contiguous();
            }

            Tensor deleted_mask_cuda;
            if (deleted_mask_source && deleted_mask_source->is_valid()) {
                deleted_mask_cuda = *deleted_mask_source;
                if (deleted_mask_cuda.dtype() != lfs::core::DataType::Bool) {
                    deleted_mask_cuda = deleted_mask_cuda.to(lfs::core::DataType::Bool);
                }
                if (deleted_mask_cuda.device() != lfs::core::Device::GPU) {
                    deleted_mask_cuda = deleted_mask_cuda.gpu();
                }
                deleted_mask_cuda = deleted_mask_cuda.contiguous();
            }

            // A mask sized for another point count is stale; draw the points without it.
            const auto prepare_overlay_mask = [&](const Tensor* source) {
                if (!source || !source->is_valid() || source->numel() != positions_source.size(0))
                    return Tensor{};
                Tensor result = source->to(lfs::core::DataType::UInt8);
                if (result.device() != lfs::core::Device::GPU)
                    result = result.gpu();
                return result.contiguous();
            };
            Tensor selection_cuda = prepare_overlay_mask(request.overlay.selection_mask.get());
            Tensor preview_cuda = prepare_overlay_mask(request.overlay.transient_mask.mask);
            std::vector<float> selection_colors;
            if (selection_cuda.is_valid() || preview_cuda.is_valid()) {
                selection_colors.reserve(kSelectionColorTableCount * 4);
                for (const auto& color : request.overlay.selection_colors)
                    selection_colors.insert(selection_colors.end(), {color.r, color.g, color.b, color.a});
            }

            const glm::mat4 view = request.frame_view.getViewMatrix();
            // A clipped target keeps the full camera: points project into camera_size and
            // land at pixel - subregion_origin in the target.
            const glm::ivec2 camera_size = request.frame_view.cameraSize();
            const float near_plane =
                effectiveNearPlane(request.frame_view.orthographic, request.frame_view.near_plane);
            glm::mat4 projection = createProjectionMatrix(
                camera_size,
                focalLengthToVFov(request.frame_view.focal_length_mm),
                request.frame_view.orthographic,
                request.frame_view.ortho_scale,
                near_plane,
                request.frame_view.far_plane);
            if (!request.frame_view.orthographic && request.frame_view.intrinsics_override) {
                const auto& intrinsics = *request.frame_view.intrinsics_override;
                const float raster_width = static_cast<float>(std::max(camera_size.x, 1));
                const float raster_height = static_cast<float>(std::max(camera_size.y, 1));
                projection[0][0] = 2.0f * intrinsics.focal_x / raster_width;
                projection[1][1] = 2.0f * intrinsics.focal_y / raster_height;
                projection[2][0] = 1.0f - 2.0f * intrinsics.center_x / raster_width;
                projection[2][1] = 2.0f * intrinsics.center_y / raster_height - 1.0f;
            }
            const glm::mat4 view_proj = projection * view;

            const int width = request.frame_view.size.x;
            const int height = request.frame_view.size.y;
            const auto optional_tensor = [](const Tensor& tensor) { return tensor.is_valid() ? &tensor : nullptr; };

            // Outside the depth filter points join the deleted mask, or are drawn dark and untinted.
            if (request.filters.view_volume &&
                (request.filters.cull_outside_view_volume || request.filters.dim_outside_view_volume)) {
                const auto inside =
                    pointsInDepthFilter(request, positions_cuda, transforms_cuda, transform_indices_cuda);
                const auto outside = inside.logical_not();
                if (request.filters.cull_outside_view_volume) {
                    deleted_mask_cuda = deleted_mask_cuda.is_valid()
                                            ? deleted_mask_cuda.logical_or(outside).contiguous()
                                            : outside.contiguous();
                } else {
                    if (colors_cuda.dtype() == lfs::core::DataType::UInt8)
                        colors_cuda = colors_cuda.to(lfs::core::DataType::Float32) / 255.0f;
                    const Tensor dimmed = (colors_cuda.slice(1, 0, 1) * 0.2126f + colors_cuda.slice(1, 1, 2) * 0.7152f +
                                           colors_cuda.slice(1, 2, 3) * 0.0722f) *
                                          pcraster::DEPTH_FILTER_BRIGHTNESS;
                    colors_cuda = Tensor::where(inside.unsqueeze(1), colors_cuda, dimmed).contiguous();
                    // The masks may be the caller's own tensors.
                    for (auto* const mask : {&selection_cuda, &preview_cuda})
                        if (mask->is_valid())
                            *mask = mask->masked_fill(outside, 0.0f).contiguous();
                }
            }

            const auto point_backend = lfs::core::gpu_backend_of(positions_cuda);
            // Vulkan and Metal splat through the tensor backend's rasterizer.
            if (point_backend != lfs::core::GpuBackend::CUDA) {
                // It has no polygon crop: the points the polygon hides join the deleted mask.
                if (const auto& polygon = request.filters.crop_polygon;
                    polygon && lfs::core::crop_polygon::isValidOutline(polygon->vertices) &&
                    lfs::core::crop_polygon::isValidHalfDepth(polygon->half_depth)) {
                    if (request.filters.crop_desaturate)
                        return std::unexpected(std::format(
                            "{} point-cloud rendering cannot dim the points outside a crop polygon; "
                            "turn off desaturated cropping or render with the CUDA backend",
                            lfs::core::gpu_backend_name(point_backend.value_or(lfs::core::GpuBackend::Vulkan))));
                    Tensor world = positions_cuda;
                    if (transforms_cuda.is_valid()) {
                        // Column-major model transforms, picked per point like the rasterizer does.
                        const auto count = static_cast<int>(transforms_cuda.size(0));
                        const auto matrices =
                            transform_indices_cuda.is_valid()
                                ? transforms_cuda.index_select(0, transform_indices_cuda.clamp(0, count - 1))
                                : transforms_cuda.slice(0, 0, 1).expand({static_cast<int>(positions_cuda.size(0)), 16});
                        const auto x = positions_cuda.slice(1, 0, 1), y = positions_cuda.slice(1, 1, 2),
                                   z = positions_cuda.slice(1, 2, 3);
                        const auto row = [&](const size_t r) {
                            return matrices.slice(1, r, r + 1) * x + matrices.slice(1, r + 4, r + 5) * y +
                                   matrices.slice(1, r + 8, r + 9) * z + matrices.slice(1, r + 12, r + 13);
                        };
                        world = Tensor::cat({row(0), row(1), row(2)}, 1).contiguous();
                    }
                    const auto inside = lfs::core::compute_crop_polygon_mask(world, polygon->vertices,
                                                                             polygon->half_depth, polygon->transform);
                    const auto hidden = request.filters.crop_inverse ? inside : inside.logical_not();
                    deleted_mask_cuda = deleted_mask_cuda.is_valid() ? deleted_mask_cuda.logical_or(hidden).contiguous()
                                                                     : hidden.contiguous();
                }
                if (colors_cuda.dtype() == lfs::core::DataType::UInt8)
                    colors_cuda = colors_cuda.to(lfs::core::DataType::Float32) / 255.0f;
                // The backend rasterizer maps NDC [-1, 1] to the pixel indices [0, size - 1] of
                // its target. A projective camera is remapped so that NDC spans the full camera and
                // pixel i covers [i, i + 1), seen from the target's origin; an equirectangular one
                // renders the full camera and keeps the window.
                const glm::ivec2 origin = request.frame_view.subregion_origin;
                const bool clipped = camera_size != glm::ivec2(width, height) || origin != glm::ivec2(0);
                const bool crop_full_camera =
                    clipped && request.render.equirectangular && origin.x >= 0 && origin.y >= 0 &&
                    origin.x + width <= camera_size.x && origin.y + height <= camera_size.y;
                glm::mat4 raster_view_proj = view_proj;
                if (!request.render.equirectangular) {
                    const glm::vec2 last = glm::max(glm::vec2(width - 1, height - 1), 1.0f);
                    const glm::vec2 scale = glm::vec2(camera_size) / last;
                    const glm::vec2 shift = (glm::vec2(camera_size - 1) - 2.0f * glm::vec2(origin)) / last - 1.0f;
                    glm::mat4 window(1.0f);
                    window[0][0] = scale.x;
                    window[3][0] = shift.x;
                    window[1][1] = scale.y;
                    window[3][1] = -shift.y;
                    raster_view_proj = window * view_proj;
                }
                // It also stops depths at zero. Orthographic views show points behind the eye, so
                // measure from further back; points beyond the setback share one depth.
                constexpr float kMaxSetback = 4096.0f;
                const float setback =
                    request.frame_view.orthographic ? std::clamp(-near_plane, 0.0f, kMaxSetback) : 0.0f;
                glm::mat4 raster_view = view;
                raster_view[3][2] -= setback;
                lfs::core::PointRaster raster{
                    .width = crop_full_camera ? camera_size.x : width,
                    .height = crop_full_camera ? camera_size.y : height,
                    .orthographic = request.frame_view.orthographic,
                    .equirectangular = request.render.equirectangular,
                    .transparent_background = request.transparent_background,
                    // World height of the target, which sets the orthographic disk radius.
                    .ortho_scale = static_cast<float>(height) / std::max(request.frame_view.ortho_scale, 1.0e-5f),
                    .focal_y = request.frame_view.getCameraIntrinsics().focal_y,
                    .voxel_size = request.render.voxel_size * request.render.scaling_modifier,
                    .far_plane = EMPTY_VIEW_DEPTH,
                    .background = {request.frame_view.background_color.r, request.frame_view.background_color.g,
                                   request.frame_view.background_color.b},
                    .crop_inverse = request.filters.crop_inverse,
                    .crop_desaturate = request.filters.crop_desaturate,
                    .selection_colors = selection_colors,
                    .preview_additive = request.overlay.transient_mask.additive,
                };
                std::copy_n(glm::value_ptr(raster_view), 16, raster.view.begin());
                std::copy_n(glm::value_ptr(raster_view_proj), 16, raster.view_projection.begin());
                if (request.filters.crop_box) {
                    const auto& crop = *request.filters.crop_box;
                    raster.crop = lfs::core::PointRasterCrop::Box;
                    std::copy_n(glm::value_ptr(crop.transform), 16, raster.crop_to_local.begin());
                    raster.crop_min = {crop.min.x, crop.min.y, crop.min.z};
                    raster.crop_max = {crop.max.x, crop.max.y, crop.max.z};
                } else if (request.filters.crop_ellipsoid) {
                    const auto& ellipsoid = *request.filters.crop_ellipsoid;
                    raster.crop = lfs::core::PointRasterCrop::Ellipsoid;
                    std::copy_n(glm::value_ptr(ellipsoid.transform), 16, raster.crop_to_local.begin());
                    raster.crop_min = {ellipsoid.radii.x, ellipsoid.radii.y, ellipsoid.radii.z};
                }
                auto [image_tensor, depth_tensor] = lfs::core::rasterize_points(
                    positions_cuda, colors_cuda, raster, optional_tensor(transforms_cuda),
                    optional_tensor(transform_indices_cuda), optional_tensor(visibility_cuda),
                    optional_tensor(deleted_mask_cuda), optional_tensor(selection_cuda),
                    optional_tensor(preview_cuda));
                if (setback > 0.0f) {
                    const auto empty = depth_tensor >= MAX_VALID_VIEW_DEPTH;
                    depth_tensor = (depth_tensor - setback).masked_fill(empty, EMPTY_VIEW_DEPTH);
                }
                if (crop_full_camera) {
                    const auto window = [&](const Tensor& full) {
                        return full
                            .slice(1, static_cast<size_t>(origin.y), static_cast<size_t>(origin.y + height))
                            .slice(2, static_cast<size_t>(origin.x), static_cast<size_t>(origin.x + width))
                            .contiguous();
                    };
                    image_tensor = window(image_tensor);
                    depth_tensor = window(depth_tensor);
                }
                return RasterImageResult{
                    .image = std::move(image_tensor),
                    .depth = std::move(depth_tensor),
                    .viewer_backend = point_backend == lfs::core::GpuBackend::Metal ? ViewerBackend::Metal : ViewerBackend::Vulkan,
                    .valid = true,
                    .far_plane = request.frame_view.far_plane,
                    .orthographic = request.frame_view.orthographic};
            }
#if LFS_HAS_CUDA
            const int channels = request.transparent_background ? 4 : 3;

            Tensor image_tensor = Tensor::empty(
                {static_cast<size_t>(channels), static_cast<size_t>(height), static_cast<size_t>(width)},
                lfs::core::Device::GPU, lfs::core::DataType::Float32);
            Tensor depth_tensor = Tensor::empty(
                {static_cast<size_t>(1), static_cast<size_t>(height), static_cast<size_t>(width)},
                lfs::core::Device::GPU, lfs::core::DataType::Float32);

            const std::size_t pixels = width_pixels * height_pixels;
            if (cache && (!cache->packed_scratch.is_valid() || cache->packed_scratch.numel() < pixels))
                cache->packed_scratch = Tensor::empty({pixels}, lfs::core::Device::GPU, lfs::core::DataType::Int64);

            static_assert(pcraster::kEmptyViewDepth == EMPTY_VIEW_DEPTH);
            const bool byte_colors = colors_cuda.dtype() == lfs::core::DataType::UInt8;
            lfs::core::pin_operands({&positions_cuda, &colors_cuda, cache ? &cache->packed_scratch : nullptr});
            pcraster::LaunchParams params{};
            params.positions = positions_cuda.ptr<float>();
            params.colors = byte_colors ? nullptr : colors_cuda.ptr<float>();
            params.colors_u8 = byte_colors ? colors_cuda.ptr<std::uint8_t>() : nullptr;
            if (cache)
                params.packed_scratch = reinterpret_cast<std::uint64_t*>(cache->packed_scratch.ptr<std::int64_t>());
            params.transforms = transforms_cuda.is_valid() ? transforms_cuda.ptr<float>() : nullptr;
            params.transform_indices =
                transform_indices_cuda.is_valid() ? transform_indices_cuda.ptr<std::int32_t>() : nullptr;
            params.visibility_mask = visibility_cuda.is_valid() ? visibility_cuda.ptr<std::uint8_t>() : nullptr;
            params.deleted_mask = deleted_mask_cuda.is_valid() ? deleted_mask_cuda.ptr<bool>() : nullptr;
            Tensor selection_colors_cuda;
            if (!selection_colors.empty())
                selection_colors_cuda = Tensor::from_vector(
                    selection_colors, {kSelectionColorTableCount, size_t{4}}, lfs::core::Device::GPU);
            params.selection_mask = selection_cuda.is_valid() ? selection_cuda.ptr<std::uint8_t>() : nullptr;
            params.preview_mask = preview_cuda.is_valid() ? preview_cuda.ptr<std::uint8_t>() : nullptr;
            params.selection_colors = selection_colors_cuda.is_valid() ? selection_colors_cuda.ptr<float>() : nullptr;
            params.preview_additive = request.overlay.transient_mask.additive;
            lfs::core::pin_operands({&selection_cuda, &preview_cuda, &selection_colors_cuda});
            params.n_points = static_cast<std::size_t>(positions_source.size(0));
            params.n_transforms = static_cast<int>(transforms.size());
            params.n_visibility = static_cast<int>(request.scene.node_visibility_mask.size());
            params.has_crop = request.filters.crop_box.has_value();
            if (params.has_crop) {
                const auto& crop = *request.filters.crop_box;
                std::copy_n(glm::value_ptr(crop.transform), 16, params.crop.to_local);
                params.crop.min[0] = crop.min.x;
                params.crop.min[1] = crop.min.y;
                params.crop.min[2] = crop.min.z;
                params.crop.max[0] = crop.max.x;
                params.crop.max[1] = crop.max.y;
                params.crop.max[2] = crop.max.z;
                params.crop.inverse = request.filters.crop_inverse;
                params.crop.desaturate = request.filters.crop_desaturate;
            }
            params.has_crop_ellipsoid = request.filters.crop_ellipsoid.has_value();
            if (params.has_crop_ellipsoid) {
                const auto& ellipsoid = *request.filters.crop_ellipsoid;
                std::copy_n(glm::value_ptr(ellipsoid.transform), 16, params.crop_ellipsoid.to_local);
                params.crop_ellipsoid.radii[0] = ellipsoid.radii.x;
                params.crop_ellipsoid.radii[1] = ellipsoid.radii.y;
                params.crop_ellipsoid.radii[2] = ellipsoid.radii.z;
                params.crop_ellipsoid.inverse = request.filters.crop_inverse;
                params.crop_ellipsoid.desaturate = request.filters.crop_desaturate;
            }
            static_assert(pcraster::kMaxCropPolygonVertices == lfs::core::crop_polygon::kMaxVertices);
            const auto& polygon = request.filters.crop_polygon;
            params.has_crop_polygon = polygon && polygon->vertices.size() >= lfs::core::crop_polygon::kMinVertices &&
                                      polygon->vertices.size() <= lfs::core::crop_polygon::kMaxVertices;
            if (params.has_crop_polygon) {
                std::copy_n(glm::value_ptr(polygon->transform), 16, params.crop_polygon.to_local);
                for (size_t i = 0; i < polygon->vertices.size(); ++i) {
                    params.crop_polygon.vertices[2 * i] = polygon->vertices[i].x;
                    params.crop_polygon.vertices[2 * i + 1] = polygon->vertices[i].y;
                }
                params.crop_polygon.count = static_cast<int>(polygon->vertices.size());
                params.crop_polygon.half_depth = polygon->half_depth;
                params.crop_polygon.inverse = request.filters.crop_inverse;
                params.crop_polygon.desaturate = request.filters.crop_desaturate;
            }
            std::copy_n(glm::value_ptr(view), 16, params.view);
            std::copy_n(glm::value_ptr(view_proj), 16, params.view_proj);
            params.width = width;
            params.height = height;
            params.camera_width = camera_size.x;
            params.camera_height = camera_size.y;
            params.origin_x = request.frame_view.subregion_origin.x;
            params.origin_y = request.frame_view.subregion_origin.y;
            params.channels = channels;
            params.equirectangular = request.render.equirectangular;
            params.orthographic = request.frame_view.orthographic;
            params.ortho_scale = request.frame_view.ortho_scale;
            params.focal_y = request.frame_view.getCameraIntrinsics().focal_y;
            params.voxel_size = request.render.voxel_size;
            params.scaling_modifier = request.render.scaling_modifier;
            params.far_plane = request.frame_view.far_plane;
            params.bg_r = request.frame_view.background_color.r;
            params.bg_g = request.frame_view.background_color.g;
            params.bg_b = request.frame_view.background_color.b;
            params.bg_a = 1.0f;
            params.transparent_background = request.transparent_background;
            params.image = image_tensor.ptr<float>();
            params.depth = depth_tensor.ptr<float>();
            params.stream = image_tensor.stream();

            if (const cudaError_t status = pcraster::launchPointCloudRaster(params);
                status != cudaSuccess) {
                return std::unexpected(std::format("Point cloud rasterization failed: {}",
                                                   cudaGetErrorString(status)));
            }

            return RasterImageResult{
                .image = std::move(image_tensor),
                .depth = std::move(depth_tensor),
                .viewer_backend = ViewerBackend::Cuda,
                .valid = true,
                .far_plane = request.frame_view.far_plane,
                .orthographic = request.frame_view.orthographic};
#else
            return std::unexpected("CUDA tensors in a build without CUDA");
#endif
        }

        [[nodiscard]] Result<Tensor> toCpuChwFloatTensor(const Tensor& image) {
            if (!image.is_valid() || image.ndim() != 3) {
                return std::unexpected("Invalid image tensor");
            }
            const auto layout = detectImageLayout(image);
            if (layout == ImageLayout::Unknown) {
                return std::unexpected("Unsupported image tensor layout");
            }
            Tensor formatted = image;
            if (formatted.dtype() == lfs::core::DataType::UInt8) {
                formatted = formatted.to(lfs::core::DataType::Float32) / 255.0f;
            } else if (formatted.dtype() != lfs::core::DataType::Float32) {
                formatted = formatted.to(lfs::core::DataType::Float32);
            }
            if (layout == ImageLayout::HWC) {
                formatted = formatted.permute({2, 0, 1}).contiguous();
            }
            return formatted.cpu().contiguous();
        }

        Result<Tensor> composeVideoFrame(
            const std::shared_ptr<lfs::core::Tensor>& primary_image,
            const FrameMetadata* primary_metadata,
            const VideoCompositeFrameRequest& request) {
            const int width = request.frame_view.size.x > 0 ? request.frame_view.size.x : request.viewport.size.x;
            const int height = request.frame_view.size.y > 0 ? request.frame_view.size.y : request.viewport.size.y;
            if (width <= 0 || height <= 0) {
                return std::unexpected("Invalid video composite dimensions");
            }

            const size_t pixel_count = static_cast<size_t>(width) * height;
            auto background = renderEnvironmentBackground(request, width, height);
            if (!background) {
                return std::unexpected(background.error());
            }
            std::vector<float> image = std::move(*background);
            std::vector<float> depth(pixel_count, request.frame_view.far_plane);

            if (primary_image && primary_image->is_valid()) {
                auto cpu_image = toCpuChwFloatTensor(*primary_image);
                if (!cpu_image) {
                    return std::unexpected(cpu_image.error());
                }
                const auto& img = *cpu_image;
                const auto layout = detectImageLayout(img);
                const int src_w = imageWidth(img, layout);
                const int src_h = imageHeight(img, layout);
                const int channels = imageChannels(img, layout);
                const float* src = img.ptr<float>();
                for (int y = 0; y < height; ++y) {
                    const int sy = std::clamp(static_cast<int>(
                                                  static_cast<float>(y) * src_h / std::max(height, 1)),
                                              0, src_h - 1);
                    for (int x = 0; x < width; ++x) {
                        const int sx = std::clamp(static_cast<int>(
                                                      static_cast<float>(x) * src_w / std::max(width, 1)),
                                                  0, src_w - 1);
                        const size_t dst = static_cast<size_t>(y) * width + x;
                        const size_t src_pixel = static_cast<size_t>(sy) * src_w + sx;
                        const float src_r = src[src_pixel];
                        const float src_g = src[static_cast<size_t>(1) * src_h * src_w + src_pixel];
                        const float src_b = src[static_cast<size_t>(2) * src_h * src_w + src_pixel];
                        if (channels == 4) {
                            const float alpha = src[static_cast<size_t>(3) * src_h * src_w + src_pixel];
                            image[dst] = glm::mix(image[dst], src_r, alpha);
                            image[pixel_count + dst] = glm::mix(image[pixel_count + dst], src_g, alpha);
                            image[2 * pixel_count + dst] = glm::mix(image[2 * pixel_count + dst], src_b, alpha);
                        } else {
                            image[dst] = src_r;
                            image[pixel_count + dst] = src_g;
                            image[2 * pixel_count + dst] = src_b;
                        }
                    }
                }

                if (primary_metadata && primary_metadata->primaryDepth() &&
                    primary_metadata->primaryDepth()->is_valid()) {
                    Tensor depth_cpu = primary_metadata->primaryDepth()->cpu().contiguous();
                    if (depth_cpu.ndim() == 3 && depth_cpu.dtype() == lfs::core::DataType::Float32) {
                        const int depth_h = static_cast<int>(depth_cpu.size(1));
                        const int depth_w = static_cast<int>(depth_cpu.size(2));
                        const float* depth_src = depth_cpu.ptr<float>();
                        for (int y = 0; y < height; ++y) {
                            const int sy = std::clamp(static_cast<int>(
                                                          static_cast<float>(y) * depth_h / std::max(height, 1)),
                                                      0, depth_h - 1);
                            for (int x = 0; x < width; ++x) {
                                const int sx = std::clamp(static_cast<int>(
                                                              static_cast<float>(x) * depth_w / std::max(width, 1)),
                                                          0, depth_w - 1);
                                depth[static_cast<size_t>(y) * width + x] =
                                    depth_src[static_cast<size_t>(sy) * depth_w + sx];
                            }
                        }
                    }
                }
            }

            if (request.prerendered_meshes != nullptr) {
                const auto& mesh_layer = *request.prerendered_meshes;
                if (!mesh_layer.rgba.is_valid() || !mesh_layer.view_depth.is_valid()) {
                    return std::unexpected("Pre-rendered mesh layer is invalid");
                }
                Tensor mesh_rgba = mesh_layer.rgba.cpu().contiguous();
                Tensor mesh_depth = mesh_layer.view_depth.cpu().contiguous();
                if (mesh_rgba.dtype() != lfs::core::DataType::Float32 ||
                    mesh_rgba.ndim() != 3 || mesh_rgba.size(0) != 4u ||
                    mesh_rgba.size(1) != static_cast<size_t>(height) ||
                    mesh_rgba.size(2) != static_cast<size_t>(width) ||
                    mesh_depth.dtype() != lfs::core::DataType::Float32 ||
                    mesh_depth.ndim() != 2 ||
                    mesh_depth.size(0) != static_cast<size_t>(height) ||
                    mesh_depth.size(1) != static_cast<size_t>(width)) {
                    return std::unexpected("Pre-rendered mesh layer dimensions must match the composite frame");
                }

                const float* rgba = mesh_rgba.ptr<float>();
                const float* view_depth = mesh_depth.ptr<float>();
                for (size_t pixel = 0; pixel < pixel_count; ++pixel) {
                    const float alpha = std::clamp(rgba[3u * pixel_count + pixel], 0.0f, 1.0f);
                    if (alpha > 0.0f && view_depth[pixel] < depth[pixel]) {
                        const float inv_alpha = 1.0f - alpha;
                        // Offscreen mesh RGBA is rendered premultiplied over transparent black
                        // (opaque pixels have alpha==1 and inv_alpha==0).
                        image[pixel] = std::clamp(rgba[pixel] + image[pixel] * inv_alpha, 0.0f, 1.0f);
                        image[pixel_count + pixel] =
                            std::clamp(rgba[pixel_count + pixel] + image[pixel_count + pixel] * inv_alpha, 0.0f, 1.0f);
                        image[2u * pixel_count + pixel] =
                            std::clamp(rgba[2u * pixel_count + pixel] + image[2u * pixel_count + pixel] * inv_alpha, 0.0f, 1.0f);
                        if (alpha >= 0.5f) {
                            depth[pixel] = view_depth[pixel];
                        }
                    }
                }
                return Tensor::from_vector(
                           image,
                           {static_cast<size_t>(3), static_cast<size_t>(height), static_cast<size_t>(width)},
                           lfs::core::Device::CPU)
                    .gpu();
            }

            return Tensor::from_vector(
                       image,
                       {static_cast<size_t>(3), static_cast<size_t>(height), static_cast<size_t>(width)},
                       lfs::core::Device::CPU)
                .gpu();
        }
    } // namespace

    class UtilityRenderingEngine final : public RenderingEngine {
    public:
        ~UtilityRenderingEngine() override {
            shutdown();
        }

        Result<void> initialize() override {
            initialized_ = true;
            return {};
        }

        void shutdown() override {
            point_cloud_cache_ = {};
            initialized_ = false;
        }

        bool isInitialized() const override {
            return initialized_;
        }

        Result<GpuFrame> renderPointCloudGpuFrame(
            const lfs::core::SplatData& splat_data,
            const PointCloudRenderRequest& request) override {
            auto image_result = renderPointCloudImage(splat_data, request);
            if (!image_result || !image_result->image) {
                return std::unexpected(image_result ? "Point-cloud GPU-frame render returned no image"
                                                    : image_result.error());
            }
            return cacheTensorFrame(image_result->image, image_result->metadata, request.frame_view.size);
        }

        Result<PointCloudImageResult> renderPointCloudImage(
            const lfs::core::SplatData& splat_data,
            const PointCloudRenderRequest& request) override {
            constexpr float SH_C0 = 0.28209479177387814f;
            Tensor colors;
            try {
                colors = (splat_data.sh0_raw().slice(1, 0, 1).squeeze(1) * SH_C0 + 0.5f).clamp(0.0f, 1.0f);
            } catch (const std::exception& e) {
                return std::unexpected(std::format("Failed to derive point colors from SH data: {}", e.what()));
            }

            auto result = renderTensorPointCloud(
                splat_data.get_means(),
                colors,
                request,
                splat_data.has_deleted_mask() ? &splat_data.deleted() : nullptr,
                &point_cloud_cache_);
            if (!result) {
                return std::unexpected(result.error());
            }

            return PointCloudImageResult{
                .image = std::make_shared<Tensor>(std::move(result->image)),
                .metadata = makePointCloudFrameMetadata(*result, request.frame_view)};
        }

        Result<PointCloudImageResult> renderPointCloudImage(
            const lfs::core::PointCloud& point_cloud,
            const PointCloudRenderRequest& request) override {
            auto result = renderTensorPointCloud(
                point_cloud.means,
                point_cloud.colors,
                request,
                nullptr,
                &point_cloud_cache_,
                point_cloud.render_cache_revision);
            if (!result) {
                return std::unexpected(result.error());
            }

            return PointCloudImageResult{
                .image = std::make_shared<Tensor>(std::move(result->image)),
                .metadata = makePointCloudFrameMetadata(*result, request.frame_view)};
        }

        Result<GpuFrame> renderPointCloudGpuFrame(
            const lfs::core::PointCloud& point_cloud,
            const PointCloudRenderRequest& request) override {
            auto image_result = renderPointCloudImage(point_cloud, request);
            if (!image_result || !image_result->image) {
                return std::unexpected(image_result ? "Raw point-cloud GPU-frame render returned no image"
                                                    : image_result.error());
            }
            return cacheTensorFrame(image_result->image, image_result->metadata, request.frame_view.size);
        }

        Result<GpuFrame> materializeGpuFrame(
            const std::shared_ptr<lfs::core::Tensor>& image,
            const FrameMetadata& metadata,
            const glm::ivec2& viewport_size) override {
            if (!image || !image->is_valid()) {
                return std::unexpected("Cannot materialize an empty tensor frame");
            }
            return cacheTensorFrame(image, metadata, viewport_size);
        }

        Result<std::shared_ptr<lfs::core::Tensor>> readbackGpuFrameColor(
            const GpuFrame& frame) override {
            if (!frame.valid() || frame.color.id != cached_tensor_frame_id_ || !cached_tensor_frame_image_) {
                return std::unexpected("Tensor-backed GPU frame is no longer available");
            }
            return cached_tensor_frame_image_;
        }

        Result<lfs::core::Tensor> renderVideoCompositeFrame(
            const std::optional<GpuFrame>& primary_frame,
            const VideoCompositeFrameRequest& request) override {
            std::shared_ptr<lfs::core::Tensor> primary_image;
            const FrameMetadata* primary_metadata = nullptr;
            if (primary_frame) {
                auto image = readbackGpuFrameColor(*primary_frame);
                if (image && *image) {
                    primary_image = *image;
                    primary_metadata = &cached_tensor_frame_metadata_;
                } else {
                    return std::unexpected(image.error());
                }
            }

            auto composite = composeVideoFrame(primary_image, primary_metadata, request);
            if (!composite) {
                return std::unexpected(composite.error());
            }
            return std::move(*composite);
        }

        Result<int> pickCameraFrustum(
            const std::vector<std::shared_ptr<const lfs::core::Camera>>& cameras,
            const CameraFrustumPickRequest& request) override {
            if (cameras.empty() || request.viewport_size.x <= 0.0f || request.viewport_size.y <= 0.0f ||
                request.viewport.size.x <= 0 || request.viewport.size.y <= 0) {
                return -1;
            }

            constexpr float HIT_RADIUS_PIXELS = 12.0f;
            const auto& frustums = pickFrustums(cameras, request);
            // Every mouse move picks: a large capture has tens of thousands of frustums, nearly all far from the
            // cursor, so each is projected once and rejected by its screen bounds before any edge distance.
            pick_distances_.resize(frustums.size());
            tbb::parallel_for(tbb::blocked_range<size_t>(0, frustums.size(), 256), [&](const tbb::blocked_range<size_t>& range) {
                for (size_t i = range.begin(); i != range.end(); ++i)
                    pick_distances_[i] = frustumPickDistance(frustums[i], request, HIT_RADIUS_PIXELS);
            });

            int best_uid = -1;
            float best_score = HIT_RADIUS_PIXELS;
            float best_depth = std::numeric_limits<float>::max();
            const glm::vec3 viewer_position = request.viewport.translation;
            // Equally close candidates resolve by what is in front. Orthographic rays are
            // parallel, so that is the depth along the view axis, not the eye distance.
            const bool orthographic = request.viewport.orthographic;
            for (size_t i = 0; i < frustums.size(); ++i) {
                const auto& frustum = frustums[i];
                if (frustum.points.empty()) {
                    continue;
                }
                const float camera_best = pick_distances_[i];
                const float depth = orthographic
                                        ? axialViewDepth(request.viewport.rotation, viewer_position, frustum.position)
                                        : glm::length(frustum.position - viewer_position);
                if (camera_best < best_score ||
                    (std::abs(camera_best - best_score) <= 1e-3f && depth < best_depth)) {
                    best_score = camera_best;
                    best_depth = depth;
                    best_uid = frustum.uid;
                }
            }

            if (best_score < HIT_RADIUS_PIXELS)
                return best_uid;
            return -1;
        }

        ScreenOverlayRenderer* getScreenOverlayRenderer() override {
            return &overlay_renderer_;
        }

    private:
        struct PickFrustum {
            std::weak_ptr<const lfs::core::Camera> camera;
            glm::mat4 scene_transform{1.0f};
            int width = 0;
            int height = 0;
            float fov_x = 0.0f;
            float fov_y = 0.0f;
            float focal_x = 0.0f;
            float focal_y = 0.0f;
            float center_x = 0.0f;
            float center_y = 0.0f;
            lfs::core::CameraModelType model = lfs::core::CameraModelType::PINHOLE;
            std::vector<glm::vec3> points;
            glm::vec3 position{0.0f};
            glm::vec3 bounds_center{0.0f};
            float bounds_radius = 0.0f;
            int uid = -1;
        };

        // A camera keeps its pose, but undistortion rewrites its calibration in place. The weak owner identifies
        // the camera even after it is freed and its address reused.
        [[nodiscard]] static bool frustumBuiltFrom(const PickFrustum& frustum,
                                                   const std::shared_ptr<const lfs::core::Camera>& camera,
                                                   const glm::mat4& scene_transform) {
            return !frustum.camera.owner_before(camera) && !camera.owner_before(frustum.camera) &&
                   frustum.scene_transform == scene_transform && frustum.width == camera->camera_width() &&
                   frustum.height == camera->camera_height() && frustum.fov_x == camera->FoVx() &&
                   frustum.fov_y == camera->FoVy() && frustum.focal_x == camera->focal_x() &&
                   frustum.focal_y == camera->focal_y() && frustum.center_x == camera->center_x() &&
                   frustum.center_y == camera->center_y() && frustum.model == camera->camera_model_type();
        }

        [[nodiscard]] const std::vector<PickFrustum>& pickFrustums(
            const std::vector<std::shared_ptr<const lfs::core::Camera>>& cameras,
            const CameraFrustumPickRequest& request) {
            if (request.scale != pick_scale_) {
                pick_frustums_.clear();
                pick_scale_ = request.scale;
            }
            pick_frustums_.resize(cameras.size());
            for (size_t i = 0; i < cameras.size(); ++i) {
                const auto& camera = cameras[i];
                auto& frustum = pick_frustums_[i];
                if (!camera) {
                    frustum = {};
                    continue;
                }
                const glm::mat4& scene_transform =
                    i < request.scene_transforms.size() ? request.scene_transforms[i] : request.scene_transform;
                if (frustumBuiltFrom(frustum, camera, scene_transform))
                    continue;
                frustum = {.camera = camera,
                           .scene_transform = scene_transform,
                           .width = camera->camera_width(),
                           .height = camera->camera_height(),
                           .fov_x = camera->FoVx(),
                           .fov_y = camera->FoVy(),
                           .focal_x = camera->focal_x(),
                           .focal_y = camera->focal_y(),
                           .center_x = camera->center_x(),
                           .center_y = camera->center_y(),
                           .model = camera->camera_model_type()};
                const auto transform = cameraVisualizerTransform(*camera, scene_transform);
                if (!transform)
                    continue;
                frustum.points = cameraFrustumWorldPoints(*camera, *transform, request.scale);
                frustum.position = glm::vec3((*transform)[3]);
                if (!frustum.points.empty()) {
                    glm::vec3 min_p(std::numeric_limits<float>::max());
                    glm::vec3 max_p(std::numeric_limits<float>::lowest());
                    for (const auto& p : frustum.points) {
                        min_p = glm::min(min_p, p);
                        max_p = glm::max(max_p, p);
                    }
                    frustum.bounds_center = 0.5f * (min_p + max_p);
                    frustum.bounds_radius = 0.5f * glm::length(max_p - min_p);
                }
                frustum.uid = camera->uid();
            }
            return pick_frustums_;
        }

        [[nodiscard]] static float frustumPickDistance(const PickFrustum& frustum,
                                                       const CameraFrustumPickRequest& request,
                                                       const float hit_radius) {
            const glm::vec2 mouse = request.mouse_pos;
            const auto& points = frustum.points;
            float best = hit_radius;
            if (points.size() < 2)
                return best;

            // Fast bounding-sphere screen rejection when the entire lens shape lies in front of the viewer.
            // An orthographic sphere projects to the same disc at any depth, also behind the eye plane.
            const glm::vec3 center_view =
                glm::transpose(request.viewport.rotation) * (frustum.bounds_center - request.viewport.translation);
            if (request.viewport.orthographic || center_view.z + frustum.bounds_radius < -1e-4f) {
                if (const auto center_screen = projectFrustumPoint(frustum.bounds_center, request)) {
                    const float sx = request.viewport_size.x /
                                     static_cast<float>(std::max(request.viewport.size.x, 1));
                    const float sy = request.viewport_size.y /
                                     static_cast<float>(std::max(request.viewport.size.y, 1));
                    float screen_radius = 0.0f;
                    if (request.viewport.orthographic) {
                        screen_radius = frustum.bounds_radius * request.viewport.ortho_scale * std::max(sx, sy);
                    } else {
                        const auto [fx, fy] = computePixelFocalLengths(
                            request.viewport.size, request.viewport.focal_length_mm);
                        const float min_depth = std::max(-center_view.z - frustum.bounds_radius, 1e-4f);
                        screen_radius = frustum.bounds_radius * std::max(fx * sx, fy * sy) / min_depth;
                    }
                    const float margin = screen_radius + hit_radius + 2.0f;
                    if (std::abs(mouse.x - center_screen->x) > margin ||
                        std::abs(mouse.y - center_screen->y) > margin) {
                        return best;
                    }
                }
            }

            const size_t edge_count = points.size() / 2;
            for (size_t e = 0; e < edge_count; ++e) {
                if (const auto edge = projectFrustumEdge(points[e * 2], points[e * 2 + 1], request))
                    best = std::min(best, pointSegmentDistance(mouse, edge->first, edge->second));
            }
            return best;
        }

        GpuFrame cacheTensorFrame(std::shared_ptr<lfs::core::Tensor> image,
                                  const FrameMetadata& metadata,
                                  const glm::ivec2& viewport_size) {
            cached_tensor_frame_image_ = std::move(image);
            cached_tensor_frame_metadata_ = metadata;
            cached_tensor_frame_id_ = next_tensor_frame_id_++;
            if (cached_tensor_frame_id_ == 0) {
                cached_tensor_frame_id_ = next_tensor_frame_id_++;
            }

            return GpuFrame{
                .color =
                    {.id = cached_tensor_frame_id_,
                     .size = viewport_size,
                     .texcoord_scale = glm::vec2(1.0f)},
                .near_plane = metadata.near_plane,
                .far_plane = metadata.far_plane,
                .orthographic = metadata.orthographic};
        }

        bool initialized_ = false;
        std::vector<PickFrustum> pick_frustums_;
        std::vector<float> pick_distances_;
        float pick_scale_ = 0.0f;
        unsigned int next_tensor_frame_id_ = 1;
        unsigned int cached_tensor_frame_id_ = 0;
        std::shared_ptr<lfs::core::Tensor> cached_tensor_frame_image_;
        FrameMetadata cached_tensor_frame_metadata_{};
        PointCloudCache point_cloud_cache_;
        ScreenOverlayRenderer overlay_renderer_;
    };

    std::unique_ptr<RenderingEngine> RenderingEngine::create() {
        LOG_DEBUG("Creating utility RenderingEngine instance");
        return std::make_unique<UtilityRenderingEngine>();
    }

} // namespace lfs::rendering
