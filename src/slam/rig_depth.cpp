/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */
#include "rig_depth.hpp"
#include "image_sequence.hpp"
#include <Eigen/Geometry>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <mutex>
#include <stdexcept>
#include <tbb/blocked_range.h>
#include <tbb/parallel_for.h>
#include <tbb/task_arena.h>

namespace lfs::slam {
    namespace {
        bool maskContains(const uint8_t* valid, int width, int height,
                          double x, double y, double footprint_x, double footprint_y) {
            if (!valid || !std::isfinite(x) || !std::isfinite(y) || !(footprint_x > 0) || !(footprint_y > 0) ||
                width <= 0 || height <= 0)
                return false;
            const int x0 = std::max(0, int(std::floor(x - .5 * footprint_x + .5)));
            const int x1 = std::min(width - 1, int(std::ceil(x + .5 * footprint_x - .5)));
            const int y0 = std::max(0, int(std::floor(y - .5 * footprint_y + .5)));
            const int y1 = std::min(height - 1, int(std::ceil(y + .5 * footprint_y - .5)));
            if (x0 > x1 || y0 > y1)
                return false;
            for (int yy = y0; yy <= y1; ++yy)
                for (int xx = x0; xx <= x1; ++xx)
                    if (!valid[size_t(yy) * size_t(width) + size_t(xx)])
                        return false;
            return true;
        }
        void areaSampleU8(const uint8_t* pixels, int width, int height, int channels,
                          double x, double y, double footprint_x, double footprint_y,
                          uint8_t* output) {
            const double left = x - .5 * footprint_x, right = x + .5 * footprint_x;
            const double top = y - .5 * footprint_y, bottom = y + .5 * footprint_y;
            const int x0 = std::max(0, int(std::floor(left - .5)));
            const int x1 = std::min(width - 1, int(std::ceil(right + .5)));
            const int y0 = std::max(0, int(std::floor(top - .5)));
            const int y1 = std::min(height - 1, int(std::ceil(bottom + .5)));
            std::array<double, 3> sum{};
            double weight = 0;
            for (int sy = y0; sy <= y1; ++sy) {
                const double wy = std::max(0.0, std::min(double(sy) + .5, bottom) -
                                                    std::max(double(sy) - .5, top));
                if (!(wy > 0))
                    continue;
                for (int sx = x0; sx <= x1; ++sx) {
                    const double wx = std::max(0.0, std::min(double(sx) + .5, right) -
                                                        std::max(double(sx) - .5, left));
                    const double w = wx * wy;
                    if (!(w > 0))
                        continue;
                    const auto* pixel = pixels + (size_t(sy) * width + sx) * channels;
                    for (int c = 0; c < 3; ++c)
                        sum[c] += w * pixel[c];
                    weight += w;
                }
            }
            if (!(weight > 0))
                return;
            for (int c = 0; c < 3; ++c)
                output[c] = uint8_t(std::clamp(std::lround(sum[c] / weight), 0L, 255L));
        }
    } // namespace
    bool RigImageSupport::contains(double x, double y, double footprint_x, double footprint_y) const {
        if (!std::isfinite(x) || !std::isfinite(y) || !(footprint_x > 0) || !(footprint_y > 0) ||
            width <= 0 || height <= 0 || valid.size() != size_t(width) * height)
            return false;
        const int x0 = std::max(0, int(std::floor(x - .5 * footprint_x + .5)));
        const int x1 = std::min(width - 1, int(std::ceil(x + .5 * footprint_x - .5)));
        const int y0 = std::max(0, int(std::floor(y - .5 * footprint_y + .5)));
        const int y1 = std::min(height - 1, int(std::ceil(y + .5 * footprint_y - .5)));
        if (x0 > x1 || y0 > y1)
            return false;
        for (int yy = y0; yy <= y1; ++yy)
            for (int xx = x0; xx <= x1; ++xx)
                if (!valid[size_t(yy) * width + xx])
                    return false;
        return true;
    }
    bool RigImageSupport::establishesRecordingBound() const {
        if (!detected || padding_pixels == 0 || width <= 0 || height <= 0 ||
            valid.size() != size_t(width) * height)
            return false;
        for (uint8_t value : valid)
            if (value)
                return true;
        return false;
    }
    RigImageSupport deriveRigImageSupport(const rig::RigFrontendCamera& camera, const core::Tensor& source) {
        const auto raw = source.cpu().contiguous();
        if (raw.ndim() != 3 || raw.shape()[2] != 3 || raw.dtype() != core::DataType::UInt8 ||
            !raw.shape()[0] || !raw.shape()[1])
            throw std::invalid_argument("Lens support requires HWC uint8 RGB");
        RigImageSupport support;
        support.width = int(raw.shape()[1]);
        support.height = int(raw.shape()[0]);
        const int width = support.width, height = support.height;
        const size_t count = size_t(width) * height;
        support.valid.assign(count, 255);
        const auto* rgb = raw.ptr<uint8_t>();
        std::copy_n(rgb, 3, support.border_color.begin());
        const auto constant = [&](size_t i) {
            return std::equal(support.border_color.begin(), support.border_color.end(), rgb + i * 3);
        };
        // The profile declares the numerical domain, not the illuminated rim.
        // Verify a constant component at all four corners before detecting it.
        if (!constant(size_t(width - 1)) || !constant(count - width) || !constant(count - 1))
            return support;
        std::vector<uint32_t> queue;
        std::vector<uint8_t> padding(count, 0);
        const auto append = [&](size_t i) {
            if (!padding[i] && constant(i)) {
                padding[i] = 1;
                queue.push_back(uint32_t(i));
            }
        };
        for (int x = 0; x < width; ++x) {
            append(x);
            append(size_t(height - 1) * width + x);
        }
        for (int y = 0; y < height; ++y) {
            append(size_t(y) * width);
            append(size_t(y) * width + width - 1);
        }
        for (size_t q = 0; q < queue.size(); ++q) {
            const size_t i = queue[q];
            const int x = int(i % width), y = int(i / width);
            if (x > 0)
                append(i - 1);
            if (x + 1 < width)
                append(i + 1);
            if (y > 0)
                append(i - width);
            if (y + 1 < height)
                append(i + width);
        }
        if (queue.size() < count / 100)
            return support;
        support.detected = true;
        support.padding_pixels = queue.size();
        const auto center = camera.image.forward(camera.calibration.camera_matrix.block<2, 1>(0, 2));
        const int cx = int(std::lround((center.x() + .5) * width / camera.image.output_width - .5));
        const int cy = int(std::lround((center.y() + .5) * height / camera.image.output_height - .5));
        if (cx < 0 || cy < 0 || cx >= width || cy >= height || padding[size_t(cy) * width + cx]) {
            std::fill(support.valid.begin(), support.valid.end(), 0);
            return support;
        }
        // Three source pixels protect against codec transitions and rim mixing.
        constexpr int erosion = 3;
        std::vector<uint8_t> horizontal(count, 0);
        for (int y = 0; y < height; ++y)
            for (int x = 0; x < width; ++x)
                for (int dx = -erosion; dx <= erosion; ++dx)
                    if (x + dx >= 0 && x + dx < width && padding[size_t(y) * width + x + dx]) {
                        horizontal[size_t(y) * width + x] = 1;
                        break;
                    }
        for (int y = 0; y < height; ++y)
            for (int x = 0; x < width; ++x)
                for (int dy = -erosion; dy <= erosion; ++dy)
                    if (y + dy >= 0 && y + dy < height && horizontal[size_t(y + dy) * width + x]) {
                        support.valid[size_t(y) * width + x] = 0;
                        break;
                    }
        return support;
    }
    Eigen::Vector2d rigRectificationFootprint(const rig::RigFrontendCamera& camera,
                                              const Eigen::Matrix3d& rotation,
                                              double x, double y, double fx, double fy, double cx, double cy) {
        const Eigen::Vector3d ray = rotation * Eigen::Vector3d((x - cx) / fx, (y - cy) / fy, 1.);
        Eigen::Matrix2d jacobian;
        if (const auto j = rig::unified_projection_jacobian(camera.calibration, ray, camera.image)) {
            jacobian.col(0) = *j * rotation.col(0) / fx;
            jacobian.col(1) = *j * rotation.col(1) / fy;
        } else {
            constexpr double step = .001;
            for (int axis = 0; axis < 2; ++axis) {
                const Eigen::Vector3d delta = rotation.col(axis) * step / (axis == 0 ? fx : fy);
                const auto a = rig::project(camera.calibration, ray - delta, camera.image, false, camera.inverse_branch);
                const auto b = rig::project(camera.calibration, ray + delta, camera.image, false, camera.inverse_branch);
                if (!a || !b)
                    return Eigen::Vector2d::Constant(std::numeric_limits<double>::quiet_NaN());
                jacobian.col(axis) = (*b - *a) / (2 * step);
            }
        }
        // Axis-aligned box enclosing the locally mapped output pixel. Keep a
        // unit box at magnification, with exact source-cell area and rounding.
        return jacobian.cwiseAbs().rowwise().sum().cwiseMax(1.);
    }
    void sampleRigImageArea(const uint8_t* pixels, int width, int height, double x, double y,
                            double footprint_x, double footprint_y, uint8_t* output) {
        areaSampleU8(pixels, width, height, 3, x, y, footprint_x, footprint_y, output);
    }
    struct RigDepthProjector::Impl {
        rig::RigFrontendOptions cameras;
        int extent = kRigDepthFaceExtent;
        double focal = rigDepthFaceFocal(kRigDepthFaceExtent);
        double principal = rigDepthFacePrincipal(kRigDepthFaceExtent);
        struct SamplingRow {
            uint32_t begin = 0, count = 0, destination = 0;
            double total_weight = 0;
        };
        struct Map {
            std::vector<Eigen::Vector2d> pixels, footprints;
            core::Tensor mask;
            size_t valid_pixels = 0;
            std::vector<SamplingRow> sampling;
            std::vector<uint32_t> offsets;
            std::vector<double> weights;
            bool sampling_ready = false;
        };
        std::array<Map, 12> maps;
        struct ExposureSupport {
            std::mutex mutex;
            core::Tensor source;
            core::Tensor source_mask_ref;
            core::Tensor eroded_source_mask;
            std::array<core::Tensor, 6> masks;
            std::array<core::Tensor, 6> recording_masks;
        };
        std::array<ExposureSupport, 2> support;
        core::Tensor supportMask(unsigned lens, unsigned face, const core::Tensor& raw,
                                 const core::Tensor& source_mask) {
            auto& cached = support.at(lens);
            std::lock_guard lock(cached.mutex);
            const bool have_input_mask = source_mask.is_valid() && source_mask.device() == core::Device::CPU &&
                                         source_mask.dtype() == core::DataType::UInt8 &&
                                         source_mask.ndim() == 2 && source_mask.shape()[0] > 0 &&
                                         source_mask.shape()[1] > 0;
            const bool same_raw = cached.source.is_valid() && cached.source.data_ptr() == raw.data_ptr() &&
                                  cached.source.shape() == raw.shape();
            const bool same_mask = (!have_input_mask && !cached.source_mask_ref.is_valid()) ||
                                   (have_input_mask && cached.source_mask_ref.is_valid() &&
                                    cached.source_mask_ref.data_ptr() == source_mask.data_ptr() &&
                                    cached.source_mask_ref.shape() == source_mask.shape());
            if (!same_raw || !same_mask) {
                const auto domain = deriveRigImageSupport(cameras.cameras[lens], raw);
                if (have_input_mask && !same_mask) {
                    // Erode by 2 source pixels so area-sampling footprints never bleed across mask boundaries.
                    cached.eroded_source_mask = erodeBinaryMaskU8(source_mask, 2);
                    cached.source_mask_ref = source_mask;
                } else if (!have_input_mask) {
                    cached.eroded_source_mask = {};
                    cached.source_mask_ref = {};
                }
                const uint8_t* input_mask_ptr = have_input_mask && cached.eroded_source_mask.is_valid()
                                                    ? cached.eroded_source_mask.ptr<uint8_t>()
                                                    : nullptr;
                const int mask_w = input_mask_ptr ? int(cached.eroded_source_mask.shape()[1]) : 0;
                const int mask_h = input_mask_ptr ? int(cached.eroded_source_mask.shape()[0]) : 0;
                const auto& image = cameras.cameras[lens].image;
                const double sx = double(domain.width) / image.output_width;
                const double sy = double(domain.height) / image.output_height;
                const double msx = input_mask_ptr ? double(mask_w) / image.output_width : 0.0;
                const double msy = input_mask_ptr ? double(mask_h) / image.output_height : 0.0;
                std::array<core::Tensor, 6> masks;
                for (unsigned index = 0; index < 6; ++index) {
                    const auto& map = maps[lens * 6 + index];
                    masks[index] = core::Tensor::empty_unpinned({size_t(extent), size_t(extent)}, core::DataType::UInt8);
                    auto* mask = masks[index].ptr<uint8_t>();
                    std::copy_n(map.mask.ptr<uint8_t>(), map.mask.numel(), mask);
                    const auto* recording = cached.recording_masks[index].is_valid()
                                                ? cached.recording_masks[index].ptr<uint8_t>()
                                                : nullptr;
                    for (size_t i = 0; i < map.pixels.size(); ++i) {
                        if (!mask[i])
                            continue;
                        const auto p = map.pixels[i], f = map.footprints[i];
                        if ((recording && !recording[i]) ||
                            !domain.contains((p.x() + .5) * sx - .5, (p.y() + .5) * sy - .5,
                                             f.x() * sx, f.y() * sy) ||
                            (input_mask_ptr &&
                             !maskContains(input_mask_ptr, mask_w, mask_h,
                                           (p.x() + .5) * msx - .5, (p.y() + .5) * msy - .5,
                                           f.x() * msx, f.y() * msy))) {
                            mask[i] = 0;
                        }
                    }
                    if (std::memcmp(mask, map.mask.data_ptr(), map.mask.bytes()) == 0)
                        masks[index] = map.mask;
                    else if (cached.masks[index].is_valid() &&
                             std::memcmp(mask, cached.masks[index].data_ptr(), masks[index].bytes()) == 0)
                        masks[index] = cached.masks[index];
                }
                // Later codec boundaries may shrink support, but cannot extend
                // the physical rim established for this recording and lens.
                if (!cached.recording_masks[0].is_valid() && domain.establishesRecordingBound() && !input_mask_ptr)
                    cached.recording_masks = masks;
                cached.masks = std::move(masks);
                cached.source = raw;
            }
            return cached.masks.at(face);
        }
        Impl(const rig::RigFrontendOptions& input, int face_extent)
            : cameras(input),
              extent(face_extent),
              focal(rigDepthFaceFocal(face_extent)),
              principal(rigDepthFacePrincipal(face_extent)) {
            if (extent < 256 || extent > 1536)
                throw std::invalid_argument("Rig depth face extent must be between 256 and 1536");
            tbb::task_arena arena(8);
            arena.execute([&] {
                tbb::parallel_for(size_t(0), maps.size(), [&](size_t slot) {
                    const auto& camera = cameras.cameras[slot / 6];
                    const auto rotation = RigDepthProjector::faceRotation(slot % 6);
                    auto& map = maps[slot];
                    map.pixels.resize(size_t(extent) * extent);
                    map.footprints.resize(map.pixels.size());
                    map.mask = core::Tensor::empty_unpinned({size_t(extent), size_t(extent)}, core::DataType::UInt8);
                    auto* valid = map.mask.ptr<uint8_t>();
                    std::fill_n(valid, map.mask.numel(), uint8_t(0));
                    for (int y = 0; y < extent; ++y)
                        for (int x = 0; x < extent; ++x) {
                            const size_t i = size_t(y) * extent + x;
                            const Eigen::Vector3d ray = rotation * Eigen::Vector3d((x - principal) / focal, (y - principal) / focal, 1.0);
                            const auto pixel = rig::project(camera.calibration, ray, camera.image, true, camera.inverse_branch);
                            if (!pixel)
                                continue;
                            const auto footprint = rigRectificationFootprint(camera, rotation, x, y, focal, focal, principal, principal);
                            if (!footprint.allFinite())
                                continue;
                            map.pixels[i] = *pixel;
                            if (footprint.x() == 1. && footprint.y() == 1.) {
                                const Eigen::Vector2d legacy = pixel->cast<float>().cast<double>();
                                const auto recovered = rig::unproject(camera.calibration, legacy, camera.image, camera.inverse_branch);
                                // Preserve unit-footprint bytes only on a stable inverse branch.
                                if (recovered && (*recovered - ray.normalized()).norm() <= 1e-7)
                                    map.pixels[i] = legacy;
                            }
                            map.footprints[i] = footprint;
                            valid[i] = 255;
                            ++map.valid_pixels;
                        }
                });
            });
            size_t remaining = (extent > kRigDepthFaceExtent) ? (size_t(256) * 1024 * 1024) : (size_t(128) * 1024 * 1024);
            for (size_t slot = 0; slot < maps.size(); ++slot) {
                auto& map = maps[slot];
                const auto& image = cameras.cameras[slot / 6].image;
                const int width = image.output_width, height = image.output_height;
                if (width <= 0 || height <= 0 || size_t(width) * height > UINT32_MAX / 3)
                    continue;
                const size_t row_bytes = map.valid_pixels * sizeof(SamplingRow);
                if (row_bytes > remaining)
                    continue;
                const size_t max_taps = (remaining - row_bytes) / (sizeof(double) + sizeof(uint32_t));
                map.sampling.reserve(map.valid_pixels);
                const auto* valid = map.mask.ptr<uint8_t>();
                bool fits = true;
                for (size_t i = 0; i < map.pixels.size() && fits; ++i) {
                    if (!valid[i])
                        continue;
                    const auto p = map.pixels[i], f = map.footprints[i];
                    const double left = p.x() - .5 * f.x(), right = p.x() + .5 * f.x();
                    const double top = p.y() - .5 * f.y(), bottom = p.y() + .5 * f.y();
                    SamplingRow row;
                    row.destination = uint32_t(i * 3);
                    row.begin = uint32_t(map.weights.size());
                    for (int y = std::max(0, int(std::floor(top - .5))); y <= std::min(height - 1, int(std::ceil(bottom + .5))); ++y) {
                        const double wy = std::max(0., std::min(double(y) + .5, bottom) - std::max(double(y) - .5, top));
                        if (!(wy > 0))
                            continue;
                        for (int x = std::max(0, int(std::floor(left - .5))); x <= std::min(width - 1, int(std::ceil(right + .5))); ++x) {
                            const double wx = std::max(0., std::min(double(x) + .5, right) - std::max(double(x) - .5, left));
                            const double w = wx * wy;
                            if (!(w > 0))
                                continue;
                            if (map.weights.size() >= max_taps) {
                                fits = false;
                                break;
                            }
                            map.weights.push_back(w);
                            map.offsets.push_back(uint32_t((size_t(y) * width + x) * 3));
                            row.total_weight += w;
                            ++row.count;
                        }
                        if (!fits)
                            break;
                    }
                    if (fits && row.count)
                        map.sampling.push_back(row);
                }
                if (!fits) {
                    std::vector<SamplingRow>().swap(map.sampling);
                    std::vector<double>().swap(map.weights);
                    std::vector<uint32_t>().swap(map.offsets);
                    continue;
                }
                map.weights.shrink_to_fit();
                map.offsets.shrink_to_fit();
                remaining -= row_bytes + map.weights.size() * (sizeof(double) + sizeof(uint32_t));
                map.sampling_ready = true;
            }
        }
    };
    RigDepthProjector::RigDepthProjector(const rig::RigFrontendOptions& cameras, int face_extent)
        : impl_(std::make_unique<Impl>(cameras, face_extent)) {}
    RigDepthProjector::~RigDepthProjector() = default;
    int RigDepthProjector::faceExtent() const { return impl_->extent; }
    bool RigDepthProjector::usable(unsigned lens, unsigned face) const {
        if (lens >= 2 || face >= 6)
            return false;
        return impl_->maps.at(lens * 6 + face).valid_pixels != 0;
    }
    void RigDepthProjector::updatePose(CameraSample& sample, const rig::FramePose& pose) const {
        const auto& lens = impl_->cameras.cameras.at(sample.lens_index);
        const Eigen::Matrix3d world_from_sensor = pose.rotation.transpose() * lens.R_sr.transpose();
        const Eigen::Vector3d center = pose.center - world_from_sensor * lens.t_sr;
        const Eigen::Matrix3d rotation = world_from_sensor * RigDepthProjector::faceRotation(sample.depth_view_index % 6);
        for (int row = 0; row < 3; ++row) {
            sample.center[row] = center[row];
            for (int col = 0; col < 3; ++col)
                sample.rotation[col][row] = rotation(row, col);
        }
    }
    CameraSample RigDepthProjector::observe(const rig::FramePose& pose, unsigned lens, unsigned face,
                                            std::span<const rig::DepthObservation> observations) const {
        if (lens >= 2 || face >= 6 || pose.pair_index > (UINT32_MAX - 12) / 12)
            throw std::invalid_argument("Invalid rig depth view identity");
        CameraSample sample;
        sample.id = static_cast<uint32_t>(pose.pair_index * 12 + lens * 6 + face);
        sample.timestamp = pose.timestamp;
        sample.lens_index = lens;
        sample.depth_rectified = true;
        sample.depth_view_index = lens * 6 + face;
        sample.image_width = sample.image_height = impl_->extent;
        sample.fx = sample.fy = impl_->focal;
        sample.cx = sample.cy = impl_->principal;
        updatePose(sample, pose);
        const auto sensor_from_view = RigDepthProjector::faceRotation(face);
        std::vector<float> anchors;
        auto measured = std::make_shared<DepthAnchorObservations>();
        for (const auto& observation : observations) {
            if (observation.lens != lens || observation.landmark_id > UINT32_MAX)
                continue;
            const Eigen::Vector3d bearing = sensor_from_view.transpose() * observation.bearing;
            // The sensor ray may have negative Z for the rear face. Apply the
            // face rotation before the perspective admission test; testing
            // the raw sensor Z here would silently discard that hemisphere.
            double x = 0, y = 0;
            if (!RigDepthProjector::admitViewPixel(bearing.x(), bearing.y(), bearing.z(), x, y, impl_->extent))
                continue;
            const glm::dvec3 world(observation.position.x(), observation.position.y(), observation.position.z());
            const auto optical = glm::transpose(sample.rotation) * (world - sample.center);
            if (!(optical.z > 0))
                continue;
            for (int axis = 0; axis < 3; ++axis)
                anchors.push_back(float(optical[axis]));
            measured->landmark_ids.push_back(static_cast<uint32_t>(observation.landmark_id));
            measured->keypoint_indices.push_back(observation.keypoint_index);
            measured->observation_ids.push_back(((pose.pair_index * 2 + lens) << 32) | (uint64_t(observation.keypoint_index) + 1));
            if (observation.physical_keypoint_index == UINT32_MAX)
                throw std::invalid_argument("Rig depth observation has no physical pixel identity");
            measured->physical_observation_ids.push_back(((pose.pair_index * 2 + lens) << 32) |
                                                         (uint64_t(observation.physical_keypoint_index) + 1));
            measured->observed_bearings.push_back({bearing.x(), bearing.y(), bearing.z()});
        }
        sample.depth_observations = std::move(measured);
        if (!anchors.empty()) {
            sample.depth_anchors = core::Tensor::empty_unpinned({anchors.size() / 3, 3});
            std::copy(anchors.begin(), anchors.end(), sample.depth_anchors.ptr<float>());
        }
        return sample;
    }
    void RigDepthProjector::rectify(CameraSample& sample, const core::Tensor& source,
                                    const core::Tensor& source_mask) const {
        if (sample.lens_index >= 2 || sample.depth_view_index >= 12 ||
            sample.depth_view_index / 6 != sample.lens_index || !sample.depth_rectified)
            throw std::invalid_argument("Invalid rig rectification view");
        const auto raw = source.cpu().contiguous();
        if (raw.ndim() != 3 || raw.shape()[2] != 3 || raw.dtype() != core::DataType::UInt8)
            throw std::invalid_argument("Rig depth requires an immutable HWC uint8 lens image");
        const int extent = impl_->extent;
        const auto& map = impl_->maps.at(sample.depth_view_index);
        sample.depth_valid_mask = impl_->supportMask(sample.lens_index, sample.depth_view_index % 6, raw, source_mask);
        // Persistent images are CPU data, not transfer staging buffers. Small
        // cudaHostAlloc allocations can each consume a much larger mapping.
        sample.image_rgb = core::Tensor::empty_unpinned({size_t(extent), size_t(extent), 3}, core::DataType::UInt8);
        const auto* pixels = raw.ptr<uint8_t>();
        const auto* mask = sample.depth_valid_mask.ptr<uint8_t>();
        auto* output = sample.image_rgb.ptr<uint8_t>();
        // Neutral fill avoids presenting the unobserved lens boundary as a scene edge to depth inference.
        std::fill_n(output, sample.image_rgb.numel(), uint8_t(128));
        const int width = raw.shape()[1], height = raw.shape()[0];
        const auto& image = impl_->cameras.cameras[sample.lens_index].image;
        if (image.output_width <= 0 || image.output_height <= 0)
            throw std::invalid_argument("Rig depth requires a bounded image affine");
        const auto& measured = sample.depthObservations();
        if (!measured.landmark_ids.empty()) {
            auto kept = std::make_shared<DepthAnchorObservations>();
            std::vector<float> anchors;
            const auto source_anchors = sample.depth_anchors.cpu().contiguous();
            for (size_t i = 0; i < measured.landmark_ids.size(); ++i) {
                const auto& b = measured.observed_bearings.at(i);
                double x = 0, y = 0;
                if (!RigDepthProjector::admitViewPixel(b[0], b[1], b[2], x, y, extent))
                    continue;
                const int x0 = int(std::floor(x)), x1 = int(std::ceil(x));
                const int y0 = int(std::floor(y)), y1 = int(std::ceil(y));
                if (x0 < 0 || y0 < 0 || x1 >= extent || y1 >= extent ||
                    !mask[y0 * extent + x0] || !mask[y0 * extent + x1] ||
                    !mask[y1 * extent + x0] || !mask[y1 * extent + x1])
                    continue;
                kept->landmark_ids.push_back(measured.landmark_ids[i]);
                kept->keypoint_indices.push_back(measured.keypoint_indices.at(i));
                kept->observation_ids.push_back(measured.observation_ids.at(i));
                kept->physical_observation_ids.push_back(measured.physical_observation_ids.at(i));
                kept->observed_bearings.push_back(b);
                anchors.insert(anchors.end(), source_anchors.ptr<float>() + 3 * i, source_anchors.ptr<float>() + 3 * i + 3);
            }
            if (kept->landmark_ids.size() != measured.landmark_ids.size()) {
                sample.depth_observations = std::move(kept);
                sample.depth_anchors = {};
                if (!anchors.empty()) {
                    sample.depth_anchors = core::Tensor::empty_unpinned({anchors.size() / 3, 3});
                    std::copy(anchors.begin(), anchors.end(), sample.depth_anchors.ptr<float>());
                }
            }
        }
        if (map.sampling_ready && width == image.output_width && height == image.output_height) {
            tbb::task_arena arena(4);
            arena.execute([&] { tbb::parallel_for(tbb::blocked_range<size_t>(0, map.sampling.size(), 4096),
                                                  [&](const tbb::blocked_range<size_t>& range) {
                                                      for (size_t i = range.begin(); i < range.end(); ++i) {
                                                          const auto& row = map.sampling[i];
                                                          if (!mask[row.destination / 3])
                                                              continue;
                                                          std::array<double, 3> sum{};
                                                          for (size_t tap = row.begin; tap < row.begin + row.count; ++tap) {
                                                              const auto* pixel = pixels + map.offsets[tap];
                                                              const double w = map.weights[tap];
                                                              for (int c = 0; c < 3; ++c)
                                                                  sum[c] += w * pixel[c];
                                                          }
                                                          for (int c = 0; c < 3; ++c)
                                                              output[row.destination + c] = uint8_t(std::clamp(std::lround(sum[c] / row.total_weight), 0L, 255L));
                                                      }
                                                  }); });
            return;
        }
        const double sx = double(width) / image.output_width, sy = double(height) / image.output_height;
        for (size_t i = 0; i < map.pixels.size(); ++i) {
            if (!mask[i])
                continue;
            const double x = std::clamp((map.pixels[i].x() + .5) * sx - .5, 0., double(width - 1));
            const double y = std::clamp((map.pixels[i].y() + .5) * sy - .5, 0., double(height - 1));
            areaSampleU8(pixels, width, height, 3, x, y, map.footprints[i].x() * sx,
                         map.footprints[i].y() * sy, output + 3 * i);
        }
    }
} // namespace lfs::slam
