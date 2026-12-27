/* SPDX-License-Identifier: GPL-3.0-or-later */
#include "rig_frontend.hpp"

#include "image_sequence.hpp"
#include "video.hpp"

#include <Eigen/LU>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <limits>
#include <memory>
#include <stdexcept>
#include <tbb/blocked_range.h>
#include <tbb/parallel_for.h>
#include <utility>

namespace lfs::slam::rig {
    namespace {
        void validate(const RigFrontendOptions& o) {
            if (o.single_lens < -1 || o.single_lens > 1)
                throw std::invalid_argument("Rig single-lens selector must be -1, 0 or 1");
            if (o.processing_width_per_camera <= 0 || o.processing_height_per_camera <= 0)
                throw std::invalid_argument("Rig frontend requires declared processing dimensions");
            for (const auto& c : o.cameras) {
                std::string reason;
                if (!c.calibration.valid(&reason))
                    throw std::invalid_argument("Invalid rig lens calibration: " + reason);
                if (!c.image.valid(&reason))
                    throw std::invalid_argument("Invalid rig image affine: " + reason);
                if (c.provenance.empty())
                    throw std::invalid_argument("Rig lens calibration provenance is required");
                if (c.inverse_branch != InverseBranch::RejectAmbiguous &&
                    c.inverse_branch != InverseBranch::PlusRoot && c.inverse_branch != InverseBranch::MinusRoot)
                    throw std::invalid_argument("Unknown rig lens inverse branch");
                if (c.image.output_width <= 0 || c.image.output_height <= 0)
                    throw std::invalid_argument("Rig image affine dimensions must be positive");
                if (!c.R_sr.allFinite() || !c.t_sr.allFinite() || std::abs(c.R_sr.determinant() - 1.0) > 1e-6 ||
                    (c.R_sr.transpose() * c.R_sr - Eigen::Matrix3d::Identity()).norm() > 1e-6)
                    throw std::invalid_argument("Rig sensor transform is not a proper finite rotation");
            }
        }
    } // namespace

    RigFrontend::RigFrontend(RigFrontendOptions options) : options_(std::move(options)) {
        validate(options_);
        pinTrackerThreadIfConfigured();
        extractor_ = std::make_unique<TensorSift>();
    }

    RigFrontendFrame RigFrontend::extract(const RigVideoFrame& frame, std::stop_token stop) {
        if (stop.stop_requested())
            throw std::runtime_error("Rig frontend cancelled before extraction");
        const auto total_start = std::chrono::steady_clock::now();
        RigFrontendFrame output;
        output.pair_index = frame.pair_index;
        output.pair_skew_ns = frame.pair_skew_ns;
        output.source_in_rig_clock_ns = frame.source_in_rig_clock_ns;
        output.timestamp = frame.timestamp;
        std::array<const core::Tensor*, 2> images{};
        std::array<std::vector<Keypoint>, 2> keypoints;
        std::array<DescriptorMatrix, 2> descriptors;
        std::array<SiftFingerprint, 2> fingerprints;
        for (unsigned camera = 0; camera < 2; ++camera) {
            if (!options_.uses_camera(camera))
                continue;
            const auto& image = frame.cameras[camera].rgb;
            const auto& expected_affine = options_.cameras[camera].image;
            const int expected_w =
                expected_affine.output_width > 0 ? expected_affine.output_width : options_.processing_width_per_camera;
            const int expected_h =
                expected_affine.output_height > 0 ? expected_affine.output_height : options_.processing_height_per_camera;
            if (!image.is_valid() || image.ndim() != 3 || image.shape()[0] != static_cast<size_t>(expected_h) ||
                image.shape()[1] != static_cast<size_t>(expected_w) || image.shape()[2] != 3)
                throw std::invalid_argument("Rig frame must be declared-height x declared-width x 3 RGB");
            images[camera] = &image;
        }
        const auto extraction_start = std::chrono::steady_clock::now();
        extractor_->extractPair(images, keypoints, descriptors, options_.canonical_features, &fingerprints);
        const double pair_extract_seconds =
            std::chrono::duration<double>(std::chrono::steady_clock::now() - extraction_start).count();
        for (unsigned camera = 0; camera < 2; ++camera) {
            if (!options_.uses_camera(camera))
                continue;
            if (stop.stop_requested())
                throw std::runtime_error("Rig frontend cancelled between lenses");
            auto& lens = output.lenses[camera];
            lens.keypoints = std::move(keypoints[camera]);
            lens.descriptors = std::move(descriptors[camera]);
            lens.fingerprint = fingerprints[camera];
            lens.extracted_descriptors = lens.keypoints.size();
            lens.unique_extrema = lens.fingerprint.extrema;
            output.preprocess_seconds[camera] = lens.fingerprint.preprocess_seconds;
            output.detect_seconds[camera] = lens.fingerprint.detect_seconds;
            output.extraction_seconds[camera] = pair_extract_seconds;
            const auto mapping_start = std::chrono::steady_clock::now();
            const size_t n_kps = lens.keypoints.size();
            lens.observations.resize(n_kps);
            const auto& model = options_.cameras[camera];
            const auto& image = frame.cameras[camera].rgb;
            const auto& preview = frame.cameras[camera].preview_rgb;
            const auto& raw_mask = frame.cameras[camera].mask;
            core::Tensor mask_owner;
            const uint8_t* mask_ptr = nullptr;
            bool mask_pre_eroded = false;
            int mask_w = 0, mask_h = 0;
            if (raw_mask.is_valid() && raw_mask.device() == core::Device::CPU &&
                raw_mask.dtype() == core::DataType::UInt8 && raw_mask.ndim() == 2 &&
                raw_mask.shape()[0] > 0 && raw_mask.shape()[1] > 0) {
                std::lock_guard lock(mask_cache_mutex_);
                auto& cache = mask_cache_[camera];
                const bool same_static_mask =
                    cache.source_ref.is_valid() && cache.source_ref.ptr<uint8_t>() == raw_mask.ptr<uint8_t>() &&
                    cache.source_ref.shape() == raw_mask.shape();
                if (same_static_mask) {
                    if (!cache.eroded.is_valid())
                        cache.eroded = erodeBinaryMaskU8(raw_mask, 7);
                    mask_owner = cache.eroded;
                    mask_ptr = mask_owner.ptr<uint8_t>();
                    mask_pre_eroded = true;
                } else {
                    cache.source_ref = raw_mask;
                    cache.eroded = {};
                    mask_owner = raw_mask;
                    mask_ptr = mask_owner.ptr<uint8_t>();
                }
                mask_h = int(raw_mask.shape()[0]);
                mask_w = int(raw_mask.shape()[1]);
            }
            const bool has_preview = preview.is_valid() && preview.device() == core::Device::CPU &&
                                     preview.ndim() == 3 && preview.shape()[2] == 3 &&
                                     preview.dtype() == core::DataType::UInt8;
            const uint8_t* preview_ptr = has_preview ? preview.ptr<uint8_t>() : nullptr;
            const int preview_h = has_preview ? int(preview.shape()[0]) : 0;
            const int preview_w = has_preview ? int(preview.shape()[1]) : 0;
            const int img_w = int(image.shape()[1]);
            const int img_h = int(image.shape()[0]);
            const Eigen::Matrix3d R_rs = model.R_sr.transpose();
            const Eigen::Vector3d rig_origin = -R_rs * model.t_sr;
            const auto& cam_frame = frame.cameras[camera];
            tbb::parallel_for(tbb::blocked_range<size_t>(0, n_kps, 256), [&](const tbb::blocked_range<size_t>& range) {
                for (size_t i = range.begin(); i < range.end(); ++i) {
                    const auto& keypoint = lens.keypoints[i];
                    const Eigen::Vector2d pixel(keypoint.pt.x, keypoint.pt.y);
                    bool masked_out = false;
                    if (mask_ptr) {
                        const int mx = int(std::lround((pixel.x() + 0.5) * double(mask_w) / double(img_w) - 0.5));
                        const int my = int(std::lround((pixel.y() + 0.5) * double(mask_h) / double(img_h) - 0.5));
                        // 7 px square clearance matches 7 px mask erosion so SIFT patches stay inside valid mask.
                        if (mask_pre_eroded) {
                            if (mx < 0 || my < 0 || mx >= mask_w || my >= mask_h ||
                                mask_ptr[static_cast<size_t>(my) * static_cast<size_t>(mask_w) +
                                         static_cast<size_t>(mx)] == 0)
                                masked_out = true;
                        } else if (!maskSquareClear(mask_ptr, mask_w, mask_h, mx, my, 7)) {
                            masked_out = true;
                        }
                    }
                    const auto bearing = masked_out
                                             ? std::optional<Eigen::Vector3d>{}
                                             : unproject(model.calibration, pixel, model.image, model.inverse_branch);
                    RigFrontendObservation observation;
                    observation.pair_index = frame.pair_index;
                    observation.camera_index = camera;
                    observation.source_pts = cam_frame.source_pts;
                    observation.source_time_base_num = cam_frame.source_time_base_num;
                    observation.source_time_base_den = cam_frame.source_time_base_den;
                    observation.timestamp = cam_frame.timestamp;
                    observation.pixel = pixel;
                    observation.descriptor_index = i;
                    observation.physical_keypoint_index = uint32_t(keypoint.class_id);
                    observation.masked_out = masked_out;
                    observation.fresh_current_frame = true;
                    if (preview_ptr) {
                        const int x = std::clamp<int>(int(pixel.x() * preview_w / img_w), 0, preview_w - 1);
                        const int y = std::clamp<int>(int(pixel.y() * preview_h / img_h), 0, preview_h - 1);
                        const auto* rgb = preview_ptr + 3 * (y * preview_w + x);
                        for (int channel = 0; channel < 3; ++channel)
                            observation.color[channel] = rgb[channel] / 255.f;
                    }
                    if (bearing) {
                        observation.sensor_bearing = *bearing;
                        observation.rig_origin = rig_origin;
                        observation.rig_direction = (R_rs * *bearing).normalized();
                        observation.calibration_valid = observation.rig_direction.allFinite();
                    }
                    lens.observations[i] = observation;
                }
            });
            for (size_t i = 0; i < n_kps; ++i) {
                const auto& obs = lens.observations[i];
                if (obs.masked_out)
                    ++lens.masked_keypoints_rejected;
                if (obs.calibration_valid && obs.physical_keypoint_index == i)
                    ++lens.valid_bearings;
            }
            output.ray_mapping_seconds[camera] = std::chrono::duration<double>(
                                                     std::chrono::steady_clock::now() - mapping_start)
                                                     .count();
        }
        output.total_seconds = std::chrono::duration<double>(
                                   std::chrono::steady_clock::now() - total_start)
                                   .count();
        return output;
    }
} // namespace lfs::slam::rig
