/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */
#include "submap_merge.hpp"

#include "calibration.hpp"
#include "colmap_export.hpp"
#include "engine/optimizer.hpp"
#include "engine/slam_engine.hpp"
#include "gpu_service.hpp"
#include "image_sequence.hpp"
#include "moge_orientation.hpp"
#include "sift_matcher.hpp"
#include "tensor_sift.hpp"
#include "video.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <core/image_io.hpp>
#include <core/logger.hpp>
#include <core/native_fs.hpp>
#include <core/path_utils.hpp>
#include <cstdio>
#include <format>
#include <limits>
#include <mutex>
#include <numeric>
#include <random>
#include <slam/capture_mask.hpp>
#include <slam/gravity_alignment.hpp>
#include <stdexcept>
#include <thread>
#include <unordered_map>
#include <unordered_set>

extern "C" {
#include <libavformat/avformat.h>
}

namespace lfs::slam {
    namespace {
        constexpr int32_t kFuseMatchDot = 195000; // ~0.744 cosine on 512-scaled uint8 RootSIFT

        // Portable UTC ISO-8601 (YYYY-MM-DD[T ]HH:MM:SS[.sss]) parser to Unix epoch seconds.
        double parseIso8601EpochSeconds(const char* text) {
            if (!text)
                return -1.0;
            int y = 0, mo = 0, d = 0, h = 0, mi = 0;
            double sec = 0.0;
            if (std::sscanf(text, "%d-%d-%dT%d:%d:%lf", &y, &mo, &d, &h, &mi, &sec) < 6 &&
                std::sscanf(text, "%d-%d-%d %d:%d:%lf", &y, &mo, &d, &h, &mi, &sec) < 6) {
                return -1.0;
            }
            if (y < 1970 || mo < 1 || mo > 12 || d < 1 || d > 31)
                return -1.0;
            // Howard Hinnant civil-to-days algorithm (UTC, zero locale/OS dependence).
            const int64_t yr = int64_t(y) - (mo <= 2 ? 1 : 0);
            const int64_t era = (yr >= 0 ? yr : yr - 399) / 400;
            const uint64_t yoe = static_cast<uint64_t>(yr - era * 400);
            const uint64_t doy = (153 * static_cast<uint64_t>(mo + (mo > 2 ? -3 : 9)) + 2) / 5 + static_cast<uint64_t>(d) - 1;
            const uint64_t doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
            const int64_t days = era * 146097 + static_cast<int64_t>(doe) - 719468;
            return double(days) * 86400.0 + double(h) * 3600.0 + double(mi) * 60.0 + sec;
        }

        double probeContainerCreationEpoch(const std::filesystem::path& path) {
            AVFormatContext* fmt = nullptr;
            const std::string utf8 = core::path_to_utf8(path);
            if (avformat_open_input(&fmt, utf8.c_str(), nullptr, nullptr) != 0 || !fmt)
                return -1.0;
            double epoch = -1.0;
            if (const AVDictionaryEntry* tag = av_dict_get(fmt->metadata, "creation_time", nullptr, 0)) {
                epoch = parseIso8601EpochSeconds(tag->value);
            }
            if (epoch < 0.0) {
                for (unsigned i = 0; i < fmt->nb_streams; ++i) {
                    if (!fmt->streams[i] || !fmt->streams[i]->metadata)
                        continue;
                    if (const AVDictionaryEntry* tag = av_dict_get(fmt->streams[i]->metadata, "creation_time", nullptr, 0)) {
                        epoch = parseIso8601EpochSeconds(tag->value);
                        if (epoch >= 0.0)
                            break;
                    }
                }
            }
            avformat_close_input(&fmt);
            return epoch;
        }

        CameraSample makeCameraSampleFromSE3(const engine::SE3& pose_cw, const double timestamp, const uint32_t id) {
            CameraSample c;
            c.id = id;
            c.timestamp = timestamp;
            const Eigen::Matrix3d R_wc = pose_cw.R.transpose();
            const Eigen::Vector3d center = pose_cw.center();
            for (int col = 0; col < 3; ++col)
                for (int row = 0; row < 3; ++row)
                    c.rotation[col][row] = R_wc(row, col);
            c.center = {center.x(), center.y(), center.z()};
            return c;
        }

        float signatureCosine(const engine::PlaceDatabase::Signature& a,
                              const engine::PlaceDatabase::Signature& b) {
            float dot = 0.0f;
            for (size_t i = 0; i < a.size(); ++i)
                dot += a[i] * b[i];
            return dot;
        }

        engine::SE3 transformPoseBySim3(const engine::SE3& pose_cw_sub, const engine::Sim3& S_target_from_sub) {
            const Eigen::Matrix3d R_cw_target = engine::orthonormalizeSO3(pose_cw_sub.R * S_target_from_sub.R.transpose());
            const Eigen::Vector3d center_sub = pose_cw_sub.center();
            const Eigen::Vector3d center_target = S_target_from_sub * center_sub;
            return engine::SE3{R_cw_target, -(R_cw_target * center_target)};
        }

        struct SeamAlignment {
            bool valid = false;
            uint32_t target_kf_id = 0;
            uint32_t sub_kf_id = 0;
            engine::Sim3 S_target_from_sub;
            size_t inliers = 0;
            double median_err_px = 1e9;
            std::vector<std::pair<uint32_t, uint32_t>> matched_obs; // (sub_obs_idx, target_obs_idx)
        };

        SeamAlignment verifySeamPair(const engine::CameraModel& target_cam,
                                     const engine::CameraModel& sub_cam,
                                     const engine::Keyframe& target_kf,
                                     const engine::Keyframe& sub_kf,
                                     const engine::SlamMap& target_map,
                                     const engine::SlamMap& sub_map,
                                     const std::vector<std::pair<int, int>>& raw_matches,
                                     const SubmapMergeOptions& opts) {
            SeamAlignment out;
            struct Corr3D {
                Eigen::Vector3d p_sub;
                Eigen::Vector3d p_target;
                Eigen::Vector2d uv_sub;
                Eigen::Vector2d uv_target;
                unsigned sensor_sub = 0;
                unsigned sensor_target = 0;
                uint32_t obs_sub = 0;
                uint32_t obs_target = 0;
            };
            std::vector<Corr3D> corrs;
            corrs.reserve(raw_matches.size());
            for (const auto& [sub_i, tgt_i] : raw_matches) {
                if (sub_i < 0 || tgt_i < 0 ||
                    size_t(sub_i) >= sub_kf.landmark_ids.size() ||
                    size_t(tgt_i) >= target_kf.landmark_ids.size())
                    continue;
                const uint32_t sub_lm_id = sub_kf.landmark_ids[size_t(sub_i)];
                const uint32_t tgt_lm_id = target_kf.landmark_ids[size_t(tgt_i)];
                if (sub_lm_id == 0 || tgt_lm_id == 0)
                    continue;
                const auto sub_lm = sub_map.getLandmark(sub_lm_id);
                const auto tgt_lm = target_map.getLandmark(tgt_lm_id);
                if (!sub_lm || !tgt_lm || !sub_lm->position.allFinite() || !tgt_lm->position.allFinite())
                    continue;
                const auto& os = sub_kf.observations[size_t(sub_i)];
                const auto& ot = target_kf.observations[size_t(tgt_i)];
                corrs.push_back({
                    sub_lm->position,
                    tgt_lm->position,
                    os.pixel,
                    ot.pixel,
                    sub_cam.isRig() ? unsigned(os.sensor) : unsigned(sub_kf.mono_camera_index),
                    target_cam.isRig() ? unsigned(ot.sensor) : unsigned(target_kf.mono_camera_index),
                    uint32_t(sub_i),
                    uint32_t(tgt_i),
                });
            }
            if (corrs.size() < std::max<size_t>(4, opts.min_inliers))
                return out;

            const double thresh_sq = opts.reprojection_threshold_px * opts.reprojection_threshold_px;
            std::mt19937_64 rng(0x5355424D4150ULL ^ (uint64_t(sub_kf.id) << 32) ^ target_kf.id);
            std::uniform_int_distribution<size_t> pick(0, corrs.size() - 1);

            engine::Sim3 best_S;
            size_t best_inliers = 0;
            double best_err_sum = std::numeric_limits<double>::infinity();
            std::vector<uint8_t> best_mask(corrs.size(), 0);
            std::vector<uint8_t> cur_mask(corrs.size(), 0);

            constexpr int kMaxIters = 300;
            for (int iter = 0; iter < kMaxIters; ++iter) {
                const size_t i0 = pick(rng);
                const size_t i1 = pick(rng);
                const size_t i2 = pick(rng);
                if (i0 == i1 || i1 == i2 || i0 == i2)
                    continue;
                const std::array<Eigen::Vector3d, 3> src = {corrs[i0].p_sub, corrs[i1].p_sub, corrs[i2].p_sub};
                const std::array<Eigen::Vector3d, 3> dst = {corrs[i0].p_target, corrs[i1].p_target, corrs[i2].p_target};
                const auto cand = engine::solveUmeyamaSim3(src, dst, opts.fix_scale);
                if (!cand || !std::isfinite(cand->s) || cand->s < 0.05 || cand->s > 20.0)
                    continue;
                const engine::Sim3 inv_cand = cand->inverse();

                size_t inlier_cnt = 0;
                double err_sum = 0.0;
                std::fill(cur_mask.begin(), cur_mask.end(), uint8_t(0));
                for (size_t k = 0; k < corrs.size(); ++k) {
                    const Eigen::Vector3d p_in_tgt = (*cand) * corrs[k].p_sub;
                    const Eigen::Vector3d p_in_sub = inv_cand * corrs[k].p_target;
                    Eigen::Vector2d uv_t, uv_s;
                    if (!target_cam.projectRig(corrs[k].sensor_target, target_kf.pose_cw * p_in_tgt, uv_t, true) ||
                        !sub_cam.projectRig(corrs[k].sensor_sub, sub_kf.pose_cw * p_in_sub, uv_s, true))
                        continue;
                    const double e1 = (uv_t - corrs[k].uv_target).squaredNorm();
                    const double e2 = (uv_s - corrs[k].uv_sub).squaredNorm();
                    if (e1 <= thresh_sq && e2 <= thresh_sq) {
                        cur_mask[k] = 1;
                        ++inlier_cnt;
                        err_sum += 0.5 * (e1 + e2);
                    }
                }
                if (inlier_cnt > best_inliers || (inlier_cnt == best_inliers && err_sum < best_err_sum)) {
                    best_inliers = inlier_cnt;
                    best_err_sum = err_sum;
                    best_S = *cand;
                    best_mask = cur_mask;
                }
            }

            if (best_inliers < opts.min_inliers)
                return out;

            // Refit Umeyama over all consensus inliers and re-score.
            std::vector<Eigen::Vector3d> inl_src;
            std::vector<Eigen::Vector3d> inl_dst;
            inl_src.reserve(best_inliers);
            inl_dst.reserve(best_inliers);
            for (size_t k = 0; k < corrs.size(); ++k) {
                if (best_mask[k]) {
                    inl_src.push_back(corrs[k].p_sub);
                    inl_dst.push_back(corrs[k].p_target);
                }
            }
            if (const auto refined = engine::solveUmeyamaSim3(inl_src, inl_dst, opts.fix_scale);
                refined && std::isfinite(refined->s) && refined->s >= 0.05 && refined->s <= 20.0) {
                best_S = *refined;
            }
            const engine::Sim3 inv_best = best_S.inverse();
            std::vector<double> final_errs;
            final_errs.reserve(corrs.size());
            out.matched_obs.reserve(corrs.size());
            for (size_t k = 0; k < corrs.size(); ++k) {
                const Eigen::Vector3d p_in_tgt = best_S * corrs[k].p_sub;
                const Eigen::Vector3d p_in_sub = inv_best * corrs[k].p_target;
                Eigen::Vector2d uv_t, uv_s;
                if (!target_cam.projectRig(corrs[k].sensor_target, target_kf.pose_cw * p_in_tgt, uv_t, true) ||
                    !sub_cam.projectRig(corrs[k].sensor_sub, sub_kf.pose_cw * p_in_sub, uv_s, true))
                    continue;
                const double e1 = (uv_t - corrs[k].uv_target).squaredNorm();
                const double e2 = (uv_s - corrs[k].uv_sub).squaredNorm();
                if (e1 <= thresh_sq && e2 <= thresh_sq) {
                    final_errs.push_back(0.5 * (std::sqrt(e1) + std::sqrt(e2)));
                    out.matched_obs.emplace_back(corrs[k].obs_sub, corrs[k].obs_target);
                }
            }
            if (out.matched_obs.size() < opts.min_inliers)
                return out;

            std::sort(final_errs.begin(), final_errs.end());
            out.valid = true;
            out.target_kf_id = target_kf.id;
            out.sub_kf_id = sub_kf.id;
            out.S_target_from_sub = best_S;
            out.inliers = out.matched_obs.size();
            out.median_err_px = final_errs[final_errs.size() / 2];
            return out;
        }

        int searchGridForDescriptor(const engine::Keyframe& kf,
                                    const unsigned grid_slot,
                                    const Eigen::Vector2d& uv,
                                    const double radius,
                                    const uint8_t* query_desc,
                                    const int32_t min_dot,
                                    const double max_ratio) {
            if (grid_slot >= kf.grids.size())
                return -1;
            int best_idx = -1;
            int32_t best_dot = min_dot;
            int32_t second_dot = 0;
            const double r2 = radius * radius;
            kf.grids[grid_slot].queryRadius(uv.x(), uv.y(), radius, [&](const uint32_t idx) {
                if ((kf.observations[idx].pixel - uv).squaredNorm() > r2)
                    return;
                const int32_t dot = dotUint8x128(query_desc, kf.descRow(idx));
                if (dot > best_dot) {
                    second_dot = best_dot;
                    best_dot = dot;
                    best_idx = int(idx);
                } else if (dot > second_dot) {
                    second_dot = dot;
                }
            });
            if (best_idx < 0)
                return -1;
            if (second_dot > 0) {
                const float d1 = l2DistanceFromUint8Dot(best_dot);
                const float d2 = l2DistanceFromUint8Dot(second_dot);
                if (d2 > 1e-4f && double(d1 / d2) > max_ratio)
                    return -1;
            }
            return best_idx;
        }
    } // namespace

    ClipPreScanResult preScanClips(const std::vector<ClipPreScanInput>& clips) {
        ClipPreScanResult result;
        const size_t n = clips.size();
        if (n == 0)
            return result;
        if (n == 1) {
            result.ordered_indices = {0};
            return result;
        }

        std::vector<std::vector<double>> adj(n, std::vector<double>(n, 0.0));
        std::vector<std::vector<size_t>> sim_adj(n);

        for (size_t i = 0; i < n; ++i) {
            for (size_t j = i + 1; j < n; ++j) {
                ClipOverlapEdge edge;
                edge.clip_a = i;
                edge.clip_b = j;

                // 1. Visual similarity via max PlaceDB signature cosine across sampled frames.
                float best_vis = 0.0f;
                for (const auto& sa : clips[i].visual_signatures) {
                    for (const auto& sb : clips[j].visual_signatures) {
                        best_vis = std::max(best_vis, signatureCosine(sa, sb));
                    }
                }
                edge.visual_score = std::max(0.0f, best_vis);

                // 2. GPS spatial proximity (meters).
                double gps_score = 0.0;
                if (clips[i].gps_enu_anchor && clips[j].gps_enu_anchor) {
                    const double dist = (*clips[i].gps_enu_anchor - *clips[j].gps_enu_anchor).norm();
                    if (std::isfinite(dist)) {
                        edge.gps_distance_m = dist;
                        gps_score = std::exp(-(dist * dist) / (2.0 * 25.0 * 25.0));
                    }
                }

                // 3. Temporal overlap / proximity from wall-clock recording timestamps.
                double temporal_score = 0.0;
                if (clips[i].start_epoch_s >= 0.0 && clips[j].start_epoch_s >= 0.0 &&
                    clips[i].duration_s > 0.0 && clips[j].duration_s > 0.0) {
                    const double a0 = clips[i].start_epoch_s;
                    const double a1 = a0 + clips[i].duration_s;
                    const double b0 = clips[j].start_epoch_s;
                    const double b1 = b0 + clips[j].duration_s;
                    const double overlap = std::min(a1, b1) - std::max(a0, b0);
                    const double min_dur = std::min(clips[i].duration_s, clips[j].duration_s);
                    if (overlap > 0.0) {
                        edge.temporal_overlap_s = overlap;
                        const double sim_thresh = std::min(2.0, 0.25 * min_dur);
                        if (overlap >= sim_thresh) {
                            edge.simultaneous = true;
                            sim_adj[i].push_back(j);
                            sim_adj[j].push_back(i);
                        }
                        temporal_score = 1.0;
                    } else {
                        const double gap_s = -overlap;
                        temporal_score = std::exp(-gap_s / 300.0);
                    }
                }

                edge.combined_score = 0.65 * double(edge.visual_score) + 0.25 * gps_score + 0.10 * temporal_score;
                adj[i][j] = adj[j][i] = edge.combined_score;
                if (edge.combined_score > 0.05 || edge.simultaneous)
                    result.overlap_edges.push_back(edge);
            }
        }

        // Connected components of simultaneous camera clips.
        std::vector<uint8_t> sim_visited(n, 0);
        for (size_t i = 0; i < n; ++i) {
            if (sim_visited[i] || sim_adj[i].empty())
                continue;
            std::vector<size_t> group;
            std::vector<size_t> stack = {i};
            sim_visited[i] = 1;
            while (!stack.empty()) {
                const size_t cur = stack.back();
                stack.pop_back();
                group.push_back(cur);
                for (const size_t nb : sim_adj[cur]) {
                    if (!sim_visited[nb]) {
                        sim_visited[nb] = 1;
                        stack.push_back(nb);
                    }
                }
            }
            std::sort(group.begin(), group.end());
            if (group.size() >= 2)
                result.simultaneous_groups.push_back(std::move(group));
        }

        // Pick anchor clip with highest total overlap connectivity (ties broken by earliest timestamp, then index).
        size_t start_idx = 0;
        double best_degree = -1.0;
        for (size_t i = 0; i < n; ++i) {
            double deg = 0.0;
            for (size_t j = 0; j < n; ++j)
                deg += adj[i][j];
            if (deg > best_degree + 1e-9 ||
                (std::abs(deg - best_degree) <= 1e-9 &&
                 clips[i].start_epoch_s >= 0.0 && clips[start_idx].start_epoch_s >= 0.0 &&
                 clips[i].start_epoch_s < clips[start_idx].start_epoch_s)) {
                best_degree = deg;
                start_idx = i;
            }
        }

        // Greedy maximum-overlap spanning order (Prim-like walk) so each clip attaches with highest overlap.
        std::vector<uint8_t> chosen(n, 0);
        result.ordered_indices.reserve(n);
        result.ordered_indices.push_back(start_idx);
        chosen[start_idx] = 1;
        while (result.ordered_indices.size() < n) {
            size_t best_next = n;
            double best_link = -1.0;
            for (size_t cand = 0; cand < n; ++cand) {
                if (chosen[cand])
                    continue;
                double max_to_picked = 0.0;
                for (const size_t picked : result.ordered_indices)
                    max_to_picked = std::max(max_to_picked, adj[cand][picked]);
                if (max_to_picked > best_link + 1e-9 ||
                    (std::abs(max_to_picked - best_link) <= 1e-9 && best_next == n)) {
                    best_link = max_to_picked;
                    best_next = cand;
                }
            }
            if (best_next == n) {
                for (size_t cand = 0; cand < n; ++cand) {
                    if (!chosen[cand]) {
                        best_next = cand;
                        break;
                    }
                }
            }
            chosen[best_next] = 1;
            result.ordered_indices.push_back(best_next);
        }

        std::sort(result.overlap_edges.begin(), result.overlap_edges.end(),
                  [](const ClipOverlapEdge& a, const ClipOverlapEdge& b) {
                      return a.combined_score > b.combined_score;
                  });
        return result;
    }

    std::vector<ClipPreScanInput> buildClipPreScanInputs(
        const std::vector<std::filesystem::path>& clip_paths,
        const Options& options,
        const std::stop_token stop,
        const size_t samples_per_clip) {
        std::vector<ClipPreScanInput> inputs(clip_paths.size());
        if (clip_paths.empty())
            return inputs;

        const auto lease = SlamGpuService::instance().acquireSiftLease();
        engine::PlaceDatabase place_db;

        VideoOptions vopts;
        vopts.decoder = options.decoder == "software" ? VideoDecoder::Software
                        : options.decoder == "nvdec"  ? VideoDecoder::NVDEC
                                                      : VideoDecoder::Auto;
        vopts.allow_cpu_fallback = options.decoder != "nvdec";
        vopts.causal_replay = false;
        vopts.sequence_fps = std::max(1.0, options.target_fps);

        const size_t probe_width = static_cast<size_t>(std::clamp(options.processing_width / 2, 480, 960));
        for (size_t i = 0; i < clip_paths.size() && !stop.stop_requested(); ++i) {
            inputs[i].path = clip_paths[i];
            inputs[i].start_epoch_s = probeContainerCreationEpoch(clip_paths[i]);
            try {
                Video video(clip_paths[i], static_cast<int>(probe_width), stop, vopts);
                inputs[i].duration_s = video.duration();
                const size_t n_samples = std::max<size_t>(1, samples_per_clip);
                std::vector<SiftExtractRequest> batch;
                batch.reserve(n_samples);
                for (size_t s = 0; s < n_samples && !stop.stop_requested(); ++s) {
                    const double frac = (double(s) + 0.5) / double(n_samples);
                    const double t = inputs[i].duration_s > 0.2 ? (frac * inputs[i].duration_s) : 0.0;
                    if (t > 0.1)
                        video.seek(t);
                    VideoFrame vf;
                    if (!video.next(vf, t))
                        break;
                    if (vf.gps_position_enu && !inputs[i].gps_enu_anchor) {
                        inputs[i].gps_enu_anchor = Eigen::Vector3d(
                            vf.gps_position_enu->x, vf.gps_position_enu->y, vf.gps_position_enu->z);
                    }
                    if (vf.rgb.is_valid()) {
                        batch.push_back(SiftExtractRequest{vf.rgb, false, false, false});
                    }
                }
                if (!batch.empty()) {
                    const auto extracted = SlamGpuService::instance().extractSiftBatch(std::move(batch));
                    inputs[i].visual_signatures.reserve(extracted.size());
                    for (const auto& res : extracted) {
                        if (!res.descriptors.empty()) {
                            inputs[i].visual_signatures.push_back(place_db.computeSignature(res.descriptors));
                        }
                    }
                }
            } catch (const std::exception& e) {
                LOG_WARN("Multi-video pre-scan skipped visual probe for {}: {}",
                         clip_paths[i].filename().string(), e.what());
            }
        }
        return inputs;
    }

    std::vector<VideoChunkPlan> planOverlappingChunks(
        const std::filesystem::path& video_path,
        const double total_duration_s,
        const int worker_count,
        const double overlap_seconds) {
        const int workers = std::clamp(worker_count, 2, 4);
        std::vector<VideoChunkPlan> plans;
        if (!std::isfinite(total_duration_s) || total_duration_s <= 0.0) {
            plans.push_back({0, 0, video_path, 0.0, 0.0, 0.0, 0.0, 0.0});
            return plans;
        }
        const double safe_overlap = std::clamp(overlap_seconds, 0.5, 0.25 * total_duration_s);
        const double core_span = total_duration_s / double(workers);
        plans.reserve(static_cast<size_t>(workers));
        for (int i = 0; i < workers; ++i) {
            const double core_start = double(i) * core_span;
            const double core_end = (i + 1 == workers) ? total_duration_s : double(i + 1) * core_span;
            const double lead = (i > 0) ? std::min(0.5 * safe_overlap, core_start) : 0.0;
            const double tail = (i + 1 < workers) ? std::min(0.5 * safe_overlap, total_duration_s - core_end) : 0.0;
            plans.push_back(VideoChunkPlan{
                static_cast<size_t>(i),
                0,
                video_path,
                core_start - lead,
                core_end + tail,
                0.0,
                lead,
                tail,
            });
        }
        return plans;
    }

    SubmapMergeReport mergeSubmaps(
        engine::SlamMap& target_map,
        engine::CameraModel& target_camera,
        std::vector<TrackedSubmap>& submaps,
        const SubmapMergeOptions& options,
        const std::stop_token stop) {
        const auto merge_start = std::chrono::steady_clock::now();
        SubmapMergeReport report;
        if (submaps.empty())
            return report;

        std::vector<uint8_t> merged_flags(submaps.size(), 0);
        // Merge in greedy passes so submaps that connect indirectly through another submap also align!
        bool progress = true;
        while (progress && !stop.stop_requested()) {
            progress = false;
            for (size_t si = 0; si < submaps.size() && !stop.stop_requested(); ++si) {
                if (merged_flags[si] || !submaps[si].map)
                    continue;
                auto& sub = submaps[si];
                auto& sub_map = *sub.map;
                if (sub_map.numKeyframes() == 0) {
                    merged_flags[si] = 1;
                    continue;
                }

                // If target_map is currently empty, adopt the first non-empty submap directly.
                const bool target_empty = [&] {
                    std::lock_guard lock(target_map.mutex);
                    return target_map.numKeyframes() == 0;
                }();

                SeamAlignment best_seam;
                std::vector<SeamAlignment> all_seams;
                if (!target_empty) {
                    // 1. PlaceDB retrieval across submap keyframes -> target_map keyframes.
                    struct CandPair {
                        uint32_t sub_kf = 0;
                        uint32_t tgt_kf = 0;
                        float score = 0.0f;
                        size_t sub_ord = 0;
                    };
                    std::vector<CandPair> raw_candidates;
                    size_t sub_kf_count = 0;
                    {
                        std::scoped_lock lock(target_map.mutex, sub_map.mutex);
                        sub_kf_count = sub_map.keyframe_order.size();
                        for (size_t ord = 0; ord < sub_map.keyframe_order.size(); ++ord) {
                            const uint32_t sub_id = sub_map.keyframe_order[ord];
                            const auto skf = sub_map.getKeyframe(sub_id);
                            if (!skf || skf->observations.empty())
                                continue;
                            const auto hits = target_map.place_db.query(
                                skf->place_sig, options.max_place_candidates, options.min_place_score);
                            for (const auto& hit : hits) {
                                raw_candidates.push_back({sub_id, hit.keyframe_id, hit.score, ord});
                            }
                        }
                    }
                    // Enforce per-keyframe diversity (max 2 hits per sub_kf) and blend global top scores
                    // with temporally stratified candidates so repetitive facades never starve clip-boundary seams.
                    std::sort(raw_candidates.begin(), raw_candidates.end(),
                              [](const CandPair& a, const CandPair& b) { return a.score > b.score; });
                    std::vector<CandPair> diverse;
                    diverse.reserve(raw_candidates.size());
                    std::unordered_map<uint32_t, size_t> per_sub_count;
                    std::unordered_map<uint32_t, size_t> per_tgt_count;
                    for (const auto& c : raw_candidates) {
                        if (per_sub_count[c.sub_kf] >= 2 || per_tgt_count[c.tgt_kf] >= 4)
                            continue;
                        ++per_sub_count[c.sub_kf];
                        ++per_tgt_count[c.tgt_kf];
                        diverse.push_back(c);
                    }
                    std::vector<CandPair> candidates;
                    candidates.reserve(96);
                    std::unordered_set<uint64_t> chosen_pairs;
                    auto add_cand = [&](const CandPair& c) {
                        const uint64_t key = (uint64_t(c.sub_kf) << 32) | uint64_t(c.tgt_kf);
                        if (chosen_pairs.insert(key).second)
                            candidates.push_back(c);
                    };
                    for (size_t i = 0; i < diverse.size() && candidates.size() < 64; ++i)
                        add_cand(diverse[i]);
                    if (diverse.size() > 64 && sub_kf_count > 0) {
                        constexpr size_t kBins = 16;
                        std::array<std::vector<size_t>, kBins> bins;
                        for (size_t i = 64; i < diverse.size(); ++i) {
                            const size_t b = std::min(kBins - 1, (diverse[i].sub_ord * kBins) / sub_kf_count);
                            if (bins[b].size() < 2)
                                bins[b].push_back(i);
                        }
                        for (const auto& bin : bins) {
                            for (const size_t idx : bin) {
                                if (candidates.size() >= 96)
                                    break;
                                add_cand(diverse[idx]);
                            }
                        }
                    }

                    if (!candidates.empty()) {
                        // 2. Single batched GPU SIFT match across all candidate seam pairs.
                        std::vector<DescriptorBatchItem> batch_items;
                        std::unordered_map<uint64_t, uint32_t> item_index;
                        std::vector<DescriptorBatchPair> batch_pairs;
                        std::vector<std::shared_ptr<engine::Keyframe>> sub_kfs_kept;
                        std::vector<std::shared_ptr<engine::Keyframe>> tgt_kfs_kept;

                        {
                            std::scoped_lock lock(target_map.mutex, sub_map.mutex);
                            auto register_kf = [&](uint64_t key, const std::shared_ptr<engine::Keyframe>& kf,
                                                   std::vector<std::shared_ptr<engine::Keyframe>>& keep) -> uint32_t {
                                if (auto it = item_index.find(key); it != item_index.end())
                                    return it->second;
                                const uint32_t idx = uint32_t(batch_items.size());
                                batch_items.push_back({kf->descriptors, uint32_t(kf->observations.size())});
                                item_index[key] = idx;
                                keep.push_back(kf);
                                return idx;
                            };
                            for (const auto& c : candidates) {
                                const auto skf = sub_map.getKeyframe(c.sub_kf);
                                const auto tkf = target_map.getKeyframe(c.tgt_kf);
                                if (!skf || !tkf || skf->observations.empty() || tkf->observations.empty())
                                    continue;
                                const uint32_t a = register_kf((1ULL << 63) | c.sub_kf, skf, sub_kfs_kept);
                                const uint32_t b = register_kf(uint64_t(c.tgt_kf), tkf, tgt_kfs_kept);
                                batch_pairs.push_back({a, b});
                            }
                        }

                        SiftMatchConfig mcfg;
                        mcfg.max_ratio = 0.80f;
                        mcfg.max_distance = 0.72f;
                        mcfg.cross_check = true;
                        mcfg.min_num_matches = 6;
                        const auto matches = matchSiftGpuBatch(batch_items, batch_pairs, mcfg);

                        // 3. Geometric Sim(3)/SE(3) verification over candidate pairs.
                        std::scoped_lock lock(target_map.mutex, sub_map.mutex);
                        size_t pair_cursor = 0;
                        for (const auto& c : candidates) {
                            const auto skf = sub_map.getKeyframe(c.sub_kf);
                            const auto tkf = target_map.getKeyframe(c.tgt_kf);
                            if (!skf || !tkf || skf->observations.empty() || tkf->observations.empty())
                                continue;
                            if (pair_cursor >= matches.size())
                                break;
                            const auto& raw = matches[pair_cursor++];
                            if (raw.size() < options.min_inliers)
                                continue;
                            auto seam = verifySeamPair(target_camera, sub.camera, *tkf, *skf,
                                                       target_map, sub_map, raw, options);
                            if (seam.valid) {
                                if (!best_seam.valid || seam.inliers > best_seam.inliers ||
                                    (seam.inliers == best_seam.inliers && seam.median_err_px < best_seam.median_err_px)) {
                                    best_seam = seam;
                                }
                                all_seams.push_back(std::move(seam));
                            }
                        }
                    }
                    if (!best_seam.valid)
                        continue; // Retry in a later pass after other submaps attach!
                }

                // 4. Fuse submap into target_map under lock: remap IDs, warp poses & landmarks, fuse duplicates.
                const engine::Sim3 S_ts = best_seam.valid ? best_seam.S_target_from_sub : engine::Sim3{};
                std::scoped_lock lock(target_map.mutex, sub_map.mutex);

                // Register submap's monocular calibrations into target_camera if heterogeneous.
                std::unordered_map<uint8_t, uint8_t> cam_idx_remap;
                if (!target_camera.isRig() && !sub.camera.isRig()) {
                    for (unsigned m = 0; m < sub.camera.monoCameraCount(); ++m) {
                        cam_idx_remap[uint8_t(m)] = target_camera.addMonoCalibration(sub.camera.monoCalibration(m));
                    }
                }

                std::unordered_map<uint32_t, uint32_t> kf_id_remap;
                kf_id_remap.reserve(sub_map.keyframes.size());
                uint32_t merged_root = 1;
                if (best_seam.valid) {
                    if (const auto tkf = target_map.getKeyframe(best_seam.target_kf_id))
                        merged_root = tkf->spanning_root;
                }

                // Clone & add keyframes with transformed poses.
                for (const uint32_t old_kf_id : sub_map.keyframe_order) {
                    const auto old_kf = sub_map.getKeyframe(old_kf_id);
                    if (!old_kf)
                        continue;
                    auto new_kf = std::make_shared<engine::Keyframe>(*old_kf);
                    new_kf->pose_cw = transformPoseBySim3(old_kf->pose_cw, S_ts);
                    if (!target_camera.isRig()) {
                        if (auto it = cam_idx_remap.find(old_kf->mono_camera_index); it != cam_idx_remap.end())
                            new_kf->mono_camera_index = it->second;
                    }
                    new_kf->landmark_ids.assign(old_kf->observations.size(), 0);
                    new_kf->covisibility.clear();
                    new_kf->ordered_covisibles.clear();
                    new_kf->spanning_children.clear();
                    new_kf->loop_edges.clear();
                    new_kf->spanning_parent = 0;
                    new_kf->spanning_root = merged_root;
                    new_kf->compacted = false;
                    auto added = target_map.addKeyframe(new_kf);
                    kf_id_remap[old_kf_id] = added->id;
                }

                // Reconstruct internal spanning tree, re-rooting at the matched seam keyframe
                // when attaching to a non-empty target map so the unified spanning tree stays
                // fully connected and acyclic even when the seam hits a non-root submap keyframe.
                std::unordered_map<uint32_t, uint32_t> remapped_parent;
                remapped_parent.reserve(kf_id_remap.size());
                for (const uint32_t old_kf_id : sub_map.keyframe_order) {
                    const auto old_kf = sub_map.getKeyframe(old_kf_id);
                    const auto it_new = kf_id_remap.find(old_kf_id);
                    if (!old_kf || it_new == kf_id_remap.end())
                        continue;
                    uint32_t parent_new = 0;
                    if (old_kf->spanning_parent != 0) {
                        if (const auto pit = kf_id_remap.find(old_kf->spanning_parent); pit != kf_id_remap.end())
                            parent_new = pit->second;
                    }
                    remapped_parent[it_new->second] = parent_new;
                }
                if (best_seam.valid) {
                    if (const auto sit = kf_id_remap.find(best_seam.sub_kf_id); sit != kf_id_remap.end()) {
                        std::vector<uint32_t> chain;
                        std::unordered_set<uint32_t> seen;
                        uint32_t cur = sit->second;
                        while (cur != 0 && seen.insert(cur).second) {
                            chain.push_back(cur);
                            const auto pit = remapped_parent.find(cur);
                            cur = (pit != remapped_parent.end()) ? pit->second : 0;
                        }
                        for (size_t ci = chain.size(); ci-- > 1;) {
                            remapped_parent[chain[ci]] = chain[ci - 1];
                        }
                        remapped_parent[sit->second] = best_seam.target_kf_id;
                    }
                }
                for (const auto& [new_id, parent_id] : remapped_parent) {
                    if (parent_id == 0)
                        continue;
                    auto new_kf = target_map.getKeyframe(new_id);
                    auto parent_kf = target_map.getKeyframe(parent_id);
                    if (!new_kf || !parent_kf)
                        continue;
                    new_kf->spanning_parent = parent_id;
                    parent_kf->spanning_children.insert(new_id);
                }

                // Clone & transform landmarks and attach observations.
                std::unordered_map<uint32_t, uint32_t> lm_id_remap;
                lm_id_remap.reserve(sub_map.landmarks.size());
                for (const auto& [old_lm_id, old_lm] : sub_map.landmarks) {
                    if (!old_lm || old_lm->erased || !old_lm->position.allFinite())
                        continue;
                    const Eigen::Vector3d new_pos = S_ts * old_lm->position;
                    if (!new_pos.allFinite())
                        continue;
                    uint32_t new_creator = 0;
                    if (const auto cit = kf_id_remap.find(old_lm->created_kf_id); cit != kf_id_remap.end())
                        new_creator = cit->second;
                    auto new_lm = target_map.createLandmark(new_pos, new_creator, old_lm->color);
                    new_lm->descriptor = old_lm->descriptor;
                    lm_id_remap[old_lm_id] = new_lm->id;
                    for (const auto& [okf, oidx] : old_lm->observations) {
                        const auto kit = kf_id_remap.find(okf);
                        if (kit != kf_id_remap.end())
                            target_map.addObservation(kit->second, oidx, new_lm->id);
                    }
                    target_map.updateLandmarkGeometry(*new_lm);
                }

                // Append transformed trajectory records with remapped tracking anchors.
                const auto sub_resolved = sub_map.resolveTrajectoryPoses();
                bool pending_segment_break = true;
                for (size_t ti = 0; ti < sub_map.trajectory.size(); ++ti) {
                    const auto& rec = sub_map.trajectory[ti];
                    if (rec.pruned) {
                        pending_segment_break = pending_segment_break || rec.starts_segment;
                        continue;
                    }
                    const bool starts_seg = pending_segment_break || rec.starts_segment;
                    pending_segment_break = false;
                    const engine::SE3 world_pose = transformPoseBySim3(sub_resolved[ti], S_ts);
                    uint32_t new_ref = 0;
                    if (const auto rit = kf_id_remap.find(rec.ref_kf_id); rit != kf_id_remap.end())
                        new_ref = rit->second;
                    uint8_t new_cam = rec.mono_camera_index;
                    if (!target_camera.isRig()) {
                        if (const auto cit = cam_idx_remap.find(rec.mono_camera_index); cit != cam_idx_remap.end())
                            new_cam = cit->second;
                    }
                    std::vector<engine::TrackedPoseAnchor> remapped_anchors;
                    if (!rec.anchors.empty()) {
                        remapped_anchors.reserve(rec.anchors.size());
                        for (const auto& a : rec.anchors) {
                            uint32_t lid = a.lm_id;
                            for (int hop = 0; hop < 32; ++hop) {
                                const auto rep = sub_map.landmark_replacements.find(lid);
                                if (rep == sub_map.landmark_replacements.end() || rep->second == lid)
                                    break;
                                lid = rep->second;
                            }
                            if (const auto lit = lm_id_remap.find(lid); lit != lm_id_remap.end()) {
                                auto copy = a;
                                copy.lm_id = lit->second;
                                remapped_anchors.push_back(copy);
                            }
                        }
                    }
                    const engine::TrackedPoseMeta meta{rec.source_local_timestamp, rec.source_pts,
                                                       rec.source_image_width, rec.source_image_height,
                                                       rec.display_rotation, rec.sharpness,
                                                       rec.source_image_path, rec.source_mask_path};
                    target_map.recordTrackedPose(rec.frame_id, rec.timestamp, new_ref, world_pose,
                                                 starts_seg, rec.clip_id, new_cam, &meta,
                                                 std::move(remapped_anchors));
                }

                // Append internal provenance links.
                for (const auto& prov : sub_map.provenance) {
                    const auto ita = kf_id_remap.find(prov.kf_a);
                    const auto itb = kf_id_remap.find(prov.kf_b);
                    if (ita != kf_id_remap.end() && itb != kf_id_remap.end()) {
                        target_map.recordProvenance(ita->second, prov.obs_a, itb->second, prov.obs_b,
                                                    prov.origin, prov.sigma_a, prov.sigma_b);
                    }
                }

                // Fuse duplicate landmarks across verified seam pairs and nearby projected landmarks.
                std::unordered_set<uint32_t> touched_kfs;
                for (const auto& [old_id, new_id] : kf_id_remap)
                    touched_kfs.insert(new_id);

                for (const auto& seam : all_seams) {
                    const auto skf_it = kf_id_remap.find(seam.sub_kf_id);
                    if (skf_it == kf_id_remap.end())
                        continue;
                    const uint32_t new_sub_kf_id = skf_it->second;
                    const auto skf = target_map.getKeyframe(new_sub_kf_id);
                    const auto tkf = target_map.getKeyframe(seam.target_kf_id);
                    if (!skf || !tkf)
                        continue;
                    skf->loop_edges.insert(tkf->id);
                    tkf->loop_edges.insert(skf->id);
                    skf->loop_anchor = true;
                    tkf->loop_anchor = true;
                    touched_kfs.insert(tkf->id);

                    for (const auto& [sub_obs, tgt_obs] : seam.matched_obs) {
                        if (sub_obs >= skf->landmark_ids.size() || tgt_obs >= tkf->landmark_ids.size())
                            continue;
                        const uint32_t sub_lm = skf->landmark_ids[sub_obs];
                        const uint32_t tgt_lm = tkf->landmark_ids[tgt_obs];
                        if (tgt_lm != 0 && sub_lm != 0 && tgt_lm != sub_lm) {
                            target_map.replaceLandmark(sub_lm, tgt_lm);
                            ++report.landmarks_fused;
                        } else if (tgt_lm != 0 && sub_lm == 0) {
                            target_map.addObservation(skf->id, sub_obs, tgt_lm);
                            ++report.landmarks_fused;
                        }
                        target_map.recordProvenance(tkf->id, tgt_obs, skf->id, sub_obs,
                                                    engine::LinkOrigin::Loop,
                                                    tkf->observations[tgt_obs].sigma_px,
                                                    skf->observations[sub_obs].sigma_px);
                    }

                    // Projection-guided landmark fusion across the seam keyframe.
                    for (size_t oi = 0; oi < tkf->landmark_ids.size(); ++oi) {
                        const uint32_t tgt_lm_id = tkf->landmark_ids[oi];
                        if (tgt_lm_id == 0)
                            continue;
                        const auto lm = target_map.getLandmark(tgt_lm_id);
                        if (!lm)
                            continue;
                        const Eigen::Vector3d p_rig = skf->pose_cw * lm->position;
                        const unsigned s_begin = target_camera.isRig() ? 0u : unsigned(skf->mono_camera_index);
                        const unsigned s_end = target_camera.isRig() ? target_camera.sensorCount() : s_begin + 1u;
                        for (unsigned s = s_begin; s < s_end; ++s) {
                            if (!target_camera.usesSensor(s))
                                continue;
                            Eigen::Vector2d uv;
                            if (!target_camera.projectRig(s, p_rig, uv, true, 3.0))
                                continue;
                            const int hit = searchGridForDescriptor(
                                *skf, target_camera.isRig() ? s : 0u, uv, options.fuse_radius_px,
                                lm->descriptor.data(), kFuseMatchDot, 0.85);
                            if (hit < 0)
                                continue;
                            const uint32_t cur_lm = skf->landmark_ids[size_t(hit)];
                            if (cur_lm == 0) {
                                target_map.addObservation(skf->id, uint32_t(hit), tgt_lm_id);
                                ++report.landmarks_fused;
                            } else if (cur_lm != tgt_lm_id) {
                                target_map.replaceLandmark(cur_lm, tgt_lm_id);
                                ++report.landmarks_fused;
                            }
                            break;
                        }
                    }
                    ++report.seam_matches;
                }

                for (const uint32_t kid : touched_kfs)
                    target_map.updateCovisibility(kid);
                target_map.advanceWarpEpoch();
                target_map.bumpGeometryVersion();

                merged_flags[si] = 1;
                ++report.submaps_merged;
                progress = true;
            }
        }

        // Count any submaps that shared zero geometric overlap with the merged map.
        for (size_t si = 0; si < submaps.size(); ++si) {
            if (!merged_flags[si] && submaps[si].map && submaps[si].map->numKeyframes() > 0)
                ++report.submaps_disconnected;
        }

        // 5. Joint Sparse Global BA across the unified map to lock all submap seams tightly.
        if (options.run_global_ba && report.submaps_merged > 0 && !stop.stop_requested()) {
            std::vector<engine::BaPose> ba_poses;
            std::vector<engine::BaPoint> ba_points;
            std::vector<engine::BaEdge> ba_edges;
            std::unordered_map<uint32_t, int> kf_to_idx;
            {
                std::lock_guard lock(target_map.mutex);
                ba_poses.reserve(target_map.keyframes.size());
                for (const uint32_t kid : target_map.keyframe_order) {
                    const auto kf = target_map.getKeyframe(kid);
                    if (!kf)
                        continue;
                    const int idx = int(ba_poses.size());
                    kf_to_idx[kid] = idx;
                    const bool fixed = (idx == 0) || (!options.fix_scale && idx == 1);
                    ba_poses.push_back({kid, kf->pose_cw, fixed});
                }
                ba_points.reserve(target_map.landmarks.size());
                for (const auto& [lm_id, lm] : target_map.landmarks) {
                    if (!lm || lm->erased || lm->observations.size() < 2 || !lm->position.allFinite())
                        continue;
                    const int pidx = int(ba_points.size());
                    ba_points.push_back({lm_id, lm->position, false});
                    for (const auto& [okf_id, obs_idx] : lm->observations) {
                        const auto kit = kf_to_idx.find(okf_id);
                        if (kit == kf_to_idx.end())
                            continue;
                        const auto okf = target_map.getKeyframe(okf_id);
                        if (!okf || obs_idx >= okf->observations.size())
                            continue;
                        const auto& obs = okf->observations[obs_idx];
                        const unsigned sensor =
                            target_camera.isRig() ? unsigned(obs.sensor) : unsigned(okf->mono_camera_index);
                        const double iv = 1.0 / std::max(0.25, double(obs.sigma_px) * double(obs.sigma_px));
                        ba_edges.push_back({kit->second, pidx, obs_idx, sensor, obs.pixel, iv, false});
                    }
                }
            }
            if (ba_poses.size() >= 2 && ba_points.size() >= 10 && ba_edges.size() >= 20) {
                engine::BaOptions ba_opts;
                ba_opts.max_iterations = 25;
                ba_opts.second_pass_iterations = 8;
                ba_opts.budget_seconds = options.global_ba_budget_seconds;
                ba_opts.reject_outliers = true;
                const auto stats = engine::optimizeBundleAdjustment(
                    target_camera, ba_poses, ba_points, ba_edges, {}, ba_opts, stop);
                report.initial_ba_cost = stats.initial_cost;
                report.final_ba_cost = stats.final_cost;
                report.ba_applied = stats.applied;
                if (stats.applied) {
                    std::lock_guard lock(target_map.mutex);
                    for (const auto& bp : ba_poses) {
                        if (bp.fixed)
                            continue;
                        if (auto kf = target_map.getKeyframe(bp.kf_id)) {
                            kf->pose_cw = bp.pose_cw;
                            target_map.dirty_keyframes.insert(kf->id);
                        }
                    }
                    for (const auto& xp : ba_points) {
                        if (auto lm = target_map.getLandmark(xp.lm_id); lm && xp.pos.allFinite()) {
                            lm->position = xp.pos;
                            target_map.dirty_landmarks.insert(lm->id);
                        }
                    }
                    for (const auto& e : ba_edges) {
                        if (e.outlier)
                            target_map.removeObservation(ba_poses[size_t(e.pose_idx)].kf_id, e.obs_idx);
                    }
                    for (const auto& xp : ba_points) {
                        if (auto lm = target_map.getLandmark(xp.lm_id)) {
                            if (lm->observations.size() < 2)
                                target_map.eraseLandmark(xp.lm_id, 2);
                            else
                                target_map.updateLandmarkGeometry(*lm);
                        }
                    }
                    target_map.advanceWarpEpoch();
                    target_map.bumpGeometryVersion();
                }
            }
            if (!stop.stop_requested()) {
                std::lock_guard lock(target_map.mutex);
                const auto rstats = target_map.refineTrajectoryAgainstMap(target_camera);
                if (rstats.total_non_kf > 0) {
                    LOG_INFO("Merged multi-video non-KF refinement: refined {}/{} (fallback {}), median anchor error {:.2f}px -> {:.2f}px",
                             rstats.refined, rstats.total_non_kf, rstats.fallback,
                             rstats.median_err_before_px, rstats.median_err_after_px);
                }
            }
        }

        report.merge_seconds =
            std::chrono::duration<double>(std::chrono::steady_clock::now() - merge_start).count();
        return report;
    }

    ParallelSubmapResult runParallelSubmapTracking(
        const std::vector<VideoChunkPlan>& chunks,
        const Options& options,
        const int worker_count,
        const std::stop_token stop,
        const std::function<void(size_t, size_t, const std::string&)>& on_progress) {
        ParallelSubmapResult out;
        out.merged_map = std::make_unique<engine::SlamMap>();
        if (chunks.empty())
            return out;

        const size_t workers = static_cast<size_t>(std::clamp(worker_count, 1, std::min<int>(4, int(chunks.size()))));
        out.workers_used = workers;

        std::vector<TrackedSubmap> submaps(chunks.size());
        std::vector<std::unordered_map<uint64_t, core::Tensor>> worker_thumbs(chunks.size());
        std::vector<std::unordered_map<uint64_t, core::Tensor>> worker_masks(chunks.size());
        std::vector<std::unordered_map<uint64_t, std::filesystem::path>> worker_img_paths(chunks.size());
        if (!options.camera_image_directory.empty()) {
            lfs::core::native_fs::create_directories(options.camera_image_directory);
        }
        std::atomic<size_t> next_chunk{0};
        std::atomic<size_t> completed_chunks{0};
        std::atomic<size_t> total_frames{0};
        std::mutex err_mutex;
        std::exception_ptr first_error;

        VideoOptions base_vopts;
        base_vopts.decoder = options.decoder == "software" ? VideoDecoder::Software
                             : options.decoder == "nvdec"  ? VideoDecoder::NVDEC
                                                           : VideoDecoder::Auto;
        base_vopts.allow_cpu_fallback = options.decoder != "nvdec";
        base_vopts.color_matrix = options.color_matrix == "bt709"   ? VideoColorMatrix::BT709
                                  : options.color_matrix == "bt601" ? VideoColorMatrix::BT601
                                                                    : VideoColorMatrix::SoftwareDefault;
        base_vopts.causal_replay = false;
        base_vopts.sequence_fps = std::max(1.0, options.target_fps);

        auto worker_fn = [&] {
            TensorSift sift; // Lightweight SiftLease on shared SlamGpuService (zero VRAM duplication!)
            for (;;) {
                if (stop.stop_requested())
                    break;
                const size_t idx = next_chunk.fetch_add(1, std::memory_order_relaxed);
                if (idx >= chunks.size())
                    break;
                const auto& chunk = chunks[idx];
                try {
                    Video video(chunk.path, options.processing_width, stop, base_vopts);
                    if (chunk.local_start_s > 0.05)
                        video.seek(chunk.local_start_s);
                    const auto cal_raw = loadCalibration(chunk.path, options.calibration,
                                                         video.sourceWidth(), video.sourceHeight(),
                                                         options.camera_vendor, stop);
                    const Calibration cal = cal_raw.scaled(video.width(), video.height());
                    engine::CameraModel cam_model = engine::CameraModel::fromMono(cal);

                    engine::EngineConfig ecfg;
                    ecfg.enable_loop_closure = true;
                    ecfg.deterministic_ordered_mapping = true; // Deterministic per-submap mapping on worker thread
                    ecfg.final_global_ba_budget_seconds = 0.0;
                    engine::SlamEngine eng(cam_model, ecfg, stop);

                    double next_t = chunk.local_start_s;
                    const double step_s = 1.0 / std::max(1.0, options.target_fps);
                    size_t local_frames = 0;
                    AutoDynamicMasker auto_masker;
                    VideoFrame vf;
                    while (!stop.stop_requested() && video.next(vf, next_t)) {
                        if (chunk.local_end_s > 0.0 && vf.timestamp > chunk.local_end_s + 1e-3)
                            break;
                        if (options.maximum_frames > 0 && local_frames >= options.maximum_frames)
                            break;
                        next_t = vf.timestamp + step_s - 0.001;

                        if (options.capture_masks && options.capture_masks->hasExternalMasksForLens(0) &&
                            vf.rgb.is_valid() && vf.rgb.ndim() >= 2) {
                            const int fh = static_cast<int>(vf.rgb.shape()[0]);
                            const int fw = static_cast<int>(vf.rgb.shape()[1]);
                            const uint64_t src_idx =
                                static_cast<uint64_t>(std::max(0.0, std::round(vf.timestamp * std::max(1.0, options.target_fps))));
                            vf.mask = options.capture_masks->composeNativeValidMask(0, src_idx, fw, fh, vf.mask);
                        }
                        if (options.auto_dynamic_mask && vf.rgb.is_valid()) {
                            vf.mask = auto_masker.processFrame(0, vf.rgb, vf.mask);
                        }

                        std::vector<Keypoint> kps;
                        DescriptorMatrix descs;
                        sift.extract(vf.rgb, kps, descs, true);

                        engine::FrameData fd;
                        fd.frame_id = (uint64_t(chunk.chunk_index) << 32) | uint64_t(local_frames);
                        fd.clip_id = static_cast<uint32_t>(chunk.clip_index);
                        fd.mono_camera_index = 0;
                        fd.timestamp = chunk.global_offset_s + vf.timestamp;
                        fd.source_local_timestamp = vf.timestamp;
                        fd.source_pts = vf.source_pts;
                        fd.source_video_path = chunk.path;
                        fd.source_image_path = vf.source_image_path;
                        fd.source_mask_path = vf.source_mask_path;
                        fd.display_rotation = vf.display_rotation;
                        fd.source_image_width = vf.source_image_width;
                        fd.source_image_height = vf.source_image_height;
                        fd.observations.reserve(kps.size());
                        fd.descriptors.reserve(kps.size() * kRootSiftDim);

                        const core::Tensor thumb_rgb =
                            vf.preview_rgb.is_valid() ? vf.preview_rgb.cpu().contiguous()
                                                      : vf.rgb.cpu().contiguous();
                        const bool has_rgb = thumb_rgb.is_valid() && thumb_rgb.ndim() == 3 &&
                                             thumb_rgb.shape()[2] == 3 &&
                                             thumb_rgb.dtype() == core::DataType::UInt8 &&
                                             thumb_rgb.shape()[0] > 0 && thumb_rgb.shape()[1] > 0;
                        const int rw = has_rgb ? int(thumb_rgb.shape()[1]) : 0;
                        const int rh = has_rgb ? int(thumb_rgb.shape()[0]) : 0;
                        const uint8_t* rptr = has_rgb ? thumb_rgb.ptr<uint8_t>() : nullptr;
                        const bool has_mask = vf.mask.is_valid() && vf.mask.device() == core::Device::CPU &&
                                              vf.mask.dtype() == core::DataType::UInt8 && vf.mask.ndim() == 2 &&
                                              vf.mask.shape()[0] > 0 && vf.mask.shape()[1] > 0;
                        const uint8_t* mptr = has_mask ? vf.mask.ptr<uint8_t>() : nullptr;
                        const int mh = has_mask ? int(vf.mask.shape()[0]) : 0;
                        const int mw = has_mask ? int(vf.mask.shape()[1]) : 0;
                        {
                            // Score sharpness on working-resolution vf.rgb (never tiny preview thumbnails
                            // where motion blur aliases away), falling back to thumb_rgb only if unavailable.
                            const core::Tensor& sharp_src =
                                (vf.rgb.is_valid() && vf.rgb.ndim() == 3 && vf.rgb.shape()[2] == 3 &&
                                 vf.rgb.dtype() == core::DataType::UInt8 &&
                                 vf.rgb.shape()[1] >= 3 && vf.rgb.shape()[0] >= 3)
                                    ? vf.rgb
                                    : thumb_rgb;
                            if (sharp_src.is_valid() && sharp_src.ndim() == 3 && sharp_src.shape()[2] == 3 &&
                                sharp_src.dtype() == core::DataType::UInt8 &&
                                sharp_src.shape()[1] >= 3 && sharp_src.shape()[0] >= 3) {
                                const core::Tensor sharp_cpu =
                                    (sharp_src.device() == core::Device::CPU && sharp_src.is_contiguous())
                                        ? sharp_src
                                        : sharp_src.cpu().contiguous();
                                const uint8_t* sptr = sharp_cpu.is_valid() ? sharp_cpu.ptr<uint8_t>() : nullptr;
                                if (sptr) {
                                    const float score = computeOpticalSharpness(
                                        sptr, int(sharp_cpu.shape()[1]), int(sharp_cpu.shape()[0]));
                                    if (std::isfinite(score) && score >= 0.0f)
                                        fd.sharpness = score;
                                }
                            }
                        }
                        const Calibration cur_cal = eng.camera().monoCalibration(0);

                        for (size_t i = 0; i < kps.size(); ++i) {
                            if (mptr && cur_cal.width > 0 && cur_cal.height > 0) {
                                const int mx = std::clamp(
                                    int(std::lround((kps[i].pt.x + 0.5) * double(mw) / double(cur_cal.width) - 0.5)),
                                    0, mw - 1);
                                const int my = std::clamp(
                                    int(std::lround((kps[i].pt.y + 0.5) * double(mh) / double(cur_cal.height) - 0.5)),
                                    0, mh - 1);
                                if (!maskSquareClear(mptr, mw, mh, mx, my, 7))
                                    continue;
                            }
                            const auto b = cur_cal.bearing({kps[i].pt.x, kps[i].pt.y});
                            if (!b || !std::isfinite(b->x) || !std::isfinite(b->y) || !std::isfinite(b->z))
                                continue;
                            engine::Observation obs;
                            obs.pixel = {kps[i].pt.x, kps[i].pt.y};
                            obs.bearing_sensor = Eigen::Vector3d(b->x, b->y, b->z).normalized();
                            obs.rig_dir = obs.bearing_sensor;
                            obs.sigma_px = 1.0f + 0.15f * float(std::clamp(kps[i].octave, 0, 8));
                            obs.angle_deg = kps[i].angle;
                            obs.octave = kps[i].octave;
                            obs.sensor = 0;
                            obs.physical_group = uint32_t(kps[i].class_id >= 0 ? kps[i].class_id : int(i));
                            obs.raw_index = uint32_t(i);
                            if (rptr && cur_cal.width > 0 && cur_cal.height > 0) {
                                const int px = std::clamp(int(kps[i].pt.x * rw / cur_cal.width), 0, rw - 1);
                                const int py = std::clamp(int(kps[i].pt.y * rh / cur_cal.height), 0, rh - 1);
                                const uint8_t* c = rptr + 3 * (size_t(py) * size_t(rw) + size_t(px));
                                obs.color = {c[0] / 255.0f, c[1] / 255.0f, c[2] / 255.0f};
                            }
                            fd.observations.push_back(obs);
                            const uint8_t* row = descs.uint8Row(i);
                            fd.descriptors.insert(fd.descriptors.end(), row, row + kRootSiftDim);
                        }
                        fd.grids[0].build(fd.observations, 0, cur_cal.width, cur_cal.height);
                        const uint64_t fid = fd.frame_id;
                        const double fts = fd.timestamp;
                        const uint32_t fclip = fd.clip_id;
                        const auto tm = eng.processFrame(fd);
                        if (tm.inserted_keyframe) {
                            if (!options.no_dense && thumb_rgb.is_valid()) {
                                worker_thumbs[idx][fid] = thumb_rgb.clone();
                            }
                            if (has_mask) {
                                worker_masks[idx][fid] = vf.mask.clone();
                            }
                            if (!options.camera_image_directory.empty() && vf.rgb.is_valid()) {
                                const auto full_rgb = vf.rgb.cpu().contiguous();
                                const auto img_path =
                                    options.camera_image_directory /
                                    std::format("clip{:02}_sub{:02}_frame_{:012}.jpg",
                                                fclip, idx, std::llround(fts * 1e6));
                                try {
                                    core::save_image_u8(img_path, full_rgb, 92);
                                    worker_img_paths[idx][fid] = img_path;
                                } catch (const std::exception& e) {
                                    LOG_WARN("Parallel submap JPEG write failed for {}: {}",
                                             core::path_to_utf8(img_path), e.what());
                                }
                            }
                        }
                        ++local_frames;
                    }
                    total_frames.fetch_add(local_frames, std::memory_order_relaxed);

                    // Stop background loop worker before moving map data out.
                    eng.stopWorkers();
                    auto smap = std::make_unique<engine::SlamMap>();
                    {
                        std::lock_guard lock(eng.map().mutex);
                        smap->moveDataFrom(std::move(eng.map()));
                    }
                    submaps[idx].submap_id = static_cast<uint32_t>(idx);
                    submaps[idx].clip_id = static_cast<uint32_t>(chunk.clip_index);
                    submaps[idx].camera = eng.camera();
                    submaps[idx].map = std::move(smap);

                    const size_t done = completed_chunks.fetch_add(1, std::memory_order_relaxed) + 1;
                    if (on_progress) {
                        on_progress(done, chunks.size(),
                                    std::format("Tracked submap {}/{} ({} frames)", done, chunks.size(), local_frames));
                    }
                } catch (...) {
                    LOG_ERROR("Parallel submap worker failed on chunk {}", idx);
                    std::lock_guard lock(err_mutex);
                    if (!first_error)
                        first_error = std::current_exception();
                }
            }
        };

        std::vector<std::jthread> threads;
        threads.reserve(workers);
        for (size_t w = 0; w < workers; ++w)
            threads.emplace_back(worker_fn);
        threads.clear(); // Join all workers cleanly.

        if (first_error)
            std::rethrow_exception(first_error);

        out.total_frames_processed = total_frames.load(std::memory_order_relaxed);
        for (size_t idx = 0; idx < chunks.size(); ++idx) {
            for (auto& [fid, thumb] : worker_thumbs[idx])
                out.keyframe_thumbnails.emplace(fid, std::move(thumb));
            for (auto& [fid, mask] : worker_masks[idx])
                out.keyframe_masks.emplace(fid, std::move(mask));
            for (auto& [fid, p] : worker_img_paths[idx])
                out.keyframe_image_paths.emplace(fid, std::move(p));
        }
        for (const auto& sm : submaps) {
            if (sm.map && sm.map->numKeyframes() > 0) {
                out.merged_camera = sm.camera;
                break;
            }
        }
        SubmapMergeOptions mopts;
        mopts.min_place_score = 0.12f;
        mopts.min_inliers = 14;
        mopts.fix_scale = false;
        mopts.run_global_ba = options.final_sparse_ba_budget_seconds > 0.0;
        mopts.global_ba_budget_seconds =
            options.final_sparse_ba_budget_seconds > 0.0 ? options.final_sparse_ba_budget_seconds : 10.0;
        out.merge_report = mergeSubmaps(*out.merged_map, out.merged_camera, submaps, mopts, stop);
        return out;
    }

    void populateSnapshotFromMergedMap(const ParallelSubmapResult& result, Snapshot& state) {
        if (!result.merged_map)
            return;
        const auto& map = *result.merged_map;
        const auto& camera = result.merged_camera;
        std::lock_guard lock(map.mutex);

        state.map_version = map.geometry_version;
        ++state.bulk_revision;
        state.frames = result.total_frames_processed;

        // Export sparse landmarks + normals + track length + parallax.
        std::vector<float> pts, cols, nrms, pars;
        std::vector<int32_t> tracks;
        std::unordered_map<uint32_t, Eigen::Vector3d> lm_positions;
        pts.reserve(map.landmarks.size() * 3);
        cols.reserve(map.landmarks.size() * 3);
        nrms.reserve(map.landmarks.size() * 3);
        pars.reserve(map.landmarks.size());
        tracks.reserve(map.landmarks.size());
        lm_positions.reserve(map.landmarks.size());
        for (const auto& [id, lm] : map.landmarks) {
            if (!lm || lm->erased || !lm->position.allFinite())
                continue;
            lm_positions[id] = lm->position;
            pts.push_back(float(lm->position.x()));
            pts.push_back(float(lm->position.y()));
            pts.push_back(float(lm->position.z()));
            cols.push_back(lm->color[0]);
            cols.push_back(lm->color[1]);
            cols.push_back(lm->color[2]);
            if (lm->mean_normal.allFinite() && lm->mean_normal.squaredNorm() > 1e-8) {
                const Eigen::Vector3d out_n = (-lm->mean_normal).normalized();
                nrms.push_back(float(out_n.x()));
                nrms.push_back(float(out_n.y()));
                nrms.push_back(float(out_n.z()));
            } else {
                nrms.push_back(0.0f);
                nrms.push_back(0.0f);
                nrms.push_back(0.0f);
            }
            tracks.push_back(int32_t(std::min<size_t>(lm->observations.size(), size_t(INT32_MAX))));
            pars.push_back(lm->max_parallax_deg);
        }
        state.map_points = pts.size() / 3;
        state.points = core::Tensor::empty({state.map_points, 3}, core::Device::CPU);
        state.colors = core::Tensor::empty({state.map_points, 3}, core::Device::CPU);
        state.point_normals = core::Tensor::empty({state.map_points, 3}, core::Device::CPU);
        state.point_track_lengths = core::Tensor::empty({state.map_points}, core::Device::CPU, core::DataType::Int32);
        state.point_parallax_deg = core::Tensor::empty({state.map_points}, core::Device::CPU);
        if (!pts.empty()) {
            std::copy(pts.begin(), pts.end(), state.points.ptr<float>());
            std::copy(cols.begin(), cols.end(), state.colors.ptr<float>());
            std::copy(nrms.begin(), nrms.end(), state.point_normals.ptr<float>());
            std::copy(tracks.begin(), tracks.end(), state.point_track_lengths.ptr<int32_t>());
            std::copy(pars.begin(), pars.end(), state.point_parallax_deg.ptr<float>());
        }

        // Export keyframes + depth anchors + persisted image paths/thumbnails.
        const bool heterogeneous_mono = !camera.isRig() && camera.monoCameraCount() > 1;
        state.cameras.clear();
        state.cameras.reserve(map.keyframe_order.size());
        for (const uint32_t kid : map.keyframe_order) {
            const auto kf = map.getKeyframe(kid);
            if (!kf)
                continue;
            auto c = makeCameraSampleFromSE3(kf->pose_cw, kf->timestamp, kf->id);
            c.is_slam_keyframe = true;
            c.source_video_index = kf->clip_id;
            c.source_video_path = kf->source_video_path;
            c.source_image_path = kf->source_image_path;
            c.source_mask_path = kf->source_mask_path;
            c.source_local_timestamp = kf->source_local_timestamp;
            c.source_display_rotation = kf->display_rotation;
            c.source_image_width = kf->source_image_width;
            c.source_image_height = kf->source_image_height;
            c.source_pts = kf->source_pts;
            c.sharpness = kf->sharpness;
            c.spanning_root_id = kf->spanning_root;
            c.map_version = state.map_version;
            c.depth_image_quarter_turns = mogeQuarterTurnsForDisplayRotation(
                kf->display_rotation >= 0 ? kf->display_rotation : state.display_rotation);
            if (heterogeneous_mono) {
                const Calibration& cal = camera.monoCalibration(kf->mono_camera_index);
                c.image_width = cal.width;
                c.image_height = cal.height;
                c.fx = cal.fx;
                c.fy = cal.fy;
                c.cx = cal.cx;
                c.cy = cal.cy;
                const int col_w = kf->source_image_width > 0 ? kf->source_image_width : cal.width;
                const int col_h = kf->source_image_height > 0 ? kf->source_image_height : cal.height;
                const double sx = cal.width > 0 ? double(col_w) / double(cal.width) : 1.0;
                const double sy = cal.height > 0 ? double(col_h) / double(cal.height) : 1.0;
                c.colmap_width = col_w;
                c.colmap_height = col_h;
                if (cal.model == Calibration::Model::Fisheye) {
                    c.colmap_model_id = 5;
                    c.colmap_params = {cal.fx * sx, cal.fy * sy, (cal.cx + 0.5) * sx, (cal.cy + 0.5) * sy,
                                       cal.k[0], cal.k[1], cal.k[2], cal.k[3]};
                } else if (cal.model == Calibration::Model::RadialTangential) {
                    if (std::abs(cal.k[2]) > 1e-12) {
                        c.colmap_model_id = 6;
                        c.colmap_params = {cal.fx * sx, cal.fy * sy, (cal.cx + 0.5) * sx, (cal.cy + 0.5) * sy,
                                           cal.k[0], cal.k[1], cal.p1, cal.p2, cal.k[2], 0.0, 0.0, 0.0};
                    } else {
                        c.colmap_model_id = 4;
                        c.colmap_params = {cal.fx * sx, cal.fy * sy, (cal.cx + 0.5) * sx, (cal.cy + 0.5) * sy,
                                           cal.k[0], cal.k[1], cal.p1, cal.p2};
                    }
                } else {
                    c.colmap_model_id = 1;
                    c.colmap_params = {cal.fx * sx, cal.fy * sy, (cal.cx + 0.5) * sx, (cal.cy + 0.5) * sy};
                }
            }
            if (const auto pit = result.keyframe_image_paths.find(kf->frame_id); pit != result.keyframe_image_paths.end()) {
                c.image_path = pit->second;
            }
            if (const auto mit = result.keyframe_masks.find(kf->frame_id); mit != result.keyframe_masks.end()) {
                c.depth_valid_mask = mit->second;
            }
            if (const auto tit = result.keyframe_thumbnails.find(kf->frame_id); tit != result.keyframe_thumbnails.end()) {
                c.image_rgb = tit->second;
                if (c.image_width == 0 && tit->second.is_valid() && tit->second.ndim() >= 2) {
                    c.image_height = int(tit->second.shape()[0]);
                    c.image_width = int(tit->second.shape()[1]);
                }
            }

            std::vector<float> anchors;
            auto measured = std::make_shared<DepthAnchorObservations>();
            anchors.reserve(kf->observations.size() * 3);
            for (size_t i = 0; i < kf->landmark_ids.size(); ++i) {
                const uint32_t lm_id = kf->landmark_ids[i];
                if (lm_id == 0)
                    continue;
                const auto lmit = lm_positions.find(lm_id);
                if (lmit == lm_positions.end())
                    continue;
                const Eigen::Vector3d pc = kf->pose_cw * lmit->second;
                if (!pc.allFinite() || pc.z() <= 1e-4)
                    continue;
                anchors.push_back(float(pc.x()));
                anchors.push_back(float(pc.y()));
                anchors.push_back(float(pc.z()));
                measured->landmark_ids.push_back(lm_id);
                measured->keypoint_indices.push_back(uint32_t(i));
                measured->observation_ids.push_back(((uint64_t(kf->id) << 32) | uint32_t(i)) + 1);
                measured->physical_observation_ids.push_back(
                    ((uint64_t(kf->id) << 32) | kf->observations[i].physical_group) + 1);
                const auto& b = kf->observations[i].bearing_sensor;
                measured->observed_bearings.push_back({b.x(), b.y(), b.z()});
            }
            const size_t count = anchors.size() / 3;
            c.depth_anchors = core::Tensor::from_vector(anchors, {count, 3}, core::Device::CPU);
            c.depth_observations = std::move(measured);
            state.cameras.push_back(std::move(c));
        }
        state.keyframes = state.cameras.size();

        // Export trajectory with resolved poses and per-camera intrinsics.
        state.trajectory.clear();
        state.trajectory.reserve(map.trajectory.size());
        const auto resolved_poses = map.resolveTrajectoryPoses();
        uint32_t prev_clip = UINT32_MAX;
        bool pending_segment_break = false;
        for (size_t ti = 0; ti < map.trajectory.size(); ++ti) {
            const auto& rec = map.trajectory[ti];
            if (rec.pruned) {
                pending_segment_break = pending_segment_break || rec.starts_segment;
                continue;
            }
            auto c = makeCameraSampleFromSE3(resolved_poses[ti], rec.timestamp, uint32_t(rec.frame_id & 0xFFFFFFFFULL));
            c.source_video_index = rec.clip_id;
            c.source_local_timestamp = rec.source_local_timestamp;
            c.source_pts = rec.source_pts;
            c.source_image_width = rec.source_image_width;
            c.source_image_height = rec.source_image_height;
            c.source_display_rotation = rec.display_rotation;
            c.sharpness = rec.sharpness;
            c.source_image_path = rec.source_image_path;
            c.source_mask_path = rec.source_mask_path;
            c.starts_segment = pending_segment_break || rec.starts_segment || (prev_clip != rec.clip_id);
            pending_segment_break = false;
            if (heterogeneous_mono) {
                const Calibration& cal = camera.monoCalibration(rec.mono_camera_index);
                c.image_width = cal.width;
                c.image_height = cal.height;
                c.fx = cal.fx;
                c.fy = cal.fy;
                c.cx = cal.cx;
                c.cy = cal.cy;
                const int col_w = rec.source_image_width > 0 ? rec.source_image_width : cal.width;
                const int col_h = rec.source_image_height > 0 ? rec.source_image_height : cal.height;
                const double sx = cal.width > 0 ? double(col_w) / double(cal.width) : 1.0;
                const double sy = cal.height > 0 ? double(col_h) / double(cal.height) : 1.0;
                c.colmap_width = col_w;
                c.colmap_height = col_h;
                if (cal.model == Calibration::Model::Fisheye) {
                    c.colmap_model_id = 5;
                    c.colmap_params = {cal.fx * sx, cal.fy * sy, (cal.cx + 0.5) * sx, (cal.cy + 0.5) * sy,
                                       cal.k[0], cal.k[1], cal.k[2], cal.k[3]};
                } else if (cal.model == Calibration::Model::RadialTangential) {
                    if (std::abs(cal.k[2]) > 1e-12) {
                        c.colmap_model_id = 6;
                        c.colmap_params = {cal.fx * sx, cal.fy * sy, (cal.cx + 0.5) * sx, (cal.cy + 0.5) * sy,
                                           cal.k[0], cal.k[1], cal.p1, cal.p2, cal.k[2], 0.0, 0.0, 0.0};
                    } else {
                        c.colmap_model_id = 4;
                        c.colmap_params = {cal.fx * sx, cal.fy * sy, (cal.cx + 0.5) * sx, (cal.cy + 0.5) * sy,
                                           cal.k[0], cal.k[1], cal.p1, cal.p2};
                    }
                } else {
                    c.colmap_model_id = 1;
                    c.colmap_params = {cal.fx * sx, cal.fy * sy, (cal.cx + 0.5) * sx, (cal.cy + 0.5) * sy};
                }
            }
            prev_clip = rec.clip_id;
            state.trajectory.push_back(std::move(c));
        }

        // Compute post-merge median reprojection error across active landmark observations.
        state.rmse = 0.0;
        state.reprojection_median_px = 0.0;
        state.image_rmse = 0.0;
        {
            std::vector<double> reproj_errs;
            reproj_errs.reserve(map.landmarks.size() * 3);
            for (const auto& [lid, lm] : map.landmarks) {
                (void)lid;
                if (!lm || lm->erased || !lm->position.allFinite())
                    continue;
                for (const auto& [okf_id, oidx] : lm->observations) {
                    const auto okf = map.getKeyframe(okf_id);
                    if (!okf || okf->erased || oidx >= okf->observations.size())
                        continue;
                    const auto& obs = okf->observations[oidx];
                    const unsigned sensor =
                        camera.isRig() ? unsigned(obs.sensor) : unsigned(okf->mono_camera_index);
                    Eigen::Vector2d uv;
                    if (camera.projectRig(sensor, okf->pose_cw * lm->position, uv, false)) {
                        const double e = (uv - obs.pixel).norm();
                        if (std::isfinite(e) && e < 50.0)
                            reproj_errs.push_back(e);
                    }
                }
            }
            if (!reproj_errs.empty()) {
                const size_t mid = reproj_errs.size() / 2;
                std::nth_element(reproj_errs.begin(), reproj_errs.begin() + mid, reproj_errs.end());
                state.rmse = reproj_errs[mid];
                state.reprojection_median_px = state.rmse;
                state.image_rmse = state.rmse;
            }
        }

        // Export provenance links.
        state.observation_links.clear();
        state.observation_links.reserve(map.provenance.size());
        for (const auto& rec : map.provenance) {
            ObservationLink link;
            link.observation_id = rec.observation_id;
            link.track_id = rec.chain_id;
            link.chain_id_a = rec.chain_id;
            link.chain_id_b = rec.chain_id;
            link.keyframe_a = rec.kf_a;
            link.keyframe_b = rec.kf_b;
            link.keypoint_a = rec.obs_a;
            link.keypoint_b = rec.obs_b;
            link.origin = rec.origin == engine::LinkOrigin::Loop            ? ObservationOrigin::Loop
                          : rec.origin == engine::LinkOrigin::LocalGeometry ? ObservationOrigin::LocalGeometry
                                                                            : ObservationOrigin::Sequential;
            link.image_sigma_px = 0.5f * (rec.sigma_a + rec.sigma_b);
            link.empirical_weight = 1.0f / std::max(1.0f, link.image_sigma_px);
            state.observation_links.push_back(link);
        }

        if (!camera.isRig() && camera.monoCameraCount() > 0) {
            const Calibration& cal0 = camera.monoCalibration(0);
            state.image_width = cal0.width;
            state.image_height = cal0.height;
            state.fx = cal0.fx;
            state.fy = cal0.fy;
            state.cx = cal0.cx;
            state.cy = cal0.cy;
            state.fisheye = cal0.model == Calibration::Model::Fisheye;
            state.radial_distortion = cal0.k;
            state.tangential_distortion = {cal0.p1, cal0.p2};
            state.lens_count = 1;
        }
        state.tracked_frames = state.trajectory.size();
        const auto visual_grav = estimateVisualGravityFromPoses(
            state.trajectorySamples(), nullptr, 0, state.display_rotation);
        if (visual_grav.available) {
            state.gravity_alignment = visual_grav;
        }
        state.state = "Tracking";
    }

} // namespace lfs::slam
