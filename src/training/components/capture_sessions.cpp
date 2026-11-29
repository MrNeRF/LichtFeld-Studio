/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "capture_sessions.hpp"
#include "core/assert.hpp"
#include "core/camera_views.hpp"
#include "core/path_utils.hpp"

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <format>
#include <fstream>
#include <limits>
#include <map>
#include <thread>

namespace lfs::training {
    namespace {
        struct Tally {
            int training = 0;
            int held_out = 0;
            double loss_sum = 0.0;
            int losses = 0;
        };

        std::optional<double> median(std::vector<double> values) {
            if (values.empty())
                return std::nullopt;
            std::ranges::sort(values);
            const size_t middle = values.size() / 2;
            return values.size() % 2 ? values[middle] : (values[middle - 1] + values[middle]) / 2.0;
        }

        lfs::Error session_error(const lfs::ErrorCode code, std::string message, const lfs::core::SourceSite site) {
            return lfs::make_error(lfs::ErrorInit{
                .code = code,
                .domain = lfs::ErrorDomain::Training,
                .user_message = message,
                .detail = std::move(message),
                .detection = site,
            });
        }
    } // namespace

    lfs::core::PhotoExif read_photograph_exif(const lfs::core::Camera& camera, const std::filesystem::path& data_path) {
        const auto name = camera.is_undistort_prepared() && lfs::core::is_view(camera.undistort_params())
                              ? lfs::core::photograph_image_name(camera.image_name())
                              : camera.image_name();
        return lfs::core::photo_exif_for_training_image(camera.image_path(), data_path, lfs::core::utf8_to_path(name));
    }

    std::vector<lfs::core::PhotoExif> read_photograph_exif(const std::span<const std::shared_ptr<lfs::core::Camera>> cameras,
                                                           const std::filesystem::path& data_path) {
        std::vector<lfs::core::PhotoExif> exif(cameras.size());
        if (cameras.empty())
            return exif;
        std::atomic<size_t> next = 0;
        const auto read = [&] {
            for (size_t i = next++; i < cameras.size(); i = next++)
                exif[i] = read_photograph_exif(*cameras[i], data_path);
        };
        {
            const size_t helpers = std::min<size_t>(std::max(1u, std::thread::hardware_concurrency()), cameras.size()) - 1;
            std::vector<std::jthread> threads;
            threads.reserve(helpers);
            for (size_t t = 0; t < helpers; ++t)
                threads.emplace_back(read);
            read();
        }
        return exif;
    }

    std::string format_capture_day(const std::chrono::local_days day) {
        const std::chrono::year_month_day date{std::chrono::sys_days{day.time_since_epoch()}};
        return std::format("{:04}-{:02}-{:02}", static_cast<int>(date.year()), static_cast<unsigned>(date.month()),
                           static_cast<unsigned>(date.day()));
    }

    std::optional<std::chrono::local_days> capture_day(const lfs::core::PhotoExif& exif) {
        if (!exif.capture_time)
            return std::nullopt;
        return std::chrono::floor<std::chrono::days>(*exif.capture_time);
    }

    std::vector<CaptureSession> rank_capture_sessions(const std::span<const SessionImage> images) {
        std::map<std::chrono::local_days, Tally> tallies;
        for (const auto& image : images) {
            auto& tally = tallies[image.day];
            if (!image.training) {
                ++tally.held_out;
                continue;
            }
            ++tally.training;
            if (image.latest_loss) {
                tally.loss_sum += *image.latest_loss;
                ++tally.losses;
            }
        }

        std::vector<CaptureSession> sessions;
        std::vector<double> means;
        for (const auto& [day, tally] : tallies) {
            auto& session = sessions.emplace_back(CaptureSession{
                .day = day,
                .training_images = tally.training,
                .held_out_images = tally.held_out,
            });
            if (tally.losses > 0) {
                session.mean_loss = tally.loss_sum / tally.losses;
                means.push_back(*session.mean_loss);
            }
        }
        if (const auto middle = median(std::move(means)); middle && *middle > 0.0)
            for (auto& session : sessions)
                if (session.mean_loss)
                    session.need = *session.mean_loss / *middle;

        std::ranges::stable_sort(sessions, [](const CaptureSession& a, const CaptureSession& b) {
            if (a.need.has_value() != b.need.has_value())
                return a.need.has_value();
            return a.need && *a.need > *b.need;
        });
        return sessions;
    }

    lfs::Status write_capture_sessions(const std::filesystem::path& path, const std::span<const CaptureSession> sessions) {
        for (size_t i = 0; i < sessions.size(); ++i) {
            LFS_ASSERT_MSG(sessions[i].training_images + sessions[i].held_out_images > 0, "a session has images");
            for (size_t j = 0; j < i; ++j)
                LFS_ASSERT_MSG(sessions[j].day != sessions[i].day, "one session per day");
            if (i > 0 && sessions[i].need)
                LFS_ASSERT_MSG(sessions[i - 1].need && *sessions[i - 1].need >= *sessions[i].need,
                               "sessions come neediest first");
        }
        if (sessions.size() < 2)
            return {};
        std::ofstream out;
        if (!lfs::core::open_file_for_write(path, std::ios::out | std::ios::binary, out))
            return lfs::Status::failure(session_error(lfs::ErrorCode::PermissionDenied,
                                                      std::format("cannot write '{}'", lfs::core::path_to_utf8(path)),
                                                      LFS_SOURCE_SITE_CURRENT()));
        out << "day\ttraining_images\theld_out_images\tmean_loss\tneed\n";
        const auto fixed = [](const std::optional<double>& value, const int digits) {
            return value ? std::format("{:.{}f}", *value, digits) : std::string();
        };
        for (const auto& session : sessions)
            out << std::format("{}\t{}\t{}\t{}\t{}\n", format_capture_day(session.day), session.training_images,
                               session.held_out_images, fixed(session.mean_loss, 6), fixed(session.need, 4));
        out.close();
        if (!out)
            return lfs::Status::failure(session_error(lfs::ErrorCode::DataLoss,
                                                      std::format("writing '{}' failed", lfs::core::path_to_utf8(path)),
                                                      LFS_SOURCE_SITE_CURRENT()));
        return {};
    }

    std::vector<SessionRefit> plan_session_refits(const std::span<const CaptureSession> sessions,
                                                  const int visits_per_training_image) {
        LFS_ASSERT_MSG(visits_per_training_image > 0, "a refit visits each training image");
        std::vector<SessionRefit> refits;
        if (sessions.size() < 2)
            return refits;
        for (const auto& session : sessions) {
            if (session.training_images == 0 || session.held_out_images < kSessionGateViews)
                continue;
            const int64_t steps = int64_t{visits_per_training_image} * session.training_images;
            LFS_ASSERT_MSG(steps <= std::numeric_limits<int>::max(), "a day's refit steps fit an int");
            refits.push_back(
                {.day = session.day, .steps = static_cast<int>(steps), .held_out_images = session.held_out_images});
        }
        return refits;
    }
} // namespace lfs::training
