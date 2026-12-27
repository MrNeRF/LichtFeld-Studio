/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */
#pragma once

#include <condition_variable>
#include <core/image_io.hpp>
#include <core/logger.hpp>
#include <core/path_utils.hpp>
#include <cstdint>
#include <deque>
#include <exception>
#include <filesystem>
#include <functional>
#include <mutex>
#include <stop_token>
#include <thread>
#include <utility>
#include <vector>

namespace lfs::slam {

    struct BoundedImageWriter {
        struct Job {
            std::filesystem::path path;
            core::Tensor rgb;
            std::vector<uint8_t> exif_app1;
        };

        mutable std::mutex mutex;
        std::condition_variable cv;
        std::deque<Job> queue;
        std::exception_ptr first_error;
        bool stop = false;
        const size_t capacity;
        const int quality;
        size_t active = 0;
        std::vector<std::jthread> workers;
        std::stop_callback<std::function<void()>> on_stop;

        explicit BoundedImageWriter(size_t num_workers = 4, size_t max_in_flight = 8, int q = 95,
                                    std::stop_token token = {})
            : capacity(max_in_flight), quality(q), on_stop(token, [this] { cancel(); }) {
            workers.reserve(num_workers);
            try {
                for (size_t i = 0; i < num_workers; ++i)
                    workers.emplace_back([this] { run(); });
            } catch (...) {
                finish();
                throw;
            }
        }

        ~BoundedImageWriter() { finish(); }

        void push(std::filesystem::path path, core::Tensor rgb, std::vector<uint8_t> exif_app1 = {}) {
            std::unique_lock lock(mutex);
            // An encoder holds its RGB buffer until the write completes.
            cv.wait(lock, [&] { return stop || first_error || queue.size() + active < capacity; });
            if (first_error)
                std::rethrow_exception(first_error);
            if (stop)
                return;
            queue.push_back({std::move(path), std::move(rgb), std::move(exif_app1)});
            lock.unlock();
            cv.notify_all();
        }

        void cancel() {
            {
                std::lock_guard lock(mutex);
                stop = true;
                queue.clear();
            }
            cv.notify_all();
        }

        void finish() {
            {
                std::lock_guard lock(mutex);
                stop = true;
            }
            cv.notify_all();
            workers.clear();
        }

        void rethrowIfError() const {
            std::lock_guard lock(mutex);
            if (first_error)
                std::rethrow_exception(first_error);
        }

        void run() {
            for (;;) {
                Job job;
                {
                    std::unique_lock lock(mutex);
                    cv.wait(lock, [&] { return stop || first_error || !queue.empty(); });
                    if (first_error || queue.empty())
                        break;
                    job = std::move(queue.front());
                    queue.pop_front();
                    ++active;
                }
                try {
                    core::save_image_u8(job.path, std::move(job.rgb), quality, {}, job.exif_app1);
                } catch (const std::exception& e) {
                    LOG_ERROR("Failed to write native image '{}': {}",
                              core::path_to_utf8(job.path), e.what());
                    std::lock_guard lock(mutex);
                    if (!first_error) {
                        first_error = std::current_exception();
                        queue.clear();
                    }
                }
                {
                    std::lock_guard lock(mutex);
                    --active;
                }
                cv.notify_all();
            }
        }
    };

} // namespace lfs::slam
