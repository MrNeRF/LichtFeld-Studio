/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "tensor_sift.hpp"
#include "video.hpp"

#include <atomic>
#include <mutex>
#include <slam/session.hpp>
#include <stdexcept>

#if defined(_WIN32)
#include <windows.h>
#elif defined(__linux__)
#include <pthread.h>
#include <sched.h>
#endif

namespace lfs::slam {
    namespace {
        std::atomic<bool> g_video_worker_affinity{false};

        void pin_calling_thread(int cpu_begin, int cpu_end) {
#if defined(_WIN32)
            DWORD_PTR process_mask = 0;
            DWORD_PTR system_mask = 0;
            if (!GetProcessAffinityMask(GetCurrentProcess(), &process_mask, &system_mask))
                return;
            DWORD_PTR requested_mask = 0;
            for (int cpu = cpu_begin; cpu < cpu_end && cpu < static_cast<int>(sizeof(DWORD_PTR) * 8); ++cpu)
                requested_mask |= DWORD_PTR{1} << cpu;
            requested_mask &= process_mask;
            if (requested_mask != 0)
                SetThreadAffinityMask(GetCurrentThread(), requested_mask);
#elif defined(__linux__)
            cpu_set_t set;
            CPU_ZERO(&set);
            for (int cpu = cpu_begin; cpu < cpu_end; ++cpu)
                CPU_SET(cpu, &set);
            pthread_setaffinity_np(pthread_self(), sizeof(set), &set);
#else
            (void)cpu_begin;
            (void)cpu_end;
#endif
        }
    } // namespace

    void setVideoWorkerAffinity(bool enabled) { g_video_worker_affinity.store(enabled, std::memory_order_relaxed); }
    bool videoWorkerAffinityEnabled() { return g_video_worker_affinity.load(std::memory_order_relaxed); }
    void pinVideoWorkerIfConfigured() {
        if (!g_video_worker_affinity.load(std::memory_order_relaxed))
            return;
        thread_local bool pinned = false;
        if (pinned)
            return;
        // First four P-cores (SMT pairs 0-7) on this 13900KF.
        pin_calling_thread(0, 8);
        pinned = true;
    }
    void pinTrackerThreadIfConfigured() {
        if (!g_video_worker_affinity.load(std::memory_order_relaxed))
            return;
        thread_local bool pinned = false;
        if (pinned)
            return;
        // Remaining four P-cores (SMT pairs 8-15). Mapping keeps the E-cores.
        pin_calling_thread(8, 16);
        pinned = true;
    }

    namespace {
        std::mutex extract_config_mutex;
        TrackingExtractConfig g_extract_config;
    } // namespace

    void setTrackingExtractConfig(const TrackingExtractConfig& config) {
        std::lock_guard lock(extract_config_mutex);
        g_extract_config = config;
    }

    void applyTrackingExtractOptions(int feature_extract_width, int sift_octaves, int sift_filter_max_extrema,
                                     bool sift_pipeline_overlap, bool tracker_cpu_affinity) {
        TrackingExtractConfig config;
        config.feature_extract_width = feature_extract_width;
        config.sift_octaves = sift_octaves;
        config.sift_filter_max_extrema = sift_filter_max_extrema;
        config.sift_pipeline_overlap = sift_pipeline_overlap;
        config.tracker_cpu_affinity = tracker_cpu_affinity;
        setTrackingExtractConfig(config);
    }

    TrackingExtractConfig trackingExtractConfig() {
        std::lock_guard lock(extract_config_mutex);
        return g_extract_config;
    }

    void applyTrackingBudget(const Options& options) {
        if (options.feature_extract_width < 0 ||
            (options.feature_extract_width > 0 &&
             (options.feature_extract_width < 640 || options.feature_extract_width > options.processing_width)))
            throw std::invalid_argument("feature_extract_width must be 0 or in [640, processing width]");
        if (options.sift_octaves < 1 || options.sift_octaves > 6)
            throw std::invalid_argument("sift_octaves must be between 1 and 6");
        if (options.sift_filter_max_extrema < 500 || options.sift_filter_max_extrema > 10000)
            throw std::invalid_argument("sift_filter_max_extrema must be between 500 and 10000");
        applyTrackingExtractOptions(options.feature_extract_width, options.sift_octaves,
                                    options.sift_filter_max_extrema, options.sift_pipeline_overlap,
                                    options.tracker_cpu_affinity);
        setVideoWorkerAffinity(options.tracker_cpu_affinity);
    }

    void applyTrackingSessionOptions(Options& options) {
        if (options.depth_method == DepthMethod::None)
            options.no_dense = true;
        if (options.no_dense) {
            options.depth_method = DepthMethod::None;
            options.depth_weights.clear();
            options.progressive_depth = false;
        }
        if (options.no_dense && !options.save_camera_images)
            options.camera_image_directory.clear();
        applyTrackingBudget(options);
    }
} // namespace lfs::slam
