/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */
#include <atomic>
#include <chrono>
#include <core/crash_handler.hpp>
#include <core/native_fs.hpp>
#include <core/path_utils.hpp>
#include <csignal>
#include <fstream>
#include <iostream>
#include <nlohmann/json.hpp>
#include <slam/session.hpp>
#include <spdlog/cfg/env.h>
#include <stdexcept>
#include <string>
#include <thread>

static_assert(std::atomic<int>::is_always_lock_free);
static std::atomic<int> interruption_signal{0};
static void interrupt_handler(int signal) {
    int expected = 0;
    interruption_signal.compare_exchange_strong(expected, signal, std::memory_order_relaxed);
}

static int run_cli(int argc, char** argv) {
    spdlog::cfg::load_env_levels();
    using namespace lfs::slam;
    if (argc >= 3 && std::string_view(argv[1]) == "--inspect-recording") {
        try {
            if (argc > 4)
                throw std::invalid_argument("Usage: lfs_slam_cli --inspect-recording VIDEO [auto|dji|insta360]");
            std::cout << inspectRecordingMetadata(lfs::core::utf8_to_path(argv[2]),
                                                  cameraVendorFromString(argc == 4 ? argv[3] : "auto"))
                      << '\n';
            return 0;
        } catch (const std::exception& error) {
            std::cerr << error.what() << '\n';
            return 1;
        }
    }
    if (argc < 2) {
        std::cerr << "Usage: lfs_slam_cli VIDEO_OR_CAPTURE_DIR [options]\n"
                     "  Accepts video files, image directories, or Tersus MVP-S1 MCAP captures/folders.\n"
                     "Options:\n"
                     "  --calibration PATH          Camera calibration JSON\n"
                     "  --width N                   Processing width (default: 1920)\n"
                     "  --fps FPS                   Target frame rate (default: 30)\n"
                     "  --decoder auto|software|nvdec\n"
                     "  --camera-vendor auto|dji|insta360\n"
                     "  --depth-method auto|learned|none\n"
                     "  --no-dense                  Tracking and sparse map only\n"
                     "  --depth-weights PATH        MoGe-3 .lfw weights path\n"
                     "  --depth-tokens N            MoGe patch-token budget\n"
                     "  --surface-policy complete|balanced|clean\n"
                     "  --surface-consolidation on|off\n"
                     "  --gravity-leveling on|off\n"
                     "  --max-frames N              Optional frame limit\n"
                     "  --start-time SECONDS        Start timestamp offset\n"
                     "  --colmap-output DIR         Export COLMAP binary dataset\n"
                     "  --report PATH               Write JSON summary report\n";
        return 2;
    }
    try {
        Options options;
        options.video = lfs::core::utf8_to_path(argv[1]);
        options.realtime = false;
        std::filesystem::path colmap_output;
        std::filesystem::path report_output;

        for (int i = 2; i < argc; ++i) {
            const std::string arg = argv[i];
            const auto value = [&]() -> std::string {
                if (i + 1 >= argc)
                    throw std::invalid_argument("Missing value for " + arg);
                return argv[++i];
            };
            if (arg == "--calibration")
                options.calibration = lfs::core::utf8_to_path(value());
            else if (arg == "--width")
                options.processing_width = std::stoi(value());
            else if (arg == "--fps")
                options.target_fps = std::stod(value());
            else if (arg == "--decoder")
                options.decoder = value();
            else if (arg == "--camera-vendor")
                options.camera_vendor = cameraVendorFromString(value());
            else if (arg == "--depth-method")
                options.depth_method = depthMethodFromString(value());
            else if (arg == "--no-dense")
                options.no_dense = true;
            else if (arg == "--depth-weights")
                options.depth_weights = lfs::core::utf8_to_path(value());
            else if (arg == "--depth-tokens")
                options.depth_tokens = std::stoi(value());
            else if (arg == "--surface-policy")
                options.surface_policy = value();
            else if (arg == "--surface-consolidation")
                options.surface_consolidation = surfaceConsolidationModeFromString(value());
            else if (arg == "--gravity-leveling")
                options.gravity_leveling = value() != "off";
            else if (arg == "--max-frames")
                options.maximum_frames = std::stoull(value());
            else if (arg == "--start-time")
                options.start_timestamp = std::stod(value());
            else if (arg == "--colmap-output")
                colmap_output = lfs::core::utf8_to_path(value());
            else if (arg == "--report")
                report_output = lfs::core::utf8_to_path(value());
            else
                throw std::invalid_argument("Unknown option: " + arg);
        }

        if (!colmap_output.empty())
            options.save_camera_images = true;
        applyTrackingSessionOptions(options);
        applyTrackingBudget(options);

        std::signal(SIGINT, interrupt_handler);
        std::signal(SIGTERM, interrupt_handler);

        Session session;
        const auto began = std::chrono::steady_clock::now();
        session.start(options);
        std::shared_ptr<const Snapshot> snapshot;
        while (true) {
            if (const int sig = interruption_signal.exchange(0, std::memory_order_relaxed)) {
                if (!session.interruptFinalDrain(sig)) {
                    session.stop();
                    break;
                }
            }
            snapshot = session.snapshot();
            if (!snapshot->running && (snapshot->frames > 0 || !snapshot->error.empty() || snapshot->state != "Idle"))
                break;
            std::this_thread::sleep_for(std::chrono::milliseconds(20));
        }
        session.stop();
        snapshot = session.snapshot();
        const double wall_seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - began).count();

        if (!colmap_output.empty() && snapshot->error.empty() && snapshot->state != "Stopped")
            session.exportColmap(colmap_output);

        const nlohmann::json summary = {
            {"state", snapshot->state},
            {"error", snapshot->error},
            {"frames", snapshot->frames},
            {"tracked_frames", snapshot->tracked_frames},
            {"lost_frames", snapshot->lost_frames},
            {"keyframes", snapshot->keyframes},
            {"map_points", snapshot->map_points},
            {"depth_points", snapshot->depth_point_count},
            {"depth_views", snapshot->depth_views},
            {"loop_closures", snapshot->loop_closures},
            {"rmse", snapshot->rmse},
            {"image_rmse", snapshot->image_rmse},
            {"final_ba_status", snapshot->final_ba_status},
            {"message", snapshot->message},
            {"wall_seconds", wall_seconds},
        };
        if (!report_output.empty()) {
            if (!report_output.parent_path().empty())
                lfs::core::native_fs::create_directories(report_output.parent_path());
            std::ofstream file(lfs::core::native_fs::native_path(report_output));
            file << summary.dump(2) << '\n';
        }
        std::cout << summary.dump(2) << '\n';
        return snapshot->error.empty() ? 0 : 1;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}

int main(int argc, char** argv) {
    lfs::core::install_crash_handlers();
    return run_cli(argc, argv);
}
