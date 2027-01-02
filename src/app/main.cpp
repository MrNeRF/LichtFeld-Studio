/* SPDX-FileCopyrightText: 2025 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "app/application.hpp"
#include "app/batch_trainer.hpp"
#include "app/compare.hpp"
#include "app/converter.hpp"
#include "app/licht_command.hpp"
#include "app/ptx_precompile.hpp"
#include "core/abi.hpp"
#include "core/argument_parser.hpp"
#include "core/crash_handler.hpp"
#include "core/cuda_error.hpp"
#include "core/environment.hpp"
#include "core/executable_path.hpp"
#include "core/image_loader.hpp"
#include "core/logger.hpp"
#include "core/parameters.hpp"
#include "core/path_utils.hpp"
#include "core/session_breadcrumb.hpp"
#include "core/user_paths.hpp"
#include "diagnostics/vram_profiler.hpp"
#include "git_version.h"
#include "io/cache_image_loader.hpp"
#include "io/video/ffmpeg_logging.hpp"
#include "io/video/video_color.hpp"
#include "lfs_core_abi_stamp.h"
#include "preprocessing/preprocess.hpp"
#include "preprocessing/video_mask_command.hpp"
#include "python/plugin_runner.hpp"
#include "python/runner.hpp"

#include <cstdio>
#include <cstdlib>
#include <cuda_runtime.h>
#include <filesystem>
#include <print>
#include <string>
#include <vector>

#ifdef __GLIBC__
#include <malloc.h>
#endif

namespace {
    // Apply CUDA driver-level VRAM-reduction knobs BEFORE the primary context exists.
    // Setting these after cudaFree(nullptr) is too late — the driver has already
    // committed defaults (1 KiB/thread stack reserve × SMs × max-threads = ~192 MiB on
    // a 4090; eager module loading uploads all kernel cubins on first ctx-init).
    void applyCudaContextTuning() {
#ifdef _WIN32
        _putenv_s("CUDA_MODULE_LOADING", "LAZY");
#else
        setenv("CUDA_MODULE_LOADING", "LAZY", /*overwrite=*/0);
#endif
    }

    void publishResolvedUserPaths() {
        // Publish canonical paths for Python plugins; native code calls UserPaths directly.
        const auto paths = lfs::core::UserPaths::resolve();
        if (!paths)
            return;
        const auto publish = [](const char* const name,
                                const std::filesystem::path& path) {
            const auto value = lfs::core::path_to_utf8(path);
            (void)lfs::core::environment::set_value(name, value);
        };
        publish("LFS_RESOLVED_CONFIG_DIR", paths->configDir());
        publish("LFS_RESOLVED_DATA_DIR", paths->dataDir());
        publish("LFS_RESOLVED_CACHE_DIR", paths->cacheDir());
        publish("LFS_RESOLVED_LOG_DIR", paths->logDir());
        publish("LFS_RESOLVED_PLUGIN_DIR", paths->pluginDir());
        publish("LFS_RESOLVED_VENV_DIR", paths->venvDir());
        publish("LFS_RESOLVED_ASSET_LIBRARY_DIR", paths->assetLibraryDir());
    }

    // Every mode that touches CUDA gates here, before the primary context exists: with
    // CUDA_MODULE_LOADING=EAGER pre-set in the environment, context creation itself loads
    // modules the card cannot run, which would beat the check to the crash.
    void preflightGpuOrExit(const bool show_dialog) {
        if (!lfs::app::preflightGpu(show_dialog)) {
            lfs::core::teardown_gpu_before_exit();
            lfs::core::flush_and_exit(1);
        }
    }

    int run_mode(lfs::core::args::ParsedArgs args) {
        return std::visit([](auto&& mode) -> int {
            using T = std::decay_t<decltype(mode)>;

            if constexpr (std::is_same_v<T, lfs::core::args::HelpMode>) {
                return 0;
            } else if constexpr (std::is_same_v<T, lfs::core::args::VersionMode>) {
                std::println("LichtFeld Studio {} ({})", GIT_TAGGED_VERSION, GIT_COMMIT_HASH_SHORT);
                return 0;
            } else if constexpr (std::is_same_v<T, lfs::core::args::WarmupMode>) {
                applyCudaContextTuning();
                preflightGpuOrExit(false);
#if defined(LFS_BUILD_CUDA_PTX_ONLY)
                // Fill the kernel cache before this process creates a context, so
                // even CUDA_MODULE_LOADING=EAGER starts from cached modules.
                if (const int code = lfs::app::ptx::run_warmup_command(); code != 0) {
                    lfs::core::mark_clean_exit();
                    return code;
                }
#endif
                lfs::app::analyzeCudaContextDistribution();
                lfs::core::mark_clean_exit();
                return 0;
            } else if constexpr (std::is_same_v<T, lfs::core::args::ConvertMode>) {
                preflightGpuOrExit(false);
                return lfs::app::run_converter(mode.params);
            } else if constexpr (std::is_same_v<T, lfs::core::args::VoxelizeMode>) {
                applyCudaContextTuning();
                preflightGpuOrExit(false);
                return lfs::app::run_voxelizer(mode);
            } else if constexpr (std::is_same_v<T, lfs::core::args::Mesh2SplatMode>) {
                preflightGpuOrExit(false);
                return lfs::app::run_mesh2splat(mode.params);
            } else if constexpr (std::is_same_v<T, lfs::core::args::PreprocessMode>) {
                preflightGpuOrExit(false);
                if (!lfs::core::has_image_loader()) {
                    lfs::io::CacheLoader::getInstance(true);
                    lfs::core::set_image_loader([](const lfs::core::ImageLoadParams& p) {
                        return lfs::io::CacheLoader::getInstance().load_cached_image(
                            p.path,
                            {.resize_factor = p.resize_factor,
                             .max_width = p.max_width,
                             .cuda_stream = p.stream,
                             .undistort = p.undistort,
                             .output_uint8 = p.output_uint8,
                             .skip_blob_cache = p.skip_blob_cache,
                             .mask_grayscale = p.mask_grayscale,
                             .input_lut = p.input_lut});
                    });
                }
                return lfs::preprocessing::run_preprocess(mode.params);
            } else if constexpr (std::is_same_v<T, lfs::core::args::VideoMaskMode>) {
                if (!mode.params.download_only)
                    preflightGpuOrExit(false);
                return lfs::preprocessing::run_video_masking(mode.params);
            } else if constexpr (std::is_same_v<T, lfs::core::args::CompareMode>) {
                preflightGpuOrExit(false);
                return lfs::app::run_compare(mode.params);
            } else if constexpr (std::is_same_v<T, lfs::core::args::PluginMode>) {
                return lfs::python::run_plugin_command(mode);
            } else if constexpr (std::is_same_v<T, lfs::core::args::LichtMode>) {
                return lfs::app::run_licht_command(mode);
            } else if constexpr (std::is_same_v<T, lfs::core::args::BatchTrainingMode>) {
                if (!mode.params.dry_run) {
                    preflightGpuOrExit(false);
                }
                return lfs::app::run_batch_training(mode.params);
            } else if constexpr (std::is_same_v<T, lfs::core::args::TrainingMode>) {
                const auto& params = *mode.params;
                if (params.optimization.headless && !params.python_scripts.empty() &&
                    params.dataset.data_path.empty() && !params.dataset_project &&
                    !params.resume_checkpoint && !params.resume_project) {
                    // Script-only headless invocations do not initialize the GPU or training.
                    static bool output_failed = false;
                    lfs::python::set_output_callback([](const std::string& text, const bool is_error) {
                        if (std::fwrite(text.data(), 1, text.size(), is_error ? stderr : stdout) != text.size())
                            output_failed = true;
                    });
                    const auto status = lfs::python::run_scripts(params.python_scripts, false);
                    if (!status)
                        std::println(stderr, "Error: {}", status.error().user_message());
                    lfs::python::finalize();
                    lfs::python::set_output_callback({});
                    const bool output_flushed = std::fflush(stdout) == 0;
                    const bool error_flushed = std::fflush(stderr) == 0;
                    const int code = status && !output_failed && output_flushed && error_flushed ? 0 : 1;
                    if (code == 0)
                        lfs::core::mark_clean_exit();
                    lfs::core::flush_and_exit(code);
                }
#ifdef __GLIBC__
                // Training workers create many short-lived glibc arenas. Limit their
                // retained heap without overriding an explicit user setting.
                if (std::getenv("MALLOC_ARENA_MAX") == nullptr)
                    (void)mallopt(M_ARENA_MAX, 4);
#endif
                LOG_INFO("LichtFeld Studio");
                LOG_INFO("version {} | tag {}", GIT_TAGGED_VERSION, GIT_COMMIT_HASH_SHORT);

                // Driver-level tuning must precede *any* CUDA call, including the pre-flight
                // gate and the cudaFree(nullptr) inside analyzeCudaContextDistribution.
                applyCudaContextTuning();

                const bool interactive =
                    !mode.params->optimization.headless && !mode.params->render_path;
                preflightGpuOrExit(interactive);

                // Normal interactive startup defers CUDA warmup until the first GUI presentation.
                // Headless operations prepare CUDA before running their requested work.
                if (!interactive) {
                    lfs::app::analyzeCudaContextDistribution();
                }
                if (mode.params->optimization.debug_python) {
                    lfs::python::start_debugpy(mode.params->optimization.debug_python_port);
                }

                lfs::app::Application app;
                return app.run(std::move(mode.params));
            }
        },
                          std::move(args));
    }

} // namespace

#ifdef _WIN32
// Hint hybrid GPU drivers (NVIDIA Optimus / AMD Switchable Graphics) to route
// LichtFeld-Studio.exe to the discrete GPU so Vulkan and CUDA select the same adapter.
extern "C" {
__declspec(dllexport) unsigned long NvOptimusEnablement = 0x00000001;
__declspec(dllexport) int AmdPowerXpressRequestHighPerformance = 1;
}

int wmain(int argc, wchar_t* wide_argv[]) {
    // The parser expects UTF-8. Narrow CRT argv uses the Windows ANSI code page,
    // which can lose characters in paths opened from Explorer or the command line.
    std::vector<std::string> utf8_args;
    utf8_args.reserve(argc);
    for (int i = 0; i < argc; ++i)
        utf8_args.push_back(lfs::core::wstring_to_utf8(wide_argv[i]));

    std::vector<const char*> utf8_argv;
    utf8_argv.reserve(argc + 1);
    for (const auto& arg : utf8_args)
        utf8_argv.push_back(arg.c_str());
    utf8_argv.push_back(nullptr);
    const auto* argv = utf8_argv.data();
#else
int main(int argc, char* argv[]) {
#endif
    const char* const loaded_core_stamp = lfs_core_abi_stamp();
    if (loaded_core_stamp == nullptr || !lfs_core_abi_matches(LFS_CORE_ABI_STAMP)) {
        std::println(stderr,
                     "Fatal: lfs_core ABI mismatch. The application expects '{}' but loaded '{}'. "
                     "Remove stale binaries and rebuild LichtFeld Studio.",
                     LFS_CORE_ABI_STAMP,
                     loaded_core_stamp != nullptr ? loaded_core_stamp : "<null>");
        return 2;
    }

#if defined(LFS_BUILD_CUDA_PTX_ONLY)
    // PTX precompiler children skip crash handlers, the session breadcrumb, GUI,
    // Python and MCP: they only talk to the CUDA driver and their parent.
    if (argc > 1 && lfs::app::ptx::is_worker_invocation(argv[1]))
        return lfs::app::ptx::run_worker(argc, argv);
#endif

    lfs::core::install_crash_handlers();
    lfs::core::record_session_start();
    lfs::core::initialize_cuda_diagnostics();
    lfs::io::video::install_ffmpeg_log_callback();

    lfs::core::param::set_input_lut_check(&lfs::io::video::inputLutProblem);
    auto result = lfs::core::args::parse_args(argc, argv);
    if (!result) {
        std::println(stderr, "Error: {}", result.error());
        return 1;
    }

    publishResolvedUserPaths();
    // Before anything loads the CUDA driver, which reads the cache settings once.
    lfs::app::configure_cuda_jit_cache();

    const int exit_code = lfs::core::run_with_exception_firewall(
        [&result] { return run_mode(std::move(*result)); });
    // Static destruction is too late to release GPU memory: on Windows the CUDA runtime has unloaded by then, and each
    // release it refuses is reported as a failure after a command that succeeded.
    lfs::core::teardown_gpu_before_exit();
    return exit_code;
}
