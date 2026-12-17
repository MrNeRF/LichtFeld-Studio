/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

// PTX-only builds compile every kernel module once per GPU, driver and build
// into a private CUDA JIT cache. The application supervises disposable copies
// of itself (ptx_worker.cpp) that do the compiling: main() dispatches
//   --lfs-ptx-worker v=1 threads=N uuid=<hex> sm=<n> channel=<c> parent=<pid>
//   --lfs-ptx-rdc-finalize v=1 uuid=<hex> sm=<n> channel=<c> parent=<pid>
// before crash handlers, GUI, Python or MCP start.

#include "core/error.hpp"
#include "visualizer/gpu_progress.hpp"

#include <array>
#include <chrono>
#include <cstdint>
#include <filesystem>
#include <format>
#include <functional>
#include <optional>
#include <stop_token>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace lfs::app {
    // Points CUDA_CACHE_PATH/CUDA_CACHE_MAXSIZE at the application cache unless
    // the user set them. Must run before the CUDA driver loads; PTX-only builds.
    void configure_cuda_jit_cache();
} // namespace lfs::app

namespace lfs::app::ptx {

    inline constexpr int kProtocolVersion = 1;
    inline constexpr std::string_view kInventoryFileName = "ptx_fatbin_inventory.json";
    inline constexpr std::string_view kWorkerFlag = "--lfs-ptx-worker";
    inline constexpr std::string_view kFinalizeFlag = "--lfs-ptx-rdc-finalize";

    // Worker exit codes; anything else is a crash or a signal.
    enum WorkerExit : int { WorkerSuccess,
                            WorkerJobsFailed,
                            WorkerUsage,
                            WorkerDeviceMismatch,
                            WorkerInventoryInvalid,
                            WorkerDriverUnsupported };

    [[nodiscard]] std::string sha256_hex(std::string_view bytes);

    // Written by tools/generate_ptx_inventory.py (schema 2) beside the executable.
    struct Inventory {
        struct Container {
            std::uint64_t offset = 0, length = 0, ptx_weight = 0;
            std::string sha256;
        };
        struct Artifact {
            std::string rel_path;
            std::uint64_t file_size = 0;
            std::string file_sha256;
            std::vector<Container> containers;
            // Span of the relocatable device code section, linked as one job like cudart links it.
            std::optional<Container> relocatable;
        };
        int ptx_arch = 0;
        bool has_rdc = false;
        std::string digest;
        std::vector<Artifact> artifacts;
    };
    [[nodiscard]] std::string canonical_inventory_records(const Inventory& inventory);
    // Validates structure, bounds and the digest.
    [[nodiscard]] lfs::Result<Inventory> parse_inventory(std::string_view json_text);
    [[nodiscard]] lfs::Result<Inventory> load_inventory(const std::filesystem::path& path);
    [[nodiscard]] lfs::Result<std::filesystem::path> resolve_artifact(const std::filesystem::path& base,
                                                                      std::string_view rel_path);

    // Progress channel, one "LFSPTX1 ..." line per record:
    //   HELLO <protocol> <inventory digest> <uuid hex> <sm>   BEGIN <jobs> <total weight>
    //   START <job> <weight>   DONE <job> <CUresult>   END <ok> <failed> <completed weight>
    template <typename... Args>
    [[nodiscard]] std::string record(std::format_string<Args...> format, Args&&... args) {
        return "LFSPTX1 " + std::format(format, std::forward<Args>(args)...) + "\n";
    }

    // Strict, bounded parser of one worker's channel. Accepts arbitrary chunking.
    class ProtocolParser {
    public:
        struct Expectation {
            std::string inventory_digest, uuid_hex;
            int sm = 0;
        };
        static constexpr std::uint32_t kMaxJobs = 1u << 20;
        explicit ProtocolParser(Expectation expectation) : expect_(std::move(expectation)) {}

        bool feed(std::string_view bytes);    // false once the stream is invalid
        bool finish();                        // EOF: valid only after a complete END
        [[nodiscard]] float fraction() const; // completed work only, never interpolated

        std::string error;
        bool hello = false, begun = false, ended = false;
        std::uint32_t jobs = 0, done = 0, failed = 0;
        std::uint64_t total_weight = 0, completed_weight = 0, revision = 0;

    private:
        bool fail(std::string message);
        bool parse(std::string_view line);
        struct Job {
            std::uint64_t weight = 0;
            bool done = false;
        };
        Expectation expect_;
        std::string pending_;
        std::vector<Job> jobs_;
        std::uint64_t started_weight_ = 0;
    };

    struct GpuIdentity {
        std::array<std::uint8_t, 16> uuid{};
        bool mig = false;
        int sm = 0;
        std::string driver; // driver library path, size, mtime and API version
        [[nodiscard]] std::string uuid_hex() const;
        [[nodiscard]] std::string visible_devices() const; // CUDA_VISIBLE_DEVICES for exactly this GPU
    };
    // CUDA ordinal 0 as this process sees it, through the driver, without creating a context.
    [[nodiscard]] std::optional<GpuIdentity> query_gpu(std::string& error);

    // Covers the inventory, the GPU, the driver file and every cache-relevant CUDA_* variable.
    [[nodiscard]] std::string fingerprint(const Inventory& inventory, const GpuIdentity& gpu);
    [[nodiscard]] unsigned admit_threads(std::uint64_t available_bytes, unsigned hardware_threads); // 0 = refuse
    [[nodiscard]] std::optional<std::uint64_t> available_host_memory();

    // Success stamp and failure backoff of one fingerprint, inside the cache they describe.
    struct CacheStamp {
        std::filesystem::path dir;
        std::string fp;
        [[nodiscard]] bool warm() const;
        [[nodiscard]] bool write(std::string_view summary) const; // atomic; false leaves no stamp
        [[nodiscard]] bool backed_off(std::chrono::system_clock::time_point now) const;
        void record_failure(std::chrono::system_clock::time_point now) const;
        void clear_backoff() const;
    };

    // OS-backed exclusive lock (flock/LockFileEx); the OS drops it with the process.
    class CacheLock {
    public:
        enum class Status { Acquired,
                            Cancelled,
                            Error };
        CacheLock() = default;
        CacheLock(const CacheLock&) = delete;
        CacheLock& operator=(const CacheLock&) = delete;
        ~CacheLock() { release(); }
        // Polls until acquired or stopped; on_contended runs once when another holder is seen.
        Status acquire(const std::filesystem::path& path, std::stop_token stop, const std::function<void()>& on_contended);
        void release();

    private:
        std::intptr_t handle_ = -1; // fd or HANDLE
    };

    struct ChildRun {
        enum class Status { Exited,
                            Cancelled,
                            SpawnFailed,
                            ProtocolError,
                            SystemError };
        Status status = Status::SpawnFailed;
        int exit_code = -1;
        std::string error;
    };
    // Runs `<this executable> <mode_flag> <args...> channel=<c> parent=<pid>` with the inherited
    // environment plus env_overrides; the records arrive on a dedicated pipe, never stdout.
    [[nodiscard]] ChildRun run_child(std::string_view mode_flag, const std::vector<std::string>& args,
                                     const std::vector<std::pair<std::string, std::string>>& env_overrides,
                                     ProtocolParser& parser, std::stop_token stop, const std::function<void()>& on_records);

    enum class Outcome { Warm,
                         Complete,
                         Disabled,
                         Failed,
                         Cancelled };
    struct Result {
        Outcome outcome = Outcome::Disabled;
        std::string detail;
        std::uint32_t jobs = 0;
        double seconds = 0.0;
    };
    [[nodiscard]] const char* outcome_name(Outcome outcome);

    // Cold runs report vis::GpuProgress (never on a warm cache); every outcome leaves a working
    // application, because modules missing from the cache compile on first use.
    [[nodiscard]] Result precompile(std::stop_token stop, const std::function<void(const vis::GpuProgress&)>& on_progress,
                                    bool ignore_backoff = false);
    [[nodiscard]] int run_warmup_command(); // --warmup: synchronous, prints progress; exit code

    [[nodiscard]] bool is_worker_invocation(std::string_view first_argument);
    [[nodiscard]] int run_worker(int argc, const char* const* argv);

} // namespace lfs::app::ptx
