/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

// PTX startup precompiler: inventory, protocol, policy, locking and process
// supervision. The executable doubles as its own worker (main() dispatches
// --lfs-ptx-worker like the application) and as a scripted protocol child.

#include "app/ptx_precompile.hpp"
#include "core/environment.hpp"
#include "core/executable_path.hpp"
#include "core/path_utils.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <format>
#include <fstream>
#include <gtest/gtest.h>
#include <nlohmann/json.hpp>
#include <optional>
#include <string>
#include <thread>
#include <unordered_set>
#include <utility>
#include <vector>

#ifdef _WIN32
#include <windows.h>
#else
#include <cerrno>
#include <csignal>
#include <sys/types.h>
#include <unistd.h>
#endif

extern "C" void* lfs_ptx_test_light_kernels();
extern "C" void* lfs_ptx_test_heavy_kernels();
extern "C" void* lfs_ptx_test_rdc_kernels();

namespace ptx = lfs::app::ptx;
namespace env = lfs::core::environment;

namespace {

    constexpr std::string_view kScriptedChildFlag = "--lfs-ptx-test-child";
    const std::string kDigest(64, 'a');
    const std::string kUuid = "0123456789abcdef0123456789abcdef";
    constexpr int kSm = 89;

    std::filesystem::path g_scratch;
    bool g_driver_preloaded = false;

    // Well-formed protocol records.
    namespace rec {
        std::string hello(const std::string& digest, const std::string& uuid, const int sm) {
            return ptx::record("HELLO {} {} {} {}", ptx::kProtocolVersion, digest, uuid, sm);
        }
        std::string begin(const std::uint32_t jobs, const std::uint64_t weight) { return ptx::record("BEGIN {} {}", jobs, weight); }
        std::string start(const std::uint32_t job, const std::uint64_t weight) { return ptx::record("START {} {}", job, weight); }
        std::string done(const std::uint32_t job, const int result) { return ptx::record("DONE {} {}", job, result); }
        std::string end(const std::uint32_t ok, const std::uint32_t failed, const std::uint64_t weight) {
            return ptx::record("END {} {} {}", ok, failed, weight);
        }
    } // namespace rec

    ptx::ProtocolParser make_parser() {
        return ptx::ProtocolParser({kDigest, kUuid, kSm});
    }

    std::string complete_stream() {
        return rec::hello(kDigest, kUuid, kSm) + rec::begin(3, 600) + rec::start(2, 300) +
               rec::start(0, 100) + rec::done(0, 0) + rec::start(1, 200) +
               rec::done(1, 0) + rec::done(2, 0) + rec::end(3, 0, 600);
    }

    std::filesystem::path fresh_dir(const std::string_view name) {
        static std::atomic<int> counter{0};
        auto dir = g_scratch / std::format("{}_{}", name, counter++);
        std::filesystem::create_directories(dir);
        return dir;
    }

    // ---- Scripted child: <exe> --lfs-ptx-test-child scenario=<s> [pidfile=<p>] channel=<c> parent=<pid> ----

#ifdef _WIN32
    void write_channel(const std::uintptr_t channel, const std::string_view bytes) {
        DWORD written = 0;
        WriteFile(reinterpret_cast<HANDLE>(channel), bytes.data(), static_cast<DWORD>(bytes.size()), &written,
                  nullptr);
    }
    std::uint64_t current_pid() { return GetCurrentProcessId(); }
#else
    void write_channel(const std::uintptr_t channel, const std::string_view bytes) {
        std::size_t offset = 0;
        while (offset < bytes.size()) {
            const auto written = ::write(static_cast<int>(channel), bytes.data() + offset, bytes.size() - offset);
            if (written <= 0)
                _exit(90);
            offset += static_cast<std::size_t>(written);
        }
    }
    std::uint64_t current_pid() { return static_cast<std::uint64_t>(getpid()); }
#endif

    void write_pid(const std::string& path, const std::uint64_t pid) {
        if (path.empty())
            return;
        const auto temporary = path + ".tmp";
        {
            std::ofstream file(temporary);
            file << pid;
        }
        std::filesystem::rename(temporary, path);
    }

    int run_scripted_child(const int argc, const char* const* argv) {
        std::string scenario;
        std::string pidfile;
        std::uintptr_t channel = 0;
        for (int i = 2; i < argc; ++i) {
            const std::string_view argument = argv[i];
            if (argument.starts_with("scenario="))
                scenario = argument.substr(9);
            else if (argument.starts_with("pidfile="))
                pidfile = argument.substr(8);
            else if (argument.starts_with("channel="))
                channel = std::stoull(std::string(argument.substr(8)));
        }
        write_pid(pidfile, current_pid());
        const auto stream = complete_stream();
        if (scenario == "complete-bytewise") {
            for (const char byte : stream) {
                write_channel(channel, std::string_view(&byte, 1));
                std::this_thread::sleep_for(std::chrono::microseconds(200));
            }
            return 0;
        }
        if (scenario == "complete-burst") {
            write_channel(channel, stream);
            return 0;
        }
        if (scenario == "exit-code") {
            write_channel(channel, stream);
            return 7;
        }
        const std::vector<std::string_view> started{"hang", "garbage", "missing-end", "crash", "straggler"};
        if (std::ranges::find(started, scenario) == started.end())
            return 99;
        const auto prefix = rec::hello(kDigest, kUuid, kSm) + rec::begin(1, 10) +
                            rec::start(0, 10);
        write_channel(channel, prefix);
        if (scenario == "hang") {
            std::this_thread::sleep_for(std::chrono::seconds(120));
            return 0;
        }
        if (scenario == "garbage") {
            write_channel(channel, "LFSPTX1 BOGUS 1\n");
            std::this_thread::sleep_for(std::chrono::seconds(120));
            return 0;
        }
        if (scenario == "missing-end") {
            write_channel(channel, rec::done(0, 0));
            return 0;
        }
        if (scenario == "crash") {
            std::fflush(nullptr);
            std::abort();
        }
#ifndef _WIN32
        if (scenario == "straggler") {
            // A grandchild that inherits the channel and outlives the child.
            if (const pid_t grandchild = fork(); grandchild == 0) {
                write_pid(pidfile + ".grandchild", current_pid());
                std::this_thread::sleep_for(std::chrono::seconds(120));
                _exit(0);
            }
            while (!std::filesystem::exists(pidfile + ".grandchild"))
                std::this_thread::sleep_for(std::chrono::milliseconds(5));
            write_channel(channel, rec::done(0, 0) + rec::end(1, 0, 10));
            return 0;
        }
#endif
        return 99;
    }

    std::optional<std::uint64_t> read_pid(const std::filesystem::path& path) {
        std::ifstream file(path);
        std::uint64_t pid = 0;
        if (file >> pid)
            return pid;
        return std::nullopt;
    }

    // True once the process no longer exists (zombies included as gone only after reaping).
    bool process_gone(const std::uint64_t pid, const std::chrono::milliseconds timeout) {
        const auto deadline = std::chrono::steady_clock::now() + timeout;
        while (std::chrono::steady_clock::now() < deadline) {
#ifdef _WIN32
            HANDLE process = OpenProcess(SYNCHRONIZE, FALSE, static_cast<DWORD>(pid));
            if (!process)
                return true;
            const bool exited = WaitForSingleObject(process, 0) == WAIT_OBJECT_0;
            CloseHandle(process);
            if (exited)
                return true;
#else
            if (kill(static_cast<pid_t>(pid), 0) != 0 && errno == ESRCH)
                return true;
#endif
            std::this_thread::sleep_for(std::chrono::milliseconds(20));
        }
        return false;
    }

    ptx::ChildRun run_scripted(const std::string& scenario, ptx::ProtocolParser& parser, std::stop_token stop = {},
                               const std::function<void()>& on_records = {},
                               const std::filesystem::path& pidfile = {}) {
        std::vector<std::string> args{"scenario=" + scenario};
        if (!pidfile.empty())
            args.push_back("pidfile=" + lfs::core::path_to_utf8(pidfile));
        return ptx::run_child(kScriptedChildFlag, args, {}, parser, stop, on_records);
    }

    // ---- Inventory fixtures ----

    ptx::Inventory reference_inventory() {
        ptx::Inventory inventory;
        inventory.ptx_arch = 75;
        inventory.has_rdc = true;
        std::string file_sha;
        std::string container_sha;
        std::string relocatable_sha;
        for (int i = 0; i < 32; ++i) {
            file_sha += "ab";
            container_sha += "cd";
            relocatable_sha += "ef";
        }
        inventory.artifacts.push_back(
            {.rel_path = "LichtFeld-Studio",
             .file_size = 4096,
             .file_sha256 = file_sha,
             .containers = {{.offset = 64, .length = 128, .ptx_weight = 1000, .sha256 = container_sha}},
             .relocatable = ptx::Inventory::Container{
                 .offset = 256,
                 .length = 512,
                 .ptx_weight = 2000,
                 .sha256 = relocatable_sha}});
        return inventory;
    }

    nlohmann::json to_json(const ptx::Inventory& inventory, const std::string& digest) {
        nlohmann::json artifacts = nlohmann::json::array();
        for (const auto& artifact : inventory.artifacts) {
            nlohmann::json containers = nlohmann::json::array();
            for (const auto& container : artifact.containers)
                containers.push_back({{"offset", container.offset},
                                      {"length", container.length},
                                      {"ptx_weight", container.ptx_weight},
                                      {"sha256", container.sha256}});
            artifacts.push_back({{"rel_path", artifact.rel_path},
                                 {"file_size", artifact.file_size},
                                 {"file_sha256", artifact.file_sha256},
                                 {"containers", containers}});
            if (const auto& r = artifact.relocatable)
                artifacts.back()["relocatable"] = {{"offset", r->offset},
                                                   {"length", r->length},
                                                   {"ptx_weight", r->ptx_weight},
                                                   {"sha256", r->sha256}};
        }
        return {{"schema_version", 2},
                {"ptx_arch", inventory.ptx_arch},
                {"has_rdc", inventory.has_rdc},
                {"inventory_digest", digest},
                {"artifacts", artifacts}};
    }

    class ScopedEnv {
    public:
        ScopedEnv(const char* const name, const std::string_view value)
            : name_(name),
              previous_(env::value(name)) {
            EXPECT_TRUE(env::set_value(name, value));
        }
        ~ScopedEnv() { (void)env::set_value(name_, previous_.value_or("")); }
        ScopedEnv(const ScopedEnv&) = delete;
        ScopedEnv& operator=(const ScopedEnv&) = delete;

    private:
        const char* name_;
        std::optional<std::string> previous_;
    };

    std::optional<ptx::GpuIdentity> gpu() {
        std::string error;
        return ptx::query_gpu(error);
    }

} // namespace

// ---- Hashing and inventory ----

TEST(PtxInventory, Sha256MatchesKnownVector) {
    EXPECT_EQ(ptx::sha256_hex(std::string_view("abc")),
              "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
}

TEST(PtxInventory, CanonicalDigestMatchesTheGenerator) {
    // Same vector as tests/python/test_ptx_inventory.py.
    const auto inventory = reference_inventory();
    EXPECT_EQ(ptx::sha256_hex(ptx::canonical_inventory_records(inventory)),
              "8410d585150c958dc91c491ce27fb3c77fa959acdb010066c64e469d86dfd692");
}

TEST(PtxInventory, ParsesAValidManifest) {
    const auto inventory = reference_inventory();
    const auto digest = ptx::sha256_hex(ptx::canonical_inventory_records(inventory));
    const auto parsed = ptx::parse_inventory(to_json(inventory, digest).dump());
    ASSERT_TRUE(parsed) << parsed.error().detail();
    EXPECT_EQ(parsed->digest, digest);
    EXPECT_TRUE(parsed->has_rdc);
    ASSERT_EQ(parsed->artifacts.size(), 1u);
    EXPECT_EQ(parsed->artifacts[0].containers[0].ptx_weight, 1000u);
    ASSERT_TRUE(parsed->artifacts[0].relocatable);
    EXPECT_EQ(parsed->artifacts[0].relocatable->ptx_weight, 2000u);

    // The relocatable span is optional; an artifact may carry only one.
    auto plain = inventory;
    plain.artifacts[0].relocatable.reset();
    EXPECT_TRUE(ptx::parse_inventory(to_json(plain, ptx::sha256_hex(ptx::canonical_inventory_records(plain))).dump()));
    auto linked_only = inventory;
    linked_only.artifacts[0].containers.clear();
    EXPECT_TRUE(ptx::parse_inventory(
        to_json(linked_only, ptx::sha256_hex(ptx::canonical_inventory_records(linked_only))).dump()));
}

TEST(PtxInventory, RejectsDigestMismatchAndMalformedFields) {
    const auto inventory = reference_inventory();
    const auto digest = ptx::sha256_hex(ptx::canonical_inventory_records(inventory));

    auto tampered = to_json(inventory, digest);
    tampered["artifacts"][0]["containers"][0]["ptx_weight"] = 1001;
    const auto mismatch = ptx::parse_inventory(tampered.dump());
    ASSERT_FALSE(mismatch);
    EXPECT_NE(mismatch.error().detail().find("digest mismatch"), std::string::npos);

    const auto mutate = [&](const std::function<void(nlohmann::json&)>& change) {
        auto json = to_json(inventory, digest);
        change(json);
        return ptx::parse_inventory(json.dump());
    };
    EXPECT_FALSE(mutate([](auto& json) { json["schema_version"] = 1; }));
    EXPECT_FALSE(mutate([](auto& json) { json["artifacts"][0]["relocatable"]["ptx_weight"] = 2001; }));
    EXPECT_FALSE(mutate([](auto& json) { json["artifacts"][0]["relocatable"]["length"] = 8; }));
    EXPECT_FALSE(mutate([](auto& json) { json["artifacts"][0]["relocatable"]["offset"] = 4000; }));
    EXPECT_FALSE(mutate([](auto& json) { json["artifacts"][0]["relocatable"] = "span"; }));
    EXPECT_FALSE(mutate([](auto& json) {
        json["artifacts"][0]["containers"] = nlohmann::json::array();
        json["artifacts"][0].erase("relocatable");
    }));
    EXPECT_FALSE(mutate([](auto& json) { json["inventory_digest"] = "ABC"; }));
    EXPECT_FALSE(mutate([](auto& json) { json["artifacts"][0]["containers"][0]["length"] = -1; }));
    EXPECT_FALSE(mutate([](auto& json) { json["artifacts"][0]["containers"][0]["length"] = "128"; }));
    EXPECT_FALSE(mutate([](auto& json) { json["artifacts"][0]["containers"][0]["offset"] = 4090; }));
    EXPECT_FALSE(mutate([](auto& json) { json["artifacts"][0]["containers"][0]["sha256"] = "zz"; }));
    EXPECT_FALSE(mutate([](auto& json) { json["artifacts"][0].erase("file_size"); }));
    EXPECT_FALSE(mutate([](auto& json) { json["artifacts"] = nlohmann::json::array(); }));
    EXPECT_FALSE(ptx::parse_inventory("{"));
    EXPECT_FALSE(ptx::parse_inventory("[]"));
}

TEST(PtxInventory, ArtifactPathsStayPackageRelative) {
    const std::filesystem::path base = g_scratch / "pkg" / "bin";
    const auto inside = ptx::resolve_artifact(base, "../lib/liblfs_core.so");
    ASSERT_TRUE(inside);
    EXPECT_EQ(*inside, (g_scratch / "pkg" / "lib" / "liblfs_core.so").lexically_normal());
    EXPECT_FALSE(ptx::resolve_artifact(base, ""));
    EXPECT_FALSE(ptx::resolve_artifact(base, "/etc/passwd"));
#ifdef _WIN32
    EXPECT_FALSE(ptx::resolve_artifact(base, "C:\\Windows\\System32\\nvcuda.dll"));
    EXPECT_FALSE(ptx::resolve_artifact(base, "\\\\server\\share\\x.dll"));
#endif
}

TEST(PtxInventory, BuildInventoryDescribesThisExecutable) {
    const auto inventory = ptx::load_inventory(lfs::core::getExecutableDir() / ptx::kInventoryFileName);
    ASSERT_TRUE(inventory) << inventory.error().detail();
    EXPECT_EQ(inventory->ptx_arch, 75);
    EXPECT_TRUE(inventory->has_rdc);
    const auto self = lfs::core::path_to_utf8(lfs::core::getExecutablePath().filename());
    const auto artifact = std::ranges::find(inventory->artifacts, self, &ptx::Inventory::Artifact::rel_path);
    ASSERT_NE(artifact, inventory->artifacts.end());
    // One container per CUDA translation unit; both kernels files are present.
    EXPECT_GE(artifact->containers.size(), 2u);
    EXPECT_NE(lfs_ptx_test_light_kernels(), nullptr);
    EXPECT_NE(lfs_ptx_test_heavy_kernels(), nullptr);
    // The relocatable fixture is recorded as one span to link.
    EXPECT_TRUE(artifact->relocatable);
    EXPECT_NE(lfs_ptx_test_rdc_kernels(), nullptr);
}

// ---- Protocol ----

TEST(PtxProtocol, AcceptsACompleteStreamInAnyChunking) {
    const auto stream = complete_stream();
    for (const std::size_t chunk : {std::size_t{1}, std::size_t{2}, std::size_t{7}, stream.size()}) {
        SCOPED_TRACE(chunk);
        auto parser = make_parser();
        float last_fraction = 0.0f;
        std::uint32_t last_done = 0;
        for (std::size_t offset = 0; offset < stream.size(); offset += chunk) {
            ASSERT_TRUE(parser.feed(std::string_view(stream).substr(offset, chunk))) << parser.error;
            EXPECT_GE(parser.fraction(), last_fraction);
            EXPECT_GE(parser.done, last_done);
            last_fraction = parser.fraction();
            last_done = parser.done;
        }
        EXPECT_TRUE(parser.finish()) << parser.error;
        EXPECT_EQ(parser.jobs, 3u);
        EXPECT_EQ(parser.done, 3u);
        EXPECT_EQ(parser.failed, 0u);
        EXPECT_EQ(parser.completed_weight, 600u);
        EXPECT_FLOAT_EQ(parser.fraction(), 1.0f);
    }
}

TEST(PtxProtocol, ProgressCountsCompletedWorkOnly) {
    auto parser = make_parser();
    ASSERT_TRUE(parser.feed(rec::hello(kDigest, kUuid, kSm) + rec::begin(2, 1000) +
                            rec::start(0, 900) + rec::start(1, 100)));
    EXPECT_FLOAT_EQ(parser.fraction(), 0.0f);
    ASSERT_TRUE(parser.feed(rec::done(1, 0)));
    EXPECT_FLOAT_EQ(parser.fraction(), 0.1f);
    EXPECT_EQ(parser.done, 1u);
}

TEST(PtxProtocol, CountsFailedJobsAndRequiresMatchingEnd) {
    auto parser = make_parser();
    ASSERT_TRUE(parser.feed(rec::hello(kDigest, kUuid, kSm) + rec::begin(1, 10) +
                            rec::start(0, 10) + rec::done(0, 218) + rec::end(0, 1, 10)));
    EXPECT_TRUE(parser.finish());
    EXPECT_EQ(parser.failed, 1u);

    auto lying = make_parser();
    ASSERT_TRUE(lying.feed(rec::hello(kDigest, kUuid, kSm) + rec::begin(1, 10) +
                           rec::start(0, 10) + rec::done(0, 218)));
    EXPECT_FALSE(lying.feed(rec::end(1, 0, 10)));
}

TEST(PtxProtocol, RejectsInvalidStreams) {
    const auto hello = rec::hello(kDigest, kUuid, kSm);
    const auto begin = rec::begin(2, 30);
    const auto expect_rejected = [](const std::string& bytes, const char* what) {
        SCOPED_TRACE(what);
        auto parser = make_parser();
        const bool fed = parser.feed(bytes);
        EXPECT_FALSE(fed && parser.finish());
        EXPECT_TRUE(!parser.error.empty() || !parser.ended);
    };
    expect_rejected(rec::hello(std::string(64, 'b'), kUuid, kSm), "other inventory");
    expect_rejected(rec::hello(kDigest, std::string(32, '0'), kSm), "other GPU");
    expect_rejected(rec::hello(kDigest, kUuid, 75), "other SM");
    expect_rejected("LFSPTX2 HELLO 1 x\n", "other protocol version");
    expect_rejected(begin, "BEGIN before HELLO");
    expect_rejected(hello + hello, "duplicate HELLO");
    expect_rejected(hello + begin + rec::start(0, 10) + rec::start(0, 10), "duplicate START");
    expect_rejected(hello + begin + rec::done(0, 0), "DONE before START");
    expect_rejected(hello + begin + rec::start(2, 10), "job id out of range");
    expect_rejected(hello + begin + rec::start(0, 31), "weight beyond total");
    expect_rejected(hello + begin + rec::start(0, 10) + rec::done(0, 0) + rec::done(0, 0),
                    "duplicate DONE");
    expect_rejected(hello + rec::begin(ptx::ProtocolParser::kMaxJobs + 1, 1), "too many jobs");
    expect_rejected(hello + std::string(300, 'x'), "record overflow");
    expect_rejected(hello + "\n", "empty record");
    expect_rejected(hello + "LFSPTX1 BEGIN 01 30\n", "leading zero");
    expect_rejected(hello + "LFSPTX1 BEGIN 2 30 extra\n", "extra field");
    expect_rejected(complete_stream() + rec::start(0, 1), "record after END");
    expect_rejected(hello + begin + rec::start(0, 10) + rec::done(0, 0) + rec::start(1, 20) +
                        rec::done(1, 0),
                    "missing END");
    expect_rejected(complete_stream().substr(0, complete_stream().size() - 1), "partial END");
    expect_rejected("", "nothing at all");
}

// ---- Policy ----

TEST(PtxPolicy, AdmissionFollowsAvailableMemory) {
    constexpr std::uint64_t GiB = 1ull << 30;
    EXPECT_EQ(ptx::admit_threads(1 * GiB, 32), 0u);
    EXPECT_EQ(ptx::admit_threads(2 * GiB, 32), 1u);
    EXPECT_EQ(ptx::admit_threads(3 * GiB, 32), 2u);
    EXPECT_EQ(ptx::admit_threads(4 * GiB, 32), 2u);
    EXPECT_EQ(ptx::admit_threads(5 * GiB, 32), 4u);
    EXPECT_EQ(ptx::admit_threads(7 * GiB, 32), 4u);
    EXPECT_EQ(ptx::admit_threads(8 * GiB, 32), 6u);
    EXPECT_EQ(ptx::admit_threads(9 * GiB, 32), 6u);
    EXPECT_EQ(ptx::admit_threads(10 * GiB, 32), 8u);
    EXPECT_EQ(ptx::admit_threads(64 * GiB, 32), 8u);
    EXPECT_EQ(ptx::admit_threads(64 * GiB, 4), 4u);
    EXPECT_EQ(ptx::admit_threads(64 * GiB, 2), 2u);
    EXPECT_EQ(ptx::admit_threads(64 * GiB, 0), 8u); // unknown core count: memory decides
    const auto available = ptx::available_host_memory();
    ASSERT_TRUE(available);
    EXPECT_GT(*available, 0u);
}

TEST(PtxPolicy, FingerprintCoversEveryCacheInput) {
    auto inventory = reference_inventory();
    inventory.digest = ptx::sha256_hex(ptx::canonical_inventory_records(inventory));
    ptx::GpuIdentity gpu{.sm = 89, .driver = "/usr/lib/libcuda.so.1|10|20.000000000|12080"};
    gpu.uuid[0] = 1;
    ScopedEnv cache_path("CUDA_CACHE_PATH", lfs::core::path_to_utf8(g_scratch / "cache"));
    ScopedEnv cache_size("CUDA_CACHE_MAXSIZE", "2147483648");

    const auto base = ptx::fingerprint(inventory, gpu);
    EXPECT_EQ(base, ptx::fingerprint(inventory, gpu));
    std::vector<std::string> variants;
    {
        auto changed = inventory;
        changed.digest[0] = changed.digest[0] == 'a' ? 'b' : 'a';
        variants.push_back(ptx::fingerprint(changed, gpu));
    }
    for (const auto& change : std::vector<std::function<void(ptx::GpuIdentity&)>>{
             [](auto& g) { g.uuid[15] = 9; },
             [](auto& g) { g.sm = 86; },
             [](auto& g) { g.mig = true; },
             [](auto& g) { g.driver = "/usr/lib/libcuda.so.1|10|21.000000000|12080"; }, // mtime
             [](auto& g) { g.driver = "/usr/lib/libcuda.so.1|11|20.000000000|12080"; }, // size
             [](auto& g) { g.driver = "/usr/lib/libcuda.so.1|10|20.000000000|12090"; }, // API version
         }) {
        auto changed = gpu;
        change(changed);
        variants.push_back(ptx::fingerprint(inventory, changed));
    }
    for (const auto& [name, value] : {std::pair{"CUDA_CACHE_PATH", lfs::core::path_to_utf8(g_scratch / "other")},
                                      std::pair{"CUDA_CACHE_MAXSIZE", std::string("1073741824")},
                                      std::pair{"CUDA_FORCE_PTX_JIT", std::string("1")},
                                      std::pair{"CUDA_FORCE_JIT", std::string("1")}}) {
        ScopedEnv changed(name, value);
        variants.push_back(ptx::fingerprint(inventory, gpu));
    }
    for (const auto& variant : variants)
        EXPECT_NE(variant, base);
}

TEST(PtxPolicy, DeviceVisibilityNamesExactlyOneDevice) {
    ptx::GpuIdentity gpu;
    for (std::size_t i = 0; i < gpu.uuid.size(); ++i)
        gpu.uuid[i] = static_cast<std::uint8_t>(0x10 + i);
    EXPECT_EQ(gpu.uuid_hex(), "101112131415161718191a1b1c1d1e1f");
    EXPECT_EQ(gpu.visible_devices(), "GPU-10111213-1415-1617-1819-1a1b1c1d1e1f");
    gpu.mig = true;
    EXPECT_EQ(gpu.visible_devices(), "MIG-10111213-1415-1617-1819-1a1b1c1d1e1f");
}

TEST(PtxPolicy, StampsAreAtomicAndFailuresBackOff) {
    const auto dir = fresh_dir("stamps");
    const ptx::CacheStamp stamp{dir, std::string(64, 'c')};
    const auto now = std::chrono::system_clock::now();

    EXPECT_FALSE(stamp.warm());
    ASSERT_TRUE(stamp.write("modules=2\n"));
    EXPECT_TRUE(stamp.warm());
    for (const auto& entry : std::filesystem::directory_iterator(dir))
        EXPECT_EQ(entry.path().extension(), ".ok") << entry.path();

    const ptx::CacheStamp other{dir, std::string(64, 'd')};
    EXPECT_FALSE(other.backed_off(now));
    other.record_failure(now);
    EXPECT_FALSE(other.backed_off(now));
    other.record_failure(now);
    EXPECT_TRUE(other.backed_off(now));
    EXPECT_TRUE(other.backed_off(now + std::chrono::hours(23)));
    EXPECT_FALSE(other.backed_off(now + std::chrono::hours(25)));
    other.clear_backoff();
    EXPECT_FALSE(other.backed_off(now));
    EXPECT_FALSE(other.warm());
}

TEST(PtxPolicy, CacheLockIsExclusiveAndCancellable) {
    const auto path = fresh_dir("lock") / "lfs-ptx.lock";
    ptx::CacheLock holder;
    ASSERT_EQ(holder.acquire(path, {}, {}), ptx::CacheLock::Status::Acquired);

    std::stop_source stop;
    std::atomic<bool> contended{false};
    std::optional<ptx::CacheLock::Status> waiter_status;
    std::thread waiter([&] {
        ptx::CacheLock lock;
        waiter_status = lock.acquire(path, stop.get_token(), [&] { contended = true; });
    });
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
    while (!contended && std::chrono::steady_clock::now() < deadline)
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
    EXPECT_TRUE(contended);
    const auto cancelled_at = std::chrono::steady_clock::now();
    stop.request_stop();
    waiter.join();
    EXPECT_EQ(waiter_status, ptx::CacheLock::Status::Cancelled);
    EXPECT_LT(std::chrono::steady_clock::now() - cancelled_at, std::chrono::milliseconds(500));

    std::optional<ptx::CacheLock::Status> second_status;
    std::thread second([&] {
        ptx::CacheLock lock;
        second_status = lock.acquire(path, {}, {});
    });
    std::this_thread::sleep_for(std::chrono::milliseconds(150));
    holder.release();
    second.join();
    EXPECT_EQ(second_status, ptx::CacheLock::Status::Acquired);
}

TEST(PtxPolicy, OptOutsDisablePrecompilation) {
    for (const auto& [name, value] : {std::pair{"LFS_PTX_PRECOMPILE", "0"}, std::pair{"CUDA_CACHE_DISABLE", "1"},
                                      std::pair{"CUDA_DISABLE_PTX_JIT", "1"}, std::pair{"CUDA_DISABLE_JIT", "1"}}) {
        SCOPED_TRACE(name);
        ScopedEnv opt_out(name, value);
        int updates = 0;
        const auto result = ptx::precompile({}, [&](const lfs::vis::GpuProgress&) { ++updates; });
        EXPECT_EQ(result.outcome, ptx::Outcome::Disabled) << result.detail;
        EXPECT_EQ(updates, 0);
    }
}

// ---- Supervision with scripted children ----

TEST(PtxSupervision, ReadsCompleteStreamsAcrossPartialReads) {
    for (const char* scenario : {"complete-bytewise", "complete-burst"}) {
        SCOPED_TRACE(scenario);
        auto parser = make_parser();
        int callbacks = 0;
        const auto run = run_scripted(scenario, parser, {}, [&] { ++callbacks; });
        EXPECT_EQ(run.status, ptx::ChildRun::Status::Exited) << run.error;
        EXPECT_EQ(run.exit_code, 0);
        EXPECT_TRUE(parser.finish()) << parser.error;
        EXPECT_EQ(parser.done, 3u);
        EXPECT_GT(callbacks, 0);
    }
}

TEST(PtxSupervision, ReportsExitCodesCrashesAndMissingEnd) {
    {
        auto parser = make_parser();
        const auto run = run_scripted("exit-code", parser);
        EXPECT_EQ(run.status, ptx::ChildRun::Status::Exited);
        EXPECT_EQ(run.exit_code, 7);
    }
    {
        auto parser = make_parser();
        const auto run = run_scripted("missing-end", parser);
        EXPECT_EQ(run.status, ptx::ChildRun::Status::Exited);
        EXPECT_EQ(run.exit_code, 0);
        EXPECT_FALSE(parser.finish());
    }
    {
        auto parser = make_parser();
        const auto run = run_scripted("crash", parser);
        EXPECT_EQ(run.status, ptx::ChildRun::Status::Exited);
        EXPECT_NE(run.exit_code, 0);
        EXPECT_FALSE(parser.finish());
    }
    {
        auto parser = make_parser();
        const auto run = run_scripted("no-such-scenario", parser);
        EXPECT_EQ(run.status, ptx::ChildRun::Status::Exited);
        EXPECT_EQ(run.exit_code, 99);
        EXPECT_FALSE(parser.hello);
    }
}

TEST(PtxSupervision, ProtocolErrorsKillTheChild) {
    const auto pidfile = fresh_dir("garbage") / "child.pid";
    auto parser = make_parser();
    const auto started = std::chrono::steady_clock::now();
    const auto run = run_scripted("garbage", parser, {}, {}, pidfile);
    EXPECT_EQ(run.status, ptx::ChildRun::Status::ProtocolError);
    EXPECT_LT(std::chrono::steady_clock::now() - started, std::chrono::seconds(10));
    const auto pid = read_pid(pidfile);
    ASSERT_TRUE(pid);
    EXPECT_TRUE(process_gone(*pid, std::chrono::seconds(5)));
}

TEST(PtxSupervision, CancellationKillsAHungChildPromptly) {
    const auto pidfile = fresh_dir("hang") / "child.pid";
    auto parser = make_parser();
    std::stop_source stop;
    std::thread canceller;
    const auto run = run_scripted(
        "hang", parser, stop.get_token(),
        [&] {
            if (parser.jobs == 1 && !canceller.joinable())
                canceller = std::thread([&] {
                    std::this_thread::sleep_for(std::chrono::milliseconds(200));
                    stop.request_stop();
                });
        },
        pidfile);
    canceller.join();
    EXPECT_EQ(run.status, ptx::ChildRun::Status::Cancelled);
    const auto pid = read_pid(pidfile);
    ASSERT_TRUE(pid);
    EXPECT_TRUE(process_gone(*pid, std::chrono::seconds(5)));
}

#ifndef _WIN32
TEST(PtxSupervision, ChildExitEndsTheStreamEvenWhenAGrandchildHoldsTheChannel) {
    const auto pidfile = fresh_dir("straggler") / "child.pid";
    auto parser = ptx::ProtocolParser({kDigest, kUuid, kSm});
    const auto started = std::chrono::steady_clock::now();
    const auto run = run_scripted("straggler", parser, {}, {}, pidfile);
    EXPECT_LT(std::chrono::steady_clock::now() - started, std::chrono::seconds(10));
    EXPECT_EQ(run.status, ptx::ChildRun::Status::Exited) << run.error;
    EXPECT_EQ(run.exit_code, 0);
    EXPECT_TRUE(parser.finish()) << parser.error;
    const auto grandchild = read_pid(std::filesystem::path(lfs::core::path_to_utf8(pidfile) + ".grandchild"));
    ASSERT_TRUE(grandchild);
    EXPECT_TRUE(process_gone(*grandchild, std::chrono::seconds(5)));
}
#endif

// ---- Real worker on the GPU ----

class PtxWorkerGpu : public ::testing::Test {
protected:
    void SetUp() override {
        if (g_driver_preloaded)
            GTEST_SKIP() << "the CUDA driver loaded before the kernel cache could be configured";
        device_ = gpu();
        if (!device_)
            GTEST_SKIP() << "no CUDA device with context-free library loading";
        cache_ = fresh_dir("cuda_cache");
        cache_env_.emplace("CUDA_CACHE_PATH", lfs::core::path_to_utf8(cache_));
    }

    std::vector<std::string> identity_args() const {
        return {std::format("v={}", ptx::kProtocolVersion), std::format("uuid={}", device_->uuid_hex()),
                std::format("sm={}", device_->sm)};
    }

    ptx::ProtocolParser parser_for(const std::string& digest) const {
        return ptx::ProtocolParser({digest, device_->uuid_hex(), device_->sm});
    }

    std::string inventory_digest() const {
        const auto inventory = ptx::load_inventory(lfs::core::getExecutableDir() / ptx::kInventoryFileName);
        EXPECT_TRUE(inventory);
        return inventory ? inventory->digest : std::string{};
    }

    static std::size_t cache_entries(const std::filesystem::path& dir) {
        std::size_t count = 0;
        for (const auto& entry : std::filesystem::recursive_directory_iterator(dir))
            count += entry.is_regular_file() && entry.path().extension() != ".lock" &&
                     entry.path().extension() != ".ok";
        return count;
    }

    std::optional<ptx::GpuIdentity> device_;
    std::filesystem::path cache_;
    std::optional<ScopedEnv> cache_env_;
};

TEST_F(PtxWorkerGpu, CompilesEverythingOnceThenStaysWarm) {
    // A second instance holds the cache lock first: the run waits, visibly.
    ptx::CacheLock other_instance;
    ASSERT_EQ(other_instance.acquire(cache_ / "lfs-ptx.lock", {}, {}), ptx::CacheLock::Status::Acquired);

    std::vector<lfs::vis::GpuProgress> updates;
    std::mutex updates_mutex;
    std::atomic<bool> waiting{false};
    ptx::Result cold;
    std::thread run([&] {
        cold = ptx::precompile({}, [&](const lfs::vis::GpuProgress& progress) {
            std::lock_guard lock(updates_mutex);
            updates.push_back(progress);
            if (progress.stage == lfs::vis::GpuPrepStage::WaitingForLock)
                waiting = true;
        });
    });
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
    while (!waiting && std::chrono::steady_clock::now() < deadline)
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
    EXPECT_TRUE(waiting);
    other_instance.release();
    run.join();

    ASSERT_EQ(cold.outcome, ptx::Outcome::Complete) << cold.detail;
    EXPECT_GE(cold.jobs, 2u);
    ASSERT_FALSE(updates.empty());
    EXPECT_EQ(updates.front().stage, lfs::vis::GpuPrepStage::Checking);
    float last_fraction = 0.0f;
    std::uint32_t last_done = 0;
    for (const auto& update : updates) {
        if (update.stage != lfs::vis::GpuPrepStage::Compiling)
            continue;
        EXPECT_GE(update.fraction, last_fraction);
        EXPECT_GE(update.done, last_done);
        last_fraction = update.fraction;
        last_done = update.done;
    }
    EXPECT_EQ(last_done, cold.jobs);
    EXPECT_FLOAT_EQ(last_fraction, 1.0f);
    EXPECT_GE(cache_entries(cache_), 1u);

    std::size_t stamps = 0;
    for (const auto& entry : std::filesystem::directory_iterator(cache_))
        stamps += entry.path().extension() == ".ok";
    EXPECT_EQ(stamps, 1u);

    int warm_updates = 0;
    const auto warm = ptx::precompile({}, [&](const lfs::vis::GpuProgress&) { ++warm_updates; });
    EXPECT_EQ(warm.outcome, ptx::Outcome::Warm) << warm.detail;
    EXPECT_EQ(warm_updates, 0);
    EXPECT_LT(warm.seconds, 0.5);
}

TEST_F(PtxWorkerGpu, IdentityNamesTheDriverFile) {
    // "<path>|<size>|<mtime>|<API version>": a replaced driver file changes the fingerprint.
    const auto path = device_->driver.substr(0, device_->driver.find('|'));
    EXPECT_TRUE(std::filesystem::is_regular_file(lfs::core::utf8_to_path(path))) << device_->driver;
    EXPECT_EQ(std::ranges::count(device_->driver, '|'), 3) << device_->driver;
}

TEST_F(PtxWorkerGpu, SchedulesLargestContainerFirst) {
    auto parser = parser_for(inventory_digest());
    auto args = identity_args();
    args.insert(args.begin() + 1, "threads=1");
    std::vector<float> done_fractions;
    std::uint32_t last_done = 0;
    const auto run = ptx::run_child(ptx::kWorkerFlag, args, {{"CUDA_VISIBLE_DEVICES", device_->visible_devices()}},
                                    parser, {}, [&] {
                                        if (parser.done > last_done) {
                                            done_fractions.push_back(parser.fraction());
                                            last_done = parser.done;
                                        }
                                    });
    EXPECT_EQ(run.status, ptx::ChildRun::Status::Exited) << run.error;
    EXPECT_EQ(run.exit_code, ptx::WorkerSuccess);
    EXPECT_TRUE(parser.finish()) << parser.error;
    ASSERT_GE(done_fractions.size(), 2u);
    // Under LPT, heavy_kernels.cu runs first and represents the majority of PTX weight.
    EXPECT_GT(done_fractions.front(), 0.5f);
    EXPECT_FLOAT_EQ(done_fractions.back(), 1.0f);
}

TEST_F(PtxWorkerGpu, CancelsAWorkerInsideTheDriverJit) {
    auto parser = parser_for(inventory_digest());
    std::stop_source stop;
    std::chrono::steady_clock::time_point cancelled_at{};
    auto args = identity_args();
    args.insert(args.begin() + 1, "threads=1");
    const auto run = ptx::run_child(ptx::kWorkerFlag, args, {{"CUDA_VISIBLE_DEVICES", device_->visible_devices()}},
                                    parser, stop.get_token(), [&] {
                                        // Jobs run largest first (LPT): job 0 is the heavy module.
                                        // Revision 3 is the first START after HELLO (1) and BEGIN (2).
                                        if (parser.begun && !stop.stop_requested() &&
                                            parser.revision >= 3 && parser.done == 0) {
                                            cancelled_at = std::chrono::steady_clock::now();
                                            stop.request_stop();
                                        }
                                    });
    const auto stopped_after = std::chrono::steady_clock::now() - cancelled_at;
    EXPECT_EQ(run.status, ptx::ChildRun::Status::Cancelled) << run.error;
    EXPECT_FALSE(parser.ended);
    EXPECT_LT(stopped_after, std::chrono::seconds(2));
    // Nothing was stamped: a cancelled run leaves no success marker.
    for (const auto& entry : std::filesystem::directory_iterator(cache_))
        EXPECT_NE(entry.path().extension(), ".ok");
}

TEST_F(PtxWorkerGpu, WorkerRefusesAnotherDevice) {
    auto parser = parser_for(inventory_digest());
    std::vector<std::string> args{std::format("v={}", ptx::kProtocolVersion), "threads=1",
                                  "uuid=" + std::string(32, '0'), std::format("sm={}", device_->sm)};
    const auto run = ptx::run_child(ptx::kWorkerFlag, args, {{"CUDA_VISIBLE_DEVICES", device_->visible_devices()}},
                                    parser, {}, {});
    EXPECT_EQ(run.status, ptx::ChildRun::Status::Exited);
    EXPECT_EQ(run.exit_code, ptx::WorkerDeviceMismatch);
    EXPECT_FALSE(parser.hello);
}

TEST_F(PtxWorkerGpu, WorkerRejectsMalformedInvocations) {
    auto parser = parser_for(inventory_digest());
    const auto run = ptx::run_child(ptx::kWorkerFlag, {"v=1", "threads=0", "uuid=x", "sm=1"}, {}, parser, {}, {});
    EXPECT_EQ(run.status, ptx::ChildRun::Status::Exited);
    EXPECT_EQ(run.exit_code, ptx::WorkerUsage);
}

TEST_F(PtxWorkerGpu, WorkerPrelinksRelocatableCodeForTheFinalizer) {
    const auto inventory = ptx::load_inventory(lfs::core::getExecutableDir() / ptx::kInventoryFileName);
    ASSERT_TRUE(inventory) << inventory.error().detail();
    std::unordered_set<std::string> unique;
    bool relocatable = false;
    for (const auto& artifact : inventory->artifacts) {
        for (const auto& container : artifact.containers)
            unique.insert(container.sha256);
        relocatable |= artifact.relocatable.has_value();
    }
    ASSERT_TRUE(relocatable);
    const std::vector<std::pair<std::string, std::string>> visible{{"CUDA_VISIBLE_DEVICES", device_->visible_devices()}};
    auto eager = visible;
    eager.emplace_back("CUDA_MODULE_LOADING", "EAGER");

    // Reference: the finalizer alone on an empty cache compiles everything it loads.
    const auto alone_cache = fresh_dir("finalizer_alone");
    auto alone_env = eager;
    alone_env.emplace_back("CUDA_CACHE_PATH", lfs::core::path_to_utf8(alone_cache));
    auto alone = parser_for(inventory->digest);
    ASSERT_EQ(ptx::run_child(ptx::kFinalizeFlag, identity_args(), alone_env, alone, {}, {}).exit_code, 0);

    auto worker = parser_for(inventory->digest);
    auto args = identity_args();
    args.insert(args.begin() + 1, "threads=2");
    const auto compiled = ptx::run_child(ptx::kWorkerFlag, args, visible, worker, {}, {});
    EXPECT_EQ(compiled.exit_code, ptx::WorkerSuccess) << compiled.error;
    EXPECT_TRUE(worker.finish()) << worker.error;
    EXPECT_EQ(worker.jobs, unique.size() + 1); // the span is one more job
    const auto prelinked = cache_entries(cache_);
    if (cache_entries(alone_cache) > prelinked)
        GTEST_SKIP() << "modules outside this inventory (PTX-only libraries) load eagerly too";

    // Every relocatable object the finalizer links is already cached under the same key.
    auto finalizer = parser_for(inventory->digest);
    ASSERT_EQ(ptx::run_child(ptx::kFinalizeFlag, identity_args(), eager, finalizer, {}, {}).exit_code, 0);
    EXPECT_TRUE(finalizer.finish()) << finalizer.error;
    EXPECT_EQ(cache_entries(cache_), prelinked);
}

TEST_F(PtxWorkerGpu, FinalizerInitializesTheRuntimeUnderEagerLoading) {
    auto parser = parser_for(inventory_digest());
    const auto run = ptx::run_child(ptx::kFinalizeFlag, identity_args(),
                                    {{"CUDA_VISIBLE_DEVICES", device_->visible_devices()},
                                     {"CUDA_MODULE_LOADING", "EAGER"}},
                                    parser, {}, {});
    EXPECT_EQ(run.status, ptx::ChildRun::Status::Exited) << run.error;
    EXPECT_EQ(run.exit_code, 0);
    EXPECT_TRUE(parser.finish()) << parser.error;
    EXPECT_EQ(parser.done, 1u);

    // Without EAGER the finalizer would link nothing; it refuses to pretend.
    auto lazy = parser_for(inventory_digest());
    const auto refused = ptx::run_child(ptx::kFinalizeFlag, identity_args(),
                                        {{"CUDA_VISIBLE_DEVICES", device_->visible_devices()},
                                         {"CUDA_MODULE_LOADING", "LAZY"}},
                                        lazy, {}, {});
    EXPECT_EQ(refused.exit_code, ptx::WorkerUsage);
}

int main(int argc, char** argv) {
    if (argc > 1 && ptx::is_worker_invocation(argv[1]))
        return ptx::run_worker(argc, argv);
    if (argc > 1 && std::string_view(argv[1]) == kScriptedChildFlag)
        return run_scripted_child(argc, argv);

#ifdef _WIN32
    g_driver_preloaded = GetModuleHandleW(L"nvcuda.dll") != nullptr;
    g_scratch = std::filesystem::temp_directory_path() / std::format("ptx_test_{}", GetCurrentProcessId());
    std::filesystem::create_directories(g_scratch);
#else
    char scratch_template[] = "/tmp/ptx_test_XXXXXX";
    if (!mkdtemp(scratch_template)) {
        std::perror("mkdtemp");
        return 1;
    }
    g_scratch = scratch_template;
#endif
    // Never the user's cache: every driver-backed test uses its own directory.
    (void)env::set_value("CUDA_CACHE_PATH", lfs::core::path_to_utf8(g_scratch / "default_cache"));
    lfs::app::configure_cuda_jit_cache();

    ::testing::InitGoogleTest(&argc, argv);
    const int result = RUN_ALL_TESTS();
    std::error_code ec;
    std::filesystem::remove_all(g_scratch, ec);
    return result;
}
