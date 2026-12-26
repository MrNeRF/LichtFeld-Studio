/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "app/ptx_precompile.hpp"

#include "app/batch_process.hpp"
#include "core/environment.hpp"
#include "core/executable_path.hpp"
#include "core/logger.hpp"
#include "core/native_fs.hpp"
#include "core/path_utils.hpp"
#include "core/user_paths.hpp"

#include <algorithm>
#include <atomic>
#include <charconv>
#include <condition_variable>
#include <cstdio>
#include <fstream>
#include <limits>
#include <mutex>
#include <nlohmann/json.hpp>
#include <openssl/evp.h>
#include <print>
#include <ranges>
#include <thread>

#ifdef _WIN32
#include "python/windows_process_utils.hpp"
#include <cwchar>
#include <memory>
#include <windows.h>
#else
#include <csignal>
#include <fcntl.h>
#include <poll.h>
#include <spawn.h>
#include <sys/file.h>
#include <sys/wait.h>
#include <unistd.h>
extern char** environ;
#endif

namespace lfs::app {

    namespace {
        // Why precompilation has no private cache; nullptr once configured.
        std::atomic<const char*> g_cache_problem{"no private CUDA kernel cache"};
    } // namespace

    void configure_cuda_jit_cache() {
#if defined(LFS_BUILD_CUDA_PTX_ONLY)
        namespace env = core::environment;
#ifdef _WIN32
        // The driver reads its cache settings once, when nvcuda.dll (delay-loaded) initializes.
        if (GetModuleHandleW(L"nvcuda.dll")) {
            g_cache_problem = "the CUDA driver loaded before the kernel cache could be configured";
            return;
        }
#endif
        if (env::flag("CUDA_CACHE_DISABLE", false))
            return;
        if (!env::value("CUDA_CACHE_PATH")) {
            const auto paths = core::UserPaths::resolve();
            if (!paths)
                return;
            const auto dir = paths->cacheDir() / "cuda_jit_cache";
            std::error_code ec;
            lfs::core::native_fs::create_directories(dir, ec);
            if (ec || !env::set_value("CUDA_CACHE_PATH", core::path_to_utf8(dir)))
                return;
        }
        if (!env::value("CUDA_CACHE_MAXSIZE") && !env::set_value("CUDA_CACHE_MAXSIZE", std::to_string(2ull << 30)))
            return;
        g_cache_problem = nullptr;
#endif
    }

} // namespace lfs::app

namespace lfs::app::ptx {

    namespace {

        namespace env = core::environment;
        using Json = nlohmann::json;
        using EnvOverrides = std::vector<std::pair<std::string, std::string>>;

        constexpr int kSchemaVersion = 2;
        constexpr std::uint64_t kMaxWeight = 1ull << 40;
        constexpr std::uintmax_t kMaxInventoryBytes = 16u << 20;
        constexpr std::size_t kMaxRecord = 256;
        constexpr std::string_view kRecordPrefix = "LFSPTX1 ";

        bool is_sha256_hex(const std::string_view text) {
            return text.size() == 64 && std::ranges::all_of(text, [](const char c) {
                       return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f');
                   });
        }

        // Canonical decimal only: no sign, no leading zero, nothing after the digits.
        template <typename T>
        bool parse_number(const std::string_view text, T& out) {
            if (text.empty() || (text.size() > 1 && text.front() == '0'))
                return false;
            const auto [end, ec] = std::from_chars(text.data(), text.data() + text.size(), out);
            return ec == std::errc{} && end == text.data() + text.size();
        }

        bool checked_add(std::uint64_t& total, const std::uint64_t value) {
            if (value > std::numeric_limits<std::uint64_t>::max() - total)
                return false;
            total += value;
            return true;
        }

        lfs::Error inventory_error(const lfs::ErrorCode code, std::string detail,
                                   const core::SourceSite site = LFS_SOURCE_SITE_CURRENT()) {
            return lfs::make_error(lfs::ErrorInit{
                .code = code,
                .domain = lfs::ErrorDomain::App,
                .user_message = "The GPU kernel inventory of this installation is not usable.",
                .detail = std::move(detail),
                .detection = site,
            });
        }

        // Inventory numbers are non-negative JSON integers; nothing is coerced.
        std::uint64_t unsigned_field(const Json& object, const char* const key) {
            const auto& value = object.at(key);
            if (!value.is_number_unsigned())
                throw std::invalid_argument(std::format("'{}' is not a non-negative integer", key));
            return value.get<std::uint64_t>();
        }

    } // namespace

    std::string sha256_hex(const std::string_view bytes) {
        unsigned char digest[EVP_MAX_MD_SIZE];
        unsigned int length = 0;
        if (EVP_Digest(bytes.data(), bytes.size(), digest, &length, EVP_sha256(), nullptr) != 1 || length != 32)
            return {};
        std::string hex;
        for (unsigned int i = 0; i < length; ++i)
            std::format_to(std::back_inserter(hex), "{:02x}", digest[i]);
        return hex;
    }

    // ---- Inventory ----

    std::string canonical_inventory_records(const Inventory& inventory) {
        std::string out = std::format("lfs-ptx-inventory\nschema_version={}\nptx_arch={}\nhas_rdc={}\n",
                                      kSchemaVersion, inventory.ptx_arch, inventory.has_rdc ? 1 : 0);
        for (const auto& artifact : inventory.artifacts) {
            std::format_to(std::back_inserter(out), "artifact\t{}\t{}\t{}\n", artifact.rel_path, artifact.file_size,
                           artifact.file_sha256);
            for (const auto& c : artifact.containers)
                std::format_to(std::back_inserter(out), "container\t{}\t{}\t{}\t{}\n", c.offset, c.length,
                               c.ptx_weight, c.sha256);
            if (const auto& r = artifact.relocatable)
                std::format_to(std::back_inserter(out), "relocatable\t{}\t{}\t{}\t{}\n", r->offset, r->length,
                               r->ptx_weight, r->sha256);
        }
        return out;
    }

    lfs::Result<Inventory> parse_inventory(const std::string_view json_text) {
        try {
            const auto root = Json::parse(json_text);
            if (!root.is_object() || root.value("schema_version", Json()) != Json(kSchemaVersion))
                return inventory_error(lfs::ErrorCode::Unsupported, "unsupported inventory schema");
            const auto arch = unsigned_field(root, "ptx_arch");
            // get<>() throws on any other JSON type.
            Inventory inventory{.ptx_arch = arch >= 50 && arch <= 1000 ? static_cast<int>(arch) : 0,
                                .has_rdc = root.at("has_rdc").get<bool>(),
                                .digest = root.at("inventory_digest").get<std::string>()};
            const auto& artifacts = root.at("artifacts");
            if (!inventory.ptx_arch || !is_sha256_hex(inventory.digest) || !artifacts.is_array() || artifacts.empty())
                return inventory_error(lfs::ErrorCode::DataLoss, "malformed inventory header");
            std::uint64_t total_weight = 0;
            for (const auto& item : artifacts) {
                Inventory::Artifact artifact{.rel_path = item.at("rel_path").get<std::string>(),
                                             .file_size = unsigned_field(item, "file_size"),
                                             .file_sha256 = item.at("file_sha256").get<std::string>()};
                const auto& containers = item.at("containers");
                const auto relocatable = item.find("relocatable");
                if (artifact.rel_path.empty() ||
                    artifact.rel_path.find_first_of(std::string_view("\t\n\r\0", 4)) != std::string::npos ||
                    !is_sha256_hex(artifact.file_sha256) || !containers.is_array() ||
                    (containers.empty() && relocatable == item.end()))
                    return inventory_error(lfs::ErrorCode::DataLoss, std::format("malformed artifact '{}'", artifact.rel_path));
                const auto read_container = [&](const Json& entry) -> std::optional<Inventory::Container> {
                    Inventory::Container c{.offset = unsigned_field(entry, "offset"),
                                           .length = unsigned_field(entry, "length"),
                                           .ptx_weight = unsigned_field(entry, "ptx_weight"),
                                           .sha256 = entry.at("sha256").get<std::string>()};
                    if (c.length < 16 || c.offset > artifact.file_size || c.length > artifact.file_size - c.offset ||
                        c.ptx_weight == 0 || c.ptx_weight > kMaxWeight || !is_sha256_hex(c.sha256) ||
                        !checked_add(total_weight, c.ptx_weight))
                        return std::nullopt;
                    return c;
                };
                for (const auto& entry : containers) {
                    auto c = read_container(entry);
                    if (!c)
                        return inventory_error(lfs::ErrorCode::DataLoss,
                                               std::format("malformed container in '{}'", artifact.rel_path));
                    artifact.containers.push_back(std::move(*c));
                }
                if (relocatable != item.end()) {
                    artifact.relocatable = read_container(*relocatable);
                    if (!artifact.relocatable)
                        return inventory_error(lfs::ErrorCode::DataLoss,
                                               std::format("malformed relocatable code in '{}'", artifact.rel_path));
                }
                inventory.artifacts.push_back(std::move(artifact));
            }
            if (sha256_hex(canonical_inventory_records(inventory)) != inventory.digest)
                return inventory_error(lfs::ErrorCode::DataLoss, "inventory digest mismatch");
            return inventory;
        } catch (const std::exception& error) {
            // nlohmann reports missing keys and wrong types by throwing.
            return lfs::make_error(lfs::ErrorInit{
                .code = lfs::ErrorCode::DataLoss,
                .domain = lfs::ErrorDomain::App,
                .user_message = "The GPU kernel inventory of this installation is not usable.",
                .detail = std::format("malformed inventory: {}", error.what()),
                .detection = LFS_SOURCE_SITE_CURRENT(),
            });
        }
    }

    lfs::Result<Inventory> load_inventory(const std::filesystem::path& path) {
        const auto where = core::path_to_utf8(path);
        std::error_code ec;
        const auto size = lfs::core::native_fs::file_size(path, ec);
        if (ec)
            return inventory_error(lfs::ErrorCode::NotFound, std::format("{}: {}", where, ec.message()));
        if (size > kMaxInventoryBytes)
            return inventory_error(lfs::ErrorCode::BoundsViolation, std::format("{}: too large", where));
        std::ifstream file(lfs::core::native_fs::native_path(path), std::ios::binary);
        std::string text(static_cast<std::size_t>(size), '\0');
        if (!file.read(text.data(), static_cast<std::streamsize>(text.size())))
            return inventory_error(lfs::ErrorCode::DataLoss, std::format("{}: read failed", where));
        auto inventory = parse_inventory(text);
        if (!inventory)
            return inventory_error(inventory.error().code(), std::format("{}: {}", where, inventory.error().detail()));
        return inventory;
    }

    lfs::Result<std::filesystem::path> resolve_artifact(const std::filesystem::path& base,
                                                        const std::string_view rel_path) {
        const auto relative = core::utf8_to_path(std::string(rel_path));
        if (relative.empty() || relative.is_absolute() || relative.has_root_name() || relative.has_root_directory())
            return inventory_error(lfs::ErrorCode::InvalidArgument,
                                   std::format("artifact path '{}' is not package-relative", rel_path));
        return (base / relative).lexically_normal();
    }

    // ---- Protocol ----

    bool ProtocolParser::fail(std::string message) {
        if (error.empty())
            error = std::move(message);
        return false;
    }

    bool ProtocolParser::feed(std::string_view bytes) {
        while (!bytes.empty() && error.empty()) {
            const auto newline = bytes.find('\n');
            const auto chunk = bytes.substr(0, newline);
            if (pending_.size() + chunk.size() > kMaxRecord)
                return fail("protocol record exceeds the size limit");
            pending_.append(chunk);
            if (newline == std::string_view::npos)
                break;
            bytes.remove_prefix(newline + 1);
            if (!parse(std::exchange(pending_, {})))
                return false;
        }
        return error.empty();
    }

    bool ProtocolParser::finish() {
        if (!error.empty())
            return false;
        if (!pending_.empty())
            return fail("protocol stream ended inside a record");
        if (!ended)
            return fail(hello ? "worker exited before its END record" : "worker exited before HELLO");
        return true;
    }

    float ProtocolParser::fraction() const {
        if (total_weight == 0)
            return ended ? 1.0f : 0.0f;
        return static_cast<float>(static_cast<double>(completed_weight) / static_cast<double>(total_weight));
    }

    bool ProtocolParser::parse(const std::string_view line) {
        if (!line.starts_with(kRecordPrefix))
            return fail("protocol record lacks the LFSPTX1 prefix");
        std::vector<std::string_view> f;
        for (const auto field : std::views::split(line.substr(kRecordPrefix.size()), ' '))
            f.emplace_back(field.begin(), field.end());
        if (f.empty())
            return fail("empty protocol record");
        if (ended)
            return fail("protocol record after END");
        const auto type = f[0];
        if (type == "HELLO") {
            int version = 0;
            int sm = 0;
            if (hello || f.size() != 5 || !parse_number(f[1], version) || !parse_number(f[4], sm))
                return fail("malformed HELLO");
            if (version != kProtocolVersion)
                return fail(std::format("worker speaks protocol {}", version));
            if (f[2] != expect_.inventory_digest)
                return fail("worker inventory digest differs from the application's");
            if (f[3] != expect_.uuid_hex || sm != expect_.sm)
                return fail("worker reports a different GPU");
            hello = true;
        } else if (type == "BEGIN") {
            if (!hello || begun || f.size() != 3 || !parse_number(f[1], jobs) || !parse_number(f[2], total_weight) ||
                jobs > kMaxJobs || (jobs > 0) != (total_weight > 0))
                return fail("malformed BEGIN");
            begun = true;
            jobs_.assign(jobs, {});
        } else if (type == "START" || type == "DONE") {
            std::uint32_t id = 0;
            std::uint64_t value = 0; // START: weight, DONE: CUresult
            if (!begun || f.size() != 3 || !parse_number(f[1], id) || !parse_number(f[2], value))
                return fail(std::format("malformed {}", type));
            if (id >= jobs || (type == "START") != (jobs_[id].weight == 0) || jobs_[id].done)
                return fail(std::format("unexpected {} for job {}", type, id));
            if (type == "START") {
                if (value == 0 || !checked_add(started_weight_, value) || started_weight_ > total_weight)
                    return fail("START weights exceed the announced total");
                jobs_[id].weight = value;
            } else {
                jobs_[id].done = true;
                ++done;
                failed += value != 0;
                completed_weight += jobs_[id].weight;
            }
        } else if (type == "END") {
            std::uint32_t ok = 0;
            std::uint32_t failed_count = 0;
            std::uint64_t completed = 0;
            if (!begun || f.size() != 4 || !parse_number(f[1], ok) || !parse_number(f[2], failed_count) ||
                !parse_number(f[3], completed))
                return fail("malformed END");
            if (done != jobs || failed_count != failed || ok != done - failed || completed != completed_weight ||
                completed_weight != total_weight)
                return fail("END totals disagree with the recorded jobs");
            ended = true;
        } else {
            return fail(std::format("unknown protocol record '{}'", type));
        }
        ++revision;
        return true;
    }

    // ---- Identity and policy ----

#if !LFS_HAS_CUDA
    // ptx_worker.cpp, which asks the driver, is part of CUDA builds only.
    std::optional<GpuIdentity> query_gpu(std::string& error) {
        error = "this build has no CUDA support";
        return std::nullopt;
    }
#endif

    std::string GpuIdentity::uuid_hex() const {
        std::string hex;
        for (const auto byte : uuid)
            std::format_to(std::back_inserter(hex), "{:02x}", byte);
        return hex;
    }

    std::string GpuIdentity::visible_devices() const {
        const auto hex = uuid_hex();
        return std::format("{}-{}-{}-{}-{}-{}", mig ? "MIG" : "GPU", hex.substr(0, 8), hex.substr(8, 4),
                           hex.substr(12, 4), hex.substr(16, 4), hex.substr(20));
    }

    std::string fingerprint(const Inventory& inventory, const GpuIdentity& gpu) {
        std::string text = std::format("lfs-ptx-fingerprint\nschema={}\ninventory={}\ngpu={}:{}:{}\ndriver={}\n",
                                       kSchemaVersion, inventory.digest, gpu.uuid_hex(), gpu.sm, gpu.mig ? 1 : 0,
                                       gpu.driver);
        // Raw values: the driver, not this parser, decides what they mean.
        for (const char* const name : {"CUDA_CACHE_PATH", "CUDA_CACHE_MAXSIZE", "CUDA_CACHE_DISABLE", "CUDA_FORCE_JIT",
                                       "CUDA_FORCE_PTX_JIT", "CUDA_DISABLE_JIT", "CUDA_DISABLE_PTX_JIT"})
            std::format_to(std::back_inserter(text), "{}={}\n", name, env::value(name).value_or("<unset>"));
        return sha256_hex(text);
    }

    unsigned admit_threads(const std::uint64_t available_bytes, const unsigned hardware_threads) {
        constexpr std::uint64_t GiB = 1ull << 30;
        // Measured post-prune ptxas VmHWM under LPT scheduling:
        // ~0.8-1.0 GiB (1t), ~1.2-1.6 GiB (2t), ~1.8-2.7 GiB (4t), ~2.1-3.1 GiB (6t), ~2.5-3.3 GiB (8t).
        // Keep ~2x+ headroom so typical 16-32 GB Windows desktops scale cleanly without thrashing.
        const unsigned threads = available_bytes >= 10 * GiB  ? 8u
                                 : available_bytes >= 8 * GiB ? 6u
                                 : available_bytes >= 5 * GiB ? 4u
                                 : available_bytes >= 3 * GiB ? 2u
                                 : available_bytes >= 2 * GiB ? 1u
                                                              : 0u;
        return hardware_threads == 0 ? threads : std::min(threads, hardware_threads);
    }

    std::optional<std::uint64_t> available_host_memory() {
#ifdef _WIN32
        MEMORYSTATUSEX status{};
        status.dwLength = sizeof(status);
        if (!GlobalMemoryStatusEx(&status))
            return std::nullopt;
        return std::min<std::uint64_t>(status.ullAvailPhys, status.ullAvailPageFile);
#else
        std::optional<std::uint64_t> available;
        std::ifstream meminfo(lfs::core::native_fs::native_path("/proc/meminfo"));
        std::string key;
        std::string unit;
        for (std::uint64_t kib = 0; !available && meminfo >> key >> kib >> unit;)
            if (key == "MemAvailable:")
                available = kib * 1024;
        // cgroup v2: the tightest memory.max - memory.current up the hierarchy.
        std::ifstream cgroups(lfs::core::native_fs::native_path("/proc/self/cgroup"));
        for (std::string line; available && std::getline(cgroups, line);) {
            if (!line.starts_with("0::"))
                continue;
            for (std::filesystem::path group = line.substr(3);; group = group.parent_path()) {
                const auto dir = std::filesystem::path("/sys/fs/cgroup") / group.relative_path();
                std::ifstream max_file(lfs::core::native_fs::native_path(dir / "memory.max"));
                std::ifstream current_file(lfs::core::native_fs::native_path(dir / "memory.current"));
                std::string max_text;
                std::uint64_t limit = 0;
                std::uint64_t current = 0;
                if (max_file >> max_text && parse_number(std::string_view(max_text), limit) && current_file >> current)
                    available = std::min(*available, limit > current ? limit - current : 0);
                if (!group.has_relative_path() || group.parent_path() == group)
                    break;
            }
        }
        return available;
#endif
    }

    // ---- Stamps ----

    namespace {
        constexpr int kBackoffFailures = 2;
        constexpr auto kBackoffWindow = std::chrono::hours(24);

        std::filesystem::path stamp_file(const CacheStamp& stamp, const std::string_view extension) {
            return stamp.dir / std::format("lfs-ptx-{}.{}", std::string_view(stamp.fp).substr(0, 32), extension);
        }

        // "failures <count> <unix seconds of the last failure>"
        std::pair<int, std::int64_t> read_backoff(const CacheStamp& stamp) {
            std::ifstream file(lfs::core::native_fs::native_path(stamp_file(stamp, "backoff")));
            std::string key;
            int failures = 0;
            std::int64_t last = 0;
            if (!(file >> key >> failures >> last) || key != "failures" || failures < 0)
                return {0, 0};
            return {failures, last};
        }
    } // namespace

    bool CacheStamp::warm() const {
        std::error_code ec;
        return lfs::core::native_fs::is_regular_file(stamp_file(*this, "ok"), ec);
    }

    bool CacheStamp::write(const std::string_view summary) const {
        const auto target = stamp_file(*this, "ok");
        auto temporary = target;
        temporary += ".tmp";
        {
            std::ofstream file(lfs::core::native_fs::native_path(temporary), std::ios::binary | std::ios::trunc);
            if (!(file << summary) || !file.flush())
                return false;
        }
        std::error_code ec;
        lfs::core::native_fs::rename(temporary, target, ec);
        if (ec) {
            lfs::core::native_fs::remove(temporary, ec);
            return false;
        }
        return warm();
    }

    bool CacheStamp::backed_off(const std::chrono::system_clock::time_point now) const {
        const auto [failures, last] = read_backoff(*this);
        const auto since = now - std::chrono::system_clock::time_point(std::chrono::seconds(last));
        return failures >= kBackoffFailures && since >= std::chrono::seconds(0) && since < kBackoffWindow;
    }

    void CacheStamp::record_failure(const std::chrono::system_clock::time_point now) const {
        const int failures = std::min(read_backoff(*this).first + 1, 1 << 20);
        std::ofstream(lfs::core::native_fs::native_path(stamp_file(*this, "backoff")), std::ios::trunc) << std::format(
            "failures {} {}\n", failures, std::chrono::duration_cast<std::chrono::seconds>(now.time_since_epoch()).count());
    }

    void CacheStamp::clear_backoff() const {
        std::error_code ec;
        lfs::core::native_fs::remove(stamp_file(*this, "backoff"), ec);
    }

    // ---- Cache lock ----

    void CacheLock::release() {
        if (handle_ == -1)
            return;
#ifdef _WIN32
        OVERLAPPED overlapped{};
        UnlockFileEx(reinterpret_cast<HANDLE>(handle_), 0, 1, 0, &overlapped);
        CloseHandle(reinterpret_cast<HANDLE>(handle_));
#else
        ::close(static_cast<int>(handle_)); // closing the description drops the flock
#endif
        handle_ = -1;
    }

    CacheLock::Status CacheLock::acquire(const std::filesystem::path& path, const std::stop_token stop,
                                         const std::function<void()>& on_contended) {
        release();
#ifdef _WIN32
        const auto native_lock = lfs::core::native_fs::native_path(path);
        const HANDLE file = CreateFileW(native_lock.c_str(), GENERIC_READ | GENERIC_WRITE,
                                        FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, nullptr, OPEN_ALWAYS,
                                        FILE_ATTRIBUTE_NORMAL, nullptr);
        if (file == INVALID_HANDLE_VALUE)
            return Status::Error;
        handle_ = reinterpret_cast<std::intptr_t>(file);
        // 1 acquired, 0 held elsewhere, -1 error.
        const auto try_lock = [file] {
            OVERLAPPED overlapped{};
            if (LockFileEx(file, LOCKFILE_EXCLUSIVE_LOCK | LOCKFILE_FAIL_IMMEDIATELY, 0, 1, 0, &overlapped))
                return 1;
            const DWORD error = GetLastError();
            return error == ERROR_LOCK_VIOLATION || error == ERROR_IO_PENDING ? 0 : -1;
        };
#else
        const int fd = ::open(path.c_str(), O_RDWR | O_CREAT | O_CLOEXEC, 0644);
        if (fd < 0)
            return Status::Error;
        handle_ = fd;
        const auto try_lock = [fd] {
            if (flock(fd, LOCK_EX | LOCK_NB) == 0)
                return 1;
            return errno == EWOULDBLOCK || errno == EINTR ? 0 : -1;
        };
#endif
        std::mutex mutex;
        std::condition_variable_any wake;
        for (bool reported = false;;) {
            if (const int state = try_lock(); state != 0) {
                if (state < 0)
                    release();
                return state > 0 ? Status::Acquired : Status::Error;
            }
            if (!std::exchange(reported, true) && on_contended)
                on_contended();
            std::unique_lock lock(mutex);
            wake.wait_for(lock, stop, std::chrono::milliseconds(100), [] { return false; });
            if (stop.stop_requested()) {
                release();
                return Status::Cancelled;
            }
        }
    }

    // ---- Process supervision ----

    namespace {

        enum class Read { Data,
                          Empty,
                          Eof,
                          Error };

#ifdef _WIN32
        // Explicit sorted Unicode block: the inherited environment with the overrides replaced.
        std::vector<wchar_t> environment_block(const EnvOverrides& overrides) {
            // "=C:=C:\\dir" entries keep their leading '='.
            const auto name = [](const std::wstring& entry) { return entry.substr(0, entry.find(L'=', 1)); };
            const auto compare = [](const std::wstring& a, const std::wstring& b) {
                return CompareStringOrdinal(a.c_str(), -1, b.c_str(), -1, TRUE);
            };
            std::vector<std::wstring> entries;
            if (wchar_t* const strings = GetEnvironmentStringsW()) {
                for (const wchar_t* cursor = strings; *cursor; cursor += wcslen(cursor) + 1)
                    entries.emplace_back(cursor);
                FreeEnvironmentStringsW(strings);
            }
            for (const auto& [key, value] : overrides) {
                const auto wide = core::utf8_to_wstring(key);
                std::erase_if(entries, [&](const std::wstring& entry) { return compare(name(entry), wide) == CSTR_EQUAL; });
                entries.push_back(wide + L"=" + core::utf8_to_wstring(value));
            }
            std::ranges::sort(entries, [&](const auto& a, const auto& b) { return compare(name(a), name(b)) == CSTR_LESS_THAN; });
            std::vector<wchar_t> block;
            for (const auto& entry : entries)
                block.insert(block.end(), entry.c_str(), entry.c_str() + entry.size() + 1);
            block.resize(block.size() + (entries.empty() ? 2 : 1), L'\0');
            return block;
        }

        struct Child {
            HANDLE process = nullptr, thread = nullptr, job = nullptr, channel = nullptr;
            Child() = default;
            Child(const Child&) = delete;
            Child& operator=(const Child&) = delete;
            ~Child() {
                for (const HANDLE handle : {process, thread, job, channel})
                    if (handle)
                        CloseHandle(handle);
            }

            // The suspended child joins a kill-on-close job and only the pipe's write end crosses into it.
            bool start(std::vector<std::string> arguments, const EnvOverrides& overrides, const std::stop_token& stop,
                       std::string& error) {
                const auto fail = [&](const char* what, const DWORD code = GetLastError()) {
                    error = std::format("{} failed ({})", what, code);
                    return false;
                };
                SECURITY_ATTRIBUTES inherit{sizeof(inherit), nullptr, TRUE};
                HANDLE write_end = nullptr;
                if (!CreatePipe(&channel, &write_end, &inherit, 64 * 1024))
                    return fail("CreatePipe");
                const std::unique_ptr<void, decltype(&CloseHandle)> writer(write_end, &CloseHandle);
                SetHandleInformation(channel, HANDLE_FLAG_INHERIT, 0);
                SIZE_T size = 0;
                InitializeProcThreadAttributeList(nullptr, 1, 0, &size);
                std::vector<std::byte> storage(size);
                const auto attributes = reinterpret_cast<LPPROC_THREAD_ATTRIBUTE_LIST>(storage.data());
                if (!InitializeProcThreadAttributeList(attributes, 1, 0, &size))
                    return fail("InitializeProcThreadAttributeList");
                const bool listed = UpdateProcThreadAttribute(attributes, 0, PROC_THREAD_ATTRIBUTE_HANDLE_LIST, &write_end,
                                                              sizeof(write_end), nullptr, nullptr);
                arguments.push_back(std::format("channel={}", reinterpret_cast<std::uintptr_t>(write_end)));
                arguments.push_back(std::format("parent={}", GetCurrentProcessId()));
                const auto executable = core::getExecutablePath();
                auto command_line = python::detail::build_win32_cmdline(executable, arguments);
                auto environment = environment_block(overrides);
                STARTUPINFOEXW startup{};
                startup.StartupInfo.cb = sizeof(startup);
                startup.lpAttributeList = attributes;
                PROCESS_INFORMATION created{};
                const bool ok = listed && CreateProcessW(executable.c_str(), command_line.data(), nullptr, nullptr, TRUE,
                                                         CREATE_SUSPENDED | CREATE_UNICODE_ENVIRONMENT |
                                                             EXTENDED_STARTUPINFO_PRESENT | CREATE_NO_WINDOW,
                                                         environment.data(), nullptr, &startup.StartupInfo, &created);
                const DWORD create_error = ok ? ERROR_SUCCESS : GetLastError();
                DeleteProcThreadAttributeList(attributes);
                if (!ok)
                    return fail("CreateProcessW", create_error);
                process = created.hProcess;
                thread = created.hThread;
                // Resumed only when no cancellation arrived meanwhile; otherwise terminated suspended.
                const std::atomic<int> cancelled{stop.stop_requested() ? 1 : 0};
                if (const DWORD code = detail::prepare_batch_child(created, job, cancelled); code != ERROR_SUCCESS)
                    return fail("job object setup", code);
                return true;
            }

            Read read(char* const buffer, const std::size_t size, std::size_t& received) const {
                DWORD available = 0;
                DWORD got = 0;
                if (!PeekNamedPipe(channel, nullptr, 0, nullptr, &available, nullptr))
                    return GetLastError() == ERROR_BROKEN_PIPE ? Read::Eof : Read::Error;
                if (available == 0)
                    return Read::Empty;
                if (!ReadFile(channel, buffer, std::min<DWORD>(available, static_cast<DWORD>(size)), &got, nullptr))
                    return GetLastError() == ERROR_BROKEN_PIPE ? Read::Eof : Read::Error;
                received = got;
                return Read::Data;
            }
            bool exited() const { return WaitForSingleObject(process, 0) != WAIT_TIMEOUT; }
            void wait() const { WaitForSingleObject(process, 20); }
            // Everything in the job dies; the exit code of a child that had already exited survives.
            int kill_and_reap() const {
                detail::stop_batch_child(process, job, 1);
                WaitForSingleObject(process, 30000);
                DWORD code = 1;
                GetExitCodeProcess(process, &code);
                return static_cast<int>(code);
            }
        };
#else
        struct Child {
            pid_t pid = -1;
            int channel = -1;
            Child() = default;
            Child(const Child&) = delete;
            Child& operator=(const Child&) = delete;
            ~Child() {
                if (channel >= 0)
                    ::close(channel);
            }

            // Own process group, default signal dispositions, stdin/stdout on /dev/null and
            // nothing but the channel's write end beyond stderr.
            bool start(std::vector<std::string> arguments, const EnvOverrides& overrides, const std::stop_token&,
                       std::string& error) {
                const auto fail = [&](const char* what, const int code) {
                    error = std::format("{} failed: {}", what, std::generic_category().message(code));
                    return false;
                };
                constexpr int kChannelFd = 3;
                int fds[2];
#ifdef __linux__
                if (pipe2(fds, O_CLOEXEC) != 0)
                    return fail("pipe2", errno);
#else
                if (pipe(fds) != 0)
                    return fail("pipe", errno);
                if (fcntl(fds[0], F_SETFD, FD_CLOEXEC) != 0 || fcntl(fds[1], F_SETFD, FD_CLOEXEC) != 0) {
                    const int code = errno;
                    ::close(fds[0]);
                    ::close(fds[1]);
                    return fail("fcntl", code);
                }
#endif
                channel = fds[0];
                int write_end = fds[1];
                if (write_end == kChannelFd) { // dup2 onto itself would keep O_CLOEXEC
                    write_end = fcntl(fds[1], F_DUPFD_CLOEXEC, kChannelFd + 1);
                    ::close(fds[1]);
                }
                if (write_end < 0 || fcntl(channel, F_SETFL, O_NONBLOCK) != 0) {
                    const int code = errno;
                    if (write_end >= 0)
                        ::close(write_end);
                    return fail("pipe setup", code);
                }
                const auto executable = core::getExecutablePath();
                arguments.insert(arguments.begin(), executable.string());
                arguments.push_back(std::format("channel={}", kChannelFd));
                arguments.push_back(std::format("parent={}", getpid()));
                std::vector<std::string> environment;
                for (char** entry = environ; entry && *entry; ++entry) {
                    const std::string_view text(*entry);
                    if (std::ranges::none_of(overrides, [&](const auto& o) { return text.substr(0, text.find('=')) == o.first; }))
                        environment.emplace_back(text);
                }
                for (const auto& [key, value] : overrides)
                    environment.push_back(key + "=" + value);
                const auto pointers = [](std::vector<std::string>& strings) {
                    std::vector<char*> out;
                    for (auto& text : strings)
                        out.push_back(text.data());
                    out.push_back(nullptr);
                    return out;
                };
                auto argv = pointers(arguments);
                auto envp = pointers(environment);

                posix_spawn_file_actions_t actions;
                posix_spawnattr_t attributes;
                posix_spawn_file_actions_init(&actions);
                posix_spawnattr_init(&attributes);
                posix_spawn_file_actions_addopen(&actions, 0, "/dev/null", O_RDONLY, 0);
                posix_spawn_file_actions_addopen(&actions, 1, "/dev/null", O_WRONLY, 0);
                posix_spawn_file_actions_adddup2(&actions, write_end, kChannelFd);
#if defined(__GLIBC__) && (__GLIBC__ > 2 || (__GLIBC__ == 2 && __GLIBC_MINOR__ >= 34))
                posix_spawn_file_actions_addclosefrom_np(&actions, kChannelFd + 1);
#endif
                sigset_t none;
                sigset_t defaults;
                sigemptyset(&none);
                sigemptyset(&defaults);
                for (const int signal : {SIGPIPE, SIGINT, SIGTERM, SIGHUP, SIGQUIT})
                    sigaddset(&defaults, signal);
                posix_spawnattr_setflags(&attributes, POSIX_SPAWN_SETPGROUP | POSIX_SPAWN_SETSIGMASK | POSIX_SPAWN_SETSIGDEF);
                posix_spawnattr_setpgroup(&attributes, 0);
                posix_spawnattr_setsigmask(&attributes, &none);
                posix_spawnattr_setsigdefault(&attributes, &defaults);
                const int spawned = posix_spawn(&pid, executable.c_str(), &actions, &attributes, argv.data(), envp.data());
                posix_spawn_file_actions_destroy(&actions);
                posix_spawnattr_destroy(&attributes);
                ::close(write_end); // EOF arrives once the child and everything it started are gone
                return spawned == 0 || fail("posix_spawn", spawned);
            }

            Read read(char* const buffer, const std::size_t size, std::size_t& received) const {
                while (true) {
                    const auto got = ::read(channel, buffer, size);
                    if (got > 0) {
                        received = static_cast<std::size_t>(got);
                        return Read::Data;
                    }
                    if (got == 0)
                        return Read::Eof;
                    if (errno != EINTR)
                        return errno == EAGAIN || errno == EWOULDBLOCK ? Read::Empty : Read::Error;
                }
            }
            // Observed without reaping, so the group kill still reaches what the child left behind.
            bool exited() const {
                siginfo_t info{};
                while (waitid(P_PID, static_cast<id_t>(pid), &info, WEXITED | WNOHANG | WNOWAIT) != 0)
                    if (errno != EINTR)
                        return true; // reaped elsewhere: nothing is left to wait for
                return info.si_pid == pid;
            }
            void wait() const {
                pollfd readable{channel, POLLIN, 0};
                poll(&readable, 1, 20);
            }
            // Kill the whole group while the leader is still unreaped, then reap it.
            int kill_and_reap() const {
                detail::cleanup_batch_group(pid);
                kill(pid, SIGKILL);
                int status = 0;
                while (waitpid(pid, &status, 0) != pid)
                    if (errno != EINTR)
                        return -1;
                return WIFEXITED(status) ? WEXITSTATUS(status) : -1;
            }
        };
#endif

    } // namespace

    ChildRun run_child(const std::string_view mode_flag, const std::vector<std::string>& args,
                       const EnvOverrides& env_overrides, ProtocolParser& parser, const std::stop_token stop,
                       const std::function<void()>& on_records) {
        ChildRun run;
        if (stop.stop_requested()) {
            run.status = ChildRun::Status::Cancelled;
            return run;
        }
        std::vector<std::string> arguments{std::string(mode_flag)};
        arguments.insert(arguments.end(), args.begin(), args.end());
        Child child;
        if (!child.start(std::move(arguments), env_overrides, stop, run.error))
            return run;
        const auto end = [&](const ChildRun::Status status, std::string error = {}) {
            run.exit_code = child.kill_and_reap();
            run.status = status;
            run.error = std::move(error);
            return run;
        };
        // EOF normally ends the stream. A process the child left behind could keep the channel
        // open, so the child's own exit ends it as well, once the records it wrote are drained.
        char buffer[4096];
        for (bool exited = false;;) {
            if (stop.stop_requested())
                return end(ChildRun::Status::Cancelled);
            std::size_t received = 0;
            const Read state = child.read(buffer, sizeof(buffer), received);
            if (state == Read::Data) {
                const auto revision = parser.revision;
                if (!parser.feed(std::string_view(buffer, received)))
                    return end(ChildRun::Status::ProtocolError, parser.error);
                if (parser.revision != revision && on_records)
                    on_records();
                continue;
            }
            if (state == Read::Error)
                return end(ChildRun::Status::SystemError, "reading the progress channel failed");
            if (state == Read::Eof || exited)
                break;
            exited = child.exited();
            if (!exited)
                child.wait();
        }
        while (!child.exited()) {
            if (stop.stop_requested())
                return end(ChildRun::Status::Cancelled);
            std::this_thread::sleep_for(std::chrono::milliseconds(20));
        }
        return end(ChildRun::Status::Exited);
    }

    // ---- Orchestration ----

    const char* outcome_name(const Outcome outcome) {
        constexpr const char* kNames[] = {"warm", "complete", "disabled", "failed", "cancelled"};
        return kNames[static_cast<int>(outcome)];
    }

    namespace {

        bool child_succeeded(const ChildRun& run, ProtocolParser& parser) {
            return run.status == ChildRun::Status::Exited && parser.finish() && run.exit_code == WorkerSuccess &&
                   parser.failed == 0;
        }

        std::string child_failure(const char* const what, const ChildRun& run, const ProtocolParser& parser) {
            if (run.status != ChildRun::Status::Exited)
                return std::format("{} {}: {}", what,
                                   run.status == ChildRun::Status::SpawnFailed ? "could not start" : "failed", run.error);
            if (run.exit_code == WorkerJobsFailed || parser.failed > 0)
                return std::format("{}: {} of {} modules failed to compile", what, parser.failed, parser.jobs);
            switch (run.exit_code) {
            case WorkerDeviceMismatch: return std::format("{} could not select the application's GPU", what);
            case WorkerInventoryInvalid:
                return std::format("{}: the kernel inventory does not match the installed binaries", what);
            case WorkerDriverUnsupported:
                return std::format("{}: the CUDA driver lacks context-free library loading", what);
            default: break;
            }
            return parser.error.empty() ? std::format("{} exited with code {}", what, run.exit_code)
                                        : std::format("{}: {}", what, parser.error);
        }

    } // namespace

    Result precompile(const std::stop_token stop, const std::function<void(const vis::GpuProgress&)>& on_progress,
                      const bool ignore_backoff) {
        using Stage = vis::GpuPrepStage;
        const auto started = std::chrono::steady_clock::now();
        Result result;
        const auto finish = [&](const Outcome outcome, std::string detail = {}) {
            result.outcome = outcome;
            result.detail = std::move(detail);
            result.seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
            return result;
        };
        const auto publish = [&](const vis::GpuProgress& progress) {
            if (on_progress)
                on_progress(progress);
        };

        if (!env::flag("LFS_PTX_PRECOMPILE", true))
            return finish(Outcome::Disabled, "LFS_PTX_PRECOMPILE=0");
        if (env::flag("CUDA_CACHE_DISABLE", false))
            return finish(Outcome::Disabled, "CUDA_CACHE_DISABLE is set");
        if (env::flag("CUDA_DISABLE_JIT", false) || env::flag("CUDA_DISABLE_PTX_JIT", false))
            return finish(Outcome::Disabled, "CUDA JIT is disabled");
        if (const char* const problem = g_cache_problem.load())
            return finish(Outcome::Disabled, problem);
        const auto cache_dir = core::utf8_to_path(env::value("CUDA_CACHE_PATH").value_or(""));
        if (cache_dir.empty())
            return finish(Outcome::Disabled, "CUDA_CACHE_PATH is not set");

        const auto inventory = load_inventory(core::getExecutableDir() / kInventoryFileName);
        if (!inventory)
            return finish(Outcome::Failed, std::string(inventory.error().detail()));
        std::string error;
        const auto gpu = query_gpu(error);
        if (!gpu)
            return finish(Outcome::Failed, error);
        const CacheStamp stamp{cache_dir, fingerprint(*inventory, *gpu)};
        if (stamp.warm())
            return finish(Outcome::Warm);

        // Cold from here on; everything below is visible to the user.
        if (!ignore_backoff && stamp.backed_off(std::chrono::system_clock::now()))
            return finish(Outcome::Failed, "repeated failures; retrying after the backoff window");
        if (const auto limit = env::unsigned_integer<std::uint64_t>("CUDA_CACHE_MAXSIZE"); limit && *limit < (512ull << 20))
            LOG_WARN("CUDA_CACHE_MAXSIZE={} is too small to keep the prepared GPU kernels", *limit);
        const auto available = available_host_memory().value_or(0);
        const unsigned threads = admit_threads(available, std::thread::hardware_concurrency());
        if (threads == 0)
            return finish(Outcome::Failed, std::format("{:.1f} GiB of host memory available",
                                                       static_cast<double>(available) / (1ull << 30)));
        publish({.stage = Stage::Checking});

        std::error_code ec;
        lfs::core::native_fs::create_directories(cache_dir, ec);
        CacheLock lock;
        switch (lock.acquire(cache_dir / "lfs-ptx.lock", stop, [&] { publish({.stage = Stage::WaitingForLock}); })) {
        case CacheLock::Status::Acquired: break;
        case CacheLock::Status::Cancelled: return finish(Outcome::Cancelled);
        case CacheLock::Status::Error: return finish(Outcome::Failed, "cannot lock the CUDA kernel cache");
        }
        if (stamp.warm()) // another instance finished while this one waited
            return finish(Outcome::Warm);

        // Worker failures back off; cancellation and success never do.
        const auto fail = [&](std::string detail) {
            stamp.record_failure(std::chrono::system_clock::now());
            return finish(Outcome::Failed, std::move(detail));
        };
        const ProtocolParser::Expectation expectation{inventory->digest, gpu->uuid_hex(), gpu->sm};
        const std::vector<std::string> identity{std::format("v={}", kProtocolVersion), "uuid=" + gpu->uuid_hex(),
                                                std::format("sm={}", gpu->sm)};
        const std::pair<std::string, std::string> visibility{"CUDA_VISIBLE_DEVICES", gpu->visible_devices()};

        ProtocolParser parser(expectation);
        auto worker_args = identity;
        worker_args.insert(worker_args.begin() + 1, std::format("threads={}", threads));
        publish({.stage = Stage::Compiling});
        LOG_INFO("Preparing GPU kernels with {} worker thread{} ({:.1f} GiB host memory available)", threads,
                 threads == 1 ? "" : "s", static_cast<double>(available) / (1ull << 30));
        const auto run = run_child(kWorkerFlag, worker_args, {visibility}, parser, stop, [&] {
            publish({.fraction = parser.fraction(), .done = parser.done, .total = parser.jobs, .stage = Stage::Compiling});
        });
        result.jobs = parser.jobs;
        if (run.status == ChildRun::Status::Cancelled)
            return finish(Outcome::Cancelled);
        if (!child_succeeded(run, parser))
            return fail(child_failure("GPU kernel worker", run, parser));

        if (inventory->has_rdc) {
            // A fresh process links the relocatable SLAM modules through cudart
            // after the compiler worker has released its memory.
            publish({.fraction = 1.0f, .done = parser.jobs, .total = parser.jobs, .stage = Stage::Finalizing});
            ProtocolParser finalizer(expectation);
            const auto final_run =
                run_child(kFinalizeFlag, identity, {visibility, {"CUDA_MODULE_LOADING", "EAGER"}}, finalizer, stop, {});
            if (final_run.status == ChildRun::Status::Cancelled)
                return finish(Outcome::Cancelled);
            if (!child_succeeded(final_run, finalizer))
                return fail(child_failure("GPU kernel finalizer", final_run, finalizer));
        }

        const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
        if (!stamp.write(std::format("modules={} weight={} threads={} seconds={:.1f} inventory={}\n", parser.jobs,
                                     parser.total_weight, threads, seconds, inventory->digest)))
            return fail("cannot write the kernel cache stamp");
        stamp.clear_backoff();
        return finish(Outcome::Complete);
    }

    int run_warmup_command() {
        using Stage = vis::GpuPrepStage;
        std::optional<vis::GpuProgress> last;
        const auto result = precompile(
            {},
            [&](const vis::GpuProgress& progress) {
                const int percent = static_cast<int>(progress.fraction * 100.0f);
                if ((last && last->stage == progress.stage && static_cast<int>(last->fraction * 100.0f) == percent) ||
                    (progress.stage == Stage::Compiling && progress.total == 0))
                    return;
                last = progress;
                switch (progress.stage) {
                case Stage::Checking: std::println("Checking GPU kernels"); break;
                case Stage::WaitingForLock:
                    std::println("Waiting for another LichtFeld Studio instance to prepare GPU kernels");
                    break;
                case Stage::Compiling:
                    std::println("Preparing GPU kernels: {}/{} modules ({}%)", progress.done, progress.total, percent);
                    break;
                case Stage::Finalizing: std::println("Finalizing SLAM kernels"); break;
                }
                std::fflush(stdout);
            },
            true);
        std::println("GPU kernel preparation {} ({} modules, {:.1f} s){}{}", outcome_name(result.outcome), result.jobs,
                     result.seconds, result.detail.empty() ? "" : ": ", result.detail);
        std::fflush(stdout);
        return result.outcome == Outcome::Failed || result.outcome == Outcome::Cancelled ? 1 : 0;
    }

} // namespace lfs::app::ptx
