/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "gui/utils/native_thumbnailer.hpp"

#include "core/environment.hpp"
#include "core/executable_path.hpp"
#include "core/logger.hpp"
#include "core/native_fs.hpp"
#include "core/path_utils.hpp"
#include "preferences.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cctype>
#include <chrono>
#include <cstring>
#include <format>
#include <fstream>
#include <memory>
#include <sstream>
#include <system_error>
#include <utility>

#ifdef _WIN32
#include <knownfolders.h>
#include <shlobj.h>
#include <windows.h>
#elif defined(__linux__)
#include <cerrno>
#include <csignal>
#include <fcntl.h>
#include <sys/file.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <sys/wait.h>
#include <unistd.h>
#endif

#ifndef LFS_STUDIO_VERSION
#define LFS_STUDIO_VERSION "0.0.0"
#endif

namespace lfs::vis::gui {

    namespace {

        constexpr std::size_t kMaxMetadataFileBytes = 1024u * 1024u;

        std::atomic<std::uint64_t> g_stage_sequence{0};
        // Serializes active controller access AND preference-persistence + worker-scheduling order.
        std::mutex g_active_controller_mutex;
        NativeThumbnailerController* g_active_controller = nullptr;

        [[nodiscard]] bool isSafeModeActive() {
            return lfs::core::environment::flag("LFS_SAFE_MODE", false);
        }

        [[nodiscard]] bool isHeadlessModeActive() {
            return lfs::core::environment::flag("LFS_HEADLESS", false);
        }

        [[nodiscard]] bool isIsolatedProfileWithoutOverride() {
            const auto custom_home = lfs::core::environment::value("LFS_HOME");
            if (!custom_home || custom_home->empty())
                return false;
#ifdef _WIN32
            const auto override_dir = lfs::core::environment::value("LFS_THUMBNAIL_PROVIDER_DIR");
            return !override_dir || override_dir->empty();
#elif defined(__linux__)
            const auto override_xdg = lfs::core::environment::value("LFS_THUMBNAIL_XDG_DATA_HOME");
            const auto allow_custom = lfs::core::environment::flag("LFS_THUMBNAIL_ALLOW_CUSTOM_HOME", false);
            return (!override_xdg || override_xdg->empty()) && !allow_custom;
#else
            return true;
#endif
        }

        [[nodiscard]] bool platformSupported() noexcept {
#if defined(_WIN32) || defined(__linux__)
            return true;
#else
            return false;
#endif
        }

        // Pure in-memory initial status with ZERO disk, registry, PATH, or SHA-256 work on the UI thread.
        [[nodiscard]] NativeThumbnailerStatus makeInitialInMemoryStatus() noexcept {
            NativeThumbnailerStatus status;
            status.supported = platformSupported();
            status.safe_mode = isSafeModeActive();
            status.licht_enabled = true;
            status.pending = status.supported && !status.safe_mode;
            status.state = status.supported ? NativeThumbnailerState::Pending : NativeThumbnailerState::Unsupported;
            status.status_key = std::string(nativeThumbnailerStatusKey(status.state));
            return status;
        }

        [[nodiscard]] NativeThumbnailerStatus makeCancelledStatus(const bool licht_enabled,
                                                                  const bool safe_mode) noexcept {
            NativeThumbnailerStatus status;
            status.supported = platformSupported();
            status.safe_mode = safe_mode;
            status.licht_enabled = licht_enabled;
            status.state = licht_enabled ? NativeThumbnailerState::Pending : NativeThumbnailerState::Disabled;
            status.status_key = std::string(nativeThumbnailerStatusKey(status.state));
            return status;
        }

        [[nodiscard]] bool canMutateDesktopIntegration() {
            return platformSupported() &&
                   detail::autoSyncAllowed(isSafeModeActive(), isHeadlessModeActive(), canPersistPreferences(),
                                           isIsolatedProfileWithoutOverride());
        }

        [[nodiscard]] std::uint64_t currentPid() noexcept {
#ifdef _WIN32
            return static_cast<std::uint64_t>(::GetCurrentProcessId());
#else
            return static_cast<std::uint64_t>(::getpid());
#endif
        }

        [[nodiscard]] std::string toLowerAscii(std::string_view input) {
            std::string out;
            out.reserve(input.size());
            for (const unsigned char ch : input)
                out.push_back(static_cast<char>(std::tolower(ch)));
            return out;
        }

        [[nodiscard]] bool isReparseOrSymlink(const std::filesystem::path& path) {
#ifdef _WIN32
            const auto native = lfs::core::native_fs::native_path(path);
            const DWORD attrs = ::GetFileAttributesW(native.c_str());
            if (attrs == INVALID_FILE_ATTRIBUTES)
                return false;
            return (attrs & FILE_ATTRIBUTE_REPARSE_POINT) != 0;
#else
            std::error_code ec;
            const auto status = lfs::core::native_fs::symlink_status(path, ec);
            if (ec)
                return false;
            return status.type() == std::filesystem::file_type::symlink;
#endif
        }

        [[nodiscard]] bool isVerifiedRegularFile(const std::filesystem::path& file_path,
                                                 const std::string_view expected_sha256,
                                                 std::stop_token stop = {}) {
            if (stop.stop_requested())
                return false;
            if (isReparseOrSymlink(file_path.parent_path()) || isReparseOrSymlink(file_path))
                return false;
            std::error_code ec;
            if (!lfs::core::native_fs::is_regular_file(file_path, ec) || ec)
                return false;
            const auto actual = detail::sha256File(file_path, stop);
            return actual.has_value() && *actual == expected_sha256;
        }

        // Safely delete a directory only if neither the directory nor any immediate child is a reparse point/symlink.
        void removeDirectoryIfSafe(const std::filesystem::path& dir_path, std::stop_token stop = {}) {
            if (stop.stop_requested())
                return;
            if (isReparseOrSymlink(dir_path))
                return;
            std::error_code ec;
            if (!lfs::core::native_fs::is_directory(dir_path, ec) || ec)
                return;
            std::error_code child_ec;
            for (std::filesystem::directory_iterator cit(lfs::core::native_fs::traversal_path(dir_path), child_ec),
                 cend;
                 !child_ec && cit != cend; cit.increment(child_ec)) {
                if (stop.stop_requested())
                    return;
                const auto child_path = lfs::core::native_fs::entry_path(dir_path, cit->path());
                if (isReparseOrSymlink(child_path))
                    return;
                std::error_code sub_ec;
                if (lfs::core::native_fs::is_directory(child_path, sub_ec) && !sub_ec)
                    return;
            }
            if (child_ec || stop.stop_requested())
                return;
            std::error_code rm_ec;
            lfs::core::native_fs::remove_all(dir_path, rm_ec);
        }

        // Non-blocking regular-file reader (rejects symlinks, reparse points, and FIFOs; checks stop_token per chunk).
        [[nodiscard]] bool readAllTextFile(const std::filesystem::path& path,
                                           std::string& out,
                                           std::stop_token stop = {}) {
            out.clear();
            if (stop.stop_requested())
                return false;
#ifdef __linux__
            const int fd = ::open(path.c_str(), O_RDONLY | O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC);
            if (fd < 0)
                return false;
            struct stat st {};
            if (::fstat(fd, &st) != 0 || !S_ISREG(st.st_mode) || st.st_size < 0 ||
                static_cast<std::uint64_t>(st.st_size) > kMaxMetadataFileBytes) {
                ::close(fd);
                return false;
            }
            out.reserve(static_cast<std::size_t>(st.st_size));
            std::array<char, 16384> buf{};
            while (true) {
                if (stop.stop_requested()) {
                    ::close(fd);
                    out.clear();
                    return false;
                }
                const ssize_t n = ::read(fd, buf.data(), buf.size());
                if (n < 0) {
                    if (errno == EINTR)
                        continue;
                    ::close(fd);
                    out.clear();
                    return false;
                }
                if (n == 0)
                    break;
                if (out.size() + static_cast<std::size_t>(n) > kMaxMetadataFileBytes) {
                    ::close(fd);
                    out.clear();
                    return false;
                }
                out.append(buf.data(), static_cast<std::size_t>(n));
            }
            ::close(fd);
            return true;
#else
            if (isReparseOrSymlink(path))
                return false;
            std::error_code ec;
            if (!lfs::core::native_fs::is_regular_file(path, ec) || ec)
                return false;
            std::ifstream stream(lfs::core::native_fs::native_path(path), std::ios::binary);
            if (!stream)
                return false;
            std::array<char, 16384> buf{};
            while (stream) {
                if (stop.stop_requested()) {
                    out.clear();
                    return false;
                }
                stream.read(buf.data(), static_cast<std::streamsize>(buf.size()));
                const auto got = stream.gcount();
                if (got > 0) {
                    if (out.size() + static_cast<std::size_t>(got) > kMaxMetadataFileBytes) {
                        out.clear();
                        return false;
                    }
                    out.append(buf.data(), static_cast<std::size_t>(got));
                }
            }
            if (!stream.eof()) {
                out.clear();
                return false;
            }
            return true;
#endif
        }

        [[nodiscard]] bool writeBytesAtomically(const std::filesystem::path& destination,
                                                const void* data,
                                                const std::size_t size,
                                                const bool executable,
                                                std::string& out_error,
                                                std::stop_token stop = {}) {
            if (stop.stop_requested()) {
                out_error = "cancelled";
                return false;
            }
            std::error_code ec;
            const auto parent = destination.parent_path();
            if (parent.empty()) {
                out_error = "destination has no parent directory";
                return false;
            }
            if (isReparseOrSymlink(parent)) {
                out_error = "destination parent is a symlink or reparse point";
                return false;
            }
            lfs::core::native_fs::create_directories(parent, ec);
            if (ec) {
                out_error = ec.message();
                return false;
            }
            if (isReparseOrSymlink(destination)) {
                out_error = "destination is a symlink or reparse point";
                return false;
            }
            if (stop.stop_requested()) {
                out_error = "cancelled";
                return false;
            }

            const auto seq = g_stage_sequence.fetch_add(1, std::memory_order_relaxed);
            const auto ticks = std::chrono::steady_clock::now().time_since_epoch().count();
            const auto tmp = parent / std::format(".{}.tmp-{}-{}-{}",
                                                  lfs::core::path_to_utf8(destination.filename()),
                                                  currentPid(), ticks, seq);

#ifdef __linux__
            const int fd = ::open(tmp.c_str(), O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW | O_CLOEXEC,
                                  executable ? 0755 : 0644);
            if (fd < 0) {
                out_error = std::system_category().message(errno);
                return false;
            }
            const auto* bytes = static_cast<const std::uint8_t*>(data);
            std::size_t written = 0;
            while (written < size) {
                if (stop.stop_requested()) {
                    out_error = "cancelled";
                    ::close(fd);
                    ::unlink(tmp.c_str());
                    return false;
                }
                const std::size_t slice = std::min<std::size_t>(size - written, 65536u);
                const ssize_t n = ::write(fd, bytes + written, slice);
                if (n < 0) {
                    if (errno == EINTR)
                        continue;
                    out_error = std::system_category().message(errno);
                    ::close(fd);
                    ::unlink(tmp.c_str());
                    return false;
                }
                written += static_cast<std::size_t>(n);
            }
            if (stop.stop_requested()) {
                out_error = "cancelled";
                ::close(fd);
                ::unlink(tmp.c_str());
                return false;
            }
            if (::fchmod(fd, executable ? 0755 : 0644) != 0 || ::fsync(fd) != 0) {
                out_error = std::system_category().message(errno);
                ::close(fd);
                ::unlink(tmp.c_str());
                return false;
            }
            if (::close(fd) != 0) {
                out_error = std::system_category().message(errno);
                ::unlink(tmp.c_str());
                return false;
            }
            if (stop.stop_requested()) {
                out_error = "cancelled";
                ::unlink(tmp.c_str());
                return false;
            }
            if (::rename(tmp.c_str(), destination.c_str()) != 0) {
                out_error = std::system_category().message(errno);
                ::unlink(tmp.c_str());
                return false;
            }
            return true;
#else
            (void)executable;
            {
                std::ofstream out(lfs::core::native_fs::native_path(tmp), std::ios::binary | std::ios::trunc);
                if (!out) {
                    out_error = "unable to create temporary file";
                    return false;
                }
                const auto* bytes = static_cast<const char*>(data);
                std::size_t written = 0;
                while (written < size) {
                    if (stop.stop_requested()) {
                        out.close();
                        std::error_code rm_ec;
                        lfs::core::native_fs::remove(tmp, rm_ec);
                        out_error = "cancelled";
                        return false;
                    }
                    const std::size_t slice = std::min<std::size_t>(size - written, 65536u);
                    out.write(bytes + written, static_cast<std::streamsize>(slice));
                    if (!out) {
                        out.close();
                        std::error_code rm_ec;
                        lfs::core::native_fs::remove(tmp, rm_ec);
                        out_error = "unable to write temporary file";
                        return false;
                    }
                    written += slice;
                }
                out.flush();
                if (!out) {
                    out.close();
                    std::error_code rm_ec;
                    lfs::core::native_fs::remove(tmp, rm_ec);
                    out_error = "unable to flush temporary file";
                    return false;
                }
            }
            if (stop.stop_requested()) {
                std::error_code rm_ec;
                lfs::core::native_fs::remove(tmp, rm_ec);
                out_error = "cancelled";
                return false;
            }
#ifdef _WIN32
            if (!::MoveFileExW(lfs::core::native_fs::native_path(tmp).c_str(),
                               lfs::core::native_fs::native_path(destination).c_str(),
                               MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH)) {
                out_error = std::system_category().message(static_cast<int>(::GetLastError()));
                std::error_code rm_ec;
                lfs::core::native_fs::remove(tmp, rm_ec);
                return false;
            }
            return true;
#else
            lfs::core::native_fs::rename(tmp, destination, ec);
            if (ec) {
                out_error = ec.message();
                std::error_code rm_ec;
                lfs::core::native_fs::remove(tmp, rm_ec);
                return false;
            }
            return true;
#endif
#endif
        }

        [[nodiscard]] bool copyFileBytes(const std::filesystem::path& source,
                                         const std::filesystem::path& destination,
                                         const bool executable,
                                         std::string& out_error,
                                         std::stop_token stop = {}) {
            if (stop.stop_requested()) {
                out_error = "cancelled";
                return false;
            }
            std::vector<std::uint8_t> buffer;
#ifdef __linux__
            const int fd = ::open(source.c_str(), O_RDONLY | O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC);
            if (fd < 0) {
                out_error = "unable to open source binary";
                return false;
            }
            struct stat st {};
            if (::fstat(fd, &st) != 0 || !S_ISREG(st.st_mode) || st.st_size < 0) {
                ::close(fd);
                out_error = "source binary is not a regular file";
                return false;
            }
            buffer.reserve(static_cast<std::size_t>(st.st_size));
            std::array<std::uint8_t, 65536> chunk{};
            while (true) {
                if (stop.stop_requested()) {
                    ::close(fd);
                    out_error = "cancelled";
                    return false;
                }
                const ssize_t got = ::read(fd, chunk.data(), chunk.size());
                if (got < 0) {
                    if (errno == EINTR)
                        continue;
                    ::close(fd);
                    out_error = "error reading source binary";
                    return false;
                }
                if (got == 0)
                    break;
                buffer.insert(buffer.end(), chunk.begin(), chunk.begin() + got);
            }
            ::close(fd);
#else
            if (isReparseOrSymlink(source)) {
                out_error = "source binary is a symlink or reparse point";
                return false;
            }
            std::error_code src_ec;
            if (!lfs::core::native_fs::is_regular_file(source, src_ec) || src_ec) {
                out_error = "source binary is not a regular file";
                return false;
            }
            std::ifstream in(lfs::core::native_fs::native_path(source), std::ios::binary);
            if (!in) {
                out_error = "unable to open source binary";
                return false;
            }
            std::array<char, 65536> chunk{};
            while (in) {
                if (stop.stop_requested()) {
                    out_error = "cancelled";
                    return false;
                }
                in.read(chunk.data(), static_cast<std::streamsize>(chunk.size()));
                const auto got = in.gcount();
                if (got > 0) {
                    const auto old_size = buffer.size();
                    buffer.resize(old_size + static_cast<std::size_t>(got));
                    std::memcpy(buffer.data() + old_size, chunk.data(), static_cast<std::size_t>(got));
                }
            }
            if (!in.eof()) {
                out_error = "error reading source binary";
                return false;
            }
#endif
            return writeBytesAtomically(destination, buffer.data(), buffer.size(), executable, out_error, stop);
        }

        enum class LockResult : std::uint8_t {
            Acquired,
            Cancelled,
            Failed,
        };

        class InterprocessLock {
        public:
            InterprocessLock() = default;
            ~InterprocessLock() { release(); }

            InterprocessLock(const InterprocessLock&) = delete;
            InterprocessLock& operator=(const InterprocessLock&) = delete;

            [[nodiscard]] LockResult acquire(const std::filesystem::path& lock_file, std::stop_token stop) {
                release();
                if (stop.stop_requested())
                    return LockResult::Cancelled;
                if (lock_file.empty())
                    return LockResult::Failed;
#ifdef _WIN32
                const std::string key_utf8 = lfs::core::path_to_utf8(lock_file.lexically_normal());
                const std::string hash = detail::sha256Hex(std::span<const std::uint8_t>(
                    reinterpret_cast<const std::uint8_t*>(key_utf8.data()), key_utf8.size()));
                const std::wstring name =
                    L"Local\\LichtFeldStudio_ThumbLock_" +
                    std::wstring(hash.begin(), hash.begin() + std::min<std::size_t>(16, hash.size()));
                mutex_ = ::CreateMutexW(nullptr, FALSE, name.c_str());
                if (!mutex_)
                    return LockResult::Failed;
                const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
                while (!stop.stop_requested() && std::chrono::steady_clock::now() < deadline) {
                    const DWORD wait = ::WaitForSingleObject(mutex_, 10);
                    if (wait == WAIT_OBJECT_0 || wait == WAIT_ABANDONED) {
                        locked_ = true;
                        return LockResult::Acquired;
                    }
                    if (wait != WAIT_TIMEOUT)
                        break;
                }
                const bool cancelled = stop.stop_requested();
                ::CloseHandle(mutex_);
                mutex_ = nullptr;
                return cancelled ? LockResult::Cancelled : LockResult::Failed;
#elif defined(__linux__)
                std::error_code ec;
                const auto parent = lock_file.parent_path();
                if (parent.empty() || isReparseOrSymlink(parent))
                    return LockResult::Failed;
                lfs::core::native_fs::create_directories(parent, ec);
                if (ec)
                    return LockResult::Failed;
                fd_ = ::open(lock_file.c_str(), O_CREAT | O_RDWR | O_NOFOLLOW | O_CLOEXEC, 0600);
                if (fd_ < 0)
                    return LockResult::Failed;
                const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
                while (!stop.stop_requested() && std::chrono::steady_clock::now() < deadline) {
                    if (::flock(fd_, LOCK_EX | LOCK_NB) == 0) {
                        locked_ = true;
                        return LockResult::Acquired;
                    }
                    if (errno != EWOULDBLOCK && errno != EINTR)
                        break;
                    std::this_thread::sleep_for(std::chrono::milliseconds(10));
                }
                const bool cancelled = stop.stop_requested();
                ::close(fd_);
                fd_ = -1;
                return cancelled ? LockResult::Cancelled : LockResult::Failed;
#else
                (void)lock_file;
                (void)stop;
                return LockResult::Acquired;
#endif
            }

            void release() {
#ifdef _WIN32
                if (mutex_) {
                    if (locked_)
                        ::ReleaseMutex(mutex_);
                    ::CloseHandle(mutex_);
                    mutex_ = nullptr;
                }
                locked_ = false;
#elif defined(__linux__)
                if (fd_ >= 0) {
                    if (locked_)
                        ::flock(fd_, LOCK_UN);
                    ::close(fd_);
                    fd_ = -1;
                }
                locked_ = false;
#endif
            }

        private:
#ifdef _WIN32
            HANDLE mutex_ = nullptr;
#elif defined(__linux__)
            int fd_ = -1;
#endif
            bool locked_ = false;
        };

        // SHA-256 (FIPS 180-4) implementation with zero external library dependencies.
        struct Sha256State {
            std::array<std::uint32_t, 8> h = {
                0x6a09e667u,
                0xbb67ae85u,
                0x3c6ef372u,
                0xa54ff53au,
                0x510e527fu,
                0x9b05688cu,
                0x1f83d9abu,
                0x5be0cd19u,
            };
            std::array<std::uint8_t, 64> block{};
            std::size_t block_len = 0;
            std::uint64_t total_bits = 0;

            static constexpr std::array<std::uint32_t, 64> kK = {
                0x428a2f98u,
                0x71374491u,
                0xb5c0fbcfu,
                0xe9b5dba5u,
                0x3956c25bu,
                0x59f111f1u,
                0x923f82a4u,
                0xab1c5ed5u,
                0xd807aa98u,
                0x12835b01u,
                0x243185beu,
                0x550c7dc3u,
                0x72be5d74u,
                0x80deb1feu,
                0x9bdc06a7u,
                0xc19bf174u,
                0xe49b69c1u,
                0xefbe4786u,
                0x0fc19dc6u,
                0x240ca1ccu,
                0x2de92c6fu,
                0x4a7484aau,
                0x5cb0a9dcu,
                0x76f988dau,
                0x983e5152u,
                0xa831c66du,
                0xb00327c8u,
                0xbf597fc7u,
                0xc6e00bf3u,
                0xd5a79147u,
                0x06ca6351u,
                0x14292967u,
                0x27b70a85u,
                0x2e1b2138u,
                0x4d2c6dfcu,
                0x53380d13u,
                0x650a7354u,
                0x766a0abbu,
                0x81c2c92eu,
                0x92722c85u,
                0xa2bfe8a1u,
                0xa81a664bu,
                0xc24b8b70u,
                0xc76c51a3u,
                0xd192e819u,
                0xd6990624u,
                0xf40e3585u,
                0x106aa070u,
                0x19a4c116u,
                0x1e376c08u,
                0x2748774cu,
                0x34b0bcb5u,
                0x391c0cb3u,
                0x4ed8aa4au,
                0x5b9cca4fu,
                0x682e6ff3u,
                0x748f82eeu,
                0x78a5636fu,
                0x84c87814u,
                0x8cc70208u,
                0x90befffau,
                0xa4506cebu,
                0xbef9a3f7u,
                0xc67178f2u,
            };

            static constexpr std::uint32_t rotr(const std::uint32_t x, const unsigned n) noexcept {
                return (x >> n) | (x << (32u - n));
            }

            void processBlock(const std::uint8_t* p) noexcept {
                std::array<std::uint32_t, 64> w{};
                for (std::size_t i = 0; i < 16; ++i) {
                    w[i] = (static_cast<std::uint32_t>(p[i * 4]) << 24) |
                           (static_cast<std::uint32_t>(p[i * 4 + 1]) << 16) |
                           (static_cast<std::uint32_t>(p[i * 4 + 2]) << 8) |
                           static_cast<std::uint32_t>(p[i * 4 + 3]);
                }
                for (std::size_t i = 16; i < 64; ++i) {
                    const std::uint32_t s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
                    const std::uint32_t s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
                    w[i] = w[i - 16] + s0 + w[i - 7] + s1;
                }
                auto [a, b, c, d, e, f, g, hh] = h;
                for (std::size_t i = 0; i < 64; ++i) {
                    const std::uint32_t S1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
                    const std::uint32_t ch = (e & f) ^ ((~e) & g);
                    const std::uint32_t temp1 = hh + S1 + ch + kK[i] + w[i];
                    const std::uint32_t S0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
                    const std::uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
                    const std::uint32_t temp2 = S0 + maj;
                    hh = g;
                    g = f;
                    f = e;
                    e = d + temp1;
                    d = c;
                    c = b;
                    b = a;
                    a = temp1 + temp2;
                }
                h[0] += a;
                h[1] += b;
                h[2] += c;
                h[3] += d;
                h[4] += e;
                h[5] += f;
                h[6] += g;
                h[7] += hh;
            }

            void update(const std::uint8_t* data, std::size_t len) noexcept {
                total_bits += static_cast<std::uint64_t>(len) * 8u;
                while (len > 0) {
                    const std::size_t take = std::min(len, 64u - block_len);
                    std::memcpy(block.data() + block_len, data, take);
                    block_len += take;
                    data += take;
                    len -= take;
                    if (block_len == 64) {
                        processBlock(block.data());
                        block_len = 0;
                    }
                }
            }

            [[nodiscard]] std::string finalizeHex() noexcept {
                block[block_len++] = 0x80u;
                if (block_len > 56) {
                    std::memset(block.data() + block_len, 0, 64u - block_len);
                    processBlock(block.data());
                    block_len = 0;
                }
                std::memset(block.data() + block_len, 0, 56u - block_len);
                for (int i = 0; i < 8; ++i)
                    block[56 + i] = static_cast<std::uint8_t>((total_bits >> ((7 - i) * 8)) & 0xFFu);
                processBlock(block.data());

                static constexpr char kHex[] = "0123456789abcdef";
                std::string out;
                out.reserve(64);
                for (const std::uint32_t word : h) {
                    for (int shift = 28; shift >= 0; shift -= 4)
                        out.push_back(kHex[(word >> shift) & 0xFu]);
                }
                return out;
            }
        };

#ifdef _WIN32
        constexpr wchar_t kLichtClsidW[] = L"{A7B4F2E1-6C89-4D3A-9B12-4E8F5A1C3D70}";
        constexpr wchar_t kClsidKeyW[] = L"Software\\Classes\\CLSID\\{A7B4F2E1-6C89-4D3A-9B12-4E8F5A1C3D70}";
        constexpr wchar_t kInprocKeyW[] =
            L"Software\\Classes\\CLSID\\{A7B4F2E1-6C89-4D3A-9B12-4E8F5A1C3D70}\\InprocServer32";
        constexpr wchar_t kLichtShellExKeyW[] =
            L"Software\\Classes\\.licht\\ShellEx\\{E357FCCD-A995-4576-B01F-234630154E96}";
        constexpr wchar_t kLichtProviderNameW[] = L"LichtFeld Studio Project Thumbnail Provider";
        constexpr wchar_t kThreadingModelW[] = L"Apartment";
        constexpr char kWindowsDllFilename[] = "LichtFeldThumbnail.dll";

        enum class RegQueryStatus : std::uint8_t {
            Found,
            NotFound,
            Error,
        };

        struct CoTaskMemDeleter {
            void operator()(PWSTR ptr) const noexcept {
                if (ptr)
                    ::CoTaskMemFree(ptr);
            }
        };

        [[nodiscard]] bool equalsIgnoreCaseW(std::wstring_view a, std::wstring_view b) {
            if (a.size() != b.size())
                return false;
            for (std::size_t i = 0; i < a.size(); ++i) {
                if (::towlower(a[i]) != ::towlower(b[i]))
                    return false;
            }
            return true;
        }

        [[nodiscard]] RegQueryStatus regKeyExistsW(HKEY parent, const wchar_t* subkey) {
            HKEY key = nullptr;
            const LONG res = ::RegOpenKeyExW(parent, subkey, 0, KEY_READ, &key);
            if (res == ERROR_SUCCESS) {
                ::RegCloseKey(key);
                return RegQueryStatus::Found;
            }
            if (res == ERROR_FILE_NOT_FOUND || res == ERROR_PATH_NOT_FOUND)
                return RegQueryStatus::NotFound;
            return RegQueryStatus::Error;
        }

        [[nodiscard]] RegQueryStatus queryRegStringW(HKEY parent, const wchar_t* subkey, const wchar_t* value_name,
                                                     std::wstring& out) {
            out.clear();
            HKEY key = nullptr;
            const LONG open_res = ::RegOpenKeyExW(parent, subkey, 0, KEY_READ, &key);
            if (open_res == ERROR_FILE_NOT_FOUND || open_res == ERROR_PATH_NOT_FOUND)
                return RegQueryStatus::NotFound;
            if (open_res != ERROR_SUCCESS)
                return RegQueryStatus::Error;

            DWORD type = 0;
            DWORD size = 0;
            const LONG q1 = ::RegQueryValueExW(key, value_name, nullptr, &type, nullptr, &size);
            if (q1 == ERROR_FILE_NOT_FOUND) {
                ::RegCloseKey(key);
                return RegQueryStatus::NotFound;
            }
            if (q1 != ERROR_SUCCESS || (type != REG_SZ && type != REG_EXPAND_SZ) || (size % sizeof(wchar_t)) != 0) {
                ::RegCloseKey(key);
                return RegQueryStatus::Error;
            }
            out.resize(size / sizeof(wchar_t));
            DWORD type2 = 0;
            DWORD bytes_read = static_cast<DWORD>(out.size() * sizeof(wchar_t));
            const LONG q2 = ::RegQueryValueExW(key, value_name, nullptr, &type2,
                                               reinterpret_cast<BYTE*>(out.data()), &bytes_read);
            ::RegCloseKey(key);
            if (q2 != ERROR_SUCCESS || (type2 != REG_SZ && type2 != REG_EXPAND_SZ) ||
                (bytes_read % sizeof(wchar_t)) != 0) {
                out.clear();
                return RegQueryStatus::Error;
            }
            out.resize(bytes_read / sizeof(wchar_t));
            while (!out.empty() && out.back() == L'\0')
                out.pop_back();
            return RegQueryStatus::Found;
        }

        [[nodiscard]] bool setRegStringIfChangedW(HKEY parent, const wchar_t* subkey, const wchar_t* value_name,
                                                  const std::wstring& data, bool& changed) {
            std::wstring current;
            const auto q = queryRegStringW(parent, subkey, value_name, current);
            if (q == RegQueryStatus::Error)
                return false;
            if (q == RegQueryStatus::Found && current == data)
                return true;
            HKEY key = nullptr;
            LONG res = ::RegCreateKeyExW(parent, subkey, 0, nullptr, 0, KEY_SET_VALUE, nullptr, &key, nullptr);
            if (res != ERROR_SUCCESS)
                return false;
            res = ::RegSetValueExW(key, value_name, 0, REG_SZ,
                                   reinterpret_cast<const BYTE*>(data.c_str()),
                                   static_cast<DWORD>((data.size() + 1) * sizeof(wchar_t)));
            ::RegCloseKey(key);
            if (res == ERROR_SUCCESS) {
                changed = true;
                return true;
            }
            return false;
        }

        [[nodiscard]] bool deleteRegValueIfExistsW(HKEY parent, const wchar_t* subkey, const wchar_t* value_name) {
            HKEY key = nullptr;
            const LONG open_res = ::RegOpenKeyExW(parent, subkey, 0, KEY_SET_VALUE, &key);
            if (open_res == ERROR_FILE_NOT_FOUND || open_res == ERROR_PATH_NOT_FOUND)
                return true;
            if (open_res != ERROR_SUCCESS)
                return false;
            const LONG del_res = ::RegDeleteValueW(key, value_name);
            ::RegCloseKey(key);
            return del_res == ERROR_SUCCESS || del_res == ERROR_FILE_NOT_FOUND;
        }

        [[nodiscard]] bool deleteRegTreeIfExistsW(HKEY parent, const wchar_t* subkey, bool& changed) {
            const auto exists = regKeyExistsW(parent, subkey);
            if (exists == RegQueryStatus::NotFound)
                return true;
            if (exists == RegQueryStatus::Error)
                return false;
            const LONG res = ::RegDeleteTreeW(parent, subkey);
            if (res == ERROR_SUCCESS) {
                changed = true;
                return true;
            }
            return res == ERROR_FILE_NOT_FOUND || res == ERROR_PATH_NOT_FOUND;
        }

        [[nodiscard]] std::optional<std::filesystem::path> resolveWindowsProviderRoot() {
            if (const auto override_dir = lfs::core::environment::value("LFS_THUMBNAIL_PROVIDER_DIR");
                override_dir && !override_dir->empty()) {
                return lfs::core::utf8_to_path(*override_dir);
            }
            PWSTR raw = nullptr;
            const HRESULT hr = ::SHGetKnownFolderPath(FOLDERID_LocalAppData, KF_FLAG_CREATE, nullptr, &raw);
            std::unique_ptr<wchar_t, CoTaskMemDeleter> owned(raw);
            if (FAILED(hr) || !owned)
                return std::nullopt;
            return std::filesystem::path(owned.get()) / L"LichtFeld" / L"ThumbnailProvider";
        }

        [[nodiscard]] std::filesystem::path findPackagedWindowsDll() {
            try {
                const auto exe_dir = lfs::core::getExecutableDir();
                std::error_code ec;
                if (const auto adjacent = exe_dir / kWindowsDllFilename;
                    !isReparseOrSymlink(adjacent) && lfs::core::native_fs::is_regular_file(adjacent, ec) && !ec) {
                    return adjacent;
                }
                const auto runtime_dir = lfs::core::getRuntimeDir(exe_dir);
                ec.clear();
                if (const auto runtime_dll = runtime_dir / kWindowsDllFilename;
                    !isReparseOrSymlink(runtime_dll) && lfs::core::native_fs::is_regular_file(runtime_dll, ec) &&
                    !ec) {
                    return runtime_dll;
                }
            } catch (const std::exception&) {
                // LFS-CENSUS-OK(empty-catch): executable path lookup failure degrades to missing binary status.
            }
            return {};
        }

        [[nodiscard]] NativeThumbnailerStatus inspectWindowsStatus(const bool licht_enabled,
                                                                   const bool safe_mode,
                                                                   std::stop_token stop = {}) {
            if (stop.stop_requested())
                return makeCancelledStatus(licht_enabled, safe_mode);

            NativeThumbnailerStatus status;
            status.supported = true;
            status.safe_mode = safe_mode;
            status.licht_enabled = licht_enabled;

            const auto packaged = findPackagedWindowsDll();
            status.binary_available = !packaged.empty();

            std::wstring handler_clsid;
            const auto shellex_q = queryRegStringW(HKEY_CURRENT_USER, kLichtShellExKeyW, nullptr, handler_clsid);
            if (shellex_q == RegQueryStatus::Error) {
                status.state = NativeThumbnailerState::Failed;
                status.status_key = std::string(nativeThumbnailerStatusKey(status.state));
                status.detail = "unable to read HKCU .licht ShellEx registration";
                return status;
            }
            const bool has_shellex = shellex_q == RegQueryStatus::Found;

            std::wstring inproc_path;
            const auto inproc_q = queryRegStringW(HKEY_CURRENT_USER, kInprocKeyW, nullptr, inproc_path);
            const bool has_inproc = inproc_q == RegQueryStatus::Found;

            if (!licht_enabled) {
                if (has_shellex && !handler_clsid.empty() && !equalsIgnoreCaseW(handler_clsid, kLichtClsidW)) {
                    status.externally_managed = true;
                    status.state = NativeThumbnailerState::ExternallyManaged;
                } else {
                    status.state = NativeThumbnailerState::Disabled;
                }
                status.status_key = std::string(nativeThumbnailerStatusKey(status.state));
                return status;
            }

            if (has_shellex && !handler_clsid.empty() && !equalsIgnoreCaseW(handler_clsid, kLichtClsidW)) {
                status.externally_managed = true;
                status.state = NativeThumbnailerState::ExternallyManaged;
                status.status_key = std::string(nativeThumbnailerStatusKey(status.state));
                return status;
            }

            if (stop.stop_requested())
                return makeCancelledStatus(licht_enabled, safe_mode);

            if (has_shellex && has_inproc && !inproc_path.empty()) {
                const std::filesystem::path installed_dll(inproc_path);
                std::error_code ec;
                if (!isReparseOrSymlink(installed_dll) &&
                    lfs::core::native_fs::is_regular_file(installed_dll, ec) && !ec) {
                    status.installed = true;
                    status.working = true;
                    status.install_path = lfs::core::path_to_utf8(installed_dll);
                    const auto src_hash = packaged.empty() ? std::nullopt : detail::sha256File(packaged, stop);
                    if (stop.stop_requested())
                        return makeCancelledStatus(licht_enabled, safe_mode);
                    const auto dst_hash = detail::sha256File(installed_dll, stop);
                    if (stop.stop_requested())
                        return makeCancelledStatus(licht_enabled, safe_mode);
                    if (src_hash && dst_hash && *src_hash != *dst_hash) {
                        status.outdated = true;
                        status.state = NativeThumbnailerState::Outdated;
                    } else {
                        status.state = NativeThumbnailerState::Enabled;
                    }
                    status.status_key = std::string(nativeThumbnailerStatusKey(status.state));
                    return status;
                }
            }

            status.state = status.binary_available ? NativeThumbnailerState::Pending : NativeThumbnailerState::Failed;
            if (!status.binary_available)
                status.detail = "LichtFeldThumbnail.dll not found";
            status.status_key = std::string(nativeThumbnailerStatusKey(status.state));
            return status;
        }

        struct PriorWindowsClassReg {
            bool clsid_key_existed = false;
            bool inproc_key_existed = false;
            bool had_clsid_name = false;
            std::wstring clsid_name;
            bool had_inproc = false;
            std::wstring inproc_path;
            bool had_threading = false;
            std::wstring threading;
        };

        [[nodiscard]] bool snapshotPriorWindowsClassReg(PriorWindowsClassReg& prior) {
            const auto clsid_exists = regKeyExistsW(HKEY_CURRENT_USER, kClsidKeyW);
            if (clsid_exists == RegQueryStatus::Error)
                return false;
            prior.clsid_key_existed = clsid_exists == RegQueryStatus::Found;
            if (!prior.clsid_key_existed)
                return true;

            const auto name_q = queryRegStringW(HKEY_CURRENT_USER, kClsidKeyW, nullptr, prior.clsid_name);
            if (name_q == RegQueryStatus::Error)
                return false;
            prior.had_clsid_name = name_q == RegQueryStatus::Found;

            const auto inproc_exists = regKeyExistsW(HKEY_CURRENT_USER, kInprocKeyW);
            if (inproc_exists == RegQueryStatus::Error)
                return false;
            prior.inproc_key_existed = inproc_exists == RegQueryStatus::Found;
            if (!prior.inproc_key_existed)
                return true;

            const auto inproc_q = queryRegStringW(HKEY_CURRENT_USER, kInprocKeyW, nullptr, prior.inproc_path);
            if (inproc_q == RegQueryStatus::Error)
                return false;
            prior.had_inproc = inproc_q == RegQueryStatus::Found;

            const auto thread_q =
                queryRegStringW(HKEY_CURRENT_USER, kInprocKeyW, L"ThreadingModel", prior.threading);
            if (thread_q == RegQueryStatus::Error)
                return false;
            prior.had_threading = thread_q == RegQueryStatus::Found;
            return true;
        }

        void restorePriorWindowsClassReg(const PriorWindowsClassReg& prior) {
            bool ignored = false;
            if (!prior.clsid_key_existed) {
                (void)deleteRegTreeIfExistsW(HKEY_CURRENT_USER, kClsidKeyW, ignored);
                return;
            }
            if (prior.had_clsid_name)
                (void)setRegStringIfChangedW(HKEY_CURRENT_USER, kClsidKeyW, nullptr, prior.clsid_name, ignored);
            else
                (void)deleteRegValueIfExistsW(HKEY_CURRENT_USER, kClsidKeyW, nullptr);

            if (!prior.inproc_key_existed) {
                (void)deleteRegTreeIfExistsW(HKEY_CURRENT_USER, kInprocKeyW, ignored);
                return;
            }
            if (prior.had_inproc)
                (void)setRegStringIfChangedW(HKEY_CURRENT_USER, kInprocKeyW, nullptr, prior.inproc_path, ignored);
            else
                (void)deleteRegValueIfExistsW(HKEY_CURRENT_USER, kInprocKeyW, nullptr);

            if (prior.had_threading) {
                (void)setRegStringIfChangedW(HKEY_CURRENT_USER, kInprocKeyW, L"ThreadingModel", prior.threading,
                                             ignored);
            } else {
                (void)deleteRegValueIfExistsW(HKEY_CURRENT_USER, kInprocKeyW, L"ThreadingModel");
            }
        }

        [[nodiscard]] NativeThumbnailerStatus reconcileWindows(const NativeThumbnailerRequest& req,
                                                               std::stop_token stop) {
            const bool safe_mode = isSafeModeActive();
            if (stop.stop_requested())
                return makeCancelledStatus(req.licht_enabled, safe_mode);

            if (!canMutateDesktopIntegration())
                return inspectWindowsStatus(req.licht_enabled, safe_mode, stop);

            const auto provider_root = resolveWindowsProviderRoot();
            if (!provider_root) {
                NativeThumbnailerStatus failed;
                failed.supported = true;
                failed.licht_enabled = req.licht_enabled;
                failed.state = NativeThumbnailerState::Failed;
                failed.status_key = std::string(nativeThumbnailerStatusKey(failed.state));
                failed.detail = "LocalAppData directory unavailable";
                return failed;
            }

            // Lock scoped to the shared provider root (never profile-relative, never fails open).
            InterprocessLock lock;
            const auto lock_result = lock.acquire(*provider_root / ".lichtfeld-thumbnailer.lock", stop);
            if (lock_result == LockResult::Cancelled || stop.stop_requested())
                return makeCancelledStatus(req.licht_enabled, safe_mode);
            if (lock_result != LockResult::Acquired) {
                NativeThumbnailerStatus failed;
                failed.supported = true;
                failed.licht_enabled = req.licht_enabled;
                failed.state = NativeThumbnailerState::Failed;
                failed.status_key = std::string(nativeThumbnailerStatusKey(failed.state));
                failed.detail = "unable to acquire thumbnailer installation lock";
                return failed;
            }

            NativeThumbnailerStatus status;
            status.supported = true;
            status.safe_mode = false;
            status.licht_enabled = req.licht_enabled;

            const auto packaged = findPackagedWindowsDll();
            status.binary_available = !packaged.empty();

            std::wstring current_handler;
            const auto shellex_q = queryRegStringW(HKEY_CURRENT_USER, kLichtShellExKeyW, nullptr, current_handler);
            if (shellex_q == RegQueryStatus::Error) {
                status.state = NativeThumbnailerState::Failed;
                status.status_key = std::string(nativeThumbnailerStatusKey(status.state));
                status.detail = "unable to inspect HKCU .licht ShellEx registration";
                return status;
            }
            const bool has_shellex = shellex_q == RegQueryStatus::Found;
            const bool foreign_handler =
                has_shellex && !current_handler.empty() && !equalsIgnoreCaseW(current_handler, kLichtClsidW);

            if (!req.licht_enabled) {
                if (stop.stop_requested())
                    return makeCancelledStatus(req.licht_enabled, safe_mode);
                bool reg_changed = false;
                if (foreign_handler) {
                    status.externally_managed = true;
                } else if (has_shellex) {
                    // Remove owned ShellEx FIRST; never delete CLSID if ShellEx removal fails (avoid dangling CLSID).
                    if (!deleteRegTreeIfExistsW(HKEY_CURRENT_USER, kLichtShellExKeyW, reg_changed)) {
                        status.state = NativeThumbnailerState::Failed;
                        status.status_key = std::string(nativeThumbnailerStatusKey(status.state));
                        status.detail = "unable to remove HKCU .licht ShellEx registration";
                        return status;
                    }
                }
                if (stop.stop_requested()) {
                    if (reg_changed)
                        ::SHChangeNotify(SHCNE_ASSOCCHANGED, SHCNF_IDLIST, nullptr, nullptr);
                    return makeCancelledStatus(req.licht_enabled, safe_mode);
                }
                if (!deleteRegTreeIfExistsW(HKEY_CURRENT_USER, kClsidKeyW, reg_changed)) {
                    if (reg_changed)
                        ::SHChangeNotify(SHCNE_ASSOCCHANGED, SHCNF_IDLIST, nullptr, nullptr);
                    status.state = NativeThumbnailerState::Failed;
                    status.status_key = std::string(nativeThumbnailerStatusKey(status.state));
                    status.detail = "unable to remove HKCU thumbnailer CLSID registration";
                    return status;
                }
                if (!stop.stop_requested())
                    detail::pruneInactiveVersionDirs(*provider_root, {}, stop);
                if (reg_changed)
                    ::SHChangeNotify(SHCNE_ASSOCCHANGED, SHCNF_IDLIST, nullptr, nullptr);
                status.state = status.externally_managed ? NativeThumbnailerState::ExternallyManaged
                                                         : NativeThumbnailerState::Disabled;
                status.status_key = std::string(nativeThumbnailerStatusKey(status.state));
                return status;
            }

            // Preserve externally registered .licht thumbnail handlers during automatic startup sync.
            if (foreign_handler && req.is_startup) {
                status.externally_managed = true;
                status.state = NativeThumbnailerState::ExternallyManaged;
                status.status_key = std::string(nativeThumbnailerStatusKey(status.state));
                return status;
            }

            if (packaged.empty()) {
                status.state = NativeThumbnailerState::Failed;
                status.status_key = std::string(nativeThumbnailerStatusKey(status.state));
                status.detail = "LichtFeldThumbnail.dll not found";
                return status;
            }

            if (stop.stop_requested())
                return makeCancelledStatus(req.licht_enabled, safe_mode);

            std::filesystem::path published_dll;
            std::string sha256;
            std::string error;
            if (!detail::stageAndPublishVersionedBinary(packaged, *provider_root, LFS_STUDIO_VERSION,
                                                        kWindowsDllFilename, published_dll, sha256, error, stop)) {
                if (stop.stop_requested())
                    return makeCancelledStatus(req.licht_enabled, safe_mode);
                status.state = NativeThumbnailerState::Failed;
                status.status_key = std::string(nativeThumbnailerStatusKey(status.state));
                status.detail = error;
                LOG_WARN("Failed to stage LichtFeldThumbnail.dll: {}", error);
                return status;
            }

            if (stop.stop_requested())
                return makeCancelledStatus(req.licht_enabled, safe_mode);

            PriorWindowsClassReg prior;
            if (!snapshotPriorWindowsClassReg(prior)) {
                status.state = NativeThumbnailerState::Failed;
                status.status_key = std::string(nativeThumbnailerStatusKey(status.state));
                status.detail = "unable to inspect prior HKCU COM class registration";
                return status;
            }
            if (stop.stop_requested())
                return makeCancelledStatus(req.licht_enabled, safe_mode);

            // Register CLSID + InprocServer32 + ThreadingModel=Apartment and verify BEFORE publishing ShellEx.
            bool reg_changed = false;
            const std::wstring published_w = published_dll.wstring();
            bool class_ok =
                !stop.stop_requested() &&
                setRegStringIfChangedW(HKEY_CURRENT_USER, kClsidKeyW, nullptr, kLichtProviderNameW, reg_changed) &&
                !stop.stop_requested() &&
                setRegStringIfChangedW(HKEY_CURRENT_USER, kInprocKeyW, nullptr, published_w, reg_changed) &&
                !stop.stop_requested() &&
                setRegStringIfChangedW(HKEY_CURRENT_USER, kInprocKeyW, L"ThreadingModel", kThreadingModelW,
                                       reg_changed);
            if (class_ok && !stop.stop_requested()) {
                std::wstring verify_inproc;
                std::wstring verify_threading;
                class_ok = queryRegStringW(HKEY_CURRENT_USER, kInprocKeyW, nullptr, verify_inproc) ==
                               RegQueryStatus::Found &&
                           verify_inproc == published_w &&
                           queryRegStringW(HKEY_CURRENT_USER, kInprocKeyW, L"ThreadingModel", verify_threading) ==
                               RegQueryStatus::Found &&
                           verify_threading == kThreadingModelW;
            }
            if (!class_ok || stop.stop_requested()) {
                restorePriorWindowsClassReg(prior);
                if (stop.stop_requested())
                    return makeCancelledStatus(req.licht_enabled, safe_mode);
                status.state = NativeThumbnailerState::Failed;
                status.status_key = std::string(nativeThumbnailerStatusKey(status.state));
                status.detail = "HKCU COM class registration failed";
                LOG_WARN("Failed to register LichtFeldThumbnail.dll COM class in HKCU");
                return status;
            }

            if (!setRegStringIfChangedW(HKEY_CURRENT_USER, kLichtShellExKeyW, nullptr, kLichtClsidW, reg_changed)) {
                restorePriorWindowsClassReg(prior);
                status.state = NativeThumbnailerState::Failed;
                status.status_key = std::string(nativeThumbnailerStatusKey(status.state));
                status.detail = "HKCU ShellEx registration failed";
                LOG_WARN("Failed to register .licht ShellEx handler in HKCU");
                return status;
            }

            const auto active_dir_name = lfs::core::path_to_utf8(published_dll.parent_path().filename());
            if (!stop.stop_requested())
                detail::pruneInactiveVersionDirs(*provider_root, active_dir_name, stop);

            // Notify Explorer only when registry state actually changed.
            if (reg_changed)
                ::SHChangeNotify(SHCNE_ASSOCCHANGED, SHCNF_IDLIST, nullptr, nullptr);

            status.installed = true;
            status.working = true;
            status.install_path = lfs::core::path_to_utf8(published_dll);
            status.state = NativeThumbnailerState::Enabled;
            status.status_key = std::string(nativeThumbnailerStatusKey(status.state));
            return status;
        }
#elif defined(__linux__)
        constexpr char kLinuxBinaryFilename[] = "lichtfeld-thumbnailer";
        constexpr char kLinuxThumbnailerFilename[] = "lichtfeld-studio.thumbnailer";
        constexpr char kLinuxMimeXmlFilename[] = "lichtfeld-studio.xml";
        constexpr char kLinuxMimeSyncMarkerFilename[] = ".lichtfeld-mime-synced";

        // System utilities in /usr/bin (e.g. bwrap, update-mime-database) may legitimately be distro symlinks.
        [[nodiscard]] bool isUsableSystemTool(const std::filesystem::path& path) {
            struct stat st {};
            if (::stat(path.c_str(), &st) != 0)
                return false;
            if (!S_ISREG(st.st_mode))
                return false;
            if ((st.st_mode & S_IWOTH) != 0)
                return false;
            return ::access(path.c_str(), X_OK) == 0;
        }

        // Strict non-symlink executable check for thumbnailer binaries (rejects symlinks via lstat).
        [[nodiscard]] bool isUsableExecutableFile(const std::filesystem::path& path) {
            struct stat st {};
            if (::lstat(path.c_str(), &st) != 0)
                return false;
            if (!S_ISREG(st.st_mode))
                return false;
            if ((st.st_mode & S_IWOTH) != 0)
                return false;
            return ::access(path.c_str(), X_OK) == 0;
        }

        [[nodiscard]] std::optional<std::filesystem::path> findExecutableInPath(std::string_view name,
                                                                                std::stop_token stop = {}) {
            if (stop.stop_requested())
                return std::nullopt;
            const auto path_env = lfs::core::environment::value("PATH");
            const std::string search = path_env ? *path_env : std::string("/usr/local/bin:/usr/bin:/bin");
            std::size_t start = 0;
            while (start <= search.size()) {
                if (stop.stop_requested())
                    return std::nullopt;
                const auto sep = search.find(':', start);
                const auto part = sep == std::string::npos ? search.substr(start) : search.substr(start, sep - start);
                if (!part.empty()) {
                    const auto candidate = lfs::core::utf8_to_path(part) / std::string(name);
                    if (isUsableSystemTool(candidate))
                        return candidate;
                }
                if (sep == std::string::npos)
                    break;
                start = sep + 1;
            }
            return std::nullopt;
        }

        // Bounded non-blocking reap after SIGKILL so shutdown can never stall indefinitely on a stuck child.
        void terminateAndReapChildBounded(const pid_t pid) {
            ::kill(pid, SIGKILL);
            const auto reap_deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(50);
            int wstatus = 0;
            while (std::chrono::steady_clock::now() < reap_deadline) {
                const pid_t res = ::waitpid(pid, &wstatus, WNOHANG);
                if (res == pid)
                    return;
                if (res < 0) {
                    if (errno == EINTR)
                        continue;
                    return;
                }
                std::this_thread::sleep_for(std::chrono::milliseconds(1));
            }
        }

        [[nodiscard]] std::pair<int, std::string> runUpdateMimeDatabase(const std::filesystem::path& mime_dir,
                                                                        std::stop_token stop) {
            if (stop.stop_requested())
                return {1, "cancelled"};
            auto updater = findExecutableInPath("update-mime-database", stop);
            if (stop.stop_requested())
                return {1, "cancelled"};
            if (!updater) {
                const std::filesystem::path fallback("/usr/bin/update-mime-database");
                if (isUsableSystemTool(fallback))
                    updater = fallback;
            }
            if (!updater)
                return {-1, "update-mime-database not found"};
            if (stop.stop_requested())
                return {1, "cancelled"};

            const std::string updater_str = lfs::core::path_to_utf8(*updater);
            const std::string mime_dir_str = lfs::core::path_to_utf8(mime_dir);
            const pid_t pid = ::fork();
            if (pid < 0)
                return {1, std::system_category().message(errno)};
            if (pid == 0) {
                const int devnull = ::open("/dev/null", O_RDWR);
                if (devnull >= 0) {
                    ::dup2(devnull, STDIN_FILENO);
                    ::dup2(devnull, STDOUT_FILENO);
                    ::dup2(devnull, STDERR_FILENO);
                    if (devnull > STDERR_FILENO)
                        ::close(devnull);
                }
                char* const argv[] = {
                    const_cast<char*>(updater_str.c_str()),
                    const_cast<char*>(mime_dir_str.c_str()),
                    nullptr,
                };
                ::execv(updater_str.c_str(), argv);
                ::_exit(127);
            }

            const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
            int wstatus = 0;
            while (std::chrono::steady_clock::now() < deadline) {
                const pid_t done = ::waitpid(pid, &wstatus, WNOHANG);
                if (done == pid) {
                    if (WIFEXITED(wstatus))
                        return {WEXITSTATUS(wstatus), WEXITSTATUS(wstatus) == 0 ? "" : "update-mime-database failed"};
                    return {1, "update-mime-database terminated abnormally"};
                }
                if (done < 0 && errno != EINTR)
                    return {1, std::system_category().message(errno)};
                if (stop.stop_requested()) {
                    terminateAndReapChildBounded(pid);
                    return {1, "cancelled"};
                }
                std::this_thread::sleep_for(std::chrono::milliseconds(5));
            }
            terminateAndReapChildBounded(pid);
            return {1, "update-mime-database timed out"};
        }

        [[nodiscard]] std::filesystem::path findPackagedLinuxBinary(std::stop_token stop = {}) {
            if (stop.stop_requested())
                return {};
            try {
                const auto exe_dir = lfs::core::getExecutableDir();
                for (const auto& candidate : {
                         exe_dir / kLinuxBinaryFilename,
                         exe_dir / "src" / "thumbnail" / "linux" / kLinuxBinaryFilename,
                     }) {
                    if (stop.stop_requested())
                        return {};
                    if (isUsableExecutableFile(candidate) && detail::isNativeLinuxElfFile(candidate))
                        return candidate;
                }
            } catch (const std::exception&) {
                // LFS-CENSUS-OK(empty-catch): executable path lookup failure degrades to missing binary status.
            }
            return {};
        }

        [[nodiscard]] std::string loadPackagedLichtMimeXml(std::stop_token stop = {}) {
            if (stop.stop_requested())
                return detail::canonicalLichtMimeXml();
            try {
                const auto exe_dir = lfs::core::getExecutableDir();
                const auto resource_dir = lfs::core::getResourceBaseDir();
                for (const auto& candidate : {
                         exe_dir.parent_path() / "share" / "mime" / "packages" / kLinuxMimeXmlFilename,
                         resource_dir / "linux" / kLinuxMimeXmlFilename,
                     }) {
                    if (stop.stop_requested())
                        break;
                    std::string xml;
                    if (readAllTextFile(candidate, xml, stop) && !xml.empty())
                        return xml;
                }
            } catch (const std::exception&) {
                // LFS-CENSUS-OK(empty-catch): resource lookup failure falls back to canonical XML.
            }
            return detail::canonicalLichtMimeXml();
        }

        [[nodiscard]] std::vector<std::filesystem::path> parseXdgDataDirs() {
            const auto raw = lfs::core::environment::value("XDG_DATA_DIRS");
            const std::string value = (raw && !raw->empty()) ? *raw : std::string("/usr/local/share:/usr/share");
            std::vector<std::filesystem::path> result;
            std::size_t start = 0;
            while (start <= value.size()) {
                const auto sep = value.find(':', start);
                const auto part = sep == std::string::npos ? value.substr(start) : value.substr(start, sep - start);
                if (!part.empty() && part.front() == '/')
                    result.push_back(lfs::core::utf8_to_path(part));
                if (sep == std::string::npos)
                    break;
                start = sep + 1;
            }
            if (result.empty()) {
                result.emplace_back("/usr/local/share");
                result.emplace_back("/usr/share");
            }
            return result;
        }

        [[nodiscard]] detail::LinuxReconcileEnv buildCurrentLinuxEnv(std::stop_token stop = {}) {
            detail::LinuxReconcileEnv env;
            if (stop.stop_requested())
                return env;
            env.packaged_binary = findPackagedLinuxBinary(stop);
            if (stop.stop_requested())
                return env;
            const auto home_str = lfs::core::environment::value("HOME");
            const std::filesystem::path home =
                (home_str && !home_str->empty()) ? lfs::core::utf8_to_path(*home_str) : std::filesystem::path{};

            if (const auto override_xdg = lfs::core::environment::value("LFS_THUMBNAIL_XDG_DATA_HOME");
                override_xdg && !override_xdg->empty()) {
                env.xdg_data_home = lfs::core::utf8_to_path(*override_xdg);
            } else if (const auto xdg = lfs::core::environment::value("XDG_DATA_HOME");
                       xdg && !xdg->empty() && xdg->front() == '/') {
                env.xdg_data_home = lfs::core::utf8_to_path(*xdg);
            } else if (!home.empty()) {
                env.xdg_data_home = home / ".local" / "share";
            }

            if (!home.empty())
                env.user_bin_dir = home / ".local" / "bin";

            env.system_bin_candidates = {
                std::filesystem::path("/usr/local/bin") / kLinuxBinaryFilename,
                std::filesystem::path("/usr/bin") / kLinuxBinaryFilename,
            };
            env.system_data_dirs = parseXdgDataDirs();
            if (const auto desktop = lfs::core::environment::value("XDG_CURRENT_DESKTOP"))
                env.xdg_current_desktop = *desktop;
            if (const auto session = lfs::core::environment::value("XDG_SESSION_DESKTOP"))
                env.xdg_session_desktop = *session;
            env.has_bwrap = findExecutableInPath("bwrap", stop).has_value() ||
                            isUsableSystemTool(std::filesystem::path("/usr/bin/bwrap"));
            env.mime_xml_content = loadPackagedLichtMimeXml(stop);
            env.run_mime_updater = runUpdateMimeDatabase;
            return env;
        }

        struct SelectedSystemBinary {
            std::filesystem::path path;
            bool exact_match = false;
            bool compatible_native = false;
        };

        [[nodiscard]] SelectedSystemBinary selectBestSystemBinary(const std::vector<std::filesystem::path>& candidates,
                                                                  const std::optional<std::string>& packaged_hash,
                                                                  std::stop_token stop) {
            SelectedSystemBinary fallback_native;
            for (const auto& candidate : candidates) {
                if (stop.stop_requested())
                    return {};
                if (!isUsableExecutableFile(candidate))
                    continue;
                if (!detail::isNativeLinuxElfFile(candidate))
                    continue;
                const auto candidate_hash = detail::sha256File(candidate, stop);
                if (stop.stop_requested())
                    return {};
                if (packaged_hash && candidate_hash && *candidate_hash == *packaged_hash) {
                    return SelectedSystemBinary{
                        .path = candidate,
                        .exact_match = true,
                        .compatible_native = true,
                    };
                }
                if (fallback_native.path.empty()) {
                    fallback_native = SelectedSystemBinary{
                        .path = candidate,
                        .exact_match = !packaged_hash.has_value(),
                        .compatible_native = true,
                    };
                }
            }
            return fallback_native;
        }

        [[nodiscard]] bool isMimeDatabaseSynced(const std::filesystem::path& mime_dir,
                                                const std::string_view expected_xml_sha256,
                                                std::stop_token stop = {}) {
            if (stop.stop_requested())
                return false;
            const auto cache_path = mime_dir / "mime.cache";
            const auto xml_path = mime_dir / "packages" / kLinuxMimeXmlFilename;
            const auto marker_path = mime_dir / kLinuxMimeSyncMarkerFilename;
            std::error_code ec;
            if (isReparseOrSymlink(cache_path) || !lfs::core::native_fs::is_regular_file(cache_path, ec) || ec)
                return false;
            std::string marker;
            if (!readAllTextFile(marker_path, marker, stop) || marker != expected_xml_sha256)
                return false;
            std::error_code t1_ec;
            std::error_code t2_ec;
            const auto cache_time = lfs::core::native_fs::last_write_time(cache_path, t1_ec);
            const auto xml_time = lfs::core::native_fs::last_write_time(xml_path, t2_ec);
            if (!t1_ec && !t2_ec && cache_time < xml_time)
                return false;
            return true;
        }

        [[nodiscard]] NativeThumbnailerStatus inspectLinuxStatus(const detail::LinuxReconcileEnv& env,
                                                                 const bool licht_enabled,
                                                                 const bool safe_mode,
                                                                 std::stop_token stop = {}) {
            if (stop.stop_requested())
                return makeCancelledStatus(licht_enabled, safe_mode);

            NativeThumbnailerStatus status;
            status.supported = true;
            status.safe_mode = safe_mode;
            status.licht_enabled = licht_enabled;
            status.binary_available = !env.packaged_binary.empty();

            const auto user_descriptor = env.xdg_data_home.empty()
                                             ? std::filesystem::path{}
                                             : env.xdg_data_home / "thumbnailers" / kLinuxThumbnailerFilename;
            bool external_descriptor = false;
            for (const auto& dir : env.system_data_dirs) {
                if (stop.stop_requested())
                    return makeCancelledStatus(licht_enabled, safe_mode);
                if (dir == env.xdg_data_home)
                    continue;
                std::error_code ec;
                if (lfs::core::native_fs::is_regular_file(dir / "thumbnailers" / kLinuxThumbnailerFilename, ec) &&
                    !ec) {
                    external_descriptor = true;
                    break;
                }
            }

            if (!licht_enabled) {
                if (external_descriptor) {
                    status.externally_managed = true;
                    status.installed = true;
                    status.state = NativeThumbnailerState::ExternallyManaged;
                } else {
                    status.state = NativeThumbnailerState::Disabled;
                }
                status.status_key = std::string(nativeThumbnailerStatusKey(status.state));
                return status;
            }

            if (stop.stop_requested())
                return makeCancelledStatus(licht_enabled, safe_mode);

            const bool sandbox_needs_system = detail::desktopRequiresSystemBinaryForSandbox(
                env.xdg_current_desktop, env.xdg_session_desktop, env.has_bwrap);
            const auto packaged_hash =
                env.packaged_binary.empty() ? std::nullopt : detail::sha256File(env.packaged_binary, stop);
            if (stop.stop_requested())
                return makeCancelledStatus(licht_enabled, safe_mode);

            const auto selected_sys = selectBestSystemBinary(env.system_bin_candidates, packaged_hash, stop);
            if (stop.stop_requested())
                return makeCancelledStatus(licht_enabled, safe_mode);

            if (selected_sys.compatible_native) {
                status.system_installed = true;
                status.install_path = lfs::core::path_to_utf8(selected_sys.path);
                std::error_code ec;
                const bool has_desc = (!user_descriptor.empty() && !isReparseOrSymlink(user_descriptor) &&
                                       lfs::core::native_fs::is_regular_file(user_descriptor, ec) && !ec) ||
                                      external_descriptor;
                status.installed = has_desc;
                status.working = has_desc;
                if (!selected_sys.exact_match) {
                    status.outdated = true;
                    status.admin_install_command = detail::formatLinuxAdminInstallCommand(env.packaged_binary);
                    status.state = NativeThumbnailerState::Outdated;
                } else {
                    status.state = has_desc ? NativeThumbnailerState::Enabled : NativeThumbnailerState::Pending;
                }
                status.status_key = std::string(nativeThumbnailerStatusKey(status.state));
                return status;
            }

            if (sandbox_needs_system) {
                status.system_install_required = true;
                if (!env.packaged_binary.empty())
                    status.admin_install_command = detail::formatLinuxAdminInstallCommand(env.packaged_binary);
                status.state = NativeThumbnailerState::SystemInstallRequired;
                status.status_key = std::string(nativeThumbnailerStatusKey(status.state));
                return status;
            }

            const auto user_bin =
                env.user_bin_dir.empty() ? std::filesystem::path{} : env.user_bin_dir / kLinuxBinaryFilename;
            std::error_code ec;
            if (!user_bin.empty() && isUsableExecutableFile(user_bin) && detail::isNativeLinuxElfFile(user_bin) &&
                !user_descriptor.empty() && !isReparseOrSymlink(user_descriptor) &&
                lfs::core::native_fs::is_regular_file(user_descriptor, ec) && !ec) {
                status.installed = true;
                status.working = true;
                status.install_path = lfs::core::path_to_utf8(user_bin);
                status.state = NativeThumbnailerState::Enabled;
            } else {
                status.state =
                    status.binary_available ? NativeThumbnailerState::Pending : NativeThumbnailerState::Failed;
            }
            status.status_key = std::string(nativeThumbnailerStatusKey(status.state));
            return status;
        }

        [[nodiscard]] NativeThumbnailerStatus reconcileLinux(const NativeThumbnailerRequest& req,
                                                             std::stop_token stop) {
            const bool safe_mode = isSafeModeActive();
            if (stop.stop_requested())
                return makeCancelledStatus(req.licht_enabled, safe_mode);

            const auto env = buildCurrentLinuxEnv(stop);
            if (stop.stop_requested())
                return makeCancelledStatus(req.licht_enabled, safe_mode);

            if (!canMutateDesktopIntegration())
                return inspectLinuxStatus(env, req.licht_enabled, safe_mode, stop);

            if (env.xdg_data_home.empty()) {
                NativeThumbnailerStatus failed;
                failed.supported = true;
                failed.licht_enabled = req.licht_enabled;
                failed.state = NativeThumbnailerState::Failed;
                failed.status_key = std::string(nativeThumbnailerStatusKey(failed.state));
                failed.detail = "XDG_DATA_HOME unavailable";
                return failed;
            }

            // Lock scoped to the shared XDG data home (never profile-relative, never fails open).
            InterprocessLock lock;
            const auto lock_result = lock.acquire(env.xdg_data_home / "lichtfeld-thumbnailer.lock", stop);
            if (lock_result == LockResult::Cancelled || stop.stop_requested())
                return makeCancelledStatus(req.licht_enabled, safe_mode);
            if (lock_result != LockResult::Acquired) {
                NativeThumbnailerStatus failed;
                failed.supported = true;
                failed.licht_enabled = req.licht_enabled;
                failed.state = NativeThumbnailerState::Failed;
                failed.status_key = std::string(nativeThumbnailerStatusKey(failed.state));
                failed.detail = "unable to acquire thumbnailer installation lock";
                return failed;
            }

            return detail::reconcileLinuxUserLayout(env, req.licht_enabled, req.force_reinstall, stop);
        }
#endif

        [[nodiscard]] NativeThumbnailerStatus inspectPlatformStatusBackground(const bool licht_enabled,
                                                                              std::stop_token stop) {
            const bool safe_mode = isSafeModeActive();
            if (stop.stop_requested())
                return makeCancelledStatus(licht_enabled, safe_mode);
#ifdef _WIN32
            return inspectWindowsStatus(licht_enabled, safe_mode, stop);
#elif defined(__linux__)
            return inspectLinuxStatus(buildCurrentLinuxEnv(stop), licht_enabled, safe_mode, stop);
#else
            NativeThumbnailerStatus unsupported;
            unsupported.supported = false;
            unsupported.safe_mode = safe_mode;
            unsupported.licht_enabled = licht_enabled;
            unsupported.state = NativeThumbnailerState::Unsupported;
            unsupported.status_key = std::string(nativeThumbnailerStatusKey(unsupported.state));
            return unsupported;
#endif
        }

        [[nodiscard]] NativeThumbnailerStatus defaultReconcile(const NativeThumbnailerRequest& req,
                                                               std::stop_token stop) {
            if (stop.stop_requested())
                return makeCancelledStatus(req.licht_enabled, isSafeModeActive());

            NativeThumbnailerRequest effective = req;
            if (req.is_startup) {
                const bool can_mutate = canMutateDesktopIntegration();
                if (stop.stop_requested())
                    return makeCancelledStatus(req.licht_enabled, isSafeModeActive());
                if (!can_mutate)
                    return inspectPlatformStatusBackground(loadThumbnailPreferences().licht_enabled, stop);
                // Persist default thumbnails preference on the background worker (zero UI-thread I/O).
                if (const auto persisted = ensureThumbnailPreferencesPersisted(); !persisted) {
                    LOG_WARN("Skipping startup thumbnailer sync because preferences could not be saved: {}",
                             lfs::format_for_developer(persisted.error()));
                    NativeThumbnailerStatus failed;
                    failed.supported = platformSupported();
                    failed.safe_mode = isSafeModeActive();
                    failed.licht_enabled = loadThumbnailPreferences().licht_enabled;
                    failed.state = NativeThumbnailerState::Failed;
                    failed.status_key = std::string(nativeThumbnailerStatusKey(failed.state));
                    failed.detail = persisted.error().detail();
                    return failed;
                }
                if (stop.stop_requested())
                    return makeCancelledStatus(effective.licht_enabled, isSafeModeActive());
                effective.licht_enabled = loadThumbnailPreferences().licht_enabled;
            }

#ifdef _WIN32
            return reconcileWindows(effective, stop);
#elif defined(__linux__)
            return reconcileLinux(effective, stop);
#else
            return inspectPlatformStatusBackground(effective.licht_enabled, stop);
#endif
        }

    } // namespace

    std::string_view nativeThumbnailerStateName(const NativeThumbnailerState state) noexcept {
        switch (state) {
        case NativeThumbnailerState::Unsupported: return "unsupported";
        case NativeThumbnailerState::Disabled: return "disabled";
        case NativeThumbnailerState::Pending: return "pending";
        case NativeThumbnailerState::Enabled: return "enabled";
        case NativeThumbnailerState::SystemInstallRequired: return "system_install_required";
        case NativeThumbnailerState::Outdated: return "outdated";
        case NativeThumbnailerState::ExternallyManaged: return "externally_managed";
        case NativeThumbnailerState::Failed: return "failed";
        }
        return "unsupported";
    }

    std::string_view nativeThumbnailerStatusKey(const NativeThumbnailerState state) noexcept {
        switch (state) {
        case NativeThumbnailerState::Unsupported: return "preferences.thumbnails.status_unsupported";
        case NativeThumbnailerState::Disabled: return "preferences.thumbnails.status_disabled";
        case NativeThumbnailerState::Pending: return "preferences.thumbnails.status_pending";
        case NativeThumbnailerState::Enabled: return "preferences.thumbnails.status_enabled";
        case NativeThumbnailerState::SystemInstallRequired:
            return "preferences.thumbnails.status_system_install_required";
        case NativeThumbnailerState::Outdated: return "preferences.thumbnails.status_outdated";
        case NativeThumbnailerState::ExternallyManaged: return "preferences.thumbnails.status_externally_managed";
        case NativeThumbnailerState::Failed: return "preferences.thumbnails.status_failed";
        }
        return "preferences.thumbnails.status_unsupported";
    }

    // Zero-I/O constructor: all hashing, stat, registry, and preference work runs on the background jthread.
    NativeThumbnailerController::NativeThumbnailerController()
        : reconcile_fn_(defaultReconcile), status_(makeInitialInMemoryStatus()) {}

    NativeThumbnailerController::NativeThumbnailerController(ReconcileFn reconcile_fn,
                                                             NativeThumbnailerStatus initial_status)
        : reconcile_fn_(std::move(reconcile_fn)), status_(std::move(initial_status)) {}

    NativeThumbnailerController::~NativeThumbnailerController() {
        shutdown();
    }

    void NativeThumbnailerController::ensureWorkerStartedLocked() {
        if (!worker_.joinable() && !shutdown_requested_) {
            worker_ = std::jthread([this](std::stop_token stop) { workerLoop(stop); });
        }
    }

    // Zero-I/O on the UI thread: enqueues startup persistence + reconciliation on the owned background worker.
    void NativeThumbnailerController::scheduleStartupSync() {
        if (!platformSupported())
            return;
        std::scoped_lock lock(mutex_);
        if (shutdown_requested_)
            return;
        // If an explicit user toggle already ran before startup sync fired, do not overwrite it.
        if (desired_generation_ > 0)
            return;
        ++desired_generation_;
        pending_request_ = NativeThumbnailerRequest{
            .licht_enabled = status_.licht_enabled,
            .force_reinstall = false,
            .is_startup = true,
        };
        has_pending_ = true;
        status_.pending = true;
        status_.state = NativeThumbnailerState::Pending;
        status_.status_key = std::string(nativeThumbnailerStatusKey(status_.state));
        ensureWorkerStartedLocked();
        cv_.notify_one();
    }

    bool NativeThumbnailerController::scheduleReconcile(const bool licht_enabled, const bool force_reinstall) {
        std::scoped_lock lock(mutex_);
        if (shutdown_requested_)
            return false;
        ++desired_generation_;
        pending_request_ = NativeThumbnailerRequest{
            .licht_enabled = licht_enabled,
            .force_reinstall = force_reinstall,
            .is_startup = false,
        };
        has_pending_ = true;
        status_.licht_enabled = licht_enabled;
        status_.pending = true;
        status_.state = NativeThumbnailerState::Pending;
        status_.status_key = std::string(nativeThumbnailerStatusKey(status_.state));
        ensureWorkerStartedLocked();
        cv_.notify_one();
        return true;
    }

    NativeThumbnailerStatus NativeThumbnailerController::status() const {
        std::scoped_lock lock(mutex_);
        return status_;
    }

    std::uint64_t NativeThumbnailerController::appliedGeneration() const {
        std::scoped_lock lock(mutex_);
        return applied_generation_;
    }

    bool NativeThumbnailerController::isShuttingDown() const {
        std::scoped_lock lock(mutex_);
        return shutdown_requested_;
    }

    void NativeThumbnailerController::waitForIdle() {
        std::unique_lock lock(mutex_);
        cv_.wait(lock, [this] {
            return shutdown_requested_ || (!has_pending_ && applied_generation_ >= desired_generation_);
        });
    }

    void NativeThumbnailerController::shutdown() {
        {
            std::scoped_lock lock(mutex_);
            shutdown_requested_ = true;
            has_pending_ = false;
        }
        if (worker_.joinable()) {
            worker_.request_stop();
            cv_.notify_all();
            worker_.join();
        }
    }

    void NativeThumbnailerController::workerLoop(std::stop_token stop) {
        while (!stop.stop_requested()) {
            NativeThumbnailerRequest req{};
            std::uint64_t generation = 0;
            {
                std::unique_lock lock(mutex_);
                cv_.wait(lock, stop, [this] { return shutdown_requested_ || has_pending_; });
                if (shutdown_requested_ || stop.stop_requested())
                    break;
                if (!has_pending_)
                    continue;
                req = pending_request_;
                generation = desired_generation_;
                has_pending_ = false;
            }

            NativeThumbnailerStatus result;
            try {
                result = reconcile_fn_ ? reconcile_fn_(req, stop)
                                       : inspectPlatformStatusBackground(req.licht_enabled, stop);
            } catch (const std::exception& error) {
                result.supported = platformSupported();
                result.licht_enabled = req.licht_enabled;
                result.state = NativeThumbnailerState::Failed;
                result.status_key = std::string(nativeThumbnailerStatusKey(result.state));
                result.detail = error.what();
            }

            {
                std::scoped_lock lock(mutex_);
                applied_generation_ = generation;
                // Only publish this snapshot if not shutting down and no newer generation superseded it.
                if (!shutdown_requested_ && !stop.stop_requested() && desired_generation_ == generation) {
                    result.pending = false;
                    status_ = std::move(result);
                }
            }
            cv_.notify_all();
        }
    }

    void setActiveNativeThumbnailerController(NativeThumbnailerController* const controller) {
        std::scoped_lock lock(g_active_controller_mutex);
        g_active_controller = controller;
    }

    NativeThumbnailerStatus queryNativeThumbnailerStatus() {
        std::scoped_lock lock(g_active_controller_mutex);
        if (g_active_controller)
            return g_active_controller->status();
        // No active GUI controller (headless, standalone Python, or teardown): zero-I/O status only.
        auto status = makeInitialInMemoryStatus();
        status.pending = false;
        if (status.supported) {
            status.state = NativeThumbnailerState::Disabled;
            status.status_key = std::string(nativeThumbnailerStatusKey(status.state));
        }
        return status;
    }

    bool setLichtThumbnailsEnabled(const bool enabled) {
        // Single mutex serializes eligibility check, preference disk write, and worker enqueue order.
        std::scoped_lock lock(g_active_controller_mutex);
        if (!g_active_controller || g_active_controller->isShuttingDown())
            return false;
        if (!canMutateDesktopIntegration())
            return false;
        if (const auto saved = saveThumbnailPreferences(ThumbnailPreferences{.licht_enabled = enabled}); !saved) {
            LOG_WARN("Refusing to reconcile native thumbnailer because preferences save failed: {}",
                     lfs::format_for_developer(saved.error()));
            return false;
        }
        return g_active_controller->scheduleReconcile(enabled, false);
    }

    bool refreshNativeThumbnailer() {
        std::scoped_lock lock(g_active_controller_mutex);
        if (!g_active_controller || g_active_controller->isShuttingDown())
            return false;
        if (!canMutateDesktopIntegration())
            return false;
        if (const auto persisted = ensureThumbnailPreferencesPersisted(); !persisted) {
            LOG_WARN("Refusing to refresh native thumbnailer because preferences save failed: {}",
                     lfs::format_for_developer(persisted.error()));
            return false;
        }
        const auto prefs = loadThumbnailPreferences();
        return g_active_controller->scheduleReconcile(prefs.licht_enabled, true);
    }

    namespace detail {

        std::string sha256Hex(const std::span<const std::uint8_t> data) {
            Sha256State state;
            if (!data.empty())
                state.update(data.data(), data.size());
            return state.finalizeHex();
        }

        std::optional<std::string> sha256File(const std::filesystem::path& path, std::stop_token stop) {
            if (stop.stop_requested())
                return std::nullopt;
#ifdef __linux__
            const int fd = ::open(path.c_str(), O_RDONLY | O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC);
            if (fd < 0)
                return std::nullopt;
            struct stat st {};
            if (::fstat(fd, &st) != 0 || !S_ISREG(st.st_mode)) {
                ::close(fd);
                return std::nullopt;
            }
            Sha256State state;
            std::array<std::uint8_t, 65536> buffer{};
            while (true) {
                if (stop.stop_requested()) {
                    ::close(fd);
                    return std::nullopt;
                }
                const ssize_t got = ::read(fd, buffer.data(), buffer.size());
                if (got < 0) {
                    if (errno == EINTR)
                        continue;
                    ::close(fd);
                    return std::nullopt;
                }
                if (got == 0)
                    break;
                state.update(buffer.data(), static_cast<std::size_t>(got));
            }
            ::close(fd);
            return state.finalizeHex();
#else
            if (isReparseOrSymlink(path))
                return std::nullopt;
            std::error_code ec;
            if (!lfs::core::native_fs::is_regular_file(path, ec) || ec)
                return std::nullopt;
            std::ifstream stream(lfs::core::native_fs::native_path(path), std::ios::binary);
            if (!stream)
                return std::nullopt;
            Sha256State state;
            std::array<char, 65536> buffer{};
            while (stream) {
                if (stop.stop_requested())
                    return std::nullopt;
                stream.read(buffer.data(), static_cast<std::streamsize>(buffer.size()));
                const auto got = stream.gcount();
                if (got > 0)
                    state.update(reinterpret_cast<const std::uint8_t*>(buffer.data()), static_cast<std::size_t>(got));
            }
            if (!stream.eof())
                return std::nullopt;
            return state.finalizeHex();
#endif
        }

        std::string sanitizeVersionToken(const std::string_view version) {
            std::string out;
            out.reserve(version.size());
            for (const unsigned char ch : version) {
                if (std::isalnum(ch) || ch == '.' || ch == '_')
                    out.push_back(static_cast<char>(ch));
            }
            if (out.empty())
                return "0.0.0";
            return out;
        }

        std::string windowsVersionTag(const std::string_view version, const std::string_view sha256_hex) {
            const std::string ver = sanitizeVersionToken(version);
            std::string digest;
            digest.reserve(16);
            for (const unsigned char ch : sha256_hex) {
                if (std::isxdigit(ch)) {
                    digest.push_back(static_cast<char>(std::tolower(ch)));
                    if (digest.size() == 16)
                        break;
                }
            }
            while (digest.size() < 16)
                digest.push_back('0');
            return ver + "-" + digest;
        }

        bool isRecognizedVersionDirName(const std::string_view name) {
            const auto dash = name.rfind('-');
            if (dash == std::string_view::npos || dash == 0 || name.size() - dash - 1 != 16)
                return false;
            const auto version_part = name.substr(0, dash);
            const auto hash_part = name.substr(dash + 1);
            for (const unsigned char ch : version_part) {
                if (!std::isalnum(ch) && ch != '.' && ch != '_')
                    return false;
            }
            for (const unsigned char ch : hash_part) {
                if (!std::isxdigit(ch))
                    return false;
            }
            return true;
        }

        bool stageAndPublishVersionedBinary(const std::filesystem::path& source_binary,
                                            const std::filesystem::path& provider_root,
                                            const std::string_view version,
                                            const std::string_view binary_filename,
                                            std::filesystem::path& out_published_path,
                                            std::string& out_sha256,
                                            std::string& out_error,
                                            std::stop_token stop) {
            out_published_path.clear();
            out_sha256.clear();
            out_error.clear();

            if (stop.stop_requested()) {
                out_error = "cancelled";
                return false;
            }
            if (binary_filename.empty() || binary_filename.find('/') != std::string_view::npos ||
                binary_filename.find('\\') != std::string_view::npos) {
                out_error = "invalid binary filename";
                return false;
            }
            if (isReparseOrSymlink(source_binary) || isReparseOrSymlink(provider_root)) {
                out_error = "source or destination root is a reparse point or symlink";
                return false;
            }
            std::error_code src_ec;
            if (!lfs::core::native_fs::is_regular_file(source_binary, src_ec) || src_ec) {
                out_error = "source binary is not a regular file";
                return false;
            }

            const auto source_hash = sha256File(source_binary, stop);
            if (stop.stop_requested()) {
                out_error = "cancelled";
                return false;
            }
            if (!source_hash) {
                out_error = "unable to hash source binary";
                return false;
            }

            std::error_code ec;
            lfs::core::native_fs::create_directories(provider_root, ec);
            if (ec) {
                out_error = ec.message();
                return false;
            }
            if (isReparseOrSymlink(provider_root)) {
                out_error = "provider root is a reparse point or symlink";
                return false;
            }

            const std::string tag = windowsVersionTag(version, *source_hash);
            const auto target_dir = provider_root / lfs::core::utf8_to_path(tag);
            const auto target_file = target_dir / lfs::core::utf8_to_path(std::string(binary_filename));

            if (isVerifiedRegularFile(target_file, *source_hash, stop)) {
                out_published_path = target_file;
                out_sha256 = *source_hash;
                return true;
            }

            if (stop.stop_requested()) {
                out_error = "cancelled";
                return false;
            }

            const auto seq = g_stage_sequence.fetch_add(1, std::memory_order_relaxed);
            const auto ticks = std::chrono::steady_clock::now().time_since_epoch().count();
            const auto stage_dir = provider_root / std::format(".stage-{}-{}-{}", currentPid(), ticks, seq);
            lfs::core::native_fs::create_directories(stage_dir, ec);
            if (ec) {
                out_error = ec.message();
                return false;
            }

            auto cleanup_stage = [&] { removeDirectoryIfSafe(stage_dir); };

            const auto staged_file = stage_dir / lfs::core::utf8_to_path(std::string(binary_filename));
            if (!copyFileBytes(source_binary, staged_file, false, out_error, stop)) {
                cleanup_stage();
                return false;
            }
            if (stop.stop_requested()) {
                out_error = "cancelled";
                cleanup_stage();
                return false;
            }
            if (!isVerifiedRegularFile(staged_file, *source_hash, stop)) {
                out_error = stop.stop_requested() ? "cancelled" : "staged binary SHA-256 verification failed";
                cleanup_stage();
                return false;
            }
            if (stop.stop_requested()) {
                out_error = "cancelled";
                cleanup_stage();
                return false;
            }

            // Never overwrite an already-published version directory in place.
            ec.clear();
            if (lfs::core::native_fs::exists(target_dir, ec) && !ec) {
                if (isReparseOrSymlink(target_dir)) {
                    out_error = "target directory is a reparse point or symlink";
                    cleanup_stage();
                    return false;
                }
                if (isVerifiedRegularFile(target_file, *source_hash, stop)) {
                    cleanup_stage();
                    out_published_path = target_file;
                    out_sha256 = *source_hash;
                    return true;
                }
                if (stop.stop_requested()) {
                    out_error = "cancelled";
                    cleanup_stage();
                    return false;
                }
                const auto stale_dir = provider_root / std::format(".stale-{}-{}-{}", currentPid(), ticks, seq);
                lfs::core::native_fs::rename(target_dir, stale_dir, ec);
                if (ec) {
                    out_error = "unable to publish versioned directory: " + ec.message();
                    cleanup_stage();
                    return false;
                }
                removeDirectoryIfSafe(stale_dir, stop);
            }

            if (stop.stop_requested()) {
                out_error = "cancelled";
                cleanup_stage();
                return false;
            }

            ec.clear();
            lfs::core::native_fs::rename(stage_dir, target_dir, ec);
            if (ec) {
                cleanup_stage();
                if (isVerifiedRegularFile(target_file, *source_hash, stop)) {
                    out_published_path = target_file;
                    out_sha256 = *source_hash;
                    return true;
                }
                out_error = ec.message();
                return false;
            }

            out_published_path = target_file;
            out_sha256 = *source_hash;
            return true;
        }

        void pruneInactiveVersionDirs(const std::filesystem::path& provider_root,
                                      const std::string_view active_dir_name,
                                      std::stop_token stop) {
            if (stop.stop_requested() || isReparseOrSymlink(provider_root))
                return;
            std::error_code ec;
            if (!lfs::core::native_fs::is_directory(provider_root, ec) || ec)
                return;

            std::filesystem::directory_iterator it(lfs::core::native_fs::traversal_path(provider_root), ec);
            const std::filesystem::directory_iterator end;
            while (!ec && it != end && !stop.stop_requested()) {
                const auto entry_path = lfs::core::native_fs::entry_path(provider_root, it->path());
                const auto name = lfs::core::path_to_utf8(entry_path.filename());
                if (name != active_dir_name &&
                    (isRecognizedVersionDirName(name) || name.starts_with(".stale-") || name.starts_with(".stage-"))) {
                    removeDirectoryIfSafe(entry_path, stop);
                }
                it.increment(ec);
            }
        }

        bool isSafeDescriptorPath(const std::string_view path_utf8) {
            if (path_utf8.empty() || path_utf8.front() != '/')
                return false;
            for (const unsigned char ch : path_utf8) {
                if (ch < 0x20u || ch == 0x7Fu || ch == '%' || ch == '"' || ch == '\'' || ch == '\\' || ch == '`' ||
                    ch == '$') {
                    return false;
                }
            }
            return true;
        }

        std::optional<std::string> formatLinuxThumbnailerDescriptor(const std::string_view exec_path_utf8,
                                                                    const bool include_ply) {
            if (!isSafeDescriptorPath(exec_path_utf8))
                return std::nullopt;
            const std::string try_exec(exec_path_utf8);
            const std::string exec_token =
                try_exec.find(' ') != std::string::npos ? ("\"" + try_exec + "\"") : try_exec;
            std::string out = "[Thumbnailer Entry]\n";
            out += "TryExec=" + try_exec + "\n";
            out += "Exec=" + exec_token + " %i %o %s\n";
            out += include_ply ? "MimeType=application/x-lichtfeld-project;model/x-ply;\n"
                               : "MimeType=application/x-lichtfeld-project;\n";
            return out;
        }

        std::string shellQuoteSingle(const std::string_view value) {
            std::string out = "'";
            for (const char ch : value) {
                if (ch == '\'')
                    out += "'\\''";
                else
                    out.push_back(ch);
            }
            out.push_back('\'');
            return out;
        }

        std::string formatLinuxAdminInstallCommand(const std::filesystem::path& source_binary) {
            if (source_binary.empty())
                return "sudo install -Dm755 lichtfeld-thumbnailer /usr/local/bin/lichtfeld-thumbnailer";
            return "sudo install -Dm755 " + shellQuoteSingle(lfs::core::path_to_utf8(source_binary)) +
                   " /usr/local/bin/lichtfeld-thumbnailer";
        }

        bool desktopRequiresSystemBinaryForSandbox(const std::string_view xdg_current_desktop,
                                                   const std::string_view xdg_session_desktop,
                                                   const bool has_bwrap) {
            if (!has_bwrap)
                return false;
            const auto current = toLowerAscii(xdg_current_desktop);
            const auto session = toLowerAscii(xdg_session_desktop);
            return current.find("gnome") != std::string::npos || session.find("gnome") != std::string::npos;
        }

        bool autoSyncAllowed(const bool safe_mode,
                             const bool headless,
                             const bool prefs_writable,
                             const bool isolated_profile_without_override) {
            return !safe_mode && !headless && prefs_writable && !isolated_profile_without_override;
        }

        bool isNativeLinuxElfFile(const std::filesystem::path& path) {
#ifdef __linux__
            const int fd = ::open(path.c_str(), O_RDONLY | O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC);
            if (fd < 0)
                return false;
            struct stat st {};
            if (::fstat(fd, &st) != 0 || !S_ISREG(st.st_mode)) {
                ::close(fd);
                return false;
            }
            std::array<char, 4> magic{};
            const ssize_t got = ::read(fd, magic.data(), magic.size());
            ::close(fd);
            return got == 4 && magic[0] == '\x7F' && magic[1] == 'E' && magic[2] == 'L' && magic[3] == 'F';
#else
            if (isReparseOrSymlink(path))
                return false;
            std::error_code ec;
            if (!lfs::core::native_fs::is_regular_file(path, ec) || ec)
                return false;
            std::ifstream stream(lfs::core::native_fs::native_path(path), std::ios::binary);
            if (!stream)
                return false;
            std::array<char, 4> magic{};
            stream.read(magic.data(), static_cast<std::streamsize>(magic.size()));
            if (stream.gcount() != 4)
                return false;
            return magic[0] == '\x7F' && magic[1] == 'E' && magic[2] == 'L' && magic[3] == 'F';
#endif
        }

        std::string canonicalLichtMimeXml() {
            return "<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n"
                   "<!-- SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors\n"
                   "     SPDX-License-Identifier: GPL-3.0-or-later -->\n"
                   "<mime-info xmlns=\"http://www.freedesktop.org/standards/shared-mime-info\">\n"
                   "  <mime-type type=\"application/x-lichtfeld-project\">\n"
                   "    <comment>LichtFeld Studio project</comment>\n"
                   "    <magic>\n"
                   "      <match type=\"string\" offset=\"0\" value=\"\\x89LFS\\r\\n\\x1a\\n\"/>\n"
                   "    </magic>\n"
                   "    <glob pattern=\"*.licht\"/>\n"
                   "  </mime-type>\n"
                   "</mime-info>\n";
        }

        NativeThumbnailerStatus reconcileLinuxUserLayout(const LinuxReconcileEnv& env,
                                                         const bool licht_enabled,
                                                         const bool force_reinstall,
                                                         std::stop_token stop) {
            if (stop.stop_requested())
                return makeCancelledStatus(licht_enabled, false);

            NativeThumbnailerStatus status;
            status.supported = true;
            status.safe_mode = false;
            status.licht_enabled = licht_enabled;
            status.binary_available = !env.packaged_binary.empty();

            const auto mime_dir = env.xdg_data_home / "mime";
            const auto mime_xml_path = mime_dir / "packages" / "lichtfeld-studio.xml";
            const auto mime_marker_path = mime_dir / ".lichtfeld-mime-synced";
            const auto user_descriptor_path = env.xdg_data_home / "thumbnailers" / "lichtfeld-studio.thumbnailer";

            bool external_descriptor = false;
            for (const auto& dir : env.system_data_dirs) {
                if (stop.stop_requested())
                    return makeCancelledStatus(licht_enabled, false);
                if (dir == env.xdg_data_home)
                    continue;
                std::error_code ec;
                if (lfs::core::native_fs::is_regular_file(dir / "thumbnailers" / "lichtfeld-studio.thumbnailer", ec) &&
                    !ec) {
                    external_descriptor = true;
                    break;
                }
            }

            if (!licht_enabled) {
                if (stop.stop_requested())
                    return makeCancelledStatus(licht_enabled, false);
                if (!env.xdg_data_home.empty()) {
                    std::error_code ec;
                    const bool exists = lfs::core::native_fs::exists(user_descriptor_path, ec);
                    if (ec) {
                        status.state = NativeThumbnailerState::Failed;
                        status.status_key = std::string(nativeThumbnailerStatusKey(status.state));
                        status.detail = ec.message();
                        return status;
                    }
                    if (exists) {
                        lfs::core::native_fs::remove(user_descriptor_path, ec);
                        if (ec) {
                            status.state = NativeThumbnailerState::Failed;
                            status.status_key = std::string(nativeThumbnailerStatusKey(status.state));
                            status.detail = ec.message();
                            return status;
                        }
                    }
                }
                if (external_descriptor) {
                    status.externally_managed = true;
                    status.installed = true;
                    status.state = NativeThumbnailerState::ExternallyManaged;
                } else {
                    status.state = NativeThumbnailerState::Disabled;
                }
                status.status_key = std::string(nativeThumbnailerStatusKey(status.state));
                return status;
            }

            if (env.xdg_data_home.empty()) {
                status.state = NativeThumbnailerState::Failed;
                status.status_key = std::string(nativeThumbnailerStatusKey(status.state));
                status.detail = "XDG_DATA_HOME unavailable";
                return status;
            }

            // Helper to invalidate sync marker cleanly and surface removal failure.
            auto invalidateMimeMarker = [&](std::string& err) -> bool {
                std::error_code ec;
                const bool exists = lfs::core::native_fs::exists(mime_marker_path, ec);
                if (ec) {
                    err = ec.message();
                    return false;
                }
                if (exists) {
                    lfs::core::native_fs::remove(mime_marker_path, ec);
                    if (ec) {
                        err = ec.message();
                        return false;
                    }
                }
                return true;
            };

            // 1. Keep per-user MIME XML up to date and track successful update-mime-database via sync marker.
            const std::string expected_xml =
                env.mime_xml_content.empty() ? canonicalLichtMimeXml() : env.mime_xml_content;
            const std::string expected_xml_hash = sha256Hex(std::span<const std::uint8_t>(
                reinterpret_cast<const std::uint8_t*>(expected_xml.data()), expected_xml.size()));

            std::string existing_xml;
            const bool xml_matches =
                readAllTextFile(mime_xml_path, existing_xml, stop) && existing_xml == expected_xml;
            if (stop.stop_requested())
                return makeCancelledStatus(licht_enabled, false);

            bool mime_changed = false;
            if (!xml_matches || force_reinstall) {
                std::string marker_rm_err;
                if (!invalidateMimeMarker(marker_rm_err)) {
                    status.state = NativeThumbnailerState::Failed;
                    status.status_key = std::string(nativeThumbnailerStatusKey(status.state));
                    status.detail = marker_rm_err;
                    return status;
                }
                std::string write_err;
                if (!writeBytesAtomically(mime_xml_path, expected_xml.data(), expected_xml.size(), false, write_err,
                                          stop)) {
                    if (stop.stop_requested())
                        return makeCancelledStatus(licht_enabled, false);
                    status.state = NativeThumbnailerState::Failed;
                    status.status_key = std::string(nativeThumbnailerStatusKey(status.state));
                    status.detail = write_err;
                    return status;
                }
                mime_changed = true;
            }

            if (stop.stop_requested())
                return makeCancelledStatus(licht_enabled, false);

#ifdef __linux__
            const bool synced = isMimeDatabaseSynced(mime_dir, expected_xml_hash, stop);
#else
            std::string existing_marker;
            const bool synced =
                readAllTextFile(mime_marker_path, existing_marker, stop) && existing_marker == expected_xml_hash;
#endif
            if (stop.stop_requested())
                return makeCancelledStatus(licht_enabled, false);

            if ((mime_changed || !synced) && env.run_mime_updater) {
                // Invalidate marker before EVERY updater run (including cache-missing/stale retries).
                std::string marker_rm_err;
                if (!invalidateMimeMarker(marker_rm_err)) {
                    status.state = NativeThumbnailerState::Failed;
                    status.status_key = std::string(nativeThumbnailerStatusKey(status.state));
                    status.detail = marker_rm_err;
                    return status;
                }
                if (stop.stop_requested())
                    return makeCancelledStatus(licht_enabled, false);
                const auto [exit_code, msg] = env.run_mime_updater(mime_dir, stop);
                if (stop.stop_requested())
                    return makeCancelledStatus(licht_enabled, false);
                if (exit_code != 0) {
                    status.state = NativeThumbnailerState::Failed;
                    status.status_key = std::string(nativeThumbnailerStatusKey(status.state));
                    status.detail = msg.empty() ? "update-mime-database failed" : msg;
                    return status;
                }
                std::string marker_err;
                if (!writeBytesAtomically(mime_marker_path, expected_xml_hash.data(), expected_xml_hash.size(), false,
                                          marker_err, stop)) {
                    if (stop.stop_requested())
                        return makeCancelledStatus(licht_enabled, false);
                    status.state = NativeThumbnailerState::Failed;
                    status.status_key = std::string(nativeThumbnailerStatusKey(status.state));
                    status.detail = marker_err;
                    return status;
                }
            }

            if (stop.stop_requested())
                return makeCancelledStatus(licht_enabled, false);

            // 2. Sync user-local ~/.local/bin/lichtfeld-thumbnailer and verify/repair execute permissions.
            std::optional<std::string> packaged_hash;
            std::filesystem::path user_bin_path;
            if (!env.packaged_binary.empty()) {
                packaged_hash = sha256File(env.packaged_binary, stop);
                if (stop.stop_requested())
                    return makeCancelledStatus(licht_enabled, false);
                if (!packaged_hash) {
                    status.state = NativeThumbnailerState::Failed;
                    status.status_key = std::string(nativeThumbnailerStatusKey(status.state));
                    status.detail = "unable to hash packaged lichtfeld-thumbnailer";
                    return status;
                }
                if (!env.user_bin_dir.empty()) {
                    user_bin_path = env.user_bin_dir / "lichtfeld-thumbnailer";
                    const bool reuse_verified =
                        !force_reinstall && isVerifiedRegularFile(user_bin_path, *packaged_hash, stop);
                    if (stop.stop_requested())
                        return makeCancelledStatus(licht_enabled, false);
                    if (!reuse_verified) {
                        std::string copy_err;
                        if (!copyFileBytes(env.packaged_binary, user_bin_path, true, copy_err, stop)) {
                            if (stop.stop_requested())
                                return makeCancelledStatus(licht_enabled, false);
                            status.state = NativeThumbnailerState::Failed;
                            status.status_key = std::string(nativeThumbnailerStatusKey(status.state));
                            status.detail = copy_err;
                            return status;
                        }
                        if (stop.stop_requested())
                            return makeCancelledStatus(licht_enabled, false);
                        if (!isVerifiedRegularFile(user_bin_path, *packaged_hash, stop)) {
                            if (stop.stop_requested())
                                return makeCancelledStatus(licht_enabled, false);
                            status.state = NativeThumbnailerState::Failed;
                            status.status_key = std::string(nativeThumbnailerStatusKey(status.state));
                            status.detail = "user thumbnailer SHA-256 verification failed";
                            return status;
                        }
                    }
                    if (stop.stop_requested())
                        return makeCancelledStatus(licht_enabled, false);
#ifdef __linux__
                    if (!isUsableExecutableFile(user_bin_path)) {
                        if (::chmod(user_bin_path.c_str(), 0755) != 0 || !isUsableExecutableFile(user_bin_path)) {
                            status.state = NativeThumbnailerState::Failed;
                            status.status_key = std::string(nativeThumbnailerStatusKey(status.state));
                            status.detail = "unable to set execute permission on user thumbnailer";
                            return status;
                        }
                    }
#endif
                }
            }

            if (stop.stop_requested())
                return makeCancelledStatus(licht_enabled, false);

                // 3. Evaluate ALL system binary candidates (prefer exact SHA-256 match, reject symlinks & legacy scripts).
#ifdef __linux__
            const auto selected_sys = selectBestSystemBinary(env.system_bin_candidates, packaged_hash, stop);
            if (stop.stop_requested())
                return makeCancelledStatus(licht_enabled, false);
#else
            struct PortableSelected {
                std::filesystem::path path;
                bool exact_match = false;
                bool compatible_native = false;
            } selected_sys;
            for (const auto& candidate : env.system_bin_candidates) {
                if (stop.stop_requested())
                    return makeCancelledStatus(licht_enabled, false);
                std::error_code ec;
                if (isReparseOrSymlink(candidate) || !lfs::core::native_fs::is_regular_file(candidate, ec) || ec)
                    continue;
                if (!isNativeLinuxElfFile(candidate))
                    continue;
                const auto candidate_hash = sha256File(candidate, stop);
                if (stop.stop_requested())
                    return makeCancelledStatus(licht_enabled, false);
                if (packaged_hash && candidate_hash && *candidate_hash == *packaged_hash) {
                    selected_sys = {candidate, true, true};
                    break;
                }
                if (selected_sys.path.empty())
                    selected_sys = {candidate, !packaged_hash.has_value(), true};
            }
#endif

            const bool sandbox_needs_system = desktopRequiresSystemBinaryForSandbox(
                env.xdg_current_desktop, env.xdg_session_desktop, env.has_bwrap);

            if (selected_sys.compatible_native) {
                const auto descriptor =
                    formatLinuxThumbnailerDescriptor(lfs::core::path_to_utf8(selected_sys.path), false);
                if (!descriptor) {
                    status.state = NativeThumbnailerState::Failed;
                    status.status_key = std::string(nativeThumbnailerStatusKey(status.state));
                    status.detail = "unsupported characters in system thumbnailer path";
                    return status;
                }
                std::string existing_desc;
                const bool desc_matches =
                    readAllTextFile(user_descriptor_path, existing_desc, stop) && existing_desc == *descriptor;
                if (stop.stop_requested())
                    return makeCancelledStatus(licht_enabled, false);
                if (force_reinstall || !desc_matches) {
                    std::string write_err;
                    if (!writeBytesAtomically(user_descriptor_path, descriptor->data(), descriptor->size(), false,
                                              write_err, stop)) {
                        if (stop.stop_requested())
                            return makeCancelledStatus(licht_enabled, false);
                        status.state = NativeThumbnailerState::Failed;
                        status.status_key = std::string(nativeThumbnailerStatusKey(status.state));
                        status.detail = write_err;
                        return status;
                    }
                }
                status.installed = true;
                status.working = true;
                status.system_installed = true;
                status.install_path = lfs::core::path_to_utf8(selected_sys.path);
                if (!selected_sys.exact_match) {
                    status.outdated = true;
                    status.admin_install_command = formatLinuxAdminInstallCommand(env.packaged_binary);
                    status.state = NativeThumbnailerState::Outdated;
                } else {
                    status.state = NativeThumbnailerState::Enabled;
                }
                status.status_key = std::string(nativeThumbnailerStatusKey(status.state));
                return status;
            }

            if (sandbox_needs_system) {
                if (stop.stop_requested())
                    return makeCancelledStatus(licht_enabled, false);
                // Never publish an unusable home-directory descriptor on GNOME + bwrap.
                std::error_code rm_ec;
                const bool has_stale = lfs::core::native_fs::exists(user_descriptor_path, rm_ec);
                if (rm_ec) {
                    status.state = NativeThumbnailerState::Failed;
                    status.status_key = std::string(nativeThumbnailerStatusKey(status.state));
                    status.detail = rm_ec.message();
                    return status;
                }
                if (has_stale) {
                    lfs::core::native_fs::remove(user_descriptor_path, rm_ec);
                    if (rm_ec) {
                        status.state = NativeThumbnailerState::Failed;
                        status.status_key = std::string(nativeThumbnailerStatusKey(status.state));
                        status.detail = rm_ec.message();
                        return status;
                    }
                }
                status.system_install_required = true;
                status.installed = false;
                status.working = false;
                if (!env.packaged_binary.empty())
                    status.admin_install_command = formatLinuxAdminInstallCommand(env.packaged_binary);
                status.state = NativeThumbnailerState::SystemInstallRequired;
                status.status_key = std::string(nativeThumbnailerStatusKey(status.state));
                return status;
            }

            if (user_bin_path.empty()) {
                status.state = NativeThumbnailerState::Failed;
                status.status_key = std::string(nativeThumbnailerStatusKey(status.state));
                status.detail = "lichtfeld-thumbnailer binary not found";
                return status;
            }

            const auto descriptor = formatLinuxThumbnailerDescriptor(lfs::core::path_to_utf8(user_bin_path), false);
            if (!descriptor) {
                status.state = NativeThumbnailerState::Failed;
                status.status_key = std::string(nativeThumbnailerStatusKey(status.state));
                status.detail = "unsupported characters in user thumbnailer path";
                return status;
            }
            std::string existing_desc;
            const bool desc_matches =
                readAllTextFile(user_descriptor_path, existing_desc, stop) && existing_desc == *descriptor;
            if (stop.stop_requested())
                return makeCancelledStatus(licht_enabled, false);
            if (force_reinstall || !desc_matches) {
                std::string write_err;
                if (!writeBytesAtomically(user_descriptor_path, descriptor->data(), descriptor->size(), false,
                                          write_err, stop)) {
                    if (stop.stop_requested())
                        return makeCancelledStatus(licht_enabled, false);
                    status.state = NativeThumbnailerState::Failed;
                    status.status_key = std::string(nativeThumbnailerStatusKey(status.state));
                    status.detail = write_err;
                    return status;
                }
            }
            status.installed = true;
            status.working = true;
            status.system_installed = false;
            status.install_path = lfs::core::path_to_utf8(user_bin_path);
            status.state = NativeThumbnailerState::Enabled;
            status.status_key = std::string(nativeThumbnailerStatusKey(status.state));
            return status;
        }

    } // namespace detail

} // namespace lfs::vis::gui
