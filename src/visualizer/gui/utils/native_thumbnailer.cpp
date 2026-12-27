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
            status.ply_enabled = false;
            status.pending = status.supported && !status.safe_mode;
            status.state = status.supported ? NativeThumbnailerState::Pending : NativeThumbnailerState::Unsupported;
            status.status_key = std::string(nativeThumbnailerStatusKey(status.state));
            return status;
        }

        [[nodiscard]] NativeThumbnailerStatus makeCancelledStatus(const bool licht_enabled,
                                                                  const bool ply_enabled,
                                                                  const bool safe_mode) noexcept {
            NativeThumbnailerStatus status;
            status.supported = platformSupported();
            status.safe_mode = safe_mode;
            status.licht_enabled = licht_enabled;
            status.ply_enabled = ply_enabled;
            status.state = (licht_enabled || ply_enabled) ? NativeThumbnailerState::Pending
                                                          : NativeThumbnailerState::Disabled;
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

        enum class FileReadStatus : std::uint8_t {
            Ok,
            NotFound,
            Cancelled,
            Error,
        };

        // Non-blocking regular-file reader distinguishing NotFound vs Error (rejects symlinks, reparse points, FIFOs).
        [[nodiscard]] FileReadStatus readAllTextFileStatus(const std::filesystem::path& path,
                                                           std::string& out,
                                                           std::stop_token stop = {}) {
            out.clear();
            if (stop.stop_requested())
                return FileReadStatus::Cancelled;
#ifdef __linux__
            const int fd = ::open(path.c_str(), O_RDONLY | O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC);
            if (fd < 0)
                return errno == ENOENT ? FileReadStatus::NotFound : FileReadStatus::Error;
            struct stat st {};
            if (::fstat(fd, &st) != 0 || !S_ISREG(st.st_mode) || st.st_size < 0 ||
                static_cast<std::uint64_t>(st.st_size) > kMaxMetadataFileBytes) {
                ::close(fd);
                return FileReadStatus::Error;
            }
            out.reserve(static_cast<std::size_t>(st.st_size));
            std::array<char, 16384> buf{};
            while (true) {
                if (stop.stop_requested()) {
                    ::close(fd);
                    out.clear();
                    return FileReadStatus::Cancelled;
                }
                const ssize_t n = ::read(fd, buf.data(), buf.size());
                if (n < 0) {
                    if (errno == EINTR)
                        continue;
                    ::close(fd);
                    out.clear();
                    return FileReadStatus::Error;
                }
                if (n == 0)
                    break;
                if (out.size() + static_cast<std::size_t>(n) > kMaxMetadataFileBytes) {
                    ::close(fd);
                    out.clear();
                    return FileReadStatus::Error;
                }
                out.append(buf.data(), static_cast<std::size_t>(n));
            }
            ::close(fd);
            return FileReadStatus::Ok;
#else
            std::error_code sym_ec;
            const auto sym = lfs::core::native_fs::symlink_status(path, sym_ec);
            if (sym.type() == std::filesystem::file_type::not_found)
                return FileReadStatus::NotFound;
            if (sym_ec)
                return FileReadStatus::Error;
            if (isReparseOrSymlink(path))
                return FileReadStatus::Error;
            std::error_code ec;
            if (!lfs::core::native_fs::is_regular_file(path, ec) || ec)
                return FileReadStatus::Error;
            std::ifstream stream(lfs::core::native_fs::native_path(path), std::ios::binary);
            if (!stream)
                return FileReadStatus::Error;
            std::array<char, 16384> buf{};
            while (stream) {
                if (stop.stop_requested()) {
                    out.clear();
                    return FileReadStatus::Cancelled;
                }
                stream.read(buf.data(), static_cast<std::streamsize>(buf.size()));
                const auto got = stream.gcount();
                if (got > 0) {
                    if (out.size() + static_cast<std::size_t>(got) > kMaxMetadataFileBytes) {
                        out.clear();
                        return FileReadStatus::Error;
                    }
                    out.append(buf.data(), static_cast<std::size_t>(got));
                }
            }
            if (!stream.eof()) {
                out.clear();
                return FileReadStatus::Error;
            }
            return FileReadStatus::Ok;
#endif
        }

        [[nodiscard]] bool readAllTextFile(const std::filesystem::path& path,
                                           std::string& out,
                                           std::stop_token stop = {}) {
            return readAllTextFileStatus(path, out, stop) == FileReadStatus::Ok;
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

        // Cross-platform Windows HKCU thumbnail provider constants (used by Win32 adapter & portable unit tests).
        constexpr std::uint32_t kRegTypeSz = 1u;
        constexpr std::uint32_t kRegTypeExpandSz = 2u;
        constexpr std::uint32_t kRegTypeBinary = 3u;
        constexpr std::uint32_t kRegTypeDword = 4u;
        constexpr std::uint32_t kPriorPlySnapshotVersion = 1u;
        constexpr std::size_t kMaxRegRawBytes = 65536u;

        constexpr wchar_t kLichtClsidW[] = L"{A7B4F2E1-6C89-4D3A-9B12-4E8F5A1C3D70}";
        constexpr wchar_t kLichtClsidKeyW[] =
            L"Software\\Classes\\CLSID\\{A7B4F2E1-6C89-4D3A-9B12-4E8F5A1C3D70}";
        constexpr wchar_t kLichtInprocKeyW[] =
            L"Software\\Classes\\CLSID\\{A7B4F2E1-6C89-4D3A-9B12-4E8F5A1C3D70}\\InprocServer32";
        constexpr wchar_t kLichtShellExKeyW[] =
            L"Software\\Classes\\.licht\\ShellEx\\{E357FCCD-A995-4576-B01F-234630154E96}";
        constexpr wchar_t kLichtProviderNameW[] = L"LichtFeld Studio Project Thumbnail Provider";

        constexpr wchar_t kPlyClsidW[] = L"{B8C5E3F2-7D9A-4E4B-8C23-5F9A6B2D4E81}";
        constexpr wchar_t kPlyClsidKeyW[] =
            L"Software\\Classes\\CLSID\\{B8C5E3F2-7D9A-4E4B-8C23-5F9A6B2D4E81}";
        constexpr wchar_t kPlyInprocKeyW[] =
            L"Software\\Classes\\CLSID\\{B8C5E3F2-7D9A-4E4B-8C23-5F9A6B2D4E81}\\InprocServer32";
        constexpr wchar_t kPlyShellExKeyW[] =
            L"Software\\Classes\\.ply\\ShellEx\\{E357FCCD-A995-4576-B01F-234630154E96}";
        constexpr wchar_t kPlyProviderNameW[] = L"LichtFeld Studio 3D Gaussian PLY Thumbnail Provider";

        constexpr wchar_t kPriorPlyHandlerKeyW[] =
            L"Software\\LichtFeldStudio\\ThumbnailProvider\\PriorPlyHandler";
        constexpr wchar_t kThreadingModelW[] = L"Apartment";
        constexpr char kWindowsDllFilename[] = "LichtFeldThumbnail.dll";

        [[nodiscard]] wchar_t toLowerAsciiW(const wchar_t ch) noexcept {
            if (ch >= L'A' && ch <= L'Z')
                return static_cast<wchar_t>(ch - L'A' + L'a');
            return ch;
        }

        [[nodiscard]] bool equalsIgnoreCaseW(std::wstring_view a, std::wstring_view b) noexcept {
            if (a.size() != b.size())
                return false;
            for (std::size_t i = 0; i < a.size(); ++i) {
                if (toLowerAsciiW(a[i]) != toLowerAsciiW(b[i]))
                    return false;
            }
            return true;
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

            bool operator==(const PriorWindowsClassReg&) const = default;
        };

        [[nodiscard]] bool snapshotPriorWindowsClassReg(const detail::WindowsRegStore& reg,
                                                        std::wstring_view clsid_key,
                                                        std::wstring_view inproc_key,
                                                        PriorWindowsClassReg& prior) {
            prior = {};
            const auto clsid_exists = reg.keyExists(clsid_key);
            if (clsid_exists == detail::RegQueryStatus::Error)
                return false;
            prior.clsid_key_existed = clsid_exists == detail::RegQueryStatus::Found;
            if (!prior.clsid_key_existed)
                return true;

            const auto name_q = reg.queryString(clsid_key, L"", prior.clsid_name);
            if (name_q == detail::RegQueryStatus::Error)
                return false;
            prior.had_clsid_name = name_q == detail::RegQueryStatus::Found;

            const auto inproc_exists = reg.keyExists(inproc_key);
            if (inproc_exists == detail::RegQueryStatus::Error)
                return false;
            prior.inproc_key_existed = inproc_exists == detail::RegQueryStatus::Found;
            if (!prior.inproc_key_existed)
                return true;

            const auto inproc_q = reg.queryString(inproc_key, L"", prior.inproc_path);
            if (inproc_q == detail::RegQueryStatus::Error)
                return false;
            prior.had_inproc = inproc_q == detail::RegQueryStatus::Found;

            const auto thread_q = reg.queryString(inproc_key, L"ThreadingModel", prior.threading);
            if (thread_q == detail::RegQueryStatus::Error)
                return false;
            prior.had_threading = thread_q == detail::RegQueryStatus::Found;
            return true;
        }

        void restorePriorWindowsClassReg(detail::WindowsRegStore& reg,
                                         std::wstring_view clsid_key,
                                         std::wstring_view inproc_key,
                                         const PriorWindowsClassReg& prior) {
            bool ignored = false;
            if (!prior.clsid_key_existed) {
                (void)reg.deleteTreeIfExists(clsid_key, ignored);
                return;
            }
            if (prior.had_clsid_name)
                (void)reg.setStringIfChanged(clsid_key, L"", prior.clsid_name, ignored);
            else
                (void)reg.deleteValueIfExists(clsid_key, L"", ignored);

            if (!prior.inproc_key_existed) {
                (void)reg.deleteTreeIfExists(inproc_key, ignored);
                return;
            }
            if (prior.had_inproc)
                (void)reg.setStringIfChanged(inproc_key, L"", prior.inproc_path, ignored);
            else
                (void)reg.deleteValueIfExists(inproc_key, L"", ignored);

            if (prior.had_threading)
                (void)reg.setStringIfChanged(inproc_key, L"ThreadingModel", prior.threading, ignored);
            else
                (void)reg.deleteValueIfExists(inproc_key, L"ThreadingModel", ignored);
        }

        struct ShellExInspection {
            bool ok = false;
            bool key_existed = false;
            bool had_value = false;
            bool is_ours = false;
            bool is_foreign = false;
            std::wstring handler_string;
            detail::RegRawValue raw_value;
        };

        [[nodiscard]] ShellExInspection inspectShellExHandler(const detail::WindowsRegStore& reg,
                                                              std::wstring_view shellex_key,
                                                              std::wstring_view expected_clsid) {
            ShellExInspection info;
            const auto exists = reg.keyExists(shellex_key);
            if (exists == detail::RegQueryStatus::Error)
                return info;
            info.key_existed = exists == detail::RegQueryStatus::Found;
            if (!info.key_existed) {
                info.ok = true;
                return info;
            }

            const auto raw_q = reg.queryRawValue(shellex_key, L"", info.raw_value);
            if (raw_q == detail::RegQueryStatus::Error)
                return info;
            if (raw_q == detail::RegQueryStatus::NotFound) {
                info.ok = true;
                return info;
            }
            info.had_value = true;

            if (info.raw_value.type == kRegTypeSz || info.raw_value.type == kRegTypeExpandSz) {
                const auto str_q = reg.queryString(shellex_key, L"", info.handler_string);
                if (str_q != detail::RegQueryStatus::Found)
                    return info;
                info.is_ours = equalsIgnoreCaseW(info.handler_string, expected_clsid);
                info.is_foreign = !info.handler_string.empty() && !info.is_ours;
                info.ok = true;
                return info;
            }

            // Non-string value: treat as external and preserve its raw type/bytes without corrupting it.
            info.is_ours = false;
            info.is_foreign = true;
            info.ok = true;
            return info;
        }

        [[nodiscard]] bool shellExStateEqual(const ShellExInspection& a, const ShellExInspection& b) noexcept {
            if (a.key_existed != b.key_existed || a.had_value != b.had_value)
                return false;
            if (!a.had_value)
                return true;
            return a.raw_value.type == b.raw_value.type && a.raw_value.data == b.raw_value.data;
        }

        void restoreShellExSnapshot(detail::WindowsRegStore& reg,
                                    std::wstring_view shellex_key,
                                    const ShellExInspection& before) {
            bool ignored = false;
            if (!before.key_existed) {
                (void)reg.deleteTreeIfExists(shellex_key, ignored);
                return;
            }
            if (before.had_value) {
                (void)reg.setRawValue(shellex_key, L"", before.raw_value.type, before.raw_value.data, ignored);
                return;
            }
            (void)reg.createKey(shellex_key, ignored);
            (void)reg.deleteValueIfExists(shellex_key, L"", ignored);
        }

        enum class PriorPlySnapshotState : std::uint8_t {
            Absent,
            Incomplete,
            Retired,
            ValidV1,
            UnsupportedVersion,
            Error,
        };

        struct PriorPlySnapshot {
            PriorPlySnapshotState state = PriorPlySnapshotState::Absent;
            std::uint32_t version = 0;
            bool key_existed = false;
            bool had_value = false;
            std::uint32_t value_type = 0;
            std::vector<std::uint8_t> value_data;
            // Exact captured raw entries for every mutable snapshot state (Incomplete, Retired, ValidV1).
            std::vector<std::pair<std::wstring, detail::RegRawValue>> raw_entries;
        };

        [[nodiscard]] PriorPlySnapshot inspectPriorPlySnapshot(const detail::WindowsRegStore& reg) {
            PriorPlySnapshot snap;
            const auto exists = reg.keyExists(kPriorPlyHandlerKeyW);
            if (exists == detail::RegQueryStatus::Error) {
                snap.state = PriorPlySnapshotState::Error;
                return snap;
            }
            if (exists == detail::RegQueryStatus::NotFound) {
                snap.state = PriorPlySnapshotState::Absent;
                return snap;
            }

            std::uint32_t ver = 0;
            const auto ver_q = reg.queryDword(kPriorPlyHandlerKeyW, L"SnapshotVersion", ver);
            if (ver_q == detail::RegQueryStatus::Error) {
                snap.state = PriorPlySnapshotState::Error;
                return snap;
            }
            if (ver_q == detail::RegQueryStatus::Found && ver > kPriorPlySnapshotVersion) {
                snap.version = ver;
                snap.state = PriorPlySnapshotState::UnsupportedVersion;
                return snap;
            }

            // Capture exact raw values for all managed PriorPlyHandler fields (SnapshotVersion last).
            for (const wchar_t* name : {L"KeyExisted", L"HadValue", L"ValueType", L"ValueData", L"SnapshotVersion"}) {
                detail::RegRawValue rv;
                const auto rq = reg.queryRawValue(kPriorPlyHandlerKeyW, name, rv);
                if (rq == detail::RegQueryStatus::Error) {
                    snap.state = PriorPlySnapshotState::Error;
                    return snap;
                }
                if (rq == detail::RegQueryStatus::Found)
                    snap.raw_entries.emplace_back(name, std::move(rv));
            }

            // Re-verify SnapshotVersion after reading raw fields to detect concurrent out-of-lock schema changes.
            std::uint32_t ver_after = 0;
            const auto ver_after_q = reg.queryDword(kPriorPlyHandlerKeyW, L"SnapshotVersion", ver_after);
            if (ver_after_q == detail::RegQueryStatus::Error) {
                snap.state = PriorPlySnapshotState::Error;
                return snap;
            }
            if (ver_after_q == detail::RegQueryStatus::Found && ver_after > kPriorPlySnapshotVersion) {
                snap.version = ver_after;
                snap.state = PriorPlySnapshotState::UnsupportedVersion;
                return snap;
            }
            if (ver_after_q != ver_q || (ver_q == detail::RegQueryStatus::Found && ver_after != ver)) {
                snap.state = PriorPlySnapshotState::Error;
                return snap;
            }

            if (ver_q == detail::RegQueryStatus::NotFound) {
                snap.state = PriorPlySnapshotState::Incomplete;
                return snap;
            }
            snap.version = ver;
            if (ver == 0u) {
                snap.state = PriorPlySnapshotState::Retired;
                return snap;
            }

            // Decode ValidV1 fields strictly from already-captured raw_entries (zero extra registry reads after the
            // final SnapshotVersion recheck above).
            auto find_raw = [&](std::wstring_view name) -> const detail::RegRawValue* {
                for (const auto& [k, v] : snap.raw_entries) {
                    if (k == name)
                        return &v;
                }
                return nullptr;
            };
            auto decode_dword = [&](std::wstring_view name, std::uint32_t& out) -> bool {
                const auto* rv = find_raw(name);
                if (!rv || rv->type != kRegTypeDword || rv->data.size() != 4u)
                    return false;
                out = static_cast<std::uint32_t>(rv->data[0]) | (static_cast<std::uint32_t>(rv->data[1]) << 8) |
                      (static_cast<std::uint32_t>(rv->data[2]) << 16) |
                      (static_cast<std::uint32_t>(rv->data[3]) << 24);
                return true;
            };

            std::uint32_t raw_ver = 0;
            std::uint32_t key_existed = 0;
            std::uint32_t had_value = 0;
            if (!decode_dword(L"SnapshotVersion", raw_ver) || raw_ver != ver ||
                !decode_dword(L"KeyExisted", key_existed) || !decode_dword(L"HadValue", had_value)) {
                snap.state = PriorPlySnapshotState::Error;
                return snap;
            }
            snap.key_existed = key_existed != 0u;
            snap.had_value = had_value != 0u;
            if (snap.key_existed && snap.had_value) {
                std::uint32_t prior_type = 0;
                const auto* prior_data = find_raw(L"ValueData");
                if (!decode_dword(L"ValueType", prior_type) || !prior_data || prior_data->type != kRegTypeBinary) {
                    snap.state = PriorPlySnapshotState::Error;
                    return snap;
                }
                snap.value_type = prior_type;
                snap.value_data = prior_data->data;
            }
            snap.state = PriorPlySnapshotState::ValidV1;
            return snap;
        }

        void restorePriorPlySnapshot(detail::WindowsRegStore& reg, const PriorPlySnapshot& before) {
            // Never overwrite or delete a newer/unsupported schema version or when live state cannot be queried.
            std::uint32_t live_ver = 0;
            const auto live_q = reg.queryDword(kPriorPlyHandlerKeyW, L"SnapshotVersion", live_ver);
            if (live_q == detail::RegQueryStatus::Error ||
                (live_q == detail::RegQueryStatus::Found && live_ver > kPriorPlySnapshotVersion)) {
                return;
            }
            bool ignored = false;
            if (before.state == PriorPlySnapshotState::Absent) {
                (void)reg.deleteTreeIfExists(kPriorPlyHandlerKeyW, ignored);
                return;
            }
            if (before.state == PriorPlySnapshotState::Incomplete || before.state == PriorPlySnapshotState::Retired ||
                before.state == PriorPlySnapshotState::ValidV1) {
                (void)reg.deleteTreeIfExists(kPriorPlyHandlerKeyW, ignored);
                (void)reg.createKey(kPriorPlyHandlerKeyW, ignored);
                for (const auto& [name, rv] : before.raw_entries)
                    (void)reg.setRawValue(kPriorPlyHandlerKeyW, name, rv.type, rv.data, ignored);
            }
        }

        class WindowsTxRollbackGuard {
        public:
            WindowsTxRollbackGuard() = default;
            ~WindowsTxRollbackGuard() {
                if (!committed_)
                    rollback();
            }

            WindowsTxRollbackGuard(const WindowsTxRollbackGuard&) = delete;
            WindowsTxRollbackGuard& operator=(const WindowsTxRollbackGuard&) = delete;

            void pushUndo(std::function<void()> fn) { undo_stack_.push_back(std::move(fn)); }

            void commit() noexcept { committed_ = true; }

            void rollback() noexcept {
                for (auto it = undo_stack_.rbegin(); it != undo_stack_.rend(); ++it) {
                    try {
                        (*it)();
                    } catch (const std::exception&) {
                        // LFS-CENSUS-OK(empty-catch): rollback must remain noexcept while unwinding all prior writes.
                    }
                }
                undo_stack_.clear();
                committed_ = true;
            }

        private:
            std::vector<std::function<void()>> undo_stack_;
            bool committed_ = false;
        };

        [[nodiscard]] bool writeAndVerifyComClass(detail::WindowsRegStore& reg,
                                                  std::wstring_view clsid_key,
                                                  std::wstring_view inproc_key,
                                                  const std::wstring& provider_name,
                                                  const std::wstring& published_w,
                                                  bool& reg_changed,
                                                  std::string& out_error,
                                                  std::stop_token stop) {
            if (stop.stop_requested())
                return false;
            bool class_ok =
                !stop.stop_requested() &&
                reg.setStringIfChanged(clsid_key, L"", provider_name, reg_changed) &&
                !stop.stop_requested() &&
                reg.setStringIfChanged(inproc_key, L"", published_w, reg_changed) &&
                !stop.stop_requested() &&
                reg.setStringIfChanged(inproc_key, L"ThreadingModel", kThreadingModelW, reg_changed);
            if (class_ok && !stop.stop_requested()) {
                std::wstring verify_inproc;
                std::wstring verify_threading;
                class_ok =
                    reg.queryString(inproc_key, L"", verify_inproc) == detail::RegQueryStatus::Found &&
                    verify_inproc == published_w &&
                    reg.queryString(inproc_key, L"ThreadingModel", verify_threading) == detail::RegQueryStatus::Found &&
                    verify_threading == kThreadingModelW;
            }
            if (!class_ok && !stop.stop_requested())
                out_error = "HKCU COM class registration failed";
            return class_ok && !stop.stop_requested();
        }

        // Retires commit marker BEFORE deleting PriorPlyHandler, arming undo ONLY AFTER a mutation actually succeeds.
        [[nodiscard]] bool retireAndDeletePriorPlySnapshot(detail::WindowsRegStore& reg,
                                                           WindowsTxRollbackGuard& tx,
                                                           std::string& out_error,
                                                           std::stop_token stop) {
            if (stop.stop_requested())
                return false;
            const auto snap = inspectPriorPlySnapshot(reg);
            if (snap.state == PriorPlySnapshotState::Absent)
                return true;
            if (snap.state == PriorPlySnapshotState::UnsupportedVersion) {
                out_error = "unsupported PriorPlyHandler schema version";
                return false;
            }
            if (snap.state == PriorPlySnapshotState::Error) {
                out_error = "unable to inspect PriorPlyHandler snapshot for cleanup";
                return false;
            }
            bool undo_armed = false;
            // Invalidate commit marker first so a failed tree delete can never leave a stale ValidV1 snapshot.
            if (snap.state == PriorPlySnapshotState::ValidV1) {
                if (!reg.setDword(kPriorPlyHandlerKeyW, L"SnapshotVersion", 0u)) {
                    out_error = "unable to retire PriorPlyHandler snapshot marker";
                    return false;
                }
                tx.pushUndo([&reg, snap] { restorePriorPlySnapshot(reg, snap); });
                undo_armed = true;
            }
            if (stop.stop_requested())
                return false;
            bool deleted = false;
            if (!reg.deleteTreeIfExists(kPriorPlyHandlerKeyW, deleted)) {
                out_error = "unable to remove retired PriorPlyHandler snapshot";
                return false;
            }
            if (deleted && !undo_armed)
                tx.pushUndo([&reg, snap] { restorePriorPlySnapshot(reg, snap); });
            return true;
        }

        // Once-only snapshot of HKCU .ply ShellEx before LichtFeld Studio first registers CLSID_PlyThumbnailProvider.
        [[nodiscard]] bool ensurePriorPlySnapshot(detail::WindowsRegStore& reg,
                                                  const ShellExInspection& ply_info,
                                                  const PriorPlySnapshot& /*existing_snap*/,
                                                  WindowsTxRollbackGuard& tx,
                                                  std::string& out_error,
                                                  std::stop_token stop) {
            if (stop.stop_requested())
                return false;
            // Reinspect live PriorPlyHandler immediately before mutating so a concurrent UnsupportedVersion is safe.
            const auto live_snap = inspectPriorPlySnapshot(reg);
            if (live_snap.state == PriorPlySnapshotState::Error) {
                out_error = "unable to inspect prior .ply handler snapshot";
                return false;
            }
            if (live_snap.state == PriorPlySnapshotState::UnsupportedVersion) {
                out_error = "unsupported PriorPlyHandler schema version";
                return false;
            }
            // Never snapshot our own CLSID as a prior handler (preserves ValidV1 across upgrades/repairs).
            if (ply_info.is_ours)
                return true;
            // Preserve existing ValidV1 during startup repair, but refresh when explicitly reclaiming from a foreign
            // handler B (reachable only when req.explicit_ply_enable is true) so later opt-out restores B, not stale A.
            if (live_snap.state == PriorPlySnapshotState::ValidV1 && !ply_info.is_foreign)
                return true;

            bool undo_armed = false;
            auto arm_undo = [&] {
                if (!undo_armed) {
                    tx.pushUndo([&reg, live_snap] { restorePriorPlySnapshot(reg, live_snap); });
                    undo_armed = true;
                }
            };

            if (live_snap.state != PriorPlySnapshotState::Absent) {
                bool deleted = false;
                if (!reg.deleteTreeIfExists(kPriorPlyHandlerKeyW, deleted)) {
                    out_error = "unable to reset incomplete prior .ply handler snapshot";
                    return false;
                }
                if (deleted)
                    arm_undo();
                if (stop.stop_requested())
                    return false;
            }

            if (!reg.setDword(kPriorPlyHandlerKeyW, L"KeyExisted", ply_info.key_existed ? 1u : 0u)) {
                out_error = "unable to save prior .ply handler snapshot";
                return false;
            }
            arm_undo();

            bool ok = !stop.stop_requested() &&
                      reg.setDword(kPriorPlyHandlerKeyW, L"HadValue", ply_info.had_value ? 1u : 0u) &&
                      !stop.stop_requested() &&
                      reg.setDword(kPriorPlyHandlerKeyW, L"ValueType",
                                   ply_info.had_value ? ply_info.raw_value.type : 0u);
            if (ok && ply_info.had_value && !stop.stop_requested()) {
                bool raw_changed = false;
                ok = reg.setRawValue(kPriorPlyHandlerKeyW, L"ValueData", kRegTypeBinary,
                                     ply_info.raw_value.data, raw_changed);
            }
            // Same-root LichtFeld processes serialize under InterprocessLock; re-check live SnapshotVersion right
            // before commit to guard against out-of-lock newer schemas cleanly.
            if (ok && !stop.stop_requested()) {
                std::uint32_t pre_commit_ver = 0;
                const auto pre_q = reg.queryDword(kPriorPlyHandlerKeyW, L"SnapshotVersion", pre_commit_ver);
                if (pre_q == detail::RegQueryStatus::Error) {
                    out_error = "unable to verify PriorPlyHandler before commit";
                    return false;
                }
                if (pre_q == detail::RegQueryStatus::Found && pre_commit_ver > kPriorPlySnapshotVersion) {
                    out_error = "unsupported PriorPlyHandler schema version";
                    return false;
                }
                ok = reg.setDword(kPriorPlyHandlerKeyW, L"SnapshotVersion", kPriorPlySnapshotVersion);
            }

            if (!ok && !stop.stop_requested())
                out_error = "unable to save prior .ply handler snapshot";
            return ok && !stop.stop_requested();
        }

        // ShellEx-first unregister for .ply: restores PriorPlyHandler (or removes ours) BEFORE deleting CLSID,
        // and retires/deletes PriorPlyHandler only after ShellEx succeeds (surfacing any cleanup failure).
        [[nodiscard]] bool unregisterPlyHandler(detail::WindowsRegStore& reg,
                                                const ShellExInspection& ply_info,
                                                const PriorPlySnapshot& prior_snap,
                                                WindowsTxRollbackGuard& tx,
                                                bool& reg_changed,
                                                NativeThumbnailerStatus& status,
                                                std::string& out_error,
                                                std::stop_token stop) {
            if (stop.stop_requested())
                return false;
            if (prior_snap.state == PriorPlySnapshotState::UnsupportedVersion) {
                out_error = "unsupported PriorPlyHandler schema version";
                return false;
            }
            if (prior_snap.state == PriorPlySnapshotState::Error) {
                out_error = "unable to read prior .ply handler snapshot";
                return false;
            }

            if (ply_info.is_foreign) {
                // Another application took ownership after us: preserve it, delete only our CLSID, and retire stale backup.
                status.ply_externally_managed = true;
                if (!reg.deleteTreeIfExists(kPlyClsidKeyW, reg_changed)) {
                    out_error = "unable to remove HKCU .ply thumbnailer CLSID registration";
                    return false;
                }
                return retireAndDeletePriorPlySnapshot(reg, tx, out_error, stop);
            }

            if (ply_info.is_ours) {
                if (prior_snap.state == PriorPlySnapshotState::ValidV1) {
                    if (stop.stop_requested())
                        return false;
                    if (!prior_snap.key_existed) {
                        if (!reg.deleteTreeIfExists(kPlyShellExKeyW, reg_changed)) {
                            out_error = "unable to remove HKCU .ply ShellEx registration";
                            return false;
                        }
                    } else if (prior_snap.had_value) {
                        if (!reg.setRawValue(kPlyShellExKeyW, L"", prior_snap.value_type, prior_snap.value_data,
                                             reg_changed)) {
                            out_error = "unable to restore prior HKCU .ply ShellEx handler";
                            return false;
                        }
                    } else {
                        if (!reg.createKey(kPlyShellExKeyW, reg_changed) ||
                            !reg.deleteValueIfExists(kPlyShellExKeyW, L"", reg_changed)) {
                            out_error = "unable to restore prior empty HKCU .ply ShellEx key";
                            return false;
                        }
                    }
                } else {
                    if (!reg.deleteTreeIfExists(kPlyShellExKeyW, reg_changed)) {
                        out_error = "unable to remove HKCU .ply ShellEx registration";
                        return false;
                    }
                }
            }

            if (stop.stop_requested())
                return false;
            if (!reg.deleteTreeIfExists(kPlyClsidKeyW, reg_changed)) {
                out_error = "unable to remove HKCU .ply thumbnailer CLSID registration";
                return false;
            }
            return retireAndDeletePriorPlySnapshot(reg, tx, out_error, stop);
        }

        // ShellEx-first unregister for .licht: removes owned ShellEx BEFORE deleting CLSID.
        [[nodiscard]] bool unregisterLichtHandler(detail::WindowsRegStore& reg,
                                                  const ShellExInspection& licht_info,
                                                  bool& reg_changed,
                                                  NativeThumbnailerStatus& status,
                                                  std::string& out_error,
                                                  std::stop_token stop) {
            if (stop.stop_requested())
                return false;
            if (licht_info.is_foreign) {
                status.externally_managed = true;
            } else if (licht_info.is_ours || (licht_info.key_existed && licht_info.had_value &&
                                              licht_info.handler_string.empty())) {
                if (!reg.deleteTreeIfExists(kLichtShellExKeyW, reg_changed)) {
                    out_error = "unable to remove HKCU .licht ShellEx registration";
                    return false;
                }
            }
            if (stop.stop_requested())
                return false;
            if (!reg.deleteTreeIfExists(kLichtClsidKeyW, reg_changed)) {
                out_error = "unable to remove HKCU thumbnailer CLSID registration";
                return false;
            }
            return true;
        }

#ifdef _WIN32
        static_assert(kRegTypeSz == REG_SZ && kRegTypeExpandSz == REG_EXPAND_SZ && kRegTypeBinary == REG_BINARY &&
                      kRegTypeDword == REG_DWORD);

        struct CoTaskMemDeleter {
            void operator()(PWSTR ptr) const noexcept {
                if (ptr)
                    ::CoTaskMemFree(ptr);
            }
        };

        class Win32HkcuRegStore final : public detail::WindowsRegStore {
        public:
            [[nodiscard]] detail::RegQueryStatus keyExists(std::wstring_view subkey) const override {
                const std::wstring subkey_z(subkey);
                HKEY key = nullptr;
                const LONG res = ::RegOpenKeyExW(HKEY_CURRENT_USER, subkey_z.c_str(), 0, KEY_READ, &key);
                if (res == ERROR_SUCCESS) {
                    ::RegCloseKey(key);
                    return detail::RegQueryStatus::Found;
                }
                if (res == ERROR_FILE_NOT_FOUND || res == ERROR_PATH_NOT_FOUND)
                    return detail::RegQueryStatus::NotFound;
                return detail::RegQueryStatus::Error;
            }

            [[nodiscard]] detail::RegQueryStatus queryString(std::wstring_view subkey,
                                                             std::wstring_view value_name,
                                                             std::wstring& out) const override {
                out.clear();
                const std::wstring subkey_z(subkey);
                const std::wstring name_z(value_name);
                const wchar_t* name_ptr = value_name.empty() ? nullptr : name_z.c_str();

                HKEY key = nullptr;
                const LONG open_res = ::RegOpenKeyExW(HKEY_CURRENT_USER, subkey_z.c_str(), 0, KEY_READ, &key);
                if (open_res == ERROR_FILE_NOT_FOUND || open_res == ERROR_PATH_NOT_FOUND)
                    return detail::RegQueryStatus::NotFound;
                if (open_res != ERROR_SUCCESS)
                    return detail::RegQueryStatus::Error;

                DWORD type = 0;
                DWORD size = 0;
                const LONG q1 = ::RegQueryValueExW(key, name_ptr, nullptr, &type, nullptr, &size);
                if (q1 == ERROR_FILE_NOT_FOUND) {
                    ::RegCloseKey(key);
                    return detail::RegQueryStatus::NotFound;
                }
                if (q1 != ERROR_SUCCESS || (type != REG_SZ && type != REG_EXPAND_SZ) ||
                    (size % sizeof(wchar_t)) != 0 || size > kMaxRegRawBytes) {
                    ::RegCloseKey(key);
                    return detail::RegQueryStatus::Error;
                }
                out.resize(size / sizeof(wchar_t));
                DWORD type2 = 0;
                DWORD bytes_read = static_cast<DWORD>(out.size() * sizeof(wchar_t));
                const LONG q2 = ::RegQueryValueExW(key, name_ptr, nullptr, &type2,
                                                   reinterpret_cast<BYTE*>(out.data()), &bytes_read);
                ::RegCloseKey(key);
                if (q2 != ERROR_SUCCESS || (type2 != REG_SZ && type2 != REG_EXPAND_SZ) ||
                    (bytes_read % sizeof(wchar_t)) != 0) {
                    out.clear();
                    return detail::RegQueryStatus::Error;
                }
                out.resize(bytes_read / sizeof(wchar_t));
                while (!out.empty() && out.back() == L'\0')
                    out.pop_back();
                return detail::RegQueryStatus::Found;
            }

            [[nodiscard]] detail::RegQueryStatus queryDword(std::wstring_view subkey,
                                                            std::wstring_view value_name,
                                                            std::uint32_t& out) const override {
                out = 0;
                const std::wstring subkey_z(subkey);
                const std::wstring name_z(value_name);
                const wchar_t* name_ptr = value_name.empty() ? nullptr : name_z.c_str();

                HKEY key = nullptr;
                const LONG open_res = ::RegOpenKeyExW(HKEY_CURRENT_USER, subkey_z.c_str(), 0, KEY_READ, &key);
                if (open_res == ERROR_FILE_NOT_FOUND || open_res == ERROR_PATH_NOT_FOUND)
                    return detail::RegQueryStatus::NotFound;
                if (open_res != ERROR_SUCCESS)
                    return detail::RegQueryStatus::Error;

                DWORD type = 0;
                DWORD value = 0;
                DWORD size = sizeof(DWORD);
                const LONG q = ::RegQueryValueExW(key, name_ptr, nullptr, &type,
                                                  reinterpret_cast<BYTE*>(&value), &size);
                ::RegCloseKey(key);
                if (q == ERROR_FILE_NOT_FOUND)
                    return detail::RegQueryStatus::NotFound;
                if (q != ERROR_SUCCESS || type != REG_DWORD || size != sizeof(DWORD))
                    return detail::RegQueryStatus::Error;
                out = static_cast<std::uint32_t>(value);
                return detail::RegQueryStatus::Found;
            }

            [[nodiscard]] detail::RegQueryStatus queryRawValue(std::wstring_view subkey,
                                                               std::wstring_view value_name,
                                                               detail::RegRawValue& out) const override {
                out = {};
                const std::wstring subkey_z(subkey);
                const std::wstring name_z(value_name);
                const wchar_t* name_ptr = value_name.empty() ? nullptr : name_z.c_str();

                HKEY key = nullptr;
                const LONG open_res = ::RegOpenKeyExW(HKEY_CURRENT_USER, subkey_z.c_str(), 0, KEY_READ, &key);
                if (open_res == ERROR_FILE_NOT_FOUND || open_res == ERROR_PATH_NOT_FOUND)
                    return detail::RegQueryStatus::NotFound;
                if (open_res != ERROR_SUCCESS)
                    return detail::RegQueryStatus::Error;

                DWORD type = 0;
                DWORD size = 0;
                const LONG q1 = ::RegQueryValueExW(key, name_ptr, nullptr, &type, nullptr, &size);
                if (q1 == ERROR_FILE_NOT_FOUND) {
                    ::RegCloseKey(key);
                    return detail::RegQueryStatus::NotFound;
                }
                if (q1 != ERROR_SUCCESS || size > kMaxRegRawBytes) {
                    ::RegCloseKey(key);
                    return detail::RegQueryStatus::Error;
                }
                out.data.resize(size);
                DWORD type2 = 0;
                DWORD bytes_read = size;
                BYTE dummy = 0;
                BYTE* dst = out.data.empty() ? &dummy : out.data.data();
                const LONG q2 = ::RegQueryValueExW(key, name_ptr, nullptr, &type2, dst, &bytes_read);
                ::RegCloseKey(key);
                if (q2 != ERROR_SUCCESS || type2 != type || bytes_read > size) {
                    out = {};
                    return detail::RegQueryStatus::Error;
                }
                out.type = static_cast<std::uint32_t>(type2);
                out.data.resize(bytes_read);
                return detail::RegQueryStatus::Found;
            }

            [[nodiscard]] bool createKey(std::wstring_view subkey, bool& changed) override {
                const std::wstring subkey_z(subkey);
                HKEY key = nullptr;
                DWORD disposition = 0;
                const LONG res = ::RegCreateKeyExW(HKEY_CURRENT_USER, subkey_z.c_str(), 0, nullptr, 0, KEY_SET_VALUE,
                                                   nullptr, &key, &disposition);
                if (res != ERROR_SUCCESS)
                    return false;
                ::RegCloseKey(key);
                if (disposition == REG_CREATED_NEW_KEY)
                    changed = true;
                return true;
            }

            [[nodiscard]] bool setStringIfChanged(std::wstring_view subkey,
                                                  std::wstring_view value_name,
                                                  const std::wstring& data,
                                                  bool& changed) override {
                std::wstring current;
                const auto q = queryString(subkey, value_name, current);
                if (q == detail::RegQueryStatus::Error)
                    return false;
                if (q == detail::RegQueryStatus::Found && current == data)
                    return true;
                const std::wstring subkey_z(subkey);
                const std::wstring name_z(value_name);
                const wchar_t* name_ptr = value_name.empty() ? nullptr : name_z.c_str();
                HKEY key = nullptr;
                LONG res = ::RegCreateKeyExW(HKEY_CURRENT_USER, subkey_z.c_str(), 0, nullptr, 0, KEY_SET_VALUE,
                                             nullptr, &key, nullptr);
                if (res != ERROR_SUCCESS)
                    return false;
                res = ::RegSetValueExW(key, name_ptr, 0, REG_SZ,
                                       reinterpret_cast<const BYTE*>(data.c_str()),
                                       static_cast<DWORD>((data.size() + 1) * sizeof(wchar_t)));
                ::RegCloseKey(key);
                if (res == ERROR_SUCCESS) {
                    changed = true;
                    return true;
                }
                return false;
            }

            [[nodiscard]] bool setDword(std::wstring_view subkey,
                                        std::wstring_view value_name,
                                        const std::uint32_t value) override {
                const std::wstring subkey_z(subkey);
                const std::wstring name_z(value_name);
                const wchar_t* name_ptr = value_name.empty() ? nullptr : name_z.c_str();
                HKEY key = nullptr;
                LONG res = ::RegCreateKeyExW(HKEY_CURRENT_USER, subkey_z.c_str(), 0, nullptr, 0, KEY_SET_VALUE,
                                             nullptr, &key, nullptr);
                if (res != ERROR_SUCCESS)
                    return false;
                const DWORD dword = static_cast<DWORD>(value);
                res = ::RegSetValueExW(key, name_ptr, 0, REG_DWORD, reinterpret_cast<const BYTE*>(&dword),
                                       sizeof(DWORD));
                ::RegCloseKey(key);
                return res == ERROR_SUCCESS;
            }

            [[nodiscard]] bool setRawValue(std::wstring_view subkey,
                                           std::wstring_view value_name,
                                           const std::uint32_t type,
                                           const std::span<const std::uint8_t> data,
                                           bool& changed) override {
                if (data.size() > kMaxRegRawBytes)
                    return false;
                const std::wstring subkey_z(subkey);
                const std::wstring name_z(value_name);
                const wchar_t* name_ptr = value_name.empty() ? nullptr : name_z.c_str();
                HKEY key = nullptr;
                LONG res = ::RegCreateKeyExW(HKEY_CURRENT_USER, subkey_z.c_str(), 0, nullptr, 0, KEY_SET_VALUE,
                                             nullptr, &key, nullptr);
                if (res != ERROR_SUCCESS)
                    return false;
                const BYTE dummy = 0;
                const BYTE* src = data.empty() ? &dummy : data.data();
                res = ::RegSetValueExW(key, name_ptr, 0, static_cast<DWORD>(type), src,
                                       static_cast<DWORD>(data.size()));
                ::RegCloseKey(key);
                if (res == ERROR_SUCCESS) {
                    changed = true;
                    return true;
                }
                return false;
            }

            [[nodiscard]] bool deleteValueIfExists(std::wstring_view subkey,
                                                   std::wstring_view value_name,
                                                   bool& changed) override {
                const std::wstring subkey_z(subkey);
                const std::wstring name_z(value_name);
                const wchar_t* name_ptr = value_name.empty() ? nullptr : name_z.c_str();
                HKEY key = nullptr;
                const LONG open_res = ::RegOpenKeyExW(HKEY_CURRENT_USER, subkey_z.c_str(), 0, KEY_SET_VALUE, &key);
                if (open_res == ERROR_FILE_NOT_FOUND || open_res == ERROR_PATH_NOT_FOUND)
                    return true;
                if (open_res != ERROR_SUCCESS)
                    return false;
                const LONG del_res = ::RegDeleteValueW(key, name_ptr);
                ::RegCloseKey(key);
                if (del_res == ERROR_SUCCESS) {
                    changed = true;
                    return true;
                }
                return del_res == ERROR_FILE_NOT_FOUND;
            }

            [[nodiscard]] bool deleteTreeIfExists(std::wstring_view subkey, bool& changed) override {
                const auto exists = keyExists(subkey);
                if (exists == detail::RegQueryStatus::NotFound)
                    return true;
                if (exists == detail::RegQueryStatus::Error)
                    return false;
                const std::wstring subkey_z(subkey);
                const LONG res = ::RegDeleteTreeW(HKEY_CURRENT_USER, subkey_z.c_str());
                if (res == ERROR_SUCCESS) {
                    changed = true;
                    return true;
                }
                return res == ERROR_FILE_NOT_FOUND || res == ERROR_PATH_NOT_FOUND;
            }
        };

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
                                                                   const bool ply_enabled,
                                                                   const bool safe_mode,
                                                                   std::stop_token stop = {}) {
            Win32HkcuRegStore reg;
            detail::WindowsReconcileEnv env;
            env.packaged_dll = findPackagedWindowsDll();
            env.version = LFS_STUDIO_VERSION;
            env.reg = &reg;
            return detail::inspectWindowsUserLayout(env, licht_enabled, ply_enabled, safe_mode, stop);
        }

        [[nodiscard]] NativeThumbnailerStatus reconcileWindows(const NativeThumbnailerRequest& req,
                                                               std::stop_token stop) {
            const bool safe_mode = isSafeModeActive();
            if (stop.stop_requested())
                return makeCancelledStatus(req.licht_enabled, req.ply_enabled, safe_mode);

            if (!canMutateDesktopIntegration())
                return inspectWindowsStatus(req.licht_enabled, req.ply_enabled, safe_mode, stop);

            const auto provider_root = resolveWindowsProviderRoot();
            if (!provider_root) {
                NativeThumbnailerStatus failed;
                failed.supported = true;
                failed.licht_enabled = req.licht_enabled;
                failed.ply_enabled = req.ply_enabled;
                failed.state = NativeThumbnailerState::Failed;
                failed.status_key = std::string(nativeThumbnailerStatusKey(failed.state));
                failed.detail = "LocalAppData directory unavailable";
                return failed;
            }

            // Lock scoped to the shared provider root (never profile-relative, never fails open).
            InterprocessLock lock;
            const auto lock_result = lock.acquire(*provider_root / ".lichtfeld-thumbnailer.lock", stop);
            if (lock_result == LockResult::Cancelled || stop.stop_requested())
                return makeCancelledStatus(req.licht_enabled, req.ply_enabled, safe_mode);
            if (lock_result != LockResult::Acquired) {
                NativeThumbnailerStatus failed;
                failed.supported = true;
                failed.licht_enabled = req.licht_enabled;
                failed.ply_enabled = req.ply_enabled;
                failed.state = NativeThumbnailerState::Failed;
                failed.status_key = std::string(nativeThumbnailerStatusKey(failed.state));
                failed.detail = "unable to acquire thumbnailer installation lock";
                return failed;
            }

            Win32HkcuRegStore reg;
            detail::WindowsReconcileEnv env;
            env.packaged_dll = findPackagedWindowsDll();
            env.provider_root = *provider_root;
            env.version = LFS_STUDIO_VERSION;
            env.reg = &reg;
            env.notify_shell_assoc_changed = [] {
                ::SHChangeNotify(SHCNE_ASSOCCHANGED, SHCNF_IDLIST, nullptr, nullptr);
            };
            return detail::reconcileWindowsUserLayout(env, req, stop);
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

        [[nodiscard]] std::string loadPackagedLichtMimeXml(const std::filesystem::path& user_mime_xml_path,
                                                           std::stop_token stop = {}) {
            if (stop.stop_requested())
                return detail::canonicalLichtMimeXml();
            try {
                const auto exe_dir = lfs::core::getExecutableDir();
                const auto resource_dir = lfs::core::getResourceBaseDir();
                const auto normalized_user_xml =
                    user_mime_xml_path.empty() ? std::filesystem::path{} : user_mime_xml_path.lexically_normal();
                for (const auto& candidate : {
                         exe_dir.parent_path() / "share" / "mime" / "packages" / kLinuxMimeXmlFilename,
                         resource_dir / "linux" / kLinuxMimeXmlFilename,
                     }) {
                    if (stop.stop_requested())
                        break;
                    // Never alias the managed per-user MIME XML (e.g. when installed under ~/.local/bin) as base XML.
                    if (!normalized_user_xml.empty() && candidate.lexically_normal() == normalized_user_xml)
                        continue;
                    std::string xml;
                    if (readAllTextFile(candidate, xml, stop) && !xml.empty())
                        return detail::buildLinuxMimeXml(xml, false);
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
            const auto user_mime_xml = env.xdg_data_home.empty()
                                           ? std::filesystem::path{}
                                           : env.xdg_data_home / "mime" / "packages" / kLinuxMimeXmlFilename;
            env.mime_xml_content = loadPackagedLichtMimeXml(user_mime_xml, stop);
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

        struct ExternalLinuxDescriptors {
            bool licht = false;
            bool ply = false;
        };

        [[nodiscard]] ExternalLinuxDescriptors scanExternalLinuxDescriptors(const detail::LinuxReconcileEnv& env,
                                                                            std::stop_token stop) {
            ExternalLinuxDescriptors found;
            auto scan_dir = [&](const std::filesystem::path& thumb_dir, const bool skip_own_file) {
                if (stop.stop_requested() || thumb_dir.empty() || isReparseOrSymlink(thumb_dir))
                    return;
                std::error_code dir_ec;
                if (!lfs::core::native_fs::is_directory(thumb_dir, dir_ec) || dir_ec)
                    return;
                std::error_code it_ec;
                for (std::filesystem::directory_iterator it(lfs::core::native_fs::traversal_path(thumb_dir), it_ec),
                     end;
                     !it_ec && it != end; it.increment(it_ec)) {
                    if (stop.stop_requested())
                        return;
                    const auto entry_path = lfs::core::native_fs::entry_path(thumb_dir, it->path());
                    const auto name = lfs::core::path_to_utf8(entry_path.filename());
                    if (!name.ends_with(".thumbnailer"))
                        continue;
                    if (skip_own_file && name == "lichtfeld-studio.thumbnailer")
                        continue;
                    std::error_code file_ec;
                    if (isReparseOrSymlink(entry_path) ||
                        !lfs::core::native_fs::is_regular_file(entry_path, file_ec) || file_ec) {
                        continue;
                    }
                    if (!skip_own_file && name == "lichtfeld-studio.thumbnailer")
                        found.licht = true;
                    std::string content;
                    if (readAllTextFile(entry_path, content, stop)) {
                        if (detail::descriptorContainsMimeType(content, "application/x-lichtfeld-project"))
                            found.licht = true;
                        if (detail::descriptorContainsMimeType(content, "model/x-ply"))
                            found.ply = true;
                    }
                }
            };

            for (const auto& dir : env.system_data_dirs) {
                if (stop.stop_requested())
                    return found;
                if (dir == env.xdg_data_home)
                    continue;
                scan_dir(dir / "thumbnailers", false);
            }
            if (!stop.stop_requested() && !env.xdg_data_home.empty())
                scan_dir(env.xdg_data_home / "thumbnailers", true);
            return found;
        }

        [[nodiscard]] NativeThumbnailerStatus inspectLinuxStatus(const detail::LinuxReconcileEnv& env,
                                                                 const bool licht_enabled,
                                                                 const bool ply_enabled,
                                                                 const bool safe_mode,
                                                                 std::stop_token stop = {}) {
            if (stop.stop_requested())
                return makeCancelledStatus(licht_enabled, ply_enabled, safe_mode);

            NativeThumbnailerStatus status;
            status.supported = true;
            status.safe_mode = safe_mode;
            status.licht_enabled = licht_enabled;
            status.ply_enabled = ply_enabled;
            status.binary_available = !env.packaged_binary.empty();

            const auto user_descriptor = env.xdg_data_home.empty()
                                             ? std::filesystem::path{}
                                             : env.xdg_data_home / "thumbnailers" / kLinuxThumbnailerFilename;
            const auto external = scanExternalLinuxDescriptors(env, stop);
            if (stop.stop_requested())
                return makeCancelledStatus(licht_enabled, ply_enabled, safe_mode);
            status.ply_externally_managed = external.ply;

            const bool any_enabled = licht_enabled || ply_enabled;
            if (!any_enabled) {
                if (external.licht || external.ply) {
                    status.externally_managed = external.licht;
                    status.installed = external.licht;
                    status.state = NativeThumbnailerState::ExternallyManaged;
                } else {
                    status.state = NativeThumbnailerState::Disabled;
                }
                status.status_key = std::string(nativeThumbnailerStatusKey(status.state));
                return status;
            }

            if (stop.stop_requested())
                return makeCancelledStatus(licht_enabled, ply_enabled, safe_mode);

            const bool sandbox_needs_system = detail::desktopRequiresSystemBinaryForSandbox(
                env.xdg_current_desktop, env.xdg_session_desktop, env.has_bwrap);
            const auto packaged_hash =
                env.packaged_binary.empty() ? std::nullopt : detail::sha256File(env.packaged_binary, stop);
            if (stop.stop_requested())
                return makeCancelledStatus(licht_enabled, ply_enabled, safe_mode);

            const auto selected_sys = selectBestSystemBinary(env.system_bin_candidates, packaged_hash, stop);
            if (stop.stop_requested())
                return makeCancelledStatus(licht_enabled, ply_enabled, safe_mode);

            if (selected_sys.compatible_native) {
                status.system_installed = true;
                status.install_path = lfs::core::path_to_utf8(selected_sys.path);
                std::error_code ec;
                const bool has_desc = (!user_descriptor.empty() && !isReparseOrSymlink(user_descriptor) &&
                                       lfs::core::native_fs::is_regular_file(user_descriptor, ec) && !ec) ||
                                      external.licht;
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
                return makeCancelledStatus(req.licht_enabled, req.ply_enabled, safe_mode);

            const auto env = buildCurrentLinuxEnv(stop);
            if (stop.stop_requested())
                return makeCancelledStatus(req.licht_enabled, req.ply_enabled, safe_mode);

            if (!canMutateDesktopIntegration())
                return inspectLinuxStatus(env, req.licht_enabled, req.ply_enabled, safe_mode, stop);

            if (env.xdg_data_home.empty()) {
                NativeThumbnailerStatus failed;
                failed.supported = true;
                failed.licht_enabled = req.licht_enabled;
                failed.ply_enabled = req.ply_enabled;
                failed.state = NativeThumbnailerState::Failed;
                failed.status_key = std::string(nativeThumbnailerStatusKey(failed.state));
                failed.detail = "XDG_DATA_HOME unavailable";
                return failed;
            }

            // Lock scoped to the shared XDG data home (never profile-relative, never fails open).
            InterprocessLock lock;
            const auto lock_result = lock.acquire(env.xdg_data_home / "lichtfeld-thumbnailer.lock", stop);
            if (lock_result == LockResult::Cancelled || stop.stop_requested())
                return makeCancelledStatus(req.licht_enabled, req.ply_enabled, safe_mode);
            if (lock_result != LockResult::Acquired) {
                NativeThumbnailerStatus failed;
                failed.supported = true;
                failed.licht_enabled = req.licht_enabled;
                failed.ply_enabled = req.ply_enabled;
                failed.state = NativeThumbnailerState::Failed;
                failed.status_key = std::string(nativeThumbnailerStatusKey(failed.state));
                failed.detail = "unable to acquire thumbnailer installation lock";
                return failed;
            }

            return detail::reconcileLinuxUserLayout(env, req.licht_enabled, req.ply_enabled, req.force_reinstall, stop);
        }
#endif

        [[nodiscard]] NativeThumbnailerStatus inspectPlatformStatusBackground(const bool licht_enabled,
                                                                              const bool ply_enabled,
                                                                              std::stop_token stop) {
            const bool safe_mode = isSafeModeActive();
            if (stop.stop_requested())
                return makeCancelledStatus(licht_enabled, ply_enabled, safe_mode);
#ifdef _WIN32
            return inspectWindowsStatus(licht_enabled, ply_enabled, safe_mode, stop);
#elif defined(__linux__)
            return inspectLinuxStatus(buildCurrentLinuxEnv(stop), licht_enabled, ply_enabled, safe_mode, stop);
#else
            NativeThumbnailerStatus unsupported;
            unsupported.supported = false;
            unsupported.safe_mode = safe_mode;
            unsupported.licht_enabled = licht_enabled;
            unsupported.ply_enabled = ply_enabled;
            unsupported.state = NativeThumbnailerState::Unsupported;
            unsupported.status_key = std::string(nativeThumbnailerStatusKey(unsupported.state));
            return unsupported;
#endif
        }

        [[nodiscard]] NativeThumbnailerStatus defaultReconcile(const NativeThumbnailerRequest& req,
                                                               std::stop_token stop) {
            if (stop.stop_requested())
                return makeCancelledStatus(req.licht_enabled, req.ply_enabled, isSafeModeActive());

            NativeThumbnailerRequest effective = req;
            if (req.is_startup) {
                const bool can_mutate = canMutateDesktopIntegration();
                if (stop.stop_requested())
                    return makeCancelledStatus(req.licht_enabled, req.ply_enabled, isSafeModeActive());
                if (!can_mutate) {
                    const auto prefs = loadThumbnailPreferences();
                    return inspectPlatformStatusBackground(prefs.licht_enabled, prefs.ply_enabled, stop);
                }
                // Persist default thumbnails preference on the background worker (zero UI-thread I/O).
                if (const auto persisted = ensureThumbnailPreferencesPersisted(); !persisted) {
                    LOG_WARN("Skipping startup thumbnailer sync because preferences could not be saved: {}",
                             lfs::format_for_developer(persisted.error()));
                    const auto prefs = loadThumbnailPreferences();
                    NativeThumbnailerStatus failed;
                    failed.supported = platformSupported();
                    failed.safe_mode = isSafeModeActive();
                    failed.licht_enabled = prefs.licht_enabled;
                    failed.ply_enabled = prefs.ply_enabled;
                    failed.state = NativeThumbnailerState::Failed;
                    failed.status_key = std::string(nativeThumbnailerStatusKey(failed.state));
                    failed.detail = persisted.error().detail();
                    return failed;
                }
                if (stop.stop_requested())
                    return makeCancelledStatus(effective.licht_enabled, effective.ply_enabled, isSafeModeActive());
                const auto prefs = loadThumbnailPreferences();
                effective.licht_enabled = prefs.licht_enabled;
                effective.ply_enabled = prefs.ply_enabled;
            }

#ifdef _WIN32
            return reconcileWindows(effective, stop);
#elif defined(__linux__)
            return reconcileLinux(effective, stop);
#else
            return inspectPlatformStatusBackground(effective.licht_enabled, effective.ply_enabled, stop);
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
            .ply_enabled = status_.ply_enabled,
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

    bool NativeThumbnailerController::scheduleReconcile(const bool licht_enabled,
                                                        const bool ply_enabled,
                                                        const bool force_reinstall,
                                                        const bool explicit_licht_enable,
                                                        const bool explicit_ply_enable) {
        std::scoped_lock lock(mutex_);
        if (shutdown_requested_)
            return false;
        ++desired_generation_;
        // Preserve unconsumed explicit opt-in intent across coalesced sibling toggles while the format remains enabled.
        const bool merged_explicit_licht =
            licht_enabled && (explicit_licht_enable || (has_pending_ && pending_request_.explicit_licht_enable));
        const bool merged_explicit_ply =
            ply_enabled && (explicit_ply_enable || (has_pending_ && pending_request_.explicit_ply_enable));
        pending_request_ = NativeThumbnailerRequest{
            .licht_enabled = licht_enabled,
            .ply_enabled = ply_enabled,
            .force_reinstall = force_reinstall || (has_pending_ && pending_request_.force_reinstall),
            .is_startup = false,
            .explicit_licht_enable = merged_explicit_licht,
            .explicit_ply_enable = merged_explicit_ply,
        };
        has_pending_ = true;
        status_.licht_enabled = licht_enabled;
        status_.ply_enabled = ply_enabled;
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
                                       : inspectPlatformStatusBackground(req.licht_enabled, req.ply_enabled, stop);
            } catch (const std::exception& error) {
                LOG_WARN("Native thumbnailer background worker failed: {}", error.what());
                result.supported = platformSupported();
                result.licht_enabled = req.licht_enabled;
                result.ply_enabled = req.ply_enabled;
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
        auto prefs = loadThumbnailPreferences();
        prefs.licht_enabled = enabled;
        if (const auto saved = saveThumbnailPreferences(prefs); !saved) {
            LOG_WARN("Refusing to reconcile native thumbnailer because preferences save failed: {}",
                     lfs::format_for_developer(saved.error()));
            return false;
        }
        return g_active_controller->scheduleReconcile(prefs.licht_enabled, prefs.ply_enabled, false, enabled, false);
    }

    bool setPlyThumbnailsEnabled(const bool enabled) {
        // Single mutex serializes eligibility check, preference disk write, and worker enqueue order.
        std::scoped_lock lock(g_active_controller_mutex);
        if (!g_active_controller || g_active_controller->isShuttingDown())
            return false;
        if (!canMutateDesktopIntegration())
            return false;
        auto prefs = loadThumbnailPreferences();
        prefs.ply_enabled = enabled;
        if (const auto saved = saveThumbnailPreferences(prefs); !saved) {
            LOG_WARN("Refusing to reconcile PLY thumbnailer because preferences save failed: {}",
                     lfs::format_for_developer(saved.error()));
            return false;
        }
        return g_active_controller->scheduleReconcile(prefs.licht_enabled, prefs.ply_enabled, false, false, enabled);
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
        return g_active_controller->scheduleReconcile(prefs.licht_enabled, prefs.ply_enabled, true, false, false);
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

        namespace {
            void pruneInactiveVersionDirsSet(const std::filesystem::path& provider_root,
                                             const std::vector<std::string>& keep_dir_names,
                                             std::stop_token stop) {
                if (stop.stop_requested() || isReparseOrSymlink(provider_root))
                    return;
                std::error_code ec;
                if (!lfs::core::native_fs::is_directory(provider_root, ec) || ec)
                    return;

                std::vector<std::string> keep_lower;
                keep_lower.reserve(keep_dir_names.size());
                for (const auto& k : keep_dir_names) {
                    if (!k.empty())
                        keep_lower.push_back(toLowerAscii(k));
                }

                std::filesystem::directory_iterator it(lfs::core::native_fs::traversal_path(provider_root), ec);
                const std::filesystem::directory_iterator end;
                while (!ec && it != end && !stop.stop_requested()) {
                    const auto entry_path = lfs::core::native_fs::entry_path(provider_root, it->path());
                    const auto name = lfs::core::path_to_utf8(entry_path.filename());
                    const auto name_lower = toLowerAscii(name);
                    const bool keep =
                        std::find(keep_lower.begin(), keep_lower.end(), name_lower) != keep_lower.end();
                    if (!keep && (isRecognizedVersionDirName(name) || name.starts_with(".stale-") ||
                                  name.starts_with(".stage-"))) {
                        removeDirectoryIfSafe(entry_path, stop);
                    }
                    it.increment(ec);
                }
            }

            [[nodiscard]] std::string stripManagedPlyMimeBlock(std::string_view xml) {
                std::string out(xml);
                while (true) {
                    const auto type_pos = out.find("type=\"model/x-ply\"");
                    if (type_pos == std::string::npos)
                        break;
                    const auto open_tag = out.rfind("<mime-type", type_pos);
                    const auto close_tag = out.find("</mime-type>", type_pos);
                    if (open_tag == std::string::npos || close_tag == std::string::npos)
                        break;
                    std::size_t erase_begin = open_tag;
                    while (erase_begin > 0 && (out[erase_begin - 1] == ' ' || out[erase_begin - 1] == '\t'))
                        --erase_begin;
                    std::size_t erase_end = close_tag + std::string_view("</mime-type>").size();
                    if (erase_end < out.size() && out[erase_end] == '\r')
                        ++erase_end;
                    if (erase_end < out.size() && out[erase_end] == '\n')
                        ++erase_end;
                    out.erase(erase_begin, erase_end - erase_begin);
                }
                return out;
            }
        } // namespace

        void pruneInactiveVersionDirs(const std::filesystem::path& provider_root,
                                      const std::string_view active_dir_name,
                                      std::stop_token stop) {
            std::vector<std::string> keep;
            if (!active_dir_name.empty())
                keep.emplace_back(active_dir_name);
            pruneInactiveVersionDirsSet(provider_root, keep, stop);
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
                                                                    const bool include_licht,
                                                                    const bool include_ply) {
            if ((!include_licht && !include_ply) || !isSafeDescriptorPath(exec_path_utf8))
                return std::nullopt;
            const std::string try_exec(exec_path_utf8);
            const std::string exec_token =
                try_exec.find(' ') != std::string::npos ? ("\"" + try_exec + "\"") : try_exec;
            std::string mime_types;
            if (include_licht)
                mime_types += "application/x-lichtfeld-project;";
            if (include_ply)
                mime_types += "model/x-ply;";
            std::string out = "[Thumbnailer Entry]\n";
            out += "TryExec=" + try_exec + "\n";
            out += "Exec=" + exec_token + " %i %o %s\n";
            out += "MimeType=" + mime_types + "\n";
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

        std::string buildLinuxMimeXml(const std::string_view base_licht_xml, const bool include_ply) {
            // Always strip any managed model/x-ply block from the base XML first (prevents ~/.local/bin self-aliasing).
            std::string xml = stripManagedPlyMimeBlock(base_licht_xml.empty() ? canonicalLichtMimeXml() : base_licht_xml);
            if (xml.find("</mime-info>") == std::string::npos)
                xml = canonicalLichtMimeXml();
            if (!include_ply)
                return xml;
            static constexpr std::string_view kPlyMimeBlock =
                "  <mime-type type=\"model/x-ply\">\n"
                "    <comment>Polygon File Format (PLY)</comment>\n"
                "    <magic priority=\"50\">\n"
                "      <match type=\"string\" offset=\"0\" value=\"ply\\n\"/>\n"
                "      <match type=\"string\" offset=\"0\" value=\"ply\\r\\n\"/>\n"
                "    </magic>\n"
                "    <glob pattern=\"*.ply\"/>\n"
                "  </mime-type>\n";
            const auto close_pos = xml.rfind("</mime-info>");
            xml.insert(close_pos, kPlyMimeBlock);
            return xml;
        }

        bool descriptorContainsMimeType(const std::string_view descriptor_text, const std::string_view mime_type) {
            if (mime_type.empty())
                return false;
            std::size_t pos = 0;
            while (pos < descriptor_text.size()) {
                const auto eol = descriptor_text.find('\n', pos);
                std::string_view line = eol == std::string_view::npos
                                            ? descriptor_text.substr(pos)
                                            : descriptor_text.substr(pos, eol - pos);
                if (!line.empty() && line.back() == '\r')
                    line.remove_suffix(1);
                if (line.starts_with("MimeType=")) {
                    std::string_view rest = line.substr(9);
                    std::size_t tok_start = 0;
                    while (tok_start <= rest.size()) {
                        const auto semi = rest.find(';', tok_start);
                        std::string_view tok = semi == std::string_view::npos
                                                   ? rest.substr(tok_start)
                                                   : rest.substr(tok_start, semi - tok_start);
                        while (!tok.empty() && (tok.front() == ' ' || tok.front() == '\t'))
                            tok.remove_prefix(1);
                        while (!tok.empty() && (tok.back() == ' ' || tok.back() == '\t'))
                            tok.remove_suffix(1);
                        if (tok == mime_type)
                            return true;
                        if (semi == std::string_view::npos)
                            break;
                        tok_start = semi + 1;
                    }
                }
                if (eol == std::string_view::npos)
                    break;
                pos = eol + 1;
            }
            return false;
        }

        NativeThumbnailerStatus inspectWindowsUserLayout(const WindowsReconcileEnv& env,
                                                         const bool licht_enabled,
                                                         const bool ply_enabled,
                                                         const bool safe_mode,
                                                         std::stop_token stop) {
            if (stop.stop_requested())
                return makeCancelledStatus(licht_enabled, ply_enabled, safe_mode);

            NativeThumbnailerStatus status;
            status.supported = true;
            status.safe_mode = safe_mode;
            status.licht_enabled = licht_enabled;
            status.ply_enabled = ply_enabled;
            status.binary_available = !env.packaged_dll.empty();

            if (!env.reg) {
                status.state = NativeThumbnailerState::Failed;
                status.status_key = std::string(nativeThumbnailerStatusKey(status.state));
                status.detail = "Windows registry backend unavailable";
                return status;
            }

            const auto licht_info = inspectShellExHandler(*env.reg, kLichtShellExKeyW, kLichtClsidW);
            if (!licht_info.ok) {
                status.state = NativeThumbnailerState::Failed;
                status.status_key = std::string(nativeThumbnailerStatusKey(status.state));
                status.detail = "unable to read HKCU .licht ShellEx registration";
                return status;
            }
            if (stop.stop_requested())
                return makeCancelledStatus(licht_enabled, ply_enabled, safe_mode);

            // Isolate unrelated .ply registry errors when PLY is disabled (Tier 1 .licht inspection proceeds).
            const auto ply_info = inspectShellExHandler(*env.reg, kPlyShellExKeyW, kPlyClsidW);
            if (!ply_info.ok && ply_enabled) {
                status.state = NativeThumbnailerState::Failed;
                status.status_key = std::string(nativeThumbnailerStatusKey(status.state));
                status.detail = "unable to read HKCU .ply ShellEx registration";
                return status;
            }
            if (stop.stop_requested())
                return makeCancelledStatus(licht_enabled, ply_enabled, safe_mode);

            status.externally_managed = licht_info.is_foreign;
            status.ply_externally_managed = ply_info.ok && ply_info.is_foreign;
            const std::string ply_diag =
                (!ply_info.ok && !ply_enabled) ? "HKCU .ply ShellEx registration unreadable" : "";

            const bool any_enabled = licht_enabled || ply_enabled;
            if (!any_enabled) {
                status.state = (licht_info.is_foreign || (ply_info.ok && ply_info.is_foreign))
                                   ? NativeThumbnailerState::ExternallyManaged
                                   : NativeThumbnailerState::Disabled;
                status.status_key = std::string(nativeThumbnailerStatusKey(status.state));
                status.detail = ply_diag;
                return status;
            }

            const bool licht_wanted_ours = licht_enabled && !licht_info.is_foreign;
            const bool ply_wanted_ours = ply_enabled && ply_info.ok && !ply_info.is_foreign;
            if (!licht_wanted_ours && !ply_wanted_ours) {
                status.state = NativeThumbnailerState::ExternallyManaged;
                status.status_key = std::string(nativeThumbnailerStatusKey(status.state));
                status.detail = ply_diag;
                return status;
            }

            const auto src_hash = env.packaged_dll.empty() ? std::nullopt : sha256File(env.packaged_dll, stop);
            if (stop.stop_requested())
                return makeCancelledStatus(licht_enabled, ply_enabled, safe_mode);

            auto inspect_registered_dll = [&](const ShellExInspection& info, std::wstring_view inproc_key,
                                              std::filesystem::path& out_dll, bool& out_outdated) -> bool {
                if (!info.is_ours)
                    return false;
                std::wstring inproc_path;
                if (env.reg->queryString(inproc_key, L"", inproc_path) != RegQueryStatus::Found ||
                    inproc_path.empty()) {
                    return false;
                }
                const std::filesystem::path installed_dll(inproc_path);
                std::error_code ec;
                if (isReparseOrSymlink(installed_dll) ||
                    !lfs::core::native_fs::is_regular_file(installed_dll, ec) || ec) {
                    return false;
                }
                out_dll = installed_dll;
                const auto dst_hash = sha256File(installed_dll, stop);
                if (stop.stop_requested())
                    return false;
                if (src_hash && dst_hash && *src_hash != *dst_hash)
                    out_outdated = true;
                return true;
            };

            bool all_ok = true;
            bool any_outdated = false;
            std::filesystem::path active_dll;
            if (licht_wanted_ours) {
                std::filesystem::path dll;
                if (!inspect_registered_dll(licht_info, kLichtInprocKeyW, dll, any_outdated))
                    all_ok = false;
                else if (active_dll.empty())
                    active_dll = dll;
                if (stop.stop_requested())
                    return makeCancelledStatus(licht_enabled, ply_enabled, safe_mode);
            }
            if (ply_wanted_ours) {
                std::filesystem::path dll;
                if (!inspect_registered_dll(ply_info, kPlyInprocKeyW, dll, any_outdated))
                    all_ok = false;
                else if (active_dll.empty())
                    active_dll = dll;
                if (stop.stop_requested())
                    return makeCancelledStatus(licht_enabled, ply_enabled, safe_mode);
            }

            if (all_ok && !active_dll.empty()) {
                status.installed = true;
                status.working = true;
                status.install_path = lfs::core::path_to_utf8(active_dll);
                status.outdated = any_outdated;
                status.state = any_outdated ? NativeThumbnailerState::Outdated : NativeThumbnailerState::Enabled;
                status.status_key = std::string(nativeThumbnailerStatusKey(status.state));
                status.detail = ply_diag;
                return status;
            }

            status.state = status.binary_available ? NativeThumbnailerState::Pending : NativeThumbnailerState::Failed;
            if (!status.binary_available)
                status.detail = "LichtFeldThumbnail.dll not found";
            else
                status.detail = ply_diag;
            status.status_key = std::string(nativeThumbnailerStatusKey(status.state));
            return status;
        }

        NativeThumbnailerStatus reconcileWindowsUserLayout(const WindowsReconcileEnv& env,
                                                           const NativeThumbnailerRequest& req,
                                                           std::stop_token stop) {
            if (stop.stop_requested())
                return makeCancelledStatus(req.licht_enabled, req.ply_enabled, false);

            NativeThumbnailerStatus status;
            status.supported = true;
            status.safe_mode = false;
            status.licht_enabled = req.licht_enabled;
            status.ply_enabled = req.ply_enabled;
            status.binary_available = !env.packaged_dll.empty();

            if (!env.reg) {
                status.state = NativeThumbnailerState::Failed;
                status.status_key = std::string(nativeThumbnailerStatusKey(status.state));
                status.detail = "Windows registry backend unavailable";
                return status;
            }

            // 1. Inspect BOTH ShellEx registrations, BOTH COM classes, and PriorPlyHandler BEFORE any mutation.
            const auto licht_info = inspectShellExHandler(*env.reg, kLichtShellExKeyW, kLichtClsidW);
            if (!licht_info.ok) {
                status.state = NativeThumbnailerState::Failed;
                status.status_key = std::string(nativeThumbnailerStatusKey(status.state));
                status.detail = "unable to inspect HKCU .licht ShellEx registration";
                return status;
            }
            if (stop.stop_requested())
                return makeCancelledStatus(req.licht_enabled, req.ply_enabled, false);

            // Fail-closed for PLY mutations when .ply ShellEx is unreadable, without blocking independent .licht ops.
            const auto ply_info = inspectShellExHandler(*env.reg, kPlyShellExKeyW, kPlyClsidW);
            if (!ply_info.ok && req.ply_enabled) {
                status.state = NativeThumbnailerState::Failed;
                status.status_key = std::string(nativeThumbnailerStatusKey(status.state));
                status.detail = "unable to inspect HKCU .ply ShellEx registration";
                return status;
            }
            const bool ply_reg_accessible = ply_info.ok;
            const std::string ply_diag =
                (!ply_reg_accessible && !req.ply_enabled) ? "HKCU .ply ShellEx unreadable; skipped .ply cleanup" : "";
            if (stop.stop_requested())
                return makeCancelledStatus(req.licht_enabled, req.ply_enabled, false);

            PriorWindowsClassReg licht_class_before;
            if (!snapshotPriorWindowsClassReg(*env.reg, kLichtClsidKeyW, kLichtInprocKeyW, licht_class_before)) {
                status.state = NativeThumbnailerState::Failed;
                status.status_key = std::string(nativeThumbnailerStatusKey(status.state));
                status.detail = "unable to inspect prior HKCU .licht COM class registration";
                return status;
            }
            if (stop.stop_requested())
                return makeCancelledStatus(req.licht_enabled, req.ply_enabled, false);

            PriorWindowsClassReg ply_class_before;
            PriorPlySnapshot prior_ply_before;
            if (ply_reg_accessible) {
                if (!snapshotPriorWindowsClassReg(*env.reg, kPlyClsidKeyW, kPlyInprocKeyW, ply_class_before)) {
                    status.state = NativeThumbnailerState::Failed;
                    status.status_key = std::string(nativeThumbnailerStatusKey(status.state));
                    status.detail = "unable to inspect prior HKCU .ply COM class registration";
                    return status;
                }
                if (stop.stop_requested())
                    return makeCancelledStatus(req.licht_enabled, req.ply_enabled, false);
                prior_ply_before = inspectPriorPlySnapshot(*env.reg);
                if (prior_ply_before.state == PriorPlySnapshotState::Error ||
                    prior_ply_before.state == PriorPlySnapshotState::UnsupportedVersion) {
                    if (req.ply_enabled || ply_info.is_ours || ply_class_before.clsid_key_existed) {
                        status.state = NativeThumbnailerState::Failed;
                        status.status_key = std::string(nativeThumbnailerStatusKey(status.state));
                        status.detail = prior_ply_before.state == PriorPlySnapshotState::UnsupportedVersion
                                            ? "unsupported PriorPlyHandler schema version"
                                            : "unable to inspect PriorPlyHandler snapshot";
                        return status;
                    }
                }
            }

            // 2. Plan ownership transitions: ONLY explicit per-format opt-in may replace an externally owned handler.
            const bool skip_licht_foreign = req.licht_enabled && licht_info.is_foreign && !req.explicit_licht_enable;
            const bool skip_ply_foreign =
                req.ply_enabled && ply_reg_accessible && ply_info.is_foreign && !req.explicit_ply_enable;
            if (skip_licht_foreign)
                status.externally_managed = true;
            if (skip_ply_foreign)
                status.ply_externally_managed = true;

            const bool register_licht = req.licht_enabled && !skip_licht_foreign;
            const bool register_ply = req.ply_enabled && ply_reg_accessible && !skip_ply_foreign;
            const bool any_enabled = req.licht_enabled || req.ply_enabled;

            // 3. Stage & verify the shared versioned DLL BEFORE any registry mutation.
            std::filesystem::path published_dll;
            std::wstring published_w;
            if (register_licht || register_ply) {
                if (env.packaged_dll.empty()) {
                    status.state = NativeThumbnailerState::Failed;
                    status.status_key = std::string(nativeThumbnailerStatusKey(status.state));
                    status.detail = "LichtFeldThumbnail.dll not found";
                    return status;
                }
                if (env.provider_root.empty()) {
                    status.state = NativeThumbnailerState::Failed;
                    status.status_key = std::string(nativeThumbnailerStatusKey(status.state));
                    status.detail = "LocalAppData directory unavailable";
                    return status;
                }
                std::string sha256;
                std::string stage_err;
                const std::string_view version = env.version.empty() ? std::string_view(LFS_STUDIO_VERSION)
                                                                     : std::string_view(env.version);
                if (!stageAndPublishVersionedBinary(env.packaged_dll, env.provider_root, version, kWindowsDllFilename,
                                                    published_dll, sha256, stage_err, stop)) {
                    if (stop.stop_requested())
                        return makeCancelledStatus(req.licht_enabled, req.ply_enabled, false);
                    status.state = NativeThumbnailerState::Failed;
                    status.status_key = std::string(nativeThumbnailerStatusKey(status.state));
                    status.detail = stage_err;
                    LOG_WARN("Failed to stage LichtFeldThumbnail.dll: {}", stage_err);
                    return status;
                }
                if (stop.stop_requested())
                    return makeCancelledStatus(req.licht_enabled, req.ply_enabled, false);
                published_w = published_dll.wstring();
            }

            // 4. Execute ALL registry mutations inside a single request-wide rollback transaction.
            // On any failure, stop_token cancellation, or exception, all completed mutations undo in reverse order.
            WindowsTxRollbackGuard tx;
            bool any_reg_mutated = false;

            if (register_licht) {
                tx.pushUndo([&] {
                    restorePriorWindowsClassReg(*env.reg, kLichtClsidKeyW, kLichtInprocKeyW, licht_class_before);
                });
                std::string class_err;
                if (!writeAndVerifyComClass(*env.reg, kLichtClsidKeyW, kLichtInprocKeyW, kLichtProviderNameW,
                                            published_w, any_reg_mutated, class_err, stop)) {
                    tx.rollback();
                    if (stop.stop_requested())
                        return makeCancelledStatus(req.licht_enabled, req.ply_enabled, false);
                    status.state = NativeThumbnailerState::Failed;
                    status.status_key = std::string(nativeThumbnailerStatusKey(status.state));
                    status.detail = class_err;
                    LOG_WARN("Failed to register LichtFeldThumbnail.dll .licht COM class in HKCU");
                    return status;
                }
                tx.pushUndo([&] { restoreShellExSnapshot(*env.reg, kLichtShellExKeyW, licht_info); });
                if (stop.stop_requested() ||
                    !env.reg->setStringIfChanged(kLichtShellExKeyW, L"", kLichtClsidW, any_reg_mutated)) {
                    tx.rollback();
                    if (stop.stop_requested())
                        return makeCancelledStatus(req.licht_enabled, req.ply_enabled, false);
                    status.state = NativeThumbnailerState::Failed;
                    status.status_key = std::string(nativeThumbnailerStatusKey(status.state));
                    status.detail = "HKCU .licht ShellEx registration failed";
                    LOG_WARN("Failed to register .licht ShellEx handler in HKCU");
                    return status;
                }
            }

            if (register_ply) {
                std::string snap_err;
                if (!ensurePriorPlySnapshot(*env.reg, ply_info, prior_ply_before, tx, snap_err, stop)) {
                    tx.rollback();
                    if (stop.stop_requested())
                        return makeCancelledStatus(req.licht_enabled, req.ply_enabled, false);
                    status.state = NativeThumbnailerState::Failed;
                    status.status_key = std::string(nativeThumbnailerStatusKey(status.state));
                    status.detail = snap_err;
                    LOG_WARN("Failed to snapshot prior .ply handler in HKCU: {}", snap_err);
                    return status;
                }

                tx.pushUndo([&] {
                    restorePriorWindowsClassReg(*env.reg, kPlyClsidKeyW, kPlyInprocKeyW, ply_class_before);
                });
                std::string class_err;
                if (!writeAndVerifyComClass(*env.reg, kPlyClsidKeyW, kPlyInprocKeyW, kPlyProviderNameW, published_w,
                                            any_reg_mutated, class_err, stop)) {
                    tx.rollback();
                    if (stop.stop_requested())
                        return makeCancelledStatus(req.licht_enabled, req.ply_enabled, false);
                    status.state = NativeThumbnailerState::Failed;
                    status.status_key = std::string(nativeThumbnailerStatusKey(status.state));
                    status.detail = class_err;
                    LOG_WARN("Failed to register LichtFeldThumbnail.dll .ply COM class in HKCU");
                    return status;
                }
                tx.pushUndo([&] { restoreShellExSnapshot(*env.reg, kPlyShellExKeyW, ply_info); });
                if (stop.stop_requested() ||
                    !env.reg->setStringIfChanged(kPlyShellExKeyW, L"", kPlyClsidW, any_reg_mutated)) {
                    tx.rollback();
                    if (stop.stop_requested())
                        return makeCancelledStatus(req.licht_enabled, req.ply_enabled, false);
                    status.state = NativeThumbnailerState::Failed;
                    status.status_key = std::string(nativeThumbnailerStatusKey(status.state));
                    status.detail = "HKCU .ply ShellEx registration failed";
                    LOG_WARN("Failed to register .ply ShellEx handler in HKCU");
                    return status;
                }
            }

            if (!req.licht_enabled) {
                // Reverse undo order restores CLSID first, then ShellEx, so ShellEx never dangles during rollback.
                tx.pushUndo([&] { restoreShellExSnapshot(*env.reg, kLichtShellExKeyW, licht_info); });
                tx.pushUndo([&] {
                    restorePriorWindowsClassReg(*env.reg, kLichtClsidKeyW, kLichtInprocKeyW, licht_class_before);
                });
                std::string unreg_err;
                if (!unregisterLichtHandler(*env.reg, licht_info, any_reg_mutated, status, unreg_err, stop)) {
                    tx.rollback();
                    if (stop.stop_requested())
                        return makeCancelledStatus(req.licht_enabled, req.ply_enabled, false);
                    status.state = NativeThumbnailerState::Failed;
                    status.status_key = std::string(nativeThumbnailerStatusKey(status.state));
                    status.detail = unreg_err;
                    return status;
                }
            }

            const bool need_ply_unregister =
                !req.ply_enabled && ply_reg_accessible &&
                (ply_info.is_ours || ply_class_before.clsid_key_existed ||
                 (prior_ply_before.state != PriorPlySnapshotState::Absent &&
                  prior_ply_before.state != PriorPlySnapshotState::UnsupportedVersion &&
                  prior_ply_before.state != PriorPlySnapshotState::Error));
            if (!req.ply_enabled && ply_reg_accessible && ply_info.is_foreign)
                status.ply_externally_managed = true;

            if (need_ply_unregister) {
                // Reverse undo order restores CLSID first, then ShellEx; PriorPlyHandler undo is pushed ONLY if mutated.
                tx.pushUndo([&] { restoreShellExSnapshot(*env.reg, kPlyShellExKeyW, ply_info); });
                tx.pushUndo([&] {
                    restorePriorWindowsClassReg(*env.reg, kPlyClsidKeyW, kPlyInprocKeyW, ply_class_before);
                });
                std::string unreg_err;
                if (!unregisterPlyHandler(*env.reg, ply_info, prior_ply_before, tx, any_reg_mutated, status, unreg_err,
                                          stop)) {
                    tx.rollback();
                    if (stop.stop_requested())
                        return makeCancelledStatus(req.licht_enabled, req.ply_enabled, false);
                    status.state = NativeThumbnailerState::Failed;
                    status.status_key = std::string(nativeThumbnailerStatusKey(status.state));
                    status.detail = unreg_err;
                    return status;
                }
            }

            if (stop.stop_requested()) {
                tx.rollback();
                return makeCancelledStatus(req.licht_enabled, req.ply_enabled, false);
            }

            // Commit transaction: all format transitions succeeded.
            tx.commit();

            // 5. Defer pruning until final state is committed; preserve EVERY DLL directory referenced by any
            // surviving COM registration (or skip pruning if ownership cannot be determined safely).
            if (!env.provider_root.empty() && ply_reg_accessible && !stop.stop_requested()) {
                std::vector<std::string> keep_dirs;
                if (!published_dll.empty())
                    keep_dirs.push_back(lfs::core::path_to_utf8(published_dll.parent_path().filename()));
                bool safe_to_prune = true;
                for (const std::wstring_view inproc_key : {std::wstring_view(kLichtInprocKeyW),
                                                           std::wstring_view(kPlyInprocKeyW)}) {
                    std::wstring inproc_val;
                    const auto iq = env.reg->queryString(inproc_key, L"", inproc_val);
                    if (iq == RegQueryStatus::Error) {
                        safe_to_prune = false;
                        break;
                    }
                    if (iq == RegQueryStatus::Found && !inproc_val.empty()) {
                        const auto dir_name =
                            lfs::core::path_to_utf8(std::filesystem::path(inproc_val).parent_path().filename());
                        if (!dir_name.empty())
                            keep_dirs.push_back(dir_name);
                    }
                }
                if (safe_to_prune)
                    pruneInactiveVersionDirsSet(env.provider_root, keep_dirs, stop);
            }

            // 6. Emit SHChangeNotify ONLY on positive evidence that final committed HKCU state differs from initial.
            bool effective_change = false;
            bool post_inspect_ok = true;
            {
                PriorWindowsClassReg licht_class_after;
                const bool licht_class_ok =
                    snapshotPriorWindowsClassReg(*env.reg, kLichtClsidKeyW, kLichtInprocKeyW, licht_class_after);
                const auto licht_shellex_after = inspectShellExHandler(*env.reg, kLichtShellExKeyW, kLichtClsidW);
                if (!licht_class_ok || !licht_shellex_after.ok) {
                    post_inspect_ok = false;
                } else if (!(licht_class_after == licht_class_before) ||
                           !shellExStateEqual(licht_shellex_after, licht_info)) {
                    effective_change = true;
                }
                if (!effective_change && ply_reg_accessible) {
                    PriorWindowsClassReg ply_class_after;
                    const bool ply_class_ok =
                        snapshotPriorWindowsClassReg(*env.reg, kPlyClsidKeyW, kPlyInprocKeyW, ply_class_after);
                    const auto ply_shellex_after = inspectShellExHandler(*env.reg, kPlyShellExKeyW, kPlyClsidW);
                    if (!ply_class_ok || !ply_shellex_after.ok) {
                        post_inspect_ok = false;
                    } else if (!(ply_class_after == ply_class_before) ||
                               !shellExStateEqual(ply_shellex_after, ply_info)) {
                        effective_change = true;
                    }
                }
                if (!effective_change && !post_inspect_ok && any_reg_mutated)
                    effective_change = true;
            }
            if (effective_change && env.notify_shell_assoc_changed)
                env.notify_shell_assoc_changed();

            status.detail = ply_diag;
            if (!any_enabled) {
                status.state = (status.externally_managed || status.ply_externally_managed)
                                   ? NativeThumbnailerState::ExternallyManaged
                                   : NativeThumbnailerState::Disabled;
                status.status_key = std::string(nativeThumbnailerStatusKey(status.state));
                return status;
            }
            if (!register_licht && !register_ply) {
                status.state = NativeThumbnailerState::ExternallyManaged;
                status.status_key = std::string(nativeThumbnailerStatusKey(status.state));
                return status;
            }

            status.installed = true;
            status.working = true;
            status.install_path = lfs::core::path_to_utf8(published_dll);
            status.state = NativeThumbnailerState::Enabled;
            status.status_key = std::string(nativeThumbnailerStatusKey(status.state));
            return status;
        }

        NativeThumbnailerStatus reconcileLinuxUserLayout(const LinuxReconcileEnv& env,
                                                         const bool licht_enabled,
                                                         const bool ply_enabled,
                                                         const bool force_reinstall,
                                                         std::stop_token stop) {
            if (stop.stop_requested())
                return makeCancelledStatus(licht_enabled, ply_enabled, false);

            NativeThumbnailerStatus status;
            status.supported = true;
            status.safe_mode = false;
            status.licht_enabled = licht_enabled;
            status.ply_enabled = ply_enabled;
            status.binary_available = !env.packaged_binary.empty();

            const auto mime_dir = env.xdg_data_home / "mime";
            const auto mime_xml_path = mime_dir / "packages" / "lichtfeld-studio.xml";
            const auto mime_marker_path = mime_dir / ".lichtfeld-mime-synced";
            const auto user_descriptor_path = env.xdg_data_home / "thumbnailers" / "lichtfeld-studio.thumbnailer";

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

            // Common MIME synchronization routine shared by BOTH enabled and disabled states so stale/failed
            // MIME cleanup always recovers even when the XML file already matches on retry.
            enum class MimeSyncResult : std::uint8_t { Ok,
                                                       Cancelled,
                                                       Failed };
            auto syncMimeDatabase = [&](const bool include_ply, const bool force_write,
                                        std::string& err_out) -> MimeSyncResult {
                const std::string expected_xml = buildLinuxMimeXml(env.mime_xml_content, include_ply);
                const std::string expected_xml_hash = sha256Hex(std::span<const std::uint8_t>(
                    reinterpret_cast<const std::uint8_t*>(expected_xml.data()), expected_xml.size()));

                std::string existing_xml;
                const bool xml_matches =
                    readAllTextFile(mime_xml_path, existing_xml, stop) && existing_xml == expected_xml;
                if (stop.stop_requested())
                    return MimeSyncResult::Cancelled;

                bool mime_changed = false;
                if (!xml_matches || force_write) {
                    if (!invalidateMimeMarker(err_out))
                        return MimeSyncResult::Failed;
                    if (!writeBytesAtomically(mime_xml_path, expected_xml.data(), expected_xml.size(), false, err_out,
                                              stop)) {
                        return stop.stop_requested() ? MimeSyncResult::Cancelled : MimeSyncResult::Failed;
                    }
                    mime_changed = true;
                }

                if (stop.stop_requested())
                    return MimeSyncResult::Cancelled;

#ifdef __linux__
                const bool synced = isMimeDatabaseSynced(mime_dir, expected_xml_hash, stop);
#else
                std::string existing_marker;
                const bool synced =
                    readAllTextFile(mime_marker_path, existing_marker, stop) && existing_marker == expected_xml_hash;
#endif
                if (stop.stop_requested())
                    return MimeSyncResult::Cancelled;

                if ((mime_changed || !synced) && env.run_mime_updater) {
                    // Invalidate marker before EVERY updater run (including cache-missing/stale retries).
                    if (!invalidateMimeMarker(err_out))
                        return MimeSyncResult::Failed;
                    if (stop.stop_requested())
                        return MimeSyncResult::Cancelled;
                    const auto [exit_code, msg] = env.run_mime_updater(mime_dir, stop);
                    if (stop.stop_requested())
                        return MimeSyncResult::Cancelled;
                    if (exit_code != 0) {
                        err_out = msg.empty() ? "update-mime-database failed" : msg;
                        return MimeSyncResult::Failed;
                    }
                    if (!writeBytesAtomically(mime_marker_path, expected_xml_hash.data(), expected_xml_hash.size(),
                                              false, err_out, stop)) {
                        return stop.stop_requested() ? MimeSyncResult::Cancelled : MimeSyncResult::Failed;
                    }
                }
                return stop.stop_requested() ? MimeSyncResult::Cancelled : MimeSyncResult::Ok;
            };

#ifdef __linux__
            const auto external = scanExternalLinuxDescriptors(env, stop);
#else
            struct PortableExternal {
                bool licht = false;
                bool ply = false;
            } external;
            for (const auto& dir : env.system_data_dirs) {
                if (stop.stop_requested())
                    return makeCancelledStatus(licht_enabled, ply_enabled, false);
                if (dir == env.xdg_data_home)
                    continue;
                std::error_code ec;
                const auto candidate = dir / "thumbnailers" / "lichtfeld-studio.thumbnailer";
                if (lfs::core::native_fs::is_regular_file(candidate, ec) && !ec)
                    external.licht = true;
            }
#endif
            if (stop.stop_requested())
                return makeCancelledStatus(licht_enabled, ply_enabled, false);
            status.ply_externally_managed = external.ply;

            const bool any_enabled = licht_enabled || ply_enabled;
            if (!any_enabled) {
                if (stop.stop_requested())
                    return makeCancelledStatus(licht_enabled, ply_enabled, false);
                if (!env.xdg_data_home.empty()) {
                    // Use symlink_status so dangling symlinks at user_descriptor_path fail closed instead of looking absent.
                    std::error_code sym_ec;
                    const auto sym = lfs::core::native_fs::symlink_status(user_descriptor_path, sym_ec);
                    if (sym.type() != std::filesystem::file_type::not_found) {
                        if (sym_ec) {
                            status.state = NativeThumbnailerState::Failed;
                            status.status_key = std::string(nativeThumbnailerStatusKey(status.state));
                            status.detail = sym_ec.message();
                            return status;
                        }
                        if (isReparseOrSymlink(user_descriptor_path) ||
                            sym.type() != std::filesystem::file_type::regular) {
                            status.state = NativeThumbnailerState::Failed;
                            status.status_key = std::string(nativeThumbnailerStatusKey(status.state));
                            status.detail = "user thumbnailer descriptor is a symlink or non-regular file";
                            return status;
                        }
                        std::error_code rm_ec;
                        lfs::core::native_fs::remove(user_descriptor_path, rm_ec);
                        if (rm_ec) {
                            status.state = NativeThumbnailerState::Failed;
                            status.status_key = std::string(nativeThumbnailerStatusKey(status.state));
                            status.detail = rm_ec.message();
                            return status;
                        }
                    }
                    // Run common MIME cleanup whenever our per-user XML or marker exists, so prior failed/cancelled
                    // cleanups always retry even when the XML file already had model/x-ply stripped.
                    std::error_code xml_ec;
                    const bool has_xml = lfs::core::native_fs::exists(mime_xml_path, xml_ec);
                    if (xml_ec) {
                        status.state = NativeThumbnailerState::Failed;
                        status.status_key = std::string(nativeThumbnailerStatusKey(status.state));
                        status.detail = xml_ec.message();
                        return status;
                    }
                    std::error_code marker_ec;
                    const bool has_marker = lfs::core::native_fs::exists(mime_marker_path, marker_ec);
                    if (marker_ec) {
                        status.state = NativeThumbnailerState::Failed;
                        status.status_key = std::string(nativeThumbnailerStatusKey(status.state));
                        status.detail = marker_ec.message();
                        return status;
                    }
                    if (has_xml || has_marker) {
                        std::string mime_err;
                        const auto sync_res = syncMimeDatabase(false, false, mime_err);
                        if (sync_res == MimeSyncResult::Cancelled)
                            return makeCancelledStatus(licht_enabled, ply_enabled, false);
                        if (sync_res == MimeSyncResult::Failed) {
                            status.state = NativeThumbnailerState::Failed;
                            status.status_key = std::string(nativeThumbnailerStatusKey(status.state));
                            status.detail = mime_err;
                            return status;
                        }
                    }
                }
                if (external.licht || external.ply) {
                    status.externally_managed = external.licht;
                    status.installed = external.licht;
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

            // 0. Before any fallible MIME/binary work, strip any now-disabled MIME token from our owned descriptor
            // so a mid-flight failure never leaves an opted-out format advertised in .thumbnailer.
            {
                std::string existing_desc;
                const auto desc_status = readAllTextFileStatus(user_descriptor_path, existing_desc, stop);
                if (desc_status == FileReadStatus::Cancelled || stop.stop_requested())
                    return makeCancelledStatus(licht_enabled, ply_enabled, false);
                if (desc_status == FileReadStatus::Error) {
                    status.state = NativeThumbnailerState::Failed;
                    status.status_key = std::string(nativeThumbnailerStatusKey(status.state));
                    status.detail = "unable to read existing user thumbnailer descriptor";
                    return status;
                }
                if (desc_status == FileReadStatus::Ok) {
                    const bool has_disabled_ply = !ply_enabled && descriptorContainsMimeType(existing_desc, "model/x-ply");
                    const bool has_disabled_licht =
                        !licht_enabled && descriptorContainsMimeType(existing_desc, "application/x-lichtfeld-project");
                    if (has_disabled_ply || has_disabled_licht) {
                        std::string existing_try_exec;
                        std::size_t pos = 0;
                        while (pos < existing_desc.size()) {
                            const auto eol = existing_desc.find('\n', pos);
                            std::string_view line = eol == std::string_view::npos
                                                        ? std::string_view(existing_desc).substr(pos)
                                                        : std::string_view(existing_desc).substr(pos, eol - pos);
                            if (!line.empty() && line.back() == '\r')
                                line.remove_suffix(1);
                            if (line.starts_with("TryExec=")) {
                                existing_try_exec = std::string(line.substr(8));
                                break;
                            }
                            if (eol == std::string_view::npos)
                                break;
                            pos = eol + 1;
                        }
                        if (const auto stripped =
                                formatLinuxThumbnailerDescriptor(existing_try_exec, licht_enabled, ply_enabled)) {
                            std::string write_err;
                            if (!writeBytesAtomically(user_descriptor_path, stripped->data(), stripped->size(), false,
                                                      write_err, stop)) {
                                if (stop.stop_requested())
                                    return makeCancelledStatus(licht_enabled, ply_enabled, false);
                                status.state = NativeThumbnailerState::Failed;
                                status.status_key = std::string(nativeThumbnailerStatusKey(status.state));
                                status.detail = write_err;
                                return status;
                            }
                        } else {
                            std::error_code rm_ec;
                            lfs::core::native_fs::remove(user_descriptor_path, rm_ec);
                            if (rm_ec) {
                                status.state = NativeThumbnailerState::Failed;
                                status.status_key = std::string(nativeThumbnailerStatusKey(status.state));
                                status.detail = rm_ec.message();
                                return status;
                            }
                        }
                    }
                }
            }

            // 1. Keep per-user MIME XML up to date (adding model/x-ply ONLY when ply_enabled is true).
            {
                std::string mime_err;
                const auto sync_res = syncMimeDatabase(ply_enabled, force_reinstall, mime_err);
                if (sync_res == MimeSyncResult::Cancelled)
                    return makeCancelledStatus(licht_enabled, ply_enabled, false);
                if (sync_res == MimeSyncResult::Failed) {
                    status.state = NativeThumbnailerState::Failed;
                    status.status_key = std::string(nativeThumbnailerStatusKey(status.state));
                    status.detail = mime_err;
                    return status;
                }
            }

            if (stop.stop_requested())
                return makeCancelledStatus(licht_enabled, ply_enabled, false);

            // 2. Sync user-local ~/.local/bin/lichtfeld-thumbnailer and verify/repair execute permissions.
            std::optional<std::string> packaged_hash;
            std::filesystem::path user_bin_path;
            if (!env.packaged_binary.empty()) {
                packaged_hash = sha256File(env.packaged_binary, stop);
                if (stop.stop_requested())
                    return makeCancelledStatus(licht_enabled, ply_enabled, false);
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
                        return makeCancelledStatus(licht_enabled, ply_enabled, false);
                    if (!reuse_verified) {
                        std::string copy_err;
                        if (!copyFileBytes(env.packaged_binary, user_bin_path, true, copy_err, stop)) {
                            if (stop.stop_requested())
                                return makeCancelledStatus(licht_enabled, ply_enabled, false);
                            status.state = NativeThumbnailerState::Failed;
                            status.status_key = std::string(nativeThumbnailerStatusKey(status.state));
                            status.detail = copy_err;
                            return status;
                        }
                        if (stop.stop_requested())
                            return makeCancelledStatus(licht_enabled, ply_enabled, false);
                        if (!isVerifiedRegularFile(user_bin_path, *packaged_hash, stop)) {
                            if (stop.stop_requested())
                                return makeCancelledStatus(licht_enabled, ply_enabled, false);
                            status.state = NativeThumbnailerState::Failed;
                            status.status_key = std::string(nativeThumbnailerStatusKey(status.state));
                            status.detail = "user thumbnailer SHA-256 verification failed";
                            return status;
                        }
                    }
                    if (stop.stop_requested())
                        return makeCancelledStatus(licht_enabled, ply_enabled, false);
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
                return makeCancelledStatus(licht_enabled, ply_enabled, false);

                // 3. Evaluate ALL system binary candidates (prefer exact SHA-256 match, reject symlinks & legacy scripts).
#ifdef __linux__
            const auto selected_sys = selectBestSystemBinary(env.system_bin_candidates, packaged_hash, stop);
            if (stop.stop_requested())
                return makeCancelledStatus(licht_enabled, ply_enabled, false);
#else
            struct PortableSelected {
                std::filesystem::path path;
                bool exact_match = false;
                bool compatible_native = false;
            } selected_sys;
            for (const auto& candidate : env.system_bin_candidates) {
                if (stop.stop_requested())
                    return makeCancelledStatus(licht_enabled, ply_enabled, false);
                std::error_code ec;
                if (isReparseOrSymlink(candidate) || !lfs::core::native_fs::is_regular_file(candidate, ec) || ec)
                    continue;
                if (!isNativeLinuxElfFile(candidate))
                    continue;
                const auto candidate_hash = sha256File(candidate, stop);
                if (stop.stop_requested())
                    return makeCancelledStatus(licht_enabled, ply_enabled, false);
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
                const auto descriptor = formatLinuxThumbnailerDescriptor(
                    lfs::core::path_to_utf8(selected_sys.path), licht_enabled, ply_enabled);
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
                    return makeCancelledStatus(licht_enabled, ply_enabled, false);
                if (force_reinstall || !desc_matches) {
                    std::string write_err;
                    if (!writeBytesAtomically(user_descriptor_path, descriptor->data(), descriptor->size(), false,
                                              write_err, stop)) {
                        if (stop.stop_requested())
                            return makeCancelledStatus(licht_enabled, ply_enabled, false);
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
                    return makeCancelledStatus(licht_enabled, ply_enabled, false);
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

            const auto descriptor = formatLinuxThumbnailerDescriptor(
                lfs::core::path_to_utf8(user_bin_path), licht_enabled, ply_enabled);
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
                return makeCancelledStatus(licht_enabled, ply_enabled, false);
            if (force_reinstall || !desc_matches) {
                std::string write_err;
                if (!writeBytesAtomically(user_descriptor_path, descriptor->data(), descriptor->size(), false,
                                          write_err, stop)) {
                    if (stop.stop_requested())
                        return makeCancelledStatus(licht_enabled, ply_enabled, false);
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
