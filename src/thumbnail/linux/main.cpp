/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "core/licht_preview.hpp"
#include "core/limits.hpp"
#include "core/ply_thumbnail.hpp"
#include "core/stream.hpp"
#include "linux/png_codec.hpp"

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <exception>
#include <fcntl.h>
#include <limits>
#include <string>
#include <sys/random.h>
#include <sys/stat.h>
#include <unistd.h>
#include <utility>
#include <vector>

#ifndef LFS_THUMBNAIL_VERSION
#define LFS_THUMBNAIL_VERSION "0.5.6"
#endif

namespace {

    class UniqueFd {
    public:
        UniqueFd() = default;
        explicit UniqueFd(const int fd) noexcept : fd_(fd) {}
        ~UniqueFd() noexcept { reset(); }

        UniqueFd(const UniqueFd&) = delete;
        UniqueFd& operator=(const UniqueFd&) = delete;

        UniqueFd(UniqueFd&& other) noexcept : fd_(std::exchange(other.fd_, -1)) {}
        UniqueFd& operator=(UniqueFd&& other) noexcept {
            if (this != &other) {
                reset();
                fd_ = std::exchange(other.fd_, -1);
            }
            return *this;
        }

        void reset(const int new_fd = -1) noexcept {
            if (fd_ >= 0) {
                ::close(fd_);
            }
            fd_ = new_fd;
        }

        [[nodiscard]] int release() noexcept { return std::exchange(fd_, -1); }
        [[nodiscard]] int get() const noexcept { return fd_; }
        [[nodiscard]] bool valid() const noexcept { return fd_ >= 0; }

    private:
        int fd_ = -1;
    };

    class TempFileGuard {
    public:
        TempFileGuard(const int dir_fd, std::string name)
            : dir_fd_(dir_fd),
              name_(std::move(name)),
              active_(true) {}

        ~TempFileGuard() noexcept {
            cleanup();
        }

        TempFileGuard(const TempFileGuard&) = delete;
        TempFileGuard& operator=(const TempFileGuard&) = delete;

        void disarm() noexcept { active_ = false; }

        void cleanup() noexcept {
            if (active_ && dir_fd_ >= 0 && !name_.empty()) {
                ::unlinkat(dir_fd_, name_.c_str(), 0);
            }
            active_ = false;
        }

    private:
        int dir_fd_ = -1;
        std::string name_;
        bool active_ = false;
    };

    bool parseSizeArg(const char* arg, uint32_t& out_size) noexcept {
        if (arg == nullptr || *arg == '\0') {
            return false;
        }
        uint64_t value = 0;
        for (const char* p = arg; *p != '\0'; ++p) {
            if (*p < '0' || *p > '9') {
                return false;
            }
            const uint64_t digit = static_cast<uint64_t>(*p - '0');
            if (value > (std::numeric_limits<uint32_t>::max() - digit) / 10ull) {
                return false;
            }
            value = value * 10ull + digit;
        }
        if (value == 0ull) {
            return false;
        }
        out_size = std::clamp(
            static_cast<uint32_t>(value),
            lfs::thumbnail::kMinOutputSide,
            lfs::thumbnail::kMaxOutputSide);
        return true;
    }

    uint64_t randomU64(const uint64_t attempt) noexcept {
        uint64_t value = 0;
        const ssize_t got = ::getrandom(&value, sizeof(value), 0);
        if (got == static_cast<ssize_t>(sizeof(value))) {
            return value ^ attempt;
        }
        const auto now = static_cast<uint64_t>(
            std::chrono::steady_clock::now().time_since_epoch().count());
        uint64_t mixed = now ^ (static_cast<uint64_t>(::getpid()) << 32) ^ (attempt * 0x9E3779B97F4A7C15ull);
        mixed ^= mixed >> 30;
        mixed *= 0xBF58476D1CE4E5B9ull;
        mixed ^= mixed >> 27;
        mixed *= 0x94D049BB133111EBull;
        mixed ^= mixed >> 31;
        return mixed;
    }

    bool splitOutputPath(const std::string& path, std::string& out_dir, std::string& out_base) {
        if (path.empty()) {
            return false;
        }
        const size_t slash = path.find_last_of('/');
        if (slash == std::string::npos) {
            out_dir = ".";
            out_base = path;
        } else if (slash == 0) {
            out_dir = "/";
            out_base = path.substr(1);
        } else {
            out_dir = path.substr(0, slash);
            out_base = path.substr(slash + 1);
        }
        if (out_base.empty() || out_base == "." || out_base == "..") {
            return false;
        }
        return true;
    }

    bool validateDestination(const int dir_fd, const std::string& base_name,
                             const struct stat& in_st, std::string& out_error) {
        struct stat out_st {};
        if (::fstatat(dir_fd, base_name.c_str(), &out_st, AT_SYMLINK_NOFOLLOW) == 0) {
            if (S_ISLNK(out_st.st_mode)) {
                out_error = "the output is a symbolic link";
                return false;
            }
            if (!S_ISREG(out_st.st_mode)) {
                out_error = "the output is not a regular file";
                return false;
            }
            if (out_st.st_dev == in_st.st_dev && out_st.st_ino == in_st.st_ino) {
                out_error = "the output is the project itself";
                return false;
            }
            return true;
        }
        if (errno == ENOENT) {
            return true;
        }
        out_error = std::string("failed to stat output: ") + std::strerror(errno);
        return false;
    }

    bool writeAll(const int fd, const uint8_t* data, const size_t len) noexcept {
        size_t written = 0;
        while (written < len) {
            const ssize_t n = ::write(fd, data + written, len - written);
            if (n < 0) {
                if (errno == EINTR) {
                    continue;
                }
                return false;
            }
            if (n == 0) {
                return false;
            }
            written += static_cast<size_t>(n);
        }
        return true;
    }

    bool writeOutputAtomic(const std::string& output_path,
                           const std::vector<uint8_t>& png_bytes,
                           const struct stat& in_st,
                           std::string& out_error) {
        std::string parent_dir;
        std::string base_name;
        if (!splitOutputPath(output_path, parent_dir, base_name)) {
            out_error = "invalid output path";
            return false;
        }

        UniqueFd dir_fd(::open(parent_dir.c_str(), O_RDONLY | O_DIRECTORY | O_CLOEXEC));
        if (!dir_fd.valid()) {
            out_error = std::string("failed to open output directory: ") + std::strerror(errno);
            return false;
        }

        if (!validateDestination(dir_fd.get(), base_name, in_st, out_error)) {
            return false;
        }

        UniqueFd tmp_fd;
        std::string tmp_name;
        for (uint64_t attempt = 0; attempt < 64; ++attempt) {
            char buf[64];
            std::snprintf(buf, sizeof(buf), ".lichtfeld-%016llx.tmp",
                          static_cast<unsigned long long>(randomU64(attempt)));
            tmp_name = buf;
            const int fd = ::openat(
                dir_fd.get(),
                tmp_name.c_str(),
                O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW | O_CLOEXEC,
                0600);
            if (fd >= 0) {
                tmp_fd.reset(fd);
                break;
            }
            if (errno != EEXIST) {
                out_error = std::string("failed to create temporary output file: ") + std::strerror(errno);
                return false;
            }
        }
        if (!tmp_fd.valid()) {
            out_error = "failed to allocate unique temporary output file";
            return false;
        }

        TempFileGuard tmp_guard(dir_fd.get(), tmp_name);

        if (!writeAll(tmp_fd.get(), png_bytes.data(), png_bytes.size())) {
            out_error = std::string("failed to write thumbnail output: ") + std::strerror(errno);
            return false;
        }

        const int raw_tmp = tmp_fd.release();
        if (::close(raw_tmp) != 0) {
            out_error = std::string("failed to close temporary output file: ") + std::strerror(errno);
            return false;
        }

        // Re-check destination immediately prior to atomic publish.
        if (!validateDestination(dir_fd.get(), base_name, in_st, out_error)) {
            return false;
        }

        if (::renameat(dir_fd.get(), tmp_name.c_str(), dir_fd.get(), base_name.c_str()) != 0) {
            out_error = std::string("failed to publish thumbnail output: ") + std::strerror(errno);
            return false;
        }

        tmp_guard.disarm();
        return true;
    }

} // namespace

int main(const int argc, char** argv) {
    try {
        if (argc == 2 && std::strcmp(argv[1], "--version") == 0) {
            std::printf("lichtfeld-thumbnailer %s\n", LFS_THUMBNAIL_VERSION);
            return 0;
        }

        if (argc != 3 && argc != 4) {
            std::fprintf(stderr, "usage: lichtfeld-thumbnailer INPUT.{licht,ply} OUTPUT.png [SIZE]\n");
            return 2;
        }

        const char* input_path = argv[1];
        const char* output_path = argv[2];
        uint32_t target_size = lfs::thumbnail::kDefaultOutputSide;
        if (argc == 4) {
            if (!parseSizeArg(argv[3], target_size)) {
                std::fprintf(stderr, "lichtfeld-thumbnailer: invalid size: %s\n", argv[3]);
                return 2;
            }
        }

        UniqueFd in_fd(::open(input_path, O_RDONLY | O_NOFOLLOW | O_CLOEXEC | O_NONBLOCK));
        if (!in_fd.valid()) {
            std::fprintf(stderr, "lichtfeld-thumbnailer: %s: %s\n", input_path, std::strerror(errno));
            return 1;
        }

        struct stat in_st {};
        if (::fstat(in_fd.get(), &in_st) != 0) {
            std::fprintf(stderr, "lichtfeld-thumbnailer: %s: %s\n", input_path, std::strerror(errno));
            return 1;
        }
        if (!S_ISREG(in_st.st_mode) || in_st.st_size < 0) {
            std::fprintf(stderr, "lichtfeld-thumbnailer: %s: input is not a regular file\n", input_path);
            return 1;
        }

        auto reader = lfs::thumbnail::FileByteReader::fromFd(
            in_fd.get(), static_cast<uint64_t>(in_st.st_size), false);

        std::vector<uint8_t> normalized_png;
        std::string error_msg;

        const auto input_format = lfs::thumbnail::detectThumbnailFormat(reader);
        if (input_format == lfs::thumbnail::ThumbnailInputFormat::Ply) {
            lfs::thumbnail::MemoryBudget budget(lfs::thumbnail::kPlyMaxWorkingMemoryBytes);
            lfs::thumbnail::ScopedMemoryCharge rendered_charge;
            lfs::thumbnail::RgbaImage rendered{};
            lfs::thumbnail::PlyRenderOptions opts{};
            opts.min_side = lfs::thumbnail::kMinOutputSide;
            opts.max_side_cap = lfs::thumbnail::kMaxOutputSide;
            const auto ply_status = lfs::thumbnail::renderPlyThumbnail(
                reader, target_size, rendered, rendered_charge, budget, opts, &error_msg);
            if (ply_status != lfs::thumbnail::PlyRenderStatus::Ok) {
                lfs::thumbnail::releaseVectorWithCharge(rendered.rgba, rendered_charge);
                std::fprintf(stderr, "lichtfeld-thumbnailer: %s: %s\n",
                             input_path, error_msg.empty() ? "failed to render PLY thumbnail" : error_msg.c_str());
                return 1;
            }

            // Preserve continuous memory accounting across render -> PNG encode handoff.
            const size_t other_live = (budget.liveBytes() > rendered.rgba.size())
                                          ? (budget.liveBytes() - rendered.rgba.size())
                                          : 0u;
            const size_t remaining_live = (budget.maxBytes() > other_live)
                                              ? (budget.maxBytes() - other_live)
                                              : 0u;
            lfs::thumbnail::PngAllocLimits encode_limits{};
            encode_limits.max_live_bytes = std::min(remaining_live, lfs::thumbnail::kLinuxMaxLiveAllocBytes);
            encode_limits.max_single_alloc_bytes = lfs::thumbnail::kLinuxMaxSingleAllocBytes;
            const bool encoded = lfs::thumbnail::encodeRgbaToPng(
                rendered, normalized_png, &error_msg, encode_limits);
            lfs::thumbnail::releaseVectorWithCharge(rendered.rgba, rendered_charge);
            if (!encoded) {
                std::fprintf(stderr, "lichtfeld-thumbnailer: %s: the preview %s\n",
                             input_path, error_msg.empty() ? "could not be encoded" : error_msg.c_str());
                return 1;
            }
        } else {
            std::vector<uint8_t> raw_png;
            const auto status = lfs::thumbnail::readLichtPreviewBytes(reader, raw_png, &error_msg);
            if (status != lfs::thumbnail::LichtPreviewStatus::Ok) {
                std::fprintf(stderr, "lichtfeld-thumbnailer: %s: %s\n",
                             input_path, error_msg.empty() ? "failed to read preview" : error_msg.c_str());
                return 1;
            }
            if (!lfs::thumbnail::normalizePngThumbnail(
                    raw_png.data(), raw_png.size(), target_size, normalized_png, &error_msg)) {
                std::fprintf(stderr, "lichtfeld-thumbnailer: %s: the preview %s\n",
                             input_path, error_msg.empty() ? "could not be decoded" : error_msg.c_str());
                return 1;
            }
        }

        if (!writeOutputAtomic(output_path, normalized_png, in_st, error_msg)) {
            std::fprintf(stderr, "lichtfeld-thumbnailer: %s: %s\n", input_path, error_msg.c_str());
            return 1;
        }

        return 0;
    } catch (const std::exception& e) {
        // LFS-CENSUS-OK(empty-catch): CLI top-level boundary prints to stderr and exits 1
        std::fprintf(stderr, "lichtfeld-thumbnailer: %s\n", e.what());
        return 1;
    } catch (...) {
        // LFS-CENSUS-OK(empty-catch): CLI top-level boundary prints to stderr and exits 1
        std::fprintf(stderr, "lichtfeld-thumbnailer: unexpected internal error\n");
        return 1;
    }
}
