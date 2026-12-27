/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include "limits.hpp"

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <utility>
#include <vector>

#ifdef _WIN32
#include <cstdio>
#else
#include <cerrno>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace lfs::thumbnail {

    class ByteReader {
    public:
        virtual ~ByteReader() = default;
        [[nodiscard]] virtual bool size(uint64_t& out) = 0;
        [[nodiscard]] virtual bool readAt(uint64_t offset, void* dst, size_t len) = 0;
    };

    class MemoryByteReader final : public ByteReader {
    public:
        MemoryByteReader(const uint8_t* data, const size_t len) noexcept
            : data_(data),
              len_(len) {}

        explicit MemoryByteReader(const std::vector<uint8_t>& buf) noexcept
            : data_(buf.data()),
              len_(buf.size()) {}

        [[nodiscard]] bool size(uint64_t& out) override {
            out = static_cast<uint64_t>(len_);
            return true;
        }

        [[nodiscard]] bool readAt(const uint64_t offset, void* dst, const size_t len) override {
            uint64_t end = 0;
            if (!checkedAdd(offset, static_cast<uint64_t>(len), end) || end > static_cast<uint64_t>(len_)) {
                return false;
            }
            if (len == 0) {
                return true;
            }
            if (dst == nullptr || data_ == nullptr) {
                return false;
            }
            std::memcpy(dst, data_ + static_cast<size_t>(offset), len);
            return true;
        }

    private:
        const uint8_t* data_ = nullptr;
        size_t len_ = 0;
    };

    class FileByteReader final : public ByteReader {
    public:
        FileByteReader() = default;

        ~FileByteReader() override {
            close();
        }

        FileByteReader(const FileByteReader&) = delete;
        FileByteReader& operator=(const FileByteReader&) = delete;

#ifdef _WIN32
        FileByteReader(FileByteReader&& other) noexcept
            : fp_(std::exchange(other.fp_, nullptr)),
              size_(std::exchange(other.size_, 0)),
              owns_fp_(std::exchange(other.owns_fp_, false)) {}

        FileByteReader& operator=(FileByteReader&& other) noexcept {
            if (this != &other) {
                close();
                fp_ = std::exchange(other.fp_, nullptr);
                size_ = std::exchange(other.size_, 0);
                owns_fp_ = std::exchange(other.owns_fp_, false);
            }
            return *this;
        }

        [[nodiscard]] static bool openPath(const char* path, FileByteReader& out) {
            out.close();
            if (path == nullptr || *path == '\0') {
                return false;
            }
            std::FILE* fp = nullptr;
            if (::fopen_s(&fp, path, "rb") != 0 || fp == nullptr) {
                return false;
            }
            return initFromFile(fp, true, out);
        }

        [[nodiscard]] static bool openPath(const wchar_t* path, FileByteReader& out) {
            out.close();
            if (path == nullptr || *path == L'\0') {
                return false;
            }
            std::FILE* fp = nullptr;
            if (::_wfopen_s(&fp, path, L"rb") != 0 || fp == nullptr) {
                return false;
            }
            return initFromFile(fp, true, out);
        }

        void close() noexcept {
            if (owns_fp_ && fp_ != nullptr) {
                std::fclose(fp_);
            }
            fp_ = nullptr;
            size_ = 0;
            owns_fp_ = false;
        }

        [[nodiscard]] bool isOpen() const noexcept { return fp_ != nullptr; }

        [[nodiscard]] bool size(uint64_t& out) override {
            if (fp_ == nullptr) {
                return false;
            }
            out = size_;
            return true;
        }

        [[nodiscard]] bool readAt(const uint64_t offset, void* dst, const size_t len) override {
            if (fp_ == nullptr) {
                return false;
            }
            uint64_t end = 0;
            if (!checkedAdd(offset, static_cast<uint64_t>(len), end) || end > size_) {
                return false;
            }
            if (len == 0) {
                return true;
            }
            if (dst == nullptr || offset > static_cast<uint64_t>(std::numeric_limits<int64_t>::max())) {
                return false;
            }
            if (::_fseeki64(fp_, static_cast<int64_t>(offset), SEEK_SET) != 0) {
                return false;
            }
            auto* out_bytes = static_cast<uint8_t*>(dst);
            size_t total = 0;
            while (total < len) {
                const size_t got = std::fread(out_bytes + total, 1, len - total, fp_);
                if (got == 0) {
                    return false;
                }
                total += got;
            }
            return true;
        }

    private:
        [[nodiscard]] static bool initFromFile(std::FILE* fp, const bool owns, FileByteReader& out) {
            if (::_fseeki64(fp, 0, SEEK_END) != 0) {
                if (owns) {
                    std::fclose(fp);
                }
                return false;
            }
            const int64_t pos = ::_ftelli64(fp);
            if (pos < 0) {
                if (owns) {
                    std::fclose(fp);
                }
                return false;
            }
            out.fp_ = fp;
            out.size_ = static_cast<uint64_t>(pos);
            out.owns_fp_ = owns;
            return true;
        }

        std::FILE* fp_ = nullptr;
        uint64_t size_ = 0;
        bool owns_fp_ = false;
#else
        FileByteReader(FileByteReader&& other) noexcept
            : fd_(std::exchange(other.fd_, -1)),
              size_(std::exchange(other.size_, 0)),
              owns_fd_(std::exchange(other.owns_fd_, false)) {}

        FileByteReader& operator=(FileByteReader&& other) noexcept {
            if (this != &other) {
                close();
                fd_ = std::exchange(other.fd_, -1);
                size_ = std::exchange(other.size_, 0);
                owns_fd_ = std::exchange(other.owns_fd_, false);
            }
            return *this;
        }

        [[nodiscard]] static FileByteReader fromFd(const int fd, const uint64_t file_size,
                                                   const bool take_ownership = false) noexcept {
            FileByteReader reader;
            reader.fd_ = fd;
            reader.size_ = file_size;
            reader.owns_fd_ = take_ownership;
            return reader;
        }

        [[nodiscard]] static bool openPath(const char* path, FileByteReader& out) {
            out.close();
            if (path == nullptr || *path == '\0') {
                return false;
            }
            const int fd = ::open(path, O_RDONLY | O_CLOEXEC | O_NONBLOCK);
            if (fd < 0) {
                return false;
            }
            struct stat st {};
            if (::fstat(fd, &st) != 0 || !S_ISREG(st.st_mode) || st.st_size < 0) {
                ::close(fd);
                return false;
            }
            out.fd_ = fd;
            out.size_ = static_cast<uint64_t>(st.st_size);
            out.owns_fd_ = true;
            return true;
        }

        void close() noexcept {
            if (owns_fd_ && fd_ >= 0) {
                ::close(fd_);
            }
            fd_ = -1;
            size_ = 0;
            owns_fd_ = false;
        }

        [[nodiscard]] bool isOpen() const noexcept { return fd_ >= 0; }

        [[nodiscard]] bool size(uint64_t& out) override {
            if (fd_ < 0) {
                return false;
            }
            out = size_;
            return true;
        }

        [[nodiscard]] bool readAt(const uint64_t offset, void* dst, const size_t len) override {
            if (fd_ < 0) {
                return false;
            }
            uint64_t end = 0;
            if (!checkedAdd(offset, static_cast<uint64_t>(len), end) || end > size_) {
                return false;
            }
            if (len == 0) {
                return true;
            }
            if (dst == nullptr || end > static_cast<uint64_t>(std::numeric_limits<off_t>::max())) {
                return false;
            }
            auto* out_bytes = static_cast<uint8_t*>(dst);
            size_t total = 0;
            while (total < len) {
                const ssize_t got = ::pread(
                    fd_,
                    out_bytes + total,
                    len - total,
                    static_cast<off_t>(offset + total));
                if (got < 0) {
                    if (errno == EINTR) {
                        continue;
                    }
                    return false;
                }
                if (got == 0) {
                    return false;
                }
                total += static_cast<size_t>(got);
            }
            return true;
        }

    private:
        int fd_ = -1;
        uint64_t size_ = 0;
        bool owns_fd_ = false;
#endif
    };

} // namespace lfs::thumbnail
