/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include "../core/limits.hpp"
#include "../core/stream.hpp"

#ifdef _WIN32

#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <objidl.h>
#include <windows.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>

namespace lfs::thumbnail {

    template <typename T>
    class ComPtr {
    public:
        constexpr ComPtr() noexcept = default;

        ~ComPtr() noexcept {
            reset();
        }

        ComPtr(const ComPtr&) = delete;
        ComPtr& operator=(const ComPtr&) = delete;

        ComPtr(ComPtr&& other) noexcept : ptr_(other.ptr_) {
            other.ptr_ = nullptr;
        }

        ComPtr& operator=(ComPtr&& other) noexcept {
            if (this != &other) {
                reset();
                ptr_ = other.ptr_;
                other.ptr_ = nullptr;
            }
            return *this;
        }

        void reset() noexcept {
            if (ptr_ != nullptr) {
                ptr_->Release();
                ptr_ = nullptr;
            }
        }

        void attach(T* raw) noexcept {
            if (ptr_ != raw) {
                reset();
                ptr_ = raw;
            }
        }

        void copyFrom(T* raw) noexcept {
            if (ptr_ != raw) {
                if (raw != nullptr) {
                    raw->AddRef();
                }
                reset();
                ptr_ = raw;
            }
        }

        [[nodiscard]] T* detach() noexcept {
            T* const raw = ptr_;
            ptr_ = nullptr;
            return raw;
        }

        [[nodiscard]] T** put() noexcept {
            reset();
            return &ptr_;
        }

        [[nodiscard]] void** putVoid() noexcept {
            reset();
            return reinterpret_cast<void**>(&ptr_);
        }

        [[nodiscard]] T* get() const noexcept { return ptr_; }
        [[nodiscard]] T* operator->() const noexcept { return ptr_; }
        [[nodiscard]] explicit operator bool() const noexcept { return ptr_ != nullptr; }

    private:
        T* ptr_ = nullptr;
    };

    class IStreamByteReader final : public ByteReader {
    public:
        explicit IStreamByteReader(IStream* stream, const Deadline* deadline = nullptr) noexcept
            : deadline_(deadline) {
            stream_.copyFrom(stream);
        }

        ~IStreamByteReader() noexcept override = default;

        IStreamByteReader(const IStreamByteReader&) = delete;
        IStreamByteReader& operator=(const IStreamByteReader&) = delete;

        [[nodiscard]] bool timedOut() const noexcept { return timed_out_; }

        bool size(uint64_t& out) noexcept override {
            out = 0;
            if (!stream_) {
                return false;
            }
            if (deadline_ != nullptr && deadline_->expired()) {
                timed_out_ = true;
                return false;
            }

            constexpr uint64_t kMaxSignedPos =
                static_cast<uint64_t>(std::numeric_limits<LONGLONG>::max());

            STATSTG stat{};
            if (SUCCEEDED(stream_->Stat(&stat, STATFLAG_NONAME))) {
                if (deadline_ != nullptr && deadline_->expired()) {
                    timed_out_ = true;
                    return false;
                }
                if (stat.cbSize.QuadPart > kMaxSignedPos) {
                    return false;
                }
                out = stat.cbSize.QuadPart;
                return true;
            }

            if (deadline_ != nullptr && deadline_->expired()) {
                timed_out_ = true;
                return false;
            }
            LARGE_INTEGER zero{};
            ULARGE_INTEGER end_pos{};
            if (FAILED(stream_->Seek(zero, STREAM_SEEK_END, &end_pos))) {
                return false;
            }
            if (deadline_ != nullptr && deadline_->expired()) {
                timed_out_ = true;
                return false;
            }
            if (end_pos.QuadPart > kMaxSignedPos) {
                return false;
            }
            out = end_pos.QuadPart;
            return true;
        }

        bool readAt(const uint64_t offset, void* dst, const size_t len) noexcept override {
            if (!stream_) {
                return false;
            }
            if (deadline_ != nullptr && deadline_->expired()) {
                timed_out_ = true;
                return false;
            }

            constexpr uint64_t kMaxSignedPos =
                static_cast<uint64_t>(std::numeric_limits<LONGLONG>::max());

            if (offset > kMaxSignedPos) {
                return false;
            }

            if (len == 0) {
                uint64_t stream_size = 0;
                return size(stream_size) && offset <= stream_size;
            }

            if (dst == nullptr) {
                return false;
            }

            const uint64_t len64 = static_cast<uint64_t>(len);
            if (len64 > kMaxSignedPos || len64 > kMaxSignedPos - offset) {
                return false;
            }

            LARGE_INTEGER seek_pos{};
            seek_pos.QuadPart = static_cast<LONGLONG>(offset);
            ULARGE_INTEGER actual_pos{};
            actual_pos.QuadPart = ~offset;
            if (FAILED(stream_->Seek(seek_pos, STREAM_SEEK_SET, &actual_pos))) {
                return false;
            }
            if (actual_pos.QuadPart != offset) {
                return false;
            }

            // Read in bounded chunks so 64-bit lengths never truncate to ULONG,
            // short/partial reads from COM stream proxies complete cleanly, and
            // cooperative deadlines are checked across partial reads.
            constexpr size_t kMaxReadChunk = 1u * 1024u * 1024u;
            auto* out_bytes = static_cast<uint8_t*>(dst);
            size_t total_read = 0;
            while (total_read < len) {
                if (deadline_ != nullptr && deadline_->expired()) {
                    timed_out_ = true;
                    return false;
                }
                const ULONG chunk = static_cast<ULONG>(
                    std::min<size_t>(len - total_read, kMaxReadChunk));
                ULONG bytes_read = 0;
                const HRESULT hr = stream_->Read(out_bytes + total_read, chunk, &bytes_read);
                if (FAILED(hr) || bytes_read == 0 || bytes_read > chunk) {
                    return false;
                }
                total_read += static_cast<size_t>(bytes_read);
            }
            if (deadline_ != nullptr && deadline_->expired()) {
                timed_out_ = true;
                return false;
            }
            return true;
        }

    private:
        ComPtr<IStream> stream_;
        const Deadline* deadline_ = nullptr;
        bool timed_out_ = false;
    };

} // namespace lfs::thumbnail

#endif // _WIN32
