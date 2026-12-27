/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <vector>

namespace lfs::thumbnail {

    // Tier 1 (.licht + PNG) limits.
    inline constexpr uint64_t kMaxLichtPreviewBytes = 16ull * 1024ull * 1024ull;
    inline constexpr uint32_t kMaxPngSide = 32768u;
    inline constexpr uint64_t kMaxPngSourcePixels = 32ull * 1024ull * 1024ull;
    inline constexpr uint32_t kMaxPngChunks = 4096u;
    inline constexpr uint32_t kDefaultOutputSide = 512u;
    inline constexpr uint32_t kMaxOutputSide = 1024u;
    inline constexpr uint32_t kMinOutputSide = 16u;
    inline constexpr size_t kLinuxMaxLiveAllocBytes = 96u * 1024u * 1024u;
    inline constexpr size_t kLinuxMaxSingleAllocBytes = 64u * 1024u * 1024u;

    // Tier 2 (3DGS .ply + .compressed.ply) limits.
    inline constexpr size_t kMaxPlyHeaderBytes = 64u * 1024u;
    inline constexpr size_t kMaxPlyHeaderLineBytes = 4096u;
    inline constexpr size_t kMaxPlyElements = 16u;
    inline constexpr size_t kMaxPlyPropertiesPerElement = 256u;
    inline constexpr size_t kMaxPlyVertexStrideBytes = 4096u;
    inline constexpr uint64_t kMaxPlyCandidateVertices = 2'000'000ull;
    inline constexpr uint32_t kMaxPlyRetainedSplats = 131'072u;
    inline constexpr uint32_t kMaxPlyBoundsSamples = 16'384u;
    inline constexpr size_t kPlyStreamBufferBytes = 1024u * 1024u;
    inline constexpr size_t kPlyMaxWorkingMemoryBytes = 96u * 1024u * 1024u;
    inline constexpr uint32_t kPlyDefaultDeadlineMs = 3000u;
    inline constexpr uint32_t kPlyCompressedChunkVertices = 256u;

    [[nodiscard]] constexpr bool checkedAdd(const uint64_t a, const uint64_t b, uint64_t& out) noexcept {
        if (b > std::numeric_limits<uint64_t>::max() - a) {
            return false;
        }
        out = a + b;
        return true;
    }

    [[nodiscard]] constexpr bool checkedMul(const uint64_t a, const uint64_t b, uint64_t& out) noexcept {
        if (a != 0 && b > std::numeric_limits<uint64_t>::max() / a) {
            return false;
        }
        out = a * b;
        return true;
    }

    // Monotonic cooperative deadline checked across reading, sampling, projection,
    // sorting, and rasterization.
    class Deadline {
    public:
        using Clock = std::chrono::steady_clock;

        explicit Deadline(const uint32_t budget_ms = kPlyDefaultDeadlineMs) noexcept
            : expires_at_(Clock::now() + std::chrono::milliseconds(budget_ms)),
              immediate_expire_(budget_ms == 0u) {}

        [[nodiscard]] bool expired() const noexcept {
            if (immediate_expire_) {
                return true;
            }
            return Clock::now() >= expires_at_;
        }

    private:
        Clock::time_point expires_at_;
        bool immediate_expire_ = false;
    };

    // Strict live working-memory budget tracker. Always declare ScopedMemoryCharge
    // BEFORE the corresponding container so C++ reverse destruction frees storage
    // before releasing its budget charge.
    class MemoryBudget {
    public:
        explicit MemoryBudget(const size_t max_bytes = kPlyMaxWorkingMemoryBytes) noexcept
            : max_bytes_(max_bytes) {}

        [[nodiscard]] bool reserve(const size_t bytes) noexcept {
            if (bytes == 0u) {
                return true;
            }
            if (bytes > max_bytes_ || live_bytes_ > max_bytes_ - bytes) {
                exceeded_ = true;
                return false;
            }
            live_bytes_ += bytes;
            peak_bytes_ = std::max(peak_bytes_, live_bytes_);
            return true;
        }

        void release(const size_t bytes) noexcept {
            live_bytes_ = (live_bytes_ >= bytes) ? (live_bytes_ - bytes) : 0u;
        }

        [[nodiscard]] size_t maxBytes() const noexcept { return max_bytes_; }
        [[nodiscard]] size_t liveBytes() const noexcept { return live_bytes_; }
        [[nodiscard]] size_t peakBytes() const noexcept { return peak_bytes_; }
        [[nodiscard]] bool exceeded() const noexcept { return exceeded_; }

    private:
        size_t max_bytes_ = kPlyMaxWorkingMemoryBytes;
        size_t live_bytes_ = 0u;
        size_t peak_bytes_ = 0u;
        bool exceeded_ = false;
    };

    class ScopedMemoryCharge {
    public:
        ScopedMemoryCharge() = default;

        ~ScopedMemoryCharge() noexcept {
            release();
        }

        ScopedMemoryCharge(const ScopedMemoryCharge&) = delete;
        ScopedMemoryCharge& operator=(const ScopedMemoryCharge&) = delete;

        [[nodiscard]] bool acquire(MemoryBudget& budget, const size_t bytes) noexcept {
            release();
            if (bytes == 0u) {
                return true;
            }
            if (!budget.reserve(bytes)) {
                return false;
            }
            budget_ = &budget;
            bytes_ = bytes;
            return true;
        }

        void release() noexcept {
            if (budget_ != nullptr && bytes_ > 0u) {
                budget_->release(bytes_);
            }
            budget_ = nullptr;
            bytes_ = 0u;
        }

    private:
        MemoryBudget* budget_ = nullptr;
        size_t bytes_ = 0u;
    };

    template <typename T>
    void releaseVectorWithCharge(std::vector<T>& vec, ScopedMemoryCharge& charge) noexcept {
        std::vector<T>().swap(vec);
        charge.release();
    }

} // namespace lfs::thumbnail
