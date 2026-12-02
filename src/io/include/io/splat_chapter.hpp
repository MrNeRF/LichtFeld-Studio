/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later
 */

#pragma once

#include "core/error.hpp"
#include "core/export.hpp"
#include "core/splat_data.hpp"
#include "io/project_chapters.hpp"
#include "io/temporal_splat_payload.hpp"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <iosfwd>
#include <memory>
#include <optional>
#include <span>
#include <vector>

namespace lfs::io::project {

    struct CommitInfo;
    enum class SplatSourceKind : std::uint8_t {
        ImportedPly,
        ImportedSpz,
        ImportedSog, // reserved: SOG embed / bake-to-embedded (owner decision 2026-07-30)
        Generated,
        BakedRad, // reserved: SOG embed / bake-to-embedded (owner decision 2026-07-30)
        LiveRad,
    };

    struct LFS_IO_API HydratedSplatStream {
        std::unique_ptr<lfs::core::SplatData> splat;
        Hash128 content_xxh3_128;
    };

    struct LFS_IO_API HydratedTemporalSplat {
        std::unique_ptr<lfs::core::SplatData> canonical;
        TemporalSplatPlayback playback;
    };

    class AsyncSplatCapture;

    enum class SplatCaptureFallback {
        Synchronous,
        Defer,
    };

    class LFS_IO_API SplatChapterPayload {
    public:
        [[nodiscard]] static lfs::Result<SplatChapterPayload>
        from_lfsp(std::span<const std::byte> bytes);
        [[nodiscard]] static lfs::Result<SplatChapterPayload>
        from_lfsp(std::vector<std::byte>&& bytes, const CommitInfo* commit = nullptr);
        [[nodiscard]] static lfs::Result<SplatChapterPayload>
        capture(const lfs::core::SplatData& model, SplatSourceKind source_kind,
                bool is_training_model);

        [[nodiscard]] static lfs::Result<SplatChapterPayload>
        capture_temporal(const lfs::core::SplatData& model, const TemporalSplatPlayback& playback);

        [[nodiscard]] bool is_temporal() const noexcept;
        [[nodiscard]] bool has_playback_timeline() const noexcept;
        [[nodiscard]] bool has_axial_quartic_motion() const noexcept;
        [[nodiscard]] bool has_embedded_audio() const noexcept;
        [[nodiscard]] bool has_fractional_boundaries() const noexcept;
        [[nodiscard]] lfs::Result<HydratedTemporalSplat>
        hydrate_temporal(lfs::core::SplatTensorAllocator tensor_allocator = {}) const;

        // Enqueue a device-only snapshot on a dedicated stream. Before returning,
        // order later source-stream writes after the snapshot without a host wait.
        // A null pointer requests synchronous capture() when device capture is
        // unavailable. Defer reports ResourceExhausted with RetryableWithBackoff
        // instead of requesting a synchronous CUDA capture when allocation
        // headroom is unavailable.
        [[nodiscard]] static lfs::Result<std::unique_ptr<AsyncSplatCapture>>
        start_async_capture(const lfs::core::SplatData& model,
                            SplatSourceKind source_kind,
                            bool is_training_model,
                            SplatCaptureFallback fallback = SplatCaptureFallback::Synchronous);

        [[nodiscard]] std::span<const std::byte> bytes() const noexcept {
            return bytes_;
        }
        [[nodiscard]] std::uint32_t lfsp_version() const noexcept {
            return lfsp_version_;
        }
        [[nodiscard]] lfs::Result<std::unique_ptr<lfs::core::SplatData>>
        hydrate(lfs::core::SplatTensorAllocator tensor_allocator = {}, bool enable_playback = false) const;

        // Parse and hydrate an LFSP v2 raw splat from a seekable logical-payload
        // stream without materializing the full payload. The returned hash is
        // XXH3-128 of the entire logical payload in order.
        [[nodiscard]] static lfs::Result<HydratedSplatStream>
        hydrate_lfsp_stream(
            std::istream& stream, std::uint64_t size,
            lfs::core::SplatTensorAllocator allocator = {},
            std::function<void(std::size_t, std::size_t)> progress = {},
            bool enable_playback = false);

        [[nodiscard]] static bool must_reference_external(
            SplatSourceKind source_kind) noexcept;

    private:
        [[nodiscard]] static lfs::Result<SplatChapterPayload>
        capture_canonical(const lfs::core::SplatData& model, SplatSourceKind source_kind, bool is_training_model);

        std::vector<std::byte> bytes_;
        std::uint32_t lfsp_version_ = 0;
    };

    class LFS_IO_API AsyncSplatCapture {
    public:
        AsyncSplatCapture(AsyncSplatCapture&&) noexcept;
        AsyncSplatCapture& operator=(AsyncSplatCapture&&) noexcept;
        AsyncSplatCapture(const AsyncSplatCapture&) = delete;
        AsyncSplatCapture& operator=(const AsyncSplatCapture&) = delete;
        ~AsyncSplatCapture();

        [[nodiscard]] lfs::Result<SplatChapterPayload> complete();

    private:
        friend class SplatChapterPayload;
        struct Impl;
        explicit AsyncSplatCapture(std::unique_ptr<Impl> impl);
        std::unique_ptr<Impl> impl_;
    };

    namespace detail {
        // Test-only override of the stream-hydrate window. nullopt restores 16 MiB.
        LFS_IO_API void set_splat_stream_window_bytes_for_testing(
            std::optional<std::size_t> window_bytes);
        LFS_IO_API void set_splat_capture_no_headroom_for_testing(
            std::optional<bool> forced);
        // Runs on the calling thread before snapshot copies are enqueued.
        LFS_IO_API void set_splat_capture_stream_hook_for_testing(
            std::function<void(cudaStream_t)> hook);
        LFS_IO_API void set_splat_capture_stream_creation_failure_for_testing(
            std::optional<bool> forced);
    } // namespace detail

} // namespace lfs::io::project
