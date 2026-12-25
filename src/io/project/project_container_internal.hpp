/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include "core/error.hpp"

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <system_error>
#include <vector>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

namespace lfs::io::project {
    struct ChunkInfo;
    class ProjectReader;
} // namespace lfs::io::project

namespace lfs::io::project::detail {

    [[nodiscard]] lfs::Result<std::vector<std::byte>>
    decompress_framed_zstd_for_testing(
        const std::filesystem::path& path, std::uint64_t offset,
        std::span<const std::byte> stored, std::uint64_t expected_size,
        std::uint64_t maximum_decoded_size);

    // Runs verify_chunk's record-by-record check of a framed payload over
    // stored bytes held in memory.
    [[nodiscard]] lfs::Result<void>
    verify_framed_zstd_for_testing(
        const std::filesystem::path& path, std::uint64_t offset,
        std::span<const std::byte> stored, std::uint64_t expected_size);

    // Test-only materialize ceiling for payload-class chunks (TENSOR_PAYLOAD /
    // CKPT / PPIS / SFMO), which have none in production. nullopt removes it.
    void set_max_payload_materialized_bytes_for_testing(
        std::optional<std::uint64_t> maximum_decoded_size);

    // Largest size read_chunk materializes for `row`.
    [[nodiscard]] std::uint64_t
    max_materialized_bytes_for(const ChunkInfo& row) noexcept;

    // Largest size worth materializing for a caller that can stream `row`
    // instead; streaming larger payloads keeps peak memory down.
    [[nodiscard]] std::uint64_t
    preferred_materialized_bytes_for(const ChunkInfo& row) noexcept;

    // errno, or the Win32 error code on Windows.
    [[nodiscard]] bool native_disk_full(std::int64_t error) noexcept;
    // std::filesystem reports errno in the system or the generic category, depending on the library.
    [[nodiscard]] bool disk_full(const std::error_code& error) noexcept;

    [[nodiscard]] lfs::Error project_error(
        lfs::ErrorCode code, std::string user_message, std::string detail,
        const std::filesystem::path& path = {}, std::optional<std::uint64_t> offset = std::nullopt,
        std::string_view field = {}, std::optional<std::int64_t> native_code = std::nullopt,
        std::string_view native_name = {});

    [[nodiscard]] lfs::Result<std::uint64_t>
    checked_add(std::uint64_t lhs, std::uint64_t rhs, const std::filesystem::path& path,
                std::uint64_t field_offset, std::string_view field);

    [[nodiscard]] lfs::Result<std::uint64_t>
    checked_multiply(std::uint64_t lhs, std::uint64_t rhs, const std::filesystem::path& path,
                     std::uint64_t field_offset, std::string_view field);

    // Normalizes a canonical persisted VIEW v1 (JSON schema version 1) payload
    // whose render_settings.environment_mode is legacy 2 (Skysphere) into
    // environment_mode = 0 + environment_mode_skysphere = true for v0.5.4
    // compatibility. Returns std::nullopt for non-canonical rows, non-JSON
    // payloads, other schema versions, or non-mode-2 chapters.
    [[nodiscard]] lfs::Result<std::optional<std::vector<std::byte>>>
    normalize_legacy_view_v1_payload(const ProjectReader& source,
                                     const ChunkInfo& row,
                                     const std::filesystem::path& error_path,
                                     std::string_view error_field);

    class NativeFile {
    public:
        NativeFile(const NativeFile&) = delete;
        NativeFile& operator=(const NativeFile&) = delete;
        NativeFile(NativeFile&&) = delete;
        NativeFile& operator=(NativeFile&&) = delete;
        ~NativeFile();

        [[nodiscard]] static lfs::Result<std::shared_ptr<NativeFile>>
        open_read(const std::filesystem::path& path);
        [[nodiscard]] static lfs::Result<std::shared_ptr<NativeFile>>
        open_read_write(const std::filesystem::path& path);
        [[nodiscard]] static lfs::Result<std::shared_ptr<NativeFile>>
        create_new(const std::filesystem::path& path);

        [[nodiscard]] lfs::Result<bool> same_file(const NativeFile& other) const;
        [[nodiscard]] lfs::Result<std::uint64_t> size() const;
        [[nodiscard]] lfs::Result<void>
        read_exact(std::uint64_t offset, std::span<std::byte> destination) const;
        [[nodiscard]] lfs::Result<void>
        write_exact(std::uint64_t offset, std::span<const std::byte> source);
        // Head publication uses exactly one positional OS write. EINTR may be
        // retried; a short write is returned as failure and the slot CRC makes
        // the incomplete publication invalid.
        [[nodiscard]] lfs::Result<void>
        write_single(std::uint64_t offset, std::span<const std::byte> source);
        [[nodiscard]] lfs::Result<void> truncate(std::uint64_t size);
        [[nodiscard]] lfs::Result<void> sync_data();
        [[nodiscard]] lfs::Result<void> sync_all();

        [[nodiscard]] const std::filesystem::path& path() const noexcept { return path_; }

#ifdef _WIN32
        [[nodiscard]] HANDLE native_handle() const noexcept { return handle_; }
#else
        [[nodiscard]] int native_handle() const noexcept { return fd_; }
#endif

    private:
#ifdef _WIN32
        NativeFile(std::filesystem::path path, HANDLE handle);
        HANDLE handle_ = INVALID_HANDLE_VALUE;
#else
        NativeFile(std::filesystem::path path, int fd);
        int fd_ = -1;
#endif
        std::filesystem::path path_;
    };

    struct ProjectPathIdentity {
        std::filesystem::path path;
        std::filesystem::path canonical_path;
        std::optional<std::vector<std::byte>> superblock;

        [[nodiscard]] static lfs::Result<ProjectPathIdentity> capture(const std::filesystem::path& path);
        [[nodiscard]] lfs::Result<void> validate() const;
    };

    [[nodiscard]] lfs::Result<void> validate_project_operation_identity();
    [[nodiscard]] const ProjectPathIdentity* active_operation_identity() noexcept;
    const ProjectPathIdentity* set_active_operation_identity(const ProjectPathIdentity* identity) noexcept;

    class WriterLock {
    public:
        WriterLock(const WriterLock&) = delete;
        WriterLock& operator=(const WriterLock&) = delete;
        WriterLock(WriterLock&& other) noexcept;
        WriterLock& operator=(WriterLock&& other) noexcept;
        ~WriterLock() noexcept;

        [[nodiscard]] static lfs::Result<WriterLock>
        acquire(const std::filesystem::path& project_path);
        // A nonzero wait retries a denied lock until the deadline so an
        // in-process writer holding the master can drain.
        [[nodiscard]] static lfs::Result<WriterLock>
        acquire(const std::filesystem::path& project_path,
                std::chrono::milliseconds wait);
        [[nodiscard]] const std::filesystem::path& path() const noexcept { return path_; }

    private:
#ifdef _WIN32
        WriterLock(std::filesystem::path path, HANDLE handle);
        HANDLE handle_ = INVALID_HANDLE_VALUE;
        OVERLAPPED operation_{};
#else
        WriterLock(std::filesystem::path path, int fd);
        int fd_ = -1;
#endif
        std::filesystem::path path_;
    };

#ifndef _WIN32
    // True when `fd` still names `lock_path`. False if the path is missing or
    // a different inode. fstat failure is an error, never a match.
    [[nodiscard]] lfs::Result<bool>
    writer_lock_fd_matches_path(int fd, const std::filesystem::path& lock_path);
#endif

    struct AtomicReplaceState {
        std::optional<std::filesystem::path> backup_path;
    };

    // Preserve existing artifact names when valid; hash only filenames whose
    // suffix would exceed a 255-unit native filesystem component. Never truncate UTF-8.
    [[nodiscard]] std::filesystem::path project_artifact_path(
        const std::filesystem::path& source, std::string_view suffix);
    [[nodiscard]] std::filesystem::path project_lock_path(const std::filesystem::path& source);
    // Shared collision-safe rename logic; the public entry supplies the timestamp suffix.
    [[nodiscard]] lfs::Result<std::filesystem::path> quarantine_project_artifact_with_suffix(
        const std::filesystem::path& source, const std::string& suffix);

    // Stable short stem for long names; recovery uses the same key to associate
    // artifacts without treating a truncated filename as a different master.
    [[nodiscard]] std::filesystem::path temporary_project_stem(const std::filesystem::path& destination);

    [[nodiscard]] std::filesystem::path
    make_sibling_temp_path(const std::filesystem::path& destination, std::string_view tag);
    [[nodiscard]] lfs::Result<void>
    ensure_parent_directory(const std::filesystem::path& path);
    [[nodiscard]] lfs::Result<void>
    preflight_disk_space(const std::filesystem::path& path, std::uint64_t required_bytes);
    [[nodiscard]] lfs::Result<void>
    sync_parent_directory(const std::filesystem::path& path);
#ifndef _WIN32
    // A single replacing rename preserves the destination across process termination.
    [[nodiscard]] lfs::Result<AtomicReplaceState>
    replace_without_backup(const std::filesystem::path& replacement,
                           const std::filesystem::path& destination);
#endif
    [[nodiscard]] lfs::Result<AtomicReplaceState>
    atomic_replace(const std::filesystem::path& replacement,
                   const std::filesystem::path& destination);
    [[nodiscard]] lfs::Result<void>
    finish_atomic_replace(const AtomicReplaceState& state,
                          const std::filesystem::path& destination);
    [[nodiscard]] lfs::Result<void>
    rollback_atomic_replace(const AtomicReplaceState& state,
                            const std::filesystem::path& destination);

    [[nodiscard]] std::uint64_t unix_time_ns() noexcept;

} // namespace lfs::io::project::detail
