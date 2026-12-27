/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "licht_preview.hpp"

#include "crc.hpp"
#include "limits.hpp"

#include <array>
#include <cstring>
#include <optional>

namespace lfs::thumbnail {

    namespace {

        constexpr std::array<uint8_t, 8> kSuperblockMagic = {
            0x89u, 'L', 'F', 'S', '\r', '\n', 0x1Au, '\n'};
        constexpr std::array<uint8_t, 8> kHeadMagic = {
            'L', 'F', 'S', 'H', 'E', 'A', 'D', '\0'};

        constexpr size_t kSuperblockBytes = 256u;
        constexpr uint64_t kHeadSlotOffsets[2] = {4096ull, 8192ull};
        constexpr uint32_t kHeadSlotBytes = 4096u;
        constexpr uint64_t kChunkAlignment = 64ull;
        constexpr uint64_t kCommitRecordBytes = 256ull;
        constexpr uint64_t kAppendRegionOffset = 65536ull;
        constexpr uint64_t kMinPreviewOffset = kAppendRegionOffset + kChunkAlignment;
        constexpr uint32_t kPreviewFormatPng = 1u;

        void setError(std::string* out_error, const char* msg) {
            if (out_error != nullptr) {
                *out_error = msg;
            }
        }

        uint16_t readU16Le(const uint8_t* p) noexcept {
            return static_cast<uint16_t>(p[0]) |
                   (static_cast<uint16_t>(p[1]) << 8);
        }

        uint32_t readU32Le(const uint8_t* p) noexcept {
            return static_cast<uint32_t>(p[0]) |
                   (static_cast<uint32_t>(p[1]) << 8) |
                   (static_cast<uint32_t>(p[2]) << 16) |
                   (static_cast<uint32_t>(p[3]) << 24);
        }

        uint64_t readU64Le(const uint8_t* p) noexcept {
            return static_cast<uint64_t>(readU32Le(p)) |
                   (static_cast<uint64_t>(readU32Le(p + 4)) << 32);
        }

        bool isAllZero(const uint8_t* p, const size_t len) noexcept {
            for (size_t i = 0; i < len; ++i) {
                if (p[i] != 0) {
                    return false;
                }
            }
            return true;
        }

        struct ParsedHeadSlot {
            uint64_t sequence = 0;
            uint64_t generation = 0;
            std::array<uint8_t, 16> commit_uuid{};
            uint64_t commit_offset = 0;
            uint64_t committed_end = 0;
            uint32_t commit_crc_echo = 0;
            uint64_t preview_offset = 0;
            uint32_t preview_bytes = 0;
            uint32_t preview_format = 0;
        };

        std::optional<ParsedHeadSlot> parseHeadSlot(const uint8_t* raw,
                                                    const uint32_t expected_slot,
                                                    const uint8_t* expected_ids_32,
                                                    const uint64_t file_size) noexcept {
            if (std::memcmp(raw, kHeadMagic.data(), kHeadMagic.size()) != 0) {
                return std::nullopt;
            }
            const uint32_t stored_crc = readU32Le(raw + 4092);
            if (crc32c(raw, 4092) != stored_crc) {
                return std::nullopt;
            }

            const uint32_t slot_id = readU32Le(raw + 8);
            const uint32_t head_bytes = readU32Le(raw + 12);
            const uint64_t sequence = readU64Le(raw + 16);
            const uint64_t generation = readU64Le(raw + 24);

            if (slot_id != expected_slot || head_bytes != kHeadSlotBytes) {
                return std::nullopt;
            }
            if (sequence < 1 || generation < 1) {
                return std::nullopt;
            }
            if (std::memcmp(raw + 32, expected_ids_32, 32) != 0) {
                return std::nullopt;
            }
            if (isAllZero(raw + 64, 16)) {
                return std::nullopt;
            }

            const uint64_t commit_offset = readU64Le(raw + 80);
            const uint64_t commit_bytes = readU64Le(raw + 88);
            const uint64_t committed_end = readU64Le(raw + 96);
            const uint32_t commit_crc_echo = readU32Le(raw + 104);
            const uint32_t flags = readU32Le(raw + 108);
            const uint64_t preview_offset = readU64Le(raw + 112);
            const uint32_t preview_bytes = readU32Le(raw + 120);
            const uint32_t preview_format = readU32Le(raw + 124);

            if (commit_offset < kAppendRegionOffset || (commit_offset % kChunkAlignment) != 0) {
                return std::nullopt;
            }
            if (commit_bytes != kCommitRecordBytes) {
                return std::nullopt;
            }

            uint64_t expected_committed_end = 0;
            if (!checkedAdd(commit_offset, kCommitRecordBytes, expected_committed_end)) {
                return std::nullopt;
            }
            if (committed_end != expected_committed_end || committed_end > file_size) {
                return std::nullopt;
            }
            if (flags != 0) {
                return std::nullopt;
            }
            if (!isAllZero(raw + 128, 4092 - 128)) {
                return std::nullopt;
            }

            if (preview_offset == 0) {
                if (preview_bytes != 0 || preview_format != 0) {
                    return std::nullopt;
                }
            } else {
                if (preview_format != kPreviewFormatPng ||
                    preview_offset < kMinPreviewOffset ||
                    (preview_offset % kChunkAlignment) != 0 ||
                    preview_bytes < 1 ||
                    static_cast<uint64_t>(preview_bytes) > kMaxLichtPreviewBytes) {
                    return std::nullopt;
                }
                uint64_t preview_end = 0;
                if (!checkedAdd(preview_offset, static_cast<uint64_t>(preview_bytes), preview_end) ||
                    preview_end > committed_end) {
                    return std::nullopt;
                }
            }

            ParsedHeadSlot parsed{};
            parsed.sequence = sequence;
            parsed.generation = generation;
            std::memcpy(parsed.commit_uuid.data(), raw + 64, 16);
            parsed.commit_offset = commit_offset;
            parsed.committed_end = committed_end;
            parsed.commit_crc_echo = commit_crc_echo;
            parsed.preview_offset = preview_offset;
            parsed.preview_bytes = preview_bytes;
            parsed.preview_format = preview_format;
            return parsed;
        }

        bool headsMatchAuthority(const ParsedHeadSlot& a, const ParsedHeadSlot& b) noexcept {
            return a.generation == b.generation &&
                   a.commit_uuid == b.commit_uuid &&
                   a.commit_offset == b.commit_offset &&
                   a.committed_end == b.committed_end &&
                   a.commit_crc_echo == b.commit_crc_echo &&
                   a.preview_offset == b.preview_offset &&
                   a.preview_bytes == b.preview_bytes &&
                   a.preview_format == b.preview_format;
        }

    } // namespace

    LichtPreviewStatus locateLichtPreview(ByteReader& reader, LichtPreviewSpan& out_span) {
        return locateLichtPreview(reader, out_span, nullptr);
    }

    LichtPreviewStatus locateLichtPreview(ByteReader& reader, LichtPreviewSpan& out_span,
                                          std::string* out_error) {
        out_span = {};
        if (out_error != nullptr) {
            out_error->clear();
        }

        uint64_t file_size = 0;
        if (!reader.size(file_size)) {
            setError(out_error, "failed to query file size");
            return LichtPreviewStatus::IoError;
        }
        if (file_size < kSuperblockBytes) {
            setError(out_error, "the file is truncated");
            return LichtPreviewStatus::InvalidFormat;
        }

        std::array<uint8_t, kSuperblockBytes> superblock{};
        if (!reader.readAt(0, superblock.data(), superblock.size())) {
            setError(out_error, "failed to read superblock");
            return LichtPreviewStatus::IoError;
        }

        if (std::memcmp(superblock.data(), kSuperblockMagic.data(), kSuperblockMagic.size()) != 0 ||
            crc32c(superblock.data(), 252) != readU32Le(superblock.data() + 252)) {
            setError(out_error, "not a .licht project");
            return LichtPreviewStatus::InvalidFormat;
        }
        if (readU16Le(superblock.data() + 8) != 1u) {
            setError(out_error, "unsupported .licht format version");
            return LichtPreviewStatus::InvalidFormat;
        }

        const uint64_t min_heads_end = kHeadSlotOffsets[1] + kHeadSlotBytes;
        if (file_size < min_heads_end) {
            setError(out_error, "the file is truncated");
            return LichtPreviewStatus::InvalidFormat;
        }

        std::array<uint8_t, kHeadSlotBytes> slot_buf{};
        std::optional<ParsedHeadSlot> heads[2];
        for (uint32_t slot = 0; slot < 2; ++slot) {
            if (!reader.readAt(kHeadSlotOffsets[slot], slot_buf.data(), slot_buf.size())) {
                setError(out_error, "failed to read head slot");
                return LichtPreviewStatus::IoError;
            }
            heads[slot] = parseHeadSlot(slot_buf.data(), slot, superblock.data() + 24, file_size);
        }

        std::optional<ParsedHeadSlot> selected;
        if (heads[0].has_value() && heads[1].has_value()) {
            if (heads[0]->sequence > heads[1]->sequence) {
                selected = heads[0];
            } else if (heads[1]->sequence > heads[0]->sequence) {
                selected = heads[1];
            } else {
                if (!headsMatchAuthority(*heads[0], *heads[1])) {
                    setError(out_error, "conflicting equal-sequence head slots");
                    return LichtPreviewStatus::InvalidFormat;
                }
                selected = heads[0];
            }
        } else if (heads[0].has_value()) {
            selected = heads[0];
        } else if (heads[1].has_value()) {
            selected = heads[1];
        } else {
            setError(out_error, "no valid head slot");
            return LichtPreviewStatus::InvalidFormat;
        }

        if (selected->preview_offset == 0) {
            setError(out_error, "the project has no preview");
            return LichtPreviewStatus::NoPreview;
        }

        out_span.offset = selected->preview_offset;
        out_span.size = static_cast<uint64_t>(selected->preview_bytes);
        return LichtPreviewStatus::Ok;
    }

    LichtPreviewStatus readLichtPreviewBytes(ByteReader& reader, std::vector<uint8_t>& out_png) {
        return readLichtPreviewBytes(reader, out_png, nullptr);
    }

    LichtPreviewStatus readLichtPreviewBytes(ByteReader& reader, std::vector<uint8_t>& out_png,
                                             std::string* out_error) {
        out_png.clear();
        LichtPreviewSpan span{};
        const LichtPreviewStatus status = locateLichtPreview(reader, span, out_error);
        if (status != LichtPreviewStatus::Ok) {
            return status;
        }
        if (span.size == 0 || span.size > kMaxLichtPreviewBytes) {
            setError(out_error, "the preview size is out of bounds");
            return LichtPreviewStatus::InvalidFormat;
        }
        out_png.resize(static_cast<size_t>(span.size));
        if (!reader.readAt(span.offset, out_png.data(), out_png.size())) {
            out_png.clear();
            setError(out_error, "failed to read preview bytes");
            return LichtPreviewStatus::IoError;
        }
        return LichtPreviewStatus::Ok;
    }

} // namespace lfs::thumbnail
