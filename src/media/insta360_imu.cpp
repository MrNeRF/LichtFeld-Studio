// SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
// SPDX-License-Identifier: GPL-3.0-or-later
#include "media/media_probe_ffmpeg.hpp"
#include "media/protobuf_wire.hpp"
extern "C" {
#include <libavformat/avformat.h>
#include <libavutil/intreadwrite.h>
}
#include <algorithm>
#include <array>
#include <bit>
#include <cerrno>
#include <cmath>
#include <optional>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>

namespace lfs::media::detail {
    namespace {
        constexpr std::string_view magic = "8db42d694ccc418790edff439fe026bf";
        constexpr int footer_size = 72;
        constexpr int header_size = 6;
        constexpr int compact_size = 20;
        constexpr int scaled_size = 56;
        constexpr int index_entry_size = 10;
        constexpr int index_slot_count = 256;
        constexpr std::size_t trailer_record_limit = 4096;
        constexpr std::size_t layout_metadata_limit = 1024 * 1024;
        // Allow a 90-minute segment at 1 kHz, plus room for rate variation.
        constexpr std::size_t sample_limit = 6'000'000;

        Error trailerError(ErrorCode code, std::string message) {
            return make_error({.code = code, .domain = ErrorDomain::IO, .detail = std::move(message), .detection = LFS_SOURCE_SITE_CURRENT()});
        }

        int readAt(AVIOContext* input, std::int64_t offset, std::uint8_t* data, int size) {
            const auto position = avio_seek(input, offset, SEEK_SET);
            if (position != offset)
                return position < 0 ? static_cast<int>(position) : AVERROR(EIO);
            const int count = avio_read(input, data, size);
            if (count == size)
                return 0;
            if (count < 0 && count != AVERROR_EOF)
                return count;
            return input->error < 0 ? input->error : AVERROR_INVALIDDATA;
        }
    } // namespace

    Result<Insta360Samples> collectInsta360Imu(AVFormatContext* context) {
        auto* input = context->pb;
        if (!input || !(input->seekable & AVIO_SEEKABLE_NORMAL))
            return trailerError(ErrorCode::Unsupported, "Insta360 IMU requires a seekable input");
        const auto interrupted = [&] {
            const auto& interrupt = context->interrupt_callback;
            return interrupt.callback && interrupt.callback(interrupt.opaque);
        };
        const auto size = avio_size(input);
        if (size < 0)
            return probeFailure(static_cast<int>(size), "Determine Insta360 input size", interrupted());
        if (size < footer_size)
            return trailerError(ErrorCode::Unsupported, "Insta360 trailer is absent");

        std::array<std::uint8_t, footer_size> footer;
        int status = readAt(input, size - footer_size, footer.data(), footer_size);
        if (status < 0)
            return probeFailure(status, "Read Insta360 trailer footer", interrupted());
        if (!std::equal(magic.begin(), magic.end(), footer.begin() + 40))
            return trailerError(ErrorCode::Unsupported, "Insta360 trailer is absent");
        const auto version = AV_RL32(footer.data() + 36);
        if (version != 3)
            return trailerError(ErrorCode::Unsupported, "Unsupported Insta360 trailer version (version=" + std::to_string(version) + ", supported=3)");
        const auto length = AV_RL32(footer.data() + 32);
        if (length < footer_size || length > size)
            return trailerError(ErrorCode::DataLoss, "Invalid Insta360 trailer length (declared_bytes=" + std::to_string(length) + ", file_bytes=" + std::to_string(size) + ", footer_bytes=" + std::to_string(footer_size) + ")");

        const auto start = size - length;
        auto end = size - footer_size;
        std::int64_t imu_offset = -1;
        std::uint32_t imu_length = 0;
        std::int64_t metadata_offset = -1;
        std::uint32_t metadata_length = 0;
        const auto remember = [&](std::uint8_t id, std::int64_t offset, std::uint32_t length) -> std::optional<Error> {
            if (id == 3) {
                if (imu_offset >= 0)
                    return trailerError(ErrorCode::DataLoss, "Multiple Insta360 IMU records");
                imu_offset = offset;
                imu_length = length;
            } else if (id == 1) {
                if (metadata_offset >= 0)
                    return trailerError(ErrorCode::DataLoss, "Multiple Insta360 metadata records");
                metadata_offset = offset;
                metadata_length = length;
            }
            return {};
        };

        std::size_t records = 0;
        while (end != start) {
            if (interrupted())
                return probeFailure(AVERROR_EXIT, "Scan Insta360 trailer", true);
            if (++records > trailer_record_limit)
                return trailerError(ErrorCode::ResourceExhausted, "Insta360 trailer record budget exceeded (records=" + std::to_string(records) + ", limit=" + std::to_string(trailer_record_limit) + ")");
            if (end - start < header_size)
                return trailerError(ErrorCode::DataLoss, "Incomplete Insta360 record header (remaining_bytes=" + std::to_string(end - start) + ", header_bytes=" + std::to_string(header_size) + ")");
            end -= header_size;
            std::array<std::uint8_t, header_size> header;
            status = readAt(input, end, header.data(), header_size);
            if (status < 0)
                return probeFailure(status, "Read Insta360 record header", interrupted());
            const auto payload_length = AV_RL32(header.data() + 2);
            if (payload_length > end - start)
                return trailerError(ErrorCode::DataLoss, "Insta360 record extends outside the trailer (declared_bytes=" + std::to_string(payload_length) + ", remaining_bytes=" + std::to_string(end - start) + ")");
            const auto tag = AV_RL16(header.data());
            end -= payload_length;
            if (records == 1 && tag == 0) {
                if (payload_length % index_entry_size != 0)
                    return trailerError(ErrorCode::DataLoss, "Invalid Insta360 trailer directory length (directory_bytes=" + std::to_string(payload_length) + ", entry_bytes=" + std::to_string(index_entry_size) + ")");
                const auto entries = payload_length / index_entry_size;
                if (entries > index_slot_count)
                    return trailerError(ErrorCode::Unsupported, "Unsupported Insta360 trailer directory layout (entries=" + std::to_string(entries) + ", limit=" + std::to_string(index_slot_count) + ")");

                // A1 directory offsets are relative to the start of the trailer.
                // Slot payloads need not have a sequential record footer.
                std::array<std::uint8_t, index_slot_count * index_entry_size> index;
                status = readAt(input, end, index.data(), static_cast<int>(payload_length));
                if (status < 0)
                    return probeFailure(status, "Read Insta360 trailer directory", interrupted());
                const auto data_length = end - start;
                std::vector<std::pair<std::uint32_t, std::uint32_t>> ranges;
                for (std::uint32_t slot = 0; slot < entries; ++slot) {
                    const auto* entry = index.data() + slot * index_entry_size;
                    const auto id = entry[0];
                    const auto format = entry[1];
                    const auto record_length = AV_RL32(entry + 2);
                    const auto offset = AV_RL32(entry + 6);
                    if (id == 0 && format == 0 && record_length == 0 && offset == 0)
                        continue;
                    if (slot == 0 || id != slot)
                        return trailerError(ErrorCode::Unsupported, "Unsupported Insta360 trailer directory layout (slot=" + std::to_string(slot) + ", id=" + std::to_string(id) + ", format=" + std::to_string(format) + ")");
                    if (record_length == 0 || offset > data_length || record_length > data_length - offset)
                        return trailerError(ErrorCode::DataLoss, "Invalid Insta360 directory record range (slot=" + std::to_string(slot) + ", offset=" + std::to_string(offset) + ", length=" + std::to_string(record_length) + ", payload_bytes=" + std::to_string(data_length) + ")");
                    ranges.emplace_back(offset, offset + record_length);
                    if ((id == 3 && format == 0) || (id == 1 && format == 1)) {
                        if (auto error = remember(id, start + offset, record_length))
                            return std::move(*error);
                    }
                }
                std::ranges::sort(ranges);
                for (std::size_t i = 1; i < ranges.size(); ++i) {
                    if (ranges[i].first < ranges[i - 1].second)
                        return trailerError(ErrorCode::DataLoss, "Overlapping Insta360 directory records (previous=[" + std::to_string(ranges[i - 1].first) + ", " + std::to_string(ranges[i - 1].second) + "), current=[" + std::to_string(ranges[i].first) + ", " + std::to_string(ranges[i].second) + "))");
                }
                break;
            }
            if (tag == 0x0300 || tag == 0x0101) {
                // Sequential headers put the ID in byte 1, while indexed entries put it in byte 0.
                if (auto error = remember(header[1], end, payload_length))
                    return std::move(*error);
            }
        }
        if (imu_offset < 0)
            return trailerError(ErrorCode::Unsupported, "Insta360 trailer has no IMU record");
        if (metadata_offset < 0 || metadata_length == 0)
            return trailerError(ErrorCode::Unsupported, "Insta360 IMU declaration is absent");
        if (metadata_length > layout_metadata_limit)
            return trailerError(ErrorCode::ResourceExhausted, "Insta360 metadata record budget exceeded (bytes=" + std::to_string(metadata_length) + ", limit=" + std::to_string(layout_metadata_limit) + ")");
        bool compact = false;
        {
            std::vector<std::uint8_t> metadata(metadata_length);
            status = readAt(input, metadata_offset, metadata.data(), static_cast<int>(metadata_length));
            if (status < 0)
                return probeFailure(status, "Read Insta360 IMU layout", interrupted());
            constexpr protobuf::Reader wire;
            constexpr std::uint32_t raw_gyro_field = 62;
            try {
                const auto raw = wire.last(metadata, raw_gyro_field);
                compact = raw && raw->uint();
                if (!compact) {
                    constexpr std::uint32_t camera_model_field = 2;
                    const auto model = wire.last(metadata, camera_model_field);
                    if (!model || !model->text("Insta360 ONE X2"))
                        return trailerError(ErrorCode::Unsupported, "Insta360 metadata does not declare a supported IMU layout");
                }
            } catch (const protobuf::WireFailure& error) {
                return trailerError(error.code, "Insta360: " + std::string(error.detail));
            }
        }
        const auto decodeSamples = [&]<typename Sample>() -> Result<Insta360Samples> {
            constexpr bool scaled = std::is_same_v<Sample, Insta360ScaledImuSample>;
            constexpr int sample_size = scaled ? scaled_size : compact_size;
            if (imu_length % sample_size != 0)
                return trailerError(ErrorCode::DataLoss, "Incomplete Insta360 IMU sample (record_bytes=" + std::to_string(imu_length) + ", sample_bytes=" + std::to_string(sample_size) + ")");
            const auto count = imu_length / sample_size;
            if (count > sample_limit)
                return trailerError(ErrorCode::ResourceExhausted, "Insta360 IMU sample budget exceeded (samples=" + std::to_string(count) + ", limit=" + std::to_string(sample_limit) + ")");

            std::vector<Sample> samples;
            samples.reserve(count);
            std::array<std::uint8_t, sample_size * 256> buffer;
            while (imu_length != 0) {
                if (interrupted())
                    return probeFailure(AVERROR_EXIT, "Read Insta360 IMU samples", true);
                const auto batch = std::min(imu_length, static_cast<std::uint32_t>(buffer.size()));
                status = readAt(input, imu_offset, buffer.data(), static_cast<int>(batch));
                if (status < 0)
                    return probeFailure(status, "Read Insta360 IMU samples", interrupted());
                for (std::uint32_t offset = 0; offset < batch; offset += sample_size) {
                    const auto* data = buffer.data() + offset;
                    Sample sample{.device_tick = AV_RL64(data)};
                    if constexpr (scaled) {
                        for (std::size_t axis = 0; axis < sample.acceleration_g.size(); ++axis) {
                            const double acceleration = std::bit_cast<double>(AV_RL64(data + 8 + axis * 8));
                            const double velocity = std::bit_cast<double>(AV_RL64(data + 32 + axis * 8));
                            if (!std::isfinite(acceleration) || !std::isfinite(velocity)) {
                                const auto* field = !std::isfinite(acceleration) ? "acceleration_g" : "angular_velocity_rad_s";
                                return trailerError(ErrorCode::DataLoss, "Nonfinite Insta360 IMU value (sample=" + std::to_string(samples.size()) + ", axis=" + std::to_string(axis) + ", field=" + field + ")");
                            }
                            sample.acceleration_g[axis] = acceleration;
                            sample.angular_velocity_rad_s[axis] = velocity;
                        }
                    } else {
                        for (std::size_t axis = 0; axis < sample.acceleration_counts.size(); ++axis) {
                            sample.acceleration_counts[axis] = static_cast<int>(AV_RL16(data + 8 + axis * 2)) - 0x8000;
                            sample.angular_velocity_counts[axis] = static_cast<int>(AV_RL16(data + 14 + axis * 2)) - 0x8000;
                        }
                    }
                    samples.push_back(sample);
                }
                imu_offset += batch;
                imu_length -= batch;
            }
            return Insta360Samples{std::move(samples)};
        };
        return compact ? decodeSamples.operator()<Insta360ImuSample>() : decodeSamples.operator()<Insta360ScaledImuSample>();
    }
} // namespace lfs::media::detail
