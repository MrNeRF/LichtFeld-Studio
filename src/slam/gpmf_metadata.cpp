/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */
#include "gpmf_metadata.hpp"
#include <core/logger.hpp>
#include <core/path_utils.hpp>

extern "C" {
#include <libavformat/avformat.h>
#include <libavutil/avutil.h>
#include <libavutil/display.h>
}

#include <Eigen/SVD>
#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <limits>
#include <memory>
#include <numbers>
#include <string_view>

namespace lfs::slam {
    namespace {
        constexpr size_t kMaxPackets = 100'000;
        constexpr size_t kMaxPacketBytes = 16u * 1024u * 1024u;
        constexpr int kMaxKlvDepth = 8;
        constexpr double kRadToDeg = 180.0 / std::numbers::pi;

        bool isGpmd(const AVStream* stream) {
            return stream && stream->codecpar && stream->codecpar->codec_type == AVMEDIA_TYPE_DATA &&
                   stream->codecpar->codec_tag == MKTAG('g', 'p', 'm', 'd');
        }

        int streamDisplayRotationDegrees(const AVStream* stream) {
            if (!stream || !stream->codecpar)
                return 0;
            const AVPacketSideData* sd = av_packet_side_data_get(
                stream->codecpar->coded_side_data, stream->codecpar->nb_coded_side_data,
                AV_PKT_DATA_DISPLAYMATRIX);
            if (!sd || sd->size < int(9 * sizeof(int32_t)))
                return 0;
            const double rot = -av_display_rotation_get(reinterpret_cast<const int32_t*>(sd->data));
            if (!std::isfinite(rot))
                return 0;
            const int deg = ((int(std::lround(rot / 90.0)) * 90) % 360 + 360) % 360;
            return deg;
        }

        uint16_t readU16Be(const uint8_t* p) {
            return static_cast<uint16_t>((uint16_t(p[0]) << 8) | uint16_t(p[1]));
        }

        int16_t readI16Be(const uint8_t* p) {
            return static_cast<int16_t>(readU16Be(p));
        }

        uint32_t readU32Be(const uint8_t* p) {
            return (uint32_t(p[0]) << 24) | (uint32_t(p[1]) << 16) |
                   (uint32_t(p[2]) << 8) | uint32_t(p[3]);
        }

        int32_t readI32Be(const uint8_t* p) {
            return static_cast<int32_t>(readU32Be(p));
        }

        uint64_t readU64Be(const uint8_t* p) {
            return (uint64_t(readU32Be(p)) << 32) | uint64_t(readU32Be(p + 4));
        }

        size_t elemSize(const char type) {
            switch (type) {
            case 'b':
            case 'B':
            case 'c': return 1;
            case 's':
            case 'S': return 2;
            case 'l':
            case 'L':
            case 'f': return 4;
            case 'd':
            case 'j':
            case 'J': return 8;
            default: return 0;
            }
        }

        double readScalarBe(const char type, const uint8_t* p) {
            switch (type) {
            case 'b': return double(static_cast<int8_t>(p[0]));
            case 'B': return double(p[0]);
            case 's': return double(readI16Be(p));
            case 'S': return double(readU16Be(p));
            case 'l': return double(readI32Be(p));
            case 'L': return double(readU32Be(p));
            case 'f': return double(std::bit_cast<float>(readU32Be(p)));
            case 'd': return std::bit_cast<double>(readU64Be(p));
            case 'j': return double(static_cast<int64_t>(readU64Be(p)));
            case 'J': return double(readU64Be(p));
            default: return std::numeric_limits<double>::quiet_NaN();
            }
        }

        // Canonical GPMF body frame (+X left, +Y back, +Z up) -> OpenCV camera frame (+X right, +Y down, +Z forward):
        // (X, Y, Z) -> (-X, -Z, -Y), determinant +1.
        Eigen::Matrix3d buildOpenCvFromRaw(std::string_view orin, const int display_rotation_degrees) {
            if (orin.size() != 3)
                orin = "ZXY";
            Eigen::Matrix3d gpmf_from_raw = Eigen::Matrix3d::Zero();
            int seen = 0;
            for (int c = 0; c < 3; ++c) {
                const char ch = orin[size_t(c)];
                int row = -1;
                double sign = 1.0;
                if (ch == 'X') {
                    row = 0;
                    sign = 1.0;
                } else if (ch == 'x') {
                    row = 0;
                    sign = -1.0;
                } else if (ch == 'Y') {
                    row = 1;
                    sign = 1.0;
                } else if (ch == 'y') {
                    row = 1;
                    sign = -1.0;
                } else if (ch == 'Z') {
                    row = 2;
                    sign = 1.0;
                } else if (ch == 'z') {
                    row = 2;
                    sign = -1.0;
                }
                if (row < 0 || (seen & (1 << row)))
                    return buildOpenCvFromRaw("ZXY", display_rotation_degrees);
                seen |= (1 << row);
                gpmf_from_raw(row, c) = sign;
            }
            Eigen::Matrix3d cv_from_gpmf;
            cv_from_gpmf << -1.0, 0.0, 0.0,
                0.0, 0.0, -1.0,
                0.0, -1.0, 0.0;
            Eigen::Matrix3d out = cv_from_gpmf * gpmf_from_raw;
            const int rot = ((display_rotation_degrees % 360) + 360) % 360;
            if (rot != 0) {
                const double rad = double(rot) * (std::numbers::pi / 180.0);
                out = Eigen::AngleAxisd(rad, Eigen::Vector3d::UnitZ()).toRotationMatrix() * out;
            }
            return out;
        }

        Eigen::Vector3d rotateUpright(const Eigen::Vector3d& v, const int display_rotation_degrees) {
            const int rot = ((display_rotation_degrees % 360) + 360) % 360;
            if (rot == 0)
                return v;
            const double rad = double(rot) * (std::numbers::pi / 180.0);
            return Eigen::AngleAxisd(rad, Eigen::Vector3d::UnitZ()).toRotationMatrix() * v;
        }

        struct ParsedVecStream {
            std::optional<uint64_t> stmp_us;
            std::string orin;
            std::vector<Eigen::Vector3d> samples;
        };

        struct ParsedQuatStream {
            std::optional<uint64_t> stmp_us;
            std::vector<Eigen::Vector4d> samples;
        };

        struct ParsedGpsStream {
            std::optional<uint64_t> stmp_us;
            int fix = 0;
            double dop = 99.99;
            std::vector<std::array<double, 5>> samples;
        };

        struct ParsedPacket {
            double pts_s = 0.0;
            double duration_s = 0.0;
            std::string device_name;
            std::optional<uint64_t> video_anchor_stmp_us;
            std::optional<ParsedVecStream> gyro;
            std::optional<ParsedVecStream> accl;
            std::optional<ParsedVecStream> grav;
            std::optional<ParsedQuatStream> iori;
            std::optional<ParsedGpsStream> gps;
        };

        std::vector<double> parseScales(const char type, const std::span<const uint8_t> bytes) {
            const size_t esz = elemSize(type);
            if (esz == 0 || bytes.size() < esz)
                return {};
            const size_t count = bytes.size() / esz;
            std::vector<double> scales;
            scales.reserve(count);
            for (size_t i = 0; i < count; ++i) {
                const double s = readScalarBe(type, bytes.data() + i * esz);
                scales.push_back((!std::isfinite(s) || std::abs(s) <= 1e-12) ? 1.0 : s);
            }
            return scales;
        }

        template <size_t N>
        std::vector<std::array<double, N>> parseTuples(const char type, const size_t struct_size,
                                                       const size_t repeat, const std::span<const uint8_t> bytes,
                                                       const std::vector<double>& scales) {
            const size_t esz = elemSize(type);
            if (esz == 0 || struct_size < N * esz || bytes.size() < struct_size * repeat)
                return {};
            std::vector<std::array<double, N>> out;
            out.reserve(repeat);
            for (size_t r = 0; r < repeat; ++r) {
                const uint8_t* row = bytes.data() + r * struct_size;
                std::array<double, N> tuple{};
                bool ok = true;
                for (size_t c = 0; c < N; ++c) {
                    const double raw = readScalarBe(type, row + c * esz);
                    const double div = scales.empty() ? 1.0 : (c < scales.size() ? scales[c] : scales.front());
                    tuple[c] = raw / div;
                    if (!std::isfinite(tuple[c])) {
                        ok = false;
                        break;
                    }
                }
                if (ok)
                    out.push_back(tuple);
            }
            return out;
        }

        void parseStrm(const std::span<const uint8_t> buf, ParsedPacket& out) {
            std::optional<uint64_t> stmp_us;
            std::string orin;
            std::vector<double> scales;
            int gps_fix = 0;
            double gps_dop = 99.99;

            size_t off = 0;
            while (off + 8 <= buf.size()) {
                const std::string_view fcc(reinterpret_cast<const char*>(buf.data() + off), 4);
                const char type = static_cast<char>(buf[off + 4]);
                const size_t struct_size = buf[off + 5];
                const size_t repeat = readU16Be(buf.data() + off + 6);
                const size_t payload_len = struct_size * repeat;
                const size_t aligned = (payload_len + 3u) & ~size_t(3u);
                if (off + 8 + payload_len > buf.size())
                    break;
                const auto payload = buf.subspan(off + 8, payload_len);

                if (fcc == "STMP" && type == 'J' && payload.size() >= 8) {
                    stmp_us = readU64Be(payload.data());
                } else if (fcc == "ORIN" && type == 'c' && payload.size() >= 3) {
                    orin.assign(reinterpret_cast<const char*>(payload.data()), 3);
                } else if (fcc == "SCAL") {
                    scales = parseScales(type, payload);
                } else if (fcc == "GPSF" && payload.size() >= 4 && (type == 'L' || type == 'l')) {
                    gps_fix = int(readU32Be(payload.data()));
                } else if (fcc == "GPSP" && payload.size() >= 2 && (type == 'S' || type == 's')) {
                    gps_dop = double(readU16Be(payload.data())) * 0.01;
                } else if ((fcc == "SHUT" || fcc == "CORI") && repeat > 0) {
                    if (stmp_us && !out.video_anchor_stmp_us)
                        out.video_anchor_stmp_us = stmp_us;
                } else if (fcc == "GYRO" && repeat > 0 && !out.gyro) {
                    const auto rows = parseTuples<3>(type, struct_size, repeat, payload, scales);
                    if (!rows.empty()) {
                        ParsedVecStream st{stmp_us, orin, {}};
                        st.samples.reserve(rows.size());
                        for (const auto& r : rows)
                            st.samples.emplace_back(r[0], r[1], r[2]);
                        out.gyro = std::move(st);
                    }
                } else if (fcc == "ACCL" && repeat > 0 && !out.accl) {
                    const auto rows = parseTuples<3>(type, struct_size, repeat, payload, scales);
                    if (!rows.empty()) {
                        ParsedVecStream st{stmp_us, orin, {}};
                        st.samples.reserve(rows.size());
                        for (const auto& r : rows)
                            st.samples.emplace_back(r[0], r[1], r[2]);
                        out.accl = std::move(st);
                    }
                } else if (fcc == "GRAV" && repeat > 0 && !out.grav) {
                    if (stmp_us && !out.video_anchor_stmp_us)
                        out.video_anchor_stmp_us = stmp_us;
                    const auto rows = parseTuples<3>(type, struct_size, repeat, payload, scales);
                    if (!rows.empty()) {
                        ParsedVecStream st{stmp_us, orin, {}};
                        st.samples.reserve(rows.size());
                        for (const auto& r : rows)
                            st.samples.emplace_back(r[0], r[1], r[2]);
                        out.grav = std::move(st);
                    }
                } else if (fcc == "IORI" && repeat > 0 && !out.iori) {
                    if (stmp_us && !out.video_anchor_stmp_us)
                        out.video_anchor_stmp_us = stmp_us;
                    const auto rows = parseTuples<4>(type, struct_size, repeat, payload, scales);
                    if (!rows.empty()) {
                        ParsedQuatStream st{stmp_us, {}};
                        st.samples.reserve(rows.size());
                        for (const auto& r : rows)
                            st.samples.emplace_back(r[0], r[1], r[2], r[3]);
                        out.iori = std::move(st);
                    }
                } else if (fcc == "GPS5" && repeat > 0 && !out.gps) {
                    auto rows = parseTuples<5>(type, struct_size, repeat, payload, scales);
                    if (!rows.empty())
                        out.gps = ParsedGpsStream{stmp_us, gps_fix, gps_dop, std::move(rows)};
                }

                if (off + 8 + aligned > buf.size())
                    break;
                off += 8 + aligned;
            }
        }

        void walkKlv(const std::span<const uint8_t> buf, ParsedPacket& out, const int depth) {
            if (depth > kMaxKlvDepth)
                return;
            size_t off = 0;
            while (off + 8 <= buf.size()) {
                const std::string_view fcc(reinterpret_cast<const char*>(buf.data() + off), 4);
                const char type = static_cast<char>(buf[off + 4]);
                const size_t struct_size = buf[off + 5];
                const size_t repeat = readU16Be(buf.data() + off + 6);
                const size_t payload_len = struct_size * repeat;
                const size_t aligned = (payload_len + 3u) & ~size_t(3u);
                if (off + 8 + payload_len > buf.size())
                    break;
                const auto payload = buf.subspan(off + 8, payload_len);
                if (type == '\0') {
                    if (fcc == "STRM")
                        parseStrm(payload, out);
                    else
                        walkKlv(payload, out, depth + 1);
                } else if (fcc == "DVNM" && type == 'c' && out.device_name.empty() && payload.size() <= 128) {
                    out.device_name.assign(reinterpret_cast<const char*>(payload.data()), payload.size());
                    while (!out.device_name.empty() &&
                           (out.device_name.back() == '\0' || out.device_name.back() == ' '))
                        out.device_name.pop_back();
                }
                if (off + 8 + aligned > buf.size())
                    break;
                off += 8 + aligned;
            }
        }

        double quantile(std::vector<double> values, const double fraction) {
            if (values.empty())
                return 0.0;
            const size_t idx = std::min(values.size() - 1, static_cast<size_t>(fraction * double(values.size() - 1)));
            std::nth_element(values.begin(), values.begin() + std::ptrdiff_t(idx), values.end());
            return values[idx];
        }

        Eigen::Vector3d interpVec(const std::vector<GpmfVecSample>& samples, const double t) {
            if (samples.empty())
                return Eigen::Vector3d::Zero();
            if (t <= samples.front().time_s)
                return samples.front().value;
            if (t >= samples.back().time_s)
                return samples.back().value;
            const auto it = std::lower_bound(samples.begin(), samples.end(), t,
                                             [](const GpmfVecSample& s, double v) { return s.time_s < v; });
            if (it == samples.begin())
                return it->value;
            const auto prev = std::prev(it);
            const double span = it->time_s - prev->time_s;
            if (!(span > 1e-9))
                return it->value;
            const double u = std::clamp((t - prev->time_s) / span, 0.0, 1.0);
            return (1.0 - u) * prev->value + u * it->value;
        }

        Eigen::Matrix3d fitRotationKabsch(const std::vector<Eigen::Vector3d>& src,
                                          const std::vector<Eigen::Vector3d>& dst) {
            Eigen::Matrix3d H = Eigen::Matrix3d::Zero();
            for (size_t i = 0; i < src.size(); ++i)
                H += dst[i] * src[i].transpose();
            Eigen::JacobiSVD<Eigen::Matrix3d> svd(H, Eigen::ComputeFullU | Eigen::ComputeFullV);
            Eigen::Matrix3d D = Eigen::Matrix3d::Identity();
            if ((svd.matrixU() * svd.matrixV().transpose()).determinant() < 0.0)
                D(2, 2) = -1.0;
            return svd.matrixU() * D * svd.matrixV().transpose();
        }
    } // namespace

    std::optional<Eigen::Matrix3d> GpmfMetadata::integrateRotation(const double t_start, const double t_end) const {
        if (!usableGyro() || !std::isfinite(t_start) || !std::isfinite(t_end))
            return std::nullopt;
        if (std::abs(t_end - t_start) <= 1e-9)
            return Eigen::Matrix3d::Identity();
        const bool backward = t_end < t_start;
        const double a = backward ? t_end : t_start;
        const double b = backward ? t_start : t_end;
        if (a < gyroscope.front().time_s - 0.025 || b > gyroscope.back().time_s + 0.025)
            return std::nullopt;

        auto it = std::upper_bound(gyroscope.begin(), gyroscope.end(), a,
                                   [](double t, const GpmfVecSample& s) { return t < s.time_s; });
        double cur_t = a;
        Eigen::Vector3d cur_w = interpVec(gyroscope, a);
        Eigen::Quaterniond q = Eigen::Quaterniond::Identity();
        while (cur_t < b - 1e-9) {
            const double next_t = (it != gyroscope.end() && it->time_s < b) ? it->time_s : b;
            const double dt = next_t - cur_t;
            if (dt > 0.05)
                return std::nullopt;
            const Eigen::Vector3d next_w = (it != gyroscope.end() && it->time_s < b) ? it->value : interpVec(gyroscope, b);
            const Eigen::Vector3d w_mid = 0.5 * (cur_w + next_w);
            const double ang = w_mid.norm() * dt;
            if (ang > 1e-12)
                q = (q * Eigen::Quaterniond(Eigen::AngleAxisd(ang, w_mid.normalized()))).normalized();
            cur_t = next_t;
            cur_w = next_w;
            if (it != gyroscope.end() && it->time_s <= cur_t + 1e-12)
                ++it;
        }
        // R_cw(b) * R_cw(a)^T = exp(-integral_a^b omega dt) = q.conjugate()
        const Eigen::Matrix3d R_b_from_a = q.conjugate().toRotationMatrix();
        return backward ? Eigen::Matrix3d(R_b_from_a.transpose()) : R_b_from_a;
    }

    std::optional<Eigen::Vector3d> GpmfMetadata::gravityAt(const double t_s) const {
        if (!std::isfinite(t_s))
            return std::nullopt;
        if (!gravity.empty()) {
            const auto it = std::lower_bound(gravity.begin(), gravity.end(), t_s,
                                             [](const GpmfVecSample& s, double t) { return s.time_s < t; });
            size_t idx = it == gravity.end() ? gravity.size() - 1 : size_t(it - gravity.begin());
            if (idx > 0 && std::abs(gravity[idx - 1].time_s - t_s) < std::abs(gravity[idx].time_s - t_s))
                --idx;
            if (std::abs(gravity[idx].time_s - t_s) <= 0.12 && gravity[idx].value.norm() > 0.5)
                return gravity[idx].value.normalized();
        }
        if (!accelerometer.empty()) {
            const auto begin = std::lower_bound(accelerometer.begin(), accelerometer.end(), t_s - 0.1,
                                                [](const GpmfVecSample& s, double t) { return s.time_s < t; });
            Eigen::Vector3d sum = Eigen::Vector3d::Zero();
            size_t count = 0;
            for (auto it = begin; it != accelerometer.end() && it->time_s <= t_s + 0.1; ++it) {
                sum += it->value;
                ++count;
            }
            if (count >= 10) {
                const Eigen::Vector3d mean = sum / double(count);
                if (mean.norm() >= 8.0 && mean.norm() <= 11.5)
                    return (-mean).normalized();
            }
        }
        return std::nullopt;
    }

    std::optional<GpmfMetadata> readGpmfMetadata(const std::filesystem::path& path, const std::stop_token stop) {
        if (stop.stop_requested())
            return std::nullopt;
        AVFormatContext* raw = nullptr;
        const std::string utf8 = core::path_to_utf8(path);
        if (avformat_open_input(&raw, utf8.c_str(), nullptr, nullptr) < 0)
            return std::nullopt;
        const auto close = [](AVFormatContext* ctx) { avformat_close_input(&ctx); };
        std::unique_ptr<AVFormatContext, decltype(close)> context(raw, close);

        int video_idx = -1;
        int data_idx = -1;
        auto scan_streams = [&] {
            video_idx = -1;
            data_idx = -1;
            int64_t max_px = 0;
            for (unsigned i = 0; i < context->nb_streams; ++i) {
                const AVStream* s = context->streams[i];
                if (!s || !s->codecpar)
                    continue;
                if (s->codecpar->codec_type == AVMEDIA_TYPE_VIDEO &&
                    !(s->disposition & AV_DISPOSITION_ATTACHED_PIC)) {
                    const int64_t px = int64_t(s->codecpar->width) * s->codecpar->height;
                    if (px > max_px) {
                        max_px = px;
                        video_idx = int(i);
                    }
                }
                if (isGpmd(s) && data_idx < 0)
                    data_idx = int(i);
            }
        };
        scan_streams();
        if (data_idx < 0)
            return std::nullopt;

        if (video_idx < 0 || av_guess_frame_rate(context.get(), context->streams[video_idx], nullptr).num <= 0) {
            if (avformat_find_stream_info(context.get(), nullptr) < 0)
                return std::nullopt;
            scan_streams();
        }
        if (video_idx < 0 || data_idx < 0)
            return std::nullopt;

        GpmfMetadata result;
        result.recognized = true;
        const AVStream* video = context->streams[video_idx];
        result.display_rotation_degrees = streamDisplayRotationDegrees(video);
        const AVRational rate = av_guess_frame_rate(context.get(), const_cast<AVStream*>(video), nullptr);
        if (rate.num > 0 && rate.den > 0)
            result.video_fps = av_q2d(rate);
        if (video->duration != AV_NOPTS_VALUE && video->duration > 0)
            result.duration_seconds = double(video->duration) * av_q2d(video->time_base);
        else if (context->duration != AV_NOPTS_VALUE && context->duration > 0)
            result.duration_seconds = double(context->duration) / double(AV_TIME_BASE);

        AVStream* data = context->streams[data_idx];
        const double data_tb = av_q2d(data->time_base);
        const int indexed = avformat_index_get_entries_count(data);
        if (indexed > int(kMaxPackets)) {
            result.warning = "GPMF metadata stream exceeds bounded packet limit";
            return result;
        }

        std::vector<ParsedPacket> packets;
        std::vector<uint8_t> buffer;
        if (indexed > 0 && context->pb) {
            packets.reserve(size_t(indexed));
            for (int i = 0; i < indexed && !stop.stop_requested(); ++i) {
                const AVIndexEntry* entry = avformat_index_get_entry(data, i);
                if (!entry || entry->pos < 0 || entry->size <= 0 || size_t(entry->size) > kMaxPacketBytes)
                    continue;
                buffer.resize(size_t(entry->size));
                if (avio_seek(context->pb, entry->pos, SEEK_SET) < 0)
                    break;
                if (avio_read(context->pb, buffer.data(), entry->size) != entry->size)
                    break;
                ParsedPacket pkt;
                pkt.pts_s = double(entry->timestamp) * data_tb;
                if (i + 1 < indexed) {
                    if (const AVIndexEntry* next = avformat_index_get_entry(data, i + 1);
                        next && next->timestamp > entry->timestamp)
                        pkt.duration_s = double(next->timestamp - entry->timestamp) * data_tb;
                }
                walkKlv(buffer, pkt, 0);
                if (result.device_name.empty() && !pkt.device_name.empty())
                    result.device_name = pkt.device_name;
                packets.push_back(std::move(pkt));
            }
        } else {
            AVPacket* avpkt = av_packet_alloc();
            if (!avpkt)
                return std::nullopt;
            const auto free_pkt = [](AVPacket* p) { av_packet_free(&p); };
            std::unique_ptr<AVPacket, decltype(free_pkt)> pkt_guard(avpkt, free_pkt);
            while (!stop.stop_requested() && av_read_frame(context.get(), avpkt) >= 0) {
                if (avpkt->stream_index == data_idx && avpkt->size > 0 &&
                    size_t(avpkt->size) <= kMaxPacketBytes && packets.size() < kMaxPackets) {
                    ParsedPacket pkt;
                    pkt.pts_s = avpkt->pts != AV_NOPTS_VALUE ? double(avpkt->pts) * data_tb : 0.0;
                    pkt.duration_s = avpkt->duration > 0 ? double(avpkt->duration) * data_tb : 0.0;
                    walkKlv(std::span<const uint8_t>(avpkt->data, size_t(avpkt->size)), pkt, 0);
                    if (result.device_name.empty() && !pkt.device_name.empty())
                        result.device_name = pkt.device_name;
                    packets.push_back(std::move(pkt));
                }
                av_packet_unref(avpkt);
            }
        }
        if (packets.empty()) {
            result.warning = "GPMF metadata track contains no readable packets";
            return result;
        }

        double last_dur = 1.0;
        for (auto& pkt : packets) {
            if (pkt.duration_s > 0.01 && pkt.duration_s < 10.0)
                last_dur = pkt.duration_s;
            else
                pkt.duration_s = last_dur;
        }
        const double first_pts = packets.front().pts_s;
        std::optional<uint64_t> video_origin_stmp_us;
        for (const auto& pkt : packets) {
            if (pkt.video_anchor_stmp_us) {
                video_origin_stmp_us = pkt.video_anchor_stmp_us;
                break;
            }
        }

        auto appendStream = [&](const auto& getter, const bool use_orin, std::vector<GpmfVecSample>& dst) {
            for (size_t i = 0; i < packets.size(); ++i) {
                const std::optional<ParsedVecStream>& cur = getter(packets[i]);
                if (!cur || cur->samples.empty())
                    continue;
                double t0 = packets[i].pts_s - first_pts;
                if (cur->stmp_us && video_origin_stmp_us)
                    t0 = double(int64_t(*cur->stmp_us) - int64_t(*video_origin_stmp_us)) * 1e-6;
                double span = packets[i].duration_s;
                if (i + 1 < packets.size()) {
                    const std::optional<ParsedVecStream>& nxt = getter(packets[i + 1]);
                    if (nxt && nxt->stmp_us && cur->stmp_us && *nxt->stmp_us > *cur->stmp_us) {
                        const double dt = double(*nxt->stmp_us - *cur->stmp_us) * 1e-6;
                        if (dt > 0.05 && dt < 5.0)
                            span = dt;
                    }
                }
                const Eigen::Matrix3d mat = use_orin
                                                ? buildOpenCvFromRaw(cur->orin, result.display_rotation_degrees)
                                                : Eigen::Matrix3d::Identity();
                const size_t n = cur->samples.size();
                for (size_t j = 0; j < n; ++j) {
                    const double t = t0 + double(j) * (span / double(n));
                    if (!std::isfinite(t) || (!dst.empty() && t <= dst.back().time_s))
                        continue;
                    const Eigen::Vector3d v = use_orin
                                                  ? Eigen::Vector3d(mat * cur->samples[j])
                                                  : rotateUpright(cur->samples[j], result.display_rotation_degrees);
                    if (v.allFinite())
                        dst.push_back({t, v});
                }
            }
        };

        appendStream([](const ParsedPacket& p) -> const auto& { return p.gyro; }, true, result.gyroscope);
        appendStream([](const ParsedPacket& p) -> const auto& { return p.accl; }, true, result.accelerometer);
        appendStream([](const ParsedPacket& p) -> const auto& { return p.grav; }, false, result.gravity);

        for (size_t i = 0; i < packets.size(); ++i) {
            if (!packets[i].gps || packets[i].gps->samples.empty())
                continue;
            const auto& g = *packets[i].gps;
            if (g.fix < 2 || g.dop > 20.0)
                continue;
            double t0 = packets[i].pts_s - first_pts;
            if (g.stmp_us && video_origin_stmp_us)
                t0 = double(int64_t(*g.stmp_us) - int64_t(*video_origin_stmp_us)) * 1e-6;
            const size_t n = g.samples.size();
            for (size_t j = 0; j < n; ++j) {
                const auto& s = g.samples[j];
                if (std::abs(s[0]) > 90.0 || std::abs(s[1]) > 180.0 ||
                    (std::abs(s[0]) <= 1e-6 && std::abs(s[1]) <= 1e-6))
                    continue;
                result.gps.push_back({t0 + double(j) * (packets[i].duration_s / double(n)),
                                      s[0], s[1], s[2], g.dop, g.fix});
            }
        }

        std::vector<Eigen::Vector4d> ioris;
        for (const auto& pkt : packets)
            if (pkt.iori)
                ioris.insert(ioris.end(), pkt.iori->samples.begin(), pkt.iori->samples.end());
        if (ioris.size() >= 10) {
            auto normQ = [](const Eigen::Vector4d& q) -> std::optional<Eigen::Vector4d> {
                const double n = q.norm();
                if (!(n > 0.5) || !std::isfinite(n))
                    return std::nullopt;
                return q / n;
            };
            if (const auto q0 = normQ(ioris.front())) {
                std::vector<double> deltas;
                deltas.reserve(ioris.size());
                for (const auto& rq : ioris) {
                    if (const auto q = normQ(rq))
                        deltas.push_back(2.0 * std::acos(std::min(1.0, std::abs(q0->dot(*q)))) * kRadToDeg);
                }
                if (deltas.size() >= 10) {
                    result.stabilization_known = true;
                    result.iori_variation_p95_deg = quantile(std::move(deltas), 0.95);
                    result.stabilization_off = result.iori_variation_p95_deg < 2.0;
                }
            }
        }
        return result;
    }

    GpmfRigSync synchronizeGpmfRig(const std::span<const std::optional<GpmfMetadata>> clips) {
        GpmfRigSync out;
        const size_t n = clips.size();
        if (n < 2 || !clips[0] || !clips[0]->usableGyro())
            return out;
        for (size_t s = 1; s < n; ++s) {
            if (!clips[s] || !clips[s]->usableGyro())
                return out;
        }

        const auto& ref = *clips[0];
        constexpr double dt = 0.005; // 200 Hz uniform grid
        const double ref_t0 = ref.gyroscope.front().time_s;
        const double ref_t1 = ref.gyroscope.back().time_s;
        if (ref_t1 - ref_t0 < 2.0)
            return out;

        const size_t n_ref = static_cast<size_t>((ref_t1 - ref_t0) / dt) + 1;
        std::vector<Eigen::Vector3d> w_ref(n_ref);
        std::vector<double> m_ref(n_ref);
        double mean_ref = 0.0;
        for (size_t i = 0; i < n_ref; ++i) {
            w_ref[i] = interpVec(ref.gyroscope, ref_t0 + double(i) * dt);
            m_ref[i] = w_ref[i].norm();
            mean_ref += m_ref[i];
        }
        mean_ref /= double(n_ref);
        for (double& v : m_ref)
            v -= mean_ref;

        out.offsets_s.assign(n, 0.0);
        out.R_s_from_ref.assign(n, Eigen::Matrix3d::Identity());
        out.correlation.assign(n, 1.0);
        out.gravity_median_deg.assign(n, 0.0);

        for (size_t s = 1; s < n; ++s) {
            const auto& cur = *clips[s];
            const double cur_t0 = cur.gyroscope.front().time_s;
            const double cur_t1 = cur.gyroscope.back().time_s;
            if (cur_t1 - cur_t0 < 2.0)
                return out;
            const size_t n_cur = static_cast<size_t>((cur_t1 - cur_t0) / dt) + 1;
            std::vector<Eigen::Vector3d> w_cur(n_cur);
            std::vector<double> m_cur(n_cur);
            double mean_cur = 0.0;
            for (size_t i = 0; i < n_cur; ++i) {
                w_cur[i] = interpVec(cur.gyroscope, cur_t0 + double(i) * dt);
                m_cur[i] = w_cur[i].norm();
                mean_cur += m_cur[i];
            }
            mean_cur /= double(n_cur);
            for (double& v : m_cur)
                v -= mean_cur;

            // Search lag k such that w_cur(t_local) matches w_ref(t_local + offset_s),
            // where offset_s = (ref_t0 - cur_t0) + k * dt.
            const int max_lag = std::min<int>(int(std::lround(30.0 / dt)),
                                              int(std::min(n_ref, n_cur) / 2));
            const int min_overlap = std::max<int>(400, int(std::min(n_ref, n_cur) / 3));
            // Coarse step 2 samples (10 ms) then fine 1-sample around best peak.
            auto magCorr = [&](const int lag) -> double {
                const int i_cur_start = std::max(0, -lag);
                const int i_cur_end = std::min<int>(int(n_cur), int(n_ref) - lag);
                if (i_cur_end - i_cur_start < min_overlap)
                    return -1.0;
                double dot = 0.0, na = 0.0, nb = 0.0;
                for (int i = i_cur_start; i < i_cur_end; ++i) {
                    const double a = m_cur[size_t(i)];
                    const double b = m_ref[size_t(i + lag)];
                    dot += a * b;
                    na += a * a;
                    nb += b * b;
                }
                const double denom = std::sqrt(na * nb);
                return denom > 1e-9 ? dot / denom : -1.0;
            };

            int best_lag = 0;
            double best_corr = -1.0;
            for (int lag = -max_lag; lag <= max_lag; lag += 2) {
                const double c = magCorr(lag);
                if (c > best_corr) {
                    best_corr = c;
                    best_lag = lag;
                }
            }
            for (int lag = best_lag - 3; lag <= best_lag + 3; ++lag) {
                const double c = magCorr(lag);
                if (c > best_corr) {
                    best_corr = c;
                    best_lag = lag;
                }
            }
            if (best_corr < 0.60)
                return out;

            // Fit 3D Kabsch rotation R_s_from_ref on synchronized gyro vectors at best_lag.
            std::vector<Eigen::Vector3d> src_v, dst_v;
            const int i0 = std::max(0, -best_lag);
            const int i1 = std::min<int>(int(n_cur), int(n_ref) - best_lag);
            src_v.reserve(size_t(i1 - i0));
            dst_v.reserve(size_t(i1 - i0));
            for (int i = i0; i < i1; ++i) {
                src_v.push_back(w_ref[size_t(i + best_lag)]);
                dst_v.push_back(w_cur[size_t(i)]);
            }
            Eigen::Matrix3d R_s0 = fitRotationKabsch(src_v, dst_v);

            // Refine lag to sub-millisecond accuracy via 3D vector correlation + parabolic peak fit.
            auto vecCorr = [&](const double offset_cand) -> double {
                const double ov_start = std::max(cur_t0, ref_t0 - offset_cand) + 0.05;
                const double ov_end = std::min(cur_t1, ref_t1 - offset_cand) - 0.05;
                if (ov_end - ov_start < 1.5)
                    return -1.0;
                double dot = 0.0, na = 0.0, nb = 0.0;
                for (double t = ov_start; t <= ov_end; t += dt) {
                    const Eigen::Vector3d a = interpVec(cur.gyroscope, t);
                    const Eigen::Vector3d b = R_s0 * interpVec(ref.gyroscope, t + offset_cand);
                    dot += a.dot(b);
                    na += a.squaredNorm();
                    nb += b.squaredNorm();
                }
                const double denom = std::sqrt(na * nb);
                return denom > 1e-9 ? dot / denom : -1.0;
            };

            const double base_offset = (ref_t0 - cur_t0) + double(best_lag) * dt;
            double best_off = base_offset;
            double best_vcorr = -1.0;
            constexpr double fine_step = 0.002;
            for (int k = -10; k <= 10; ++k) {
                const double cand = base_offset + double(k) * fine_step;
                const double c = vecCorr(cand);
                if (c > best_vcorr) {
                    best_vcorr = c;
                    best_off = cand;
                }
            }
            const double cm = vecCorr(best_off - fine_step);
            const double c0 = best_vcorr;
            const double cp = vecCorr(best_off + fine_step);
            const double denom = cm - 2.0 * c0 + cp;
            if (denom < -1e-12) {
                const double sub = std::clamp(0.5 * (cm - cp) / denom, -0.5, 0.5);
                best_off += sub * fine_step;
            }
            if (best_vcorr < 0.70)
                return out;

            // Refit R_s0 at the refined sub-millisecond offset.
            src_v.clear();
            dst_v.clear();
            const double ov_start = std::max(cur_t0, ref_t0 - best_off) + 0.05;
            const double ov_end = std::min(cur_t1, ref_t1 - best_off) - 0.05;
            for (double t = ov_start; t <= ov_end; t += dt) {
                src_v.push_back(interpVec(ref.gyroscope, t + best_off));
                dst_v.push_back(interpVec(cur.gyroscope, t));
            }
            R_s0 = fitRotationKabsch(src_v, dst_v);

            // Verify gravity consistency between reference and camera s.
            std::vector<double> grav_errs;
            for (double t = ov_start; t <= ov_end; t += 0.1) {
                const auto g_ref = ref.gravityAt(t + best_off);
                const auto g_cur = cur.gravityAt(t);
                if (!g_ref || !g_cur)
                    continue;
                const Eigen::Vector3d pred = (R_s0 * (*g_ref)).normalized();
                grav_errs.push_back(std::acos(std::clamp(pred.dot(*g_cur), -1.0, 1.0)) * kRadToDeg);
            }
            const size_t n_grav = grav_errs.size();
            const double g_med = grav_errs.empty() ? 0.0 : quantile(std::move(grav_errs), 0.5);
            if (n_grav >= 10 && g_med > 12.0)
                return out;

            out.offsets_s[s] = best_off;
            out.R_s_from_ref[s] = R_s0;
            out.correlation[s] = best_vcorr;
            out.gravity_median_deg[s] = g_med;
        }

        out.valid = true;
        out.summary = "Synchronized " + std::to_string(n) + " cameras via embedded GPMF gyroscope";
        return out;
    }
} // namespace lfs::slam
