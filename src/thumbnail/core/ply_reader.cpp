/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "ply_reader.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <limits>
#include <new>
#include <string_view>

namespace lfs::thumbnail {

    namespace {

        constexpr float kShC0 = 0.28209479177387814f;
        constexpr float kSqrt2 = 1.4142135623730950488f;
        constexpr float kMinLogScale = -20.0f;
        constexpr float kMaxLogScale = 12.0f;
        constexpr float kMinRotationNormSq = 1e-12f;
        // Tightened 10-bit quantization / float rounding tolerance on a^2 + b^2 + c^2 <= 1.
        constexpr float kMaxCompressedQuatSumSq = 1.0f + 1e-4f;
        // Aligned with rasterizer's minimum contributing pixel alpha (1/255).
        constexpr float kMinVisibleOpacity = 1.0f / 255.0f;

        void setError(std::string* out_error, const char* msg) noexcept {
            if (out_error != nullptr) {
                try {
                    out_error->assign(msg != nullptr ? msg : "");
                } catch (...) {
                    // LFS-CENSUS-OK(empty-catch): noexcept error-output helper in zero-dep core
                    out_error->clear();
                }
            }
        }

        enum class ScalarType : uint8_t {
            Unknown,
            Int8,
            UInt8,
            Int16,
            UInt16,
            Int32,
            UInt32,
            Float32,
            Float64,
        };

        uint32_t scalarTypeSize(const ScalarType t) noexcept {
            switch (t) {
            case ScalarType::Int8:
            case ScalarType::UInt8:
                return 1u;
            case ScalarType::Int16:
            case ScalarType::UInt16:
                return 2u;
            case ScalarType::Int32:
            case ScalarType::UInt32:
            case ScalarType::Float32:
                return 4u;
            case ScalarType::Float64:
                return 8u;
            case ScalarType::Unknown:
            default:
                return 0u;
            }
        }

        ScalarType parseScalarType(const std::string_view token) noexcept {
            if (token == "char" || token == "int8") {
                return ScalarType::Int8;
            }
            if (token == "uchar" || token == "uint8") {
                return ScalarType::UInt8;
            }
            if (token == "short" || token == "int16") {
                return ScalarType::Int16;
            }
            if (token == "ushort" || token == "uint16") {
                return ScalarType::UInt16;
            }
            if (token == "int" || token == "int32") {
                return ScalarType::Int32;
            }
            if (token == "uint" || token == "uint32") {
                return ScalarType::UInt32;
            }
            if (token == "float" || token == "float32") {
                return ScalarType::Float32;
            }
            if (token == "double" || token == "float64") {
                return ScalarType::Float64;
            }
            return ScalarType::Unknown;
        }

        bool isFloatType(const ScalarType t) noexcept {
            return t == ScalarType::Float32 || t == ScalarType::Float64;
        }

        bool parseStrictU64(const std::string_view token, uint64_t& out) noexcept {
            if (token.empty()) {
                return false;
            }
            uint64_t val = 0;
            constexpr uint64_t kMaxCount = static_cast<uint64_t>(std::numeric_limits<int64_t>::max());
            for (const char c : token) {
                if (c < '0' || c > '9') {
                    return false;
                }
                const uint64_t digit = static_cast<uint64_t>(c - '0');
                if (val > (kMaxCount - digit) / 10ull) {
                    return false;
                }
                val = val * 10ull + digit;
            }
            out = val;
            return true;
        }

        std::string_view extractFirstToken(const std::string_view line) noexcept {
            size_t start = 0;
            while (start < line.size() && (line[start] == ' ' || line[start] == '\t')) {
                ++start;
            }
            size_t end = start;
            while (end < line.size() && line[end] != ' ' && line[end] != '\t') {
                ++end;
            }
            return line.substr(start, end - start);
        }

        bool splitStructuralTokens(const std::string_view line,
                                   std::array<std::string_view, 8>& out_tokens,
                                   size_t& out_count) noexcept {
            out_count = 0;
            size_t i = 0;
            while (i < line.size()) {
                while (i < line.size() && (line[i] == ' ' || line[i] == '\t')) {
                    ++i;
                }
                if (i >= line.size()) {
                    break;
                }
                const size_t start = i;
                while (i < line.size() && line[i] != ' ' && line[i] != '\t') {
                    if (static_cast<unsigned char>(line[i]) < 0x20u) {
                        return false;
                    }
                    ++i;
                }
                if (out_count >= out_tokens.size()) {
                    return false;
                }
                out_tokens[out_count++] = line.substr(start, i - start);
            }
            return true;
        }

        struct ParsedProperty {
            std::string_view name;
            ScalarType type = ScalarType::Unknown;
            uint32_t offset = 0;
        };

        struct ParsedElement {
            std::string_view name;
            uint64_t count = 0;
            uint32_t stride = 0;
            uint64_t byte_offset = 0;
            size_t prop_begin = 0;
            size_t prop_count = 0;
        };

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

        float readF32Le(const uint8_t* p) noexcept {
            const uint32_t bits = readU32Le(p);
            float v = 0.0f;
            std::memcpy(&v, &bits, sizeof(v));
            return v;
        }

        double readF64Le(const uint8_t* p) noexcept {
            const uint64_t bits = readU64Le(p);
            double v = 0.0;
            std::memcpy(&v, &bits, sizeof(v));
            return v;
        }

        float readFloatField(const uint8_t* row, const uint32_t offset, const bool is_f64) noexcept {
            if (is_f64) {
                return static_cast<float>(readF64Le(row + offset));
            }
            return readF32Le(row + offset);
        }

        float stableSigmoid(const float x) noexcept {
            if (std::isinf(x)) {
                return x > 0.0f ? 1.0f : 0.0f;
            }
            if (x >= 0.0f) {
                const float z = std::exp(-x);
                return 1.0f / (1.0f + z);
            }
            const float z = std::exp(x);
            return z / (1.0f + z);
        }

        bool matchesIndexedRestName(const std::string_view name, const size_t expected_idx) noexcept {
            constexpr std::string_view kPrefix = "f_rest_";
            if (name.size() <= kPrefix.size() || name.substr(0, kPrefix.size()) != kPrefix) {
                return false;
            }
            const std::string_view digits = name.substr(kPrefix.size());
            if (digits.size() > 1u && digits[0] == '0') {
                return false;
            }
            uint64_t parsed = 0;
            return parseStrictU64(digits, parsed) && parsed == static_cast<uint64_t>(expected_idx);
        }

        bool isCompressedChunkSchema(const ParsedElement& elem,
                                     const std::vector<ParsedProperty>& all_props,
                                     uint32_t& out_float_count) noexcept {
            static constexpr std::array<std::string_view, 18> kChunkFields = {
                "min_x", "min_y", "min_z",
                "max_x", "max_y", "max_z",
                "min_scale_x", "min_scale_y", "min_scale_z",
                "max_scale_x", "max_scale_y", "max_scale_z",
                "min_r", "min_g", "min_b",
                "max_r", "max_g", "max_b"};

            if (elem.name != "chunk") {
                return false;
            }
            const size_t n = elem.prop_count;
            if (n != 12u && n != 18u) {
                return false;
            }
            for (size_t i = 0; i < n; ++i) {
                const auto& p = all_props[elem.prop_begin + i];
                if (p.type != ScalarType::Float32 || p.name != kChunkFields[i]) {
                    return false;
                }
            }
            out_float_count = static_cast<uint32_t>(n);
            return true;
        }

        bool isCompressedVertexSchema(const ParsedElement& elem,
                                      const std::vector<ParsedProperty>& all_props) noexcept {
            static constexpr std::array<std::string_view, 4> kVertexFields = {
                "packed_position", "packed_rotation", "packed_scale", "packed_color"};
            if (elem.name != "vertex" || elem.prop_count != 4u) {
                return false;
            }
            for (size_t i = 0; i < 4u; ++i) {
                const auto& p = all_props[elem.prop_begin + i];
                if (p.type != ScalarType::UInt32 || p.name != kVertexFields[i]) {
                    return false;
                }
            }
            return true;
        }

        bool isCompressedShSchema(const ParsedElement& elem,
                                  const std::vector<ParsedProperty>& all_props,
                                  const uint64_t vertex_count,
                                  uint32_t& out_sh_coeffs) noexcept {
            if (elem.name != "sh" || elem.count != vertex_count) {
                return false;
            }
            const size_t n = elem.prop_count;
            if (n != 9u && n != 24u && n != 45u) {
                return false;
            }
            for (size_t i = 0; i < n; ++i) {
                const auto& p = all_props[elem.prop_begin + i];
                if (p.type != ScalarType::UInt8 || !matchesIndexedRestName(p.name, i)) {
                    return false;
                }
            }
            out_sh_coeffs = static_cast<uint32_t>(n);
            return true;
        }

        bool decodeStandardSplat(const uint8_t* row, const PlyHeaderInfo& h,
                                 GaussianSplat& out) noexcept {
            const float x = readFloatField(row, h.pos_offset[0], h.pos_is_f64[0]);
            const float y = readFloatField(row, h.pos_offset[1], h.pos_is_f64[1]);
            const float z = readFloatField(row, h.pos_offset[2], h.pos_is_f64[2]);
            if (!std::isfinite(x) || !std::isfinite(y) || !std::isfinite(z)) {
                return false;
            }

            const float lsx = readFloatField(row, h.scale_offset[0], h.scale_is_f64[0]);
            const float lsy = readFloatField(row, h.scale_offset[1], h.scale_is_f64[1]);
            const float lsz = readFloatField(row, h.scale_offset[2], h.scale_is_f64[2]);
            if (!std::isfinite(lsx) || !std::isfinite(lsy) || !std::isfinite(lsz)) {
                return false;
            }

            const float rw = readFloatField(row, h.rot_offset[0], h.rot_is_f64[0]);
            const float rx = readFloatField(row, h.rot_offset[1], h.rot_is_f64[1]);
            const float ry = readFloatField(row, h.rot_offset[2], h.rot_is_f64[2]);
            const float rz = readFloatField(row, h.rot_offset[3], h.rot_is_f64[3]);
            if (!std::isfinite(rw) || !std::isfinite(rx) ||
                !std::isfinite(ry) || !std::isfinite(rz)) {
                return false;
            }
            const float norm_sq = rw * rw + rx * rx + ry * ry + rz * rz;
            if (!std::isfinite(norm_sq) || norm_sq <= kMinRotationNormSq) {
                return false;
            }
            const float inv_norm = 1.0f / std::sqrt(norm_sq);

            const float dc0 = readFloatField(row, h.dc_offset[0], h.dc_is_f64[0]);
            const float dc1 = readFloatField(row, h.dc_offset[1], h.dc_is_f64[1]);
            const float dc2 = readFloatField(row, h.dc_offset[2], h.dc_is_f64[2]);
            if (!std::isfinite(dc0) || !std::isfinite(dc1) || !std::isfinite(dc2)) {
                return false;
            }

            const float raw_op = readFloatField(row, h.opacity_offset, h.opacity_is_f64);
            float alpha = 0.0f;
            if (h.opacity_is_linear) {
                if (!std::isfinite(raw_op)) {
                    return false;
                }
                alpha = std::clamp(raw_op, 0.0f, 1.0f);
            } else {
                if (std::isnan(raw_op)) {
                    return false;
                }
                alpha = stableSigmoid(raw_op);
            }
            if (alpha < kMinVisibleOpacity) {
                return false;
            }

            out.x = x;
            out.y = y;
            out.z = z;
            out.qw = rw * inv_norm;
            out.qx = rx * inv_norm;
            out.qy = ry * inv_norm;
            out.qz = rz * inv_norm;
            out.sx = std::exp(std::clamp(lsx, kMinLogScale, kMaxLogScale));
            out.sy = std::exp(std::clamp(lsy, kMinLogScale, kMaxLogScale));
            out.sz = std::exp(std::clamp(lsz, kMinLogScale, kMaxLogScale));
            out.r = std::clamp(0.5f + kShC0 * dc0, 0.0f, 1.0f);
            out.g = std::clamp(0.5f + kShC0 * dc1, 0.0f, 1.0f);
            out.b = std::clamp(0.5f + kShC0 * dc2, 0.0f, 1.0f);
            out.opacity = alpha;
            return true;
        }

        struct CompressedChunk {
            float min_x = 0.0f, min_y = 0.0f, min_z = 0.0f;
            float max_x = 0.0f, max_y = 0.0f, max_z = 0.0f;
            float min_sx = 0.0f, min_sy = 0.0f, min_sz = 0.0f;
            float max_sx = 0.0f, max_sy = 0.0f, max_sz = 0.0f;
            float min_r = 0.0f, min_g = 0.0f, min_b = 0.0f;
            float max_r = 1.0f, max_g = 1.0f, max_b = 1.0f;
            bool has_color_bounds = false;
            bool valid = false;
        };

        CompressedChunk parseCompressedChunk(const uint8_t* raw, const uint32_t float_count) noexcept {
            CompressedChunk c{};
            c.min_x = readF32Le(raw + 0);
            c.min_y = readF32Le(raw + 4);
            c.min_z = readF32Le(raw + 8);
            c.max_x = readF32Le(raw + 12);
            c.max_y = readF32Le(raw + 16);
            c.max_z = readF32Le(raw + 20);
            c.min_sx = readF32Le(raw + 24);
            c.min_sy = readF32Le(raw + 28);
            c.min_sz = readF32Le(raw + 32);
            c.max_sx = readF32Le(raw + 36);
            c.max_sy = readF32Le(raw + 40);
            c.max_sz = readF32Le(raw + 44);

            bool ok = std::isfinite(c.min_x) && std::isfinite(c.min_y) && std::isfinite(c.min_z) &&
                      std::isfinite(c.max_x) && std::isfinite(c.max_y) && std::isfinite(c.max_z) &&
                      std::isfinite(c.min_sx) && std::isfinite(c.min_sy) && std::isfinite(c.min_sz) &&
                      std::isfinite(c.max_sx) && std::isfinite(c.max_sy) && std::isfinite(c.max_sz);

            if (float_count == 18u) {
                c.min_r = readF32Le(raw + 48);
                c.min_g = readF32Le(raw + 52);
                c.min_b = readF32Le(raw + 56);
                c.max_r = readF32Le(raw + 60);
                c.max_g = readF32Le(raw + 64);
                c.max_b = readF32Le(raw + 68);
                c.has_color_bounds = true;
                ok = ok &&
                     std::isfinite(c.min_r) && std::isfinite(c.min_g) && std::isfinite(c.min_b) &&
                     std::isfinite(c.max_r) && std::isfinite(c.max_g) && std::isfinite(c.max_b);
            }
            c.valid = ok;
            return c;
        }

        float lerpF(const float a, const float b, const float t) noexcept {
            return a + (b - a) * t;
        }

        bool decodeCompressedSplat(const uint8_t* row, const CompressedChunk& ch,
                                   GaussianSplat& out) noexcept {
            if (!ch.valid) {
                return false;
            }
            const uint32_t packed_pos = readU32Le(row + 0);
            const uint32_t packed_rot = readU32Le(row + 4);
            const uint32_t packed_scl = readU32Le(row + 8);
            const uint32_t packed_col = readU32Le(row + 12);

            const float alpha = static_cast<float>(packed_col & 0xFFu) / 255.0f;
            if (alpha < kMinVisibleOpacity) {
                return false;
            }

            // 2 / 10 / 10 / 10 largest-component quaternion (WXYZ modes 0..3).
            const uint32_t mode = packed_rot >> 30u;
            const float a = (static_cast<float>((packed_rot >> 20u) & 1023u) / 1023.0f - 0.5f) * kSqrt2;
            const float b = (static_cast<float>((packed_rot >> 10u) & 1023u) / 1023.0f - 0.5f) * kSqrt2;
            const float c = (static_cast<float>(packed_rot & 1023u) / 1023.0f - 0.5f) * kSqrt2;
            const float sum_sq = a * a + b * b + c * c;
            if (!std::isfinite(sum_sq) || sum_sq > kMaxCompressedQuatSumSq) {
                return false;
            }
            const float m = std::sqrt(std::max(0.0f, 1.0f - sum_sq));
            float qw = 1.0f;
            float qx = 0.0f;
            float qy = 0.0f;
            float qz = 0.0f;
            switch (mode) {
            case 0u:
                qw = m;
                qx = a;
                qy = b;
                qz = c;
                break;
            case 1u:
                qw = a;
                qx = m;
                qy = b;
                qz = c;
                break;
            case 2u:
                qw = a;
                qx = b;
                qy = m;
                qz = c;
                break;
            case 3u:
            default:
                qw = a;
                qx = b;
                qy = c;
                qz = m;
                break;
            }
            const float qnorm_sq = qw * qw + qx * qx + qy * qy + qz * qz;
            if (!std::isfinite(qnorm_sq) || qnorm_sq <= kMinRotationNormSq) {
                return false;
            }
            const float inv_qnorm = 1.0f / std::sqrt(qnorm_sq);

            // 11 / 10 / 11 position interpolation.
            const float px = static_cast<float>((packed_pos >> 21u) & 2047u) / 2047.0f;
            const float py = static_cast<float>((packed_pos >> 11u) & 1023u) / 1023.0f;
            const float pz = static_cast<float>(packed_pos & 2047u) / 2047.0f;
            const float x = lerpF(ch.min_x, ch.max_x, px);
            const float y = lerpF(ch.min_y, ch.max_y, py);
            const float z = lerpF(ch.min_z, ch.max_z, pz);
            if (!std::isfinite(x) || !std::isfinite(y) || !std::isfinite(z)) {
                return false;
            }

            // 11 / 10 / 11 log-scale interpolation -> exp.
            const float sx_u = static_cast<float>((packed_scl >> 21u) & 2047u) / 2047.0f;
            const float sy_u = static_cast<float>((packed_scl >> 11u) & 1023u) / 1023.0f;
            const float sz_u = static_cast<float>(packed_scl & 2047u) / 2047.0f;
            const float lsx = lerpF(ch.min_sx, ch.max_sx, sx_u);
            const float lsy = lerpF(ch.min_sy, ch.max_sy, sy_u);
            const float lsz = lerpF(ch.min_sz, ch.max_sz, sz_u);
            if (!std::isfinite(lsx) || !std::isfinite(lsy) || !std::isfinite(lsz)) {
                return false;
            }

            // 8 / 8 / 8 / 8 linear RGBA (already linear color + linear alpha — no SH or sigmoid!).
            float r = static_cast<float>((packed_col >> 24u) & 0xFFu) / 255.0f;
            float g = static_cast<float>((packed_col >> 16u) & 0xFFu) / 255.0f;
            float b_ch = static_cast<float>((packed_col >> 8u) & 0xFFu) / 255.0f;
            if (ch.has_color_bounds) {
                r = lerpF(ch.min_r, ch.max_r, r);
                g = lerpF(ch.min_g, ch.max_g, g);
                b_ch = lerpF(ch.min_b, ch.max_b, b_ch);
            }
            if (!std::isfinite(r) || !std::isfinite(g) || !std::isfinite(b_ch)) {
                return false;
            }

            out.x = x;
            out.y = y;
            out.z = z;
            out.qw = qw * inv_qnorm;
            out.qx = qx * inv_qnorm;
            out.qy = qy * inv_qnorm;
            out.qz = qz * inv_qnorm;
            out.sx = std::exp(std::clamp(lsx, kMinLogScale, kMaxLogScale));
            out.sy = std::exp(std::clamp(lsy, kMinLogScale, kMaxLogScale));
            out.sz = std::exp(std::clamp(lsz, kMinLogScale, kMaxLogScale));
            out.r = std::clamp(r, 0.0f, 1.0f);
            out.g = std::clamp(g, 0.0f, 1.0f);
            out.b = std::clamp(b_ch, 0.0f, 1.0f);
            out.opacity = alpha;
            return true;
        }

        struct ImportanceEntry {
            float importance = 0.0f;
            uint64_t vertex_id = 0;
            GaussianSplat splat{};
        };

        struct SpatialCellEntry {
            bool occupied = false;
            ImportanceEntry entry{};
        };

        bool entryBeats(const ImportanceEntry& a, const ImportanceEntry& b) noexcept {
            if (a.importance != b.importance) {
                return a.importance > b.importance;
            }
            return a.vertex_id < b.vertex_id;
        }

        // Min-heap comparator: smallest importance at root (tie-break by larger vertex_id
        // so lower vertex_id wins deterministically).
        struct MinImportanceCompare {
            bool operator()(const ImportanceEntry& a, const ImportanceEntry& b) const noexcept {
                return entryBeats(a, b);
            }
        };

        float computeImportance(const GaussianSplat& s) noexcept {
            const float a0 = s.sx * s.sy;
            const float a1 = s.sy * s.sz;
            const float a2 = s.sx * s.sz;
            const float area = std::max({a0, a1, a2});
            const float imp = s.opacity * area;
            return std::isfinite(imp) ? imp : 0.0f;
        }

        uint64_t mulDivU64(const uint64_t value, const uint64_t num, const uint64_t den) noexcept {
            const uint64_t q = value / den;
            const uint64_t r = value % den;
            return q * num + (r * num) / den;
        }

        // Calls fn(start_vertex, count) for each contiguous read block with zero heap
        // allocation and overflow-free 64-bit stratum indexing.
        template <typename Fn>
        bool forEachReadBlock(const uint64_t vertex_count,
                              const uint64_t max_candidates,
                              const uint64_t max_verts_per_read,
                              Fn&& fn) {
            if (vertex_count == 0u || max_candidates == 0u || max_verts_per_read == 0u) {
                return true;
            }
            if (vertex_count <= max_candidates) {
                uint64_t cur = 0;
                while (cur < vertex_count) {
                    const uint64_t n = std::min(max_verts_per_read, vertex_count - cur);
                    if (!fn(cur, n)) {
                        return false;
                    }
                    cur += n;
                }
                return true;
            }

            constexpr uint64_t kTargetStrata = 1024ull;
            const uint64_t num_strata = std::min(kTargetStrata, max_candidates);
            const uint64_t base_per_stratum = std::max<uint64_t>(1ull, max_candidates / num_strata);
            constexpr double kGoldenRatioConj = 0.6180339887498948482;

            for (uint64_t s = 0; s < num_strata; ++s) {
                const uint64_t s_start = mulDivU64(vertex_count, s, num_strata);
                const uint64_t s_end = mulDivU64(vertex_count, s + 1ull, num_strata);
                if (s_end <= s_start) {
                    continue;
                }
                const uint64_t span = s_end - s_start;
                const uint64_t take = std::min(base_per_stratum, span);
                uint64_t offset = 0;
                if (span > take) {
                    const double phase = std::fmod(static_cast<double>(s) * kGoldenRatioConj, 1.0);
                    offset = static_cast<uint64_t>(phase * static_cast<double>(span - take));
                }
                uint64_t cur = s_start + offset;
                uint64_t rem = take;
                while (rem > 0u) {
                    const uint64_t n = std::min(max_verts_per_read, rem);
                    if (!fn(cur, n)) {
                        return false;
                    }
                    cur += n;
                    rem -= n;
                }
            }
            return true;
        }

        struct SpatialGridBounds {
            double min_x = -1.0, min_y = -1.0, min_z = -1.0;
            double inv_span_x = 0.5, inv_span_y = 0.5, inv_span_z = 0.5;
        };

        struct AxisBucket {
            uint32_t count = 0u;
            float min_v = std::numeric_limits<float>::infinity();
            float max_v = -std::numeric_limits<float>::infinity();
        };

        constexpr size_t kAxisHistBits = 12u;
        constexpr size_t kAxisHistBuckets = size_t{1u} << kAxisHistBits; // 4096 buckets / axis

        size_t floatToHistBucket(float v) noexcept {
            if (v == 0.0f) {
                v = 0.0f; // canonicalize -0.0f to +0.0f for order invariance
            }
            uint32_t bits = 0;
            std::memcpy(&bits, &v, sizeof(bits));
            const uint32_t mask = (bits & 0x80000000u) ? 0xFFFFFFFFu : 0x80000000u;
            const uint32_t ordered = bits ^ mask;
            return static_cast<size_t>(ordered >> (32u - kAxisHistBits));
        }

        void addAxisSample(AxisBucket* axis_hist, float v) noexcept {
            if (v == 0.0f) {
                v = 0.0f;
            }
            auto& b = axis_hist[floatToHistBucket(v)];
            ++b.count;
            if (v < b.min_v) {
                b.min_v = v;
            }
            if (v > b.max_v) {
                b.max_v = v;
            }
        }

        void extractAxisBounds(const AxisBucket* axis_hist, const uint64_t total_count,
                               double& out_lo, double& out_hi) noexcept {
            const uint64_t lo_rank = static_cast<uint64_t>(
                std::lround(0.02 * static_cast<double>(total_count - 1ull)));
            const uint64_t hi_rank = static_cast<uint64_t>(
                std::lround(0.98 * static_cast<double>(total_count - 1ull)));
            uint64_t prefix = 0;
            bool found_lo = false;
            out_lo = -1.0;
            out_hi = 1.0;
            for (size_t i = 0; i < kAxisHistBuckets; ++i) {
                const auto& b = axis_hist[i];
                if (b.count == 0u) {
                    continue;
                }
                prefix += b.count;
                if (!found_lo && prefix > lo_rank) {
                    out_lo = static_cast<double>(b.min_v);
                    found_lo = true;
                }
                if (prefix > hi_rank) {
                    out_hi = static_cast<double>(b.max_v);
                    break;
                }
            }
        }

        // Exact validity + position extraction matching decodeStandardSplat() without
        // transcendental scale/quaternion normalization overhead in the bounds pass.
        bool decodeStandardPositionIfValid(const uint8_t* row, const PlyHeaderInfo& h,
                                           float& out_x, float& out_y, float& out_z) noexcept {
            const float x = readFloatField(row, h.pos_offset[0], h.pos_is_f64[0]);
            const float y = readFloatField(row, h.pos_offset[1], h.pos_is_f64[1]);
            const float z = readFloatField(row, h.pos_offset[2], h.pos_is_f64[2]);
            if (!std::isfinite(x) || !std::isfinite(y) || !std::isfinite(z)) {
                return false;
            }

            const float lsx = readFloatField(row, h.scale_offset[0], h.scale_is_f64[0]);
            const float lsy = readFloatField(row, h.scale_offset[1], h.scale_is_f64[1]);
            const float lsz = readFloatField(row, h.scale_offset[2], h.scale_is_f64[2]);
            if (!std::isfinite(lsx) || !std::isfinite(lsy) || !std::isfinite(lsz)) {
                return false;
            }

            const float rw = readFloatField(row, h.rot_offset[0], h.rot_is_f64[0]);
            const float rx = readFloatField(row, h.rot_offset[1], h.rot_is_f64[1]);
            const float ry = readFloatField(row, h.rot_offset[2], h.rot_is_f64[2]);
            const float rz = readFloatField(row, h.rot_offset[3], h.rot_is_f64[3]);
            if (!std::isfinite(rw) || !std::isfinite(rx) ||
                !std::isfinite(ry) || !std::isfinite(rz)) {
                return false;
            }
            const float norm_sq = rw * rw + rx * rx + ry * ry + rz * rz;
            if (!std::isfinite(norm_sq) || norm_sq <= kMinRotationNormSq) {
                return false;
            }

            const float dc0 = readFloatField(row, h.dc_offset[0], h.dc_is_f64[0]);
            const float dc1 = readFloatField(row, h.dc_offset[1], h.dc_is_f64[1]);
            const float dc2 = readFloatField(row, h.dc_offset[2], h.dc_is_f64[2]);
            if (!std::isfinite(dc0) || !std::isfinite(dc1) || !std::isfinite(dc2)) {
                return false;
            }

            const float raw_op = readFloatField(row, h.opacity_offset, h.opacity_is_f64);
            if (h.opacity_is_linear) {
                if (!std::isfinite(raw_op) || std::clamp(raw_op, 0.0f, 1.0f) < kMinVisibleOpacity) {
                    return false;
                }
            } else {
                if (std::isnan(raw_op)) {
                    return false;
                }
                if (raw_op < -5.54f) {
                    return false;
                }
                if (raw_op <= -5.53f && stableSigmoid(raw_op) < kMinVisibleOpacity) {
                    return false;
                }
            }

            out_x = x;
            out_y = y;
            out_z = z;
            return true;
        }

        // Exact validity + position extraction matching decodeCompressedSplat() without
        // transcendental scale/quaternion normalization overhead in the bounds pass.
        bool decodeCompressedPositionIfValid(const uint8_t* row, const CompressedChunk& ch,
                                             float& out_x, float& out_y, float& out_z) noexcept {
            if (!ch.valid) {
                return false;
            }
            const uint32_t packed_pos = readU32Le(row + 0);
            const uint32_t packed_rot = readU32Le(row + 4);
            const uint32_t packed_scl = readU32Le(row + 8);
            const uint32_t packed_col = readU32Le(row + 12);

            if ((packed_col & 0xFFu) == 0u) {
                return false;
            }

            const float a = (static_cast<float>((packed_rot >> 20u) & 1023u) / 1023.0f - 0.5f) * kSqrt2;
            const float b = (static_cast<float>((packed_rot >> 10u) & 1023u) / 1023.0f - 0.5f) * kSqrt2;
            const float c = (static_cast<float>(packed_rot & 1023u) / 1023.0f - 0.5f) * kSqrt2;
            const float sum_sq = a * a + b * b + c * c;
            if (!std::isfinite(sum_sq) || sum_sq > kMaxCompressedQuatSumSq) {
                return false;
            }

            const float px = static_cast<float>((packed_pos >> 21u) & 2047u) / 2047.0f;
            const float py = static_cast<float>((packed_pos >> 11u) & 1023u) / 1023.0f;
            const float pz = static_cast<float>(packed_pos & 2047u) / 2047.0f;
            const float x = lerpF(ch.min_x, ch.max_x, px);
            const float y = lerpF(ch.min_y, ch.max_y, py);
            const float z = lerpF(ch.min_z, ch.max_z, pz);
            if (!std::isfinite(x) || !std::isfinite(y) || !std::isfinite(z)) {
                return false;
            }

            const float sx_u = static_cast<float>((packed_scl >> 21u) & 2047u) / 2047.0f;
            const float sy_u = static_cast<float>((packed_scl >> 11u) & 1023u) / 1023.0f;
            const float sz_u = static_cast<float>(packed_scl & 2047u) / 2047.0f;
            if (!std::isfinite(lerpF(ch.min_sx, ch.max_sx, sx_u)) ||
                !std::isfinite(lerpF(ch.min_sy, ch.max_sy, sy_u)) ||
                !std::isfinite(lerpF(ch.min_sz, ch.max_sz, sz_u))) {
                return false;
            }

            if (ch.has_color_bounds) {
                const float r = static_cast<float>((packed_col >> 24u) & 0xFFu) / 255.0f;
                const float g = static_cast<float>((packed_col >> 16u) & 0xFFu) / 255.0f;
                const float b_ch = static_cast<float>((packed_col >> 8u) & 0xFFu) / 255.0f;
                if (!std::isfinite(lerpF(ch.min_r, ch.max_r, r)) ||
                    !std::isfinite(lerpF(ch.min_g, ch.max_g, g)) ||
                    !std::isfinite(lerpF(ch.min_b, ch.max_b, b_ch))) {
                    return false;
                }
            }

            out_x = x;
            out_y = y;
            out_z = z;
            return true;
        }

        // Order-independent O(1)-memory spatial bounds reduction over the EXACT scheduled
        // candidate population, reusing the already-sized streaming vertex and chunk buffers.
        PlyReadStatus computeCandidateSpatialBounds(ByteReader& reader,
                                                    const PlyHeaderInfo& header,
                                                    const uint64_t max_candidates,
                                                    const uint64_t max_verts_per_read,
                                                    std::vector<uint8_t>& stream_buf,
                                                    std::vector<uint8_t>& chunk_buf,
                                                    const size_t chunk_stride,
                                                    MemoryBudget& budget,
                                                    const Deadline& deadline,
                                                    SpatialGridBounds& out_bounds,
                                                    uint64_t& out_valid_count) {
            out_bounds = {};
            out_valid_count = 0;

            ScopedMemoryCharge hist_charge;
            std::vector<AxisBucket> hist;
            const size_t hist_entries = 3u * kAxisHistBuckets;
            const size_t hist_bytes = hist_entries * sizeof(AxisBucket);
            if (!hist_charge.acquire(budget, hist_bytes)) {
                return PlyReadStatus::OutOfMemory;
            }
            try {
                hist.resize(hist_entries);
            } catch (const std::bad_alloc&) {
                return PlyReadStatus::OutOfMemory;
            }

            AxisBucket* hist_x = hist.data();
            AxisBucket* hist_y = hist.data() + kAxisHistBuckets;
            AxisBucket* hist_z = hist.data() + 2u * kAxisHistBuckets;

            PlyReadStatus loop_status = PlyReadStatus::Ok;
            uint64_t valid_count = 0;

            forEachReadBlock(
                header.vertex_count, max_candidates, max_verts_per_read,
                [&](const uint64_t start_vertex, const uint64_t count) -> bool {
                    if (deadline.expired()) {
                        loop_status = PlyReadStatus::Timeout;
                        return false;
                    }

                    const uint64_t byte_off = header.vertex_offset + start_vertex * header.vertex_stride;
                    const size_t byte_len = static_cast<size_t>(count * header.vertex_stride);
                    if (byte_len > stream_buf.size()) {
                        loop_status = PlyReadStatus::OutOfMemory;
                        return false;
                    }
                    if (!reader.readAt(byte_off, stream_buf.data(), byte_len)) {
                        loop_status = PlyReadStatus::IoError;
                        return false;
                    }

                    uint64_t first_chunk = 0;
                    if (header.kind == PlyFormatKind::Compressed3DGS) {
                        if (deadline.expired()) {
                            loop_status = PlyReadStatus::Timeout;
                            return false;
                        }
                        first_chunk = start_vertex / kPlyCompressedChunkVertices;
                        const uint64_t last_chunk =
                            (start_vertex + count - 1ull) / kPlyCompressedChunkVertices;
                        const size_t n_chunks = static_cast<size_t>(last_chunk - first_chunk + 1ull);
                        if (n_chunks * chunk_stride > chunk_buf.size()) {
                            loop_status = PlyReadStatus::OutOfMemory;
                            return false;
                        }
                        if (!reader.readAt(header.chunk_offset + first_chunk * chunk_stride,
                                           chunk_buf.data(), n_chunks * chunk_stride)) {
                            loop_status = PlyReadStatus::IoError;
                            return false;
                        }
                    }

                    uint64_t cached_chunk = std::numeric_limits<uint64_t>::max();
                    CompressedChunk ch{};
                    for (uint64_t i = 0; i < count; ++i) {
                        if ((i & 1023u) == 0u && deadline.expired()) {
                            loop_status = PlyReadStatus::Timeout;
                            return false;
                        }
                        const uint8_t* row = stream_buf.data() + static_cast<size_t>(i) * header.vertex_stride;
                        float sx = 0.0f;
                        float sy = 0.0f;
                        float sz = 0.0f;
                        bool ok = false;
                        if (header.kind == PlyFormatKind::Standard3DGS) {
                            ok = decodeStandardPositionIfValid(row, header, sx, sy, sz);
                        } else {
                            const uint64_t ci = (start_vertex + i) / kPlyCompressedChunkVertices;
                            if (ci != cached_chunk) {
                                ch = parseCompressedChunk(
                                    chunk_buf.data() + static_cast<size_t>(ci - first_chunk) * chunk_stride,
                                    header.chunk_float_count);
                                cached_chunk = ci;
                            }
                            ok = decodeCompressedPositionIfValid(row, ch, sx, sy, sz);
                        }
                        if (ok) {
                            addAxisSample(hist_x, sx);
                            addAxisSample(hist_y, sy);
                            addAxisSample(hist_z, sz);
                            ++valid_count;
                        }
                    }
                    return true;
                });

            if (loop_status != PlyReadStatus::Ok) {
                releaseVectorWithCharge(hist, hist_charge);
                return loop_status;
            }
            if (deadline.expired()) {
                releaseVectorWithCharge(hist, hist_charge);
                return PlyReadStatus::Timeout;
            }

            out_valid_count = valid_count;
            if (valid_count > 0u) {
                double lo_x = 0.0, hi_x = 0.0;
                double lo_y = 0.0, hi_y = 0.0;
                double lo_z = 0.0, hi_z = 0.0;
                extractAxisBounds(hist_x, valid_count, lo_x, hi_x);
                extractAxisBounds(hist_y, valid_count, lo_y, hi_y);
                extractAxisBounds(hist_z, valid_count, lo_z, hi_z);
                out_bounds.min_x = lo_x;
                out_bounds.min_y = lo_y;
                out_bounds.min_z = lo_z;
                out_bounds.inv_span_x = 1.0 / std::max(hi_x - lo_x, 1e-3);
                out_bounds.inv_span_y = 1.0 / std::max(hi_y - lo_y, 1e-3);
                out_bounds.inv_span_z = 1.0 / std::max(hi_z - lo_z, 1e-3);
            }

            releaseVectorWithCharge(hist, hist_charge);
            return PlyReadStatus::Ok;
        }

        size_t spatialCellIndex(const GaussianSplat& s, const SpatialGridBounds& b,
                                const size_t grid_dim) noexcept {
            auto quant = [&](const double v, const double lo, const double inv_span) noexcept -> size_t {
                const double norm = std::clamp((v - lo) * inv_span, 0.0, 1.0);
                const size_t q = static_cast<size_t>(std::floor(norm * static_cast<double>(grid_dim)));
                return std::min(q, grid_dim - 1u);
            };
            const size_t gx = quant(static_cast<double>(s.x), b.min_x, b.inv_span_x);
            const size_t gy = quant(static_cast<double>(s.y), b.min_y, b.inv_span_y);
            const size_t gz = quant(static_cast<double>(s.z), b.min_z, b.inv_span_z);
            return (gz * grid_dim + gy) * grid_dim + gx;
        }

    } // namespace

    PlyReadStatus parsePlyHeader(ByteReader& reader,
                                 PlyHeaderInfo& out_header,
                                 std::string* out_error,
                                 MemoryBudget* budget,
                                 const Deadline* deadline) {
        out_header = {};
        if (out_error != nullptr) {
            out_error->clear();
        }

        try {
            if (deadline != nullptr && deadline->expired()) {
                setError(out_error, "PLY header parsing timed out");
                return PlyReadStatus::Timeout;
            }

            uint64_t file_size = 0;
            if (!reader.size(file_size)) {
                setError(out_error, "failed to query PLY file size");
                return PlyReadStatus::IoError;
            }
            if (file_size < 16u) {
                setError(out_error, "file is too small to be a PLY");
                return PlyReadStatus::InvalidFormat;
            }

            MemoryBudget local_budget(kPlyMaxWorkingMemoryBytes);
            MemoryBudget& active_budget = (budget != nullptr) ? *budget : local_budget;

            const size_t header_read = static_cast<size_t>(
                std::min<uint64_t>(file_size, static_cast<uint64_t>(kMaxPlyHeaderBytes)));

            ScopedMemoryCharge raw_charge;
            std::vector<uint8_t> raw;
            if (!raw_charge.acquire(active_budget, header_read)) {
                setError(out_error, "PLY header buffer exceeds memory budget");
                return PlyReadStatus::OutOfMemory;
            }
            raw.resize(header_read);

            if (deadline != nullptr && deadline->expired()) {
                setError(out_error, "PLY header parsing timed out");
                return PlyReadStatus::Timeout;
            }
            if (!reader.readAt(0, raw.data(), raw.size())) {
                setError(out_error, "failed to read PLY header");
                return PlyReadStatus::IoError;
            }

            // Exact magic: "ply\n" or "ply\r\n".
            size_t header_start = 0;
            if (header_read >= 4u && std::memcmp(raw.data(), "ply\n", 4) == 0) {
                header_start = 4u;
            } else if (header_read >= 5u && std::memcmp(raw.data(), "ply\r\n", 5) == 0) {
                header_start = 5u;
            } else {
                setError(out_error, "missing PLY magic header");
                return PlyReadStatus::InvalidFormat;
            }

            // Pre-scan header lines (zero allocations) to validate termination/NULs and count
            // property directives so the property vector can be charged with exact capacity.
            size_t prop_directive_count = 0;
            size_t scan_pos = header_start;
            size_t line_idx = 0;
            bool found_end_header = false;
            while (scan_pos < header_read) {
                if ((line_idx++ & 63u) == 0u && deadline != nullptr && deadline->expired()) {
                    setError(out_error, "PLY header parsing timed out");
                    return PlyReadStatus::Timeout;
                }
                const size_t line_start = scan_pos;
                size_t nl = scan_pos;
                while (nl < header_read && raw[nl] != '\n') {
                    if (raw[nl] == 0u) {
                        setError(out_error, "embedded NUL byte in PLY header");
                        return PlyReadStatus::InvalidFormat;
                    }
                    ++nl;
                }
                if (nl >= header_read) {
                    setError(out_error, "unterminated PLY header within 64 KiB limit");
                    return PlyReadStatus::InvalidFormat;
                }
                size_t line_end = nl;
                if (line_end > line_start && raw[line_end - 1u] == '\r') {
                    --line_end;
                }
                scan_pos = nl + 1u;

                const size_t line_len = line_end - line_start;
                if (line_len > kMaxPlyHeaderLineBytes) {
                    setError(out_error, "PLY header line exceeds maximum length");
                    return PlyReadStatus::InvalidFormat;
                }
                const std::string_view line(
                    reinterpret_cast<const char*>(raw.data() + line_start), line_len);
                if (line == "end_header") {
                    found_end_header = true;
                    break;
                }
                if (extractFirstToken(line) == "property") {
                    ++prop_directive_count;
                    if (prop_directive_count > kMaxPlyElements * kMaxPlyPropertiesPerElement) {
                        setError(out_error, "PLY header exceeds maximum total property count");
                        return PlyReadStatus::InvalidFormat;
                    }
                }
            }
            if (!found_end_header) {
                setError(out_error, "unterminated PLY header within 64 KiB limit");
                return PlyReadStatus::InvalidFormat;
            }

            ScopedMemoryCharge props_charge;
            std::vector<ParsedProperty> all_props;
            if (prop_directive_count > 0u) {
                if (!props_charge.acquire(active_budget, prop_directive_count * sizeof(ParsedProperty))) {
                    setError(out_error, "PLY property table exceeds memory budget");
                    return PlyReadStatus::OutOfMemory;
                }
                all_props.reserve(prop_directive_count);
            }

            std::array<ParsedElement, kMaxPlyElements> elements{};
            size_t element_count = 0;
            std::array<std::string_view, 8> tokens{};
            bool seen_format = false;
            bool seen_end_header = false;
            size_t pos = header_start;
            line_idx = 0;

            while (pos < header_read) {
                if ((line_idx++ & 63u) == 0u && deadline != nullptr && deadline->expired()) {
                    setError(out_error, "PLY header parsing timed out");
                    return PlyReadStatus::Timeout;
                }
                const size_t line_start = pos;
                size_t nl = pos;
                while (nl < header_read && raw[nl] != '\n') {
                    ++nl;
                }
                size_t line_end = nl;
                if (line_end > line_start && raw[line_end - 1u] == '\r') {
                    --line_end;
                }
                pos = nl + 1u;

                const std::string_view line(
                    reinterpret_cast<const char*>(raw.data() + line_start), line_end - line_start);
                if (line == "end_header") {
                    seen_end_header = true;
                    break;
                }

                // Recognize comment and obj_info from the first token BEFORE applying
                // structural token-count limits so multi-word comments are accepted.
                const std::string_view first = extractFirstToken(line);
                if (first.empty() || first == "comment" || first == "obj_info") {
                    continue;
                }

                size_t tok_count = 0;
                if (!splitStructuralTokens(line, tokens, tok_count)) {
                    setError(out_error, "malformed line in PLY header");
                    return PlyReadStatus::InvalidFormat;
                }
                if (tok_count == 0u) {
                    continue;
                }

                const std::string_view keyword = tokens[0];
                if (keyword == "format") {
                    if (seen_format || element_count > 0u) {
                        setError(out_error, "duplicate or misplaced PLY format declaration");
                        return PlyReadStatus::InvalidFormat;
                    }
                    if (tok_count != 3u || tokens[2] != "1.0") {
                        setError(out_error, "unsupported PLY format declaration");
                        return PlyReadStatus::InvalidFormat;
                    }
                    if (tokens[1] != "binary_little_endian") {
                        setError(out_error, "only binary_little_endian 1.0 PLY is supported");
                        return PlyReadStatus::NotGaussianPly;
                    }
                    seen_format = true;
                } else if (keyword == "element") {
                    if (!seen_format || tok_count != 3u) {
                        setError(out_error, "invalid PLY element declaration");
                        return PlyReadStatus::InvalidFormat;
                    }
                    if (element_count >= kMaxPlyElements) {
                        setError(out_error, "PLY exceeds maximum element count");
                        return PlyReadStatus::InvalidFormat;
                    }
                    uint64_t count = 0;
                    if (!parseStrictU64(tokens[2], count)) {
                        setError(out_error, "invalid PLY element count");
                        return PlyReadStatus::InvalidFormat;
                    }
                    for (size_t e = 0; e < element_count; ++e) {
                        if (elements[e].name == tokens[1]) {
                            setError(out_error, "duplicate PLY element name");
                            return PlyReadStatus::InvalidFormat;
                        }
                    }
                    auto& elem = elements[element_count++];
                    elem.name = tokens[1];
                    elem.count = count;
                    elem.stride = 0;
                    elem.byte_offset = 0;
                    elem.prop_begin = all_props.size();
                    elem.prop_count = 0;
                } else if (keyword == "property") {
                    if (element_count == 0u || tok_count < 3u) {
                        setError(out_error, "invalid PLY property declaration");
                        return PlyReadStatus::InvalidFormat;
                    }
                    if (tokens[1] == "list") {
                        setError(out_error, "variable-length list properties are not supported");
                        return PlyReadStatus::NotGaussianPly;
                    }
                    if (tok_count != 3u) {
                        setError(out_error, "invalid scalar PLY property declaration");
                        return PlyReadStatus::InvalidFormat;
                    }
                    auto& elem = elements[element_count - 1u];
                    if (elem.prop_count >= kMaxPlyPropertiesPerElement) {
                        setError(out_error, "PLY element exceeds maximum property count");
                        return PlyReadStatus::InvalidFormat;
                    }
                    const ScalarType type = parseScalarType(tokens[1]);
                    const uint32_t sz = scalarTypeSize(type);
                    if (sz == 0u) {
                        setError(out_error, "unsupported PLY property scalar type");
                        return PlyReadStatus::InvalidFormat;
                    }
                    for (size_t p = 0; p < elem.prop_count; ++p) {
                        if (all_props[elem.prop_begin + p].name == tokens[2]) {
                            setError(out_error, "duplicate PLY property name");
                            return PlyReadStatus::InvalidFormat;
                        }
                    }
                    uint64_t next_stride = 0;
                    if (!checkedAdd(elem.stride, sz, next_stride) ||
                        next_stride > static_cast<uint64_t>(kMaxPlyVertexStrideBytes)) {
                        setError(out_error, "PLY element stride exceeds maximum limit");
                        return PlyReadStatus::InvalidFormat;
                    }
                    ParsedProperty prop{};
                    prop.name = tokens[2];
                    prop.type = type;
                    prop.offset = elem.stride;
                    elem.stride = static_cast<uint32_t>(next_stride);
                    all_props.push_back(prop);
                    ++elem.prop_count;
                } else {
                    setError(out_error, "unrecognized PLY header directive");
                    return PlyReadStatus::InvalidFormat;
                }
            }

            if (deadline != nullptr && deadline->expired()) {
                setError(out_error, "PLY header parsing timed out");
                return PlyReadStatus::Timeout;
            }
            if (!seen_format || !seen_end_header || element_count == 0u) {
                setError(out_error, "incomplete PLY header");
                return PlyReadStatus::InvalidFormat;
            }

            // Verify binary payload byte ranges against physical file size before sampling.
            uint64_t cursor = static_cast<uint64_t>(pos);
            for (size_t e = 0; e < element_count; ++e) {
                auto& elem = elements[e];
                elem.byte_offset = cursor;
                if (elem.count > 0u && elem.stride == 0u) {
                    setError(out_error, "non-empty PLY element has zero stride");
                    return PlyReadStatus::InvalidFormat;
                }
                uint64_t elem_bytes = 0;
                if (!checkedMul(elem.count, elem.stride, elem_bytes) ||
                    !checkedAdd(cursor, elem_bytes, cursor)) {
                    setError(out_error, "PLY payload size overflow");
                    return PlyReadStatus::InvalidFormat;
                }
            }
            if (cursor > file_size) {
                setError(out_error, "PLY payload extends past end of file");
                return PlyReadStatus::InvalidFormat;
            }

            // 1. Check PlayCanvas .compressed.ply schema (18-float or legacy 12-float chunks).
            uint32_t chunk_floats = 0;
            if ((element_count == 2u || element_count == 3u) &&
                isCompressedChunkSchema(elements[0], all_props, chunk_floats) &&
                isCompressedVertexSchema(elements[1], all_props)) {
                const uint64_t vcount = elements[1].count;
                if (vcount == 0u) {
                    setError(out_error, "compressed PLY has zero vertices");
                    return PlyReadStatus::InvalidFormat;
                }
                const uint64_t expected_chunks =
                    (vcount - 1ull) / static_cast<uint64_t>(kPlyCompressedChunkVertices) + 1ull;
                if (elements[0].count != expected_chunks) {
                    setError(out_error, "compressed PLY chunk count does not match vertex count");
                    return PlyReadStatus::InvalidFormat;
                }

                uint32_t sh_coeffs = 0;
                if (element_count == 3u &&
                    !isCompressedShSchema(elements[2], all_props, vcount, sh_coeffs)) {
                    setError(out_error, "unsupported trailing element in compressed PLY");
                    return PlyReadStatus::NotGaussianPly;
                }

                out_header.kind = PlyFormatKind::Compressed3DGS;
                out_header.data_offset = static_cast<uint64_t>(pos);
                out_header.chunk_offset = elements[0].byte_offset;
                out_header.chunk_count = elements[0].count;
                out_header.chunk_float_count = chunk_floats;
                out_header.vertex_offset = elements[1].byte_offset;
                out_header.vertex_count = vcount;
                out_header.vertex_stride = elements[1].stride;
                out_header.has_sh_element = (element_count == 3u);
                out_header.sh_coeff_count = sh_coeffs;
                if (deadline != nullptr && deadline->expired()) {
                    out_header = {};
                    setError(out_error, "PLY header parsing timed out");
                    return PlyReadStatus::Timeout;
                }
                return PlyReadStatus::Ok;
            }

            // 2. Check standard 3DGS PLY schema (rejecting ordinary meshes and point clouds).
            const ParsedElement* vertex_elem = nullptr;
            for (size_t e = 0; e < element_count; ++e) {
                const auto& elem = elements[e];
                if (elem.name == "vertex") {
                    vertex_elem = &elem;
                } else if ((elem.name == "face" || elem.name == "edge") && elem.count > 0u) {
                    setError(out_error, "mesh PLY is not a 3D Gaussian Splat");
                    return PlyReadStatus::NotGaussianPly;
                }
            }
            if (vertex_elem == nullptr || vertex_elem->count == 0u) {
                setError(out_error, "PLY has no vertex element");
                return PlyReadStatus::NotGaussianPly;
            }

            bool has_pos[3] = {};
            bool has_scale[3] = {};
            bool has_rot[4] = {};
            bool has_dc[3] = {};
            bool has_opacity = false;
            bool has_opacity_linear = false;
            uint32_t op_off = 0;
            bool op_f64 = false;
            uint32_t op_lin_off = 0;
            bool op_lin_f64 = false;

            for (size_t p = 0; p < vertex_elem->prop_count; ++p) {
                const auto& prop = all_props[vertex_elem->prop_begin + p];
                auto assignFloat = [&](bool& seen, uint32_t& off, bool& f64) -> bool {
                    if (!isFloatType(prop.type)) {
                        return false;
                    }
                    seen = true;
                    off = prop.offset;
                    f64 = (prop.type == ScalarType::Float64);
                    return true;
                };

                const std::string_view n = prop.name;
                bool ok = true;
                if (n == "x") {
                    ok = assignFloat(has_pos[0], out_header.pos_offset[0], out_header.pos_is_f64[0]);
                } else if (n == "y") {
                    ok = assignFloat(has_pos[1], out_header.pos_offset[1], out_header.pos_is_f64[1]);
                } else if (n == "z") {
                    ok = assignFloat(has_pos[2], out_header.pos_offset[2], out_header.pos_is_f64[2]);
                } else if (n == "scale_0") {
                    ok = assignFloat(has_scale[0], out_header.scale_offset[0], out_header.scale_is_f64[0]);
                } else if (n == "scale_1") {
                    ok = assignFloat(has_scale[1], out_header.scale_offset[1], out_header.scale_is_f64[1]);
                } else if (n == "scale_2") {
                    ok = assignFloat(has_scale[2], out_header.scale_offset[2], out_header.scale_is_f64[2]);
                } else if (n == "rot_0") {
                    ok = assignFloat(has_rot[0], out_header.rot_offset[0], out_header.rot_is_f64[0]);
                } else if (n == "rot_1") {
                    ok = assignFloat(has_rot[1], out_header.rot_offset[1], out_header.rot_is_f64[1]);
                } else if (n == "rot_2") {
                    ok = assignFloat(has_rot[2], out_header.rot_offset[2], out_header.rot_is_f64[2]);
                } else if (n == "rot_3") {
                    ok = assignFloat(has_rot[3], out_header.rot_offset[3], out_header.rot_is_f64[3]);
                } else if (n == "f_dc_0") {
                    ok = assignFloat(has_dc[0], out_header.dc_offset[0], out_header.dc_is_f64[0]);
                } else if (n == "f_dc_1") {
                    ok = assignFloat(has_dc[1], out_header.dc_offset[1], out_header.dc_is_f64[1]);
                } else if (n == "f_dc_2") {
                    ok = assignFloat(has_dc[2], out_header.dc_offset[2], out_header.dc_is_f64[2]);
                } else if (n == "opacity") {
                    ok = assignFloat(has_opacity, op_off, op_f64);
                } else if (n == "opacity_linear") {
                    ok = assignFloat(has_opacity_linear, op_lin_off, op_lin_f64);
                }
                if (!ok) {
                    setError(out_error, "conflicting property type on 3DGS vertex field");
                    return PlyReadStatus::InvalidFormat;
                }
            }

            const bool complete_3dgs =
                has_pos[0] && has_pos[1] && has_pos[2] &&
                has_scale[0] && has_scale[1] && has_scale[2] &&
                has_rot[0] && has_rot[1] && has_rot[2] && has_rot[3] &&
                has_dc[0] && has_dc[1] && has_dc[2] &&
                (has_opacity || has_opacity_linear);

            if (!complete_3dgs) {
                setError(out_error, "PLY is not a 3D Gaussian Splat file");
                return PlyReadStatus::NotGaussianPly;
            }

            out_header.kind = PlyFormatKind::Standard3DGS;
            out_header.data_offset = static_cast<uint64_t>(pos);
            out_header.vertex_offset = vertex_elem->byte_offset;
            out_header.vertex_count = vertex_elem->count;
            out_header.vertex_stride = vertex_elem->stride;
            if (has_opacity_linear) {
                out_header.opacity_offset = op_lin_off;
                out_header.opacity_is_f64 = op_lin_f64;
                out_header.opacity_is_linear = true;
            } else {
                out_header.opacity_offset = op_off;
                out_header.opacity_is_f64 = op_f64;
                out_header.opacity_is_linear = false;
            }
            if (deadline != nullptr && deadline->expired()) {
                out_header = {};
                setError(out_error, "PLY header parsing timed out");
                return PlyReadStatus::Timeout;
            }
            return PlyReadStatus::Ok;
        } catch (const std::bad_alloc&) {
            out_header = {};
            setError(out_error, "failed to allocate PLY header structures");
            return PlyReadStatus::OutOfMemory;
        }
    }

    PlyReadStatus loadPlySplats(ByteReader& reader,
                                const PlyHeaderInfo& header,
                                std::vector<GaussianSplat>& out_splats,
                                ScopedMemoryCharge& out_splats_charge,
                                MemoryBudget& budget,
                                const Deadline& deadline,
                                const PlySampleOptions& options,
                                std::string* out_error) {
        releaseVectorWithCharge(out_splats, out_splats_charge);
        if (out_error != nullptr) {
            out_error->clear();
        }
        if (header.kind == PlyFormatKind::Unknown || header.vertex_count == 0u ||
            header.vertex_stride == 0u) {
            setError(out_error, "invalid PLY header info");
            return PlyReadStatus::InvalidFormat;
        }
        if (deadline.expired()) {
            setError(out_error, "PLY extraction timed out");
            return PlyReadStatus::Timeout;
        }

        const uint64_t max_candidates = std::clamp<uint64_t>(
            options.max_candidate_vertices, 1ull, kMaxPlyCandidateVertices);
        const uint32_t max_retained = std::clamp<uint32_t>(
            options.max_retained_splats, 1u, kMaxPlyRetainedSplats);

        const size_t chunk_stride = static_cast<size_t>(header.chunk_float_count) * sizeof(float);
        uint64_t max_verts_per_read = std::max<uint64_t>(
            1ull, static_cast<uint64_t>(kPlyStreamBufferBytes) / header.vertex_stride);
        if (header.kind == PlyFormatKind::Compressed3DGS) {
            // Keep combined vertex stream + covering chunk buffer strictly <= 1 MiB.
            const uint64_t reserve_for_chunks = static_cast<uint64_t>(chunk_stride) * 2ull;
            const uint64_t avail = (kPlyStreamBufferBytes > reserve_for_chunks)
                                       ? (kPlyStreamBufferBytes - reserve_for_chunks)
                                       : static_cast<uint64_t>(header.vertex_stride);
            const uint64_t denom =
                static_cast<uint64_t>(header.vertex_stride) * kPlyCompressedChunkVertices +
                static_cast<uint64_t>(chunk_stride);
            max_verts_per_read = std::max<uint64_t>(
                1ull, (avail * kPlyCompressedChunkVertices) / denom);
        }

        uint64_t total_candidates = 0;
        uint64_t max_block_verts = 0;
        size_t max_block_chunks = 0;
        forEachReadBlock(header.vertex_count, max_candidates, max_verts_per_read,
                         [&](const uint64_t start_vertex, const uint64_t count) {
                             total_candidates += count;
                             max_block_verts = std::max(max_block_verts, count);
                             if (header.kind == PlyFormatKind::Compressed3DGS) {
                                 const uint64_t c0 = start_vertex / kPlyCompressedChunkVertices;
                                 const uint64_t c1 =
                                     (start_vertex + count - 1ull) / kPlyCompressedChunkVertices;
                                 max_block_chunks = std::max(
                                     max_block_chunks, static_cast<size_t>(c1 - c0 + 1ull));
                             }
                             return true;
                         });
        if (total_candidates == 0u || max_block_verts == 0u) {
            setError(out_error, "empty PLY sampling schedule");
            return PlyReadStatus::InvalidFormat;
        }

        const size_t stream_buf_bytes = static_cast<size_t>(max_block_verts * header.vertex_stride);
        const size_t chunk_buf_bytes = max_block_chunks * chunk_stride;

        // Declare ALL charges BEFORE their corresponding vectors (reverse destruction order).
        ScopedMemoryCharge stream_charge;
        std::vector<uint8_t> stream_buf;
        ScopedMemoryCharge chunk_charge;
        std::vector<uint8_t> chunk_buf;

        if (!stream_charge.acquire(budget, stream_buf_bytes) ||
            !chunk_charge.acquire(budget, chunk_buf_bytes)) {
            setError(out_error, "PLY streaming buffer exceeds memory budget");
            return PlyReadStatus::OutOfMemory;
        }
        try {
            stream_buf.resize(stream_buf_bytes);
            if (chunk_buf_bytes > 0u) {
                chunk_buf.resize(chunk_buf_bytes);
            }
        } catch (const std::bad_alloc&) {
            setError(out_error, "failed to allocate PLY streaming buffer");
            return PlyReadStatus::OutOfMemory;
        }

        const bool direct_retain = (total_candidates <= static_cast<uint64_t>(max_retained));
        size_t grid_dim = 1u;
        size_t grid_cells = 0u;
        SpatialGridBounds grid_bounds{};
        if (!direct_retain) {
            const size_t coverage_cap = std::max<size_t>(1u, static_cast<size_t>(max_retained) / 4u);
            while (grid_dim < 32u &&
                   (grid_dim + 1u) * (grid_dim + 1u) * (grid_dim + 1u) <= coverage_cap) {
                ++grid_dim;
            }
            grid_cells = grid_dim * grid_dim * grid_dim;

            uint64_t valid_candidates = 0;
            const PlyReadStatus bounds_st = computeCandidateSpatialBounds(
                reader, header, max_candidates, max_verts_per_read,
                stream_buf, chunk_buf, chunk_stride, budget, deadline,
                grid_bounds, valid_candidates);
            if (bounds_st != PlyReadStatus::Ok) {
                setError(out_error, bounds_st == PlyReadStatus::Timeout
                                        ? "PLY spatial bounds pass timed out"
                                        : "failed during PLY spatial bounds pass");
                return bounds_st;
            }
            if (valid_candidates == 0u) {
                setError(out_error, "PLY contains no valid visible Gaussian splats");
                return PlyReadStatus::InvalidFormat;
            }
        }

        ScopedMemoryCharge grid_charge;
        std::vector<SpatialCellEntry> spatial_grid;
        ScopedMemoryCharge heap_charge;
        std::vector<ImportanceEntry> importance_heap;

        try {
            if (direct_retain) {
                const size_t direct_bytes = static_cast<size_t>(total_candidates) * sizeof(GaussianSplat);
                if (!out_splats_charge.acquire(budget, direct_bytes)) {
                    setError(out_error, "retained splats exceed memory budget");
                    return PlyReadStatus::OutOfMemory;
                }
                out_splats.reserve(static_cast<size_t>(total_candidates));
            } else {
                const size_t grid_bytes = grid_cells * sizeof(SpatialCellEntry);
                const size_t heap_bytes = static_cast<size_t>(max_retained) * sizeof(ImportanceEntry);
                if (!grid_charge.acquire(budget, grid_bytes) ||
                    !heap_charge.acquire(budget, heap_bytes)) {
                    setError(out_error, "sampling pools exceed memory budget");
                    return PlyReadStatus::OutOfMemory;
                }
                spatial_grid.resize(grid_cells);
                importance_heap.reserve(static_cast<size_t>(max_retained));
            }
        } catch (const std::bad_alloc&) {
            releaseVectorWithCharge(out_splats, out_splats_charge);
            setError(out_error, "failed to allocate splat buffers");
            return PlyReadStatus::OutOfMemory;
        }

        const MinImportanceCompare heap_cmp{};
        auto pushToImportanceHeap = [&](const ImportanceEntry& entry) {
            if (importance_heap.size() < static_cast<size_t>(max_retained)) {
                importance_heap.push_back(entry);
                std::push_heap(importance_heap.begin(), importance_heap.end(), heap_cmp);
            } else if (heap_cmp(entry, importance_heap.front())) {
                std::pop_heap(importance_heap.begin(), importance_heap.end(), heap_cmp);
                importance_heap.back() = entry;
                std::push_heap(importance_heap.begin(), importance_heap.end(), heap_cmp);
            }
        };

        PlyReadStatus loop_status = PlyReadStatus::Ok;

        forEachReadBlock(
            header.vertex_count, max_candidates, max_verts_per_read,
            [&](const uint64_t start_vertex, const uint64_t count) -> bool {
                if (deadline.expired()) {
                    setError(out_error, "PLY reading timed out");
                    loop_status = PlyReadStatus::Timeout;
                    return false;
                }

                const uint64_t byte_off = header.vertex_offset + start_vertex * header.vertex_stride;
                const size_t byte_len = static_cast<size_t>(count * header.vertex_stride);
                if (!reader.readAt(byte_off, stream_buf.data(), byte_len)) {
                    setError(out_error, "failed to read PLY vertex block");
                    loop_status = PlyReadStatus::IoError;
                    return false;
                }

                uint64_t first_chunk = 0;
                if (header.kind == PlyFormatKind::Compressed3DGS) {
                    if (deadline.expired()) {
                        setError(out_error, "PLY reading timed out");
                        loop_status = PlyReadStatus::Timeout;
                        return false;
                    }
                    first_chunk = start_vertex / kPlyCompressedChunkVertices;
                    const uint64_t last_chunk =
                        (start_vertex + count - 1ull) / kPlyCompressedChunkVertices;
                    const size_t n_chunks = static_cast<size_t>(last_chunk - first_chunk + 1ull);
                    const uint64_t c_byte_off = header.chunk_offset + first_chunk * chunk_stride;
                    const size_t c_byte_len = n_chunks * chunk_stride;
                    if (!reader.readAt(c_byte_off, chunk_buf.data(), c_byte_len)) {
                        setError(out_error, "failed to read compressed PLY chunks");
                        loop_status = PlyReadStatus::IoError;
                        return false;
                    }
                }

                uint64_t cached_chunk_idx = std::numeric_limits<uint64_t>::max();
                CompressedChunk active_chunk{};

                for (uint64_t i = 0; i < count; ++i) {
                    if ((i & 1023u) == 0u && deadline.expired()) {
                        setError(out_error, "PLY decoding timed out");
                        loop_status = PlyReadStatus::Timeout;
                        return false;
                    }

                    const uint64_t vert_id = start_vertex + i;
                    const uint8_t* row = stream_buf.data() + static_cast<size_t>(i) * header.vertex_stride;
                    GaussianSplat splat{};
                    bool valid = false;
                    if (header.kind == PlyFormatKind::Standard3DGS) {
                        valid = decodeStandardSplat(row, header, splat);
                    } else {
                        const uint64_t chunk_idx = vert_id / kPlyCompressedChunkVertices;
                        if (chunk_idx != cached_chunk_idx) {
                            const size_t local_c = static_cast<size_t>(chunk_idx - first_chunk);
                            active_chunk = parseCompressedChunk(
                                chunk_buf.data() + local_c * chunk_stride, header.chunk_float_count);
                            cached_chunk_idx = chunk_idx;
                        }
                        valid = decodeCompressedSplat(row, active_chunk, splat);
                    }

                    if (valid) {
                        if (direct_retain) {
                            out_splats.push_back(splat);
                        } else {
                            const ImportanceEntry entry{computeImportance(splat), vert_id, splat};
                            const size_t cell_id = spatialCellIndex(splat, grid_bounds, grid_dim);
                            auto& cell = spatial_grid[cell_id];
                            if (!cell.occupied) {
                                cell.occupied = true;
                                cell.entry = entry;
                            } else if (entryBeats(entry, cell.entry)) {
                                const ImportanceEntry displaced = cell.entry;
                                cell.entry = entry;
                                pushToImportanceHeap(displaced);
                            } else {
                                pushToImportanceHeap(entry);
                            }
                        }
                    }
                }
                return true;
            });

        if (loop_status != PlyReadStatus::Ok) {
            releaseVectorWithCharge(out_splats, out_splats_charge);
            return loop_status;
        }

        // Release streaming read buffers BEFORE finalizing retained splats.
        releaseVectorWithCharge(chunk_buf, chunk_charge);
        releaseVectorWithCharge(stream_buf, stream_charge);

        if (!direct_retain) {
            size_t occupied_cells = 0;
            for (size_t c = 0; c < spatial_grid.size(); ++c) {
                if ((c & 4095u) == 0u && deadline.expired()) {
                    setError(out_error, "PLY retention timed out");
                    return PlyReadStatus::Timeout;
                }
                if (spatial_grid[c].occupied) {
                    ++occupied_cells;
                }
            }

            const size_t remaining_slots =
                (static_cast<size_t>(max_retained) > occupied_cells)
                    ? (static_cast<size_t>(max_retained) - occupied_cells)
                    : 0u;
            const size_t take_from_heap = std::min(remaining_slots, importance_heap.size());

            // In-place deterministic descending heapsort with periodic deadline checks.
            if (take_from_heap > 0u) {
                for (size_t heap_end = importance_heap.size(); heap_end > 1u; --heap_end) {
                    if ((heap_end & 4095u) == 0u && deadline.expired()) {
                        setError(out_error, "PLY importance sorting timed out");
                        return PlyReadStatus::Timeout;
                    }
                    std::pop_heap(importance_heap.begin(),
                                  importance_heap.begin() + static_cast<ptrdiff_t>(heap_end),
                                  heap_cmp);
                }
            }

            const size_t final_count = occupied_cells + take_from_heap;
            if (final_count > 0u) {
                const size_t final_bytes = final_count * sizeof(GaussianSplat);
                if (!out_splats_charge.acquire(budget, final_bytes)) {
                    setError(out_error, "final retained splats exceed memory budget");
                    return PlyReadStatus::OutOfMemory;
                }
                try {
                    out_splats.reserve(final_count);
                } catch (const std::bad_alloc&) {
                    releaseVectorWithCharge(out_splats, out_splats_charge);
                    setError(out_error, "failed to allocate final splat array");
                    return PlyReadStatus::OutOfMemory;
                }
                for (size_t c = 0; c < spatial_grid.size(); ++c) {
                    if ((c & 4095u) == 0u && deadline.expired()) {
                        releaseVectorWithCharge(out_splats, out_splats_charge);
                        setError(out_error, "PLY retention timed out");
                        return PlyReadStatus::Timeout;
                    }
                    if (spatial_grid[c].occupied) {
                        out_splats.push_back(spatial_grid[c].entry.splat);
                    }
                }
                for (size_t k = 0; k < take_from_heap; ++k) {
                    if ((k & 4095u) == 0u && deadline.expired()) {
                        releaseVectorWithCharge(out_splats, out_splats_charge);
                        setError(out_error, "PLY retention timed out");
                        return PlyReadStatus::Timeout;
                    }
                    out_splats.push_back(importance_heap[k].splat);
                }
            }
            releaseVectorWithCharge(importance_heap, heap_charge);
            releaseVectorWithCharge(spatial_grid, grid_charge);
        }

        if (deadline.expired()) {
            releaseVectorWithCharge(out_splats, out_splats_charge);
            setError(out_error, "PLY extraction timed out");
            return PlyReadStatus::Timeout;
        }
        if (out_splats.empty()) {
            releaseVectorWithCharge(out_splats, out_splats_charge);
            setError(out_error, "PLY contains no valid visible Gaussian splats");
            return PlyReadStatus::InvalidFormat;
        }
        return PlyReadStatus::Ok;
    }

} // namespace lfs::thumbnail
