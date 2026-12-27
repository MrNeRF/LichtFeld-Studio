/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "core/limits.hpp"
#include "core/ply_reader.hpp"
#include "core/ply_thumbnail.hpp"
#include "core/splat_rasterizer.hpp"
#include "core/stream.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

namespace {

    using namespace lfs::thumbnail;

    constexpr float kShC0 = 0.28209479177387814f;
    constexpr float kInvSqrt2 = 0.7071067811865475244f;

    void appendU32Le(std::vector<uint8_t>& out, const uint32_t v) {
        out.push_back(static_cast<uint8_t>(v & 0xFFu));
        out.push_back(static_cast<uint8_t>((v >> 8) & 0xFFu));
        out.push_back(static_cast<uint8_t>((v >> 16) & 0xFFu));
        out.push_back(static_cast<uint8_t>((v >> 24) & 0xFFu));
    }

    void appendF32Le(std::vector<uint8_t>& out, const float v) {
        uint32_t bits = 0;
        std::memcpy(&bits, &v, sizeof(bits));
        appendU32Le(out, bits);
    }

    void appendF64Le(std::vector<uint8_t>& out, const double v) {
        uint64_t bits = 0;
        std::memcpy(&bits, &v, sizeof(bits));
        appendU32Le(out, static_cast<uint32_t>(bits & 0xFFFFFFFFull));
        appendU32Le(out, static_cast<uint32_t>(bits >> 32));
    }

    struct RawStandardSplat {
        float x = 0.0f, y = 0.0f, z = 0.0f;
        float dc0 = 0.0f, dc1 = 0.0f, dc2 = 0.0f;
        float opacity = 4.0f; // logit (or linear when use_linear_opacity=true)
        float lsx = -1.5f, lsy = -1.5f, lsz = -1.5f;
        float rw = 1.0f, rx = 0.0f, ry = 0.0f, rz = 0.0f;
    };

    float colorToDc(const float c) {
        return (c - 0.5f) / kShC0;
    }

    float linearToLogit(const float a) {
        const float clamped = std::clamp(a, 1e-5f, 1.0f - 1e-5f);
        return std::log(clamped / (1.0f - clamped));
    }

    std::vector<uint8_t> buildStandardPly(const std::vector<RawStandardSplat>& splats,
                                          const bool reordered = false,
                                          const bool use_linear_opacity = false,
                                          const bool include_both_opacities = false) {
        std::string hdr = "ply\nformat binary_little_endian 1.0\n";
        hdr += "element vertex " + std::to_string(splats.size()) + "\n";
        if (reordered) {
            hdr += "property float rot_3\nproperty float scale_2\nproperty double z\n";
            hdr += "property float f_dc_2\nproperty float nx\nproperty float rot_0\n";
            hdr += "property float f_dc_0\nproperty double y\nproperty float scale_0\n";
            hdr += "property float f_rest_0\nproperty float rot_2\nproperty double x\n";
            hdr += "property float scale_1\nproperty float f_dc_1\nproperty float rot_1\n";
            if (include_both_opacities) {
                hdr += "property float opacity\nproperty float opacity_linear\n";
            } else if (use_linear_opacity) {
                hdr += "property float opacity_linear\n";
            } else {
                hdr += "property float opacity\n";
            }
        } else {
            hdr += "property float x\nproperty float y\nproperty float z\n";
            hdr += "property float f_dc_0\nproperty float f_dc_1\nproperty float f_dc_2\n";
            if (include_both_opacities) {
                hdr += "property float opacity\nproperty float opacity_linear\n";
            } else if (use_linear_opacity) {
                hdr += "property float opacity_linear\n";
            } else {
                hdr += "property float opacity\n";
            }
            hdr += "property float scale_0\nproperty float scale_1\nproperty float scale_2\n";
            hdr += "property float rot_0\nproperty float rot_1\nproperty float rot_2\nproperty float rot_3\n";
        }
        hdr += "end_header\n";

        std::vector<uint8_t> out(hdr.begin(), hdr.end());
        for (const auto& s : splats) {
            if (reordered) {
                appendF32Le(out, s.rz);
                appendF32Le(out, s.lsz);
                appendF64Le(out, static_cast<double>(s.z));
                appendF32Le(out, s.dc2);
                appendF32Le(out, 0.0f); // nx
                appendF32Le(out, s.rw);
                appendF32Le(out, s.dc0);
                appendF64Le(out, static_cast<double>(s.y));
                appendF32Le(out, s.lsx);
                appendF32Le(out, 0.25f); // f_rest_0
                appendF32Le(out, s.ry);
                appendF64Le(out, static_cast<double>(s.x));
                appendF32Le(out, s.lsy);
                appendF32Le(out, s.dc1);
                appendF32Le(out, s.rx);
                if (include_both_opacities) {
                    appendF32Le(out, -10.0f); // ignored logit opacity
                    appendF32Le(out, s.opacity);
                } else {
                    appendF32Le(out, s.opacity);
                }
            } else {
                appendF32Le(out, s.x);
                appendF32Le(out, s.y);
                appendF32Le(out, s.z);
                appendF32Le(out, s.dc0);
                appendF32Le(out, s.dc1);
                appendF32Le(out, s.dc2);
                if (include_both_opacities) {
                    appendF32Le(out, -10.0f);
                    appendF32Le(out, s.opacity);
                } else {
                    appendF32Le(out, s.opacity);
                }
                appendF32Le(out, s.lsx);
                appendF32Le(out, s.lsy);
                appendF32Le(out, s.lsz);
                appendF32Le(out, s.rw);
                appendF32Le(out, s.rx);
                appendF32Le(out, s.ry);
                appendF32Le(out, s.rz);
            }
        }
        return out;
    }

    uint32_t pack111011(const float x, const float y, const float z) {
        const uint32_t ix = static_cast<uint32_t>(std::lround(std::clamp(x, 0.0f, 1.0f) * 2047.0f));
        const uint32_t iy = static_cast<uint32_t>(std::lround(std::clamp(y, 0.0f, 1.0f) * 1023.0f));
        const uint32_t iz = static_cast<uint32_t>(std::lround(std::clamp(z, 0.0f, 1.0f) * 2047.0f));
        return (ix << 21u) | (iy << 11u) | iz;
    }

    uint32_t pack8888(const float r, const float g, const float b, const float a) {
        const uint32_t ir = static_cast<uint32_t>(std::lround(std::clamp(r, 0.0f, 1.0f) * 255.0f));
        const uint32_t ig = static_cast<uint32_t>(std::lround(std::clamp(g, 0.0f, 1.0f) * 255.0f));
        const uint32_t ib = static_cast<uint32_t>(std::lround(std::clamp(b, 0.0f, 1.0f) * 255.0f));
        const uint32_t ia = static_cast<uint32_t>(std::lround(std::clamp(a, 0.0f, 1.0f) * 255.0f));
        return (ir << 24u) | (ig << 16u) | (ib << 8u) | ia;
    }

    uint32_t packQuatWxyz(float w, float x, float y, float z) {
        const float n = std::sqrt(w * w + x * x + y * y + z * z);
        w /= n;
        x /= n;
        y /= n;
        z /= n;
        std::array<float, 4> q = {w, x, y, z};
        uint32_t mode = 0;
        for (uint32_t i = 1; i < 4; ++i) {
            if (std::abs(q[i]) > std::abs(q[mode])) {
                mode = i;
            }
        }
        if (q[mode] < 0.0f) {
            for (float& v : q) {
                v = -v;
            }
        }
        std::array<float, 3> rem{};
        size_t k = 0;
        for (uint32_t i = 0; i < 4; ++i) {
            if (i != mode) {
                rem[k++] = q[i];
            }
        }
        auto enc10 = [](const float v) -> uint32_t {
            const float u = std::clamp(v * kInvSqrt2 + 0.5f, 0.0f, 1.0f);
            return static_cast<uint32_t>(std::lround(u * 1023.0f)) & 1023u;
        };
        return (mode << 30u) | (enc10(rem[0]) << 20u) | (enc10(rem[1]) << 10u) | enc10(rem[2]);
    }

    struct CompressedInputSplat {
        float x = 0.0f, y = 0.0f, z = 0.0f;
        float qw = 1.0f, qx = 0.0f, qy = 0.0f, qz = 0.0f;
        float lsx = -1.5f, lsy = -1.5f, lsz = -1.5f;
        float r = 0.8f, g = 0.3f, b = 0.2f, a = 0.9f;
    };

    std::vector<uint8_t> buildCompressedPly(const std::vector<CompressedInputSplat>& splats,
                                            const bool legacy_12_float = false,
                                            const uint32_t sh_coeffs = 0u) {
        const size_t n = splats.size();
        const size_t num_chunks = (n == 0u) ? 0u : ((n - 1u) / 256u + 1u);

        std::string hdr = "ply\nformat binary_little_endian 1.0\n";
        hdr += "element chunk " + std::to_string(num_chunks) + "\n";
        hdr += "property float min_x\nproperty float min_y\nproperty float min_z\n";
        hdr += "property float max_x\nproperty float max_y\nproperty float max_z\n";
        hdr += "property float min_scale_x\nproperty float min_scale_y\nproperty float min_scale_z\n";
        hdr += "property float max_scale_x\nproperty float max_scale_y\nproperty float max_scale_z\n";
        if (!legacy_12_float) {
            hdr += "property float min_r\nproperty float min_g\nproperty float min_b\n";
            hdr += "property float max_r\nproperty float max_g\nproperty float max_b\n";
        }
        hdr += "element vertex " + std::to_string(n) + "\n";
        hdr += "property uint packed_position\n";
        hdr += "property uint packed_rotation\n";
        hdr += "property uint packed_scale\n";
        hdr += "property uint packed_color\n";
        if (sh_coeffs > 0u) {
            hdr += "element sh " + std::to_string(n) + "\n";
            for (uint32_t i = 0; i < sh_coeffs; ++i) {
                hdr += "property uchar f_rest_" + std::to_string(i) + "\n";
            }
        }
        hdr += "end_header\n";

        struct ChunkBounds {
            float min_x, min_y, min_z, max_x, max_y, max_z;
            float min_sx, min_sy, min_sz, max_sx, max_sy, max_sz;
            float min_r, min_g, min_b, max_r, max_g, max_b;
        };
        std::vector<ChunkBounds> bounds(num_chunks);
        for (size_t c = 0; c < num_chunks; ++c) {
            const size_t begin = c * 256u;
            const size_t end = std::min(n, begin + 256u);
            auto& b = bounds[c];
            b.min_x = b.max_x = splats[begin].x;
            b.min_y = b.max_y = splats[begin].y;
            b.min_z = b.max_z = splats[begin].z;
            b.min_sx = b.max_sx = splats[begin].lsx;
            b.min_sy = b.max_sy = splats[begin].lsy;
            b.min_sz = b.max_sz = splats[begin].lsz;
            b.min_r = b.max_r = splats[begin].r;
            b.min_g = b.max_g = splats[begin].g;
            b.min_b = b.max_b = splats[begin].b;
            for (size_t i = begin + 1u; i < end; ++i) {
                const auto& s = splats[i];
                b.min_x = std::min(b.min_x, s.x);
                b.max_x = std::max(b.max_x, s.x);
                b.min_y = std::min(b.min_y, s.y);
                b.max_y = std::max(b.max_y, s.y);
                b.min_z = std::min(b.min_z, s.z);
                b.max_z = std::max(b.max_z, s.z);
                b.min_sx = std::min(b.min_sx, s.lsx);
                b.max_sx = std::max(b.max_sx, s.lsx);
                b.min_sy = std::min(b.min_sy, s.lsy);
                b.max_sy = std::max(b.max_sy, s.lsy);
                b.min_sz = std::min(b.min_sz, s.lsz);
                b.max_sz = std::max(b.max_sz, s.lsz);
                b.min_r = std::min(b.min_r, s.r);
                b.max_r = std::max(b.max_r, s.r);
                b.min_g = std::min(b.min_g, s.g);
                b.max_g = std::max(b.max_g, s.g);
                b.min_b = std::min(b.min_b, s.b);
                b.max_b = std::max(b.max_b, s.b);
            }
        }

        std::vector<uint8_t> out(hdr.begin(), hdr.end());
        for (const auto& b : bounds) {
            appendF32Le(out, b.min_x);
            appendF32Le(out, b.min_y);
            appendF32Le(out, b.min_z);
            appendF32Le(out, b.max_x);
            appendF32Le(out, b.max_y);
            appendF32Le(out, b.max_z);
            appendF32Le(out, b.min_sx);
            appendF32Le(out, b.min_sy);
            appendF32Le(out, b.min_sz);
            appendF32Le(out, b.max_sx);
            appendF32Le(out, b.max_sy);
            appendF32Le(out, b.max_sz);
            if (!legacy_12_float) {
                appendF32Le(out, b.min_r);
                appendF32Le(out, b.min_g);
                appendF32Le(out, b.min_b);
                appendF32Le(out, b.max_r);
                appendF32Le(out, b.max_g);
                appendF32Le(out, b.max_b);
            }
        }

        auto norm = [](const float v, const float lo, const float hi) -> float {
            return (hi > lo) ? ((v - lo) / (hi - lo)) : 0.0f;
        };

        for (size_t i = 0; i < n; ++i) {
            const auto& s = splats[i];
            const auto& b = bounds[i / 256u];
            appendU32Le(out, pack111011(norm(s.x, b.min_x, b.max_x),
                                        norm(s.y, b.min_y, b.max_y),
                                        norm(s.z, b.min_z, b.max_z)));
            appendU32Le(out, packQuatWxyz(s.qw, s.qx, s.qy, s.qz));
            appendU32Le(out, pack111011(norm(s.lsx, b.min_sx, b.max_sx),
                                        norm(s.lsy, b.min_sy, b.max_sy),
                                        norm(s.lsz, b.min_sz, b.max_sz)));
            if (legacy_12_float) {
                appendU32Le(out, pack8888(s.r, s.g, s.b, s.a));
            } else {
                appendU32Le(out, pack8888(norm(s.r, b.min_r, b.max_r),
                                          norm(s.g, b.min_g, b.max_g),
                                          norm(s.b, b.min_b, b.max_b),
                                          s.a));
            }
        }
        if (sh_coeffs > 0u) {
            out.insert(out.end(), n * sh_coeffs, 128u);
        }
        return out;
    }

    // Virtual huge sparse PLY reader (simulates 10M vertices = ~560 MB in fixed RAM).
    class SparseStandardPlyReader final : public ByteReader {
    public:
        explicit SparseStandardPlyReader(const uint64_t vertex_count)
            : vertex_count_(vertex_count) {
            header_ = "ply\nformat binary_little_endian 1.0\n"
                      "element vertex " +
                      std::to_string(vertex_count) +
                      "\n"
                      "property float x\nproperty float y\nproperty float z\n"
                      "property float f_dc_0\nproperty float f_dc_1\nproperty float f_dc_2\n"
                      "property float opacity\n"
                      "property float scale_0\nproperty float scale_1\nproperty float scale_2\n"
                      "property float rot_0\nproperty float rot_1\nproperty float rot_2\nproperty float rot_3\n"
                      "end_header\n";
            total_size_ = header_.size() + vertex_count_ * kStride;
            for (size_t i = 0; i < 1024u; ++i) {
                const float angle = (static_cast<float>(i) / 1024.0f) * 6.2831853f;
                cos_lut_[i] = std::cos(angle);
                sin_lut_[i] = std::sin(angle);
            }
            template_vals_ = {
                0.0f, 0.0f, 0.0f,
                colorToDc(0.8f), colorToDc(0.4f), colorToDc(0.2f),
                3.0f,
                -2.5f, -2.5f, -2.5f,
                1.0f, 0.0f, 0.0f, 0.0f};
        }

        bool size(uint64_t& out) override {
            out = total_size_;
            return true;
        }

        bool readAt(const uint64_t offset, void* dst, const size_t len) override {
            if (offset > total_size_ || len > total_size_ - offset) {
                return false;
            }
            if (len == 0u) {
                return true;
            }
            ++read_calls_;
            auto* out_bytes = static_cast<uint8_t*>(dst);
            size_t written = 0;
            uint64_t cur = offset;
            if (cur < header_.size()) {
                const size_t n = std::min(len, static_cast<size_t>(header_.size() - cur));
                std::memcpy(out_bytes, header_.data() + cur, n);
                written += n;
                cur += n;
            }
            std::array<float, 14> vals = template_vals_;
            while (written < len) {
                const uint64_t rel = cur - header_.size();
                const uint64_t vid = rel / kStride;
                const size_t field_off = static_cast<size_t>(rel % kStride);

                vals[0] = cos_lut_[static_cast<size_t>(vid & 1023u)];
                vals[1] = sin_lut_[static_cast<size_t>(vid & 1023u)];
                vals[2] = static_cast<float>(vid % 17u) * 0.05f - 0.4f;

                const size_t take = std::min(len - written, kStride - field_off);
                std::memcpy(out_bytes + written,
                            reinterpret_cast<const uint8_t*>(vals.data()) + field_off, take);
                written += take;
                cur += take;
            }
            return true;
        }

        uint64_t readCalls() const noexcept { return read_calls_; }

    private:
        static constexpr uint64_t kStride = 14u * 4u;
        uint64_t vertex_count_ = 0;
        std::string header_;
        uint64_t total_size_ = 0;
        uint64_t read_calls_ = 0;
        std::array<float, 1024> cos_lut_{};
        std::array<float, 1024> sin_lut_{};
        std::array<float, 14> template_vals_{};
    };

    bool hasForegroundContrast(const RgbaImage& img) {
        if (img.width == 0u || img.height == 0u || img.rgba.empty()) {
            return false;
        }
        // Compare against top-left corner pixel (backdrop) and verify non-trivial foreground.
        const uint8_t bg_r = img.rgba[0];
        const uint8_t bg_g = img.rgba[1];
        const uint8_t bg_b = img.rgba[2];
        int max_diff = 0;
        for (size_t i = 0; i < img.rgba.size(); i += 4u) {
            max_diff = std::max(max_diff, std::abs(static_cast<int>(img.rgba[i + 0]) - bg_r));
            max_diff = std::max(max_diff, std::abs(static_cast<int>(img.rgba[i + 1]) - bg_g));
            max_diff = std::max(max_diff, std::abs(static_cast<int>(img.rgba[i + 2]) - bg_b));
        }
        return max_diff >= 20;
    }

    // -------------------------------------------------------------------------
    // Format Detection & Header Classification Tests
    // -------------------------------------------------------------------------

    TEST(ThumbnailPlyTest, ContentBasedDispatchIndependentOfFilename) {
        const std::vector<uint8_t> licht_magic = {0x89u, 'L', 'F', 'S', '\r', '\n', 0x1Au, '\n', 1, 0};
        MemoryByteReader r_licht(licht_magic);
        EXPECT_EQ(detectThumbnailFormat(r_licht), ThumbnailInputFormat::Licht);

        const std::string ply_lf = "ply\nformat binary_little_endian 1.0\n";
        MemoryByteReader r_ply_lf(reinterpret_cast<const uint8_t*>(ply_lf.data()), ply_lf.size());
        EXPECT_EQ(detectThumbnailFormat(r_ply_lf), ThumbnailInputFormat::Ply);

        const std::string ply_crlf = "ply\r\nformat binary_little_endian 1.0\r\n";
        MemoryByteReader r_ply_crlf(reinterpret_cast<const uint8_t*>(ply_crlf.data()), ply_crlf.size());
        EXPECT_EQ(detectThumbnailFormat(r_ply_crlf), ThumbnailInputFormat::Ply);

        const std::string other = "not a ply or licht";
        MemoryByteReader r_other(reinterpret_cast<const uint8_t*>(other.data()), other.size());
        EXPECT_EQ(detectThumbnailFormat(r_other), ThumbnailInputFormat::Unknown);
    }

    TEST(ThumbnailPlyTest, RejectsAsciiBigEndianMeshesPointCloudsAndMalformedHeaders) {
        auto expectReject = [](const std::string& bytes) {
            MemoryByteReader r(reinterpret_cast<const uint8_t*>(bytes.data()), bytes.size());
            PlyHeaderInfo info{};
            const auto st = parsePlyHeader(r, info);
            EXPECT_NE(st, PlyReadStatus::Ok);
        };

        // ASCII PLY rejected.
        expectReject(
            "ply\nformat ascii 1.0\nelement vertex 1\n"
            "property float x\nproperty float y\nproperty float z\n"
            "property float f_dc_0\nproperty float f_dc_1\nproperty float f_dc_2\n"
            "property float opacity\nproperty float scale_0\nproperty float scale_1\nproperty float scale_2\n"
            "property float rot_0\nproperty float rot_1\nproperty float rot_2\nproperty float rot_3\n"
            "end_header\n0 0 0 0 0 0 1 0 0 0 1 0 0 0\n");

        // Big-endian PLY rejected.
        expectReject(
            "ply\nformat binary_big_endian 1.0\nelement vertex 1\n"
            "property float x\nproperty float y\nproperty float z\n"
            "end_header\n" +
            std::string(64, '\0'));

        // Ordinary triangle mesh (face + list property) rejected.
        expectReject(
            "ply\nformat binary_little_endian 1.0\nelement vertex 3\n"
            "property float x\nproperty float y\nproperty float z\n"
            "element face 1\nproperty list uchar int vertex_indices\n"
            "end_header\n" +
            std::string(64, '\0'));

        // Conventional RGB point cloud (no scale/rot/f_dc/opacity) rejected.
        expectReject(
            "ply\nformat binary_little_endian 1.0\nelement vertex 1\n"
            "property float x\nproperty float y\nproperty float z\n"
            "property uchar red\nproperty uchar green\nproperty uchar blue\n"
            "end_header\n" +
            std::string(32, '\0'));

        // Duplicate property rejected.
        expectReject(
            "ply\nformat binary_little_endian 1.0\nelement vertex 1\n"
            "property float x\nproperty float x\n"
            "end_header\n" +
            std::string(16, '\0'));

        // Conflicting scalar type (uchar x) rejected.
        expectReject(
            "ply\nformat binary_little_endian 1.0\nelement vertex 1\n"
            "property uchar x\nproperty float y\nproperty float z\n"
            "property float f_dc_0\nproperty float f_dc_1\nproperty float f_dc_2\n"
            "property float opacity\nproperty float scale_0\nproperty float scale_1\nproperty float scale_2\n"
            "property float rot_0\nproperty float rot_1\nproperty float rot_2\nproperty float rot_3\n"
            "end_header\n" +
            std::string(64, '\0'));

        // Truncated payload rejected.
        auto valid = buildStandardPly({RawStandardSplat{}});
        valid.pop_back();
        {
            MemoryByteReader r(valid);
            PlyHeaderInfo info{};
            EXPECT_EQ(parsePlyHeader(r, info), PlyReadStatus::InvalidFormat);
        }

        // Compressed PLY with wrong chunk count rejected.
        expectReject(
            "ply\nformat binary_little_endian 1.0\n"
            "element chunk 1\n"
            "property float min_x\nproperty float min_y\nproperty float min_z\n"
            "property float max_x\nproperty float max_y\nproperty float max_z\n"
            "property float min_scale_x\nproperty float min_scale_y\nproperty float min_scale_z\n"
            "property float max_scale_x\nproperty float max_scale_y\nproperty float max_scale_z\n"
            "element vertex 257\n"
            "property uint packed_position\nproperty uint packed_rotation\n"
            "property uint packed_scale\nproperty uint packed_color\n"
            "end_header\n" +
            std::string(48 + 257 * 16, '\0'));
    }

    // -------------------------------------------------------------------------
    // Standard & Compressed PLY Decoding Tests
    // -------------------------------------------------------------------------

    TEST(ThumbnailPlyTest, StandardReorderedFloat64AndOpacityLinearPreference) {
        RawStandardSplat s{};
        s.x = 1.5f;
        s.y = -2.25f;
        s.z = 3.75f;
        s.dc0 = colorToDc(0.9f);
        s.dc1 = colorToDc(0.2f);
        s.dc2 = colorToDc(0.5f);
        s.opacity = 0.75f; // linear opacity (logit field set to -10.0 to prove opacity_linear wins)
        s.lsx = std::log(0.25f);
        s.lsy = std::log(0.5f);
        s.lsz = std::log(0.125f);
        s.rw = 0.5f;
        s.rx = 0.5f;
        s.ry = 0.5f;
        s.rz = 0.5f;

        const auto bytes = buildStandardPly({s}, /*reordered=*/true, /*use_linear_opacity=*/false,
                                            /*include_both_opacities=*/true);
        MemoryByteReader reader(bytes);
        PlyHeaderInfo hdr{};
        ASSERT_EQ(parsePlyHeader(reader, hdr), PlyReadStatus::Ok);
        EXPECT_EQ(hdr.kind, PlyFormatKind::Standard3DGS);
        EXPECT_TRUE(hdr.opacity_is_linear);

        MemoryBudget budget;
        Deadline deadline;
        ScopedMemoryCharge charge;
        std::vector<GaussianSplat> splats;
        ASSERT_EQ(loadPlySplats(reader, hdr, splats, charge, budget, deadline), PlyReadStatus::Ok);
        ASSERT_EQ(splats.size(), 1u);
        EXPECT_NEAR(splats[0].x, 1.5f, 1e-5f);
        EXPECT_NEAR(splats[0].y, -2.25f, 1e-5f);
        EXPECT_NEAR(splats[0].z, 3.75f, 1e-5f);
        EXPECT_NEAR(splats[0].r, 0.9f, 1e-4f);
        EXPECT_NEAR(splats[0].g, 0.2f, 1e-4f);
        EXPECT_NEAR(splats[0].b, 0.5f, 1e-4f);
        EXPECT_NEAR(splats[0].opacity, 0.75f, 1e-4f);
        EXPECT_NEAR(splats[0].sx, 0.25f, 1e-5f);
        EXPECT_NEAR(splats[0].sy, 0.5f, 1e-5f);
        EXPECT_NEAR(splats[0].sz, 0.125f, 1e-5f);
        EXPECT_NEAR(splats[0].qw, 0.5f, 1e-5f);
        EXPECT_NEAR(splats[0].qx, 0.5f, 1e-5f);
    }

    TEST(ThumbnailPlyTest, CompressedAllFourQuaternionModes12And18FloatAndShSkip) {
        // Test all 4 largest-component quaternion modes (W, X, Y, Z dominant).
        const std::vector<CompressedInputSplat> inputs = {
            {0.0f, 0.0f, 0.0f, 0.85f, 0.25f, -0.35f, 0.30f, -2.0f, -1.5f, -1.0f, 0.90f, 0.10f, 0.20f, 0.80f},
            {1.0f, -0.5f, 0.2f, 0.20f, 0.88f, 0.30f, -0.31f, -1.8f, -1.2f, -0.8f, 0.20f, 0.85f, 0.15f, 0.75f},
            {-0.5f, 1.2f, -0.3f, -0.15f, 0.25f, 0.90f, 0.32f, -1.4f, -1.6f, -1.2f, 0.10f, 0.30f, 0.95f, 0.95f},
            {0.3f, 0.4f, 1.5f, 0.10f, -0.20f, 0.30f, 0.93f, -1.1f, -1.9f, -1.3f, 0.50f, 0.50f, 0.50f, 0.60f},
        };

        for (const bool legacy12 : {false, true}) {
            for (const uint32_t sh_n : {0u, 9u, 24u, 45u}) {
                const auto bytes = buildCompressedPly(inputs, legacy12, sh_n);
                MemoryByteReader reader(bytes);
                PlyHeaderInfo hdr{};
                ASSERT_EQ(parsePlyHeader(reader, hdr), PlyReadStatus::Ok);
                EXPECT_EQ(hdr.kind, PlyFormatKind::Compressed3DGS);
                EXPECT_EQ(hdr.chunk_float_count, legacy12 ? 12u : 18u);
                EXPECT_EQ(hdr.sh_coeff_count, sh_n);

                MemoryBudget budget;
                Deadline deadline;
                ScopedMemoryCharge charge;
                std::vector<GaussianSplat> splats;
                ASSERT_EQ(loadPlySplats(reader, hdr, splats, charge, budget, deadline), PlyReadStatus::Ok);
                ASSERT_EQ(splats.size(), inputs.size());

                for (size_t i = 0; i < inputs.size(); ++i) {
                    const auto& in = inputs[i];
                    const auto& out = splats[i];
                    EXPECT_NEAR(out.x, in.x, 5e-3f);
                    EXPECT_NEAR(out.y, in.y, 5e-3f);
                    EXPECT_NEAR(out.z, in.z, 5e-3f);
                    // Linear RGBA must NOT have SH or sigmoid applied twice.
                    EXPECT_NEAR(out.r, in.r, 1e-2f);
                    EXPECT_NEAR(out.g, in.g, 1e-2f);
                    EXPECT_NEAR(out.b, in.b, 1e-2f);
                    EXPECT_NEAR(out.opacity, in.a, 1e-2f);
                    // Quaternion equivalence up to sign (q and -q represent the same rotation).
                    const float in_n = std::sqrt(in.qw * in.qw + in.qx * in.qx + in.qy * in.qy + in.qz * in.qz);
                    const float dot_q = std::abs(
                        out.qw * (in.qw / in_n) + out.qx * (in.qx / in_n) +
                        out.qy * (in.qy / in_n) + out.qz * (in.qz / in_n));
                    EXPECT_GT(dot_q, 0.999f);
                }
            }
        }
    }

    TEST(ThumbnailPlyTest, CompressedChunkBoundaries255_256_257AndInvalidQuatRejected) {
        for (const size_t count : {255u, 256u, 257u}) {
            std::vector<CompressedInputSplat> inputs(count);
            for (size_t i = 0; i < count; ++i) {
                inputs[i].x = static_cast<float>(i) * 0.01f;
                inputs[i].y = (i >= 256u) ? 5.0f : 0.0f;
                inputs[i].r = (i >= 256u) ? 0.95f : 0.15f;
                inputs[i].g = 0.4f;
                inputs[i].b = 0.6f;
                inputs[i].a = 0.9f;
            }
            const auto bytes = buildCompressedPly(inputs, /*legacy_12_float=*/false, 0u);
            MemoryByteReader reader(bytes);
            PlyHeaderInfo hdr{};
            ASSERT_EQ(parsePlyHeader(reader, hdr), PlyReadStatus::Ok);
            EXPECT_EQ(hdr.chunk_count, (count <= 256u) ? 1u : 2u);

            MemoryBudget budget;
            Deadline deadline;
            ScopedMemoryCharge charge;
            std::vector<GaussianSplat> splats;
            ASSERT_EQ(loadPlySplats(reader, hdr, splats, charge, budget, deadline), PlyReadStatus::Ok);
            ASSERT_EQ(splats.size(), count);
            if (count == 257u) {
                EXPECT_NEAR(splats[256].y, 5.0f, 1e-3f);
                EXPECT_NEAR(splats[256].r, 0.95f, 1e-2f);
            }
        }

        // Materially invalid compressed quaternion norm (a=b=c=0.5*sqrt(2) -> sum_sq=1.5 > 1.02) rejected.
        auto bytes = buildCompressedPly({CompressedInputSplat{}}, false, 0u);
        MemoryByteReader r0(bytes);
        PlyHeaderInfo hdr{};
        ASSERT_EQ(parsePlyHeader(r0, hdr), PlyReadStatus::Ok);
        // Overwrite packed_rotation at vertex_offset + 4 with 0x3FFFFFFF (mode 0, a=b=c=1023 -> sum_sq=1.5).
        const uint32_t bad_rot = 0x3FFFFFFFu;
        std::memcpy(bytes.data() + hdr.vertex_offset + 4, &bad_rot, 4);
        MemoryByteReader r1(bytes);
        MemoryBudget budget;
        Deadline deadline;
        ScopedMemoryCharge charge;
        std::vector<GaussianSplat> splats;
        EXPECT_EQ(loadPlySplats(r1, hdr, splats, charge, budget, deadline), PlyReadStatus::InvalidFormat);
    }

    // -------------------------------------------------------------------------
    // Equivalent Standard vs Compressed Rendering & -Y Up Orientation
    // -------------------------------------------------------------------------

    TEST(ThumbnailPlyTest, EquivalentStandardAndCompressedScenesRenderConsistently) {
        std::vector<RawStandardSplat> std_splats;
        std::vector<CompressedInputSplat> cmp_splats;
        for (int i = 0; i < 64; ++i) {
            const float a = static_cast<float>(i) * 0.25f;
            const float x = std::cos(a) * 1.5f;
            const float y = static_cast<float>(i - 32) * 0.05f;
            const float z = std::sin(a) * 1.5f;
            const float r = 0.2f + 0.7f * (static_cast<float>(i) / 63.0f);
            const float g = 0.8f - 0.5f * (static_cast<float>(i) / 63.0f);
            const float b = 0.3f + 0.4f * std::sin(a) * 0.5f + 0.2f;
            const float op = 0.85f;
            std_splats.push_back({x, y, z, colorToDc(r), colorToDc(g), colorToDc(b),
                                  linearToLogit(op), -1.2f, -1.5f, -1.3f, 1.0f, 0.0f, 0.0f, 0.0f});
            cmp_splats.push_back({x, y, z, 1.0f, 0.0f, 0.0f, 0.0f, -1.2f, -1.5f, -1.3f, r, g, b, op});
        }

        const auto std_bytes = buildStandardPly(std_splats);
        const auto cmp_bytes = buildCompressedPly(cmp_splats);
        MemoryByteReader r_std(std_bytes);
        MemoryByteReader r_cmp(cmp_bytes);

        RgbaImage img_std{}, img_cmp{};
        std::string err;
        ASSERT_EQ(renderPlyThumbnail(r_std, 128u, img_std, {}, &err), PlyRenderStatus::Ok) << err;
        ASSERT_EQ(renderPlyThumbnail(r_cmp, 128u, img_cmp, {}, &err), PlyRenderStatus::Ok) << err;
        ASSERT_EQ(img_std.rgba.size(), img_cmp.rgba.size());
        EXPECT_TRUE(hasForegroundContrast(img_std));

        double total_abs_diff = 0.0;
        for (size_t i = 0; i < img_std.rgba.size(); ++i) {
            total_abs_diff += std::abs(static_cast<int>(img_std.rgba[i]) - static_cast<int>(img_cmp.rgba[i]));
        }
        const double mean_diff = total_abs_diff / static_cast<double>(img_std.rgba.size());
        EXPECT_LT(mean_diff, 3.0);
    }

    TEST(ThumbnailPlyTest, DefaultNegativeYUpPlacesNegativeYInTopHalf) {
        // Bright red splat at (0, -2, 0) (world UP = -Y), bright blue splat at (0, +2, 0) (world DOWN).
        const std::vector<RawStandardSplat> splats = {
            {0.0f, -2.0f, 0.0f, colorToDc(1.0f), colorToDc(0.0f), colorToDc(0.0f), 6.0f, -0.5f, -0.5f, -0.5f, 1, 0, 0, 0},
            {0.0f, 2.0f, 0.0f, colorToDc(0.0f), colorToDc(0.0f), colorToDc(1.0f), 6.0f, -0.5f, -0.5f, -0.5f, 1, 0, 0, 0},
        };
        const auto bytes = buildStandardPly(splats);
        MemoryByteReader reader(bytes);
        RgbaImage img{};
        ASSERT_EQ(renderPlyThumbnail(reader, 128u, img), PlyRenderStatus::Ok);

        uint32_t peak_red_y = img.height;
        uint32_t peak_blue_y = 0u;
        int max_red_excess = -255;
        int max_blue_excess = -255;
        for (uint32_t y = 0; y < img.height; ++y) {
            for (uint32_t x = 0; x < img.width; ++x) {
                const uint8_t* p = img.rgba.data() + (y * img.width + x) * 4u;
                const int red_excess = static_cast<int>(p[0]) - static_cast<int>(p[2]);
                const int blue_excess = static_cast<int>(p[2]) - static_cast<int>(p[0]);
                if (red_excess > max_red_excess) {
                    max_red_excess = red_excess;
                    peak_red_y = y;
                }
                if (blue_excess > max_blue_excess) {
                    max_blue_excess = blue_excess;
                    peak_blue_y = y;
                }
            }
        }
        EXPECT_GT(max_red_excess, 150);
        EXPECT_GT(max_blue_excess, 150);
        EXPECT_LT(peak_red_y, img.height / 2u);
        EXPECT_GT(peak_blue_y, img.height / 2u);
    }

    // -------------------------------------------------------------------------
    // Degenerate, Outlier, NaN/Inf, Anisotropic & Saturation Tests
    // -------------------------------------------------------------------------

    TEST(ThumbnailPlyTest, HandlesNanInfZeroQuatHugeScalePlanarCoincidentAndOutliers) {
        const float qnan = std::numeric_limits<float>::quiet_NaN();
        const float inf = std::numeric_limits<float>::infinity();

        // Mix of invalid splats (NaN, zero quat, -inf opacity) + valid splats (+inf opacity, huge scale).
        const std::vector<RawStandardSplat> mixed = {
            {qnan, 0, 0, 0, 0, 0, 4.0f, -1, -1, -1, 1, 0, 0, 0}, // NaN pos
            {0, 0, 0, 0, 0, 0, 4.0f, -1, -1, -1, 0, 0, 0, 0},    // zero quat
            {0, 0, 0, 0, 0, 0, -inf, -1, -1, -1, 1, 0, 0, 0},    // -inf logit -> invisible
            {0, 0, 0, colorToDc(0.9f), colorToDc(0.8f), colorToDc(0.1f), inf, -1.0f, -1.0f, -1.0f, 1, 0, 0, 0},
            {1.0f, 0, 0, colorToDc(0.1f), colorToDc(0.9f), colorToDc(0.5f), 4.0f, 50.0f, -5.0f, -5.0f, 1, 0, 0, 0},
        };
        {
            const auto bytes = buildStandardPly(mixed);
            MemoryByteReader r(bytes);
            RgbaImage img{};
            ASSERT_EQ(renderPlyThumbnail(r, 64u, img), PlyRenderStatus::Ok);
            EXPECT_TRUE(hasForegroundContrast(img));
        }

        // Planar scene (all z == 0).
        std::vector<RawStandardSplat> planar;
        for (int i = -4; i <= 4; ++i) {
            for (int j = -4; j <= 4; ++j) {
                planar.push_back({static_cast<float>(i), static_cast<float>(j), 0.0f,
                                  colorToDc(0.9f), colorToDc(0.3f), colorToDc(0.2f), 5.0f, -1.2f, -1.2f, -6.0f, 1, 0, 0, 0});
            }
        }
        {
            const auto bytes = buildStandardPly(planar);
            MemoryByteReader r(bytes);
            RgbaImage img{};
            ASSERT_EQ(renderPlyThumbnail(r, 64u, img), PlyRenderStatus::Ok);
            EXPECT_TRUE(hasForegroundContrast(img));
        }

        // Coincident splats + outlier-heavy scene (95% core + 5% floaters at 10000).
        std::vector<RawStandardSplat> outliers;
        for (int i = 0; i < 95; ++i) {
            outliers.push_back({0.0f, 0.0f, 0.0f, colorToDc(0.2f), colorToDc(0.9f), colorToDc(0.9f),
                                5.0f, -2.0f, -2.0f, -2.0f, 1, 0, 0, 0});
        }
        for (int i = 0; i < 5; ++i) {
            outliers.push_back({10000.0f * (i % 2 ? 1.0f : -1.0f), 10000.0f, -10000.0f,
                                colorToDc(1.0f), colorToDc(0.0f), colorToDc(0.0f), 5.0f, -1.0f, -1.0f, -1.0f, 1, 0, 0, 0});
        }
        {
            const auto bytes = buildStandardPly(outliers);
            MemoryByteReader r(bytes);
            RgbaImage img{};
            ASSERT_EQ(renderPlyThumbnail(r, 64u, img), PlyRenderStatus::Ok);
            EXPECT_TRUE(hasForegroundContrast(img));
        }
    }

    TEST(ThumbnailPlyTest, FrontToBackSaturationDeterminismDeadlineBudgetAndSmallCx) {
        // Two overlapping opaque splats along the view ray (view_dir = normalize(0.55, -0.35, -0.75)):
        // Place bright red splat closer to camera (+view_dir) and bright blue behind (-view_dir).
        const std::vector<RawStandardSplat> depth_scene = {
            {0.55f, -0.35f, -0.75f, colorToDc(1.0f), colorToDc(0.0f), colorToDc(0.0f), 8.0f, -0.2f, -0.2f, -0.2f, 1, 0, 0, 0},
            {-0.55f, 0.35f, 0.75f, colorToDc(0.0f), colorToDc(0.0f), colorToDc(1.0f), 8.0f, -0.2f, -0.2f, -0.2f, 1, 0, 0, 0},
        };
        const auto bytes = buildStandardPly(depth_scene);
        MemoryByteReader r1(bytes);
        MemoryByteReader r2(bytes);
        RgbaImage img1{}, img2{};
        ASSERT_EQ(renderPlyThumbnail(r1, 64u, img1), PlyRenderStatus::Ok);
        ASSERT_EQ(renderPlyThumbnail(r2, 64u, img2), PlyRenderStatus::Ok);
        // Byte-exact determinism.
        EXPECT_EQ(img1.rgba, img2.rgba);
        // Center pixel must be strongly red (front splat occludes rear blue splat).
        const uint8_t* center = img1.rgba.data() + (32u * 64u + 32u) * 4u;
        EXPECT_GT(center[0], 180u);
        EXPECT_LT(center[2], 60u);

        // Windows small cx sizes (1x1 and 8x8) with min_side = 1.
        {
            PlyRenderOptions win_opts{};
            win_opts.min_side = 1u;
            RgbaImage img_small{};
            ASSERT_EQ(renderPlyThumbnail(r1, 1u, img_small, win_opts), PlyRenderStatus::Ok);
            EXPECT_EQ(img_small.width, 1u);
            EXPECT_EQ(img_small.height, 1u);
            ASSERT_EQ(renderPlyThumbnail(r1, 8u, img_small, win_opts), PlyRenderStatus::Ok);
            EXPECT_EQ(img_small.width, 8u);
            EXPECT_EQ(img_small.height, 8u);
            EXPECT_EQ(renderPlyThumbnail(r1, 0u, img_small, win_opts), PlyRenderStatus::InvalidFormat);
        }

        // Deadline == 0 -> immediate Timeout.
        {
            PlyRenderOptions timeout_opts{};
            timeout_opts.deadline_ms = 0u;
            RgbaImage img_to{};
            EXPECT_EQ(renderPlyThumbnail(r1, 64u, img_to, timeout_opts), PlyRenderStatus::Timeout);
            EXPECT_TRUE(img_to.rgba.empty());
        }

        // Tiny memory budget -> clean OutOfMemory.
        {
            PlyRenderOptions oom_opts{};
            oom_opts.max_working_memory_bytes = 1024u;
            RgbaImage img_oom{};
            EXPECT_EQ(renderPlyThumbnail(r1, 64u, img_oom, oom_opts), PlyRenderStatus::OutOfMemory);
            EXPECT_TRUE(img_oom.rgba.empty());
        }
    }

    TEST(ThumbnailPlyTest, HugeSparse10MSplatFileRespects2MCandidate131kRetentionAnd96MiBBudget) {
        SparseStandardPlyReader sparse_reader(10'000'000ull);
        MemoryBudget budget(kPlyMaxWorkingMemoryBytes);
#if defined(__SANITIZE_ADDRESS__) || defined(__SANITIZE_UNDEFINED__) || !defined(NDEBUG)
        constexpr uint32_t kHugeSparseTestDeadlineMs = 30'000u;
#else
        constexpr uint32_t kHugeSparseTestDeadlineMs = kPlyDefaultDeadlineMs;
#endif
        Deadline deadline(kHugeSparseTestDeadlineMs);
        PlyHeaderInfo hdr{};
        ASSERT_EQ(parsePlyHeader(sparse_reader, hdr, nullptr, &budget, &deadline), PlyReadStatus::Ok);
        EXPECT_EQ(hdr.vertex_count, 10'000'000ull);

        ScopedMemoryCharge splats_charge;
        std::vector<GaussianSplat> splats;
        std::string err;

        ASSERT_EQ(loadPlySplats(sparse_reader, hdr, splats, splats_charge, budget, deadline, {}, &err),
                  PlyReadStatus::Ok)
            << err;
        EXPECT_EQ(splats.size(), kMaxPlyRetainedSplats);
        // Stratified block reading avoids millions of independent seeks (~1024 strata + <=16 probes).
        EXPECT_LE(sparse_reader.readCalls(), 4096ull);
        EXPECT_LE(budget.peakBytes(), kPlyMaxWorkingMemoryBytes);

        ScopedMemoryCharge img_charge;
        RgbaImage img{};
        ASSERT_EQ(rasterizeGaussianSplats(splats, 256u, 256u, img, img_charge, budget, deadline, &err),
                  RasterStatus::Ok)
            << err;
        releaseVectorWithCharge(splats, splats_charge);
        EXPECT_EQ(budget.liveBytes(), img.rgba.size());
        EXPECT_LE(budget.peakBytes(), kPlyMaxWorkingMemoryBytes);
        EXPECT_EQ(img.width, 256u);
        EXPECT_EQ(img.height, 256u);
        EXPECT_TRUE(hasForegroundContrast(img));
        releaseVectorWithCharge(img.rgba, img_charge);
        EXPECT_EQ(budget.liveBytes(), 0u);
    }

    TEST(ThumbnailPlyTest, MultiWordCommentsAndObjInfoAreAccepted) {
        std::string hdr =
            "ply\n"
            "format binary_little_endian 1.0\n"
            "comment Generated by LichtFeld Studio exporter with twelve space separated words in comment\n"
            "obj_info author studio version 1 2 3 4 5 6 7 8 9 10\n"
            "element vertex 1\n"
            "property float x\nproperty float y\nproperty float z\n"
            "property float f_dc_0\nproperty float f_dc_1\nproperty float f_dc_2\n"
            "property float opacity\n"
            "property float scale_0\nproperty float scale_1\nproperty float scale_2\n"
            "property float rot_0\nproperty float rot_1\nproperty float rot_2\nproperty float rot_3\n"
            "end_header\n";
        std::vector<uint8_t> bytes(hdr.begin(), hdr.end());
        const RawStandardSplat s{0.0f, 0.0f, 0.0f, colorToDc(0.95f), colorToDc(0.2f), colorToDc(0.1f),
                                 5.0f, -0.8f, -0.8f, -0.8f, 1.0f, 0.0f, 0.0f, 0.0f};
        appendF32Le(bytes, s.x);
        appendF32Le(bytes, s.y);
        appendF32Le(bytes, s.z);
        appendF32Le(bytes, s.dc0);
        appendF32Le(bytes, s.dc1);
        appendF32Le(bytes, s.dc2);
        appendF32Le(bytes, s.opacity);
        appendF32Le(bytes, s.lsx);
        appendF32Le(bytes, s.lsy);
        appendF32Le(bytes, s.lsz);
        appendF32Le(bytes, s.rw);
        appendF32Le(bytes, s.rx);
        appendF32Le(bytes, s.ry);
        appendF32Le(bytes, s.rz);

        MemoryByteReader reader(bytes);
        PlyHeaderInfo info{};
        ASSERT_EQ(parsePlyHeader(reader, info), PlyReadStatus::Ok);
        EXPECT_EQ(info.kind, PlyFormatKind::Standard3DGS);

        RgbaImage img{};
        ASSERT_EQ(renderPlyThumbnail(reader, 64u, img), PlyRenderStatus::Ok);
        EXPECT_TRUE(hasForegroundContrast(img));
    }

    TEST(ThumbnailPlyTest, CompressedQuatTightNormToleranceRejects101AndAcceptsBoundaryUnit) {
        // Boundary valid quaternions (equal components and zero-dominant boundary).
        const std::vector<CompressedInputSplat> valid_inputs = {
            {0.0f, 0.0f, 0.0f, 0.5f, 0.5f, 0.5f, 0.5f, -1.5f, -1.5f, -1.5f, 0.8f, 0.2f, 0.2f, 0.9f},
            {0.5f, 0.0f, 0.0f, 0.0f, kInvSqrt2, kInvSqrt2, 0.0f, -1.5f, -1.5f, -1.5f, 0.2f, 0.8f, 0.2f, 0.9f},
        };
        {
            const auto bytes = buildCompressedPly(valid_inputs, false, 0u);
            MemoryByteReader r(bytes);
            PlyHeaderInfo hdr{};
            ASSERT_EQ(parsePlyHeader(r, hdr), PlyReadStatus::Ok);
            MemoryBudget budget;
            Deadline deadline;
            ScopedMemoryCharge charge;
            std::vector<GaussianSplat> splats;
            ASSERT_EQ(loadPlySplats(r, hdr, splats, charge, budget, deadline), PlyReadStatus::Ok);
            EXPECT_EQ(splats.size(), 2u);
        }

        // a=b=c=931 -> each decoded component ~0.57992 -> sum_sq ~1.0089 (exceeds 1.0 + 1e-4).
        auto bad_bytes = buildCompressedPly({CompressedInputSplat{}}, false, 0u);
        MemoryByteReader r0(bad_bytes);
        PlyHeaderInfo hdr{};
        ASSERT_EQ(parsePlyHeader(r0, hdr), PlyReadStatus::Ok);
        const uint32_t slightly_over_unit = (0u << 30u) | (931u << 20u) | (931u << 10u) | 931u;
        std::memcpy(bad_bytes.data() + hdr.vertex_offset + 4, &slightly_over_unit, 4);
        MemoryByteReader r1(bad_bytes);
        MemoryBudget budget;
        Deadline deadline;
        ScopedMemoryCharge charge;
        std::vector<GaussianSplat> splats;
        EXPECT_EQ(loadPlySplats(r1, hdr, splats, charge, budget, deadline), PlyReadStatus::InvalidFormat);
    }

    TEST(ThumbnailPlyTest, SpatialCellCoverageRetainsDistantLowImportanceRegionRegardlessOfFileOrder) {
        std::vector<RawStandardSplat> region_a;
        region_a.reserve(1500u);
        for (int i = 0; i < 1500; ++i) {
            const float f = static_cast<float>(i % 25) * 0.02f;
            region_a.push_back({f, static_cast<float>((i / 25) % 25) * 0.02f, 0.0f,
                                colorToDc(0.9f), colorToDc(0.1f), colorToDc(0.1f),
                                6.0f, 0.5f, 0.5f, 0.5f, 1, 0, 0, 0});
        }

        std::vector<RawStandardSplat> region_b;
        region_b.reserve(40u);
        for (int i = 0; i < 40; ++i) {
            const float f = 10.0f + static_cast<float>(i) * 0.01f;
            region_b.push_back({f, 10.0f, 10.0f,
                                colorToDc(0.1f), colorToDc(0.9f), colorToDc(0.2f),
                                linearToLogit(0.25f), -3.5f, -3.5f, -3.5f, 1, 0, 0, 0});
        }

        for (const bool b_first : {false, true}) {
            std::vector<RawStandardSplat> combined;
            combined.reserve(region_a.size() + region_b.size());
            if (b_first) {
                combined.insert(combined.end(), region_b.begin(), region_b.end());
                combined.insert(combined.end(), region_a.begin(), region_a.end());
            } else {
                combined.insert(combined.end(), region_a.begin(), region_a.end());
                combined.insert(combined.end(), region_b.begin(), region_b.end());
            }

            const auto bytes = buildStandardPly(combined);
            MemoryByteReader reader(bytes);
            PlyHeaderInfo hdr{};
            ASSERT_EQ(parsePlyHeader(reader, hdr), PlyReadStatus::Ok);

            MemoryBudget budget;
            Deadline deadline;
            ScopedMemoryCharge charge;
            std::vector<GaussianSplat> retained;
            PlySampleOptions load_opts{};
            load_opts.max_candidate_vertices = 10'000ull;
            load_opts.max_retained_splats = 512u;
            ASSERT_EQ(loadPlySplats(reader, hdr, retained, charge, budget, deadline, load_opts),
                      PlyReadStatus::Ok);
            EXPECT_EQ(retained.size(), 512u);

            size_t count_a = 0u;
            size_t count_b = 0u;
            for (const auto& s : retained) {
                if (s.x < 2.0f) {
                    ++count_a;
                } else if (s.x > 8.0f) {
                    ++count_b;
                }
            }
            EXPECT_GT(count_a, 0u) << "b_first=" << b_first;
            EXPECT_GT(count_b, 0u) << "b_first=" << b_first;
        }
    }

    TEST(ThumbnailPlyTest, AllCulledOrZeroContributionSceneReturnsEmptyScene) {
        // Direct rasterizer call with sub-threshold opacity splats returns EmptyScene.
        std::vector<GaussianSplat> invisible(4u);
        for (auto& s : invisible) {
            s.x = 0.0f;
            s.y = 0.0f;
            s.z = 0.0f;
            s.sx = 0.5f;
            s.sy = 0.5f;
            s.sz = 0.5f;
            s.qw = 1.0f;
            s.r = 1.0f;
            s.g = 0.0f;
            s.b = 0.0f;
            s.opacity = 0.001f; // < 1/255
        }
        MemoryBudget budget;
        Deadline deadline;
        RgbaImage img{};
        EXPECT_EQ(rasterizeGaussianSplats(invisible, 64u, 64u, img, budget, deadline),
                  RasterStatus::EmptyScene);
        EXPECT_TRUE(img.rgba.empty());

        // End-to-end PLY with only sub-threshold linear opacity splats fails instead of emitting blank backdrop.
        const std::vector<RawStandardSplat> low_op = {
            {0.0f, 0.0f, 0.0f, colorToDc(1.0f), colorToDc(0.0f), colorToDc(0.0f),
             0.001f, -1.0f, -1.0f, -1.0f, 1, 0, 0, 0},
        };
        const auto bytes = buildStandardPly(low_op, false, /*use_linear_opacity=*/true);
        MemoryByteReader reader(bytes);
        RgbaImage rendered{};
        EXPECT_EQ(renderPlyThumbnail(reader, 64u, rendered), PlyRenderStatus::InvalidFormat);
        EXPECT_TRUE(rendered.rgba.empty());
    }

    TEST(ThumbnailPlyTest, RotatedAnisotropicSplatPreservesLowPassFloorAndExtremeOutliersSafe) {
        // Part A: Strongly anisotropic splat rotated 45 deg around Z keeps 0.3px low-pass variance floor.
        const float half_angle = 0.39269908f; // pi / 8 -> 45 deg rotation
        const std::vector<RawStandardSplat> aniso = {
            {0.0f, 0.0f, 0.0f, colorToDc(0.0f), colorToDc(1.0f), colorToDc(0.1f),
             6.0f, std::log(100.0f), std::log(1e-4f), std::log(1e-4f),
             std::cos(half_angle), 0.0f, 0.0f, std::sin(half_angle)},
        };
        {
            const auto bytes = buildStandardPly(aniso);
            MemoryByteReader r(bytes);
            RgbaImage img{};
            ASSERT_EQ(renderPlyThumbnail(r, 64u, img), PlyRenderStatus::Ok);
            EXPECT_TRUE(hasForegroundContrast(img));
        }

        // Part B: Extreme finite outliers (projected screen coords exceed INT_MAX) must not trigger UB.
        std::vector<RawStandardSplat> extreme;
        for (int i = 0; i < 32; ++i) {
            const float t = static_cast<float>(i) * 0.2f;
            extreme.push_back({std::cos(t) * 0.5f, std::sin(t) * 0.5f, 0.0f,
                               colorToDc(0.95f), colorToDc(0.4f), colorToDc(0.1f),
                               6.0f, -1.2f, -1.2f, -1.2f, 1, 0, 0, 0});
        }
        extreme.push_back({1e20f, 1e20f, 1e20f, colorToDc(1.0f), 0.0f, 0.0f, 6.0f, 10.0f, 10.0f, 10.0f, 1, 0, 0, 0});
        extreme.push_back({-1e20f, 1e20f, -1e20f, 0.0f, colorToDc(1.0f), 0.0f, 6.0f, 10.0f, 10.0f, 10.0f, 1, 0, 0, 0});
        {
            const auto bytes = buildStandardPly(extreme);
            MemoryByteReader r(bytes);
            RgbaImage img{};
            ASSERT_EQ(renderPlyThumbnail(r, 64u, img), PlyRenderStatus::Ok);
            EXPECT_TRUE(hasForegroundContrast(img));
        }
    }

    TEST(ThumbnailPlyTest, HeaderBudgetExternalDeadlineAndContinuousImageCharge) {
        const auto bytes = buildStandardPly({RawStandardSplat{
            0.0f, 0.0f, 0.0f, colorToDc(0.9f), colorToDc(0.3f), colorToDc(0.2f),
            6.0f, -0.5f, -0.5f, -0.5f, 1, 0, 0, 0}});
        MemoryByteReader reader(bytes);

        // parsePlyHeader honors tiny MemoryBudget.
        {
            MemoryBudget tiny_budget(16u);
            PlyHeaderInfo info{};
            EXPECT_EQ(parsePlyHeader(reader, info, nullptr, &tiny_budget), PlyReadStatus::OutOfMemory);
            EXPECT_EQ(tiny_budget.liveBytes(), 0u);
        }

        // parsePlyHeader honors already-expired Deadline.
        {
            MemoryBudget budget(kPlyMaxWorkingMemoryBytes);
            Deadline expired(0u);
            PlyHeaderInfo info{};
            EXPECT_EQ(parsePlyHeader(reader, info, nullptr, &budget, &expired), PlyReadStatus::Timeout);
            EXPECT_EQ(budget.liveBytes(), 0u);
        }

        // renderPlyThumbnail honors external_deadline even when deadline_ms is large.
        {
            Deadline expired(0u);
            PlyRenderOptions opts{};
            opts.deadline_ms = 60'000u;
            opts.external_deadline = &expired;
            RgbaImage img{};
            EXPECT_EQ(renderPlyThumbnail(reader, 64u, img, opts), PlyRenderStatus::Timeout);
            EXPECT_TRUE(img.rgba.empty());
        }

        // Continuous caller-owned MemoryBudget tracks returned RgbaImage until explicit release.
        {
            MemoryBudget budget(kPlyMaxWorkingMemoryBytes);
            ScopedMemoryCharge img_charge;
            RgbaImage img{};
            ASSERT_EQ(renderPlyThumbnail(reader, 64u, img, img_charge, budget), PlyRenderStatus::Ok);
            EXPECT_EQ(img.rgba.size(), 64u * 64u * 4u);
            EXPECT_EQ(budget.liveBytes(), img.rgba.size());
            EXPECT_LE(budget.peakBytes(), kPlyMaxWorkingMemoryBytes);
            releaseVectorWithCharge(img.rgba, img_charge);
            EXPECT_EQ(budget.liveBytes(), 0u);
        }
    }

    TEST(ThumbnailPlyTest, Compressed3754VerticesWith2048CandidatesSucceedsWithoutSpuriousOom) {
        // Reproduces the chunk-boundary sizing edge case: 3,754 compressed vertices across
        // 15 chunks sampled with max_candidates=2048 and max_retained=512.
        constexpr size_t kVerts = 3754u;
        std::vector<CompressedInputSplat> inputs(kVerts);
        for (size_t i = 0; i < kVerts; ++i) {
            const float t = static_cast<float>(i) / static_cast<float>(kVerts - 1u);
            inputs[i].x = (t - 0.5f) * 4.0f;
            inputs[i].y = std::sin(t * 12.0f);
            inputs[i].z = std::cos(t * 12.0f);
            inputs[i].r = 0.2f + 0.7f * t;
            inputs[i].g = 0.8f - 0.5f * t;
            inputs[i].b = 0.4f;
            inputs[i].a = 0.9f;
        }
        const auto bytes = buildCompressedPly(inputs, /*legacy_12_float=*/false, 0u);
        MemoryByteReader reader(bytes);
        PlyHeaderInfo hdr{};
        ASSERT_EQ(parsePlyHeader(reader, hdr), PlyReadStatus::Ok);
        EXPECT_EQ(hdr.vertex_count, kVerts);
        EXPECT_EQ(hdr.chunk_count, 15u);

        MemoryBudget budget(kPlyMaxWorkingMemoryBytes);
        Deadline deadline(kPlyDefaultDeadlineMs);
        ScopedMemoryCharge charge;
        std::vector<GaussianSplat> retained;
        PlySampleOptions opts{};
        opts.max_candidate_vertices = 2048ull;
        opts.max_retained_splats = 512u;
        std::string err;
        ASSERT_EQ(loadPlySplats(reader, hdr, retained, charge, budget, deadline, opts, &err),
                  PlyReadStatus::Ok)
            << err;
        EXPECT_EQ(retained.size(), 512u);

        ScopedMemoryCharge img_charge;
        RgbaImage img{};
        ASSERT_EQ(rasterizeGaussianSplats(retained, 64u, 64u, img, img_charge, budget, deadline, &err),
                  RasterStatus::Ok)
            << err;
        EXPECT_TRUE(hasForegroundContrast(img));
        releaseVectorWithCharge(img.rgba, img_charge);
        releaseVectorWithCharge(retained, charge);
        EXPECT_EQ(budget.liveBytes(), 0u);
    }

    TEST(ThumbnailPlyTest, SpatialBoundsAndRetentionInvariantToCyclicShift) {
        // 2,048 candidates in 16 repeating blocks of 128:
        //   64 high-importance splats at X=0,
        //   32 high-importance splats at X=10,
        //   32 low-importance splats at X=20.
        std::vector<RawStandardSplat> base;
        base.reserve(2048u);
        for (int blk = 0; blk < 16; ++blk) {
            for (int i = 0; i < 64; ++i) {
                base.push_back({0.0f, 0.0f, 0.0f, colorToDc(0.9f), colorToDc(0.1f), colorToDc(0.1f),
                                6.0f, 0.5f, 0.5f, 0.5f, 1, 0, 0, 0});
            }
            for (int i = 0; i < 32; ++i) {
                base.push_back({10.0f, 0.0f, 0.0f, colorToDc(0.1f), colorToDc(0.9f), colorToDc(0.1f),
                                6.0f, 0.5f, 0.5f, 0.5f, 1, 0, 0, 0});
            }
            for (int i = 0; i < 32; ++i) {
                base.push_back({20.0f, 0.0f, 0.0f, colorToDc(0.1f), colorToDc(0.2f), colorToDc(0.95f),
                                linearToLogit(0.25f), -3.5f, -3.5f, -3.5f, 1, 0, 0, 0});
            }
        }

        for (const size_t shift : {size_t{0u}, size_t{32u}, size_t{64u}, size_t{96u}, size_t{113u}}) {
            std::vector<RawStandardSplat> shifted(base.size());
            for (size_t i = 0; i < base.size(); ++i) {
                shifted[i] = base[(i + shift) % base.size()];
            }
            const auto bytes = buildStandardPly(shifted);
            MemoryByteReader reader(bytes);
            PlyHeaderInfo hdr{};
            ASSERT_EQ(parsePlyHeader(reader, hdr), PlyReadStatus::Ok);

            MemoryBudget budget(kPlyMaxWorkingMemoryBytes);
            Deadline deadline(kPlyDefaultDeadlineMs);
            ScopedMemoryCharge charge;
            std::vector<GaussianSplat> retained;
            PlySampleOptions opts{};
            opts.max_candidate_vertices = 2048ull;
            opts.max_retained_splats = 512u;
            ASSERT_EQ(loadPlySplats(reader, hdr, retained, charge, budget, deadline, opts),
                      PlyReadStatus::Ok)
                << "shift=" << shift;
            EXPECT_EQ(retained.size(), 512u) << "shift=" << shift;

            size_t count_x0 = 0u;
            size_t count_x10 = 0u;
            size_t count_x20 = 0u;
            for (const auto& s : retained) {
                if (std::abs(s.x - 0.0f) < 0.5f) {
                    ++count_x0;
                } else if (std::abs(s.x - 10.0f) < 0.5f) {
                    ++count_x10;
                } else if (std::abs(s.x - 20.0f) < 0.5f) {
                    ++count_x20;
                }
            }
            EXPECT_GT(count_x0, 0u) << "shift=" << shift;
            EXPECT_GT(count_x10, 0u) << "shift=" << shift;
            EXPECT_GT(count_x20, 0u) << "shift=" << shift;
            releaseVectorWithCharge(retained, charge);
        }
    }

    TEST(ThumbnailPlyTest, Anisotropic60Deg1024pxRenderStrictLowPassFloor) {
        // High-aspect-ratio splat (1, 1e-6, 1e-6) rotated 60 deg around Z at 1024x1024.
        const float half_60 = 0.52359878f; // pi / 6 -> 60 deg rotation
        const std::vector<RawStandardSplat> aniso60 = {
            {0.0f, 0.0f, 0.0f, colorToDc(0.1f), colorToDc(0.95f), colorToDc(0.3f),
             6.0f, std::log(1.0f), std::log(1e-6f), std::log(1e-6f),
             std::cos(half_60), 0.0f, 0.0f, std::sin(half_60)},
        };
        const auto bytes = buildStandardPly(aniso60);
        MemoryByteReader reader(bytes);
        RgbaImage img{};
        ASSERT_EQ(renderPlyThumbnail(reader, 1024u, img), PlyRenderStatus::Ok);
        EXPECT_EQ(img.width, 1024u);
        EXPECT_EQ(img.height, 1024u);
        EXPECT_TRUE(hasForegroundContrast(img));
    }

} // namespace
