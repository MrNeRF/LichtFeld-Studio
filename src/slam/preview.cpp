/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */
#include "preview.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <slam/display_orientation.hpp>
#include <vector>

namespace lfs::slam {
    namespace {
        using Color = std::array<uint8_t, 3>;

        inline void blendPixel(uint8_t* out, int width, int height, int x, int y, Color c, float alpha) {
            if (x < 0 || y < 0 || x >= width || y >= height || alpha <= 0.0f)
                return;
            uint8_t* dst = out + (y * width + x) * 3;
            const float inv = 1.0f - alpha;
            dst[0] = static_cast<uint8_t>(std::clamp(c[0] * alpha + dst[0] * inv, 0.0f, 255.0f));
            dst[1] = static_cast<uint8_t>(std::clamp(c[1] * alpha + dst[1] * inv, 0.0f, 255.0f));
            dst[2] = static_cast<uint8_t>(std::clamp(c[2] * alpha + dst[2] * inv, 0.0f, 255.0f));
        }

        // Fast anti-aliased line (Wu-style fractional coverage along minor axis).
        void drawLineAA(uint8_t* out, int width, int height, float x0, float y0, float x1, float y1,
                        Color c, float alpha) {
            float dx = x1 - x0;
            float dy = y1 - y0;
            const bool steep = std::abs(dy) > std::abs(dx);
            if (steep) {
                std::swap(x0, y0);
                std::swap(x1, y1);
                std::swap(dx, dy);
            }
            if (x0 > x1) {
                std::swap(x0, x1);
                std::swap(y0, y1);
                dx = -dx;
                dy = -dy;
            }
            const float grad = std::abs(dx) > 1e-4f ? (dy / dx) : 0.0f;
            const int x_start = std::max(0, int(std::floor(x0)));
            const int x_end = std::min((steep ? height : width) - 1, int(std::ceil(x1)));
            float y = y0 + grad * (float(x_start) - x0);
            for (int x = x_start; x <= x_end; ++x) {
                const int iy = int(std::floor(y));
                const float frac = y - float(iy);
                if (steep) {
                    blendPixel(out, width, height, iy, x, c, alpha * (1.0f - frac));
                    blendPixel(out, width, height, iy + 1, x, c, alpha * frac);
                } else {
                    blendPixel(out, width, height, x, iy, c, alpha * (1.0f - frac));
                    blendPixel(out, width, height, x, iy + 1, c, alpha * frac);
                }
                y += grad;
            }
        }

        void drawDot(uint8_t* out, int width, int height, int cx, int cy, Color c, int radius, float alpha = 1.0f) {
            for (int dy = -radius; dy <= radius; ++dy) {
                for (int dx = -radius; dx <= radius; ++dx) {
                    if (dx * dx + dy * dy <= radius * radius + 1)
                        blendPixel(out, width, height, cx + dx, cy + dy, c, alpha);
                }
            }
        }

        void drawRing(uint8_t* out, int width, int height, int cx, int cy, Color c, int radius, float alpha = 0.85f) {
            const float r_lo = std::max(0.0f, float(radius) - 0.85f);
            const float r_hi = float(radius) + 0.85f;
            for (int dy = -radius - 1; dy <= radius + 1; ++dy) {
                for (int dx = -radius - 1; dx <= radius + 1; ++dx) {
                    const float d = std::sqrt(float(dx * dx + dy * dy));
                    if (d >= r_lo && d <= r_hi) {
                        const float cov = 1.0f - std::abs(d - float(radius)) / 0.85f;
                        blendPixel(out, width, height, cx + dx, cy + dy, c, alpha * std::clamp(cov, 0.0f, 1.0f));
                    }
                }
            }
        }

        void blitScaled(uint8_t* dst, int dst_w, int dst_h, int dst_x0, int dst_y0, int pane_w, int pane_h,
                        const core::Tensor& src_rgb, const DisplayOrientation& orientation, float dim_factor = 1.0f) {
            if (pane_w <= 0 || pane_h <= 0 || dst_x0 < 0 || dst_y0 < 0 || dst_x0 >= dst_w || dst_y0 >= dst_h)
                return;
            const auto footprint = orientation.size(pane_w, pane_h);
            if (footprint.x > dst_w - dst_x0 || footprint.y > dst_h - dst_y0)
                return;
            if (!src_rgb.is_valid() || src_rgb.ndim() != 3 || src_rgb.shape()[2] != 3)
                return;
            const auto cpu = src_rgb.device() == core::Device::CPU ? src_rgb.contiguous() : src_rgb.cpu().contiguous();
            const int src_h = int(cpu.shape()[0]);
            const int src_w = int(cpu.shape()[1]);
            if (src_w <= 0 || src_h <= 0)
                return;
            const uint8_t* src = cpu.ptr<uint8_t>();
            const auto corner = glm::ivec2(dst_x0, dst_y0) + orientation.origin(pane_w, pane_h);
            const int dx = orientation.x.y * dst_w + orientation.x.x;
            const int dy = orientation.y.y * dst_w + orientation.y.x;
            const bool apply_dim = dim_factor < 0.999f;
            const uint32_t dim_fp = static_cast<uint32_t>(std::clamp(std::lround(dim_factor * 256.0f), 0L, 256L));
            if (dx == 1 && !apply_dim && src_w == pane_w && src_h == pane_h) {
                for (int y = 0; y < pane_h; ++y) {
                    const uint8_t* srow = src + size_t(y) * size_t(src_w) * 3;
                    uint8_t* drow = dst + size_t(corner.y * dst_w + corner.x + y * dy) * 3;
                    std::memcpy(drow, srow, size_t(pane_w) * 3);
                }
                return;
            }
            std::vector<int> sx_lut(static_cast<size_t>(pane_w));
            for (int x = 0; x < pane_w; ++x)
                sx_lut[size_t(x)] = (src_w == pane_w) ? x : (x * src_w) / pane_w;
            for (int y = 0; y < pane_h; ++y) {
                const int sy = (src_h == pane_h) ? y : (y * src_h) / pane_h;
                const uint8_t* srow = src + size_t(sy) * size_t(src_w) * 3;
                const int row = corner.y * dst_w + corner.x + y * dy;
                if (apply_dim) {
                    for (int x = 0; x < pane_w; ++x) {
                        const uint8_t* s = srow + size_t(sx_lut[size_t(x)]) * 3;
                        uint8_t* d = dst + size_t(row + x * dx) * 3;
                        d[0] = static_cast<uint8_t>((uint32_t(s[0]) * dim_fp) >> 8);
                        d[1] = static_cast<uint8_t>((uint32_t(s[1]) * dim_fp) >> 8);
                        d[2] = static_cast<uint8_t>((uint32_t(s[2]) * dim_fp) >> 8);
                    }
                } else {
                    for (int x = 0; x < pane_w; ++x) {
                        const uint8_t* s = srow + size_t(sx_lut[size_t(x)]) * 3;
                        uint8_t* d = dst + size_t(row + x * dx) * 3;
                        d[0] = s[0];
                        d[1] = s[1];
                        d[2] = s[2];
                    }
                }
            }
        }

        Color depthMatchColor(float depth) {
            // Smooth emerald -> teal -> sky-cyan gradient for clean readable match lines.
            if (!(depth > 0.0f))
                return {76, 232, 168};
            const float t = std::clamp(std::log2(1.0f + depth) / 4.5f, 0.0f, 1.0f);
            return {
                uint8_t(56 + t * 34),
                uint8_t(236 - t * 24),
                uint8_t(152 + t * 98),
            };
        }
    } // namespace

    core::Tensor orientPlaybackPreview(const core::Tensor& rgb, int rotation) {
        if (!rgb.is_valid())
            return {};
        if (rotation == 0 || rgb.dtype() != core::DataType::UInt8 || rgb.ndim() != 3 || rgb.shape()[2] != 3)
            return rgb.device() == core::Device::CPU ? rgb : rgb.cpu();
        const int h = int(rgb.shape()[0]), w = int(rgb.shape()[1]);
        const DisplayOrientation orientation(rotation);
        const auto size = orientation.size(w, h);
        auto result = core::Tensor::empty({size_t(size.y), size_t(size.x), 3}, core::Device::CPU, core::DataType::UInt8);
        blitScaled(result.ptr<uint8_t>(), size.x, size.y, 0, 0, w, h, rgb, orientation);
        return result;
    }

    core::Tensor renderPreview(const core::Tensor& rgb, const std::vector<DisplayPoint>& features,
                               const std::vector<glm::dvec3>& points, const Snapshot& snapshot) {
        (void)points;
        constexpr int video_width = 640;
        const DisplayOrientation orientation(snapshot.display_rotation);
        const int source_width = int(rgb.shape()[1]), source_height = int(rgb.shape()[0]);
        const int video_height = std::max(1, int(std::lround(double(source_height) * video_width / std::max(1, source_width))));
        const auto size = orientation.size(video_width, video_height);
        const int width = size.x, height = std::max(320, size.y), top = (height - size.y) / 2;
        auto result = core::Tensor::empty({size_t(height), size_t(width), 3}, core::Device::CPU, core::DataType::UInt8);
        auto* output = result.ptr<uint8_t>();
        std::fill(output, output + width * height * 3, uint8_t(22));
        blitScaled(output, width, height, 0, top, video_width, video_height, rgb, orientation);

        const int ref_w = std::max(1, snapshot.image_width);
        const int ref_h = std::max(1, snapshot.image_height);
        for (const auto& feature : features) {
            const auto pixel = orientation.point(feature.pixel.x * video_width / ref_w, feature.pixel.y * video_height / ref_h, video_width, video_height);
            const int x = int(pixel.x), y = top + int(pixel.y);
            drawDot(output, width, height, x, y, {12, 12, 14}, 2, 0.9f);
            drawDot(output, width, height, x, y, feature.mapped ? Color{76, 231, 160} : Color{246, 191, 70}, 1, 1.0f);
        }
        return result;
    }

    core::Tensor renderSideBySideMatchPreview(
        const core::Tensor& curr_rgb,
        const std::vector<DisplayPoint>& curr_features,
        const MatchPreviewInput& match_input,
        const Snapshot& snapshot) {
        if (!match_input.ref_rgb.is_valid()) {
            return renderPreview(curr_rgb, curr_features, {}, snapshot);
        }

        constexpr int pane_w = 480;
        constexpr int gap_w = 4;
        const DisplayOrientation orientation(snapshot.display_rotation);
        const int src_w = std::max(1, int(curr_rgb.shape()[1]));
        const int src_h = std::max(1, int(curr_rgb.shape()[0]));
        const int pane_h = std::clamp(int(std::lround(double(src_h) * pane_w / src_w)), 200, 360);
        const auto pane = orientation.size(pane_w, pane_h);
        const int total_h = pane.y, total_w = pane.x * 2 + gap_w;

        auto result = core::Tensor::empty({size_t(total_h), size_t(total_w), 3}, core::Device::CPU, core::DataType::UInt8);
        uint8_t* out = result.ptr<uint8_t>();
        std::fill(out, out + total_w * total_h * 3, uint8_t(20));

        // Subtle dim (0.86x) so crisp emerald/cyan feature match lines read cleanly at a glance.
        blitScaled(out, total_w, total_h, 0, 0, pane_w, pane_h, match_input.ref_rgb, orientation, 0.86f);
        blitScaled(out, total_w, total_h, pane.x + gap_w, 0, pane_w, pane_h, curr_rgb, orientation, 0.90f);

        // Clean center divider accent.
        for (int y = 0; y < total_h; ++y) {
            for (int x = pane.x; x < pane.x + gap_w; ++x) {
                uint8_t* p = out + (y * total_w + x) * 3;
                p[0] = 44;
                p[1] = 48;
                p[2] = 56;
            }
        }

        const float img_w = float(std::max(1, snapshot.image_width));
        const float img_h = float(std::max(1, snapshot.image_height));
        const float ref_w = float(std::max(1, match_input.ref_width > 0 ? match_input.ref_width : snapshot.image_width));
        const float ref_h = float(std::max(1, match_input.ref_height > 0 ? match_input.ref_height : snapshot.image_height));

        // Draw crisp neon-emerald tracked landmark rings on the live right pane first.
        for (const auto& f : curr_features) {
            const auto pixel = orientation.point(f.pixel.x * pane_w / img_w, f.pixel.y * pane_h / img_h, pane_w, pane_h);
            const int x = pane.x + gap_w + int(pixel.x), y = int(pixel.y);
            if (f.mapped) {
                drawRing(out, total_w, total_h, x, y, {38, 248, 162}, 4, 0.55f);
                drawDot(out, total_w, total_h, x, y, {12, 16, 18}, 2, 0.80f);
                drawDot(out, total_w, total_h, x, y, {58, 250, 174}, 1, 1.0f);
            } else {
                drawDot(out, total_w, total_h, x, y, {246, 191, 70}, 1, 0.40f);
            }
        }

        // Draw spatially distributed anti-aliased connecting match lines across left -> right!
        // Cap at ~72 well-spread lines using an 8x6 spatial bucket grid so the view stays
        // crystal-clear and informative rather than tangled spaghetti.
        constexpr int kGridX = 10, kGridY = 7;
        std::array<bool, kGridX * kGridY> occupied{};
        occupied.fill(false);

        std::vector<const DisplayMatchPair*> selected;
        selected.reserve(kGridX * kGridY);
        for (const auto& m : match_input.matches) {
            if (!m.inlier)
                continue;
            const int gx = std::clamp(int(m.curr_pixel.x * kGridX / img_w), 0, kGridX - 1);
            const int gy = std::clamp(int(m.curr_pixel.y * kGridY / img_h), 0, kGridY - 1);
            if (!occupied[gy * kGridX + gx]) {
                occupied[gy * kGridX + gx] = true;
                selected.push_back(&m);
            }
        }

        for (const auto* m : selected) {
            const auto ref = orientation.point(m->ref_pixel.x * pane_w / ref_w, m->ref_pixel.y * pane_h / ref_h, pane_w, pane_h);
            const auto live = orientation.point(m->curr_pixel.x * pane_w / img_w, m->curr_pixel.y * pane_h / img_h, pane_w, pane_h);
            const float x0 = ref.x, y0 = ref.y, x1 = pane.x + gap_w + live.x, y1 = live.y;
            const Color col = depthMatchColor(m->depth);
            drawLineAA(out, total_w, total_h, x0, y0, x1, y1, col, 0.62f);
            drawDot(out, total_w, total_h, int(std::lround(x0)), int(std::lround(y0)), {10, 12, 14}, 3, 0.85f);
            drawDot(out, total_w, total_h, int(std::lround(x0)), int(std::lround(y0)), col, 2, 1.0f);
            drawDot(out, total_w, total_h, int(std::lround(x1)), int(std::lround(y1)), {10, 12, 14}, 3, 0.85f);
            drawDot(out, total_w, total_h, int(std::lround(x1)), int(std::lround(y1)), col, 2, 1.0f);
        }

        // Subtle colored top indicator bar: amber-blue on left (Ref Keyframe), emerald on right (Live Frame).
        for (int y = 0; y < 3; ++y) {
            for (int x = 0; x < pane_w; ++x)
                blendPixel(out, total_w, total_h, x, y, {94, 174, 255}, 0.85f);
            for (int x = pane_w + gap_w; x < total_w; ++x)
                blendPixel(out, total_w, total_h, x, y, {76, 232, 164}, 0.85f);
        }

        return result;
    }

    namespace {
        Color flowDepthColor(const float depth) {
            // Emerald (near) -> sky-blue (far) matching the Capture Timeline Variant B palette.
            if (!(depth > 0.0f))
                return {52, 211, 153};
            const float t = std::clamp(std::log2(1.0f + depth) / 4.2f, 0.0f, 1.0f);
            return {
                uint8_t(std::lround(52.0f + t * (90.0f - 52.0f))),
                uint8_t(std::lround(211.0f + t * (178.0f - 211.0f))),
                uint8_t(std::lround(153.0f + t * (255.0f - 153.0f))),
            };
        }

        void drawFadedFlowTail(uint8_t* out, const int width, const int height,
                               const float x0, const float y0, const float x1, const float y1,
                               const Color c) {
            constexpr int kSegments = 4;
            for (int s = 0; s < kSegments; ++s) {
                const float t0 = float(s) / float(kSegments);
                const float t1 = float(s + 1) / float(kSegments);
                const float sx0 = x0 + (x1 - x0) * t0;
                const float sy0 = y0 + (y1 - y0) * t0;
                const float sx1 = x0 + (x1 - x0) * t1;
                const float sy1 = y0 + (y1 - y0) * t1;
                const float alpha = 0.16f + 0.66f * ((t0 + t1) * 0.5f);
                drawLineAA(out, width, height, sx0, sy0, sx1, sy1, c, alpha);
            }
        }
    } // namespace

    core::Tensor renderRefPreview(const core::Tensor& ref_rgb, const Snapshot& snapshot) {
        if (!ref_rgb.is_valid() || ref_rgb.ndim() != 3 || ref_rgb.shape()[2] != 3)
            return {};
        const DisplayOrientation orientation(snapshot.display_rotation);
        const int src_w = std::max(1, int(ref_rgb.shape()[1]));
        const int src_h = std::max(1, int(ref_rgb.shape()[0]));
        // Never waste CPU upscaling already-compact DCT previews (let Vulkan's linear sampler scale).
        const int pane_w = std::min(src_w, 480);
        const int pane_h = std::clamp(int(std::lround(double(src_h) * pane_w / src_w)), 180, 480);
        const auto pane = orientation.size(pane_w, pane_h);
        auto result = core::Tensor::empty({size_t(pane.y), size_t(pane.x), 3}, core::Device::CPU, core::DataType::UInt8);
        uint8_t* out = result.ptr<uint8_t>();
        blitScaled(out, pane.x, pane.y, 0, 0, pane_w, pane_h, ref_rgb, orientation, 0.92f);
        return result;
    }

    core::Tensor renderLiveFlowPreview(
        const core::Tensor& curr_rgb,
        const std::vector<DisplayPoint>& curr_features,
        const MatchPreviewInput& match_input,
        const Snapshot& snapshot,
        const core::Tensor* overlay_valid_mask) {
        if (!curr_rgb.is_valid() || curr_rgb.ndim() != 3 || curr_rgb.shape()[2] != 3)
            return {};

        const DisplayOrientation orientation(snapshot.display_rotation);
        const int src_w = std::max(1, int(curr_rgb.shape()[1]));
        const int src_h = std::max(1, int(curr_rgb.shape()[0]));
        // Avoid CPU upscale on compact previews (e.g. 364px Tersus DCT previews stay native 364px).
        const int pane_w = std::min(src_w, 480);
        const int pane_h = std::clamp(int(std::lround(double(src_h) * pane_w / src_w)), 180, 480);
        const auto pane = orientation.size(pane_w, pane_h);

        auto result = core::Tensor::empty({size_t(pane.y), size_t(pane.x), 3}, core::Device::CPU, core::DataType::UInt8);
        uint8_t* out = result.ptr<uint8_t>();
        blitScaled(out, pane.x, pane.y, 0, 0, pane_w, pane_h, curr_rgb, orientation, 0.94f);

        if (overlay_valid_mask && overlay_valid_mask->is_valid() && overlay_valid_mask->ndim() == 2 &&
            overlay_valid_mask->dtype() == core::DataType::UInt8) {
            const auto mask_cpu = overlay_valid_mask->device() == core::Device::CPU
                                      ? overlay_valid_mask->contiguous()
                                      : overlay_valid_mask->cpu().contiguous();
            const int mh = int(mask_cpu.shape()[0]);
            const int mw = int(mask_cpu.shape()[1]);
            if (mw > 0 && mh > 0) {
                const uint8_t* mptr = mask_cpu.ptr<uint8_t>();
                const auto corner = orientation.origin(pane_w, pane_h);
                const int dx = orientation.x.y * pane.x + orientation.x.x;
                const int dy = orientation.y.y * pane.x + orientation.y.x;
                constexpr float kAlpha = 0.40f;
                constexpr float kInv = 1.0f - kAlpha;
                constexpr float kTintR = 235.0f * kAlpha;
                constexpr float kTintG = 78.0f * kAlpha;
                constexpr float kTintB = 78.0f * kAlpha;
                std::vector<int> mx_lut(static_cast<size_t>(pane_w));
                for (int x = 0; x < pane_w; ++x)
                    mx_lut[size_t(x)] = (mw == pane_w) ? x : (x * mw) / pane_w;
                for (int y = 0; y < pane_h; ++y) {
                    const int my = (mh == pane_h) ? y : (y * mh) / pane_h;
                    const uint8_t* mrow = mptr + size_t(my) * size_t(mw);
                    const int row_base = corner.y * pane.x + corner.x + y * dy;
                    for (int x = 0; x < pane_w; ++x) {
                        if (mrow[mx_lut[size_t(x)]] != 0)
                            continue;
                        uint8_t* d = out + size_t(row_base + x * dx) * 3;
                        d[0] = static_cast<uint8_t>(std::clamp(kTintR + float(d[0]) * kInv, 0.0f, 255.0f));
                        d[1] = static_cast<uint8_t>(std::clamp(kTintG + float(d[1]) * kInv, 0.0f, 255.0f));
                        d[2] = static_cast<uint8_t>(std::clamp(kTintB + float(d[2]) * kInv, 0.0f, 255.0f));
                    }
                }
            }
        }

        const int fallback_w = match_input.ref_width > 0 ? match_input.ref_width : src_w;
        const int fallback_h = match_input.ref_height > 0 ? match_input.ref_height : src_h;
        const float img_w = float(std::max(1, snapshot.image_width > 0 ? snapshot.image_width : fallback_w));
        const float img_h = float(std::max(1, snapshot.image_height > 0 ? snapshot.image_height : fallback_h));
        const float ref_w = float(std::max(1, match_input.ref_width > 0 ? match_input.ref_width : int(img_w)));
        const float ref_h = float(std::max(1, match_input.ref_height > 0 ? match_input.ref_height : int(img_h)));

        // Quiet muted-slate 1 px candidate dots for unmatched keypoints.
        for (const auto& f : curr_features) {
            if (f.mapped)
                continue;
            const auto pixel = orientation.point(
                f.pixel.x * float(pane_w) / img_w,
                f.pixel.y * float(pane_h) / img_h,
                pane_w, pane_h);
            blendPixel(out, pane.x, pane.y, int(std::lround(pixel.x)), int(std::lround(pixel.y)),
                       {139, 147, 161}, 0.36f);
        }

        // Spatially distributed optical-flow vectors (~90 max across an 11x9 grid) so trails stay
        // crisp and legible even in high-feature outdoor scenes.
        constexpr int kGridX = 11, kGridY = 9;
        std::array<bool, kGridX * kGridY> occupied{};
        occupied.fill(false);

        std::vector<const DisplayMatchPair*> selected;
        selected.reserve(kGridX * kGridY);
        for (const auto& m : match_input.matches) {
            if (!m.inlier)
                continue;
            const int gx = std::clamp(int(m.curr_pixel.x * float(kGridX) / img_w), 0, kGridX - 1);
            const int gy = std::clamp(int(m.curr_pixel.y * float(kGridY) / img_h), 0, kGridY - 1);
            if (!occupied[size_t(gy * kGridX + gx)]) {
                occupied[size_t(gy * kGridX + gx)] = true;
                selected.push_back(&m);
            }
        }

        const float min_dim = float(std::min(pane.x, pane.y));
        const float wide_thresh = 0.20f * min_dim;
        const float max_tail = 0.16f * min_dim;

        for (const auto* m : selected) {
            const auto ref = orientation.point(
                m->ref_pixel.x * float(pane_w) / ref_w,
                m->ref_pixel.y * float(pane_h) / ref_h,
                pane_w, pane_h);
            const auto live = orientation.point(
                m->curr_pixel.x * float(pane_w) / img_w,
                m->curr_pixel.y * float(pane_h) / img_h,
                pane_w, pane_h);
            float x0 = ref.x, y0 = ref.y;
            const float x1 = live.x, y1 = live.y;
            const float dx = x1 - x0;
            const float dy = y1 - y0;
            const float len = std::hypot(dx, dy);
            const Color col = flowDepthColor(m->depth);

            if (len > 1.5f) {
                if (len > wide_thresh) {
                    // Wide baseline: keep only the last 30% of the trail (capped at 16% of tile size).
                    const float keep_len = std::min(len * 0.30f, max_tail);
                    const float scale = keep_len / len;
                    x0 = x1 - dx * scale;
                    y0 = y1 - dy * scale;
                }
                drawFadedFlowTail(out, pane.x, pane.y, x0, y0, x1, y1, col);
            }
            const int hx = int(std::lround(x1));
            const int hy = int(std::lround(y1));
            drawDot(out, pane.x, pane.y, hx, hy, {12, 16, 20}, 3, 0.85f);
            drawDot(out, pane.x, pane.y, hx, hy, col, 2, 1.0f);
        }

        // If no matches exist yet (first reference frame), draw mapped features cleanly.
        if (selected.empty()) {
            for (const auto& f : curr_features) {
                if (!f.mapped)
                    continue;
                const auto pixel = orientation.point(
                    f.pixel.x * float(pane_w) / img_w,
                    f.pixel.y * float(pane_h) / img_h,
                    pane_w, pane_h);
                const int hx = int(std::lround(pixel.x));
                const int hy = int(std::lround(pixel.y));
                drawDot(out, pane.x, pane.y, hx, hy, {12, 16, 20}, 3, 0.85f);
                drawDot(out, pane.x, pane.y, hx, hy, {52, 211, 153}, 2, 1.0f);
            }
        }

        return result;
    }
} // namespace lfs::slam
