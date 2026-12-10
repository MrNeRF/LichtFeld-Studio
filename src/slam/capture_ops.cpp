/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "slam/capture_ops.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace lfs::slam {
    namespace {
        [[nodiscard]] core::Tensor toCpuU8Mask2D(const core::Tensor& src) {
            if (!src.is_valid())
                return {};
            core::Tensor cpu = src.device() == core::Device::CPU ? src : src.cpu();
            if (cpu.dtype() != core::DataType::UInt8)
                cpu = cpu.to(core::DataType::UInt8);
            if (cpu.ndim() == 3 && cpu.shape()[2] == 1)
                cpu = cpu.squeeze(2);
            else if (cpu.ndim() == 3 && cpu.shape()[0] == 1)
                cpu = cpu.squeeze(0);
            if (cpu.ndim() != 2 || cpu.shape()[0] == 0 || cpu.shape()[1] == 0)
                return {};
            return cpu.contiguous();
        }

        class MaskSampler {
        public:
            explicit MaskSampler(const core::Tensor& source)
                : mask_(toCpuU8Mask2D(source)) {
                if (mask_.is_valid()) {
                    data_ = mask_.ptr<uint8_t>();
                    width_ = static_cast<int>(mask_.shape()[1]);
                    height_ = static_cast<int>(mask_.shape()[0]);
                }
            }

            [[nodiscard]] bool is_valid() const noexcept { return data_ != nullptr; }

            [[nodiscard]] bool sample(const int x, const int y, const int w, const int h) const noexcept {
                if (!data_ || w <= 0 || h <= 0 || width_ <= 0 || height_ <= 0)
                    return false;
                const int sx = std::clamp((width_ == w) ? x : (x * width_) / w, 0, width_ - 1);
                const int sy = std::clamp((height_ == h) ? y : (y * height_) / h, 0, height_ - 1);
                return data_[static_cast<size_t>(sy) * width_ + sx] != 0;
            }

        private:
            core::Tensor mask_;
            const uint8_t* data_ = nullptr;
            int width_ = 0;
            int height_ = 0;
        };
    } // namespace

    bool maskAnyNonzeroU8(const core::Tensor& mask) {
        if (!mask.is_valid())
            return false;
        core::Tensor cpu = mask.device() == core::Device::CPU ? mask : mask.cpu();
        if (cpu.dtype() != core::DataType::UInt8)
            cpu = cpu.to(core::DataType::UInt8);
        cpu = cpu.contiguous();
        const uint8_t* ptr = cpu.ptr<uint8_t>();
        const size_t n = cpu.numel();
        for (size_t i = 0; i < n; ++i) {
            if (ptr[i] != 0)
                return true;
        }
        return false;
    }

    core::Tensor overlayToMaskedU8(const core::Tensor& overlay, const int out_h, const int out_w) {
        auto out = core::Tensor::zeros({size_t(std::max(0, out_h)), size_t(std::max(0, out_w))},
                                       core::Device::CPU, core::DataType::UInt8);
        if (!overlay.is_valid() || overlay.ndim() < 2 || out_h <= 0 || out_w <= 0)
            return out;
        core::Tensor cpu = overlay.device() == core::Device::CPU ? overlay : overlay.cpu();
        cpu = cpu.contiguous();
        const int sh = static_cast<int>(cpu.shape()[0]);
        const int sw = static_cast<int>(cpu.shape()[1]);
        const int sc = cpu.ndim() >= 3 ? static_cast<int>(cpu.shape()[2]) : 1;
        if (sh <= 0 || sw <= 0)
            return out;

        uint8_t* dst = out.ptr<uint8_t>();
        const bool is_u8 = cpu.dtype() == core::DataType::UInt8;
        const core::Tensor fcpu = is_u8 ? core::Tensor{} : cpu.to(core::DataType::Float32).contiguous();
        const uint8_t* u8p = is_u8 ? cpu.ptr<uint8_t>() : nullptr;
        const float* fp = is_u8 ? nullptr : fcpu.ptr<float>();
        float max_val = 0.0f;
        if (!is_u8) {
            const size_t total = fcpu.numel();
            for (size_t i = 0; i < total; ++i)
                max_val = std::max(max_val, fp[i]);
        }
        const float thresh = is_u8 ? 127.5f : (max_val > 1.5f ? 127.5f : 0.5f);
        for (int y = 0; y < out_h; ++y) {
            const int sy = std::clamp((y * sh) / out_h, 0, sh - 1);
            for (int x = 0; x < out_w; ++x) {
                const int sx = std::clamp((x * sw) / out_w, 0, sw - 1);
                const size_t base = (static_cast<size_t>(sy) * sw + sx) * sc;
                float val = 0.0f;
                if (sc == 4) {
                    val = is_u8 ? float(u8p[base + 3]) : fp[base + 3];
                } else if (sc > 1) {
                    for (int c = 0; c < sc; ++c)
                        val = std::max(val, is_u8 ? float(u8p[base + c]) : fp[base + c]);
                } else {
                    val = is_u8 ? float(u8p[base]) : fp[base];
                }
                if (val > thresh)
                    dst[static_cast<size_t>(y) * out_w + x] = 255;
            }
        }
        return out;
    }

    core::Tensor validToMaskedU8(const core::Tensor& valid_mask, const int out_h, const int out_w) {
        auto out = core::Tensor::zeros({size_t(std::max(0, out_h)), size_t(std::max(0, out_w))},
                                       core::Device::CPU, core::DataType::UInt8);
        if (!valid_mask.is_valid() || valid_mask.ndim() < 2 || out_h <= 0 || out_w <= 0)
            return out;
        core::Tensor cpu = valid_mask.device() == core::Device::CPU ? valid_mask : valid_mask.cpu();
        if (cpu.dtype() != core::DataType::UInt8)
            cpu = cpu.to(core::DataType::UInt8);
        cpu = cpu.contiguous();
        const int sh = static_cast<int>(cpu.shape()[0]);
        const int sw = static_cast<int>(cpu.shape()[1]);
        const int sc = cpu.ndim() >= 3 ? static_cast<int>(cpu.shape()[2]) : 1;
        if (sh <= 0 || sw <= 0)
            return out;
        const uint8_t* src = cpu.ptr<uint8_t>();
        uint8_t* dst = out.ptr<uint8_t>();
        for (int y = 0; y < out_h; ++y) {
            const int sy = std::clamp((y * sh) / out_h, 0, sh - 1);
            for (int x = 0; x < out_w; ++x) {
                const int sx = std::clamp((x * sw) / out_w, 0, sw - 1);
                if (src[(static_cast<size_t>(sy) * sw + sx) * sc] < 128)
                    dst[static_cast<size_t>(y) * out_w + x] = 255;
            }
        }
        return out;
    }

    void stampBrushSegment(core::Tensor& mask,
                           const double x0,
                           const double y0,
                           const double x1,
                           const double y1,
                           const double radius_px,
                           const bool value,
                           const core::Tensor& clip_valid) {
        if (!mask.is_valid() || mask.device() != core::Device::CPU ||
            mask.dtype() != core::DataType::UInt8 || mask.ndim() != 2) {
            throw std::invalid_argument("stampBrushSegment: mask must be a CPU uint8 [H, W] tensor");
        }
        const int h = static_cast<int>(mask.shape()[0]);
        const int w = static_cast<int>(mask.shape()[1]);
        uint8_t* dst = mask.ptr<uint8_t>();
        const MaskSampler clip(clip_valid);
        const bool has_clip = clip.is_valid();
        const double r = std::max(1.0, radius_px);
        const double r2 = r * r;
        const int ri = static_cast<int>(std::ceil(r));
        const double dist = std::hypot(x1 - x0, y1 - y0);
        const int steps = std::max(1, static_cast<int>(std::ceil(dist / std::max(1.0, r / 3.0))));
        const uint8_t fill = value ? 255 : 0;
        for (int k = 0; k <= steps; ++k) {
            const double u = double(k) / double(steps);
            const int cx = static_cast<int>(std::lround(x0 + (x1 - x0) * u));
            const int cy = static_cast<int>(std::lround(y0 + (y1 - y0) * u));
            const int sy0 = std::max(0, cy - ri);
            const int sy1 = std::min(h, cy + ri + 1);
            const int sx0 = std::max(0, cx - ri);
            const int sx1 = std::min(w, cx + ri + 1);
            for (int y = sy0; y < sy1; ++y) {
                const double dy = double(y - cy);
                for (int x = sx0; x < sx1; ++x) {
                    const double dx = double(x - cx);
                    if (dx * dx + dy * dy > r2)
                        continue;
                    if (has_clip && !clip.sample(x, y, w, h))
                        continue;
                    dst[static_cast<size_t>(y) * w + x] = fill;
                }
            }
        }
    }

    core::Tensor combineMasksToValidU8(const int h,
                                       const int w,
                                       const core::Tensor& static_masked,
                                       const core::Tensor& frame_add,
                                       const core::Tensor& frame_erase,
                                       const core::Tensor& sam_masked) {
        const MaskSampler st(static_masked);
        const MaskSampler add(frame_add);
        const MaskSampler er(frame_erase);
        const MaskSampler sam(sam_masked);
        auto out = core::Tensor::full({size_t(std::max(0, h)), size_t(std::max(0, w))},
                                      255.0f, core::Device::CPU, core::DataType::UInt8);
        if (h <= 0 || w <= 0)
            return out;
        uint8_t* dst = out.ptr<uint8_t>();
        for (int y = 0; y < h; ++y) {
            for (int x = 0; x < w; ++x) {
                bool m = (st.is_valid() && st.sample(x, y, w, h)) ||
                         (sam.is_valid() && sam.sample(x, y, w, h)) ||
                         (add.is_valid() && add.sample(x, y, w, h));
                if (er.is_valid() && er.sample(x, y, w, h))
                    m = false;
                if (m)
                    dst[static_cast<size_t>(y) * w + x] = 0;
            }
        }
        return out;
    }

    core::Tensor combinePaintMaskedU8(const int h,
                                      const int w,
                                      const core::Tensor& static_masked,
                                      const core::Tensor& frame_add,
                                      const core::Tensor& frame_erase) {
        const MaskSampler st(static_masked);
        const MaskSampler add(frame_add);
        const MaskSampler er(frame_erase);
        if ((!st.is_valid() && !add.is_valid()) || h <= 0 || w <= 0)
            return {};
        auto out = core::Tensor::zeros({size_t(h), size_t(w)}, core::Device::CPU, core::DataType::UInt8);
        uint8_t* dst = out.ptr<uint8_t>();
        bool any = false;
        for (int y = 0; y < h; ++y) {
            for (int x = 0; x < w; ++x) {
                bool m = (st.is_valid() && st.sample(x, y, w, h)) ||
                         (add.is_valid() && add.sample(x, y, w, h));
                if (er.is_valid() && er.sample(x, y, w, h))
                    m = false;
                if (m) {
                    dst[static_cast<size_t>(y) * w + x] = 255;
                    any = true;
                }
            }
        }
        return any ? out : core::Tensor{};
    }

    CaptureMaskCoverage computeMaskCoverage(const int h,
                                            const int w,
                                            const core::Tensor& circle_valid,
                                            const core::Tensor& occluder_masked,
                                            const core::Tensor& sam_masked,
                                            const core::Tensor& paint_masked) {
        CaptureMaskCoverage cov;
        if (h <= 0 || w <= 0)
            return cov;
        const MaskSampler circ(circle_valid);
        const MaskSampler occ(occluder_masked);
        const MaskSampler sam(sam_masked);
        const MaskSampler pnt(paint_masked);
        size_t area = 0, c_rim = 0, c_paint = 0, c_sam = 0;
        for (int y = 0; y < h; ++y) {
            for (int x = 0; x < w; ++x) {
                if (circ.is_valid() && !circ.sample(x, y, w, h))
                    continue;
                ++area;
                if (occ.is_valid() && occ.sample(x, y, w, h))
                    ++c_rim;
                else if (pnt.is_valid() && pnt.sample(x, y, w, h))
                    ++c_paint;
                else if (sam.is_valid() && sam.sample(x, y, w, h))
                    ++c_sam;
            }
        }
        const double denom = area > 0 ? double(area) : 1.0;
        cov.rim = double(c_rim) / denom;
        cov.paint = double(c_paint) / denom;
        cov.sam = double(c_sam) / denom;
        cov.masked = double(c_rim + c_paint + c_sam) / denom;
        return cov;
    }

    core::Tensor composeMaskWell(
        const core::Tensor& frame_rgb,
        const core::Tensor& circle_valid,
        const core::Tensor& occluder_masked,
        const core::Tensor& sam_masked,
        const core::Tensor& paint_masked,
        const core::Tensor& static_masked,
        const CaptureMaskWellStyle& style,
        const std::vector<std::tuple<float, float, bool>>& points,
        const std::optional<std::array<float, 4>>& box,
        const std::optional<CaptureMaskCursor>& cursor) {
        core::Tensor frame = frame_rgb.device() == core::Device::CPU ? frame_rgb : frame_rgb.cpu();
        if (frame.dtype() != core::DataType::UInt8)
            frame = frame.to(core::DataType::UInt8);
        frame = frame.contiguous();
        const int h = static_cast<int>(frame.shape()[0]);
        const int w = static_cast<int>(frame.shape()[1]);
        const MaskSampler circ(circle_valid);
        const MaskSampler occ(occluder_masked);
        const MaskSampler sam(sam_masked);
        const MaskSampler pnt(paint_masked);
        const MaskSampler st(static_masked);

        const int out_w = style.show_training_view ? w * 2 : w;
        auto out = core::Tensor::empty({size_t(h), size_t(out_w), size_t(3)}, core::Device::CPU, core::DataType::UInt8);
        const uint8_t* fptr = frame.ptr<uint8_t>();
        uint8_t* optr = out.ptr<uint8_t>();
        const float a = std::clamp(style.alpha, 0.0f, 1.0f);

        std::vector<uint8_t> occ_grid(size_t(h) * w, 0);
        std::vector<uint8_t> usr_grid(size_t(h) * w, 0);
        std::vector<uint8_t> st_grid(size_t(h) * w, 0);
        for (int y = 0; y < h; ++y) {
            for (int x = 0; x < w; ++x) {
                const size_t idx = static_cast<size_t>(y) * w + x;
                const bool in_c = !circ.is_valid() || circ.sample(x, y, w, h);
                const bool is_occ = occ.is_valid() && occ.sample(x, y, w, h);
                const bool is_sam = sam.is_valid() && sam.sample(x, y, w, h);
                const bool is_pnt = pnt.is_valid() && pnt.sample(x, y, w, h);
                const bool is_st = st.is_valid() && st.sample(x, y, w, h);
                occ_grid[idx] = (is_occ && in_c) ? 1 : 0;
                usr_grid[idx] = ((is_sam || is_pnt) && in_c) ? 1 : 0;
                st_grid[idx] = (is_st && in_c) ? 1 : 0;

                const float r = fptr[idx * 3 + 0];
                const float g = fptr[idx * 3 + 1];
                const float b = fptr[idx * 3 + 2];
                float lr = r, lg = g, lb = b;
                const bool hatch = ((x + y) % 7) < 2;
                if (style.show_overlay) {
                    if (!in_c) {
                        lr = r * 0.18f + 10.0f * 0.82f;
                        lg = g * 0.18f + 12.0f * 0.82f;
                        lb = b * 0.18f + 18.0f * 0.82f;
                    } else {
                        if (is_occ) {
                            lr = lr * (1.0f - a) + style.warning_rgb[0] * a;
                            lg = lg * (1.0f - a) + style.warning_rgb[1] * a;
                            lb = lb * (1.0f - a) + style.warning_rgb[2] * a;
                            if (hatch) {
                                lr = 0.5f * (lr + style.warning_rgb[0]);
                                lg = 0.5f * (lg + style.warning_rgb[1]);
                                lb = 0.5f * (lb + style.warning_rgb[2]);
                            }
                        }
                        if (is_sam || is_pnt) {
                            lr = lr * (1.0f - a) + style.error_rgb[0] * a;
                            lg = lg * (1.0f - a) + style.error_rgb[1] * a;
                            lb = lb * (1.0f - a) + style.error_rgb[2] * a;
                        }
                    }
                }
                const size_t l_off = (static_cast<size_t>(y) * out_w + x) * 3;
                optr[l_off + 0] = static_cast<uint8_t>(std::clamp(std::lround(lr), 0L, 255L));
                optr[l_off + 1] = static_cast<uint8_t>(std::clamp(std::lround(lg), 0L, 255L));
                optr[l_off + 2] = static_cast<uint8_t>(std::clamp(std::lround(lb), 0L, 255L));

                if (!style.show_training_view)
                    continue;
                const bool keep = in_c && !is_occ && !is_sam && !is_pnt;
                const size_t r_off = (static_cast<size_t>(y) * out_w + (x + w)) * 3;
                if (keep) {
                    optr[r_off + 0] = fptr[idx * 3 + 0];
                    optr[r_off + 1] = fptr[idx * 3 + 1];
                    optr[r_off + 2] = fptr[idx * 3 + 2];
                } else if (in_c && hatch) {
                    optr[r_off + 0] = 46;
                    optr[r_off + 1] = 50;
                    optr[r_off + 2] = 60;
                } else {
                    optr[r_off + 0] = 20;
                    optr[r_off + 1] = 22;
                    optr[r_off + 2] = 26;
                }
            }
        }

        if (style.show_overlay) {
            for (int y = 1; y < h; ++y) {
                for (int x = 1; x < w; ++x) {
                    const size_t idx = static_cast<size_t>(y) * w + x;
                    const size_t l_off = (static_cast<size_t>(y) * out_w + x) * 3;
                    if (occ_grid[idx] && (occ_grid[idx] != occ_grid[idx - 1] || occ_grid[idx] != occ_grid[idx - w])) {
                        optr[l_off + 0] = static_cast<uint8_t>(std::clamp(std::lround(style.warning_rgb[0]), 0L, 255L));
                        optr[l_off + 1] = static_cast<uint8_t>(std::clamp(std::lround(style.warning_rgb[1]), 0L, 255L));
                        optr[l_off + 2] = static_cast<uint8_t>(std::clamp(std::lround(style.warning_rgb[2]), 0L, 255L));
                    }
                    if (usr_grid[idx] && (usr_grid[idx] != usr_grid[idx - 1] || usr_grid[idx] != usr_grid[idx - w])) {
                        optr[l_off + 0] = static_cast<uint8_t>(std::clamp(std::lround(style.error_rgb[0] * 1.25f), 0L, 255L));
                        optr[l_off + 1] = static_cast<uint8_t>(std::clamp(std::lround(style.error_rgb[1] * 1.25f), 0L, 255L));
                        optr[l_off + 2] = static_cast<uint8_t>(std::clamp(std::lround(style.error_rgb[2] * 1.25f), 0L, 255L));
                    }
                    if (st_grid[idx] && (st_grid[idx] != st_grid[idx - 1] || st_grid[idx] != st_grid[idx - w]) &&
                        (((x + y) / 3) % 2 == 0)) {
                        optr[l_off + 0] = 255;
                        optr[l_off + 1] = 214;
                        optr[l_off + 2] = 208;
                    }
                }
            }
        }

        if (style.show_overlay && box.has_value()) {
            const auto [bx0, by0, bx1, by1] = *box;
            const int x0 = std::clamp(int(std::lround(std::min(bx0, bx1) * w)), 0, w - 1);
            const int x1 = std::clamp(int(std::lround(std::max(bx0, bx1) * w)), 0, w - 1);
            const int y0 = std::clamp(int(std::lround(std::min(by0, by1) * h)), 0, h - 1);
            const int y1 = std::clamp(int(std::lround(std::max(by0, by1) * h)), 0, h - 1);
            auto put = [&](int x, int y) {
                const size_t off = (static_cast<size_t>(y) * out_w + x) * 3;
                optr[off + 0] = 94;
                optr[off + 1] = 210;
                optr[off + 2] = 255;
            };
            for (int x = x0; x <= x1; ++x) {
                put(x, y0);
                put(x, y1);
            }
            for (int y = y0; y <= y1; ++y) {
                put(x0, y);
                put(x1, y);
            }
        }

        for (const auto& [px, py, positive] : points) {
            const int cx = int(px * w);
            const int cy = int(py * h);
            for (int dy = -6; dy <= 6; ++dy) {
                const int y = cy + dy;
                if (y < 0 || y >= h)
                    continue;
                for (int dx = -6; dx <= 6; ++dx) {
                    const int x = cx + dx;
                    if (x < 0 || x >= w)
                        continue;
                    const int d2 = dx * dx + dy * dy;
                    if (d2 > 42)
                        continue;
                    const size_t off = (static_cast<size_t>(y) * out_w + x) * 3;
                    if (d2 <= 30) {
                        optr[off + 0] = positive ? 64 : 235;
                        optr[off + 1] = positive ? 209 : 82;
                        optr[off + 2] = positive ? 82 : 72;
                    } else {
                        optr[off + 0] = optr[off + 1] = optr[off + 2] = 255;
                    }
                }
            }
        }

        if (cursor.has_value()) {
            const float r = cursor->radius_px;
            const int ri = int(std::ceil(r + 3.0f));
            for (int off_x = 0; off_x < out_w; off_x += w) {
                const float cx = cursor->u * w + float(off_x);
                const float cy = cursor->v * h;
                const int y0 = std::max(0, int(cy) - ri);
                const int y1 = std::min(h - 1, int(cy) + ri);
                const int x0 = std::max(0, int(cx) - ri);
                const int x1 = std::min(out_w - 1, int(cx) + ri);
                for (int y = y0; y <= y1; ++y) {
                    for (int x = x0; x <= x1; ++x) {
                        const float d = std::hypot(float(x) - cx, float(y) - cy);
                        if (d <= 1.2f) {
                            const size_t off = (static_cast<size_t>(y) * out_w + x) * 3;
                            optr[off + 0] = optr[off + 1] = optr[off + 2] = 255;
                            continue;
                        }
                        const bool inner = std::abs(d - r) <= 0.9f;
                        const bool outer = !inner && std::abs(d - (r + 1.4f)) <= 0.7f;
                        if (!inner && !outer)
                            continue;
                        if (cursor->dashed) {
                            const float ang = std::atan2(float(y) - cy, float(x) - cx) + 3.14159265f;
                            if (static_cast<int>(ang / 0.314159265f) % 2 != 0)
                                continue;
                        }
                        const size_t off = (static_cast<size_t>(y) * out_w + x) * 3;
                        if (inner) {
                            optr[off + 0] = optr[off + 1] = optr[off + 2] = 255;
                        } else {
                            optr[off + 0] = static_cast<uint8_t>(optr[off + 0] * 0.3f);
                            optr[off + 1] = static_cast<uint8_t>(optr[off + 1] * 0.3f);
                            optr[off + 2] = static_cast<uint8_t>(optr[off + 2] * 0.3f);
                        }
                    }
                }
            }
        }
        return out;
    }

    core::Tensor renderFilmstripLane(const std::vector<core::Tensor>& tiles,
                                     const int w,
                                     const int h,
                                     const bool is_fisheye,
                                     const std::array<int, 3>& bg_rgb,
                                     const std::vector<uint8_t>& dim_cols,
                                     const float dim_amount) {
        auto out = core::Tensor::empty({size_t(std::max(0, h)), size_t(std::max(0, w)), size_t(4)},
                                       core::Device::CPU, core::DataType::UInt8);
        if (w <= 0 || h <= 0)
            return out;
        uint8_t* dst = out.ptr<uint8_t>();
        const uint8_t br = static_cast<uint8_t>(std::clamp(bg_rgb[0], 0, 255));
        const uint8_t bg = static_cast<uint8_t>(std::clamp(bg_rgb[1], 0, 255));
        const uint8_t bb = static_cast<uint8_t>(std::clamp(bg_rgb[2], 0, 255));
        for (size_t i = 0; i < size_t(w) * size_t(h); ++i) {
            dst[4 * i + 0] = br;
            dst[4 * i + 1] = bg;
            dst[4 * i + 2] = bb;
            dst[4 * i + 3] = 255;
        }
        const size_t n = tiles.size();
        if (n > 0 && w >= 4 && h >= 4) {
            const double tw = double(w) / double(n);
            const int available_h = h - 2;
            const int available_w = std::max(1, std::min(w, static_cast<int>(tw) - 2));
            for (size_t k = 0; k < n; ++k) {
                if (!tiles[k].is_valid())
                    continue;
                core::Tensor f = tiles[k].device() == core::Device::CPU ? tiles[k] : tiles[k].cpu();
                if (f.dtype() != core::DataType::UInt8)
                    f = f.to(core::DataType::UInt8);
                f = f.contiguous();
                if (f.ndim() != 3 || f.shape()[2] < 3)
                    continue;
                const int fh = static_cast<int>(f.shape()[0]);
                const int fw = static_cast<int>(f.shape()[1]);
                const int fc = static_cast<int>(f.shape()[2]);
                const int c0y = is_fisheye ? int(fh * 0.12) : 0;
                const int c1y = is_fisheye ? int(fh * 0.88) : fh;
                const int c0x = is_fisheye ? int(fw * 0.12) : 0;
                const int c1x = is_fisheye ? int(fw * 0.88) : fw;
                // Cover each cell. At low dock heights a fixed sample budget can leave wide cells.
                const double scale = std::max(double(available_w) / std::max(1, c1x - c0x),
                                              double(available_h) / std::max(1, c1y - c0y));
                const double crop_x = 0.5 * (c0x + c1x - available_w / scale);
                const double crop_y = 0.5 * (c0y + c1y - available_h / scale);
                const int side_w = available_w;
                const int side_h = available_h;
                const int y0 = (h - side_h) / 2;
                const int x0 = std::clamp(int(std::lround(double(k) * tw + (tw - side_w) * 0.5)), 0, std::max(0, w - side_w));
                const uint8_t* fp = f.ptr<uint8_t>();
                for (int dy = 0; dy < side_h; ++dy) {
                    const int sy = std::clamp(static_cast<int>(crop_y + (dy + 0.5) / scale), 0, fh - 1);
                    for (int dx = 0; dx < side_w; ++dx) {
                        const int sx = std::clamp(static_cast<int>(crop_x + (dx + 0.5) / scale), 0, fw - 1);
                        const size_t soff = (static_cast<size_t>(sy) * fw + sx) * fc;
                        const size_t doff = (static_cast<size_t>(y0 + dy) * w + (x0 + dx)) * 4;
                        dst[doff + 0] = fp[soff + 0];
                        dst[doff + 1] = fp[soff + 1];
                        dst[doff + 2] = fp[soff + 2];
                    }
                }
            }
        }
        if (dim_cols.size() == size_t(w) && dim_amount > 0.0f) {
            const float keep = 1.0f - std::clamp(dim_amount, 0.0f, 1.0f);
            const float amt = 1.0f - keep;
            for (int x = 0; x < w; ++x) {
                if (!dim_cols[x])
                    continue;
                for (int y = 0; y < h; ++y) {
                    const size_t off = (static_cast<size_t>(y) * w + x) * 4;
                    dst[off + 0] = static_cast<uint8_t>(dst[off + 0] * keep + br * amt);
                    dst[off + 1] = static_cast<uint8_t>(dst[off + 1] * keep + bg * amt);
                    dst[off + 2] = static_cast<uint8_t>(dst[off + 2] * keep + bb * amt);
                }
            }
        }
        return out;
    }

    std::optional<std::pair<std::array<double, 3>, std::array<double, 3>>>
    computePointCloudBounds(const core::Tensor& means, const double lo_pct, const double hi_pct) {
        if (!means.is_valid() || means.ndim() != 2 || means.shape()[1] != 3 || means.shape()[0] < 10)
            return std::nullopt;
        core::Tensor cpu = means.device() == core::Device::CPU ? means : means.cpu();
        if (cpu.dtype() != core::DataType::Float32)
            cpu = cpu.to(core::DataType::Float32);
        cpu = cpu.contiguous();
        const size_t n = cpu.shape()[0];
        const size_t step = n > 400000 ? (n / 400000) : 1;
        const float* p = cpu.ptr<float>();
        std::vector<float> xs, ys, zs;
        xs.reserve(n / step + 1);
        ys.reserve(n / step + 1);
        zs.reserve(n / step + 1);
        for (size_t i = 0; i < n; i += step) {
            const float x = p[3 * i + 0], y = p[3 * i + 1], z = p[3 * i + 2];
            if (std::isfinite(x) && std::isfinite(y) && std::isfinite(z)) {
                xs.push_back(x);
                ys.push_back(y);
                zs.push_back(z);
            }
        }
        if (xs.size() < 10)
            return std::nullopt;
        auto pct = [](std::vector<float>& v, const double q) {
            const size_t idx = std::min(
                v.size() - 1,
                static_cast<size_t>(std::clamp(q, 0.0, 100.0) * 0.01 * double(v.size() - 1)));
            std::nth_element(v.begin(), v.begin() + idx, v.end());
            return double(v[idx]);
        };
        const std::array<double, 3> lo{pct(xs, lo_pct), pct(ys, lo_pct), pct(zs, lo_pct)};
        const std::array<double, 3> hi{pct(xs, hi_pct), pct(ys, hi_pct), pct(zs, hi_pct)};
        return std::make_pair(lo, hi);
    }

    core::Tensor desaturateRgbU8(const core::Tensor& rgb, const double saturation) {
        if (!rgb.is_valid() || rgb.ndim() != 2 || rgb.shape()[1] != 3)
            return rgb;
        core::Tensor cpu = rgb.device() == core::Device::CPU ? rgb : rgb.cpu();
        if (cpu.dtype() != core::DataType::UInt8)
            cpu = cpu.to(core::DataType::UInt8);
        cpu = cpu.contiguous();
        auto out = core::Tensor::empty(cpu.shape(), core::Device::CPU, core::DataType::UInt8);
        const uint8_t* src = cpu.ptr<uint8_t>();
        uint8_t* dst = out.ptr<uint8_t>();
        const size_t n = cpu.shape()[0];
        const int sat_q8 = static_cast<int>(std::clamp(std::lround(saturation * 256.0), 0L, 1024L));
        const int inv_q8 = 256 - sat_q8;
        for (size_t i = 0; i < n; ++i) {
            const int r = src[3 * i + 0];
            const int g = src[3 * i + 1];
            const int b = src[3 * i + 2];
            const int m = (r + g + b + 1) / 3;
            dst[3 * i + 0] = static_cast<uint8_t>(std::clamp((m * inv_q8 + r * sat_q8 + 128) >> 8, 0, 255));
            dst[3 * i + 1] = static_cast<uint8_t>(std::clamp((m * inv_q8 + g * sat_q8 + 128) >> 8, 0, 255));
            dst[3 * i + 2] = static_cast<uint8_t>(std::clamp((m * inv_q8 + b * sat_q8 + 128) >> 8, 0, 255));
        }
        return out;
    }

    std::optional<std::pair<core::Tensor, core::Tensor>>
    buildPathRibbon(const std::vector<std::array<double, 3>>& positions,
                    const std::array<int, 3>& rgb,
                    const size_t max_points) {
        if (positions.size() < 2)
            return std::nullopt;
        std::vector<double> arc(positions.size(), 0.0);
        for (size_t i = 1; i < positions.size(); ++i) {
            const double dx = positions[i][0] - positions[i - 1][0];
            const double dy = positions[i][1] - positions[i - 1][1];
            const double dz = positions[i][2] - positions[i - 1][2];
            arc[i] = arc[i - 1] + std::sqrt(dx * dx + dy * dy + dz * dz);
        }
        const double total = arc.back();
        const size_t n = total <= 1e-6
                             ? positions.size()
                             : std::min(max_points, std::max<size_t>(2000, static_cast<size_t>(total / 0.01)));
        auto pos_t = core::Tensor::empty({n, 3}, core::Device::CPU, core::DataType::Float32);
        auto col_t = core::Tensor::empty({n, 3}, core::Device::CPU, core::DataType::UInt8);
        float* pp = pos_t.ptr<float>();
        uint8_t* cp = col_t.ptr<uint8_t>();
        const uint8_t cr = static_cast<uint8_t>(std::clamp(rgb[0], 0, 255));
        const uint8_t cg = static_cast<uint8_t>(std::clamp(rgb[1], 0, 255));
        const uint8_t cb = static_cast<uint8_t>(std::clamp(rgb[2], 0, 255));
        size_t seg = 0;
        for (size_t k = 0; k < n; ++k) {
            const double target = n > 1 ? (total * double(k) / double(n - 1)) : 0.0;
            while (seg + 2 < arc.size() && arc[seg + 1] < target)
                ++seg;
            const double span = arc[seg + 1] - arc[seg];
            const double u = span > 1e-9 ? std::clamp((target - arc[seg]) / span, 0.0, 1.0) : 0.0;
            for (int d = 0; d < 3; ++d)
                pp[3 * k + d] = static_cast<float>(positions[seg][d] + (positions[seg + 1][d] - positions[seg][d]) * u);
            cp[3 * k + 0] = cr;
            cp[3 * k + 1] = cg;
            cp[3 * k + 2] = cb;
        }
        return std::make_pair(std::move(pos_t), std::move(col_t));
    }

} // namespace lfs::slam
