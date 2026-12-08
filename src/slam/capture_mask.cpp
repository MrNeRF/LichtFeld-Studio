/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "slam/capture_mask.hpp"

#include "image_sequence.hpp"

#include <core/image_io.hpp>
#include <core/native_fs.hpp>
#include <core/slam_capture_path.hpp>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <memory>

namespace lfs::slam {
    namespace {
        [[nodiscard]] bool isValidCpuMaskU8(const core::Tensor& t) noexcept {
            return t.is_valid() && t.device() == core::Device::CPU &&
                   t.dtype() == core::DataType::UInt8 && t.ndim() == 2 &&
                   t.shape()[0] > 0 && t.shape()[1] > 0;
        }

        [[nodiscard]] bool sampleTensorMaskClear(const core::Tensor& mask,
                                                 const double u_norm,
                                                 const double v_norm,
                                                 const int ref_dim,
                                                 const int clearance_px) noexcept {
            if (!isValidCpuMaskU8(mask))
                return true;
            const int mh = static_cast<int>(mask.shape()[0]);
            const int mw = static_cast<int>(mask.shape()[1]);
            const int mx = std::clamp(static_cast<int>(std::lround(u_norm * double(mw) - 0.5)), 0, mw - 1);
            const int my = std::clamp(static_cast<int>(std::lround(v_norm * double(mh) - 0.5)), 0, mh - 1);
            const int r = (clearance_px > 0 && ref_dim > 0)
                              ? std::max(0, static_cast<int>(std::lround(double(clearance_px) * double(mw) / double(ref_dim))))
                              : 0;
            return maskSquareClear(mask.ptr<uint8_t>(), mw, mh, mx, my, r);
        }

        void applyMaskAndNearest(uint8_t* dst, const int dw, const int dh,
                                 const uint8_t* src, const int sw, const int sh) noexcept {
            if (!dst || !src || dw <= 0 || dh <= 0 || sw <= 0 || sh <= 0)
                return;
            if (dw == sw && dh == sh) {
                const size_t n = static_cast<size_t>(dw) * static_cast<size_t>(dh);
                for (size_t i = 0; i < n; ++i) {
                    if (src[i] == 0)
                        dst[i] = 0;
                }
                return;
            }
            const double sx = double(sw) / double(dw);
            const double sy = double(sh) / double(dh);
            for (int y = 0; y < dh; ++y) {
                const int sy_i = std::clamp(static_cast<int>(y * sy), 0, sh - 1);
                const uint8_t* srow = src + static_cast<size_t>(sy_i) * static_cast<size_t>(sw);
                uint8_t* drow = dst + static_cast<size_t>(y) * static_cast<size_t>(dw);
                for (int x = 0; x < dw; ++x) {
                    if (drow[x] == 0)
                        continue;
                    const int sx_i = std::clamp(static_cast<int>(x * sx), 0, sw - 1);
                    if (srow[sx_i] == 0)
                        drow[x] = 0;
                }
            }
        }
    } // namespace

    void CaptureMaskSpec::ensureLensCount(const size_t n) {
        const size_t target = std::min(n, kMaxMaskLenses);
        if (static_lens_valid_mask.size() < target)
            static_lens_valid_mask.resize(target);
        if (frame_valid_masks.size() < target)
            frame_valid_masks.resize(target);
        if (frame_mask_paths.size() < target)
            frame_mask_paths.resize(target);
    }

    bool CaptureMaskSpec::setStaticLensMaskFromFile(const size_t lens, const std::filesystem::path& image_path) {
        if (lens >= kMaxMaskLenses || image_path.empty())
            return false;
        std::error_code ec;
        if (!core::native_fs::is_regular_file(image_path, ec))
            return false;
        try {
            auto [raw, mw, mh, mc] = core::load_image(image_path);
            const std::unique_ptr<unsigned char, decltype(&core::free_image)> pixels(raw, core::free_image);
            if (!raw || mw <= 0 || mh <= 0 || mc < 1)
                return false;
            auto mask = core::Tensor::empty({static_cast<size_t>(mh), static_cast<size_t>(mw)},
                                            core::Device::CPU, core::DataType::UInt8);
            uint8_t* dst = mask.ptr<uint8_t>();
            const size_t n = static_cast<size_t>(mw) * static_cast<size_t>(mh);
            for (size_t i = 0; i < n; ++i)
                dst[i] = raw[i * static_cast<size_t>(mc)] > 127 ? 255 : 0;
            ensureLensCount(lens + 1);
            static_lens_valid_mask[lens] = std::move(mask);
            return true;
        } catch (...) {
            // LFS-CENSUS-OK(empty-catch): corrupt/unreadable external mask image is ignored safely
            return false;
        }
    }

    size_t CaptureMaskSpec::loadFrameMasksFromDirectory(const size_t lens, const std::filesystem::path& dir_path) {
        if (lens >= kMaxMaskLenses || dir_path.empty())
            return 0;
        std::error_code ec;
        if (!core::native_fs::is_directory(dir_path, ec))
            return 0;
        std::vector<std::filesystem::path> files;
        auto it = core::native_fs::directory_iterator(dir_path, ec);
        for (; !ec && it != std::filesystem::directory_iterator{}; it.increment(ec)) {
            std::error_code f_ec;
            if (!it->is_regular_file(f_ec) || f_ec)
                continue;
            if (core::detail::is_slam_image_extension(it->path()))
                files.push_back(core::native_fs::entry_path(dir_path, it->path()));
        }
        std::sort(files.begin(), files.end(), core::natural_path_less);
        if (files.empty())
            return 0;
        ensureLensCount(lens + 1);
        for (size_t i = 0; i < files.size(); ++i)
            frame_mask_paths[lens][static_cast<uint64_t>(i)] = files[i];
        return files.size();
    }

    bool CaptureMaskSpec::hasExternalMasksForLens(const size_t lens) const noexcept {
        if (lens >= static_lens_valid_mask.size() &&
            lens >= frame_valid_masks.size() &&
            lens >= frame_mask_paths.size())
            return false;
        const bool has_static = lens < static_lens_valid_mask.size() && isValidCpuMaskU8(static_lens_valid_mask[lens]);
        const bool has_frame = lens < frame_valid_masks.size() && !frame_valid_masks[lens].empty();
        const bool has_path = lens < frame_mask_paths.size() && !frame_mask_paths[lens].empty();
        return has_static || has_frame || has_path;
    }

    bool CaptureMaskSpec::hasExternalMasks() const noexcept {
        const size_t n = std::max({static_lens_valid_mask.size(), frame_valid_masks.size(), frame_mask_paths.size()});
        for (size_t lens = 0; lens < n; ++lens) {
            if (hasExternalMasksForLens(lens))
                return true;
        }
        return false;
    }

    bool CaptureMaskSpec::hasFrameMask(const size_t lens, const uint64_t source_frame_index) const noexcept {
        const bool has_t = lens < frame_valid_masks.size() && frame_valid_masks[lens].contains(source_frame_index);
        const bool has_p = lens < frame_mask_paths.size() && frame_mask_paths[lens].contains(source_frame_index);
        return has_t || has_p;
    }

    bool CaptureMaskSpec::isPixelValid(const size_t lens,
                                       const uint64_t source_frame_index,
                                       const double u_norm,
                                       const double v_norm,
                                       const uint8_t* base_mask,
                                       const int base_w,
                                       const int base_h,
                                       const int clearance_px) const noexcept {
        if (u_norm < 0.0 || u_norm > 1.0 || v_norm < 0.0 || v_norm > 1.0)
            return false;
        const int ref_dim = base_w > 0 ? base_w : 364;
        if (base_mask && base_w > 0 && base_h > 0) {
            const int bx = std::clamp(static_cast<int>(std::lround(u_norm * double(base_w) - 0.5)), 0, base_w - 1);
            const int by = std::clamp(static_cast<int>(std::lround(v_norm * double(base_h) - 0.5)), 0, base_h - 1);
            if (!maskSquareClear(base_mask, base_w, base_h, bx, by, std::max(0, clearance_px)))
                return false;
        }
        if (lens < static_lens_valid_mask.size() && isValidCpuMaskU8(static_lens_valid_mask[lens])) {
            if (!sampleTensorMaskClear(static_lens_valid_mask[lens], u_norm, v_norm, ref_dim, clearance_px))
                return false;
        }
        if (lens < frame_valid_masks.size()) {
            if (const auto it = frame_valid_masks[lens].find(source_frame_index); it != frame_valid_masks[lens].end()) {
                if (!sampleTensorMaskClear(it->second, u_norm, v_norm, ref_dim, clearance_px))
                    return false;
            }
        }
        return true;
    }

    std::vector<uint8_t> CaptureMaskSpec::composeLowresValidMask(
        const size_t lens,
        const uint64_t source_frame_index,
        const int lw,
        const int lh,
        const std::vector<uint8_t>& base_lowres) const {
        if (lw <= 0 || lh <= 0)
            return {};
        const size_t total = static_cast<size_t>(lw) * static_cast<size_t>(lh);
        std::vector<uint8_t> out(total, 255);
        if (base_lowres.size() == total)
            std::memcpy(out.data(), base_lowres.data(), total);

        if (lens < static_lens_valid_mask.size() && isValidCpuMaskU8(static_lens_valid_mask[lens])) {
            const auto& m = static_lens_valid_mask[lens];
            applyMaskAndNearest(out.data(), lw, lh, m.ptr<uint8_t>(),
                                static_cast<int>(m.shape()[1]), static_cast<int>(m.shape()[0]));
        }
        if (lens < frame_valid_masks.size()) {
            if (const auto it = frame_valid_masks[lens].find(source_frame_index);
                it != frame_valid_masks[lens].end() && isValidCpuMaskU8(it->second)) {
                const auto& m = it->second;
                applyMaskAndNearest(out.data(), lw, lh, m.ptr<uint8_t>(),
                                    static_cast<int>(m.shape()[1]), static_cast<int>(m.shape()[0]));
            }
        }
        return out;
    }

    core::Tensor CaptureMaskSpec::composeNativeValidMask(
        const size_t lens,
        const uint64_t source_frame_index,
        const int native_w,
        const int native_h,
        const core::Tensor& base_native_mask) const {
        if (native_w <= 0 || native_h <= 0)
            return {};

        const bool has_static = lens < static_lens_valid_mask.size() && isValidCpuMaskU8(static_lens_valid_mask[lens]);
        const bool in_tensor_range = lens < frame_valid_masks.size();
        const auto fit_tensor = in_tensor_range ? frame_valid_masks[lens].find(source_frame_index)
                                                : frame_valid_masks[0].end();
        const bool has_frame_tensor = in_tensor_range && fit_tensor != frame_valid_masks[lens].end() &&
                                      isValidCpuMaskU8(fit_tensor->second);
        const bool in_path_range = lens < frame_mask_paths.size();
        const auto fit_path = in_path_range ? frame_mask_paths[lens].find(source_frame_index)
                                            : frame_mask_paths[0].end();
        bool has_frame_path = false;
        if (in_path_range && fit_path != frame_mask_paths[lens].end() && !fit_path->second.empty()) {
            std::error_code ec;
            has_frame_path = core::native_fs::is_regular_file(fit_path->second, ec);
        }

        if (!has_static && !has_frame_tensor && !has_frame_path)
            return base_native_mask;

        auto out = core::Tensor::empty({static_cast<size_t>(native_h), static_cast<size_t>(native_w)},
                                       core::Device::CPU, core::DataType::UInt8);
        uint8_t* dst = out.ptr<uint8_t>();
        const size_t total = static_cast<size_t>(native_w) * static_cast<size_t>(native_h);
        if (isValidCpuMaskU8(base_native_mask) &&
            static_cast<int>(base_native_mask.shape()[1]) == native_w &&
            static_cast<int>(base_native_mask.shape()[0]) == native_h) {
            std::memcpy(dst, base_native_mask.ptr<uint8_t>(), total);
        } else {
            std::memset(dst, 255, total);
            if (isValidCpuMaskU8(base_native_mask)) {
                applyMaskAndNearest(dst, native_w, native_h, base_native_mask.ptr<uint8_t>(),
                                    static_cast<int>(base_native_mask.shape()[1]),
                                    static_cast<int>(base_native_mask.shape()[0]));
            }
        }

        if (has_static) {
            const auto& m = static_lens_valid_mask[lens];
            applyMaskAndNearest(dst, native_w, native_h, m.ptr<uint8_t>(),
                                static_cast<int>(m.shape()[1]), static_cast<int>(m.shape()[0]));
        }

        bool applied_frame_path = false;
        if (has_frame_path) {
            try {
                auto [raw, mw, mh, mc] = core::load_image(fit_path->second);
                const std::unique_ptr<unsigned char, decltype(&core::free_image)> pixels(raw, core::free_image);
                if (raw && mw > 0 && mh > 0 && mc >= 1) {
                    std::vector<uint8_t> gray(static_cast<size_t>(mw) * static_cast<size_t>(mh));
                    for (size_t i = 0; i < gray.size(); ++i)
                        gray[i] = raw[i * static_cast<size_t>(mc)] > 127 ? 255 : 0;
                    applyMaskAndNearest(dst, native_w, native_h, gray.data(), mw, mh);
                    applied_frame_path = true;
                }
            } catch (...) {
                // LFS-CENSUS-OK(empty-catch): preserve the in-memory fallback when the optional
                // file mask cannot be decoded or allocated. The decoder buffer is owned by RAII.
            }
        }
        if (!applied_frame_path && has_frame_tensor) {
            const auto& m = fit_tensor->second;
            applyMaskAndNearest(dst, native_w, native_h, m.ptr<uint8_t>(),
                                static_cast<int>(m.shape()[1]), static_cast<int>(m.shape()[0]));
        }
        return out;
    }

    core::Tensor buildFisheyeCircleMask(const int width,
                                        const int height,
                                        const double cx,
                                        const double cy,
                                        const double radius_fraction) {
        if (width <= 0 || height <= 0)
            return {};
        auto mask = core::Tensor::empty({static_cast<size_t>(height), static_cast<size_t>(width)},
                                        core::Device::CPU, core::DataType::UInt8);
        uint8_t* dst = mask.ptr<uint8_t>();
        const double max_r = radius_fraction * double(std::min(width, height));
        const double max_r2 = max_r * max_r;
        for (int y = 0; y < height; ++y) {
            const double dy = double(y) - cy;
            const double dy2 = dy * dy;
            uint8_t* row = dst + static_cast<size_t>(y) * static_cast<size_t>(width);
            for (int x = 0; x < width; ++x) {
                const double dx = double(x) - cx;
                row[x] = (dx * dx + dy2 <= max_r2) ? 255 : 0;
            }
        }
        return mask;
    }

    core::Tensor normalizeBinaryMaskU8(const core::Tensor& mask) {
        if (!mask.is_valid())
            return {};
        core::Tensor cpu = mask.device() == core::Device::CPU ? mask : mask.cpu();
        if (cpu.dtype() != core::DataType::UInt8)
            cpu = cpu.to(core::DataType::UInt8);
        if (cpu.ndim() == 3 && cpu.shape()[2] == 1)
            cpu = cpu.squeeze(2);
        else if (cpu.ndim() == 3 && cpu.shape()[0] == 1)
            cpu = cpu.squeeze(0);
        if (cpu.ndim() != 2 || cpu.shape()[0] == 0 || cpu.shape()[1] == 0)
            return {};
        cpu = cpu.contiguous();
        const size_t h = cpu.shape()[0];
        const size_t w = cpu.shape()[1];
        auto out = core::Tensor::empty({h, w}, core::Device::CPU, core::DataType::UInt8);
        const uint8_t* src = cpu.ptr<uint8_t>();
        uint8_t* dst = out.ptr<uint8_t>();
        const size_t n = h * w;
        for (size_t i = 0; i < n; ++i)
            dst[i] = src[i] != 0 ? 255 : 0;
        return out;
    }

} // namespace lfs::slam
