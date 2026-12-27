/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "dib_convert.hpp"

#ifdef _WIN32

namespace lfs::thumbnail {

    HRESULT createTopDownDibSection(const uint32_t width, const uint32_t height,
                                    HBITMAP* const out_hbmp, void** const out_bits,
                                    uint32_t* const out_stride,
                                    uint32_t* const out_buffer_bytes) noexcept {
        if (out_hbmp == nullptr || out_bits == nullptr) {
            return E_POINTER;
        }
        *out_hbmp = nullptr;
        *out_bits = nullptr;
        if (out_stride != nullptr) {
            *out_stride = 0;
        }
        if (out_buffer_bytes != nullptr) {
            *out_buffer_bytes = 0;
        }

        DibLayout layout{};
        if (!computeDib32Layout(width, height, layout, kMaxOutputSide)) {
            return E_INVALIDARG;
        }

        BITMAPINFO bmi{};
        bmi.bmiHeader.biSize = sizeof(BITMAPINFOHEADER);
        bmi.bmiHeader.biWidth = static_cast<LONG>(layout.width);
        bmi.bmiHeader.biHeight = -static_cast<LONG>(layout.height); // Top-down DIB
        bmi.bmiHeader.biPlanes = 1;
        bmi.bmiHeader.biBitCount = 32;
        bmi.bmiHeader.biCompression = BI_RGB;
        bmi.bmiHeader.biSizeImage = static_cast<DWORD>(layout.total_bytes);

        void* bits = nullptr;
        HBITMAP const hbmp = ::CreateDIBSection(nullptr, &bmi, DIB_RGB_COLORS, &bits, nullptr, 0);
        if (hbmp == nullptr) {
            return E_OUTOFMEMORY;
        }
        if (bits == nullptr) {
            ::DeleteObject(hbmp);
            return E_OUTOFMEMORY;
        }

        *out_hbmp = hbmp;
        *out_bits = bits;
        if (out_stride != nullptr) {
            *out_stride = layout.stride_bytes;
        }
        if (out_buffer_bytes != nullptr) {
            *out_buffer_bytes = layout.total_bytes;
        }
        return S_OK;
    }

    HRESULT createTopDownDibFromPbgra(const uint8_t* const pbgra, const uint32_t width,
                                      const uint32_t height, const uint32_t src_stride,
                                      HBITMAP* const out_hbmp) noexcept {
        if (out_hbmp == nullptr) {
            return E_POINTER;
        }
        *out_hbmp = nullptr;
        if (pbgra == nullptr) {
            return E_INVALIDARG;
        }

        HBITMAP hbmp = nullptr;
        void* bits = nullptr;
        uint32_t dst_stride = 0;
        const HRESULT hr = createTopDownDibSection(width, height, &hbmp, &bits, &dst_stride);
        if (FAILED(hr)) {
            return hr;
        }

        if (!copyPbgraRows(pbgra, src_stride, width, height, static_cast<uint8_t*>(bits),
                           dst_stride, kMaxOutputSide)) {
            ::DeleteObject(hbmp);
            return E_INVALIDARG;
        }

        *out_hbmp = hbmp;
        return S_OK;
    }

    HRESULT createTopDownDibFromRgba(const uint8_t* const rgba, const size_t rgba_len,
                                     const uint32_t width, const uint32_t height,
                                     HBITMAP* const out_hbmp) noexcept {
        if (out_hbmp == nullptr) {
            return E_POINTER;
        }
        *out_hbmp = nullptr;
        if (rgba == nullptr) {
            return E_INVALIDARG;
        }

        HBITMAP hbmp = nullptr;
        void* bits = nullptr;
        uint32_t dst_bytes = 0;
        const HRESULT hr =
            createTopDownDibSection(width, height, &hbmp, &bits, nullptr, &dst_bytes);
        if (FAILED(hr)) {
            return hr;
        }

        if (!packRgbaToPbgra(rgba, rgba_len, width, height, static_cast<uint8_t*>(bits),
                             static_cast<size_t>(dst_bytes), kMaxOutputSide)) {
            ::DeleteObject(hbmp);
            return E_INVALIDARG;
        }

        *out_hbmp = hbmp;
        return S_OK;
    }

} // namespace lfs::thumbnail

#endif // _WIN32
