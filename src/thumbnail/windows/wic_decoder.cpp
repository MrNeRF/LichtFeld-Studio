/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "wic_decoder.hpp"

#ifdef _WIN32

#include "../core/limits.hpp"
#include "../core/png_validator.hpp"
#include "dib_convert.hpp"
#include "istream_reader.hpp"

#include <objbase.h>
#include <wincodec.h>

#include <cstdint>
#include <limits>
#include <new>
#include <vector>

namespace lfs::thumbnail {

    namespace {

        class ScopedComInit {
        public:
            ScopedComInit() noexcept {
                const HRESULT hr =
                    ::CoInitializeEx(nullptr, COINIT_APARTMENTTHREADED | COINIT_DISABLE_OLE1DDE);
                if (SUCCEEDED(hr)) {
                    // Both S_OK and S_FALSE require a matching CoUninitialize().
                    should_uninit_ = true;
                    status_ = S_OK;
                } else if (hr == RPC_E_CHANGED_MODE) {
                    // Caller's thread already initialized COM in another apartment model;
                    // COM is active and we must not uninitialize it.
                    should_uninit_ = false;
                    status_ = S_OK;
                } else {
                    should_uninit_ = false;
                    status_ = hr;
                }
            }

            ~ScopedComInit() noexcept {
                if (should_uninit_) {
                    ::CoUninitialize();
                }
            }

            ScopedComInit(const ScopedComInit&) = delete;
            ScopedComInit& operator=(const ScopedComInit&) = delete;

            [[nodiscard]] HRESULT status() const noexcept { return status_; }

        private:
            HRESULT status_ = E_FAIL;
            bool should_uninit_ = false;
        };

    } // namespace

    HRESULT decodeAndScalePngToDib(const uint8_t* const png_data, const size_t png_len,
                                   const uint32_t max_side, HBITMAP* const out_hbmp,
                                   WTS_ALPHATYPE* const out_alpha) noexcept {
        if (out_hbmp == nullptr || out_alpha == nullptr) {
            return E_POINTER;
        }
        *out_hbmp = nullptr;
        *out_alpha = WTSAT_UNKNOWN;

        if (png_data == nullptr || png_len == 0 || png_len > kMaxLichtPreviewBytes ||
            max_side == 0) {
            return E_INVALIDARG;
        }

        try {
            // Validate every PNG chunk CRC, enforce dimension/pixel/chunk caps,
            // and strip ancillary chunks before WIC sees any byte.
            PngInfo info{};
            std::vector<uint8_t> stripped;
            if (!validateAndStripPng(png_data, png_len, info, &stripped) || stripped.empty()) {
                return E_FAIL;
            }
            if (stripped.size() > static_cast<size_t>(std::numeric_limits<DWORD>::max())) {
                return E_FAIL;
            }

            const auto [dst_w, dst_h] =
                computeWindowsThumbnailFitSize(info.width, info.height, max_side);
            if (dst_w == 0 || dst_h == 0) {
                return E_FAIL;
            }
            if (!checkWicWorkingSetBudget(info, stripped.size(), dst_w, dst_h)) {
                return E_OUTOFMEMORY;
            }
            // Windows WIC's built-in PNG decoder tolerates corrupt/truncated DEFLATE
            // streams inside IDAT and returns S_OK with partial/zeroed pixels.
            // Strictly verify the RFC-1950/1951 zlib stream and exact scanline count
            // before invoking WIC.
            if (!verifyPngIdatStream(stripped.data(), stripped.size())) {
                return E_FAIL;
            }

            // Declare ScopedComInit first so every WIC ComPtr is released before CoUninitialize().
            ScopedComInit com_init;
            if (FAILED(com_init.status())) {
                return com_init.status();
            }

            ComPtr<IWICImagingFactory> factory;
            HRESULT hr = ::CoCreateInstance(CLSID_WICImagingFactory, nullptr, CLSCTX_INPROC_SERVER,
                                            IID_PPV_ARGS(factory.put()));
            if (FAILED(hr)) {
                return hr;
            }

            ComPtr<IWICStream> wic_stream;
            hr = factory->CreateStream(wic_stream.put());
            if (FAILED(hr)) {
                return hr;
            }
            hr = wic_stream->InitializeFromMemory(
                reinterpret_cast<WICInProcPointer>(stripped.data()),
                static_cast<DWORD>(stripped.size()));
            if (FAILED(hr)) {
                return hr;
            }

            // Explicitly instantiate the native PNG decoder COM class directly
            // (never generic container/codec discovery).
            ComPtr<IWICBitmapDecoder> decoder;
            hr = ::CoCreateInstance(CLSID_WICPngDecoder, nullptr, CLSCTX_INPROC_SERVER,
                                    IID_PPV_ARGS(decoder.put()));
            if (FAILED(hr)) {
                return hr;
            }
            hr = decoder->Initialize(wic_stream.get(), WICDecodeMetadataCacheOnDemand);
            if (FAILED(hr)) {
                return hr;
            }

            UINT frame_count = 0;
            hr = decoder->GetFrameCount(&frame_count);
            if (FAILED(hr) || frame_count < 1) {
                return FAILED(hr) ? hr : E_FAIL;
            }

            ComPtr<IWICBitmapFrameDecode> frame;
            hr = decoder->GetFrame(0, frame.put());
            if (FAILED(hr)) {
                return hr;
            }

            UINT wic_w = 0;
            UINT wic_h = 0;
            hr = frame->GetSize(&wic_w, &wic_h);
            if (FAILED(hr) || wic_w != info.width || wic_h != info.height) {
                return FAILED(hr) ? hr : E_FAIL;
            }

            // Convert to premultiplied 32bpp BGRA before scaling to prevent alpha-border halos.
            ComPtr<IWICFormatConverter> converter;
            hr = factory->CreateFormatConverter(converter.put());
            if (FAILED(hr)) {
                return hr;
            }

            WICPixelFormatGUID src_format{};
            hr = frame->GetPixelFormat(&src_format);
            if (FAILED(hr)) {
                return hr;
            }

            BOOL can_convert = FALSE;
            hr = converter->CanConvert(src_format, GUID_WICPixelFormat32bppPBGRA, &can_convert);
            if (FAILED(hr) || !can_convert) {
                return FAILED(hr) ? hr : E_FAIL;
            }

            hr = converter->Initialize(frame.get(), GUID_WICPixelFormat32bppPBGRA,
                                       WICBitmapDitherTypeNone, nullptr, 0.0,
                                       WICBitmapPaletteTypeCustom);
            if (FAILED(hr)) {
                return hr;
            }

            IWICBitmapSource* final_source = converter.get();
            ComPtr<IWICBitmapScaler> scaler;
            if (dst_w != wic_w || dst_h != wic_h) {
                hr = factory->CreateBitmapScaler(scaler.put());
                if (FAILED(hr)) {
                    return hr;
                }
                hr = scaler->Initialize(converter.get(), dst_w, dst_h,
                                        WICBitmapInterpolationModeFant);
                if (FAILED(hr)) {
                    return hr;
                }
                final_source = scaler.get();
            }

            UINT final_w = 0;
            UINT final_h = 0;
            hr = final_source->GetSize(&final_w, &final_h);
            if (FAILED(hr) || final_w != dst_w || final_h != dst_h) {
                return FAILED(hr) ? hr : E_FAIL;
            }

            HBITMAP hbmp = nullptr;
            void* dib_bits = nullptr;
            uint32_t stride = 0;
            uint32_t buffer_bytes = 0;
            hr = createTopDownDibSection(dst_w, dst_h, &hbmp, &dib_bits, &stride, &buffer_bytes);
            if (FAILED(hr)) {
                return hr;
            }

            hr = final_source->CopyPixels(nullptr, stride, buffer_bytes,
                                          static_cast<BYTE*>(dib_bits));
            if (FAILED(hr)) {
                ::DeleteObject(hbmp);
                return hr;
            }

            *out_hbmp = hbmp;
            *out_alpha = WTSAT_ARGB;
            return S_OK;
        } catch (const std::bad_alloc&) {
            return E_OUTOFMEMORY;
        } catch (...) {
            // LFS-CENSUS-OK(empty-catch): COM/WIC boundary returns E_FAIL
            return E_FAIL;
        }
    }

} // namespace lfs::thumbnail

#endif // _WIN32
