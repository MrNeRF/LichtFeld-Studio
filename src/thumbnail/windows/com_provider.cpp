/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

#ifdef _WIN32

#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif

#include "../core/licht_preview.hpp"
#include "../core/limits.hpp"
#include "../core/ply_thumbnail.hpp"
#include "clsid.hpp"
#include "dib_convert.hpp"
#include "istream_reader.hpp"
#include "wic_decoder.hpp"

#include <objbase.h>
#include <propsys.h>
#include <thumbcache.h>
#include <windows.h>

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <new>
#include <vector>

namespace lfs::thumbnail {

    namespace {

        std::atomic<long> g_object_count{0};
        std::atomic<long> g_server_locks{0};

        enum class ProviderKind {
            Licht,
            Ply,
        };

        class ScopedSrwLock {
        public:
            explicit ScopedSrwLock(SRWLOCK& lock) noexcept : lock_(lock) {
                ::AcquireSRWLockExclusive(&lock_);
            }

            ~ScopedSrwLock() noexcept {
                ::ReleaseSRWLockExclusive(&lock_);
            }

            ScopedSrwLock(const ScopedSrwLock&) = delete;
            ScopedSrwLock& operator=(const ScopedSrwLock&) = delete;

        private:
            SRWLOCK& lock_;
        };

        class ThumbnailProvider final : public IInitializeWithStream,
                                        public IThumbnailProvider {
        public:
            explicit ThumbnailProvider(const ProviderKind kind) noexcept : kind_(kind) {
                g_object_count.fetch_add(1, std::memory_order_relaxed);
            }

            // IUnknown
            IFACEMETHODIMP QueryInterface(REFIID riid, void** ppv) noexcept override {
                if (ppv == nullptr) {
                    return E_POINTER;
                }
                *ppv = nullptr;

                if (::IsEqualIID(riid, IID_IUnknown) ||
                    ::IsEqualIID(riid, IID_IThumbnailProvider)) {
                    *ppv = static_cast<IThumbnailProvider*>(this);
                } else if (::IsEqualIID(riid, IID_IInitializeWithStream)) {
                    *ppv = static_cast<IInitializeWithStream*>(this);
                } else {
                    return E_NOINTERFACE;
                }

                AddRef();
                return S_OK;
            }

            IFACEMETHODIMP_(ULONG)
            AddRef() noexcept override {
                return ref_count_.fetch_add(1, std::memory_order_relaxed) + 1;
            }

            IFACEMETHODIMP_(ULONG)
            Release() noexcept override {
                const ULONG remaining = ref_count_.fetch_sub(1, std::memory_order_acq_rel) - 1;
                if (remaining == 0) {
                    delete this;
                }
                return remaining;
            }

            // IInitializeWithStream
            IFACEMETHODIMP Initialize(IStream* pstream, DWORD grfMode) noexcept override {
                try {
                    UNREFERENCED_PARAMETER(grfMode);
                    ScopedSrwLock guard(lock_);
                    if (initialized_) {
                        return HRESULT_FROM_WIN32(ERROR_ALREADY_INITIALIZED);
                    }
                    if (pstream == nullptr) {
                        return E_INVALIDARG;
                    }
                    stream_.copyFrom(pstream);
                    initialized_ = true;
                    return S_OK;
                } catch (...) {
                    // LFS-CENSUS-OK(empty-catch): COM ABI boundary returns E_FAIL
                    return E_FAIL;
                }
            }

            // IThumbnailProvider
            IFACEMETHODIMP GetThumbnail(UINT cx, HBITMAP* phbmp,
                                        WTS_ALPHATYPE* pdwAlpha) noexcept override {
                try {
                    if (phbmp == nullptr || pdwAlpha == nullptr) {
                        return E_POINTER;
                    }
                    *phbmp = nullptr;
                    *pdwAlpha = WTSAT_UNKNOWN;

                    if (cx == 0) {
                        return E_INVALIDARG;
                    }

                    if (kind_ == ProviderKind::Ply) {
                        return getPlyThumbnail(cx, phbmp, pdwAlpha);
                    }
                    return getLichtThumbnail(cx, phbmp, pdwAlpha);
                } catch (const std::bad_alloc&) {
                    if (phbmp != nullptr) {
                        *phbmp = nullptr;
                    }
                    if (pdwAlpha != nullptr) {
                        *pdwAlpha = WTSAT_UNKNOWN;
                    }
                    return E_OUTOFMEMORY;
                } catch (...) {
                    // LFS-CENSUS-OK(empty-catch): COM ABI boundary clears outputs and returns E_FAIL
                    if (phbmp != nullptr) {
                        *phbmp = nullptr;
                    }
                    if (pdwAlpha != nullptr) {
                        *pdwAlpha = WTSAT_UNKNOWN;
                    }
                    return E_FAIL;
                }
            }

        private:
            ~ThumbnailProvider() noexcept {
                stream_.reset();
                g_object_count.fetch_sub(1, std::memory_order_acq_rel);
            }

            HRESULT getLichtThumbnail(const UINT cx, HBITMAP* const phbmp,
                                      WTS_ALPHATYPE* const pdwAlpha) {
                std::vector<uint8_t> png_bytes;
                LichtPreviewStatus status = LichtPreviewStatus::InvalidFormat;
                {
                    // Serialize seek/read access against the mutable IStream cursor.
                    ScopedSrwLock guard(lock_);
                    if (!initialized_ || !stream_) {
                        return E_UNEXPECTED;
                    }
                    IStreamByteReader reader(stream_.get());
                    status = readLichtPreviewBytes(reader, png_bytes);
                }
                if (status != LichtPreviewStatus::Ok) {
                    return WTS_E_FAILEDEXTRACTION;
                }

                const HRESULT hr =
                    decodeAndScalePngToDib(png_bytes.data(), png_bytes.size(), cx, phbmp, pdwAlpha);
                if (FAILED(hr)) {
                    *phbmp = nullptr;
                    *pdwAlpha = WTSAT_UNKNOWN;
                    return (hr == E_OUTOFMEMORY || hr == E_INVALIDARG) ? hr
                                                                       : WTS_E_FAILEDEXTRACTION;
                }
                return S_OK;
            }

            HRESULT getPlyThumbnail(const UINT cx, HBITMAP* const phbmp,
                                    WTS_ALPHATYPE* const pdwAlpha) {
                PlyRenderOptions options{};
                options.min_side = 1u;
                options.max_side_cap = kMaxOutputSide;
                const Deadline deadline(options.deadline_ms);
                options.external_deadline = &deadline;

                // Declare MemoryBudget and ScopedMemoryCharge BEFORE rendered so
                // C++ reverse destruction frees rendered.rgba before releasing charge.
                MemoryBudget budget(options.max_working_memory_bytes);
                ScopedMemoryCharge image_charge;
                RgbaImage rendered;
                PlyRenderStatus status = PlyRenderStatus::InvalidFormat;
                bool stream_timed_out = false;

                {
                    // Serialize seek/read access against the mutable IStream cursor
                    // and share the exact monotonic deadline across COM reads and
                    // PLY parsing/rasterization.
                    ScopedSrwLock guard(lock_);
                    if (!initialized_ || !stream_) {
                        return E_UNEXPECTED;
                    }
                    IStreamByteReader reader(stream_.get(), &deadline);
                    status =
                        renderPlyThumbnail(reader, cx, rendered, image_charge, budget, options);
                    stream_timed_out = reader.timedOut();
                }

                if (status == PlyRenderStatus::Timeout || stream_timed_out || deadline.expired()) {
                    return WTS_E_EXTRACTIONTIMEDOUT;
                }
                if (status == PlyRenderStatus::OutOfMemory) {
                    return E_OUTOFMEMORY;
                }
                if (status != PlyRenderStatus::Ok) {
                    return WTS_E_FAILEDEXTRACTION;
                }

                const uint32_t max_allowed = std::min<uint32_t>(cx, kMaxOutputSide);
                if (rendered.width == 0 || rendered.height == 0 ||
                    rendered.width > max_allowed || rendered.height > max_allowed) {
                    return WTS_E_FAILEDEXTRACTION;
                }

                DibLayout dib_layout{};
                if (!computeDib32Layout(rendered.width, rendered.height, dib_layout, max_allowed)) {
                    return WTS_E_FAILEDEXTRACTION;
                }
                ScopedMemoryCharge dib_charge;
                if (!dib_charge.acquire(budget, static_cast<size_t>(dib_layout.total_bytes))) {
                    return E_OUTOFMEMORY;
                }

                HBITMAP hbmp = nullptr;
                const HRESULT hr = createTopDownDibFromRgba(rendered.rgba.data(),
                                                            rendered.rgba.size(), rendered.width,
                                                            rendered.height, &hbmp);
                if (FAILED(hr)) {
                    *phbmp = nullptr;
                    *pdwAlpha = WTSAT_UNKNOWN;
                    return (hr == E_OUTOFMEMORY || hr == E_INVALIDARG) ? hr
                                                                       : WTS_E_FAILEDEXTRACTION;
                }
                if (deadline.expired()) {
                    if (hbmp != nullptr) {
                        ::DeleteObject(hbmp);
                    }
                    *phbmp = nullptr;
                    *pdwAlpha = WTSAT_UNKNOWN;
                    return WTS_E_EXTRACTIONTIMEDOUT;
                }
                *phbmp = hbmp;
                *pdwAlpha = WTSAT_ARGB;
                return S_OK;
            }

            ProviderKind kind_ = ProviderKind::Licht;
            std::atomic<ULONG> ref_count_{1};
            SRWLOCK lock_ = SRWLOCK_INIT;
            ComPtr<IStream> stream_;
            bool initialized_ = false;
        };

        class ClassFactory final : public IClassFactory {
        public:
            explicit ClassFactory(const ProviderKind kind) noexcept : kind_(kind) {
                g_object_count.fetch_add(1, std::memory_order_relaxed);
            }

            // IUnknown
            IFACEMETHODIMP QueryInterface(REFIID riid, void** ppv) noexcept override {
                if (ppv == nullptr) {
                    return E_POINTER;
                }
                *ppv = nullptr;

                if (::IsEqualIID(riid, IID_IUnknown) || ::IsEqualIID(riid, IID_IClassFactory)) {
                    *ppv = static_cast<IClassFactory*>(this);
                } else {
                    return E_NOINTERFACE;
                }

                AddRef();
                return S_OK;
            }

            IFACEMETHODIMP_(ULONG)
            AddRef() noexcept override {
                return ref_count_.fetch_add(1, std::memory_order_relaxed) + 1;
            }

            IFACEMETHODIMP_(ULONG)
            Release() noexcept override {
                const ULONG remaining = ref_count_.fetch_sub(1, std::memory_order_acq_rel) - 1;
                if (remaining == 0) {
                    delete this;
                }
                return remaining;
            }

            // IClassFactory
            IFACEMETHODIMP CreateInstance(IUnknown* pUnkOuter, REFIID riid,
                                          void** ppv) noexcept override {
                try {
                    if (ppv == nullptr) {
                        return E_POINTER;
                    }
                    *ppv = nullptr;
                    if (pUnkOuter != nullptr) {
                        return CLASS_E_NOAGGREGATION;
                    }

                    auto* const provider = new (std::nothrow) ThumbnailProvider(kind_);
                    if (provider == nullptr) {
                        return E_OUTOFMEMORY;
                    }

                    const HRESULT hr = provider->QueryInterface(riid, ppv);
                    provider->Release();
                    return hr;
                } catch (const std::bad_alloc&) {
                    return E_OUTOFMEMORY;
                } catch (...) {
                    // LFS-CENSUS-OK(empty-catch): COM class factory ABI boundary returns E_FAIL
                    return E_FAIL;
                }
            }

            IFACEMETHODIMP LockServer(BOOL fLock) noexcept override {
                try {
                    if (fLock) {
                        g_server_locks.fetch_add(1, std::memory_order_relaxed);
                    } else {
                        long current = g_server_locks.load(std::memory_order_acquire);
                        while (current > 0 &&
                               !g_server_locks.compare_exchange_weak(
                                   current, current - 1, std::memory_order_acq_rel,
                                   std::memory_order_acquire)) {
                        }
                    }
                    return S_OK;
                } catch (...) {
                    // LFS-CENSUS-OK(empty-catch): COM LockServer ABI boundary returns E_FAIL
                    return E_FAIL;
                }
            }

        private:
            ~ClassFactory() noexcept {
                g_object_count.fetch_sub(1, std::memory_order_acq_rel);
            }

            ProviderKind kind_ = ProviderKind::Licht;
            std::atomic<ULONG> ref_count_{1};
        };

    } // namespace

} // namespace lfs::thumbnail

BOOL WINAPI DllMain(HINSTANCE /*instance*/, DWORD /*reason*/, LPVOID /*reserved*/) {
    // Keep DllMain minimal: never initialize COM/WIC here, and do not call
    // DisableThreadLibraryCalls because this DLL links the static CRT (/MT).
    return TRUE;
}

STDAPI DllGetClassObject(REFCLSID rclsid, REFIID riid, void** ppv) {
    try {
        if (ppv == nullptr) {
            return E_POINTER;
        }
        *ppv = nullptr;

        lfs::thumbnail::ProviderKind kind = lfs::thumbnail::ProviderKind::Licht;
        if (::IsEqualCLSID(rclsid, lfs::thumbnail::CLSID_LichtThumbnailProvider)) {
            kind = lfs::thumbnail::ProviderKind::Licht;
        } else if (::IsEqualCLSID(rclsid, lfs::thumbnail::CLSID_PlyThumbnailProvider)) {
            kind = lfs::thumbnail::ProviderKind::Ply;
        } else {
            return CLASS_E_CLASSNOTAVAILABLE;
        }

        auto* const factory = new (std::nothrow) lfs::thumbnail::ClassFactory(kind);
        if (factory == nullptr) {
            return E_OUTOFMEMORY;
        }

        const HRESULT hr = factory->QueryInterface(riid, ppv);
        factory->Release();
        return hr;
    } catch (const std::bad_alloc&) {
        return E_OUTOFMEMORY;
    } catch (...) {
        // LFS-CENSUS-OK(empty-catch): COM DllGetClassObject ABI boundary returns E_FAIL
        return E_FAIL;
    }
}

STDAPI DllCanUnloadNow(void) {
    try {
        const bool idle =
            lfs::thumbnail::g_object_count.load(std::memory_order_acquire) == 0 &&
            lfs::thumbnail::g_server_locks.load(std::memory_order_acquire) == 0;
        return idle ? S_OK : S_FALSE;
    } catch (...) {
        // LFS-CENSUS-OK(empty-catch): COM DllCanUnloadNow ABI boundary returns S_FALSE
        return S_FALSE;
    }
}

#endif // _WIN32
