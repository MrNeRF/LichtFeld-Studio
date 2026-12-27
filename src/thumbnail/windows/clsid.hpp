/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <objbase.h>
#include <windows.h>
#endif

namespace lfs::thumbnail {

    struct GuidParts {
        uint32_t data1 = 0;
        uint16_t data2 = 0;
        uint16_t data3 = 0;
        std::array<uint8_t, 8> data4{};

        constexpr bool operator==(const GuidParts&) const = default;
    };

    // {A7B4F2E1-6C89-4D3A-9B12-4E8F5A1C3D70}
    inline constexpr GuidParts kLichtThumbnailClsidParts{
        0xA7B4F2E1u,
        0x6C89u,
        0x4D3Au,
        {0x9Bu, 0x12u, 0x4Eu, 0x8Fu, 0x5Au, 0x1Cu, 0x3Du, 0x70u},
    };

    inline constexpr wchar_t kLichtThumbnailClsidStr[] =
        L"{A7B4F2E1-6C89-4D3A-9B12-4E8F5A1C3D70}";
    inline constexpr char kLichtThumbnailClsidAscii[] =
        "{A7B4F2E1-6C89-4D3A-9B12-4E8F5A1C3D70}";

    // {B8C5E3F2-7D9A-4E4B-8C23-5F9A6B2D4E81}
    inline constexpr GuidParts kPlyThumbnailClsidParts{
        0xB8C5E3F2u,
        0x7D9Au,
        0x4E4Bu,
        {0x8Cu, 0x23u, 0x5Fu, 0x9Au, 0x6Bu, 0x2Du, 0x4Eu, 0x81u},
    };

    inline constexpr wchar_t kPlyThumbnailClsidStr[] =
        L"{B8C5E3F2-7D9A-4E4B-8C23-5F9A6B2D4E81}";
    inline constexpr char kPlyThumbnailClsidAscii[] =
        "{B8C5E3F2-7D9A-4E4B-8C23-5F9A6B2D4E81}";

    // ShellEx IThumbnailProvider handler category IID: {E357FCCD-A995-4576-B01F-234630154E96}
    inline constexpr GuidParts kThumbnailProviderShellExIidParts{
        0xE357FCCDu,
        0xA995u,
        0x4576u,
        {0xB0u, 0x1Fu, 0x23u, 0x46u, 0x30u, 0x15u, 0x4Eu, 0x96u},
    };

    inline constexpr wchar_t kThumbnailProviderShellExIidStr[] =
        L"{E357FCCD-A995-4576-B01F-234630154E96}";
    inline constexpr char kThumbnailProviderShellExIidAscii[] =
        "{E357FCCD-A995-4576-B01F-234630154E96}";

    inline constexpr wchar_t kThumbnailProviderDllName[] = L"LichtFeldThumbnail.dll";
    inline constexpr wchar_t kThumbnailProviderThreadingModel[] = L"Apartment";

    namespace detail {

        inline constexpr char kUpperHexDigits[] = "0123456789ABCDEF";

        inline void appendHexAscii(std::string& out, const uint64_t value, const int digits) {
            for (int shift = (digits - 1) * 4; shift >= 0; shift -= 4) {
                out.push_back(kUpperHexDigits[(value >> static_cast<unsigned>(shift)) & 0xFu]);
            }
        }

        inline void appendHexWide(std::wstring& out, const uint64_t value, const int digits) {
            for (int shift = (digits - 1) * 4; shift >= 0; shift -= 4) {
                out.push_back(static_cast<wchar_t>(
                    kUpperHexDigits[(value >> static_cast<unsigned>(shift)) & 0xFu]));
            }
        }

        inline constexpr bool parseHexNibble(const char ch, uint8_t& out) noexcept {
            if (ch >= '0' && ch <= '9') {
                out = static_cast<uint8_t>(ch - '0');
                return true;
            }
            if (ch >= 'A' && ch <= 'F') {
                out = static_cast<uint8_t>(10 + (ch - 'A'));
                return true;
            }
            if (ch >= 'a' && ch <= 'f') {
                out = static_cast<uint8_t>(10 + (ch - 'a'));
                return true;
            }
            return false;
        }

        inline constexpr bool parseHexField(const std::string_view text, const size_t offset,
                                            const size_t digits, uint64_t& out) noexcept {
            if (offset + digits > text.size()) {
                return false;
            }
            uint64_t value = 0;
            for (size_t i = 0; i < digits; ++i) {
                uint8_t nibble = 0;
                if (!parseHexNibble(text[offset + i], nibble)) {
                    return false;
                }
                value = (value << 4u) | static_cast<uint64_t>(nibble);
            }
            out = value;
            return true;
        }

    } // namespace detail

    inline std::string formatGuidBraced(const GuidParts& guid) {
        std::string out;
        out.reserve(38);
        out.push_back('{');
        detail::appendHexAscii(out, guid.data1, 8);
        out.push_back('-');
        detail::appendHexAscii(out, guid.data2, 4);
        out.push_back('-');
        detail::appendHexAscii(out, guid.data3, 4);
        out.push_back('-');
        detail::appendHexAscii(out, guid.data4[0], 2);
        detail::appendHexAscii(out, guid.data4[1], 2);
        out.push_back('-');
        for (size_t i = 2; i < 8; ++i) {
            detail::appendHexAscii(out, guid.data4[i], 2);
        }
        out.push_back('}');
        return out;
    }

    inline std::wstring formatGuidBracedWide(const GuidParts& guid) {
        std::wstring out;
        out.reserve(38);
        out.push_back(L'{');
        detail::appendHexWide(out, guid.data1, 8);
        out.push_back(L'-');
        detail::appendHexWide(out, guid.data2, 4);
        out.push_back(L'-');
        detail::appendHexWide(out, guid.data3, 4);
        out.push_back(L'-');
        detail::appendHexWide(out, guid.data4[0], 2);
        detail::appendHexWide(out, guid.data4[1], 2);
        out.push_back(L'-');
        for (size_t i = 2; i < 8; ++i) {
            detail::appendHexWide(out, guid.data4[i], 2);
        }
        out.push_back(L'}');
        return out;
    }

    inline constexpr bool parseGuidBraced(const std::string_view text, GuidParts& out) noexcept {
        if (text.size() != 38 || text[0] != '{' || text[37] != '}' ||
            text[9] != '-' || text[14] != '-' || text[19] != '-' || text[24] != '-') {
            return false;
        }

        uint64_t d1 = 0;
        uint64_t d2 = 0;
        uint64_t d3 = 0;
        if (!detail::parseHexField(text, 1, 8, d1) ||
            !detail::parseHexField(text, 10, 4, d2) ||
            !detail::parseHexField(text, 15, 4, d3)) {
            return false;
        }

        GuidParts parsed{};
        parsed.data1 = static_cast<uint32_t>(d1);
        parsed.data2 = static_cast<uint16_t>(d2);
        parsed.data3 = static_cast<uint16_t>(d3);

        uint64_t byte_val = 0;
        if (!detail::parseHexField(text, 20, 2, byte_val)) {
            return false;
        }
        parsed.data4[0] = static_cast<uint8_t>(byte_val);

        if (!detail::parseHexField(text, 22, 2, byte_val)) {
            return false;
        }
        parsed.data4[1] = static_cast<uint8_t>(byte_val);

        for (size_t i = 0; i < 6; ++i) {
            if (!detail::parseHexField(text, 25 + i * 2, 2, byte_val)) {
                return false;
            }
            parsed.data4[2 + i] = static_cast<uint8_t>(byte_val);
        }

        out = parsed;
        return true;
    }

#ifdef _WIN32
    inline constexpr CLSID CLSID_LichtThumbnailProvider = {
        kLichtThumbnailClsidParts.data1,
        kLichtThumbnailClsidParts.data2,
        kLichtThumbnailClsidParts.data3,
        {
            kLichtThumbnailClsidParts.data4[0],
            kLichtThumbnailClsidParts.data4[1],
            kLichtThumbnailClsidParts.data4[2],
            kLichtThumbnailClsidParts.data4[3],
            kLichtThumbnailClsidParts.data4[4],
            kLichtThumbnailClsidParts.data4[5],
            kLichtThumbnailClsidParts.data4[6],
            kLichtThumbnailClsidParts.data4[7],
        },
    };

    static_assert(sizeof(CLSID_LichtThumbnailProvider) == 16);

    inline constexpr CLSID CLSID_PlyThumbnailProvider = {
        kPlyThumbnailClsidParts.data1,
        kPlyThumbnailClsidParts.data2,
        kPlyThumbnailClsidParts.data3,
        {
            kPlyThumbnailClsidParts.data4[0],
            kPlyThumbnailClsidParts.data4[1],
            kPlyThumbnailClsidParts.data4[2],
            kPlyThumbnailClsidParts.data4[3],
            kPlyThumbnailClsidParts.data4[4],
            kPlyThumbnailClsidParts.data4[5],
            kPlyThumbnailClsidParts.data4[6],
            kPlyThumbnailClsidParts.data4[7],
        },
    };

    static_assert(sizeof(CLSID_PlyThumbnailProvider) == 16);

    inline constexpr GuidParts guidToParts(const GUID& guid) noexcept {
        return GuidParts{
            static_cast<uint32_t>(guid.Data1),
            static_cast<uint16_t>(guid.Data2),
            static_cast<uint16_t>(guid.Data3),
            {
                guid.Data4[0],
                guid.Data4[1],
                guid.Data4[2],
                guid.Data4[3],
                guid.Data4[4],
                guid.Data4[5],
                guid.Data4[6],
                guid.Data4[7],
            },
        };
    }
#endif

} // namespace lfs::thumbnail
