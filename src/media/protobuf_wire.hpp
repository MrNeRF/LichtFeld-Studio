// SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once
#include "core/error.hpp"
#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <optional>
#include <span>
#include <string_view>
#include <type_traits>

namespace lfs::media::detail::protobuf {
    using Bytes = std::span<const std::uint8_t>;
    struct WireFailure {
        ErrorCode code;
        std::string_view detail;
    };
    class Reader {
    public:
        [[noreturn]] static void fail(ErrorCode code, std::string_view detail) {
            throw WireFailure{code, detail};
        }
        std::uint64_t varint(Bytes& bytes) const {
            std::uint64_t value = 0;
            for (unsigned i = 0; i < 10; ++i) {
                if (bytes.empty())
                    fail(ErrorCode::DataLoss, "Truncated protobuf varint");
                const auto byte = bytes.front();
                bytes = bytes.subspan(1);
                if (i == 9 && byte > 1)
                    fail(ErrorCode::DataLoss, "Overflowing protobuf varint");
                value |= std::uint64_t(byte & 127) << (7 * i);
                if (!(byte & 128))
                    return value;
            }
            fail(ErrorCode::DataLoss, "Unterminated protobuf varint");
        }
        struct Field {
            std::uint32_t number;
            unsigned wire;
            std::uint64_t integer = 0;
            Bytes bytes{};
            void expect(unsigned type) const {
                if (wire != type)
                    fail(ErrorCode::DataLoss, "Wrong wire type for supported protobuf field");
            }
            std::uint64_t uint() const {
                expect(0);
                return integer;
            }
            template <typename Real = float>
            Real real() const {
                static_assert(std::is_same_v<Real, float> || std::is_same_v<Real, double>);
                constexpr bool fixed64 = std::is_same_v<Real, double>;
                using Bits = std::conditional_t<fixed64, std::uint64_t, std::uint32_t>;
                expect(fixed64 ? 1 : 5);
                Bits bits = 0;
                for (std::size_t i = 0; i < sizeof(Bits); ++i)
                    bits |= Bits(bytes[i]) << (8 * i);
                const auto value = std::bit_cast<Real>(bits);
                if (!std::isfinite(value))
                    fail(ErrorCode::DataLoss, "Nonfinite protobuf scalar");
                return value;
            }
            bool text(std::string_view expected) const {
                expect(2);
                return bytes.size() == expected.size() &&
                       std::equal(bytes.begin(), bytes.end(), expected.begin());
            }
        };
        Field next(Bytes& bytes) const {
            const auto tag = varint(bytes);
            if (!(tag >> 3) || (tag >> 3) > 0x1fffffff)
                fail(ErrorCode::DataLoss, "Invalid protobuf field number");
            Field field{.number = static_cast<std::uint32_t>(tag >> 3), .wire = static_cast<unsigned>(tag & 7)};
            if (field.wire == 0) {
                field.integer = varint(bytes);
                return field;
            }
            std::uint64_t size = 0;
            switch (field.wire) {
            case 1: size = 8; break;
            case 2: size = varint(bytes); break;
            case 5: size = 4; break;
            case 3:
            case 4: fail(ErrorCode::Unsupported, "protobuf groups are unsupported");
            default: fail(ErrorCode::DataLoss, "Invalid protobuf wire type");
            }
            if (size > bytes.size())
                fail(ErrorCode::DataLoss, "Truncated protobuf field");
            field.bytes = bytes.first(static_cast<std::size_t>(size));
            bytes = bytes.subspan(static_cast<std::size_t>(size));
            return field;
        }
        std::optional<Field> last(Bytes bytes, std::uint32_t number) const {
            std::optional<Field> result;
            while (!bytes.empty()) {
                auto field = next(bytes);
                if (field.number == number)
                    result = field;
            }
            return result;
        }
    };
} // namespace lfs::media::detail::protobuf
