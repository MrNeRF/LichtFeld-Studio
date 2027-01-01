/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include <algorithm>
#include <array>
#include <charconv>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <optional>
#include <string>
#include <string_view>
#include <system_error>

namespace lfs::core {

    // Digits in groups of three for counts shown in the UI: 1234567 -> "1,234,567".
    template <std::integral T>
        requires(!std::same_as<T, bool>)
    [[nodiscard]] std::string format_count(const T value) {
        std::string text = std::to_string(value);
        const std::ptrdiff_t first_digit = text.front() == '-' ? 1 : 0;
        for (auto i = static_cast<std::ptrdiff_t>(text.size()) - 3; i > first_digit; i -= 3)
            text.insert(static_cast<std::size_t>(i), 1, ',');
        return text;
    }

    // Typed decimal text with a dot separator: "0,5" -> "0.5" in UI languages that write a decimal
    // comma. Text with a dot or several commas is returned unchanged. Keep the languages in sync with
    // DECIMAL_COMMA_LANGUAGES in lfs_plugins/localization.py.
    [[nodiscard]] inline std::string normalize_decimal_text(std::string text, const std::string_view language) {
        static constexpr std::array<std::string_view, 7> comma_languages{"de", "es", "fr", "it", "nl", "pl", "tr"};
        if (std::ranges::count(text, ',') == 1 && !text.contains('.') &&
            std::ranges::contains(comma_languages, language))
            std::ranges::replace(text, ',', '.');
        return text;
    }

    // Reads a decimal number typed in the UI. Unlike strtof and stof it does not follow LC_NUMERIC, which
    // GTK can switch to a decimal comma. The whole text must be a finite number; spaces around it are fine.
    template <std::floating_point T = float>
    [[nodiscard]] inline std::optional<T> parse_decimal_text(std::string_view text, const std::string_view language) {
        constexpr std::string_view whitespace = " \t\n\r\f\v";
        const auto first = text.find_first_not_of(whitespace);
        if (first == std::string_view::npos)
            return std::nullopt;
        text = text.substr(first, text.find_last_not_of(whitespace) - first + 1);
        const std::string normalized = normalize_decimal_text(std::string(text), language);
        std::string_view digits = normalized;
        if (digits.starts_with('+') && !digits.starts_with("+-"))
            digits.remove_prefix(1);
        T value{};
        const auto [end, error] = std::from_chars(digits.data(), digits.data() + digits.size(), value);
        if (error != std::errc{} || end != digits.data() + digits.size() || !std::isfinite(value))
            return std::nullopt;
        return value;
    }

} // namespace lfs::core
