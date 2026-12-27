/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include <algorithm>
#include <array>
#include <concepts>
#include <cstddef>
#include <string>
#include <string_view>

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

} // namespace lfs::core
