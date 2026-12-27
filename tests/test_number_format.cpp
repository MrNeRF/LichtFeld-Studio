/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "core/number_format.hpp"

#include <clocale>
#include <cstdint>
#include <cstdlib>
#include <gtest/gtest.h>
#include <limits>
#include <optional>
#include <string>

TEST(NumberFormatTest, GroupsDigitsInThrees) {
    using lfs::core::format_count;
    EXPECT_EQ(format_count(0), "0");
    EXPECT_EQ(format_count(999), "999");
    EXPECT_EQ(format_count(1000), "1,000");
    EXPECT_EQ(format_count(30000), "30,000");
    EXPECT_EQ(format_count(std::size_t{5'000'000}), "5,000,000");
    EXPECT_EQ(format_count(std::uint64_t{1} << 62), "4,611,686,018,427,387,904");
    EXPECT_EQ(format_count(-999), "-999");
    EXPECT_EQ(format_count(-1000), "-1,000");
    EXPECT_EQ(format_count(std::numeric_limits<std::int64_t>::min()), "-9,223,372,036,854,775,808");
}

TEST(NumberFormatTest, ReadsDecimalCommaByLanguage) {
    using lfs::core::normalize_decimal_text;
    EXPECT_EQ(normalize_decimal_text("0,5", "tr"), "0.5");
    EXPECT_EQ(normalize_decimal_text("-2,75", "de"), "-2.75");
    EXPECT_EQ(normalize_decimal_text("0.5", "tr"), "0.5");
    EXPECT_EQ(normalize_decimal_text("1.234,5", "tr"), "1.234,5");
    EXPECT_EQ(normalize_decimal_text("1,234,567", "tr"), "1,234,567");
    EXPECT_EQ(normalize_decimal_text("0,5", "en"), "0,5");
    EXPECT_EQ(normalize_decimal_text("0,5", "ja"), "0,5");
}

TEST(NumberFormatTest, ParsesWholeFiniteDecimals) {
    using lfs::core::parse_decimal_text;
    EXPECT_EQ(parse_decimal_text("2,5", "tr"), 2.5f);
    EXPECT_EQ(parse_decimal_text("2.5", "tr"), 2.5f);
    EXPECT_EQ(parse_decimal_text(" +2,5\t", "de"), 2.5f);
    EXPECT_EQ(parse_decimal_text("-0,5", "tr"), -0.5f);
    EXPECT_EQ(parse_decimal_text("1,5e2", "tr"), 150.0f);
    EXPECT_EQ(parse_decimal_text("2.5", "en"), 2.5f);
    for (const char* text : {"", "  ", "+", "+-5", "2,5seconds", "2 5", "1.234,5", "1,234,567", "1,5e99", "inf", "nan", "0x10"})
        EXPECT_EQ(parse_decimal_text(text, "tr"), std::nullopt) << text;
    EXPECT_EQ(parse_decimal_text("2,5", "en"), std::nullopt);
}

TEST(NumberFormatTest, ParsingIgnoresACommaNumericLocale) {
    // GTK switches the process to the system locale on Linux.
    struct RestoreLocale {
        std::string previous = std::setlocale(LC_NUMERIC, nullptr);
        ~RestoreLocale() { std::setlocale(LC_NUMERIC, previous.c_str()); }
    } restore;
    bool found = false;
    for (const char* name : {"tr_TR.UTF-8", "de_DE.UTF-8", "de_DE.utf8", "tr-TR", "de-DE"}) {
        if (std::setlocale(LC_NUMERIC, name) && std::strtof("2,5", nullptr) == 2.5f) {
            found = true;
            break;
        }
    }
    if (!found)
        GTEST_SKIP() << "No locale with a decimal comma is installed";
    ASSERT_EQ(std::strtof("2.5", nullptr), 2.0f);
    EXPECT_EQ(lfs::core::parse_decimal_text("2,5", "tr"), 2.5f);
    EXPECT_EQ(lfs::core::parse_decimal_text("2.5", "tr"), 2.5f);
    EXPECT_EQ(lfs::core::parse_decimal_text("2.5", "en"), 2.5f);
}
