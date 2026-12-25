/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include "tensor_test_support.hpp"

#include <cstdio>
#include <gtest/gtest.h>

namespace lfs::testing {

    // The Vulkan tensor backend only collects validation messages. With
    // --tensor-validation this fails the test that caused one, so that suites
    // which never look at the messages cannot pass with them.
    class VulkanValidationListener final : public ::testing::EmptyTestEventListener {
    public:
        void OnTestStart(const ::testing::TestInfo&) override {
            seen_ = lfs::test::vulkan_validation_messages().size();
        }

        void OnTestEnd(const ::testing::TestInfo&) override {
            const auto messages = lfs::test::vulkan_validation_messages();
            // A new Vulkan context starts with an empty list.
            for (size_t i = messages.size() < seen_ ? 0 : seen_; i < messages.size(); ++i) {
                ADD_FAILURE() << messages[i];
                ++total_;
            }
        }

        void OnTestProgramEnd(const ::testing::UnitTest&) override {
            std::printf("Vulkan validation messages: %zu\n", total_);
        }

    private:
        size_t seen_ = 0;
        size_t total_ = 0;
    };

} // namespace lfs::testing
