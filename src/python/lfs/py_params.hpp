/* SPDX-FileCopyrightText: 2025 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include "core/parameters.hpp"
#include "core/property_registry.hpp"

#include <nanobind/nanobind.h>

namespace nb = nanobind;

namespace lfs::python {

    [[nodiscard]] std::any resolve_optimization_default(
        const core::prop::PropertyMeta& meta,
        const core::param::OptimizationParameters& source);

    [[nodiscard]] std::any resolve_optimization_builtin_default(
        const core::prop::PropertyMeta& meta,
        const core::param::OptimizationParameters& active);

    class PyOptimizationParams {
    public:
        PyOptimizationParams() = default;
        void set_scaled_iterations(size_t target, bool manual_override = false);

        [[nodiscard]] nb::object get(const std::string& prop_id) const;
        void set(const std::string& prop_id, nb::object value);
        [[nodiscard]] nb::dict prop_info(const std::string& prop_id) const;
        void reset(const std::string& prop_id);
        [[nodiscard]] nb::object builtin_default(const std::string& prop_id) const;
        [[nodiscard]] nb::list properties() const;
        [[nodiscard]] nb::dict get_all_properties() const;

        // Returns reference to ParamManager's active params (or throws if unavailable)
        core::param::OptimizationParameters& params();
        [[nodiscard]] const core::param::OptimizationParameters& params() const;

        // Check if params are available
        [[nodiscard]] bool has_params() const;

    private:
        void set_scaled_iterations_cpp(size_t target, bool manual_override);
        void set_impl(const std::string& prop_id, nb::object value, bool scale_schedule);
    };

    class PyDatasetConfig {
    public:
        PyDatasetConfig() = default;

        [[nodiscard]] nb::object get(const std::string& prop_id) const;
        void set(const std::string& prop_id, nb::object value);
        [[nodiscard]] nb::dict prop_info(const std::string& prop_id) const;
        [[nodiscard]] nb::list properties() const;
        [[nodiscard]] nb::dict get_all_properties() const;

        core::param::DatasetConfig& params();
        [[nodiscard]] core::param::DatasetConfig params() const;

        [[nodiscard]] bool has_params() const;
        [[nodiscard]] bool can_edit() const;
        [[nodiscard]] std::string init_path() const;
    };

    void register_dataset_properties();
    void register_params(nb::module_& m);

} // namespace lfs::python
