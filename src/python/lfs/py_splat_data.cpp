/* SPDX-FileCopyrightText: 2025 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "py_splat_data.hpp"
#include "core/scene.hpp"
#include <nanobind/stl/optional.h>
#include <stdexcept>
#include <string_view>

namespace {
    constexpr float SH_C0 = 0.28209479177387814f;
    constexpr float SH_DC_OFFSET = 0.5f;

    [[nodiscard]] bool is_renderer_backed_kind(const std::string_view kind) {
        return kind == "vulkan_external_buffer" || kind == "splat.exportable";
    }

    [[nodiscard]] bool splat_is_renderer_backed(const lfs::core::SplatData& data) {
        const lfs::core::Tensor* const tensors[] = {
            &data.means_raw(),
            &data.sh0_raw(),
            &data.shN_raw(),
            &data.scaling_raw(),
            &data.rotation_raw(),
            &data.opacity_raw(),
            &data.shN_value_bounds(),
        };
        for (const auto* tensor : tensors) {
            if (tensor->is_valid() && is_renderer_backed_kind(tensor->external_storage_kind())) {
                return true;
            }
        }
        return false;
    }
} // namespace

namespace lfs::python {

    // Raw tensor access — most accessors return a view (no copy); shN_raw is the
    // exception (it materialises the canonical layout from swizzled storage).
    PyTensor PySplatData::means_raw() const {
        return PyTensor(data_->means_raw(), false);
    }

    PyTensor PySplatData::sh0_raw() const {
        return PyTensor(data_->sh0_raw(), false);
    }

    PyTensor PySplatData::shN_raw() const {
        // shN is stored swizzled internally. Python callers expect canonical [N, K, 3];
        // materialise that view (this allocates a fresh tensor — not a view).
        return PyTensor(data_->shN_canonical(), true);
    }

    PyTensor PySplatData::scaling_raw() const {
        return PyTensor(data_->scaling_raw(), false);
    }

    PyTensor PySplatData::rotation_raw() const {
        return PyTensor(data_->rotation_raw(), false);
    }

    PyTensor PySplatData::opacity_raw() const {
        return PyTensor(data_->opacity_raw(), false);
    }

    // Computed getters
    PyTensor PySplatData::get_means() const {
        return PyTensor(data_->get_means(), true);
    }

    PyTensor PySplatData::get_opacity() const {
        return PyTensor(data_->get_opacity(), true);
    }

    PyTensor PySplatData::get_rotation() const {
        return PyTensor(data_->get_rotation(), true);
    }

    PyTensor PySplatData::get_scaling() const {
        return PyTensor(data_->get_scaling(), true);
    }

    PyTensor PySplatData::get_shs() const {
        return PyTensor(data_->get_shs(), true);
    }

    PyTensor PySplatData::get_colors_rgb() const {
        auto sh0 = data_->sh0_raw();
        assert(sh0.shape().rank() == 3 && sh0.shape()[1] == 1 && sh0.shape()[2] == 3);
        const int n = static_cast<int>(sh0.shape()[0]);
        auto flat = sh0.reshape({n, 3});
        return PyTensor(flat * SH_C0 + SH_DC_OFFSET, true);
    }

    void PySplatData::set_colors_rgb(const PyTensor& colors) {
        const auto& rgb = colors.tensor();
        if (rgb.shape().rank() != 2 || rgb.shape()[1] != 3) {
            throw std::invalid_argument("RGB colors must have shape [N, 3]");
        }
        if (rgb.shape()[0] != static_cast<int64_t>(data_->size())) {
            throw std::invalid_argument("RGB colors must have one row per splat");
        }
        const auto invalid = (rgb < 0.0f) || (rgb > 1.0f) || !rgb.isfinite();
        if (invalid.any().item<bool>()) {
            throw std::invalid_argument("RGB colors must be finite and within [0, 1]");
        }
        auto sh0_values = (rgb - SH_DC_OFFSET) / SH_C0;
        auto sh0 = data_->sh0_raw();
        const int n = static_cast<int>(rgb.shape()[0]);
        sh0.copy_(sh0_values.reshape({n, 1, 3}));
        notify_changed();
    }

    void PySplatData::set_antialiased(const bool antialiased) {
        if (scene_ && scene_->isConsolidated() && scene_->getCombinedModel() == data_) {
            scene_->setConsolidatedAntialiased(antialiased);
            return;
        }
        if (data_->is_antialiased() == antialiased)
            return;
        data_->set_antialiased(antialiased);
        notify_changed();
    }

    void PySplatData::notify_changed() const {
        if (scene_) {
            bool matched_node = false;
            for (const auto* node : scene_->getNodes()) {
                if (node && node->model.get() == data_) {
                    scene_->markPayloadDiverged(node->id);
                    matched_node = true;
                    break;
                }
            }
            if (!matched_node && scene_->isConsolidated() && scene_->getCombinedModel() == data_) {
                for (const auto* node : scene_->getNodes()) {
                    if (node && node->type == core::NodeType::SPLAT) {
                        scene_->markPayloadDiverged(node->id);
                    }
                }
            }
            scene_->notifyMutation(core::Scene::MutationType::MODEL_CHANGED);
            if (scene_->isConsolidated() && !matched_node) {
                static_cast<void>(scene_->getCombinedModel());
            }
        }
    }

    // Soft deletion
    PyTensor PySplatData::deleted() const {
        if (!data_->has_deleted_mask()) {
            // Nothing deleted yet: hand out an all-false mask instead of an unusable invalid tensor.
            const auto& means = data_->means();
            const auto device = means.is_valid() ? means.device() : core::Device::CPU;
            return PyTensor(core::Tensor::zeros({data_->size()}, device, core::DataType::Bool), true);
        }
        return PyTensor(data_->deleted(), false);
    }

    PyTensor PySplatData::soft_delete(const PyTensor& mask) {
        core::Tensor newly_deleted = data_->soft_delete(mask.tensor());
        notify_changed();
        return PyTensor(std::move(newly_deleted), true);
    }

    void PySplatData::undelete(const PyTensor& mask) {
        data_->undelete(mask.tensor());
        notify_changed();
    }

    void PySplatData::reserve_capacity(const size_t capacity) {
        if (splat_is_renderer_backed(*data_)) {
            throw std::runtime_error(
                "Capacity of renderer-backed models is managed by the application "
                "and cannot be reserved from Python");
        }
        data_->reserve_capacity(capacity);
    }

    void register_splat_data(nb::module_& m) {
        nb::class_<PySplatData>(m, "SplatData")
            // Raw tensor access (views)
            .def_prop_ro("means_raw", &PySplatData::means_raw,
                         "Raw means tensor [N, 3] (view)")
            .def_prop_ro("sh0_raw", &PySplatData::sh0_raw,
                         "Raw SH0 tensor [N, 1, 3] (view)")
            .def_prop_ro("shN_raw", &PySplatData::shN_raw,
                         "SHN tensor in canonical [N, (degree+1)^2-1, 3] layout "
                         "(materialised from the internal swizzled storage — this allocates, "
                         "not a view).")
            .def_prop_ro("scaling_raw", &PySplatData::scaling_raw,
                         "Raw scaling tensor [N, 3] (log-space, view)")
            .def_prop_ro("rotation_raw", &PySplatData::rotation_raw,
                         "Raw rotation tensor [N, 4] (quaternions, view)")
            .def_prop_ro("opacity_raw", &PySplatData::opacity_raw,
                         "Raw opacity tensor [N, 1] (logit-space, view)")

            // Computed getters
            .def("get_means", &PySplatData::get_means,
                 "Get means (same as means_raw for now)")
            .def("get_opacity", &PySplatData::get_opacity,
                 "Get opacity with sigmoid applied")
            .def("get_rotation", &PySplatData::get_rotation,
                 "Get normalized rotation quaternions")
            .def("get_scaling", &PySplatData::get_scaling,
                 "Get scaling with exp applied")
            .def("get_shs", &PySplatData::get_shs,
                 "Get concatenated SH coefficients (sh0 + shN)")

            // RGB color accessors
            .def("get_colors_rgb", &PySplatData::get_colors_rgb,
                 "Get RGB colors [N, 3] in [0,1] range (handles SH0 encoding)")
            .def("set_colors_rgb", &PySplatData::set_colors_rgb, nb::arg("colors"),
                 "Set RGB colors from [N, 3] tensor in [0,1] range (handles SH0 encoding)")

            // Metadata
            .def_prop_ro("active_sh_degree", &PySplatData::active_sh_degree,
                         "Current active SH degree")
            .def_prop_ro("max_sh_degree", &PySplatData::max_sh_degree,
                         "Maximum SH degree")
            .def_prop_ro("scene_scale", &PySplatData::scene_scale,
                         "Scene scale factor")
            .def_prop_rw("antialiased", &PySplatData::antialiased, &PySplatData::set_antialiased,
                         "Whether the splats were trained for mip-filtered anti-aliased rendering")
            .def_prop_ro("num_points", &PySplatData::num_points,
                         "Number of Gaussians")

            // Soft deletion
            .def_prop_ro("deleted", &PySplatData::deleted,
                         "Deletion mask tensor [N] (bool)")
            .def("has_deleted_mask", &PySplatData::has_deleted_mask,
                 "Check if deletion mask exists")
            .def("visible_count", &PySplatData::visible_count,
                 "Number of visible (non-deleted) Gaussians")
            .def("soft_delete", &PySplatData::soft_delete, nb::arg("mask"),
                 "Mark Gaussians as deleted by mask, returns previous state for undo")
            .def("undelete", &PySplatData::undelete, nb::arg("mask"),
                 "Restore deleted Gaussians by mask")
            .def("clear_deleted", &PySplatData::clear_deleted,
                 "Clear all soft-deleted flags")
            .def("apply_deleted", &PySplatData::apply_deleted,
                 "Permanently remove deleted Gaussians, returns count removed")

            // SH degree management
            .def("increment_sh_degree", &PySplatData::increment_sh_degree,
                 "Increment active SH degree by 1")
            .def("set_active_sh_degree", &PySplatData::set_active_sh_degree, nb::arg("degree"),
                 "Set active SH degree")
            .def("set_max_sh_degree", &PySplatData::set_max_sh_degree, nb::arg("degree"),
                 "Set maximum SH degree")

            // Capacity
            .def("reserve_capacity", &PySplatData::reserve_capacity, nb::arg("capacity"),
                 "Reserve capacity for Gaussians (for densification). "
                 "Raises if the model is renderer-backed.")
            .def("shN_rows", [](const PySplatData& self, const PyTensor& rows, int degree) { return PyTensor(self.data()->shN_canonical_cpu_rows(rows.tensor(), degree), true); }, nb::arg("rows"), nb::arg("degree"), nb::call_guard<nb::gil_scoped_release>(), "Copy selected SH-rest rows and bands to owned canonical Float32 CPU storage. "
                                                                                                                                                                                                                                                                 "Rows must be a rank-1 CPU Int32 or Int64 tensor; call at a model read boundary.")
            .def_prop_ro("has_temporal_frame_rate", [](const PySplatData& splat) { return splat.data() && splat.data()->playback_timeline != nullptr; }, "Whether the temporal asset already defines a frame rate")
            .def_prop_ro("is_temporal", [](const PySplatData& splat) { return splat.data() && splat.data()->temporal_time_range.has_value(); }, "Whether this splat uses per-Gaussian temporal motion");
    }

} // namespace lfs::python
