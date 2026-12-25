/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */
#include "core/tensor_splat.hpp"
#include "internal/tensor_impl.hpp"
#include <tbb/parallel_for.h>
namespace lfs::core {
    static void affine_geometry(const splat_transform::LinearTransform& linear, const Tensor* matrices,
                                const Tensor& scales, const Tensor& rotations,
                                Tensor& output_scales, Tensor& output_rotations) {
        const auto check = [](const Tensor& t, size_t columns) {
            return t.is_valid() && t.dtype() == DataType::Float32 && t.ndim() == 2 && t.size(1) == columns;
        };
        LFS_ASSERT_MSG(check(scales, 3) && check(rotations, 4) && scales.size(0) == rotations.size(0),
                       "affine_splat_geometry expects Float32 [N,3] and [N,4]");
        LFS_ASSERT_MSG(check(output_scales, 3) && check(output_rotations, 4) &&
                           output_scales.shape() == scales.shape() && output_rotations.shape() == rotations.shape() &&
                           output_scales.is_contiguous() && output_rotations.is_contiguous() &&
                           !output_scales.has_zero_stride() && !output_rotations.has_zero_stride() &&
                           !internal::shares_storage(output_scales, output_rotations),
                       "affine_splat_geometry requires distinct contiguous outputs");
        for (const auto* t : {&rotations, static_cast<const Tensor*>(&output_scales), static_cast<const Tensor*>(&output_rotations)}) {
            LFS_ASSERT_MSG(t->device() == scales.device(), "affine_splat_geometry requires the same device");
            internal::require_same_gpu_backend(scales, *t, "affine_splat_geometry");
        }
        internal::preserve_lazy_snapshots_before_write(output_scales);
        internal::preserve_lazy_snapshots_before_write(output_rotations);
        const auto input = [&](const Tensor& t) {
            return internal::shares_storage(t, output_scales) || internal::shares_storage(t, output_rotations) ? t.clone() : t.contiguous();
        };
        const Tensor s = input(scales), r = input(rotations);
        const Tensor transforms = matrices ? matrices->contiguous() : Tensor{};
        const size_t n = scales.size(0);
        if (!n)
            return;
        if (scales.device() == Device::GPU) {
            pin_operands({&s, &r, &output_scales, &output_rotations});
            if (matrices)
                pin_operands({&transforms});
            const auto stream = matrices ? prepare_inputs_for_stream({&s, &r, &transforms, &output_scales, &output_rotations})
                                         : prepare_inputs_for_stream({&s, &r, &output_scales, &output_rotations});
            output_scales.set_stream(stream);
            output_rotations.set_stream(stream);
            internal::backend_ops_for(s).affine_splat_geometry(internal::storage_ref(s), internal::storage_ref(r),
                                                               internal::storage_ref(output_scales), internal::storage_ref(output_rotations), linear, n,
                                                               matrices ? std::optional(internal::storage_ref(transforms)) : std::nullopt, {stream});
        } else {
            const auto* sp = s.ptr<float>();
            const auto* rp = r.ptr<float>();
            auto* os = output_scales.ptr<float>();
            auto* oq = output_rotations.ptr<float>();
            const auto* m = matrices ? transforms.ptr<float>() : nullptr;
            tbb::parallel_for(size_t{0}, n, [&](size_t i) {
                auto local = linear;
                if (m)
                    std::copy_n(m + 9 * i, 9, local.rows);
                splat_transform::affine_geometry(local, sp + 3 * i, rp + 4 * i, os + 3 * i, oq + 4 * i);
            });
        }
    }
    void affine_splat_geometry(const splat_transform::LinearTransform& linear, const Tensor& scales, const Tensor& rotations,
                               Tensor& output_scales, Tensor& output_rotations) {
        affine_geometry(linear, nullptr, scales, rotations, output_scales, output_rotations);
    }
    void affine_splat_geometry(const Tensor& linear, const Tensor& scales, const Tensor& rotations,
                               Tensor& output_scales, Tensor& output_rotations) {
        LFS_ASSERT_MSG(linear.is_valid() && linear.ndim() == 2 && linear.size(1) == 9 && linear.size(0) == scales.size(0) &&
                           linear.dtype() == DataType::Float32 && linear.device() == scales.device(),
                       std::format("Batched affine matrices require Float32 [N,9] on scales device (rank={}, rows={}, columns={}, dtype={}, device={}, scales_rows={}, scales_device={})",
                                   linear.ndim(), linear.ndim() ? linear.size(0) : 0, linear.ndim() == 2 ? linear.size(1) : 0, int(linear.dtype()), int(linear.device()), scales.size(0), int(scales.device())));
        internal::require_same_gpu_backend(linear, scales, "affine_splat_geometry");
        affine_geometry({}, &linear, scales, rotations, output_scales, output_rotations);
    }

    Tensor contract_splat_rows(const splat_transform::SkyboxContraction& contraction,
                               Tensor& means, Tensor& scales, Tensor& rotations, const Tensor& deleted) {
        LFS_ASSERT_MSG(means.is_valid() && means.ndim() == 2, "contract_splat_rows expects Float32 [N,3] means");
        const size_t n = means.size(0);
        const auto check = [&](const Tensor& t, size_t columns) {
            return t.is_valid() && t.dtype() == DataType::Float32 && t.ndim() == 2 && t.size(0) == n &&
                   t.size(1) == columns && t.is_contiguous() && !t.has_zero_stride() && t.device() == means.device();
        };
        LFS_ASSERT_MSG(check(means, 3) && check(scales, 3) && check(rotations, 4),
                       "contract_splat_rows expects contiguous Float32 [N,3], [N,3] and [N,4] rows on one device");
        LFS_ASSERT_MSG(!deleted.is_valid() || (deleted.dtype() == DataType::Bool && deleted.ndim() == 1 &&
                                               deleted.size(0) == n && deleted.device() == means.device()),
                       "contract_splat_rows expects a Bool [N] deleted mask on the device of the rows");
        for (auto* t : {&means, &scales, &rotations}) {
            internal::require_same_gpu_backend(means, *t, "contract_splat_rows");
            internal::preserve_lazy_snapshots_before_write(*t);
        }
        if (means.device() == Device::GPU) {
            const GpuBackendScope scope(*gpu_backend_of(means));
            if (!n)
                return Tensor::zeros_bool({n}, Device::GPU);
            auto moved = Tensor::zeros_bool({n}, Device::GPU);
            const Tensor skip = deleted.is_valid() ? deleted.contiguous() : Tensor{};
            pin_operands({&means, &scales, &rotations, &moved});
            if (skip.is_valid())
                pin_operands({&skip});
            const auto stream = skip.is_valid() ? prepare_inputs_for_stream({&means, &scales, &rotations, &moved, &skip})
                                                : prepare_inputs_for_stream({&means, &scales, &rotations, &moved});
            if (internal::backend_ops_for(means).contract_splats(
                    internal::storage_ref(means), internal::storage_ref(scales), internal::storage_ref(rotations),
                    skip.is_valid() ? std::optional(internal::storage_ref(skip)) : std::nullopt,
                    internal::storage_ref(moved), contraction, n, {stream})) {
                for (auto* t : {&means, &scales, &rotations, &moved})
                    t->set_stream(stream);
                return moved;
            }
            // A backend without a kernel for it takes the rows through the host.
            auto host_means = means.cpu(), host_scales = scales.cpu(), host_rotations = rotations.cpu();
            const auto host_moved = contract_splat_rows(contraction, host_means, host_scales, host_rotations,
                                                        skip.is_valid() ? skip.cpu() : Tensor{});
            means.copy_from(host_means);
            scales.copy_from(host_scales);
            rotations.copy_from(host_rotations);
            return host_moved.to(Device::GPU);
        }
        auto moved = Tensor::zeros_bool({n}, Device::CPU);
        const Tensor skip = deleted.is_valid() ? deleted.contiguous() : Tensor{};
        auto* mean_rows = means.ptr<float>();
        auto* scale_rows = scales.ptr<float>();
        auto* rotation_rows = rotations.ptr<float>();
        const bool* skip_rows = skip.is_valid() ? skip.ptr<bool>() : nullptr;
        bool* moved_rows = moved.ptr<bool>();
        tbb::parallel_for(size_t{0}, n, [&](size_t i) {
            moved_rows[i] = !(skip_rows && skip_rows[i]) &&
                            splat_transform::contract_splat(contraction, mean_rows + 3 * i, scale_rows + 3 * i,
                                                            rotation_rows + 4 * i);
        });
        return moved;
    }
} // namespace lfs::core
