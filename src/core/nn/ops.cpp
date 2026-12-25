/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "core/nn/ops.hpp"
#include "core/nn/activation_arena.hpp"
#if !LFS_HAS_CUDA
#include "core/nn/models/romav1.hpp"
#endif

#include "backend_kernels.hpp"
#include "core/cuda_error.hpp"
#include "core/gpu_kernel_module.hpp"
#include "core/tensor.hpp"
#include "core/tensor_backend.hpp"
#include "core/tensor_cuda_interop.hpp"
#include "core/tensor_execution.hpp"
#include "dense_map_math.hpp"
#include "nn_kernels.hpp"
#include "nn_sampling_program.hpp"
#include "portable_ops.hpp"

#if !LFS_HAS_CUDA
namespace lfs::core::nn::models {
    namespace {
        lfs::Error roma_unavailable() {
            return lfs::make_error({
                .code = lfs::ErrorCode::Unsupported,
                .domain = lfs::ErrorDomain::Core,
                .user_message = "RoMa v1 inference is unavailable",
                .detail = "RoMa v1 requires CUDA, which is not compiled into this build",
                .detection = LFS_SOURCE_SITE_CURRENT(),
            });
        }
    } // namespace

    std::size_t RomaV1::weights_bytes() const {
        std::size_t bytes = 0;
        for (const auto& [name, tensor] : weights_)
            bytes += tensor.bytes();
        for (const auto& [name, tensor] : weight_taps_)
            bytes += tensor.bytes();
        return bytes;
    }

    lfs::Result<RomaV1> RomaV1::load(const std::filesystem::path&, Device,
                                     std::optional<DataType>, int) {
        return roma_unavailable();
    }

    lfs::Result<std::shared_ptr<RomaV1Image>> RomaV1::prepare(const Tensor&) {
        return roma_unavailable();
    }

    lfs::Result<RomaMatch> RomaV1::match(const RomaV1Image&, const RomaV1Image&) {
        return roma_unavailable();
    }

    lfs::Result<RomaMatch> RomaV1::match_with_grid(const RomaV1Image&, const RomaV1Image&) {
        return roma_unavailable();
    }

} // namespace lfs::core::nn::models
#endif

#include <algorithm>
#include <array>
#include <cmath>
#include <format>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <tbb/blocked_range.h>
#include <tbb/parallel_for.h>
#include <vector>

namespace lfs::core::nn {
    namespace {

        // Backends without dedicated neural-network kernels run the portable ops.
        struct SamplingParams {
            uint64_t addresses[6]{};
            uint32_t count, spatial, queries, heads, channels, points, levels, taps;
            uint32_t in_h, in_w, out_h, out_w, horizontal, groups;
        };

        void sample_image(std::string_view operation, Tensor& output, SamplingParams p,
                          const Tensor& data, const Tensor& bounds, const Tensor* xy = nullptr,
                          const Tensor* weights = nullptr, const Tensor* coefficients = nullptr) {
            LFS_ASSERT_MSG(output.numel() <= UINT32_MAX, "Image sampling output is too large");
            p.count = uint32_t(output.numel());
            if (!p.count)
                return;
            p.groups = uint32_t(std::min<size_t>(65535, (output.numel() + 255) / 256));
            using Binding = GpuKernelModule::Binding;
            const std::array bindings{Binding{0, &data}, Binding{8, xy}, Binding{16, weights},
                                      Binding{24, &output, GpuKernelModule::Access::ReadWrite},
                                      Binding{32, &bounds}, Binding{40, coefficients}};
            auto program = GpuKernelModule::load(nn_sampling_program_entries(), *gpu_backend_of(output));
            if (!program)
                throw Exception(std::move(program).error());
            auto result = (*program)->dispatch({.function = operation, .arguments = {std::as_bytes(std::span(&p, 1)), bindings}, .groups = {p.groups, 1, 1}, .group = {256, 1, 1}});
            if (!result)
                throw Exception(std::move(result).error());
        }

        bool runs_portable(const Tensor& tensor) {
            return gpu_backend_of(tensor) != GpuBackend::CUDA;
        }

        template <typename Row>
        void for_each_row(const int rows, Row&& row) {
            tbb::parallel_for(tbb::blocked_range<int>(0, rows), [&](const auto& range) {
                for (int y = range.begin(); y < range.end(); ++y)
                    row(y);
            });
        }

        // Linear layers, attention, norms and convolutions run on the
        // backend's own kernels where it has them.
        bool runs_backend_kernels(const Tensor& tensor) {
            return tensor.device() == Device::GPU && dedicated::available(tensor);
        }

        // SAM2 video tracking ops without a portable composition have CUDA kernels only.
        void require_cuda_kernels(const Tensor& tensor, const std::string_view op) {
            if (!runs_portable(tensor))
                return;
            const auto backend = gpu_backend_of(tensor);
            throw std::runtime_error(std::format("{} requires the CUDA tensor backend; {} has no kernel for it", op,
                                                 backend ? gpu_backend_name(*backend) : "the CPU"));
        }

        void require_nn_tensor(const Tensor& tensor, const std::string_view op,
                               const std::string_view role, const bool allow_cpu = false) {
            tensor_contract::require_valid(tensor, op, role, LFS_SOURCE_SITE_CURRENT());
            tensor_contract::require_dtype(tensor, {DataType::Float32, DataType::Float16}, op,
                                           role, LFS_SOURCE_SITE_CURRENT());
            LFS_ASSERT_MSG(allow_cpu || tensor.device() == Device::GPU,
                           std::format("{} requires GPU {} (device={})", op, role,
                                       device_name(tensor.device())));
        }

        void require_same_dtype_device(const Tensor& a, const Tensor& b, const std::string_view op,
                                       const std::string_view a_role, const std::string_view b_role) {
            tensor_contract::require_same_device(a, b, op, a_role, b_role, LFS_SOURCE_SITE_CURRENT());
            LFS_ASSERT_MSG(gpu_backend_of(a) == gpu_backend_of(b), "NN operands must share a GPU backend");
            LFS_ASSERT_MSG(a.dtype() == b.dtype(),
                           std::format("{} dtype mismatch ({}={}, {}={})", op, a_role,
                                       dtype_name(a.dtype()), b_role, dtype_name(b.dtype())));
        }

        Tensor empty_like_shape(const Tensor& like, const TensorShape& shape) {
            auto out = Tensor::empty_like(like, shape, like.dtype());
            out.set_stream(like.stream());
            return out;
        }

        const void* raw(const Tensor& t) {
            return t.dtype() == DataType::Float16
                       ? static_cast<const void*>(t.ptr<detail::tensor_half_t>())
                       : static_cast<const void*>(t.ptr<float>());
        }

        void* raw_mut(Tensor& t) {
            return t.dtype() == DataType::Float16 ? static_cast<void*>(t.ptr<detail::tensor_half_t>())
                                                  : static_cast<void*>(t.ptr<float>());
        }

        std::size_t leading_product(const TensorShape& shape, const std::size_t skip_last) {
            std::size_t prod = 1;
            const std::size_t limit = shape.rank() >= skip_last ? shape.rank() - skip_last : 0;
            for (std::size_t i = 0; i < limit; ++i) {
                prod *= shape[i];
            }
            return prod;
        }

        int conv_out_dim(const int in, const int kernel, const int stride, const int pad,
                         const int dil) {
            return (in + 2 * pad - dil * (kernel - 1) - 1) / stride + 1;
        }

        int conv_transpose_out_dim(const int in, const int kernel, const int stride, const int pad,
                                   const int dil, const int output_pad) {
            return (in - 1) * stride - 2 * pad + dil * (kernel - 1) + output_pad + 1;
        }

        Tensor ensure_workspace(Tensor* workspace, const std::size_t bytes, const Tensor& like,
                                const std::string_view op) {
            if (workspace != nullptr) {
                require_nn_tensor(*workspace, op, "workspace");
                LFS_ASSERT_MSG(workspace->bytes() >= bytes,
                               std::format("{} workspace is too small (have {}, need {})", op,
                                           workspace->bytes(), bytes));
                workspace->set_stream(like.stream());
                return *workspace;
            }
            const std::size_t elem = dtype_size(like.dtype());
            const std::size_t count = (bytes + elem - 1) / elem;
            return empty_like_shape(like, TensorShape{std::vector<std::size_t>{count}});
        }

        void pack_nhwc_to_nchw(const Tensor& nhwc, Tensor& nchw) {
            auto perm = nhwc.permute({0, 3, 1, 2}).contiguous();
            nchw = std::move(perm);
        }

    } // namespace

    Tensor group_norm(const Tensor& input, const Tensor& weight, const Tensor& bias,
                      const int groups, const float eps) {
        require_nn_tensor(input, "group_norm", "input");
        require_nn_tensor(weight, "group_norm", "weight");
        require_nn_tensor(bias, "group_norm", "bias");
        require_same_dtype_device(input, weight, "group_norm", "input", "weight");
        require_same_dtype_device(input, bias, "group_norm", "input", "bias");
        LFS_ASSERT_MSG(input.ndim() == 4 && groups > 0 && input.size(0) > 0 && input.size(1) > 0 &&
                           input.size(1) % size_t(groups) == 0 && input.size(2) > 0 && input.size(3) > 0,
                       "GroupNorm expects nonempty NCHW with channels divisible by groups");
        LFS_ASSERT_MSG(weight.ndim() == 1 && bias.ndim() == 1 &&
                           weight.size(0) == input.size(1) && bias.size(0) == input.size(1) &&
                           std::isfinite(eps) && eps > 0,
                       "Invalid GroupNorm affine parameters or epsilon");
        const auto channels = input.size(1);
        const Tensor input_f32 = input.dtype() == DataType::Float32 ? input.contiguous() : input.to(DataType::Float32).contiguous();
        const auto grouped = input_f32.reshape(TensorShape(std::vector<size_t>{input.size(0), size_t(groups), input.numel() / input.size(0) / size_t(groups)}));
        const Tensor centered = grouped - grouped.mean(-1, true);
        const Tensor variance = (centered * centered).mean(-1, true);
        const Tensor normalized = centered / (variance + eps).sqrt();
        const Tensor weight_f32 = weight.dtype() == DataType::Float32 ? weight : weight.to(DataType::Float32);
        const Tensor bias_f32 = bias.dtype() == DataType::Float32 ? bias : bias.to(DataType::Float32);
        const Tensor output = normalized.reshape(input.shape()) * weight_f32.reshape({1, int(channels), 1, 1}) +
                              bias_f32.reshape({1, int(channels), 1, 1});
        return input.dtype() == DataType::Float32 ? output : output.to(input.dtype());
    }

    Tensor deformable_attention(const Tensor& value, const Tensor& locations, const Tensor& weights,
                                const std::span<const std::pair<int, int>> spatial_shapes) {
        constexpr auto op = "deformable_attention";
        require_nn_tensor(value, op, "value");
        require_nn_tensor(locations, op, "locations");
        require_nn_tensor(weights, op, "weights");
        require_same_dtype_device(value, locations, op, "value", "locations");
        require_same_dtype_device(value, weights, op, "value", "weights");
        LFS_ASSERT_MSG(value.ndim() == 4 && locations.ndim() == 6 && weights.ndim() == 5,
                       "Deformable attention expects BSHD, BQHLP2 and BQHLP inputs");
        LFS_ASSERT_MSG(!spatial_shapes.empty() && spatial_shapes.size() <= 4,
                       "Deformable attention requires one to four spatial levels");
        std::vector<int> levels;
        size_t spatial = 0;
        for (size_t i = 0; i < spatial_shapes.size(); ++i) {
            const auto [height, width] = spatial_shapes[i];
            LFS_ASSERT_MSG(height > 0 && width > 0, "Invalid deformable spatial extent");
            const size_t count = size_t(height) * size_t(width);
            LFS_ASSERT_MSG(spatial <= value.size(1) && count <= value.size(1) - spatial,
                           "Deformable spatial levels exceed the value extent");
            LFS_ASSERT_MSG(spatial + count <= INT32_MAX, "Deformable spatial levels exceed integer indexing");
            levels.insert(levels.end(), {height, width, static_cast<int>(spatial)});
            spatial += count;
        }
        LFS_ASSERT_MSG(spatial == value.size(1) && locations.size(5) == 2 &&
                           locations.size(0) == value.size(0) && locations.size(2) == value.size(2) &&
                           locations.size(3) == spatial_shapes.size(),
                       "Deformable attention spatial or batch/head mismatch");
        for (size_t dim = 0; dim < 5; ++dim)
            LFS_ASSERT_MSG(weights.size(dim) == locations.size(dim) && weights.size(dim) > 0,
                           "Deformable attention sampling shape mismatch");
        LFS_ASSERT_MSG(value.size(3) > 0, "Deformable attention requires nonempty head channels");
        const GpuBackendScope scope(*gpu_backend_of(value));
        const auto v = value.to(DataType::Float32).contiguous(), xy = locations.to(DataType::Float32).contiguous();
        const auto a = weights.to(DataType::Float32).contiguous();
        auto output = empty_like_shape(v, {value.size(0), locations.size(1), value.size(2) * value.size(3)});
        const auto layout = Tensor::from_vector(levels, {levels.size()}, Device::GPU);
        sample_image("sampleAttention", output, {.spatial = uint32_t(spatial), .queries = uint32_t(locations.size(1)), .heads = uint32_t(value.size(2)), .channels = uint32_t(value.size(3)), .points = uint32_t(locations.size(4)), .levels = uint32_t(spatial_shapes.size())},
                     v, layout, &xy, &a);
        return output.to(value.dtype());
    }

    Tensor gemm(const Tensor& a, const Tensor& b, bool trans_a, bool trans_b, const Tensor* bias,
                Activation activation, const Tensor* residual, const Tensor* scale) {
        require_nn_tensor(a, "gemm", "a");
        require_nn_tensor(b, "gemm", "b");
        require_same_dtype_device(a, b, "gemm", "a", "b");
        LFS_ASSERT_MSG(a.ndim() >= 2 && b.ndim() >= 2, "gemm requires rank >= 2");

        const Tensor a_c0 = a.contiguous();
        const Tensor b_c = b.contiguous();
        Tensor a_t_store;
        const Tensor& a_c = trans_a ? (a_t_store = a_c0.transpose(-2, -1).contiguous()) : a_c0;

        const int m = static_cast<int>(a_c.size(a_c.ndim() - 2));
        const int ka = static_cast<int>(a_c.size(a_c.ndim() - 1));
        const int n = static_cast<int>(trans_b ? b_c.size(b_c.ndim() - 2) : b_c.size(b_c.ndim() - 1));
        const int kb = static_cast<int>(trans_b ? b_c.size(b_c.ndim() - 1) : b_c.size(b_c.ndim() - 2));
        LFS_ASSERT_MSG(ka == kb, std::format("gemm inner dimension mismatch (Ka={}, Kb={})", ka, kb));

        const std::size_t batch_a = leading_product(a_c.shape(), 2);
        const std::size_t batch_b = leading_product(b_c.shape(), 2);
        LFS_ASSERT_MSG(batch_b == batch_a || batch_b == 1,
                       std::format("gemm batch mismatch (a={}, b={})", batch_a, batch_b));
        const int batch = static_cast<int>(batch_a);

        std::vector<std::size_t> out_dims;
        for (std::size_t i = 0; i + 2 < a_c.ndim(); ++i) {
            out_dims.push_back(a_c.shape()[i]);
        }
        out_dims.push_back(static_cast<std::size_t>(m));
        out_dims.push_back(static_cast<std::size_t>(n));

        Tensor bias_store;
        const Tensor* bias_c = nullptr;
        if (bias != nullptr && bias->is_valid()) {
            require_nn_tensor(*bias, "gemm", "bias");
            require_same_dtype_device(a_c, *bias, "gemm", "a", "bias");
            LFS_ASSERT_MSG(bias->numel() == static_cast<std::size_t>(n),
                           "gemm bias must have N elements");
            bias_store = bias->contiguous();
            bias_c = &bias_store;
        }

        Tensor residual_store;
        const Tensor* residual_c = nullptr;
        if (residual != nullptr && residual->is_valid()) {
            require_nn_tensor(*residual, "gemm", "residual");
            require_same_dtype_device(a_c, *residual, "gemm", "a", "residual");
            LFS_ASSERT_MSG(residual->numel() == static_cast<std::size_t>(m) * static_cast<std::size_t>(n) *
                                                    batch_a,
                           "gemm residual must match the output");
            residual_store = residual->contiguous();
            residual_c = &residual_store;
        }

        Tensor scale_store;
        const Tensor* scale_c = nullptr;
        if (scale != nullptr && scale->is_valid()) {
            require_nn_tensor(*scale, "gemm", "scale");
            require_same_dtype_device(a_c, *scale, "gemm", "a", "scale");
            LFS_ASSERT_MSG(scale->numel() == static_cast<std::size_t>(n),
                           "gemm scale must have N elements");
            scale_store = scale->contiguous();
            scale_c = &scale_store;
        }

        if (runs_backend_kernels(a_c)) {
            return dedicated::linear(a_c, b_c, bias_c, scale_c, residual_c, TensorShape(out_dims), batch_a,
                                     static_cast<std::size_t>(m), static_cast<std::size_t>(n),
                                     static_cast<std::size_t>(ka), trans_b, batch_b != 1, activation);
        }
        if (runs_portable(a_c)) {
            return portable::gemm(a_c, b_c, trans_b, bias_c, activation, residual_c, scale_c);
        }
        auto out = empty_like_shape(a_c, TensorShape(out_dims));
        pin_operands({&a_c, &b_c});
        const cudaStream_t stream = prepare_inputs_for_stream({&a_c, &b_c}, out.stream());
        out.set_stream(stream);

        const long long stride_a = static_cast<long long>(m) * ka;
        const long long stride_b =
            batch_b == 1 ? 0 : (trans_b ? static_cast<long long>(n) * kb : static_cast<long long>(kb) * n);
        const long long stride_c = static_cast<long long>(m) * n;

        kernels::gemm(raw(a_c), raw(b_c), raw_mut(out), m, n, ka, stride_a, stride_b, stride_c,
                      batch, false, trans_b, bias_c ? raw(*bias_c) : nullptr,
                      static_cast<int>(activation), a_c.dtype(), stream, false,
                      residual_c ? raw(*residual_c) : nullptr, scale_c ? raw(*scale_c) : nullptr);
        return out;
    }

    Tensor linear(const Tensor& input, const Tensor& weight, const Tensor* bias,
                  Activation activation, const Tensor* residual) {
        require_nn_tensor(input, "linear", "input");
        require_nn_tensor(weight, "linear", "weight");
        require_same_dtype_device(input, weight, "linear", "input", "weight");
        LFS_ASSERT_MSG(weight.ndim() == 2, "linear weight must be [N, K]");
        LFS_ASSERT_MSG(input.ndim() >= 1, "linear input must have a feature dim");
        const std::size_t k = input.shape()[input.ndim() - 1];
        LFS_ASSERT_MSG(weight.shape()[1] == k, "linear inner dimension mismatch");
        const std::size_t n = weight.shape()[0];
        const std::size_t m = input.numel() / k;

        const Tensor in_c = input.contiguous();
        const Tensor w_c = weight.contiguous();
        auto in_2d = in_c.reshape(TensorShape{std::vector<std::size_t>{m, k}});

        Tensor bias_store;
        const Tensor* bias_c = nullptr;
        if (bias != nullptr && bias->is_valid()) {
            require_nn_tensor(*bias, "linear", "bias");
            require_same_dtype_device(in_c, *bias, "linear", "input", "bias");
            LFS_ASSERT_MSG(bias->numel() == n, "linear bias must have N elements");
            bias_store = bias->contiguous();
            bias_c = &bias_store;
        }

        Tensor residual_store;
        const Tensor* residual_c = nullptr;
        if (residual != nullptr && residual->is_valid()) {
            require_nn_tensor(*residual, "linear", "residual");
            require_same_dtype_device(in_c, *residual, "linear", "input", "residual");
            LFS_ASSERT_MSG(residual->numel() == m * n, "linear residual must match the output");
            residual_store = residual->contiguous();
            residual_c = &residual_store;
        }

        if (runs_backend_kernels(in_c)) {
            std::vector<std::size_t> shape;
            for (std::size_t i = 0; i < input.ndim(); ++i)
                shape.push_back(input.shape()[i]);
            shape.back() = n;
            return dedicated::linear(in_2d, w_c, bias_c, nullptr, residual_c, TensorShape(shape), 1, m, n, k, true,
                                     false, activation);
        }
        if (runs_portable(in_c)) {
            auto out = portable::gemm(in_2d, w_c, true, bias_c, activation, residual_c);
            std::vector<std::size_t> shape;
            for (std::size_t i = 0; i < input.ndim(); ++i)
                shape.push_back(input.shape()[i]);
            shape.back() = n;
            return out.reshape(TensorShape(shape));
        }
        std::vector<std::size_t> out_dims;
        for (std::size_t i = 0; i + 1 < input.ndim(); ++i) {
            out_dims.push_back(input.shape()[i]);
        }
        out_dims.push_back(n);
        auto out = empty_like_shape(in_c, TensorShape(out_dims));
        pin_operands({&in_2d, &w_c, residual_c});
        const cudaStream_t stream = prepare_inputs_for_stream({&in_2d, &w_c}, out.stream());
        out.set_stream(stream);
        kernels::gemm(raw(in_2d), raw(w_c), raw_mut(out), static_cast<int>(m), static_cast<int>(n),
                      static_cast<int>(k), static_cast<long long>(m) * static_cast<long long>(k),
                      static_cast<long long>(n) * static_cast<long long>(k),
                      static_cast<long long>(m) * static_cast<long long>(n), 1, false, true,
                      bias_c ? raw(*bias_c) : nullptr, static_cast<int>(activation), in_c.dtype(),
                      stream, false, residual_c ? raw(*residual_c) : nullptr);
        return out;
    }

    Tensor bmm(const Tensor& a, const Tensor& b, bool trans_a, bool trans_b, const Tensor* bias,
               Activation activation) {
        LFS_ASSERT_MSG(a.ndim() == 3 && (b.ndim() == 3 || b.ndim() == 2),
                       "bmm requires a [B,M,K] and b [B,K,N] or [K,N]");
        return gemm(a, b, trans_a, trans_b, bias, activation);
    }

    Tensor layer_norm(const Tensor& input, const Tensor& weight, const Tensor& bias, float eps) {
        require_nn_tensor(input, "layer_norm", "input");
        require_nn_tensor(weight, "layer_norm", "weight");
        require_nn_tensor(bias, "layer_norm", "bias");
        require_same_dtype_device(input, weight, "layer_norm", "input", "weight");
        require_same_dtype_device(input, bias, "layer_norm", "input", "bias");
        const int cols = static_cast<int>(input.shape()[input.ndim() - 1]);
        LFS_ASSERT_MSG(weight.numel() == static_cast<std::size_t>(cols) &&
                           bias.numel() == static_cast<std::size_t>(cols),
                       "layer_norm affine tensors must match the last dim");
        const Tensor in_c = input.contiguous();
        const Tensor w_c = weight.contiguous();
        const Tensor b_c = bias.contiguous();
        if (runs_backend_kernels(in_c)) {
            return dedicated::norm(in_c, w_c, &b_c, eps);
        }
        if (runs_portable(in_c)) {
            return portable::norm(in_c, w_c, &b_c, eps);
        }
        auto out = empty_like_shape(in_c, in_c.shape());
        pin_operands({&in_c, &w_c, &b_c});
        const cudaStream_t stream = prepare_inputs_for_stream({&in_c, &w_c, &b_c}, out.stream());
        out.set_stream(stream);
        const int rows = static_cast<int>(in_c.numel() / static_cast<std::size_t>(cols));
        kernels::layer_norm(raw(in_c), raw(w_c), raw(b_c), raw_mut(out), rows, cols, eps,
                            in_c.dtype(), stream);
        return out;
    }

    Tensor rms_norm(const Tensor& input, const Tensor& weight, float eps) {
        require_nn_tensor(input, "rms_norm", "input", true);
        require_nn_tensor(weight, "rms_norm", "weight", true);
        require_same_dtype_device(input, weight, "rms_norm", "input", "weight");
        LFS_ASSERT_MSG(input.ndim() > 0 && input.shape()[input.ndim() - 1] > 0,
                       "rms_norm requires a nonempty last dimension");
        const int cols = static_cast<int>(input.shape()[input.ndim() - 1]);
        LFS_ASSERT_MSG(weight.numel() == static_cast<std::size_t>(cols),
                       "rms_norm weight must match the last dim");
        LFS_ASSERT_MSG(std::isfinite(eps) && eps > 0.0f, "rms_norm epsilon must be finite and positive");
        const Tensor in_c = input.contiguous();
        const Tensor w_c = weight.contiguous().reshape(TensorShape{weight.numel()});
        if (runs_backend_kernels(in_c)) {
            return dedicated::norm(in_c, w_c, nullptr, eps);
        }
        if (runs_portable(in_c)) {
            return portable::norm(in_c, w_c, nullptr, eps);
        }
        auto out = empty_like_shape(in_c, in_c.shape());
        pin_operands({&in_c, &w_c});
        const cudaStream_t stream = prepare_inputs_for_stream({&in_c, &w_c}, out.stream());
        out.set_stream(stream);
        const int rows = static_cast<int>(in_c.numel() / static_cast<std::size_t>(cols));
        kernels::rms_norm(raw(in_c), raw(w_c), raw_mut(out), rows, cols, eps, in_c.dtype(), stream);
        return out;
    }

    Tensor softmax(const Tensor& input, const Tensor* mask) {
        require_nn_tensor(input, "softmax", "input", true);
        LFS_ASSERT_MSG(input.ndim() > 0 && input.shape()[input.ndim() - 1] > 0,
                       "softmax requires a nonempty last dimension");
        const Tensor in_c = input.contiguous();
        const int cols = static_cast<int>(in_c.shape()[in_c.ndim() - 1]);
        const int rows = static_cast<int>(in_c.numel() / static_cast<std::size_t>(cols));
        Tensor mask_s;
        const Tensor* mask_c = nullptr;
        long long msr = cols;
        long long msc = 1;
        if (mask != nullptr && mask->is_valid()) {
            require_nn_tensor(*mask, "softmax", "mask", true);
            require_same_dtype_device(in_c, *mask, "softmax", "input", "mask");
            LFS_ASSERT_MSG(mask->can_broadcast_to(in_c.shape()), "softmax mask must broadcast to input");
            mask_s = mask->broadcast_to(in_c.shape()).contiguous();
            mask_c = &mask_s;
        }
        if (runs_portable(in_c)) {
            return portable::softmax(in_c, mask_c);
        }
        auto out = empty_like_shape(in_c, in_c.shape());
        pin_operands({&in_c});
        const cudaStream_t stream = mask_c ? prepare_inputs_for_stream({&in_c, mask_c}, out.stream())
                                           : prepare_inputs_for_stream({&in_c}, out.stream());
        out.set_stream(stream);
        kernels::softmax(raw(in_c), mask_c ? raw(*mask_c) : nullptr, raw_mut(out), rows, cols, msr,
                         msc, mask_c != nullptr, in_c.dtype(), stream);
        return out;
    }

    Tensor attention(const Tensor& query, const Tensor& key, const Tensor& value,
                     const Tensor* mask, float scale, bool autocast_schedule) {
        require_nn_tensor(query, "attention", "query");
        require_nn_tensor(key, "attention", "key");
        require_nn_tensor(value, "attention", "value");
        require_same_dtype_device(query, key, "attention", "query", "key");
        require_same_dtype_device(query, value, "attention", "query", "value");
        LFS_ASSERT_MSG(query.ndim() == 4 && key.ndim() == 4 && value.ndim() == 4,
                       "attention expects [B, H, N, d]");
        const int b = static_cast<int>(query.shape()[0]);
        const int h = static_cast<int>(query.shape()[1]);
        const int n_q = static_cast<int>(query.shape()[2]);
        const int d = static_cast<int>(query.shape()[3]);
        const int n_k = static_cast<int>(key.shape()[2]);
        LFS_ASSERT_MSG(key.shape()[0] == static_cast<std::size_t>(b) &&
                           key.shape()[1] == static_cast<std::size_t>(h) &&
                           key.shape()[3] == static_cast<std::size_t>(d),
                       "attention key shape mismatch");
        LFS_ASSERT_MSG(value.shape()[0] == static_cast<std::size_t>(b) &&
                           value.shape()[1] == static_cast<std::size_t>(h) &&
                           value.shape()[2] == static_cast<std::size_t>(n_k) &&
                           value.shape()[3] == static_cast<std::size_t>(d),
                       "attention value shape mismatch");
        const float used_scale = scale > 0.0f ? scale : 1.0f / std::sqrt(static_cast<float>(d));

#if LFS_HAS_CUDA
        const bool flash_d256 =
            d == 256 && query.dtype() == DataType::Float16 && !(mask && mask->is_valid());
        if (d > 128 && !flash_d256 && !runs_portable(query)) {
            // Wide memory attention uses bounded query tiles: the full video score matrix is several hundred MiB, while
            // tiles of a few query rows leave a GEMM with a handful of blocks reducing over every key.
            constexpr size_t kScoreTileBytes = size_t(256) << 20;
            const size_t score_row_bytes = size_t(b) * h * size_t(n_k) * dtype_size(query.dtype());
            const int max_rows = std::max(128, int(std::min<size_t>(size_t(n_q), kScoreTileBytes / score_row_bytes)) / 128 * 128);
            // Equal tiles: a short remainder tile, or one just above a full wave of blocks, idles most SMs while the
            // value GEMM reduces over every key.
            const int tiles = (n_q + max_rows - 1) / max_rows;
            const int tile_rows = ((n_q + tiles - 1) / tiles + 63) / 64 * 64;
            auto output = empty_like_shape(query, query.shape());
            struct RestoreArena {
                ActivationArena* previous = ActivationArena::current();
                ~RestoreArena() { ActivationArena::bind(previous); }
            } restore_arena;
            ActivationArena::bind(nullptr);
            if (mask && mask->is_valid()) {
                require_nn_tensor(*mask, "attention", "mask");
                require_same_dtype_device(query, *mask, "attention", "query", "mask");
                LFS_ASSERT_MSG(mask->ndim() == 2 || mask->ndim() == 4, "Attention mask must be rank two or four");
            }
            const auto keys = key.contiguous().reshape(TensorShape{std::vector<size_t>{size_t(b * h), size_t(n_k), size_t(d)}});
            const auto values = value.contiguous().reshape(TensorShape{std::vector<size_t>{size_t(b * h), size_t(n_k), size_t(d)}});
            for (int first = 0; first < n_q; first += tile_rows) {
                const int count = std::min(tile_rows, n_q - first);
                const auto queries = query.slice(2, first, first + count).contiguous().reshape(TensorShape{std::vector<size_t>{size_t(b * h), size_t(count), size_t(d)}});
                const auto scaled_queries =
                    queries.dtype() == DataType::Float32
                        ? queries.mul(used_scale)
                        : queries.to(DataType::Float32).mul(used_scale).to(query.dtype());
                const auto scores = bmm(scaled_queries, keys, false, true);
                Tensor score_mask;
                if (mask && mask->is_valid()) {
                    const auto expanded = mask->expand(TensorShape{std::vector<size_t>{size_t(b), size_t(h), size_t(n_q), size_t(n_k)}});
                    score_mask = expanded.slice(2, first, first + count).contiguous().reshape(scores.shape());
                }
                const auto tile = bmm(softmax(scores, score_mask.is_valid() ? &score_mask : nullptr), values);
                pin_operands({&tile});
                output.set_stream(prepare_inputs_for_stream({&tile}, output.stream()));
                const size_t row_bytes = size_t(count) * d * dtype_size(query.dtype());
                LFS_CUDA_CHECK(cudaMemcpy2DAsync(
                    static_cast<char*>(output.data_ptr()) + size_t(first) * d * dtype_size(query.dtype()),
                    size_t(n_q) * d * dtype_size(query.dtype()), tile.data_ptr(), row_bytes,
                    row_bytes, size_t(b * h), cudaMemcpyDeviceToDevice, output.stream()));
            }
            return output;
        }
#endif

        Tensor m_s;
        const Tensor q_c = query.contiguous();
        const Tensor k_c = key.contiguous();
        const Tensor v_c = value.contiguous();
        const Tensor* m_c = nullptr;
        long long sb = 0, sh = 0, sq = 0, sk = 0;
        if (mask != nullptr && mask->is_valid()) {
            require_nn_tensor(*mask, "attention", "mask");
            require_same_dtype_device(q_c, *mask, "attention", "query", "mask");
            m_s = mask->contiguous();
            m_c = &m_s;
            const auto& ms = m_c->shape();
            if (m_c->ndim() == 2) {
                sq = ms[1] == 1 ? 0 : static_cast<long long>(ms[1]);
                sk = ms[1] == 1 ? 0 : 1;
            } else if (m_c->ndim() == 4) {
                const long long nk = static_cast<long long>(ms[3]);
                const long long nq = static_cast<long long>(ms[2]);
                const long long hh = static_cast<long long>(ms[1]);
                sb = ms[0] == 1 ? 0 : hh * nq * nk;
                sh = ms[1] == 1 ? 0 : nq * nk;
                sq = ms[2] == 1 ? 0 : nk;
                sk = ms[3] == 1 ? 0 : 1;
            } else {
                LFS_ASSERT_MSG(false, "attention mask must be rank 2 or 4");
            }
        }

        // Dedicated attention kernels cover head dims up to 128; the portable composition takes any.
        if (d <= 128 && runs_backend_kernels(q_c)) {
            return dedicated::attention(q_c, k_c, v_c, m_c, used_scale, {sb, sh, sq, sk});
        }
        if (runs_portable(q_c)) {
            return portable::attention(q_c, k_c, v_c, m_c, used_scale);
        }
        auto out = empty_like_shape(q_c, q_c.shape());
        pin_operands({&q_c, &k_c, &v_c});
        const cudaStream_t stream = prepare_inputs_for_stream({&q_c, &k_c, &v_c}, out.stream());
        out.set_stream(stream);
        kernels::attention(raw(q_c), raw(k_c), raw(v_c), m_c ? raw(*m_c) : nullptr, raw_mut(out), b,
                           h, n_q, n_k, d, used_scale, sb, sh, sq, sk, m_c != nullptr, q_c.dtype(),
                           stream, autocast_schedule);
        return out;
    }

    Tensor window_partition(const Tensor& input, int window_size) {
        require_nn_tensor(input, "window_partition", "input", true);
        LFS_ASSERT_MSG(input.ndim() == 4, "window_partition expects [B, H, N, d]");
        LFS_ASSERT_MSG(window_size > 0, "window_size must be positive");
        const Tensor in_c = input.contiguous();
        const int b = static_cast<int>(in_c.shape()[0]);
        const int h = static_cast<int>(in_c.shape()[1]);
        const int n = static_cast<int>(in_c.shape()[2]);
        const int d = static_cast<int>(in_c.shape()[3]);
        const int n_win = (n + window_size - 1) / window_size;
        const int pad = n_win * window_size - n;
        Tensor seq = in_c;
        if (pad > 0) {
            auto z = Tensor::empty_like(in_c,
                                        TensorShape{std::vector<std::size_t>{static_cast<std::size_t>(b),
                                                                             static_cast<std::size_t>(h),
                                                                             static_cast<std::size_t>(pad),
                                                                             static_cast<std::size_t>(d)}},
                                        in_c.dtype());
            z.set_stream(in_c.stream());
            z.zero_();
            seq = Tensor::cat({in_c, z}, 2);
        }
        auto viewed = seq.reshape(TensorShape{std::vector<std::size_t>{
            static_cast<std::size_t>(b), static_cast<std::size_t>(h),
            static_cast<std::size_t>(n_win), static_cast<std::size_t>(window_size),
            static_cast<std::size_t>(d)}});
        return viewed.permute({0, 2, 1, 3, 4})
            .contiguous()
            .reshape(TensorShape{std::vector<std::size_t>{
                static_cast<std::size_t>(b * n_win), static_cast<std::size_t>(h),
                static_cast<std::size_t>(window_size), static_cast<std::size_t>(d)}});
    }

    Tensor window_unpartition(const Tensor& windows, int window_size, int original_n) {
        require_nn_tensor(windows, "window_unpartition", "windows", true);
        LFS_ASSERT_MSG(windows.ndim() == 4, "window_unpartition expects [B*n_win, H, W, d]");
        LFS_ASSERT_MSG(window_size > 0 && original_n >= 0, "window_unpartition sizes invalid");
        LFS_ASSERT_MSG(windows.shape()[2] == static_cast<size_t>(window_size), "window_unpartition window dimension mismatch");
        const Tensor w_c = windows.contiguous();
        const int n_win = (original_n + window_size - 1) / window_size;
        LFS_ASSERT_MSG(n_win > 0 && w_c.shape()[0] % static_cast<std::size_t>(n_win) == 0,
                       "window_unpartition batch is not divisible by n_windows");
        const int b = static_cast<int>(w_c.shape()[0] / static_cast<std::size_t>(n_win));
        const int h = static_cast<int>(w_c.shape()[1]);
        const int d = static_cast<int>(w_c.shape()[3]);
        auto viewed = w_c.reshape(TensorShape{std::vector<std::size_t>{
            static_cast<std::size_t>(b), static_cast<std::size_t>(n_win),
            static_cast<std::size_t>(h), static_cast<std::size_t>(window_size),
            static_cast<std::size_t>(d)}});
        auto folded = viewed.permute({0, 2, 1, 3, 4})
                          .contiguous()
                          .reshape(TensorShape{std::vector<std::size_t>{
                              static_cast<std::size_t>(b), static_cast<std::size_t>(h),
                              static_cast<std::size_t>(n_win * window_size),
                              static_cast<std::size_t>(d)}});
        if (original_n == n_win * window_size) {
            return folded;
        }
        return folded.slice(2, 0, static_cast<std::size_t>(original_n)).contiguous();
    }

    Window2d window_partition_2d(const Tensor& input, int window_size) {
        require_nn_tensor(input, "window_partition_2d", "input");
        LFS_ASSERT_MSG(input.ndim() == 4, "window_partition_2d expects [B, H, W, C]");
        LFS_ASSERT_MSG(window_size > 0, "window_size must be positive");
        const Tensor in_c = input.contiguous();
        const int b = static_cast<int>(in_c.shape()[0]);
        const int h = static_cast<int>(in_c.shape()[1]);
        const int w = static_cast<int>(in_c.shape()[2]);
        const int c = static_cast<int>(in_c.shape()[3]);
        const int pad_h = (window_size - h % window_size) % window_size;
        const int pad_w = (window_size - w % window_size) % window_size;
        const int n_h = (h + pad_h) / window_size;
        const int n_w = (w + pad_w) / window_size;
        if (runs_portable(in_c)) {
            return Window2d{portable::window_partition(in_c, window_size), pad_h, pad_w};
        }
        auto out = empty_like_shape(
            in_c, TensorShape{std::vector<std::size_t>{
                      static_cast<std::size_t>(b) * static_cast<std::size_t>(n_h) *
                          static_cast<std::size_t>(n_w),
                      static_cast<std::size_t>(window_size), static_cast<std::size_t>(window_size),
                      static_cast<std::size_t>(c)}});
        pin_operands({&in_c});
        const cudaStream_t stream = prepare_inputs_for_stream({&in_c}, out.stream());
        out.set_stream(stream);
        kernels::window_partition_2d(raw(in_c), raw_mut(out), b, h, w, c, window_size, n_h, n_w,
                                     in_c.dtype(), stream);
        return Window2d{std::move(out), pad_h, pad_w};
    }

    Tensor window_unpartition_2d(const Tensor& windows, int window_size, int pad_h, int pad_w,
                                 int orig_h, int orig_w) {
        require_nn_tensor(windows, "window_unpartition_2d", "windows");
        LFS_ASSERT_MSG(windows.ndim() == 4, "window_unpartition_2d expects [B*nwin, ws, ws, C]");
        LFS_ASSERT_MSG(window_size > 0 && orig_h > 0 && orig_w > 0, "window_unpartition_2d sizes invalid");
        LFS_ASSERT_MSG(pad_h >= 0 && pad_w >= 0, "window_unpartition_2d pad must be non-negative");
        const Tensor w_c = windows.contiguous();
        const int hp = orig_h + pad_h;
        const int wp = orig_w + pad_w;
        LFS_ASSERT_MSG(hp % window_size == 0 && wp % window_size == 0,
                       "window_unpartition_2d padded size is not divisible by window");
        const int n_h = hp / window_size;
        const int n_w = wp / window_size;
        const int nwin = n_h * n_w;
        LFS_ASSERT_MSG(nwin > 0 && w_c.shape()[0] % static_cast<std::size_t>(nwin) == 0,
                       "window_unpartition_2d batch is not divisible by n_windows");
        LFS_ASSERT_MSG(static_cast<int>(w_c.shape()[1]) == window_size &&
                           static_cast<int>(w_c.shape()[2]) == window_size,
                       "window_unpartition_2d window spatial mismatch");
        const int b = static_cast<int>(w_c.shape()[0] / static_cast<std::size_t>(nwin));
        const int c = static_cast<int>(w_c.shape()[3]);
        if (runs_portable(w_c)) {
            return portable::window_unpartition(w_c, window_size, orig_h, orig_w);
        }
        auto out = empty_like_shape(
            w_c, TensorShape{std::vector<std::size_t>{
                     static_cast<std::size_t>(b), static_cast<std::size_t>(orig_h),
                     static_cast<std::size_t>(orig_w), static_cast<std::size_t>(c)}});
        pin_operands({&w_c});
        const cudaStream_t stream = prepare_inputs_for_stream({&w_c}, out.stream());
        out.set_stream(stream);
        kernels::window_unpartition_2d(raw(w_c), raw_mut(out), b, orig_h, orig_w, c, window_size, n_h,
                                       n_w, w_c.dtype(), stream);
        return out;
    }

    std::pair<int, int> conv2d_output_hw(int height, int width, int kernel_h, int kernel_w,
                                         const Conv2dParams& params) {
        return {conv_out_dim(height, kernel_h, params.stride_h, params.pad_h, params.dilation_h),
                conv_out_dim(width, kernel_w, params.stride_w, params.pad_w, params.dilation_w)};
    }

    std::pair<int, int> conv_transpose2d_output_hw(int height, int width, int kernel_h, int kernel_w,
                                                   const Conv2dParams& params) {
        return {conv_transpose_out_dim(height, kernel_h, params.stride_h, params.pad_h,
                                       params.dilation_h, params.output_pad_h),
                conv_transpose_out_dim(width, kernel_w, params.stride_w, params.pad_w,
                                       params.dilation_w, params.output_pad_w)};
    }

    std::size_t conv2d_workspace_bytes(const TensorShape& input_shape, const TensorShape& weight_shape,
                                       const Conv2dParams& params, DataType dtype) {
        if (TensorExecutionTarget::current().backend() != GpuBackend::CUDA)
            return 0;
        LFS_ASSERT_MSG(input_shape.rank() == 4 && weight_shape.rank() == 4,
                       "conv2d workspace expects 4D input and weight");
        const int kh = static_cast<int>(weight_shape[2]);
        const int kw = static_cast<int>(weight_shape[3]);
        const bool pointwise = kh == 1 && kw == 1 && params.groups == 1 && params.stride_h == 1 &&
                               params.stride_w == 1 && params.pad_h == 0 && params.pad_w == 0 &&
                               params.dilation_h == 1 && params.dilation_w == 1;
        const bool implicit_3x3 = kh == 3 && kw == 3 && params.groups == 1 && params.stride_h == 1 &&
                                  params.stride_w == 1 && params.dilation_h == 1 &&
                                  params.dilation_w == 1 && params.pad_h == 1 && params.pad_w == 1 &&
                                  (dtype == DataType::Float16 || dtype == DataType::Float32);
        if (pointwise) {
            return 0;
        }
        if (params.groups == static_cast<int>(input_shape[1]) &&
            static_cast<int>(weight_shape[0]) == static_cast<int>(input_shape[1]) &&
            params.activation == Activation::None) {
            return 0;
        }
        if (implicit_3x3) {
            return kernels::conv2d_weight_scratch_bytes(static_cast<int>(weight_shape[0]),
                                                        static_cast<int>(weight_shape[1]), dtype);
        }
        const auto hw = conv2d_output_hw(static_cast<int>(input_shape[2]),
                                         static_cast<int>(input_shape[3]), kh, kw, params);
        const std::size_t cin_g = weight_shape[1];
        const std::size_t k = cin_g * weight_shape[2] * weight_shape[3];
        const std::size_t m = input_shape[0] * static_cast<std::size_t>(hw.first) *
                              static_cast<std::size_t>(hw.second);
        return m * k * dtype_size(dtype);
    }

    std::size_t conv_transpose2d_workspace_bytes(const TensorShape& input_shape,
                                                 const TensorShape& weight_shape,
                                                 const Conv2dParams& params, DataType dtype) {
        if (TensorExecutionTarget::current().backend() != GpuBackend::CUDA)
            return 0;
        LFS_ASSERT_MSG(input_shape.rank() == 4 && weight_shape.rank() == 4,
                       "conv_transpose2d workspace expects 4D input and weight");
        const int kh = static_cast<int>(weight_shape[2]);
        const int kw = static_cast<int>(weight_shape[3]);
        const bool scatter_s2 =
            kh == 2 && kw == 2 && params.stride_h == 2 && params.stride_w == 2 && params.pad_h == 0 &&
            params.pad_w == 0 && params.dilation_h == 1 && params.dilation_w == 1 &&
            params.groups == 1 && params.output_pad_h == 0 && params.output_pad_w == 0 &&
            dtype == DataType::Float16;
        if (scatter_s2) {
            return 0;
        }
        const std::size_t cout_g = weight_shape[1];
        const std::size_t k = cout_g * weight_shape[2] * weight_shape[3];
        const std::size_t m = input_shape[0] * input_shape[2] * input_shape[3];
        return m * k * dtype_size(dtype);
    }

    Tensor conv2d(const Tensor& input, const Tensor& weight, const Tensor* bias,
                  const Conv2dParams& params, Tensor* workspace, const Tensor* weight_taps) {
        require_nn_tensor(input, "conv2d", "input");
        require_nn_tensor(weight, "conv2d", "weight");
        require_same_dtype_device(input, weight, "conv2d", "input", "weight");
        LFS_ASSERT_MSG(input.ndim() == 4 && weight.ndim() == 4, "conv2d expects NCHW and OIHW");
        LFS_ASSERT_MSG(params.groups > 0, "conv2d groups must be positive");
        const int n = static_cast<int>(input.shape()[0]);
        const int cin = static_cast<int>(input.shape()[1]);
        const int h = static_cast<int>(input.shape()[2]);
        const int w = static_cast<int>(input.shape()[3]);
        const int cout = static_cast<int>(weight.shape()[0]);
        const int cin_g = static_cast<int>(weight.shape()[1]);
        const int kh = static_cast<int>(weight.shape()[2]);
        const int kw = static_cast<int>(weight.shape()[3]);
        LFS_ASSERT_MSG(cin == cin_g * params.groups && cout % params.groups == 0,
                       "conv2d channel/groups mismatch");
        const auto hw = conv2d_output_hw(h, w, kh, kw, params);
        LFS_ASSERT_MSG(hw.first > 0 && hw.second > 0, "conv2d produced a non-positive output size");
        const int out_h = hw.first;
        const int out_w = hw.second;
        const int cout_g = cout / params.groups;
        const bool pointwise = kh == 1 && kw == 1 && params.groups == 1 && params.stride_h == 1 &&
                               params.stride_w == 1 && params.pad_h == 0 && params.pad_w == 0 &&
                               params.dilation_h == 1 && params.dilation_w == 1;
        const bool implicit_3x3 = kh == 3 && kw == 3 && params.groups == 1 && params.stride_h == 1 &&
                                  params.stride_w == 1 && params.dilation_h == 1 &&
                                  params.dilation_w == 1 && params.pad_h == 1 && params.pad_w == 1 &&
                                  (input.dtype() == DataType::Float16 || input.dtype() == DataType::Float32);

        Tensor b_s;
        const Tensor in_c = input.contiguous();
        const Tensor w_c = weight.contiguous();
        if (weight_taps != nullptr && weight_taps->is_valid()) {
            require_nn_tensor(*weight_taps, "conv2d", "weight_taps");
            require_same_dtype_device(in_c, *weight_taps, "conv2d", "input", "weight_taps");
            LFS_ASSERT_MSG(implicit_3x3 && weight_taps->shape() ==
                                               TensorShape(std::vector<std::size_t>{9u,
                                                                                    static_cast<std::size_t>(cout),
                                                                                    static_cast<std::size_t>(cin)}),
                           "conv2d weight_taps must be [9,C_out,C_in] for 3x3 convolution");
        }
        const Tensor* b_c = nullptr;
        if (bias != nullptr && bias->is_valid()) {
            require_nn_tensor(*bias, "conv2d", "bias");
            require_same_dtype_device(in_c, *bias, "conv2d", "input", "bias");
            LFS_ASSERT_MSG(bias->numel() == static_cast<std::size_t>(cout),
                           "conv2d bias must have C_out elements");
            b_s = bias->contiguous();
            b_c = &b_s;
        }

        if (runs_backend_kernels(in_c)) {
            return dedicated::conv2d(in_c, w_c, b_c, params, out_h, out_w, false);
        }
        if (runs_portable(in_c)) {
            return portable::conv(in_c, w_c, b_c, params);
        }
        pin_operands({&in_c, &w_c, b_c, weight_taps});

        if (pointwise) {
            auto nchw = empty_like_shape(
                in_c, TensorShape{std::vector<std::size_t>{static_cast<std::size_t>(n),
                                                           static_cast<std::size_t>(cout),
                                                           static_cast<std::size_t>(out_h),
                                                           static_cast<std::size_t>(out_w)}});
            const cudaStream_t stream = prepare_inputs_for_stream({&in_c, &w_c}, nchw.stream());
            nchw.set_stream(stream);
            const int hw_n = out_h * out_w;
            // Y^T = X^T @ W^T, NT GEMM, bias along Cout, store NCHW (trans_c).
            // X is [N, Cin, HW], W is [Cout, Cin]. Same K-loop as im2col+NT.
            kernels::gemm(raw(in_c), raw(w_c), raw_mut(nchw), hw_n, cout, cin,
                          static_cast<long long>(cin) * hw_n, 0,
                          static_cast<long long>(cout) * hw_n, n, true, true,
                          b_c ? raw(*b_c) : nullptr, static_cast<int>(params.activation),
                          in_c.dtype(), stream, true);
            return nchw;
        }

        if (implicit_3x3) {
            auto nchw = empty_like_shape(
                in_c, TensorShape{std::vector<std::size_t>{static_cast<std::size_t>(n),
                                                           static_cast<std::size_t>(cout),
                                                           static_cast<std::size_t>(out_h),
                                                           static_cast<std::size_t>(out_w)}});
            const cudaStream_t stream = prepare_inputs_for_stream({&in_c, &w_c}, nchw.stream());
            if (b_c)
                b_c->sync_to_stream(stream);
            if (weight_taps)
                weight_taps->sync_to_stream(stream);
            nchw.set_stream(stream);
            const std::size_t scratch_bytes =
                weight_taps != nullptr
                    ? 0
                    : kernels::conv2d_weight_scratch_bytes(cout, cin, in_c.dtype());
            Tensor scratch;
            if (scratch_bytes > 0) {
                scratch = ensure_workspace(workspace, scratch_bytes, in_c, "conv2d");
                scratch.set_stream(stream);
            }
            kernels::conv2d_implicit(raw(in_c), raw(w_c),
                                     weight_taps ? raw(*weight_taps) : nullptr,
                                     b_c ? raw(*b_c) : nullptr,
                                     raw_mut(nchw), scratch_bytes > 0 ? raw_mut(scratch) : nullptr,
                                     n, cin, h, w, cout, kh, kw, out_h, out_w, params.stride_h,
                                     params.stride_w,
                                     params.pad_h, params.pad_w, params.dilation_h,
                                     params.dilation_w, static_cast<int>(params.pad_mode),
                                     static_cast<int>(params.activation), in_c.dtype(), stream);
            return nchw;
        }
        LFS_ASSERT_MSG(params.activation == Activation::None,
                       "conv2d fused activation is only supported on the pointwise and 3x3 paths");
        if (params.groups == cin && cout == cin) {
            auto nchw = empty_like_shape(
                in_c, TensorShape{std::vector<std::size_t>{static_cast<std::size_t>(n),
                                                           static_cast<std::size_t>(cout),
                                                           static_cast<std::size_t>(out_h),
                                                           static_cast<std::size_t>(out_w)}});
            const cudaStream_t stream = prepare_inputs_for_stream({&in_c, &w_c}, nchw.stream());
            if (b_c)
                b_c->sync_to_stream(stream);
            nchw.set_stream(stream);
            kernels::depthwise_conv2d(raw(in_c), raw(w_c), b_c ? raw(*b_c) : nullptr,
                                      raw_mut(nchw), n, cin, h, w, kh, kw, out_h, out_w, params.stride_h,
                                      params.stride_w, params.pad_h, params.pad_w, params.dilation_h,
                                      params.dilation_w, static_cast<int>(params.pad_mode), in_c.dtype(), stream);
            return nchw;
        }
        const std::size_t bytes = conv2d_workspace_bytes(in_c.shape(), w_c.shape(), params, in_c.dtype());
        Tensor scratch = ensure_workspace(workspace, bytes, in_c, "conv2d");
        auto nhwc = empty_like_shape(
            in_c, TensorShape{std::vector<std::size_t>{static_cast<std::size_t>(n),
                                                       static_cast<std::size_t>(out_h),
                                                       static_cast<std::size_t>(out_w),
                                                       static_cast<std::size_t>(cout)}});
        const cudaStream_t stream = prepare_inputs_for_stream({&in_c, &w_c}, nhwc.stream());
        nhwc.set_stream(stream);
        scratch.set_stream(stream);

        const int m = n * out_h * out_w;
        const int kdim = cin_g * kh * kw;
        const std::size_t elem = dtype_size(in_c.dtype());
        for (int g = 0; g < params.groups; ++g) {
            kernels::im2col(raw(in_c), raw_mut(scratch), n, cin, h, w, kh, kw, out_h, out_w,
                            params.stride_h, params.stride_w, params.pad_h, params.pad_w,
                            params.dilation_h, params.dilation_w, g * cin_g, cin_g,
                            static_cast<int>(params.pad_mode), in_c.dtype(), stream);
            const char* w_base = static_cast<const char*>(raw(w_c)) +
                                 static_cast<std::size_t>(g * cout_g) * static_cast<std::size_t>(kdim) *
                                     elem;
            if (params.groups == 1) {
                kernels::gemm(raw(scratch), w_base, raw_mut(nhwc), m, cout, kdim,
                              static_cast<long long>(m) * kdim, static_cast<long long>(cout) * kdim,
                              static_cast<long long>(m) * cout, 1, false, true, nullptr, 0,
                              in_c.dtype(), stream);
            } else {
                auto group_out = empty_like_shape(
                    in_c, TensorShape{std::vector<std::size_t>{static_cast<std::size_t>(m),
                                                               static_cast<std::size_t>(cout_g)}});
                group_out.set_stream(stream);
                kernels::gemm(raw(scratch), w_base, raw_mut(group_out), m, cout_g, kdim,
                              static_cast<long long>(m) * kdim,
                              static_cast<long long>(cout_g) * kdim,
                              static_cast<long long>(m) * cout_g, 1, false, true, nullptr, 0,
                              in_c.dtype(), stream);
#if LFS_HAS_CUDA
                LFS_CUDA_CHECK(cudaMemcpy2DAsync(
                    static_cast<char*>(raw_mut(nhwc)) + static_cast<std::size_t>(g * cout_g) * elem,
                    static_cast<std::size_t>(cout) * elem, raw(group_out),
                    static_cast<std::size_t>(cout_g) * elem, static_cast<std::size_t>(cout_g) * elem,
                    static_cast<std::size_t>(m), cudaMemcpyDeviceToDevice, stream));
#else
                throw std::runtime_error("CUDA grouped convolution is unavailable in this build");
#endif
            }
        }

        Tensor nchw;
        pack_nhwc_to_nchw(nhwc, nchw);
        if (b_c) {
            kernels::channel_bias(raw_mut(nchw), raw(*b_c), n, cout, out_h * out_w, nchw.dtype(),
                                  stream);
        }
        return nchw;
    }

    Tensor conv_transpose2d(const Tensor& input, const Tensor& weight, const Tensor* bias,
                            const Conv2dParams& params, Tensor* workspace) {
        require_nn_tensor(input, "conv_transpose2d", "input");
        require_nn_tensor(weight, "conv_transpose2d", "weight");
        require_same_dtype_device(input, weight, "conv_transpose2d", "input", "weight");
        LFS_ASSERT_MSG(input.ndim() == 4 && weight.ndim() == 4, "conv_transpose2d expects 4D tensors");
        const int n = static_cast<int>(input.shape()[0]);
        const int cin = static_cast<int>(input.shape()[1]);
        const int hin = static_cast<int>(input.shape()[2]);
        const int win = static_cast<int>(input.shape()[3]);
        const int cin_w = static_cast<int>(weight.shape()[0]);
        const int cout_g = static_cast<int>(weight.shape()[1]);
        const int kh = static_cast<int>(weight.shape()[2]);
        const int kw = static_cast<int>(weight.shape()[3]);
        LFS_ASSERT_MSG(cin == cin_w, "conv_transpose2d input channels must match weight");
        LFS_ASSERT_MSG(cin % params.groups == 0, "conv_transpose2d groups must divide C_in");
        const int cin_g = cin / params.groups;
        const int cout = cout_g * params.groups;
        const auto hw = conv_transpose2d_output_hw(hin, win, kh, kw, params);
        const int out_h = hw.first;
        const int out_w = hw.second;

        Tensor b_s;
        const Tensor in_c = input.contiguous();
        const Tensor w_c = weight.contiguous();
        const Tensor* b_c = nullptr;
        if (bias != nullptr && bias->is_valid()) {
            require_nn_tensor(*bias, "conv_transpose2d", "bias");
            b_s = bias->contiguous();
            b_c = &b_s;
        }

        if (runs_backend_kernels(in_c)) {
            if (b_c && b_c->dtype() != in_c.dtype()) {
                b_s = b_c->to(in_c.dtype());
                b_c = &b_s;
            }
            return dedicated::conv2d(in_c, w_c, b_c, params, out_h, out_w, true);
        }
        if (runs_portable(in_c)) {
            return portable::conv(in_c, w_c, b_c, params, true);
        }
        const bool scatter_s2 =
            kh == 2 && kw == 2 && params.stride_h == 2 && params.stride_w == 2 && params.pad_h == 0 &&
            params.pad_w == 0 && params.dilation_h == 1 && params.dilation_w == 1 &&
            params.groups == 1 && params.output_pad_h == 0 && params.output_pad_w == 0 &&
            in_c.dtype() == DataType::Float16;
        if (scatter_s2) {
            auto out = empty_like_shape(
                in_c, TensorShape{std::vector<std::size_t>{static_cast<std::size_t>(n),
                                                           static_cast<std::size_t>(cout),
                                                           static_cast<std::size_t>(out_h),
                                                           static_cast<std::size_t>(out_w)}});
            pin_operands({&in_c, &w_c});
            const cudaStream_t stream = prepare_inputs_for_stream({&in_c, &w_c}, out.stream());
            out.set_stream(stream);
            auto in_g = in_c.permute({0, 2, 3, 1})
                            .contiguous()
                            .reshape(TensorShape{std::vector<std::size_t>{
                                static_cast<std::size_t>(n) * static_cast<std::size_t>(hin) *
                                    static_cast<std::size_t>(win),
                                static_cast<std::size_t>(cin)}});
            auto w_g = w_c.reshape(TensorShape{std::vector<std::size_t>{
                static_cast<std::size_t>(cin), static_cast<std::size_t>(cout) * 4}});
            in_g.set_stream(stream);
            w_g.set_stream(stream);
            const int m = n * hin * win;
            const int kcol = cout * 4;
            kernels::gemm(raw(in_g), raw(w_g), raw_mut(out), m, kcol, cin,
                          static_cast<long long>(m) * cin, static_cast<long long>(cin) * kcol,
                          static_cast<long long>(n) * cout * out_h * out_w, 1, false, false,
                          b_c ? raw(*b_c) : nullptr, 0, in_c.dtype(), stream, false, nullptr,
                          nullptr, hin, win);
            return out;
        }

        const std::size_t bytes =
            conv_transpose2d_workspace_bytes(in_c.shape(), w_c.shape(), params, in_c.dtype());
        Tensor scratch = ensure_workspace(workspace, bytes, in_c, "conv_transpose2d");
        auto out = Tensor::zeros(
            TensorShape{std::vector<std::size_t>{static_cast<std::size_t>(n),
                                                 static_cast<std::size_t>(cout),
                                                 static_cast<std::size_t>(out_h),
                                                 static_cast<std::size_t>(out_w)}},
            in_c.device(), in_c.dtype());
        pin_operands({&in_c, &w_c});
        const cudaStream_t stream = prepare_inputs_for_stream({&in_c, &w_c}, out.stream());
        out.set_stream(stream);
        scratch.set_stream(stream);

        const int m = n * hin * win;
        const int kcol = cout_g * kh * kw;
        for (int g = 0; g < params.groups; ++g) {
            auto in_slice = params.groups == 1
                                ? in_c
                                : in_c.slice(1, static_cast<std::size_t>(g * cin_g),
                                             static_cast<std::size_t>((g + 1) * cin_g))
                                      .contiguous();
            auto in_g = in_slice.permute({0, 2, 3, 1})
                            .contiguous()
                            .reshape(TensorShape{std::vector<std::size_t>{
                                static_cast<std::size_t>(m), static_cast<std::size_t>(cin_g)}});
            auto w_slice = params.groups == 1
                               ? w_c
                               : w_c.slice(0, static_cast<std::size_t>(g * cin_g),
                                           static_cast<std::size_t>((g + 1) * cin_g))
                                     .contiguous();
            auto w_g = w_slice.reshape(TensorShape{std::vector<std::size_t>{
                static_cast<std::size_t>(cin_g), static_cast<std::size_t>(kcol)}});
            kernels::gemm(raw(in_g), raw(w_g), raw_mut(scratch), m, kcol, cin_g,
                          static_cast<long long>(m) * cin_g, static_cast<long long>(cin_g) * kcol,
                          static_cast<long long>(m) * kcol, 1, false, false, nullptr, 0,
                          in_c.dtype(), stream);
            kernels::col2im(raw(scratch), raw_mut(out), n, cout, out_h, out_w, kh, kw, hin, win,
                            params.stride_h, params.stride_w, params.pad_h, params.pad_w,
                            params.dilation_h, params.dilation_w, g * cout_g, cout_g, in_c.dtype(),
                            stream);
        }
        if (b_c) {
            kernels::channel_bias(raw_mut(out), raw(*b_c), n, cout, out_h * out_w, out.dtype(),
                                  stream);
        }
        return out;
    }

    Tensor resize2d(const Tensor& input, int out_h, int out_w, ResizeMode mode,
                    CoordTransform coord) {
        require_nn_tensor(input, "resize2d", "input");
        LFS_ASSERT_MSG(input.ndim() == 4, "resize2d expects NCHW");
        LFS_ASSERT_MSG(out_h > 0 && out_w > 0, "resize2d output size must be positive");
        if (mode == ResizeMode::Nearest) {
            const GpuBackendScope scope(*gpu_backend_of(input));
            const auto indices = [coord](int64_t size, int64_t target) {
                std::vector<int> ids(static_cast<size_t>(target));
                for (int64_t i = 0; target > 1 && i < target; ++i) {
                    int64_t j = coord == CoordTransform::AlignCorners ? i * (size - 1) / (target - 1) : coord == CoordTransform::Asymmetric ? i * size / target
                                                                                                                                            : std::max<int64_t>(0, (2 * i + 1) * size - target) / (2 * target);
                    ids[i] = int(std::min(j, size - 1));
                }
                return Tensor::from_vector(ids, {ids.size()}, Device::GPU).to(DataType::Int64);
            };
            return input.index_select(2, indices(input.size(2), out_h)).index_select(3, indices(input.size(3), out_w));
        }
        const Tensor in_c = input.contiguous();
        if (runs_portable(in_c)) {
            return portable::resize(in_c, out_h, out_w, mode, coord);
        }
        auto out = empty_like_shape(
            in_c, TensorShape{std::vector<std::size_t>{
                      in_c.shape()[0], in_c.shape()[1], static_cast<std::size_t>(out_h),
                      static_cast<std::size_t>(out_w)}});
        pin_operands({&in_c});
        const cudaStream_t stream = prepare_inputs_for_stream({&in_c}, out.stream());
        out.set_stream(stream);
        kernels::resize2d(raw(in_c), raw_mut(out), static_cast<int>(in_c.shape()[0]),
                          static_cast<int>(in_c.shape()[1]), static_cast<int>(in_c.shape()[2]),
                          static_cast<int>(in_c.shape()[3]), out_h, out_w, static_cast<int>(mode),
                          static_cast<int>(coord), in_c.dtype(), stream);
        return out;
    }

    namespace {
        // Integer filter of one axis, as Pillow computes it: [first, count] per output pixel and `taps` coefficients.
        struct PilAxisTable {
            int in_size = 0;
            int out_size = 0;
            ResizeMode mode = ResizeMode::Cubic;
            int taps = 0;
            std::vector<int> bounds;
            std::vector<int> coefficients;
        };

        PilAxisTable compute_pil_axis_table(int in_size, int out_size, ResizeMode mode) {
            PilAxisTable table{.in_size = in_size, .out_size = out_size, .mode = mode};
            const double scale = double(in_size) / out_size;
            const double filter_scale = std::max(1.0, scale);
            const double support = (mode == ResizeMode::Cubic ? 2 : 1) * filter_scale;
            table.taps = 2 * int(std::ceil(support)) + 1;
            table.bounds.assign(size_t(out_size) * 2, 0);
            table.coefficients.assign(size_t(out_size) * table.taps, 0);
            const auto filter = [mode](double x) {
                x = std::abs(x);
                if (mode == ResizeMode::Bilinear)
                    return std::max(0.0, 1.0 - x);
                if (x < 1)
                    return ((1.5 * x - 2.5) * x) * x + 1;
                if (x < 2)
                    return (((x - 5) * x + 8) * x - 4) * -0.5;
                return 0.0;
            };
            std::vector<double> weights;
            weights.reserve(size_t(table.taps));
            for (int pixel = 0; pixel < out_size; ++pixel) {
                const double center = (pixel + 0.5) * scale;
                const int first = std::max(0, int(center - support + 0.5));
                const int end = std::min(in_size, int(center + support + 0.5));
                const int count = end - first;
                table.bounds[2 * pixel] = first;
                table.bounds[2 * pixel + 1] = count;
                weights.resize(size_t(count));
                double total = 0;
                for (int i = first; i < end; ++i) {
                    weights[size_t(i - first)] = filter((i - center + 0.5) / filter_scale);
                    total += weights[size_t(i - first)];
                }
                for (int i = first; i < end; ++i) {
                    const double weight = weights[size_t(i - first)] / total;
                    table.coefficients[size_t(pixel) * table.taps + i - first] =
                        int(weight * double(1 << 22) + (weight < 0 ? -0.5 : 0.5));
                }
            }
            return table;
        }

        // Video and image batches resize every frame by the same factors, so the most recent filters are kept.
        std::shared_ptr<const PilAxisTable> pil_axis_table(int in_size, int out_size, ResizeMode mode) {
            constexpr std::size_t kCapacity = 16;
            static std::mutex mutex;
            static std::vector<std::shared_ptr<const PilAxisTable>> cache;
            const std::lock_guard lock(mutex);
            const auto found = std::ranges::find_if(cache, [&](const auto& entry) {
                return entry->in_size == in_size && entry->out_size == out_size && entry->mode == mode;
            });
            if (found != cache.end()) {
                std::rotate(cache.begin(), found, found + 1);
                return cache.front();
            }
            if (cache.size() == kCapacity)
                cache.pop_back();
            cache.insert(cache.begin(), std::make_shared<const PilAxisTable>(compute_pil_axis_table(in_size, out_size, mode)));
            return cache.front();
        }
    } // namespace

    Tensor resize2d_pil(const Tensor& input, int out_h, int out_w, ResizeMode mode) {
        require_nn_tensor(input, "resize2d_pil", "input");
        LFS_ASSERT_MSG(mode == ResizeMode::Bilinear || mode == ResizeMode::Cubic, "PIL resampling requires bilinear or cubic filtering");
        const GpuBackendScope scope(*gpu_backend_of(input));
        LFS_ASSERT_MSG(input.ndim() == 4 && input.dtype() == DataType::Float32,
                       "PIL resampling expects Float32 NCHW");
        LFS_ASSERT_MSG(out_h > 0 && out_w > 0, "PIL resampling size must be positive");
        Tensor current = input.contiguous();
        for (const bool horizontal : {true, false}) {
            const int in_h = int(current.size(2)), in_w = int(current.size(3));
            const int in_size = horizontal ? in_w : in_h;
            const int out_size = horizontal ? out_w : out_h;
            if (in_size == out_size)
                continue;
            const int height = horizontal ? in_h : out_h, width = horizontal ? out_w : in_w;
            auto output = empty_like_shape(current, {current.size(0), current.size(1), size_t(height), size_t(width)});
            const auto table = pil_axis_table(in_size, out_size, mode);
            const auto bounds = Tensor::from_vector(table->bounds, {size_t(out_size), 2}, Device::CPU)
                                    .to(input.device(), current.stream());
            const auto coefficients = Tensor::from_vector(table->coefficients, {size_t(out_size), size_t(table->taps)}, Device::CPU)
                                          .to(input.device(), current.stream());
            sample_image("resampleAxis", output, {.taps = uint32_t(table->taps), .in_h = uint32_t(in_h), .in_w = uint32_t(in_w), .out_h = uint32_t(height), .out_w = uint32_t(width), .horizontal = uint32_t(horizontal)}, current, bounds, nullptr, nullptr, &coefficients);
            current = std::move(output);
        }
        return current;
    }

    Tensor dilate_binary_disk(const Tensor& input, int radius) {
        require_nn_tensor(input, "dilate_binary_disk", "input");
        require_cuda_kernels(input, "dilate_binary_disk");
        LFS_ASSERT_MSG(input.ndim() == 4 && input.dtype() == DataType::Float32 && radius >= 0,
                       "Disk dilation expects Float32 NCHW and a nonnegative radius");
        const auto contiguous = input.contiguous();
        auto distance = empty_like_shape(contiguous, contiguous.shape());
        auto output = empty_like_shape(contiguous, contiguous.shape());
        pin_operands({&contiguous, &distance});
        output.set_stream(prepare_inputs_for_stream({&contiguous}, output.stream()));
        kernels::dilate_binary_disk(contiguous.ptr<float>(), distance.ptr<float>(), output.ptr<float>(),
                                    int(input.size(0) * input.size(1)), int(input.size(2)), int(input.size(3)), radius,
                                    output.stream());
        return output;
    }

    Tensor offset_binary_disk(const Tensor& input, const int offset) {
        require_nn_tensor(input, "offset_binary_disk", "input");
        LFS_ASSERT_MSG(input.ndim() == 4 && input.dtype() == DataType::Float32,
                       "Disk offset expects Float32 NCHW");
        // The disk kernel squares its radius using int arithmetic.
        constexpr int max_radius = 46'340;
        LFS_ASSERT_MSG(offset >= -max_radius && offset <= max_radius, "Disk offset is out of range");
        if (offset >= 0)
            return offset == 0 ? input : dilate_binary_disk(input, offset);
        return dilate_binary_disk((!input.gt(0)).to(DataType::Float32), -offset).eq(0).to(DataType::Float32);
    }

    Tensor bool_mask_to_u8(const Tensor& object, const Tensor& circle, const bool keep_subject) {
        LFS_ASSERT_MSG(object.is_valid() && circle.is_valid(), "bool_mask_to_u8 requires valid tensors");
        LFS_ASSERT_MSG(object.device() == Device::GPU && circle.device() == Device::GPU,
                       "bool_mask_to_u8 requires GPU tensors");
        LFS_ASSERT_MSG(object.dtype() == DataType::Bool && circle.dtype() == DataType::Bool,
                       "bool_mask_to_u8 requires Bool tensors");
        LFS_ASSERT_MSG(object.shape() == circle.shape(), "bool_mask_to_u8 shape mismatch");
        const Tensor obj_c = object.contiguous();
        const Tensor cir_c = circle.contiguous();
        if (runs_portable(obj_c)) {
            const Tensor object_kept = keep_subject ? obj_c : obj_c.logical_not();
            return object_kept.logical_and(cir_c).to(DataType::Float32).mul(255.0f).to(DataType::UInt8);
        }
        auto out = Tensor::empty(obj_c.shape(), Device::GPU, DataType::UInt8);
        pin_operands({&obj_c, &cir_c});
        const cudaStream_t stream = prepare_inputs_for_stream({&obj_c, &cir_c}, out.stream());
        out.set_stream(stream);
        kernels::bool_mask_to_u8(obj_c.ptr<bool>(), cir_c.ptr<bool>(), out.ptr<std::uint8_t>(),
                                 obj_c.numel(), keep_subject, stream);
        return out;
    }

    namespace {
        Tensor replace_small_components(const Tensor& scores, const float fill, const bool foreground) {
            require_nn_tensor(scores, "replace_small_components", "scores");
            require_cuda_kernels(scores, foreground ? "remove_small_foreground" : "fill_small_background");
            LFS_ASSERT_MSG(scores.ndim() == 4 && scores.dtype() == DataType::Float32,
                           "Small component replacement expects Float32 NCHW scores");
            const auto contiguous = scores.contiguous();
            auto output = empty_like_shape(contiguous, contiguous.shape());
            pin_operands({&contiguous});
            output.set_stream(prepare_inputs_for_stream({&contiguous}, output.stream()));
            const auto launch = foreground ? kernels::remove_small_foreground : kernels::fill_small_background;
            launch(contiguous.ptr<float>(), output.ptr<float>(), int(scores.size(0) * scores.size(1)), int(scores.size(2)),
                   int(scores.size(3)), fill, output.stream());
            return output;
        }
    } // namespace

    Tensor fill_small_background(const Tensor& scores, const float fill) {
        return replace_small_components(scores, fill, false);
    }

    Tensor remove_small_foreground(const Tensor& scores, const float fill) {
        return replace_small_components(scores, fill, true);
    }

    Tensor round_bfloat16(const Tensor& input) {
        require_nn_tensor(input, "round_bfloat16", "input");
        require_cuda_kernels(input, "round_bfloat16");
        LFS_ASSERT_MSG(input.dtype() == DataType::Float32, "Memory rounding expects Float32");
        const auto contiguous = input.contiguous();
        auto output = empty_like_shape(contiguous, contiguous.shape());
        pin_operands({&contiguous});
        output.set_stream(prepare_inputs_for_stream({&contiguous}, output.stream()));
        kernels::round_bfloat16(contiguous.ptr<float>(), output.ptr<float>(), output.numel(), output.stream());
        return output;
    }

    Tensor rotary_embedding_2d(const Tensor& input, int height, int width, int excluded_tokens) {
        require_nn_tensor(input, "rotary_embedding_2d", "input");
        require_cuda_kernels(input, "rotary_embedding_2d");
        LFS_ASSERT_MSG(input.ndim() == 4 && input.size(3) % 4 == 0, "Rotary encoding expects BHND with d divisible by four");
        LFS_ASSERT_MSG(height > 0 && width > 0 && excluded_tokens >= 0 && size_t(excluded_tokens) <= input.size(2),
                       "Invalid rotary encoding extent");
        LFS_ASSERT_MSG((input.size(2) - excluded_tokens) % size_t(height * width) == 0, "Incomplete rotary spatial grid");
        const auto contiguous = input.contiguous();
        auto output = empty_like_shape(contiguous, contiguous.shape());
        pin_operands({&contiguous});
        output.set_stream(prepare_inputs_for_stream({&contiguous}, output.stream()));
        kernels::rotary_embedding_2d(raw(contiguous), raw_mut(output), int(input.size(0) * input.size(1)),
                                     int(input.size(2)), int(input.size(3)), height, width, excluded_tokens,
                                     input.dtype(), output.stream());
        return output;
    }

    Tensor resize2d_bilinear_antialiased(const Tensor& input, const int out_h, const int out_w) {
        require_nn_tensor(input, "resize2d_bilinear_antialiased", "input");
        LFS_ASSERT_MSG(input.ndim() == 4, "resize2d_bilinear_antialiased expects NCHW");
        LFS_ASSERT_MSG(out_h > 0 && out_w > 0, "resize output size must be positive");
        const Tensor in_c = input.contiguous();
        const int in_h = static_cast<int>(in_c.shape()[2]);
        const int in_w = static_cast<int>(in_c.shape()[3]);
        if (in_h == out_h && in_w == out_w) {
            return in_c;
        }
        if (runs_portable(in_c)) {
            return portable::resize_antialiased(in_c, out_h, out_w);
        }
        auto horizontal = empty_like_shape(in_c, TensorShape{std::vector<std::size_t>{
                                                     in_c.shape()[0], in_c.shape()[1],
                                                     static_cast<std::size_t>(in_h), static_cast<std::size_t>(out_w)}});
        auto out = empty_like_shape(in_c, TensorShape{std::vector<std::size_t>{
                                              in_c.shape()[0], in_c.shape()[1],
                                              static_cast<std::size_t>(out_h), static_cast<std::size_t>(out_w)}});
        pin_operands({&in_c, &horizontal});
        const cudaStream_t stream = prepare_inputs_for_stream({&in_c}, out.stream());
        horizontal.set_stream(stream);
        out.set_stream(stream);
        const int planes = static_cast<int>(in_c.shape()[0] * in_c.shape()[1]);
        kernels::resize_bilinear_antialiased_axis(raw(in_c), raw_mut(horizontal), planes,
                                                  in_h, in_w, in_h, out_w, true, in_c.dtype(), stream);
        kernels::resize_bilinear_antialiased_axis(raw(horizontal), raw_mut(out), planes,
                                                  in_h, out_w, out_h, out_w, false, in_c.dtype(), stream);
        return out;
    }

    Tensor max_pool2d(const Tensor& input, int kernel_h, int kernel_w, int stride_h, int stride_w,
                      int pad_h, int pad_w) {
        require_nn_tensor(input, "max_pool2d", "input");
        LFS_ASSERT_MSG(input.ndim() == 4, "max_pool2d expects NCHW");
        const Tensor in_c = input.contiguous();
        const int n = static_cast<int>(in_c.shape()[0]);
        const int c = static_cast<int>(in_c.shape()[1]);
        const int h = static_cast<int>(in_c.shape()[2]);
        const int w = static_cast<int>(in_c.shape()[3]);
        const int out_h = conv_out_dim(h, kernel_h, stride_h, pad_h, 1);
        const int out_w = conv_out_dim(w, kernel_w, stride_w, pad_w, 1);
        if (runs_portable(in_c)) {
            return portable::pool(in_c, kernel_h, kernel_w, stride_h, stride_w, pad_h, pad_w);
        }
        auto out = empty_like_shape(
            in_c, TensorShape{std::vector<std::size_t>{static_cast<std::size_t>(n),
                                                       static_cast<std::size_t>(c),
                                                       static_cast<std::size_t>(out_h),
                                                       static_cast<std::size_t>(out_w)}});
        pin_operands({&in_c});
        const cudaStream_t stream = prepare_inputs_for_stream({&in_c}, out.stream());
        out.set_stream(stream);
        kernels::max_pool2d(raw(in_c), raw_mut(out), n, c, h, w, out_h, out_w, kernel_h, kernel_w,
                            stride_h, stride_w, pad_h, pad_w, in_c.dtype(), stream);
        return out;
    }

    Tensor avg_pool2d(const Tensor& input, int kernel_h, int kernel_w, int stride_h, int stride_w,
                      int pad_h, int pad_w, bool count_include_pad) {
        require_nn_tensor(input, "avg_pool2d", "input");
        LFS_ASSERT_MSG(input.ndim() == 4, "avg_pool2d expects NCHW");
        const Tensor in_c = input.contiguous();
        const int n = static_cast<int>(in_c.shape()[0]);
        const int c = static_cast<int>(in_c.shape()[1]);
        const int h = static_cast<int>(in_c.shape()[2]);
        const int w = static_cast<int>(in_c.shape()[3]);
        const int out_h = conv_out_dim(h, kernel_h, stride_h, pad_h, 1);
        const int out_w = conv_out_dim(w, kernel_w, stride_w, pad_w, 1);
        if (runs_portable(in_c)) {
            return portable::pool(in_c, kernel_h, kernel_w, stride_h, stride_w, pad_h, pad_w, true, count_include_pad);
        }
        auto out = empty_like_shape(
            in_c, TensorShape{std::vector<std::size_t>{static_cast<std::size_t>(n),
                                                       static_cast<std::size_t>(c),
                                                       static_cast<std::size_t>(out_h),
                                                       static_cast<std::size_t>(out_w)}});
        pin_operands({&in_c});
        const cudaStream_t stream = prepare_inputs_for_stream({&in_c}, out.stream());
        out.set_stream(stream);
        kernels::avg_pool2d(raw(in_c), raw_mut(out), n, c, h, w, out_h, out_w, kernel_h, kernel_w,
                            stride_h, stride_w, pad_h, pad_w, count_include_pad, in_c.dtype(),
                            stream);
        return out;
    }

    Tensor gelu(const Tensor& input, GELUApprox approx) {
        require_nn_tensor(input, "gelu", "input");
        const Tensor in_c = input.contiguous();
        if (runs_portable(in_c)) {
            return portable::activate(in_c, approx == GELUApprox::Erf ? Activation::GeluErf : Activation::GeluTanh);
        }
        auto out = empty_like_shape(in_c, in_c.shape());
        pin_operands({&in_c});
        const cudaStream_t stream = prepare_inputs_for_stream({&in_c}, out.stream());
        out.set_stream(stream);
        kernels::gelu(raw(in_c), raw_mut(out), in_c.numel(), static_cast<int>(approx), in_c.dtype(),
                      stream);
        return out;
    }

    Tensor silu(const Tensor& input) {
        require_nn_tensor(input, "silu", "input", true);
        const Tensor in_c = input.contiguous();
        if (in_c.device() == Device::CPU)
            return in_c.to(DataType::Float32).swish().to(in_c.dtype());
        if (runs_portable(in_c)) {
            return portable::activate(in_c, Activation::Silu);
        }
        auto out = empty_like_shape(in_c, in_c.shape());
        pin_operands({&in_c});
        const cudaStream_t stream = prepare_inputs_for_stream({&in_c}, out.stream());
        out.set_stream(stream);
        kernels::silu(raw(in_c), raw_mut(out), in_c.numel(), in_c.dtype(), stream);
        return out;
    }

    Tensor relu(const Tensor& input) {
        require_nn_tensor(input, "relu", "input");
        const Tensor in_c = input.contiguous();
        if (runs_portable(in_c)) {
            return portable::activate(in_c, Activation::Relu);
        }
        auto out = empty_like_shape(in_c, in_c.shape());
        pin_operands({&in_c});
        const cudaStream_t stream = prepare_inputs_for_stream({&in_c}, out.stream());
        out.set_stream(stream);
        kernels::relu(raw(in_c), raw_mut(out), in_c.numel(), in_c.dtype(), stream);
        return out;
    }

    Tensor sigmoid(const Tensor& input) {
        require_nn_tensor(input, "sigmoid", "input");
        const Tensor in_c = input.contiguous();
        if (runs_portable(in_c)) {
            return in_c.to(DataType::Float32).sigmoid().to(in_c.dtype());
        }
        auto out = empty_like_shape(in_c, in_c.shape());
        pin_operands({&in_c});
        const cudaStream_t stream = prepare_inputs_for_stream({&in_c}, out.stream());
        out.set_stream(stream);
        kernels::sigmoid(raw(in_c), raw_mut(out), in_c.numel(), in_c.dtype(), stream);
        return out;
    }

    Tensor layer_norm_2d(const Tensor& input, const Tensor& weight, const Tensor& bias, float eps) {
        require_nn_tensor(input, "layer_norm_2d", "input");
        require_nn_tensor(weight, "layer_norm_2d", "weight");
        require_nn_tensor(bias, "layer_norm_2d", "bias");
        require_same_dtype_device(input, weight, "layer_norm_2d", "input", "weight");
        require_same_dtype_device(input, bias, "layer_norm_2d", "input", "bias");
        LFS_ASSERT_MSG(input.ndim() == 4, "layer_norm_2d expects NCHW");
        const int n = static_cast<int>(input.shape()[0]);
        const int c = static_cast<int>(input.shape()[1]);
        const int h = static_cast<int>(input.shape()[2]);
        const int w = static_cast<int>(input.shape()[3]);
        LFS_ASSERT_MSG(weight.numel() == static_cast<std::size_t>(c) &&
                           bias.numel() == static_cast<std::size_t>(c),
                       "layer_norm_2d affine tensors must match C");
        const Tensor in_c = input.contiguous();
        const Tensor w_c = weight.contiguous();
        const Tensor b_c = bias.contiguous();
        if (runs_portable(in_c)) {
            return layer_norm(in_c.permute({0, 2, 3, 1}).contiguous(), w_c, b_c, eps).permute({0, 3, 1, 2}).contiguous();
        }
        auto out = empty_like_shape(in_c, in_c.shape());
        pin_operands({&in_c, &w_c, &b_c});
        const cudaStream_t stream = prepare_inputs_for_stream({&in_c, &w_c, &b_c}, out.stream());
        out.set_stream(stream);
        kernels::layer_norm_2d(raw(in_c), raw(w_c), raw(b_c), raw_mut(out), n, c, h, w, eps,
                               in_c.dtype(), stream);
        return out;
    }

    Tensor fourier_pe(const Tensor& coords, const Tensor& gaussian) {
        require_nn_tensor(coords, "fourier_pe", "coords");
        require_nn_tensor(gaussian, "fourier_pe", "gaussian");
        require_same_dtype_device(coords, gaussian, "fourier_pe", "coords", "gaussian");
        LFS_ASSERT_MSG(coords.ndim() >= 1 && coords.shape()[coords.ndim() - 1] == 2,
                       "fourier_pe coords last dim must be 2");
        LFS_ASSERT_MSG(gaussian.ndim() == 2 && gaussian.shape()[0] == 2,
                       "fourier_pe gaussian must be [2, F]");
        const Tensor c_c = coords.contiguous();
        const Tensor g_c = gaussian.contiguous();
        const int feats = static_cast<int>(g_c.shape()[1]);
        const int count = static_cast<int>(c_c.numel() / 2);
        std::vector<std::size_t> out_dims;
        for (std::size_t i = 0; i + 1 < c_c.ndim(); ++i) {
            out_dims.push_back(c_c.shape()[i]);
        }
        out_dims.push_back(static_cast<std::size_t>(feats) * 2);
        if (runs_portable(c_c)) {
            return portable::fourier_pe(c_c, g_c);
        }
        auto out = empty_like_shape(c_c, TensorShape(out_dims));
        pin_operands({&c_c, &g_c});
        const cudaStream_t stream = prepare_inputs_for_stream({&c_c, &g_c}, out.stream());
        out.set_stream(stream);
        kernels::fourier_pe_coords(raw(c_c), raw(g_c), raw_mut(out), count, feats, c_c.dtype(),
                                   stream);
        return out;
    }

    Tensor fourier_pe_grid(int height, int width, const Tensor& gaussian, DataType dtype,
                           Device device, cudaStream_t stream) {
        require_nn_tensor(gaussian, "fourier_pe_grid", "gaussian");
        LFS_ASSERT_MSG(height > 0 && width > 0, "fourier_pe_grid size must be positive");
        LFS_ASSERT_MSG(device == Device::GPU, "fourier_pe_grid requires CUDA");
        LFS_ASSERT_MSG(dtype == DataType::Float16 || dtype == DataType::Float32,
                       "fourier_pe_grid dtype must be float16 or float32");
        LFS_ASSERT_MSG(gaussian.ndim() == 2 && gaussian.shape()[0] == 2,
                       "fourier_pe_grid gaussian must be [2, F]");
        LFS_ASSERT_MSG(gaussian.dtype() == dtype, "fourier_pe_grid gaussian dtype mismatch");
        const Tensor g_c = gaussian.contiguous();
        const int feats = static_cast<int>(g_c.shape()[1]);
        if (runs_portable(g_c)) {
            const auto gaussian_f32 = g_c.to(DataType::Float32);
            auto coords = portable::grid(gaussian_f32, height, width, 0.5f / width, 1.0f - 0.5f / width,
                                         0.5f / height, 1.0f - 0.5f / height)
                              .permute({0, 2, 3, 1})
                              .contiguous();
            return portable::fourier_pe(coords, gaussian_f32).permute({0, 3, 1, 2}).contiguous().to(dtype);
        }
        auto out = Tensor::empty(
            TensorShape{std::vector<std::size_t>{1, static_cast<std::size_t>(feats) * 2,
                                                 static_cast<std::size_t>(height),
                                                 static_cast<std::size_t>(width)}},
            device, dtype);
        out.set_stream(stream);
        pin_operands({&g_c});
        const cudaStream_t used = prepare_inputs_for_stream({&g_c}, stream);
        out.set_stream(used);
        kernels::fourier_pe_grid(raw(g_c), raw_mut(out), height, width, feats, dtype, used);
        return out;
    }

    Tensor cast(const Tensor& input, DataType dtype) {
        tensor_contract::require_valid(input, "cast", "input", LFS_SOURCE_SITE_CURRENT());
        return input.to(dtype);
    }

    std::array<Tensor, 3> split_qkv(const Tensor& qkv, int heads) {
        require_nn_tensor(qkv, "split_qkv", "qkv");
        LFS_ASSERT_MSG(heads > 0, "split_qkv heads must be positive");
        const Tensor in_c = qkv.contiguous();
        LFS_ASSERT_MSG(in_c.ndim() == 3 || in_c.ndim() == 5, "split_qkv expects [B,S,3HD] or [B,S,3,H,D]");
        const int b = static_cast<int>(in_c.shape()[0]);
        const int seq = static_cast<int>(in_c.shape()[1]);
        int d = 0;
        if (in_c.ndim() == 5) {
            LFS_ASSERT_MSG(static_cast<int>(in_c.shape()[3]) == heads, "split_qkv head count mismatch");
            d = static_cast<int>(in_c.shape()[4]);
        } else {
            const int packed = static_cast<int>(in_c.shape()[2]);
            LFS_ASSERT_MSG(packed % (3 * heads) == 0, "split_qkv packed width is not 3*H*D");
            d = packed / (3 * heads);
        }
        const auto shape = TensorShape{std::vector<std::size_t>{
            static_cast<std::size_t>(b), static_cast<std::size_t>(heads),
            static_cast<std::size_t>(seq), static_cast<std::size_t>(d)}};
        if (runs_portable(in_c)) {
            return portable::split_qkv(in_c.reshape({b, seq, 3 * heads * d}), heads);
        }
        auto q = empty_like_shape(in_c, shape);
        auto k = empty_like_shape(in_c, shape);
        auto v = empty_like_shape(in_c, shape);
        pin_operands({&in_c});
        const cudaStream_t stream = prepare_inputs_for_stream({&in_c}, q.stream());
        q.set_stream(stream);
        k.set_stream(stream);
        v.set_stream(stream);
        kernels::split_qkv(raw(in_c), raw_mut(q), raw_mut(k), raw_mut(v), b, seq, heads, d,
                           in_c.dtype(), stream);
        return {std::move(q), std::move(k), std::move(v)};
    }

    std::array<Tensor, 3> split_qkv_window_2d(const Tensor& qkv, int heads, int window,
                                              const Tensor* bias) {
        require_nn_tensor(qkv, "split_qkv_window_2d", "qkv");
        LFS_ASSERT_MSG(heads > 0 && window > 0, "split_qkv_window_2d heads/window must be positive");
        LFS_ASSERT_MSG(qkv.ndim() == 4, "split_qkv_window_2d expects [B, H, W, 3HD]");
        const Tensor in_c = qkv.contiguous();
        const int b = static_cast<int>(in_c.shape()[0]);
        const int height = static_cast<int>(in_c.shape()[1]);
        const int width = static_cast<int>(in_c.shape()[2]);
        const int packed = static_cast<int>(in_c.shape()[3]);
        LFS_ASSERT_MSG(packed % (3 * heads) == 0, "split_qkv_window_2d packed width is not 3*H*D");
        const int d = packed / (3 * heads);
        Tensor bias_store;
        const Tensor* bias_c = nullptr;
        if (bias != nullptr && bias->is_valid()) {
            require_nn_tensor(*bias, "split_qkv_window_2d", "bias");
            require_same_dtype_device(in_c, *bias, "split_qkv_window_2d", "qkv", "bias");
            LFS_ASSERT_MSG(bias->numel() == static_cast<std::size_t>(packed),
                           "split_qkv_window_2d bias must have 3*H*D elements");
            bias_store = bias->contiguous();
            bias_c = &bias_store;
        }
        const int pad_h = (window - height % window) % window;
        const int pad_w = (window - width % window) % window;
        const int n_h = (height + pad_h) / window;
        const int n_w = (width + pad_w) / window;
        const int seq = window * window;
        const auto shape = TensorShape{std::vector<std::size_t>{
            static_cast<std::size_t>(b) * static_cast<std::size_t>(n_h) *
                static_cast<std::size_t>(n_w),
            static_cast<std::size_t>(heads), static_cast<std::size_t>(seq),
            static_cast<std::size_t>(d)}};
        if (runs_portable(in_c)) {
            // Valid QKV pixels already include the linear bias. Padded pixels
            // represent a zero input to that linear, so contain the bias alone.
            Tensor padded;
            if (bias_c && (pad_h != 0 || pad_w != 0)) {
                padded = bias_c->reshape({1, 1, 1, packed})
                             .expand({b, height + pad_h, width + pad_w, packed})
                             .contiguous();
                padded.slice(1, 0, height).slice(2, 0, width).copy_from(in_c);
            }
            auto windows = portable::window_partition(padded.is_valid() ? padded : in_c, window);
            return portable::split_qkv(windows.reshape({b * n_h * n_w, seq, packed}), heads);
        }
        auto q = empty_like_shape(in_c, shape);
        auto k = empty_like_shape(in_c, shape);
        auto v = empty_like_shape(in_c, shape);
        pin_operands({&in_c});
        const cudaStream_t stream = prepare_inputs_for_stream({&in_c}, q.stream());
        q.set_stream(stream);
        k.set_stream(stream);
        v.set_stream(stream);
        kernels::split_qkv_window_2d(raw(in_c), raw_mut(q), raw_mut(k), raw_mut(v), b, height,
                                     width, heads, d, window, n_h, n_w,
                                     bias_c ? raw(*bias_c) : nullptr, in_c.dtype(), stream);
        return {std::move(q), std::move(k), std::move(v)};
    }

    Tensor merge_heads(const Tensor& context) {
        require_nn_tensor(context, "merge_heads", "context");
        LFS_ASSERT_MSG(context.ndim() == 4, "merge_heads expects [B, H, S, D]");
        const Tensor in_c = context.contiguous();
        const int b = static_cast<int>(in_c.shape()[0]);
        const int heads = static_cast<int>(in_c.shape()[1]);
        const int seq = static_cast<int>(in_c.shape()[2]);
        const int d = static_cast<int>(in_c.shape()[3]);
        if (runs_portable(in_c)) {
            return portable::merge_heads(in_c);
        }
        auto out = empty_like_shape(
            in_c, TensorShape{std::vector<std::size_t>{
                      static_cast<std::size_t>(b), static_cast<std::size_t>(seq),
                      static_cast<std::size_t>(heads) * static_cast<std::size_t>(d)}});
        pin_operands({&in_c});
        const cudaStream_t stream = prepare_inputs_for_stream({&in_c}, out.stream());
        out.set_stream(stream);
        kernels::merge_heads(raw(in_c), raw_mut(out), b, heads, seq, d, in_c.dtype(), stream);
        return out;
    }

    Tensor merge_heads_unwindow_2d(const Tensor& context, int window, int orig_h, int orig_w) {
        require_nn_tensor(context, "merge_heads_unwindow_2d", "context");
        LFS_ASSERT_MSG(context.ndim() == 4, "merge_heads_unwindow_2d expects [Bwin, heads, S, D]");
        LFS_ASSERT_MSG(window > 0 && orig_h > 0 && orig_w > 0,
                       "merge_heads_unwindow_2d sizes must be positive");
        const Tensor in_c = context.contiguous();
        const int heads = static_cast<int>(in_c.shape()[1]);
        const int seq = static_cast<int>(in_c.shape()[2]);
        const int d = static_cast<int>(in_c.shape()[3]);
        LFS_ASSERT_MSG(seq == window * window, "merge_heads_unwindow_2d S must be window*window");
        const int pad_h = (window - orig_h % window) % window;
        const int pad_w = (window - orig_w % window) % window;
        const int n_h = (orig_h + pad_h) / window;
        const int n_w = (orig_w + pad_w) / window;
        const int nwin = n_h * n_w;
        LFS_ASSERT_MSG(nwin > 0 && in_c.shape()[0] % static_cast<std::size_t>(nwin) == 0,
                       "merge_heads_unwindow_2d batch is not divisible by n_windows");
        const int b = static_cast<int>(in_c.shape()[0] / static_cast<std::size_t>(nwin));
        if (runs_portable(in_c)) {
            auto windows = portable::merge_heads(in_c).reshape({b * nwin, window, window, heads * d});
            return portable::window_unpartition(windows, window, orig_h, orig_w);
        }
        auto out = empty_like_shape(
            in_c, TensorShape{std::vector<std::size_t>{
                      static_cast<std::size_t>(b), static_cast<std::size_t>(orig_h),
                      static_cast<std::size_t>(orig_w),
                      static_cast<std::size_t>(heads) * static_cast<std::size_t>(d)}});
        pin_operands({&in_c});
        const cudaStream_t stream = prepare_inputs_for_stream({&in_c}, out.stream());
        out.set_stream(stream);
        kernels::merge_heads_unwindow_2d(raw(in_c), raw_mut(out), b, orig_h, orig_w, heads, d,
                                         window, n_h, n_w, in_c.dtype(), stream);
        return out;
    }

    Tensor max_pool_heads_2d(const Tensor& input, int height, int width) {
        require_nn_tensor(input, "max_pool_heads_2d", "input");
        LFS_ASSERT_MSG(input.ndim() == 4, "max_pool_heads_2d expects [B, heads, H*W, D]");
        LFS_ASSERT_MSG(height > 0 && width > 0 && (height % 2) == 0 && (width % 2) == 0,
                       "max_pool_heads_2d requires even positive H and W");
        const Tensor in_c = input.contiguous();
        const int b = static_cast<int>(in_c.shape()[0]);
        const int heads = static_cast<int>(in_c.shape()[1]);
        const int seq = static_cast<int>(in_c.shape()[2]);
        const int d = static_cast<int>(in_c.shape()[3]);
        LFS_ASSERT_MSG(seq == height * width, "max_pool_heads_2d S must equal H*W");
        const int out_s = (height / 2) * (width / 2);
        if (runs_portable(in_c)) {
            auto image = in_c.permute({0, 1, 3, 2}).contiguous().reshape({b * heads, d, height, width});
            return portable::pool(image, 2, 2, 2, 2, 0, 0).reshape({b, heads, d, out_s}).permute({0, 1, 3, 2}).contiguous();
        }
        auto out = empty_like_shape(
            in_c, TensorShape{std::vector<std::size_t>{
                      static_cast<std::size_t>(b), static_cast<std::size_t>(heads),
                      static_cast<std::size_t>(out_s), static_cast<std::size_t>(d)}});
        pin_operands({&in_c});
        const cudaStream_t stream = prepare_inputs_for_stream({&in_c}, out.stream());
        out.set_stream(stream);
        kernels::max_pool_heads_2d(raw(in_c), raw_mut(out), b, heads, height, width, d,
                                   in_c.dtype(), stream);
        return out;
    }

    Tensor max_pool2d_bhwc(const Tensor& input) {
        require_nn_tensor(input, "max_pool2d_bhwc", "input");
        LFS_ASSERT_MSG(input.ndim() == 4, "max_pool2d_bhwc expects [B, H, W, C]");
        const Tensor in_c = input.contiguous();
        const int b = static_cast<int>(in_c.shape()[0]);
        const int height = static_cast<int>(in_c.shape()[1]);
        const int width = static_cast<int>(in_c.shape()[2]);
        const int channels = static_cast<int>(in_c.shape()[3]);
        LFS_ASSERT_MSG(height > 0 && width > 0 && (height % 2) == 0 && (width % 2) == 0,
                       "max_pool2d_bhwc requires even positive H and W");
        if (runs_portable(in_c)) {
            auto image = in_c.permute({0, 3, 1, 2}).contiguous();
            return portable::pool(image, 2, 2, 2, 2, 0, 0).permute({0, 2, 3, 1}).contiguous();
        }
        auto out = empty_like_shape(
            in_c, TensorShape{std::vector<std::size_t>{
                      static_cast<std::size_t>(b), static_cast<std::size_t>(height / 2),
                      static_cast<std::size_t>(width / 2), static_cast<std::size_t>(channels)}});
        pin_operands({&in_c});
        const cudaStream_t stream = prepare_inputs_for_stream({&in_c}, out.stream());
        out.set_stream(stream);
        kernels::max_pool2d_bhwc(raw(in_c), raw_mut(out), b, height, width, channels, in_c.dtype(),
                                 stream);
        return out;
    }

    Tensor uv_grid(int height, int width, float aspect, DataType dtype, Device device,
                   cudaStream_t stream) {
        LFS_ASSERT_MSG(height > 0 && width > 0, "uv_grid size must be positive");
        LFS_ASSERT_MSG(device == Device::GPU, "uv_grid requires CUDA");
        LFS_ASSERT_MSG(dtype == DataType::Float16 || dtype == DataType::Float32,
                       "uv_grid dtype must be float16 or float32");
        const float span_x = aspect / std::sqrt(1.0f + aspect * aspect);
        const float span_y = 1.0f / std::sqrt(1.0f + aspect * aspect);
        const float u0 = -span_x * static_cast<float>(width - 1) / static_cast<float>(width);
        const float u1 = span_x * static_cast<float>(width - 1) / static_cast<float>(width);
        const float v0 = -span_y * static_cast<float>(height - 1) / static_cast<float>(height);
        const float v1 = span_y * static_cast<float>(height - 1) / static_cast<float>(height);
        auto out = Tensor::empty(
            TensorShape{std::vector<std::size_t>{1, 2, static_cast<std::size_t>(height),
                                                 static_cast<std::size_t>(width)}},
            device, dtype);
        out.set_stream(stream);
        if (runs_portable(out)) {
            return portable::grid(out, height, width, u0, u1, v0, v1);
        }
        kernels::uv_grid(raw_mut(out), height, width, u0, u1, v0, v1, dtype, stream);
        return out;
    }

    Tensor residual_scale(const Tensor& x, const Tensor& hidden, const Tensor& gamma) {
        require_nn_tensor(x, "residual_scale", "x", true);
        require_nn_tensor(hidden, "residual_scale", "hidden", true);
        require_nn_tensor(gamma, "residual_scale", "gamma", true);
        require_same_dtype_device(x, hidden, "residual_scale", "x", "hidden");
        require_same_dtype_device(x, gamma, "residual_scale", "x", "gamma");
        LFS_ASSERT_MSG(x.shape() == hidden.shape(), "residual_scale x/hidden shape mismatch");
        LFS_ASSERT_MSG(x.ndim() > 0 && x.shape()[x.ndim() - 1] > 0,
                       "residual_scale requires a nonempty last dimension");
        const int cols = static_cast<int>(x.shape()[x.ndim() - 1]);
        LFS_ASSERT_MSG(gamma.numel() == static_cast<std::size_t>(cols),
                       "residual_scale gamma must match the last dim");
        const Tensor x_c = x.contiguous();
        const Tensor h_c = hidden.contiguous();
        const Tensor g_c = gamma.contiguous().reshape(TensorShape{gamma.numel()});
        if (runs_portable(x_c)) {
            return x_c.to(DataType::Float32).add(h_c.to(DataType::Float32).mul(g_c.to(DataType::Float32))).to(x_c.dtype());
        }
        auto out = empty_like_shape(x_c, x_c.shape());
        pin_operands({&x_c, &h_c, &g_c});
        const cudaStream_t stream = prepare_inputs_for_stream({&x_c, &h_c, &g_c}, out.stream());
        out.set_stream(stream);
        const int rows = static_cast<int>(x_c.numel() / static_cast<std::size_t>(cols));
        kernels::residual_scale(raw(x_c), raw(h_c), raw(g_c), raw_mut(out), rows, cols, x_c.dtype(),
                                stream);
        return out;
    }

    Tensor depth_to_normal(const Tensor& depth, const Tensor* mask, float fx, float fy, float cx,
                           float cy, float edge_rel_thresh) {
        LFS_ASSERT_MSG(depth.is_valid() && depth.device() == Device::GPU &&
                           depth.dtype() == DataType::Float32 && depth.ndim() == 3 &&
                           depth.shape()[0] >= 1,
                       "depth_to_normal expects [B, H, W] float32 GPU depth");
        LFS_ASSERT_MSG(std::isfinite(fx) && fx > 0.0f && std::isfinite(fy) && fy > 0.0f &&
                           std::isfinite(cx) && std::isfinite(cy),
                       "depth_to_normal requires finite positive intrinsics");
        const Tensor d_c = depth.contiguous();
        const int b = static_cast<int>(d_c.shape()[0]);
        const int h = static_cast<int>(d_c.shape()[1]);
        const int w = static_cast<int>(d_c.shape()[2]);
        Tensor m_s;
        const Tensor* m_c = nullptr;
        if (mask != nullptr && mask->is_valid()) {
            LFS_ASSERT_MSG(mask->device() == Device::GPU && mask->dtype() == DataType::Float32 &&
                               mask->ndim() == 3 && mask->shape()[0] == static_cast<std::size_t>(b) &&
                               mask->shape()[1] == static_cast<std::size_t>(h) &&
                               mask->shape()[2] == static_cast<std::size_t>(w),
                           "depth_to_normal mask must match [B, H, W] float32 GPU depth");
            m_s = mask->contiguous();
            m_c = &m_s;
        }
        auto out = empty_like_shape(
            d_c, TensorShape{std::vector<std::size_t>{static_cast<std::size_t>(b),
                                                      static_cast<std::size_t>(h),
                                                      static_cast<std::size_t>(w), 3}});
        if (runs_portable(d_c)) {
            const Tensor depth_host = d_c.cpu();
            const Tensor mask_host = m_c ? m_c->cpu() : Tensor();
            Tensor normals = Tensor::empty(out.shape(), Device::CPU, DataType::Float32);
            float* const target = normals.ptr<float>();
            const std::size_t plane = static_cast<std::size_t>(h) * w;
            for_each_row(b * h, [&](const int row) {
                const int y = row % h;
                const std::size_t offset = static_cast<std::size_t>(row / h) * plane;
                const dense_map::DepthView view{.depth = depth_host.ptr<float>() + offset, .mask = m_c ? mask_host.ptr<float>() + offset : nullptr, .height = h, .width = w, .inv_fx = 1.0f / fx, .inv_fy = 1.0f / fy, .cx = cx, .cy = cy};
                for (int x = 0; x < w; ++x) {
                    const auto n = dense_map::normal_at(view, x, y, edge_rel_thresh);
                    float* const pixel = target + (static_cast<std::size_t>(row) * w + x) * 3;
                    pixel[0] = n.x;
                    pixel[1] = n.y;
                    pixel[2] = n.z;
                }
            });
            return out.copy_from(normals);
        }
        pin_operands({&d_c, m_c});
        const cudaStream_t stream =
            m_c ? prepare_inputs_for_stream({&d_c, m_c}, out.stream())
                : prepare_inputs_for_stream({&d_c}, out.stream());
        out.set_stream(stream);
        kernels::depth_to_normal(d_c.ptr<float>(), m_c ? m_c->ptr<float>() : nullptr,
                                 out.ptr<float>(), h, w, fx, fy, cx, cy, edge_rel_thresh, stream,
                                 b);
        return out;
    }

    Tensor suppress_depth_edges(const Tensor& depth, const Tensor& mask, float rel_lo,
                                float rel_hi) {
        LFS_ASSERT_MSG(depth.is_valid() && depth.device() == Device::GPU &&
                           depth.dtype() == DataType::Float32 && depth.ndim() == 3 &&
                           depth.shape()[0] >= 1,
                       "suppress_depth_edges expects [B, H, W] float32 GPU depth");
        LFS_ASSERT_MSG(mask.is_valid() && mask.device() == Device::GPU &&
                           mask.dtype() == DataType::Float32 && mask.shape() == depth.shape(),
                       "suppress_depth_edges mask must match [B, H, W] float32 GPU depth");
        const Tensor d_c = depth.contiguous();
        const Tensor m_c = mask.contiguous();
        const int b = static_cast<int>(d_c.shape()[0]);
        const int h = static_cast<int>(d_c.shape()[1]);
        const int w = static_cast<int>(d_c.shape()[2]);
        auto out = empty_like_shape(d_c, d_c.shape());
        if (runs_portable(d_c)) {
            const Tensor depth_host = d_c.cpu(), mask_host = m_c.cpu();
            const float* const depths = depth_host.ptr<float>();
            const float* const masks = mask_host.ptr<float>();
            Tensor suppressed = Tensor::empty(out.shape(), Device::CPU, DataType::Float32);
            float* const target = suppressed.ptr<float>();
            const std::size_t plane = static_cast<std::size_t>(h) * w;
            for_each_row(b * h, [&](const int row) {
                const int y = row % h;
                const std::size_t offset = static_cast<std::size_t>(row / h) * plane;
                for (int x = 0; x < w; ++x)
                    target[static_cast<std::size_t>(row) * w + x] = dense_map::suppressed_mask_at(
                        depths + offset, masks + offset, h, w, x, y, rel_lo, rel_hi);
            });
            return out.copy_from(suppressed);
        }
        pin_operands({&d_c, &m_c});
        const cudaStream_t stream = prepare_inputs_for_stream({&d_c, &m_c}, out.stream());
        out.set_stream(stream);
        kernels::suppress_depth_edges(d_c.ptr<float>(), m_c.ptr<float>(), out.ptr<float>(), h, w,
                                      rel_lo, rel_hi, stream, b);
        return out;
    }

    std::pair<Tensor, Tensor> convex_upsample_expmap(const Tensor& tangent_low,
                                                     const Tensor& weight_logits, int up_factor) {
        LFS_ASSERT_MSG(tangent_low.is_valid() && tangent_low.device() == Device::GPU &&
                           tangent_low.dtype() == DataType::Float32 && tangent_low.ndim() == 4 &&
                           tangent_low.shape()[0] == 1 && tangent_low.shape()[1] == 2,
                       "convex_upsample_expmap expects [1, 2, lh, lw] float32 GPU tangent");
        LFS_ASSERT_MSG(up_factor > 0, "convex_upsample_expmap up_factor must be positive");
        const int lh = static_cast<int>(tangent_low.shape()[2]);
        const int lw = static_cast<int>(tangent_low.shape()[3]);
        const std::size_t expected_ch = static_cast<std::size_t>(9 * up_factor * up_factor);
        LFS_ASSERT_MSG(weight_logits.is_valid() && weight_logits.device() == Device::GPU &&
                           weight_logits.dtype() == DataType::Float32 &&
                           weight_logits.ndim() == 4 && weight_logits.shape()[0] == 1 &&
                           weight_logits.shape()[1] == expected_ch &&
                           weight_logits.shape()[2] == static_cast<std::size_t>(lh) &&
                           weight_logits.shape()[3] == static_cast<std::size_t>(lw),
                       "convex_upsample_expmap weight_logits shape mismatch");
        const Tensor t_c = tangent_low.contiguous();
        const Tensor w_c = weight_logits.contiguous();
        const std::size_t oh = static_cast<std::size_t>(lh * up_factor);
        const std::size_t ow = static_cast<std::size_t>(lw * up_factor);
        auto rays = empty_like_shape(t_c, TensorShape{std::vector<std::size_t>{1, oh, ow, 3}});
        auto tangent = empty_like_shape(t_c, TensorShape{std::vector<std::size_t>{1, oh, ow, 2}});
        if (runs_portable(t_c)) {
            const Tensor tangent_host = t_c.cpu(), logits_host = w_c.cpu();
            const float* const low = tangent_host.ptr<float>();
            const float* const logits = logits_host.ptr<float>();
            Tensor ray_host = Tensor::empty(rays.shape(), Device::CPU, DataType::Float32);
            Tensor upsampled_host = Tensor::empty(tangent.shape(), Device::CPU, DataType::Float32);
            float* const ray_target = ray_host.ptr<float>();
            float* const tangent_target = upsampled_host.ptr<float>();
            for_each_row(static_cast<int>(oh), [&](const int y) {
                for (std::size_t x = 0; x < ow; ++x) {
                    const auto pixel = dense_map::convex_upsample_at(low, logits, lh, lw, up_factor, static_cast<int>(x), y);
                    const std::size_t index = static_cast<std::size_t>(y) * ow + x;
                    std::ranges::copy(pixel.tangent, tangent_target + index * 2);
                    ray_target[index * 3 + 0] = pixel.ray.x;
                    ray_target[index * 3 + 1] = pixel.ray.y;
                    ray_target[index * 3 + 2] = pixel.ray.z;
                }
            });
            rays.copy_from(ray_host);
            tangent.copy_from(upsampled_host);
            return {std::move(rays), std::move(tangent)};
        }
        pin_operands({&t_c, &w_c});
        const cudaStream_t stream = prepare_inputs_for_stream({&t_c, &w_c}, rays.stream());
        rays.set_stream(stream);
        tangent.set_stream(stream);
        kernels::convex_upsample_expmap(t_c.ptr<float>(), w_c.ptr<float>(), rays.ptr<float>(),
                                        tangent.ptr<float>(), lh, lw, up_factor, stream);
        return {std::move(rays), std::move(tangent)};
    }

} // namespace lfs::core::nn

#if !LFS_HAS_CUDA
namespace lfs::core::nn::kernels {
    namespace {
        [[noreturn]] void unavailable() {
            throw std::runtime_error("CUDA neural-network kernels are unavailable in this build");
        }
    } // namespace

#define LFS_CUDA_NN_UNAVAILABLE(name, ...) \
    void name(__VA_ARGS__) { unavailable(); }

    LFS_CUDA_NN_UNAVAILABLE(gemm, const void*, const void*, void*, int, int, int, long long,
                            long long, long long, int, bool, bool, const void*, int, DataType,
                            cudaStream_t, bool, const void*, const void*, int, int)
    void conv2d_implicit(const void*, const void*, const void*, const void*, void*, void*,
                         int, int, int, int, int, int, int, int, int,
                         int, int, int, int, int, int, int, int, DataType, cudaStream_t) {
        unavailable();
    }
    std::size_t conv2d_weight_scratch_bytes(int, int, DataType) { unavailable(); }
    LFS_CUDA_NN_UNAVAILABLE(layer_norm, const void*, const void*, const void*, void*, int, int,
                            float, DataType, cudaStream_t)
    LFS_CUDA_NN_UNAVAILABLE(rms_norm, const void*, const void*, void*, int, int, float, DataType,
                            cudaStream_t)
    LFS_CUDA_NN_UNAVAILABLE(softmax, const void*, const void*, void*, int, int, long long,
                            long long, bool, DataType, cudaStream_t)
    LFS_CUDA_NN_UNAVAILABLE(attention, const void*, const void*, const void*, const void*, void*,
                            int, int, int, int, int, float, long long, long long, long long,
                            long long, bool, DataType, cudaStream_t, bool)
    void im2col(const void*, void*, int, int, int, int, int, int, int, int,
                int, int, int, int, int, int, int, int, int, DataType, cudaStream_t) {
        unavailable();
    }
    void col2im(const void*, void*, int, int, int, int, int, int, int, int,
                int, int, int, int, int, int, int, int, DataType, cudaStream_t) {
        unavailable();
    }
    LFS_CUDA_NN_UNAVAILABLE(resize2d, const void*, void*, int, int, int, int, int, int, int, int,
                            DataType, cudaStream_t)
    LFS_CUDA_NN_UNAVAILABLE(max_pool2d, const void*, void*, int, int, int, int, int, int, int, int,
                            int, int, int, int, DataType, cudaStream_t)
    LFS_CUDA_NN_UNAVAILABLE(avg_pool2d, const void*, void*, int, int, int, int, int, int, int, int,
                            int, int, int, int, bool, DataType, cudaStream_t)
    LFS_CUDA_NN_UNAVAILABLE(gelu, const void*, void*, std::size_t, int, DataType, cudaStream_t)
    LFS_CUDA_NN_UNAVAILABLE(silu, const void*, void*, std::size_t, DataType, cudaStream_t)
    LFS_CUDA_NN_UNAVAILABLE(relu, const void*, void*, std::size_t, DataType, cudaStream_t)
    LFS_CUDA_NN_UNAVAILABLE(sigmoid, const void*, void*, std::size_t, DataType, cudaStream_t)
    LFS_CUDA_NN_UNAVAILABLE(window_partition_2d, const void*, void*, int, int, int, int, int, int,
                            int, DataType, cudaStream_t)
    LFS_CUDA_NN_UNAVAILABLE(window_unpartition_2d, const void*, void*, int, int, int, int, int,
                            int, int, DataType, cudaStream_t)
    LFS_CUDA_NN_UNAVAILABLE(fourier_pe_coords, const void*, const void*, void*, int, int, DataType,
                            cudaStream_t)
    LFS_CUDA_NN_UNAVAILABLE(fourier_pe_grid, const void*, void*, int, int, int, DataType,
                            cudaStream_t)
    LFS_CUDA_NN_UNAVAILABLE(channel_bias, void*, const void*, int, int, int, DataType,
                            cudaStream_t)
    LFS_CUDA_NN_UNAVAILABLE(split_qkv, const void*, void*, void*, void*, int, int, int, int,
                            DataType, cudaStream_t)
    LFS_CUDA_NN_UNAVAILABLE(split_qkv_window_2d, const void*, void*, void*, void*, int, int, int,
                            int, int, int, int, int, const void*, DataType, cudaStream_t)
    LFS_CUDA_NN_UNAVAILABLE(merge_heads, const void*, void*, int, int, int, int, DataType,
                            cudaStream_t)
    void merge_heads_unwindow_2d(const void*, void*, int, int, int, int, int, int, int, int,
                                 DataType, cudaStream_t) { unavailable(); }
    LFS_CUDA_NN_UNAVAILABLE(max_pool_heads_2d, const void*, void*, int, int, int, int, int,
                            DataType, cudaStream_t)
    LFS_CUDA_NN_UNAVAILABLE(max_pool2d_bhwc, const void*, void*, int, int, int, int, DataType,
                            cudaStream_t)
    LFS_CUDA_NN_UNAVAILABLE(uv_grid, void*, int, int, float, float, float, float, DataType,
                            cudaStream_t)
    LFS_CUDA_NN_UNAVAILABLE(layer_norm_2d, const void*, const void*, const void*, void*, int, int, int, int,
                            float, DataType, cudaStream_t)
    LFS_CUDA_NN_UNAVAILABLE(bool_mask_to_u8, const bool*, const bool*, std::uint8_t*, std::size_t, bool,
                            cudaStream_t)
    LFS_CUDA_NN_UNAVAILABLE(depth_to_normal, const float*, const float*, float*, int, int, float, float, float,
                            float, float, cudaStream_t, int)
    LFS_CUDA_NN_UNAVAILABLE(suppress_depth_edges, const float*, const float*, float*, int, int, float, float,
                            cudaStream_t, int)
    LFS_CUDA_NN_UNAVAILABLE(convex_upsample_expmap, const float*, const float*, float*, float*, int, int, int,
                            cudaStream_t)
    LFS_CUDA_NN_UNAVAILABLE(round_bfloat16, const float*, float*, size_t, cudaStream_t)
    LFS_CUDA_NN_UNAVAILABLE(dilate_binary_disk, const float*, float*, float*, int, int, int, int,
                            cudaStream_t)
    LFS_CUDA_NN_UNAVAILABLE(fill_small_background, const float*, float*, int, int, int, float,
                            cudaStream_t)
    LFS_CUDA_NN_UNAVAILABLE(remove_small_foreground, const float*, float*, int, int, int, float,
                            cudaStream_t)
    LFS_CUDA_NN_UNAVAILABLE(rotary_embedding_2d, const void*, void*, int, int, int, int, int, int,
                            DataType, cudaStream_t)
    void depthwise_conv2d(const void*, const void*, const void*, void*, int, int, int, int, int, int, int, int,
                          int, int, int, int, int, int, int, DataType, cudaStream_t) {
        unavailable();
    }
    LFS_CUDA_NN_UNAVAILABLE(resize_bilinear_antialiased_axis, const void*, void*, int, int, int, int,
                            int, bool, DataType, cudaStream_t)
    LFS_CUDA_NN_UNAVAILABLE(residual_scale, const void*, const void*, const void*, void*, int, int,
                            DataType, cudaStream_t)

#undef LFS_CUDA_NN_UNAVAILABLE
} // namespace lfs::core::nn::kernels
#endif
