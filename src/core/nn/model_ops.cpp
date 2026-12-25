/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "model_ops.hpp"

#include "core/assert.hpp"
#include "core/cuda_error.hpp"
#include "core/cuda_error_typed.hpp"
#include "core/nn/ops.hpp"
#include "core/tensor_backend.hpp"
#include "core/tensor_completion.hpp"
#include "core/tensor_cuda_interop.hpp"
#include "core/tensor_execution.hpp"
#include "nn_kernels.hpp"
#include "portable_ops.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

namespace lfs::core::nn::model_ops {
    namespace {
        constexpr int kWindow = 7;
        constexpr int kHeadDim = 256;
        constexpr int kPoints = 4;
        constexpr int kDeformableHeads = 8;

        // Never true in a build without CUDA, where no tensor can live on that backend.
        bool runs_fused(const Tensor& tensor) {
#if LFS_HAS_CUDA
            return gpu_backend_of(tensor) == GpuBackend::CUDA;
#else
            (void)tensor;
            return false;
#endif
        }

        Tensor fp32(const Tensor& tensor) {
            return tensor.dtype() == DataType::Float32 ? tensor.contiguous()
                                                       : tensor.to(DataType::Float32).contiguous();
        }

        int padded(const std::size_t extent, const int multiple) {
            return (static_cast<int>(extent) + multiple - 1) / multiple * multiple;
        }

        Tensor pad_bhwc(const Tensor& x, const int multiple) {
            const auto h = x.size(1), w = x.size(2);
            const auto hp = static_cast<std::size_t>(padded(h, multiple)), wp = static_cast<std::size_t>(padded(w, multiple));
            if (h == hp && w == wp)
                return x;
            auto out = Tensor::empty_like(x, TensorShape{x.size(0), hp, wp, x.size(3)}, x.dtype());
            out.zero_();
            out.slice(1, 0, h).slice(2, 0, w).copy_from(x);
            return out;
        }

        Tensor roll_bhwc(const Tensor& x, const int shift) {
            const auto roll = [&](const Tensor& value, const std::size_t dim) {
                const auto n = value.size(dim);
                const auto offset = static_cast<std::size_t>((shift % int(n) + int(n)) % int(n));
                if (!offset)
                    return value;
                return Tensor::cat({value.slice(dim, n - offset, n), value.slice(dim, 0, n - offset)}, int(dim));
            };
            return roll(roll(x, 1), 2);
        }

        // [1, N, heads * d] -> [heads, N, d]
        Tensor split_heads(const Tensor& x, const int heads) {
            const int n = static_cast<int>(x.size(1)), d = static_cast<int>(x.size(2)) / heads;
            return fp32(x).reshape({n, heads, d}).permute({1, 0, 2}).contiguous();
        }

        Tensor join_heads(const Tensor& x, const DataType dtype) {
            const int heads = static_cast<int>(x.size(0)), n = static_cast<int>(x.size(1)), d = static_cast<int>(x.size(2));
            return x.permute({1, 0, 2}).contiguous().reshape({1, n, heads * d}).to(dtype);
        }

#if LFS_HAS_CUDA
        // Output of a fused kernel, written on the stream that follows all of its inputs.
        cudaStream_t prepare(const std::initializer_list<const Tensor*> inputs, const std::initializer_list<Tensor*> outputs) {
            const cudaStream_t stream = prepare_inputs_for_stream(inputs, getCurrentCUDAStream());
            for (Tensor* const output : outputs)
                output->set_stream(stream);
            return stream;
        }

        Tensor& reuse(Tensor& slot, const TensorShape& shape, const DataType dtype) {
            if (!slot.is_valid() || slot.shape() != shape || slot.dtype() != dtype)
                slot = Tensor::empty(shape, Device::GPU, dtype);
            return slot;
        }

        kernels::DeformableLevels deformable_levels(const SpatialShapes& shapes) {
            kernels::DeformableLevels levels;
            levels.count = static_cast<int>(shapes.size());
            long long offset = 0;
            for (std::size_t level = 0; level < shapes.size(); ++level) {
                levels.height[level] = shapes[level].first;
                levels.width[level] = shapes[level].second;
                levels.offset[level] = offset;
                offset += static_cast<long long>(shapes[level].first) * shapes[level].second;
            }
            return levels;
        }
#endif
    } // namespace

    bool same_backend(const Tensor& a, const Tensor& b) {
        return gpu_backend_of(a) == gpu_backend_of(b);
    }

    void release_unused_pool_memory() {
#if LFS_HAS_CUDA && CUDART_VERSION >= 11020
        if (TensorExecutionTarget::current().backend() != GpuBackend::CUDA)
            return;
        int device = 0;
        LFS_CUDA_CHECK(cudaGetDevice(&device));
        cudaMemPool_t pool = nullptr;
        LFS_CUDA_CHECK(cudaDeviceGetDefaultMemPool(&pool, device));
        std::uint64_t zero = 0;
        LFS_CUDA_CHECK(cudaMemPoolSetAttribute(pool, cudaMemPoolAttrReleaseThreshold, &zero));
#endif
    }

    ArenaCloser::~ArenaCloser() {
        arena.end();
        if (!trimmed && arena.capacity() > 0) {
            release_unused_pool_memory();
            trimmed = true;
        }
    }

    void recapture(Tensor& slot, const Tensor& src, const std::optional<cudaStream_t> stream) {
        if (!slot.is_valid() || slot.dtype() != src.dtype() || slot.device() != src.device() ||
            slot.shape() != src.shape() || !same_backend(slot, src)) {
            slot = src.clone();
            return;
        }
        if (!runs_fused(src)) {
            slot.copy_from(src);
            return;
        }
#if LFS_HAS_CUDA
        const cudaStream_t target = stream.value_or(src.stream());
        slot.set_stream(target);
        if (slot.data_ptr() != src.data_ptr() && src.bytes() > 0) {
            LFS_CUDA_CHECK(cudaMemcpyAsync(slot.data_ptr(), src.data_ptr(), src.bytes(),
                                           cudaMemcpyDeviceToDevice, target));
        }
#else
        (void)stream;
#endif
    }

    Tensor concat_contiguous(const Tensor& a, const Tensor& b, int dim) {
        LFS_ASSERT_MSG(a.is_valid() && b.is_valid(), "concat requires valid tensors");
        LFS_ASSERT_MSG(a.dtype() == b.dtype() && a.device() == b.device() && same_backend(a, b),
                       "concat dtype/device mismatch");
        LFS_ASSERT_MSG(a.ndim() == b.ndim() && a.ndim() >= 1, "concat rank mismatch");
        if (dim < 0) {
            dim += static_cast<int>(a.ndim());
        }
        LFS_ASSERT_MSG(dim >= 0 && dim < static_cast<int>(a.ndim()), "concat dim out of range");
        std::vector<std::size_t> out_dims;
        out_dims.reserve(a.ndim());
        for (std::size_t i = 0; i < a.ndim(); ++i) {
            if (static_cast<int>(i) == dim) {
                out_dims.push_back(a.shape()[i] + b.shape()[i]);
                continue;
            }
            LFS_ASSERT_MSG(a.shape()[i] == b.shape()[i], "concat tensors differ on a non-cat dim");
            LFS_ASSERT_MSG(static_cast<int>(i) > dim || a.shape()[i] == 1,
                           "concat_contiguous requires unit leading dims (batch=1)");
            out_dims.push_back(a.shape()[i]);
        }
        if (!runs_fused(a)) {
            return Tensor::cat({a, b}, dim);
        }
#if LFS_HAS_CUDA
        const auto a_c = a.contiguous();
        const auto b_c = b.contiguous();
        auto out = Tensor::empty(TensorShape(out_dims), a_c.device(), a_c.dtype());
        const cudaStream_t stream = a_c.stream();
        out.set_stream(stream);
        LFS_CUDA_CHECK(cudaMemcpyAsync(out.data_ptr(), a_c.data_ptr(), a_c.bytes(),
                                       cudaMemcpyDeviceToDevice, stream));
        LFS_CUDA_CHECK(cudaMemcpyAsync(static_cast<char*>(out.data_ptr()) + a_c.bytes(), b_c.data_ptr(),
                                       b_c.bytes(), cudaMemcpyDeviceToDevice, stream));
        return out;
#else
        return {};
#endif
    }

    void wait_for(const Tensor& tensor) {
        TensorCompletion completion;
        completion.include(tensor);
        completion.wait();
    }

    lfs::Result<void> synchronize(const cudaStream_t stream, const std::string_view message, const SourceSite site) {
#if LFS_HAS_CUDA
        if (TensorExecutionTarget::current().backend() != GpuBackend::CUDA)
            return {};
        record_cuda_breadcrumb("cudaStreamSynchronize(stream)", site.file_name(), int(site.line()), stream);
        const auto state = prepare_cuda_check("cudaStreamSynchronize(stream)", site, stream);
        const auto status = cudaStreamSynchronize(stream);
        if (status != cudaSuccess || cuda_sync_debug_enabled()) [[unlikely]] {
            const auto completion = complete_cuda_check(status, state);
            if (completion.effective_error != cudaSuccess) [[unlikely]]
                return lfs::Result<void>::failure(
                    make_cuda_error(status, state, completion, "cudaStreamSynchronize(stream)", message, site));
        }
#else
        (void)stream;
        (void)message;
        (void)site;
#endif
        return {};
    }

    void follow(const cudaStream_t stream, const Tensor& tensor) {
        if (runs_fused(tensor) && tensor.stream() != stream)
            waitForCUDAStream(stream, tensor.stream());
    }

    Tensor conv3x3_weight_taps(const Tensor& weight) {
#if LFS_HAS_CUDA
        if (!runs_fused(weight) || weight.dtype() != DataType::Float16 || weight.ndim() != 4 || weight.size(2) != 3 ||
            weight.size(3) != 3 || weight.size(1) % 8 != 0 || !kernels::conv3x3_mma_available())
            return {};
        auto taps = Tensor::empty(TensorShape{9, weight.size(0), weight.size(1)}, weight.device(), weight.dtype());
        const cudaStream_t stream = prepare({&weight}, {&taps});
        kernels::conv3x3_weight_taps(weight.data_ptr(), taps.data_ptr(), static_cast<int>(weight.size(0)),
                                     static_cast<int>(weight.size(1)), stream);
        return taps;
#else
        (void)weight;
        return {};
#endif
    }

    Tensor normalize_rgb(const Tensor& image, const Tensor& mean, const Tensor& stddev, const DataType dtype) {
        LFS_ASSERT_MSG(image.is_valid() && image.ndim() == 4 && image.size(0) >= 1 && image.size(1) == 3 &&
                           image.dtype() == DataType::Float32,
                       "RGB normalization expects Float32 [B, 3, H, W] images");
        LFS_ASSERT_MSG(mean.numel() == 3 && stddev.numel() == 3 && mean.dtype() == DataType::Float32 &&
                           stddev.dtype() == DataType::Float32,
                       "RGB normalization expects three Float32 means and deviations");
        if (!runs_fused(image))
            return image.sub(mean.reshape({1, 3, 1, 1})).div(stddev.reshape({1, 3, 1, 1})).to(dtype);
#if LFS_HAS_CUDA
        const Tensor source = image.contiguous(), mean_c = mean.contiguous(), stddev_c = stddev.contiguous();
        auto out = Tensor::empty(source.shape(), source.device(), dtype);
        const cudaStream_t stream = prepare({&source, &mean_c, &stddev_c}, {&out});
        kernels::normalize_rgb(source.ptr<float>(), mean_c.ptr<float>(), stddev_c.ptr<float>(), out.data_ptr(),
                               static_cast<int>(source.size(2) * source.size(3)), dtype, stream,
                               static_cast<int>(source.size(0)));
        return out;
#else
        return {};
#endif
    }

    Tensor resize_bicubic_scaled(const Tensor& input, const int height, const int width, const float inverse_scale_h,
                                 const float inverse_scale_w) {
        LFS_ASSERT_MSG(input.is_valid() && input.ndim() == 4 && height > 0 && width > 0, "Scaled resize expects NCHW");
        if (!runs_fused(input))
            return portable::resize_bicubic_scaled(input, height, width, inverse_scale_h, inverse_scale_w);
#if LFS_HAS_CUDA
        const Tensor source = input.contiguous();
        auto out = Tensor::empty(TensorShape{source.size(0), source.size(1), static_cast<std::size_t>(height), static_cast<std::size_t>(width)},
                                 source.device(), source.dtype());
        const cudaStream_t stream = prepare({&source}, {&out});
        kernels::resize2d_scaled(source.data_ptr(), out.data_ptr(), static_cast<int>(source.size(0)),
                                 static_cast<int>(source.size(1)), static_cast<int>(source.size(2)),
                                 static_cast<int>(source.size(3)), height, width, static_cast<int>(ResizeMode::Cubic),
                                 inverse_scale_h, inverse_scale_w, source.dtype(), stream);
        return out;
#else
        return {};
#endif
    }

    Tensor layer_norm_welford(const Tensor& x, const Tensor& weight, const Tensor& bias, const float eps,
                              const DataType dtype) {
        LFS_ASSERT_MSG(x.ndim() == 3 && x.size(2) % 4 == 0 && x.dtype() == DataType::Float32 &&
                           weight.dtype() == DataType::Float32 && bias.dtype() == DataType::Float32,
                       "Float32 transformer norm shape or dtype mismatch");
        LFS_ASSERT_MSG(dtype == DataType::Float32 || dtype == DataType::Float16,
                       "Float32 transformer norm stores Float32 or Float16");
        if (!runs_fused(x))
            return layer_norm(x, weight, bias, eps).to(dtype);
#if LFS_HAS_CUDA
        const Tensor source = x.contiguous();
        auto out = Tensor::empty(source.shape(), source.device(), dtype);
        const cudaStream_t stream = prepare({&source, &weight, &bias}, {&out});
        const int rows = static_cast<int>(source.size(0) * source.size(1)), cols = static_cast<int>(source.size(2));
        if (dtype == DataType::Float16)
            kernels::layer_norm_fp32_welford_to_fp16(source.ptr<float>(), weight.ptr<float>(), bias.ptr<float>(),
                                                     out.data_ptr(), rows, cols, eps, stream);
        else
            kernels::layer_norm_fp32_welford(source.ptr<float>(), weight.ptr<float>(), bias.ptr<float>(),
                                             out.ptr<float>(), rows, cols, eps, stream);
        return out;
#else
        return {};
#endif
    }

    Tensor add_scaled_residual(const Tensor& x, const Tensor& residual, const Tensor& gamma,
                               const Tensor* const slot) {
        LFS_ASSERT_MSG(x.is_valid() && x.dtype() == DataType::Float32 && x.numel() > 0 &&
                           residual.numel() == x.numel() && gamma.dtype() == DataType::Float32 &&
                           gamma.numel() == x.size(x.ndim() - 1),
                       "Scaled residual expects a Float32 state, an equally large residual and one factor per channel");
        if (!runs_fused(x) || residual.dtype() != DataType::Float16)
            return x.add(residual.reshape(x.shape()).to(DataType::Float32).mul(gamma));
#if LFS_HAS_CUDA
        const Tensor source = x.contiguous(), addend = residual.contiguous(), factors = gamma.contiguous();
        const bool fits = slot != nullptr && slot->is_valid() && slot->dtype() == DataType::Float32 &&
                          slot->device() == source.device() && slot->shape() == source.shape() &&
                          same_backend(*slot, source) && slot->is_contiguous();
        Tensor out = fits ? *slot : Tensor::empty(source.shape(), source.device(), DataType::Float32);
        const cudaStream_t stream = prepare({&source, &addend, &factors}, {&out});
        const auto cols = source.size(source.ndim() - 1);
        kernels::residual_add_scaled_fp16_to_fp32(source.ptr<float>(), addend.data_ptr(), factors.ptr<float>(),
                                                  out.ptr<float>(), static_cast<int>(source.numel() / cols),
                                                  static_cast<int>(cols), stream);
        return out;
#else
        (void)slot;
        return {};
#endif
    }

    void embed_tokens(const Tensor& class_token, const Tensor& tokens, const Tensor& positions, Tensor& slot) {
        LFS_ASSERT_MSG(tokens.is_valid() && tokens.ndim() == 3 && class_token.numel() == tokens.size(2) &&
                           positions.numel() == (tokens.size(1) + 1) * tokens.size(2) &&
                           class_token.dtype() == tokens.dtype() && positions.dtype() == tokens.dtype() &&
                           same_backend(class_token, tokens) && same_backend(positions, tokens),
                       "Token embedding expects matching class token, tokens and position embedding");
        const auto batch = tokens.size(0), count = tokens.size(1), channels = tokens.size(2);
        const TensorShape shape{batch, count + 1, channels};
        if (!slot.is_valid() || slot.shape() != shape || slot.dtype() != tokens.dtype() ||
            slot.device() != tokens.device() || !same_backend(slot, tokens))
            slot = Tensor::empty_like(tokens, shape, tokens.dtype());
        if (!runs_fused(tokens)) {
            const Tensor added = positions.reshape(TensorShape{1, count + 1, channels});
            slot.slice(1, 0, 1).copy_from(class_token.reshape(TensorShape{1, 1, channels})
                                              .add(added.slice(1, 0, 1))
                                              .expand(TensorShape{batch, 1, channels}));
            slot.slice(1, 1, count + 1).copy_from(tokens.add(added.slice(1, 1, count + 1)));
            return;
        }
#if LFS_HAS_CUDA
        const Tensor cls = class_token.contiguous(), patches = tokens.contiguous(), added = positions.contiguous();
        const cudaStream_t stream = prepare({&cls, &patches, &added}, {&slot});
        kernels::concat_cls_add_pe(cls.data_ptr(), patches.data_ptr(), added.data_ptr(), slot.data_ptr(),
                                   static_cast<int>(batch), static_cast<int>(count), static_cast<int>(channels),
                                   tokens.dtype(), stream);
#endif
    }

    void scale_items(Tensor& data, const std::vector<float>& factors) {
        LFS_ASSERT_MSG(data.is_valid() && data.dtype() == DataType::Float32 && data.ndim() >= 1 &&
                           data.size(0) == factors.size(),
                       "Item scaling expects Float32 data with one factor per item");
        std::vector<std::size_t> broadcast(data.ndim(), 1);
        broadcast[0] = factors.size();
        const Tensor scales =
            Tensor::from_vector(factors, TensorShape(broadcast), Device::CPU).to(Device::GPU);
        if (!runs_fused(data)) {
            data = data.mul(scales);
            return;
        }
#if LFS_HAS_CUDA
        data = data.contiguous();
        const cudaStream_t stream = prepare({&data, &scales}, {&data});
        kernels::scale_batch_slices_f32(data.ptr<float>(), scales.ptr<float>(), static_cast<int>(data.size(0)),
                                        static_cast<int>(data.numel() / data.size(0)), stream);
#endif
    }

    Tensor linear_split_k(const Tensor& x, const Tensor& weight, const Tensor& bias) {
        if (!runs_fused(x) || x.dtype() != DataType::Float16 || x.ndim() != 3 || x.size(0) != 1 || x.size(2) % 64 != 0)
            return gemm(x, weight, false, true, &bias);
#if LFS_HAS_CUDA
        const Tensor source = x.contiguous();
        auto out = Tensor::empty(TensorShape{1, source.size(1), weight.size(0)}, source.device(), source.dtype());
        const cudaStream_t stream = prepare({&source, &weight, &bias}, {&out});
        kernels::gemm_fp16_splitk2(source.data_ptr(), weight.data_ptr(), bias.data_ptr(), out.data_ptr(),
                                   static_cast<int>(source.size(1)), static_cast<int>(weight.size(0)),
                                   static_cast<int>(source.size(2)), stream);
        return out;
#else
        return {};
#endif
    }

    SingleMask select_single_mask(const Tensor& low_res, const Tensor& iou, const float stability_delta,
                                  const float min_stability, Tensor& index_scratch) {
        LFS_ASSERT_MSG(low_res.ndim() == 4 && low_res.size(0) == 1 && low_res.size(1) == 4 && iou.numel() == 4,
                       "Mask selection expects four candidates");
        const auto height = low_res.size(2), width = low_res.size(3);
        if (!runs_fused(low_res)) {
            const Tensor first = fp32(low_res.slice(1, 0, 1));
            const auto intersection = first.gt(stability_delta).count_nonzero();
            const auto all = first.gt(-stability_delta).count_nonzero();
            int chosen = 0;
            if (all > 0 && static_cast<float>(intersection) / static_cast<float>(all) < min_stability) {
                const Tensor scores = fp32(iou).cpu();
                const float* const score = scores.ptr<float>();
                chosen = 1;
                for (int candidate = 2; candidate < 4; ++candidate)
                    if (score[candidate] > score[chosen])
                        chosen = candidate;
            }
            const auto index = static_cast<std::size_t>(chosen);
            return {fp32(low_res.slice(1, index, index + 1)).reshape(TensorShape{1, height, width}).clone(),
                    fp32(iou).reshape({4}).slice(0, index, index + 1).clone()};
        }
#if LFS_HAS_CUDA
        const Tensor masks = low_res.contiguous(), scores = iou.contiguous();
        SingleMask out{Tensor::empty(TensorShape{1, height, width}, masks.device(), DataType::Float32),
                       Tensor::empty(TensorShape{1}, masks.device(), DataType::Float32)};
        reuse(index_scratch, TensorShape{1}, DataType::Int32);
        const cudaStream_t stream = prepare({&masks, &scores}, {&out.logits, &out.iou, &index_scratch});
        kernels::sam2_select_single_mask(masks.data_ptr(), scores.data_ptr(), out.logits.ptr<float>(),
                                         out.iou.ptr<float>(), index_scratch.ptr<int>(),
                                         static_cast<int>(height * width), stability_delta, min_stability,
                                         masks.dtype(), stream);
        return out;
#else
        (void)index_scratch;
        return {};
#endif
    }

    SingleMask select_better_mask(const Tensor& logits_a, const Tensor& iou_a, const Tensor& logits_b,
                                  const Tensor& iou_b) {
        LFS_ASSERT_MSG(logits_a.shape() == logits_b.shape() && logits_a.dtype() == DataType::Float32 &&
                           logits_b.dtype() == DataType::Float32 && iou_a.numel() == 1 && iou_b.numel() == 1 &&
                           iou_a.dtype() == DataType::Float32 && iou_b.dtype() == DataType::Float32,
                       "Mask comparison expects equal Float32 masks with one score each");
        if (!runs_fused(logits_a)) {
            const Tensor score_a = iou_a.cpu(), score_b = iou_b.cpu();
            const float a = *score_a.ptr<float>(), b = *score_b.ptr<float>();
            return {b > a ? logits_b : logits_a, std::isnan(b) || b > a ? iou_b.reshape({1}) : iou_a.reshape({1})};
        }
#if LFS_HAS_CUDA
        const Tensor low_a = logits_a.contiguous(), low_b = logits_b.contiguous();
        const Tensor score_a = iou_a.contiguous(), score_b = iou_b.contiguous();
        SingleMask out{Tensor::empty(low_a.shape(), low_a.device(), DataType::Float32),
                       Tensor::empty(TensorShape{1}, low_a.device(), DataType::Float32)};
        const cudaStream_t stream = prepare({&low_a, &low_b, &score_a, &score_b}, {&out.logits, &out.iou});
        kernels::select_better_mask_f32(low_a.ptr<float>(), score_a.ptr<float>(), low_b.ptr<float>(),
                                        score_b.ptr<float>(), out.logits.ptr<float>(), out.iou.ptr<float>(),
                                        static_cast<int>(low_a.numel()), stream);
        return out;
#else
        return {};
#endif
    }

    VideoScalars read_video_scalars(const Tensor& low_res, const Tensor& iou, const Tensor& object_score,
                                    const bool all_candidates, Tensor& host_scratch, Tensor& device_scratch) {
        const Tensor scores = fp32(iou), object = fp32(object_score);
        const std::size_t count = all_candidates ? 4 : 1;
        LFS_ASSERT_MSG(scores.numel() >= count && object.numel() >= 1 && (!all_candidates || low_res.size(1) == 4),
                       "SAM2 decoder scalars have an unexpected shape");
        VideoScalars out;
        if (!runs_fused(low_res)) {
            const Tensor score_host = scores.cpu(), object_host = object.cpu();
            std::copy_n(score_host.ptr<float>(), count, out.iou.begin());
            out.object_score = *object_host.ptr<float>();
            const auto pixels = static_cast<float>(low_res.size(2) * low_res.size(3));
            for (std::size_t candidate = 0; all_candidates && candidate < count; ++candidate)
                out.areas[candidate] =
                    static_cast<float>(fp32(low_res.slice(1, candidate, candidate + 1)).gt(0.0f).count_nonzero()) / pixels;
            return out;
        }
#if LFS_HAS_CUDA
        if (!host_scratch.is_valid())
            host_scratch = Tensor::empty(TensorShape{9}, Device::CPU, DataType::Float32, /*pinned=*/true);
        reuse(device_scratch, TensorShape{4}, DataType::Float32);
        float* const host = host_scratch.ptr<float>();
        const Tensor masks = all_candidates ? low_res.contiguous() : low_res;
        const cudaStream_t stream = prepare({&masks, &scores, &object}, {&device_scratch});
        if (all_candidates) {
            kernels::sam2_candidate_areas(masks.data_ptr(), device_scratch.ptr<float>(), 4,
                                          static_cast<int>(masks.size(2) * masks.size(3)), masks.dtype(), stream);
            LFS_CUDA_CHECK(cudaMemcpyAsync(host + 4, device_scratch.ptr<float>(), 4 * sizeof(float),
                                           cudaMemcpyDeviceToHost, stream));
        }
        LFS_CUDA_CHECK(cudaMemcpyAsync(host, scores.ptr<float>(), count * sizeof(float), cudaMemcpyDeviceToHost, stream));
        LFS_CUDA_CHECK(cudaMemcpyAsync(host + 8, object.ptr<float>(), sizeof(float), cudaMemcpyDeviceToHost, stream));
        LFS_CUDA_CHECK(cudaStreamSynchronize(stream));
        std::copy_n(host, count, out.iou.begin());
        if (all_candidates)
            std::copy_n(host + 4, 4, out.areas.begin());
        out.object_score = host[8];
#else
        (void)host_scratch;
        (void)device_scratch;
#endif
        return out;
    }

    Tensor shift_window_partition(const Tensor& x, const int shift, const Tensor& order) {
        LFS_ASSERT_MSG(x.ndim() == 4 && x.size(0) == 1, "Window partition expects one BHWC image");
        const int hp = padded(x.size(1), kWindow), wp = padded(x.size(2), kWindow), channels = static_cast<int>(x.size(3));
        if (!runs_fused(x)) {
            auto windows = window_partition_2d(roll_bhwc(pad_bhwc(x, kWindow), -shift), kWindow)
                               .windows.reshape({-1, kWindow * kWindow, channels});
            return order.is_valid() ? windows.index_select(0, order) : windows;
        }
#if LFS_HAS_CUDA
        const Tensor source = x.contiguous();
        auto out = Tensor::empty(TensorShape{static_cast<std::size_t>(hp / kWindow) * (wp / kWindow), kWindow * kWindow, source.size(3)},
                                 source.device(), source.dtype());
        const cudaStream_t stream = order.is_valid() ? prepare({&source, &order}, {&out}) : prepare({&source}, {&out});
        kernels::swin_shift_window_partition(source.data_ptr(), out.data_ptr(), static_cast<int>(source.size(1)),
                                             static_cast<int>(source.size(2)), hp, wp, channels, shift,
                                             order.is_valid() ? order.ptr<int>() : nullptr, source.dtype(), stream);
        return out;
#else
        return {};
#endif
    }

    Tensor unwindow_shift_add(const Tensor& windows, const Tensor& residual, const int shift, const Tensor& restore) {
        LFS_ASSERT_MSG(residual.ndim() == 4 && residual.size(0) == 1 && windows.dtype() == residual.dtype(),
                       "Window merge expects one BHWC residual");
        const int height = static_cast<int>(residual.size(1)), width = static_cast<int>(residual.size(2));
        const int hp = padded(residual.size(1), kWindow), wp = padded(residual.size(2), kWindow);
        const int channels = static_cast<int>(residual.size(3));
        if (!runs_fused(windows)) {
            const Tensor ordered = restore.is_valid() ? windows.index_select(0, restore) : windows;
            const Tensor merged = roll_bhwc(window_unpartition_2d(ordered.contiguous().reshape({-1, kWindow, kWindow, channels}),
                                                                  kWindow, 0, 0, hp, wp),
                                            shift);
            return residual + merged.slice(1, 0, height).slice(2, 0, width);
        }
#if LFS_HAS_CUDA
        const Tensor source = windows.contiguous(), base = residual.contiguous();
        auto out = Tensor::empty(base.shape(), base.device(), base.dtype());
        const cudaStream_t stream = restore.is_valid() ? prepare({&source, &base, &restore}, {&out})
                                                       : prepare({&source, &base}, {&out});
        kernels::swin_unwindow_shift_add(source.data_ptr(), base.data_ptr(), out.data_ptr(), height, width, hp, wp,
                                         channels, shift, restore.is_valid() ? restore.ptr<int>() : nullptr,
                                         base.dtype(), stream);
        return out;
#else
        return {};
#endif
    }

    Tensor merge_patches_2x2(const Tensor& x) {
        LFS_ASSERT_MSG(x.ndim() == 4 && x.size(0) == 1, "Patch merging expects one BHWC image");
        if (!runs_fused(x)) {
            const Tensor even = pad_bhwc(x, 2);
            const auto h = even.size(1), w = even.size(2);
            const auto sample = [&](const std::size_t row, const std::size_t column) {
                return even.slice(1, row, h, 2).slice(2, column, w, 2);
            };
            return Tensor::cat({sample(0, 0), sample(1, 0), sample(0, 1), sample(1, 1)}, 3);
        }
#if LFS_HAS_CUDA
        const Tensor source = x.contiguous();
        auto out = Tensor::empty(TensorShape{1, (source.size(1) + 1) / 2, (source.size(2) + 1) / 2, source.size(3) * 4},
                                 source.device(), source.dtype());
        const cudaStream_t stream = prepare({&source}, {&out});
        kernels::swin_downsample_2x2(source.data_ptr(), out.data_ptr(), static_cast<int>(source.size(1)),
                                     static_cast<int>(source.size(2)), static_cast<int>(source.size(3)),
                                     source.dtype(), stream);
        return out;
#else
        return {};
#endif
    }

    std::pair<Tensor, Tensor> bi_attention(const Tensor& vision_query, const Tensor& vision_value,
                                           const Tensor& text_key, const Tensor& text_value, const int heads,
                                           BiAttentionScratch& scratch) {
        const auto spatial = vision_query.size(1), text_len = text_key.size(1);
        LFS_ASSERT_MSG(heads > 0 && vision_query.size(2) == static_cast<std::size_t>(heads * kHeadDim) &&
                           vision_query.shape() == vision_value.shape() && text_key.shape() == text_value.shape() &&
                           text_key.size(2) == vision_query.size(2),
                       "Bidirectional attention projections do not match");
        if (!runs_fused(vision_query)) {
            const Tensor scores = bmm(split_heads(vision_query, heads), split_heads(text_key, heads), false, true);
            const Tensor stabilized = (scores - scores.max()).clamp(-50000.f, 50000.f);
            const Tensor transposed = stabilized.permute({0, 2, 1}).contiguous();
            const Tensor text_scores = (transposed - transposed.max(-1, true)).clamp(-50000.f, 50000.f);
            return {join_heads(bmm(softmax(stabilized), split_heads(text_value, heads)), vision_query.dtype()),
                    join_heads(bmm(softmax(text_scores), split_heads(vision_value, heads)), vision_query.dtype())};
        }
#if LFS_HAS_CUDA
        const auto dtype = vision_query.dtype();
        const auto head_count = static_cast<std::size_t>(heads);
        const int splits = std::clamp(static_cast<int>((spatial + 255) / 256), 1, 64);
        const Tensor qv = vision_query.contiguous(), vv = vision_value.contiguous();
        const Tensor kt = text_key.contiguous(), vt = text_value.contiguous();
        reuse(scratch.scores, TensorShape{head_count, spatial, text_len}, DataType::Float32);
        reuse(scratch.maxima, TensorShape{1 + head_count * text_len}, DataType::Int32);
        reuse(scratch.partial_text, TensorShape{static_cast<std::size_t>(splits), head_count, text_len, kHeadDim + 1}, DataType::Float32);
        reuse(scratch.vision_context, qv.shape(), dtype);
        reuse(scratch.text_context, kt.shape(), dtype);
        const cudaStream_t stream = prepare({&qv, &vv, &kt, &vt}, {&scratch.scores, &scratch.maxima, &scratch.partial_text, &scratch.vision_context, &scratch.text_context});
        kernels::llmdet_fusion_bi_attention(qv.data_ptr(), vv.data_ptr(), kt.data_ptr(), vt.data_ptr(),
                                            scratch.vision_context.data_ptr(), scratch.text_context.data_ptr(),
                                            scratch.scores.ptr<float>(), scratch.maxima.ptr<int>(),
                                            scratch.partial_text.ptr<float>(), static_cast<int>(spatial),
                                            static_cast<int>(text_len), heads, splits, dtype, stream);
        return {scratch.vision_context, scratch.text_context};
#else
        (void)scratch;
        return {};
#endif
    }

    void deformable_attention(const Tensor& value, const Tensor& offsets, const Tensor& logits,
                              const Tensor& reference, const SpatialShapes& shapes, Tensor& out) {
        const int queries = static_cast<int>(offsets.size(1)), spatial = static_cast<int>(value.size(1));
        const int levels = static_cast<int>(shapes.size());
        const bool boxes = reference.size(2) == 4;
        LFS_ASSERT_MSG((boxes || reference.size(2) == 2) && reference.dtype() == DataType::Float32,
                       "Deformable attention expects Float32 centers or boxes");
        if (!runs_fused(value)) {
            const Tensor sampled = fp32(offsets).reshape({1, queries, kDeformableHeads, levels, kPoints, 2});
            const Tensor centers = reference.slice(2, 0, 2).contiguous().reshape({1, queries, 1, 1, 1, 2});
            Tensor locations;
            if (boxes) {
                const Tensor sizes = reference.slice(2, 2, 4).contiguous().reshape({1, queries, 1, 1, 1, 2});
                locations = centers + sampled * sizes * .125f;
            } else {
                std::vector<float> extents;
                for (const auto [height, width] : shapes)
                    extents.insert(extents.end(), {static_cast<float>(width), static_cast<float>(height)});
                const Tensor normalizer = Tensor::from_vector(extents, TensorShape{1, 1, 1, shapes.size(), 1, 2}, Device::CPU).to(Device::GPU);
                locations = centers + sampled / normalizer;
            }
            const Tensor weights = softmax(fp32(logits).reshape({1, queries, kDeformableHeads, levels * kPoints}))
                                       .reshape({1, queries, kDeformableHeads, levels, kPoints});
            const Tensor values = fp32(value).reshape({1, spatial, kDeformableHeads, -1});
            out = nn::deformable_attention(values, locations, weights, shapes).to(value.dtype());
            return;
        }
#if LFS_HAS_CUDA
        const Tensor values = value.contiguous(), sampled = offsets.contiguous(), scores = logits.contiguous();
        const Tensor centers = reference.contiguous();
        reuse(out, TensorShape{1, offsets.size(1), value.size(2)}, value.dtype());
        const cudaStream_t stream = prepare({&values, &sampled, &scores, &centers}, {&out});
        kernels::llmdet_deformable_attention_fused(values.data_ptr(), sampled.data_ptr(), scores.data_ptr(),
                                                   centers.ptr<float>(), out.data_ptr(), 1, spatial, queries,
                                                   deformable_levels(shapes), boxes, value.dtype(), stream);
#endif
    }

} // namespace lfs::core::nn::model_ops
