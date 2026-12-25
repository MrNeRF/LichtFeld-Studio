/* SPDX-FileCopyrightText: 2025 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "backend/backend_driver.hpp"
#include "backend/native_allocation.hpp"
#include "backend/reduction_tuning.hpp"
#include "core/crash_handler.hpp"
#include "core/cuda_error.hpp"
#include "core/detail/fused_pointwise.hpp"
#include "core/detail/tensor_half.hpp"
#include "core/export.hpp"
#include "core/logger.hpp"
#include "core/pinned_memory_allocator.hpp"
#include "core/tensor_cuda_interop.hpp"
#include "core/tensor_trace.hpp"
#include "internal/lazy_config.hpp"
#include "internal/lazy_executor.hpp"
#include "internal/lazy_ir.hpp"
#include "internal/tensor_broadcast.hpp"
#include "internal/tensor_functors.hpp"
#include "internal/tensor_impl.hpp"
#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <cstring>
#include <format>
#include <limits>
#include <numeric>
#include <optional>
#include <string_view>

namespace lfs::core {

    namespace {
        LFS_NO_FP_CONTRACT static void write_host_arange(void* const data,
                                                         const size_t count,
                                                         const float start,
                                                         const float step,
                                                         const DataType dtype) {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
            if (dtype == DataType::Float32) {
                float* const data_ptr = static_cast<float*>(data);
                for (size_t i = 0; i < count; ++i) {
                    data_ptr[i] = start + i * step;
                }
            } else {
                int* const data_ptr = static_cast<int*>(data);
                for (size_t i = 0; i < count; ++i) {
                    data_ptr[i] = static_cast<int>(start + i * step);
                }
            }
        }

        Tensor empty_on_tensor_stream(const TensorShape& shape, Device device, DataType dtype, const Tensor& tensor) {
            if (device != Device::GPU) {
                return internal::allocate_like(tensor, shape, dtype);
            }

            const cudaStream_t execution_stream = prepare_inputs_for_stream({&tensor});
            CUDAStreamGuard guard(execution_stream);
            return internal::allocate_like(tensor, shape, dtype);
        }

        std::optional<std::vector<Tensor>> promote_tensor_list(
            const std::vector<Tensor>& tensors) {
            DataType result_dtype = tensors.front().dtype();
            for (const Tensor& tensor : tensors) {
                result_dtype = promote_dtypes(result_dtype, tensor.dtype());
            }

            const bool needs_promotion = std::any_of(
                tensors.begin(), tensors.end(),
                [result_dtype](const Tensor& tensor) {
                    return tensor.dtype() != result_dtype;
                });
            if (!needs_promotion)
                return std::nullopt;

            std::vector<Tensor> promoted;
            promoted.reserve(tensors.size());
            for (const Tensor& tensor : tensors) {
                promoted.push_back(tensor.dtype() == result_dtype
                                       ? tensor
                                       : tensor.to(result_dtype));
            }
            return promoted;
        }

        struct ReductionPlan {
            std::vector<int> axes;
            std::vector<size_t> output_shape;
            DataType result_dtype = DataType::Float32;
            size_t reduce_count = 1;
        };

        ReductionPlan make_reduction_plan(const TensorShape& shape,
                                          const DataType input_dtype,
                                          const ReduceOp op,
                                          const ReduceArgs& args) {
            const size_t rank = shape.rank();
            LFS_ASSERT_MSG(rank <= static_cast<size_t>(std::numeric_limits<int>::max()),
                           "reduction rank exceeds supported axis index range");

            ReductionPlan plan;
            std::vector<bool> reduced(rank, false);
            if (args.axes.empty()) {
                plan.axes.resize(rank);
                std::iota(plan.axes.begin(), plan.axes.end(), 0);
                std::fill(reduced.begin(), reduced.end(), true);
            } else if (rank == 0) {
                bool scalar_axis_seen = false;
                for (const int axis : args.axes) {
                    const int resolved = detail::resolve_tensor_dim(axis, rank);
                    LFS_ASSERT_MSG(detail::tensor_dim_is_valid(resolved, rank),
                                   std::format("reduce axis {} is out of range for rank {}",
                                               axis, rank));
                    LFS_ASSERT_MSG(!scalar_axis_seen,
                                   "reduce axes must be unique");
                    scalar_axis_seen = true;
                }
            } else {
                plan.axes.reserve(args.axes.size());
                for (const int axis : args.axes) {
                    const int resolved = axis < 0 ? axis + static_cast<int>(rank) : axis;
                    LFS_ASSERT_MSG(resolved >= 0 && resolved < static_cast<int>(rank),
                                   std::format("reduce axis {} is out of range for rank {}",
                                               axis, rank));
                    LFS_ASSERT_MSG(!reduced[static_cast<size_t>(resolved)],
                                   "reduce axes must be unique");
                    reduced[static_cast<size_t>(resolved)] = true;
                    plan.axes.push_back(resolved);
                }
                std::sort(plan.axes.begin(), plan.axes.end());
            }

            for (size_t dim = 0; dim < rank; ++dim) {
                if (reduced[dim]) {
                    plan.reduce_count *= shape[dim];
                }
                if (!reduced[dim] || args.keepdim) {
                    plan.output_shape.push_back(reduced[dim] ? 1 : shape[dim]);
                }
            }

            if (op == ReduceOp::Mean) {
                LFS_ASSERT_MSG(input_dtype == DataType::Float32 ||
                                   input_dtype == DataType::Float16,
                               "mean requires a floating-point tensor");
            }

            if (op == ReduceOp::Any || op == ReduceOp::All ||
                ((op == ReduceOp::Max || op == ReduceOp::Min) &&
                 input_dtype == DataType::Bool)) {
                plan.result_dtype = DataType::Bool;
            } else if ((op == ReduceOp::Sum || op == ReduceOp::Prod) &&
                       (input_dtype == DataType::Int32 || input_dtype == DataType::Bool ||
                        input_dtype == DataType::UInt8)) {
                plan.result_dtype = DataType::Int64;
            } else if (input_dtype == DataType::Bool) {
                plan.result_dtype = DataType::Int64;
            } else {
                plan.result_dtype = input_dtype;
            }

            return plan;
        }

        Tensor make_empty_reduction_result(const Tensor& input,
                                           const ReductionPlan& plan,
                                           const ReduceOp op) {
            const TensorShape output_shape(plan.output_shape);
            if (output_shape.elements() == 0) {
                return internal::allocate_like(input, output_shape, plan.result_dtype);
            }

            float value = 0.0f;
            switch (op) {
            case ReduceOp::Sum:
            case ReduceOp::Any:
                value = 0.0f;
                break;
            case ReduceOp::Prod:
            case ReduceOp::All:
                value = 1.0f;
                break;
            case ReduceOp::Mean:
            case ReduceOp::Std:
            case ReduceOp::Var:
                value = std::numeric_limits<float>::quiet_NaN();
                break;
            case ReduceOp::Max:
            case ReduceOp::Min:
                LFS_ASSERT_MSG(false,
                               "max/min reduction has no identity for an empty reduction slice");
                break;
            default:
                LFS_ASSERT_MSG(false,
                               "empty reduction encountered an unsupported operation");
            }
            return internal::allocate_like(
                input, output_shape, plan.result_dtype, value);
        }

        void reduce_int32_cpu(const int32_t* input,
                              void* output,
                              const TensorShape& shape,
                              const std::vector<size_t>& strides,
                              const ReductionPlan& plan,
                              const ReduceOp op,
                              const size_t output_elements) {
            const size_t rank = shape.rank();
            LFS_ASSERT_MSG(input != nullptr && output != nullptr,
                           "Int32 CPU reduction requires valid input and output pointers");
            LFS_ASSERT_MSG(strides.size() == rank,
                           "Int32 CPU reduction shape and stride ranks must match");

            if (plan.axes.size() == rank) {
                LFS_ASSERT_MSG(output_elements == 1,
                               "full Int32 reduction must produce one output element");
                switch (op) {
                case ReduceOp::Sum: {
                    LFS_ASSERT_MSG(plan.result_dtype == DataType::Int64,
                                   "Int32 sum requires Int64 output");
                    int64_t sum = 0;
                    for (size_t i = 0; i < plan.reduce_count; ++i) {
                        sum += static_cast<int64_t>(input[i]);
                    }
                    static_cast<int64_t*>(output)[0] = sum;
                    return;
                }
                case ReduceOp::Prod: {
                    LFS_ASSERT_MSG(plan.result_dtype == DataType::Int64,
                                   "Int32 product requires Int64 output");
                    int64_t product = 1;
                    for (size_t i = 0; i < plan.reduce_count; ++i) {
                        product *= static_cast<int64_t>(input[i]);
                    }
                    static_cast<int64_t*>(output)[0] = product;
                    return;
                }
                case ReduceOp::Max:
                    LFS_ASSERT_MSG(plan.result_dtype == DataType::Int32,
                                   "Int32 max requires Int32 output");
                    static_cast<int32_t*>(output)[0] =
                        *std::max_element(input, input + plan.reduce_count);
                    return;
                case ReduceOp::Min:
                    LFS_ASSERT_MSG(plan.result_dtype == DataType::Int32,
                                   "Int32 min requires Int32 output");
                    static_cast<int32_t*>(output)[0] =
                        *std::min_element(input, input + plan.reduce_count);
                    return;
                default:
                    LFS_ASSERT_MSG(false,
                                   "full Int32 CPU reduction encountered an unsupported operation");
                }
            }

            std::vector<bool> reduced(rank, false);
            for (const int axis : plan.axes) {
                reduced[static_cast<size_t>(axis)] = true;
            }

            std::vector<size_t> reduced_dims;
            std::vector<size_t> retained_dims;
            for (size_t dim = 0; dim < rank; ++dim) {
                (reduced[dim] ? reduced_dims : retained_dims).push_back(dim);
            }

            const auto input_offset = [&](const size_t output_index,
                                          const size_t reduction_index) {
                size_t offset = 0;
                size_t remainder = output_index;
                for (auto it = retained_dims.rbegin(); it != retained_dims.rend(); ++it) {
                    const size_t dim = *it;
                    offset += (remainder % shape[dim]) * strides[dim];
                    remainder /= shape[dim];
                }

                remainder = reduction_index;
                for (auto it = reduced_dims.rbegin(); it != reduced_dims.rend(); ++it) {
                    const size_t dim = *it;
                    offset += (remainder % shape[dim]) * strides[dim];
                    remainder /= shape[dim];
                }
                return offset;
            };

            switch (op) {
            case ReduceOp::Sum: {
                LFS_ASSERT_MSG(plan.result_dtype == DataType::Int64,
                               "Int32 sum requires Int64 output");
                auto* result = static_cast<int64_t*>(output);
                for (size_t out_idx = 0; out_idx < output_elements; ++out_idx) {
                    int64_t sum = 0;
                    for (size_t r = 0; r < plan.reduce_count; ++r) {
                        sum += static_cast<int64_t>(input[input_offset(out_idx, r)]);
                    }
                    result[out_idx] = sum;
                }
                break;
            }
            case ReduceOp::Prod: {
                LFS_ASSERT_MSG(plan.result_dtype == DataType::Int64,
                               "Int32 product requires Int64 output");
                auto* result = static_cast<int64_t*>(output);
                for (size_t out_idx = 0; out_idx < output_elements; ++out_idx) {
                    int64_t product = 1;
                    for (size_t r = 0; r < plan.reduce_count; ++r) {
                        product *= static_cast<int64_t>(input[input_offset(out_idx, r)]);
                    }
                    result[out_idx] = product;
                }
                break;
            }
            case ReduceOp::Max: {
                LFS_ASSERT_MSG(plan.result_dtype == DataType::Int32,
                               "Int32 max requires Int32 output");
                auto* result = static_cast<int32_t*>(output);
                for (size_t out_idx = 0; out_idx < output_elements; ++out_idx) {
                    int32_t value = std::numeric_limits<int32_t>::lowest();
                    for (size_t r = 0; r < plan.reduce_count; ++r) {
                        value = std::max(value, input[input_offset(out_idx, r)]);
                    }
                    result[out_idx] = value;
                }
                break;
            }
            case ReduceOp::Min: {
                LFS_ASSERT_MSG(plan.result_dtype == DataType::Int32,
                               "Int32 min requires Int32 output");
                auto* result = static_cast<int32_t*>(output);
                for (size_t out_idx = 0; out_idx < output_elements; ++out_idx) {
                    int32_t value = std::numeric_limits<int32_t>::max();
                    for (size_t r = 0; r < plan.reduce_count; ++r) {
                        value = std::min(value, input[input_offset(out_idx, r)]);
                    }
                    result[out_idx] = value;
                }
                break;
            }
            default:
                LFS_ASSERT_MSG(false,
                               "Int32 CPU reduction encountered an unsupported operation");
            }
        }

    } // namespace

    // ============= CORE UNIFIED OPERATIONS =============
    constexpr static int promotion_rank(DataType dtype) {
        switch (dtype) {
        case DataType::Bool: return 0;
        case DataType::UInt8: return 1;
        case DataType::Int32: return 2;
        case DataType::Int64: return 3;
        case DataType::Float16: return 4;
        case DataType::Float32: return 5;
        }
        return -1;
    }

    constexpr static DataType promote_types(DataType a, DataType b) {
        return promotion_rank(a) >= promotion_rank(b) ? a : b;
    }

    Tensor Tensor::load(LoadOp op, const LoadArgs& args) {
        Tensor result;
        // Keep adoption local: an exported member would require interposable calls
        // on ELF and prevent inlining this per-allocation path.
        const auto adopt_native_tensor_allocation = [](Tensor& result, internal::NativeTensorAllocation&& allocation,
                                                       const size_t bytes,
                                                       internal::GpuBackendOps& backend) static {
            auto storage = allocation.storage;
            storage.dtype = result.dtype_;
            const auto target = static_cast<cudaStream_t>(allocation.target);
            const auto descriptor = storage.meta ? storage.meta->gpu_descriptor : GpuStorageDescriptor{};
            const bool accounted = !allocation.owner && internal::allocation_accounted(storage);
            if (accounted)
                record_storage_allocation(internal::allocation_accounting(storage), bytes);
            // Keep rollback separate from the normal owner so failed adoption releases
            // native storage exactly once. Native deallocation is noexcept.
            const auto release_unadopted = [&](internal::NativeTensorAllocation*) noexcept {
                if (!allocation.owner)
                    backend.deallocate(storage, internal::ExecContext{target});
                if (accounted)
                    record_storage_deallocation(internal::allocation_accounting(storage), bytes);
            };
            std::unique_ptr<internal::NativeTensorAllocation, decltype(release_unadopted)> rollback(
                &allocation, release_unadopted);
            if (allocation.owner) {
                result.adopt_storage(storage.data, [owner = allocation.owner](void*) { (void)owner; });
            } else {
                result.adopt_storage(storage.data, [target, storage, bytes, descriptor, accounted](void* data) {
                    if (!data)
                        return;
                    if (storage.meta) {
                        StorageMeta metadata;
                        metadata.backend = storage.backend;
                        metadata.gpu_descriptor = descriptor;
                        auto released = storage;
                        released.meta = &metadata;
                        internal::backend_ops(storage.backend).deallocate(released, internal::ExecContext{target});
                    } else {
                        internal::backend_ops(storage.backend).deallocate(storage, internal::ExecContext{target});
                    }
                    if (accounted)
                        Tensor::record_storage_deallocation(internal::allocation_accounting(storage), bytes);
                });
            }
            (void)rollback.release();
            result.data_ = result.data_owner_.get();
            result.compute_alignment();
            result.ensure_state();
            result.state_->stream = target;
            result.storage_meta_->backend = storage.backend;
            result.storage_meta_->gpu_descriptor = descriptor;
            if (!storage.meta)
                result.storage_meta_->gpu_descriptor.byte_size = bytes;
            // adopt_storage creates fresh metadata. Ordinary owned allocations
            // already have an empty label and owner; only populate external data
            // when the native allocator actually supplies it.
            if (*allocation.external_kind)
                result.storage_meta_->external_kind = allocation.external_kind;
            if (allocation.owner)
                result.storage_meta_->external_owner = std::move(allocation.owner);
        };
        LFS_ASSERT_MSG(args.device == Device::CPU || args.device == Device::GPU,
                       "tensor load received an invalid device");
        LFS_ASSERT_MSG(dtype_size(args.dtype) != 0,
                       "tensor load received an invalid dtype");
        LFS_ASSERT_MSG(static_cast<int>(op) >= static_cast<int>(LoadOp::Empty) &&
                           static_cast<int>(op) <= static_cast<int>(LoadOp::Multinomial),
                       "tensor load received an unknown operation");

        switch (op) {
        case LoadOp::Empty: {
            const std::optional<GpuBackend> gpu_backend =
                args.device == Device::GPU
                    ? std::optional{internal::resolve_new_gpu_storage_backend()}
                    : std::nullopt;
            result.shape_ = args.shape;
            result.strides_ = args.shape.strides();
            result.storage_offset_ = 0;
            result.is_contiguous_ = true;
            result.device_ = args.device;
            result.dtype_ = args.dtype;
            result.id_ = next_id_++;
            result.ensure_state();
            result.state_->stream = gpu_backend ? nullptr : getCurrentCUDAStream();

            LFS_ASSERT_MSG(result.shape_.elements() == 0 ||
                               dtype_size(result.dtype_) <=
                                   std::numeric_limits<size_t>::max() / result.shape_.elements(),
                           "tensor allocation byte count overflow");
            size_t bytes = result.shape_.elements() * dtype_size(result.dtype_);
            internal::telemetry_record_materialization(bytes);

            if (bytes == 0) {
                // Null-owner path: zero-numel tensors need a live data_owner_ for
                // is_valid(), but must not touch CUDA/slab (no 1-byte sentinel).
                // Same pattern as zeros_direct(total_bytes == 0).
                result.data_ = nullptr;
                static char empty_owner_sentinel = 0;
                result.data_owner_ =
                    std::shared_ptr<void>(&empty_owner_sentinel, [](void*) {});
                result.init_storage_meta();
                if (gpu_backend) {
                    const auto allocation = internal::backend_driver(*gpu_backend).empty_tensor_allocation(args.exact_allocation ? internal::TensorAllocationKind::Exact : internal::TensorAllocationKind::Pooled);
                    result.storage_meta_->backend = allocation.storage.backend;
                    result.state_->stream = static_cast<cudaStream_t>(allocation.target);
                }
                return result;
            }

            if (result.device_ == Device::GPU) {
                auto& backend_ops = internal::backend_ops(*gpu_backend);
                auto allocation = backend_ops.allocate_tensor({.bytes = bytes, .alignment = alignof(std::max_align_t), .kind = args.exact_allocation ? internal::TensorAllocationKind::Exact : internal::TensorAllocationKind::Pooled, .allow_arena = !args.exact_allocation, .label = args.exact_allocation ? "tensor.exact" : "tensor.storage", .operation = args.exact_allocation ? "tensor.empty_exact" : "tensor.allocate"});
                const bool borrowed_owner = bool(allocation.owner);
                adopt_native_tensor_allocation(result, std::move(allocation), bytes, backend_ops);
                if (borrowed_owner)
                    return result;

                // Record tensor allocation for profiling
                if (LFS_ALLOCATION_PROFILING_ENABLED) {
                    backend_ops.record_tensor_allocation(
                        internal::storage_ref(result), internal::strided_layout(result), bytes);
                }
            } else {
                // CPU tensor allocation - choose between pinned and regular memory
                void* ptr = nullptr;

                if (args.use_pinned) {
                    ptr = PinnedMemoryAllocator::instance().allocate(bytes);
                    if (!ptr) {
                        throw std::runtime_error(std::format(
                            "Out of memory: failed to allocate {} bytes ({:.2f} GB) of pinned memory.",
                            bytes, bytes / (1024.0 * 1024.0 * 1024.0)));
                    }
                    cudaStream_t s = result.stream();
                    // After PinnedMemoryAllocator::shutdown() the
                    // allocator still exists but re-freeing emptied cache
                    // blocks from late statics is unsafe. Skip when process
                    // teardown has started (hooks already drained long-lived
                    // holders; OS reclaims the rest).
                    result.adopt_storage(ptr, [s](void* p) {
                        if (p && !gpu_process_teardown_started())
                            PinnedMemoryAllocator::instance().deallocate(p, s);
                    });
                } else {
                    // Use calloc for pageable host allocations: for large buffers glibc
                    // backs calloc with zero-filled anonymous mmap pages (zero physical
                    // faults until written, identical syscall cost to malloc).
                    ptr = std::calloc(1, bytes);
                    if (!ptr) {
                        throw std::runtime_error(std::format(
                            "Out of memory: failed to allocate {} bytes ({:.2f} GB) of CPU memory.",
                            bytes, bytes / (1024.0 * 1024.0 * 1024.0)));
                    }
                    result.adopt_storage(ptr, [](void* p) {
                        std::free(p);
                    });
                }

                result.data_ = result.data_owner_.get();
                result.compute_alignment(); // Compute alignment flags once
            }
            break;
        }

        case LoadOp::Const: {
            LFS_ASSERT_MSG(std::holds_alternative<float>(args.args),
                           "constant tensor load requires a float value");
            float value = std::get<float>(args.args);
            const bool floating_dtype =
                args.dtype == DataType::Float32 || args.dtype == DataType::Float16;
            LFS_ASSERT_MSG(floating_dtype || std::isfinite(value),
                           "non-finite full/constant values require a floating-point dtype");
            LFS_ASSERT_MSG(args.dtype != DataType::Float16 ||
                               !std::isfinite(value) || std::abs(value) <= 65504.0f,
                           "Float16 constant is outside the finite representable range");
            LFS_ASSERT_MSG(args.dtype != DataType::Int32 ||
                               (value >= static_cast<float>(std::numeric_limits<int32_t>::lowest()) &&
                                value <= std::nextafter(
                                             static_cast<float>(std::numeric_limits<int32_t>::max()),
                                             0.0f)),
                           "Int32 constant is outside the representable range");
            LFS_ASSERT_MSG(args.dtype != DataType::Int64 ||
                               (value >= static_cast<float>(std::numeric_limits<int64_t>::lowest()) &&
                                value <= std::nextafter(
                                             static_cast<float>(std::numeric_limits<int64_t>::max()),
                                             0.0f)),
                           "Int64 constant is outside the representable range");
            LFS_ASSERT_MSG(args.dtype != DataType::UInt8 ||
                               (value >= 0.0f && value <= 255.0f),
                           "UInt8 constant must be in [0, 255]");
            result = load(LoadOp::Empty, args);
            if (!result.is_valid() || result.numel() == 0)
                return result;

            if (result.device_ == Device::GPU) {
                auto& backend_ops = internal::backend_ops_for(result);
                const auto fill_bytes = [&](const uint8_t fill, const bool asynchronous) {
                    backend_ops.memset(internal::FillRequest{
                        .dst = internal::storage_ref(result),
                        .bytes = result.bytes(),
                        .value = fill,
                        .synchronous = !asynchronous,
                        .context = internal::ExecContext{
                            asynchronous ? result.stream() : nullptr},
                    });
                };
                if (value == 0.0f) {
                    fill_bytes(0, true);
                } else {
                    internal::ScalarOperand operand{};
                    switch (result.dtype_) {
                    case DataType::Float32:
                    case DataType::Float16:
                        operand = internal::scalar_operand(value);
                        break;
                    case DataType::Int32:
                        operand = internal::scalar_operand(static_cast<int32_t>(value));
                        break;
                    case DataType::Int64:
                        operand = internal::scalar_operand(static_cast<int64_t>(value));
                        break;
                    case DataType::Bool:
                        operand = internal::scalar_operand(value != 0.0f);
                        break;
                    case DataType::UInt8:
                        operand = internal::scalar_operand(static_cast<int32_t>(
                            std::clamp(value, 0.0f, 255.0f)));
                        break;
                    case DataType::UInt32:
                        operand = internal::scalar_operand(
                            static_cast<int64_t>(static_cast<uint32_t>(std::max(value, 0.0f))));
                        break;
                    }
                    backend_ops.load_fill(
                        internal::storage_ref(result), result.numel(), operand,
                        internal::ExecContext{result.stream()});
                }
            } else {
                if (result.dtype_ == DataType::Float32) {
                    float* ptr = static_cast<float*>(result.data_);
                    std::fill_n(ptr, result.numel(), value);
                } else if (result.dtype_ == DataType::Float16) {
                    detail::tensor_half_t* ptr = static_cast<detail::tensor_half_t*>(result.data_);
                    std::fill_n(ptr, result.numel(), detail::tensor_float_to_half(value));
                } else if (result.dtype_ == DataType::Bool) {
                    unsigned char* ptr = static_cast<unsigned char*>(result.data_);
                    std::fill_n(ptr, result.numel(), value != 0 ? 1 : 0);
                } else if (result.dtype_ == DataType::Int32) {
                    int* ptr = static_cast<int*>(result.data_);
                    std::fill_n(ptr, result.numel(), static_cast<int>(value));
                } else if (result.dtype_ == DataType::UInt32) {
                    uint32_t* ptr = static_cast<uint32_t*>(result.data_);
                    std::fill_n(ptr, result.numel(), static_cast<uint32_t>(std::max(value, 0.0f)));
                } else if (result.dtype_ == DataType::Int64) {
                    int64_t* ptr = static_cast<int64_t*>(result.data_);
                    std::fill_n(ptr, result.numel(), static_cast<int64_t>(value));
                } else if (result.dtype_ == DataType::UInt8) {
                    uint8_t* ptr = static_cast<uint8_t*>(result.data_);
                    std::fill_n(ptr, result.numel(), static_cast<uint8_t>(std::clamp(value, 0.0f, 255.0f)));
                }
            }
            break;
        }

        case LoadOp::Arange: {
            const auto* const float_bounds = std::get_if<std::tuple<float, float, float>>(&args.args);
            const auto* const integer_bounds = std::get_if<std::tuple<int64_t, int64_t, int64_t>>(&args.args);
            LFS_ASSERT_MSG(float_bounds != nullptr || integer_bounds != nullptr,
                           "arange load requires start, end, and step values");
            const auto [start, end, step] =
                float_bounds != nullptr ? *float_bounds : std::tuple<float, float, float>{0.0f, 0.0f, 1.0f};
            const auto [integer_start, integer_end, integer_step] =
                integer_bounds != nullptr ? *integer_bounds : std::tuple<int64_t, int64_t, int64_t>{0, 0, 1};
            size_t count = 0;
            if (float_bounds != nullptr) {
                LFS_ASSERT_MSG(args.dtype == DataType::Float32 || args.dtype == DataType::Int32,
                               "arange supports only Float32 and Int32");
                LFS_ASSERT_MSG(std::isfinite(start) && std::isfinite(end) && std::isfinite(step),
                               "arange bounds and step must be finite");
                LFS_ASSERT_MSG(step != 0.0f,
                               "arange step cannot be zero");
                const long double extent = static_cast<long double>(end) -
                                           static_cast<long double>(start);
                const bool points_away = (extent > 0.0L && step < 0.0f) ||
                                         (extent < 0.0L && step > 0.0f);
                const long double count_value = points_away
                                                    ? 0.0L
                                                    : std::ceil(extent / static_cast<long double>(step));
                LFS_ASSERT_MSG(std::isfinite(count_value) && count_value >= 0.0L &&
                                   count_value <=
                                       static_cast<long double>(std::numeric_limits<size_t>::max()),
                               "arange element count is not representable");
                count = static_cast<size_t>(count_value);
            } else {
                LFS_ASSERT_MSG(args.dtype == DataType::Int32 || args.dtype == DataType::Int64 || args.dtype == DataType::UInt8,
                               "integer arange requires an integer dtype");
                LFS_ASSERT_MSG(integer_step != 0,
                               "arange step cannot be zero");
                const bool ascending = integer_step > 0;
                if (ascending ? integer_end > integer_start : integer_end < integer_start) {
                    const uint64_t extent = ascending
                                                ? static_cast<uint64_t>(integer_end) - static_cast<uint64_t>(integer_start)
                                                : static_cast<uint64_t>(integer_start) - static_cast<uint64_t>(integer_end);
                    const uint64_t stride = ascending ? static_cast<uint64_t>(integer_step)
                                                      : uint64_t{0} - static_cast<uint64_t>(integer_step);
                    count = static_cast<size_t>((extent - 1) / stride + 1);
                }
            }
            const bool whole_float_start_and_step = float_bounds != nullptr && std::trunc(start) == start &&
                                                    std::trunc(step) == step;
            const auto integer_value = [&](const size_t i) -> int64_t {
                if (integer_bounds != nullptr) {
                    return static_cast<int64_t>(static_cast<uint64_t>(integer_start) +
                                                static_cast<uint64_t>(i) * static_cast<uint64_t>(integer_step));
                }
                if (!whole_float_start_and_step) {
                    const double rounded = start + i * step;
                    if (rounded >= std::numeric_limits<int32_t>::min() &&
                        rounded <= std::numeric_limits<int32_t>::max())
                        return static_cast<int64_t>(rounded);
                }
                return static_cast<int64_t>(static_cast<double>(start) +
                                            static_cast<double>(i) * static_cast<double>(step));
            };
            LFS_ASSERT_MSG(count == 0 ||
                               dtype_size(args.dtype) <=
                                   std::numeric_limits<size_t>::max() / count,
                           "arange allocation byte count overflow");
            if (args.dtype == DataType::Int32 && count > 0) {
                const double first = float_bounds != nullptr ? static_cast<double>(start)
                                                             : static_cast<double>(integer_start);
                const double last = float_bounds != nullptr
                                        ? static_cast<double>(start) +
                                              static_cast<double>(count - 1) * static_cast<double>(step)
                                        : static_cast<double>(integer_value(count - 1));
                const double minimum = std::min(first, last);
                const double maximum = std::max(first, last);
                LFS_ASSERT_MSG(minimum >= static_cast<double>(std::numeric_limits<int32_t>::lowest()) &&
                                   maximum <= static_cast<double>(std::numeric_limits<int32_t>::max()),
                               "Int32 arange values are outside the representable range");
            }
            if (count == 0) {
                LoadArgs empty_args = args;
                empty_args.shape = TensorShape{0};
                empty_args.args = std::monostate{};
                return load(LoadOp::Empty, empty_args);
            }

            if (args.dtype != DataType::Float32) {
                // Compute integer values before upload so indices above 2^24 survive on every backend.
                auto values = Tensor::empty({count}, Device::CPU, args.dtype);
                const auto fill = [&](auto* destination) {
                    using Value = std::remove_pointer_t<decltype(destination)>;
                    for (size_t i = 0; i < count; ++i)
                        destination[i] = static_cast<Value>(integer_value(i));
                };
                switch (args.dtype) {
                case DataType::Int64: fill(values.ptr<int64_t>()); break;
                case DataType::Int32: fill(values.ptr<int32_t>()); break;
                case DataType::UInt8: fill(values.ptr<uint8_t>()); break;
                default: LFS_ASSERT_MSG(false, "Unsupported integer arange type");
                }
                return args.device == Device::GPU ? values.to(args.device) : values;
            }

            const std::optional<GpuBackend> gpu_backend =
                args.device == Device::GPU
                    ? std::optional{internal::resolve_new_gpu_storage_backend()}
                    : std::nullopt;

            result.shape_ = TensorShape{count};
            result.strides_ = result.shape_.strides(); // Initialize to contiguous strides
            result.storage_offset_ = 0;
            result.is_contiguous_ = true;
            result.device_ = args.device;
            result.dtype_ = args.dtype;
            result.id_ = next_id_++;
            result.ensure_state();
            result.state_->stream = gpu_backend ? nullptr : getCurrentCUDAStream();

            size_t bytes = count * dtype_size(result.dtype_);

            if (result.device_ == Device::GPU) {
                auto& backend_ops = internal::backend_ops(*gpu_backend);
                adopt_native_tensor_allocation(result, backend_ops.allocate_tensor({.bytes = bytes, .alignment = alignof(std::max_align_t)}), bytes, backend_ops);
                const auto s = result.stream();

                if constexpr (LFS_ALLOCATION_PROFILING_ENABLED) {
                    backend_ops.record_tensor_allocation(
                        internal::storage_ref(result), internal::strided_layout(result), bytes);
                }

                backend_ops.load_arange(
                    internal::storage_ref(result), count,
                    internal::scalar_operand(start),
                    internal::scalar_operand(step),
                    internal::ExecContext{s});
            } else {
                void* ptr = PinnedMemoryAllocator::instance().allocate(bytes);
                if (!ptr) {
                    throw std::runtime_error(std::format(
                        "Out of memory: failed to allocate {} bytes ({:.2f} GB) of pinned memory.",
                        bytes, bytes / (1024.0 * 1024.0 * 1024.0)));
                }
                cudaStream_t s = result.stream();
                // pool/pinned teardown-safe free (see empty path above).
                result.data_owner_ = std::shared_ptr<void>(ptr, [s](void* p) {
                    if (p && !gpu_process_teardown_started())
                        PinnedMemoryAllocator::instance().deallocate(p, s);
                });
                result.data_ = result.data_owner_.get();

                write_host_arange(result.data_, count, start, step, result.dtype_);
            }
            break;
        }

        case LoadOp::Random: {
            LFS_ASSERT_MSG((std::holds_alternative<std::pair<float, float>>(args.args)),
                           "uniform/rand load requires lower and upper bounds");
            auto [low, high] = std::get<std::pair<float, float>>(args.args);
            LFS_ASSERT_MSG(args.dtype == DataType::Float32 || args.dtype == DataType::Int32,
                           "uniform/rand supports only Float32 and Int32");
            LFS_ASSERT_MSG(std::isfinite(low) && std::isfinite(high) &&
                               ((args.dtype == DataType::Float32 && low <= high) ||
                                (args.dtype == DataType::Int32 && low < high)),
                           "uniform/rand bounds must be finite and ordered");
            LFS_ASSERT_MSG(args.dtype != DataType::Int32 ||
                               (low >= static_cast<float>(std::numeric_limits<int32_t>::lowest()) &&
                                high <= std::nextafter(
                                            static_cast<float>(std::numeric_limits<int32_t>::max()),
                                            0.0f)),
                           "Int32 uniform/rand bounds are outside the representable range");
            result = load(LoadOp::Empty, args);
            if (!result.is_valid() || result.numel() == 0)
                return result;

            if (result.device_ == Device::GPU) {
                const cudaStream_t stream = result.stream();
                if (result.dtype_ == DataType::Float32) {
                    internal::backend_ops_for(result).uniform(
                        internal::storage_ref(result),
                        internal::RandomProgram{
                            .count = result.numel(),
                            .first = low,
                            .second = high,
                            .seed = args.random_seed ? *args.random_seed : RandomGenerator::instance().get_next_cuda_seed(),
                        },
                        internal::ExecContext{stream});
                    // No sync - tensor operation
                } else if (result.dtype_ == DataType::Int32) {
                    internal::backend_ops_for(result).randint(
                        internal::storage_ref(result),
                        internal::RandomProgram{
                            .count = result.numel(),
                            .low = static_cast<int>(low),
                            .high = static_cast<int>(high),
                            .seed = args.random_seed ? *args.random_seed : RandomGenerator::instance().get_next_cuda_seed(),
                        },
                        internal::ExecContext{stream});
                    // No sync - tensor operation
                }
            } else {
                std::mt19937_64 local_generator(args.random_seed.value_or(0));
                auto& gen = args.random_seed ? local_generator : *static_cast<std::mt19937_64*>(RandomGenerator::instance().get_generator(Device::CPU));

                if (result.dtype_ == DataType::Float32) {
                    std::uniform_real_distribution<float> dist(low, high);
                    float* data = result.ptr<float>();
                    for (size_t i = 0; i < result.numel(); ++i) {
                        data[i] = dist(gen);
                    }
                } else if (result.dtype_ == DataType::Int32) {
                    std::uniform_int_distribution<int> dist(static_cast<int>(low),
                                                            static_cast<int>(high) - 1);
                    int* data = result.ptr<int>();
                    for (size_t i = 0; i < result.numel(); ++i) {
                        data[i] = dist(gen);
                    }
                }
            }
            break;
        }

        case LoadOp::Normal: {
            LFS_ASSERT_MSG((std::holds_alternative<std::pair<float, float>>(args.args)),
                           "normal/randn load requires mean and standard deviation");
            auto [mean, std] = std::get<std::pair<float, float>>(args.args);
            LFS_ASSERT_MSG(args.dtype == DataType::Float32,
                           "normal/randn supports only Float32");
            LFS_ASSERT_MSG(std::isfinite(mean) && std::isfinite(std) && std >= 0.0f,
                           "normal/randn requires finite mean and std >= 0");
            result = load(LoadOp::Empty, args);
            if (!result.is_valid() || result.numel() == 0)
                return result;

            if (std == 0.0f) {
                result.fill_(mean);
                break;
            }

            if (result.device_ == Device::GPU) {
                size_t n = result.numel();
                const uint64_t seed = RandomGenerator::instance().get_next_cuda_seed();
                const internal::RandomProgram program{.count = n, .first = mean, .second = std, .seed = seed};
                internal::backend_ops_for(result).normal(
                    internal::storage_ref(result), program, internal::ExecContext{result.stream()});
            } else {
                auto& gen = *static_cast<std::mt19937_64*>(
                    RandomGenerator::instance().get_generator(Device::CPU));
                std::normal_distribution<float> dist(mean, std);
                float* data = result.ptr<float>();
                for (size_t i = 0; i < result.numel(); ++i) {
                    data[i] = dist(gen);
                }
            }
            break;
        }

        case LoadOp::Randint: {
            LFS_ASSERT_MSG((std::holds_alternative<std::pair<int, int>>(args.args)),
                           "randint load requires integer lower and upper bounds");
            auto [low, high] = std::get<std::pair<int, int>>(args.args);
            LFS_ASSERT_MSG(args.dtype == DataType::Int32 || args.dtype == DataType::Float32 ||
                               args.dtype == DataType::UInt8,
                           "randint encountered an unsupported dtype");
            LFS_ASSERT_MSG(low < high,
                           "randint requires low < high");
            LFS_ASSERT_MSG(args.dtype != DataType::UInt8 || (low >= 0 && high <= 256),
                           "UInt8 randint bounds must be within [0, 256]");
            result = load(LoadOp::Empty, args);
            if (!result.is_valid() || result.numel() == 0)
                return result;

            if (result.device_ == Device::GPU) {
                const cudaStream_t stream = result.stream();
                if (result.dtype_ == DataType::Int32) {
                    internal::backend_ops_for(result).randint(
                        internal::storage_ref(result),
                        internal::RandomProgram{
                            .count = result.numel(),
                            .low = low,
                            .high = high,
                            .seed = RandomGenerator::instance().get_next_cuda_seed(),
                        },
                        internal::ExecContext{stream});
                    // No sync - tensor operation
                } else if (result.dtype_ == DataType::Float32) {
                    auto& backend_ops = internal::backend_ops_for(result);
                    internal::StorageRef temporary = backend_ops.allocate(
                        result.numel() * sizeof(int), alignof(int),
                        internal::ExecContext{stream});
                    temporary.dtype = DataType::Int32;
                    LFS_ASSERT_MSG(temporary.data != nullptr,
                                   "randint failed to allocate its Float32 CUDA conversion buffer");
                    backend_ops.randint(
                        temporary,
                        internal::RandomProgram{
                            .count = result.numel(),
                            .low = low,
                            .high = high,
                            .seed = RandomGenerator::instance().get_next_cuda_seed(),
                        },
                        internal::ExecContext{stream});

                    backend_ops.convert_type(
                        temporary, internal::storage_ref(result), result.numel(),
                        internal::ExecContext{stream});
                    // No sync - tensor operation

                    backend_ops.deallocate(temporary, internal::ExecContext{stream});
                } else if (result.dtype_ == DataType::UInt8) {
                    auto& backend_ops = internal::backend_ops_for(result);
                    internal::StorageRef temporary = backend_ops.allocate(
                        result.numel() * sizeof(int), alignof(int),
                        internal::ExecContext{stream});
                    temporary.dtype = DataType::Int32;
                    LFS_ASSERT_MSG(temporary.data != nullptr,
                                   "randint failed to allocate its UInt8 CUDA conversion buffer");
                    backend_ops.randint(
                        temporary,
                        internal::RandomProgram{
                            .count = result.numel(),
                            .low = low,
                            .high = high,
                            .seed = RandomGenerator::instance().get_next_cuda_seed(),
                        },
                        internal::ExecContext{stream});

                    backend_ops.convert_type(
                        temporary, internal::storage_ref(result), result.numel(),
                        internal::ExecContext{stream});
                    // No sync - tensor operation

                    backend_ops.deallocate(temporary, internal::ExecContext{stream});
                }
            } else {
                auto& gen = *static_cast<std::mt19937_64*>(
                    RandomGenerator::instance().get_generator(Device::CPU));
                std::uniform_int_distribution<int> dist(low, high - 1);

                if (result.dtype_ == DataType::Int32) {
                    int* data = result.ptr<int>();
                    for (size_t i = 0; i < result.numel(); ++i) {
                        data[i] = dist(gen);
                    }
                } else if (result.dtype_ == DataType::Float32) {
                    float* data = result.ptr<float>();
                    for (size_t i = 0; i < result.numel(); ++i) {
                        data[i] = static_cast<float>(dist(gen));
                    }
                } else if (result.dtype_ == DataType::UInt8) {
                    uint8_t* data = result.ptr<uint8_t>();
                    for (size_t i = 0; i < result.numel(); ++i) {
                        data[i] = static_cast<uint8_t>(dist(gen));
                    }
                }
            }
            break;
        }

        case LoadOp::Bernoulli: {
            LFS_ASSERT_MSG(std::holds_alternative<float>(args.args),
                           "bernoulli load requires a probability");
            float p = std::get<float>(args.args);
            LFS_ASSERT_MSG(args.dtype == DataType::Float32,
                           "bernoulli currently supports only Float32");
            LFS_ASSERT_MSG(std::isfinite(p) && p >= 0.0f && p <= 1.0f,
                           "bernoulli probability must be in [0, 1]");
            result = load(LoadOp::Empty, args);
            if (!result.is_valid() || result.numel() == 0)
                return result;

            if (result.device_ == Device::GPU) {
                internal::backend_ops_for(result).bernoulli(
                    internal::storage_ref(result),
                    internal::RandomProgram{
                        .count = result.numel(),
                        .first = p,
                        .seed = RandomGenerator::instance().get_next_cuda_seed(),
                    },
                    internal::ExecContext{result.stream()});
                // No sync - tensor operation
            } else {
                auto& gen = *static_cast<std::mt19937_64*>(
                    RandomGenerator::instance().get_generator(Device::CPU));
                std::bernoulli_distribution dist(p);
                float* data = result.ptr<float>();
                for (size_t i = 0; i < result.numel(); ++i) {
                    data[i] = dist(gen) ? 1.0f : 0.0f;
                }
            }
            break;
        }

        case LoadOp::Multinomial: {
            LFS_ASSERT_MSG((std::holds_alternative<std::pair<void*, bool>>(args.args)),
                           "multinomial load requires weights and replacement mode");
            auto [weights_ptr, replacement] = std::get<std::pair<void*, bool>>(args.args);
            const Tensor* weights = static_cast<const Tensor*>(weights_ptr);

            LFS_ASSERT_MSG(weights != nullptr && weights->is_valid() && weights->ndim() == 1,
                           "multinomial requires a valid rank-1 weight tensor");
            LFS_ASSERT_MSG(weights->dtype() == DataType::Float32,
                           "multinomial weights must be Float32");
            LFS_ASSERT_MSG(args.device == weights->device(),
                           "multinomial output and weights must use the same device");
            LFS_ASSERT_MSG(args.dtype == DataType::Int64,
                           "multinomial output must use Int64 dtype");

            Tensor weights_materialized;
            weights = &weights->contiguous_read(weights_materialized);

            size_t n = weights->numel();
            size_t num_samples = args.shape.elements();
            LFS_ASSERT_MSG(n > 0 && num_samples > 0,
                           "multinomial requires non-empty weights and output");
            LFS_ASSERT_MSG(replacement || num_samples <= n,
                           "multinomial sample count exceeds weights without replacement");

            result = internal::allocate_like(*weights, args.shape, args.dtype);
            if (!result.is_valid())
                return result;

            if (weights->device() == Device::GPU) {
                prepare_inputs_for_stream({weights}, result.stream());
                internal::backend_ops_for(*weights).multinomial(
                    internal::storage_ref(*weights), internal::storage_ref(result),
                    internal::RandomProgram{
                        .count = n,
                        .sample_count = num_samples,
                        .seed = args.random_seed ? *args.random_seed : RandomGenerator::instance().get_next_cuda_seed(),
                        .replacement = replacement,
                    },
                    internal::ExecContext{result.stream()});
                // No sync - tensor operation
            } else {
                auto weights_data = weights->to_vector();

                LFS_ASSERT_MSG(
                    std::all_of(weights_data.begin(), weights_data.end(), [](float weight) {
                        return std::isfinite(weight) && weight >= 0.0f;
                    }),
                    "multinomial weights must be finite and non-negative");
                double sum = std::accumulate(weights_data.begin(), weights_data.end(), 0.0);
                LFS_ASSERT_MSG(std::isfinite(sum) && sum > 0.0f,
                               "multinomial weights must have a positive finite sum");

                std::vector<double> cdf(n);
                cdf[0] = weights_data[0] / sum;
                for (size_t i = 1; i < n; ++i) {
                    cdf[i] = cdf[i - 1] + weights_data[i] / sum;
                }

                std::mt19937_64 local_generator(args.random_seed.value_or(0));
                auto& gen = args.random_seed ? local_generator : *static_cast<std::mt19937_64*>(RandomGenerator::instance().get_generator(Device::CPU));
                std::uniform_real_distribution<double> dis(0.0, 1.0);

                int64_t* samples = result.ptr<int64_t>();

                if (replacement) {
                    for (size_t i = 0; i < num_samples; ++i) {
                        double u = dis(gen);
                        auto it = std::upper_bound(cdf.begin(), cdf.end(), u);
                        samples[i] = static_cast<int64_t>(std::min(static_cast<size_t>(std::distance(cdf.begin(), it)), n - 1));
                    }
                } else {
                    std::vector<std::pair<float, int64_t>> keys(n);

                    for (size_t i = 0; i < n; ++i) {
                        float u = dis(gen);
                        u = std::clamp(u, 1e-10f, 0.9999999403953552f);
                        float gumbel = -std::log(-std::log(u));
                        float log_weight = std::log(weights_data[i]);
                        keys[i] = {log_weight + gumbel, static_cast<int64_t>(i)};
                    }

                    std::sort(keys.begin(), keys.end(),
                              [](const auto& a, const auto& b) { return a.first > b.first; });

                    for (size_t i = 0; i < num_samples; ++i) {
                        samples[i] = keys[i].second;
                    }
                }
            }
            break;
        }

        case LoadOp::Eye: {
            LFS_ASSERT_MSG(args.shape.rank() == 2,
                           "eye requires a rank-2 output shape");
            LFS_ASSERT_MSG(args.dtype == DataType::Float32,
                           "eye currently supports only Float32");
            result = load(LoadOp::Const, {.shape = args.shape, .device = args.device, .dtype = args.dtype, .use_pinned = args.use_pinned, .args = 0.0f});
            if (!result.is_valid())
                return result;
            if (result.numel() == 0)
                return result;

            size_t m = args.shape[0];
            size_t n = args.shape[1];
            size_t min_dim = std::min(m, n);

            if (result.device_ == Device::GPU) {
                internal::backend_ops_for(result).eye(
                    internal::storage_ref(result), m, n,
                    internal::ExecContext{result.stream()});
                // No sync - tensor operation
            } else {
                float* data = result.ptr<float>();
                for (size_t i = 0; i < min_dim; ++i) {
                    data[i * n + i] = 1.0f;
                }
            }
            break;
        }

        case LoadOp::FromCPU: {
            LFS_ASSERT_MSG(std::holds_alternative<void*>(args.args),
                           "FromCPU load requires a source pointer");
            void* src_ptr = std::get<void*>(args.args);
            LFS_ASSERT_MSG(src_ptr != nullptr,
                           "FromCPU requires a non-null source pointer");

            result = Tensor(src_ptr, args.shape, Device::CPU, args.dtype);

            if (args.device == Device::GPU) {
                result = result.to(Device::GPU);
            }
            break;
        }

        case LoadOp::FromCUDA: {
            LFS_ASSERT_MSG(std::holds_alternative<void*>(args.args),
                           "FromCUDA load requires a source pointer");
            void* src_ptr = std::get<void*>(args.args);
            LFS_ASSERT_MSG(src_ptr != nullptr,
                           "FromCUDA requires a non-null source pointer");

            result = Tensor(src_ptr, args.shape, Device::GPU, args.dtype,
                            getCurrentCUDAStream());

            if (args.device == Device::CPU) {
                result = result.to(Device::CPU);
            }
            break;
        }

        default:
            LFS_ASSERT_MSG(false,
                           "unknown tensor load operation");
        }

        return result;
    }

    Tensor Tensor::multinomial(const Tensor& weights, int num_samples, bool replacement, std::optional<uint64_t> seed) {
        LFS_ASSERT_MSG(weights.is_valid() && weights.ndim() == 1,
                       "multinomial requires valid rank-1 weights");
        LFS_ASSERT_MSG(weights.dtype() == DataType::Float32,
                       "multinomial weights must be Float32");
        LFS_ASSERT_MSG(num_samples > 0,
                       "multinomial sample count must be positive");
        LFS_ASSERT_MSG(replacement || static_cast<size_t>(num_samples) <= weights.numel(),
                       "multinomial cannot sample more entries than weights without replacement");

        // The kernels scan weights densely. Force a contiguous logical copy at
        // the API boundary so validation and
        // device sampling always see the same probability mass (strided column
        // views from densify LAS paths are training-reachable).
        Tensor weights_materialized;
        const Tensor& dense_weights = weights.contiguous_read(weights_materialized);
        LFS_ASSERT_MSG(dense_weights.is_contiguous(),
                       "multinomial requires contiguous weights after materialize firewall");

        // Every GPU backend checks the weights on the device before sampling.
        if (dense_weights.device() == Device::CPU) {
            const float* const host_weights = dense_weights.ptr<float>();
            double weight_sum = 0.0;
            for (size_t index = 0; index < dense_weights.numel(); ++index) {
                const float weight = host_weights[index];
                LFS_ASSERT_MSG(std::isfinite(weight) && weight >= 0.0f,
                               std::format("multinomial weight {} at index {} is not finite and non-negative",
                                           weight, index));
                weight_sum += weight;
            }
            LFS_ASSERT_MSG(std::isfinite(weight_sum) && weight_sum > 0.0,
                           std::format("multinomial weights sum to {}, which is not positive and finite",
                                       weight_sum));
        }

        LoadArgs args;
        args.shape = TensorShape({static_cast<size_t>(num_samples)});
        args.random_seed = seed;
        args.device = dense_weights.device();
        args.dtype = DataType::Int64; // Must be Int64 for MCMC compatibility (nonzero() returns Int64)
        // Pass dense_weights (not the possibly-strided original) so LoadOp and
        // launch_multinomial never observe non-contiguous storage.
        args.args = std::pair<void*, bool>{
            const_cast<void*>(static_cast<const void*>(&dense_weights)), replacement};
        return load(LoadOp::Multinomial, args);
    }

    Tensor Tensor::reduce(const ReduceOp op) const {
        return reduce(op, ReduceArgs{});
    }

    Tensor Tensor::reduce(ReduceOp op, const ReduceArgs& args) const {
        LFS_CUDA_BREADCRUMB_STREAM("tensor.reduce", stream());
        constexpr std::array op_names = {
            "sum", "mean", "max", "min", "prod", "any", "all",
            "std", "var", "argmax", "argmin", "count_nonzero", "norm"};
        const int op_value = static_cast<int>(op);
        LFS_ASSERT_MSG(op_value >= static_cast<int>(ReduceOp::Sum) &&
                           op_value <= static_cast<int>(ReduceOp::Norm),
                       "reduce received an unknown operation");
        const char* op_name = op_names[static_cast<size_t>(op_value)];
        debug::OpTraceGuard trace(op_name, *this, LFS_SOURCE_SITE_CURRENT());

        validate_unary_op();
        if (op == ReduceOp::Argmax || op == ReduceOp::Argmin) {
            LFS_ASSERT_MSG(dtype_ == DataType::Float32,
                           "argmax and argmin currently require Float32 input");
            LFS_ASSERT_MSG(args.axes.size() <= 1,
                           "argmax and argmin accept at most one dimension");
            if (!args.axes.empty()) {
                return op == ReduceOp::Argmax
                           ? max_with_indices(args.axes.front(), args.keepdim).second
                           : min_with_indices(args.axes.front(), args.keepdim).second;
            }

            auto flattened = reshape(TensorShape({numel()}));
            Tensor indices = op == ReduceOp::Argmax
                                 ? flattened.max_with_indices(0, false).second
                                 : flattened.min_with_indices(0, false).second;
            if (args.keepdim && ndim() > 0) {
                indices = indices.reshape(
                    TensorShape(std::vector<size_t>(ndim(), 1)));
            }
            return indices;
        }
        LFS_ASSERT_MSG(op != ReduceOp::CountNonzero && op != ReduceOp::Norm,
                       "count_nonzero and norm must use their dedicated tensor operations");
        LFS_ASSERT_MSG(dtype_ == DataType::Float32 || dtype_ == DataType::Float16 ||
                           dtype_ == DataType::Int32 || dtype_ == DataType::Bool,
                       "reduce currently supports only Float32, Float16, Int32, and Bool");
        // Float16: reduce in f32 then cast back (kernels are float-specialized).
        // Avoids silent holes in the float16 path; cost is one convert each way.
        if (dtype_ == DataType::Float16) {
            Tensor f32 = this->to(DataType::Float32);
            Tensor out = f32.reduce(op, args);
            return out.to(DataType::Float16);
        }
        if (dtype_ == DataType::Bool && op == ReduceOp::Max) {
            return reduce(ReduceOp::Any, args);
        }
        if (dtype_ == DataType::Bool && op == ReduceOp::Min) {
            return reduce(ReduceOp::All, args);
        }
        const ReductionPlan reduction = make_reduction_plan(shape_, dtype_, op, args);
        if ((op == ReduceOp::Std || op == ReduceOp::Var || op == ReduceOp::Norm)) {
            LFS_ASSERT_MSG(dtype_ == DataType::Float32,
                           "std, var, and norm reductions currently require Float32");
        }
        if (dtype_ == DataType::Int32) {
            LFS_ASSERT_MSG(op == ReduceOp::Sum ||
                               op == ReduceOp::Max || op == ReduceOp::Min ||
                               op == ReduceOp::Prod,
                           "Int32 reduction encountered an unsupported operation");
        }
        if (dtype_ == DataType::Float32) {
            LFS_ASSERT_MSG(op != ReduceOp::Any && op != ReduceOp::All,
                           "Float32 any/all reductions are unsupported");
        }
        if (numel() == 0) {
            return make_empty_reduction_result(*this, reduction, op);
        }
        if (dtype_ == DataType::Bool && device_ == Device::CPU &&
            !args.axes.empty() && args.axes.size() != shape_.rank()) {
            LFS_ASSERT_MSG(op == ReduceOp::Any || op == ReduceOp::All,
                           "partial CPU Bool reductions currently support only any and all");
        }
        if (dtype_ == DataType::Bool && device_ == Device::GPU &&
            !args.axes.empty() && args.axes.size() != shape_.rank()) {
            LFS_ASSERT_MSG(op == ReduceOp::Any || op == ReduceOp::All,
                           "partial GPU Bool reductions currently support only any and all");
            std::vector<int> sorted_axes = args.axes;
            for (int& axis : sorted_axes) {
                axis = resolve_dim(axis);
            }
            std::sort(sorted_axes.begin(), sorted_axes.end());
            bool adjacent = true;
            for (size_t i = 1; i < sorted_axes.size(); ++i) {
                adjacent = adjacent && sorted_axes[i] == sorted_axes[i - 1] + 1;
            }
            if (!adjacent) {
                // The GPU kernels reduce one run of adjacent axes, so move the
                // reduced axes to the end, keeping the others in order.
                std::vector<int> order;
                std::vector<size_t> kept_shape;
                for (int axis = 0; axis < static_cast<int>(shape_.rank()); ++axis) {
                    const bool reduced = std::binary_search(sorted_axes.begin(), sorted_axes.end(), axis);
                    if (!reduced)
                        order.push_back(axis);
                    kept_shape.push_back(reduced ? 1 : shape_[axis]);
                }
                ReduceArgs trailing = args;
                trailing.axes.clear();
                trailing.keepdim = false;
                for (const int axis : sorted_axes) {
                    trailing.axes.push_back(static_cast<int>(order.size() + trailing.axes.size()));
                }
                order.insert(order.end(), sorted_axes.begin(), sorted_axes.end());
                Tensor reduced = permute(order).contiguous().reduce(op, trailing);
                return args.keepdim ? reduced.reshape(TensorShape(kept_shape)) : reduced;
            }
        }

        // Fused transform-reduce: consume pending pointwise chain
        if (dtype_ == DataType::Float32 &&
            device_ == Device::GPU && has_lazy_expr() &&
            (op == ReduceOp::Sum || op == ReduceOp::Mean ||
             op == ReduceOp::Max || op == ReduceOp::Min ||
             op == ReduceOp::Prod)) {
            bool is_full_reduce = args.axes.empty();
            if (!is_full_reduce) {
                std::vector<int> sorted_axes = args.axes;
                for (auto& ax : sorted_axes) {
                    if (ax < 0)
                        ax += static_cast<int>(shape_.rank());
                }
                std::sort(sorted_axes.begin(), sorted_axes.end());
                sorted_axes.erase(std::unique(sorted_axes.begin(), sorted_axes.end()), sorted_axes.end());
                is_full_reduce = sorted_axes.size() == shape_.rank();
            }
            if (is_full_reduce) {
                Tensor fused_source;
                std::vector<internal::LazyPointwiseOp> fused_ops;
                if (internal::lazy_executor_try_consume_pointwise_fusion(
                        lazy_expr_id(), &fused_source, &fused_ops) &&
                    fused_source.is_valid()) {
                    fused_source.materialize_if_deferred();
                }
                if (fused_source.is_valid() &&
                    fused_source.device() == Device::GPU &&
                    fused_source.is_contiguous() &&
                    fused_source.dtype() == DataType::Float32 &&
                    !fused_ops.empty() &&
                    static_cast<int>(fused_ops.size()) <= tensor_ops::FUSED_POINTWISE_MAX_OPS) {
                    std::vector<Tensor> rhs_storage;
                    rhs_storage.reserve(fused_ops.size());
                    bool rhs_ok = true;
                    for (auto& fop : fused_ops) {
                        const auto k = fop.kind;
                        const bool is_tensor_bin =
                            k == internal::LazyPointwiseOpKind::AddTensor ||
                            k == internal::LazyPointwiseOpKind::SubTensor ||
                            k == internal::LazyPointwiseOpKind::MulTensor ||
                            k == internal::LazyPointwiseOpKind::DivTensor;
                        if (!is_tensor_bin) {
                            continue;
                        }
                        if (!fop.rhs || !fop.rhs->is_valid()) {
                            rhs_ok = false;
                            break;
                        }
                        Tensor rhs = *fop.rhs;
                        rhs.materialize_if_deferred();
                        if (!rhs.is_valid() || rhs.device() != Device::GPU ||
                            !rhs.is_contiguous() || rhs.dtype() != DataType::Float32 ||
                            rhs.shape() != fused_source.shape()) {
                            rhs_ok = false;
                            break;
                        }
                        internal::require_same_gpu_backend(
                            fused_source, rhs, "fused transform reduce");
                        rhs_storage.push_back(std::move(rhs));
                    }
                    if (rhs_ok) {
                        tensor_ops::FusedPointwiseOpChain chain{};
                        chain.num_ops = static_cast<int>(fused_ops.size());
                        size_t rhs_i = 0;
                        for (int i = 0; i < chain.num_ops; ++i) {
                            chain.ops[i].kind = static_cast<uint8_t>(fused_ops[i].kind);
                            chain.ops[i].scalar = fused_ops[i].scalar;
                            const auto k = fused_ops[i].kind;
                            const bool is_tensor_bin =
                                k == internal::LazyPointwiseOpKind::AddTensor ||
                                k == internal::LazyPointwiseOpKind::SubTensor ||
                                k == internal::LazyPointwiseOpKind::MulTensor ||
                                k == internal::LazyPointwiseOpKind::DivTensor;
                            if (is_tensor_bin) {
                                chain.ops[i].rhs = internal::chain_operand_address(
                                    internal::storage_ref(rhs_storage[rhs_i]));
                                ++rhs_i;
                            } else {
                                chain.ops[i].rhs = nullptr;
                            }
                        }

                        const size_t n = fused_source.numel();
                        Tensor result;
                        {
                            cudaStream_t execution_stream =
                                prepare_inputs_for_stream({&fused_source});
                            for (const auto& r : rhs_storage) {
                                execution_stream =
                                    prepare_inputs_for_stream({&r}, execution_stream);
                            }
                            CUDAStreamGuard guard(execution_stream);
                            result = internal::allocate_like(
                                fused_source,
                                TensorShape(args.keepdim
                                                ? std::vector<size_t>(shape_.rank(), 1)
                                                : std::vector<size_t>{}),
                                DataType::Float32);
                            result.set_stream(execution_stream);
                            internal::ReduceProgram program{
                                .op = op,
                                .axis_count = fused_source.ndim(),
                                .keepdim = args.keepdim,
                                .result_dtype = DataType::Float32,
                            };
                            std::iota(program.axes.begin(),
                                      program.axes.begin() + program.axis_count, 0);
                            std::vector<internal::StorageRef> rhs_refs;
                            rhs_refs.reserve(rhs_storage.size());
                            for (const auto& r : rhs_storage) {
                                rhs_refs.push_back(internal::storage_ref(r));
                            }
                            internal::backend_ops_for(fused_source).fused_transform_reduce(internal::storage_ref(fused_source), internal::storage_ref(result), n, chain, program, rhs_refs, internal::ExecContext{execution_stream});
                        }

                        internal::lazy_executor_diagnostics_counters_increment_fused();
                        internal::lazy_executor_diagnostics_counters_increment_fused_reduce();
                        internal::lazy_ir_record_reduce(*this, result, op_name);
                        return result;
                    }
                }
            }
        }

        // Fused segmented transform-reduce: last-dim reduction with producer pointwise chain
        if (dtype_ == DataType::Float32 &&
            device_ == Device::GPU && has_lazy_expr() &&
            (op == ReduceOp::Sum || op == ReduceOp::Mean ||
             op == ReduceOp::Max || op == ReduceOp::Min ||
             op == ReduceOp::Prod) &&
            args.axes.size() == 1 && shape_.rank() >= 2) {
            int dim = args.axes[0];
            if (dim < 0)
                dim += static_cast<int>(shape_.rank());
            if (dim == static_cast<int>(shape_.rank()) - 1) {
                Tensor fused_source;
                std::vector<internal::LazyPointwiseOp> fused_ops;
                if (internal::lazy_executor_try_consume_pointwise_fusion(
                        lazy_expr_id(), &fused_source, &fused_ops) &&
                    fused_source.is_valid()) {
                    fused_source.materialize_if_deferred();
                }
                if (fused_source.is_valid() &&
                    fused_source.device() == Device::GPU &&
                    fused_source.is_contiguous() &&
                    fused_source.dtype() == DataType::Float32 &&
                    !fused_ops.empty() &&
                    static_cast<int>(fused_ops.size()) <= tensor_ops::FUSED_POINTWISE_MAX_OPS) {
                    std::vector<Tensor> rhs_storage;
                    rhs_storage.reserve(fused_ops.size());
                    bool rhs_ok = true;
                    for (auto& fop : fused_ops) {
                        const auto k = fop.kind;
                        const bool is_tensor_bin =
                            k == internal::LazyPointwiseOpKind::AddTensor ||
                            k == internal::LazyPointwiseOpKind::SubTensor ||
                            k == internal::LazyPointwiseOpKind::MulTensor ||
                            k == internal::LazyPointwiseOpKind::DivTensor;
                        if (!is_tensor_bin) {
                            continue;
                        }
                        if (!fop.rhs || !fop.rhs->is_valid()) {
                            rhs_ok = false;
                            break;
                        }
                        Tensor rhs = *fop.rhs;
                        rhs.materialize_if_deferred();
                        if (!rhs.is_valid() || rhs.device() != Device::GPU ||
                            !rhs.is_contiguous() || rhs.dtype() != DataType::Float32 ||
                            rhs.shape() != fused_source.shape()) {
                            rhs_ok = false;
                            break;
                        }
                        internal::require_same_gpu_backend(
                            fused_source, rhs, "fused segmented transform reduce");
                        rhs_storage.push_back(std::move(rhs));
                    }
                    if (rhs_ok) {
                        tensor_ops::FusedPointwiseOpChain chain{};
                        chain.num_ops = static_cast<int>(fused_ops.size());
                        size_t rhs_i = 0;
                        for (int i = 0; i < chain.num_ops; ++i) {
                            chain.ops[i].kind = static_cast<uint8_t>(fused_ops[i].kind);
                            chain.ops[i].scalar = fused_ops[i].scalar;
                            const auto k = fused_ops[i].kind;
                            const bool is_tensor_bin =
                                k == internal::LazyPointwiseOpKind::AddTensor ||
                                k == internal::LazyPointwiseOpKind::SubTensor ||
                                k == internal::LazyPointwiseOpKind::MulTensor ||
                                k == internal::LazyPointwiseOpKind::DivTensor;
                            if (is_tensor_bin) {
                                chain.ops[i].rhs = internal::chain_operand_address(
                                    internal::storage_ref(rhs_storage[rhs_i]));
                                ++rhs_i;
                            } else {
                                chain.ops[i].rhs = nullptr;
                            }
                        }

                        LFS_ASSERT_MSG(fused_source.shape().rank() > 0,
                                       std::format("fused segmented reduction source must have at least "
                                                   "one dimension before reading the last dimension "
                                                   "(source_shape={}, source_rank={}, source_numel={}, "
                                                   "reduction_op={})",
                                                   fused_source.shape().str(), fused_source.shape().rank(),
                                                   fused_source.numel(), op_name));
                        const size_t segment_size = fused_source.shape()[fused_source.shape().rank() - 1];
                        LFS_ASSERT_MSG(segment_size > 0,
                                       std::format("fused segmented reduction requires a non-empty "
                                                   "last dimension before division "
                                                   "(segment_size={}, source_shape={}, source_numel={}, "
                                                   "reduction_op={})",
                                                   segment_size, fused_source.shape().str(),
                                                   fused_source.numel(), op_name));
                        LFS_ASSERT_MSG(fused_source.numel() % segment_size == 0,
                                       std::format("fused segmented reduction source size must be an "
                                                   "exact multiple of the segment size "
                                                   "(source_numel={}, segment_size={}, source_shape={}, "
                                                   "reduction_op={})",
                                                   fused_source.numel(), segment_size,
                                                   fused_source.shape().str(), op_name));
                        const size_t num_segments = fused_source.numel() / segment_size;
                        LFS_ASSERT_MSG(num_segments > 0,
                                       std::format("fused segmented reduction requires at least one segment "
                                                   "(num_segments={}, source_numel={}, segment_size={}, "
                                                   "source_shape={}, reduction_op={})",
                                                   num_segments, fused_source.numel(), segment_size,
                                                   fused_source.shape().str(), op_name));

                        std::vector<size_t> out_shape;
                        for (size_t i = 0; i < shape_.rank() - 1; ++i) {
                            out_shape.push_back(shape_[i]);
                        }
                        if (args.keepdim) {
                            out_shape.push_back(1);
                        }

                        Tensor result;
                        {
                            cudaStream_t execution_stream =
                                prepare_inputs_for_stream({&fused_source});
                            for (const auto& r : rhs_storage) {
                                execution_stream =
                                    prepare_inputs_for_stream({&r}, execution_stream);
                            }
                            CUDAStreamGuard guard(execution_stream);
                            result = internal::allocate_like(
                                fused_source, TensorShape(out_shape), DataType::Float32);
                            result.set_stream(execution_stream);
                            internal::ReduceProgram program{
                                .op = op,
                                .axis_count = 1,
                                .keepdim = args.keepdim,
                                .result_dtype = DataType::Float32,
                            };
                            program.axes[0] = static_cast<int>(fused_source.ndim()) - 1;
                            std::vector<internal::StorageRef> rhs_refs;
                            rhs_refs.reserve(rhs_storage.size());
                            for (const auto& r : rhs_storage) {
                                rhs_refs.push_back(internal::storage_ref(r));
                            }
                            internal::backend_ops_for(fused_source)
                                .fused_segmented_transform_reduce(
                                    internal::storage_ref(fused_source),
                                    internal::storage_ref(result), num_segments,
                                    segment_size, chain, program, rhs_refs,
                                    internal::ExecContext{execution_stream});
                        }

                        internal::lazy_executor_diagnostics_counters_increment_fused();
                        internal::lazy_executor_diagnostics_counters_increment_fused_reduce();
                        internal::lazy_ir_record_reduce(*this, result, op_name);
                        return result;
                    } // rhs_ok
                }
            }
        }

        // Materialize deferred tensors before the reduce kernels capture raw shape/data pointers.
        // data_ptr() triggers materialization which std::moves internal state; if shape pointers
        // were captured before that move, they dangle. Materializing up front is safe and cheap
        // (no-op for already-materialized tensors).
        pin_operands({this});

        // FAST PATH: 2D dim=0 reduction (column sums) - use specialized kernel
        // This is faster than transpose+contiguous+reduce because it avoids the copy.
        // Honor path override so microbench can A/B strided_fast vs transpose on 2D.
        {
            using RP = internal::ReductionTuningPath;
            const RP override = internal::reduction_tuning_override();
            const bool force_w2 = (override == RP::StridedFast || override == RP::Transpose);
            if (!force_w2 && args.axes.size() == 1 && device_ == Device::GPU &&
                shape_.rank() == 2 && dtype_ == DataType::Float32 && is_contiguous_) {
                int dim = args.axes[0];
                if (dim < 0)
                    dim += 2;
                if (dim == 0 && (op == ReduceOp::Sum || op == ReduceOp::Mean ||
                                 op == ReduceOp::Max || op == ReduceOp::Min)) {
                    size_t M = shape_[0]; // rows (reduction dim)
                    size_t N = shape_[1]; // cols (output size)

                    std::vector<size_t> out_shape =
                        args.keepdim ? std::vector<size_t>{1, N} : std::vector<size_t>{N};
                    auto result =
                        empty_on_tensor_stream(TensorShape(out_shape), device_, dtype_, *this);

                    internal::ReduceProgram program{
                        .op = op,
                        .axis_count = 1,
                        .keepdim = args.keepdim,
                        .result_dtype = dtype_,
                    };
                    program.axes[0] = 0;
                    internal::backend_ops_for(*this).column_reduce(
                        internal::storage_ref(*this), internal::storage_ref(result),
                        M, N, program, internal::ExecContext{result.stream()});
                    internal::record_reduction_tuning_path(RP::Column);
                    internal::lazy_ir_record_reduce(*this, result, op_name);
                    return result;
                }
            }
        }

        // non-last-dim reduce with large inner_size.
        // Prefer modern strided/column-style kernel over permute+contiguous when
        // the measured heuristic says so; keep transpose for the cheap-copy edge
        // class (argmin of microbench — see should_prefer_strided_over_transpose).
        // Float16 is converted at reduce entry, so this path is Float32 only.
        if (args.axes.size() == 1 && device_ == Device::GPU && shape_.rank() >= 2 &&
            is_contiguous_ && dtype_ == DataType::Float32 &&
            (op == ReduceOp::Sum || op == ReduceOp::Mean ||
             op == ReduceOp::Max || op == ReduceOp::Min)) {
            int dim = args.axes[0];
            if (dim < 0)
                dim += static_cast<int>(shape_.rank());

            if (dim >= 0 && dim < static_cast<int>(shape_.rank()) - 1) {
                size_t outer_size = 1;
                for (int i = 0; i < dim; ++i) {
                    outer_size *= shape_[static_cast<size_t>(i)];
                }
                const size_t reduce_size = shape_[static_cast<size_t>(dim)];
                size_t inner_size = 1;
                for (size_t i = static_cast<size_t>(dim) + 1; i < shape_.rank(); ++i) {
                    inner_size *= shape_[i];
                }

                if (inner_size >= 256) {
                    using RP = internal::ReductionTuningPath;
                    const RP override = internal::reduction_tuning_override();
                    bool use_strided = internal::prefer_strided_reduction(outer_size, reduce_size, inner_size);
                    if (override == RP::StridedFast)
                        use_strided = true;
                    else if (override == RP::Transpose)
                        use_strided = false;

                    if (use_strided) {
                        std::vector<size_t> out_dims;
                        for (size_t i = 0; i < shape_.rank(); ++i) {
                            if (static_cast<int>(i) == dim) {
                                if (args.keepdim)
                                    out_dims.push_back(1);
                            } else {
                                out_dims.push_back(shape_[i]);
                            }
                        }
                        auto result = empty_on_tensor_stream(
                            TensorShape(out_dims), device_, dtype_, *this);
                        internal::ReduceProgram program{
                            .op = op,
                            .axis_count = 1,
                            .keepdim = args.keepdim,
                            .result_dtype = dtype_,
                        };
                        program.axes[0] = dim;
                        internal::backend_ops_for(*this).strided_reduce(
                            internal::storage_ref(*this), internal::storage_ref(result),
                            outer_size, reduce_size, inner_size, program,
                            internal::ExecContext{result.stream()});
                        internal::record_reduction_tuning_path(RP::StridedFast);
                        internal::lazy_ir_record_reduce(*this, result, op_name);
                        return result;
                    }

                    // Transpose path (wins for short-reduce / wide-output edge class)
                    std::vector<int> perm;
                    for (size_t i = 0; i < shape_.rank(); ++i) {
                        if (static_cast<int>(i) != dim) {
                            perm.push_back(static_cast<int>(i));
                        }
                    }
                    perm.push_back(dim);

                    Tensor transposed = this->permute(perm).contiguous();
                    internal::record_reduction_tuning_path(RP::Transpose);

                    ReduceArgs new_args = args;
                    new_args.axes = {static_cast<int>(transposed.shape().rank()) - 1};

                    Tensor reduced = transposed.reduce(op, new_args);
                    if (!args.keepdim) {
                        return reduced;
                    }

                    std::vector<int> inverse_perm(perm.size());
                    for (size_t i = 0; i < perm.size(); ++i) {
                        inverse_perm[static_cast<size_t>(perm[i])] = static_cast<int>(i);
                    }
                    return reduced.permute(inverse_perm);
                }
            }
        }

        // Reduce kernel expects contiguous memory
        const Tensor* input = this;
        Tensor contiguous_copy;
        if (!is_contiguous()) {
            contiguous_copy = this->contiguous();
            input = &contiguous_copy;
        }

        // Special handling for Std and Var
        if (op == ReduceOp::Std || op == ReduceOp::Var) {
            // Use the dedicated unbiased field from ReduceArgs
            bool unbiased = args.unbiased;

            ReduceArgs mean_args = args;
            mean_args.args = std::monostate{};
            mean_args.keepdim = true;
            auto mean_tensor = reduce(ReduceOp::Mean, mean_args);

            Tensor mean_broadcast = (mean_tensor.shape() == shape_)
                                        ? mean_tensor.clone()
                                        : mean_tensor.broadcast_to(shape_);

            auto diff = this->sub(mean_broadcast);
            auto squared = diff.mul(diff);

            // Compute sum of squared differences
            ReduceArgs sum_args = args;
            sum_args.args = std::monostate{};
            auto sum_sq = squared.reduce(ReduceOp::Sum, sum_args);

            // Calculate N (number of elements being reduced)
            std::vector<int> axes = args.axes;
            if (axes.empty()) {
                axes.resize(shape_.rank());
                std::iota(axes.begin(), axes.end(), 0);
            }

            size_t reduce_count = 1;
            for (int ax : axes) {
                int resolved = resolve_dim(ax);
                if (resolved >= 0 && resolved < static_cast<int>(shape_.rank())) {
                    reduce_count *= shape_[resolved];
                }
            }

            const float correction = static_cast<float>(reduce_count) -
                                     (unbiased ? 1.0f : 0.0f);

            auto variance = sum_sq.div(correction);

            if (op == ReduceOp::Var) {
                return variance;
            } else {
                return variance.sqrt();
            }
        }

        const std::vector<int>& axes = reduction.axes;
        const std::vector<size_t>& out_shape = reduction.output_shape;
        const DataType out_dtype = reduction.result_dtype;

        std::optional<CUDAStreamGuard> execution_guard;
        if (input->device_ == Device::GPU) {
            const cudaStream_t execution_stream = prepare_inputs_for_stream({input});
            execution_guard.emplace(execution_stream);
        }

        auto result = internal::allocate_like(
            *input, TensorShape(out_shape), out_dtype);
        if (input->device_ == Device::GPU)
            result.set_stream(getCurrentCUDAStream());

        if (input->device_ == Device::GPU) {
            pin_operands({input});
            LFS_ASSERT_MSG(axes.size() <= MAX_TENSOR_RANK,
                           "reduction axis count exceeds MAX_TENSOR_RANK");
            internal::ReduceProgram program{
                .op = op,
                .axis_count = axes.size(),
                .keepdim = args.keepdim,
                .result_dtype = out_dtype,
            };
            std::copy(axes.begin(), axes.end(), program.axes.begin());
            internal::backend_ops_for(*input).reduce(
                internal::storage_ref(*input), internal::storage_ref(result),
                internal::strided_layout(*input), program,
                internal::ExecContext{result.stream()});
            // No sync - tensor operation
        } else {
            // CPU implementation

            // Handle Int32 dtype
            if (input->dtype_ == DataType::Int32) {
                reduce_int32_cpu(
                    static_cast<const int32_t*>(input->data_ptr()), result.data_ptr(),
                    input->shape_, input->strides_, reduction, op, result.numel());
                return result;
            }

            // Full Bool arithmetic reductions produce Int64 results.
            if (input->dtype_ == DataType::Bool &&
                axes.size() == input->shape_.rank() &&
                op != ReduceOp::Any && op != ReduceOp::All) {
                const unsigned char* src =
                    static_cast<const unsigned char*>(input->data_ptr());
                int64_t* dst = static_cast<int64_t*>(result.data_ptr());
                int64_t true_count = 0;
                for (size_t i = 0; i < input->numel(); ++i) {
                    true_count += src[i] != 0 ? 1 : 0;
                }

                switch (op) {
                case ReduceOp::Sum:
                    dst[0] = true_count;
                    break;
                case ReduceOp::Mean:
                    dst[0] = true_count / static_cast<int64_t>(input->numel());
                    break;
                case ReduceOp::Max:
                    dst[0] = true_count != 0 ? 1 : 0;
                    break;
                case ReduceOp::Min:
                case ReduceOp::Prod:
                    dst[0] = true_count == static_cast<int64_t>(input->numel()) ? 1 : 0;
                    break;
                default:
                    LFS_ASSERT_MSG(false,
                                   "CPU Bool reduction encountered an unsupported operation");
                }
                return result;
            }

            // Handle Bool dtype for Any/All operations
            if (input->dtype_ == DataType::Bool && (op == ReduceOp::Any || op == ReduceOp::All)) {
                // For non-contiguous tensors, make contiguous first for correct linear access
                const Tensor* src_tensor = input;
                Tensor contiguous_copy;
                if (!input->is_contiguous_) {
                    contiguous_copy = input->contiguous();
                    src_tensor = &contiguous_copy;
                }

                const unsigned char* src = static_cast<const unsigned char*>(src_tensor->data_ptr());
                unsigned char* dst = static_cast<unsigned char*>(result.data_ptr());

                // Full reduction to scalar
                if (axes.size() == input->shape_.rank()) {
                    if (op == ReduceOp::Any) {
                        bool any_true = false;
                        for (size_t i = 0; i < src_tensor->numel(); ++i) {
                            if (src[i]) {
                                any_true = true;
                                break;
                            }
                        }
                        dst[0] = any_true ? 1 : 0;
                    } else { // ReduceOp::All
                        bool all_true = true;
                        for (size_t i = 0; i < src_tensor->numel(); ++i) {
                            if (!src[i]) {
                                all_true = false;
                                break;
                            }
                        }
                        dst[0] = all_true ? 1 : 0;
                    }
                    return result;
                }

                // Axis-specific reduction for Bool
                // Build mask of which dimensions are reduced
                std::vector<bool> is_reduced_dim(input->shape_.rank(), false);
                for (int ax : axes) {
                    int resolved = input->resolve_dim(ax);
                    if (resolved >= 0 && resolved < static_cast<int>(input->shape_.rank())) {
                        is_reduced_dim[resolved] = true;
                    }
                }

                const auto& input_strides = input->strides_;
                std::vector<size_t> out_shape_vec;
                for (size_t i = 0; i < input->shape_.rank(); ++i) {
                    if (!is_reduced_dim[i]) {
                        out_shape_vec.push_back(input->shape_[i]);
                    }
                }

                std::vector<size_t> output_strides;
                if (!out_shape_vec.empty()) {
                    output_strides.resize(out_shape_vec.size());
                    output_strides.back() = 1;
                    for (int i = static_cast<int>(out_shape_vec.size()) - 2; i >= 0; --i) {
                        output_strides[i] = output_strides[i + 1] * out_shape_vec[i + 1];
                    }
                }

                size_t output_elements = result.numel();

                // Calculate how many elements to reduce per output element
                size_t reduce_count = 1;
                std::vector<size_t> reduced_dims;
                for (size_t i = 0; i < input->shape_.rank(); ++i) {
                    if (is_reduced_dim[i]) {
                        reduced_dims.push_back(i);
                        reduce_count *= input->shape_[i];
                    }
                }

                // Perform reduction
                for (size_t out_idx = 0; out_idx < output_elements; ++out_idx) {
                    // Convert output linear index to coordinates in output space
                    std::vector<size_t> out_coords;
                    if (!out_shape_vec.empty()) {
                        out_coords.resize(out_shape_vec.size());
                        size_t temp = out_idx;
                        for (size_t i = 0; i < out_shape_vec.size(); ++i) {
                            out_coords[i] = temp / output_strides[i];
                            temp %= output_strides[i];
                        }
                    }

                    // Map output coords back to base input coords
                    std::vector<size_t> base_input_coords(input->shape_.rank());
                    size_t out_coord_idx = 0;
                    for (size_t i = 0; i < input->shape_.rank(); ++i) {
                        if (!is_reduced_dim[i]) {
                            base_input_coords[i] = out_coords[out_coord_idx++];
                        } else {
                            base_input_coords[i] = 0;
                        }
                    }

                    // Initialize result with identity value
                    bool result_val = (op == ReduceOp::All); // All starts true, Any starts false

                    // Iterate through all combinations of reduced dimensions
                    for (size_t r = 0; r < reduce_count; ++r) {
                        // Compute coordinates in the reduced dimensions
                        size_t temp_r = r;
                        std::vector<size_t> full_input_coords = base_input_coords;

                        // Fill in reduced dimensions - work backwards for row-major order
                        for (int rd_idx = static_cast<int>(reduced_dims.size()) - 1; rd_idx >= 0; --rd_idx) {
                            size_t dim = reduced_dims[rd_idx];
                            full_input_coords[dim] = temp_r % input->shape_[dim];
                            temp_r /= input->shape_[dim];
                        }

                        // Calculate linear input index
                        size_t in_idx = 0;
                        for (size_t i = 0; i < input->shape_.rank(); ++i) {
                            in_idx += full_input_coords[i] * input_strides[i];
                        }

                        // Apply reduction operation
                        bool val = src[in_idx] != 0;
                        if (op == ReduceOp::Any) {
                            if (val) {
                                result_val = true;
                                break; // Short-circuit: found a true value
                            }
                        } else { // ReduceOp::All
                            if (!val) {
                                result_val = false;
                                break; // Short-circuit: found a false value
                            }
                        }
                    }

                    dst[out_idx] = result_val ? 1 : 0;
                }

                return result;
            }

            // Float32 implementation
            const float* src = static_cast<const float*>(input->data_ptr());
            float* dst = static_cast<float*>(result.data_ptr());

            // Full reduction to scalar
            if (axes.size() == input->shape_.rank()) {
                if (op == ReduceOp::Sum) {
                    // Use double accumulation to avoid FP32 precision loss
                    double sum = 0.0;
                    for (size_t i = 0; i < input->numel(); ++i) {
                        sum += src[i];
                    }
                    dst[0] = static_cast<float>(sum);
                } else if (op == ReduceOp::Mean) {
                    // Use double accumulation to avoid FP32 precision loss
                    double sum = 0.0;
                    for (size_t i = 0; i < input->numel(); ++i) {
                        sum += src[i];
                    }
                    dst[0] = static_cast<float>(sum / input->numel());
                } else if (op == ReduceOp::Max) {
                    float max_val = src[0];
                    for (size_t i = 1; i < input->numel(); ++i) {
                        max_val = ops::max_reduce_op{}(max_val, src[i]);
                    }
                    dst[0] = max_val;
                } else if (op == ReduceOp::Min) {
                    float min_val = src[0];
                    for (size_t i = 1; i < input->numel(); ++i) {
                        min_val = ops::min_reduce_op{}(min_val, src[i]);
                    }
                    dst[0] = min_val;
                } else if (op == ReduceOp::Prod) {
                    float prod = 1.0f;
                    for (size_t i = 0; i < input->numel(); ++i) {
                        prod *= src[i];
                    }
                    dst[0] = prod;
                } else {
                    LFS_ASSERT_MSG(false,
                                   "full CPU Float32 reduction encountered an unsupported operation");
                }
                return result;
            }

            // Axis-specific reduction - general implementation
            // Build mask of which dimensions are reduced
            std::vector<bool> is_reduced_dim(input->shape_.rank(), false);
            for (int ax : axes) {
                int resolved = input->resolve_dim(ax);
                if (resolved >= 0 && resolved < static_cast<int>(input->shape_.rank())) {
                    is_reduced_dim[resolved] = true;
                }
            }

            const auto& input_strides = input->strides_;

            std::vector<size_t> out_shape_vec;
            for (size_t i = 0; i < input->shape_.rank(); ++i) {
                if (!is_reduced_dim[i]) {
                    out_shape_vec.push_back(input->shape_[i]);
                }
            }

            std::vector<size_t> output_strides;
            if (!out_shape_vec.empty()) {
                output_strides.resize(out_shape_vec.size());
                output_strides.back() = 1;
                for (int i = static_cast<int>(out_shape_vec.size()) - 2; i >= 0; --i) {
                    output_strides[i] = output_strides[i + 1] * out_shape_vec[i + 1];
                }
            }

            size_t output_elements = result.numel();

            // Calculate how many elements to reduce per output element
            size_t reduce_count = 1;
            std::vector<size_t> reduced_dims;
            for (size_t i = 0; i < input->shape_.rank(); ++i) {
                if (is_reduced_dim[i]) {
                    reduced_dims.push_back(i);
                    reduce_count *= input->shape_[i];
                }
            }

            // Perform reduction
            for (size_t out_idx = 0; out_idx < output_elements; ++out_idx) {
                // Convert output linear index to coordinates in output space
                std::vector<size_t> out_coords;
                if (!out_shape_vec.empty()) {
                    out_coords.resize(out_shape_vec.size());
                    size_t temp = out_idx;
                    for (size_t i = 0; i < out_shape_vec.size(); ++i) {
                        out_coords[i] = temp / output_strides[i];
                        temp %= output_strides[i];
                    }
                }

                // Map output coords back to base input coords
                std::vector<size_t> base_input_coords(input->shape_.rank());
                size_t out_coord_idx = 0;
                for (size_t i = 0; i < input->shape_.rank(); ++i) {
                    if (!is_reduced_dim[i]) {
                        base_input_coords[i] = out_coords[out_coord_idx++];
                    } else {
                        base_input_coords[i] = 0;
                    }
                }

                // Initialize result with identity value for this output element
                // Use double for sum/mean to avoid FP32 precision loss
                double result_val_double = 0.0;
                float result_val_float = 0.0f;

                if (op == ReduceOp::Max) {
                    result_val_float = -std::numeric_limits<float>::infinity();
                } else if (op == ReduceOp::Min) {
                    result_val_float = std::numeric_limits<float>::infinity();
                } else if (op == ReduceOp::Prod) {
                    result_val_float = 1.0f;
                }

                // Iterate through all combinations of reduced dimensions
                for (size_t r = 0; r < reduce_count; ++r) {
                    // Compute coordinates in the reduced dimensions
                    size_t temp_r = r;
                    std::vector<size_t> full_input_coords = base_input_coords;

                    // Fill in reduced dimensions - work backwards for row-major order
                    for (int rd_idx = static_cast<int>(reduced_dims.size()) - 1; rd_idx >= 0; --rd_idx) {
                        size_t dim = reduced_dims[rd_idx];
                        full_input_coords[dim] = temp_r % shape_[dim];
                        temp_r /= shape_[dim];
                    }

                    // Calculate linear input index
                    size_t in_idx = 0;
                    for (size_t i = 0; i < shape_.rank(); ++i) {
                        in_idx += full_input_coords[i] * input_strides[i];
                    }

                    // Apply reduction operation
                    float val = src[in_idx];
                    switch (op) {
                    case ReduceOp::Sum:
                    case ReduceOp::Mean:          // Mean accumulates like sum, then divides at end
                        result_val_double += val; // Use double accumulation
                        break;
                    case ReduceOp::Max:
                        result_val_float = ops::max_reduce_op{}(result_val_float, val);
                        break;
                    case ReduceOp::Min:
                        result_val_float = ops::min_reduce_op{}(result_val_float, val);
                        break;
                    case ReduceOp::Prod:
                        result_val_float *= val;
                        break;
                    default:
                        LFS_ASSERT_MSG(false,
                                       "CPU Float32 reduction encountered an unsupported operation");
                    }
                }

                // Store result (apply mean if needed)
                if (op == ReduceOp::Sum) {
                    dst[out_idx] = static_cast<float>(result_val_double);
                } else if (op == ReduceOp::Mean) {
                    dst[out_idx] = static_cast<float>(result_val_double / reduce_count);
                } else {
                    dst[out_idx] = result_val_float;
                }
            }
        }

        internal::lazy_ir_record_reduce(*input, result, op_name);
        return result;
    }

    // ============= TERNARY OPERATIONS =============

    Tensor Tensor::ternary(const Tensor& b, const Tensor& c) const {
        validate_ternary_op(b, c);
        LFS_ASSERT_MSG(dtype_ == DataType::Bool,
                       "where condition must have Bool dtype");

        if (numel() == 0 || b.numel() == 0 || c.numel() == 0) {
            LFS_ASSERT_MSG(broadcast::can_broadcast(shape_.dims(), b.shape().dims()),
                           "where inputs have incompatible broadcast shapes");
            auto shape_ab = this->broadcast_shape(b.shape());

            auto shape_abc_vec = broadcast::shape(shape_ab.dims(), c.shape().dims());
            LFS_ASSERT_MSG(broadcast::can_broadcast(shape_ab.dims(), c.shape().dims()),
                           "where inputs have incompatible broadcast shapes");

            DataType out_dtype = promote_types(b.dtype(), c.dtype());
            return internal::allocate_like(
                *this, TensorShape(shape_abc_vec), out_dtype);
        }

        LFS_ASSERT_MSG(broadcast::can_broadcast(shape_.dims(), b.shape().dims()),
                       "where condition and x shapes are incompatible");
        auto shape_ab = this->broadcast_shape(b.shape());

        auto shape_abc_vec = broadcast::shape(shape_ab.dims(), c.shape().dims());
        LFS_ASSERT_MSG(broadcast::can_broadcast(shape_ab.dims(), c.shape().dims()),
                       "where input shapes are incompatible");

        TensorShape shape_abc(shape_abc_vec);

        DataType out_dtype = promote_types(b.dtype(), c.dtype());

        if (device_ == Device::GPU) {
            // Both GPU kernels index each operand's broadcast shape. Keep
            // scalar/row inputs compact, while materializing actual strides.
            const Tensor condition = contiguous();
            const Tensor x = (b.dtype() == out_dtype ? b : b.to(out_dtype)).contiguous();
            const Tensor y = (c.dtype() == out_dtype ? c : c.to(out_dtype)).contiguous();
            pin_operands({&condition, &x, &y});
            Tensor result = internal::allocate_like(*this, shape_abc, out_dtype);
            prepare_inputs_for_stream({&condition, &x, &y}, result.stream());
            internal::backend_ops_for(result).where(
                internal::storage_ref(condition), internal::storage_ref(x),
                internal::storage_ref(y), internal::storage_ref(result),
                internal::strided_layout(condition), internal::strided_layout(x),
                internal::strided_layout(y), internal::strided_layout(result),
                internal::ExecContext{result.stream()});
            return result;
        }

        // CPU selection reads dense arrays with the full result shape.
        Tensor a_broadcast, b_broadcast, c_broadcast;

        if (shape_ == shape_abc) {
            a_broadcast = *this;
        } else {
            a_broadcast = broadcast_to(shape_abc).contiguous();
        }

        if (b.shape() == shape_abc) {
            b_broadcast = b;
        } else {
            b_broadcast = b.broadcast_to(shape_abc).contiguous();
        }

        if (c.shape() == shape_abc) {
            c_broadcast = c;
        } else {
            c_broadcast = c.broadcast_to(shape_abc).contiguous();
        }

        Tensor b_cast = (b_broadcast.dtype() == out_dtype) ? b_broadcast : b_broadcast.to(out_dtype);
        Tensor c_cast = (c_broadcast.dtype() == out_dtype) ? c_broadcast : c_broadcast.to(out_dtype);
        LFS_ASSERT_MSG(b_cast.is_valid() && c_cast.is_valid(),
                       std::format("where failed to cast inputs to output dtype {}",
                                   dtype_name(out_dtype)));

        Tensor cond_cpu = a_broadcast.contiguous();
        Tensor x_cpu = b_cast.contiguous();
        Tensor y_cpu = c_cast.contiguous();
        LFS_ASSERT_MSG(cond_cpu.is_valid() && x_cpu.is_valid() && y_cpu.is_valid(),
                       std::format("where failed to materialize host tensors for dtype {}",
                                   dtype_name(out_dtype)));

        pin_operands({&cond_cpu, &x_cpu, &y_cpu});
        Tensor result_cpu = Tensor::empty(shape_abc, Device::CPU, out_dtype);
        const unsigned char* cond = cond_cpu.ptr<unsigned char>();
        const char* x = static_cast<const char*>(x_cpu.data_ptr());
        const char* y = static_cast<const char*>(y_cpu.data_ptr());
        char* dst = static_cast<char*>(result_cpu.data_ptr());
        const size_t elem_size = dtype_size(out_dtype);

        for (size_t i = 0; i < result_cpu.numel(); ++i) {
            const char* src = cond[i] ? (x + i * elem_size) : (y + i * elem_size);
            std::memcpy(dst + i * elem_size, src, elem_size);
        }

        return result_cpu;
    }

    Tensor Tensor::where(const Tensor& condition, const Tensor& x, const Tensor& y) {
        tensor_contract::require_valid(
            condition, "where", "condition", LFS_SOURCE_SITE_CURRENT());
        tensor_contract::require_valid(
            x, "where", "true value", LFS_SOURCE_SITE_CURRENT());
        tensor_contract::require_valid(
            y, "where", "false value", LFS_SOURCE_SITE_CURRENT());
        tensor_contract::require_dtype(
            condition, DataType::Bool, "where", "condition", LFS_SOURCE_SITE_CURRENT());
        tensor_contract::require_same_device(
            condition, x, "where", "condition", "true value", LFS_SOURCE_SITE_CURRENT());
        tensor_contract::require_same_device(
            condition, y, "where", "condition", "false value", LFS_SOURCE_SITE_CURRENT());
        return condition.ternary(x, y);
    }

    float Tensor::norm(float p) const {
        LFS_ASSERT_MSG(is_valid(),
                       "norm requires a valid tensor");
        LFS_ASSERT_MSG(dtype_ == DataType::Float32,
                       "norm currently supports only Float32");
        LFS_ASSERT_MSG(!std::isnan(p),
                       "norm order cannot be NaN");

        if (p == 2.0f) {
            auto squared = this->mul(*this);
            return std::sqrt(squared.sum_scalar());
        } else if (p == 1.0f) {
            return this->abs().sum_scalar();
        } else if (p == 0.0f) {
            return this->ne(0.0f).sum_scalar();
        } else if (std::isinf(p)) {
            return p > 0.0f ? this->abs().max_scalar()
                            : this->abs().min_scalar();
        } else {
            auto abs_vals = this->abs();
            auto powered = abs_vals.pow(p);
            auto sum = powered.sum_scalar();
            return std::pow(sum, 1.0f / p);
        }
    }

    Tensor Tensor::norm(float p, std::span<const int> dims, bool keepdim) const {
        LFS_ASSERT_MSG(is_valid(),
                       "norm requires a valid tensor");
        LFS_ASSERT_MSG(dtype_ == DataType::Float32,
                       "norm currently supports only Float32");
        LFS_ASSERT_MSG(!std::isnan(p),
                       "norm order cannot be NaN");
        (void)resolve_dims(dims);

        // Special cases for common norms
        if (p == 2.0f) {
            // L2 norm: sqrt(sum(x^2))
            auto squared = this->mul(*this);
            auto sum = squared.sum(dims, keepdim);
            return sum.sqrt();
        } else if (p == 1.0f) {
            // L1 norm: sum(|x|)
            return this->abs().sum(dims, keepdim);
        } else if (std::isinf(p)) {
            if (p > 0) {
                // L-infinity norm: max(|x|)
                return this->abs().max(dims, keepdim);
            } else {
                // L-negative-infinity norm: min(|x|)
                return this->abs().min(dims, keepdim);
            }
        } else if (p == 0.0f) {
            // L0 "norm": count of non-zero elements
            // This isn't a true norm, but often used
            auto nonzero_mask = this->ne(0.0f).to(DataType::Float32);
            return nonzero_mask.sum(dims, keepdim);
        } else {
            // General Lp norm: (sum(|x|^p))^(1/p)
            auto abs_vals = this->abs();
            auto powered = abs_vals.pow(p);
            auto sum = powered.sum(dims, keepdim);
            return sum.pow(1.0f / p);
        }
    }

    // ============= STATIC CAT OPERATION =============

    Tensor Tensor::cat(const std::vector<Tensor>& tensors, int dim) {
        LFS_CUDA_BREADCRUMB("tensor.cat");
        if (tensors.empty()) {
            throw std::invalid_argument("Cannot concatenate empty vector of tensors");
        }
        bool has_non_contiguous_input = false;
        for (const auto& tensor : tensors) {
            tensor_contract::require_valid(
                tensor, "cat", "input", LFS_SOURCE_SITE_CURRENT());
            has_non_contiguous_input |= !tensor.is_contiguous();
        }

        if (auto promoted = promote_tensor_list(tensors)) {
            return cat(*promoted, dim);
        }

        if (has_non_contiguous_input) {
            std::vector<Tensor> materialized;
            materialized.reserve(tensors.size());
            for (const Tensor& tensor : tensors) {
                Tensor storage;
                materialized.push_back(tensor.contiguous_read(storage));
            }
            return cat(materialized, dim);
        }

        if (tensors.size() == 1) {
            return tensors[0].clone();
        }

        int resolved_dim = dim;
        if (resolved_dim < 0) {
            resolved_dim = tensors[0].shape().rank() + resolved_dim;
        }

        if (resolved_dim < 0 || resolved_dim >= static_cast<int>(tensors[0].shape().rank())) {
            throw std::invalid_argument(std::format(
                "Invalid dimension for cat: dim={}, rank={}", dim, tensors[0].shape().rank()));
        }

        const auto& first_shape = tensors[0].shape();
        const auto first_device = tensors[0].device();
        const auto first_dtype = tensors[0].dtype();

        // Early detection of rank-0 tensors
        if (first_shape.rank() == 0) {
            LOG_ERROR("cat(): First tensor is rank-0 (scalar)! Cannot concatenate scalars.");
            LOG_ERROR("  Tensor 0: valid={}, shape={}", tensors[0].is_valid(), first_shape.str());
            throw std::runtime_error("cat() called with rank-0 first tensor");
        }

        size_t total_size_along_dim = first_shape[resolved_dim];

        // Validate all tensors
        for (size_t i = 1; i < tensors.size(); ++i) {
            const auto& shape = tensors[i].shape();

            if (shape.rank() != first_shape.rank()) {
                LOG_ERROR("================================================================");
                LOG_ERROR("CRITICAL: cat() rank mismatch detected!");
                LOG_ERROR("================================================================");
                LOG_ERROR("Attempting to concatenate tensors with different ranks:");
                LOG_ERROR("  Tensor 0: rank={}, shape={}, valid={}", first_shape.rank(), first_shape.str(), tensors[0].is_valid());
                LOG_ERROR("  Tensor {}: rank={}, shape={}, valid={}", i, shape.rank(), shape.str(), tensors[i].is_valid());
                LOG_ERROR("  Concatenation dimension: {}", dim);
                LOG_ERROR("  Number of tensors being concatenated: {}", tensors.size());

                // Check if tensor 1 is invalid or scalar
                if (i == 1 && shape.rank() == 0) {
                    LOG_ERROR("  Tensor 1 is SCALAR/RANK-0! This usually means:");
                    LOG_ERROR("    - Tensor was created with empty shape vector");
                    LOG_ERROR("    - Tensor is invalid (is_valid={})", tensors[i].is_valid());
                    LOG_ERROR("    - Bug in tensor creation code (e.g., zeros_dims empty)");
                }
                LOG_ERROR("================================================================");
                throw std::runtime_error(std::format(
                    "cat() rank mismatch: tensor 0 has rank {} (shape {}), tensor {} has rank {} (shape {})",
                    first_shape.rank(), first_shape.str(), i, shape.rank(), shape.str()));
            }

            for (size_t d = 0; d < shape.rank(); ++d) {
                if (d != static_cast<size_t>(resolved_dim) && shape[d] != first_shape[d]) {
                    throw std::invalid_argument(std::format(
                        "cat() dimension mismatch: all dimensions except dim={} must match. "
                        "Tensor 0 shape: {}, Tensor {} shape: {}, mismatch at dimension {}",
                        dim, first_shape.str(), i, shape.str(), d));
                }
            }

            if (tensors[i].device() != first_device) {
                throw std::invalid_argument(std::format(
                    "cat() device mismatch: tensor 0 is on device {}, tensor {} is on device {}",
                    static_cast<int>(first_device), i, static_cast<int>(tensors[i].device())));
            }
            internal::require_same_gpu_backend(tensors[0], tensors[i], "cat");

            if (tensors[i].dtype() != first_dtype) {
                throw std::invalid_argument(std::format(
                    "cat() dtype mismatch: tensor 0 has dtype {}, tensor {} has dtype {}",
                    static_cast<int>(first_dtype), i, static_cast<int>(tensors[i].dtype())));
            }

            total_size_along_dim += shape[resolved_dim];
        }

        // Build result shape (needed for both in-place and standard paths)
        std::vector<size_t> result_dims = first_shape.dims();
        result_dims[resolved_dim] = total_size_along_dim;

        // ============= IN-PLACE OPTIMIZATION CHECK =============
        // Check if we can grow the first tensor in-place using reserved capacity
        // Conditions:
        // 1. First tensor must own its data (not a view)
        // 2. First tensor must have reserved capacity
        // 3. Concatenation must be along dimension 0 (first dimension)
        // 4. First tensor must have enough capacity for the total size
        // Check if in-place optimization is possible
        LOG_DEBUG("  In-place check: tensors[0] id={}, data_ptr={}, capacity={}, shape[0]={}, total_needed={}",
                  tensors[0].id_, tensors[0].data_, tensors[0].capacity(), tensors[0].shape()[0], total_size_along_dim);
        if (tensors.size() > 1) {
            LOG_DEBUG("  tensors[1] id={}, data_ptr={}, capacity={}, shape[0]={}",
                      tensors[1].id_, tensors[1].data_, tensors[1].capacity(), tensors[1].shape()[0]);
        }

        // IN-PLACE OPTIMIZATION: Reuse pre-allocated capacity when available
        // FIXED: Move assignment operator now properly transfers capacity_ and logical_size_
        if (resolved_dim == 0 &&
            tensors[0].data_owner_ &&
            tensors[0].capacity() > 0 &&
            tensors[0].capacity() >= total_size_along_dim) {

            LOG_DEBUG("  ✓ IN-PLACE OPTIMIZATION: Reusing buffer");
            tensors[0].commit_rows(total_size_along_dim);
            // IN-PLACE PATH: Reuse first tensor's pre-allocated buffer
            // IMPORTANT: Use logical_size_ (actual current size) not shape_[0] which may be stale after reserve()
            const size_t first_size = (tensors[0].capacity() > 0 && tensors[0].logical_size() > 0)
                                          ? tensors[0].logical_size()
                                          : first_shape[0];
            const size_t row_size = tensors[0].numel() / first_shape[0]; // elements per "row" based on CURRENT shape
            const size_t element_size = dtype_size(first_dtype);

            LOG_DEBUG("Tensor::cat() IN-PLACE: growing tensor #{} from {} to {} rows (capacity {})",
                      tensors[0].id_, first_size, total_size_along_dim, tensors[0].capacity());
            LOG_DEBUG("  first_shape[0]={}, logical_size={}, numel={}, row_size={}, element_size={}",
                      first_shape[0], tensors[0].logical_size(), tensors[0].numel(), row_size, element_size);
            LOG_DEBUG("  Buffer offset calculation: first_size={} * row_size={} * element_size={} = {} bytes",
                      first_size, row_size, element_size, first_size * row_size * element_size);

            // Create result tensor that shares the first tensor's buffer
            Tensor result;
            result.shape_ = TensorShape(result_dims);
            result.strides_ = result.shape_.strides();
            result.storage_offset_ = 0;
            result.is_contiguous_ = true;
            result.device_ = first_device;
            result.dtype_ = first_dtype;
            result.data_ = tensors[0].data_;
            result.data_owner_ = tensors[0].data_owner_; // Share ownership
            result.storage_meta_ = tensors[0].storage_meta_;
            result.state_ = std::make_shared<Tensor::TensorState>(*tensors[0].state_);
            result.state_->capacity = tensors[0].capacity();
            result.state_->logical_size = total_size_along_dim;
            result.is_view_ = false;                // Not a view, it owns the data (via shared_ptr)
            result.set_stream(tensors[0].stream()); // Inherit stream from first tensor
            result.compute_alignment();             // Compute alignment flags
            result.id_ = Tensor::next_id_++;

            LOG_DEBUG("  Result tensor: id={}, data_ptr={}, capacity={}, logical_size={}",
                      result.id_, result.data_, result.capacity(), result.logical_size());

            // Copy additional tensors into the reserved space
            if (first_device == Device::GPU) {
                for (size_t i = 1; i < tensors.size(); ++i)
                    prepare_inputs_for_stream({&tensors[i]}, result.stream());
                size_t offset = first_size * row_size * element_size;
                LOG_DEBUG("  Starting CUDA memcpy for {} additional tensors, initial offset={} bytes",
                          tensors.size() - 1, offset);

                // The copies stay on the result's queue, which already follows each input's producer, so the host
                // need not wait for them.
                for (size_t i = 1; i < tensors.size(); ++i) {
                    const size_t bytes = tensors[i].bytes();
                    const size_t tensor_rows = tensors[i].shape()[0];
                    const void* src_ptr = tensors[i].data_ptr();
                    LOG_DEBUG("  Copying tensor[{}]: shape_[0]={}, numel={}, {} bytes from src={} at offset {}",
                              i, tensor_rows, tensors[i].numel(), bytes, src_ptr, offset);

                    internal::backend_ops_for(result).copy_device_to_device(
                        internal::CopyRequest{
                            .src = internal::storage_ref(tensors[i]),
                            .dst = internal::offset_storage_ref(
                                internal::storage_ref(result), offset),
                            .bytes = bytes,
                            .synchronous = false,
                            .context = internal::ExecContext{result.stream()},
                        });
                    offset += bytes;
                }
                LOG_DEBUG("  CUDA memcpy complete, final offset={} bytes", offset);
            } else {
                size_t offset = first_size * row_size * element_size;
                for (size_t i = 1; i < tensors.size(); ++i) {
                    const size_t bytes = tensors[i].bytes();
                    std::memcpy(
                        static_cast<char*>(result.data_) + offset,
                        tensors[i].data_ptr(),
                        bytes);
                    offset += bytes;
                }
            }

            LOG_DEBUG("  ← Returning IN-PLACE result: id={}, data_ptr={}, capacity={}",
                      result.id_, result.data_ptr(), result.capacity());
            return result;
        }

        // ============= FALLBACK: Standard allocation path =============
        LOG_DEBUG("  → SLOW PATH: Allocating new buffer");
        auto result = internal::allocate_like(
            tensors[0], TensorShape(result_dims), first_dtype);
        LOG_DEBUG("  Created new tensor: id={}, data_ptr={}, capacity={}",
                  result.id_, result.data_ptr(), result.capacity());

        if (result.numel() == 0)
            return result;
        if (first_device == Device::GPU)
            for (const auto& tensor : tensors)
                prepare_inputs_for_stream({&tensor}, result.stream());

        size_t element_size = dtype_size(first_dtype);

        size_t outer_size = 1;
        for (int i = 0; i < resolved_dim; ++i) {
            outer_size *= first_shape[i];
        }

        // ============= OPTIMIZED PATH: Unit outer size (contiguous per-tensor copy) =============
        if (outer_size == 1) {
            // Concatenating along dim 0 or any dim whose leading dims are all 1 is completely contiguous.
            if (first_device == Device::GPU) {
                // Queue-ordered copies, as in the in-place path: no host wait per input.
                size_t offset = 0;
                for (const auto& t : tensors) {
                    size_t bytes = t.bytes();
                    if (bytes == 0)
                        continue;
                    internal::backend_ops_for(result).copy_device_to_device(
                        internal::CopyRequest{
                            .src = internal::storage_ref(t),
                            .dst = internal::offset_storage_ref(
                                internal::storage_ref(result), offset),
                            .bytes = bytes,
                            .synchronous = false,
                            .context = internal::ExecContext{result.stream()},
                        });
                    offset += bytes;
                }
            } else {
                size_t offset = 0;
                for (const auto& t : tensors) {
                    size_t bytes = t.bytes();
                    if (bytes == 0)
                        continue;
                    std::memcpy(
                        static_cast<char*>(result.data_ptr()) + offset,
                        t.data_ptr(),
                        bytes);
                    offset += bytes;
                }
            }

            LOG_DEBUG("  ← Returning SLOW PATH result: id={}, data_ptr={}, capacity={}",
                      result.id_, result.data_ptr(), result.capacity());
            return result;
        }

        // ============= OPTIMIZED PATH: Last dimension (most common case) =============
        if (resolved_dim == static_cast<int>(first_shape.rank()) - 1) {
            // Concatenating along last dimension - can do bulk copies per "row"
            size_t row_size = total_size_along_dim;
            size_t num_rows = 1;
            for (int i = 0; i < resolved_dim; ++i) {
                num_rows *= first_shape[i];
            }

            if (first_device == Device::GPU) {
                for (const auto& tensor : tensors)
                    pin_operands({&tensor});
                std::vector<internal::StorageRef> input_storage;
                std::vector<internal::StridedLayout> input_layouts;
                input_storage.reserve(tensors.size());
                input_layouts.reserve(tensors.size());
                for (const Tensor& tensor : tensors) {
                    input_storage.push_back(internal::storage_ref(tensor));
                    input_layouts.push_back(internal::strided_layout(tensor));
                }
                internal::backend_ops_for(result).cat_last_dim(
                    internal::storage_ref(result), input_storage, input_layouts,
                    num_rows, row_size, element_size,
                    internal::ExecContext{result.stream()});
                // No sync - tensor operation
            } else {
                // CPU: Simple memcpy per row
                size_t result_offset = 0;
                for (const auto& t : tensors) {
                    size_t tensor_dim_size = t.shape()[resolved_dim];

                    for (size_t row = 0; row < num_rows; ++row) {
                        const void* src = static_cast<const char*>(t.data_ptr()) +
                                          row * tensor_dim_size * element_size;
                        void* dst = static_cast<char*>(result.data_ptr()) +
                                    row * row_size * element_size + result_offset * element_size;

                        std::memcpy(dst, src, tensor_dim_size * element_size);
                    }

                    result_offset += tensor_dim_size;
                }
            }

            return result;
        }

        // ============= GENERAL PATH: Middle dimensions =============
        size_t inner_size = 1;
        for (size_t i = resolved_dim + 1; i < first_shape.rank(); ++i) {
            inner_size *= first_shape[i];
        }

        if (first_device == Device::GPU) {
            for (const auto& tensor : tensors)
                pin_operands({&tensor});
            std::vector<internal::StorageRef> input_storage;
            std::vector<internal::StridedLayout> input_layouts;
            input_storage.reserve(tensors.size());
            input_layouts.reserve(tensors.size());
            for (const Tensor& tensor : tensors) {
                input_storage.push_back(internal::storage_ref(tensor));
                input_layouts.push_back(internal::strided_layout(tensor));
            }
            internal::backend_ops_for(result).cat_middle_dim(
                internal::storage_ref(result), input_storage, input_layouts,
                outer_size, inner_size, resolved_dim, element_size,
                internal::ExecContext{result.stream()});
            // No sync - tensor operation
        } else {
            // CPU fallback
            for (size_t outer = 0; outer < outer_size; ++outer) {
                size_t result_offset = 0;

                for (const auto& t : tensors) {
                    size_t tensor_dim_size = t.shape()[resolved_dim];
                    size_t copy_size = tensor_dim_size * inner_size * element_size;

                    const void* src = static_cast<const char*>(t.data_ptr()) +
                                      outer * tensor_dim_size * inner_size * element_size;
                    void* dst = static_cast<char*>(result.data_ptr()) +
                                (outer * total_size_along_dim * inner_size + result_offset) * element_size;

                    std::memcpy(dst, src, copy_size);
                    result_offset += tensor_dim_size * inner_size;
                }
            }
        }

        return result;
    }

    // ============= STATIC STACK OPERATION =============

    Tensor Tensor::stack(const std::vector<Tensor>& tensors, int dim) {
        LFS_ASSERT_MSG(!tensors.empty(),
                       "stack requires at least one tensor");
        tensor_contract::require_valid(
            tensors[0], "stack", "reference", LFS_SOURCE_SITE_CURRENT());

        const auto& first_shape = tensors[0].shape();
        const auto first_device = tensors[0].device();
        const auto first_dtype = tensors[0].dtype();

        // Validate all tensors have same shape, device, and dtype
        bool has_non_contiguous_input = !tensors[0].is_contiguous();
        for (size_t i = 1; i < tensors.size(); ++i) {
            tensor_contract::require_valid(
                tensors[i], "stack", "input", LFS_SOURCE_SITE_CURRENT());
            tensor_contract::require_shape(
                tensors[0], tensors[i], "stack", "reference", "input",
                LFS_SOURCE_SITE_CURRENT());
            tensor_contract::require_same_device(
                tensors[0], tensors[i], "stack", "reference", "input",
                LFS_SOURCE_SITE_CURRENT());
            has_non_contiguous_input |= !tensors[i].is_contiguous();
        }

        if (auto promoted = promote_tensor_list(tensors)) {
            return stack(*promoted, dim);
        }

        if (has_non_contiguous_input) {
            std::vector<Tensor> materialized;
            materialized.reserve(tensors.size());
            for (const Tensor& tensor : tensors) {
                Tensor storage;
                materialized.push_back(tensor.contiguous_read(storage));
            }
            return stack(materialized, dim);
        }

        // Build output shape with new dimension inserted at 'dim'
        std::vector<size_t> new_dims = first_shape.dims();

        // Handle negative dimension
        if (dim < 0) {
            dim = first_shape.rank() + dim + 1;
        }

        LFS_ASSERT_MSG(dim >= 0 && dim <= static_cast<int>(first_shape.rank()),
                       "stack dimension is out of range");

        // Insert new dimension of size tensors.size() at position 'dim'
        new_dims.insert(new_dims.begin() + dim, tensors.size());

        auto result = internal::allocate_like(
            tensors[0], TensorShape(new_dims), first_dtype);

        size_t elements_per_tensor = first_shape.elements();
        size_t bytes_per_tensor = elements_per_tensor * dtype_size(first_dtype);

        // Copy each input tensor into the corresponding slice of the output
        for (size_t i = 0; i < tensors.size(); ++i) {
            const int si = static_cast<int>(i);
            if (dim == 0 && first_device == Device::GPU) {
                // dim=0: output slices are contiguous, use direct memcpy
                internal::backend_ops_for(result).copy_device_to_device(
                    internal::CopyRequest{
                        .src = internal::storage_ref(tensors[i]),
                        .dst = internal::offset_storage_ref(
                            internal::storage_ref(result), i * bytes_per_tensor),
                        .bytes = bytes_per_tensor,
                        .synchronous = true,
                        .context = internal::ExecContext{nullptr},
                    });
            } else if (dim == 0) {
                void* dst = static_cast<char*>(result.data_ptr()) + i * bytes_per_tensor;
                std::memcpy(dst, tensors[i].data_ptr(), bytes_per_tensor);
            } else {
                // dim>0: use strided scatter via slice (single kernel launch per tensor)
                auto dst_slice = result.slice(dim, si, si + 1);
                dst_slice.copy_from(tensors[i].unsqueeze(dim));
            }
        }

        return result;
    }

    // ============= OPTIMIZED CLAMP (FUSED VERSION) =============

    Tensor Tensor::clamp(float min_val, float max_val) const {
        LFS_ASSERT_MSG(is_valid(),
                       "clamp requires a valid tensor");
        LFS_ASSERT_MSG(dtype_ == DataType::Float32 || dtype_ == DataType::Float16 || dtype_ == DataType::Int32,
                       "clamp currently supports Float32, Float16 and Int32");
        LFS_ASSERT_MSG(!std::isnan(min_val) && !std::isnan(max_val) && min_val <= max_val,
                       "clamp bounds must not be NaN and must be ordered");

        Tensor input_materialized;
        const Tensor& input = contiguous_read(input_materialized);
        if (&input != this) {
            return input.clamp(min_val, max_val);
        }

        if (dtype_ == DataType::Int32) {
            const bool integer_bounds =
                (min_val == -std::numeric_limits<float>::infinity() ||
                 detail::is_exact_int32_scalar(min_val)) &&
                (max_val == std::numeric_limits<float>::infinity() ||
                 detail::is_exact_int32_scalar(max_val));
            if (!integer_bounds) {
                return to(DataType::Float32).clamp(min_val, max_val);
            }
        }

        if (numel() == 0) {
            return internal::allocate_like(*this, shape_, dtype_);
        }

        // FUSED VERSION: Allocate output + clamp in one pass (avoids separate clone)
        auto result = internal::allocate_like(*this, shape_, dtype_);

        if (device_ == Device::GPU) {
            if (dtype_ == DataType::Float32 || dtype_ == DataType::Float16) {
                prepare_inputs_for_stream({this, &result}, result.stream());
                internal::backend_ops_for(*this).clamp_fused(
                    internal::storage_ref(*this), internal::storage_ref(result),
                    internal::scalar_operand(min_val), internal::scalar_operand(max_val),
                    numel(), internal::ExecContext{result.stream()});
            } else if (dtype_ == DataType::Int32) {
                pin_operands({this, &result});
                prepare_inputs_for_stream({this, &result}, result.stream());
                const int min_int = min_val == -std::numeric_limits<float>::infinity()
                                        ? std::numeric_limits<int>::lowest()
                                        : static_cast<int>(min_val);
                const int max_int = max_val == std::numeric_limits<float>::infinity()
                                        ? std::numeric_limits<int>::max()
                                        : static_cast<int>(max_val);
                internal::backend_ops_for(result).clamp_fused(
                    internal::storage_ref(*this), internal::storage_ref(result), internal::scalar_operand(min_int),
                    internal::scalar_operand(max_int), numel(),
                    internal::ExecContext{result.stream()});
            }
        } else {
            if (dtype_ == DataType::Float16) {
                const auto* src = ptr<detail::tensor_half_t>();
                auto* dst = result.ptr<detail::tensor_half_t>();
                for (size_t i = 0; i < numel(); ++i) {
                    const float value = detail::tensor_half_to_float(src[i]);
                    dst[i] = detail::tensor_float_to_half(std::isnan(value) ? value : std::clamp(value, min_val, max_val));
                }
                return result;
            }
            // CPU: simple loop
            if (dtype_ == DataType::Float32) {
                const float* src = ptr<float>();
                float* dst = result.ptr<float>();
                for (size_t i = 0; i < numel(); ++i) {
                    dst[i] = std::isnan(src[i]) ? src[i] : std::clamp(src[i], min_val, max_val);
                }
            } else if (dtype_ == DataType::Int32) {
                const int* src = ptr<int>();
                int* dst = result.ptr<int>();
                const int min_int = min_val == -std::numeric_limits<float>::infinity()
                                        ? std::numeric_limits<int>::lowest()
                                        : static_cast<int>(min_val);
                const int max_int = max_val == std::numeric_limits<float>::infinity()
                                        ? std::numeric_limits<int>::max()
                                        : static_cast<int>(max_val);
                for (size_t i = 0; i < numel(); ++i) {
                    dst[i] = std::clamp(src[i], min_int, max_int);
                }
            }
        }

        return result;
    }

} // namespace lfs::core
