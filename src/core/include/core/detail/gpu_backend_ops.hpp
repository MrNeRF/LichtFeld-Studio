/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */
#pragma once

#include "backend_runtime.hpp"
#include "core/export.hpp"
#include "descriptors.hpp"

#include <array>
#include <memory>
#include <span>
#include <tuple>
#include <vector>

namespace lfs::core {
    class Tensor;
    class MemoryInfo;
    struct PointProjection;
    struct UndistortParams;
    struct EnvironmentCompositeParams;
    struct PpispParams;
    struct PointRegion2D;
    struct LabelUpdate;
    struct DecimateMerge;
    struct GpuDeviceInfo;

    namespace tensor_ops {
        struct FusedPointwiseOpChain;
    }

    namespace internal {

        class ReadbackBuffer;
        class PreparedReadback;
        struct ExpressionLaunch;
        struct ExpressionCacheStats;

        struct ExpressionSignature;
        struct ExpressionPairingRequest;
        struct TensorAllocationRequest;
        struct NativeTensorAllocation;
        class ReservedDeviceStorage;
        class LFS_CORE_API GpuBackendOps {
        public:
            virtual uint64_t expression_device_address(StorageRef) const = 0;
            virtual void optimize_expression_pairing(ExpressionSignature&, const ExpressionPairingRequest&) = 0;
            virtual NativeTensorAllocation allocate_tensor(const TensorAllocationRequest&) = 0;
            virtual ~GpuBackendOps();

            virtual void compiled_expression(const ExpressionLaunch& launch, ExecContext context) = 0;

            // Sub-lane A: pointwise, expressions, lazy, cast and fill.
            virtual void unary(const PointwiseProgram& program,
                               StorageRef input, StorageRef output,
                               size_t count, ExecContext context) = 0;
            virtual void binary(const PointwiseProgram& program,
                                StorageRef lhs, StorageRef rhs, StorageRef output,
                                size_t count, ExecContext context) = 0;
            virtual void scalar(const PointwiseProgram& program,
                                StorageRef input, StorageRef output,
                                size_t count, ExecContext context) = 0;
            virtual void broadcast_binary(const PointwiseProgram& program,
                                          StorageRef lhs, const StridedLayout& lhs_layout,
                                          StorageRef rhs, const StridedLayout& rhs_layout,
                                          StorageRef output, const StridedLayout& output_layout,
                                          ExecContext context) = 0;
            virtual void fused_pointwise_chain(
                StorageRef input, StorageRef output, size_t count,
                const tensor_ops::FusedPointwiseOpChain& chain,
                std::span<const StorageRef> rhs_storages,
                ExecContext context) = 0;
            virtual void clamp_scalar(StorageRef data, ScalarOperand minimum,
                                      ScalarOperand maximum, size_t count,
                                      ExecContext context) = 0;
            virtual void clamp_fused(StorageRef input, StorageRef output,
                                     ScalarOperand minimum, ScalarOperand maximum,
                                     size_t count, ExecContext context) = 0;
            virtual void clamp_scalar_int(StorageRef data, ScalarOperand minimum,
                                          ScalarOperand maximum, size_t count,
                                          ExecContext context) = 0;
            virtual void index_cast(StorageRef input, StorageRef output, size_t count,
                                    size_t extent, ExecContext context) = 0;
            virtual void convert_type(StorageRef input, StorageRef output,
                                      size_t count, ExecContext context) = 0;
            virtual void fill_strided(StorageRef output, const StridedLayout& layout,
                                      ScalarOperand value, ExecContext context) = 0;
            virtual void load_fill(StorageRef output, size_t count,
                                   ScalarOperand value, ExecContext context) = 0;
            virtual void load_arange(StorageRef output, size_t count,
                                     ScalarOperand start, ScalarOperand step,
                                     ExecContext context) = 0;

            // Sub-lane B appends reductions, scan, sort, matrix, NN and random here.
            // These four scalar reductions synchronize before returning the host value.
            virtual float sum_scalar(StorageRef input, size_t count, ExecContext context) = 0;
            virtual float mean_scalar(StorageRef input, size_t count, ExecContext context) = 0;
            virtual float max_scalar(StorageRef input, size_t count, ExecContext context) = 0;
            virtual float min_scalar(StorageRef input, size_t count, ExecContext context) = 0;
            virtual void reduce(StorageRef input, StorageRef output,
                                const StridedLayout& input_layout,
                                const ReduceProgram& program, ExecContext context) = 0;
            virtual void column_reduce(StorageRef input, StorageRef output,
                                       size_t rows, size_t columns,
                                       const ReduceProgram& program,
                                       ExecContext context) = 0;
            virtual void strided_reduce(StorageRef input, StorageRef output,
                                        size_t outer_size, size_t reduce_size,
                                        size_t inner_size, const ReduceProgram& program,
                                        ExecContext context) = 0;
            // rhs_storages lists the tensor operands of the chain so a backend can
            // order their producers and record their last use.
            virtual void fused_transform_reduce(
                StorageRef input, StorageRef output, size_t count,
                const tensor_ops::FusedPointwiseOpChain& chain,
                const ReduceProgram& program,
                std::span<const StorageRef> rhs_storages,
                ExecContext context) = 0;
            virtual void fused_segmented_transform_reduce(
                StorageRef input, StorageRef output, size_t segment_count,
                size_t segment_size, const tensor_ops::FusedPointwiseOpChain& chain,
                const ReduceProgram& program,
                std::span<const StorageRef> rhs_storages, ExecContext context) = 0;
            // Count reductions synchronize and download the counter before returning.
            virtual size_t count_nonzero_bool(StorageRef input, size_t count,
                                              ExecContext context) = 0;
            virtual size_t count_nonzero_float(StorageRef input, size_t count,
                                               ExecContext context) = 0;
            // NaN and Inf checks synchronize and download their flag before returning.
            virtual bool has_nan(StorageRef input, size_t count, ExecContext context) = 0;
            virtual bool has_inf(StorageRef input, size_t count, ExecContext context) = 0;
            // Float32 extrema and their Int64 positions, chosen as the CPU loop
            // does: the first NaN after position 0, else a NaN at position 0,
            // else the first strict extreme. Returns false, writing nothing,
            // when the backend has no kernel for it.
            virtual bool arg_extreme(StorageRef input, StorageRef values, StorageRef indices,
                                     const ArgExtremeProgram& program, ExecContext context) = 0;
            virtual void cumsum(StorageRef data, const StridedLayout& layout, int dim,
                                ExecContext context) = 0;
            virtual void sort_1d(StorageRef values, StorageRef indices, size_t count,
                                 const SortProgram& program, ExecContext context) = 0;
            virtual void sort_2d(StorageRef values, StorageRef indices,
                                 const SortProgram& program, ExecContext context) = 0;
            virtual void sgemm(StorageRef lhs, StorageRef rhs, StorageRef output,
                               const GemmProgram& program, ExecContext context) = 0;
            virtual void sgemm_tn(StorageRef lhs, StorageRef rhs, StorageRef output,
                                  const GemmProgram& program, ExecContext context) = 0;
            virtual void sgemm_batched(StorageRef lhs, StorageRef rhs, StorageRef output,
                                       const GemmProgram& program, ExecContext context) = 0;
            virtual void sgemm_bias_relu(StorageRef lhs, StorageRef rhs, StorageRef bias,
                                         StorageRef output, const GemmProgram& program,
                                         ExecContext context) = 0;
            virtual void dot_product(StorageRef lhs, StorageRef rhs, StorageRef output,
                                     size_t count, ExecContext context) = 0;
            virtual void diag(StorageRef diagonal, StorageRef output, size_t count,
                              ExecContext context) = 0;
            virtual void eye(StorageRef output, size_t rows, size_t columns,
                             ExecContext context) = 0;
            virtual void cdist(StorageRef lhs, StorageRef rhs, StorageRef output,
                               size_t lhs_rows, size_t rhs_rows, size_t columns, float p,
                               ExecContext context) = 0;
            virtual void nearest_point_indices(StorageRef, StorageRef, StorageRef, StorageRef, StorageRef, size_t, size_t, size_t, float, ExecContext) = 0;
            virtual void camera_frustum_counts(StorageRef, StorageRef, StorageRef, size_t, size_t, float, ExecContext) = 0;
            virtual void radius_neighbors(StorageRef points, StorageRef references,
                                          StorageRef heads, StorageRef next, StorageRef output,
                                          size_t count, size_t buckets, float radius, bool exclude_self,
                                          std::optional<StorageRef> queries, ExecContext context) = 0;
            virtual void project_points(StorageRef points, StorageRef output, size_t count,
                                        const PointProjection& projection,
                                        const StorageRef* transforms, size_t transform_count,
                                        const StorageRef* indices,
                                        const StorageRef* visibility, size_t visibility_count,
                                        ExecContext context) = 0;
            virtual void radius_neighbor_counts(StorageRef points, StorageRef references,
                                                StorageRef heads, StorageRef next, StorageRef output,
                                                size_t count, size_t buckets, float radius, int32_t max_count,
                                                std::optional<StorageRef> queries, ExecContext context) = 0;
            virtual void radius_neighbor_min(StorageRef points, StorageRef values, StorageRef references,
                                             StorageRef heads, StorageRef next, StorageRef output,
                                             size_t count, size_t buckets, float radius,
                                             std::optional<StorageRef> radii, ExecContext context) = 0;
            // Writes the radius-graph component of every referenced point into labels, which holds each point's
            // own index on entry: the smallest index of its component. Returns false, writing nothing, when the
            // backend has no kernel for it.
            virtual bool radius_connected_components(StorageRef /*points*/, StorageRef /*references*/,
                                                     StorageRef /*heads*/, StorageRef /*next*/, StorageRef /*labels*/,
                                                     size_t /*count*/, size_t /*buckets*/, float /*radius*/,
                                                     ExecContext /*context*/) {
                return false;
            }
            // Int32 [N] neighbour counts over a point tree (see PointTreeProgram), with one Float32 radius per
            // point. Returns false, writing nothing, when the backend has no kernel for it.
            virtual bool point_tree_counts(StorageRef /*points*/, StorageRef /*sorted*/, StorageRef /*boxes*/,
                                           StorageRef /*visit*/, StorageRef /*radii*/,
                                           std::optional<StorageRef> /*queries*/, StorageRef /*output*/,
                                           const PointTreeProgram& /*program*/, ExecContext /*context*/) {
                return false;
            }
            // mutual_radius_components over a point tree: labels holds each point's own index on entry.
            // box_radii is the largest radius under each box, sorted_radii the radii in tree order. Returns
            // false, writing nothing, when the backend has no kernel for it.
            virtual bool point_tree_components(StorageRef /*points*/, StorageRef /*sorted*/, StorageRef /*boxes*/,
                                               StorageRef /*box_radii*/, StorageRef /*visit*/, StorageRef /*sorted_radii*/,
                                               StorageRef /*radii*/, StorageRef /*labels*/,
                                               const PointTreeProgram& /*program*/, ExecContext /*context*/) {
                return false;
            }
            // Float32 [N] point_neighbor_spacing over a point tree of every finite point (program.radius is the
            // cell width). Returns false, writing nothing, when the backend has no kernel for it.
            virtual bool point_tree_spacing(StorageRef /*points*/, StorageRef /*sorted*/, StorageRef /*boxes*/,
                                            StorageRef /*visit*/, StorageRef /*output*/,
                                            const PointTreeProgram& /*program*/, ExecContext /*context*/) {
                return false;
            }
            // Int32 [N] 0/1 ray-crossing parity over a triangle tree (see TriangleRayIndex): triangles are
            // [F,9] (a, b - a, c - a) and boxes their bounds in the ray frame, both in tree order. visit
            // orders the queries. Returns false, writing nothing, when the backend has no kernel for it.
            virtual bool triangle_tree_parity(StorageRef /*points*/, StorageRef /*visit*/, StorageRef /*triangles*/,
                                              StorageRef /*boxes*/, StorageRef /*output*/,
                                              const PointTreeProgram& /*program*/, ExecContext /*context*/) {
                return false;
            }
            // One merged row per group, as splat_simplify.cpp merges a voxel group: rows and outputs are
            // (means, scales, rotation, opacity, appearance); members are Int32, ascending within each
            // group, and Int32 [G+1] offsets delimit the groups. Returns false, writing nothing, when the
            // backend has no kernel for it.
            virtual bool simplify_merge(const std::array<StorageRef, 5>& /*rows*/, StorageRef /*offsets*/,
                                        StorageRef /*members*/, const std::array<StorageRef, 5>& /*outputs*/,
                                        const SimplifyMergeProgram& /*program*/, ExecContext /*context*/) {
                return false;
            }
            virtual void point_neighbor_spacing(StorageRef points, StorageRef references,
                                                StorageRef heads, StorageRef next, StorageRef output,
                                                size_t count, size_t buckets, float cell_width, ExecContext context) = 0;
            virtual void rasterize_points(const PointRasterProgram& program, ExecContext context) = 0;
            virtual void mark_points_2d(StorageRef mask, StorageRef points, size_t count,
                                        const PointRegion2D& region, const StorageRef* geometry,
                                        size_t geometry_count, ExecContext context) = 0;
            virtual void filter_points(StorageRef mask, const PointFilterProgram& program, ExecContext context) = 0;
            virtual void update_labels(StorageRef output, StorageRef selected,
                                       const LabelUpdateProgram& program, ExecContext context) = 0;
            virtual void ppisp_apply(StorageRef input, StorageRef output, int width, int height, const PpispParams& params, ExecContext context) = 0;
            virtual void environment_composite(StorageRef rgb, StorageRef alpha, StorageRef environment, StorageRef output, const EnvironmentCompositeParams& params, ExecContext context) = 0;
            virtual Tensor image_warp_region(const Tensor& source, const UndistortParams& params, int x, int y,
                                             int width, int height, ExecContext execution);
            virtual Tensor image_warp(const Tensor& input, const UndistortParams& params, int mode, bool inverse, Tensor* validity, ExecContext context);
            // Area-warps an HW mask of ignore, segment and keep labels. The default composes the continuous warp.
            virtual Tensor image_warp_three_class(const Tensor& mask, const UndistortParams& params, ExecContext context);
            virtual Tensor image_undistort(const Tensor& input, const UndistortParams& params, bool mask, ExecContext context) = 0;
            virtual Tensor image_resize_prior(const Tensor& input, int height, int width, bool normal, ExecContext context) = 0;
            virtual void affine_splat_geometry(StorageRef, StorageRef, StorageRef, StorageRef, const splat_transform::LinearTransform&, size_t, std::optional<StorageRef>, ExecContext) = 0;
            // Runs splat_transform::contract_splat over the rows; false when the backend has no kernel for it.
            virtual bool contract_splats(StorageRef /*means*/, StorageRef /*scales*/, StorageRef /*rotations*/,
                                         std::optional<StorageRef> /*deleted*/, StorageRef /*moved*/,
                                         const splat_transform::SkyboxContraction& /*contraction*/,
                                         size_t /*count*/, ExecContext /*context*/) {
                return false;
            }
            virtual void sh_codec(StorageRef, StorageRef, const ShCodecProgram&, ExecContext) = 0;
            virtual Tensor morton_sort(const Tensor& positions, Tensor* sorted_keys, ExecContext context) = 0;
            virtual std::tuple<Tensor, Tensor> kmeans_sh(const Tensor& shN, int n_points, int sh_coeffs, int k,
                                                         int iterations, bool fast, ExecContext context) = 0;
            virtual void assign_sh3(const Tensor& shN, const Tensor& centroids, const Tensor& norms, Tensor& labels,
                                    bool fast, bool have_labels, ExecContext context) = 0;
            virtual void decimate_candidates(const Tensor& position, const Tensor& rotation, const Tensor& scale,
                                             const Tensor& opacity, const Tensor& dc, const Tensor& sh, int rest,
                                             std::vector<uint32_t>& idx, std::vector<float>& cost, ExecContext context) = 0;
            virtual DecimateMerge decimate_merge(const Tensor& position, const Tensor& rotation, const Tensor& scale,
                                                 const Tensor& opacity, const Tensor& dc, const Tensor& sh, int rest,
                                                 const std::vector<int>& member_group, const std::vector<uint32_t>& minimum,
                                                 const std::vector<uint32_t>& members, const std::vector<uint32_t>& offsets,
                                                 size_t removed, ExecContext context) = 0;
            virtual void histogram_u8(StorageRef values, StorageRef counts, size_t size,
                                      ExecContext context) = 0;
            virtual void max_pool2d(StorageRef input, StorageRef output,
                                    const PoolProgram& program, ExecContext context) = 0;
            virtual void adaptive_avg_pool2d(StorageRef input, StorageRef output,
                                             const PoolProgram& program,
                                             ExecContext context) = 0;
            // The portable neural-network ops; CUDA runs its own kernels instead.
            virtual void inference(StorageRef input, StorageRef output,
                                   const InferenceProgram& program, ExecContext context) = 0;
            // Dedicated neural-network kernels. A backend without them reports
            // false and leaves these ops to the portable composition; CUDA
            // runs its own kernels instead.
            virtual bool nn_kernels() const = 0;
            virtual void nn_linear(StorageRef a, StorageRef w, std::optional<StorageRef> bias,
                                   std::optional<StorageRef> scale, std::optional<StorageRef> residual,
                                   StorageRef output, const LinearProgram& program, ExecContext context) = 0;
            virtual void nn_attention(StorageRef q, StorageRef k, StorageRef v, std::optional<StorageRef> mask,
                                      StorageRef output, const AttentionProgram& program, ExecContext context) = 0;
            virtual void nn_norm(StorageRef input, StorageRef weight, std::optional<StorageRef> bias,
                                 StorageRef output, const NormProgram& program, ExecContext context) = 0;
            virtual void nn_conv2d(StorageRef input, StorageRef weight, std::optional<StorageRef> bias,
                                   StorageRef output, const ConvProgram& program, ExecContext context) = 0;
            virtual void bias_add(StorageRef input, StorageRef bias, StorageRef output,
                                  int count, int channels, int spatial_size,
                                  ExecContext context) = 0;
            virtual void bias_relu(StorageRef input, StorageRef bias, StorageRef output,
                                   int count, int channels, int spatial_size,
                                   ExecContext context) = 0;
            virtual void relu(StorageRef input, StorageRef output, int count,
                              ExecContext context) = 0;
            virtual void uniform(StorageRef output, const RandomProgram& program,
                                 ExecContext context) = 0;
            virtual void bernoulli(StorageRef output, const RandomProgram& program,
                                   ExecContext context) = 0;
            virtual void randint(StorageRef output, const RandomProgram& program,
                                 ExecContext context) = 0;
            virtual void multinomial(StorageRef weights, StorageRef output,
                                     const RandomProgram& program, ExecContext context) = 0;
            // Odd-sized normal generation synchronizes after copying from its scratch.
            virtual void normal(StorageRef output,
                                const RandomProgram& program, ExecContext context) = 0;

            // Sub-lane C: index, masking, movement, allocation, copy and sync.
            virtual void gather(StorageRef input, StorageRef indices, StorageRef output,
                                const StridedLayout& input_layout,
                                const StridedLayout& index_layout,
                                const IndexProgram& program, ExecContext context) = 0;
            virtual void gather_fused_unary(StorageRef input, StorageRef indices,
                                            StorageRef output, PointwiseOp unary,
                                            const IndexProgram& program,
                                            ExecContext context) = 0;
            virtual void index_select(StorageRef input, StorageRef indices,
                                      StorageRef output,
                                      const StridedLayout& input_layout,
                                      const IndexProgram& program,
                                      ExecContext context) = 0;
            virtual void scatter(StorageRef output, StorageRef indices, StorageRef source,
                                 const StridedLayout& output_layout,
                                 const StridedLayout& index_layout,
                                 const IndexProgram& program, ExecContext context) = 0;
            // Whether index_copy addresses a destination row in 64 bits, so that a row assignment with int32
            // indices needs only its rows, not its elements, to fit int32. A backend that cannot promise it for
            // every destination reports false and keeps the element bound.
            virtual bool index_copy_rows_in_64_bits() const = 0;
            virtual void index_copy(StorageRef output, StorageRef indices,
                                    StorageRef source,
                                    const StridedLayout& output_layout,
                                    const IndexProgram& program,
                                    ExecContext context) = 0;
            virtual void index_add(StorageRef output, StorageRef indices,
                                   StorageRef source,
                                   const StridedLayout& output_layout,
                                   const IndexProgram& program,
                                   ExecContext context) = 0;
            virtual void index_fill(StorageRef output, StorageRef indices,
                                    const StridedLayout& output_layout,
                                    const IndexProgram& program, ScalarOperand value,
                                    ExecContext context) = 0;
            virtual void index_put(StorageRef output, StorageRef indices,
                                   StorageRef values, const IndexProgram& program,
                                   ExecContext context) = 0;
            virtual void strided_scatter(StorageRef input, StorageRef output,
                                         const StridedLayout& output_layout,
                                         ExecContext context) = 0;
            virtual void strided_scatter_immediate(
                StorageRef input, StorageRef output,
                const StridedLayout& output_layout, ExecContext context) = 0;
            virtual void strided_scatter_int32_to_float32(
                StorageRef input, StorageRef output,
                const StridedLayout& output_layout, ExecContext context) = 0;
            virtual void masked_fill(StorageRef output, StorageRef mask,
                                     const MaskProgram& program,
                                     ExecContext context) = 0;
            virtual size_t masked_select(StorageRef input, StorageRef mask,
                                         StorageRef output,
                                         const MaskProgram& program,
                                         ExecContext context) = 0;
            virtual void masked_scatter(StorageRef output, StorageRef mask,
                                        StorageRef source,
                                        const MaskProgram& program,
                                        ExecContext context) = 0;
            virtual void and_live(StorageRef mask, StorageRef live_mask,
                                  const MaskProgram& program,
                                  ExecContext context) = 0;
            virtual void where(StorageRef condition, StorageRef x, StorageRef y,
                               StorageRef output,
                               const StridedLayout& condition_layout,
                               const StridedLayout& x_layout,
                               const StridedLayout& y_layout,
                               const StridedLayout& output_layout,
                               ExecContext context) = 0;
            virtual size_t nonzero(StorageRef input, StorageRef output,
                                   const MaskProgram& program,
                                   ExecContext context) = 0;
            virtual size_t nonzero_bool(StorageRef input, StorageRef output,
                                        const MaskProgram& program,
                                        ExecContext context) = 0;
            virtual void strided_copy(StorageRef input, StorageRef output,
                                      const StridedLayout& input_layout,
                                      ExecContext context) = 0;
            virtual void strided_copy_immediate(StorageRef input, StorageRef output,
                                                const StridedLayout& input_layout,
                                                ExecContext context) = 0;
            virtual void strided_upload(StorageRef host_input, StorageRef output,
                                        const StridedLayout& input_layout,
                                        ExecContext context) = 0;
            virtual void cat_last_dim(StorageRef output,
                                      std::span<const StorageRef> inputs,
                                      std::span<const StridedLayout> layouts,
                                      size_t num_rows, size_t row_size,
                                      size_t element_size,
                                      ExecContext context) = 0;
            virtual void cat_middle_dim(StorageRef output,
                                        std::span<const StorageRef> inputs,
                                        std::span<const StridedLayout> layouts,
                                        size_t outer_size, size_t inner_size,
                                        int dim, size_t element_size,
                                        ExecContext context) = 0;
            virtual void pad(StorageRef input, StorageRef output,
                             const StridedLayout& input_layout,
                             const StridedLayout& output_layout,
                             const std::array<size_t, MAX_TENSOR_RANK>& pad_before,
                             ExecContext context) = 0;

            virtual StorageRef allocate(size_t bytes, size_t alignment,
                                        ExecContext context) = 0;
            virtual void deallocate(StorageRef storage,
                                    ExecContext context) noexcept = 0;
            // Reserves `bytes` of device address space and backs only the first
            // `committed_bytes` (see Tensor::commit_rows). A backend that backs
            // every allocation in full returns no reservation; the caller then
            // allocates the whole size.
            virtual std::shared_ptr<ReservedDeviceStorage> reserve_storage(
                size_t /*bytes*/, size_t /*committed_bytes*/, ExecContext /*context*/) {
                return nullptr;
            }
            virtual void record_stream(StorageRef storage, ExecContext context) = 0;
            virtual void release_stream(ExecContext context) = 0;
            virtual void rehome_stream(StorageRef storage, ExecContext context) = 0;
            virtual void trim() = 0;
            virtual void trim_if_reserved_unused_exceeds(size_t threshold_bytes) = 0;
            // Nested holds keep freed device memory pooled across synchronizations.
            virtual void hold_freed_memory(bool) {}
            virtual MemoryInfo stats() = 0;
            virtual void shutdown() = 0;
            virtual void set_allocation_iteration(int iteration) = 0;
            virtual void record_tensor_allocation(StorageRef storage,
                                                  const StridedLayout& layout,
                                                  size_t bytes) = 0;

            virtual void copy_host_to_device(const CopyRequest& request) = 0;
            // Whether the source of an upload may be read after copy_host_to_device returned, until its stream is
            // synchronized.
            [[nodiscard]] virtual bool uploads_read_source_later() const { return true; }
            virtual void copy_device_to_host(const CopyRequest& request) = 0;
            virtual void copy_device_to_device(const CopyRequest& request) = 0;
            virtual void memset(const FillRequest& request) = 0;

            virtual std::unique_ptr<ReadbackBuffer> create_readback_buffer() = 0;
            virtual std::unique_ptr<PreparedReadback> prepare_readback(const Tensor&, const Tensor&) = 0;

            // Required native services. Each backend owns its implementation
            // and explicitly reports features its runtime cannot provide.
            virtual std::unique_ptr<BackendUploadBuffer> create_upload_buffer() = 0;
            virtual std::unique_ptr<BackendCompletion> create_completion(BackendCompletionTarget target = {}) = 0;
            virtual std::unique_ptr<BackendFence> create_fence(std::optional<void*> imported = std::nullopt) = 0;
            virtual std::unique_ptr<BackendTimestamps> create_timestamps(size_t count) = 0;
            virtual std::unique_ptr<BackendReadbackSlot> create_readback_slot(size_t bytes) = 0;
            virtual StorageRef borrow_native_range(void* pointer, size_t bytes) = 0;
            virtual void where_scalar(Tensor& output, const Tensor& mask, float value, const Tensor& source) = 0;
            virtual ExpressionCacheStats expression_cache_stats() = 0;

            virtual void push_range(const char* name) = 0;
            virtual void pop_range() = 0;
            virtual void name_queue(ExecContext context, const char* name) = 0;

            virtual void synchronize_stream(ExecContext context) = 0;
            virtual void synchronize_device() = 0;
            virtual void device_barrier() = 0;
            virtual void wait_for(SyncToken token) = 0;
            virtual SyncToken bridge(ExecContext producer, ExecContext consumer) = 0;
            virtual PointerClass classify_pointer(const void* pointer) = 0;
            virtual bool stream_is_capturing(ExecContext context) = 0;
            virtual void validate_checked_index_execution(ExecContext context) = 0;
        };

        class CudaBackendOps final : public GpuBackendOps {
        public:
            uint64_t expression_device_address(StorageRef) const override;
            void optimize_expression_pairing(ExpressionSignature&, const ExpressionPairingRequest&) override;
            NativeTensorAllocation allocate_tensor(const TensorAllocationRequest&) override;
            std::shared_ptr<ReservedDeviceStorage> reserve_storage(size_t bytes, size_t committed_bytes,
                                                                   ExecContext context) override;
            std::unique_ptr<BackendFence> create_fence(std::optional<void*> imported = std::nullopt) override;
            std::unique_ptr<BackendUploadBuffer> create_upload_buffer() override;
            StorageRef borrow_native_range(void*, size_t) override;
            std::unique_ptr<BackendCompletion> create_completion(BackendCompletionTarget target = {}) override;
            std::unique_ptr<BackendReadbackSlot> create_readback_slot(size_t bytes) override;
            void where_scalar(Tensor& output, const Tensor& mask, float value, const Tensor& source) override;
            ExpressionCacheStats expression_cache_stats() override;
            std::unique_ptr<BackendTimestamps> create_timestamps(size_t count) override;
            ~CudaBackendOps() override;

            void compiled_expression(const ExpressionLaunch& launch, ExecContext context) override;

            void unary(const PointwiseProgram& program,
                       StorageRef input, StorageRef output,
                       size_t count, ExecContext context) override;
            void binary(const PointwiseProgram& program,
                        StorageRef lhs, StorageRef rhs, StorageRef output,
                        size_t count, ExecContext context) override;
            void scalar(const PointwiseProgram& program,
                        StorageRef input, StorageRef output,
                        size_t count, ExecContext context) override;
            void broadcast_binary(const PointwiseProgram& program,
                                  StorageRef lhs, const StridedLayout& lhs_layout,
                                  StorageRef rhs, const StridedLayout& rhs_layout,
                                  StorageRef output, const StridedLayout& output_layout,
                                  ExecContext context) override;
            void fused_pointwise_chain(
                StorageRef input, StorageRef output, size_t count,
                const tensor_ops::FusedPointwiseOpChain& chain,
                std::span<const StorageRef> rhs_storages,
                ExecContext context) override;
            void clamp_scalar(StorageRef data, ScalarOperand minimum,
                              ScalarOperand maximum, size_t count,
                              ExecContext context) override;
            void clamp_fused(StorageRef input, StorageRef output,
                             ScalarOperand minimum, ScalarOperand maximum,
                             size_t count, ExecContext context) override;
            void clamp_scalar_int(StorageRef data, ScalarOperand minimum,
                                  ScalarOperand maximum, size_t count,
                                  ExecContext context) override;
            void index_cast(StorageRef input, StorageRef output, size_t count,
                            size_t extent, ExecContext context) override;
            void convert_type(StorageRef input, StorageRef output,
                              size_t count, ExecContext context) override;
            void fill_strided(StorageRef output, const StridedLayout& layout,
                              ScalarOperand value, ExecContext context) override;
            void load_fill(StorageRef output, size_t count,
                           ScalarOperand value, ExecContext context) override;
            void load_arange(StorageRef output, size_t count,
                             ScalarOperand start, ScalarOperand step,
                             ExecContext context) override;

            // Sub-lane B: reductions, scan, sort, matrix, NN and random.
            float sum_scalar(StorageRef input, size_t count, ExecContext context) override;
            float mean_scalar(StorageRef input, size_t count, ExecContext context) override;
            float max_scalar(StorageRef input, size_t count, ExecContext context) override;
            float min_scalar(StorageRef input, size_t count, ExecContext context) override;
            void reduce(StorageRef input, StorageRef output,
                        const StridedLayout& input_layout,
                        const ReduceProgram& program, ExecContext context) override;
            void column_reduce(StorageRef input, StorageRef output,
                               size_t rows, size_t columns,
                               const ReduceProgram& program,
                               ExecContext context) override;
            void strided_reduce(StorageRef input, StorageRef output,
                                size_t outer_size, size_t reduce_size,
                                size_t inner_size, const ReduceProgram& program,
                                ExecContext context) override;
            void fused_transform_reduce(
                StorageRef input, StorageRef output, size_t count,
                const tensor_ops::FusedPointwiseOpChain& chain,
                const ReduceProgram& program,
                std::span<const StorageRef> rhs_storages,
                ExecContext context) override;
            void fused_segmented_transform_reduce(
                StorageRef input, StorageRef output, size_t segment_count,
                size_t segment_size, const tensor_ops::FusedPointwiseOpChain& chain,
                const ReduceProgram& program,
                std::span<const StorageRef> rhs_storages, ExecContext context) override;
            size_t count_nonzero_bool(StorageRef input, size_t count,
                                      ExecContext context) override;
            size_t count_nonzero_float(StorageRef input, size_t count,
                                       ExecContext context) override;
            bool has_nan(StorageRef input, size_t count, ExecContext context) override;
            bool has_inf(StorageRef input, size_t count, ExecContext context) override;
            bool arg_extreme(StorageRef, StorageRef, StorageRef, const ArgExtremeProgram&,
                             ExecContext) override;
            void cumsum(StorageRef data, const StridedLayout& layout, int dim,
                        ExecContext context) override;
            void sort_1d(StorageRef values, StorageRef indices, size_t count,
                         const SortProgram& program, ExecContext context) override;
            void sort_2d(StorageRef values, StorageRef indices,
                         const SortProgram& program, ExecContext context) override;
            void sgemm(StorageRef lhs, StorageRef rhs, StorageRef output,
                       const GemmProgram& program, ExecContext context) override;
            void sgemm_tn(StorageRef lhs, StorageRef rhs, StorageRef output,
                          const GemmProgram& program, ExecContext context) override;
            void sgemm_batched(StorageRef lhs, StorageRef rhs, StorageRef output,
                               const GemmProgram& program, ExecContext context) override;
            void sgemm_bias_relu(StorageRef lhs, StorageRef rhs, StorageRef bias,
                                 StorageRef output, const GemmProgram& program,
                                 ExecContext context) override;
            void dot_product(StorageRef lhs, StorageRef rhs, StorageRef output,
                             size_t count, ExecContext context) override;
            void diag(StorageRef diagonal, StorageRef output, size_t count,
                      ExecContext context) override;
            void eye(StorageRef output, size_t rows, size_t columns,
                     ExecContext context) override;
            void cdist(StorageRef lhs, StorageRef rhs, StorageRef output,
                       size_t lhs_rows, size_t rhs_rows, size_t columns, float p,
                       ExecContext context) override;
            void nearest_point_indices(StorageRef, StorageRef, StorageRef, StorageRef, StorageRef, size_t, size_t, size_t, float, ExecContext) override;
            void camera_frustum_counts(StorageRef, StorageRef, StorageRef, size_t, size_t, float, ExecContext) override;
            void radius_neighbors(StorageRef points, StorageRef references,
                                  StorageRef heads, StorageRef next, StorageRef output,
                                  size_t count, size_t buckets, float radius, bool exclude_self,
                                  std::optional<StorageRef> queries, ExecContext context) override;
            void radius_neighbor_counts(StorageRef points, StorageRef references,
                                        StorageRef heads, StorageRef next, StorageRef output,
                                        size_t count, size_t buckets, float radius, int32_t max_count,
                                        std::optional<StorageRef> queries, ExecContext context) override;
            void radius_neighbor_min(StorageRef points, StorageRef values, StorageRef references,
                                     StorageRef heads, StorageRef next, StorageRef output,
                                     size_t count, size_t buckets, float radius,
                                     std::optional<StorageRef> radii, ExecContext context) override;
            bool radius_connected_components(StorageRef points, StorageRef references, StorageRef heads,
                                             StorageRef next, StorageRef labels, size_t count, size_t buckets,
                                             float radius, ExecContext context) override;
            bool point_tree_counts(StorageRef points, StorageRef sorted, StorageRef boxes, StorageRef visit,
                                   StorageRef radii, std::optional<StorageRef> queries, StorageRef output,
                                   const PointTreeProgram& program, ExecContext context) override;
            bool point_tree_components(StorageRef points, StorageRef sorted, StorageRef boxes, StorageRef box_radii,
                                       StorageRef visit, StorageRef sorted_radii, StorageRef radii, StorageRef labels,
                                       const PointTreeProgram& program, ExecContext context) override;
            bool triangle_tree_parity(StorageRef points, StorageRef visit, StorageRef triangles, StorageRef boxes,
                                      StorageRef output, const PointTreeProgram& program, ExecContext context) override;
            bool point_tree_spacing(StorageRef points, StorageRef sorted, StorageRef boxes, StorageRef visit,
                                    StorageRef output, const PointTreeProgram& program, ExecContext context) override;
            bool simplify_merge(const std::array<StorageRef, 5>& rows, StorageRef offsets, StorageRef members,
                                const std::array<StorageRef, 5>& outputs, const SimplifyMergeProgram& program,
                                ExecContext context) override;
            void point_neighbor_spacing(StorageRef, StorageRef, StorageRef, StorageRef, StorageRef,
                                        size_t, size_t, float, ExecContext) override;
            void project_points(StorageRef points, StorageRef output, size_t count,
                                const PointProjection& projection,
                                const StorageRef* transforms, size_t transform_count,
                                const StorageRef* indices,
                                const StorageRef* visibility, size_t visibility_count,
                                ExecContext context) override;
            void rasterize_points(const PointRasterProgram& program, ExecContext context) override;
            void mark_points_2d(StorageRef mask, StorageRef points, size_t count,
                                const PointRegion2D& region, const StorageRef* geometry,
                                size_t geometry_count, ExecContext context) override;
            void filter_points(StorageRef mask, const PointFilterProgram& program, ExecContext context) override;
            void update_labels(StorageRef output, StorageRef selected,
                               const LabelUpdateProgram& program, ExecContext context) override;
            void ppisp_apply(StorageRef input, StorageRef output, int width, int height, const PpispParams& params, ExecContext context) override;
            void environment_composite(StorageRef rgb, StorageRef alpha, StorageRef environment, StorageRef output, const EnvironmentCompositeParams& params, ExecContext context) override;
            Tensor image_warp_region(const Tensor& source, const UndistortParams& params, int x, int y,
                                     int width, int height, ExecContext execution) override;
            Tensor image_warp(const Tensor& input, const UndistortParams& params, int mode, bool inverse,
                              Tensor* validity, ExecContext execution) override;
            Tensor image_warp_three_class(const Tensor& mask, const UndistortParams& params, ExecContext context) override;
            Tensor image_undistort(const Tensor& input, const UndistortParams& params, bool mask, ExecContext context) override;
            Tensor image_resize_prior(const Tensor& input, int height, int width, bool normal, ExecContext context) override;
            void affine_splat_geometry(StorageRef, StorageRef, StorageRef, StorageRef, const splat_transform::LinearTransform&, size_t, std::optional<StorageRef>, ExecContext) override;
            bool contract_splats(StorageRef means, StorageRef scales, StorageRef rotations, std::optional<StorageRef> deleted,
                                 StorageRef moved, const splat_transform::SkyboxContraction& contraction,
                                 size_t count, ExecContext context) override;
            void sh_codec(StorageRef, StorageRef, const ShCodecProgram&, ExecContext) override;
            Tensor morton_sort(const Tensor& positions, Tensor* sorted_keys, ExecContext context) override;
            std::tuple<Tensor, Tensor> kmeans_sh(const Tensor& shN, int n_points, int sh_coeffs, int k,
                                                 int iterations, bool fast, ExecContext context) override;
            void assign_sh3(const Tensor& shN, const Tensor& centroids, const Tensor& norms, Tensor& labels,
                            bool fast, bool have_labels, ExecContext context) override;
            void decimate_candidates(const Tensor& position, const Tensor& rotation, const Tensor& scale,
                                     const Tensor& opacity, const Tensor& dc, const Tensor& sh, int rest,
                                     std::vector<uint32_t>& idx, std::vector<float>& cost, ExecContext context) override;
            DecimateMerge decimate_merge(const Tensor& position, const Tensor& rotation, const Tensor& scale,
                                         const Tensor& opacity, const Tensor& dc, const Tensor& sh, int rest,
                                         const std::vector<int>& member_group, const std::vector<uint32_t>& minimum,
                                         const std::vector<uint32_t>& members, const std::vector<uint32_t>& offsets,
                                         size_t removed, ExecContext context) override;
            void histogram_u8(StorageRef values, StorageRef counts, size_t size,
                              ExecContext context) override;
            void max_pool2d(StorageRef input, StorageRef output,
                            const PoolProgram& program, ExecContext context) override;
            void adaptive_avg_pool2d(StorageRef input, StorageRef output,
                                     const PoolProgram& program,
                                     ExecContext context) override;
            void inference(StorageRef input, StorageRef output,
                           const InferenceProgram& program, ExecContext context) override;
            bool nn_kernels() const override { return false; }
            // index_copy scatters through scatter_kernel, which forms the destination as
            // outer * dim_size * inner + row * inner + inner_idx in size_t.
            bool index_copy_rows_in_64_bits() const override { return true; }
            void nn_linear(StorageRef, StorageRef, std::optional<StorageRef>, std::optional<StorageRef>,
                           std::optional<StorageRef>, StorageRef, const LinearProgram&, ExecContext) override;
            void nn_attention(StorageRef, StorageRef, StorageRef, std::optional<StorageRef>, StorageRef,
                              const AttentionProgram&, ExecContext) override;
            void nn_norm(StorageRef, StorageRef, std::optional<StorageRef>, StorageRef, const NormProgram&,
                         ExecContext) override;
            void nn_conv2d(StorageRef, StorageRef, std::optional<StorageRef>, StorageRef, const ConvProgram&,
                           ExecContext) override;
            void bias_add(StorageRef input, StorageRef bias, StorageRef output,
                          int count, int channels, int spatial_size,
                          ExecContext context) override;
            void bias_relu(StorageRef input, StorageRef bias, StorageRef output,
                           int count, int channels, int spatial_size,
                           ExecContext context) override;
            void relu(StorageRef input, StorageRef output, int count,
                      ExecContext context) override;
            void uniform(StorageRef output, const RandomProgram& program,
                         ExecContext context) override;
            void bernoulli(StorageRef output, const RandomProgram& program,
                           ExecContext context) override;
            void randint(StorageRef output, const RandomProgram& program,
                         ExecContext context) override;
            void multinomial(StorageRef weights, StorageRef output,
                             const RandomProgram& program, ExecContext context) override;
            void normal(StorageRef output,
                        const RandomProgram& program, ExecContext context) override;

            // Sub-lane C: index, masking, movement, allocation, copy and sync.
            void gather(StorageRef input, StorageRef indices, StorageRef output,
                        const StridedLayout& input_layout,
                        const StridedLayout& index_layout,
                        const IndexProgram& program, ExecContext context) override;
            void gather_fused_unary(StorageRef input, StorageRef indices,
                                    StorageRef output, PointwiseOp unary,
                                    const IndexProgram& program,
                                    ExecContext context) override;
            void index_select(StorageRef input, StorageRef indices, StorageRef output,
                              const StridedLayout& input_layout,
                              const IndexProgram& program,
                              ExecContext context) override;
            void scatter(StorageRef output, StorageRef indices, StorageRef source,
                         const StridedLayout& output_layout,
                         const StridedLayout& index_layout,
                         const IndexProgram& program, ExecContext context) override;
            void index_copy(StorageRef output, StorageRef indices, StorageRef source,
                            const StridedLayout& output_layout,
                            const IndexProgram& program,
                            ExecContext context) override;
            void index_add(StorageRef output, StorageRef indices, StorageRef source,
                           const StridedLayout& output_layout,
                           const IndexProgram& program,
                           ExecContext context) override;
            void index_fill(StorageRef output, StorageRef indices,
                            const StridedLayout& output_layout,
                            const IndexProgram& program, ScalarOperand value,
                            ExecContext context) override;
            void index_put(StorageRef output, StorageRef indices, StorageRef values,
                           const IndexProgram& program,
                           ExecContext context) override;
            void strided_scatter(StorageRef input, StorageRef output,
                                 const StridedLayout& output_layout,
                                 ExecContext context) override;
            void strided_scatter_immediate(StorageRef input, StorageRef output,
                                           const StridedLayout& output_layout,
                                           ExecContext context) override;
            void strided_scatter_int32_to_float32(
                StorageRef input, StorageRef output,
                const StridedLayout& output_layout, ExecContext context) override;
            void masked_fill(StorageRef output, StorageRef mask,
                             const MaskProgram& program,
                             ExecContext context) override;
            size_t masked_select(StorageRef input, StorageRef mask, StorageRef output,
                                 const MaskProgram& program,
                                 ExecContext context) override;
            void masked_scatter(StorageRef output, StorageRef mask,
                                StorageRef source, const MaskProgram& program,
                                ExecContext context) override;
            void and_live(StorageRef mask, StorageRef live_mask,
                          const MaskProgram& program,
                          ExecContext context) override;
            void where(StorageRef condition, StorageRef x, StorageRef y,
                       StorageRef output,
                       const StridedLayout& condition_layout,
                       const StridedLayout& x_layout,
                       const StridedLayout& y_layout,
                       const StridedLayout& output_layout,
                       ExecContext context) override;
            size_t nonzero(StorageRef input, StorageRef output,
                           const MaskProgram& program,
                           ExecContext context) override;
            size_t nonzero_bool(StorageRef input, StorageRef output,
                                const MaskProgram& program,
                                ExecContext context) override;
            void strided_copy(StorageRef input, StorageRef output,
                              const StridedLayout& input_layout,
                              ExecContext context) override;
            void strided_copy_immediate(StorageRef input, StorageRef output,
                                        const StridedLayout& input_layout,
                                        ExecContext context) override;
            void strided_upload(StorageRef host_input, StorageRef output,
                                const StridedLayout& input_layout,
                                ExecContext context) override;
            void cat_last_dim(StorageRef output, std::span<const StorageRef> inputs,
                              std::span<const StridedLayout> layouts,
                              size_t num_rows, size_t row_size,
                              size_t element_size, ExecContext context) override;
            void cat_middle_dim(StorageRef output,
                                std::span<const StorageRef> inputs,
                                std::span<const StridedLayout> layouts,
                                size_t outer_size, size_t inner_size,
                                int dim, size_t element_size,
                                ExecContext context) override;
            void pad(StorageRef input, StorageRef output,
                     const StridedLayout& input_layout,
                     const StridedLayout& output_layout,
                     const std::array<size_t, MAX_TENSOR_RANK>& pad_before,
                     ExecContext context) override;

            StorageRef allocate(size_t bytes, size_t alignment,
                                ExecContext context) override;
            void deallocate(StorageRef storage,
                            ExecContext context) noexcept override;
            void record_stream(StorageRef storage, ExecContext context) override;
            void release_stream(ExecContext context) override;
            void rehome_stream(StorageRef storage, ExecContext context) override;
            void trim() override;
            void trim_if_reserved_unused_exceeds(size_t threshold_bytes) override;
            void hold_freed_memory(bool hold) override;
            MemoryInfo stats() override;
            void shutdown() override;
            void set_allocation_iteration(int iteration) override;
            void record_tensor_allocation(StorageRef storage,
                                          const StridedLayout& layout,
                                          size_t bytes) override;
            void copy_host_to_device(const CopyRequest& request) override;
            void copy_device_to_host(const CopyRequest& request) override;
            void copy_device_to_device(const CopyRequest& request) override;
            void memset(const FillRequest& request) override;

            std::unique_ptr<ReadbackBuffer> create_readback_buffer() override;
            std::unique_ptr<PreparedReadback> prepare_readback(const Tensor&, const Tensor&) override;
            void push_range(const char* name) override;
            void pop_range() override;
            void name_queue(ExecContext context, const char* name) override;
            void synchronize_stream(ExecContext context) override;
            void synchronize_device() override;
            void device_barrier() override;
            void wait_for(SyncToken token) override;
            SyncToken bridge(ExecContext producer, ExecContext consumer) override;
            PointerClass classify_pointer(const void* pointer) override;
            bool stream_is_capturing(ExecContext context) override;
            void validate_checked_index_execution(ExecContext context) override;
        };

        LFS_CORE_API GpuBackendOps& backend_ops(GpuBackend backend);
        LFS_CORE_API GpuBackendOps& backend_ops_for(const Tensor& tensor);

    } // namespace internal
} // namespace lfs::core
