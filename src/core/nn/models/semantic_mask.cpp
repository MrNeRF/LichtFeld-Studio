/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */
#include "core/nn/models/semantic_mask.hpp"
#include "core/cuda_error.hpp"
#include "core/cuda_error_typed.hpp"
#include "core/nn/ops.hpp"
#include "core/tensor/internal/cuda_stream_context.hpp"
#include "nn_kernels.hpp"
#include <algorithm>
#include <cmath>
#include <limits>
#include <span>

namespace lfs::core::nn::models {
    namespace {
        lfs::Error semantic_error(const lfs::ErrorCode code, std::string detail,
                                  const SourceSite site = LFS_SOURCE_SITE_CURRENT()) {
            return lfs::make_error({
                .code = code,
                .domain = lfs::ErrorDomain::Core,
                .user_message = "Semantic mask generation failed",
                .detail = std::move(detail),
                .detection = site,
            });
        }

        lfs::Result<void> sync_stream(const cudaStream_t stream, const std::string_view message,
                                      const SourceSite site = LFS_SOURCE_SITE_CURRENT()) {
            record_cuda_breadcrumb("cudaStreamSynchronize(stream)", site.file_name(), int(site.line()), stream);
            const auto state = prepare_cuda_check("cudaStreamSynchronize(stream)", site, stream);
            const auto status = cudaStreamSynchronize(stream);
            if (status != cudaSuccess || cuda_sync_debug_enabled()) [[unlikely]] {
                const auto completion = complete_cuda_check(status, state);
                if (completion.effective_error != cudaSuccess) [[unlikely]]
                    return lfs::Result<void>::failure(
                        make_cuda_error(status, state, completion, "cudaStreamSynchronize(stream)", message, site));
            }
            return {};
        }

        bool valid_rgb_nchw(const Tensor& rgb_nchw) {
            return rgb_nchw.is_valid() && rgb_nchw.device() == Device::CUDA &&
                   (rgb_nchw.dtype() == DataType::Float32 || rgb_nchw.dtype() == DataType::Float16) &&
                   rgb_nchw.ndim() == 4 && rgb_nchw.size(0) == 1 && rgb_nchw.size(1) == 3 &&
                   rgb_nchw.size(2) > 0 && rgb_nchw.size(3) > 0 &&
                   rgb_nchw.size(2) <= size_t(std::numeric_limits<int>::max()) &&
                   rgb_nchw.size(3) <= size_t(std::numeric_limits<int>::max());
        }

        lfs::Result<void> validate_options(const SemanticMaskOptions& options) {
            if (!std::isfinite(options.confidence) || options.confidence <= 0.f || options.confidence >= 1.f)
                return lfs::Result<void>::failure(semantic_error(
                    lfs::ErrorCode::InvalidArgument,
                    "Semantic detection confidence must be finite and in (0, 1)"));
            if (options.max_instances == 0 || options.max_instances > size_t(std::numeric_limits<int>::max()))
                return lfs::Result<void>::failure(semantic_error(
                    lfs::ErrorCode::InvalidArgument,
                    "Semantic max_instances must be in [1, INT_MAX]"));
            if (!std::isfinite(options.nms_iou) || options.nms_iou < 0.f || options.nms_iou > 1.f)
                return lfs::Result<void>::failure(semantic_error(
                    lfs::ErrorCode::InvalidArgument,
                    "Semantic NMS IoU threshold must be finite and in [0, 1]"));
            return {};
        }

        float box_iou(const std::array<float, 4>& a, const std::array<float, 4>& b) {
            const float intersection = std::max(0.f, std::min(a[2], b[2]) - std::max(a[0], b[0])) *
                                       std::max(0.f, std::min(a[3], b[3]) - std::max(a[1], b[1]));
            const float area = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]);
            return intersection / std::max(area - intersection, 1e-9f);
        }
    } // namespace

    lfs::Result<SemanticRawDetections> detect_semantic_raw(
        const LlmDet& detector,
        const Tensor& rgb_nchw,
        const LlmDetText& text,
        const int width,
        const int height,
        const cudaStream_t stream) {
        if (width <= 0 || height <= 0)
            return semantic_error(lfs::ErrorCode::InvalidArgument,
                                  "Semantic detection requires positive target width and height");
        if (!valid_rgb_nchw(rgb_nchw))
            return semantic_error(lfs::ErrorCode::InvalidArgument,
                                  "Semantic detection requires a CUDA float NCHW [1, 3, H, W] RGB tensor");

        const CUDAStreamGuard guard(stream);
        if (rgb_nchw.stream() != stream)
            waitForCUDAStream(stream, rgb_nchw.stream());

        const Tensor input = rgb_nchw.dtype() == DataType::Float32 ? rgb_nchw : rgb_nchw.to(DataType::Float32);
        auto predicted = detector.forward(input, text);
        if (!predicted)
            return std::move(predicted.error());

        const auto probabilities = core::nn::sigmoid(predicted->logits).to(Device::CPU, stream).contiguous();
        const auto boxes = predicted->boxes.to(Device::CPU, stream).contiguous();
        if (auto synced = sync_stream(stream, "semantic detection readout"); !synced)
            return std::move(synced.error());

        if (probabilities.ndim() != 3 || boxes.ndim() != 3 || boxes.size(2) != 4 ||
            probabilities.size(1) != boxes.size(1))
            return semantic_error(lfs::ErrorCode::Internal, "Unexpected LLMDet prediction tensor shape");

        const auto finite = [](const float value) { return std::isfinite(value); };
        if (!std::ranges::all_of(std::span(probabilities.ptr<float>(), probabilities.numel()), finite) ||
            !std::ranges::all_of(std::span(boxes.ptr<float>(), boxes.numel()), finite))
            return semantic_error(lfs::ErrorCode::Internal, "LLMDet produced non-finite logits or boxes");

        const auto tokens = probabilities.size(2);
        for (const auto& category : text.category_tokens)
            for (const int token : category)
                if (token < 0 || size_t(token) >= tokens)
                    return semantic_error(lfs::ErrorCode::InvalidArgument,
                                          "LlmDetText category token index is out of bounds");

        SemanticRawDetections result;
        result.width = width;
        result.height = height;
        result.candidates.reserve(boxes.size(1));
        const float fw = float(width);
        const float fh = float(height);
        for (size_t query = 0; query < boxes.size(1); ++query) {
            float best = 0.f;
            for (const auto& category : text.category_tokens)
                for (const int token : category)
                    best = std::max(best, probabilities.ptr<float>()[query * tokens + size_t(token)]);
            const auto* b = boxes.ptr<float>() + query * 4;
            std::array<float, 4> box{(b[0] - b[2] * 0.5f) * fw, (b[1] - b[3] * 0.5f) * fh,
                                     (b[0] + b[2] * 0.5f) * fw, (b[1] + b[3] * 0.5f) * fh};
            for (int axis = 0; axis < 4; ++axis)
                box[axis] = std::clamp(box[axis], 0.f, axis % 2 ? fh : fw);
            if (box[2] > box[0] && box[3] > box[1])
                result.candidates.push_back({box, best});
        }

        std::ranges::stable_sort(result.candidates, std::greater{}, &SemanticRawDetection::score);
        return result;
    }

    lfs::Result<SemanticDetections> filter_semantic_detections(
        const SemanticRawDetections& raw,
        const SemanticMaskOptions& options) {
        if (auto valid = validate_options(options); !valid)
            return std::move(valid.error());

        SemanticDetections result;
        for (const auto& candidate : raw.candidates) {
            if (candidate.score <= options.confidence)
                continue;
            if (std::ranges::any_of(result.boxes, [&](const auto& box) {
                    return box_iou(box, candidate.box) > options.nms_iou;
                }))
                continue;
            if (result.boxes.size() == options.max_instances) {
                result.limited = true;
                break;
            }
            result.boxes.push_back(candidate.box);
        }
        return result;
    }

    lfs::Result<SemanticDetections> detect_semantic_boxes(
        const LlmDet& detector,
        const Tensor& rgb_nchw,
        const LlmDetText& text,
        const int width,
        const int height,
        const cudaStream_t stream,
        const SemanticMaskOptions& options) {
        if (width <= 0 || height <= 0)
            return semantic_error(lfs::ErrorCode::InvalidArgument,
                                  "Semantic detection requires positive target width and height");
        if (auto valid = validate_options(options); !valid)
            return std::move(valid.error());
        auto raw = detect_semantic_raw(detector, rgb_nchw, text, width, height, stream);
        if (!raw)
            return std::move(raw.error());
        return filter_semantic_detections(*raw, options);
    }

    lfs::Result<std::optional<SemanticMaskPrediction>> segment_semantic_boxes(
        Sam2& model,
        const SemanticDetections& detected,
        const int width,
        const int height,
        const cudaStream_t stream,
        const std::function<bool()>& cancelled,
        const std::function<void(float)>& progress,
        const bool refine_boxes) {
        if (width <= 0 || height <= 0)
            return semantic_error(lfs::ErrorCode::InvalidArgument,
                                  "Semantic segmentation requires positive width and height");
        if (detected.boxes.size() > size_t(std::numeric_limits<int>::max()))
            return semantic_error(lfs::ErrorCode::InvalidArgument, "Too many detected semantic boxes");
        for (const auto& box : detected.boxes) {
            if (!std::ranges::all_of(box, [](const float v) { return std::isfinite(v); }) ||
                box[2] <= box[0] || box[3] <= box[1])
                return semantic_error(lfs::ErrorCode::InvalidArgument, "Invalid semantic detection box");
        }
        if (cancelled && cancelled())
            return std::optional<SemanticMaskPrediction>{std::nullopt};

        if (detected.boxes.empty()) {
            SemanticMaskPrediction empty;
            empty.quality = 0.f;
            empty.matched_objects = 0;
            empty.limited = detected.limited;
            return std::optional<SemanticMaskPrediction>{std::move(empty)};
        }

        const CUDAStreamGuard guard(stream);
        auto low_union = Tensor::full({1, 256, 256}, -10.f, Device::CUDA);
        auto combined = Tensor::full({size_t(1), size_t(height), size_t(width)}, -10.f, Device::CUDA);

        std::vector<Tensor> iou_scores;
        iou_scores.reserve(detected.boxes.size());

        for (size_t i = 0; i < detected.boxes.size(); ++i) {
            if (cancelled && cancelled())
                return std::optional<SemanticMaskPrediction>{std::nullopt};
            auto prediction = model.predict({}, detected.boxes[i], false, nullptr,
                                            Sam2MaskOutput::RawLowResolution);
            if (!prediction)
                return std::move(prediction.error());
            if (!prediction->iou.numel())
                return semantic_error(lfs::ErrorCode::Internal, "SAM2 predicted non-finite mask IoU");

            Tensor selected_low = prediction->low_res_logits;
            Tensor selected_iou = prediction->iou;
            if (refine_boxes) {
                if (cancelled && cancelled())
                    return std::optional<SemanticMaskPrediction>{std::nullopt};
                // Refine each detector proposal before combining objects. A union
                // is not a valid single-object SAM refinement prompt.
                const auto mask_input = prediction->low_res_logits.clamp(-32.f, 32.f).unsqueeze(1);
                auto refined_result = model.predict({}, detected.boxes[i], false, &mask_input,
                                                    Sam2MaskOutput::RawLowResolution);
                if (!refined_result)
                    return std::move(refined_result.error());
                if (!refined_result->iou.numel())
                    return semantic_error(lfs::ErrorCode::Internal, "SAM2 predicted non-finite mask IoU");

                // Select between initial and refined predictions on GPU without stalling the stream.
                auto chosen_low = Tensor::empty(selected_low.shape(), Device::CUDA, DataType::Float32);
                auto chosen_iou = Tensor::empty(TensorShape{std::vector<size_t>{1}}, Device::CUDA, DataType::Float32);
                chosen_low.set_stream(stream);
                chosen_iou.set_stream(stream);
                const auto init_low_c = selected_low.contiguous();
                const auto ref_low_c = refined_result->low_res_logits.contiguous();
                const auto init_iou_c = selected_iou.contiguous();
                const auto ref_iou_c = refined_result->iou.contiguous();
                kernels::select_better_mask_f32(
                    init_low_c.ptr<float>(), init_iou_c.ptr<float>(),
                    ref_low_c.ptr<float>(), ref_iou_c.ptr<float>(),
                    chosen_low.ptr<float>(), chosen_iou.ptr<float>(),
                    int(chosen_low.numel()), stream);
                selected_low = std::move(chosen_low);
                selected_iou = std::move(chosen_iou);
            }

            auto original = model.postprocess_masks(selected_low);
            if (!original)
                return std::move(original.error());
            if (original->ndim() != 3 || original->size(0) != 1 ||
                original->size(1) != size_t(height) || original->size(2) != size_t(width))
                return semantic_error(lfs::ErrorCode::InvalidArgument,
                                      "SAM2 encoded image dimensions do not match segmentation target");

            combined = combined.maximum(*original);
            low_union = low_union.maximum(selected_low);
            iou_scores.push_back(selected_iou.reshape({1}));
            if (progress)
                progress(float(i + 1) / float(detected.boxes.size()));
        }

        if (cancelled && cancelled())
            return std::optional<SemanticMaskPrediction>{std::nullopt};

        // Single batched readback of all per-box IoU scalars.
        const auto all_ious = Tensor::cat(iou_scores, 0).to(Device::CPU, stream).contiguous();
        if (auto synced = sync_stream(stream, "semantic mask quality readout"); !synced)
            return std::move(synced.error());
        float quality = 1.f;
        const float* iou_ptr = all_ious.ptr<float>();
        for (size_t i = 0; i < detected.boxes.size(); ++i) {
            if (!std::isfinite(iou_ptr[i]))
                return semantic_error(lfs::ErrorCode::Internal, "SAM2 predicted non-finite mask IoU");
            quality = std::min(quality, iou_ptr[i]);
        }

        SemanticMaskPrediction result;
        result.mask = combined.gt(0).to(DataType::Float32);
        result.low_res_logits = low_union.clamp(-32.f, 32.f);
        result.quality = quality;
        result.matched_objects = int(detected.boxes.size());
        result.limited = detected.limited;
        return std::optional<SemanticMaskPrediction>{std::move(result)};
    }

    lfs::Result<std::optional<SemanticMaskPrediction>> segment_semantic_frame(
        const LlmDet& detector,
        Sam2& model,
        const Tensor& rgb_nchw,
        const LlmDetText& text,
        const cudaStream_t stream,
        const SemanticMaskOptions& options,
        const std::function<bool()>& cancelled,
        const std::function<void(float)>& progress,
        const bool encode_sam_image,
        const std::function<void()>& on_sam_encoded) {
        if (auto valid = validate_options(options); !valid)
            return std::move(valid.error());
        if (!valid_rgb_nchw(rgb_nchw))
            return semantic_error(lfs::ErrorCode::InvalidArgument,
                                  "Semantic frame segmentation requires a CUDA float NCHW [1, 3, H, W] RGB tensor");
        if (cancelled && cancelled())
            return std::optional<SemanticMaskPrediction>{std::nullopt};

        const int height = int(rgb_nchw.size(2));
        const int width = int(rgb_nchw.size(3));
        const CUDAStreamGuard guard(stream);

        auto detected = detect_semantic_boxes(detector, rgb_nchw, text, width, height, stream, options);
        if (!detected)
            return std::move(detected.error());
        if (cancelled && cancelled())
            return std::optional<SemanticMaskPrediction>{std::nullopt};

        if (detected->boxes.empty()) {
            SemanticMaskPrediction empty;
            empty.quality = 0.f;
            empty.matched_objects = 0;
            empty.limited = detected->limited;
            return std::optional<SemanticMaskPrediction>{std::move(empty)};
        }

        if (encode_sam_image) {
            Tensor owned_rgb;
            const Tensor* sam_input = &rgb_nchw;
            if (rgb_nchw.stream() != stream) {
                waitForCUDAStream(stream, rgb_nchw.stream());
                owned_rgb = rgb_nchw.clone();
                sam_input = &owned_rgb;
            }
            if (auto encoded = model.set_image(*sam_input); !encoded)
                return std::move(encoded.error());
            if (on_sam_encoded)
                on_sam_encoded();
        }

        return segment_semantic_boxes(model, *detected, width, height, stream,
                                      cancelled, progress, options.refine_boxes);
    }

} // namespace lfs::core::nn::models
