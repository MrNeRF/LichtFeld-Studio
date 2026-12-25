/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */
#include "tensor_sift.hpp"

#include "gpu_service.hpp"

#include <stdexcept>
#include <utility>

namespace lfs::slam {
    struct TensorSift::Impl {
        SlamGpuService::SiftLease lease = SlamGpuService::instance().acquireSiftLease();
    };

    TensorSift::TensorSift() : impl_(std::make_unique<Impl>()) {}
    TensorSift::~TensorSift() = default;

    void TensorSift::extract(const core::Tensor& rgb, std::vector<Keypoint>& points,
                             DescriptorMatrix& descriptors, bool canonical_order,
                             SiftFingerprint* fingerprint) {
        SiftExtractRequest req;
        req.rgb = rgb;
        req.canonical_order = canonical_order;
        req.compute_hashes = fingerprint && fingerprint->compute_hashes;
        req.allow_low_texture_boost = true;
        auto res = SlamGpuService::instance().extractSift(std::move(req));
        points = std::move(res.keypoints);
        descriptors = std::move(res.descriptors);
        if (fingerprint)
            *fingerprint = res.fingerprint;
    }

    void TensorSift::extractPair(const std::array<const core::Tensor*, 2>& images,
                                 std::array<std::vector<Keypoint>, 2>& points,
                                 std::array<DescriptorMatrix, 2>& descriptors, bool canonical_order,
                                 std::array<SiftFingerprint, 2>* fingerprints) {
        std::vector<SiftExtractRequest> batch;
        std::vector<size_t> slots;
        batch.reserve(2);
        slots.reserve(2);
        for (size_t i = 0; i < 2; ++i) {
            if (!images[i])
                continue;
            SiftExtractRequest req;
            req.rgb = *images[i];
            req.canonical_order = canonical_order;
            req.compute_hashes = fingerprints && (*fingerprints)[i].compute_hashes;
            req.allow_low_texture_boost = true;
            batch.push_back(std::move(req));
            slots.push_back(i);
        }
        if (batch.empty())
            return;
        auto results = SlamGpuService::instance().extractSiftBatch(std::move(batch));
        for (size_t k = 0; k < slots.size(); ++k) {
            const size_t slot = slots[k];
            points[slot] = std::move(results[k].keypoints);
            descriptors[slot] = std::move(results[k].descriptors);
            if (fingerprints)
                (*fingerprints)[slot] = results[k].fingerprint;
        }
    }

    void TensorSift::extractBatch(std::span<const core::Tensor* const> images,
                                  std::vector<std::vector<Keypoint>>& points,
                                  std::vector<DescriptorMatrix>& descriptors,
                                  bool canonical_order,
                                  std::vector<SiftFingerprint>* fingerprints) {
        const size_t n = images.size();
        points.assign(n, {});
        descriptors.assign(n, {});
        if (fingerprints)
            fingerprints->resize(n);
        std::vector<SiftExtractRequest> batch;
        std::vector<size_t> slots;
        batch.reserve(n);
        slots.reserve(n);
        for (size_t i = 0; i < n; ++i) {
            if (!images[i])
                continue;
            SiftExtractRequest req;
            req.rgb = *images[i];
            req.canonical_order = canonical_order;
            req.compute_hashes = fingerprints && (*fingerprints)[i].compute_hashes;
            req.allow_low_texture_boost = true;
            batch.push_back(std::move(req));
            slots.push_back(i);
        }
        if (batch.empty())
            return;
        auto results = SlamGpuService::instance().extractSiftBatch(std::move(batch));
        for (size_t k = 0; k < slots.size(); ++k) {
            const size_t slot = slots[k];
            points[slot] = std::move(results[k].keypoints);
            descriptors[slot] = std::move(results[k].descriptors);
            if (fingerprints)
                (*fingerprints)[slot] = results[k].fingerprint;
        }
    }

} // namespace lfs::slam
