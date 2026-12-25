/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */
#pragma once

#include "features.hpp"

#include <array>
#include <cstdint>
#include <span>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace lfs::slam::engine {

    // Vocabulary-free place recognition database for RootSIFT keyframes.
    // Encodes each keyframe's descriptor set into a compact 512-dim L2-normalized
    // multi-bucket VLAD signature using deterministic orthogonal random projections
    // (SimHash buckets + residual pooling). Zero external vocabulary file needed,
    // sub-millisecond query over thousands of keyframes, strictly sorted top-K.
    class PlaceDatabase {
    public:
        static constexpr size_t kNumBuckets = 32;                    // 5-bit SimHash partitioning
        static constexpr size_t kProjDim = 16;                       // projected residual dims per bucket
        static constexpr size_t kGlobalDim = kNumBuckets * kProjDim; // 512 floats = 2 KB/KF
        static constexpr size_t kNeuralDim = 1024;                   // DINOv2-ViT-L global descriptor

        using Signature = std::array<float, kGlobalDim>;
        using NeuralSignature = std::array<float, kNeuralDim>;

        struct Candidate {
            uint32_t keyframe_id = 0;
            float score = 0.0f;
        };

        PlaceDatabase();

        [[nodiscard]] Signature computeSignature(std::span<const uint8_t> uint8_descriptors, size_t num_rows) const;
        [[nodiscard]] Signature computeSignature(const DescriptorMatrix& descriptors) const;

        void add(uint32_t keyframe_id, const Signature& sig);
        void addNeural(uint32_t keyframe_id, const NeuralSignature& sig);
        void remove(uint32_t keyframe_id);
        void clear();
        [[nodiscard]] size_t size() const { return entries_.size(); }
        [[nodiscard]] size_t neuralSize() const { return neural_entries_.size(); }

        // Returns top-K highest-cosine-similarity keyframes not in `excluded`,
        // strictly sorted by descending score.
        [[nodiscard]] std::vector<Candidate> query(
            const Signature& query_sig,
            size_t max_candidates,
            float min_score = 0.15f,
            const std::unordered_set<uint32_t>* excluded = nullptr) const;

        [[nodiscard]] std::vector<Candidate> queryNeural(
            const NeuralSignature& query_sig,
            size_t max_candidates,
            float min_score = 0.55f,
            const std::unordered_set<uint32_t>* excluded = nullptr) const;

    private:
        // 5 deterministic normalized hyperplanes for 32-bucket SimHash partitioning
        std::array<std::array<float, kRootSiftDim>, 5> hyperplanes_{};
        // 16 deterministic unit-norm projection vectors for compact residual pooling
        std::array<std::array<float, kRootSiftDim>, kProjDim> projections_{};
        std::unordered_map<uint32_t, Signature> entries_;
        std::unordered_map<uint32_t, NeuralSignature> neural_entries_;
    };

} // namespace lfs::slam::engine
