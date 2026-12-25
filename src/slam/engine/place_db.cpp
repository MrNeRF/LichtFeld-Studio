/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */
#include "engine/place_db.hpp"

#include <Eigen/Core>
#include <algorithm>
#include <cmath>
#include <random>

namespace lfs::slam::engine {

    PlaceDatabase::PlaceDatabase() {
        // Deterministic seeded projections (never depends on training dataset or external asset).
        std::mt19937 rng(0x4C465353U); // "LFSS"
        std::normal_distribution<float> normal(0.0f, 1.0f);

        auto orthonormalize = [&](auto& basis, size_t count) {
            for (size_t i = 0; i < count; ++i) {
                for (size_t d = 0; d < kRootSiftDim; ++d)
                    basis[i][d] = normal(rng);
                // Gram-Schmidt orthogonalization for clean decorrelated partitions
                for (size_t prev = 0; prev < i; ++prev) {
                    float dot = 0.0f;
                    for (size_t d = 0; d < kRootSiftDim; ++d)
                        dot += basis[i][d] * basis[prev][d];
                    for (size_t d = 0; d < kRootSiftDim; ++d)
                        basis[i][d] -= dot * basis[prev][d];
                }
                float norm2 = 0.0f;
                for (size_t d = 0; d < kRootSiftDim; ++d)
                    norm2 += basis[i][d] * basis[i][d];
                const float inv = norm2 > 1e-12f ? (1.0f / std::sqrt(norm2)) : 1.0f;
                for (size_t d = 0; d < kRootSiftDim; ++d)
                    basis[i][d] *= inv;
            }
        };

        orthonormalize(hyperplanes_, hyperplanes_.size());
        orthonormalize(projections_, projections_.size());
    }

    PlaceDatabase::Signature PlaceDatabase::computeSignature(
        const std::span<const uint8_t> uint8_descriptors, const size_t num_rows) const {
        Signature sig{};
        sig.fill(0.0f);
        if (num_rows == 0 || uint8_descriptors.size() < num_rows * kRootSiftDim)
            return sig;

        // First compute mean descriptor across the frame to center SimHash splits
        // (since RootSIFT entries are non-negative, centering ensures balanced buckets).
        constexpr float kInvQuant = 1.0f / static_cast<float>(kRootSiftQuantScale);
        const size_t stride = num_rows > 1500 ? 2 : 1;
        Eigen::Matrix<float, 1, kRootSiftDim> mean = Eigen::Matrix<float, 1, kRootSiftDim>::Zero();
        size_t sampled = 0;
        for (size_t r = 0; r < num_rows; r += stride) {
            const uint8_t* row = uint8_descriptors.data() + r * kRootSiftDim;
            for (size_t d = 0; d < kRootSiftDim; ++d)
                mean(d) += static_cast<float>(row[d]);
            ++sampled;
        }
        if (sampled > 0)
            mean *= (kInvQuant / static_cast<float>(sampled));

        // Map orthogonal basis rows to Eigen matrices for vectorized batched GEMM.
        using RowMat5 = Eigen::Matrix<float, 5, kRootSiftDim, Eigen::RowMajor>;
        using RowMatP = Eigen::Matrix<float, kProjDim, kRootSiftDim, Eigen::RowMajor>;
        const Eigen::Map<const RowMat5> H(&hyperplanes_[0][0]);
        const Eigen::Map<const RowMatP> P(&projections_[0][0]);

        constexpr size_t kBatchRows = 64;
        Eigen::Matrix<float, kBatchRows, kRootSiftDim, Eigen::RowMajor> batch;
        Eigen::Matrix<float, kBatchRows, 5, Eigen::RowMajor> hp_dots;
        Eigen::Matrix<float, kBatchRows, kProjDim, Eigen::RowMajor> proj_dots;

        for (size_t r0 = 0; r0 < num_rows;) {
            size_t count = 0;
            for (; r0 < num_rows && count < kBatchRows; r0 += stride, ++count) {
                const uint8_t* row = uint8_descriptors.data() + r0 * kRootSiftDim;
                float* dst_row = batch.row(static_cast<Eigen::Index>(count)).data();
                for (size_t d = 0; d < kRootSiftDim; ++d)
                    dst_row[d] = static_cast<float>(row[d]) * kInvQuant - mean(d);
            }
            const Eigen::Index n = static_cast<Eigen::Index>(count);
            hp_dots.topRows(n).noalias() = batch.topRows(n) * H.transpose();
            proj_dots.topRows(n).noalias() = batch.topRows(n) * P.transpose();
            for (Eigen::Index i = 0; i < n; ++i) {
                size_t bucket = 0;
                for (Eigen::Index h = 0; h < 5; ++h) {
                    if (hp_dots(i, h) >= 0.0f)
                        bucket |= (size_t(1) << static_cast<size_t>(h));
                }
                float* dst = sig.data() + bucket * kProjDim;
                const float* pr = proj_dots.row(i).data();
                for (size_t p = 0; p < kProjDim; ++p)
                    dst[p] += pr[p];
            }
        }

        // Power-law signed square-root (SSR) normalization reduces bursty texture dominance,
        // followed by intra-bucket L2 and global L2 normalization (classic VLAD best practice).
        for (size_t b = 0; b < kNumBuckets; ++b) {
            float* block = sig.data() + b * kProjDim;
            float bnorm2 = 0.0f;
            for (size_t p = 0; p < kProjDim; ++p) {
                const float v = block[p];
                const float ssr = v >= 0.0f ? std::sqrt(v) : -std::sqrt(-v);
                block[p] = ssr;
                bnorm2 += ssr * ssr;
            }
            if (bnorm2 > 1e-12f) {
                const float inv = 1.0f / std::sqrt(bnorm2);
                for (size_t p = 0; p < kProjDim; ++p)
                    block[p] *= inv;
            }
        }

        float norm2 = 0.0f;
        for (float v : sig)
            norm2 += v * v;
        if (norm2 > 1e-12f) {
            const float inv = 1.0f / std::sqrt(norm2);
            for (float& v : sig)
                v *= inv;
        }
        return sig;
    }

    PlaceDatabase::Signature PlaceDatabase::computeSignature(const DescriptorMatrix& descriptors) const {
        if (descriptors.empty())
            return Signature{};
        return computeSignature(descriptors.uint8Bytes(), static_cast<size_t>(descriptors.rows));
    }

    void PlaceDatabase::add(const uint32_t keyframe_id, const Signature& sig) {
        entries_[keyframe_id] = sig;
    }

    void PlaceDatabase::addNeural(const uint32_t keyframe_id, const NeuralSignature& sig) {
        neural_entries_[keyframe_id] = sig;
    }

    void PlaceDatabase::remove(const uint32_t keyframe_id) {
        entries_.erase(keyframe_id);
        neural_entries_.erase(keyframe_id);
    }

    void PlaceDatabase::clear() {
        entries_.clear();
        neural_entries_.clear();
    }

    std::vector<PlaceDatabase::Candidate> PlaceDatabase::query(
        const Signature& query_sig,
        const size_t max_candidates,
        const float min_score,
        const std::unordered_set<uint32_t>* excluded) const {
        if (entries_.empty() || max_candidates == 0)
            return {};

        std::vector<Candidate> results;
        results.reserve(entries_.size());
        for (const auto& [kf_id, sig] : entries_) {
            if (excluded && excluded->contains(kf_id))
                continue;
            float dot0 = 0.0f, dot1 = 0.0f, dot2 = 0.0f, dot3 = 0.0f;
            for (size_t i = 0; i < kGlobalDim; i += 4) {
                dot0 += query_sig[i + 0] * sig[i + 0];
                dot1 += query_sig[i + 1] * sig[i + 1];
                dot2 += query_sig[i + 2] * sig[i + 2];
                dot3 += query_sig[i + 3] * sig[i + 3];
            }
            const float score = (dot0 + dot1) + (dot2 + dot3);
            if (score >= min_score)
                results.push_back({kf_id, score});
        }

        if (results.size() > max_candidates) {
            std::partial_sort(results.begin(), results.begin() + static_cast<ptrdiff_t>(max_candidates), results.end(),
                              [](const Candidate& a, const Candidate& b) {
                                  return a.score != b.score ? a.score > b.score : a.keyframe_id < b.keyframe_id;
                              });
            results.resize(max_candidates);
        } else {
            std::sort(results.begin(), results.end(),
                      [](const Candidate& a, const Candidate& b) {
                          return a.score != b.score ? a.score > b.score : a.keyframe_id < b.keyframe_id;
                      });
        }
        return results;
    }

    std::vector<PlaceDatabase::Candidate> PlaceDatabase::queryNeural(
        const NeuralSignature& query_sig,
        const size_t max_candidates,
        const float min_score,
        const std::unordered_set<uint32_t>* excluded) const {
        if (neural_entries_.empty() || max_candidates == 0)
            return {};

        std::vector<Candidate> results;
        results.reserve(neural_entries_.size());
        for (const auto& [kf_id, sig] : neural_entries_) {
            if (excluded && excluded->contains(kf_id))
                continue;
            float dot0 = 0.0f, dot1 = 0.0f, dot2 = 0.0f, dot3 = 0.0f;
            for (size_t i = 0; i < kNeuralDim; i += 4) {
                dot0 += query_sig[i + 0] * sig[i + 0];
                dot1 += query_sig[i + 1] * sig[i + 1];
                dot2 += query_sig[i + 2] * sig[i + 2];
                dot3 += query_sig[i + 3] * sig[i + 3];
            }
            const float score = (dot0 + dot1) + (dot2 + dot3);
            if (score >= min_score)
                results.push_back({kf_id, score});
        }

        if (results.size() > max_candidates) {
            std::partial_sort(results.begin(), results.begin() + static_cast<ptrdiff_t>(max_candidates), results.end(),
                              [](const Candidate& a, const Candidate& b) {
                                  return a.score != b.score ? a.score > b.score : a.keyframe_id < b.keyframe_id;
                              });
            results.resize(max_candidates);
        } else {
            std::sort(results.begin(), results.end(),
                      [](const Candidate& a, const Candidate& b) {
                          return a.score != b.score ? a.score > b.score : a.keyframe_id < b.keyframe_id;
                      });
        }
        return results;
    }

} // namespace lfs::slam::engine
