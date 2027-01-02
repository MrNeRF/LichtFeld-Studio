/* SPDX-License-Identifier: GPL-3.0-or-later */
#pragma once
#include "rig_state.hpp"
#include <cassert>
#include <core/tensor.hpp>
#include <unordered_map>

namespace lfs::slam::rig {
    class SparsePointBuffer {
    public:
        bool apply(const std::vector<MapPoint>& changed, const std::vector<uint64_t>& removed, bool complete) {
            if (!complete && changed.empty() && removed.empty())
                return false;
            if (complete) {
                points_.clear();
                index_.clear();
            }
            for (const auto id : removed) {
                const auto found = index_.find(id);
                if (found == index_.end())
                    continue;
                const auto slot = found->second;
                points_[slot] = points_.back();
                index_[points_[slot].id] = slot;
                points_.pop_back();
                index_.erase(id);
            }
            for (const auto& point : changed) {
                const auto [it, inserted] = index_.try_emplace(point.id, points_.size());
                if (inserted)
                    points_.push_back(point);
                else
                    points_[it->second] = point;
            }
            return true;
        }

        const std::vector<MapPoint>& points() const { return points_; }

        [[nodiscard]] const MapPoint* find(uint64_t id) const noexcept {
            const auto it = index_.find(id);
            return it == index_.end() ? nullptr : &points_[it->second];
        }

        // Flat renderer tensors are immutable once published. Pack once after
        // the complete delta batch, leaving retained snapshots untouched.
        void publish(core::Tensor& positions, core::Tensor& colors,
                     core::Tensor* normals = nullptr,
                     core::Tensor* track_lengths = nullptr,
                     core::Tensor* parallax_deg = nullptr,
                     std::shared_ptr<const std::vector<uint64_t>>* point_ids = nullptr) const {
            if (points_.empty()) {
                positions = {};
                colors = {};
                if (normals)
                    *normals = {};
                if (track_lengths)
                    *track_lengths = {};
                if (parallax_deg)
                    *parallax_deg = {};
                if (point_ids)
                    point_ids->reset();
                return;
            }
            const size_t n = points_.size();
            positions = core::Tensor::empty_unpinned({n, 3});
            colors = core::Tensor::empty_unpinned({n, 3});
            assert(positions.ndim() == 2 && positions.shape()[1] == 3);
            assert(colors.shape() == positions.shape());
            auto* xyz = positions.ptr<float>();
            auto* rgb = colors.ptr<float>();
            float* nrm = nullptr;
            int32_t* tracks = nullptr;
            float* par = nullptr;
            std::shared_ptr<std::vector<uint64_t>> ids;
            if (normals) {
                *normals = core::Tensor::empty_unpinned({n, 3});
                nrm = normals->ptr<float>();
            }
            if (track_lengths) {
                *track_lengths = core::Tensor::empty_unpinned({n}, core::DataType::Int32);
                tracks = track_lengths->ptr<int32_t>();
            }
            if (parallax_deg) {
                *parallax_deg = core::Tensor::empty_unpinned({n});
                par = parallax_deg->ptr<float>();
            }
            if (point_ids) {
                ids = std::make_shared<std::vector<uint64_t>>(n);
            }
            for (size_t i = 0; i < n; ++i) {
                for (int axis = 0; axis < 3; ++axis) {
                    xyz[3 * i + axis] = float(points_[i].position[axis]);
                    rgb[3 * i + axis] = points_[i].color[axis];
                    if (nrm)
                        nrm[3 * i + axis] = points_[i].normal[axis];
                }
                if (tracks)
                    tracks[i] = int32_t(points_[i].track_length);
                if (par)
                    par[i] = points_[i].parallax_deg;
                if (ids)
                    (*ids)[i] = points_[i].id;
            }
            if (point_ids)
                *point_ids = std::move(ids);
        }

    private:
        std::vector<MapPoint> points_;
        std::unordered_map<uint64_t, size_t> index_;
    };
} // namespace lfs::slam::rig
