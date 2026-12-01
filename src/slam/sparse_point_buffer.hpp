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

        // Flat renderer tensors are immutable once published. Pack once after
        // the complete delta batch, leaving retained snapshots untouched.
        void publish(core::Tensor& positions, core::Tensor& colors) const {
            if (points_.empty()) {
                positions = {};
                colors = {};
                return;
            }
            positions = core::Tensor::empty({points_.size(), 3}, core::Device::CPU);
            colors = core::Tensor::empty({points_.size(), 3}, core::Device::CPU);
            assert(positions.ndim() == 2 && positions.shape()[1] == 3);
            assert(colors.shape() == positions.shape());
            auto* xyz = positions.ptr<float>();
            auto* rgb = colors.ptr<float>();
            for (size_t i = 0; i < points_.size(); ++i)
                for (int axis = 0; axis < 3; ++axis) {
                    xyz[3 * i + axis] = float(points_[i].position[axis]);
                    rgb[3 * i + axis] = points_[i].color[axis];
                }
        }

    private:
        std::vector<MapPoint> points_;
        std::unordered_map<uint64_t, size_t> index_;
    };
} // namespace lfs::slam::rig
