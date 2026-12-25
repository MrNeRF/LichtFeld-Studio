/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */
#pragma once
#include <map>
#include <slam/session.hpp>

namespace lfs::slam {
    // Sensor directions remain camera-local. Every estimate uses current corrected poses.
    class GravityEstimator {
    public:
        std::map<double, glm::dvec3> down_camera;
        std::string source = "No usable gravity source";
        template <typename Poses>
        GravityAlignment estimate(const Poses& poses) const {
            std::vector<glm::dvec3> directions;
            for (const auto& pose : poses) {
                auto after = down_camera.lower_bound(pose.timestamp);
                if (after == down_camera.end())
                    continue;
                glm::dvec3 down;
                if (after->first == pose.timestamp)
                    down = after->second;
                else {
                    if (after == down_camera.begin())
                        continue;
                    const auto before = std::prev(after);
                    const double t = (pose.timestamp - before->first) / (after->first - before->first);
                    down = glm::mix(before->second, after->second, t);
                }
                directions.push_back(pose.rotation * down);
            }
            auto result = estimateGravity(directions);
            result.status += "; " + source;
            return result;
        }
    };
} // namespace lfs::slam
