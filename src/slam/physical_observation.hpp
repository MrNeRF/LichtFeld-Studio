/* SPDX-License-Identifier: GPL-3.0-or-later */
#pragma once

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <span>
#include <stdexcept>
#include <unordered_map>
#include <vector>

namespace lfs::slam {

    struct PhysicalObservationPixel {
        uint32_t endpoint = 0, sensor = 0;
        double x = 0, y = 0;
    };

    // Call on the complete immutable frame observations, before selecting live
    // landmarks. Orientation descriptors at the exact same sensor pixel share the
    // minimum original endpoint. Pose changes and landmark retirement therefore
    // cannot move the observation into a different validation group. Nearby pixels
    // are deliberately not merged, and sensors are separate even at equal pixels.
    inline std::vector<uint32_t> physicalObservationGroups(std::span<const PhysicalObservationPixel> pixels) {
        struct Key {
            uint64_t x, y;
            uint32_t sensor;
            bool operator==(const Key&) const = default;
        };
        struct Hash {
            size_t operator()(const Key& key) const {
                auto mix = [](uint64_t v) {
                    v = (v ^ (v >> 30)) * 0xbf58476d1ce4e5b9ULL;
                    v = (v ^ (v >> 27)) * 0x94d049bb133111ebULL;
                    return v ^ (v >> 31);
                };
                return mix(key.x) ^ mix(key.y + key.sensor);
            }
        };
        const auto key = [](const PhysicalObservationPixel& p) {
            if (!std::isfinite(p.x) || !std::isfinite(p.y) || p.endpoint == UINT32_MAX)
                throw std::invalid_argument("Invalid physical observation pixel");
            return Key{std::bit_cast<uint64_t>(p.x == 0 ? 0. : p.x),
                       std::bit_cast<uint64_t>(p.y == 0 ? 0. : p.y), p.sensor};
        };
        std::unordered_map<Key, uint32_t, Hash> representatives;
        representatives.reserve(pixels.size());
        for (const auto& p : pixels) {
            const auto [it, inserted] = representatives.emplace(key(p), p.endpoint);
            if (!inserted)
                it->second = std::min(it->second, p.endpoint);
        }
        std::vector<uint32_t> result;
        result.reserve(pixels.size());
        for (const auto& p : pixels)
            result.push_back(representatives.at(key(p)));
        return result;
    }

} // namespace lfs::slam
