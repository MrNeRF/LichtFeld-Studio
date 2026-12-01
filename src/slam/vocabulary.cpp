/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */
#include "vocabulary.hpp"
#include "tensor_sift.hpp"
#include "video.hpp"
#include <core/native_fs.hpp>
#include <fstream>
#include <iostream>
#include <nlohmann/json.hpp>
#include <stdexcept>

namespace lfs::slam {
    void probeFeatureOrdering(const std::filesystem::path& video, const std::filesystem::path& output,
                              size_t frames, size_t repetitions) {
        VideoOptions options;
        options.decoder = VideoDecoder::Software;
        options.retain_cpu_preview = false;
        Video source(video, 1920, {}, options);
        TensorSift sift;
        nlohmann::json result = nlohmann::json::array();
        VideoFrame frame;
        double next = 0;
        for (size_t i = 0; i < frames && source.next(frame, next); ++i) {
            next = frame.timestamp + 1.0 / 30.0 - 0.001;
            for (size_t repeat = 0; repeat < repetitions; ++repeat) {
                std::vector<Keypoint> keypoints;
                DescriptorMatrix descriptors;
                SiftFingerprint fingerprint;
                fingerprint.compute_hashes = true;
                sift.extract(frame.rgb, keypoints, descriptors, false, &fingerprint);
                nlohmann::json row = {{"frame", i + 1},
                                      {"timestamp", frame.timestamp},
                                      {"repeat", repeat},
                                      {"features", fingerprint.features},
                                      {"sequence_hash", fingerprint.sequence},
                                      {"canonical_hash", fingerprint.canonical}};
                result.push_back(row);
                std::cout << row.dump() << '\n';
            }
        }
        std::ofstream file(lfs::core::native_fs::native_path(output));
        file << result.dump(2) << '\n';
        if (!file)
            throw std::runtime_error("Cannot write feature fingerprint report");
    }

    void trainVocabulary(const std::filesystem::path& /*video*/, const std::filesystem::path& /*output*/,
                         int /*width*/, unsigned /*samples*/, std::stop_token /*stop*/) {
        throw std::runtime_error(
            "LichtFeld native SLAM uses vocabulary-free multi-bucket VLAD place recognition; no external vocabulary file is needed.");
    }
} // namespace lfs::slam
