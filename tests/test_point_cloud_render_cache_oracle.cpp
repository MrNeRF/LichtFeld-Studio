/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "core/event_bridge/event_bridge.hpp"
#include "core/point_cloud.hpp"
#include "core/services.hpp"
#include "core/tensor.hpp"
#include "core/tensor_backend.hpp"
#include "operation/undo_history.hpp"
#include "scene/point_cloud_merge.hpp"
#include "scene/scene_manager.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <iomanip>
#include <memory>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

namespace {

    using lfs::core::DataType;
    using lfs::core::Device;
    using lfs::core::NodeId;
    using lfs::core::PointCloud;
    using lfs::core::Tensor;
    using lfs::vis::SceneManager;

    struct CloudSpec {
        std::string name;
        std::vector<float> means;
        std::vector<float> colors;
        DataType color_dtype = DataType::Float32;
        std::uint64_t revision = 1;
        bool visible = true;
        glm::mat4 transform{1.0f};
    };

    struct BoundaryState {
        bool has_point_cloud = false;
        std::vector<float> means;
        std::vector<float> colors;
        std::vector<glm::mat4> transforms;
        std::vector<int> transform_indices;
        std::vector<bool> visibility;
    };

    Tensor make_color_tensor(const CloudSpec& spec) {
        const size_t count = spec.colors.size();
        auto tensor = Tensor::from_vector(spec.colors, {count / 3, size_t{3}}, Device::CPU);
        if (spec.color_dtype == DataType::UInt8) {
            tensor = tensor.to(DataType::UInt8);
        }
        return tensor;
    }

    std::shared_ptr<PointCloud> make_cloud(const CloudSpec& spec) {
        auto cloud = std::make_shared<PointCloud>(
            Tensor::from_vector(spec.means, {spec.means.size() / 3, size_t{3}}, Device::CPU),
            make_color_tensor(spec));
        cloud->render_cache_revision = spec.revision;
        return cloud;
    }

    bool payload_differs(const CloudSpec& a, const CloudSpec& b) {
        return a.means != b.means || a.colors != b.colors ||
               a.color_dtype != b.color_dtype || a.revision != b.revision;
    }

    BoundaryState read_boundary(const lfs::vis::SceneRenderState& state) {
        BoundaryState result;
        result.has_point_cloud = state.point_cloud != nullptr;
        if (!state.point_cloud) {
            return result;
        }

        result.means = state.point_cloud->means.cpu().contiguous().to_vector();
        result.colors = state.point_cloud->colors.cpu().contiguous().to_vector();
        result.transforms = state.point_cloud_model_transforms;
        result.visibility = state.point_cloud_visibility_mask;
        if (state.point_cloud_transform_indices) {
            const auto indices = state.point_cloud_transform_indices->cpu().contiguous().to_vector();
            result.transform_indices.reserve(indices.size());
            for (const float index : indices) {
                result.transform_indices.push_back(static_cast<int>(index));
            }
        }
        return result;
    }

    std::string first_float_difference(
        const char* field,
        const std::vector<float>& expected,
        const std::vector<float>& actual,
        float tolerance = 0.0f) {
        if (expected.size() != actual.size()) {
            std::ostringstream out;
            out << field << " size expected=" << expected.size() << " actual=" << actual.size();
            return out.str();
        }
        for (size_t i = 0; i < expected.size(); ++i) {
            if (!(std::abs(expected[i] - actual[i]) <= tolerance)) {
                std::ostringstream out;
                out << std::setprecision(9) << field << " first differing index=" << i
                    << " expected=" << expected[i] << " actual=" << actual[i];
                return out.str();
            }
        }
        return {};
    }

    template <typename T>
    std::string first_scalar_difference(
        const char* field,
        const std::vector<T>& expected,
        const std::vector<T>& actual) {
        if (expected.size() != actual.size()) {
            std::ostringstream out;
            out << field << " size expected=" << expected.size() << " actual=" << actual.size();
            return out.str();
        }
        for (size_t i = 0; i < expected.size(); ++i) {
            if (expected[i] != actual[i]) {
                std::ostringstream out;
                out << field << " first differing index=" << i
                    << " expected=" << expected[i] << " actual=" << actual[i];
                return out.str();
            }
        }
        return {};
    }

    std::string first_matrix_difference(
        const std::vector<glm::mat4>& expected,
        const std::vector<glm::mat4>& actual) {
        if (expected.size() != actual.size()) {
            std::ostringstream out;
            out << "transforms size expected=" << expected.size() << " actual=" << actual.size();
            return out.str();
        }
        for (size_t matrix = 0; matrix < expected.size(); ++matrix) {
            for (int column = 0; column < 4; ++column) {
                for (int row = 0; row < 4; ++row) {
                    if (expected[matrix][column][row] != actual[matrix][column][row]) {
                        std::ostringstream out;
                        out << std::setprecision(9) << "transforms first differing index="
                            << (matrix * 16 + static_cast<size_t>(column * 4 + row))
                            << " expected=" << expected[matrix][column][row]
                            << " actual=" << actual[matrix][column][row];
                        return out.str();
                    }
                }
            }
        }
        return {};
    }

    std::string compare_boundary(const BoundaryState& expected, const BoundaryState& actual) {
        if (expected.has_point_cloud != actual.has_point_cloud) {
            std::ostringstream out;
            out << "point_cloud presence expected=" << expected.has_point_cloud
                << " actual=" << actual.has_point_cloud;
            return out.str();
        }
        if (!expected.has_point_cloud) {
            return {};
        }
        for (const auto& difference : {
                 first_float_difference("means", expected.means, actual.means),
                 first_float_difference("colors", expected.colors, actual.colors),
                 first_matrix_difference(expected.transforms, actual.transforms),
                 first_scalar_difference("transform_indices", expected.transform_indices, actual.transform_indices),
                 first_scalar_difference("visibility", expected.visibility, actual.visibility),
             }) {
            if (!difference.empty()) {
                return difference;
            }
        }
        return {};
    }

    class RenderCacheScenario {
    public:
        explicit RenderCacheScenario(const std::vector<CloudSpec>& initial) {
            publish_initial(initial);
        }

        void publish(const std::vector<CloudSpec>& next) {
            EXPECT_EQ(next.size(), specs_.size());
            if (next.size() != specs_.size()) {
                return;
            }
            auto& scene = incremental_->getScene();
            for (size_t i = 0; i < next.size(); ++i) {
                auto* node = scene.getNodeById(node_ids_[i]);
                EXPECT_NE(node, nullptr);
                if (!node) {
                    continue;
                }
                if (payload_differs(specs_[i], next[i])) {
                    node->point_cloud = make_cloud(next[i]);
                }
                scene.setNodeVisibility(node_ids_[i], next[i].visible);
                scene.setNodeTransform(node_ids_[i], next[i].transform);
            }
            specs_ = next;
        }

        BoundaryState build_and_compare(const std::string& transition) {
            const std::string difference = compare_current_to_oracle();
            EXPECT_TRUE(difference.empty())
                << "transition=" << transition << ", " << difference;
            return read_boundary(incremental_->buildRenderState());
        }

        std::string compare_current_to_oracle() {
            const BoundaryState actual = read_boundary(incremental_->buildRenderState());

            SceneManager oracle_manager;
            auto& oracle_scene = oracle_manager.getScene();
            for (const auto& spec : specs_) {
                const NodeId id = oracle_scene.addPointCloud(spec.name, make_cloud(spec));
                EXPECT_NE(id, lfs::core::NULL_NODE);
                if (id == lfs::core::NULL_NODE) {
                    continue;
                }
                oracle_scene.setNodeVisibility(id, spec.visible);
                oracle_scene.setNodeTransform(id, spec.transform);
            }
            const BoundaryState expected = read_boundary(oracle_manager.buildRenderState());
            return compare_boundary(expected, actual);
        }

        SceneManager& incremental_manager() { return *incremental_; }

    private:
        void publish_initial(const std::vector<CloudSpec>& initial) {
            incremental_ = std::make_unique<SceneManager>();
            auto& scene = incremental_->getScene();
            for (const auto& spec : initial) {
                const NodeId id = scene.addPointCloud(spec.name, make_cloud(spec));
                EXPECT_NE(id, lfs::core::NULL_NODE);
                if (id == lfs::core::NULL_NODE) {
                    continue;
                }
                node_ids_.push_back(id);
            }
            specs_ = initial;
        }

        std::unique_ptr<SceneManager> incremental_;
        std::vector<NodeId> node_ids_;
        std::vector<CloudSpec> specs_;
    };

    CloudSpec cloud(
        std::string name,
        std::initializer_list<float> means,
        std::initializer_list<float> colors,
        std::uint64_t revision = 1,
        bool visible = true,
        glm::mat4 transform = glm::mat4(1.0f),
        DataType color_dtype = DataType::Float32) {
        return CloudSpec{
            .name = std::move(name),
            .means = means,
            .colors = colors,
            .color_dtype = color_dtype,
            .revision = revision,
            .visible = visible,
            .transform = transform,
        };
    }

    std::vector<float> normalized_colors(const CloudSpec& spec) {
        if (spec.color_dtype != DataType::UInt8) {
            return spec.colors;
        }
        std::vector<float> result;
        result.reserve(spec.colors.size());
        for (const float value : spec.colors) {
            result.push_back(value / 255.0f);
        }
        return result;
    }

    std::string first_color_difference(
        const std::vector<CloudSpec>& specs,
        const BoundaryState& actual) {
        std::vector<float> expected;
        for (const auto& spec : specs) {
            const auto colors = normalized_colors(spec);
            expected.insert(expected.end(), colors.begin(), colors.end());
        }
        // The cache normalizes UInt8 on the GPU by multiplying by 1/255 while this
        // reference divides by 255, which differs by one float32 ULP. A missing
        // normalization is off by a factor of 255, so this margin still catches it.
        constexpr float color_tolerance = 1e-6f;
        return first_float_difference("normalized_colors", expected, actual.colors, color_tolerance);
    }

    class RenderCacheOracleTest : public ::testing::Test {
    protected:
        void SetUp() override {
            lfs::event::EventBridge::instance().clear_all();
            lfs::vis::services().clear();
            lfs::vis::op::undoHistory().clear();
        }

        void TearDown() override {
            lfs::vis::op::undoHistory().clear();
            lfs::vis::services().clear();
            lfs::event::EventBridge::instance().clear_all();
        }
    };

    void visibility_zero_probe() {
        RenderCacheScenario scenario({
            cloud("VisibleA", {1, 2, 3, 4, 5, 6}, {1, 0, 0, 0, 1, 0}),
            cloud("VisibleB", {10, 11, 12, 13, 14, 15}, {0, 0, 1, 0, 1, 1}),
        });
        if (!scenario.compare_current_to_oracle().empty()) {
            std::_Exit(2);
        }
        scenario.publish({
            cloud("VisibleA", {1, 2, 3, 4, 5, 6}, {1, 0, 0, 0, 1, 0}, 1, false),
            cloud("VisibleB", {10, 11, 12, 13, 14, 15}, {0, 0, 1, 0, 1, 1}, 1, false),
        });
        std::_Exit(scenario.compare_current_to_oracle().empty() ? 0 : 3);
    }

} // namespace

TEST_F(RenderCacheOracleTest, AppendPreservesPrefixAndSuffix) {
    RenderCacheScenario scenario({
        cloud("A", {1, 2, 3, 4, 5, 6}, {1, 0, 0, 0, 1, 0}),
        cloud("B", {10, 11, 12, 13, 14, 15}, {0, 0, 1, 0, 1, 1}),
    });
    scenario.build_and_compare("initial");

    scenario.publish({
        cloud("A", {1, 2, 3, 4, 5, 6}, {1, 0, 0, 0, 1, 0}),
        cloud("B", {10, 11, 12, 13, 14, 15, 16, 17, 18}, {0, 0, 1, 0, 1, 1, 1, 1, 0}, 2),
    });
    scenario.build_and_compare("capacity warmup B append");

    scenario.publish({
        cloud("A", {1, 2, 3, 4, 5, 6}, {1, 0, 0, 0, 1, 0}),
        cloud("B", {10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21}, {0, 0, 1, 0, 1, 1, 1, 1, 0, 0, 1, 0}, 3),
    });
    scenario.build_and_compare("append B within retained capacity");
}

TEST_F(RenderCacheOracleTest, ResetPlusGrowthReplacesCorrectedPrefix) {
    RenderCacheScenario scenario({
        cloud("A", {1, 2, 3, 4, 5, 6}, {1, 0, 0, 0, 1, 0}),
        cloud("B", {10, 11, 12, 13, 14, 15}, {0, 0, 1, 0, 1, 1}),
    });
    scenario.build_and_compare("initial");
    scenario.publish({
        cloud("A", {1, 2, 3, 4, 5, 6}, {1, 0, 0, 0, 1, 0}),
        cloud("B", {10, 11, 12, 13, 14, 15, 16, 17, 18}, {0, 0, 1, 0, 1, 1, 1, 1, 0}, 2),
    });
    scenario.build_and_compare("capacity warmup B append");

    scenario.publish({
        cloud("A", {101, 102, 103, 104, 105, 106, 107, 108, 109}, {0.1f, 0.2f, 0.3f, 0.4f, 0.5f, 0.6f, 0.7f, 0.8f, 0.9f}, 2),
        cloud("B", {10, 11, 12, 13, 14, 15, 16, 17, 18}, {0, 0, 1, 0, 1, 1, 1, 1, 0}, 2),
    });
    scenario.build_and_compare("reset plus growth A");
}

TEST_F(RenderCacheOracleTest, CapacityGrowthRelocatesLaterNode) {
    RenderCacheScenario scenario({
        cloud("Growing", {1, 2, 3, 4, 5, 6}, {1, 0, 0, 0, 1, 0}),
        cloud("Suffix", {10, 11, 12, 13, 14, 15}, {0, 0, 1, 0, 1, 1}),
    });
    scenario.build_and_compare("initial");
    scenario.publish({
        cloud("Growing", {1, 2, 3, 4, 5, 6, 7, 8, 9}, {1, 0, 0, 0, 1, 0, 1, 1, 0}, 2),
        cloud("Suffix", {10, 11, 12, 13, 14, 15}, {0, 0, 1, 0, 1, 1}),
    });
    scenario.build_and_compare("capacity growth before suffix");
}

TEST_F(RenderCacheOracleTest, ShrinkRelocatesSuffix) {
    RenderCacheScenario scenario({
        cloud("Shrinking", {1, 2, 3, 4, 5, 6, 7, 8, 9}, {1, 0, 0, 0, 1, 0, 1, 1, 0}),
        cloud("Suffix", {10, 11, 12, 13, 14, 15}, {0, 0, 1, 0, 1, 1}),
    });
    scenario.build_and_compare("initial");
    scenario.publish({
        cloud("Shrinking", {101, 102, 103}, {0.1f, 0.2f, 0.3f}, 2),
        cloud("Suffix", {10, 11, 12, 13, 14, 15}, {0, 0, 1, 0, 1, 1}),
    });
    scenario.build_and_compare("shrink first node");
}

TEST_F(RenderCacheOracleTest, VisibilityToOneUpdatesBoundaryMask) {
    RenderCacheScenario scenario({
        cloud("VisibleA", {1, 2, 3, 4, 5, 6}, {1, 0, 0, 0, 1, 0}),
        cloud("VisibleB", {10, 11, 12, 13, 14, 15}, {0, 0, 1, 0, 1, 1}),
        cloud("VisibleC", {20, 21, 22}, {1, 1, 0}, 1, true, glm::mat4(1.0f)),
    });
    scenario.build_and_compare("initial all visible");
    scenario.publish({
        cloud("VisibleA", {1, 2, 3, 4, 5, 6}, {1, 0, 0, 0, 1, 0}),
        cloud("VisibleB", {10, 11, 12, 13, 14, 15}, {0, 0, 1, 0, 1, 1}, 1, false),
        cloud("VisibleC", {20, 21, 22}, {1, 1, 0}, 1, false),
    });
    scenario.build_and_compare("visibility to one");
}

TEST_F(RenderCacheOracleTest, VisibilityToZeroDoesNotCrashAndMatchesEmptyRebuild) {
    GTEST_FLAG_SET(death_test_style, "threadsafe");
    EXPECT_EXIT(
        visibility_zero_probe(),
        testing::ExitedWithCode(0),
        ".*");
}

TEST_F(RenderCacheOracleTest, DeferredDensePublicationDoesNotLoseSparseCorrection) {
    RenderCacheScenario scenario({
        cloud("Camera Tracking Sparse", {1, 2, 3, 4, 5, 6}, {1, 0, 0, 0, 1, 0}),
        cloud("Camera Tracking Dense", {10, 11, 12, 13, 14, 15}, {0, 0, 1, 0, 1, 1}),
    });
    scenario.build_and_compare("initial sparse and dense");

    scenario.publish({
        cloud("Camera Tracking Sparse", {101, 102, 103, 104, 105, 106, 107, 108, 109}, {0.1f, 0.2f, 0.3f, 0.4f, 0.5f, 0.6f, 0.7f, 0.8f, 0.9f}, 2),
        cloud("Camera Tracking Dense", {10, 11, 12, 13, 14, 15}, {0, 0, 1, 0, 1, 1}, 1),
    });
    scenario.build_and_compare("sparse corrected while dense publication is deferred");

    scenario.publish({
        cloud("Camera Tracking Sparse", {101, 102, 103, 104, 105, 106, 107, 108, 109}, {0.1f, 0.2f, 0.3f, 0.4f, 0.5f, 0.6f, 0.7f, 0.8f, 0.9f}, 2),
        cloud("Camera Tracking Dense", {110, 111, 112, 113, 114, 115, 116, 117, 118}, {0.2f, 0.3f, 0.4f, 0.5f, 0.6f, 0.7f, 0.8f, 0.9f, 1.0f}, 2),
    });
    scenario.build_and_compare("deferred dense correction arrives");
}

TEST_F(RenderCacheOracleTest, TwoIndependentTrackingSessionsGrowAndCorrect) {
    RenderCacheScenario scenario({
        cloud("Camera Tracking Sparse", {1, 2, 3, 4, 5, 6}, {1, 0, 0, 0, 1, 0}),
        cloud("Camera Tracking Dense", {10, 11, 12, 13, 14, 15}, {0, 0, 1, 0, 1, 1}),
        cloud("Camera Tracking 2 Sparse", {21, 22, 23, 24, 25, 26}, {1, 1, 0, 0, 1, 1}),
        cloud("Camera Tracking 2 Dense", {30, 31, 32, 33, 34, 35}, {1, 0, 1, 0, 1, 0}),
    });
    scenario.build_and_compare("initial two sessions sparse and dense");
    scenario.publish({
        cloud("Camera Tracking Sparse", {101, 102, 103, 104, 105, 106, 107, 108, 109}, {0.1f, 0.2f, 0.3f, 0.4f, 0.5f, 0.6f, 0.7f, 0.8f, 0.9f}, 2),
        cloud("Camera Tracking Dense", {110, 111, 112, 113, 114, 115, 116, 117, 118}, {0.2f, 0.3f, 0.4f, 0.5f, 0.6f, 0.7f, 0.8f, 0.9f, 1.0f}, 2),
        cloud("Camera Tracking 2 Sparse", {121, 122, 123, 124, 125, 126, 127, 128, 129}, {0.3f, 0.4f, 0.5f, 0.6f, 0.7f, 0.8f, 0.9f, 1.0f, 0.1f}, 2),
        cloud("Camera Tracking 2 Dense", {130, 131, 132, 133, 134, 135, 136, 137, 138}, {0.4f, 0.5f, 0.6f, 0.7f, 0.8f, 0.9f, 1.0f, 0.1f, 0.2f}, 2),
    });
    scenario.build_and_compare("both sessions corrected and growing");
}

TEST_F(RenderCacheOracleTest, UInt8ColorsStayNormalizedAtMergedBoundary) {
    const std::vector<CloudSpec> specs{
        cloud("ByteColors", {1, 2, 3, 4, 5, 6}, {0, 128, 255, 64, 192, 32}, 1, true, glm::mat4(1.0f), DataType::UInt8),
        cloud("FloatColors", {10, 11, 12}, {0.1f, 0.2f, 0.3f}),
    };
    RenderCacheScenario scenario(specs);
    const BoundaryState actual = scenario.build_and_compare("UInt8 initial merge");
    const std::string difference = first_color_difference(specs, actual);
    EXPECT_TRUE(difference.empty()) << "transition=UInt8 initial merge, " << difference;
}

TEST_F(RenderCacheOracleTest, AllUInt8MergedCloudsKeepUInt8StorageAndPartialDirtyTail) {
    if (!lfs::core::gpu_backend_available(lfs::core::default_gpu_backend()))
        GTEST_SKIP() << "Selected GPU backend unavailable";
    // 1. All-UInt8 merged clouds keep compact UInt8 colors_storage (avoids 4x Float32 bloat on 14M+ LAS).
    SceneManager u8_mgr;
    auto& u8_scene = u8_mgr.getScene();
    auto c1 = std::make_shared<PointCloud>(
        Tensor::zeros({16, 3}, Device::CUDA, DataType::Float32),
        Tensor::full({16, 3}, 128.0f, Device::CUDA, DataType::UInt8));
    auto c2 = std::make_shared<PointCloud>(
        Tensor::ones({8, 3}, Device::CUDA, DataType::Float32),
        Tensor::full({8, 3}, 200.0f, Device::CUDA, DataType::UInt8));
    c1->render_cache_revision = 1;
    c2->render_cache_revision = 1;
    u8_scene.addPointCloud("Preview", c1);
    u8_scene.addPointCloud("Path", c2);
    const auto u8_state = u8_mgr.buildRenderState();
    ASSERT_NE(u8_state.point_cloud, nullptr);
    EXPECT_EQ(u8_state.point_cloud->colors.dtype(), DataType::UInt8);
    EXPECT_EQ(u8_state.point_cloud->size(), 24);

    // 2. Streaming append & in-place wavefront tick emit partial dirty_ranges < total points.
    SceneManager stream_mgr;
    auto& s_scene = stream_mgr.getScene();
    auto pts_storage = Tensor::zeros({512, 3}, Device::CUDA, DataType::Float32);
    auto col_storage = Tensor::ones({512, 3}, Device::CUDA, DataType::Float32);
    auto make_view = [](const Tensor& storage, size_t n) {
        // Memory adopted by address is CUDA memory; the other backends view the storage itself.
        if (lfs::core::gpu_backend_of(storage) != lfs::core::GpuBackend::CUDA)
            return storage.slice(0, 0, n);
        auto owner = std::make_shared<Tensor>(storage);
        void* const ptr = owner->data_ptr();
        return Tensor::from_external_owner(ptr, {n, 3}, storage.device(), storage.dtype(),
                                           std::move(owner), storage.shape()[0], storage.stream(),
                                           "slam.display_points");
    };

    auto sparse = std::make_shared<PointCloud>(
        Tensor::zeros({4, 3}, Device::CUDA, DataType::Float32),
        Tensor::ones({4, 3}, Device::CUDA, DataType::Float32));
    sparse->render_cache_revision = 1;
    auto dense = std::make_shared<PointCloud>(make_view(pts_storage, 100), make_view(col_storage, 100));
    dense->recordRenderDirtyRange(1, 0);
    s_scene.addPointCloud("Sparse", sparse);
    const NodeId dense_id = s_scene.addPointCloud("Dense", dense);
    ASSERT_NE(dense_id, lfs::core::NULL_NODE);

    (void)stream_mgr.buildRenderState();

    // Warmup append (100 -> 150) doubles cache capacity cleanly.
    dense->means = make_view(pts_storage, 150);
    dense->colors = make_view(col_storage, 150);
    dense->recordRenderDirtyRange(2, 100);
    (void)stream_mgr.buildRenderState();

    // Append within doubled capacity (150 -> 180) must emit partial dirty tail of 30 points!
    dense->means = make_view(pts_storage, 180);
    dense->colors = make_view(col_storage, 180);
    dense->recordRenderDirtyRange(3, 150);
    const auto r_append = stream_mgr.buildRenderState();
    ASSERT_NE(r_append.point_cloud, nullptr);
    EXPECT_FALSE(r_append.point_cloud_force_full_upload);
    ASSERT_EQ(r_append.point_cloud_dirty_ranges.size(), 1u);
    EXPECT_EQ(r_append.point_cloud_dirty_ranges[0], (std::pair<size_t, size_t>{4u + 150u, 30u}));

    // In-place wavefront tick on last 20 points must emit partial dirty tail of 20 points!
    dense->recordRenderDirtyRange(4, 160);
    const auto r_wave = stream_mgr.buildRenderState();
    ASSERT_NE(r_wave.point_cloud, nullptr);
    EXPECT_FALSE(r_wave.point_cloud_force_full_upload);
    ASSERT_EQ(r_wave.point_cloud_dirty_ranges.size(), 1u);
    EXPECT_EQ(r_wave.point_cloud_dirty_ranges[0], (std::pair<size_t, size_t>{4u + 160u, 20u}));

    // Full color-mode recolor (dirty_begin = 0) must set force_full_upload when covering the cloud!
    sparse->recordRenderDirtyRange(2, 0);
    dense->recordRenderDirtyRange(5, 0);
    const auto r_recolor = stream_mgr.buildRenderState();
    ASSERT_NE(r_recolor.point_cloud, nullptr);
    EXPECT_TRUE(r_recolor.point_cloud_force_full_upload);
}
