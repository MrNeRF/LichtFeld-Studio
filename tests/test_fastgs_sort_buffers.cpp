/* SPDX-FileCopyrightText: 2025 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * FastGS sort storage is exact per-frame arena storage.
 */

#include "core/camera.hpp"
#include "core/cuda/memory_arena.hpp"
#include "core/splat_data.hpp"
#include "core/tensor.hpp"
#include "diagnostics/vram_profiler.hpp"
#include "io/formats/colmap.hpp"
#include "training/rasterization/fast_rasterizer.hpp"
#include "training/rasterization/fastgs/rasterization/include/forward.h"
#include "training/rasterization/fastgs/rasterization/include/rasterization_api.h"

#include <algorithm>
#include <atomic>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <cuda_runtime.h>
#include <gtest/gtest.h>
#include <limits>
#include <thread>
#include <vector>

using namespace lfs::training;
using namespace lfs::core;

TEST(FastGSSortKeyTest, PreservesFullPositiveFloatDepthPrecision) {
    using InstanceKey = std::uint64_t;
    ASSERT_EQ(sizeof(InstanceKey), sizeof(std::uint64_t));

    const float near_depth = 1.0f;
    const float far_depth = std::nextafter(near_depth, 2.0f);
    const std::uint32_t near_bits = std::bit_cast<std::uint32_t>(near_depth);
    const std::uint32_t far_bits = std::bit_cast<std::uint32_t>(far_depth);
    ASSERT_LT(near_bits, far_bits);

    const InstanceKey near_key = (InstanceKey{7} << 32) | near_bits;
    const InstanceKey far_key = (InstanceKey{7} << 32) | far_bits;
    const InstanceKey next_tile_key = (InstanceKey{8} << 32) | near_bits;
    EXPECT_LT(near_key, far_key);
    EXPECT_LT(far_key, next_tile_key);
}

namespace {

    Camera make_camera(int w, int h) {
        std::vector<float> R_data = {1, 0, 0, 0, 1, 0, 0, 0, 1};
        std::vector<float> T_data = {0, 0, 4};
        auto R = Tensor::from_blob(R_data.data(), {3, 3}, Device::CPU, DataType::Float32).to(Device::CUDA);
        auto T = Tensor::from_blob(T_data.data(), {3}, Device::CPU, DataType::Float32).to(Device::CUDA);
        return Camera(R, T, /*fx=*/100.f, /*fy=*/100.f, /*cx=*/w * 0.5f, /*cy=*/h * 0.5f,
                      Tensor(), Tensor(), CameraModelType::PINHOLE, "test", "",
                      std::filesystem::path{}, w, h, 0);
    }

    std::unique_ptr<SplatData> make_splat(int n) {
        auto means = Tensor::zeros({static_cast<size_t>(n), 3}, Device::CUDA);
        // Place a few gaussians in front of the camera so n_instances > 0.
        if (n > 0) {
            auto cpu = means.to(Device::CPU);
            float* p = cpu.ptr<float>();
            for (int i = 0; i < n; ++i) {
                p[i * 3 + 0] = (i % 5) * 0.3f - 0.6f;
                p[i * 3 + 1] = (i / 5) * 0.3f - 0.6f;
                p[i * 3 + 2] = 0.0f;
            }
            means = cpu.to(Device::CUDA);
        }
        auto sh0 = Tensor::full({static_cast<size_t>(n), 1, 3}, 0.5f, Device::CUDA);
        auto shN = Tensor::zeros({static_cast<size_t>(n), 0, 3}, Device::CUDA);
        auto scaling = Tensor::full({static_cast<size_t>(n), 3}, -2.0f, Device::CUDA);
        std::vector<float> rot(static_cast<size_t>(n) * 4, 0.f);
        for (int i = 0; i < n; ++i) {
            rot[static_cast<size_t>(i) * 4] = 1.f; // identity quat
        }
        auto rotation = Tensor::from_blob(rot.data(), {static_cast<size_t>(n), 4}, Device::CPU, DataType::Float32)
                            .to(Device::CUDA);
        auto opacity = Tensor::full({static_cast<size_t>(n)}, 2.0f, Device::CUDA);
        return std::make_unique<SplatData>(0, means, sh0, shN, scaling, rotation, opacity, 1.0f);
    }

    void cleanup_arena() {
        GlobalArenaManager::instance().get_arena().full_reset();
    }

} // namespace

class FastGSSortBufferTest : public ::testing::Test {
protected:
    void SetUp() override {
        bg_ = Tensor::zeros({3}, Device::CUDA);
        camera_ = std::make_unique<Camera>(make_camera(64, 64));
        splat_ = make_splat(32);
    }

    void TearDown() override {
        splat_.reset();
        camera_.reset();
        release_fastgs_sort_workspace_buffers();
        cleanup_arena();
    }

    Tensor bg_;
    std::unique_ptr<Camera> camera_;
    std::unique_ptr<SplatData> splat_;
};

TEST_F(FastGSSortBufferTest, StableTileSortMatchesFullDepthKeysAndOriginalIds) {
    struct RestoreMode {
        int mode = fast_lfs::rasterization::sort_mode_for_testing();
        ~RestoreMode() { fast_lfs::rasterization::set_sort_mode_for_testing(mode); }
    } restore;
    camera_ = std::make_unique<Camera>(make_camera(65, 63));
    splat_ = make_splat(259);
    auto means = splat_->means().to(Device::CPU);
    for (size_t i = 0; i < splat_->size(); ++i) {
        means.ptr<float>()[3 * i] = i % 7 == 0 ? 100.0f : (static_cast<int>(i % 11) - 5) * 0.08f;
        means.ptr<float>()[3 * i + 1] = (static_cast<int>((i / 11) % 9) - 4) * 0.08f;
        means.ptr<float>()[3 * i + 2] = i % 3 == 0 ? std::nextafter(4.0f, 5.0f) - 4.0f : (i % 3 == 1 ? 0.0f : 0.5f);
    }
    splat_->means().copy_from(means);
    struct Snapshot {
        Tensor image, alpha, depth;
        std::vector<uint> ids, last;
        std::vector<uint2> ranges;
        int visible;
    } snapshots[2];
    for (int mode = 0; mode < 2; ++mode) {
        fast_lfs::rasterization::set_sort_mode_for_testing(mode);
        auto result = fast_rasterize_forward(*camera_, *splat_, bg_, 0, 0, 0, 0, false, {}, false, true);
        ASSERT_TRUE(result) << lfs::format_for_developer(result.error());
        auto& raw = result->second.forward_ctx;
        auto& snapshot = snapshots[mode];
        const auto view = fast_lfs::rasterization::forward_capture_view(raw, 65, 63);
        snapshot.visible = raw.n_visible;
        snapshot.ids.resize(raw.n_instances);
        snapshot.last.resize(65 * 63);
        snapshot.ranges.resize(5 * 4);
        ASSERT_GT(raw.n_visible, 0);
        EXPECT_LT(raw.n_visible, 259);
        EXPECT_EQ(raw.tile_sort_key_bytes, mode == 0 ? 8u : 2u);
        EXPECT_EQ(raw.visible_sort_scratch_size == 0, mode == 0);
        ASSERT_EQ(cudaMemcpyAsync(snapshot.ids.data(), raw.sorted_primitive_indices,
                                  snapshot.ids.size() * sizeof(uint), cudaMemcpyDeviceToHost, raw.stream),
                  cudaSuccess);
        ASSERT_EQ(cudaMemcpyAsync(snapshot.last.data(), view.last_contributors,
                                  snapshot.last.size() * sizeof(uint), cudaMemcpyDeviceToHost, raw.stream),
                  cudaSuccess);
        ASSERT_EQ(cudaMemcpyAsync(snapshot.ranges.data(), view.tile_ranges,
                                  snapshot.ranges.size() * sizeof(uint2), cudaMemcpyDeviceToHost, raw.stream),
                  cudaSuccess);
        ASSERT_EQ(cudaStreamSynchronize(raw.stream), cudaSuccess);
        snapshot.image = result->first.image.to(Device::CPU).contiguous();
        snapshot.alpha = result->first.alpha.to(Device::CPU).contiguous();
        snapshot.depth = result->first.depth.to(Device::CPU).contiguous();
    }
    EXPECT_EQ(snapshots[0].visible, snapshots[1].visible);
    EXPECT_EQ(snapshots[0].ids, snapshots[1].ids);
    EXPECT_EQ(snapshots[0].last, snapshots[1].last);
    EXPECT_EQ(std::memcmp(snapshots[0].ranges.data(), snapshots[1].ranges.data(), snapshots[0].ranges.size() * sizeof(uint2)), 0);
    for (const auto pair : {std::pair{&snapshots[0].image, &snapshots[1].image},
                            std::pair{&snapshots[0].alpha, &snapshots[1].alpha},
                            std::pair{&snapshots[0].depth, &snapshots[1].depth}}) {
        ASSERT_EQ(pair.first->numel(), pair.second->numel());
        EXPECT_EQ(std::memcmp(pair.first->data_ptr(), pair.second->data_ptr(), pair.first->numel() * sizeof(float)), 0);
    }
}

TEST_F(FastGSSortBufferTest, SortWorkspaceIsExactAndArenaOwned) {
    using fast_lfs::rasterization::sort_workspace_allocated_bytes;
    using fast_lfs::rasterization::sort_workspace_required_bytes;

    auto warm = fast_rasterize_forward(*camera_, *splat_, bg_, 0, 0, 0, 0, false);
    ASSERT_TRUE(warm.has_value()) << lfs::format_for_developer(warm.error());
    ASSERT_GT(warm->second.forward_ctx.n_instances, 0)
        << "fixture must produce visible instances so the sort path runs";
    const auto sort_bytes = warm->second.forward_ctx.per_instance_sort_total_size;
    ASSERT_GT(sort_bytes, 0u);
    EXPECT_EQ(sort_workspace_required_bytes(), 0u);
    EXPECT_EQ(sort_workspace_allocated_bytes(), 0u);

    const auto frame_buffers = GlobalArenaManager::instance().get_arena().get_frame_buffers(
        warm->second.forward_ctx.frame_id);
    EXPECT_TRUE(std::any_of(frame_buffers.begin(), frame_buffers.end(),
                            [sort_bytes](const auto& buffer) {
                                return buffer.size >= sort_bytes;
                            }))
        << "FastGS sort storage must be recorded in the arena frame";
    warm->second.release_forward_context();
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
}

TEST_F(FastGSSortBufferTest, ExactPathMatchesRepeatedPathPixels) {
    Tensor image_sync;
    {
        auto r = fast_rasterize_forward(*camera_, *splat_, bg_, 0, 0, 0, 0, false);
        ASSERT_TRUE(r.has_value()) << lfs::format_for_developer(r.error());
        image_sync = r->first.image.to(Device::CPU).contiguous();
        r->second.release_forward_context();
    }
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

    Tensor image_async;
    {
        auto r = fast_rasterize_forward(*camera_, *splat_, bg_, 0, 0, 0, 0, false);
        ASSERT_TRUE(r.has_value()) << lfs::format_for_developer(r.error());
        image_async = r->first.image.to(Device::CPU).contiguous();
        r->second.release_forward_context();
    }

    ASSERT_EQ(image_sync.numel(), image_async.numel());
    const float* a = image_sync.ptr<float>();
    const float* b = image_async.ptr<float>();
    for (size_t i = 0; i < image_sync.numel(); ++i) {
        ASSERT_EQ(a[i], b[i]) << "pixel mismatch at i=" << i
                              << " sync=" << a[i] << " async=" << b[i];
    }
}

TEST(FastGSSortKeyTest, DuplicatedRealSplatsKeepOrderAcrossArenaReallocation) {
    const auto sparse_path = std::filesystem::path(TEST_DATA_DIR) / "bicycle" / "sparse" / "0";
    if (!std::filesystem::exists(sparse_path)) {
        GTEST_SKIP() << "Requires the public bicycle COLMAP dataset at " << sparse_path;
    }

    struct ArenaCleanup {
        ~ArenaCleanup() { cleanup_arena(); }
    } cleanup;
    auto points = lfs::io::read_colmap_point3D_binary_records(sparse_path / "points3D.bin");
    ASSERT_TRUE(points.has_value());
    auto cameras = lfs::io::read_colmap_cameras_only(sparse_path, 4.0f);
    ASSERT_TRUE(cameras.has_value());
    auto& views = std::get<0>(*cameras);
    ASSERT_FALSE(views.empty());
    auto& camera = *views.front();
    const auto transform = camera.world_view_transform().to(Device::CPU).contiguous();
    ASSERT_EQ(transform.ndim(), 3u);
    ASSERT_EQ(transform.shape()[0], 1u);
    ASSERT_EQ(transform.shape()[1], 4u);
    ASSERT_EQ(transform.shape()[2], 4u);
    const auto* view = transform.ptr<float>();
    const auto [fx, fy, cx, cy] = camera.get_intrinsics();
    const lfs::io::Point3DData* source = nullptr;
    float source_depth = 0.0f;
    float nearest_center = std::numeric_limits<float>::infinity();
    for (const auto& point : points->value) {
        float position[3];
        for (int row = 0; row < 3; ++row)
            position[row] = view[4 * row] * point.xyz[0] + view[4 * row + 1] * point.xyz[1] +
                            view[4 * row + 2] * point.xyz[2] + view[4 * row + 3];
        if (position[2] <= 0.2f)
            continue;
        const float dx = fx * position[0] / position[2] + cx - camera.image_width() * 0.5f;
        const float dy = fy * position[1] / position[2] + cy - camera.image_height() * 0.5f;
        const float distance = dx * dx + dy * dy;
        if (distance < nearest_center) {
            nearest_center = distance;
            source = &point;
            source_depth = position[2];
        }
    }
    ASSERT_NE(source, nullptr);
    ASSERT_LT(nearest_center, 16.0f * 16.0f);
    RecordProperty("source_point_id", std::to_string(source->point3D_id));
    const float log_scale = std::log(source_depth * 64.0f / std::min(fx, fy));
    auto bg = Tensor::zeros({3}, Device::CUDA);
    constexpr size_t count = 1025;
    auto means = Tensor::empty({count, 3}, Device::CPU);
    auto colors = Tensor::zeros({count, 1, 3}, Device::CPU);
    auto rotations = Tensor::zeros({count, 4}, Device::CPU);
    for (size_t i = 0; i < count; ++i) {
        for (int axis = 0; axis < 3; ++axis)
            means.ptr<float>()[3 * i + axis] = static_cast<float>(source->xyz[axis]);
        colors.ptr<float>()[3 * i] = i % 2 == 0 ? 1.0f : -1.0f;
        colors.ptr<float>()[3 * i + 2] = i % 2 == 0 ? -1.0f : 1.0f;
        rotations.ptr<float>()[4 * i] = 1.0f;
    }
    SplatData duplicated(0,
                         means.to(Device::CUDA),
                         colors.to(Device::CUDA),
                         Tensor::zeros({count, size_t{0}, size_t{3}}, Device::CUDA),
                         Tensor::full({count, 3}, log_scale, Device::CUDA),
                         rotations.to(Device::CUDA),
                         Tensor::full({count}, 2.0f, Device::CUDA),
                         1.0f);

    Tensor reference;
    for (int repeat = 0; repeat < 8; ++repeat) {
        SCOPED_TRACE(repeat);
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        if (repeat % 2 == 0)
            cleanup_arena();
        auto result = fast_rasterize_forward(camera, duplicated, bg, 0, 0, 0, 0, false);
        ASSERT_TRUE(result.has_value()) << lfs::format_for_developer(result.error());
        const auto& ctx = result->second.forward_ctx;
        ASSERT_EQ(ctx.n_visible, count);
        ASSERT_GT(ctx.n_instances, count * 128);
        ASSERT_EQ(ctx.n_instances % count, 0u);
        RecordProperty("tiles_per_splat", std::to_string(ctx.n_instances / count));
        std::vector<uint32_t> indices(ctx.n_instances);
        ASSERT_EQ(cudaStreamSynchronize(ctx.stream), cudaSuccess);
        ASSERT_EQ(cudaMemcpy(indices.data(), ctx.sorted_primitive_indices,
                             indices.size() * sizeof(uint32_t), cudaMemcpyDeviceToHost),
                  cudaSuccess);
        size_t wrong_indices = 0;
        for (size_t i = 0; i < indices.size(); ++i)
            wrong_indices += indices[i] != i % count;
        EXPECT_EQ(wrong_indices, 0u) << "Equal-depth instances must retain primitive-index order in every tile";
        auto image = result->first.image.to(Device::CPU).contiguous();
        ASSERT_EQ(image.ndim(), 3u);
        ASSERT_EQ(image.shape()[0], 3u);
        if (repeat == 0) {
            reference = image.clone();
        } else {
            ASSERT_EQ(image.shape(), reference.shape());
            EXPECT_EQ(std::memcmp(image.ptr<float>(), reference.ptr<float>(),
                                  image.numel() * sizeof(float)),
                      0);
        }
    }
}

TEST_F(FastGSSortBufferTest, RepeatedFramesUseTheCurrentArenaFrame) {
    auto first = fast_rasterize_forward(*camera_, *splat_, bg_, 0, 0, 0, 0, false);
    ASSERT_TRUE(first.has_value());
    const auto first_frame = first->second.forward_ctx.frame_id;
    const auto first_sort = first->second.forward_ctx.per_instance_sort_total_size;
    first->second.release_forward_context();

    auto second = fast_rasterize_forward(*camera_, *splat_, bg_, 0, 0, 0, 0, false);
    ASSERT_TRUE(second.has_value());
    EXPECT_NE(second->second.forward_ctx.frame_id, first_frame);
    EXPECT_EQ(second->second.forward_ctx.per_instance_sort_total_size, first_sort);
    second->second.release_forward_context();
}

// cudaPointerGetAttributes preflight is debug-only.
// Release (NDEBUG) builds must not call it per-step; after N frames the
// instrumented counter stays 0.
TEST_F(FastGSSortBufferTest, ReleasePreflightPointerAttrsAreSkipped) {
    using fast_lfs::rasterization::preflight_pointer_attr_call_count;
    using fast_lfs::rasterization::reset_preflight_pointer_attr_call_count;

    reset_preflight_pointer_attr_call_count();
    constexpr int kFrames = 8;
    for (int i = 0; i < kFrames; ++i) {
        auto r = fast_rasterize_forward(*camera_, *splat_, bg_, 0, 0, 0, 0, false);
        ASSERT_TRUE(r.has_value()) << lfs::format_for_developer(r.error());
        r->second.release_forward_context();
    }
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

    const auto calls = preflight_pointer_attr_call_count();
#ifdef NDEBUG
    EXPECT_EQ(calls, 0u)
        << "Release/NDEBUG builds must not call cudaPointerGetAttributes per "
           "forward (observed "
        << calls << " after " << kFrames << " frames)";
#else
    // Debug builds keep full preflight (~10 attrs × frames).
    EXPECT_GE(calls, static_cast<std::uint64_t>(kFrames) * 8u)
        << "Debug builds should still run pointer attribute preflight";
#endif
}

// ---------------------------------------------------------------------------
// VRAM audit — arena-owned sort storage + raster output buffers release on join.
// Spawn N worker threads that each run a few FastGS forwards, explicitly
// release the remaining renderer caches, then join.
// cudaMemGetInfo free must return near the pre-spawn baseline.
// ---------------------------------------------------------------------------
TEST(FastGSThreadLocalCacheTest, SpawnRenderJoinReturnsVram) {
    int device_count = 0;
    if (cudaGetDeviceCount(&device_count) != cudaSuccess || device_count == 0) {
        GTEST_SKIP() << "CUDA device unavailable";
    }

    // Warm primary thread caches so first-touch noise is outside the measurement.
    {
        auto cam = make_camera(64, 64);
        auto splat = make_splat(64);
        auto bg = Tensor::zeros({3}, Device::CUDA);
        auto r = fast_rasterize_forward(cam, *splat, bg, 0, 0, 0, 0, false);
        ASSERT_TRUE(r.has_value()) << lfs::format_for_developer(r.error());
        r->second.release_forward_context();
        release_fast_rasterizer_thread_local_caches();
        release_fastgs_sort_workspace_buffers();
        cleanup_arena();
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    }

    // Device-wide free memory moves with every other process on the GPU; prefer this process's own usage.
    const auto device_bytes_in_use = [] {
        if (const auto own = lfs::diagnostics::process_device_memory_bytes())
            return *own;
        std::size_t free = 0, total = 0;
        EXPECT_EQ(cudaMemGetInfo(&free, &total), cudaSuccess);
        return total - free;
    };
    const std::size_t used_before = device_bytes_in_use();

    constexpr int kThreads = 4;
    constexpr int kForwardsPerThread = 3;
    std::atomic<int> failures{0};

    auto worker = [&]() {
        if (cudaSetDevice(0) != cudaSuccess) {
            failures.fetch_add(1);
            return;
        }
        try {
            auto cam = make_camera(96, 96);
            auto splat = make_splat(128);
            auto bg = Tensor::zeros({3}, Device::CUDA);
            for (int i = 0; i < kForwardsPerThread; ++i) {
                auto r = fast_rasterize_forward(cam, *splat, bg, 0, 0, 0, 0, false);
                if (!r.has_value()) {
                    failures.fetch_add(1);
                    return;
                }
                r->second.release_forward_context();
            }
            // Explicit TLS release (mirrors training-thread shutdown). Without
            // this, join relies solely on TLS destructors — which must also free.
            release_fast_rasterizer_thread_local_caches();
            release_fastgs_sort_workspace_buffers();
            if (cudaDeviceSynchronize() != cudaSuccess) {
                failures.fetch_add(1);
            }
        } catch (...) {
            failures.fetch_add(1);
        }
    };

    std::vector<std::thread> threads;
    threads.reserve(kThreads);
    for (int t = 0; t < kThreads; ++t) {
        threads.emplace_back(worker);
    }
    for (auto& th : threads) {
        th.join();
    }
    ASSERT_EQ(failures.load(), 0) << "one or more worker threads failed";

    cleanup_arena();
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

    const std::size_t used_after = device_bytes_in_use();

    // Each worker builds arena sort storage plus image TLS. If either leaks,
    // usage grows by multiple MiB * kThreads.
    constexpr std::size_t kSlack = 32ull << 20; // 32 MiB driver/fragmentation slack
    EXPECT_LE(used_after, used_before + kSlack)
        << "FastGS sort/raster storage leaked across spawn-render-join "
        << "used_before=" << used_before << " used_after=" << used_after
        << " delta_MiB="
        << (static_cast<long long>(used_after) - static_cast<long long>(used_before)) /
               (1024 * 1024);
}

namespace {

    // Three Gaussians seen by two faces of one photograph at the origin. Their axial order differs between the
    // faces: 1 lies before 0 in the front face and 0 before 1 in the face turned 30 degrees about y. Their distances
    // to the shared centre order them 0, 1, 2 in every face.
    constexpr std::array<std::array<float, 3>, 3> kRadialScene{{{-0.3f, 0.0f, 2.0f}, {1.2f, 0.0f, 1.9f}, {0.4f, 0.2f, 2.6f}}};
    constexpr float kFaceYaw = 0.5235988f; // 30 degrees

    std::unique_ptr<SplatData> scene_splat(const std::vector<std::array<float, 3>>& centres) {
        auto splat = make_splat(static_cast<int>(centres.size()));
        std::vector<float> flat;
        for (const auto& c : centres)
            flat.insert(flat.end(), c.begin(), c.end());
        splat->means().copy_from(Tensor::from_vector(flat, {centres.size(), 3}, Device::CPU));
        return splat;
    }

    // One 16x16 tile, so the sorted instances are the depth order of all visible Gaussians.
    Camera scene_camera(const CameraModelType model) {
        return Camera(Tensor::eye(3, Device::CPU), Tensor::zeros({3}, Device::CPU), 8.f, 8.f, 8.f, 8.f, Tensor(), Tensor(),
                      model, "photo", "", std::filesystem::path{}, 16, 16, 0);
    }

    std::shared_ptr<Camera> split_face(const Camera& photo, const float yaw, const int uid) {
        UndistortParams p{};
        p.src_fx = p.src_fy = p.dst_fx = p.dst_fy = 8.f;
        p.src_cx = p.src_cy = p.dst_cx = p.dst_cy = 8.f;
        p.src_width = p.src_height = p.dst_width = p.dst_height = 16;
        p.model_type = CameraModelType::FISHEYE;
        p.view = true;
        const float c = std::cos(yaw), s = std::sin(yaw);
        const float rotation[9] = {c, 0.f, s, 0.f, 1.f, 0.f, -s, 0.f, c};
        std::copy(std::begin(rotation), std::end(rotation), p.view_rotation);
        return photo.make_pinhole_view(p, uid, "face");
    }

    struct SortedRender {
        std::vector<std::uint32_t> ids;
        std::vector<float> image, alpha, depth;
    };

    SortedRender read_back(const fast_lfs::rasterization::ForwardContext& raw, const Tensor& image, const Tensor& alpha,
                           const Tensor& depth) {
        SortedRender out;
        out.ids.resize(static_cast<size_t>(raw.n_instances));
        EXPECT_EQ(cudaMemcpyAsync(out.ids.data(), raw.sorted_primitive_indices, out.ids.size() * sizeof(std::uint32_t),
                                  cudaMemcpyDeviceToHost, raw.stream),
                  cudaSuccess);
        EXPECT_EQ(cudaStreamSynchronize(raw.stream), cudaSuccess);
        out.image = image.cpu().to_vector();
        out.alpha = alpha.cpu().to_vector();
        out.depth = depth.cpu().to_vector();
        return out;
    }

    SortedRender render_sorted(Camera& camera, SplatData& splat) {
        auto bg = Tensor::zeros({3}, Device::CUDA);
        auto result = fast_rasterize_forward(camera, splat, bg);
        EXPECT_TRUE(result) << lfs::format_for_developer(result.error());
        if (!result)
            return {};
        auto out = read_back(result->second.forward_ctx, result->first.image, result->first.alpha, result->first.depth);
        result->second.release_forward_context();
        return out;
    }

    // The rasterizer entry point with the sort metric chosen explicitly and every other input as the wrapper sets it.
    SortedRender render_raw(Camera& camera, SplatData& splat, const bool radial_sort) {
        const auto [fx, fy, cx, cy] = camera.get_intrinsics();
        const size_t w = static_cast<size_t>(camera.image_width()), h = static_cast<size_t>(camera.image_height());
        auto image = Tensor::zeros({3, h, w}, Device::CUDA);
        auto alpha = Tensor::zeros({1, h, w}, Device::CUDA);
        auto depth = Tensor::zeros({1, h, w}, Device::CUDA);
        auto bg = Tensor::zeros({3}, Device::CUDA);
        const auto raw = fast_lfs::rasterization::forward_raw(
            splat.means().ptr<float>(), splat.scaling_raw().ptr<float>(), splat.rotation_raw().ptr<float>(),
            splat.opacity_raw().ptr<float>(), splat.sh0().ptr<float>(), splat.shN().ptr<float>(),
            camera.world_view_transform_ptr(), camera.cam_position_ptr(), image.ptr<float>(), alpha.ptr<float>(),
            depth.ptr<float>(), nullptr, bg.ptr<float>(), nullptr, static_cast<int>(splat.size()), 1, 1,
            static_cast<int>(w), static_cast<int>(h), fx, fy, cx, cy, 0.01f, 1e10f, false, splat.means().stream(),
            nullptr, 0, 0, nullptr, 1.0f, false, radial_sort);
        EXPECT_TRUE(raw.success);
        auto out = read_back(raw, image, alpha, depth);
        fast_lfs::rasterization::release_forward_context(raw);
        return out;
    }

    void expect_same_bits(const std::vector<float>& a, const std::vector<float>& b) {
        ASSERT_EQ(a.size(), b.size());
        EXPECT_EQ(std::memcmp(a.data(), b.data(), a.size() * sizeof(float)), 0);
    }

} // namespace

TEST_F(FastGSSortBufferTest, OrdinaryPinholeKeepsAxialSortBitIdentical) {
    auto splat = scene_splat({kRadialScene.begin(), kRadialScene.end()});
    auto camera = scene_camera(CameraModelType::PINHOLE);
    const auto wrapped = render_sorted(camera, *splat);
    const auto axial = render_raw(camera, *splat, false);
    EXPECT_EQ(wrapped.ids, (std::vector<std::uint32_t>{1, 0, 2}));
    EXPECT_EQ(wrapped.ids, axial.ids);
    expect_same_bits(wrapped.image, axial.image);
    expect_same_bits(wrapped.alpha, axial.alpha);
    expect_same_bits(wrapped.depth, axial.depth);
    // The scene separates the two metrics, so an ordinary pinhole sorting radially would fail above.
    EXPECT_EQ(render_raw(camera, *splat, true).ids, (std::vector<std::uint32_t>{0, 1, 2}));
}

TEST_F(FastGSSortBufferTest, SplitFacesShareRadialOrderAcrossReversedAxialOrder) {
    struct RestoreMode {
        int mode = fast_lfs::rasterization::sort_mode_for_testing();
        ~RestoreMode() { fast_lfs::rasterization::set_sort_mode_for_testing(mode); }
    } restore;
    auto splat = scene_splat({kRadialScene.begin(), kRadialScene.end()});
    const auto photo = scene_camera(CameraModelType::FISHEYE);
    const auto front = split_face(photo, 0.f, 10);
    const auto turned = split_face(photo, kFaceYaw, 11);
    ASSERT_TRUE(front->is_undistort_prepared() && is_view(front->undistort_params()));
    // Axial order of the pinhole twins of both faces is reversed between them.
    EXPECT_EQ(render_raw(*front, *splat, false).ids, (std::vector<std::uint32_t>{1, 0, 2}));
    EXPECT_EQ(render_raw(*turned, *splat, false).ids, (std::vector<std::uint32_t>{0, 1, 2}));
    for (const int mode : {0, 1}) { // packed tile/depth keys and the stable two-pass sort
        fast_lfs::rasterization::set_sort_mode_for_testing(mode);
        EXPECT_EQ(render_sorted(*front, *splat).ids, (std::vector<std::uint32_t>{0, 1, 2})) << "mode " << mode;
        EXPECT_EQ(render_sorted(*turned, *splat).ids, (std::vector<std::uint32_t>{0, 1, 2})) << "mode " << mode;
    }
}

TEST_F(FastGSSortBufferTest, RadialSortKeepsFaceDepthInRenderedDepth) {
    const auto& centre = kRadialScene[1];
    auto splat = scene_splat({centre});
    const auto turned = split_face(scene_camera(CameraModelType::FISHEYE), kFaceYaw, 11);
    const auto out = render_sorted(*turned, *splat);
    ASSERT_EQ(out.ids, (std::vector<std::uint32_t>{0}));
    const float face_z = centre[0] * std::sin(kFaceYaw) + centre[2] * std::cos(kFaceYaw);
    const float radial2 = centre[0] * centre[0] + centre[1] * centre[1] + centre[2] * centre[2];
    const size_t pixel = 8 * 16 + 8;
    ASSERT_GT(out.alpha[pixel], 0.1f);
    const float depth = out.depth[pixel] / out.alpha[pixel];
    EXPECT_NEAR(depth, face_z, 1e-4f * face_z);
    EXPECT_GT(std::abs(depth - radial2), 1.f);
}
