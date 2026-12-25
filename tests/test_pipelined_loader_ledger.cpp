/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "core/failure_report.hpp"
#include "core/image_io.hpp"
#include "core/logger.hpp"
#include "cuda_backend_test.hpp"
#include "io/pipelined_image_loader.hpp"

#include <cuda_runtime.h>
#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <filesystem>
#include <limits>
#include <memory>
#include <set>
#include <thread>
#include <vector>

#ifdef _WIN32
#include <process.h>
#else
#include <unistd.h>
#endif

namespace tensor_hardening {
    cudaError_t launch_delay_kernel(cudaStream_t stream, uint64_t cycles);
}

namespace lfs::io {
    struct PipelinedImageLoaderTestAccess {
        using DecodedU8Cache = PipelinedImageLoader::DecodedU8Cache;
        using DecodedU8Frame = PipelinedImageLoader::DecodedU8Frame;

        static void publish_pair(PipelinedImageLoader& loader, lfs::core::Tensor image, lfs::core::Tensor mask) {
            const auto generation = loader.loader_generation_.load();
            {
                std::lock_guard lock(loader.pending_pairs_mutex_);
                auto& pair = loader.pending_pairs_[0];
                pair.loader_generation = generation;
                pair.mask_expected = true;
                loader.accepted_sequences_.fetch_add(1);
                loader.in_flight_.fetch_add(1);
            }
            loader.try_complete_pair(0, generation, std::move(image), {});
            loader.try_complete_pair(0, generation, {}, std::move(mask));
        }
    };
} // namespace lfs::io

namespace {

    using lfs::io::ImageRequest;
    using lfs::io::LoaderCompletion;
    using lfs::io::PipelinedImageLoader;
    using lfs::io::PipelinedLoaderConfig;
    using lfs::io::SidecarCount;
    using lfs::io::SidecarKind;
    using lfs::io::SidecarPolicy;

    class LogHandlerGuard {
    public:
        explicit LogHandlerGuard(lfs::core::LogHandler handler)
            : token_(lfs::core::Logger::get().add_log_handler(std::move(handler))) {}
        ~LogHandlerGuard() { lfs::core::Logger::get().remove_log_handler(token_); }

    private:
        lfs::core::LogHandlerToken token_;
    };

    std::filesystem::path image_path() {
        return std::filesystem::path(TEST_DATA_DIR) / "bicycle/images_4/_DSC8744.JPG";
    }

    std::uint64_t process_id() {
#ifdef _WIN32
        return static_cast<std::uint64_t>(_getpid());
#else
        return static_cast<std::uint64_t>(getpid());
#endif
    }

    std::filesystem::path generated_mask_path() {
        return std::filesystem::temp_directory_path() /
               ("lfs_pipelined_loader_ledger_bicycle_mask_" +
                std::to_string(process_id()) + ".png");
    }

    void create_generated_mask() {
        const auto source = image_path();
        ASSERT_TRUE(std::filesystem::is_regular_file(source)) << source;

        auto [pixels, width, height, channels] = lfs::core::load_image(source);
        const bool valid = pixels != nullptr && width > 0 && height > 0 && channels > 0;
        ASSERT_TRUE(valid) << source;

        lfs::core::Tensor mask = lfs::core::Tensor::empty(
            {static_cast<size_t>(height), static_cast<size_t>(width), size_t{1}},
            lfs::core::Device::CPU, lfs::core::DataType::UInt8);
        auto* target = mask.ptr<uint8_t>();
        for (size_t i = 0; i < static_cast<size_t>(width) * height; ++i) {
            const size_t x = i % static_cast<size_t>(width);
            target[i] = width > 1
                            ? static_cast<uint8_t>((255u * x) /
                                                   static_cast<size_t>(width - 1))
                            : uint8_t{0};
        }
        lfs::core::free_image(pixels);

        ASSERT_NO_THROW(lfs::core::save_image(generated_mask_path(), std::move(mask)));
        ASSERT_TRUE(std::filesystem::is_regular_file(generated_mask_path()))
            << generated_mask_path();
    }

    std::filesystem::path mask_path() {
        return generated_mask_path();
    }

    PipelinedLoaderConfig config() {
        PipelinedLoaderConfig result;
        result.jpeg_batch_size = 4;
        result.prefetch_count = 16;
        result.output_queue_size = 16;
        result.decoder_pool_size = 4;
        result.io_threads = 2;
        result.cold_process_threads = 2;
        result.max_cache_bytes = 128ULL * 1024ULL * 1024ULL;
        return result;
    }

    ImageRequest request(const std::uint64_t sequence) {
        ImageRequest result;
        result.sequence_id = sequence;
        result.path = image_path();
        result.params.max_width = 32;
        return result;
    }

    void set_sidecar(ImageRequest& request, const SidecarKind kind,
                     const std::filesystem::path& path) {
        switch (kind) {
        case SidecarKind::Mask: request.mask_path = path; break;
        case SidecarKind::Depth:
            request.depth_path = path;
            request.aux_target_width = 32;
            request.aux_target_height = 32;
            break;
        case SidecarKind::Normal:
            request.normal_path = path;
            request.aux_target_width = 32;
            request.aux_target_height = 32;
            break;
        }
    }

    std::filesystem::path valid_sidecar(const SidecarKind kind) {
        return kind == SidecarKind::Normal ? image_path() : mask_path();
    }

    const SidecarCount& count_for(const lfs::io::SidecarTally& tally,
                                  const SidecarKind kind) {
        switch (kind) {
        case SidecarKind::Mask: return tally.mask;
        case SidecarKind::Depth: return tally.depth;
        case SidecarKind::Normal: return tally.normal;
        }
        std::abort();
    }

    void expect_count(const SidecarCount& count, const std::uint64_t requested,
                      const std::uint64_t delivered, const std::uint64_t failed) {
        EXPECT_EQ(count.requested, requested);
        EXPECT_EQ(count.delivered, delivered);
        EXPECT_EQ(count.failed, failed);
    }

    void retire_events(LoaderCompletion& completion) {
        if (!completion.outcome) {
            return;
        }
        if (completion.outcome->depth_ready)
            completion.outcome->depth_ready->wait();
        if (completion.outcome->normal_ready)
            completion.outcome->normal_ready->wait();
        completion.outcome->depth_ready.reset();
        completion.outcome->normal_ready.reset();
    }

    LoaderCompletion get_completion(PipelinedImageLoader& loader) {
        auto result = loader.get_completion();
        EXPECT_TRUE(result.has_value());
        if (!result) {
            throw std::runtime_error(std::string(result.error().detail()));
        }
        return std::move(*result);
    }

    void expect_reconciled(const PipelinedImageLoader& loader) {
        const auto stats = loader.get_stats();
        EXPECT_EQ(stats.prefetch_queue_size, 0u);
        EXPECT_EQ(stats.hot_queue_size, 0u);
        EXPECT_EQ(stats.cold_queue_size, 0u);
        EXPECT_EQ(stats.output_queue_size, 0u);
        EXPECT_EQ(stats.pending_pairs_count, 0u);
        EXPECT_EQ(loader.in_flight_count(), 0u);
        EXPECT_EQ(stats.accepted_sequences,
                  stats.succeeded_sequences + stats.failed_sequences +
                      stats.cancelled_sequences);
    }

} // namespace

// FailureReport dedup fingerprints on {domain, code, detection site, operation}; two tests
// tripping the same report site in one binary run collide unless each resets the window
// (same requirement as PlyErrorTaxonomyTest).
class PipelinedLoaderLedger : public lfs::test::CudaBackendTest {
protected:
    static void SetUpTestSuite() {
        create_generated_mask();
    }

    static void TearDownTestSuite() {
        std::error_code ec;
        std::filesystem::remove(generated_mask_path(), ec);
    }

    void SetUp() override {
        LFS_CUDA_BACKEND_OR_RETURN();
        lfs::core::reset_failure_report_dedup_for_testing();
        ASSERT_TRUE(std::filesystem::is_regular_file(mask_path())) << mask_path();
    }
};

TEST_F(PipelinedLoaderLedger, WarnAndContinueDeliversDegradedCamera) {
    ASSERT_TRUE(std::filesystem::is_regular_file(image_path()));
    std::atomic<std::uint64_t> degradation_reports{0};
    LogHandlerGuard log_guard(
        [&](lfs::core::LogLevel, const lfs::core::SourceSite&, const std::string_view message) {
            if (message.find("optional sidecar degradation") != std::string_view::npos) {
                degradation_reports.fetch_add(1, std::memory_order_relaxed);
            }
        });
    auto cfg = config();
    PipelinedImageLoader loader(cfg);
    auto item = request(1);
    item.mask_path = image_path().parent_path() / "missing-mask.png";
    loader.prefetch({item});

    auto completion = get_completion(loader);
    ASSERT_TRUE(completion.outcome.has_value());
    EXPECT_FALSE(completion.outcome->mask.has_value());
    expect_count(completion.sidecars.mask, 1, 0, 1);
    retire_events(completion);
    EXPECT_EQ(loader.get_stats().total_images_loaded, 1u);
    EXPECT_EQ(degradation_reports.load(std::memory_order_relaxed), 1u);
}

TEST_F(PipelinedLoaderLedger, RequiredSidecarFailsCamera) {
    auto cfg = config();
    cfg.mask_policy = SidecarPolicy::Required;
    PipelinedImageLoader loader(cfg);
    auto item = request(2);
    item.mask_path = image_path().parent_path() / "missing-required-mask.png";
    loader.prefetch({item});

    auto completion = get_completion(loader);
    ASSERT_FALSE(completion.outcome.has_value());
    EXPECT_EQ(completion.outcome.error().code(), lfs::ErrorCode::DataLoss);
    EXPECT_NE(std::string(completion.outcome.error().user_message()).find(image_path().filename().string()),
              std::string::npos);
    expect_count(completion.sidecars.mask, 1, 0, 1);
}

TEST_F(PipelinedLoaderLedger, ExactSidecarTalliesForOneHundredFailuresPerKind) {
    constexpr std::uint64_t kFailures = 100;
    constexpr std::uint64_t kDelivered = 100;

    for (const auto kind : {SidecarKind::Mask, SidecarKind::Depth, SidecarKind::Normal}) {
        auto cfg = config();
        PipelinedImageLoader loader(cfg);
        std::vector<ImageRequest> requests;
        requests.reserve(kFailures + kDelivered);
        for (std::uint64_t i = 0; i < kFailures + kDelivered; ++i) {
            auto item = request(i);
            set_sidecar(item, kind,
                        i < kFailures ? image_path().parent_path() /
                                            ("missing-sidecar-" + std::to_string(i))
                                      : valid_sidecar(kind));
            requests.push_back(std::move(item));
        }
        loader.prefetch(requests);

        for (std::uint64_t i = 0; i < requests.size(); ++i) {
            auto completion = get_completion(loader);
            ASSERT_TRUE(completion.outcome.has_value());
            retire_events(completion);
        }

        const auto stats = loader.get_stats();
        expect_count(count_for(stats.aggregate_sidecar_tally, kind), 200, 100, 100);
        for (const auto other : {SidecarKind::Mask, SidecarKind::Depth, SidecarKind::Normal}) {
            if (other != kind) {
                expect_count(count_for(stats.aggregate_sidecar_tally, other), 0, 0, 0);
            }
        }
        EXPECT_EQ(loader.in_flight_count(), 0u);
    }
}

TEST_F(PipelinedLoaderLedger, EveryAcceptedSequenceCompletesExactlyOnce) {
    constexpr std::uint64_t kRequests = 500;
    auto cfg = config();
    cfg.prefetch_count = 8;
    cfg.output_queue_size = 4;
    PipelinedImageLoader loader(cfg);

    std::vector<ImageRequest> requests;
    requests.reserve(kRequests);
    for (std::uint64_t i = 0; i < kRequests; ++i) {
        auto item = request(i);
        if (i % 5 == 0) {
            item.path = image_path().parent_path() / ("missing-primary-" + std::to_string(i));
        }
        requests.push_back(std::move(item));
    }
    loader.prefetch(requests);

    std::set<std::uint64_t> sequences;
    for (std::uint64_t i = 0; i < kRequests; ++i) {
        auto completion = get_completion(loader);
        EXPECT_TRUE(sequences.insert(completion.sequence).second);
        retire_events(completion);
    }
    EXPECT_EQ(sequences.size(), kRequests);
    EXPECT_EQ(loader.in_flight_count(), 0u);
    const auto stats = loader.get_stats();
    EXPECT_EQ(stats.accepted_sequences, kRequests);
    EXPECT_EQ(stats.accepted_sequences,
              stats.succeeded_sequences + stats.failed_sequences + stats.cancelled_sequences);
}

TEST_F(PipelinedLoaderLedger, FullOutputQueueDoesNotLoseFollowingFailure) {
    auto cfg = config();
    cfg.output_queue_size = 1;
    cfg.prefetch_count = 2;
    PipelinedImageLoader loader(cfg);

    auto success = request(10);
    auto failure = request(11);
    failure.path = image_path().parent_path() / "missing-after-full-output.png";
    loader.prefetch({success});

    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
    while (loader.ready_count() != 1 && std::chrono::steady_clock::now() < deadline) {
        std::this_thread::yield();
    }
    ASSERT_EQ(loader.ready_count(), 1u);
    loader.prefetch({failure});

    auto first = get_completion(loader);
    auto second = get_completion(loader);
    EXPECT_EQ(first.sequence, 10u);
    EXPECT_TRUE(first.outcome.has_value());
    EXPECT_EQ(second.sequence, 11u);
    EXPECT_FALSE(second.outcome.has_value());
    retire_events(first);
    EXPECT_EQ(loader.in_flight_count(), 0u);
}

TEST_F(PipelinedLoaderLedger, ClearCancelsOldGenerationBeforeSequenceReuse) {
    auto cfg = config();
    cfg.output_queue_size = 1;
    cfg.prefetch_count = 1;
    PipelinedImageLoader loader(cfg);

    loader.prefetch({request(0)});
    loader.clear();

    auto replacement = request(0);
    replacement.path = image_path().parent_path() / "missing-after-reset.png";
    loader.prefetch({replacement});
    auto completion = get_completion(loader);
    EXPECT_EQ(completion.sequence, 0u);
    EXPECT_FALSE(completion.outcome.has_value());

    const auto stats = loader.get_stats();
    EXPECT_EQ(stats.accepted_sequences, 2u);
    EXPECT_EQ(stats.failed_sequences, 1u);
    EXPECT_EQ(stats.cancelled_sequences, 1u);
    EXPECT_EQ(stats.accepted_sequences,
              stats.succeeded_sequences + stats.failed_sequences + stats.cancelled_sequences);
}

TEST_F(PipelinedLoaderLedger, ClearWithFullOutputQueueKeepsServingNewRequests) {
    std::uint64_t next_sequence = 0;
    for (int round = 0; round < 8; ++round) {
        auto cfg = config();
        cfg.output_queue_size = 2;
        cfg.prefetch_count = 4;
        PipelinedImageLoader loader(cfg);
        std::vector<ImageRequest> stale;
        for (int i = 0; i < 16; ++i) {
            stale.push_back(request(next_sequence++));
        }
        loader.prefetch(stale);
        // A full output queue parks workers in push(); clear() then wakes them.
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
        while (loader.ready_count() < cfg.output_queue_size && std::chrono::steady_clock::now() < deadline) {
            std::this_thread::yield();
        }
        ASSERT_EQ(loader.ready_count(), cfg.output_queue_size);
        // Give the remaining in-flight decodes time to finish and block on the full queue.
        std::this_thread::sleep_for(std::chrono::milliseconds(20 + 5 * (round % 4)));
        loader.clear();

        std::set<std::uint64_t> expected;
        std::vector<ImageRequest> fresh;
        for (int i = 0; i < 4; ++i) {
            expected.insert(next_sequence);
            fresh.push_back(request(next_sequence++));
        }
        loader.prefetch(fresh);
        for (int i = 0; i < 4; ++i) {
            auto completion = get_completion(loader);
            EXPECT_EQ(expected.erase(completion.sequence), 1u) << "round=" << round;
            retire_events(completion);
        }
        EXPECT_TRUE(expected.empty()) << "round=" << round;
    }
}

TEST_F(PipelinedLoaderLedger, ShutdownRacesReconcileEveryQueueStage) {
    for (const auto delay : std::array{
             std::chrono::milliseconds(0), std::chrono::milliseconds(1),
             std::chrono::milliseconds(5), std::chrono::milliseconds(20)}) {
        auto cfg = config();
        cfg.output_queue_size = 1;
        cfg.prefetch_count = 2;
        cfg.batch_collect_timeout = std::chrono::milliseconds(20);
        PipelinedImageLoader loader(cfg);
        std::vector<ImageRequest> requests;
        for (std::uint64_t i = 0; i < 32; ++i) {
            requests.push_back(request(i));
        }
        loader.prefetch(requests);
        if (delay.count() != 0) {
            std::this_thread::sleep_for(delay);
        }
        loader.shutdown();
        expect_reconciled(loader);

        const auto accepted_before = loader.get_stats().accepted_sequences;
        loader.prefetch(999, image_path(), lfs::io::LoadParams{});
        EXPECT_EQ(loader.get_stats().accepted_sequences, accepted_before);

        void* probe = nullptr;
        ASSERT_EQ(cudaMallocAsync(&probe, 4096, nullptr), cudaSuccess);
        ASSERT_EQ(cudaFreeAsync(probe, nullptr), cudaSuccess);
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    }
}

// Every view comes up once per epoch, so a full cache must not drop a frame for a newcomer.
TEST(DecodedU8Cache, StopsWhenFull) {
    using Access = lfs::io::PipelinedImageLoaderTestAccess;
    constexpr size_t frame_bytes = 3 * 4 * 5;
    constexpr size_t budget = 3 * frame_bytes + frame_bytes / 2;
    const auto frame = [](const uint8_t value) {
        const std::shared_ptr<uint8_t[]> pixels(new uint8_t[frame_bytes]);
        std::fill_n(pixels.get(), frame_bytes, value);
        return std::make_shared<const Access::DecodedU8Frame>(Access::DecodedU8Frame{.height = 4, .width = 5, .pixels = pixels});
    };

    Access::DecodedU8Cache cache;
    const auto first = frame(1);
    EXPECT_TRUE(cache.try_insert("a", first, budget));
    EXPECT_TRUE(cache.try_insert("b", frame(2), budget));
    EXPECT_FALSE(cache.try_insert("a", frame(9), budget)); // already present
    EXPECT_TRUE(cache.has_room(frame_bytes, budget));
    EXPECT_TRUE(cache.try_insert("c", frame(3), budget));

    // Full: newcomers are declined and nothing is dropped for them.
    EXPECT_FALSE(cache.has_room(frame_bytes, budget));
    for (const char* const newcomer : {"d", "e", "d"})
        EXPECT_FALSE(cache.try_insert(newcomer, frame(4), budget)) << newcomer;
    EXPECT_EQ(cache.entries(), 3u);
    EXPECT_EQ(cache.bytes(), 3 * frame_bytes);
    EXPECT_FALSE(cache.contains("d"));
    EXPECT_FALSE(cache.has_room(0, 2 * frame_bytes)); // the budget may shrink below what the cache holds

    // Memory pressure takes whole frames, the least recently used one first.
    EXPECT_EQ(cache.find("a"), first);
    const auto pressed = cache.release(1);
    EXPECT_EQ(pressed.bytes, frame_bytes);
    EXPECT_EQ(pressed.frames, 1u);
    EXPECT_FALSE(cache.contains("b"));
    EXPECT_TRUE(cache.contains("a") && cache.contains("c"));

    // The room it leaves is used again, and a frame in use outlives its entry.
    EXPECT_TRUE(cache.try_insert("d", frame(4), budget));
    cache.erase("d");
    cache.erase("d");
    EXPECT_EQ(cache.bytes(), 2 * frame_bytes);
    const auto rest = cache.release(std::numeric_limits<size_t>::max());
    EXPECT_EQ(rest.bytes, 2 * frame_bytes);
    EXPECT_EQ(rest.frames, 2u);
    EXPECT_EQ(cache.entries(), 0u);
    EXPECT_EQ(cache.bytes(), 0u);
    EXPECT_EQ(cache.find("a"), nullptr);
    EXPECT_EQ(first->pixels[0], 1);
}

class PipelinedPairOrdering : public lfs::test::CudaBackendTest {};

TEST_F(PipelinedPairOrdering, MaskCompletionDoesNotBlockTheImageProducer) {
    using namespace lfs::core;
    TensorWorkQueue image_queue(GpuBackend::CUDA), mask_queue(GpuBackend::CUDA), consumer(GpuBackend::CUDA);
    PipelinedLoaderConfig config;
    config.io_threads = 1;
    config.cold_process_threads = 1;
    PipelinedImageLoader loader(config);
    Tensor image, mask, produced_mask;
    {
        TensorWorkQueue::Scope scope(image_queue);
        image = Tensor::ones({3, 8, 8}, Device::GPU);
    }
    {
        TensorWorkQueue::Scope scope(mask_queue);
        mask = Tensor::zeros({8, 8}, Device::GPU);
        produced_mask = Tensor::ones({8, 8}, Device::GPU);
    }
    auto* mask_destination = mask.ptr<float>();
    const auto* mask_source = produced_mask.ptr<float>();
    image_queue.wait();
    mask_queue.wait();
    {
        TensorWorkQueue::Scope scope(mask_queue);
        ASSERT_EQ(tensor_hardening::launch_delay_kernel(
                      static_cast<cudaStream_t>(mask_queue.native_handle()), 600000000),
                  cudaSuccess);
        ASSERT_EQ(cudaMemcpyAsync(mask_destination, mask_source, mask.bytes(), cudaMemcpyDeviceToDevice,
                                  static_cast<cudaStream_t>(mask_queue.native_handle())),
                  cudaSuccess);
    }
    TensorFence mask_done(GpuBackend::CUDA);
    mask_queue.record(mask_done);
    lfs::io::PipelinedImageLoaderTestAccess::publish_pair(loader, std::move(image), std::move(mask));
    TensorFence next_image(GpuBackend::CUDA);
    image_queue.record(next_image);
    next_image.wait();
    EXPECT_FALSE(mask_done.ready()) << "Publishing a mask must not serialize subsequent RGB decode";
    auto ready = loader.get();
    {
        TensorWorkQueue::Scope scope(consumer);
        ASSERT_TRUE(ready.image_ready);
        ASSERT_TRUE(ready.mask_ready);
        consumer.wait_for(*ready.image_ready);
        consumer.wait_for(*ready.mask_ready);
        EXPECT_FLOAT_EQ(ready.tensor.sum().item<float>(), 192.f);
        EXPECT_FLOAT_EQ(ready.mask->sum().item<float>(), 64.f);
    }
    consumer.wait();
    mask_queue.wait();
}
