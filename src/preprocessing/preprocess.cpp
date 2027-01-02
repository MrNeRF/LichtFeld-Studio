/* SPDX-FileCopyrightText: 2025 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "preprocessing/preprocess.hpp"
#include "core/native_fs.hpp"
#include "lens_lookup.hpp"

#include "core/camera.hpp"
#include "core/cuda_error.hpp"
#include "core/environment.hpp"
#include "core/image_io.hpp"
#include "core/logger.hpp"
#include "core/nn/models/anycalib_default.hpp"
#include "core/nn/models/da3.hpp"
#include "core/path_utils.hpp"
#include "core/point_cloud.hpp"
#include "core/tensor.hpp"
#include "core/user_paths.hpp"
#include "depth_anchor_cache.hpp"

#include "io/atomic_output.hpp"
#include "io/camera_mask_resolver.hpp"
#include "io/filesystem_utils.hpp"
#include "io/loader.hpp"
#include <cuda_runtime.h>

#include "indicators.hpp"
#include <curl/curl.h>
#include <openssl/evp.h>

#ifdef _WIN32
#include <io.h>
#else
#include <unistd.h>
#endif

#include <algorithm>
#include <array>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <exception>
#include <filesystem>
#include <format>
#include <fstream>
#include <functional>
#include <future>
#include <iomanip>
#include <iostream>
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <semaphore>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace fs = lfs::core::native_fs;

namespace {

    constexpr std::string_view kDa3ModelFile = lfs::core::nn::models::kDa3MetricArchive;
    constexpr std::string_view kDa3ModelUrl = lfs::core::nn::models::kDa3MetricUrl;
    constexpr std::string_view kDa3ModelSha256 = lfs::core::nn::models::kDa3MetricSha256;
    constexpr std::string_view kAnyCalibModelFile = lfs::core::nn::models::kAnyCalibGenArchive;
    constexpr std::string_view kAnyCalibModelUrl = lfs::core::nn::models::kAnyCalibGenUrl;
    constexpr std::string_view kAnyCalibModelSha256 = lfs::core::nn::models::kAnyCalibGenSha256;
    constexpr std::string_view kLpipsModelFile = "lpips-vgg16-v0.1.lfw";
    constexpr std::string_view kLpipsModelUrl =
        "https://github.com/MrNeRF/LichtFeld-Studio/releases/download/model-lpips-v1/lpips-vgg16-v0.1.lfw";
    constexpr std::string_view kLpipsModelSha256 =
        "ea2f01796fbcf9950f9454f19b42e45568f166d879ec141ec100b9897a8cc769";

    constexpr std::string_view kSam2ModelFile = "sam2.1-hiera-base-plus-video.lfw";
    constexpr std::string_view kSam2ModelUrl =
        "https://github.com/MrNeRF/LichtFeld-Studio/releases/download/model-sam2-video-v1/sam2.1-hiera-base-plus-video.lfw";
    constexpr std::string_view kSam2ModelSha256 =
        "b4a981065f3d64fe98cd882f28e5bd3a076b39f5f0c696c7885dbe404bc18fed";

    constexpr std::string_view kLlmDetModelFile = "llmdet-tiny-v1.lfw";
    constexpr std::string_view kLlmDetModelUrl =
        "https://github.com/MrNeRF/LichtFeld-Studio/releases/download/model-llmdet-tiny-v1/llmdet-tiny-v1.lfw";
    constexpr std::string_view kLlmDetModelHash =
        "713ec6c01b1ee41fd5c1823e0e372146213e5a2a103ca00651a9cf41805645c4";

    using lfs::preprocessing::CachedModel;
    using lfs::preprocessing::ModelDescriptor;
    using lfs::preprocessing::ModelPreparationCallback;
    using lfs::preprocessing::ModelPreparationPhase;
    constexpr std::array kModelCatalog = {
        ModelDescriptor{CachedModel::Sam2, "SAM 2.1 Hiera Base+", "preferences.models.masking", kSam2ModelFile, kSam2ModelUrl, kSam2ModelSha256},
        ModelDescriptor{CachedModel::Da3Metric, "DA3 Metric Large", "preferences.models.depth", kDa3ModelFile, kDa3ModelUrl, kDa3ModelSha256},
        ModelDescriptor{CachedModel::AnyCalib, "AnyCalib ViT-L", "preferences.models.calibration", kAnyCalibModelFile, kAnyCalibModelUrl, kAnyCalibModelSha256},
        ModelDescriptor{CachedModel::Lpips, "LPIPS VGG16 v0.1", "preferences.models.quality", kLpipsModelFile, kLpipsModelUrl, kLpipsModelSha256},
        ModelDescriptor{CachedModel::LlmDet, "LLMDet Tiny", "preferences.models.semantic", kLlmDetModelFile, kLlmDetModelUrl, kLlmDetModelHash},
    };

    const ModelDescriptor& model_descriptor(const CachedModel id) {
        const auto index = static_cast<std::size_t>(id);
        if (index >= kModelCatalog.size())
            throw std::invalid_argument("Unknown cached model");
        return kModelCatalog[index];
    }

    bool stdout_is_tty() {
#ifdef _WIN32
        return _isatty(_fileno(stdout)) != 0;
#else
        return isatty(fileno(stdout)) != 0;
#endif
    }

    void style_progress_bar(indicators::ProgressBar& bar, std::string prefix) {
        bar.set_option(indicators::option::Start("["));
#ifdef _WIN32
        bar.set_option(indicators::option::BarWidth(38));
        bar.set_option(indicators::option::Fill("="));
        bar.set_option(indicators::option::Lead(">"));
        bar.set_option(indicators::option::Remainder(" "));
#else
        bar.set_option(indicators::option::BarWidth(40));
        bar.set_option(indicators::option::Fill("█"));
        bar.set_option(indicators::option::Lead("▌"));
        bar.set_option(indicators::option::Remainder("░"));
#endif
        bar.set_option(indicators::option::End("]"));
        bar.set_option(indicators::option::PrefixText(std::move(prefix)));
        bar.set_option(indicators::option::ShowPercentage(true));
        bar.set_option(indicators::option::ShowElapsedTime(true));
        bar.set_option(indicators::option::ShowRemainingTime(true));
        bar.set_option(indicators::option::ForegroundColor(indicators::Color::cyan));
        bar.set_option(indicators::option::FontStyles(
            std::vector<indicators::FontStyle>{indicators::FontStyle::bold}));
    }

    struct Image {
        int width = 0;
        int height = 0;
        std::vector<float> rgb_hwc;
    };

    struct SpatialMap {
        int width = 0;
        int height = 0;
        std::vector<float> values;
    };

    struct VectorMap {
        int width = 0;
        int height = 0;
        std::vector<float> xyz_hwc;
    };

    struct HeadMaps {
        SpatialMap mask;
        SpatialMap depth;
        VectorMap normals;
    };

    std::string path_to_string(const fs::path& path) {
        return lfs::core::path_to_utf8(path);
    }

    std::string lower_copy(std::string value) {
        std::transform(value.begin(), value.end(), value.begin(), [](unsigned char c) {
            return static_cast<char>(std::tolower(c));
        });
        return value;
    }

    bool is_image_file(const fs::path& path) {
        const auto ext = lower_copy(lfs::core::path_to_utf8(path.extension()));
        return ext == ".jpg" || ext == ".jpeg" || ext == ".png" ||
               ext == ".bmp" || ext == ".tif" || ext == ".tiff" ||
               ext == ".webp";
    }

    const char* backend_name(lfs::core::param::InferenceBackend) {
        return "native";
    }

    class DownloadIntegrityError : public std::runtime_error {
    public:
        using std::runtime_error::runtime_error;
    };

    class DownloadCancelled final : public std::runtime_error {
    public:
        DownloadCancelled() : std::runtime_error("Model download cancelled") {}
    };

    void check_download_cancelled(const std::function<bool()>& cancel_requested) {
        if (cancel_requested && cancel_requested())
            throw DownloadCancelled();
    }

    std::string sha256_file(const fs::path& path, const std::function<bool()>& cancel_requested, const ModelPreparationCallback& progress) {
        std::ifstream input(lfs::core::native_fs::native_path(path), std::ios::binary);
        if (!input)
            throw std::runtime_error("Could not open " + path_to_string(path) + " for hashing");

        std::unique_ptr<EVP_MD_CTX, decltype(&EVP_MD_CTX_free)> ctx(EVP_MD_CTX_new(), EVP_MD_CTX_free);
        if (!ctx)
            throw std::runtime_error("EVP_MD_CTX_new failed");
        if (EVP_DigestInit_ex(ctx.get(), EVP_sha256(), nullptr) != 1)
            throw std::runtime_error("EVP_DigestInit_ex failed");

        const auto total = progress ? fs::file_size(path) : 0;
        std::uintmax_t done = 0;
        if (progress)
            progress(ModelPreparationPhase::Verifying, done, total);
        std::vector<char> buffer(1 << 20);
        while (input) {
            check_download_cancelled(cancel_requested);
            input.read(buffer.data(), static_cast<std::streamsize>(buffer.size()));
            const auto count = input.gcount();
            if (count > 0 && EVP_DigestUpdate(ctx.get(), buffer.data(), static_cast<std::size_t>(count)) != 1)
                throw std::runtime_error("EVP_DigestUpdate failed");
            done += static_cast<std::uintmax_t>(count);
            if (progress && count > 0)
                progress(ModelPreparationPhase::Verifying, done, total);
        }

        std::array<unsigned char, EVP_MAX_MD_SIZE> digest{};
        unsigned int digest_len = 0;
        if (EVP_DigestFinal_ex(ctx.get(), digest.data(), &digest_len) != 1)
            throw std::runtime_error("EVP_DigestFinal_ex failed");

        std::ostringstream out;
        out << std::hex << std::setfill('0');
        for (unsigned int i = 0; i < digest_len; ++i) {
            const auto byte = digest[i];
            out << std::setw(2) << static_cast<int>(byte);
        }
        return out.str();
    }

    void require_sha256(const fs::path& path,
                        std::string_view expected_hash,
                        std::string_view label,
                        const std::function<bool()>& cancel_requested = {},
                        const ModelPreparationCallback& progress = {}) {
        const auto hash = sha256_file(path, cancel_requested, progress);
        if (hash == expected_hash)
            return;

        throw DownloadIntegrityError(std::string(label) + " SHA-256 mismatch for " +
                                     path_to_string(path) + ": expected " +
                                     std::string(expected_hash) + ", got " + hash);
    }

    size_t curl_write(void* ptr, size_t size, size_t nmemb, void* userdata) {
        auto* out = static_cast<std::ofstream*>(userdata);
        const auto bytes = size * nmemb;
        out->write(static_cast<const char*>(ptr), static_cast<std::streamsize>(bytes));
        return out->good() ? bytes : 0;
    }

    struct DownloadProgress {
        std::unique_ptr<indicators::ProgressBar> bar;
        std::function<bool()> cancel_requested;
        std::exception_ptr failure;
        ModelPreparationCallback report;
        int last_percent = -1;
        int next_plain_print = 10;
    };

    int curl_progress(void* userdata, curl_off_t dltotal, curl_off_t dlnow, curl_off_t, curl_off_t) {
        auto* progress = static_cast<DownloadProgress*>(userdata);
        try {
            check_download_cancelled(progress->cancel_requested);
            if (dltotal <= 0)
                return 0;
            const int percent = static_cast<int>(dlnow * 100 / dltotal);
            if (percent == progress->last_percent)
                return 0;
            progress->last_percent = percent;
            if (progress->report)
                progress->report(ModelPreparationPhase::Downloading, static_cast<std::uintmax_t>(dlnow), static_cast<std::uintmax_t>(dltotal));
            if (progress->bar) {
                progress->bar->set_option(indicators::option::PostfixText(
                    std::format("{}/{} MiB", dlnow >> 20, dltotal >> 20)));
                progress->bar->set_progress(static_cast<size_t>(percent));
            } else if (percent >= progress->next_plain_print) {
                std::cout << "  " << percent << "% (" << (dlnow >> 20) << "/" << (dltotal >> 20) << " MiB)\n";
                progress->next_plain_print = percent - percent % 10 + 10;
            }
            return 0;
        } catch (...) {
            // LFS-CENSUS-OK(empty-catch): never unwind through libcurl's C callback; rethrow after cleanup.
            progress->failure = std::current_exception();
            return 1;
        }
    }

    void download_verified_file(std::string_view url,
                                const fs::path& destination,
                                std::string_view expected_hash,
                                std::string_view label,
                                const std::function<bool()>& cancel_requested = {},
                                const ModelPreparationCallback& report = {}) {
        check_download_cancelled(cancel_requested);
        if (report)
            report(ModelPreparationPhase::Downloading, 0, 0);
        fs::create_directories(destination.parent_path());
        lfs::io::ScopedAtomicOutputFile download(destination);
        const auto& tmp_path = download.temp_path();

        std::ofstream output;
        lfs::core::open_file_for_write(tmp_path, std::ios::binary | std::ios::trunc, output);
        if (!output)
            throw std::runtime_error("Could not open " + path_to_string(tmp_path) + " for writing");

        struct CurlGlobal {
            CurlGlobal() {
                if (curl_global_init(CURL_GLOBAL_DEFAULT) != CURLE_OK)
                    throw std::runtime_error("curl_global_init failed");
            }
            ~CurlGlobal() { curl_global_cleanup(); }
        };
        static CurlGlobal global;
        std::unique_ptr<CURL, decltype(&curl_easy_cleanup)> handle(curl_easy_init(), curl_easy_cleanup);
        CURL* curl = handle.get();
        if (!curl)
            throw std::runtime_error("curl_easy_init failed");

        const std::string url_string(url);
        curl_easy_setopt(curl, CURLOPT_URL, url_string.c_str());
        curl_easy_setopt(curl, CURLOPT_FOLLOWLOCATION, 1L);
        curl_easy_setopt(curl, CURLOPT_PROTOCOLS_STR, "https");
        curl_easy_setopt(curl, CURLOPT_REDIR_PROTOCOLS_STR, "https");
        curl_easy_setopt(curl, CURLOPT_MAXREDIRS, 5L);
        curl_easy_setopt(curl, CURLOPT_FAILONERROR, 1L);
        curl_easy_setopt(curl, CURLOPT_CONNECTTIMEOUT, 15L);
        curl_easy_setopt(curl, CURLOPT_LOW_SPEED_LIMIT, 1024L);
        curl_easy_setopt(curl, CURLOPT_LOW_SPEED_TIME, 30L);
        curl_easy_setopt(curl, CURLOPT_USERAGENT, "LichtFeld-Studio/preprocess");
        curl_easy_setopt(curl, CURLOPT_WRITEFUNCTION, curl_write);
        curl_easy_setopt(curl, CURLOPT_WRITEDATA, &output);

        DownloadProgress progress;
        progress.cancel_requested = cancel_requested;
        progress.report = report;
        if (stdout_is_tty()) {
            progress.bar = std::make_unique<indicators::ProgressBar>();
            style_progress_bar(*progress.bar, "Downloading ");
        }
        curl_easy_setopt(curl, CURLOPT_NOPROGRESS, 0L);
        curl_easy_setopt(curl, CURLOPT_XFERINFOFUNCTION, curl_progress);
        curl_easy_setopt(curl, CURLOPT_XFERINFODATA, &progress);

        const CURLcode result = curl_easy_perform(curl);
        long response_code = 0;
        curl_easy_getinfo(curl, CURLINFO_RESPONSE_CODE, &response_code);
        handle.reset();
        output.close();
        if (progress.failure)
            std::rethrow_exception(progress.failure);
        if (progress.bar && !progress.bar->is_completed()) {
            progress.bar->mark_as_completed();
            std::cout << "\n";
        }
        if (result != CURLE_OK)
            throw std::runtime_error("Download failed: " + std::string(curl_easy_strerror(result)));
        if (response_code >= 400)
            throw std::runtime_error("Download failed with HTTP " + std::to_string(response_code));
        require_sha256(tmp_path, expected_hash, label, cancel_requested, report);
        check_download_cancelled(cancel_requested);
        if (const auto committed = download.commit(); !committed)
            throw std::runtime_error(committed.error().message);
    }

    fs::path cached_model_path(const std::string_view filename) {
        if (const auto paths = lfs::core::UserPaths::resolve())
            return paths->rootDir() / "onnx" / std::string(filename);
        return fs::temp_directory_path() / ".lichtfeld" / "onnx" / std::string(filename);
    }

    bool cached_weight_file_present(const fs::path& path) {
        std::error_code error;
        const auto status = fs::status(path, error);
        if (error == std::errc::no_such_file_or_directory || status.type() == fs::file_type::not_found)
            return false;
        if (error)
            throw fs::filesystem_error("inspect model cache", path, error);
        if (status.type() != fs::file_type::regular) {
            throw lfs::Exception(lfs::make_error({
                .code = lfs::ErrorCode::Unsupported,
                .domain = lfs::ErrorDomain::Preprocess,
                .user_message = "The cache entry is not a weight file",
                .detail = path_to_string(path),
                .detection = LFS_SOURCE_SITE_CURRENT(),
            }));
        }
        return true;
    }

    lfs::Result<fs::path> ensure_cached_model(const std::string_view filename,
                                              const std::string_view url,
                                              const std::string_view expected_hash,
                                              const bool allow_download,
                                              const std::string_view label,
                                              const std::function<bool()>& cancel_requested = {},
                                              const ModelPreparationCallback& progress = {}) {
        try {
            check_download_cancelled(cancel_requested);
            const fs::path path = cached_model_path(filename);
            if (cached_weight_file_present(path)) {
                try {
                    require_sha256(path, expected_hash, std::string("Cached ") + std::string(label), cancel_requested, progress);
                    check_download_cancelled(cancel_requested);
                    return path;
                } catch (const DownloadIntegrityError& e) {
                    if (!allow_download)
                        throw;
                    std::cerr << e.what() << "\n";
                    fs::remove(path);
                    std::cerr << "Removed untrusted cached " << label << "; re-downloading "
                              << path_to_string(path) << "\n";
                }
            }
            if (!allow_download)
                throw std::runtime_error(std::string(label) + " is not cached: " + path_to_string(path));

            std::cout << "Downloading " << label << " weights to " << path_to_string(path) << "\n";
            download_verified_file(url, path, expected_hash,
                                   std::string("Downloaded ") + std::string(label), cancel_requested, progress);
            std::cout << "Verified " << label << " SHA-256: " << expected_hash << "\n";
            return path;
        } catch (const lfs::Exception& e) {
            return e.error();
        } catch (const std::exception& e) {
            // LFS-CENSUS-OK(empty-catch): converts the exception text to a returned Result error.
            return lfs::Result<fs::path>(lfs::make_legacy_error(
                e.what(),
                lfs::LegacyErrorContext{
                    .code = dynamic_cast<const DownloadCancelled*>(&e) ? lfs::ErrorCode::Cancelled : lfs::ErrorCode::Unavailable,
                    .domain = lfs::ErrorDomain::Preprocess,
                    .operation = "ensure_cached_model",
                    .source = LFS_SOURCE_SITE_CURRENT(),
                }));
        }
    }

    lfs::core::nn::WeightFile ensure_default_model(const bool no_download) {
        auto result = lfs::preprocessing::prepare_cached_model(CachedModel::Da3Metric, !no_download);
        if (!result)
            throw lfs::Exception(result.error());
        return std::move(*result);
    }

    Image load_image_rgb(const fs::path& path) {
        auto [pixels, width, height, channels] = lfs::core::load_image_float(path);
        if (!pixels || width <= 0 || height <= 0 || channels <= 0)
            throw std::runtime_error("Failed to load image: " + path_to_string(path));
        Image out;
        out.width = width;
        out.height = height;
        const size_t count = static_cast<size_t>(width) * height;
        out.rgb_hwc.resize(count * 3);
        if (channels == 3) {
            std::memcpy(out.rgb_hwc.data(), pixels, count * 3 * sizeof(float));
        } else {
            for (size_t pixel = 0; pixel < count; ++pixel) {
                const size_t source = pixel * channels;
                const size_t destination = pixel * 3;
                out.rgb_hwc[destination + 0] = pixels[source];
                out.rgb_hwc[destination + 1] = channels > 1 ? pixels[source + 1] : pixels[source];
                out.rgb_hwc[destination + 2] = channels > 2 ? pixels[source + 2] : pixels[source];
            }
        }
        float min_channel = 0.0f;
        float max_channel = 0.0f;
        for (const float v : out.rgb_hwc) {
            if (v > max_channel)
                max_channel = v;
            if (v < min_channel)
                min_channel = v;
        }
        if (min_channel < 0.0f || max_channel > 1.0f) {
            const float scale = max_channel > 255.5f ? 1.0f / 65535.0f
                                : max_channel > 1.5f ? 1.0f / 255.0f
                                                     : 1.0f;
            for (float& channel : out.rgb_hwc)
                channel = std::clamp(channel * scale, 0.0f, 1.0f);
        }
        lfs::core::free_image_float(pixels);
        return out;
    }

    std::vector<uint8_t> load_composed_valid_mask(const std::vector<fs::path>& mask_paths,
                                                  const int target_w,
                                                  const int target_h) {
        if (mask_paths.empty() || target_w <= 0 || target_h <= 0)
            return {};
        const std::size_t pixels = static_cast<std::size_t>(target_w) * target_h;
        std::vector<uint8_t> valid(pixels, 255);
        bool any_loaded = false;
        for (const auto& mp : mask_paths) {
            if (mp.empty())
                continue;
            std::error_code ec;
            if (!fs::is_regular_file(mp, ec) || ec) {
                LOG_WARN("Depth/normal estimation: declared mask {} is missing; failing closed", path_to_string(mp));
                return std::vector<uint8_t>(pixels, 0);
            }
            try {
                auto [data, mw, mh, ch] = lfs::core::load_image_float(mp);
                if (!data || mw <= 0 || mh <= 0 || ch <= 0) {
                    LOG_WARN("Depth/normal estimation: declared mask {} decoded empty; failing closed", path_to_string(mp));
                    return std::vector<uint8_t>(pixels, 0);
                }
                const std::size_t mcount = static_cast<std::size_t>(mw) * mh;
                float max_v = 0.0f;
                for (std::size_t i = 0; i < mcount; ++i)
                    max_v = std::max(max_v, data[i * ch]);
                const float thresh = max_v > 255.5f ? 32767.5f : (max_v > 1.5f ? 127.5f : 0.5f);
                if (mw == target_w && mh == target_h) {
                    for (std::size_t i = 0; i < pixels; ++i) {
                        if (!(data[i * ch] >= thresh))
                            valid[i] = 0;
                    }
                } else {
                    for (int y = 0; y < target_h; ++y) {
                        const int sy = std::min(mh - 1, static_cast<int>((static_cast<int64_t>(y) * mh) / target_h));
                        for (int x = 0; x < target_w; ++x) {
                            const int sx = std::min(mw - 1, static_cast<int>((static_cast<int64_t>(x) * mw) / target_w));
                            const std::size_t si = static_cast<std::size_t>(sy) * mw + sx;
                            if (!(data[si * ch] >= thresh))
                                valid[static_cast<std::size_t>(y) * target_w + x] = 0;
                        }
                    }
                }
                lfs::core::free_image_float(data);
                any_loaded = true;
            } catch (const std::exception& e) {
                LOG_WARN("Depth/normal estimation: failed to load mask {}; failing closed: {}", path_to_string(mp), e.what());
                return std::vector<uint8_t>(pixels, 0);
            }
        }
        return any_loaded ? valid : std::vector<uint8_t>{};
    }

    std::vector<uint8_t> downsample_valid_mask_nn(const std::vector<uint8_t>& src,
                                                  const int src_w, const int src_h,
                                                  const int dst_w, const int dst_h) {
        if (src.empty() || src_w <= 0 || src_h <= 0 || dst_w <= 0 || dst_h <= 0)
            return {};
        if (src_w == dst_w && src_h == dst_h)
            return src;
        std::vector<uint8_t> dst(static_cast<std::size_t>(dst_w) * dst_h, 255);
        for (int y = 0; y < dst_h; ++y) {
            const int sy = std::min(src_h - 1, static_cast<int>((static_cast<int64_t>(y) * src_h) / dst_h));
            for (int x = 0; x < dst_w; ++x) {
                const int sx = std::min(src_w - 1, static_cast<int>((static_cast<int64_t>(x) * src_w) / dst_w));
                dst[static_cast<std::size_t>(y) * dst_w + x] = src[static_cast<std::size_t>(sy) * src_w + sx];
            }
        }
        return dst;
    }

    int resolve_thread_count(int requested_threads) {
        if (requested_threads > 0)
            return requested_threads;
        return static_cast<int>(std::max(1u, std::thread::hardware_concurrency()));
    }

    int round_to_patch_multiple(int value) {
        constexpr int patch = 14;
        return std::max(patch, (value + patch / 2) / patch * patch);
    }

    Image resize_for_inference(const Image& image, int max_side) {
        if (max_side == 0)
            return image;

        int new_width = image.width;
        int new_height = image.height;

        if (std::max(image.width, image.height) > max_side) {
            const float scale = static_cast<float>(max_side) /
                                static_cast<float>(std::max(image.width, image.height));
            new_width = static_cast<int>(std::round(image.width * scale));
            new_height = static_cast<int>(std::round(image.height * scale));
        }

        new_width = round_to_patch_multiple(new_width);
        new_height = round_to_patch_multiple(new_height);

        if (new_width == image.width && new_height == image.height)
            return image;

        Image resized;
        resized.width = new_width;
        resized.height = new_height;
        resized.rgb_hwc.resize(static_cast<std::size_t>(new_width) * new_height * 3);

        lfs::core::resample_bilinear_f32(image.rgb_hwc.data(), image.width, image.height, 3,
                                         resized.rgb_hwc.data(), new_width, new_height);
        return resized;
    }

    std::vector<fs::path> collect_images(const fs::path& images_dir, bool recursive) {
        if (!fs::is_directory(images_dir))
            throw std::runtime_error("Images directory does not exist: " + path_to_string(images_dir));

        std::vector<fs::path> images;
        const auto add_if_image = [&images, &images_dir](const std::filesystem::directory_entry& entry) {
            if (entry.is_regular_file() && is_image_file(entry.path()))
                images.push_back(lfs::core::native_fs::entry_path(images_dir, entry.path()));
        };
        if (recursive) {
            for (std::filesystem::recursive_directory_iterator it(lfs::core::native_fs::traversal_path(images_dir)), end; it != end; ++it)
                add_if_image(*it);
        } else {
            for (std::filesystem::directory_iterator it(lfs::core::native_fs::traversal_path(images_dir)), end; it != end; ++it)
                add_if_image(*it);
        }
        std::sort(images.begin(), images.end());
        return images;
    }

    bool is_same_directory(const fs::path& lhs, const fs::path& rhs) {
        std::error_code ec;
        if (fs::equivalent(lhs, rhs, ec) && !ec)
            return true;
        return lhs.lexically_normal() == rhs.lexically_normal();
    }

    fs::path output_path_for(const fs::path& dataset_root,
                             std::string_view folder,
                             const fs::path& image_path,
                             const fs::path& images_dir,
                             std::string_view extension = ".png") {
        fs::path rel = lfs::io::sidecar_relative_path_normalized(image_path, dataset_root, images_dir);
        if (rel.empty())
            rel = image_path.filename();
        rel.replace_extension(extension);
        return dataset_root / std::string(folder) / rel;
    }

    template <typename PixelT>
    void write_png(const fs::path& path,
                   int width,
                   int height,
                   int channels,
                   const std::vector<PixelT>& data,
                   int png_compression) {
        static_assert(std::is_same_v<PixelT, uint8_t> || std::is_same_v<PixelT, uint16_t>);
        if (channels < 1 || channels > 4)
            throw std::runtime_error("Internal error: invalid image channel count");
        if (data.size() != static_cast<std::size_t>(width) * height * channels)
            throw std::runtime_error("Internal error: image buffer has wrong size");

        fs::create_directories(path.parent_path());
        const int compression = std::clamp(png_compression, 0, 9);
        const int bit_depth = std::is_same_v<PixelT, uint16_t> ? 16 : 8;
        lfs::io::ScopedAtomicOutputFile atomic_output(path);
        if (!lfs::core::save_png(atomic_output.temp_path(), data.data(), width, height, channels, bit_depth, compression))
            throw std::runtime_error("Failed to write image output: " + path_to_string(path));
        if (auto committed = atomic_output.commit(); !committed)
            throw std::runtime_error("Failed to commit image output: " + committed.error().message);
    }

    void write_jpeg_444(const fs::path& path,
                        int width,
                        int height,
                        int channels,
                        const std::vector<uint8_t>& data,
                        int quality = 95) {
        if (channels != 1 && channels != 3)
            throw std::runtime_error("Internal error: invalid JPEG channel count");
        if (data.size() != static_cast<std::size_t>(width) * height * channels)
            throw std::runtime_error("Internal error: image buffer has wrong size");

        fs::create_directories(path.parent_path());
        lfs::io::ScopedAtomicOutputFile atomic_output(path);
        if (!lfs::core::save_jpeg(atomic_output.temp_path(), data.data(), width, height, channels, quality, true))
            throw std::runtime_error("Failed to write JPEG output: " + path_to_string(path));
        if (auto committed = atomic_output.commit(); !committed)
            throw std::runtime_error("Failed to commit JPEG output: " + committed.error().message);
    }

    class NativeDa3Session {
    public:
        explicit NativeDa3Session(const fs::path& lfw_path, const lfs::core::nn::WeightFile* prepared) {
            auto loaded = prepared ? lfs::core::nn::models::Da3Metric::load(*prepared, lfs::core::Device::CUDA)
                                   : lfs::core::nn::models::Da3Metric::load(lfw_path, lfs::core::Device::CUDA);
            if (!loaded)
                throw std::runtime_error("Failed to load native DA3METRIC-LARGE weights from " +
                                         path_to_string(lfw_path) + ": " +
                                         std::string(loaded.error().detail()));
            model_ = std::move(*loaded);
            int device = 0;
            cudaDeviceProp properties{};
            if (cudaGetDevice(&device) != cudaSuccess ||
                cudaGetDeviceProperties(&properties, device) != cudaSuccess) {
                throw std::runtime_error("Failed to query native DA3 CUDA device");
            }
            LOG_INFO("Depth/normal estimation: native DA3METRIC-LARGE on CUDA device {} ({})", device, properties.name);
        }

        lfs::preprocessing::LensFaceBatchGpu run_batch_gpu(
            const lfs::core::Tensor& faces_nchw,
            int64_t num_tokens,
            const std::vector<lfs::core::nn::models::Da3Intrinsics>& batch_intrinsics,
            const bool compute_normal) {
            lfs::core::nn::models::Da3ForwardOptions opts;
            opts.num_tokens = num_tokens;
            opts.batch_intrinsics = batch_intrinsics;
            opts.compute_normal = compute_normal;
            opts.compute_global_desc = false;
            auto result = model_.forward(faces_nchw, opts);
            if (!result)
                throw std::runtime_error("Native DA3METRIC-LARGE batched forward failed: " +
                                         std::string(result.error().detail()));
            return lfs::preprocessing::LensFaceBatchGpu{
                .depth = std::move(result->depth),
                .normals = std::move(result->normal),
                .mask = std::move(result->mask),
            };
        }

        std::vector<HeadMaps> run_pinhole_batch(
            const std::vector<const Image*>& images,
            int64_t num_tokens,
            const std::vector<lfs::core::nn::models::Da3Intrinsics>& batch_intrinsics,
            const bool compute_normal) {
            if (images.empty())
                return {};
            const std::size_t batch = images.size();
            const int width = images.front()->width;
            const int height = images.front()->height;
            const std::size_t pixels = static_cast<std::size_t>(width) * height;
            const std::size_t img_elems = pixels * 3;
            host_hwc_.resize(batch * img_elems);
            for (std::size_t b = 0; b < batch; ++b) {
                std::memcpy(host_hwc_.data() + b * img_elems,
                            images[b]->rgb_hwc.data(),
                            img_elems * sizeof(float));
            }
            const auto hwc_shape = lfs::core::TensorShape(std::vector<std::size_t>{
                batch, static_cast<std::size_t>(height), static_cast<std::size_t>(width), 3});
            if (!hwc_input_.is_valid() || hwc_input_.dtype() != lfs::core::DataType::Float32 ||
                hwc_input_.shape() != hwc_shape) {
                hwc_input_ = lfs::core::Tensor::empty(hwc_shape, lfs::core::Device::CUDA,
                                                      lfs::core::DataType::Float32);
            }
            LFS_CUDA_CHECK(cudaMemcpyAsync(hwc_input_.data_ptr(), host_hwc_.data(),
                                           hwc_input_.bytes(), cudaMemcpyHostToDevice,
                                           hwc_input_.stream()));
            auto nchw = hwc_input_.permute({0, 3, 1, 2}).contiguous();

            lfs::core::nn::models::Da3ForwardOptions opts;
            opts.num_tokens = num_tokens;
            opts.batch_intrinsics = batch_intrinsics;
            opts.compute_normal = compute_normal;
            opts.compute_global_desc = false;
            auto result = model_.forward(nchw, opts);
            if (!result)
                throw std::runtime_error("Native DA3METRIC-LARGE forward failed: " +
                                         std::string(result.error().detail()));

            auto depth_all = result->depth.to(lfs::core::DataType::Float32)
                                 .to(lfs::core::Device::CPU)
                                 .contiguous()
                                 .to_vector();
            auto mask_all = result->mask.to(lfs::core::DataType::Float32)
                                .to(lfs::core::Device::CPU)
                                .contiguous()
                                .to_vector();
            std::vector<float> normal_all;
            if (compute_normal && result->normal.is_valid()) {
                normal_all = result->normal.to(lfs::core::DataType::Float32)
                                 .to(lfs::core::Device::CPU)
                                 .contiguous()
                                 .to_vector();
            }

            std::vector<HeadMaps> out;
            out.reserve(batch);
            for (std::size_t b = 0; b < batch; ++b) {
                const auto d_begin = depth_all.begin() + static_cast<std::ptrdiff_t>(b * pixels);
                const auto m_begin = mask_all.begin() + static_cast<std::ptrdiff_t>(b * pixels);
                HeadMaps item{
                    .mask = {.width = width, .height = height, .values = std::vector<float>(m_begin, m_begin + static_cast<std::ptrdiff_t>(pixels))},
                    .depth = {.width = width, .height = height, .values = std::vector<float>(d_begin, d_begin + static_cast<std::ptrdiff_t>(pixels))},
                    .normals = {.width = width, .height = height, .xyz_hwc = {}},
                };
                if (compute_normal && normal_all.size() >= (b + 1) * pixels * 3) {
                    const auto n_begin = normal_all.begin() + static_cast<std::ptrdiff_t>(b * pixels * 3);
                    item.normals.xyz_hwc.assign(n_begin, n_begin + static_cast<std::ptrdiff_t>(pixels * 3));
                }
                out.push_back(std::move(item));
            }
            return out;
        }

    private:
        lfs::core::nn::models::Da3Metric model_;
        lfs::core::Tensor hwc_input_;
        std::vector<float> host_hwc_;
    };

    std::pair<int, int> native_output_size(const int orig_w, const int orig_h, const int max_side_out) {
        if (orig_w <= 0 || orig_h <= 0 || max_side_out <= 0)
            return {orig_w, orig_h};
        const int longest = std::max(orig_w, orig_h);
        if (longest <= max_side_out)
            return {orig_w, orig_h};
        const double scale = static_cast<double>(max_side_out) / static_cast<double>(longest);
        const int out_w = std::max(1, static_cast<int>(std::lround(orig_w * scale)));
        const int out_h = std::max(1, static_cast<int>(std::lround(orig_h * scale)));
        if (lfs::io::sidecar_dimensions_match_contract(out_w, out_h, orig_w, orig_h))
            return {out_w, out_h};
        return {orig_w, orig_h};
    }

    template <typename PixelT>
    std::vector<PixelT> build_depth_png(const SpatialMap& mask,
                                        const SpatialMap& depth,
                                        int out_width,
                                        int out_height) {
        constexpr long kMaxValue = static_cast<long>(std::numeric_limits<PixelT>::max());
        if (mask.width != depth.width || mask.height != depth.height)
            throw std::runtime_error("Mask and depth outputs have different spatial sizes");

        const std::size_t pixels = static_cast<std::size_t>(depth.width) * depth.height;
        float min_z = std::numeric_limits<float>::infinity();
        float max_z = -std::numeric_limits<float>::infinity();
        std::vector<float> valid_depths;
        valid_depths.reserve(pixels);

        for (std::size_t i = 0; i < pixels; ++i) {
            const float valid = mask.values[i];
            const float z = depth.values[i];
            if (std::isfinite(valid) && valid >= 0.5f && std::isfinite(z) && z > 0.0f) {
                min_z = std::min(min_z, z);
                max_z = std::max(max_z, z);
                valid_depths.push_back(z);
            }
        }

        std::vector<PixelT> low(pixels, 0);
        if (!valid_depths.empty() && std::isfinite(min_z) && std::isfinite(max_z)) {
            // Clip extreme finite sky/background outliers at p99.5 * 1.15 so a single false-positive
            // sky pixel cannot compress the entire foreground dynamic range (P2.3).
            float hi_z = max_z;
            if (valid_depths.size() >= 64) {
                const std::size_t p995_idx = (valid_depths.size() * 995) / 1000;
                std::nth_element(valid_depths.begin(),
                                 valid_depths.begin() + static_cast<std::ptrdiff_t>(p995_idx),
                                 valid_depths.end());
                const float p995 = valid_depths[p995_idx];
                if (std::isfinite(p995) && p995 > min_z) {
                    hi_z = std::min(max_z, std::max(min_z + 1e-3f, p995 * 1.15f));
                }
            }
            const float denom = std::max(hi_z - min_z, 1e-6f);
            for (std::size_t i = 0; i < pixels; ++i) {
                const float valid = mask.values[i];
                const float z = depth.values[i];
                if (std::isfinite(valid) && valid >= 0.5f && std::isfinite(z) && z > 0.0f) {
                    const float t = std::clamp((z - min_z) / denom, 0.0f, 1.0f);
                    const float normalized = 0.02f + 0.98f * t;
                    low[i] = static_cast<PixelT>(std::clamp(std::lround(normalized * kMaxValue), 1l, kMaxValue));
                }
            }
        }

        if (out_width == depth.width && out_height == depth.height)
            return low;

        std::vector<PixelT> out(static_cast<std::size_t>(out_width) * out_height);
        for (int y = 0; y < out_height; ++y) {
            const int sy = std::min(depth.height - 1, static_cast<int>((static_cast<int64_t>(y) * depth.height) / out_height));
            for (int x = 0; x < out_width; ++x) {
                const int sx = std::min(depth.width - 1, static_cast<int>((static_cast<int64_t>(x) * depth.width) / out_width));
                out[static_cast<std::size_t>(y) * out_width + x] =
                    low[static_cast<std::size_t>(sy) * depth.width + sx];
            }
        }
        return out;
    }

    template <typename PixelT>
    std::vector<PixelT> build_normals_png(const SpatialMap& mask,
                                          const VectorMap& normals,
                                          int out_width,
                                          int out_height) {
        constexpr long kMaxValue = static_cast<long>(std::numeric_limits<PixelT>::max());
        constexpr PixelT kNeutral = static_cast<PixelT>((kMaxValue + 1) / 2);
        if (mask.width != normals.width || mask.height != normals.height)
            throw std::runtime_error("Mask and normal outputs have different spatial sizes");

        std::vector<PixelT> low(static_cast<std::size_t>(normals.width) * normals.height * 3, kNeutral);
        for (int y = 0; y < normals.height; ++y) {
            for (int x = 0; x < normals.width; ++x) {
                const std::size_t i = static_cast<std::size_t>(y) * normals.width + x;
                if (!std::isfinite(mask.values[i]) || mask.values[i] < 0.5f)
                    continue;

                for (int c = 0; c < 3; ++c) {
                    const float n = normals.xyz_hwc[i * 3 + c];
                    const float encoded = std::isfinite(n) ? (n * 0.5f + 0.5f) : 0.5f;
                    low[i * 3 + c] = static_cast<PixelT>(std::clamp(std::lround(encoded * kMaxValue), 0l, kMaxValue));
                }
            }
        }

        if (out_width == normals.width && out_height == normals.height)
            return low;

        std::vector<PixelT> out(static_cast<std::size_t>(out_width) * out_height * 3);
        for (int y = 0; y < out_height; ++y) {
            const int sy = std::min(normals.height - 1, static_cast<int>((static_cast<int64_t>(y) * normals.height) / out_height));
            for (int x = 0; x < out_width; ++x) {
                const int sx = std::min(normals.width - 1, static_cast<int>((static_cast<int64_t>(x) * normals.width) / out_width));
                const std::size_t dst = (static_cast<std::size_t>(y) * out_width + x) * 3;
                const std::size_t src = (static_cast<std::size_t>(sy) * normals.width + sx) * 3;
                out[dst + 0] = low[src + 0];
                out[dst + 1] = low[src + 1];
                out[dst + 2] = low[src + 2];
            }
        }
        return out;
    }

    bool needs_depth(lfs::core::param::PreprocessOutputMode mode) {
        return mode == lfs::core::param::PreprocessOutputMode::Depth ||
               mode == lfs::core::param::PreprocessOutputMode::Both;
    }

    bool needs_normals(lfs::core::param::PreprocessOutputMode mode) {
        return mode == lfs::core::param::PreprocessOutputMode::Normals ||
               mode == lfs::core::param::PreprocessOutputMode::Both;
    }

    bool attach_dataset_camera_masks(std::vector<std::shared_ptr<lfs::core::Camera>>& cameras,
                                     const lfs::core::param::PreprocessParameters& params,
                                     const char* context_label) {
        const auto root = fs::absolute(params.dataset_path).lexically_normal();
        const auto folder = (root / params.images_folder).lexically_normal();
        std::vector<lfs::io::CameraMaskLayoutEntry> entries;
        entries.reserve(cameras.size());
        for (const auto& cam : cameras) {
            if (!cam || cam->image_path().empty())
                continue;
            entries.push_back({
                .lookup_name = lfs::io::dataset_mask_lookup_name(
                    cam->image_path(), cam->image_name(), root, folder),
                .camera_id = cam->camera_id(),
                .image_path = cam->image_path(),
            });
        }
        const auto discovered = lfs::io::discover_dataset_camera_masks(root, entries);
        if (!discovered.empty()) {
            auto applied = lfs::io::apply_camera_masks_to_cameras(
                cameras, discovered, root, folder, /*check_dimensions=*/false);
            if (applied) {
                LOG_INFO("{}: attached {} static camera mask(s) across {} cameras",
                         context_label, discovered.size(), *applied);
            } else {
                LOG_WARN("{}: failed to apply camera masks ({})",
                         context_label, applied.error().message);
                return false;
            }
        }
        return true;
    }

    // Fits each camera's depth prior against the COLMAP point cloud once and
    // writes a sidecar next to the depth maps, so depth-loss training skips the
    // per-camera anchor fit at startup. Requires a COLMAP scene; a bare image
    // folder is skipped (the trainer fits and caches it on first run instead).
    void precompute_depth_anchors(const lfs::core::param::PreprocessParameters& params) {
        if (!needs_depth(params.mode)) {
            return;
        }
        try {
            auto loader = lfs::io::Loader::create();
            lfs::io::LoadOptions options;
            options.images_folder = params.images_folder;
            options.load_masks = true;
            auto result = loader->load(params.dataset_path, options);
            if (!result) {
                LOG_INFO("Depth anchors: scene load failed ({}); trainer will fit at startup",
                         result.error().format());
                return;
            }
            auto* scene = std::get_if<lfs::io::LoadedScene>(&result->data);
            if (!scene || !scene->point_cloud || scene->cameras.empty()) {
                LOG_INFO("Depth anchors: no COLMAP point cloud; trainer will fit at startup");
                return;
            }
            if (!attach_dataset_camera_masks(scene->cameras, params, "Depth anchors")) {
                LOG_WARN("Depth anchors: skipping precompute because static camera masks failed to attach");
                return;
            }

            const auto sidecar = lfs::training::depthAnchorSidecarPath(scene->cameras);
            if (sidecar.empty()) {
                LOG_INFO("Depth anchors: no depth priors resolved for any camera; skipping");
                return;
            }

            auto means = scene->point_cloud->means;
            if (!means.is_valid() || means.numel() == 0) {
                LOG_INFO("Depth anchors: empty point cloud; skipping");
                return;
            }
            means = means.to(lfs::core::Device::CUDA);

            const auto fingerprint = lfs::training::computeAnchorFingerprint(means, scene->cameras, -1, 0);

            std::optional<indicators::ProgressBar> anchor_bar;
            lfs::training::DepthAnchorProgress progress;
            if (stdout_is_tty()) {
                anchor_bar.emplace();
                style_progress_bar(*anchor_bar, "Depth anchors ");
                progress = [&anchor_bar](std::size_t done, std::size_t total) {
                    if (total == 0)
                        return;
                    anchor_bar->set_option(indicators::option::PostfixText(std::format("{}/{}", done, total)));
                    anchor_bar->set_progress(done * 100 / total);
                };
            }

            const auto anchors = lfs::training::computeRawDepthAnchors(means, scene->cameras, -1, 0, progress);

            if (anchor_bar && !anchor_bar->is_completed()) {
                anchor_bar->set_progress(100);
                anchor_bar->mark_as_completed();
                std::cout << std::endl;
            }

            if (lfs::training::writeDepthAnchorSidecar(sidecar, anchors, fingerprint)) {
                std::cout << "Depth anchors: wrote " << anchors.size() << " anchors to "
                          << path_to_string(sidecar) << "\n";
            } else {
                LOG_WARN("Depth anchors: failed to write sidecar {}", path_to_string(sidecar));
            }
        } catch (const std::exception& e) {
            LOG_WARN("Depth anchors: precompute failed: {}", e.what());
        }
    }

    bool should_write_output(bool output_requested,
                             bool overwrite,
                             const fs::path& output_path) {
        return output_requested && (overwrite || !fs::is_regular_file(output_path));
    }

    using lfs::preprocessing::PreprocessJob;
    using lfs::preprocessing::PreprocessPlan;

    struct LoadedImage {
        Image original;
        Image inference;
        std::vector<uint8_t> valid_mask; // optional [original.height * original.width] binary validity (>=128 valid)
    };

    using LensSource = lfs::preprocessing::LensCamera;

    // Side of the grid the face estimates are gathered onto before the maps are written.
    constexpr int kLensGridSide = 1024;

    std::string lens_key(const fs::path& path) {
        std::error_code ec;
        const auto canonical = fs::weakly_canonical(path, ec);
        return path_to_string(ec ? path : canonical);
    }

    struct CameraCalibrationSources {
        std::unordered_map<std::string, LensSource> lenses;
        std::unordered_map<std::string, LensSource> pinholes;
        std::unordered_map<std::string, std::vector<fs::path>> all_masks;
        std::unordered_map<std::string, std::vector<fs::path>> aperture_masks;
    };

    // Images with calibrated dataset cameras: non-pinhole lenses are estimated on pinhole faces,
    // while calibrated pinholes supply scaled intrinsics so DA3 depth_to_normal uses true focal lengths.
    // A bare image folder has no cameras and maps to nothing.
    CameraCalibrationSources load_lens_sources(
        const lfs::core::param::PreprocessParameters& params) {
        CameraCalibrationSources sources;
        try {
            auto loader = lfs::io::Loader::create();
            lfs::io::LoadOptions options;
            options.images_folder = params.images_folder;
            options.load_masks = true;
            auto result = loader->load(params.dataset_path, options);
            if (!result)
                return sources;
            auto* scene = std::get_if<lfs::io::LoadedScene>(&result->data);
            if (!scene)
                return sources;
            const auto root = fs::absolute(params.dataset_path).lexically_normal();
            const auto folder = (root / params.images_folder).lexically_normal();
            // Discover and attach static per-camera aperture masks (camera_masks/) so fisheye
            // planning and inference respect physical aperture boundaries (P1.1/P1.2).
            if (!attach_dataset_camera_masks(scene->cameras, params, "Depth/normal estimation")) {
                LOG_WARN("Depth/normal estimation: aborting lens source attachment due to camera mask failure");
                return sources;
            }
            std::unordered_map<std::string, const lfs::core::Camera*> owners;
            const auto claim = [&](const fs::path& path, const lfs::core::Camera* camera) {
                auto [it, inserted] = owners.try_emplace(lens_key(path), camera);
                if (!inserted && it->second && it->second != camera) {
                    LOG_WARN("Multiple cameras match {}; estimating the raw image", it->first);
                    it->second = nullptr;
                }
            };
            for (const auto& cam : scene->cameras) {
                if (!cam || cam->image_path().empty())
                    continue;
                claim(cam->image_path(), cam.get());
                const auto image = fs::absolute(cam->image_path()).lexically_normal();
                const auto in_folder = image.lexically_relative(folder);
                const auto in_dataset = image.lexically_relative(root);
                if ((!in_folder.empty() && *in_folder.begin() != "..") ||
                    !in_dataset.has_parent_path() || *in_dataset.begin() == "..")
                    continue;
                const auto alternate = folder / in_dataset.lexically_relative(*in_dataset.begin());
                std::error_code ec;
                if (fs::is_regular_file(alternate, ec))
                    claim(alternate, cam.get());
            }
            for (const auto& [key, cam] : owners) {
                if (!cam)
                    continue;
                auto mask_paths = cam->all_mask_paths();
                if (!mask_paths.empty())
                    sources.all_masks.emplace(key, std::move(mask_paths));
                auto ap_paths = cam->extra_mask_paths();
                if (!ap_paths.empty())
                    sources.aperture_masks.emplace(key, std::move(ap_paths));
                const auto model = cam->camera_model_type();
                if (model == lfs::core::CameraModelType::ORTHO)
                    continue;
                auto lens = lfs::preprocessing::make_lens_camera(*cam);
                if (model == lfs::core::CameraModelType::PINHOLE) {
                    if (lens.width > 0 && lens.height > 0 && lens.fx > 0.0f && lens.fy > 0.0f) {
                        sources.pinholes.emplace(key, lens);
                    }
                    continue;
                }
                // A lens with no face to estimate on would end the whole batch; its image is estimated as it is.
                try {
                    (void)lfs::preprocessing::plan_lens_faces(lens, 1);
                } catch (const std::exception& e) {
                    LOG_WARN("{}: {}; estimating the raw image", key, e.what());
                    continue;
                }
                sources.lenses.emplace(key, lens);
            }
        } catch (const std::exception& e) {
            LOG_WARN("Lens cameras unavailable ({}); estimating on the raw images", e.what());
        }
        return sources;
    }

    lfs::preprocessing::LensCamera lens_at(const LensSource& lens, const int width, const int height) {
        const float sx = static_cast<float>(width) / static_cast<float>(lens.width);
        const float sy = static_cast<float>(height) / static_cast<float>(lens.height);
        return {
            .projection = lens.projection,
            .fx = lens.fx * sx,
            .fy = lens.fy * sy,
            .cx = lens.cx * sx,
            .cy = lens.cy * sy,
            .width = width,
            .height = height,
        };
    }

    // Ray distances go directly into depth, which build_depth_png writes.
    HeadMaps lens_head_maps(const lfs::preprocessing::LensPriors& priors) {
        const std::size_t pixels = static_cast<std::size_t>(priors.width) * priors.height;
        HeadMaps maps{
            .mask = {.width = priors.width, .height = priors.height, .values = std::vector<float>(pixels, 0.0f)},
            .depth = {.width = priors.width, .height = priors.height, .values = priors.distance},
            .normals = {.width = priors.width, .height = priors.height, .xyz_hwc = priors.normal},
        };
        if (priors.distance.size() == pixels) {
            for (std::size_t p = 0; p < pixels; ++p) {
                if (priors.distance[p] > 0.0f) {
                    maps.mask.values[p] = 1.0f;
                }
            }
        } else if (priors.normal.size() == pixels * 3) {
            for (std::size_t p = 0; p < pixels; ++p) {
                const float nx = priors.normal[3 * p + 0];
                const float ny = priors.normal[3 * p + 1];
                const float nz = priors.normal[3 * p + 2];
                if (nx * nx + ny * ny + nz * nz > 1e-6f) {
                    maps.mask.values[p] = 1.0f;
                }
            }
        }
        return maps;
    }

    constexpr std::ptrdiff_t kMaxPendingWrites = 12;
    constexpr std::size_t kPrefetchDepth = 8;
    constexpr std::size_t kPinholeBatchSize = 4;

    class PreprocessProgressBar {
    public:
        explicit PreprocessProgressBar(std::size_t total) : total_(total) {
            style_progress_bar(bar_, "Preprocessing ");
        }

        void report(std::size_t done, const std::string& name, double inference_ms) {
            bar_.set_option(indicators::option::PostfixText(
                std::format("{}/{} {} {:.0f} ms/img", done, total_, name, inference_ms)));
            bar_.set_progress(done * 100 / total_);
        }

        void complete() {
            if (!bar_.is_completed()) {
                bar_.set_progress(100);
                bar_.mark_as_completed();
                std::cout << std::endl;
            }
        }

        ~PreprocessProgressBar() {
            if (!bar_.is_completed()) {
                bar_.mark_as_completed();
                std::cout << std::endl;
            }
        }

    private:
        indicators::ProgressBar bar_;
        std::size_t total_;
    };

    std::vector<fs::path> resolve_explicit_images(const std::vector<fs::path>& image_paths) {
        std::unordered_set<std::string> seen;
        seen.reserve(image_paths.size());
        std::vector<fs::path> images;
        images.reserve(image_paths.size());
        for (const auto& raw_path : image_paths) {
            if (raw_path.empty())
                continue;
            std::error_code ec;
            const fs::path abs = fs::absolute(raw_path, ec);
            if (ec)
                continue;
            const fs::path abs_path = fs::display_path(abs).lexically_normal();
            if (!fs::is_regular_file(abs_path, ec) || ec)
                continue;
            const fs::path canon = fs::weakly_canonical(abs_path, ec);
            const std::string key = path_to_string(ec ? abs_path : canon);
            if (seen.insert(key).second)
                images.push_back(abs_path);
        }
        if (images.empty())
            throw std::runtime_error("None of the requested image_paths exist");
        std::sort(images.begin(), images.end());
        return images;
    }

    void print_plan_summary(const lfs::core::param::PreprocessParameters& params,
                            const PreprocessPlan& plan,
                            const fs::path* model_path) {
        if (model_path)
            std::cout << "Model: " << path_to_string(*model_path) << "\n";
        std::cout << "Images: " << plan.images.size() << " under " << path_to_string(plan.images_dir) << "\n";
        std::cout << "Threads: " << resolve_thread_count(params.threads) << "\n";
        std::cout << "PNG compression: " << params.png_compression << "\n";
        std::cout << "Inference backend: " << backend_name(params.inference_backend) << "\n";
    }

    void process_dataset(const lfs::core::param::PreprocessParameters& params,
                         const fs::path& model_path,
                         const PreprocessPlan& plan,
                         const lfs::preprocessing::PreprocessProgressCallback& progress,
                         std::optional<lfs::core::nn::WeightFile> prepared) {
        if (!progress)
            print_plan_summary(params, plan, &model_path);

        int cuda_devices = 0;
        if (cudaGetDeviceCount(&cuda_devices) != cudaSuccess || cuda_devices <= 0) {
            throw std::runtime_error("Native DA3METRIC-LARGE inference requires a CUDA device");
        }

        NativeDa3Session native_session(model_path, prepared ? &*prepared : nullptr);
        prepared.reset();
        if (!progress)
            std::cout << "Weights: " << path_to_string(model_path) << "\n";

        const auto cal_sources = load_lens_sources(params);
        const auto& lenses = cal_sources.lenses;
        const auto& pinholes = cal_sources.pinholes;
        if (!lenses.empty())
            LOG_INFO("Depth/normal estimation: {} images with a non-pinhole lens are estimated on pinhole faces",
                     lenses.size());
        if (!pinholes.empty())
            LOG_INFO("Depth/normal estimation: using calibrated pinhole intrinsics for {} images",
                     pinholes.size());

        const int face_size = round_to_patch_multiple(params.max_side > 0 ? params.max_side : 518);
        std::unordered_map<std::string, std::vector<lfs::preprocessing::LensFace>> face_plan_cache;
        const auto cached_faces_for = [&](const lfs::preprocessing::LensCamera& src,
                                          const std::string& key) -> const std::vector<lfs::preprocessing::LensFace>& {
            std::string ap_sig;
            const auto ap_it = cal_sources.aperture_masks.find(key);
            if (ap_it != cal_sources.aperture_masks.end()) {
                for (const auto& p : ap_it->second) {
                    ap_sig += '|';
                    ap_sig += path_to_string(p);
                }
            }
            const std::string cache_key = std::format(
                "{}:{:.4f}:{:.4f}:{:.4f}:{:.4f}:{}x{}:{}:{:.6f}:{:.6f}:{:.6f}:{:.6f}{}",
                src.projection.model, src.fx, src.fy, src.cx, src.cy, src.width, src.height,
                face_size, src.projection.radial[0], src.projection.radial[1],
                src.projection.radial[2], src.projection.radial[3], ap_sig);
            auto [it, inserted] = face_plan_cache.try_emplace(cache_key);
            if (inserted) {
                std::vector<uint8_t> ap_mask;
                if (ap_it != cal_sources.aperture_masks.end() && !ap_it->second.empty()) {
                    ap_mask = load_composed_valid_mask(ap_it->second, src.width, src.height);
                }
                it->second = lfs::preprocessing::plan_lens_faces(
                    src, face_size,
                    ap_mask.empty() ? nullptr : ap_mask.data(),
                    ap_mask.empty() ? 0 : src.width,
                    ap_mask.empty() ? 0 : src.height);
                LOG_INFO("Depth/normal estimation: planned {} pinhole face(s) for lens model={} ({}x{}, aperture_mask={})",
                         it->second.size(), src.projection.model, src.width, src.height,
                         ap_mask.empty() ? "none" : "yes");
            }
            return it->second;
        };

        const auto pinhole_intrinsics_for =
            [&](const std::string& key, const LoadedImage& loaded) -> lfs::core::nn::models::Da3Intrinsics {
            if (const auto pin = pinholes.find(key); pin != pinholes.end() &&
                                                     loaded.original.width > 0 && loaded.original.height > 0 &&
                                                     pin->second.width > 0 && pin->second.height > 0) {
                const double img_aspect =
                    static_cast<double>(loaded.original.width) / static_cast<double>(loaded.original.height);
                const double cal_aspect =
                    static_cast<double>(pin->second.width) / static_cast<double>(pin->second.height);
                if (std::abs(img_aspect - cal_aspect) <= 0.01 * cal_aspect) {
                    const auto scaled = lens_at(pin->second, loaded.inference.width, loaded.inference.height);
                    return {scaled.fx, scaled.fy, scaled.cx, scaled.cy};
                }
            }
            return {};
        };

        const auto estimate_lens = [&](const PreprocessJob& job, const LoadedImage& loaded,
                                       const LensSource& lens_src, const std::string& key) -> HeadMaps {
            const Image& original = loaded.original;
            const auto src_cam = lens_at(lens_src, original.width, original.height);
            const double grid_scale =
                std::min(1.0, static_cast<double>(kLensGridSide) / std::max(original.width, original.height));
            const auto grid_cam = lens_at(
                lens_src,
                std::max(1, static_cast<int>(std::lround(original.width * grid_scale))),
                std::max(1, static_cast<int>(std::lround(original.height * grid_scale))));
            const auto& faces = cached_faces_for(src_cam, key);
            const std::vector<uint8_t>* src_mask_ptr =
                loaded.valid_mask.empty() ? nullptr : &loaded.valid_mask;
            std::vector<uint8_t> grid_mask;
            if (src_mask_ptr != nullptr) {
                grid_mask = downsample_valid_mask_nn(
                    *src_mask_ptr, original.width, original.height, grid_cam.width, grid_cam.height);
            }
            const auto priors = lfs::preprocessing::estimate_lens_priors_gpu(
                original.rgb_hwc, src_cam, grid_cam, faces,
                job.write_depth, job.write_normals,
                [&](const lfs::core::Tensor& faces_nchw,
                    const std::vector<lfs::preprocessing::LensFace>& chunk_faces) {
                    std::vector<lfs::core::nn::models::Da3Intrinsics> face_ks;
                    face_ks.reserve(chunk_faces.size());
                    for (const auto& face : chunk_faces) {
                        const float half = 0.5f * static_cast<float>(face.size);
                        face_ks.push_back({face.focal, face.focal, half, half});
                    }
                    return native_session.run_batch_gpu(
                        faces_nchw, params.num_tokens, face_ks, job.write_normals);
                },
                6, src_mask_ptr, grid_mask.empty() ? nullptr : &grid_mask);
            return lens_head_maps(priors);
        };

        std::vector<std::string> job_keys;
        job_keys.reserve(plan.jobs.size());
        std::vector<bool> job_is_lens;
        job_is_lens.reserve(plan.jobs.size());
        std::size_t n_lens_jobs = 0, n_pinhole_jobs = 0, n_raw_jobs = 0;
        for (const auto& job : plan.jobs) {
            auto key = lens_key(job.image_path);
            const bool is_l = lenses.contains(key);
            job_is_lens.push_back(is_l);
            if (is_l)
                ++n_lens_jobs;
            else if (pinholes.contains(key))
                ++n_pinhole_jobs;
            else
                ++n_raw_jobs;
            job_keys.push_back(std::move(key));
        }
        LOG_INFO("Depth/normal job routing: total={} calibrated_lens={} calibrated_pinhole={} raw_fallback={} masked={}",
                 plan.jobs.size(), n_lens_jobs, n_pinhole_jobs, n_raw_jobs, cal_sources.all_masks.size());
        if (n_raw_jobs > 0 && n_lens_jobs > 0) {
            LOG_WARN("Depth/normal job routing: {} image(s) fell back to raw uncalibrated inference alongside {} lens job(s)",
                     n_raw_jobs, n_lens_jobs);
        }

        const auto load_job = [&params, &cal_sources](const PreprocessJob& job, const bool is_lens,
                                                      const std::string& key) {
            LoadedImage loaded{.original = load_image_rgb(job.image_path)};
            if (is_lens) {
                if (const auto mit = cal_sources.all_masks.find(key);
                    mit != cal_sources.all_masks.end() && !mit->second.empty()) {
                    loaded.valid_mask = load_composed_valid_mask(
                        mit->second, loaded.original.width, loaded.original.height);
                }
            } else {
                loaded.inference = resize_for_inference(loaded.original, params.max_side);
            }
            return loaded;
        };

        std::counting_semaphore<kMaxPendingWrites> write_slots(kMaxPendingWrites);
        std::deque<std::future<void>> writes;

        std::optional<PreprocessProgressBar> bar;
        if (!progress && stdout_is_tty() && !plan.jobs.empty())
            bar.emplace(plan.jobs.size());

        std::deque<std::future<LoadedImage>> pending_loads;
        std::size_t next_load = 0;
        const auto top_up_loads = [&] {
            while (next_load < plan.jobs.size() && pending_loads.size() < kPrefetchDepth) {
                pending_loads.push_back(std::async(std::launch::async, load_job,
                                                   std::cref(plan.jobs[next_load]),
                                                   job_is_lens[next_load],
                                                   std::cref(job_keys[next_load])));
                ++next_load;
            }
        };
        top_up_loads();

        const auto enqueue_write = [&](const std::size_t idx,
                                       const LoadedImage& loaded,
                                       std::shared_ptr<const HeadMaps> outputs,
                                       const double inference_ms) {
            const PreprocessJob& job = plan.jobs[idx];
            const std::string image_filename = path_to_string(job.image_path.filename());
            if (bar)
                bar->report(idx + 1, image_filename, inference_ms);
            else if (!progress)
                std::cout << "  inference " << inference_ms << " ms\n";
            if (progress)
                progress(idx + 1, plan.jobs.size(), image_filename);

            while (!writes.empty() && writes.front().wait_for(std::chrono::seconds(0)) == std::future_status::ready) {
                writes.front().get();
                writes.pop_front();
            }

            const int head_max_side = std::max(outputs->mask.width, outputs->mask.height);
            const auto [out_w, out_h] = native_output_size(loaded.original.width, loaded.original.height, head_max_side);
            write_slots.acquire();
            writes.push_back(std::async(
                std::launch::async,
                [&job, &params, &write_slots, outputs = std::move(outputs), out_w, out_h] {
                    struct SlotRelease {
                        std::counting_semaphore<kMaxPendingWrites>& slots;
                        ~SlotRelease() { slots.release(); }
                    } release{write_slots};

                    if (job.write_depth) {
                        if (params.bit_depth == 16) {
                            const auto depth = build_depth_png<uint16_t>(outputs->mask, outputs->depth, out_w, out_h);
                            write_png(job.depth_path, out_w, out_h, 1, depth, params.png_compression);
                        } else {
                            const auto depth = build_depth_png<uint8_t>(outputs->mask, outputs->depth, out_w, out_h);
                            write_png(job.depth_path, out_w, out_h, 1, depth, params.png_compression);
                        }
                    }
                    if (job.write_normals) {
                        const auto normals = build_normals_png<uint8_t>(outputs->mask, outputs->normals, out_w, out_h);
                        write_jpeg_444(job.normals_path, out_w, out_h, 3, normals, 95);
                        if (params.overwrite) {
                            auto legacy_png = job.normals_path;
                            legacy_png.replace_extension(".png");
                            std::error_code legacy_ec;
                            if (legacy_png != job.normals_path &&
                                fs::is_regular_file(legacy_png, legacy_ec) && !legacy_ec) {
                                fs::remove(legacy_png, legacy_ec);
                            }
                        }
                    }
                }));
        };

        std::optional<LoadedImage> buffered_loaded;
        std::size_t buffered_index = 0;
        const auto pop_loaded = [&](const std::size_t idx) -> LoadedImage {
            if (buffered_loaded.has_value() && buffered_index == idx) {
                LoadedImage out = std::move(*buffered_loaded);
                buffered_loaded.reset();
                return out;
            }
            LoadedImage out = pending_loads.front().get();
            pending_loads.pop_front();
            top_up_loads();
            return out;
        };

        std::size_t i = 0;
        while (i < plan.jobs.size()) {
            if (job_is_lens[i]) {
                const PreprocessJob& job = plan.jobs[i];
                if (!bar && !progress) {
                    std::cout << "[" << (i + 1) << "/" << plan.jobs.size() << "] "
                              << path_to_string(job.image_path) << "\n";
                }
                const LoadedImage loaded = pop_loaded(i);
                const auto inference_start = std::chrono::steady_clock::now();
                auto outputs = std::make_shared<const HeadMaps>(
                    estimate_lens(job, loaded, lenses.at(job_keys[i]), job_keys[i]));
                const double inference_ms =
                    std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - inference_start).count();
                enqueue_write(i, loaded, std::move(outputs), inference_ms);
                ++i;
                continue;
            }

            // Batch consecutive pinhole jobs that share the same inference size and normal requirement.
            std::vector<std::size_t> batch_indices;
            std::vector<LoadedImage> batch_loaded;
            batch_indices.reserve(kPinholeBatchSize);
            batch_loaded.reserve(kPinholeBatchSize);
            const bool batch_normals = plan.jobs[i].write_normals;
            int batch_w = 0;
            int batch_h = 0;
            while (i < plan.jobs.size() && !job_is_lens[i] &&
                   batch_indices.size() < kPinholeBatchSize &&
                   plan.jobs[i].write_normals == batch_normals) {
                LoadedImage candidate = pop_loaded(i);
                if (batch_indices.empty()) {
                    batch_w = candidate.inference.width;
                    batch_h = candidate.inference.height;
                } else if (candidate.inference.width != batch_w || candidate.inference.height != batch_h) {
                    buffered_loaded = std::move(candidate);
                    buffered_index = i;
                    break;
                }
                batch_indices.push_back(i);
                batch_loaded.push_back(std::move(candidate));
                ++i;
            }

            if (!bar && !progress) {
                for (const std::size_t idx : batch_indices) {
                    std::cout << "[" << (idx + 1) << "/" << plan.jobs.size() << "] "
                              << path_to_string(plan.jobs[idx].image_path) << "\n";
                }
            }

            std::vector<const Image*> batch_imgs;
            std::vector<lfs::core::nn::models::Da3Intrinsics> batch_ks;
            batch_imgs.reserve(batch_indices.size());
            batch_ks.reserve(batch_indices.size());
            for (std::size_t b = 0; b < batch_indices.size(); ++b) {
                batch_imgs.push_back(&batch_loaded[b].inference);
                batch_ks.push_back(pinhole_intrinsics_for(job_keys[batch_indices[b]], batch_loaded[b]));
            }

            const auto inference_start = std::chrono::steady_clock::now();
            auto batch_outputs = native_session.run_pinhole_batch(
                batch_imgs, params.num_tokens, batch_ks, batch_normals);
            const double per_img_ms =
                std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - inference_start).count() /
                static_cast<double>(batch_indices.size());

            for (std::size_t b = 0; b < batch_indices.size(); ++b) {
                enqueue_write(batch_indices[b], batch_loaded[b],
                              std::make_shared<const HeadMaps>(std::move(batch_outputs[b])),
                              per_img_ms);
            }
        }

        for (auto& write : writes)
            write.get();

        if (bar)
            bar->complete();
        if (!progress)
            std::cout << "Done. processed=" << plan.jobs.size() << " skipped=" << plan.skipped << "\n";
    }

    lfs::preprocessing::PreprocessRunResult execute_preprocess(
        const lfs::core::param::PreprocessParameters& params,
        const lfs::preprocessing::PreprocessProgressCallback& progress) {
        lfs::preprocessing::PreprocessRunResult result;
        try {
            if (params.download_only) {
                fs::path model_path = params.model_path;
                if (model_path.empty()) {
                    (void)ensure_default_model(params.no_download);
                    model_path = cached_model_path(model_descriptor(CachedModel::Da3Metric).filename);
                }
                if (!progress)
                    std::cout << "Cached model: " << path_to_string(model_path) << "\n";
                return result;
            }

            const PreprocessPlan plan = lfs::preprocessing::build_preprocess_plan(params);
            result.skipped = plan.skipped;
            if (plan.jobs.empty()) {
                if (!progress) {
                    print_plan_summary(params, plan, nullptr);
                    std::cout << "No outputs need preprocessing; model inference skipped.\n";
                }
                precompute_depth_anchors(params);
                if (!progress)
                    std::cout << "Done. processed=0 skipped=" << plan.skipped << "\n";
                return result;
            }

            std::optional<lfs::core::nn::WeightFile> prepared_weights;
            fs::path model_path = params.model_path;
            if (model_path.empty()) {
                prepared_weights = ensure_default_model(params.no_download);
                model_path = cached_model_path(model_descriptor(CachedModel::Da3Metric).filename);
            }

            if (!prepared_weights && !fs::is_regular_file(model_path))
                throw std::runtime_error("Model file does not exist: " + path_to_string(model_path));

            process_dataset(params, model_path, plan, progress, std::move(prepared_weights));
            result.processed = plan.jobs.size();
            precompute_depth_anchors(params);
            return result;
        } catch (const std::exception& e) {
            result.ok = false;
            result.error = e.what();
            return result;
        }
    }

} // namespace

namespace lfs::preprocessing {

    std::optional<LensCamera> lookup_lens_source(const core::param::PreprocessParameters& params,
                                                 const fs::path& image_path) {
        const auto sources = load_lens_sources(params);
        const auto it = sources.lenses.find(lens_key(image_path));
        return it == sources.lenses.end() ? std::nullopt : std::optional{it->second};
    }

    std::optional<LensCamera> lookup_pinhole_source(const core::param::PreprocessParameters& params,
                                                    const fs::path& image_path) {
        const auto sources = load_lens_sources(params);
        const auto it = sources.pinholes.find(lens_key(image_path));
        return it == sources.pinholes.end() ? std::nullopt : std::optional{it->second};
    }

    std::span<const ModelDescriptor> model_catalog() { return kModelCatalog; }

    lfs::Result<ModelCacheState> inspect_cached_model(const CachedModel model) {
        try {
            const auto& descriptor = model_descriptor(model);
            ModelCacheState state;
            state.path = cached_model_path(descriptor.filename);
            auto operation = core::nn::WeightFile::source_operation(cached_model_path(descriptor.filename));
            std::unique_lock lock(*operation, std::try_to_lock);
            state.busy = !lock.owns_lock();
            if (state.busy)
                return state;
            state.present = cached_weight_file_present(state.path);
            if (state.present) {
                state.bytes = fs::file_size(state.path);
            }
            return state;
        } catch (const lfs::Exception& error) {
            return error.error();
        } catch (const std::exception& error) {
            return lfs::make_error({.code = lfs::ErrorCode::Unavailable,
                                    .domain = lfs::ErrorDomain::Preprocess,
                                    .user_message = "Cannot inspect model cache",
                                    .detail = error.what(),
                                    .detection = LFS_SOURCE_SITE_CURRENT()});
        }
    }

    lfs::Result<core::nn::WeightFile> prepare_cached_model(
        const CachedModel model, const bool allow_download, const std::function<bool()>& cancel_requested,
        const ModelPreparationCallback& progress, const ModelPreparationMode mode) {
        try {
            check_download_cancelled(cancel_requested);
            const auto& descriptor = model_descriptor(model);
            auto operation = core::nn::WeightFile::source_operation(cached_model_path(descriptor.filename));
            if (progress)
                progress(ModelPreparationPhase::Waiting, 0, 0);
            std::unique_lock lock(*operation, std::defer_lock);
            while (!lock.try_lock_for(std::chrono::milliseconds(50)))
                check_download_cancelled(cancel_requested);
            check_download_cancelled(cancel_requested);
            auto result = ensure_cached_model(
                descriptor.filename, descriptor.url, descriptor.sha256,
                mode == ModelPreparationMode::Acquire && allow_download,
                descriptor.name, cancel_requested, progress);
            if (!result)
                return result.error();
            return core::nn::WeightFile::open(*result);
        } catch (const lfs::Exception& error) {
            return error.error();
        } catch (const std::exception& error) {
            return lfs::make_error({.code = dynamic_cast<const DownloadCancelled*>(&error) ? lfs::ErrorCode::Cancelled : lfs::ErrorCode::Unavailable,
                                    .domain = lfs::ErrorDomain::Preprocess,
                                    .user_message = "Cannot prepare model weights",
                                    .detail = error.what(),
                                    .detection = LFS_SOURCE_SITE_CURRENT()});
        }
    }

    lfs::Result<bool> remove_cached_model(const CachedModel model) {
        try {
            const auto& descriptor = model_descriptor(model);
            auto operation = core::nn::WeightFile::source_operation(cached_model_path(descriptor.filename));
            std::unique_lock lock(*operation, std::try_to_lock);
            if (!lock.owns_lock()) {
                return lfs::make_error({.code = lfs::ErrorCode::FailedPrecondition,
                                        .domain = lfs::ErrorDomain::Preprocess,
                                        .user_message = "Model preparation is active",
                                        .detail = std::string(descriptor.name),
                                        .detection = LFS_SOURCE_SITE_CURRENT()});
            }
            const auto path = cached_model_path(descriptor.filename);
            if (!cached_weight_file_present(path))
                return false;
            return fs::remove(path);
        } catch (const lfs::Exception& error) {
            return error.error();
        } catch (const std::exception& error) {
            return lfs::make_error({.code = lfs::ErrorCode::Unavailable,
                                    .domain = lfs::ErrorDomain::Preprocess,
                                    .user_message = "Cannot remove cached model",
                                    .detail = error.what(),
                                    .detection = LFS_SOURCE_SITE_CURRENT()});
        }
    }

    lfs::Result<core::nn::WeightFile> ensure_da3_weights(
        const bool allow_download,
        const std::function<bool()>& cancel_requested,
        const ModelPreparationCallback& progress) {
        return prepare_cached_model(CachedModel::Da3Metric, allow_download, cancel_requested, progress);
    }

    lfs::Result<core::nn::WeightFile> ensure_anycalib_weights(
        const bool allow_download,
        const std::function<bool()>& cancel_requested,
        const ModelPreparationCallback& progress) {
        return prepare_cached_model(CachedModel::AnyCalib, allow_download, cancel_requested, progress);
    }

    lfs::Result<core::nn::WeightFile> ensure_lpips_weights(const bool allow_download) {
        return prepare_cached_model(CachedModel::Lpips, allow_download);
    }

    lfs::Result<core::nn::WeightFile> ensure_sam2_weights(
        const bool allow_download,
        const std::function<bool()>& cancel_requested,
        const ModelPreparationCallback& progress) {
        return prepare_cached_model(CachedModel::Sam2, allow_download, cancel_requested, progress);
    }

    lfs::Result<core::nn::WeightFile> ensure_llmdet_weights(
        const bool allow_download,
        const std::function<bool()>& cancel_requested,
        const ModelPreparationCallback& progress) {
        return prepare_cached_model(CachedModel::LlmDet, allow_download, cancel_requested, progress);
    }

    PreprocessPlan build_preprocess_plan(const lfs::core::param::PreprocessParameters& params) {
        PreprocessPlan plan;
        plan.dataset_root = lfs::io::normalize_absolute_dir_path(params.dataset_path);
        std::error_code ec;
        if (fs::is_regular_file(plan.dataset_root, ec))
            plan.dataset_root = lfs::io::normalize_dir_path(plan.dataset_root.parent_path());
        plan.images_dir = lfs::io::normalize_dir_path(
            plan.dataset_root / lfs::core::utf8_to_path(params.images_folder));

        if (!params.image_paths.empty()) {
            plan.images = resolve_explicit_images(params.image_paths);
            if (!fs::is_directory(plan.images_dir))
                plan.images_dir = plan.dataset_root;
        } else {
            // Flat COLMAP exports keep the images next to the sparse model files. Scan the
            // root non-recursively there so generated depth/normals outputs are never
            // picked up as inputs on a rerun.
            bool flat_layout = is_same_directory(plan.images_dir, plan.dataset_root);
            if (!flat_layout && !fs::is_directory(plan.images_dir) &&
                fs::is_directory(plan.dataset_root) &&
                !collect_images(plan.dataset_root, false).empty()) {
                std::cout << "Images folder '" << params.images_folder
                          << "' not found; using images in the dataset root (flat layout)\n";
                flat_layout = true;
            }
            if (flat_layout)
                plan.images_dir = plan.dataset_root;

            plan.images = collect_images(plan.images_dir, !flat_layout);
            if (plan.images.empty())
                throw std::runtime_error("No images found under " + path_to_string(plan.images_dir));
        }

        plan.jobs.reserve(plan.images.size());
        for (const auto& image_path : plan.images) {
            PreprocessJob job{
                .image_path = image_path,
                .depth_path = output_path_for(plan.dataset_root, params.depth_folder, image_path, plan.images_dir, ".png"),
                .normals_path = output_path_for(plan.dataset_root, params.normals_folder, image_path, plan.images_dir, ".jpg"),
            };
            job.write_depth = should_write_output(needs_depth(params.mode), params.overwrite, job.depth_path);
            auto legacy_normals_png = job.normals_path;
            legacy_normals_png.replace_extension(".png");
            std::error_code legacy_ec;
            job.write_normals = should_write_output(needs_normals(params.mode), params.overwrite, job.normals_path) &&
                                (params.overwrite || !fs::is_regular_file(legacy_normals_png, legacy_ec));
            if (job.write_depth || job.write_normals)
                plan.jobs.push_back(std::move(job));
        }
        plan.skipped = plan.images.size() - plan.jobs.size();
        return plan;
    }

    PreprocessRunResult run_preprocess_ex(const lfs::core::param::PreprocessParameters& params,
                                          const PreprocessProgressCallback& progress) {
        return execute_preprocess(params, progress);
    }

    int run_preprocess(const lfs::core::param::PreprocessParameters& params) {
        // The standalone CLI bypasses training's logger setup.
        if (!lfs::core::Logger::get().is_ready())
            lfs::core::Logger::get().init();
        const auto result = run_preprocess_ex(params, {});
        if (!result.ok) {
            std::cerr << "preprocess: " << result.error << "\n";
            return 1;
        }
        return 0;
    }

} // namespace lfs::preprocessing
