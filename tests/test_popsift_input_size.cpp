#include <gtest/gtest.h>

#include <popsift/features.h>
#include <popsift/popsift.h>
#include <popsift/sift_conf.h>
#include <popsift/sift_extremum.h>

#include <cuda_runtime.h>

#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wmissing-field-initializers"
#pragma GCC diagnostic ignored "-Wunused-function"
#define STB_IMAGE_IMPLEMENTATION
#define STBI_ONLY_PNG
#include <stb_image.h>
#pragma GCC diagnostic pop

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {
    struct GrayImage {
        int width = 0;
        int height = 0;
        std::vector<float> pixels;
    };

    struct Extracted {
        int features = 0;
        int descriptors = 0;
        uint64_t hash = 0;
    };

    struct DeviceBuffer {
        float* data = nullptr;

        DeviceBuffer() = default;
        DeviceBuffer(const DeviceBuffer&) = delete;
        DeviceBuffer& operator=(const DeviceBuffer&) = delete;
        DeviceBuffer(DeviceBuffer&& other) noexcept : data(other.data) { other.data = nullptr; }
        DeviceBuffer& operator=(DeviceBuffer&& other) noexcept {
            if (this != &other) {
                reset();
                data = other.data;
                other.data = nullptr;
            }
            return *this;
        }
        ~DeviceBuffer() { reset(); }

        void reset() {
            if (data != nullptr) {
                cudaFree(data);
                data = nullptr;
            }
        }
    };

    void checkCuda(cudaError_t error, const char* what) {
        if (error != cudaSuccess)
            throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(error));
    }

    GrayImage readPgm(const char* path) {
        std::ifstream input(path, std::ios::binary);
        std::string magic;
        int width = 0;
        int height = 0;
        int maximum = 0;
        input >> magic >> width >> height >> maximum;
        if (!input || magic != "P5" || width <= 0 || height <= 0 || maximum != 255)
            throw std::runtime_error("Expected an 8-bit binary PGM image");
        input.get();
        std::vector<unsigned char> bytes(static_cast<size_t>(width) * static_cast<size_t>(height));
        input.read(reinterpret_cast<char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
        if (!input)
            throw std::runtime_error("PGM image data is incomplete");
        GrayImage image;
        image.width = width;
        image.height = height;
        image.pixels.resize(bytes.size());
        for (size_t i = 0; i < bytes.size(); ++i)
            image.pixels[i] = static_cast<float>(bytes[i]) / 255.f;
        return image;
    }

    GrayImage readCommittedCrop() {
        const auto path = std::filesystem::path(PROJECT_ROOT_PATH) / "tests/data/nn/lpips_crop_a.png";
        int width = 0;
        int height = 0;
        int channels = 0;
        stbi_uc* pixels = stbi_load(path.string().c_str(), &width, &height, &channels, 3);
        if (pixels == nullptr) {
            const char* reason = stbi_failure_reason();
            throw std::runtime_error("Could not read " + path.string() +
                                     (reason != nullptr ? std::string(": ") + reason : std::string()));
        }
        struct StbiFree {
            stbi_uc* pixels = nullptr;
            ~StbiFree() {
                if (pixels != nullptr)
                    stbi_image_free(pixels);
            }
        } owner{pixels};
        if (width != 256 || height != 256 || channels < 3)
            throw std::runtime_error("Committed photo crop must be 256x256 RGB");
        GrayImage image;
        image.width = width;
        image.height = height;
        image.pixels.resize(static_cast<size_t>(width) * static_cast<size_t>(height));
        for (int y = 0; y < height; ++y) {
            for (int x = 0; x < width; ++x) {
                const size_t pixel = (static_cast<size_t>(y) * static_cast<size_t>(width) + static_cast<size_t>(x)) * 3;
                const float red = static_cast<float>(pixels[pixel]) / 255.f;
                const float green = static_cast<float>(pixels[pixel + 1]) / 255.f;
                const float blue = static_cast<float>(pixels[pixel + 2]) / 255.f;
                image.pixels[static_cast<size_t>(y) * static_cast<size_t>(width) + static_cast<size_t>(x)] =
                    0.299f * red + 0.587f * green + 0.114f * blue;
            }
        }
        return image;
    }

    uint64_t featureHash(const popsift::FeaturesHost& features) {
        std::vector<uint64_t> rows;
        for (const auto& feature : features) {
            for (int orientation = 0; orientation < feature.num_ori; ++orientation) {
                uint64_t hash = 14695981039346656037ULL;
                auto mix = [&hash](const void* data, size_t size) {
                    const auto* bytes = static_cast<const unsigned char*>(data);
                    for (size_t i = 0; i < size; ++i) {
                        hash ^= bytes[i];
                        hash *= 1099511628211ULL;
                    }
                };
                mix(&feature.xpos, sizeof(feature.xpos));
                mix(&feature.ypos, sizeof(feature.ypos));
                mix(&feature.sigma, sizeof(feature.sigma));
                mix(&feature.orientation[orientation], sizeof(float));
                mix(feature.desc[orientation]->features, sizeof(feature.desc[orientation]->features));
                rows.push_back(hash);
            }
        }
        std::sort(rows.begin(), rows.end());
        uint64_t hash = 14695981039346656037ULL;
        for (uint64_t row : rows) {
            const auto* bytes = reinterpret_cast<const unsigned char*>(&row);
            for (size_t i = 0; i < sizeof(row); ++i) {
                hash ^= bytes[i];
                hash *= 1099511628211ULL;
            }
        }
        return hash;
    }

    popsift::Config siftConfig() {
        popsift::Config config;
        config.setMode(popsift::Config::PopSift);
        config.setGaussMode(popsift::Config::VLFeat_Compute);
        config.setDescMode(popsift::Config::Loop);
        config.setNormMode(popsift::Config::RootSift);
        config.setNormalizationMultiplier(0);
        config.setOctaves(4);
        config.setLevels(3);
        config.setDownsampling(0);
        config.setThreshold(0.02f);
        config.setEdgeLimit(10);
        config.setMaxOrientations(2);
        config.setMaxExtrema(100000);
        config.setFilterMaxExtrema(4000);
        config.setFilterGridSize(8);
        config.setFilterSorting(popsift::Config::StrongestResponseFirst);
        return config;
    }

    Extracted extract(PopSift& sift, int width, int height, float* device, size_t pitch) {
        std::unique_ptr<SiftJob> job(sift.enqueueDevice(width, height, device, pitch));
        if (job == nullptr)
            throw std::runtime_error("enqueueDevice returned null");
        std::unique_ptr<popsift::FeaturesHost> features(job->getHost());
        if (features == nullptr)
            throw std::runtime_error("extraction returned no features");
        return Extracted{features->size(), features->getDescriptorCount(), featureHash(*features)};
    }

    bool bindsDirectly(const void* pointer, size_t pitch, const cudaDeviceProp& properties) {
        return reinterpret_cast<uintptr_t>(pointer) % properties.textureAlignment == 0 &&
               pitch % properties.texturePitchAlignment == 0 &&
               pitch <= static_cast<size_t>(properties.maxTexture2DLinear[2]);
    }

    size_t unalignedPitch(size_t row_bytes, size_t alignment) {
        size_t pitch = row_bytes + sizeof(float);
        if (alignment == 0)
            return pitch;
        while (pitch % alignment == 0)
            pitch += sizeof(float);
        return pitch;
    }

    DeviceBuffer uploadTight(const float* host, size_t count) {
        DeviceBuffer buffer;
        checkCuda(cudaMalloc(&buffer.data, count * sizeof(float)), "cudaMalloc");
        checkCuda(cudaMemcpy(buffer.data, host, count * sizeof(float), cudaMemcpyHostToDevice), "cudaMemcpy");
        return buffer;
    }

    DeviceBuffer cropDevice(const float* source, size_t source_pitch, int width, int height, size_t pitch) {
        DeviceBuffer buffer;
        const size_t bytes = pitch * static_cast<size_t>(height);
        checkCuda(cudaMalloc(&buffer.data, bytes), "crop cudaMalloc");
        checkCuda(cudaMemset(buffer.data, 0, bytes), "crop cudaMemset");
        checkCuda(cudaMemcpy2D(buffer.data, pitch, source, source_pitch,
                               static_cast<size_t>(width) * sizeof(float), static_cast<size_t>(height),
                               cudaMemcpyDeviceToDevice),
                  "device crop");
        return buffer;
    }

    void reportCrop(int width, int height, size_t pitch, bool direct, const Extracted& extracted) {
        std::cout << "CROP " << width << 'x' << height << " pitch=" << pitch << " direct=" << (direct ? 1 : 0)
                  << " features=" << extracted.features << " descriptors=" << extracted.descriptors
                  << " hash=" << extracted.hash << '\n';
    }
} // namespace

TEST(PopSiftInputSize, ExtractsCommittedPhotoCrop) {
    const GrayImage image = readCommittedCrop();
    ASSERT_EQ(image.width, 256);
    ASSERT_EQ(image.height, 256);
    int device_count = 0;
    if (cudaGetDeviceCount(&device_count) != cudaSuccess || device_count == 0)
        GTEST_SKIP() << "CUDA device unavailable";
    int device_index = 0;
    ASSERT_EQ(cudaSuccess, cudaGetDevice(&device_index));
    cudaDeviceProp properties{};
    ASSERT_EQ(cudaSuccess, cudaGetDeviceProperties(&properties, device_index));
    ASSERT_GT(properties.textureAlignment, 0u);
    ASSERT_GT(properties.texturePitchAlignment, 0u);
    std::cout << "PHOTO_CROP " << image.width << 'x' << image.height << "\nTEXTURE_LIMITS alignment="
              << properties.textureAlignment << " pitch_alignment=" << properties.texturePitchAlignment
              << " max_pitch=" << properties.maxTexture2DLinear[2] << '\n';

    const size_t source_pitch = static_cast<size_t>(image.width) * sizeof(float);
    std::vector<DeviceBuffer> buffers;
    buffers.push_back(uploadTight(image.pixels.data(), image.pixels.size()));
    const float* source = buffers.front().data;
    ASSERT_TRUE(bindsDirectly(source, source_pitch, properties));

    const popsift::Config config = siftConfig();
    PopSift sift(config, popsift::Config::ExtractingMode, PopSift::FloatImages, device_index);

    const int failing_widths[] = {65, 129, 241, 255};
    for (int width : failing_widths) {
        const size_t row_bytes = static_cast<size_t>(width) * sizeof(float);
        ASSERT_NE(row_bytes % properties.texturePitchAlignment, 0u);
        buffers.push_back(cropDevice(source, source_pitch, width, image.height, row_bytes));
        float* device = buffers.back().data;
        ASSERT_FALSE(bindsDirectly(device, row_bytes, properties));
        const Extracted extracted = extract(sift, width, image.height, device, row_bytes);
        reportCrop(width, image.height, row_bytes, false, extracted);
        EXPECT_GT(extracted.features, 0);
        EXPECT_GT(extracted.descriptors, 0);
    }

    const int aligned_widths[] = {64, 128, 256};
    for (int width : aligned_widths) {
        const size_t row_bytes = static_cast<size_t>(width) * sizeof(float);
        ASSERT_EQ(row_bytes % properties.texturePitchAlignment, 0u);
        const size_t fallback_pitch = unalignedPitch(row_bytes, properties.texturePitchAlignment);
        buffers.push_back(cropDevice(source, source_pitch, width, image.height, row_bytes));
        buffers.push_back(cropDevice(source, source_pitch, width, image.height, fallback_pitch));
        float* direct_device = buffers[buffers.size() - 2].data;
        float* fallback_device = buffers.back().data;
        ASSERT_TRUE(bindsDirectly(direct_device, row_bytes, properties));
        ASSERT_FALSE(bindsDirectly(fallback_device, fallback_pitch, properties));

        const Extracted direct = extract(sift, width, image.height, direct_device, row_bytes);
        const Extracted direct_again = extract(sift, width, image.height, direct_device, row_bytes);
        const Extracted fallback = extract(sift, width, image.height, fallback_device, fallback_pitch);
        reportCrop(width, image.height, row_bytes, true, direct);
        reportCrop(width, image.height, fallback_pitch, false, fallback);
        EXPECT_GT(direct.features, 0);
        EXPECT_EQ(direct.features, direct_again.features);
        EXPECT_EQ(direct.descriptors, direct_again.descriptors);
        EXPECT_EQ(direct.hash, direct_again.hash);
        EXPECT_EQ(direct.features, fallback.features);
        EXPECT_EQ(direct.descriptors, fallback.descriptors);
        EXPECT_EQ(direct.hash, fallback.hash);
        std::cout << "MATCH " << width << " hash=" << direct.hash << '\n';
    }
}

TEST(PopSiftInputSize, ExtractsOptionalPgm) {
    const char* path = std::getenv("LFS_POPSIFT_INPUT_PGM");
    if (path == nullptr || path[0] == '\0')
        GTEST_SKIP() << "LFS_POPSIFT_INPUT_PGM is an optional extra frame";
    const GrayImage image = readPgm(path);
    const size_t pitch = static_cast<size_t>(image.width) * sizeof(float);
    DeviceBuffer buffer = uploadTight(image.pixels.data(), image.pixels.size());
    int device_count = 0;
    if (cudaGetDeviceCount(&device_count) != cudaSuccess || device_count == 0)
        GTEST_SKIP() << "CUDA device unavailable";
    int device_index = 0;
    ASSERT_EQ(cudaSuccess, cudaGetDevice(&device_index));
    PopSift sift(siftConfig(), popsift::Config::ExtractingMode, PopSift::FloatImages, device_index);
    const Extracted extracted = extract(sift, image.width, image.height, buffer.data, pitch);
    std::cout << "OPTIONAL_PGM " << image.width << 'x' << image.height << " pitch=" << pitch
              << " features=" << extracted.features << " descriptors=" << extracted.descriptors
              << " hash=" << extracted.hash << '\n';
    EXPECT_GT(extracted.features, 0);
}
