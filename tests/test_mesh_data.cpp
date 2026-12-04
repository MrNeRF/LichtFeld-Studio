/* SPDX-FileCopyrightText: 2025 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "core/mesh_data.hpp"
#include "rendering/mesh2splat.hpp"
#include <cstdlib>
#include <gtest/gtest.h>
#include <map>
#include <memory>
#include <set>

using namespace lfs::core;

class MeshDataTest : public ::testing::Test {
protected:
    MeshData make_triangle() {
        auto verts = Tensor::empty({3, 3}, Device::CPU, DataType::Float32);
        auto vacc = verts.accessor<float, 2>();
        vacc(0, 0) = 0.0f;
        vacc(0, 1) = 0.0f;
        vacc(0, 2) = 0.0f;
        vacc(1, 0) = 1.0f;
        vacc(1, 1) = 0.0f;
        vacc(1, 2) = 0.0f;
        vacc(2, 0) = 0.0f;
        vacc(2, 1) = 1.0f;
        vacc(2, 2) = 0.0f;

        auto idx = Tensor::empty({1, 3}, Device::CPU, DataType::Int32);
        auto iacc = idx.accessor<int32_t, 2>();
        iacc(0, 0) = 0;
        iacc(0, 1) = 1;
        iacc(0, 2) = 2;

        return MeshData(std::move(verts), std::move(idx));
    }

    MeshData make_quad() {
        auto verts = Tensor::empty({4, 3}, Device::CPU, DataType::Float32);
        auto vacc = verts.accessor<float, 2>();
        vacc(0, 0) = 0.0f;
        vacc(0, 1) = 0.0f;
        vacc(0, 2) = 0.0f;
        vacc(1, 0) = 1.0f;
        vacc(1, 1) = 0.0f;
        vacc(1, 2) = 0.0f;
        vacc(2, 0) = 1.0f;
        vacc(2, 1) = 1.0f;
        vacc(2, 2) = 0.0f;
        vacc(3, 0) = 0.0f;
        vacc(3, 1) = 1.0f;
        vacc(3, 2) = 0.0f;

        auto idx = Tensor::empty({2, 3}, Device::CPU, DataType::Int32);
        auto iacc = idx.accessor<int32_t, 2>();
        iacc(0, 0) = 0;
        iacc(0, 1) = 1;
        iacc(0, 2) = 2;
        iacc(1, 0) = 0;
        iacc(1, 1) = 2;
        iacc(1, 2) = 3;

        return MeshData(std::move(verts), std::move(idx));
    }
};

TEST_F(MeshDataTest, ConstructorValidatesDimensions) {
    auto mesh = make_triangle();
    ASSERT_EQ(mesh.vertex_count(), 3);
    ASSERT_EQ(mesh.face_count(), 1);
    EXPECT_EQ(mesh.vertices.shape()[0], 3u);
    EXPECT_EQ(mesh.vertices.shape()[1], 3u);
    EXPECT_EQ(mesh.indices.shape()[0], 1u);
    EXPECT_EQ(mesh.indices.shape()[1], 3u);
}

TEST_F(MeshDataTest, DefaultConstructorEmpty) {
    MeshData mesh;
    EXPECT_EQ(mesh.vertex_count(), 0);
    EXPECT_EQ(mesh.face_count(), 0);
    EXPECT_FALSE(mesh.has_normals());
    EXPECT_FALSE(mesh.has_tangents());
    EXPECT_FALSE(mesh.has_texcoords());
    EXPECT_FALSE(mesh.has_colors());
}

TEST_F(MeshDataTest, OptionalAttributes) {
    auto mesh = make_triangle();
    EXPECT_FALSE(mesh.has_normals());
    EXPECT_FALSE(mesh.has_tangents());
    EXPECT_FALSE(mesh.has_texcoords());
    EXPECT_FALSE(mesh.has_colors());

    mesh.normals = Tensor::empty({3, 3}, Device::CPU, DataType::Float32);
    EXPECT_TRUE(mesh.has_normals());

    mesh.texcoords = Tensor::empty({3, 2}, Device::CPU, DataType::Float32);
    EXPECT_TRUE(mesh.has_texcoords());
}

TEST_F(MeshDataTest, VertexDataPreserved) {
    auto mesh = make_triangle();
    auto vacc = mesh.vertices.accessor<float, 2>();
    EXPECT_FLOAT_EQ(vacc(0, 0), 0.0f);
    EXPECT_FLOAT_EQ(vacc(1, 0), 1.0f);
    EXPECT_FLOAT_EQ(vacc(2, 1), 1.0f);
}

TEST_F(MeshDataTest, IndexDataPreserved) {
    auto mesh = make_quad();
    auto iacc = mesh.indices.accessor<int32_t, 2>();
    EXPECT_EQ(iacc(0, 0), 0);
    EXPECT_EQ(iacc(0, 1), 1);
    EXPECT_EQ(iacc(0, 2), 2);
    EXPECT_EQ(iacc(1, 0), 0);
    EXPECT_EQ(iacc(1, 1), 2);
    EXPECT_EQ(iacc(1, 2), 3);
}

TEST_F(MeshDataTest, ComputeNormals) {
    auto mesh = make_triangle();
    ASSERT_FALSE(mesh.has_normals());

    mesh.compute_normals();

    ASSERT_TRUE(mesh.has_normals());
    EXPECT_EQ(mesh.normals.shape()[0], 3u);
    EXPECT_EQ(mesh.normals.shape()[1], 3u);

    auto nacc = mesh.normals.accessor<float, 2>();
    for (int64_t i = 0; i < 3; ++i) {
        EXPECT_NEAR(nacc(i, 0), 0.0f, 1e-5f);
        EXPECT_NEAR(nacc(i, 1), 0.0f, 1e-5f);
        EXPECT_NEAR(nacc(i, 2), 1.0f, 1e-5f);
    }
}

TEST_F(MeshDataTest, ToDeviceCPU) {
    auto mesh = make_triangle();
    mesh.normals = Tensor::ones({3, 3}, Device::CPU, DataType::Float32);
    mesh.texcoords = Tensor::zeros({3, 2}, Device::CPU, DataType::Float32);

    auto cpu_mesh = mesh.to(Device::CPU);
    EXPECT_EQ(cpu_mesh.vertex_count(), 3);
    EXPECT_EQ(cpu_mesh.face_count(), 1);
    EXPECT_TRUE(cpu_mesh.has_normals());
    EXPECT_TRUE(cpu_mesh.has_texcoords());
}

TEST_F(MeshDataTest, ToDeviceCUDA) {
    auto mesh = make_triangle();
    auto gpu_mesh = mesh.to(Device::GPU);

    EXPECT_EQ(gpu_mesh.vertex_count(), 3);
    EXPECT_EQ(gpu_mesh.face_count(), 1);
    EXPECT_EQ(gpu_mesh.vertices.device(), Device::GPU);
    EXPECT_EQ(gpu_mesh.indices.device(), Device::GPU);

    auto roundtrip = gpu_mesh.to(Device::CPU);
    auto vacc = roundtrip.vertices.accessor<float, 2>();
    EXPECT_FLOAT_EQ(vacc(1, 0), 1.0f);
}

TEST_F(MeshDataTest, ComputeNormalsOnGPUMesh) {
    auto mesh = make_quad();
    mesh = mesh.to(Device::GPU);
    EXPECT_EQ(mesh.vertices.device(), Device::GPU);

    mesh.compute_normals();

    EXPECT_TRUE(mesh.has_normals());
    EXPECT_EQ(mesh.normals.device(), Device::GPU);

    auto cpu_normals = mesh.normals.to(Device::CPU);
    auto nacc = cpu_normals.accessor<float, 2>();
    for (int64_t i = 0; i < 4; ++i) {
        EXPECT_NEAR(nacc(i, 2), 1.0f, 1e-5f);
    }
}

TEST_F(MeshDataTest, MaterialsAndSubmeshes) {
    auto mesh = make_quad();
    Material mat;
    mat.metallic = 0.5f;
    mat.roughness = 0.8f;
    mat.alpha_mode = AlphaMode::Mask;
    mat.alpha_cutoff = 0.25f;
    mat.name = "test_material";
    mesh.materials.push_back(mat);
    mesh.submeshes.push_back({0, 6, 0});

    EXPECT_EQ(mesh.materials.size(), 1u);
    EXPECT_FLOAT_EQ(mesh.materials[0].metallic, 0.5f);
    EXPECT_EQ(mesh.materials[0].alpha_mode, AlphaMode::Mask);
    EXPECT_FLOAT_EQ(mesh.materials[0].alpha_cutoff, 0.25f);
    EXPECT_EQ(mesh.materials[0].name, "test_material");
    EXPECT_EQ(mesh.submeshes[0].start_index, 0u);
    EXPECT_EQ(mesh.submeshes[0].index_count, 6u);
    EXPECT_EQ(mesh.submeshes[0].material_index, 0u);

    auto cpu_copy = mesh.to(Device::CPU);
    ASSERT_EQ(cpu_copy.materials.size(), 1u);
    EXPECT_EQ(cpu_copy.materials[0].alpha_mode, AlphaMode::Mask);
    EXPECT_FLOAT_EQ(cpu_copy.materials[0].alpha_cutoff, 0.25f);
}

TEST_F(MeshDataTest, Mesh2SplatCpuTensorConverterProducesSplatData) {
    auto mesh = make_triangle();

    Mesh2SplatOptions options;
    options.resolution_target = Mesh2SplatOptions::kMinResolution;

    auto result = lfs::rendering::mesh_to_splat(mesh, options);

    ASSERT_TRUE(result.has_value()) << result.error();
    ASSERT_NE(*result, nullptr);
    EXPECT_GT((*result)->size(), 0u);
    EXPECT_EQ((*result)->get_max_sh_degree(), 0);
    EXPECT_EQ((*result)->means_raw().device(), Device::GPU);
    EXPECT_EQ((*result)->means_raw().size(1), size_t{3});
    EXPECT_EQ((*result)->sh0_raw().size(1), size_t{1});
    EXPECT_EQ((*result)->sh0_raw().size(2), size_t{3});
    EXPECT_EQ((*result)->opacity_raw().size(1), size_t{1});
}

// Catches a mesh with more surface than the first estimate of the output losing the splats past it, which leaves holes.
TEST_F(MeshDataTest, Mesh2SplatKeepsEverySplatOfAMeshWithMuchSurface) {
    constexpr int layers = 8;
    std::vector<float> vertices;
    std::vector<int> indices;
    for (int layer = 0; layer < layers; ++layer) {
        const float z = 0.1f * static_cast<float>(layer);
        const int first = layer * 4;
        vertices.insert(vertices.end(), {0.0f, 0.0f, z, 1.0f, 0.0f, z, 1.0f, 1.0f, z, 0.0f, 1.0f, z});
        indices.insert(indices.end(), {first, first + 1, first + 2, first, first + 2, first + 3});
    }
    const MeshData mesh(Tensor::from_vector(vertices, {vertices.size() / 3, 3}, Device::CPU),
                        Tensor::from_vector(indices, {indices.size() / 3, 3}, Device::CPU));
    Mesh2SplatOptions options;
    options.resolution_target = 64;
    const auto result = lfs::rendering::mesh_to_splat(mesh, options);
    ASSERT_TRUE(result.has_value()) << result.error();
    EXPECT_GT((*result)->size(), 6u * 64u * 64u);
}

// Catches the converter's Vulkan device being destroyed by an exit handler after the driver has already shut
// down, which crashed every process that converted a mesh when it exited.
TEST_F(MeshDataTest, ProcessExitsCleanlyAfterMesh2Splat) {
    GTEST_FLAG_SET(death_test_style, "threadsafe");
    const auto mesh = make_triangle();
    EXPECT_EXIT(
        {
            Mesh2SplatOptions options;
            options.resolution_target = Mesh2SplatOptions::kMinResolution;
            const auto result = lfs::rendering::mesh_to_splat(mesh, options);
            std::exit(result.has_value() ? 0 : 1);
        },
        ::testing::ExitedWithCode(0), "");
}

// Catches renderer GPU caches keyed on the MeshData address. Destroying a mesh and
// creating another reuses the same heap chunk almost every time, and generation()
// restarts at 0 on the new object, so an address-keyed cache scores a false hit and
// draws the destroyed mesh's vertex buffers in place of the new one.
TEST_F(MeshDataTest, IdIsUniquePerInstanceEvenWhenHeapAddressIsRecycled) {
    std::set<uint64_t> seen_ids;
    std::map<const MeshData*, uint64_t> id_at_address;
    bool address_was_recycled = false;

    for (int i = 0; i < 32; ++i) {
        auto mesh = std::make_unique<MeshData>(make_triangle());
        const uint64_t id = mesh->id();

        EXPECT_TRUE(seen_ids.insert(id).second) << "MeshData id " << id << " was handed out twice";
        EXPECT_EQ(mesh->generation(), 0u) << "generation cannot distinguish fresh instances";

        const auto [entry, first_use] = id_at_address.try_emplace(mesh.get(), id);
        if (!first_use) {
            address_was_recycled = true;
            EXPECT_NE(entry->second, id) << "recycled address carried its previous identity";
            entry->second = id;
        }
    }

    EXPECT_TRUE(address_was_recycled)
        << "allocator never reused an address, so this run did not exercise the hazard";
}

TEST_F(MeshDataTest, MoveAssignmentTakesAFreshId) {
    auto target = make_triangle();
    auto source = make_quad();
    const uint64_t target_id = target.id();
    const uint64_t source_id = source.id();

    target = std::move(source);

    EXPECT_EQ(target.vertex_count(), 4);
    EXPECT_NE(target.id(), target_id) << "replaced contents kept the old identity";
    EXPECT_NE(target.id(), source_id);
}

TEST_F(MeshDataTest, MoveAssignmentRebindsTensorMembersThatAreViews) {
    auto target = make_triangle();
    auto target_storage = Tensor::zeros({3, 3}, Device::CPU);
    target.vertices = target_storage;
    target.vertices = target_storage.slice(0, 0, 3);
    auto source = make_triangle();
    source.vertices.fill_(17.0f);

    target = std::move(source);

    EXPECT_EQ(target_storage.to_vector(), std::vector<float>(9, 0.0f));
    EXPECT_EQ(target.vertices.to_vector(), std::vector<float>(9, 17.0f));
}

TEST_F(MeshDataTest, DeviceCopyGetsItsOwnId) {
    auto mesh = make_triangle();
    auto copy = mesh.to(Device::CPU);

    EXPECT_EQ(copy.vertex_count(), mesh.vertex_count());
    EXPECT_NE(copy.id(), mesh.id()) << "a separate MeshData needs its own cache slot";
}

TEST_F(MeshDataTest, ComputeTangentsProducesOrthonormalRightHandedBasis) {
    auto mesh = make_quad();
    mesh.texcoords = Tensor::from_vector(
        std::vector<float>{0.0f, 0.0f, 1.0f, 0.0f, 1.0f, 1.0f, 0.0f, 1.0f},
        {4, 2}, Device::CPU);

    mesh.compute_tangents();

    ASSERT_TRUE(mesh.has_normals());
    ASSERT_TRUE(mesh.has_tangents());
    ASSERT_EQ(mesh.tangents.shape()[0], 4u);
    ASSERT_EQ(mesh.tangents.shape()[1], 4u);

    auto tacc = mesh.tangents.accessor<float, 2>();
    for (int64_t i = 0; i < 4; ++i) {
        EXPECT_NEAR(tacc(i, 0), 1.0f, 1e-5f);
        EXPECT_NEAR(tacc(i, 1), 0.0f, 1e-5f);
        EXPECT_NEAR(tacc(i, 2), 0.0f, 1e-5f);
        EXPECT_FLOAT_EQ(tacc(i, 3), 1.0f);
    }
}

TEST_F(MeshDataTest, ComputeTangentsDetectsFlippedUvHandedness) {
    auto mesh = make_quad();
    // Flip V relative to +Y so bitangent points along -Y -> handedness w = -1.
    mesh.texcoords = Tensor::from_vector(
        std::vector<float>{0.0f, 1.0f, 1.0f, 1.0f, 1.0f, 0.0f, 0.0f, 0.0f},
        {4, 2}, Device::CPU);

    mesh.compute_tangents();

    auto tacc = mesh.tangents.accessor<float, 2>();
    for (int64_t i = 0; i < 4; ++i) {
        EXPECT_NEAR(tacc(i, 0), 1.0f, 1e-5f);
        EXPECT_NEAR(tacc(i, 1), 0.0f, 1e-5f);
        EXPECT_NEAR(tacc(i, 2), 0.0f, 1e-5f);
        EXPECT_FLOAT_EQ(tacc(i, 3), -1.0f);
    }
}

TEST_F(MeshDataTest, ComputeTangentsRequiresTexcoords) {
    auto mesh = make_triangle();
    EXPECT_THROW(mesh.compute_tangents(), std::invalid_argument);
}

TEST_F(MeshDataTest, ComputeTangentsHandlesDegenerateUvsSafely) {
    auto mesh = make_triangle();
    mesh.texcoords = Tensor::zeros({3, 2}, Device::CPU, DataType::Float32);

    mesh.compute_tangents();

    ASSERT_TRUE(mesh.has_tangents());
    auto nacc = mesh.normals.accessor<float, 2>();
    auto tacc = mesh.tangents.accessor<float, 2>();
    for (int64_t i = 0; i < 3; ++i) {
        const float tx = tacc(i, 0), ty = tacc(i, 1), tz = tacc(i, 2);
        const float len = std::sqrt(tx * tx + ty * ty + tz * tz);
        const float dot = tx * nacc(i, 0) + ty * nacc(i, 1) + tz * nacc(i, 2);
        EXPECT_NEAR(len, 1.0f, 1e-5f);
        EXPECT_NEAR(dot, 0.0f, 1e-5f);
        EXPECT_FLOAT_EQ(std::abs(tacc(i, 3)), 1.0f);
    }
}

TEST_F(MeshDataTest, ComputeTangentsOnGPUMesh) {
    auto mesh = make_quad();
    mesh.texcoords = Tensor::from_vector(
        std::vector<float>{0.0f, 0.0f, 1.0f, 0.0f, 1.0f, 1.0f, 0.0f, 1.0f},
        {4, 2}, Device::CPU);
    mesh = mesh.to(Device::GPU);

    mesh.compute_tangents();

    ASSERT_TRUE(mesh.has_tangents());
    EXPECT_EQ(mesh.tangents.device(), Device::GPU);
    auto cpu_t = mesh.tangents.to(Device::CPU);
    auto tacc = cpu_t.accessor<float, 2>();
    EXPECT_NEAR(tacc(0, 0), 1.0f, 1e-5f);
    EXPECT_FLOAT_EQ(tacc(0, 3), 1.0f);
}
