#include <gtest/gtest.h>
#include <limits>
#include <random>
#include <slam/gravity_alignment.hpp>
using namespace lfs::slam;
TEST(Gravity, MedianNormalizesAndRejectsNonfinite) {
    const auto g = estimateGravity({{0, 2, 0}, {0, 3, 0}, {1, 0, 0}, {0, 0, 0}, {NAN, 0, 0}});
    ASSERT_TRUE(g.available);
    EXPECT_EQ(g.samples, 3);
    EXPECT_DOUBLE_EQ(g.down_map.y, 1);
    EXPECT_DOUBLE_EQ(g.down_map.x, 0);
}
TEST(Gravity, EvenMedianUsesBothMiddleSamples) {
    const auto g = estimateGravity({{1, 0, 0}, {0, 1, 0}});
    EXPECT_NEAR(g.down_map.x, std::sqrt(.5), 8 * std::numeric_limits<double>::epsilon());
    EXPECT_DOUBLE_EQ(g.down_map.x, g.down_map.y);
    EXPECT_NEAR(g.median_degrees, 45, 64 * std::numeric_limits<double>::epsilon());
}
TEST(Gravity, ShortestArcAndProperRotation) {
    for (const auto d : {glm::dvec3(0, 1, 0), glm::dvec3(0, -1, 0), glm::dvec3(.01, -.17, .98), glm::dvec3(1e-14, -1, 0)}) {
        const auto r = gravityShortestArc(d);
        const double eps = 16 * std::numeric_limits<double>::epsilon();
        EXPECT_NEAR(glm::length(r * glm::normalize(d) - glm::dvec3(0, 1, 0)), 0, eps);
        EXPECT_NEAR(glm::determinant(r), 1, eps);
        const auto q = glm::quat_cast(r);
        EXPECT_NEAR(2 * std::atan2(glm::length(glm::dvec3(q.x, q.y, q.z)), std::abs(q.w)),
                    std::atan2(glm::length(glm::cross(glm::normalize(d), glm::dvec3(0, 1, 0))), glm::normalize(d).y), eps);
    }
}
TEST(Gravity, NoSourceIsIdentity) {
    for (const auto g : {estimateGravity({}), estimateGravity({{0, 1, 0}, {0, -1, 0}})}) {
        EXPECT_FALSE(g.available);
        EXPECT_EQ(g.rotation, glm::dmat3(1));
        EXPECT_FALSE(g.status.empty());
    }
}
TEST(Gravity, CorrectedGaugeIsRecomputed) {
    const glm::dvec3 d(.01, .99, .1);
    const auto a = estimateGravity({d, d, d});
    const auto correction = glm::mat3_cast(glm::angleAxis(.7, glm::normalize(glm::dvec3(1, 2, 3))));
    const auto b = estimateGravity({correction * d, correction * d, correction * d});
    EXPECT_NEAR(glm::length(b.down_map - correction * a.down_map), 0, 16 * std::numeric_limits<double>::epsilon());
    EXPECT_NEAR(glm::length(b.rotation * b.down_map - glm::dvec3(0, 1, 0)), 0, 16 * std::numeric_limits<double>::epsilon());
}

#include "motion.hpp"
#include <bit>
namespace {
    std::string varint(uint64_t v) {
        std::string s;
        do {
            s += char((v & 127) | (v > 127 ? 128 : 0));
            v >>= 7;
        } while (v);
        return s;
    }
    std::string bytes(unsigned n, const std::string& v) { return varint((n << 3) | 2) + varint(v.size()) + v; }
    std::string real(unsigned n, float v) {
        auto bits = std::bit_cast<uint32_t>(v);
        std::string s = varint((n << 3) | 5);
        for (int i = 0; i < 4; ++i)
            s += char(bits >> (8 * i));
        return s;
    }
    std::string packet(const std::string& q9) {
        return bytes(1, bytes(1, bytes(1, "dvtm_ac203.proto") + bytes(10, "DJI OsmoAction4")) + bytes(11, real(1, 120))) +
               bytes(2, bytes(3, real(3, 120))) +
               bytes(3, bytes(1, varint(2 << 3) + varint(1000000)) + bytes(2, bytes(9, q9)));
    }
} // namespace
TEST(Gravity, Q9WithoutHighrateAttitudeAndImplicitZeroComponents) {
    Motion m;
    m.ingest(packet(real(1, 1))); // Protobuf omits zero quaternion components.
    const auto down = m.downOptical(0);
    ASSERT_TRUE(down);
    EXPECT_EQ(*down, glm::dvec3(0, 1, 0));
    EXPECT_FALSE(m.orientation(0));
}
TEST(Gravity, MalformedOptionalQ9DoesNotBlockTracking) {
    Motion m;
    EXPECT_NO_THROW(m.ingest(packet(std::string(1, char(255)))));
    EXPECT_FALSE(m.downOptical(0));
}

TEST(Gravity, ControlOnlyChangesOutputRotation) {
    const auto estimate = estimateGravity({{0, 0, 1}, {0, 0, 2}});
    ASSERT_TRUE(estimate.available);
    EXPECT_EQ(estimate.source, GravitySource::Imu);
    EXPECT_EQ(gravityOutputRotation(estimate, false), glm::dmat3(1));
    EXPECT_EQ(gravityOutputRotation(estimate, true), estimate.rotation);
    EXPECT_EQ(estimate.down_map, glm::dvec3(0, 0, 1));
    EXPECT_EQ(estimate.samples, 2);
}

TEST(Gravity, VisualNormalsRecoverTiltedSceneToSubDegree) {
    // Ground-truth scene is tilted by 35 deg roll and 12 deg pitch relative to raw SLAM frame.
    const glm::dmat3 R_tilt =
        glm::mat3_cast(glm::angleAxis(12.0 * std::numbers::pi / 180.0, glm::dvec3(1, 0, 0))) *
        glm::mat3_cast(glm::angleAxis(35.0 * std::numbers::pi / 180.0, glm::dvec3(0, 0, 1)));
    const glm::dvec3 true_down = glm::normalize(R_tilt * glm::dvec3(0.0, 1.0, 0.0));
    const glm::dvec3 wall_x = glm::normalize(R_tilt * glm::dvec3(1.0, 0.0, 0.0));
    const glm::dvec3 wall_z = glm::normalize(R_tilt * glm::dvec3(0.0, 0.0, 1.0));

    std::mt19937 rng(4242);
    std::normal_distribution<double> small_noise(0.0, 0.025);
    std::uniform_real_distribution<double> u_dir(-1.0, 1.0);

    std::vector<float> normals;
    normals.reserve(4000 * 3);
    auto push_n = [&](const glm::dvec3& n) {
        const auto u = glm::normalize(n);
        normals.push_back(float(u.x));
        normals.push_back(float(u.y));
        normals.push_back(float(u.z));
    };
    // 1400 floor/ceiling normals parallel to +-true_down.
    for (int i = 0; i < 1400; ++i) {
        const double sign = (i % 3 == 0) ? 1.0 : -1.0;
        push_n(sign * true_down + glm::dvec3(small_noise(rng), small_noise(rng), small_noise(rng)));
    }
    // 1600 vertical wall normals orthogonal to true_down.
    for (int i = 0; i < 1600; ++i) {
        const glm::dvec3 base = (i % 2 == 0) ? wall_x : wall_z;
        const double sign = ((i / 2) % 2 == 0) ? 1.0 : -1.0;
        push_n(sign * base + glm::dvec3(small_noise(rng), small_noise(rng), small_noise(rng)));
    }
    // 1000 arbitrary clutter normals.
    for (int i = 0; i < 1000; ++i) {
        glm::dvec3 v(u_dir(rng), u_dir(rng), u_dir(rng));
        if (glm::length(v) > 0.1)
            push_n(v);
    }

    // Tilted camera trajectory walking in a loop with an extra 25 deg camera roll offset.
    const glm::dmat3 R_cam_roll =
        glm::mat3_cast(glm::angleAxis(25.0 * std::numbers::pi / 180.0, glm::dvec3(0, 0, 1)));
    std::vector<glm::dvec3> centers, downs;
    for (int i = 0; i < 40; ++i) {
        const double ang = 2.0 * std::numbers::pi * double(i) / 40.0;
        const glm::dvec3 local_c(5.0 * std::cos(ang), 0.15 * std::sin(2.0 * ang), 5.0 * std::sin(ang));
        const glm::dmat3 R_yaw = glm::mat3_cast(glm::angleAxis(ang, glm::dvec3(0, 1, 0)));
        centers.push_back(R_tilt * local_c);
        downs.push_back(R_tilt * R_yaw * R_cam_roll * glm::dvec3(0.0, 1.0, 0.0));
    }

    const auto visual = estimateVisualGravity(centers, downs, normals.data(), normals.size() / 3);
    ASSERT_TRUE(visual.available);
    EXPECT_EQ(visual.source, GravitySource::VisualNormals);
    const double err_deg = std::acos(std::clamp(glm::dot(visual.down_map, true_down), -1.0, 1.0)) *
                           180.0 / std::numbers::pi;
    EXPECT_LT(err_deg, 0.5);
    const glm::dvec3 leveled_down = visual.rotation * true_down;
    const double leveled_err_deg = std::acos(std::clamp(leveled_down.y, -1.0, 1.0)) * 180.0 / std::numbers::pi;
    EXPECT_LT(leveled_err_deg, 0.5);
}

TEST(Gravity, VisualTrajectoryFallbackRecoversPlanarLoopWithoutNormals) {
    const glm::dmat3 R_tilt =
        glm::mat3_cast(glm::angleAxis(-18.0 * std::numbers::pi / 180.0, glm::dvec3(1, 0, 0))) *
        glm::mat3_cast(glm::angleAxis(28.0 * std::numbers::pi / 180.0, glm::dvec3(0, 0, 1)));
    const glm::dvec3 true_down = glm::normalize(R_tilt * glm::dvec3(0.0, 1.0, 0.0));

    std::vector<glm::dvec3> centers, downs;
    for (int i = 0; i < 50; ++i) {
        const double ang = 2.0 * std::numbers::pi * double(i) / 50.0;
        centers.push_back(R_tilt * glm::dvec3(6.0 * std::cos(ang), 0.02 * std::sin(3.0 * ang), 4.0 * std::sin(ang)));
        downs.push_back(R_tilt * glm::dvec3(0.2, 0.98, 0.0));
    }

    const auto visual = estimateVisualGravity(centers, downs);
    ASSERT_TRUE(visual.available);
    EXPECT_EQ(visual.source, GravitySource::VisualTrajectory);
    const double err_deg = std::acos(std::clamp(glm::dot(visual.down_map, true_down), -1.0, 1.0)) *
                           180.0 / std::numbers::pi;
    EXPECT_LT(err_deg, 1.0);
}

TEST(Gravity, PortraitCameraDownUsesDisplayBasis) {
    struct Pose {
        glm::dvec3 center{0.0};
        glm::dmat3 rotation{1.0};
    };
    const std::vector<Pose> poses(16);
    for (const auto& [degrees, expected] : std::array<std::pair<int, glm::dvec3>, 4>{{{0, {0, 1, 0}}, {90, {1, 0, 0}}, {180, {0, -1, 0}}, {270, {-1, 0, 0}}}}) {
        const auto gravity = estimateVisualGravityFromPoses(poses, nullptr, 0, degrees);
        ASSERT_TRUE(gravity.available);
        EXPECT_LT(glm::length(gravity.down_map - expected), 1e-8);
        EXPECT_LT(glm::length(gravity.rotation * expected - glm::dvec3(0, 1, 0)), 1e-8);
    }
}

TEST(Gravity, LevelHorizonsRecoverVerticalAcrossChangingPitchAndDisplayRotation) {
    struct Pose {
        glm::dvec3 center{0.0};
        glm::dmat3 rotation{1.0};
        int source_display_rotation = -1;
    };
    const auto tilt = glm::angleAxis(0.9, glm::dvec3(1, 0, 0));
    const auto expected = tilt * glm::dvec3(0, 1, 0);
    for (const int degrees : {0, 90, 180, 270}) {
        std::vector<Pose> poses;
        for (int i = 0; i < 72; ++i) {
            const auto yaw = glm::angleAxis(glm::radians(5.0 * i), glm::dvec3(0, 1, 0));
            const auto pitch = glm::angleAxis(0.9 + 0.3 * std::sin(i), glm::dvec3(1, 0, 0));
            // The second clip overrides the session rotation with a quarter turn.
            const int override_degrees = i < 36 ? -1 : (degrees + 90) % 360;
            const int rotation = i < 36 ? degrees : override_degrees;
            const auto display = glm::angleAxis(glm::radians(double(rotation)), glm::dvec3(0, 0, 1));
            poses.push_back({{}, glm::mat3_cast(tilt * yaw * pitch * display), override_degrees});
        }
        ASSERT_FALSE(estimateVisualGravityFromPoses(poses, nullptr, 0, degrees).available);
        const auto g = estimateGravityFromLevelHorizons(poses, degrees);
        ASSERT_TRUE(g.available);
        EXPECT_LT(glm::length(g.rotation * expected - glm::dvec3(0, 1, 0)), 1e-8);
        EXPECT_EQ(g.samples, poses.size());

        GravityAlignment current;
        current.available = true;
        current.source = GravitySource::VisualNormals;
        current.down_map = expected;
        EXPECT_FALSE(estimateGravityFromLevelHorizons(poses, degrees, current).available);
        current.down_map = tilt * glm::dvec3(1, 0, 0);
        const auto corrected = estimateGravityFromLevelHorizons(poses, degrees, current);
        ASSERT_TRUE(corrected.available);
        EXPECT_LT(glm::length(corrected.down_map - expected), 1e-8);
        for (auto source : {GravitySource::Gps, GravitySource::Imu, GravitySource::VisualTrajectory}) {
            current.source = source;
            EXPECT_FALSE(estimateGravityFromLevelHorizons(poses, degrees, current).available);
        }
        poses.front().rotation[0].x = NAN;
        EXPECT_FALSE(estimateGravityFromLevelHorizons(poses, degrees).available);
    }
}

TEST(Gravity, LevelHorizonsRejectUnobservableAndInconsistentVertical) {
    struct Pose {
        glm::dmat3 rotation{1.0};
        int source_display_rotation = -1;
    };
    std::vector<Pose> poses(72);
    EXPECT_FALSE(estimateGravityFromLevelHorizons(poses, 0).available);
    for (const auto [pitch, roll] : {std::pair{90.0, 0.0}, std::pair{45.0, 20.0}}) {
        for (size_t i = 0; i < poses.size(); ++i) {
            const auto yaw = glm::angleAxis(glm::radians(5.0 * i), glm::dvec3(0, 1, 0));
            poses[i].rotation = glm::mat3_cast(yaw * glm::angleAxis(glm::radians(pitch), glm::dvec3(1, 0, 0)) *
                                               glm::angleAxis(glm::radians(roll), glm::dvec3(0, 0, 1)));
        }
        EXPECT_FALSE(estimateGravityFromLevelHorizons(poses, 0).available);
    }
}

TEST(Gravity, PreserveSurfaceWhenOnlyNoiseMakesCamerasLookInverted) {
    struct Pose {
        glm::dmat3 rotation{1.0};
        int source_display_rotation = -1;
    };
    GravityAlignment surface;
    surface.available = true;
    surface.source = GravitySource::VisualNormals;
    surface.down_map = glm::dvec3(1, 0, 0);
    for (double pitch : {-0.2, 0.0, 0.2, 2.0}) {
        std::vector<Pose> poses;
        for (int i = 0; i < 72; ++i) {
            const auto yaw = glm::angleAxis(glm::radians(5.0 * i), glm::dvec3(0, 1, 0));
            const auto tilt = glm::angleAxis(glm::radians(pitch), glm::dvec3(1, 0, 0));
            poses.push_back({glm::mat3_cast(yaw * tilt)});
        }
        ASSERT_TRUE(estimateGravityFromLevelHorizons(poses, 0).available);
        const auto g = estimateGravityFromLevelHorizons(poses, 0, surface);
        EXPECT_EQ(g.available, pitch == 2.0);
    }
}

TEST(Gravity, PartialPanRejectsConstantBankAndPreservesPlausibleSurface) {
    struct Pose {
        glm::dvec3 center{0.0};
        glm::dmat3 rotation{1.0};
        int source_display_rotation = -1;
    };
    for (double bank : {0.0, 10.0}) {
        std::vector<Pose> poses;
        for (int heading = -100; heading <= 100; ++heading) {
            const auto yaw = glm::angleAxis(glm::radians(double(heading)), glm::dvec3(0, 1, 0));
            const auto pitch = glm::angleAxis(glm::radians(50.0), glm::dvec3(1, 0, 0));
            const auto roll = glm::angleAxis(glm::radians(bank), glm::dvec3(0, 0, 1));
            poses.push_back({{}, glm::mat3_cast(yaw * pitch * roll)});
        }
        ASSERT_FALSE(estimateVisualGravityFromPoses(poses).available);
        const auto g = estimateGravityFromLevelHorizons(poses, 0);
        EXPECT_EQ(g.available, bank == 0.0);
        GravityAlignment surface;
        surface.available = true;
        surface.source = GravitySource::VisualNormals;
        surface.down_map = glm::dvec3(0, 0, 1);
        // Only the ends of the sweep disagree with this surface.
        EXPECT_FALSE(estimateGravityFromLevelHorizons(poses, 0, surface).available);
    }
}

TEST(Gravity, TwoBankedHeadingsCannotEstablishLevelHorizons) {
    struct Pose {
        glm::dvec3 center{0.0};
        glm::dmat3 rotation{1.0};
        int source_display_rotation = -1;
    };
    std::vector<Pose> poses;
    for (double heading : {-65.0, 65.0}) {
        const auto yaw = glm::angleAxis(glm::radians(heading), glm::dvec3(0, 1, 0));
        const auto pitch = glm::angleAxis(glm::radians(60.0), glm::dvec3(1, 0, 0));
        const auto bank = glm::angleAxis(glm::radians(15.0), glm::dvec3(0, 0, 1));
        poses.resize(poses.size() + 30, Pose{{}, glm::mat3_cast(yaw * pitch * bank)});
    }
    ASSERT_FALSE(estimateVisualGravityFromPoses(poses).available);
    EXPECT_FALSE(estimateGravityFromLevelHorizons(poses, 0).available);
}

TEST(Gravity, ActionCamera5ProStabilizedQ9IngestsAttitudeAndGravity) {
    auto make_stabilized_packet = [&](uint64_t stamp_us, float w, float x, float y, float z, bool include_sensor_fps) {
        std::string clip = bytes(1, bytes(1, "dvtm_ac204.proto") + bytes(10, "DJI OsmoAction5 Pro")) +
                           bytes(9, varint(1 << 3) + varint(1)); // EIS active
        if (include_sensor_fps)
            clip += bytes(11, real(1, 120.0f));
        const std::string q9 = real(1, w) + real(2, x) + real(3, y) + real(4, z);
        return bytes(1, clip) +
               bytes(2, bytes(3, real(3, 29.97f))) +
               bytes(3, bytes(1, varint(2 << 3) + varint(stamp_us)) + bytes(2, bytes(9, q9)));
    };

    // Stabilized clip without clip.11 (sensor_fps omitted when EIS is active).
    Motion m;
    const float half_ang = float(10.0 * std::numbers::pi / 360.0);
    m.ingest(make_stabilized_packet(1000000, 1.0f, 0.0f, 0.0f, 0.0f, false), 0.0);
    m.ingest(make_stabilized_packet(1033367, std::cos(half_ang), 0.0f, 0.0f, std::sin(half_ang), false), 0.033367);
    m.ingest(make_stabilized_packet(1066733, std::cos(2.0f * half_ang), 0.0f, 0.0f, std::sin(2.0f * half_ang), false), 0.066733);

    EXPECT_TRUE(m.isStabilizedAttitude());
    EXPECT_FALSE(m.isGimbalAttitude());
    EXPECT_EQ(m.sampleCount(), 3u);
    const auto q = m.orientation(0.033367);
    ASSERT_TRUE(q.has_value());
    EXPECT_NEAR(glm::length(*q), 1.0, 1e-6);
    const auto down = m.downOptical(0.0);
    ASSERT_TRUE(down.has_value());
    EXPECT_NEAR(down->x, 0.0, 1e-6);
    EXPECT_NEAR(down->y, 1.0, 1e-6);
    EXPECT_NEAR(down->z, 0.0, 1e-6);

    // Even if sensor_fps is present, EIS active must remain stabilized and never enter raw IMU mode.
    Motion m_with_fps;
    m_with_fps.ingest(make_stabilized_packet(1000000, 1.0f, 0.0f, 0.0f, 0.0f, true), 0.0);
    EXPECT_TRUE(m_with_fps.isStabilizedAttitude());
    EXPECT_EQ(m_with_fps.sampleCount(), 1u);
}

TEST(SlamGravityAlignment, GpsEnuAlignmentProducesRightHandedEastDownNorthFrame) {
    using namespace lfs::slam;
    // Arbitrary orthonormal map frame rotated 30 deg about X and 45 deg about Z from ENU.
    const glm::dmat3 R_map_from_enu =
        glm::mat3_cast(glm::angleAxis(0.78, glm::dvec3(0.0, 0.0, 1.0)) *
                       glm::angleAxis(0.52, glm::dvec3(1.0, 0.0, 0.0)));
    const auto align = makeGpsEnuAlignment(R_map_from_enu, 42, 1.15);
    ASSERT_TRUE(align.available);
    EXPECT_EQ(align.source, GravitySource::Gps);
    EXPECT_STREQ(gravitySourceName(align.source), "gps");
    EXPECT_NEAR(glm::determinant(align.rotation), 1.0, 1e-6);

    const glm::dvec3 east_out = align.rotation * R_map_from_enu[0];
    const glm::dvec3 north_out = align.rotation * R_map_from_enu[1];
    const glm::dvec3 up_out = align.rotation * R_map_from_enu[2];
    EXPECT_NEAR(glm::length(east_out - glm::dvec3(1.0, 0.0, 0.0)), 0.0, 1e-6);
    EXPECT_NEAR(glm::length(up_out - glm::dvec3(0.0, -1.0, 0.0)), 0.0, 1e-6);
    EXPECT_NEAR(glm::length(north_out - glm::dvec3(0.0, 0.0, 1.0)), 0.0, 1e-6);
}
