#include "initial_guess.h"
#include "broad_phase.h"
#include "rigid_body_ipc.h"
#include "simulation.h"

#include <gtest/gtest.h>

#include <array>
#include <cmath>

namespace {

using Mode = RigidBodyUpdateMode;

class RigidLevelGuess : public testing::Test {
protected:
    RefMesh mesh;
    DeformedState state;
    SimParams params = SimParams::zeros();
    BroadPhase phase;
    std::vector<Vec3> positions, centers, omega;
    std::vector<Vec4> orientations;

    void SetUp() override {
        params.fps = 10;
        params.substeps = 1;
        params.d_hat = .005;
        params.use_ccd = true;
        params.use_colored_ccd_guess_level_based = true;
        params.colored_ccd_guess_iters = 1;
        params.colored_ccd_guess_fraction = 1;
    }

    void add_triangle(const std::array<Vec3, 3>& vertices, const Vec3& velocity,
        const Vec3& spin, Mode mode = Mode::TranslationAndOrientation) {
        const int first = static_cast<int>(state.deformed_positions.size());
        create_rigid_body({vertices[0], vertices[1], vertices[2]}, velocity,
            Vec4(1, 0, 0, 0), spin, 3, mesh, state, mode);
        mesh.tris.insert(mesh.tris.end(), {first, first + 1, first + 2});
    }

    void predict(const std::vector<Vec3>& deformable_targets = {}) {
        mesh.initialize(state.deformed_positions);
        mesh.build_deformable_nodes();
        collision_colored_ccd_initial_guess_rigid_level_based(mesh, state, params,
            deformable_targets, positions, centers, orientations, omega, phase);
    }

    void add_point_and_spinning_face(double angular_speed) {
        state.deformed_positions.emplace_back(0, 0, .55);
        state.velocities.emplace_back(0, 0, -3.6);
        mesh.node_to_rb.push_back(-1);
        mesh.mass.push_back(1);
        // Only the tip is a full metre from the z spin axis.
        add_triangle({Vec3(1, 0, 0), Vec3(-.5, .2, 0), Vec3(-.5, -.2, 0)},
            Vec3(0, 0, 3.5), Vec3(0, 0, angular_speed));
    }

    void expect_consistent_pose(int body) const {
        const Vec4 reconstructed = quaternion_from_angular_velocity(
            state.orientations[body], omega[body], params.dt());
        EXPECT_NEAR(std::abs(reconstructed.dot(orientations[body])), 1.0, 2e-12);
        EXPECT_NEAR(orientations[body].norm(), 1.0, 2e-12);
        for (size_t i = 0; i < mesh.rb_nodes[body].size(); ++i) {
            const Vec3 world = world_space_position(mesh.ref_positions[body][i],
                centers[body], orientations[body]);
            EXPECT_LE((positions[mesh.rb_nodes[body][i]] - world).norm(), 2e-12);
        }
    }
};

TEST_F(RigidLevelGuess, FreeMotionUsesScaledTranslationAndPhysicalSpin) {
    const Vec3 velocity(1, -2, .5), spin(.3, -.5, .7);
    add_triangle({Vec3(-1, -1, 0), Vec3(1, -1, 0), Vec3(0, 2, 0)}, velocity, spin);
    params.colored_ccd_guess_fraction = .6;
    predict();
    const Vec3 target = state.x_coms[0] + .6 * params.dt() * velocity;
    EXPECT_LE((centers[0] - target).norm(), 1e-13);
    EXPECT_LE((omega[0] - spin).norm(), 1e-12);
    expect_consistent_pose(0);
}

TEST_F(RigidLevelGuess, TranslationAndRotationFractionsAreIndependent) {
    const Vec3 velocity(1, -2, .5), spin(.3, -.5, .7);
    add_triangle({Vec3(-1, -1, 0), Vec3(1, -1, 0), Vec3(0, 2, 0)}, velocity, spin);
    for (double translation_fraction : {0.0, .6}) {
        for (double rotation_fraction : {0.0, .25}) {
            SCOPED_TRACE(::testing::Message() << translation_fraction << ", " << rotation_fraction);
            params.colored_ccd_guess_fraction = translation_fraction;
            params.colored_ccd_guess_rotation_fraction = rotation_fraction;
            predict();
            const Vec3 target = state.x_coms[0] + translation_fraction * params.dt() * velocity;
            EXPECT_LE((centers[0] - target).norm(), 1e-13);
            EXPECT_LE((omega[0] - rotation_fraction * spin).norm(), 1e-12);
            expect_consistent_pose(0);
            EXPECT_EQ(state.omega[0], spin);
        }
    }
}

TEST_F(RigidLevelGuess, RigidFrameDriverPublishesThePredictorInScalarAndSimdModes) {
    const Vec3 velocity(0.5, 0.25, 0), spin(0, 0, 2);
    add_triangle({Vec3(-1, -1, 0), Vec3(1, -1, 0), Vec3(0, 2, 0)}, velocity, spin);
    params.fixed_iters = true;
    params.max_global_iters = 0; // Observe exactly the pose handed to the first GS iteration.
    params.node_box_min = 0.001;
    params.node_box_max = 0.01;
    params.theta_box_min = 0.001;
    params.theta_box_max = 0.01;
    params.colored_ccd_guess_rotation_fraction = .4;
    predict();
    for (bool simd : {false, true}) {
        params.use_simd = simd;
        for (bool enabled : {false, true}) {
            params.use_colored_ccd_guess_level_based = enabled;
            auto result = state;
            ASSERT_TRUE(advance_one_frame_rb(result, mesh, params).converged);
            EXPECT_EQ(result.x_coms, enabled ? centers : state.x_coms);
            EXPECT_EQ(result.orientations, enabled ? orientations : state.orientations);
            EXPECT_EQ(result.deformed_positions, enabled ? positions : state.deformed_positions);
        }
    }
}

TEST_F(RigidLevelGuess, RespectsDisabledGeneralizedCoordinates) {
    const std::array<Mode, 3> modes = {Mode::TranslationOnly, Mode::OrientationOnly, Mode::None};
    const Vec3 velocity(.5, .25, 0), spin(0, 0, 1);
    for (int b = 0; b < 3; ++b) {
        const Vec3 center(10.0 * b, 0, 0);
        add_triangle({center + Vec3(-1, -1, 0), center + Vec3(1, -1, 0),
            center + Vec3(0, 2, 0)}, velocity, spin, modes[b]);
        // Leave nonzero history even on the disabled DOF to exercise the predictor's mode test.
        state.v_coms[b] = velocity;
        state.omega[b] = spin;
    }
    predict();
    for (int b = 0; b < 3; ++b) {
        Vec3 target = state.x_coms[b];
        if (updates_rigid_translation(modes[b])) target += params.dt() * velocity;
        EXPECT_LE((centers[b] - target).norm(), 1e-13);
        const Vec3 expected_spin = updates_rigid_orientation(modes[b]) ? spin : Vec3::Zero();
        EXPECT_LE((omega[b] - expected_spin).norm(), 1e-12);
        expect_consistent_pose(b);
    }
}

TEST_F(RigidLevelGuess, ZeroSweepsStartsAtPreviousPose) {
    add_triangle({Vec3(-1, -1, 0), Vec3(1, -1, 0), Vec3(0, 2, 0)},
        Vec3(2, 0, 0), Vec3(0, 0, 2));
    params.colored_ccd_guess_iters = 0;
    predict();
    EXPECT_EQ(positions, state.deformed_positions);
    EXPECT_EQ(centers, state.x_coms);
    EXPECT_EQ(orientations, state.orientations);
    ASSERT_EQ(omega.size(), 1u);
    EXPECT_EQ(omega[0], Vec3::Zero());
}

TEST_F(RigidLevelGuess, OneUpdatingSweepClipsAllRigidVerticesByTheSameFraction) {
    add_triangle({Vec3(0, 0, .2), Vec3(.2, 0, .4), Vec3(0, .2, .4)},
        Vec3(0, 0, -10), Vec3::Zero(), Mode::TranslationOnly);
    add_triangle({Vec3(-1, -1, 0), Vec3(2, -1, 0), Vec3(-1, 2, 0)},
        Vec3::Zero(), Vec3::Zero(), Mode::None);
    predict();
    // The intended move is -1 m. The leading vertex hits at 0.2 m.
    // One committed sweep with the 0.9 TOI factor travels 0.18 m.
    const Vec3 shift = centers[0] - state.x_coms[0];
    EXPECT_NEAR(shift.z(), -.18, 1e-7);
    for (int i : mesh.rb_nodes[0])
        EXPECT_LE((positions[i] - state.deformed_positions[i] - shift).norm(), 2e-12);
    EXPECT_EQ(centers[1], state.x_coms[1]);
}

TEST_F(RigidLevelGuess, RotationalArcHitsAfterTranslationWithBothEndpointsClear) {
    const double pi = std::acos(-1.0);
    add_triangle({Vec3(0, -2, 0), Vec3(0, 1, -.03), Vec3(0, 1, .03)},
        Vec3(10, 0, 0), Vec3(0, 0, pi / params.dt()));
    add_triangle({Vec3(2.6, 0, -.5), Vec3(3.4, 0, -.5), Vec3(3, 0, .5)},
        Vec3::Zero(), Vec3::Zero(), Mode::None);
    predict();
    // After translating to x=1, the lead vertex moves from (1,-2,0) to
    // (1,2,0). Its straight chord misses the obstacle, its arc hits at (3,0,0).
    EXPECT_NEAR(centers[0].x(), 1.0, 1e-12);
    EXPECT_NEAR(omega[0].z() * params.dt(), .9 * pi / 2, 2e-10);
    EXPECT_LT(positions[0].y(), 0.0);
    expect_consistent_pose(0);

    // Request only 135 degrees. The first contact is still at 90 degrees,
    // so the clipped angle is identical. A 45-degree request is unobstructed.
    params.colored_ccd_guess_rotation_fraction = .75;
    predict();
    EXPECT_NEAR(omega[0].z() * params.dt(), .9 * pi / 2, 2e-10);
    params.colored_ccd_guess_rotation_fraction = .25;
    predict();
    EXPECT_NEAR(omega[0].z() * params.dt(), pi / 4, 2e-10);
    expect_consistent_pose(0);
}

TEST_F(RigidLevelGuess, ParallelRotationClipsToTheSameFirstContactAsSerial) {
    const double pi = std::acos(-1.0);
    add_triangle({Vec3(0, -2, 0), Vec3(0, 1, -.03), Vec3(0, 1, .03)},
        Vec3::Zero(), Vec3(0, 0, pi / params.dt()), Mode::OrientationOnly);

    // The tip sweeps through a stack of parallel faces. Put the first impact
    // last in mesh order so reducing the pair results must consider every range.
    std::vector<Vec3> wall;
    for (int i = 191; i >= 0; --i) {
        const double y = .001 * i;
        const int first = static_cast<int>(state.deformed_positions.size() + wall.size());
        wall.emplace_back(1.6, y, -.5);
        wall.emplace_back(2.4, y, -.5);
        wall.emplace_back(2, y, .5);
        mesh.tris.insert(mesh.tris.end(), {first, first + 1, first + 2});
    }
    create_rigid_body(wall, Vec3::Zero(), Vec4(1, 0, 0, 0), Vec3::Zero(), 1,
        mesh, state, Mode::None);

    params.use_parallel = false;
    predict();
    int tip_face_pairs = 0;
    for (const auto& pair : phase.cache().nt_pairs)
        if (pair.node == 0) ++tip_face_pairs;
    ASSERT_GE(tip_face_pairs, 128);
    ASSERT_NEAR(omega[0].z() * params.dt(), .9 * pi / 2, 2e-10);
    const auto serial_orientation = orientations;
    const auto serial_omega = omega;
    const auto serial_positions = positions;

    params.use_parallel = true;
    predict();
    EXPECT_EQ(orientations, serial_orientation);
    EXPECT_EQ(omega, serial_omega);
    EXPECT_EQ(positions, serial_positions);
}

TEST_F(RigidLevelGuess, FullTurnsCheckTheSecondHalfOfTheArc) {
    const double pi = std::acos(-1.0);
    add_triangle({Vec3(0, -2, 0), Vec3(0, 1, -.03), Vec3(0, 1, .03)},
        Vec3::Zero(), Vec3(0, 0, 4 * pi / params.dt()), Mode::OrientationOnly);
    add_triangle({Vec3(-2.4, 0, -.5), Vec3(-1.6, 0, -.5), Vec3(-2, 0, .5)},
        Vec3::Zero(), Vec3::Zero(), Mode::None);
    predict();
    // Two full turns return to the starting pose. The tip first hits the
    // obstacle at 3*pi/2, after the first half-turn has already been accepted.
    const double accepted_angle = omega[0].z() * params.dt();
    EXPECT_GT(accepted_angle, pi);
    EXPECT_LT(accepted_angle, 1.5 * pi);
    EXPECT_GT(positions[0].y(), 0.0);
    expect_consistent_pose(0);
}

TEST_F(RigidLevelGuess, MixedBodyAndDeformableNodeSeeEachOthersAcceptedMotion) {
    state.deformed_positions = {Vec3(0, 0, 1)};
    state.velocities = {Vec3(0, 0, -8)};
    mesh.node_to_rb = {-1};
    mesh.mass = {1};
    add_triangle({Vec3(-1, -1, 0), Vec3(2, -1, 0), Vec3(-1, 2, 0)},
        Vec3(0, 0, 8), Vec3::Zero(), Mode::TranslationOnly);
    auto targets = state.deformed_positions;
    targets[0].z() = .2;
    predict(targets);
    // The two targets cross. Processing either block first permits some motion
    // of the other, while a simultaneous unchecked update reverses their order.
    EXPECT_LT(positions[0].z(), 1);
    EXPECT_GT(centers[0].z(), 0);
    EXPECT_GT(positions[0].z(), centers[0].z());
    expect_consistent_pose(0);
}

TEST_F(RigidLevelGuess, CombinedWorldDisplacementPrioritizesBodyOverParticle) {
    add_point_and_spinning_face(3.3);
    auto targets = state.deformed_positions;
    targets[0].z() = .19;
    predict(targets);
    // The color probe moves the point 0.36 m first. The face then translates
    // 0.9 * 0.19 m vertically and rotates 0.33 rad in the xy plane. The
    // longest corner displacement is hypot(0.171, 2*sin(0.33/2)) = 0.370 m.
    // This exceeds 0.36 m even though neither component alone does. The
    // other two corners travel less than 0.36 m, so a mean would lose.
    EXPECT_NEAR(centers[0].z(), .35, 1e-10);
    EXPECT_GT(positions[0].z(), centers[0].z());
    EXPECT_NEAR(omega[0].z(), 3.3, 1e-10);
    expect_consistent_pose(0);

    // Halving the angular target puts the largest trial corner displacement
    // below the point's 0.36 m. The point now takes the first level.
    params.colored_ccd_guess_rotation_fraction = .5;
    predict(targets);
    EXPECT_NEAR(positions[0].z(), .19, 1e-10);
    EXPECT_NEAR(centers[0].z(), .9 * .19, 1e-8);
    EXPECT_NEAR(omega[0].z(), 1.65, 1e-10);
    expect_consistent_pose(0);
}

TEST_F(RigidLevelGuess, OrthogonalMotionUsesNetDisplacementInsteadOfSumOfLengths) {
    add_point_and_spinning_face(2.5);
    auto targets = state.deformed_positions;
    targets[0].z() = .19;
    predict(targets);
    // Center translation is 0.171 m, rotational chord length is 0.249 m.
    // Their sum exceeds the point's 0.36 m, but the actual corner displacement
    // is only 0.302 m. The point therefore reaches its target first.
    EXPECT_NEAR(positions[0].z(), .19, 1e-10);
    EXPECT_NEAR(centers[0].z(), .9 * .19, 1e-8);
    EXPECT_NEAR(omega[0].z(), 2.5, 1e-10);
    expect_consistent_pose(0);
}

TEST_F(RigidLevelGuess, ClippedProbeRotationContributesOnlyAcceptedMotion) {
    add_point_and_spinning_face(3.3);
    // The leading corner hits this stationary wall after about 0.02 radians.
    // The vertical translation alone clears this wall.
    add_triangle({Vec3(.994, .02, -1), Vec3(1.006, .02, -1), Vec3(1, .02, 2)},
        Vec3::Zero(), Vec3::Zero(), Mode::None);
    auto targets = state.deformed_positions;
    targets[0].z() = .19;
    predict(targets);
    // With the short accepted rotation the point wins the level assignment.
    // Using requested rotation instead would let the face translate to 0.35 m.
    EXPECT_NEAR(positions[0].z(), .19, 1e-10);
    EXPECT_NEAR(centers[0].z(), .9 * .19, 1e-8);
    EXPECT_GT(omega[0].z(), 0);
    EXPECT_LT(params.dt() * omega[0].z(), .025);
    expect_consistent_pose(0);
}

TEST_F(RigidLevelGuess, PureSpinSeedsLevelOnRotationOnlyContact) {
    const double rad = std::acos(-1.0) / 180.0;
    // Two tips swing toward one another from opposite centers. Each can take
    // its full turn if the other has not yet rotated. Their arcs conflict.
    add_triangle({Vec3(-1, 2, 0), Vec3(-1, -1, -.03), Vec3(-1, -1, .03)},
        Vec3::Zero(), Vec3(0, 0, -25 * rad / params.dt()), Mode::OrientationOnly);
    add_triangle({Vec3(1, 2, 0), Vec3(.97, -1, 0), Vec3(1.03, -1, 0)},
        Vec3::Zero(), Vec3(0, 0, 75 * rad / params.dt()), Mode::OrientationOnly);
    predict();
    // In probe order, body 0 turns 25 degrees and body 1 still turns more
    // than 25 degrees before CCD clips it. Body 1 therefore rotates first
    // after the probe poses are discarded.
    EXPECT_EQ(centers, state.x_coms);
    EXPECT_NEAR(params.dt() * omega[1].z(), 75 * rad, 1e-10);
    EXPECT_LT(omega[0].z(), 0);
    EXPECT_LT(-params.dt() * omega[0].z(), 24 * rad);
    expect_consistent_pose(0);
    expect_consistent_pose(1);
}

TEST_F(RigidLevelGuess, ParallelAndSerialMixedColorSweepsProduceTheSamePositions) {
    // Forty independent points share a color. Two of them approach different
    // moving rigid triangles and must see their translations in the next color.
    // This is large enough to take the predictor's OpenMP sweep path.
    for (int i = 0; i < 40; ++i) {
        state.deformed_positions.emplace_back(5.0 * i, 0, 1);
        state.velocities.emplace_back(0, 0, -8);
        mesh.node_to_rb.push_back(-1);
        mesh.mass.push_back(1);
    }
    for (int i = 0; i < 2; ++i) {
        const Vec3 origin(5.0 * i, 0, 0);
        add_triangle({origin + Vec3(-1, -1, 0), origin + Vec3(2, -1, 0),
            origin + Vec3(-1, 2, 0)}, Vec3(0, 0, 8), Vec3::Zero(), Mode::TranslationOnly);
    }
    auto targets = state.deformed_positions;
    for (int i = 0; i < 40; ++i) targets[i].z() = .2;
    params.colored_ccd_guess_iters = 3;
    params.use_parallel = false;
    predict(targets);
    const auto serial_positions = positions;
    const auto serial_centers = centers;
    for (int i = 0; i < 2; ++i) {
        EXPECT_GT(centers[i].z(), 0);
        EXPECT_LT(centers[i].z(), positions[i].z());
        EXPECT_LT(positions[i].z(), 1);
    }
    EXPECT_EQ(positions[39], targets[39]);

    params.use_parallel = true;
    predict(targets);
    EXPECT_EQ(positions, serial_positions);
    EXPECT_EQ(centers, serial_centers);
}

} // namespace
