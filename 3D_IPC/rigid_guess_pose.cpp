#include "initial_guess.h"
#include "initial_guess_internal.h"
#include "ccd.h"
#include "parallel_helper.h"
#include "safe_step.h"

#include <algorithm>
#include <cmath>
#include <exception>
#include <omp.h>
#include <stdexcept>
#include <vector>

// Other bodies are frozen throughout this body's turn. After one complete
// revolution its swept geometry repeats; two half-turn queries cover that
// entire path without asking endpoint quaternions to encode a full turn.
static void predict_rigid_rotation(const RefMesh& mesh, const DeformedState& state,
    const BroadPhase::Cache& contacts, const std::vector<int>& nt, const std::vector<int>& ss,
    int body, const Vec3& center, double dt, double angle, std::vector<Vec3>& positions,
    Vec4& orientation, Vec3& angular_iterate, bool cooperative) {
    const double pi = std::acos(-1.0);
    const double checked_angle = std::min(angle, 2.0 * pi);
    const int pieces = checked_angle > pi ? 2 : 1;
    const double end_fraction = checked_angle / angle;
    const Vec4& initial = state.orientations[body];
    const Vec3& spin = state.omega[body];
    const auto pose_at = [&](const Vec3& omega) {
        return quaternion_normalize(quaternion_from_angular_velocity(initial, omega, dt));
    };
    const auto publish = [&](double fraction) {
        angular_iterate = fraction * spin;
        orientation = pose_at(angular_iterate);
        for (std::size_t j = 0; j < mesh.rb_nodes[body].size(); ++j)
            positions[mesh.rb_nodes[body][j]] = world_space_position(
                mesh.ref_positions[body][j], center, orientation);
    };
    if (nt.empty() && ss.empty()) {
        publish(1.0);
        return;
    }
    for (int i = 0; i < pieces; ++i) {
        const double begin = end_fraction * i / pieces;
        const double end = end_fraction * (i + 1) / pieces;
        const Vec4 target = pose_at(end * spin);
        const double alpha = per_rigid_body_rotation_safe_step(mesh, contacts, nt, ss,
            positions, body, center, orientation, target, 0.9, cooperative);
        if (alpha < 1.0) {
            // Apply the same tiny-step pose/proxy safeguard as the rigid GS
            // update. The test uses this segment, whose axis is unambiguous.
            const auto accepted = rigid_pose_publication::accept_rotation(orientation,
                angular_iterate, orientation, target, alpha, orientation, dt);
            if (!accepted.preserve_proxy)
                publish(begin + alpha * (end - begin));
            return;
        }
        publish(i + 1 == pieces ? 1.0 : end);
    }
}

void collision_colored_ccd_initial_guess_rigid_level_based(const RefMesh& mesh,
    const DeformedState& state, const SimParams& params,
    const std::vector<Vec3>& deformable_targets, std::vector<Vec3>& positions,
    std::vector<Vec3>& centers, std::vector<Vec4>& orientations,
    std::vector<Vec3>& angular_iterates, BroadPhase& phase) {
    params.validate_colored_ccd_guess_parameters();
    const auto bodies = mesh.rb_nodes.size();
    const auto nodes = state.deformed_positions.size();
    if (state.x_coms.size() != bodies || state.v_coms.size() != bodies
        || state.orientations.size() != bodies || state.omega.size() != bodies
        || mesh.rb_update_modes.size() != bodies || mesh.ref_positions.size() != bodies
        || mesh.node_to_rb.size() != nodes
        || (!deformable_targets.empty() && deformable_targets.size() != nodes))
        throw std::invalid_argument("Rigid level-based CCD predictor: incompatible state or target sizes");
    centers = state.x_coms;
    orientations = state.orientations;
    positions = state.deformed_positions;
    angular_iterates.assign(bodies, Vec3::Zero());
    if (params.colored_ccd_guess_iters == 0) return;

    const double dt = params.dt();
    if (!(dt > 0) || !std::isfinite(dt))
        throw std::invalid_argument("Rigid level-based CCD predictor requires a positive finite timestep");
    const double fraction = params.colored_ccd_guess_fraction;
    std::vector<Vec3> body_targets = centers;
    std::vector<double> angles(bodies, 0.0);
    std::vector<Vec3> targets = positions;
    for (std::size_t b = 0; b < bodies; ++b) {
        if (updates_rigid_translation(mesh.rb_update_modes[b]))
            body_targets[b] += fraction * dt * state.v_coms[b];
        if (updates_rigid_orientation(mesh.rb_update_modes[b])) {
            angles[b] = dt * state.omega[b].norm();
            if (!std::isfinite(angles[b]))
                throw std::invalid_argument("Rigid level-based CCD predictor requires a finite rotation");
        }
    }
    for (std::size_t n = 0; n < deformable_targets.size(); ++n) {
        if (mesh.node_to_rb[n] < 0)
            targets[n] = fraction == 1.0 ? deformable_targets[n]
                : Vec3(positions[n] + fraction * (deformable_targets[n] - positions[n]));
    }
    predict_level_based_translations(mesh, params, state.deformed_positions, targets,
        body_targets, positions, centers, phase);

    if (std::none_of(angles.begin(), angles.end(), [](double angle) { return angle > 0; }))
        return;
    std::vector<AABB> boxes;
    boxes.reserve(nodes);
    for (const auto& p : positions) boxes.emplace_back(p, p);
    build_blue_boxes_rb(centers, orientations, angles, std::vector<double>(bodies, 0.0),
        mesh, boxes);
    for (std::size_t b = 0; b < bodies; ++b) {
        for (std::size_t j = 0; j < mesh.rb_nodes[b].size(); ++j) {
            const int n = mesh.rb_nodes[b][j];
            // Translation CCD may preserve a rounded world-space proxy. Its
            // offset from the canonical proxy has constant norm under rotation.
            const Vec3 canonical = world_space_position(mesh.ref_positions[b][j],
                centers[b], orientations[b]);
            const double offset = (positions[n] - canonical).norm();
            boxes[n].min.array() -= offset;
            boxes[n].max.array() += offset;
            boxes[n].expand(positions[n]);
        }
    }
    phase.initialize_surface_nodes(boxes, mesh, params.d_hat,
        BroadPhase::InitializationMode::GeneralSolver, /*retain_solver_data=*/false);
    std::vector<std::vector<int>> nt, ss;
    build_rb_contact_incidence(phase.cache(), mesh.node_to_rb, static_cast<int>(bodies), nt, ss);
    // Commit each body before checking the next one against its neighbors.
    // A single leader owns the poses. Its CCD tasks read the same positions
    // and join in contact order before it publishes the rotation.
    const auto rotate_bodies = [&](bool cooperative) {
        for (std::size_t b = 0; b < bodies; ++b) {
            if (angles[b] > 0.0)
                predict_rigid_rotation(mesh, state, phase.cache(), nt[b], ss[b],
                    static_cast<int>(b), centers[b], dt, angles[b], positions,
                    orientations[b], angular_iterates[b], cooperative);
        }
    };
    constexpr std::size_t min_team_pairs = 128;
    bool use_team = false;
    if (params.use_parallel && omp_get_max_threads() > 1 && !omp_in_parallel()) {
        for (std::size_t b = 0; b < bodies; ++b) {
            if (angles[b] > 0.0 && nt[b].size() + ss[b].size() >= min_team_pairs) {
                use_team = true;
                break;
            }
        }
    }
    if (!use_team) {
        rotate_bodies(false);
        return;
    }
    std::exception_ptr failure;
    #pragma omp parallel
    {
        #pragma omp master
        {
            try { rotate_bodies(true); }
            catch (...) { failure = std::current_exception(); }
        }
    }
    if (failure) std::rethrow_exception(failure);
}
