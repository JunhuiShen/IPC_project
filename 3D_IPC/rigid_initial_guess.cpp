#include "initial_guess_internal.h"
#include "parallel_helper.h"
#include "safe_step.h"

#include <algorithm>
#include <cmath>
#include <exception>
#include <limits>
#include <stdexcept>
#include <vector>

// One collision-graph vertex represents either one independently moving
// particle or a whole rigid body. A contact makes all its
// distinct blocks neighbors, including the corners on the same primitive.
static std::vector<std::vector<int>> guess_contact_graph(
    const BroadPhase::Cache& cache, const std::vector<int>& deformable,
    const std::vector<int>& node_to_block,
    const std::vector<std::vector<int>>& body_nt,
    const std::vector<std::vector<int>>& body_ss, bool parallel) {
    const int particles = static_cast<int>(deformable.size());
    const int blocks = particles + static_cast<int>(body_nt.size());
    std::vector<std::vector<int>> graph(blocks);
    #pragma omp parallel if(parallel && blocks >= 128)
    {
        // A worker needs one bit per block, independent of the number of
        // nearly coincident contact candidates. Clear only the entries used.
        std::vector<bool> seen(blocks, false);
        #pragma omp for schedule(dynamic, 16)
        for (int block = 0; block < blocks; ++block) {
            auto& row = graph[block];
            seen[block] = true;
            const auto add = [&](int node) {
                const int other = node_to_block[node];
                if (!seen[other]) {
                    seen[other] = true;
                    row.push_back(other);
                }
            };
            const auto add_nt = [&](std::size_t index) {
                const auto& pair = cache.nt_pairs[index];
                add(pair.node);
                for (int corner : pair.tri_v) add(corner);
            };
            const auto add_ss = [&](std::size_t index) {
                for (int node : cache.ss_pairs[index].v) add(node);
            };
            if (block < particles) {
                const int node = deformable[block];
                for (const auto& entry : cache.vertex_nt[node]) add_nt(entry.pair_index);
                for (const auto& entry : cache.vertex_ss[node]) add_ss(entry.pair_index);
            } else {
                const int rb = block - particles;
                for (int index : body_nt[rb]) add_nt(index);
                for (int index : body_ss[rb]) add_ss(index);
            }
            seen[block] = false;
            for (int neighbor : row) seen[neighbor] = false;
        }
    }
    return graph;
}

void predict_level_based_motion(const RefMesh& mesh, const DeformedState& state,
    const SimParams& params, const std::vector<Vec3>& targets,
    const std::vector<Vec3>& body_targets, const std::vector<double>& angles,
    std::vector<Vec3>& positions, std::vector<Vec3>& centers,
    std::vector<Vec4>& orientations, std::vector<Vec3>& angular_iterates, BroadPhase& phase) {
    const auto& start = state.deformed_positions;
    const auto& initial_centers = state.x_coms;
    std::vector<int> deformable;
    for (int node = 0; node < static_cast<int>(start.size()); ++node)
        if (mesh.node_to_rb[node] == -1) deformable.push_back(node);
    const bool moving_particle = std::any_of(deformable.begin(), deformable.end(),
        [&](int node) { return (targets[node].array() != start[node].array()).any(); });
    const bool translating = moving_particle || centers != body_targets;
    const bool rotating = std::any_of(angles.begin(), angles.end(),
        [](double angle) { return angle > 0.0; });
    if (!translating && !rotating) return;

    const int particles = static_cast<int>(deformable.size());
    const int blocks = particles + static_cast<int>(centers.size());
    const auto node_to_block = build_node_to_block(mesh.node_to_rb, deformable,
        static_cast<int>(centers.size()));

    // Cover every accepted center along the translation and every point of
    // the subsequent rotational arc, for both the probe and committed order.
    constexpr double gap = 1e-8;
    constexpr double eps = std::numeric_limits<double>::epsilon();
    double minimum_separation = gap;
    std::vector<AABB> boxes(start.size());
    if (rotating) {
        build_blue_boxes_rb(initial_centers, state.orientations, angles,
            std::vector<double>(centers.size(), 0.0), mesh, boxes);
        for (std::size_t rb = 0; rb < centers.size(); ++rb) {
            if (angles[rb] == 0.0) continue;
            const Vec3 shift = body_targets[rb] - initial_centers[rb];
            for (std::size_t j = 0; j < mesh.rb_nodes[rb].size(); ++j) {
                const int node = mesh.rb_nodes[rb][j];
                // Previously accepted world proxies may differ slightly from
                // the reconstructed pose. Rotation preserves that offset norm.
                const Vec3 canonical = world_space_position(mesh.ref_positions[rb][j],
                    initial_centers[rb], state.orientations[rb]);
                const double offset = (start[node] - canonical).stableNorm();
                boxes[node].min += shift.cwiseMin(0.0);
                boxes[node].max += shift.cwiseMax(0.0);
                boxes[node].min.array() -= offset;
                boxes[node].max.array() += offset;
            }
        }
    }
    for (std::size_t node = 0; node < start.size(); ++node) {
        const int rb = mesh.node_to_rb[node];
        Vec3 target = targets[node];
        if (rb >= 0) target = start[node] + (body_targets[rb] - initial_centers[rb]);
        if (!start[node].allFinite() || !target.allFinite())
            throw std::invalid_argument("level-based translation guess: nonfinite endpoint");
        if (rb < 0 || angles[rb] == 0.0) boxes[node] = AABB(start[node], start[node]);
        boxes[node].expand(start[node]);
        boxes[node].expand(target);
        for (int axis = 0; axis < 3; ++axis) {
            const double a = start[node][axis], b = target[axis];
            const double scale = std::max(std::abs(boxes[node].min[axis]), std::abs(boxes[node].max[axis]));
            const double padding = std::max({gap, 0.1 * std::abs(b - a), 64 * eps * scale});
            boxes[node].min[axis] -= padding;
            boxes[node].max[axis] += padding;
            if (params.exact_computation_fallback)
                minimum_separation = std::max(minimum_separation, 128 * eps * scale);
        }
        if (!boxes[node].min.allFinite() || !boxes[node].max.allFinite())
            throw std::invalid_argument("level-based translation guess: swept box overflow");
    }
    if (rotating) minimum_separation = std::max(minimum_separation, params.d_hat);
    const auto mode = BroadPhase::InitializationMode::GeneralSolver;
    if (!mesh.tets.empty() || !mesh.tet_nodes.empty())
        phase.initialize_surface_nodes(boxes, mesh, minimum_separation, mode);
    else
        phase.initialize(boxes, mesh, minimum_separation, mode);
    std::vector<std::vector<int>> body_nt, body_ss;
    build_rb_contact_incidence(phase.cache(), mesh.node_to_rb, static_cast<int>(centers.size()),
        body_nt, body_ss);
    prune_guess_contacts(phase, start, params, minimum_separation, &body_nt, &body_ss);
    const auto graph = guess_contact_graph(phase.cache(), deformable, node_to_block,
        body_nt, body_ss, params.use_parallel);
    std::vector<std::vector<int>> colors;
    greedy_color_conflict_graph(graph, colors);

    const auto advance = [&](int block, std::vector<double>& required_distances) {
        if (block < particles) {
            const int node = deformable[block];
            return advance_colored_guess_vertex(phase, positions, node, targets[node],
                params, required_distances);
        }
        const int rb = block - particles;
        const Vec3 before = centers[rb];
        const Vec3 delta = body_targets[rb] - before;
        if ((delta.array() == 0.0).all()) return 0;
        const double alpha = per_rigid_body_translation_safe_step(mesh, phase.cache(),
            body_nt[rb], body_ss[rb], positions, rb, delta, 0.9, false,
            params.use_original_linear_ccd());
        if (alpha == 1.0) centers[rb] = body_targets[rb];
        else centers[rb] = before + alpha * delta;
        const bool moved = (centers[rb].array() != before.array()).any();
        // Apply the displacement tested from the current proxies. Rebuilding
        // from their original positions can round a near-contact endpoint
        // differently from the segment CCD just approved.
        if (moved)
            for (int node : mesh.rb_nodes[rb]) positions[node] += alpha * delta;
        const bool unfinished = !((body_targets[rb] - centers[rb]).squaredNorm() < 1e-28);
        return (moved ? 1 : 0) | (unfinished ? 2 : 0);
    };

    const auto sweep = [&](const std::vector<std::vector<int>>& groups) {
        int status = 0;
        std::exception_ptr failure;
        #pragma omp parallel if(params.use_parallel && blocks >= 32)
        {
            std::vector<double> required_distances;
            for (const auto& group : groups) {
                #pragma omp for schedule(dynamic, 1) reduction(|:status)
                for (int k = 0; k < static_cast<int>(group.size()); ++k) {
                    try {
                        status |= advance(group[k], required_distances);
                    } catch (...) {
                        #pragma omp critical(rigid_translation_guess_exception)
                        { if (!failure) failure = std::current_exception(); }
                    }
                }
            }
        }
        if (failure) std::rethrow_exception(failure);
        return status;
    };

    const auto rotate = [&](const std::vector<std::vector<int>>& groups) {
        if (!rotating) return;
        std::vector<int> body_order;
        for (const auto& group : groups)
            for (int block : group)
                if (block >= particles && angles[block - particles] > 0.0)
                    body_order.push_back(block - particles);
        sweep_guess_rotations(mesh, state, params, phase.cache(), body_nt, body_ss,
            body_order, angles, centers, positions, orientations, angular_iterates);
    };

    if (translating) sweep(colors);
    rotate(colors);
    std::vector<double> movement(blocks, 0.0);
    for (int k = 0; k < particles; ++k) {
        const int node = deformable[k];
        movement[k] = (positions[node] - start[node]).stableNorm();
    }
    for (int rb = 0; rb < static_cast<int>(centers.size()); ++rb) {
        if (angles[rb] == 0.0 && body_targets[rb] == initial_centers[rb]) {
            movement[particles + rb] = -1.0;
            continue;
        }
        // Compare endpoints of each actual world-space vertex. Translation
        // and rotation may cancel for one vertex and reinforce for another.
        for (const int node : mesh.rb_nodes[rb])
            movement[particles + rb] = std::max(movement[particles + rb],
                (positions[node] - start[node]).stableNorm());
    }
    positions = start;
    centers = initial_centers;
    if (rotating) {
        orientations = state.orientations;
        std::fill(angular_iterates.begin(), angular_iterates.end(), Vec3::Zero());
    }
    std::vector<int> levels;
    build_colored_guess_levels(graph, movement, levels);

    // Stable sorting the color-major order by level keeps every group a
    // subset of a conflict-free color, even if a level has multiple colors.
    std::vector<int> order, block_color(blocks);
    for (int color = 0; color < static_cast<int>(colors.size()); ++color)
        for (int block : colors[color]) {
            if (movement[block] < 0.0) continue;
            order.push_back(block);
            block_color[block] = color;
        }
    std::stable_sort(order.begin(), order.end(),
        [&](int a, int b) { return levels[a] < levels[b]; });
    std::vector<std::vector<int>> groups;
    int previous = -1;
    for (int block : order) {
        if (previous < 0 || levels[block] != levels[previous]
            || block_color[block] != block_color[previous]) groups.emplace_back();
        groups.back().push_back(block);
        previous = block;
    }
    if (translating) {
        for (int it = 0; it < params.colored_ccd_guess_iters; ++it) {
            const int status = sweep(groups);
            if (status != 3) break; // all targets reached or no represented motion
        }
    }
    rotate(groups);
}
