#pragma once

#include "broad_phase.h"
#include "initial_guess.h"

// Advance a single deformable vertex. Bit 0 indicates movement, bit 1 remaining displacement.
int advance_colored_guess_vertex(const BroadPhase& phase, std::vector<Vec3>& positions,
    int vertex, const Vec3& target, const SimParams& params, std::vector<double>& required_distances);

// Input adjacency is bidirectional. Negative movement excludes a block from the level-zero seeds.
void build_colored_guess_levels(const std::vector<std::vector<int>>& adjacency,
    const std::vector<double>& movement, std::vector<int>& levels);

void prune_guess_contacts(BroadPhase& phase, const std::vector<Vec3>& start,
    const SimParams& params, double minimum_separation,
    std::vector<std::vector<int>>* body_nt = nullptr, std::vector<std::vector<int>>* body_ss = nullptr);

void predict_level_based_motion(const RefMesh& mesh, const DeformedState& state,
    const SimParams& params, const std::vector<Vec3>& targets,
    const std::vector<Vec3>& body_targets, const std::vector<double>& angles,
    std::vector<Vec3>& positions, std::vector<Vec3>& centers,
    std::vector<Vec4>& orientations, std::vector<Vec3>& angular_iterates,
    BroadPhase& phase);

// Visit rotating bodies in the supplied order, publishing each accepted pose
// before its neighbors are tested. All bodies start with their original orientation.
void sweep_guess_rotations(const RefMesh& mesh, const DeformedState& state,
    const SimParams& params, const BroadPhase::Cache& contacts,
    const std::vector<std::vector<int>>& body_nt, const std::vector<std::vector<int>>& body_ss,
    const std::vector<int>& body_order, const std::vector<double>& angles,
    const std::vector<Vec3>& centers, std::vector<Vec3>& positions,
    std::vector<Vec4>& orientations, std::vector<Vec3>& angular_iterates);
