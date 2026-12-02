#pragma once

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

void predict_level_based_translations(const RefMesh& mesh, const SimParams& params,
    const std::vector<Vec3>& start, const std::vector<Vec3>& targets,
    const std::vector<Vec3>& body_targets, std::vector<Vec3>& positions,
    std::vector<Vec3>& centers, BroadPhase& phase);
