#include "run_ccd_queries.hpp"
#include <ccd/piecewise_linear/time_of_impact.hpp>

using namespace ipc;
using namespace ipc::rigid;

static RigidBody create_body(const Query& query, int side) {
    const int offset = side == 0 ? 0 : query.edge_edge ? 2 : 1;
    const int count = query.edge_edge ? 2 : side == 0 ? 1 : 3;
    Eigen::MatrixXd vertices(count, 3);
    for (int i = 0; i < count; ++i)
        for (int j = 0; j < 3; ++j)
            vertices(i, j) = query.vertices[offset + i][j];
    const PoseD zero = PoseD::Zero(3);
    Eigen::MatrixXi edges(count > 1 ? (count == 2 ? 1 : 3) : 0, 2);
    Eigen::MatrixXi faces(count == 3 ? 1 : 0, 3);
    if (count == 2)
        edges << 0, 1;
    if (count == 3) {
        edges << 0, 1, 1, 2, 2, 0;
        faces << 0, 1, 2;
    }
    RigidBody body(vertices, edges, faces, zero, zero, zero, 1.0,
                   VectorMax6b::Zero(zero.ndof()), false, side);
    // As in upstream src/tools/time_ccd.cpp, retain the supplied local
    // coordinates instead of the constructor's inertia-aligned coordinates.
    body.vertices = vertices;
    body.pose.position.setZero();
    body.pose.rotation.setZero();
    return body;
}

static std::pair<bool, double> evaluate(const Query& query) {
    const PoseD zero = PoseD::Zero(3);
    PoseD target = zero;
    if (query.rotation) {
        const auto& q = query.quaternion;
        const Eigen::Vector3d vector(q[1], q[2], q[3]);
        const double norm = vector.norm();
        target.rotation = (2 * std::atan2(norm, q[0]) / norm) * vector;
    } else {
        const auto& d = query.translation;
        target.position = Eigen::Vector3d(d[0], d[1], d[2]);
    }
    const RigidBody body0 = create_body(query, 0);
    const RigidBody body1 = create_body(query, 1);
    const PoseD& target0 = query.moving == 0 ? target : zero;
    const PoseD& target1 = query.moving == 1 ? target : zero;
    double toi = 1;
    const bool hit = query.edge_edge
        ? compute_piecewise_linear_edge_edge_time_of_impact(
            body0, zero, target0, 0, body1, zero, target1, 0, toi)
        : compute_piecewise_linear_face_vertex_time_of_impact(
            body0, zero, target0, 0, body1, zero, target1, 0, toi);
    return {hit, toi};
}

int main(int argc, char* argv[]) {
    spdlog::set_level(spdlog::level::off);
    return run_queries(argc, argv, evaluate);
}
