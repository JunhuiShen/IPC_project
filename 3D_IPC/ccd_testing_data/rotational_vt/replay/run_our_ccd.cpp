#include "run_ccd_queries.hpp"
#include "ccd.h"

static std::pair<bool, double> evaluate(const Query& query) {
    Vec3 x[4];
    for (int i = 0; i < 4; ++i) {
        const auto& p = query.vertices[i];
        x[i] = Vec3(p[0], p[1], p[2]);
    }
    const Vec3 zero = Vec3::Zero();
    const Vec4 identity(1, 0, 0, 0);
    double toi = 1.0;
    if (query.rotation) {
        const auto& w = query.quaternion;
        Vec4 q(w[0], w[1], w[2], w[3]);
        if (query.edge_edge) {
            const int m = 2 * query.moving;
            const int s = 2 - m;
            const bool hit = segment_segment_rb_rotation_ccd(
                x[m], x[m + 1], zero, q, identity, x[s], x[s + 1], toi);
            return {hit, toi};
        }
        if (query.moving == 1) {
            q[1] = -q[1];
            q[2] = -q[2];
            q[3] = -q[3];
        }
        const bool hit = point_triangle_rb_rotation_ccd(
            x[0], zero, q, identity, x[1], x[2], x[3], toi);
        return {hit, toi};
    }

    const auto& delta = query.translation;
    const Vec3 d(delta[0], delta[1], delta[2]);
    constexpr bool original = true; // exact_computation_fallback=false
    const double eps = 1e-12;
    CCDResult result;
    if (query.edge_edge) {
        const int m = 2 * query.moving;
        const int s = 2 - m;
        result = segment_segment_linear_ccd(x[m], d, x[m + 1], d, x[s], x[s + 1],
                                            eps, original);
    } else {
        const Vec3 relative = query.moving == 0 ? d : -d;
        result = node_triangle_linear_ccd(x[0], relative, x[1], zero, x[2], zero, x[3], zero,
                                          eps, original);
    }
    return {result.collision, result.t};
}

int main(int argc, char* argv[]) {
    return run_queries(argc, argv, evaluate);
}
