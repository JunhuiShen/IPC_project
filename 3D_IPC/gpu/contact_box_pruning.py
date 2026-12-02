"""Whole-movement-box separation for VBD point–triangle and edge–edge pairs."""

import warp as wp

from .warp_build import configure_module as _configure


def configure_module(module=None):
    """Provide closest-point arithmetic to a Warp kernel that calls boxes_separated."""
    return _configure(__name__ if module is None else module, ("original_contact.cuh",))


@wp.func_native(r"""
    using namespace ipc_gpu::solver::original_contact_detail;
    if ((kind != 0 && kind != 1) || !(d_hat > 0.0) || !finite(d_hat)) return false;

    double points[4][3], lo[4][3], hi[4][3];
    for (int i = 0; i < 4; ++i) {
        const int node = nodes[i];
        if (node < 0 || node >= centers.shape[0] || node >= lower.shape[0] || node >= upper.shape[0])
            return false;
        for (int k = 0; k < 3; ++k) {
            points[i][k] = double(centers.data[node][k]);
            lo[i][k] = double(lower.data[node][k]);
            hi[i][k] = double(upper.data[node][k]);
            if (!finite(points[i][k]) || !finite(lo[i][k]) || !finite(hi[i][k])
                || !(hi[i][k] - lo[i][k] >= 2e-10)
                || !(lo[i][k] + 1e-10 <= hi[i][k] - 1e-10)
                || points[i][k] < lo[i][k] || points[i][k] > hi[i][k])
                return false;
        }
    }

    // Opposing vertex boxes sharing even a boundary point cannot be separated.
    const int split = kind == 0 ? 1 : 2;
    for (int a = 0; a < split; ++a) {
        for (int b = split; b < 4; ++b) {
            bool overlap = true;
            for (int k = 0; k < 3; ++k)
                overlap = overlap && lo[a][k] <= hi[b][k] && lo[b][k] <= hi[a][k];
            if (overlap) return false;
        }
    }

    // Closest points at the checkpoint only propose an axis. A rounded or
    // degenerate witness cannot discard a candidate on its own.
    double axis[3];
    if (kind == 0) {
        PtGeometry closest;
        point_triangle_distance(points, 1e-12, closest);
        sub3(points[0], closest.closest, axis);
    } else {
        EeGeometry closest;
        segment_segment_distance_fast<true>(points, 1e-12, closest);
        sub3(closest.closest_point_1, closest.closest_point_2, axis);
    }
    double scale = 0.0;
    for (int k = 0; k < 3; ++k) {
        if (!finite(axis[k])) return false;
        scale = fmax(scale, fabs(axis[k]));
    }
    if (!(scale > 0.0)) return false;
    for (int k = 0; k < 3; ++k) axis[k] /= scale;

    // Each primitive stays inside the convex hull of its closed vertex boxes.
    // The signed endpoints below are the extrema over all corners of each box.
    double side_lo[2] = {DBL_MAX, DBL_MAX}, side_hi[2] = {-DBL_MAX, -DBL_MAX};
    double magnitude = 0.0;
    for (int i = 0; i < 4; ++i) {
        double projected_lo = 0.0, projected_hi = 0.0, absolute_sum = 0.0;
        for (int k = 0; k < 3; ++k) {
            const double d = axis[k];
            projected_lo += d * (d >= 0.0 ? lo[i][k] : hi[i][k]);
            projected_hi += d * (d >= 0.0 ? hi[i][k] : lo[i][k]);
            absolute_sum += fabs(d) * fmax(fabs(lo[i][k]), fabs(hi[i][k]));
        }
        if (!finite(projected_lo) || !finite(projected_hi) || !finite(absolute_sum)) return false;
        magnitude = fmax(magnitude, absolute_sum);
        const int side = i < split ? 0 : 1;
        side_lo[side] = fmin(side_lo[side], projected_lo);
        side_hi[side] = fmax(side_hi[side], projected_hi);
    }
    const double gap = fmax(side_lo[0] - side_hi[1], side_lo[1] - side_hi[0]);
    const double threshold = d_hat * norm3(axis);
    // The CPU certificate bounds absolute error by scaling with sums of
    // absolute products, including when projected coordinates nearly cancel.
    // 0x1p-1065 = 512 * denorm_min covers subnormal operations.
    const double padding = 512.0 * DBL_EPSILON * (magnitude + threshold) + 0x1p-1065;
    return finite(gap) && finite(threshold) && finite(padding) && gap > threshold + padding;
""")
def boxes_separated(
    centers: wp.array[wp.vec3], lower: wp.array[wp.vec3], upper: wp.array[wp.vec3],
    nodes: wp.vec4i, kind: int, d_hat: wp.float64,
) -> bool: ...


configure_module()
