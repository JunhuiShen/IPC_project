"""Checkpoint motion boxes prune VBD contact incidence while preserving graph colors."""

import unittest

import numpy as np
import warp as wp

from gpu.dat_color_ccd import ColorCcd
from gpu.dat_color_contacts import ColorContactForces
from gpu.dat_tests.test_barrier_coloring import graph_model, make_graph


def scene(device, pruning):
    # Each primitive type has a broad-phase false positive, an active pair,
    # and an inactive pair that can cross inside this checkpoint's boxes.
    points = [[0, 0, 0], [1, 0, 0], [0, 1, 0],
              [.9, .9, 0], [.25, .25, .001], [.25, .25, .014]]
    edges = []
    for x, ends in ((3, [[0, .5, 0], [.5, 1, 0]]),
                    (6, [[0, 1, .001], [1, 0, .001]]),
                    (9, [[0, 1, .014], [1, 0, .014]])):
        first = len(points)
        points.extend((x + dx, dy, dz) for dx, dy, dz in [[0, 0, 0], [1, 1, 0], *ends])
        edges.extend([[-1, -1, first, first + 1], [-1, -1, first + 2, first + 3]])
    model = graph_model(device, points, [[0, 1, 2]], edges)
    boxes, graph, error = make_graph(model)
    ccd = ColorCcd(model, boxes, graph, error, motion_box_pruning=pruning)
    boxes.radii.fill_(.01)
    return boxes, graph, ccd, error


def refresh(boxes, graph, ccd, positions):
    boxes.update(positions)
    graph.update()
    ccd.refresh(positions)


RAW_PT = {(v, 0, 1, 2) for v in (3, 4, 5)}
RAW_EE = {(v, v + 1, v + 2, v + 3) for v in (6, 10, 14)}
FALSE_POSITIVES = {(3, 0, 1, 2), (6, 7, 8, 9)}


class MotionBoxPruningTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        wp.init()
        cls.devices = [wp.get_device("cpu"), *wp.get_cuda_devices()]

    def assert_incidence(self, graph, ccd, kept):
        count = int(graph.candidate_count.numpy()[0])
        nodes = [tuple(row) for row in graph.candidate_nodes.numpy()[:count]]
        colors = graph.colors.numpy()
        offsets, ids = ccd.offsets.numpy(), ccd.pair_ids.numpy()
        retained_ids = [pair for pair, corners in enumerate(nodes) if corners in kept]
        self.assertEqual(len(retained_ids), len(kept))
        self.assertEqual(offsets[0], 0)
        self.assertEqual(offsets[-1], 4 * len(kept))
        for color in range(graph.n):
            expected = [pair for pair in retained_ids if color in colors[list(nodes[pair])]]
            self.assertEqual(sorted(ids[offsets[color]:offsets[color + 1]].tolist()), expected)
        return nodes

    def test_pruning_preserves_raw_graph_and_filters_pt_and_ee_incidence(self):
        for device in self.devices:
            raw_colors = None
            for pruning in (False, True):
                with self.subTest(device=str(device), pruning=pruning):
                    boxes, graph, ccd, error = scene(device, pruning)
                    refresh(boxes, graph, ccd, graph.model.particle_q)
                    kept = RAW_PT | RAW_EE
                    if pruning:
                        kept = kept - FALSE_POSITIVES
                    nodes = self.assert_incidence(graph, ccd, kept)
                    split = int(graph.candidate_offsets.numpy()[graph.n])
                    self.assertCountEqual(nodes[:split], RAW_PT)
                    self.assertCountEqual(nodes[split:], RAW_EE)
                    if pruning:
                        np.testing.assert_array_equal(graph.colors.numpy(), raw_colors)
                        self.assertEqual(ccd.keep_pairs.dtype, wp.uint8)
                        np.testing.assert_array_equal(ccd.keep_pairs.numpy()[:len(nodes)],
                                                      [pair in kept for pair in nodes])
                    else:
                        raw_colors = graph.colors.numpy().copy()
                    self.assertEqual(int(error.numpy()[0]), 0)

    def test_pair_that_approaches_after_refresh_gets_barrier_force_and_ccd(self):
        for device in self.devices:
            results = []
            for pruning in (False, True):
                with self.subTest(device=str(device), pruning=pruning):
                    boxes, graph, ccd, error = scene(device, pruning)
                    q = wp.clone(graph.model.particle_q)
                    refresh(boxes, graph, ccd, q)
                    forces = wp.zeros(graph.n, wp.vec3, device=device)
                    hessians = wp.zeros(graph.n, wp.mat33, device=device)
                    assembly = ColorContactForces(graph.model, graph, ccd, error, k_barrier=100.)
                    assembly.refresh()
                    graph.current_color.fill_(int(graph.colors.numpy()[5]))
                    # Triangle and previously inactive point both move within their
                    # original boxes, closing their 14 mm gap to half a millimeter.
                    moved = q.numpy().copy()
                    moved[:3, 2] = .007
                    moved[5, 2] = .0075
                    q.assign(moved)
                    reference = wp.clone(q)
                    assembly.assemble(q, reference, .01, .002, 0., .01, forces, hessians)
                    force = forces.numpy()[5].copy()
                    hessian = hessians.numpy()[5].copy()
                    self.assertGreater(float(force[2]), 0.)
                    self.assertGreater(float(hessian[2, 2]), 0.)
                    proposal = np.zeros_like(moved)
                    proposal[5, 2] = -.002
                    ccd.apply(q, reference, wp.array(proposal, wp.vec3, device=device))
                    accepted_height = q.numpy()[5, 2]
                    self.assertGreater(accepted_height, moved[0, 2])
                    self.assertLess(accepted_height, moved[5, 2])
                    self.assertEqual(int(error.numpy()[0]), 0)
                    results.append((force, hessian, accepted_height))
            for raw, filtered in zip(*results):
                np.testing.assert_array_equal(raw, filtered)

    def test_new_checkpoint_recomputes_decisions_for_active_empty_and_restored_rows(self):
        for device in self.devices:
            for captured in ((False, True) if device.is_cuda else (False,)):
                with self.subTest(device=str(device), captured=captured):
                    boxes, graph, ccd, error = scene(device, True)
                    # Solver state is separate from the model's rest positions.
                    positions = wp.clone(graph.model.particle_q)
                    initial = positions.numpy().copy()
                    active = initial.copy()
                    active[3] = [.25, .25, .001]
                    active[8:10] = [[3, 1, .001], [4, 0, .001]]
                    empty = initial.copy()
                    empty[3:6, 2] += 2
                    for v in (8, 12, 16):
                        empty[v:v + 2, 2] += 2
                    refresh(boxes, graph, ccd, positions)
                    if captured:
                        with wp.ScopedCapture(device=device) as capture:
                            refresh(boxes, graph, ccd, positions)
                    for q, kept in ((active, RAW_PT | RAW_EE), (empty, set()),
                                    (initial, (RAW_PT | RAW_EE) - FALSE_POSITIVES)):
                        positions.assign(q)
                        if captured:
                            wp.capture_launch(capture.graph)
                        else:
                            refresh(boxes, graph, ccd, positions)
                        nodes = self.assert_incidence(graph, ccd, kept)
                        self.assertEqual(len(nodes), 6 if kept else 0)
                        self.assertEqual(int(error.numpy()[0]), 0)


if __name__ == "__main__":
    unittest.main()
