# Individual Lean checks

Status: **PASS**

Toolchain: `leanprover/lean4:v4.36.0`

Base input revision SHA-256: `f34c928554a14f1ac994e5a246e97edb51ad3c557c77815c8124c05fe30a2a05`

Current amendments:

- Replace lem:barrier_filtering with Conservative barrier and friction filtering, including the explicit point–plane and edge–edge bounds.
- Remove the separate swept-AABB CCD-pruning lemma lem:swept_culling at the user’s request.
- Keep the full pointwise color-update proof in Lean, factor uniform separation and pair-path locality into checked Solver helpers, and add a conservative-prefix filtering theorem; the manuscript gives the result statements and Lean references.
- Add P27 and P29-P31: complete scalar rotational roots, normalized quaternion predictor and rotation differentials, inertial energy derivatives and trace identities, and the full second-order rigid potential pullback. Audit each supporting declaration as well as each principal theorem.
- Add P28 for exact finite rotational contact and safe prefixes. Extend P29 with the explicit quaternion exponential Jacobians, Hessians and zero-speed limits. Check an isolated zero-radius edge contact at the initial pose.
- Add P32 for exact planar point-segment rotational CCD and a regression for an on-axis point already in contact.
- Retire P18, the standalone cubic coplanarity expansion for general linear trajectories.

Each row used a separate, fresh Lean invocation after building its imports.

| File | Result | Axioms | Log |
| --- | --- | --- | --- |
| [P01VertexTriangle.lean](../Proofs/P01VertexTriangle.lean) | PASS | Classical.choice, Quot.sound, propext | [P01](P01.log) |
| [P02EdgeEdge.lean](../Proofs/P02EdgeEdge.lean) | PASS | Classical.choice, Quot.sound, propext | [P02](P02.log) |
| [P03CoplanarityTime.lean](../Proofs/P03CoplanarityTime.lean) | PASS | Classical.choice, Quot.sound, propext | [P03](P03.log) |
| [P04EdgeParameters.lean](../Proofs/P04EdgeParameters.lean) | PASS | Classical.choice, Quot.sound, propext | [P04](P04.log) |
| [P05StepFiltering.lean](../Proofs/P05StepFiltering.lean) | PASS | Classical.choice, Quot.sound, propext | [P05](P05.log) |
| [P06Registration.lean](../Proofs/P06Registration.lean) | PASS | Classical.choice, Quot.sound, propext | [P06](P06.log) |
| [P07ColorUpdate.lean](../Proofs/P07ColorUpdate.lean) | PASS | Classical.choice, Quot.sound, propext | [P07](P07.log) |
| [P08CollisionFreeInvariant.lean](../Proofs/P08CollisionFreeInvariant.lean) | PASS | Classical.choice, Quot.sound, propext | [P08](P08.log) |
| [P09ConvexHullCulling.lean](../Proofs/P09ConvexHullCulling.lean) | PASS | Classical.choice, Quot.sound, propext | [P09](P09.log) |
| [P10BarrierFiltering.lean](../Proofs/P10BarrierFiltering.lean) | PASS | Classical.choice, Quot.sound, propext | [P10](P10.log) |
| [P12SeparationReuse.lean](../Proofs/P12SeparationReuse.lean) | PASS | Classical.choice, Quot.sound, propext | [P12](P12.log) |
| [P13BarycentricContainment.lean](../Proofs/P13BarycentricContainment.lean) | PASS | Classical.choice, Quot.sound, propext | [P13](P13.log) |
| [P14SupportingDistanceBounds.lean](../Proofs/P14SupportingDistanceBounds.lean) | PASS | Classical.choice, Quot.sound, propext | [P14](P14.log) |
| [P15SweptClearance.lean](../Proofs/P15SweptClearance.lean) | PASS | Classical.choice, Quot.sound, propext | [P15](P15.log) |
| [P16LinearTrajectory.lean](../Proofs/P16LinearTrajectory.lean) | PASS | Classical.choice, Quot.sound, propext | [P16](P16.log) |
| [P17SingleVertexKinematics.lean](../Proofs/P17SingleVertexKinematics.lean) | PASS | Classical.choice, Quot.sound, propext | [P17](P17.log) |
| [P19DistanceContinuity.lean](../Proofs/P19DistanceContinuity.lean) | PASS | Classical.choice, Quot.sound, propext | [P19](P19.log) |
| [P20RigidBlueBox.lean](../Proofs/P20RigidBlueBox.lean) | PASS | Classical.choice, Quot.sound, propext | [P20](P20.log) |
| [P21RigidArcContainment.lean](../Proofs/P21RigidArcContainment.lean) | PASS | Classical.choice, Quot.sound, propext | [P21](P21.log) |
| [P22SphericalCapBounds.lean](../Proofs/P22SphericalCapBounds.lean) | PASS | Classical.choice, Quot.sound, propext | [P22](P22.log) |
| [P23FrictionFiltering.lean](../Proofs/P23FrictionFiltering.lean) | PASS | Classical.choice, Quot.sound, propext | [P23](P23.log) |
| [P24RigidTranslationCCD.lean](../Proofs/P24RigidTranslationCCD.lean) | PASS | Classical.choice, Quot.sound, propext | [P24](P24.log) |
| [P25ArcFirstExit.lean](../Proofs/P25ArcFirstExit.lean) | PASS | Classical.choice, Quot.sound, propext | [P25](P25.log) |
| [P26FirstCollision.lean](../Proofs/P26FirstCollision.lean) | PASS | Classical.choice, Quot.sound, propext | [P26](P26.log) |
| [P27RotationalCandidates.lean](../Proofs/P27RotationalCandidates.lean) | PASS | Classical.choice, Quot.sound, propext | [P27](P27.log) |
| [P28RotationalContact.lean](../Proofs/P28RotationalContact.lean) | PASS | Classical.choice, Quot.sound, propext | [P28](P28.log) |
| [P29RigidDifferentials.lean](../Proofs/P29RigidDifferentials.lean) | PASS | Classical.choice, Quot.sound, propext | [P29](P29.log) |
| [P30RigidInertia.lean](../Proofs/P30RigidInertia.lean) | PASS | Classical.choice, Quot.sound, propext | [P30](P30.log) |
| [P31RigidEnergy.lean](../Proofs/P31RigidEnergy.lean) | PASS | Classical.choice, Quot.sound, propext | [P31](P31.log) |
| [P32PlanarPointSegmentCCD.lean](../Proofs/P32PlanarPointSegmentCCD.lean) | PASS | Classical.choice, Quot.sound, propext | [P32](P32.log) |

## Property interpretation checks

Status: **PASS**. [Lean audit module](../Proofs/PropertyAudit.lean); [log](property_audit.log).

- `ProofCheck.PropertyAudit.coordinate_products_are_standard`
- `ProofCheck.PropertyAudit.triple_is_signed_volume_determinant`
- `ProofCheck.PropertyAudit.singleton_distance_is_euclidean`
- `ProofCheck.PropertyAudit.nonzero_vertex_motion_is_affine`
- `ProofCheck.PropertyAudit.edge_formula_meets_supporting_lines`
- `ProofCheck.PropertyAudit.coloring_is_essential`
- `ProofCheck.PropertyAudit.paper_ccd_safety_factor`
- `ProofCheck.PropertyAudit.conservative_prefix_filter_is_safe`
- `ProofCheck.PropertyAudit.rotation_matches_quadratic_map`
- `ProofCheck.PropertyAudit.endpoint_only_arc_test_is_insufficient`
- `ProofCheck.PropertyAudit.vertex_triangle_plane_bound_matches_distance`
- `ProofCheck.PropertyAudit.edge_edge_line_bound_matches_distance`
- `ProofCheck.PropertyAudit.inactive_barrier_does_not_cancel_a_frozen_force`
- `ProofCheck.PropertyAudit.rotational_tangency_is_retained`
- `ProofCheck.PropertyAudit.persistent_rotation_is_identified`
- `ProofCheck.PropertyAudit.rotational_axis_hit_is_initial`
- `ProofCheck.PropertyAudit.planar_point_on_axis_hits_at_zero`
- `ProofCheck.PropertyAudit.rigid_rotation_curvature_is_nonzero`

The descriptions and assumptions were reviewed in [PROPERTY_AUDIT.md](../PROPERTY_AUDIT.md).

These are mathematical proofs under the hypotheses in each theorem.
See [README](../README.md) for the solver contracts and formalization scope.
