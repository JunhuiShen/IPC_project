# Individual Lean checks

Status: **PASS**

Toolchain: `leanprover/lean4:v4.36.0`

Base input revision SHA-256: `f34c928554a14f1ac994e5a246e97edb51ad3c557c77815c8124c05fe30a2a05`

Current amendments:

- Replace lem:barrier_filtering with Conservative barrier and friction filtering, including the explicit point–plane and edge–edge bounds.
- Remove the separate swept-AABB CCD-pruning lemma lem:swept_culling at the user’s request.

Each row used a separate, fresh Lean invocation after building its imports.

| File | Result | Axioms | Log |
| --- | --- | --- | --- |
| [P01VertexTriangle.lean](../Proofs/P01VertexTriangle.lean) | PASS | propext, Classical.choice, Quot.sound | [P01](P01.log) |
| [P02EdgeEdge.lean](../Proofs/P02EdgeEdge.lean) | PASS | propext, Classical.choice, Quot.sound | [P02](P02.log) |
| [P03CoplanarityTime.lean](../Proofs/P03CoplanarityTime.lean) | PASS | propext, Classical.choice, Quot.sound | [P03](P03.log) |
| [P04EdgeParameters.lean](../Proofs/P04EdgeParameters.lean) | PASS | propext, Classical.choice, Quot.sound | [P04](P04.log) |
| [P05StepFiltering.lean](../Proofs/P05StepFiltering.lean) | PASS | propext, Classical.choice, Quot.sound | [P05](P05.log) |
| [P06Registration.lean](../Proofs/P06Registration.lean) | PASS | propext, Classical.choice, Quot.sound | [P06](P06.log) |
| [P07ColorUpdate.lean](../Proofs/P07ColorUpdate.lean) | PASS | propext, Classical.choice, Quot.sound | [P07](P07.log) |
| [P08CollisionFreeInvariant.lean](../Proofs/P08CollisionFreeInvariant.lean) | PASS | propext, Classical.choice, Quot.sound | [P08](P08.log) |
| [P09ConvexHullCulling.lean](../Proofs/P09ConvexHullCulling.lean) | PASS | propext, Classical.choice, Quot.sound | [P09](P09.log) |
| [P10BarrierFiltering.lean](../Proofs/P10BarrierFiltering.lean) | PASS | propext, Classical.choice, Quot.sound | [P10](P10.log) |
| [P12SeparationReuse.lean](../Proofs/P12SeparationReuse.lean) | PASS | propext, Classical.choice, Quot.sound | [P12](P12.log) |
| [P13BarycentricContainment.lean](../Proofs/P13BarycentricContainment.lean) | PASS | propext, Classical.choice, Quot.sound | [P13](P13.log) |
| [P14SupportingDistanceBounds.lean](../Proofs/P14SupportingDistanceBounds.lean) | PASS | propext, Classical.choice, Quot.sound | [P14](P14.log) |
| [P15SweptClearance.lean](../Proofs/P15SweptClearance.lean) | PASS | propext, Classical.choice, Quot.sound | [P15](P15.log) |
| [P16LinearTrajectory.lean](../Proofs/P16LinearTrajectory.lean) | PASS | propext, Classical.choice, Quot.sound | [P16](P16.log) |
| [P17SingleVertexKinematics.lean](../Proofs/P17SingleVertexKinematics.lean) | PASS | propext, Classical.choice, Quot.sound | [P17](P17.log) |
| [P18CubicExpansion.lean](../Proofs/P18CubicExpansion.lean) | PASS | propext, Classical.choice, Quot.sound | [P18](P18.log) |
| [P19DistanceContinuity.lean](../Proofs/P19DistanceContinuity.lean) | PASS | propext, Classical.choice, Quot.sound | [P19](P19.log) |
| [P20RigidBlueBox.lean](../Proofs/P20RigidBlueBox.lean) | PASS | propext, Classical.choice, Quot.sound | [P20](P20.log) |
| [P21RigidArcContainment.lean](../Proofs/P21RigidArcContainment.lean) | PASS | propext, Classical.choice, Quot.sound | [P21](P21.log) |
| [P22SphericalCapBounds.lean](../Proofs/P22SphericalCapBounds.lean) | PASS | propext, Classical.choice, Quot.sound | [P22](P22.log) |
| [P23FrictionFiltering.lean](../Proofs/P23FrictionFiltering.lean) | PASS | propext, Classical.choice, Quot.sound | [P23](P23.log) |
| [P24RigidTranslationCCD.lean](../Proofs/P24RigidTranslationCCD.lean) | PASS | propext, Classical.choice, Quot.sound | [P24](P24.log) |
| [P25ArcFirstExit.lean](../Proofs/P25ArcFirstExit.lean) | PASS | propext, Classical.choice, Quot.sound | [P25](P25.log) |
| [P26FirstCollision.lean](../Proofs/P26FirstCollision.lean) | PASS | propext, Classical.choice, Quot.sound | [P26](P26.log) |

## Property interpretation checks

Status: **PASS**. [Lean audit module](../Proofs/PropertyAudit.lean); [log](property_audit.log).

- `ProofCheck.PropertyAudit.coordinate_products_are_standard`
- `ProofCheck.PropertyAudit.triple_is_signed_volume_determinant`
- `ProofCheck.PropertyAudit.singleton_distance_is_euclidean`
- `ProofCheck.PropertyAudit.nonzero_vertex_motion_is_affine`
- `ProofCheck.PropertyAudit.edge_formula_meets_supporting_lines`
- `ProofCheck.PropertyAudit.coloring_is_essential`
- `ProofCheck.PropertyAudit.paper_ccd_safety_factor`
- `ProofCheck.PropertyAudit.rotation_matches_quadratic_map`
- `ProofCheck.PropertyAudit.endpoint_only_arc_test_is_insufficient`
- `ProofCheck.PropertyAudit.vertex_triangle_plane_bound_matches_distance`
- `ProofCheck.PropertyAudit.edge_edge_line_bound_matches_distance`
- `ProofCheck.PropertyAudit.inactive_barrier_does_not_cancel_a_frozen_force`

The descriptions and assumptions were reviewed in [PROPERTY_AUDIT.md](../PROPERTY_AUDIT.md).

These are mathematical proofs under the hypotheses in each theorem.
See [README](../README.md) for the solver contracts and formalization scope.
