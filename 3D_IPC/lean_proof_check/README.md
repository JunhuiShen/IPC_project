# Checked mathematics for CCD trust regions

The following lemmas and theorems are formalized and checked in Lean:

| Kind | Lemma or theorem | Lean file |
| --- | --- | --- |
| Lemma | Completeness of pair registration | [P06Registration](Proofs/P06Registration.lean) |
| Lemma | Safety of one color update | [P07ColorUpdate](Proofs/P07ColorUpdate.lean) |
| Theorem | Collision-free invariant | [P08CollisionFreeInvariant](Proofs/P08CollisionFreeInvariant.lean) |
| Theorem | Completeness under convex hull culling | [P09ConvexHullCulling](Proofs/P09ConvexHullCulling.lean) |
| Lemma | Conservative barrier and friction filtering | [P10BarrierFiltering](Proofs/P10BarrierFiltering.lean) |
| Lemma | Conservative rigid body blue boxes | [P20RigidBlueBox](Proofs/P20RigidBlueBox.lean) |
| Lemma | Containment of the accepted rotational trajectory | [P21RigidArcContainment](Proofs/P21RigidArcContainment.lean) |

**The core mathematical ideas represented here have machine-checked proofs in
Lean.** Each proof establishes the precise property stated in its file from the
listed assumptions, using exact real arithmetic and Euclidean geometry. This
provides a mathematical foundation for the approach; conservative CCD, trajectory
enclosures, complete registration and valid coloring remain explicit conditions
that a solver must satisfy.

## What each file checks

Each numbered file begins with the property being checked, its mathematical
statement, its assumptions and scope, and its Lean declaration. References use
lemma/theorem names, labels and section titles so they remain useful when a
document is edited. The project is self-contained and requires no manuscript
source file.

The following supporting properties are also checked:

| Property | Lean file |
| --- | --- |
| Vertex–triangle affine coplanarity for all four choices of moving vertex | [P01VertexTriangle](Proofs/P01VertexTriangle.lean) |
| Edge–edge affine coplanarity for one moving endpoint | [P02EdgeEdge](Proofs/P02EdgeEdge.lean) |
| Unique root, no root and persistent coplanarity cases | [P03CoplanarityTime](Proofs/P03CoplanarityTime.lean) |
| Coplanar nonparallel supporting-line intersection formulas | [P04EdgeParameters](Proofs/P04EdgeParameters.lean) |
| Strictly stopping before every confirmed impact time | [P05StepFiltering](Proofs/P05StepFiltering.lean) |
| Displacement bounds and reuse of separation certificates | [P12SeparationReuse](Proofs/P12SeparationReuse.lean) |
| Barycentric characterization of finite primitives | [P13BarycentricContainment](Proofs/P13BarycentricContainment.lean) |
| Vertex–triangle and edge–edge geometric distance lower bounds | [P14SupportingDistanceBounds](Proofs/P14SupportingDistanceBounds.lean) |
| Positive clearance from separated swept containers | [P15SweptClearance](Proofs/P15SweptClearance.lean) |
| Linear-trajectory enclosure from its endpoints | [P16LinearTrajectory](Proofs/P16LinearTrajectory.lean) |
| Original vertex velocities imply the four relative-motion cases | [P17SingleVertexKinematics](Proofs/P17SingleVertexKinematics.lean) |
| Continuity of finite-primitive Euclidean distance | [P19DistanceContinuity](Proofs/P19DistanceContinuity.lean) |
| Conservative spherical-cap coordinate bounds | [P22SphericalCapBounds](Proofs/P22SphericalCapBounds.lean) |
| Mesh-friction filtering with a zero current barrier normal force | [P23FrictionFiltering](Proofs/P23FrictionFiltering.lean) |
| Rigid translational CCD coplanarity | [P24RigidTranslationCCD](Proofs/P24RigidTranslationCCD.lean) |
| Entire-prefix safety of the first-exit arc clipping formula | [P25ArcFirstExit](Proofs/P25ArcFirstExit.lean) |
| First collision on a finite continuous pair-distance path | [P26FirstCollision](Proofs/P26FirstCollision.lean) |
| Complete rotational sinusoidal and quadratic candidate roots | [P27RotationalCandidates](Proofs/P27RotationalCandidates.lean) |
| Earliest finite-candidate rotational contact and safe prefixes | [P28RotationalContact](Proofs/P28RotationalContact.lean) |
| Quaternion rotation, exponential, and normalized predictor derivatives | [P29RigidDifferentials](Proofs/P29RigidDifferentials.lean) |
| Rigid inertial gradients, Hessians, angular pullback, and trace identity | [P30RigidInertia](Proofs/P30RigidInertia.lean) |
| Full rigid potential gradient/Hessian and translational pullback | [P31RigidEnergy](Proofs/P31RigidEnergy.lean) |
| Exact planar point–segment contact and earliest rotational impact | [P32PlanarPointSegmentCCD](Proofs/P32PlanarPointSegmentCCD.lean) |

[manifest.json](manifest.json) records these statements, their stable references
and the corresponding Lean declarations. Its `source_revision.sha256` identifies
the base supplied version without keeping a manuscript copy; later amendments
are recorded alongside that fingerprint.

The actual formal proof is the indented block after `:= by`. The lemma/theorem
files also contain **Proof correspondence** paragraphs showing how the revised
mathematical argument is represented. For example, P08 implements induction over
updates, P20 derives the rigid blue-box enclosure, and P21 proves whole-prefix
angular and vertex containment. The Python runner asks Lean to check those proof
bodies; it does not directly validate prose or LaTeX.

## Review of the formalizations

[PROPERTY_AUDIT.md](PROPERTY_AUDIT.md) reviews the meaning of each statement and
its definitions, including assumptions and the scope of its conclusion. This
review is separate from Lean's verification of the proofs themselves.

[PropertyAudit.lean](Proofs/PropertyAudit.lean) adds independent checks connecting
the coordinate operations to Mathlib's standard dot and cross products and the
signed-volume determinant, and connecting singleton-region distance to Euclidean
distance. It also checks a nonzero CCD motion, the supporting-line interpretation
of the edge formulas, and a counterexample showing why simultaneous updates need
the coloring condition even when both individual paths are safe. Further checks
instantiate the revised safety factor `gamma = 0.9`, identify quaternion conjugation
with the stated quadratic rotation map, and exhibit a long arc whose endpoints
are admissible while an intermediate orientation is outside the trust region.
The geometric filtering checks also use explicit triangle and edge examples
whose lower bounds equal their actual distances, and a counterexample showing
why an earlier frozen friction force cannot be discarded merely because the
current barrier is inactive. It also proves that positive conservative prefix bounds, with full-path certificates for all remaining pairs, make every point of the accepted step safe.

## Check one proof at a time

Open this folder in VS Code. The pinned versions are Lean **4.36.0** and Mathlib
**v4.36.0**; dependency revisions are recorded in `lake-manifest.json`.

Check one proof from this folder:

```sh
python3 check_proofs.py P10
```

Check every numbered proof sequentially, followed by the interpretation checks:

```sh
python3 check_proofs.py
```

Each file gets a separate fresh Lean invocation after building its imports. The
runner checks declaration identities, agreement between comments and the property
catalog, complete coverage of the listed lemmas/theorems, and transitive axioms.
Each listed supporting declaration is audited too. Only Lean's standard `propext`, `Classical.choice` and `Quot.sound` are allowed;
proof holes and additional axioms fail the checks.

[results/report.md](results/report.md) summarizes the latest invocation, with
separate logs in [results/](results/) and source hashes in
[results/report.json](results/report.json). A single-file run reports only the
selected proof; the full run also checks `PropertyAudit.lean`. Results are rejected
if the checked sources change during the run.

To invoke Lean manually:

```sh
lake build Proofs.P06Registration
lake env lean Proofs/P06Registration.lean
```

On a fresh machine, install Lean/Elan, then run `lake update` and
`lake exe cache get`. Dependencies and build products live in the ignored `.lake/`
directory; generated `.log` files are also ignored by Git. The proof sources,
dependency pins, checker, documentation and report summaries are kept for review.
The runner recognizes `~/.elan/bin/lake` when Lake is absent from PATH.

## Mathematical model and solver conditions

[Geometry.lean](Proofs/Geometry.lean) defines finite primitives as convex hulls of
their vertices in Euclidean three-space. It proves compactness, minimum-distance
attainment, monotonicity under enclosing sets and inclusion in a cube expansion.
[Algebra.lean](Proofs/Algebra.lean) defines the coordinate dot, cross and triple
products used by CCD.

[Solver.lean](Proofs/Solver.lean) supplies the local-distance interface and
`geometricCollisionModel`, which constructs it from actual mesh primitives and
proves that pair distances depend only on incident vertices. The color-update and
invariant proofs require a collision-free initial configuration, box-valid paths,
complete retained pairs, compatible coloring, and CCD or separation certificates
for each relevant actual block path.

The supporting-line formulas require coplanarity and a nonzero denominator;
segment containment requires additional parameter bounds.
Swept-container proofs assume enclosure of the entire actual trajectory. These
conditions are explicit; implementation behavior and floating-point tolerances
are outside the formalized mathematical model.

## Scope of the revised material

The checked geometric additions are Conservative rigid body blue boxes and
Containment of the accepted rotational trajectory, together with their cap and
first-exit inequalities. The new friction result uses the current scalar barrier
derivative to define the normal force; it does not justify skipping a frozen
nonzero normal force from an earlier configuration. The general step-filtering
proof is instantiated at the revised `gamma = 9/10`.

P27 checks complete sinusoidal and quadratic root classifications, including
zero motion, tangency, affine/constant cases, and persistent equations.
P28 connects the roots to the quaternion arc and to actual finite primitives.
The vertex–triangle query filters plane roots by triangle membership. The
edge–edge query matches axial heights and squared radii, checks the segment
parameters, and recovers the forward angle. Inverse rotation covers a
constant-height moving edge against a varying-height stationary edge. Initial
intersection, including an on-axis match, gives impact at zero. A resolved
query returns the earliest impact or certifies the entire arc. For persistent
equations and coplanar edge pairs that need a specialized test, the reference
returns an unresolved result and accepts a zero step. The proof establishes
strictly positive primitive distance on every accepted prefix from a safe start.

P32 checks the planar point–segment subquery. It uses the circular line
equation and the closed segment parameter to recover every contact, including
endpoint hits. When the line equation holds throughout the arc, the point is
stationary and the query decides contact at time zero. The property audit
checks this branch with a point on the rotation axis and a segment through it.

P29 checks actual quaternion rotation derivatives and the normalized predictor,
the exponential component Jacobians and Hessians, and the continuous limits
of the three scalar coefficients at zero angular velocity. P30 checks inertial
energy gradients/Hessians, the angular pullback,
and the second-moment trace identity. P31 checks the full second-order potential
pullback, including cross-vertex coupling and kinematic curvature, as well as
affine translation and PSD preservation of the friction approximation. Actual
first/second derivative existence is checked under the local C2 potential premise.

These are exact-real mathematical results. Production CPU/GPU floating-point
arithmetic, tolerances, and coefficient/Taylor evaluation are outside the
formalization. P32 covers the planar point–segment subquery. P28 still records
an unresolved result for the full coplanar fallback and persistent radial
edge–edge search. The omitted friction
curvature term remains an explicit Hessian approximation. Spherical-cap bounds
are conservative; extremizer attainment is not asserted.

## Combined barrier and friction filtering

[P10BarrierFiltering.lean](Proofs/P10BarrierFiltering.lean) now checks the revised
lemma **Conservative barrier and friction filtering** as one result. Its two
independently quantified cases prove the actual vertex–triangle point–plane bound
and the edge–edge supporting-line bound, then establish zero barrier and friction
contributions when the corresponding bound strictly exceeds the activation
distance. The values and first two derivatives are checked, with actual derivative-existence
witnesses rather than only equalities involving a total derivative function.

[SupportingGeometry.lean](Proofs/SupportingGeometry.lean) derives triangle-plane
containment, bounded segment parameters, computed-cross-product orthogonality,
and continuity of the two actual primitive distances.
[ContactPotentials.lean](Proofs/ContactPotentials.lean) contains the shared IPC and
friction definitions and the inactive-neighborhood derivative proof. Friction
uses the current barrier-derived normal force; a nonzero force frozen from an
earlier configuration requires a separate condition.

Proof IDs follow the original numbering. P11 (standalone swept-AABB culling)
and P18 (general cubic coplanarity expansion) are retired.

## SIGGRAPH proof references

The manuscript states the mathematical results and assumptions and refers readers to the complete Lean proofs. `Solver.lean` exposes `unretained_pair_separated` (uniform separation of omitted pairs) and `color_update_pair_locality` (equality with the isolated path actually checked by CCD), and P07 uses these helpers. `PropertyAudit.conservative_prefix_filter_is_safe` connects positive supplied prefix bounds to the entire accepted path. Conservative CCD remains an explicit premise of the solver invariant. P27 and P28 cover rotational candidate equations and the exact-real rotational query contract. P29–P31 cover quaternion and predictor differentiation and rigid energy derivatives. The checker audits every supporting declaration listed in the property manifest and matches each informal Lean file header to its manifest entry.
