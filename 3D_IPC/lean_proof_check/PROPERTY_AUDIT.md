# Review of the properties expressed in Lean

This review checks the definitions, quantifiers, premises and conclusions of each
numbered theorem against the mathematical property described in its file. It is
a review of the formalization's meaning, separate from Lean's proof checking.
The property catalog and comments use stable titles and labels; no document copy
or document line numbers are required.

## Shared definitions

- `Vec3` has exactly three real coordinates. `dot3` and `cross3` agree with
  Mathlib's standard products, and `triple` agrees with the determinant of the
  matrix whose rows are its three arguments. These correspondences are proved
  in `PropertyAudit.lean`, linking the CCD algebra to signed volume. For a
  tetrahedron based at the common anchor, the determinant is six times its signed
  volume; this scale factor leaves the coplanarity equation unchanged.
- `Space` is Euclidean three-space with its Euclidean norm. `distance` is the
  infimum of actual point-to-point norms between nonempty compact regions.
  Minimum attainment is proved. Empty regions cannot make the claims vacuous.
  `PropertyAudit.lean` also proves that singleton-region distance is exactly
  Euclidean point distance.
- `primitiveRegion` is the convex hull of a nonempty finite vertex family.
  Degenerate segments and triangles are allowed. `expandedCube` uses coordinate
  bounds, matching expansion by a cube rather than by a Euclidean ball.
- `CollisionFree` means strictly positive pair distance for every admissible pair
  represented by the model. `geometricCollisionModel` constructs these distances
  from actual primitive regions and proves incident-vertex locality.
- `singleBlockPath` takes the proposed trajectory for one block and freezes all
  other blocks at the initial positions. Its meaning is essential to P07: the
  CCD premise concerns each block separately, whereas the conclusion concerns
  the simultaneous update.

The current input is the newly supplied revision identified by SHA-256 in
`manifest.json`. The original collision/culling arguments are retained, and the
rigid trust-region, friction-filtering and first-collision additions below are
checked separately.

## Properties reviewed

| File | Correspondence and assumptions checked |
| --- | --- |
| P01 | Both higher-order coefficients are explicitly zero and the affine identity holds for every real time. `OneMovingVertex` includes all four intended relative-motion cases; P17 connects them to original velocities. The conclusion concerns coplanarity. |
| P02 | The displacement appears in both vectors relative to the moving endpoint, with the correct minus signs. The fixed second edge makes the quadratic term vanish. |
| P03 | The equivalence includes nonzero-slope, zero-slope/nonzero-offset, and identically-zero cases. It classifies real roots without asserting primitive intersection or restricting time to `[0,1]`. |
| P04 | Both numerators have the intended cross-product order and the same squared-normal denominator. Coplanarity and a nonzero denominator are premises. The conclusion is `alpha*e - beta*h = w`; the audit also proves the resulting equality of supporting-line points. Segment parameter bounds remain additional conditions. |
| P05 | Strict positivity of times, strict bounds `0 < gamma < 1`, the minimum branch and the empty branch are explicit. Strict stopping is proved only relative to supplied confirmed times. CCD completeness is not inferred from the absence of reported times. |
| P06 | Actual attained distance supplies nearby primitive points; container inclusion and the norm-to-coordinate bound produce the registration overlap. Completeness is not assumed as a premise of this geometric argument. |
| P07 | Initial safety, box validity, retained-set completeness, stationary other blocks, coloring and individually certified actual paths are premises. The proof derives simultaneous safety by incident-vertex locality. It does not take simultaneous safety as a premise. |
| P08 | The initial iterate is safe, each step has the P07 premises and consecutive endpoints agree. Induction establishes all iterates, then P07 establishes every point along each update. Boxes and colors can vary between steps. |
| P09 | Enclosing-set monotonicity and the projection-gap lower bound are proved in the correct direction. Any valid projection bounds and nonzero direction suffice. Original registration completeness is an explicit prerequisite; the conclusion proves that the near pair cannot be removed by this culling test. P06 is the separate geometric registration result. |
| P10 | The revised lemma couples both actual geometric bounds to barrier and friction filtering. The triangle normal needs only to be nonzero and orthogonal to its two edges; supporting-plane containment is derived. The EE normal is the computed cross product and both orthogonality identities are proved. Actual primitive-distance continuity is derived, then strict separation gives a locally zero scaled barrier and current-force friction energy, with zero first two derivatives. |
| P12 | Exactly one vertex receives `alpha*delta` and the other primitive is fixed. Unit-sum nonnegative weights bound the moving barycentric point's displacement; the triangle inequality then gives the claimed distance loss. The reused lower-bound and clearance inequalities have the intended strict direction. |
| P13 | The result is an equivalence between convex-hull membership and nonnegative weights summing to one over the same vertices. It does not require affine independence, so it includes degenerate primitives. |
| P14 | The VT and EE claims quantify their configurations independently. Barycentric membership puts every triangle point in its plane and gives segment parameters in [0,1]. Cauchy–Schwarz bounds every point-pair separation by its constant projection; infimum minimization yields the exact lower-bound formulas. Edge orthogonality is proved for the actual cross product instead of assumed. |
| P15 | The separation threshold applies to actual distance between swept containers; enclosure implies the actual primitives have at least that distance at every time. Positive thresholds give positive clearance. |
| P16 | Convexity, both endpoints and `0 <= t <= 1` imply containment of the entire affine path. The statement applies to linear motion; it makes no endpoint-only claim about rotation. |
| P17 | Vertex indices distinguish the isolated vertex, common triangle anchor and remaining triangle vertices. All but one original displacement vanish. The relative displacements match P01's definitions in each possible moving-index case. |
| P18 | Constant, linear, quadratic and cubic coefficients match the explicit trilinear expansion for arbitrary moving vectors. Cancellation requires P01's additional motion hypothesis. |
| P19 | Continuity is proved for actual Euclidean distances of the two finite convex hulls, rather than for an unrelated scalar function. Barycentric correspondence bounds movement of closest points, giving a Lipschitz estimate on all vertex coordinates. |
| P20 | Unit native quaternions act by conjugation on pure vector quaternions; this is checked against the paper's quadratic rotation map. The relative-rotation inner-product lower bound gives cap membership, P22 gives coordinate bounds, and scaling plus center-of-mass interval addition yields the blue box. Zero offsets and unrestricted angles are handled in the proof. |
| P21 | The proposed non-shortened quaternion arc stays unit length. Only the anchor sign is aligned. P25 derives its safe trigonometric prefix; the absolute dot-product constraint is recovered for the original anchor, and P20 encloses every vertex at every prefix parameter. Zero motion and unrestricted angular trust regions are included. |
| P22 | The piecewise cap bounds hold for every unit cap point, including zero and unrestricted angles. The angle-triangle inequality packages the projection/Cauchy–Schwarz geometry. This proves the inequalities needed by P20; exact attainment/optimality of the extrema is not asserted. |
| P23 | The normal force is defined from the current scalar IPC barrier derivative. Strict separation gives a neighborhood where that derivative is zero, so the stated regularized friction energy and its first two derivatives are zero. A frozen nonzero normal force from an earlier configuration would not satisfy this model. |
| P24 | Every translated vertex of a rigid primitive shares the same displacement. Edge directions cancel that common translation, leaving an affine relative offset. Both VT and EE signed-volume identities are proved with their correct signs. |
| P25 | The amplitude is the complex norm of A+iB and the phase is its argument, matching sqrt(A^2+B^2) and atan2(B,A). A >= c0 > 0 locates the initial phase inside the principal admissible interval. The min-based fraction bounds every prefix parameter, and cosine monotonicity proves the threshold throughout the prefix. |
| P26 | The union of zero-distance sets is closed because the pair set is finite and each distance is continuous on [0,1]. Compactness gives a minimum time. Initial positivity excludes zero time; minimality and nonnegative distances give strict positivity before that time. This verifies the prose first-collision existence step separately from P07's pointwise case proof. |

## Independent interpretation checks

[PropertyAudit.lean](Proofs/PropertyAudit.lean) adds the following proofs:

1. Coordinate dot and cross products match Mathlib's standard products.
2. The scalar triple product equals the signed-volume determinant.
3. Singleton-region distance equals Euclidean point distance.
4. A nonzero vertex motion gives the coplanarity polynomial `1 - t`, exercising
   an affine case with a nonzero slope.
5. P04's parameters produce equality of the two supporting-line points, checking
   the meaning and signs of the parameter equation.
6. Two points can each follow a safe path when the other is frozen, yet collide
   when both paths are applied simultaneously. This proves that the coloring
   restriction has mathematical content and cannot be omitted from P07's scope.

7. The revised safety factor `gamma = 0.9` satisfies the strict step-filter bounds
   for arbitrary finite confirmed-impact sets.
8. Native quaternion conjugation equals the quadratic rotation map stated in
   Rigid Body Dynamics, fixing the rotation convention used by the new lemmas.
9. A 240-degree arc has admissible endpoints in a 120-degree principal-angle
   trust region while leaving that region in between, demonstrating why the
   whole-prefix clipping proof is needed.

10. An explicit point above a triangle has distance equal to its plane lower
    bound for every height, including either side of the plane.
11. An explicit pair of orthogonal edges has distance equal to the supporting-line
    lower bound for every signed separation.
12. An inactive current barrier and zero current normal force do not cancel a
    positive frozen friction force, making the force-evaluation assumption explicit.

## Correspondence to the revised proof arguments

The following outlines record how the supplied arguments are represented. Lean
checks the formal statements and proof terms; these correspondence notes expose
the translation decisions rather than making the prose itself executable.

**Completeness of pair registration** (`ProofCheck.registration_complete`). Realize the minimum distance by two primitive points; use their reachable-container membership; convert the Euclidean norm bound into coordinate bounds; obtain the overlap used for registration. These are the vertex–triangle and edge–edge arguments in one compact-set proof.

**Safety of one color update** (`ProofCheck.color_update_safe`). For each pair and time, split retained from unretained pairs. A retained pair has either no updated block, so locality preserves initial safety, or one updated block, so locality reduces it to its certified single-block path. Coloring excludes two updated blocks. Completeness excludes any unretained colliding pair. The text selects a first collision; this file applies the same cases at arbitrary time, and P26 separately proves the first-time existence step.

**Collision-free invariant** (`ProofCheck.collision_free_invariant`). Flatten the ordered color updates of all sweeps into an index k. The base case is the assumed safe initial configuration. The induction step applies P07, then identifies the endpoint with the next iterate. Finally apply P07 at every intermediate time. Rebuilding boxes, registration or colors is represented by changing the certificate while keeping the linked configuration fixed.

**Completeness under convex hull culling** (`ProofCheck.convex_hull_culling`). Extend valid linear projection bounds from the union of vertex boxes to its convex hull. Apply Cauchy–Schwarz to bound every hull-point distance, then minimize. Enclosing-set monotonicity gives the primitive-distance bound. Combine it with the previously established registration implication to show that a near pair fails the strict culling test.

**Conservative barrier and friction filtering** (`ProofCheck.conservative_barrier_friction_filtering`). P14 proves the two geometric inequalities: every triangle point lies in the plane; cross-product orthogonality makes edge projected separation constant; Cauchy–Schwarz and minimization yield the bounds. Strict activation separation then implies a gap for the actual continuous distance. ContactPotentials.lean derives a locally zero barrier, zero current normal force, and locally zero friction energy, so the values and first two derivatives are zero. The two pair cases are quantified independently and do not require each other’s geometric assumptions.



**Conservative rigid body blue boxes** (`ProofCheck.rigid_blue_box_conservative`). Use quaternion conjugation to derive the Rodrigues lower bound on the inner product of the anchor and rotated unit radial directions. P22 proves the stated cap coordinate bounds using the angle-triangle/Cauchy–Schwarz geometry. Scale them by the material offset norm and add the center-of-mass intervals. Handle zero offsets and unrestricted angles explicitly. The needed conservative inequalities are checked; the text’s separate extremizer-attainment discussion is not asserted.

**Containment of the accepted rotational trajectory** (`ProofCheck.rigid_arc_containment`). Prove that the explicit quaternion arc remains unit length. Align only the anchor sign and convert the angular constraint to an absolute dot-product threshold. P25 proves the amplitude/phase first-exit prefix bound. Convert that bound back to the original angular constraint and apply P20 at every point of the prefix. Zero motion and unrestricted angular regions are included; shortening the prefix preserves the result.

## Outcome and remaining conditions

The statements and proof bodies target the revised properties under their explicit
hypotheses. The new rigid trust-region lemmas are proved through native quaternion
geometry and the clipping formula, with their supporting inequalities made
explicit. The existing collision/culling results retain their assumptions; the
new first-collision theorem also checks a previously implicit prose step.

The important scope distinctions are recorded in the file comments: affine
coplanarity is a candidate test, P04 proves a supporting-line formula, P05 is
relative to confirmed impacts, P07/P08 require independent CCD certificates,
P09 requires original registration completeness, and swept bounds must enclose
the full trajectory. These are the conditions under which the stated core
mathematical ideas are checked. The review does not establish those conditions
for a particular floating-point solver implementation.

The inertia/predictor and gradient/Hessian derivations are not checked here. The
rotational-CCD paragraph remains unspecified in the supplied revision, so its
conservativeness cannot be derived from that text and remains an explicit premise.
The cap inequalities are checked as conservative bounds; extremizer attainment
is outside the present statement.

## Current filtering amendment and removal

The latest amendment replaces the earlier generic barrier-filtering statement
with the combined geometric and analytic result. In P10, neither the desired
primitive-distance bound nor continuity of that actual distance is an assumption:
SupportingGeometry.lean proves them from the vertex positions and stated normal
conditions. FilteredPairAt explicitly states zero value and actual `HasFDerivAt` witnesses for the zero first and
second derivatives of both the stiffness-scaled barrier and regularized friction
energy.

The friction force is kappa times the absolute derivative of the current scalar
barrier. A frozen force is not silently treated as this function; the independent
counterexample shows the consequence would fail in that case.

The standalone swept-AABB culling lemma was removed at the user's request as an
elementary CCD-pruning observation. It is no longer included in the proof catalog
or verification totals. The general enclosing-set and trajectory lemmas used
elsewhere remain available.
