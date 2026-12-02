module
public import Proofs.P14SupportingDistanceBounds
public import Proofs.ContactPotentials

@[expose] public noncomputable section
namespace ProofCheck

open scoped RealInnerProductSpace

/-!
This Lean file checks the following lemma: Conservative barrier and friction filtering.

Statement checked: For a vertex–triangle pair, a nonzero normal orthogonal to the two
triangle edges gives |inner(n,x_i-x_a)|/||n|| as a lower bound on the actual primitive
distance. For an edge–edge pair, the nonzero cross product of the actual edge directions
gives the stated supporting-line lower bound. In each independent case, if that bound
strictly exceeds dhat > 0, the scaled IPC barrier and current-force regularized friction
energies and their first two Frechet derivatives vanish.

Scope and assumptions: The primitives are actual nonempty finite convex hulls of the four
vertex positions. Triangle-plane containment, cross-product orthogonality, segment
parameterizations and continuity of both primitive distances are derived. Friction uses
the current scalar barrier derivative as its normal force; a frozen nonzero force from an
earlier configuration is outside this result. FilteredPairAt records actual HasFDerivAt
witnesses, so existence of the first and second derivatives is proved as well as their
zero values.

Proof correspondence: P14 proves the two geometric inequalities: every triangle point lies
in the plane; cross-product orthogonality makes edge projected separation constant;
Cauchy–Schwarz and minimization yield the bounds. Strict activation separation then
implies a gap for the actual continuous distance. ContactPotentials.lean derives a locally
zero barrier, zero current normal force, and locally zero friction energy, so the values
and first two derivatives are zero. The two pair cases are quantified independently and do
not require each other’s geometric assumptions.

Lean declaration: `ProofCheck.conservative_barrier_friction_filtering`.

Reference: Conservative Contact Culling / Barrier Filtering / `lem:barrier_filtering`.
-/
theorem conservative_barrier_friction_filtering
    (tangent : ContactConfiguration → Space) (dhat κ μ ε : ℝ) (hdhat : 0 < dhat) :
    (∀ (z : ContactConfiguration) (n : Space), n ≠ 0 →
      ⟪n, z 2 - z 1⟫ = 0 → ⟪n, z 3 - z 1⟫ = 0 →
      vertexTriangleBound z n ≤ vertexTriangleDistance z ∧
        (dhat < vertexTriangleBound z n →
          FilteredPairAt vertexTriangleDistance tangent z dhat κ μ ε)) ∧
    (∀ z : ContactConfiguration, edgeEdgeNormal z ≠ 0 →
      edgeEdgeBound z ≤ edgeEdgeDistance z ∧
        (dhat < edgeEdgeBound z → FilteredPairAt edgeEdgeDistance tangent z dhat κ μ ε)) := by
  constructor
  · intro z n hn hb hc
    -- Every triangle point lies in the plane; minimize the Cauchy--Schwarz bound.
    have hbound := supporting_distance_bounds.1 z n hn hb hc
    refine ⟨hbound, ?_⟩
    intro hgap
    -- Strict separation and continuity give a whole inactive neighborhood.
    exact filtered_pair_of_gap vertexTriangleDistance tangent z dhat κ μ ε hdhat
      continuous_vertexTriangleDistance.continuousAt (lt_of_lt_of_le hgap hbound)
  · intro z hn
    -- Cross-product orthogonality makes the projected separation constant.
    have hbound := supporting_distance_bounds.2 z hn
    refine ⟨hbound, ?_⟩
    intro hgap
    exact filtered_pair_of_gap edgeEdgeDistance tangent z dhat κ μ ε hdhat
      continuous_edgeEdgeDistance.continuousAt (lt_of_lt_of_le hgap hbound)

#print axioms conservative_barrier_friction_filtering
end ProofCheck
