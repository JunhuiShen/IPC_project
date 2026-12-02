module
public import Proofs.SupportingGeometry

@[expose] public section
namespace ProofCheck

open scoped RealInnerProductSpace

/-!
This Lean file checks the following property: Vertex–triangle and edge–edge geometric
distance lower bounds.

Statement checked: For an actual four-vertex vertex–triangle configuration and a nonzero
triangle normal, orthogonality to the two triangle edges implies the point–plane
expression bounds the primitive distance from below. Independently, for an edge–edge
configuration with nonzero computed cross product, the supporting-line expression bounds
its primitive distance from below.

Scope and assumptions: SupportingGeometry.lean derives triangle-plane containment from
barycentric membership and segment parameters from convex-hull membership. The edge normal
is computed with Mathlib’s cross product and its orthogonality identities are proved.
Validity of the desired lower bound is not an input.

Proof correspondence: For every triangle point use the supplied normal on the two edges,
extend by barycentric weights, and apply Cauchy–Schwarz to the constant projected
query-point separation. For edges derive y_e = a+s*u and y_f = b+t*v from membership,
compute n = u cross v, prove both dot products zero, and apply the same norm bound. Taking
the infimum over actual primitive points gives the two inequalities.

Lean declaration: `ProofCheck.supporting_distance_bounds`.

Reference: Conservative Contact Culling / Barrier Filtering.
-/
theorem supporting_distance_bounds :
    (∀ (z : ContactConfiguration) (n : Space), n ≠ 0 →
      ⟪n, z 2 - z 1⟫ = 0 → ⟪n, z 3 - z 1⟫ = 0 →
      vertexTriangleBound z n ≤ vertexTriangleDistance z) ∧
    (∀ z : ContactConfiguration, edgeEdgeNormal z ≠ 0 →
      edgeEdgeBound z ≤ edgeEdgeDistance z) := by
  constructor
  · intro z n hn hb hc
    exact vertex_triangle_bound_le z n hn hb hc
  · intro z hn
    exact edge_edge_bound_le z hn

#print axioms supporting_distance_bounds
end ProofCheck
