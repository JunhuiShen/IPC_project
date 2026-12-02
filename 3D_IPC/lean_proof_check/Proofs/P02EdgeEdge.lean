module
public import Proofs.Algebra

@[expose] public section
namespace ProofCheck

/-!
This Lean file checks the following property: Linearity of edge–edge coplanarity for one
moving endpoint.

Statement checked: For fixed edge direction b, offset r, initial direction a and
moving-endpoint displacement v, triple(a - t*v, b, r - t*v) = triple(a,b,r) +
(-triple(a,b,v) - triple(v,b,r))*t for every real t.

Scope and assumptions: The identity proves cancellation of the quadratic term in the
scalar coplanarity equation.

Lean declaration: `ProofCheck.edge_edge_linear`.

Reference: Linear Continuous Collision Detection / Edge–edge.
-/
theorem edge_edge_linear (a b r v : Vec3) (t : ℝ) :
    triple (a - t • v) b (r - t • v) =
      triple a b r + (-triple a b v - triple v b r) * t := by
  dsimp [triple, dot3, cross3]
  ring

#print axioms edge_edge_linear
end ProofCheck
