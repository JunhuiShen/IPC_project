module
public import Proofs.Algebra

@[expose] public section

/-!
This Lean file checks the following property: Linearity of vertex–triangle coplanarity for
one moving vertex.

Statement checked: If the relative displacements dp, dq and dr satisfy OneMovingVertex,
the cubic and quadratic coplanarity coefficients are zero, and triple(p + t*dp, q + t*dq,
r + t*dr) = triple(p,q,r) + linearCoeff*t for every real t.

Scope and assumptions: The four allowed relative-motion cases are connected to original
vertex velocities by single_vertex_kinematics in P17. This statement concerns the
coplanarity polynomial.

Lean declaration: `ProofCheck.vertex_triangle_linear`.

Reference: Linear Continuous Collision Detection / Vertex–triangle.
-/
namespace ProofCheck

theorem vertex_triangle_linear (p q r dp dq dr : Vec3)
    (hm : OneMovingVertex dp dq dr) :
    cubicCoeff dp dq dr = 0 ∧ quadraticCoeff p q r dp dq dr = 0 ∧
      ∀ t : ℝ, triple (p + t • dp) (q + t • dq) (r + t • dr) =
        triple p q r + linearCoeff p q r dp dq dr * t := by
  rcases hm with ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩
  all_goals
    refine ⟨?_, ?_, ?_⟩
    · dsimp [cubicCoeff, triple, dot3, cross3]
      ring
    · dsimp [quadraticCoeff, triple, dot3, cross3]
      ring
    · intro t
      dsimp [linearCoeff, triple, dot3, cross3]
      ring

#print axioms vertex_triangle_linear
end ProofCheck
