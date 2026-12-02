module
public import Proofs.Algebra

@[expose] public section
namespace ProofCheck

/-!
This Lean file checks the following property: Original single-vertex motion implies the
relative-motion cases.

Statement checked: If all but one of four original vertex displacements v_j are zero, then
dp = v_2-v_1, dq = v_3-v_1 and dr = v_0-v_1 satisfy OneMovingVertex.

Scope and assumptions: Index 0 is the isolated vertex, index 1 the triangle anchor, and
indices 2 and 3 the remaining triangle vertices. This connects the physical motion
condition to P01.

Lean declaration: `ProofCheck.single_vertex_kinematics`.

Reference: Linear Continuous Collision Detection / Vertex–triangle.
-/
theorem single_vertex_kinematics (v : Fin 4 → Vec3) (moving : Fin 4)
    (hfixed : ∀ j, j ≠ moving → v j = 0) :
    OneMovingVertex (v 2 - v 1) (v 3 - v 1) (v 0 - v 1) := by
  fin_cases moving
  · have h1 := hfixed 1 (by decide)
    have h2 := hfixed 2 (by decide)
    have h3 := hfixed 3 (by decide)
    exact Or.inl (by simp [h1, h2, h3])
  · have h0 := hfixed 0 (by decide)
    have h2 := hfixed 2 (by decide)
    have h3 := hfixed 3 (by decide)
    exact Or.inr (Or.inr (Or.inr (by simp [h0, h2, h3])))
  · have h0 := hfixed 0 (by decide)
    have h1 := hfixed 1 (by decide)
    have h3 := hfixed 3 (by decide)
    exact Or.inr (Or.inl (by simp [h0, h1, h3]))
  · have h0 := hfixed 0 (by decide)
    have h1 := hfixed 1 (by decide)
    have h2 := hfixed 2 (by decide)
    exact Or.inr (Or.inr (Or.inl (by simp [h0, h1, h2])))

#print axioms single_vertex_kinematics
end ProofCheck
