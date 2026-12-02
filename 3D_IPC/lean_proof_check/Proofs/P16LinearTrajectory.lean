module
public import Proofs.Geometry

@[expose] public section
namespace ProofCheck

/-!
This Lean file checks the following property: Containment of a complete linear trajectory
from its endpoints.

Statement checked: If a convex set C contains x and x+delta, then C contains x+t*delta for
every t in [0,1].

Scope and assumptions: This justifies endpoint bounds for linear motion. AABB convexity is
a sufficient instance; rotational arcs require bounds on their actual paths.

Lean declaration: `ProofCheck.linear_trajectory_containment`.

Reference: Conservative Contact Culling / CCD Culling / Linear trajectory bounds.
-/
theorem linear_trajectory_containment (C : Set Space) (hC : Convex ℝ C)
    (x δ : Space) (hx : x ∈ C) (hend : x + δ ∈ C)
    (t : ℝ) (ht : t ∈ Set.Icc (0 : ℝ) 1) : x + t • δ ∈ C := by
  have h := hC hx hend (a := 1 - t) (b := t) (by linarith [ht.2]) ht.1 (by ring)
  have heq : (1 - t) • x + t • (x + δ) = x + t • δ := by
    calc
      _ = ((1 - t) + t) • x + t • δ := by
        rw [smul_add, add_smul]
        abel
      _ = _ := by rw [sub_add_cancel, one_smul]
  exact heq ▸ h

#print axioms linear_trajectory_containment
end ProofCheck
