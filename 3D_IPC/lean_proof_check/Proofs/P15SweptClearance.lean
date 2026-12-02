module
public import Proofs.Geometry

@[expose] public section
namespace ProofCheck

open Set

/-!
This Lean file checks the following property: Positive clearance from separated swept
containers.

Statement checked: If nonempty compact convex swept containers S and T contain every
primitive vertex throughout [0,1] and distance(S,T) > epsilon, then the primitive distance
is greater than epsilon throughout [0,1].

Scope and assumptions: For positive epsilon this certifies positive clearance. The formal
inequality also holds for any real epsilon satisfying the separation premise.

Lean declaration: `ProofCheck.swept_positive_clearance`.

Reference: Conservative Contact Culling / CCD Culling / Positive clearance.
-/
theorem swept_positive_clearance {n m : ℕ}
    (p : Fin (n + 1) → ℝ → Space) (q : Fin (m + 1) → ℝ → Space)
    (S T : Region) (hS : Convex ℝ S.points) (hT : Convex ℝ T.points)
    (hp : ∀ t ∈ Icc (0 : ℝ) 1, ∀ i, p i t ∈ S.points)
    (hq : ∀ t ∈ Icc (0 : ℝ) 1, ∀ j, q j t ∈ T.points)
    (ε : ℝ) (hsep : ε < distance S T) :
    ∀ t ∈ Icc (0 : ℝ) 1,
      ε < distance (primitiveRegion (fun i => p i t)) (primitiveRegion (fun j => q j t)) := by
  intro t ht
  apply lt_of_lt_of_le hsep
  apply distance_mono
  · apply convexHull_min _ hS
    rintro a ⟨i, rfl⟩
    exact hp t ht i
  · apply convexHull_min _ hT
    rintro b ⟨j, rfl⟩
    exact hq t ht j

#print axioms swept_positive_clearance
end ProofCheck
