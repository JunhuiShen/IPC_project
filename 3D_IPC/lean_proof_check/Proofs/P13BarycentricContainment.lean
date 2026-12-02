module
public import Proofs.Geometry

@[expose] public section
namespace ProofCheck

open Set

/-!
This Lean file checks the following property: Barycentric characterization of primitive
containment.

Statement checked: A point x belongs to the convex hull of finitely many primitive
vertices v_i exactly when there are weights w_i >= 0 with sum(w_i) = 1 and sum(w_i*v_i) =
x.

Scope and assumptions: The finite family is nonempty. One, two and three vertices give a
point, segment and triangle; degenerate primitives are included.

Lean declaration: `ProofCheck.barycentric_containment`.

Reference: Linear Continuous Collision Detection / Vertex–triangle; Conservative Contact
Culling / Convex Hull Culling.
-/
theorem barycentric_containment {n : ℕ} (v : Fin (n + 1) → Space) (x : Space) :
    x ∈ (primitiveRegion v).points ↔
      ∃ w : Fin (n + 1) → ℝ, (∀ i, 0 ≤ w i) ∧ (∑ i, w i) = 1 ∧
        (∑ i, w i • v i) = x := by
  classical
  change x ∈ convexHull ℝ (Set.range v) ↔ _
  constructor
  · intro hx
    rw [convexHull_range_eq_exists_affineCombination] at hx
    obtain ⟨s, w, hw, hsum, heq⟩ := hx
    refine ⟨fun i => if i ∈ s then w i else 0, ?_, ?_, ?_⟩
    · intro i
      dsimp only
      split_ifs with hi
      · exact hw i hi
      · exact le_rfl
    · simpa only [Finset.sum_ite_mem_eq] using hsum
    · rw [Finset.affineCombination_eq_linear_combination s v w hsum] at heq
      simpa only [ite_smul, zero_smul, Finset.sum_ite_mem_eq] using heq
  · rintro ⟨w, hw, hsum, heq⟩
    exact mem_convexHull_of_exists_fintype w v hw hsum
      (fun i => Set.mem_range_self i) heq

#print axioms barycentric_containment
end ProofCheck
