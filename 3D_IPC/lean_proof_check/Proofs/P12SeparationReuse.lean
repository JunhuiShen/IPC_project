module
public import Proofs.P13BarycentricContainment

@[expose] public section
namespace ProofCheck

def moveVertex {n : ℕ} (v : Fin (n + 1) → Space) (moving : Fin (n + 1))
    (δ : Space) (α : ℝ) : Fin (n + 1) → Space :=
  fun i => v i + if i = moving then α • δ else 0

/-!
This Lean file checks the following property: Reuse of separation certificates for a
single-vertex correction.

Statement checked: When one vertex moves by alpha*delta with 0 <= alpha <= 1 and the other
primitive B stays fixed, distance(A_alpha,B) >= distance(A_0,B) - alpha*||delta||.
Consequently D <= distance(A_0,B) and D > ||delta|| + epsilon imply distance(A_alpha,B) >
epsilon.

Scope and assumptions: The point-displacement bound is derived from nonnegative
barycentric weights that sum to one. Setting epsilon = 0 gives collision exclusion.

Lean declaration: `ProofCheck.separation_reuse`.

Reference: Conservative Contact Culling / Reuse of separation certificates.
-/
theorem separation_reuse {n : ℕ} (v : Fin (n + 1) → Space)
    (moving : Fin (n + 1)) (δ : Space) (B : Region)
    (α : ℝ) (hα : α ∈ Set.Icc (0 : ℝ) 1) :
    let A₀ := primitiveRegion v
    let Aα := primitiveRegion (moveVertex v moving δ α)
    distance A₀ B - α * ‖δ‖ ≤ distance Aα B ∧
      ∀ D ε : ℝ, D ≤ distance A₀ B → ‖δ‖ + ε < D → ε < distance Aα B := by
  classical
  dsimp
  let A₀ := primitiveRegion v
  let Aα := primitiveRegion (moveVertex v moving δ α)
  obtain ⟨a, ha, b, hb, hdα⟩ := distance_attained Aα B
  obtain ⟨w, hw, hsum, hwa⟩ :=
    (barycentric_containment (moveVertex v moving δ α) a).mp ha
  let a₀ : Space := ∑ i, w i • v i
  have ha₀ : a₀ ∈ A₀.points :=
    (barycentric_containment v a₀).mpr ⟨w, hw, hsum, rfl⟩
  have hweight : w moving ≤ 1 := by
    calc
      _ ≤ ∑ i, w i := Finset.single_le_sum (fun i _ => hw i) (Finset.mem_univ moving)
      _ = 1 := hsum
  have heq : a - a₀ = (w moving * α) • δ := by
    rw [← hwa]
    dsimp [a₀]
    simp [moveVertex, smul_add, Finset.sum_add_distrib, smul_ite, smul_smul]
  have hmove : ‖a - a₀‖ ≤ α * ‖δ‖ := by
    rw [heq, norm_smul, Real.norm_eq_abs, abs_of_nonneg (mul_nonneg (hw moving) hα.1)]
    apply mul_le_mul_of_nonneg_right _ (norm_nonneg δ)
    nlinarith [hα.1]
  have htriangle : ‖a₀ - b‖ ≤ ‖a - a₀‖ + ‖a - b‖ := by
    calc
      _ = ‖(a₀ - a) + (a - b)‖ := by congr 1; abel
      _ ≤ ‖a₀ - a‖ + ‖a - b‖ := norm_add_le _ _
      _ = _ := by rw [norm_sub_rev a₀ a]
  have hd₀ := distance_le A₀ B ha₀ hb
  have hdist : distance A₀ B - α * ‖δ‖ ≤ distance Aα B := by
    linarith
  refine ⟨hdist, ?_⟩
  intro D ε hD hsep
  have halpha := mul_le_mul_of_nonneg_right hα.2 (norm_nonneg δ)
  simp only [one_mul] at halpha
  linarith

#print axioms separation_reuse
end ProofCheck
