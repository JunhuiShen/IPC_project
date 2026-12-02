module
public import Proofs.Algebra

@[expose] public section
namespace ProofCheck

/-- The safety factor specified by the revised CCD step-size rule. -/
noncomputable def ccdSafetyFactor : ℝ := 9 / 10

/-!
This Lean file checks the following property: Strictly stopping before every confirmed
impact time.

Statement checked: For a finite set T of confirmed times in (0,1] and a safety factor 0 <
gamma < 1, define s = gamma*min(T) when T is nonempty and s = 1 otherwise. Then 0 < s <= 1
and s < tau for every tau in T.

Scope and assumptions: The theorem checks the step filter relative to supplied confirmed
times. Completeness of CCD is a separate solver condition. The revised paper value gamma =
0.9 is defined as 9/10 and checked separately in PropertyAudit.lean.

Lean declaration: `ProofCheck.step_filtering`.

Reference: Linear Continuous Collision Detection / CCD step size limitation.
-/
theorem step_filtering (T : Finset ℝ) (γ : ℝ) (hγ0 : 0 < γ) (hγ1 : γ < 1)
    (ht : ∀ τ ∈ T, 0 < τ ∧ τ ≤ 1) :
    let s := if h : T.Nonempty then γ * T.min' h else 1
    0 < s ∧ s ≤ 1 ∧ ∀ τ ∈ T, s < τ := by
  classical
  dsimp
  split_ifs with h
  · have hm := ht (T.min' h) (Finset.min'_mem T h)
    have hs : γ * T.min' h < T.min' h := by nlinarith
    refine ⟨mul_pos hγ0 hm.1, le_trans hs.le hm.2, ?_⟩
    intro τ hτ
    exact lt_of_lt_of_le hs (Finset.min'_le T τ hτ)
  · refine ⟨by norm_num, le_rfl, ?_⟩
    intro τ hτ
    exact (h ⟨τ, hτ⟩).elim

#print axioms step_filtering
end ProofCheck
