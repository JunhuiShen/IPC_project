module
public import Proofs.Geometry
public import Mathlib.Analysis.Calculus.FDeriv.Congr
public import Mathlib.Analysis.Calculus.FDeriv.Const
public import Mathlib.Analysis.SpecialFunctions.Log.Basic

@[expose] public section
namespace ProofCheck

open Filter
open scoped Topology

/-- The IPC barrier on its physical domain delta>0; the value outside that
domain is irrelevant to this theorem, whose neighborhood lies above dhat>0. -/
noncomputable def ipcBarrier (δ dhat : ℝ) : ℝ :=
  if 0 < δ ∧ δ < dhat then -(δ - dhat)^2 * Real.log (δ / dhat) else 0

/-!
This Lean file checks the following lemma: Safety of barrier filtering.

Statement checked: If a distance function delta is continuous at x, dhat > 0, and a valid
lower bound D satisfies dhat < D <= delta(x), then the IPC barrier composed with delta has
value zero and zero first and second Frechet derivatives at x.

Scope and assumptions: These zero derivatives represent zero gradient and Hessian in
Euclidean configuration coordinates. P19 establishes continuity for the finite-primitive
distance model.

Proof correspondence: Strict separation and continuity give a neighborhood above
activation. The IPC energy is identically zero there; equality with the constant zero
function proves the first and second derivatives vanish. P14 checks the geometric lower
bounds used in the first part of the text, and P23 checks the added friction-filtering
implication.

Lean declaration: `ProofCheck.barrier_filtering`.

Reference: Conservative Contact Culling / Barrier Filtering / `lem:barrier_filtering`.
-/
theorem barrier_filtering {V : Type*} [NormedAddCommGroup V] [NormedSpace ℝ V]
    (δ : V → ℝ) (x : V) (dhat D : ℝ)
    (_hdhat : 0 < dhat) (hcont : ContinuousAt δ x)
    (hbound : D ≤ δ x) (hgap : dhat < D) :
    let E := fun y => ipcBarrier (δ y) dhat
    E x = 0 ∧ fderiv ℝ E x = 0 ∧ fderiv ℝ (fun y => fderiv ℝ E y) x = 0 := by
  dsimp
  have hnear : ∀ᶠ y in 𝓝 x, dhat < δ y :=
    continuousAt_const.eventually_lt hcont (lt_of_lt_of_le hgap hbound)
  have hz : (fun y => ipcBarrier (δ y) dhat) =ᶠ[𝓝 x] (fun _ => (0 : ℝ)) := by
    filter_upwards [hnear] with y hy
    simp [ipcBarrier, not_lt.mpr hy.le]
  have hgradNear :
      (fun y => fderiv ℝ (fun z => ipcBarrier (δ z) dhat) y) =ᶠ[𝓝 x]
        (fun _ => (0 : V →L[ℝ] ℝ)) := by
    filter_upwards [hz.fderiv (𝕜 := ℝ)] with y hy
    simpa only [fderiv_const_apply] using hy
  refine ⟨hz.eq_of_nhds, ?_, ?_⟩
  · simpa only [fderiv_const_apply] using (hz.fderiv_eq (𝕜 := ℝ))
  · simpa only [fderiv_const_apply] using (hgradNear.fderiv_eq (𝕜 := ℝ))

#print axioms barrier_filtering
end ProofCheck
