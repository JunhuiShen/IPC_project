module
public import Proofs.Geometry
public import Mathlib.Analysis.Calculus.FDeriv.Congr
public import Mathlib.Analysis.Calculus.FDeriv.Const
public import Mathlib.Analysis.Calculus.Deriv.Basic
public import Mathlib.Analysis.SpecialFunctions.Log.Basic

@[expose] public noncomputable section
namespace ProofCheck

open Filter
open scoped Topology

/-- The IPC potential on its physical domain; inactive distances give zero. -/
def ipcBarrier (δ dhat : ℝ) : ℝ :=
  if 0 < δ ∧ δ < dhat then -(δ - dhat)^2 * Real.log (δ / dhat) else 0

def frictionRegularizer (ε s : ℝ) : ℝ :=
  if s < ε then s^2 / ε - s^3 / (3 * ε^2) else s - ε / 3

/-- The magnitude of the force from the current scalar barrier evaluation.
A frozen force from an earlier configuration is not this function. -/
def barrierNormalForce (κ dhat δ : ℝ) : ℝ :=
  κ * |deriv (fun r => ipcBarrier r dhat) δ|

structure ZeroJet {V : Type*} [NormedAddCommGroup V] [NormedSpace ℝ V]
    (F : V → ℝ) (x : V) : Prop where
  value_zero : F x = 0
  gradient_zero : HasFDerivAt F (0 : V →L[ℝ] ℝ) x
  hessian_zero : HasFDerivAt (fun y => fderiv ℝ F y) (0 : V →L[ℝ] (V →L[ℝ] ℝ)) x

/-- Both actual energy contributions, including the barrier stiffness, and
their first two derivatives vanish at the current configuration. -/
def FilteredPairAt {V : Type*} [NormedAddCommGroup V] [NormedSpace ℝ V]
    (δ : V → ℝ) (u : V → Space) (x : V) (dhat κ μ ε : ℝ) : Prop :=
  ZeroJet (fun y => κ * ipcBarrier (δ y) dhat) x ∧
    ZeroJet (fun y => μ * barrierNormalForce κ dhat (δ y) *
      frictionRegularizer ε ‖u y‖) x

lemma zero_jet_of_locally_zero {V : Type*} [NormedAddCommGroup V] [NormedSpace ℝ V]
    (F : V → ℝ) (x : V) (hz : F =ᶠ[𝓝 x] (fun _ => (0 : ℝ))) : ZeroJet F x := by
  have hgrad : (fun y => fderiv ℝ F y) =ᶠ[𝓝 x] (fun _ => (0 : V →L[ℝ] ℝ)) := by
    filter_upwards [hz.fderiv (𝕜 := ℝ)] with y hy
    simpa only [fderiv_const_apply] using hy
  exact ⟨hz.eq_of_nhds,
    hz.hasFDerivAt_iff.mpr (hasFDerivAt_const 0 x),
    hgrad.hasFDerivAt_iff.mpr (hasFDerivAt_const 0 x)⟩

lemma barrierNormalForce_zero_above (κ dhat δ : ℝ) (hδ : dhat < δ) :
    barrierNormalForce κ dhat δ = 0 := by
  have hz : (fun r => ipcBarrier r dhat) =ᶠ[𝓝 δ] (fun _ => (0 : ℝ)) := by
    filter_upwards [Ioi_mem_nhds hδ] with r hr
    simp [ipcBarrier, not_lt.mpr hr.le]
  have hd : deriv (fun r => ipcBarrier r dhat) δ = 0 := by simpa using hz.deriv_eq
  simp [barrierNormalForce, hd]

lemma filtered_pair_of_gap {V : Type*} [NormedAddCommGroup V] [NormedSpace ℝ V]
    (δ : V → ℝ) (u : V → Space) (x : V) (dhat κ μ ε : ℝ)
    (_hdhat : 0 < dhat) (hcont : ContinuousAt δ x) (hgap : dhat < δ x) :
    FilteredPairAt δ u x dhat κ μ ε := by
  have hnear : ∀ᶠ y in 𝓝 x, dhat < δ y :=
    continuousAt_const.eventually_lt hcont hgap
  constructor
  · apply zero_jet_of_locally_zero
    filter_upwards [hnear] with y hy
    simp [ipcBarrier, not_lt.mpr hy.le]
  · apply zero_jet_of_locally_zero
    filter_upwards [hnear] with y hy
    simp [barrierNormalForce_zero_above κ dhat (δ y) hy]

end ProofCheck
