module
public import Proofs.P10BarrierFiltering
public import Mathlib.Analysis.Calculus.Deriv.Basic

@[expose] public noncomputable section
namespace ProofCheck

open Filter
open scoped Topology

def frictionRegularizer (ε s : ℝ) : ℝ :=
  if s < ε then s^2 / ε - s^3 / (3 * ε^2) else s - ε / 3

def barrierNormalForce (κ dhat δ : ℝ) : ℝ :=
  κ * |deriv (fun r => ipcBarrier r dhat) δ|

/-!
This Lean file checks the following property: Safety of mesh-friction filtering with a
zero barrier normal force.

Statement checked: Define the contact normal force from the derivative of the current
scalar IPC barrier, and use the stated regularized Coulomb energy. If the continuous
current distance has a valid lower bound strictly above the positive activation threshold,
the friction energy and its first two Frechet derivatives are zero.

Scope and assumptions: The force is kappa times the absolute scalar barrier derivative at
the same current distance. The theorem does not justify discarding a frozen nonzero force
from an earlier configuration or verify the general friction Hessian approximation.

Lean declaration: `ProofCheck.friction_filtering`.

Reference: Conservative Contact Culling / Barrier Filtering / mesh friction.
-/
theorem friction_filtering {V : Type*} [NormedAddCommGroup V] [NormedSpace ℝ V]
    (δ : V → ℝ) (u : V → Space) (x : V) (dhat D κ μ ε : ℝ)
    (_hdhat : 0 < dhat) (hcont : ContinuousAt δ x)
    (hbound : D ≤ δ x) (hgap : dhat < D) :
    let F := fun y => μ * barrierNormalForce κ dhat (δ y) * frictionRegularizer ε ‖u y‖
    F x = 0 ∧ fderiv ℝ F x = 0 ∧ fderiv ℝ (fun y => fderiv ℝ F y) x = 0 := by
  dsimp
  have hforce (y : V) (hy : dhat < δ y) : barrierNormalForce κ dhat (δ y) = 0 := by
    have hz : (fun r => ipcBarrier r dhat) =ᶠ[𝓝 (δ y)] (fun _ => (0 : ℝ)) := by
      filter_upwards [Ioi_mem_nhds hy] with r hr
      simp [ipcBarrier, not_lt.mpr hr.le]
    have hd : deriv (fun r => ipcBarrier r dhat) (δ y) = 0 := by
      simpa using hz.deriv_eq
    simp [barrierNormalForce, hd]
  have hnear : ∀ᶠ y in 𝓝 x, dhat < δ y :=
    continuousAt_const.eventually_lt hcont (lt_of_lt_of_le hgap hbound)
  have hz : (fun y => μ * barrierNormalForce κ dhat (δ y) * frictionRegularizer ε ‖u y‖)
      =ᶠ[𝓝 x] (fun _ => (0 : ℝ)) := by
    filter_upwards [hnear] with y hy
    simp [hforce y hy]
  have hgrad :
      (fun y => fderiv ℝ (fun z => μ * barrierNormalForce κ dhat (δ z) *
        frictionRegularizer ε ‖u z‖) y) =ᶠ[𝓝 x] (fun _ => (0 : V →L[ℝ] ℝ)) := by
    filter_upwards [hz.fderiv (𝕜 := ℝ)] with y hy
    simpa only [fderiv_const_apply] using hy
  refine ⟨hz.eq_of_nhds, ?_, ?_⟩
  · simpa only [fderiv_const_apply] using hz.fderiv_eq (𝕜 := ℝ)
  · simpa only [fderiv_const_apply] using hgrad.fderiv_eq (𝕜 := ℝ)

#print axioms friction_filtering
end ProofCheck
