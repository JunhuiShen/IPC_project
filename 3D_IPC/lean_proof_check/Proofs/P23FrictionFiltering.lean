module
public import Proofs.ContactPotentials

@[expose] public noncomputable section
namespace ProofCheck

open Filter
open scoped Topology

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

Proof correspondence: The analytic inactive-neighborhood argument is shared in
ContactPotentials.lean to avoid a circular import. The combined named lemma in P10 couples
it to the two actual geometric certificates; this file retains its generic current-force
friction consequence.

Lean declaration: `ProofCheck.friction_filtering`.

Reference: Conservative Contact Culling / Barrier Filtering / mesh friction.
-/
theorem friction_filtering {V : Type*} [NormedAddCommGroup V] [NormedSpace ℝ V]
    (δ : V → ℝ) (u : V → Space) (x : V) (dhat D κ μ ε : ℝ)
    (_hdhat : 0 < dhat) (hcont : ContinuousAt δ x)
    (hbound : D ≤ δ x) (hgap : dhat < D) :
    let F := fun y => μ * barrierNormalForce κ dhat (δ y) * frictionRegularizer ε ‖u y‖
    F x = 0 ∧ fderiv ℝ F x = 0 ∧ fderiv ℝ (fun y => fderiv ℝ F y) x = 0 := by
  have hj := (filtered_pair_of_gap δ u x dhat κ μ ε _hdhat hcont
    (lt_of_lt_of_le hgap hbound)).2
  exact ⟨hj.value_zero, hj.gradient_zero.fderiv, hj.hessian_zero.fderiv⟩

#print axioms friction_filtering
end ProofCheck
