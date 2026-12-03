module
public import Proofs.RigidEnergy

@[expose] public noncomputable section
namespace ProofCheck

/-!
This Lean file checks the following property: Rigid potential energy gradients and Hessians.

Statement checked: For any scalar vertex-space potential that is C2 at the current rigid configuration, the actual exponential rigid vertex map has a differentiable energy and differentiable gradient. Its first derivative is DU*J and its Hessian is D2U(J*u,J*v)+DU*(D2x*u*v), including the kinematic curvature term and every cross-vertex coupling.

Scope and assumptions: The smoothness premise is local to the current pose. All participating vertices enter one potential, so mixed vertex Hessian blocks are retained. The positive-semidefinite friction approximation is not asserted to equal the exact Hessian when the curvature term is omitted. Supporting checks establish the affine translational pullback and positive-semidefinite preservation for the curvature-free friction approximation.

Lean declaration: `ProofCheck.rigid_energy_derivatives`.

Reference: Rigid Body Dynamics / Potential Energy Derivatives / eq:supp_rigid_pullback
-/

theorem rigid_energy_derivatives {ι : Type*} [Fintype ι]
    (selected : ι → Bool) (X fixed : ι → Space) (c : Space)
    (a : ℝ) (q₀ : RotationQuaternion) (ω : Space) (U : (ι → Space) → ℝ)
    (hU : ContDiffAt ℝ 2 U (rigidVertexMap selected X fixed c a q₀ ω)) :
    let x := rigidVertexMap selected X fixed c a q₀
    DifferentiableAt ℝ (U ∘ x) ω ∧
    DifferentiableAt ℝ (fderiv ℝ (U ∘ x)) ω ∧
    (∀ u, fderiv ℝ (U ∘ x) ω u = fderiv ℝ U (x ω) (fderiv ℝ x ω u)) ∧
    ∀ u v, secondFDeriv (U ∘ x) ω u v =
      secondFDeriv U (x ω) (fderiv ℝ x ω u) (fderiv ℝ x ω v) +
      fderiv ℝ U (x ω) (secondFDeriv x ω u v) :=
  rigid_potential_derivatives selected X fixed c a q₀ ω U hU

#print axioms rigid_energy_derivatives
#print axioms rigid_translation_potential_derivatives
#print axioms friction_pullback_psd
end ProofCheck
