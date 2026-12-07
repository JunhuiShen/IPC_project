module
public import Proofs.RigidExpDifferentials

@[expose] public noncomputable section
namespace ProofCheck

/-!
This Lean file checks the following property: Quaternion rotation and normalized predictor derivatives.

Statement checked: The native quadratic quaternion rotation has the stated Frechet Jacobian and constant second derivative. The actual exponential orientation map is smooth at every angular velocity, including zero, and its incremental exponential is unit length. At a unit quaternion, the normalized rotation derivative in any direction w is J*w - 2*inner(q,w)*R(q)*X. Supporting checks establish the manuscript's scalar and vector exponential Jacobians and Hessians and the continuous limits of h, A and B.

Scope and assumptions: The normalization correction is proved for arbitrary w, including a nontangent lagged rate. The exponential component formulas use a nonnegative time scale and hold at rest as well as at nonzero speed. Supporting checks give the trigonometric exponential representation and the expanded quaternion rotation Hessian. Numerical coefficient evaluation and Taylor truncation are outside the model.

Lean declaration: `ProofCheck.rigid_rotation_differentials`.

Reference: Rigid Body Dynamics / Rotational Inertial Predictor and Gradient and Hessian Calculations
-/
open scoped RealInnerProductSpace

theorem rigid_rotation_differentials (X : Space) (q w : RotationQuaternion)
    (hq : ‖q‖ = 1) (a : ℝ) (q₀ : RotationQuaternion) (ω : Space) :
    HasFDerivAt (fun p => rotate p X) (rotationJacobian X q) q ∧
    HasFDerivAt (fderiv ℝ (fun p => rotate p X)) (rotationHessian X) q ∧
    ContDiff ℝ ⊤ (rigidOrientation a q₀) ∧ ‖rigidExp a ω‖ = 1 ∧
    (DifferentiableAt ℝ (fun p => normalizedRotation p X) q ∧
      fderiv ℝ (fun p => normalizedRotation p X) q w =
        rotationJacobian X q w - (2*⟪q,w⟫) • rotate q X) :=
  ⟨rotation_hasFDerivAt X q, (rotation_first_second X q).2,
    rigidOrientation_contDiff a q₀, rigidExp_unit a ω, normalized_rotation_predictor q w hq X⟩

#print axioms rigid_rotation_differentials
#print axioms rigidExp_closed_form
#print axioms rotation_hessian_formula
#print axioms rigid_exp_coefficients_continuous
#print axioms rigid_exp_first_derivatives
#print axioms rigid_exp_second_derivatives
#print axioms rigid_exp_derivatives_at_rest
end ProofCheck
