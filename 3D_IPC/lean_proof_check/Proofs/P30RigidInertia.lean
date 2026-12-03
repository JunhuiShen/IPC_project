module
public import Proofs.RigidEnergy
public import Proofs.RigidTrace

@[expose] public noncomputable section
namespace ProofCheck

/-!
This Lean file checks the following property: Rigid inertial energy gradients and Hessians.

Statement checked: The vertexwise rotational inertia sum has an actual first derivative sum_i m_i*inner(D_i,J_i*u) and second derivative sum_i m_i*(inner(J_i*u,J_i*v)+inner(D_i,H_i*u*v)). Supporting checks establish the translational mass gradient/Hessian, the angular second-order pullback, and the equality between the vertexwise energy and the second-moment trace formula.

Scope and assumptions: The predictor is held fixed and need not be orthogonal. The trace identity uses the actual second moment sum_i m_i*X_i*X_i^T. First and second derivative existence is proved rather than inferred from equalities involving a total derivative operator.

Lean declaration: `ProofCheck.rigid_inertial_derivatives`.

Reference: Rigid Body Dynamics / Inertial Derivatives / eq:supp_rigid_inertia
-/
open scoped RealInnerProductSpace

theorem rigid_inertial_derivatives {ι : Type*} [Fintype ι]
    (m : ι → ℝ) (X predicted : ι → Space) (q : RotationQuaternion) :
    DifferentiableAt ℝ (rotationalInertia m X predicted) q ∧
    DifferentiableAt ℝ (fderiv ℝ (rotationalInertia m X predicted)) q ∧
    (∀ u, fderiv ℝ (rotationalInertia m X predicted) q u =
      ∑ i, m i * ⟪rotate q (X i) - predicted i, rotationJacobian (X i) q u⟫) ∧
    ∀ u v, secondFDeriv (rotationalInertia m X predicted) q u v =
      ∑ i, m i * (⟪rotationJacobian (X i) q u, rotationJacobian (X i) q v⟫ +
        ⟪rotate q (X i) - predicted i, rotationHessian (X i) u v⟫) :=
  rotational_inertia_derivatives m X predicted q

#print axioms rigid_inertial_derivatives
#print axioms translation_inertia_derivatives
#print axioms angular_inertia_derivatives
#print axioms second_moment_trace_pair
#print axioms rotation_moment_energy
end ProofCheck
