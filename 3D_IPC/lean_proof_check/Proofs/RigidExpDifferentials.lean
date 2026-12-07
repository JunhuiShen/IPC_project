module
public import Proofs.RigidExpCoefficients

@[expose] public noncomputable section
namespace ProofCheck

open scoped RealInnerProductSpace

def rigidExpScalar (a : ℝ) (ω : Space) : ℝ := (rigidExp a ω).re

def rigidExpVector (a : ℝ) (ω : Space) : Space := vectorPart (rigidExp a ω)

def rigidExpScalarGradient (a : ℝ) (ω u : Space) : ℝ :=
  -a * rigidExpH a ‖ω‖ * ⟪u, ω⟫

def rigidExpVectorJacobian (a : ℝ) (ω u : Space) : Space :=
  rigidExpH a ‖ω‖ • u + (rigidExpA a ‖ω‖ * ⟪u, ω⟫) • ω

def rigidExpScalarHessian (a : ℝ) (ω u v : Space) : ℝ :=
  -a * rigidExpH a ‖ω‖ * ⟪v, u⟫ - a * rigidExpA a ‖ω‖ * ⟪u, ω⟫ * ⟪v, ω⟫

def rigidExpVectorHessian (a : ℝ) (ω u v : Space) : Space :=
  (rigidExpA a ‖ω‖ * ⟪u, ω⟫) • v + (rigidExpA a ‖ω‖ * ⟪v, ω⟫) • u +
    (rigidExpA a ‖ω‖ * ⟪v, u⟫ + rigidExpB a ‖ω‖ * ⟪u, ω⟫ * ⟪v, ω⟫) • ω

private lemma rigidExpScalar_contDiff (a : ℝ) : ContDiff ℝ ⊤ (rigidExpScalar a) :=
  (show RotationQuaternion →ₗ[ℝ] ℝ from QuaternionAlgebra.reₗ _ _ _).toContinuousLinearMap.contDiff.comp
    (rigidExp_contDiff a)

private lemma rigidExpVector_contDiff (a : ℝ) : ContDiff ℝ ⊤ (rigidExpVector a) :=
  vectorPartL.contDiff.comp (rigidExp_contDiff a)

private lemma norm_hasFDerivAt (ω : Space) (hω : ω ≠ 0) :
    HasFDerivAt (fun x : Space => ‖x‖) (‖ω‖⁻¹ • innerSL ℝ ω) ω := by
  have hn := norm_ne_zero_iff.mpr hω
  have h := ((hasFDerivAt_id (𝕜 := ℝ) ω).norm_sq).sqrt (pow_ne_zero 2 hn)
  convert h using 1
  · funext x
    exact (Real.sqrt_sq (norm_nonneg x)).symm
  · ext u
    simp [Real.sqrt_sq (norm_nonneg ω), innerSL_apply_apply]
    field_simp

private lemma radial_hasFDerivAt {f : ℝ → ℝ} {ω : Space} (hω : ω ≠ 0) {k : ℝ}
    (h : HasDerivAt f (‖ω‖ * k) ‖ω‖) :
    HasFDerivAt (fun x : Space => f ‖x‖) (k • innerSL ℝ ω) ω := by
  have hh := h.comp_hasFDerivAt ω (norm_hasFDerivAt ω hω)
  have hk : (‖ω‖ * k) * ‖ω‖⁻¹ = k := by field_simp [norm_ne_zero_iff.mpr hω]
  rwa [smul_smul, hk] at hh

private lemma h_hasFDerivAt (a : ℝ) (ω : Space) (hω : ω ≠ 0) :
    HasFDerivAt (fun x : Space => rigidExpH a ‖x‖) (rigidExpA a ‖ω‖ • innerSL ℝ ω) ω :=
  radial_hasFDerivAt hω (rigidExpH_hasDerivAt a ‖ω‖ (norm_ne_zero_iff.mpr hω))

private lemma a_hasFDerivAt (a : ℝ) (ω : Space) (hω : ω ≠ 0) :
    HasFDerivAt (fun x : Space => rigidExpA a ‖x‖) (rigidExpB a ‖ω‖ • innerSL ℝ ω) ω :=
  radial_hasFDerivAt hω (rigidExpA_hasDerivAt a ‖ω‖ (norm_ne_zero_iff.mpr hω))

private lemma rigid_exp_first_nonzero (a : ℝ) (ha : 0 ≤ a) (ω : Space) (hω : ω ≠ 0) (u : Space) :
    fderiv ℝ (rigidExpScalar a) ω u = rigidExpScalarGradient a ω u ∧
    fderiv ℝ (rigidExpVector a) ω u = rigidExpVectorJacobian a ω u := by
  have hn := norm_ne_zero_iff.mpr hω
  have hs (x : Space) : rigidExpScalar a x = Real.cos (a * ‖x‖) := by
    rw [rigidExpScalar, rigidExp_closed_form a ha x]
  have hv (x : Space) : rigidExpVector a x = rigidExpH a ‖x‖ • x := by
    rw [rigidExpVector, rigidExp_closed_form a ha x]
    by_cases hx : x = 0
    · subst x
      ext i
      fin_cases i <;> simp [vectorPart]
    · ext i
      fin_cases i <;> simp [vectorPart, rigidExpH, norm_ne_zero_iff.mpr hx]
  have hcos : HasDerivAt (fun r => Real.cos (a * r)) (‖ω‖ * (-a * rigidExpH a ‖ω‖)) ‖ω‖ := by
    have h := (Real.hasDerivAt_cos (a * ‖ω‖)).comp ‖ω‖ ((hasDerivAt_id ‖ω‖).const_mul a)
    have he : ‖ω‖ * (-a * rigidExpH a ‖ω‖) = -Real.sin (a * ‖ω‖) * a := by
      rw [rigidExpH, ite_eq_right hn]
      field_simp
    simpa only [he, mul_one, Function.comp_def] using h
  constructor
  · rw [funext hs, (radial_hasFDerivAt hω hcos).fderiv]
    simp [rigidExpScalarGradient, innerSL_apply_apply, real_inner_comm ω u]
  · have hh := (h_hasFDerivAt a ω hω).smul (hasFDerivAt_id ω)
    change HasFDerivAt (fun x : Space => rigidExpH a ‖x‖ • x) _ ω at hh
    rw [funext hv, hh.fderiv]
    simp [rigidExpVectorJacobian, innerSL_apply_apply, real_inner_comm ω u, add_comm]

private lemma continuous_fderiv_fixed {F : Type*} [NormedAddCommGroup F] [NormedSpace ℝ F]
    {f : Space → F} (hf : ContDiff ℝ ⊤ f) (u : Space) :
    Continuous (fun x => fderiv ℝ f x u) :=
  (ContinuousLinearMap.apply ℝ F u).continuous.comp (hf.continuous_fderiv (by simp))

lemma rigid_exp_first_derivatives (a : ℝ) (ha : 0 ≤ a) (ω u : Space) :
    fderiv ℝ (rigidExpScalar a) ω u = rigidExpScalarGradient a ω u ∧
    fderiv ℝ (rigidExpVector a) ω u = rigidExpVectorJacobian a ω u := by
  obtain ⟨hH, hA, _⟩ := rigid_exp_coefficients_continuous a
  have hH' : Continuous (fun x : Space => rigidExpH a ‖x‖) := hH.comp continuous_norm
  have hA' : Continuous (fun x : Space => rigidExpA a ‖x‖) := hA.comp continuous_norm
  have hu : Continuous (fun x : Space => ⟪u, x⟫) := (innerSL ℝ u).continuous
  have hd := dense_compl_singleton (0 : Space)
  constructor
  · have hc : Continuous (fun x => rigidExpScalarGradient a x u) :=
      (continuous_const.mul hH').mul hu
    exact congrFun (Continuous.ext_on hd (continuous_fderiv_fixed (rigidExpScalar_contDiff a) u)
      hc (fun x hx => (rigid_exp_first_nonzero a ha x hx u).1)) ω
  · have hc : Continuous (fun x => rigidExpVectorJacobian a x u) :=
      (hH'.smul continuous_const).add ((hA'.mul hu).smul continuous_id)
    exact congrFun (Continuous.ext_on hd (continuous_fderiv_fixed (rigidExpVector_contDiff a) u)
      hc (fun x hx => (rigid_exp_first_nonzero a ha x hx u).2)) ω

private lemma secondFDeriv_apply_eq {F : Type*} [NormedAddCommGroup F] [NormedSpace ℝ F]
    {f : Space → F} (hf : ContDiff ℝ ⊤ f) (ω u v : Space) :
    secondFDeriv f ω u v = fderiv ℝ (fun x => fderiv ℝ f x v) ω u := by
  have h := ((ContinuousLinearMap.apply ℝ F v).hasFDerivAt).comp ω
    (((hf.fderiv_right (m := 1) (by simp)).differentiable (by simp) ω).hasFDerivAt)
  exact congrArg (fun L : Space →L[ℝ] F => L u) h.fderiv.symm

private lemma rigid_exp_second_nonzero (a : ℝ) (ha : 0 ≤ a) (ω : Space) (hω : ω ≠ 0) (u v : Space) :
    secondFDeriv (rigidExpScalar a) ω u v = rigidExpScalarHessian a ω u v ∧
    secondFDeriv (rigidExpVector a) ω u v = rigidExpVectorHessian a ω u v := by
  have hh := h_hasFDerivAt a ω hω
  have hA := a_hasFDerivAt a ω hω
  have hv := (innerSL ℝ v).hasFDerivAt (x := ω)
  constructor
  · rw [secondFDeriv_apply_eq (rigidExpScalar_contDiff a),
      funext (fun x => (rigid_exp_first_derivatives a ha x v).1)]
    have h := (hh.const_mul (-a)).mul hv
    change HasFDerivAt (fun x : Space => -a * rigidExpH a ‖x‖ * ⟪v, x⟫) _ ω at h
    change fderiv ℝ (fun x => -a * rigidExpH a ‖x‖ * ⟪v, x⟫) ω u = _
    rw [h.fderiv]
    simp [rigidExpScalarHessian, innerSL_apply_apply, real_inner_comm ω u]
    ring
  · rw [secondFDeriv_apply_eq (rigidExpVector_contDiff a),
      funext (fun x => (rigid_exp_first_derivatives a ha x v).2)]
    have h := (hh.smul (hasFDerivAt_const v ω)).add ((hA.mul hv).smul (hasFDerivAt_id ω))
    change HasFDerivAt
      (fun x : Space => rigidExpH a ‖x‖ • v + (rigidExpA a ‖x‖ * ⟪v, x⟫) • x) _ ω at h
    change fderiv ℝ (fun x : Space => rigidExpH a ‖x‖ • v + (rigidExpA a ‖x‖ * ⟪v, x⟫) • x) ω u = _
    rw [h.fderiv]
    simp [rigidExpVectorHessian, innerSL_apply_apply, real_inner_comm ω u, mul_comm,
      mul_left_comm, add_left_comm, add_assoc]

lemma rigid_exp_second_derivatives (a : ℝ) (ha : 0 ≤ a) (ω u v : Space) :
    secondFDeriv (rigidExpScalar a) ω u v = rigidExpScalarHessian a ω u v ∧
    secondFDeriv (rigidExpVector a) ω u v = rigidExpVectorHessian a ω u v := by
  obtain ⟨hH, hA, hB⟩ := rigid_exp_coefficients_continuous a
  have hH' : Continuous (fun x : Space => rigidExpH a ‖x‖) := hH.comp continuous_norm
  have hA' : Continuous (fun x : Space => rigidExpA a ‖x‖) := hA.comp continuous_norm
  have hB' : Continuous (fun x : Space => rigidExpB a ‖x‖) := hB.comp continuous_norm
  have hu : Continuous (fun x : Space => ⟪u, x⟫) := (innerSL ℝ u).continuous
  have hv : Continuous (fun x : Space => ⟪v, x⟫) := (innerSL ℝ v).continuous
  have hd := dense_compl_singleton (0 : Space)
  constructor
  · have hc : Continuous (fun x => rigidExpScalarHessian a x u v) :=
      ((continuous_const.mul hH').mul continuous_const).sub
        (((continuous_const.mul hA').mul hu).mul hv)
    have hl : Continuous (fun x => secondFDeriv (rigidExpScalar a) x u v) :=
      (ContinuousLinearMap.apply ℝ ℝ v).continuous.comp
        (continuous_fderiv_fixed ((rigidExpScalar_contDiff a).fderiv_right (m := ⊤) (by simp)) u)
    exact congrFun (Continuous.ext_on hd hl hc (fun x hx => (rigid_exp_second_nonzero a ha x hx u v).1)) ω
  · have hc : Continuous (fun x => rigidExpVectorHessian a x u v) :=
      (((hA'.mul hu).smul continuous_const).add ((hA'.mul hv).smul continuous_const)).add
        (((hA'.mul continuous_const).add ((hB'.mul hu).mul hv)).smul continuous_id)
    have hl : Continuous (fun x => secondFDeriv (rigidExpVector a) x u v) :=
      (ContinuousLinearMap.apply ℝ Space v).continuous.comp
        (continuous_fderiv_fixed ((rigidExpVector_contDiff a).fderiv_right (m := ⊤) (by simp)) u)
    exact congrFun (Continuous.ext_on hd hl hc (fun x hx => (rigid_exp_second_nonzero a ha x hx u v).2)) ω

/-- The zero-speed cases of the manuscript's Jacobian and component Hessians. -/
lemma rigid_exp_derivatives_at_rest (a : ℝ) (ha : 0 ≤ a) (u v : Space) :
    fderiv ℝ (rigidExpScalar a) 0 u = 0 ∧
    fderiv ℝ (rigidExpVector a) 0 u = a • u ∧
    secondFDeriv (rigidExpScalar a) 0 u v = -a ^ 2 * ⟪v, u⟫ ∧
    secondFDeriv (rigidExpVector a) 0 u v = 0 := by
  obtain ⟨hs, hv⟩ := rigid_exp_first_derivatives a ha 0 u
  obtain ⟨hss, hvv⟩ := rigid_exp_second_derivatives a ha 0 u v
  rw [hs, hv, hss, hvv]
  simp [rigidExpScalarGradient, rigidExpVectorJacobian, rigidExpScalarHessian,
    rigidExpVectorHessian, rigidExpH, pow_two]

end ProofCheck
