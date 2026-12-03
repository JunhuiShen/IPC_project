module
public import Proofs.Rigid
public import Proofs.Algebra
public import Mathlib.Analysis.Calculus.FDeriv.Analytic
public import Mathlib.Analysis.Calculus.ContDiff.Operations
public import Mathlib.Analysis.Normed.Algebra.QuaternionExponential
public import Mathlib.Analysis.SpecialFunctions.Exponential
public import Mathlib.Analysis.Calculus.Deriv.Inv
public import Mathlib.Analysis.InnerProductSpace.Calculus

@[expose] public noncomputable section
namespace ProofCheck
open Filter
open scoped Topology RealInnerProductSpace

section ChainRule
variable {E F G : Type*}
  [NormedAddCommGroup E] [NormedSpace ℝ E]
  [NormedAddCommGroup F] [NormedSpace ℝ F]
  [NormedAddCommGroup G] [NormedSpace ℝ G]

def secondFDeriv (f : E → F) (x : E) : E →L[ℝ] E →L[ℝ] F :=
  fderiv ℝ (fderiv ℝ f) x

lemma second_order_chain_rule (f : E → F) (g : F → G) (x : E)
    (hf : ContDiffAt ℝ 2 f x) (hg : ContDiffAt ℝ 2 g (f x)) :
    DifferentiableAt ℝ (g ∘ f) x ∧
    DifferentiableAt ℝ (fderiv ℝ (g ∘ f)) x ∧
    fderiv ℝ (g ∘ f) x = (fderiv ℝ g (f x)).comp (fderiv ℝ f x) ∧
    ∀ u v, secondFDeriv (g ∘ f) x u v =
      secondFDeriv g (f x) (fderiv ℝ f x u) (fderiv ℝ f x v) +
      fderiv ℝ g (f x) (secondFDeriv f x u v) := by
  have hf₁ := hf.differentiableAt (by norm_num)
  have hg₁ := hg.differentiableAt (by norm_num)
  have hf₂ := (hf.fderiv_right (m := 1) (by norm_num)).differentiableAt (by norm_num)
  have hg₂ := (hg.fderiv_right (m := 1) (by norm_num)).differentiableAt (by norm_num)
  have hnear : fderiv ℝ (g ∘ f) =ᶠ[𝓝 x]
      (fun y => (fderiv ℝ g (f y)).comp (fderiv ℝ f y)) := by
    have hfn := hf.eventually (by norm_num)
    have hgn := hf₁.continuousAt.preimage_mem_nhds (hg.eventually (by norm_num))
    filter_upwards [hfn, hgn] with y hy hz
    change ContDiffAt ℝ 2 g (f y) at hz
    exact fderiv_comp y (hz.differentiableAt (by norm_num))
      (hy.differentiableAt (by norm_num))
  have hder := (hg₂.hasFDerivAt.comp x hf₁.hasFDerivAt).clm_comp hf₂.hasFDerivAt
  have hactual := hnear.hasFDerivAt_iff.mpr hder
  refine ⟨hg₁.comp x hf₁, hactual.differentiableAt,
    fderiv_comp x hg₁ hf₁, ?_⟩
  intro u v
  rw [secondFDeriv, hactual.fderiv]
  simp only [add_apply, ContinuousLinearMap.comp_apply,
    ContinuousLinearMap.compL_apply, ContinuousLinearMap.flip_apply]
  exact add_comm _ _
end ChainRule

def pureVectorL : Space →L[ℝ] RotationQuaternion :=
  LinearMap.toContinuousLinearMap
    { toFun := pureVector
      map_add' := by intros; ext <;> simp [pureVector]
      map_smul' := by intros; ext <;> simp [pureVector] }

def vectorPartL : RotationQuaternion →L[ℝ] Space :=
  LinearMap.toContinuousLinearMap
    { toFun := vectorPart
      map_add' := by intros; ext i; fin_cases i <;> simp [vectorPart]
      map_smul' := by intros; ext i; fin_cases i <;> simp [vectorPart] }

def continuousBilinear {E F G : Type*}
    [NormedAddCommGroup E] [NormedSpace ℝ E] [FiniteDimensional ℝ E]
    [NormedAddCommGroup F] [NormedSpace ℝ F] [FiniteDimensional ℝ F]
    [NormedAddCommGroup G] [NormedSpace ℝ G]
    (B : E →ₗ[ℝ] F →ₗ[ℝ] G) : E →L[ℝ] F →L[ℝ] G :=
  LinearMap.toContinuousLinearMap
    ((LinearMap.toContinuousLinearMap : (F →ₗ[ℝ] G) ≃ₗ[ℝ] (F →L[ℝ] G)).toLinearMap.comp B)

def rotationBilinear (X : Space) :
    RotationQuaternion →L[ℝ] RotationQuaternion →L[ℝ] Space :=
  continuousBilinear (LinearMap.mk₂ ℝ
    (fun q p => vectorPartL (q * pureVector X * star p))
    (by intros; simp [add_mul])
    (by intros; simp)
    (by intros; simp [mul_add])
    (by intros; simp))

def rotationJacobian (X : Space) (q : RotationQuaternion) : RotationQuaternion →L[ℝ] Space :=
  rotationBilinear X q + (rotationBilinear X).flip q

def rotationHessian (X : Space) :
    RotationQuaternion →L[ℝ] RotationQuaternion →L[ℝ] Space :=
  rotationBilinear X + (rotationBilinear X).flip

lemma rotation_hasFDerivAt (X : Space) (q : RotationQuaternion) :
    HasFDerivAt (fun p => rotate p X) (rotationJacobian X q) q := by
  have h := (rotationBilinear X).hasFDerivAt_of_bilinear
    (hasFDerivAt_id q) (hasFDerivAt_id q)
  convert h using 1
  · rfl
  · ext u
    simp [rotationJacobian]

lemma rotation_jacobian_hasFDerivAt (X : Space) (q : RotationQuaternion) :
    HasFDerivAt (rotationJacobian X) (rotationHessian X) q := by
  exact (rotationHessian X).hasFDerivAt

lemma rotation_first_second (X : Space) (q : RotationQuaternion) :
    fderiv ℝ (fun p => rotate p X) q = rotationJacobian X q ∧
    HasFDerivAt (fderiv ℝ (fun p => rotate p X)) (rotationHessian X) q := by
  have heq : fderiv ℝ (fun p => rotate p X) = rotationJacobian X :=
    funext (fun p => (rotation_hasFDerivAt X p).fderiv)
  exact ⟨(rotation_hasFDerivAt X q).fderiv, by
    rw [heq]; exact rotation_jacobian_hasFDerivAt X q⟩

lemma rotation_contDiff (X : Space) : ContDiff ℝ ⊤ (fun q => rotate q X) := by
  change ContDiff ℝ ⊤ (fun q => rotationBilinear X q q)
  exact (rotationBilinear X).contDiff.clm_apply contDiff_id

def rigidExp (a : ℝ) (ω : Space) : RotationQuaternion :=
  NormedSpace.exp (a • pureVector ω)

def rigidOrientation (a : ℝ) (q₀ : RotationQuaternion) (ω : Space) : RotationQuaternion :=
  rigidExp a ω * q₀

lemma rigidExp_contDiff (a : ℝ) : ContDiff ℝ ⊤ (rigidExp a) := by
  apply contDiff_iff_contDiffAt.mpr
  intro ω
  change ContDiffAt ℝ ⊤ (NormedSpace.exp ∘ (a • pureVectorL)) ω
  exact ((NormedSpace.exp_analytic (𝕂 := ℝ) (a • pureVector ω)).comp
    (f := (a • pureVectorL : Space →L[ℝ] RotationQuaternion))
    ((a • pureVectorL).analyticAt ω)).contDiffAt

lemma rigidOrientation_contDiff (a : ℝ) (q₀ : RotationQuaternion) :
    ContDiff ℝ ⊤ (rigidOrientation a q₀) :=
  (rigidExp_contDiff a).mul contDiff_const

lemma rigidExp_unit (a : ℝ) (ω : Space) : ‖rigidExp a ω‖ = 1 := by
  simp [rigidExp, Quaternion.norm_exp, pureVector]

lemma rigidExp_closed_form (a : ℝ) (ha : 0 ≤ a) (ω : Space) :
    rigidExp a ω = ⟨Real.cos (a * ‖ω‖),
      (Real.sin (a * ‖ω‖) / ‖ω‖) * ω 0,
      (Real.sin (a * ‖ω‖) / ‖ω‖) * ω 1,
      (Real.sin (a * ‖ω‖) / ‖ω‖) * ω 2⟩ := by
  by_cases hz : a = 0
  · subst a
    simp only [rigidExp, zero_smul, NormedSpace.exp_zero, zero_mul, Real.sin_zero,
      Real.cos_zero, zero_div]
    ext <;> simp
  rw [rigidExp, Quaternion.exp_of_re_eq_zero _ (by simp [pureVector])]
  have hn : ‖a • pureVector ω‖ = a * ‖ω‖ := by
    simp [norm_smul, Real.norm_eq_abs, abs_of_nonneg ha, norm_pure]
  rw [hn]
  ext <;> simp [pureVector]
  all_goals field_simp

def normalizedRotation (q : RotationQuaternion) (X : Space) : Space :=
  (‖q‖^2)⁻¹ • rotate q X

lemma normalized_rotation_predictor (q w : RotationQuaternion) (hq : ‖q‖ = 1) (X : Space) :
    DifferentiableAt ℝ (fun p => normalizedRotation p X) q ∧
    fderiv ℝ (fun p => normalizedRotation p X) q w =
      rotationJacobian X q w - (2 * ⟪q, w⟫) • rotate q X := by
  have hs := (hasFDerivAt_id (𝕜 := ℝ) q).norm_sq
  have hi := (hasDerivAt_inv (𝕜 := ℝ) (x := ‖q‖^2) (by simp [hq])).comp_hasFDerivAt q hs
  have h := hi.smul (rotation_hasFDerivAt X q)
  refine ⟨h.differentiableAt, ?_⟩
  change fderiv ℝ (fun p => (‖p‖^2)⁻¹ • rotate p X) q w = _
  calc
    _ = _ := congrArg (fun L => L w) h.fderiv
    _ = _ := by simp [hq, innerSL_apply_apply, sub_eq_add_neg]

lemma rotation_hessian_formula (X : Space) (u v : RotationQuaternion) :
    rotationHessian X u v =
      (2*u.re*v.re - 2*⟪vectorPart u, vectorPart v⟫) • X +
      (2*⟪vectorPart v, X⟫) • vectorPart u +
      (2*⟪vectorPart u, X⟫) • vectorPart v +
      (2*u.re) • WithLp.toLp 2 (cross3 (vectorPart v).ofLp X.ofLp) +
      (2*v.re) • WithLp.toLp 2 (cross3 (vectorPart u).ofLp X.ofLp) := by
  ext i
  fin_cases i <;>
    simp [rotationHessian, rotationBilinear, continuousBilinear, vectorPartL,
      vectorPart, pureVector, PiLp.inner_apply, Fin.sum_univ_three, cross3] <;> ring

def halfSquaredNorm {F : Type*} [NormedAddCommGroup F] [InnerProductSpace ℝ F]
    (y : F) : ℝ := (1 / 2 : ℝ) * ‖y‖^2

lemma halfSquaredNorm_hasFDerivAt {F : Type*} [NormedAddCommGroup F]
    [InnerProductSpace ℝ F] (y : F) :
    HasFDerivAt halfSquaredNorm (innerSL ℝ y) y := by
  change HasFDerivAt (fun z : F => (1 / 2 : ℝ) * ‖z‖^2) (innerSL ℝ y) y
  have h := ((hasFDerivAt_id (𝕜 := ℝ) y).norm_sq.const_mul (1 / 2 : ℝ))
  convert h using 1 <;> ext v <;> simp

lemma halfSquaredNorm_first_second {F : Type*} [NormedAddCommGroup F]
    [InnerProductSpace ℝ F] (y : F) :
    fderiv ℝ halfSquaredNorm y = innerSL ℝ y ∧
    HasFDerivAt (fderiv ℝ (halfSquaredNorm (F := F))) (innerSL ℝ) y := by
  have heq : fderiv ℝ (halfSquaredNorm (F := F)) = innerSL ℝ :=
    funext (fun z => (halfSquaredNorm_hasFDerivAt z).fderiv)
  exact ⟨(halfSquaredNorm_hasFDerivAt y).fderiv, by
    rw [heq]; exact (innerSL ℝ (E := F)).hasFDerivAt⟩

end ProofCheck
