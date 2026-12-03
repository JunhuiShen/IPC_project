module
public import Proofs.RigidDerivatives
public import Mathlib.LinearAlgebra.Matrix.Trace

@[expose] public noncomputable section
namespace ProofCheck
open Filter
open scoped Topology RealInnerProductSpace

lemma halfSquaredNorm_contDiff {F : Type*} [NormedAddCommGroup F]
    [InnerProductSpace ℝ F] : ContDiff ℝ ⊤ (halfSquaredNorm (F := F)) :=
  contDiff_const.mul (contDiff_norm_sq ℝ)

lemma squared_residual_derivatives {E F : Type*}
    [NormedAddCommGroup E] [NormedSpace ℝ E]
    [NormedAddCommGroup F] [InnerProductSpace ℝ F]
    (f : E → F) (x : E) (hf : ContDiffAt ℝ 2 f x) :
    DifferentiableAt ℝ (halfSquaredNorm ∘ f) x ∧
    DifferentiableAt ℝ (fderiv ℝ (halfSquaredNorm ∘ f)) x ∧
    (∀ u, fderiv ℝ (halfSquaredNorm ∘ f) x u = ⟪f x, fderiv ℝ f x u⟫) ∧
    ∀ u v, secondFDeriv (halfSquaredNorm ∘ f) x u v =
      ⟪fderiv ℝ f x u, fderiv ℝ f x v⟫ + ⟪f x, secondFDeriv f x u v⟫ := by
  obtain ⟨h₁, h₂, hgrad, hhess⟩ := second_order_chain_rule f halfSquaredNorm x hf
    (halfSquaredNorm_contDiff.of_le (by norm_num : (2 : WithTop ℕ∞) ≤ ⊤)).contDiffAt
  obtain ⟨hnorm₁, hnorm₂⟩ := halfSquaredNorm_first_second (f x)
  refine ⟨h₁, h₂, ?_, ?_⟩
  · intro u
    rw [hgrad, hnorm₁]
    rfl
  · intro u v
    rw [hhess, secondFDeriv, hnorm₂.fderiv, hnorm₁]
    rfl

lemma sum_energy_derivatives {E ι : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E]
    [Fintype ι] (e : ι → E → ℝ) (x : E) (he : ∀ i, ContDiffAt ℝ 2 (e i) x) :
    DifferentiableAt ℝ (fun y => ∑ i, e i y) x ∧
    DifferentiableAt ℝ (fderiv ℝ (fun y => ∑ i, e i y)) x ∧
    (∀ u, fderiv ℝ (fun y => ∑ i, e i y) x u = ∑ i, fderiv ℝ (e i) x u) ∧
    ∀ u v, secondFDeriv (fun y => ∑ i, e i y) x u v =
      ∑ i, secondFDeriv (e i) x u v := by
  classical
  have h₁ := HasFDerivAt.fun_sum (u := Finset.univ)
    (fun i _ => (he i).differentiableAt (by norm_num) |>.hasFDerivAt)
  have hnear : fderiv ℝ (fun y => ∑ i, e i y) =ᶠ[𝓝 x]
      (fun y => ∑ i, fderiv ℝ (e i) y) := by
    have hn := Filter.eventually_all.mpr (fun i => (he i).eventually (by norm_num))
    filter_upwards [hn] with y hy
    exact fderiv_fun_sum (u := Finset.univ) (fun i _ => (hy i).differentiableAt (by norm_num))
  have h₂ := HasFDerivAt.fun_sum (u := Finset.univ) (fun i _ =>
    ((he i).fderiv_right (m := 1) (by norm_num)).differentiableAt (by norm_num) |>.hasFDerivAt)
  have hactual := hnear.hasFDerivAt_iff.mpr h₂
  refine ⟨h₁.differentiableAt, hactual.differentiableAt, ?_, ?_⟩
  · intro u
    rw [h₁.fderiv]
    simp
  · intro u v
    rw [secondFDeriv, hactual.fderiv]
    simp [secondFDeriv]

def rotationalInertia {ι : Type*} [Fintype ι] (m : ι → ℝ) (X predicted : ι → Space)
    (q : RotationQuaternion) : ℝ :=
  ∑ i, m i * halfSquaredNorm (rotate q (X i) - predicted i)

lemma rotational_inertia_derivatives {ι : Type*} [Fintype ι]
    (m : ι → ℝ) (X predicted : ι → Space) (q : RotationQuaternion) :
    DifferentiableAt ℝ (rotationalInertia m X predicted) q ∧
    DifferentiableAt ℝ (fderiv ℝ (rotationalInertia m X predicted)) q ∧
    (∀ u, fderiv ℝ (rotationalInertia m X predicted) q u =
      ∑ i, m i * ⟪rotate q (X i) - predicted i, rotationJacobian (X i) q u⟫) ∧
    ∀ u v, secondFDeriv (rotationalInertia m X predicted) q u v =
      ∑ i, m i * (⟪rotationJacobian (X i) q u, rotationJacobian (X i) q v⟫ +
        ⟪rotate q (X i) - predicted i, rotationHessian (X i) u v⟫) := by
  classical
  let e := fun i (p : RotationQuaternion) =>
    m i * halfSquaredNorm (rotate p (X i) - predicted i)
  have he (i : ι) : ContDiff ℝ ⊤ (e i) :=
    contDiff_const.mul (halfSquaredNorm_contDiff.comp ((rotation_contDiff (X i)).sub contDiff_const))
  obtain ⟨h₁, h₂, hgrad, hhess⟩ := sum_energy_derivatives e q
    (fun i => ((he i).of_le (by norm_num : (2 : WithTop ℕ∞) ≤ ⊤)).contDiffAt)
  have hres₁ (i : ι) (p : RotationQuaternion) :
      fderiv ℝ (fun r => rotate r (X i) - predicted i) p = rotationJacobian (X i) p :=
    ((rotation_hasFDerivAt (X i) p).sub_const (predicted i)).fderiv
  have hres₂ (i : ι) :
      secondFDeriv (fun r => rotate r (X i) - predicted i) q = rotationHessian (X i) := by
    unfold secondFDeriv
    rw [show fderiv ℝ (fun r => rotate r (X i) - predicted i) = rotationJacobian (X i)
      from funext (hres₁ i)]
    exact (rotation_jacobian_hasFDerivAt (X i) q).fderiv
  have hterm (i : ι) := squared_residual_derivatives
    (fun r => rotate r (X i) - predicted i) q
    ((((rotation_contDiff (X i)).sub contDiff_const).of_le
      (by norm_num : (2 : WithTop ℕ∞) ≤ ⊤)).contDiffAt)
  have hmgrad (i : ι) (p : RotationQuaternion) : fderiv ℝ (e i) p =
      m i • fderiv ℝ (halfSquaredNorm ∘ (fun r => rotate r (X i) - predicted i)) p := by
    have hs : ContDiff ℝ ⊤ (halfSquaredNorm ∘ (fun r => rotate r (X i) - predicted i)) :=
      halfSquaredNorm_contDiff.comp ((rotation_contDiff (X i)).sub contDiff_const)
    exact ((hs.differentiable (by simp)).differentiableAt.hasFDerivAt.const_mul (m i)).fderiv
  refine ⟨h₁, h₂, ?_, ?_⟩
  · intro u
    change fderiv ℝ (fun y => ∑ i, e i y) q u = _
    rw [hgrad]
    apply Finset.sum_congr rfl
    intro i _
    rw [hmgrad]
    simp only [smul_apply, smul_eq_mul, (hterm i).2.2.1, hres₁]
  · intro u v
    change secondFDeriv (fun y => ∑ i, e i y) q u v = _
    rw [hhess]
    apply Finset.sum_congr rfl
    intro i _
    unfold secondFDeriv
    rw [show fderiv ℝ (e i) = (fun p => m i •
      fderiv ℝ (halfSquaredNorm ∘ (fun r => rotate r (X i) - predicted i)) p)
      from funext (hmgrad i)]
    rw [fderiv_fun_const_smul (hterm i).2.1]
    simp only [smul_apply, smul_eq_mul]
    change m i * secondFDeriv (halfSquaredNorm ∘
      (fun r => rotate r (X i) - predicted i)) q u v = _
    rw [(hterm i).2.2.2, hres₁, hres₂]

lemma rotationalInertia_contDiff {ι : Type*} [Fintype ι]
    (m : ι → ℝ) (X predicted : ι → Space) : ContDiff ℝ ⊤ (rotationalInertia m X predicted) := by
  classical
  exact ContDiff.sum (fun i _ => contDiff_const.mul
    (halfSquaredNorm_contDiff.comp ((rotation_contDiff (X i)).sub contDiff_const)))

lemma angular_inertia_derivatives {ι : Type*} [Fintype ι] (m : ι → ℝ)
    (X predicted : ι → Space) (a : ℝ) (q₀ : RotationQuaternion) (ω : Space) :
    let q := rigidOrientation a q₀
    let I := rotationalInertia m X predicted
    DifferentiableAt ℝ (I ∘ q) ω ∧
    DifferentiableAt ℝ (fderiv ℝ (I ∘ q)) ω ∧
    fderiv ℝ (I ∘ q) ω = (fderiv ℝ I (q ω)).comp (fderiv ℝ q ω) ∧
    ∀ u v, secondFDeriv (I ∘ q) ω u v =
      secondFDeriv I (q ω) (fderiv ℝ q ω u) (fderiv ℝ q ω v) +
      fderiv ℝ I (q ω) (secondFDeriv q ω u v) := by
  exact second_order_chain_rule _ _ ω
    (((rigidOrientation_contDiff a q₀).of_le (by norm_num : (2 : WithTop ℕ∞) ≤ ⊤)).contDiffAt)
    (((rotationalInertia_contDiff m X predicted).of_le
      (by norm_num : (2 : WithTop ℕ∞) ≤ ⊤)).contDiffAt)

def translationInertia (m : ℝ) (predicted c : Space) : ℝ :=
  m * halfSquaredNorm (c - predicted)

lemma translation_inertia_hasFDerivAt (m : ℝ) (predicted c : Space) :
    HasFDerivAt (translationInertia m predicted) (m • innerSL ℝ (c - predicted)) c := by
  have h := ((halfSquaredNorm_hasFDerivAt (c - predicted)).comp c
    ((hasFDerivAt_id c).sub_const predicted)).const_mul m
  convert h using 1 <;> ext u <;> simp [translationInertia]

lemma translation_inertia_derivatives (m : ℝ) (predicted c : Space) :
    HasFDerivAt (translationInertia m predicted) (m • innerSL ℝ (c - predicted)) c ∧
    HasFDerivAt (fderiv ℝ (translationInertia m predicted)) (m • innerSL ℝ) c := by
  refine ⟨translation_inertia_hasFDerivAt m predicted c, ?_⟩
  have heq : fderiv ℝ (translationInertia m predicted) =
      (fun y => m • innerSL ℝ (y - predicted)) :=
    funext (fun y => (translation_inertia_hasFDerivAt m predicted y).fderiv)
  rw [heq]
  have h := ((innerSL ℝ (E := Space)).hasFDerivAt.comp c
    ((hasFDerivAt_id c).sub_const predicted)).const_smul m
  convert! h using 1

/-- Every selected vertex is part of the same differentiated configuration;
the potential is allowed to couple all of them. -/
def rigidVertexMap {ι : Type*} (selected : ι → Bool) (X fixed : ι → Space)
    (c : Space) (a : ℝ) (q₀ : RotationQuaternion) (ω : Space) : ι → Space :=
  fun i => if selected i then c + rotate (rigidOrientation a q₀ ω) (X i) else fixed i

lemma rigidVertexMap_contDiff {ι : Type*} [Fintype ι]
    (selected : ι → Bool) (X fixed : ι → Space) (c : Space)
    (a : ℝ) (q₀ : RotationQuaternion) : ContDiff ℝ ⊤ (rigidVertexMap selected X fixed c a q₀) := by
  apply contDiff_pi.mpr
  intro i
  unfold rigidVertexMap
  split_ifs
  · exact contDiff_const.add ((rotation_contDiff (X i)).comp (rigidOrientation_contDiff a q₀))
  · exact contDiff_const

lemma rigid_potential_derivatives {ι : Type*} [Fintype ι]
    (selected : ι → Bool) (X fixed : ι → Space) (c : Space)
    (a : ℝ) (q₀ : RotationQuaternion) (ω : Space) (U : (ι → Space) → ℝ)
    (hU : ContDiffAt ℝ 2 U (rigidVertexMap selected X fixed c a q₀ ω)) :
    let x := rigidVertexMap selected X fixed c a q₀
    DifferentiableAt ℝ (U ∘ x) ω ∧
    DifferentiableAt ℝ (fderiv ℝ (U ∘ x)) ω ∧
    (∀ u, fderiv ℝ (U ∘ x) ω u = fderiv ℝ U (x ω) (fderiv ℝ x ω u)) ∧
    ∀ u v, secondFDeriv (U ∘ x) ω u v =
      secondFDeriv U (x ω) (fderiv ℝ x ω u) (fderiv ℝ x ω v) +
      fderiv ℝ U (x ω) (secondFDeriv x ω u v) := by
  dsimp only
  obtain ⟨h₁, h₂, hgrad, hhess⟩ := second_order_chain_rule _ U ω
    (((rigidVertexMap_contDiff selected X fixed c a q₀).of_le
      (by norm_num : (2 : WithTop ℕ∞) ≤ ⊤)).contDiffAt) hU
  exact ⟨h₁, h₂, fun u => congrArg (fun L => L u) hgrad, hhess⟩

def rigidTranslationMap {ι : Type*} (selected : ι → Bool) (X fixed : ι → Space)
    (q : RotationQuaternion) (c : Space) : ι → Space :=
  fun i => if selected i then c + rotate q (X i) else fixed i

def rigidTranslationJacobian {ι : Type*} [Fintype ι] (selected : ι → Bool) :
    Space →L[ℝ] (ι → Space) :=
  ContinuousLinearMap.pi (fun i => if selected i then ContinuousLinearMap.id ℝ Space else 0)

lemma rigidTranslationMap_hasFDerivAt {ι : Type*} [Fintype ι]
    (selected : ι → Bool) (X fixed : ι → Space) (q : RotationQuaternion) (c : Space) :
    HasFDerivAt (rigidTranslationMap selected X fixed q) (rigidTranslationJacobian selected) c := by
  unfold rigidTranslationMap rigidTranslationJacobian
  apply hasFDerivAt_pi.mpr
  intro i
  split_ifs
  · exact (hasFDerivAt_id c).add_const (rotate q (X i))
  · exact hasFDerivAt_const (fixed i) c

lemma rigid_translation_potential_derivatives {ι : Type*} [Fintype ι]
    (selected : ι → Bool) (X fixed : ι → Space) (q : RotationQuaternion) (c : Space)
    (U : (ι → Space) → ℝ) (hU : ContDiffAt ℝ 2 U (rigidTranslationMap selected X fixed q c)) :
    let x := rigidTranslationMap selected X fixed q
    let J := rigidTranslationJacobian selected
    DifferentiableAt ℝ (U ∘ x) c ∧
    DifferentiableAt ℝ (fderiv ℝ (U ∘ x)) c ∧
    (∀ u, fderiv ℝ (U ∘ x) c u = fderiv ℝ U (x c) (J u)) ∧
    ∀ u v, secondFDeriv (U ∘ x) c u v = secondFDeriv U (x c) (J u) (J v) := by
  dsimp only
  have hcont : ContDiff ℝ 2 (rigidTranslationMap selected X fixed q) := by
    apply contDiff_pi.mpr
    intro i
    unfold rigidTranslationMap
    split_ifs
    · exact contDiff_id.add contDiff_const
    · exact contDiff_const
  obtain ⟨h₁, h₂, hgrad, hhess⟩ := second_order_chain_rule _ U c hcont.contDiffAt hU
  have hJ : fderiv ℝ (rigidTranslationMap selected X fixed q) =
      (fun _ => rigidTranslationJacobian selected) :=
    funext (fun y => (rigidTranslationMap_hasFDerivAt selected X fixed q y).fderiv)
  have hH : secondFDeriv (rigidTranslationMap selected X fixed q) c = 0 := by
    rw [secondFDeriv, hJ]
    simp
  refine ⟨h₁, h₂, ?_, ?_⟩
  · intro u
    rw [hgrad, hJ]
    rfl
  · intro u v
    rw [hhess, hJ, hH]
    simp

lemma friction_pullback_psd {E F : Type*}
    [NormedAddCommGroup E] [NormedSpace ℝ E]
    [NormedAddCommGroup F] [NormedSpace ℝ F]
    (J : E →L[ℝ] F) (H : F →L[ℝ] F →L[ℝ] ℝ)
    (hH : ∀ v, 0 ≤ H v v) : ∀ u, 0 ≤ H (J u) (J u) :=
  fun u => hH (J u)

end ProofCheck
