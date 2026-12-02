module
public import Proofs.SphericalCaps
public import Mathlib.Analysis.Quaternion

@[expose] public noncomputable section
namespace ProofCheck

open scoped RealInnerProductSpace
open NormedSpace
abbrev RotationQuaternion := Quaternion ℝ

def pureVector (x : Space) : RotationQuaternion := ⟨0, x 0, x 1, x 2⟩

def vectorPart (q : RotationQuaternion) : Space :=
  WithLp.toLp 2 ![q.imI, q.imJ, q.imK]

lemma vectorPart_pure (x : Space) : vectorPart (pureVector x) = x := by
  ext i
  fin_cases i <;> simp [vectorPart, pureVector]

lemma pure_injective : Function.Injective pureVector := by
  intro x y h
  have h' := congrArg vectorPart h
  simpa only [vectorPart_pure] using h'

lemma pure_vectorPart (q : RotationQuaternion) (hq : q.re = 0) :
    pureVector (vectorPart q) = q := by
  ext <;> simp [pureVector, vectorPart, hq]

lemma pure_inner (x y : Space) : ⟪pureVector x, pureVector y⟫ = ⟪x, y⟫ := by
  simp [pureVector, Quaternion.inner_def, PiLp.inner_apply, Fin.sum_univ_three]
  ring

lemma norm_pure (x : Space) : ‖pureVector x‖ = ‖x‖ := by
  rw [norm_eq_sqrt_real_inner, norm_eq_sqrt_real_inner, pure_inner]

lemma pure_smul (r : ℝ) (x : Space) : pureVector (r • x) = r • pureVector x := by
  ext <;> simp [pureVector]

def rotate (q : RotationQuaternion) (x : Space) : Space :=
  vectorPart (q * pureVector x * star q)

lemma conjugate_pure_re (q : RotationQuaternion) (x : Space) :
    (q * pureVector x * star q).re = 0 := by
  simp [pureVector]
  ring

lemma pure_rotate (q : RotationQuaternion) (x : Space) :
    pureVector (rotate q x) = q * pureVector x * star q :=
  pure_vectorPart _ (conjugate_pure_re q x)

lemma rotate_norm (q : RotationQuaternion) (x : Space) :
    ‖rotate q x‖ = ‖q‖^2 * ‖x‖ := by
  rw [← norm_pure (rotate q x), pure_rotate, norm_mul, norm_mul,
    Quaternion.norm_star, norm_pure]
  ring

lemma rotate_smul (q : RotationQuaternion) (r : ℝ) (x : Space) :
    rotate q (r • x) = r • rotate q x := by
  apply pure_injective
  simp [pure_rotate, pure_smul]

lemma rotate_zero (q : RotationQuaternion) : rotate q 0 = 0 := by
  simp [rotate, vectorPart, pureVector]

lemma rotate_mul (q p : RotationQuaternion) (x : Space) :
    rotate (q * p) x = rotate q (rotate p x) := by
  apply pure_injective
  simp only [pure_rotate, star_mul]
  simp only [mul_assoc]

lemma unit_normSq (q : RotationQuaternion) (hq : ‖q‖ = 1) :
    Quaternion.normSq q = 1 := by
  rw [Quaternion.normSq_eq_norm_mul_self, hq]
  norm_num

lemma conjugation_inner_lower (q z : RotationQuaternion) (hq : ‖q‖ = 1)
    (hz : ‖z‖ = 1) (hpure : z.re = 0) :
    2 * q.re^2 - 1 ≤ ⟪z, q * z * star q⟫ := by
  have hid : ⟪z, q * z * star q⟫ =
      (2 * q.re^2 - Quaternion.normSq q) * Quaternion.normSq z + 2 * ⟪q, z⟫^2 := by
    simp [Quaternion.inner_def, Quaternion.normSq_def', hpure]
    ring
  rw [unit_normSq q hq, unit_normSq z hz] at hid
  nlinarith [sq_nonneg ⟪q, z⟫]

def angularDistance (q₀ q : RotationQuaternion) : ℝ :=
  2 * Real.arccos |⟪q₀, q⟫|

lemma angularDistance_nonneg (q₀ q : RotationQuaternion) : 0 ≤ angularDistance q₀ q := by
  exact mul_nonneg (by norm_num) (Real.arccos_nonneg _)

lemma angularDistance_le_pi (q₀ q : RotationQuaternion) : angularDistance q₀ q ≤ Real.pi := by
  have h := Real.arccos_le_pi_div_two.mpr (abs_nonneg ⟪q₀, q⟫)
  unfold angularDistance
  linarith

lemma angularDistance_le_iff (q₀ q : RotationQuaternion) (h₀ : ‖q₀‖ = 1)
    (hq : ‖q‖ = 1) (θ : ℝ) (hθ : 0 ≤ θ) (hθπ : θ ≤ Real.pi) :
    angularDistance q₀ q ≤ θ ↔ Real.cos (θ / 2) ≤ |⟪q₀, q⟫| := by
  have hd : |⟪q₀, q⟫| ≤ 1 := by simpa [h₀, hq] using abs_real_inner_le_norm q₀ q
  have ha : -1 ≤ |⟪q₀, q⟫| := by linarith [abs_nonneg ⟪q₀, q⟫]
  constructor
  · intro h
    have hm := Real.cos_le_cos_of_nonneg_of_le_pi (Real.arccos_nonneg |⟪q₀, q⟫|)
      (show θ / 2 ≤ Real.pi by linarith [Real.pi_pos])
      (show Real.arccos |⟪q₀, q⟫| ≤ θ / 2 by unfold angularDistance at h; linarith)
    simpa only [Real.cos_arccos ha hd] using hm
  · intro h
    have hm := Real.arccos_le_arccos h
    rw [Real.arccos_cos (by linarith : 0 ≤ θ / 2)
      (by linarith [Real.pi_pos] : θ / 2 ≤ Real.pi)] at hm
    unfold angularDistance
    linarith

/-- Quaternion conjugation gives the Rodrigues lower bound without assuming
that a vertex already belongs to its spherical cap. -/
lemma rotation_cap_inner (q₀ q : RotationQuaternion) (h₀ : ‖q₀‖ = 1)
    (hq : ‖q‖ = 1) (u : Space) (hu : ‖u‖ = 1) :
    Real.cos (angularDistance q₀ q) ≤ ⟪rotate q₀ u, rotate q u⟫ := by
  let r := q * star q₀
  have hr : ‖r‖ = 1 := by simp [r, norm_mul, h₀, hq]
  have hmul : r * q₀ = q := by
    simp [r, mul_assoc, Quaternion.star_mul_self, unit_normSq q₀ h₀]
  have hrel : rotate r (rotate q₀ u) = rotate q u := by rw [← rotate_mul, hmul]
  have hn : ‖pureVector (rotate q₀ u)‖ = 1 := by simp [norm_pure, rotate_norm, h₀, hu]
  have hl := conjugation_inner_lower r (pureVector (rotate q₀ u)) hr hn rfl
  rw [← pure_rotate, pure_inner, hrel] at hl
  have hre : r.re = ⟪q₀, q⟫ := by
    change (q * star q₀).re = ⟪q₀, q⟫
    rw [← Quaternion.inner_def, real_inner_comm]
  have hd : |⟪q₀, q⟫| ≤ 1 := by simpa [h₀, hq] using abs_real_inner_le_norm q₀ q
  have hc : Real.cos (angularDistance q₀ q) = 2 * ⟪q₀, q⟫^2 - 1 := by
    unfold angularDistance
    rw [Real.cos_two_mul, Real.cos_arccos (by linarith [abs_nonneg ⟪q₀, q⟫]) hd, sq_abs]
  rw [hc]
  simpa only [hre] using hl

def rigidBlueBox (c₀ : Space) (q₀ : RotationQuaternion) (X : Space) (r θ : ℝ) : Set Space :=
  {x | ∀ k : Fin 3,
    c₀ k + ‖X‖ * capLower ((rotate q₀ (normalize X)) k) θ - r ≤ x k ∧
    x k ≤ c₀ k + ‖X‖ * capUpper ((rotate q₀ (normalize X)) k) θ + r}

def comBox (c₀ : Space) (r : ℝ) : Set Space :=
  {c | ∀ k : Fin 3, c₀ k - r ≤ c k ∧ c k ≤ c₀ k + r}

def quaternionArc (q : RotationQuaternion) (axis : Space) (Θ s : ℝ) : RotationQuaternion :=
  Real.cos (s * Θ / 2) • q + Real.sin (s * Θ / 2) • (pureVector axis * q)

lemma quaternion_tangent_orthogonal (q : RotationQuaternion) (axis : Space) :
    ⟪q, pureVector axis * q⟫ = 0 := by
  simp [Quaternion.inner_def, pureVector]
  ring

lemma quaternionArc_unit (q : RotationQuaternion) (axis : Space)
    (hq : ‖q‖ = 1) (ha : ‖axis‖ = 1) (Θ s : ℝ) :
    ‖quaternionArc q axis Θ s‖ = 1 := by
  have hv : ‖pureVector axis * q‖ = 1 := by simp [norm_mul, norm_pure, ha, hq]
  have hself : ⟪q, q⟫ = 1 := by rw [real_inner_self_eq_norm_sq, hq]; norm_num
  have hvself : ⟪pureVector axis * q, pureVector axis * q⟫ = 1 := by
    rw [real_inner_self_eq_norm_sq, hv]
    norm_num
  have horth := quaternion_tangent_orthogonal q axis
  have horth' : ⟪pureVector axis * q, q⟫ = 0 := by rwa [real_inner_comm]
  have hsq : ‖quaternionArc q axis Θ s‖^2 = 1 := by
    calc
      _ = ⟪quaternionArc q axis Θ s, quaternionArc q axis Θ s⟫ :=
        (real_inner_self_eq_norm_sq _).symm
      _ = Real.cos (s * Θ / 2)^2 + Real.sin (s * Θ / 2)^2 := by
        simp only [quaternionArc, inner_add_left, inner_add_right,
          real_inner_smul_left, real_inner_smul_right, hself, hvself, horth, horth']
        ring
      _ = 1 := Real.cos_sq_add_sin_sq _
  nlinarith [norm_nonneg (quaternionArc q axis Θ s)]

def alignedAnchor (q₀ q : RotationQuaternion) : RotationQuaternion :=
  if ⟪q₀, q⟫ < 0 then -q₀ else q₀

lemma alignedAnchor_norm (q₀ q : RotationQuaternion) : ‖alignedAnchor q₀ q‖ = ‖q₀‖ := by
  unfold alignedAnchor
  split_ifs <;> simp

lemma alignedAnchor_nonneg (q₀ q : RotationQuaternion) : 0 ≤ ⟪alignedAnchor q₀ q, q⟫ := by
  unfold alignedAnchor
  split_ifs with h
  · simp only [inner_neg_left]
    linarith
  · exact le_of_not_gt h

lemma alignedAnchor_abs_inner (q₀ q v : RotationQuaternion) :
    |⟪alignedAnchor q₀ q, v⟫| = |⟪q₀, v⟫| := by
  unfold alignedAnchor
  split_ifs <;> simp

end ProofCheck
