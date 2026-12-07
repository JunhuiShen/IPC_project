module
public import Proofs.Rigid
public import Proofs.Algebra
public import Proofs.RotationalRoots
public import Mathlib.Analysis.InnerProductSpace.Basic

@[expose] public noncomputable section
namespace ProofCheck
open scoped RealInnerProductSpace

def circularPoint (parallel perpendicular tangent : Space) (Θ s : ℝ) : Space :=
  parallel + Real.cos (s * Θ) • perpendicular + Real.sin (s * Θ) • tangent

def axialHeight (axis x : Space) : ℝ := ⟪axis, x⟫

def radialPart (axis x : Space) : Space := x - axialHeight axis x • axis

def axisCross (axis x : Space) : Space :=
  WithLp.toLp 2 (cross3 axis.ofLp x.ofLp)

@[simp] lemma axisCross_zero (axis : Space) : axisCross axis 0 = 0 := by
  ext i
  fin_cases i <;> simp [axisCross, cross3]

/-- The exact rotational CCD path in coordinates relative to the center of mass. -/
def rotateAboutAxis (axis : Space) (θ : ℝ) (x : Space) : Space :=
  rotate (quaternionArc 1 axis θ 1) x

lemma rotateAboutAxis_zero_angle (axis x : Space) : rotateAboutAxis axis 0 x = x := by
  apply pure_injective
  simp [rotateAboutAxis, quaternionArc, pure_rotate]

lemma rotateAboutAxis_inverse (axis x : Space) (ha : ‖axis‖ = 1) (θ : ℝ) :
    rotateAboutAxis (-axis) θ (rotateAboutAxis axis θ x) = x := by
  have h : quaternionArc 1 (-axis) θ 1 = star (quaternionArc 1 axis θ 1) := by
    ext <;> simp [quaternionArc, pureVector]
  have hn : ‖quaternionArc 1 axis θ 1‖ = 1 := quaternionArc_unit 1 axis (by simp) ha θ 1
  rw [rotateAboutAxis, h, rotateAboutAxis, ← rotate_mul, Quaternion.star_mul_self, unit_normSq _ hn]
  apply pure_injective
  simp [pure_rotate]

lemma rotate_quaternion_arc (q : RotationQuaternion) (axis x : Space) (Θ s : ℝ) :
    rotate (quaternionArc q axis Θ s) x = rotateAboutAxis axis (s * Θ) (rotate q x) := by
  rw [rotateAboutAxis, ← rotate_mul]
  congr 1
  simp [quaternionArc, add_mul]

lemma rotateAboutAxis_eq_circular (axis x : Space) (ha : ‖axis‖ = 1) (Θ s : ℝ) :
    rotateAboutAxis axis (s * Θ) x = circularPoint (axialHeight axis x • axis)
      (radialPart axis x) (axisCross axis (radialPart axis x)) Θ s := by
  have haa : axis 0 ^ 2 + axis 1 ^ 2 + axis 2 ^ 2 = 1 := by
    have h : ‖axis‖ ^ 2 = 1 := by rw [ha, one_pow]
    simpa only [EuclideanSpace.real_norm_sq_eq, Fin.sum_univ_three] using h
  have hθ : 2 * (s * Θ / 2) = s * Θ := by ring
  have hcos : Real.cos (s * Θ) =
      Real.cos (s * Θ / 2) ^ 2 - Real.sin (s * Θ / 2) ^ 2 := by
    simpa only [hθ] using Real.cos_two_mul' (s * Θ / 2)
  have hsin : Real.sin (s * Θ) =
      2 * Real.sin (s * Θ / 2) * Real.cos (s * Θ / 2) := by
    simpa only [hθ] using Real.sin_two_mul (s * Θ / 2)
  have hunit := Real.cos_sq_add_sin_sq (s * Θ / 2)
  ext i
  fin_cases i <;>
    simp [rotateAboutAxis, quaternionArc, rotate, vectorPart, pureVector, circularPoint,
      radialPart, axialHeight, axisCross, cross3, PiLp.inner_apply, Fin.sum_univ_three,
      hcos, hsin]
  · linear_combination -Real.sin (s * Θ / 2) ^ 2 * x 0 * haa +
      axis 0 * (axis 0 * x 0 + axis 1 * x 1 + axis 2 * x 2) * hunit
  · linear_combination -Real.sin (s * Θ / 2) ^ 2 * x 1 * haa +
      axis 1 * (axis 0 * x 0 + axis 1 * x 1 + axis 2 * x 2) * hunit
  · linear_combination -Real.sin (s * Θ / 2) ^ 2 * x 2 * haa +
      axis 2 * (axis 0 * x 0 + axis 1 * x 1 + axis 2 * x 2) * hunit

lemma axialHeight_radialPart (axis x : Space) (ha : ‖axis‖ = 1) :
    axialHeight axis (radialPart axis x) = 0 := by
  simp [axialHeight, radialPart, inner_sub_right, real_inner_smul_right, ha]

lemma axisCross_inner_left (axis x : Space) : ⟪axis, axisCross axis x⟫ = 0 := by
  simp [axisCross, cross3, PiLp.inner_apply, Fin.sum_univ_three]
  ring

lemma axisCross_inner_right (axis x : Space) : ⟪x, axisCross axis x⟫ = 0 := by
  simp [axisCross, cross3, PiLp.inner_apply, Fin.sum_univ_three]
  ring

lemma axisCross_norm_sq (a r : Space) :
    ‖axisCross a r‖ ^ 2 = ‖a‖ ^ 2 * ‖r‖ ^ 2 - ⟪a, r⟫ ^ 2 := by
  simp [axisCross, cross3, EuclideanSpace.real_norm_sq_eq, PiLp.inner_apply, Fin.sum_univ_three]
  ring

/-- Decompose a vector in the plane perpendicular to the unit axis, scaled by `‖r‖²`. -/
lemma perpendicular_plane_decomposition (a r w : Space) (ha : ‖a‖ = 1)
    (hr : ⟪a, r⟫ = 0) (hw : ⟪a, w⟫ = 0) :
    ⟪r, w⟫ • r + ⟪axisCross a r, w⟫ • axisCross a r = ‖r‖ ^ 2 • w := by
  have h : (⟪a, a⟫ * ⟪r, w⟫ - ⟪a, r⟫ * ⟪a, w⟫) • r +
      (⟪r, r⟫ * ⟪a, w⟫ - ⟪a, r⟫ * ⟪r, w⟫) • a +
      ⟪axisCross a r, w⟫ • axisCross a r =
      (⟪a, a⟫ * ⟪r, r⟫ - ⟪a, r⟫ ^ 2) • w := by
    ext i
    fin_cases i <;> simp [axisCross, cross3, EuclideanSpace.real_norm_sq_eq,
      PiLp.inner_apply, Fin.sum_univ_three] <;> ring
  simpa [ha, hr, hw] using h

lemma rotateAboutAxis_axialHeight (axis x : Space) (ha : ‖axis‖ = 1) (θ : ℝ) :
    axialHeight axis (rotateAboutAxis axis θ x) = axialHeight axis x := by
  have h := rotateAboutAxis_eq_circular axis x ha θ 1
  rw [one_mul] at h
  rw [h, circularPoint]
  simp [axialHeight, inner_add_right, real_inner_smul_right, ha, axisCross_inner_left,
    show ⟪axis, radialPart axis x⟫ = 0 from axialHeight_radialPart axis x ha]

lemma rotateAboutAxis_norm (axis x : Space) (ha : ‖axis‖ = 1) (θ : ℝ) :
    ‖rotateAboutAxis axis θ x‖ = ‖x‖ := by
  simp [rotateAboutAxis, rotate_norm, quaternionArc_unit 1 axis (by simp) ha]

lemma radialPart_norm_sq (axis x : Space) (ha : ‖axis‖ = 1) :
    ‖radialPart axis x‖ ^ 2 = ‖x‖ ^ 2 - axialHeight axis x ^ 2 := by
  rw [radialPart, norm_sub_sq_real, norm_smul, ha, mul_one, Real.norm_eq_abs, sq_abs]
  simp [axialHeight, real_inner_smul_right, real_inner_comm x axis]
  ring

lemma rotateAboutAxis_radius_sq (axis x : Space) (ha : ‖axis‖ = 1) (θ : ℝ) :
    ‖radialPart axis (rotateAboutAxis axis θ x)‖ ^ 2 = ‖radialPart axis x‖ ^ 2 := by
  rw [radialPart_norm_sq axis _ ha, radialPart_norm_sq axis _ ha,
    rotateAboutAxis_norm axis x ha, rotateAboutAxis_axialHeight axis x ha]

lemma circular_plane_equation (parallel perpendicular tangent origin normal : Space)
    (Θ s : ℝ) :
    ⟪normal, circularPoint parallel perpendicular tangent Θ s - origin⟫ =
      rotationEquation ⟪normal, perpendicular⟫ ⟪normal, tangent⟫
        ⟪normal, parallel - origin⟫ Θ s := by
  simp only [circularPoint, rotationEquation, inner_sub_right, inner_add_right,
    real_inner_smul_right]
  ring

lemma axial_parameter (h₀ h₁ h₂ en u t : ℝ) (hdh : h₁ - h₀ ≠ 0) :
    h₀ + t * (h₁ - h₀) = h₂ + u * en ↔ t = (h₂ + u * en - h₀) / (h₁ - h₀) := by
  rw [eq_div_iff hdh]
  constructor <;> intro h <;> linarith

lemma radial_quadratic (p v q e : Space) (u : ℝ) :
    ‖q + u • e‖^2 - ‖p + u • v‖^2 =
      (‖e‖^2 - ‖v‖^2) * u^2 + 2 * (⟪q, e⟫ - ⟪p, v⟫) * u +
        (‖q‖^2 - ‖p‖^2) := by
  simp only [norm_add_sq_real, real_inner_smul_right, norm_smul, Real.norm_eq_abs,
    mul_pow, sq_abs]
  ring

lemma axial_radial_reduction (p d q e : Space) (h₀ h₁ h₂ en u : ℝ)
    (hdh : h₁ - h₀ ≠ 0) :
    let p' := p + ((h₂ - h₀) / (h₁ - h₀)) • d
    let v := (en / (h₁ - h₀)) • d
    ‖q + u • e‖^2 = ‖p + ((h₂ + u*en - h₀) / (h₁ - h₀)) • d‖^2 ↔
      (‖e‖^2 - ‖v‖^2) * u^2 + 2 * (⟪q, e⟫ - ⟪p', v⟫) * u +
        (‖q‖^2 - ‖p'‖^2) = 0 := by
  dsimp only
  have hvec : p + ((h₂ + u*en - h₀) / (h₁ - h₀)) • d =
      (p + ((h₂ - h₀) / (h₁ - h₀)) • d) + u • ((en / (h₁ - h₀)) • d) := by
    rw [smul_smul, add_assoc, ← add_smul]
    congr 2
    field_simp
    ring
  rw [hvec, ← sub_eq_zero, radial_quadratic]

end ProofCheck
