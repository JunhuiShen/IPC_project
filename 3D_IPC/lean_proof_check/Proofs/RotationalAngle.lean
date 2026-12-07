module
public import Proofs.RotationalGeometry
public import Mathlib.Analysis.SpecialFunctions.Complex.Circle

@[expose] public noncomputable section
namespace ProofCheck

open Set
open scoped RealInnerProductSpace

private lemma axisCross_norm_sq (a r : Space) :
    ‖axisCross a r‖ ^ 2 = ‖a‖ ^ 2 * ‖r‖ ^ 2 - ⟪a, r⟫ ^ 2 := by
  simp [axisCross, cross3, EuclideanSpace.real_norm_sq_eq, PiLp.inner_apply, Fin.sum_univ_three]
  ring

private lemma radial_basis (a r w : Space) (ha : ‖a‖ = 1)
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

def radialPhase (axis r w : Space) : ℂ :=
  ⟨⟪r, w⟫, ⟪axisCross axis r, w⟫⟩

/-- The forward `atan2` angle from one radial offset to another, in `[0, 2π)`. -/
def forwardAngle (axis r w : Space) : ℝ :=
  let φ := Complex.arg (radialPhase axis r w)
  if φ < 0 then φ + 2 * Real.pi else φ

lemma forwardAngle_mem (axis r w : Space) : forwardAngle axis r w ∈ Ico 0 (2 * Real.pi) := by
  have hlo := Complex.neg_pi_lt_arg (radialPhase axis r w)
  have hhi := Complex.arg_le_pi (radialPhase axis r w)
  dsimp only [forwardAngle]
  split_ifs <;> constructor <;> linarith [Real.pi_pos]

private lemma forwardAngle_components (a r w : Space) (ha : ‖a‖ = 1)
    (hr : ⟪a, r⟫ = 0) (hw : ⟪a, w⟫ = 0) (hrw : ‖r‖ ^ 2 = ‖w‖ ^ 2) (hne : r ≠ 0) :
    Real.cos (forwardAngle a r w) = ⟪r, w⟫ / ‖r‖ ^ 2 ∧
    Real.sin (forwardAngle a r w) = ⟪axisCross a r, w⟫ / ‖r‖ ^ 2 := by
  have h := congrArg (fun x : Space => ⟪x, w⟫) (radial_basis a r w ha hr hw)
  simp only [inner_add_left, real_inner_smul_left, real_inner_self_eq_norm_sq, ← hrw] at h
  have hsq : ‖radialPhase a r w‖ ^ 2 = (‖r‖ ^ 2) ^ 2 := by
    rw [Complex.sq_norm, Complex.normSq_apply]
    exact h.trans (by ring)
  have hn := (sq_eq_sq₀ (norm_nonneg _) (sq_nonneg ‖r‖)).mp hsq
  have hz : radialPhase a r w ≠ 0 := by
    apply norm_ne_zero_iff.mp
    rw [hn]
    exact pow_ne_zero _ (norm_ne_zero_iff.mpr hne)
  have hc := Complex.cos_arg hz
  have hs := Complex.sin_arg (radialPhase a r w)
  rw [hn] at hc hs
  change Real.cos (radialPhase a r w).arg = ⟪r, w⟫ / ‖r‖ ^ 2 at hc
  change Real.sin (radialPhase a r w).arg = ⟪axisCross a r, w⟫ / ‖r‖ ^ 2 at hs
  dsimp only [forwardAngle]
  split_ifs <;> simpa only [Real.cos_add_two_pi, Real.sin_add_two_pi] using And.intro hc hs

private lemma angle_eq_of_components {θ φ : ℝ} (hθ : θ ∈ Ico 0 (2 * Real.pi))
    (hφ : φ ∈ Ico 0 (2 * Real.pi)) (hc : Real.cos θ = Real.cos φ)
    (hs : Real.sin θ = Real.sin φ) : θ = φ := by
  have he : Circle.exp θ = Circle.exp φ := by
    apply Subtype.ext
    simp [Circle.coe_exp, Complex.exp_mul_I, ← Complex.ofReal_cos, ← Complex.ofReal_sin, hc, hs]
  obtain ⟨n, hn⟩ := Circle.exp_eq_exp.mp he
  rcases lt_trichotomy n 0 with hnneg | rfl | hnpos
  · have hnle : (n : ℝ) ≤ -1 := by exact_mod_cast (show n ≤ -1 by omega)
    nlinarith [hθ.1, hφ.2, Real.pi_pos]
  · simpa using hn
  · have hnge : 1 ≤ (n : ℝ) := by exact_mod_cast (show 1 ≤ n by omega)
    nlinarith [hθ.2, hφ.1, Real.pi_pos]

private lemma radial_angle_iff (a r w : Space) (ha : ‖a‖ = 1)
    (hr : ⟪a, r⟫ = 0) (hw : ⟪a, w⟫ = 0) (hrw : ‖r‖ ^ 2 = ‖w‖ ^ 2) (hne : r ≠ 0)
    {θ : ℝ} (hθ : θ ∈ Ico 0 (2 * Real.pi)) :
    Real.cos θ • r + Real.sin θ • axisCross a r = w ↔ θ = forwardAngle a r w := by
  have hn : ‖r‖ ^ 2 ≠ 0 := pow_ne_zero _ (norm_ne_zero_iff.mpr hne)
  have hcross : ‖axisCross a r‖ ^ 2 = ‖r‖ ^ 2 := by simp [axisCross_norm_sq, ha, hr]
  have horth := axisCross_inner_right a r
  have horth' : ⟪axisCross a r, r⟫ = 0 := by rwa [real_inner_comm]
  obtain ⟨hc, hs⟩ := forwardAngle_components a r w ha hr hw hrw hne
  constructor
  · intro he
    have hre := congrArg (fun x : Space => ⟪r, x⟫) he
    have him := congrArg (fun x : Space => ⟪axisCross a r, x⟫) he
    simp only [inner_add_right, real_inner_smul_right, horth, horth',
      real_inner_self_eq_norm_sq, hcross, mul_zero, add_zero, zero_add] at hre him
    apply angle_eq_of_components hθ (forwardAngle_mem a r w)
    · rw [hc, eq_div_iff hn]; exact hre
    · rw [hs, eq_div_iff hn]; exact him
  · intro he
    rw [he, hc, hs]
    have h := congrArg (fun x : Space => (‖r‖ ^ 2)⁻¹ • x) (radial_basis a r w ha hr hw)
    simpa only [smul_add, smul_smul, inv_mul_cancel₀ hn, mul_comm (‖r‖ ^ 2)⁻¹, one_smul,
      div_eq_mul_inv] using h

/-- A point meets its target exactly when height and radius agree and either it is
on the axis or the arc reaches the forward angle. The axis branch applies at time zero. -/
lemma rotateAboutAxis_eq_iff (axis p q : Space) (ha : ‖axis‖ = 1)
    {θ : ℝ} (hθ : θ ∈ Ico 0 (2 * Real.pi)) :
    rotateAboutAxis axis θ p = q ↔
      axialHeight axis p = axialHeight axis q ∧
      ‖radialPart axis p‖ ^ 2 = ‖radialPart axis q‖ ^ 2 ∧
      (radialPart axis p = 0 ∨ θ = forwardAngle axis (radialPart axis p) (radialPart axis q)) := by
  have hc := rotateAboutAxis_eq_circular axis p ha θ 1
  rw [one_mul] at hc
  have h (hh : axialHeight axis p = axialHeight axis q) :
      rotateAboutAxis axis θ p = q ↔ Real.cos θ • radialPart axis p +
        Real.sin θ • axisCross axis (radialPart axis p) = radialPart axis q := by
    rw [hc, circularPoint, one_mul, add_assoc, hh, ← eq_sub_iff_add_eq', eq_comm]
    exact eq_comm
  have hrad (hr : ‖radialPart axis p‖ ^ 2 = ‖radialPart axis q‖ ^ 2) :
      (Real.cos θ • radialPart axis p + Real.sin θ • axisCross axis (radialPart axis p) =
        radialPart axis q) ↔ (radialPart axis p = 0 ∨
          θ = forwardAngle axis (radialPart axis p) (radialPart axis q)) := by
    by_cases hz : radialPart axis p = 0
    · have hw : radialPart axis q = 0 := by
        apply norm_eq_zero.mp
        have hnorm : ‖radialPart axis q‖ ^ 2 = 0 := by simpa [hz] using hr.symm
        exact mul_self_eq_zero.mp (by simpa only [pow_two] using hnorm)
      have hx : axisCross axis 0 = 0 := by
        ext i
        fin_cases i <;> simp [axisCross, cross3]
      simp [hz, hw, hx]
    · simpa only [hz, false_or] using radial_angle_iff axis (radialPart axis p)
        (radialPart axis q) ha (axialHeight_radialPart axis p ha)
        (axialHeight_radialPart axis q ha) hr hz hθ
  constructor
  · intro he
    have hh := (rotateAboutAxis_axialHeight axis p ha θ).symm.trans (congrArg (axialHeight axis) he)
    have hr := (rotateAboutAxis_radius_sq axis p ha θ).symm.trans
      (congrArg (fun x => ‖radialPart axis x‖ ^ 2) he)
    exact ⟨hh, hr, (hrad hr).mp ((h hh).mp he)⟩
  · rintro ⟨hh, hr, hangle⟩
    exact (h hh).mpr ((hrad hr).mpr hangle)

end ProofCheck
