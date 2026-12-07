module
public import Proofs.RotationalContact

@[expose] public noncomputable section
namespace ProofCheck

open Set
open scoped Classical RealInnerProductSpace

/-!
This Lean file checks the following property: Planar point-segment rotational CCD.

Statement checked: For a point rotating about a unit axis through 0 <= Theta < 2*pi and a nonzero segment in the plane of the orbit, the line equation and closed segment parameter recover every contact. The query always certifies the whole arc or returns the first actual impact, including endpoints. A persistent line equation is stationary and is decided by membership at time zero.

Scope and assumptions: Coordinates are relative to the rotation center. The segment has endpoints p and p + e with e nonzero. Its direction is perpendicular to the axis and p has the same axial height as the initial point. This check concerns exact arithmetic for the point-segment subquery.

Lean declaration: `ProofCheck.planar_point_segment_ccd`.

Reference: Rigid Body Continuous Collision Detection / 2D point--segment rotational CCD / par:supp_planar_point_segment_ccd
-/

def planarSegmentNormal (axis e : Space) : Space := ‖e‖⁻¹ • axisCross axis e

def planarSegmentParameter (p e x : Space) : ℝ := ⟪e, x - p⟫ / ‖e‖ ^ 2

lemma planar_segment_normal_unit (axis e : Space) (ha : ‖axis‖ = 1) (he : e ≠ 0)
    (hae : ⟪axis, e⟫ = 0) : ‖planarSegmentNormal axis e‖ = 1 := by
  have hsq : ‖axisCross axis e‖ ^ 2 = ‖e‖ ^ 2 := by
    simp [axisCross_norm_sq, ha, hae]
  have hn := (sq_eq_sq₀ (norm_nonneg _) (norm_nonneg _)).mp hsq
  rw [planarSegmentNormal, norm_smul, hn, Real.norm_eq_abs, abs_inv, abs_of_nonneg (norm_nonneg _),
    inv_mul_cancel₀ (norm_ne_zero_iff.mpr he)]

lemma planar_segment_projection (axis x p e : Space) (ha : ‖axis‖ = 1) (he : e ≠ 0)
    (hae : ⟪axis, e⟫ = 0) (hheight : axialHeight axis x = axialHeight axis p) :
    x ∈ segment ℝ p (p + e) ↔
      ⟪planarSegmentNormal axis e, x - p⟫ = 0 ∧ planarSegmentParameter p e x ∈ Icc 0 1 := by
  rw [segment_eq_image', add_sub_cancel_left, Set.mem_image]
  have hn := norm_ne_zero_iff.mpr he
  have hn2 : ‖e‖ ^ 2 ≠ 0 := pow_ne_zero 2 hn
  constructor
  · rintro ⟨u, hu, rfl⟩
    have horth : ⟪axisCross axis e, e⟫ = 0 :=
      (real_inner_comm _ _).trans (axisCross_inner_right _ _)
    refine ⟨by simp [planarSegmentNormal, real_inner_smul_left, real_inner_smul_right, horth], ?_⟩
    simpa only [planarSegmentParameter, add_sub_cancel_left, real_inner_smul_right,
      real_inner_self_eq_norm_sq, mul_div_cancel_right₀ _ hn2] using hu
  · rintro ⟨hline, hu⟩
    have hz : ⟪axisCross axis e, x - p⟫ = 0 :=
      (mul_eq_zero.mp (by simpa only [planarSegmentNormal, real_inner_smul_left] using hline)).resolve_left
        (inv_ne_zero hn)
    have hplane : ⟪axis, x - p⟫ = 0 := by
      rw [inner_sub_right]
      exact sub_eq_zero.mpr hheight
    have hp : ⟪e, x - p⟫ • e = ‖e‖ ^ 2 • (x - p) := by
      simpa only [hz, zero_smul, add_zero] using
        perpendicular_plane_decomposition axis e (x - p) ha hae hplane
    have h := congrArg (fun w : Space => (‖e‖ ^ 2)⁻¹ • w) hp
    have hpoint : planarSegmentParameter p e x • e = x - p := by
      simpa only [planarSegmentParameter, smul_smul, inv_mul_cancel₀ hn2,
        mul_comm (‖e‖ ^ 2)⁻¹, one_smul, div_eq_mul_inv] using h
    exact ⟨_, hu, by rw [hpoint, add_comm p, sub_add_cancel]⟩

def planarSegmentLineEquation (axis x p e : Space) (Θ s : ℝ) : ℝ :=
  let n := planarSegmentNormal axis e
  rotationEquation ⟪n, radialPart axis x⟫ ⟪n, axisCross axis (radialPart axis x)⟫
    ⟪n, axialHeight axis x • axis - p⟫ Θ s

def planarSegmentLineRoots (axis x p e : Space) (Θ : ℝ) : Option (Finset ℝ) :=
  let n := planarSegmentNormal axis e
  rotationalRoots ⟪n, radialPart axis x⟫ ⟪n, axisCross axis (radialPart axis x)⟫
    ⟪n, axialHeight axis x • axis - p⟫ Θ

/-- Contact with the closed segment for the quaternion arc in center-relative coordinates. -/
def planarPointSegmentContact (axis x p e : Space) (Θ s : ℝ) : Prop :=
  rotateAboutAxis axis (s * Θ) x ∈ segment ℝ p (p + e)

lemma planar_segment_contact_iff (axis x p e : Space) (ha : ‖axis‖ = 1) (he : e ≠ 0)
    (hae : ⟪axis, e⟫ = 0) (hheight : axialHeight axis x = axialHeight axis p) (Θ s : ℝ) :
    planarPointSegmentContact axis x p e Θ s ↔ planarSegmentLineEquation axis x p e Θ s = 0 ∧
      planarSegmentParameter p e (rotateAboutAxis axis (s * Θ) x) ∈ Icc 0 1 := by
  have hh := (rotateAboutAxis_axialHeight axis x ha (s * Θ)).trans hheight
  have hl : ⟪planarSegmentNormal axis e, rotateAboutAxis axis (s * Θ) x - p⟫ =
      planarSegmentLineEquation axis x p e Θ s := by
    rw [rotateAboutAxis_eq_circular axis x ha, circular_plane_equation]
    rfl
  rw [planarPointSegmentContact, planar_segment_projection axis _ p e ha he hae hh, hl]

lemma planar_segment_persistent_is_stationary (axis x p e : Space) (ha : ‖axis‖ = 1)
    (he : e ≠ 0) (hae : ⟪axis, e⟫ = 0) (Θ : ℝ)
    (h : planarSegmentLineRoots axis x p e Θ = none) (s : ℝ) :
    rotateAboutAxis axis (s * Θ) x = x := by
  by_cases hz : Θ = 0
  · simp [hz, rotateAboutAxis_zero_angle]
  let n := planarSegmentNormal axis e
  let r := radialPart axis x
  have hM : arcMagnitude ⟪n, r⟫ ⟪n, axisCross axis r⟫ = 0 := by
    by_contra hm
    change rotationalRoots ⟪n, r⟫ ⟪n, axisCross axis r⟫ ⟪n, axialHeight axis x • axis - p⟫ Θ = none at h
    unfold rotationalRoots at h
    rw [ite_eq_right hz, ite_eq_right hm] at h
    split at h <;> contradiction
  have hcomplex : (⟨⟪n, r⟫, ⟪n, axisCross axis r⟫⟩ : ℂ) = 0 := norm_eq_zero.mp hM
  have hA : ⟪r, n⟫ = 0 := by
    rw [real_inner_comm]
    exact congrArg Complex.re hcomplex
  have hB : ⟪axisCross axis r, n⟫ = 0 := by
    rw [real_inner_comm]
    exact congrArg Complex.im hcomplex
  have hn : ⟪axis, n⟫ = 0 := by simp [n, planarSegmentNormal, real_inner_smul_right, axisCross_inner_left]
  have hb := perpendicular_plane_decomposition axis r n ha (axialHeight_radialPart axis x ha) hn
  simp only [hA, hB, zero_smul, add_zero] at hb
  have hne : n ≠ 0 := by
    apply norm_ne_zero_iff.mp
    change ‖planarSegmentNormal axis e‖ ≠ 0
    rw [planar_segment_normal_unit axis e ha he hae]
    exact one_ne_zero
  have hr2 := (smul_eq_zero.mp hb.symm).resolve_right hne
  have hr : radialPart axis x = 0 := norm_eq_zero.mp (by nlinarith)
  calc
    rotateAboutAxis axis (s * Θ) x = axialHeight axis x • axis := by
      simp [rotateAboutAxis_eq_circular axis x ha, circularPoint, hr]
    _ = x := (sub_eq_zero.mp hr).symm

def planarPointSegmentCCD (axis x p e : Space) (Θ : ℝ) : RotationalCCDResult :=
  match planarSegmentLineRoots axis x p e Θ with
  | none => if planarPointSegmentContact axis x p e Θ 0 then .impact 0 else .clear
  | some roots => firstRotationalCandidate (roots.filter (fun s => s ∈ Icc 0 1 ∧
      planarSegmentParameter p e (rotateAboutAxis axis (s * Θ) x) ∈ Icc 0 1))

theorem planar_point_segment_ccd (axis x p e : Space) (ha : ‖axis‖ = 1) (he : e ≠ 0)
    (hae : ⟪axis, e⟫ = 0) (hheight : axialHeight axis x = axialHeight axis p) (Θ : ℝ)
    (hΘ : 0 ≤ Θ) (hΘπ : Θ < 2 * Real.pi) :
    let result := planarPointSegmentCCD axis x p e Θ
    result ≠ .unresolved ∧ result.Valid (planarPointSegmentContact axis x p e Θ) := by
  dsimp only [planarPointSegmentCCD]
  cases hroots : planarSegmentLineRoots axis x p e Θ with
  | none =>
    have hstill (s : ℝ) : planarPointSegmentContact axis x p e Θ s ↔
        planarPointSegmentContact axis x p e Θ 0 := by
      unfold planarPointSegmentContact
      rw [planar_segment_persistent_is_stationary axis x p e ha he hae Θ hroots s,
        planar_segment_persistent_is_stationary axis x p e ha he hae Θ hroots 0]
    split_ifs with hstart
    · exact ⟨by simp, initial_impact_valid hstart⟩
    · exact ⟨by simp, fun s _ hhit => hstart ((hstill s).mp hhit)⟩
  | some roots =>
    refine ⟨firstRotationalCandidate_resolved _, firstRotationalCandidate_valid ?_⟩
    intro s
    have hscalar (hs : s ∈ Icc 0 1) : planarSegmentLineEquation axis x p e Θ s = 0 ↔ s ∈ roots := by
      let n := planarSegmentNormal axis e
      have h := rotational_roots_correct ⟪n, radialPart axis x⟫ ⟪n, axisCross axis (radialPart axis x)⟫
        ⟪n, axialHeight axis x • axis - p⟫ Θ hΘ hΘπ s hs
      change planarSegmentLineEquation axis x p e Θ s = 0 ↔
        (match planarSegmentLineRoots axis x p e Θ with | none => True | some candidates => s ∈ candidates) at h
      simpa only [hroots] using h
    rw [Finset.mem_filter, planar_segment_contact_iff axis x p e ha he hae hheight]
    exact ⟨fun ⟨hr, hs, hp⟩ => ⟨hs, (hscalar hs).mpr hr, hp⟩,
      fun ⟨hs, hr, hp⟩ => ⟨(hscalar hs).mp hr, hs, hp⟩⟩

#print axioms planar_point_segment_ccd
#print axioms planar_segment_normal_unit
#print axioms planar_segment_projection
#print axioms planar_segment_contact_iff
#print axioms planar_segment_persistent_is_stationary

end ProofCheck
