module
public import Proofs.Rigid
public import Proofs.P22SphericalCapBounds

@[expose] public noncomputable section
namespace ProofCheck

open NormedSpace
open scoped RealInnerProductSpace

/-!
This Lean file checks the following lemma: Conservative rigid body blue boxes.

Statement checked: For unit anchor and current quaternions q0 and q, a center c in its
translation box and angularDistance(q0,q) <= theta imply c + rotate(q,X) belongs to the
spherical-cap blue box for every material offset X. The zero-offset, zero-angle and
unrestricted-angle cases are included.

Scope and assumptions: Rotation is actual native-quaternion conjugation in Euclidean
three-space. Its agreement with the stated quadratic rotation map is checked in
PropertyAudit.lean. The enclosure is derived from pose constraints, not supplied as a
premise.

Proof correspondence: Use quaternion conjugation to derive the Rodrigues lower bound on
the inner product of the anchor and rotated unit radial directions. P22 proves the stated
cap coordinate bounds using the angle-triangle/Cauchy–Schwarz geometry. Scale them by the
material offset norm and add the center-of-mass intervals. Handle zero offsets and
unrestricted angles explicitly. The needed conservative inequalities are checked; the
text’s separate extremizer-attainment discussion is not asserted.

Lean declaration: `ProofCheck.rigid_blue_box_conservative`.

Reference: Rigid Body Trust Regions / Spherical-Cap Bounding Boxes / `lem:rigid_blue_box`.
-/
theorem rigid_blue_box_conservative (c₀ c : Space) (q₀ q : RotationQuaternion)
    (X : Space) (r θ : ℝ) (h₀ : ‖q₀‖ = 1) (hq : ‖q‖ = 1)
    (hc : c ∈ comBox c₀ r) (hangle : angularDistance q₀ q ≤ θ) :
    c + rotate q X ∈ rigidBlueBox c₀ q₀ X r θ := by
  have hθ : 0 ≤ θ := le_trans (angularDistance_nonneg q₀ q) hangle
  by_cases hX : X = 0
  · subst X
    simpa [rigidBlueBox, rotate_zero, comBox] using hc
  have hn : ‖normalize X‖ = 1 := norm_normalize_eq_one_iff.mpr hX
  have hn₀ : ‖rotate q₀ (normalize X)‖ = 1 := by simp [rotate_norm, h₀, hn]
  have hnq : ‖rotate q (normalize X)‖ = 1 := by simp [rotate_norm, hq, hn]
  have hcap : θ < Real.pi → Real.cos θ ≤
      ⟪rotate q₀ (normalize X), rotate q (normalize X)⟫ := by
    intro hθπ
    have hm := Real.cos_le_cos_of_nonneg_of_le_pi
      (angularDistance_nonneg q₀ q) hθπ.le hangle
    exact le_trans hm (rotation_cap_inner q₀ q h₀ hq (normalize X) hn)
  have bounds := spherical_cap_coordinate_bounds
    (rotate q₀ (normalize X)) (rotate q (normalize X)) hn₀ hnq θ hθ hcap
  have hrot : rotate q X = ‖X‖ • rotate q (normalize X) := by
    rw [← rotate_smul, norm_smul_normalize]
  intro k
  have hlo := mul_le_mul_of_nonneg_left (bounds k).1 (norm_nonneg X)
  have hhi := mul_le_mul_of_nonneg_left (bounds k).2 (norm_nonneg X)
  have hck := hc k
  change c₀ k + ‖X‖ * capLower ((rotate q₀ (normalize X)) k) θ - r ≤
      c k + (rotate q X) k ∧
    c k + (rotate q X) k ≤ c₀ k + ‖X‖ * capUpper ((rotate q₀ (normalize X)) k) θ + r
  rw [hrot]
  change c₀ k + ‖X‖ * capLower ((rotate q₀ (normalize X)) k) θ - r ≤
      c k + ‖X‖ * (rotate q (normalize X)) k ∧
    c k + ‖X‖ * (rotate q (normalize X)) k ≤
      c₀ k + ‖X‖ * capUpper ((rotate q₀ (normalize X)) k) θ + r
  constructor <;> linarith [hck.1, hck.2]

#print axioms rigid_blue_box_conservative
end ProofCheck
