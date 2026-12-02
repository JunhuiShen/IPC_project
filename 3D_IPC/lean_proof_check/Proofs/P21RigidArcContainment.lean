module
public import Proofs.P20RigidBlueBox
public import Proofs.P25ArcFirstExit

@[expose] public noncomputable section
namespace ProofCheck

open scoped RealInnerProductSpace

def rigidArcClip (q₀ q : RotationQuaternion) (axis : Space) (θ Θ : ℝ) : ℝ :=
  if Real.pi ≤ θ then 1 else
    arcClip ⟪alignedAnchor q₀ q, q⟫ ⟪alignedAnchor q₀ q, pureVector axis * q⟫
      (Real.cos (θ / 2)) Θ

/-!
This Lean file checks the following lemma: Containment of the accepted rotational
trajectory.

Statement checked: Starting at an admissible unit quaternion q and a center c inside its
translation box, construct the stated quaternion arc from an explicit unit axis and
original nonnegative arc length Theta. The computed first-exit fraction lies in [0,1], and
every point of that entire prefix satisfies the angular constraint and puts every rigid
vertex in its blue box.

Scope and assumptions: Only the anchor sign is aligned; the moving quaternion and original
arc length are retained. Prefix containment covers further CCD truncation. An axis must be
supplied for a well-defined arc; deriving one from ambiguous antipodal endpoints is not
asserted.

Proof correspondence: Prove that the explicit quaternion arc remains unit length. Align
only the anchor sign and convert the angular constraint to an absolute dot-product
threshold. P25 proves the amplitude/phase first-exit prefix bound. Convert that bound back
to the original angular constraint and apply P20 at every point of the prefix. Zero motion
and unrestricted angular regions are included; shortening the prefix preserves the result.

Lean declaration: `ProofCheck.rigid_arc_containment`.

Reference: Rigid Body Trust Regions / Angular Trust Region Step Size Limitation /
`lem:rigid_arc_containment`.
-/
theorem rigid_arc_containment (c₀ c : Space) (q₀ q : RotationQuaternion)
    (axis : Space) (r θ Θ : ℝ) (h₀ : ‖q₀‖ = 1) (hq : ‖q‖ = 1)
    (ha : ‖axis‖ = 1) (hΘ : 0 ≤ Θ) (hc : c ∈ comBox c₀ r)
    (hangle : angularDistance q₀ q ≤ θ) :
    0 ≤ rigidArcClip q₀ q axis θ Θ ∧ rigidArcClip q₀ q axis θ Θ ≤ 1 ∧
      ∀ s ∈ Set.Icc (0 : ℝ) (rigidArcClip q₀ q axis θ Θ),
        angularDistance q₀ (quaternionArc q axis Θ s) ≤ θ ∧
          ∀ X : Space, c + rotate (quaternionArc q axis Θ s) X ∈ rigidBlueBox c₀ q₀ X r θ := by
  have hθ : 0 ≤ θ := le_trans (angularDistance_nonneg q₀ q) hangle
  by_cases hlarge : Real.pi ≤ θ
  · have hclip : rigidArcClip q₀ q axis θ Θ = 1 := by simp [rigidArcClip, hlarge]
    refine ⟨by rw [hclip]; norm_num, by rw [hclip], ?_⟩
    intro s _
    have hn := quaternionArc_unit q axis hq ha Θ s
    have hang := le_trans (angularDistance_le_pi q₀ (quaternionArc q axis Θ s)) hlarge
    exact ⟨hang, fun X => rigid_blue_box_conservative c₀ c q₀
      (quaternionArc q axis Θ s) X r θ h₀ hn hc hang⟩
  · have hθπ : θ < Real.pi := lt_of_not_ge hlarge
    have hc₀ : 0 < Real.cos (θ / 2) := Real.cos_pos_of_mem_Ioo
      ⟨by linarith [Real.pi_pos], by linarith⟩
    have hA := (angularDistance_le_iff q₀ q h₀ hq θ hθ hθπ.le).mp hangle
    rw [← alignedAnchor_abs_inner q₀ q q, abs_of_nonneg (alignedAnchor_nonneg q₀ q)] at hA
    have hprefix := first_exit_arc_prefix
      ⟪alignedAnchor q₀ q, q⟫ ⟪alignedAnchor q₀ q, pureVector axis * q⟫
      (Real.cos (θ / 2)) Θ hc₀ hA hΘ
    have hclip : rigidArcClip q₀ q axis θ Θ =
        arcClip ⟪alignedAnchor q₀ q, q⟫ ⟪alignedAnchor q₀ q, pureVector axis * q⟫
          (Real.cos (θ / 2)) Θ := by simp [rigidArcClip, hlarge]
    refine ⟨by simpa only [hclip] using hprefix.1,
      by simpa only [hclip] using hprefix.2.1, ?_⟩
    intro s hs
    rw [hclip] at hs
    have hscalar := hprefix.2.2 s hs
    have hdot : Real.cos (θ / 2) ≤ ⟪alignedAnchor q₀ q, quaternionArc q axis Θ s⟫ := by
      simpa only [quaternionArc, inner_add_right, real_inner_smul_right, mul_comm] using hscalar
    have habs := le_trans hdot (le_abs_self ⟪alignedAnchor q₀ q, quaternionArc q axis Θ s⟫)
    rw [alignedAnchor_abs_inner] at habs
    have hn := quaternionArc_unit q axis hq ha Θ s
    have hang := (angularDistance_le_iff q₀ (quaternionArc q axis Θ s)
      h₀ hn θ hθ hθπ.le).mpr habs
    exact ⟨hang, fun X => rigid_blue_box_conservative c₀ c q₀
      (quaternionArc q axis Θ s) X r θ h₀ hn hc hang⟩

#print axioms rigid_arc_containment
end ProofCheck
