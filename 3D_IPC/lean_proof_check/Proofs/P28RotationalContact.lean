module
public import Proofs.RotationalContact

@[expose] public noncomputable section
namespace ProofCheck

open Set

/-!
This Lean file checks the following property: Exact rotational contact and safe prefixes.

Statement checked: On a fixed unit-axis arc with 0 <= Theta < 2*pi, the reference vertex-triangle and edge-edge queries certify separation on a clear result and exact earliest finite-primitive contact on an impact result. With positive initial distance and 0 < gamma < 1, every point in the accepted prefix has positive primitive distance. An unresolved result takes a zero step.

Scope and assumptions: The arc comes from quaternion rotation. The finite query branches use the plane or radial roots, primitive membership and the forward angle. Initial contact is reported at zero, including a zero-radius edge match. Inverting the motion handles a constant-height moving edge against a varying-height stationary edge. Persistent equations and coplanar edges can remain unresolved. The specialized fallback algorithms and floating-point implementation are outside this check.

Lean declaration: `ProofCheck.rotational_contact_and_safe_prefixes`.

Reference: Rigid Body Continuous Collision Detection / Rotational CCD / eq:supp_rotational_path, eq:supp_rotation_roots and eq:supp_rotation_radial.
-/

theorem rotational_contact_and_safe_prefixes (axis : Space) (ha : ‖axis‖ = 1)
    {Θ γ : ℝ} (hΘ : 0 ≤ Θ) (hΘπ : Θ < 2 * Real.pi) (hγ₀ : 0 < γ) (hγ₁ : γ < 1) :
    (∀ (x : Space) (triangle : Fin 3 → Space),
      let result := rotationalVertexTriangleCCD axis x triangle Θ
      result.Valid (rotationalVTContact axis x triangle Θ) ∧ result.step γ ∈ Icc 0 1 ∧
        (0 < rotationalVTDistance axis x triangle Θ 0 →
          ∀ s ∈ Icc 0 (result.step γ), 0 < rotationalVTDistance axis x triangle Θ s)) ∧
    (∀ p d q e : Space,
      let result := rotationalEdgeEdgeCCD axis p d q e Θ
      result.Valid (rotationalEEContact axis p d q e Θ) ∧ result.step γ ∈ Icc 0 1 ∧
        (0 < rotationalEEDistance axis p d q e Θ 0 →
          ∀ s ∈ Icc 0 (result.step γ), 0 < rotationalEEDistance axis p d q e Θ s)) := by
  constructor
  · intro x triangle
    have hv := rotational_vertex_triangle_correct axis x triangle ha hΘ hΘπ
    have hdist := rotational_vt_distance_pos axis x triangle Θ
    exact ⟨hv, rotational_step_mem hv hγ₀.le hγ₁.le,
      fun h0 s hs => (hdist s).mpr (rotational_step_safe hv ((hdist 0).mp h0) hγ₁ s hs)⟩
  · intro p d q e
    have hv := rotational_edge_edge_correct axis p d q e ha hΘ hΘπ
    have hdist := rotational_ee_distance_pos axis p d q e Θ
    exact ⟨hv, rotational_step_mem hv hγ₀.le hγ₁.le,
      fun h0 s hs => (hdist s).mpr (rotational_step_safe hv ((hdist 0).mp h0) hγ₁ s hs)⟩

#print axioms rotational_contact_and_safe_prefixes
#print axioms rotate_quaternion_arc
#print axioms rotateAboutAxis_eq_iff
#print axioms rotational_vt_contact_candidates
#print axioms rotational_ee_contact_candidates
#print axioms rotational_ee_inverse_iff
#print axioms rotational_vertex_triangle_finite
#print axioms rotational_edge_edge_finite

end ProofCheck
