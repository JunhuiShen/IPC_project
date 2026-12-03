module
public import Proofs.Rigid
public import Proofs.RotationalRoots
public import Mathlib.Analysis.InnerProductSpace.Basic

@[expose] public noncomputable section
namespace ProofCheck
open scoped RealInnerProductSpace

def circularPoint (parallel perpendicular tangent : Space) (Θ s : ℝ) : Space :=
  parallel + Real.cos (s * Θ) • perpendicular + Real.sin (s * Θ) • tangent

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
