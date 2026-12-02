module
public import Proofs.Geometry
public import Mathlib.Geometry.Euclidean.Angle.Unoriented.TriangleInequality

@[expose] public noncomputable section
namespace ProofCheck

open InnerProductGeometry
open scoped RealInnerProductSpace

def capUpper (a θ : ℝ) : ℝ :=
  if Real.pi ≤ θ then 1 else
    if Real.cos θ ≤ a then 1 else
      a * Real.cos θ + Real.sqrt (1 - a^2) * Real.sin θ

def capLower (a θ : ℝ) : ℝ :=
  if Real.pi ≤ θ then -1 else
    if Real.cos θ ≤ -a then -1 else
      a * Real.cos θ - Real.sqrt (1 - a^2) * Real.sin θ

lemma capLower_eq_neg_upper (a θ : ℝ) : capLower a θ = -capUpper (-a) θ := by
  unfold capLower capUpper
  split_ifs <;> first | rfl | (simp only [neg_sq]; ring)

/-- A projection bound for a unit spherical cap. The angle-triangle inequality
packages the same orthogonal-projection/Cauchy--Schwarz geometry as the supplied
proof, while giving a direct bound for every cap point. -/
lemma cap_projection_upper (e u₀ u : Space) (he : ‖e‖ = 1)
    (h₀ : ‖u₀‖ = 1) (hu : ‖u‖ = 1) (θ : ℝ) (hθ : 0 ≤ θ)
    (hcap : θ < Real.pi → Real.cos θ ≤ ⟪u₀, u⟫) :
    ⟪e, u⟫ ≤ capUpper ⟪e, u₀⟫ θ := by
  have hunit : ⟪e, u⟫ ≤ 1 := by
    simpa [he, hu] using real_inner_le_norm e u
  unfold capUpper
  split_ifs with hlarge hpole
  · exact hunit
  · exact hunit
  · have hθπ : θ ≤ Real.pi := (lt_of_not_ge hlarge).le
    have hc : Real.cos θ ≤ ⟪u₀, u⟫ := hcap (lt_of_not_ge hlarge)
    have hangle : angle u₀ u ≤ θ := by
      have h := Real.arccos_le_arccos hc
      simpa [angle, h₀, hu, Real.arccos_cos hθ hθπ] using h
    have hcos₀ : Real.cos (angle e u₀) = ⟪e, u₀⟫ := by
      simp [cos_angle, he, h₀]
    have hsin₀ : Real.sin (angle e u₀) = Real.sqrt (1 - ⟪e, u₀⟫^2) := by
      simp [angle, he, h₀, Real.sin_arccos]
    have hθa : θ < angle e u₀ := by
      by_contra h
      have hcos := Real.cos_le_cos_of_nonneg_of_le_pi
        (angle_nonneg e u₀) hθπ (le_of_not_gt h)
      rw [hcos₀] at hcos
      exact hpole hcos
    have htri := angle_le_angle_add_angle e u u₀
    rw [angle_comm u u₀] at htri
    have hsub : angle e u₀ - θ ≤ angle e u := by linarith
    have hmono := Real.cos_le_cos_of_nonneg_of_le_pi
      (show 0 ≤ angle e u₀ - θ by linarith) (angle_le_pi e u) hsub
    have hcos : Real.cos (angle e u) = ⟪e, u⟫ := by simp [cos_angle, he, hu]
    rw [hcos, Real.cos_sub, hcos₀, hsin₀] at hmono
    exact hmono

lemma cap_coordinate_bounds (u₀ u : Space) (h₀ : ‖u₀‖ = 1) (hu : ‖u‖ = 1)
    (θ : ℝ) (hθ : 0 ≤ θ)
    (hcap : θ < Real.pi → Real.cos θ ≤ ⟪u₀, u⟫) (k : Fin 3) :
    capLower (u₀ k) θ ≤ u k ∧ u k ≤ capUpper (u₀ k) θ := by
  let e : Space := EuclideanSpace.single k 1
  have he : ‖e‖ = 1 := by simp [e, EuclideanSpace.single, PiLp.norm_single]
  have he₀ : ⟪e, u₀⟫ = u₀ k := by simp [e, EuclideanSpace.inner_single_left]
  have heu : ⟪e, u⟫ = u k := by simp [e, EuclideanSpace.inner_single_left]
  have hi := cap_projection_upper e u₀ u he h₀ hu θ hθ hcap
  have lo := cap_projection_upper (-e) u₀ u (by simpa using he) h₀ hu θ hθ hcap
  rw [he₀, heu] at hi
  simp only [inner_neg_left, he₀, heu] at lo
  rw [capLower_eq_neg_upper]
  exact ⟨by linarith, hi⟩

end ProofCheck
