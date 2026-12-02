module
public import Proofs.P13BarycentricContainment
public import Proofs.P19DistanceContinuity
public import Mathlib.LinearAlgebra.CrossProduct

@[expose] public noncomputable section
namespace ProofCheck

open Set Matrix
open scoped RealInnerProductSpace

abbrev ContactConfiguration := Fin 4 → Space

def vertexRegion (x : Space) : Region := primitiveRegion (fun _ : Fin 1 => x)
def triangleRegion (a b c : Space) : Region := primitiveRegion ![a, b, c]
def edgeRegion (a b : Space) : Region := primitiveRegion ![a, b]

def crossSpace (u v : Space) : Space := WithLp.toLp 2 (u.ofLp ⨯₃ v.ofLp)

lemma crossSpace_left_orthogonal (u v : Space) : ⟪crossSpace u v, u⟫ = 0 := by
  simp [crossSpace, cross_apply, PiLp.inner_apply, Fin.sum_univ_three]
  ring

lemma crossSpace_right_orthogonal (u v : Space) : ⟪crossSpace u v, v⟫ = 0 := by
  simp [crossSpace, cross_apply, PiLp.inner_apply, Fin.sum_univ_three]
  ring

lemma triangle_in_supporting_plane (a b c n : Space)
    (hb : ⟪n, b - a⟫ = 0) (hc : ⟪n, c - a⟫ = 0)
    (y : Space) (hy : y ∈ (triangleRegion a b c).points) : ⟪n, y - a⟫ = 0 := by
  obtain ⟨w, _, hsum, heq⟩ := (barycentric_containment ![a, b, c] y).mp hy
  have hv : ∀ i : Fin 3, ⟪n, (![a, b, c] : Fin 3 → Space) i⟫ = ⟪n, a⟫ := by
    intro i
    fin_cases i
    · rfl
    · simp only [inner_sub_right] at hb
      simpa using (sub_eq_zero.mp hb)
    · simp only [inner_sub_right] at hc
      simpa using (sub_eq_zero.mp hc)
  rw [inner_sub_right, ← heq, inner_sum]
  simp_rw [real_inner_smul_right, hv]
  rw [← Finset.sum_mul, hsum, one_mul, sub_self]

lemma edge_point_parameter (a b y : Space) (hy : y ∈ (edgeRegion a b).points) :
    ∃ s ∈ Icc (0 : ℝ) 1, y = a + s • (b - a) := by
  obtain ⟨w, hw, hsum, heq⟩ := (barycentric_containment ![a, b] y).mp hy
  have hsum' : w 0 + w 1 = 1 := by simpa [Fin.sum_univ_two] using hsum
  have heq' : w 0 • a + w 1 • b = y := by simpa [Fin.sum_univ_two] using heq
  refine ⟨w 1, ⟨hw 1, by linarith [hw 0]⟩, ?_⟩
  have hw0 : w 0 = 1 - w 1 := by linarith
  rw [← heq', hw0]
  module

def vertexTriangleDistance (z : ContactConfiguration) : ℝ :=
  distance (vertexRegion (z 0)) (triangleRegion (z 1) (z 2) (z 3))

def edgeEdgeDistance (z : ContactConfiguration) : ℝ :=
  distance (edgeRegion (z 0) (z 1)) (edgeRegion (z 2) (z 3))

def vertexTriangleBound (z : ContactConfiguration) (n : Space) : ℝ :=
  |⟪n, z 0 - z 1⟫| / ‖n‖

def edgeEdgeNormal (z : ContactConfiguration) : Space := crossSpace (z 1 - z 0) (z 3 - z 2)

def edgeEdgeBound (z : ContactConfiguration) : ℝ :=
  |⟪edgeEdgeNormal z, z 2 - z 0⟫| / ‖edgeEdgeNormal z‖

lemma vertex_triangle_bound_le (z : ContactConfiguration) (n : Space) (hn : n ≠ 0)
    (hb : ⟪n, z 2 - z 1⟫ = 0) (hc : ⟪n, z 3 - z 1⟫ = 0) :
    vertexTriangleBound z n ≤ vertexTriangleDistance z := by
  apply le_distance
  intro x hx y hy
  have hpoint : x = z 0 := by simpa [vertexRegion, primitiveRegion] using hx
  subst x
  have hplane := triangle_in_supporting_plane (z 1) (z 2) (z 3) n hb hc y hy
  have hproj : ⟪n, z 0 - y⟫ = ⟪n, z 0 - z 1⟫ := by
    simp only [inner_sub_right] at hplane ⊢
    linarith
  have hcs := abs_real_inner_le_norm n (z 0 - y)
  rw [hproj] at hcs
  apply (div_le_iff₀ (norm_pos_iff.mpr hn)).2
  nlinarith

lemma edge_edge_bound_le (z : ContactConfiguration) (hn : edgeEdgeNormal z ≠ 0) :
    edgeEdgeBound z ≤ edgeEdgeDistance z := by
  apply le_distance
  intro x hx y hy
  obtain ⟨s, _, hxs⟩ := edge_point_parameter (z 0) (z 1) x hx
  obtain ⟨t, _, hyt⟩ := edge_point_parameter (z 2) (z 3) y hy
  have ho1 : ⟪edgeEdgeNormal z, z 1 - z 0⟫ = 0 := crossSpace_left_orthogonal _ _
  have ho2 : ⟪edgeEdgeNormal z, z 3 - z 2⟫ = 0 := crossSpace_right_orthogonal _ _
  have hproj : ⟪edgeEdgeNormal z, y - x⟫ = ⟪edgeEdgeNormal z, z 2 - z 0⟫ := by
    rw [hxs, hyt]
    simp only [inner_sub_right, inner_add_right, real_inner_smul_right, ho1, ho2]
    ring
  have hcs := abs_real_inner_le_norm (edgeEdgeNormal z) (y - x)
  rw [hproj, norm_sub_rev y x] at hcs
  apply (div_le_iff₀ (norm_pos_iff.mpr hn)).2
  nlinarith

lemma continuous_vertexTriangleDistance : Continuous vertexTriangleDistance := by
  have hv : Continuous (fun z : ContactConfiguration => (fun _ : Fin 1 => z 0)) :=
    continuous_pi (fun _ => continuous_apply 0)
  have ht : Continuous (fun z : ContactConfiguration => (![z 1, z 2, z 3] : Fin 3 → Space)) := by
    apply continuous_pi
    intro i
    fin_cases i <;> fun_prop
  change Continuous (fun z : ContactConfiguration =>
    distance (primitiveRegion (fun _ : Fin 1 => z 0)) (primitiveRegion ![z 1, z 2, z 3]))
  exact (primitive_distance_continuous (n := 0) (m := 2)).comp (hv.prodMk ht)

lemma continuous_edgeEdgeDistance : Continuous edgeEdgeDistance := by
  have he : Continuous (fun z : ContactConfiguration => (![z 0, z 1] : Fin 2 → Space)) := by
    apply continuous_pi
    intro i
    fin_cases i <;> fun_prop
  have hf : Continuous (fun z : ContactConfiguration => (![z 2, z 3] : Fin 2 → Space)) := by
    apply continuous_pi
    intro i
    fin_cases i <;> fun_prop
  change Continuous (fun z : ContactConfiguration =>
    distance (primitiveRegion ![z 0, z 1]) (primitiveRegion ![z 2, z 3]))
  exact (primitive_distance_continuous (n := 1) (m := 1)).comp (he.prodMk hf)

end ProofCheck
