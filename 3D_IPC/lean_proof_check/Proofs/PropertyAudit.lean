module
public import Proofs.P01VertexTriangle
public import Proofs.P04EdgeParameters
public import Proofs.P07ColorUpdate
public import Proofs.P05StepFiltering
public import Proofs.P21RigidArcContainment
public import Mathlib.LinearAlgebra.CrossProduct

@[expose] public section
namespace ProofCheck.PropertyAudit

open Matrix

/-!
These checks supplement the review in PROPERTY_AUDIT.md. They connect the
coordinate definitions to standard geometry, exercise a nonzero CCD motion,
interpret the edge formulas as actual supporting-line equality, and exhibit
why independent path certificates require the coloring hypothesis.
-/

theorem coordinate_products_are_standard (a b : Vec3) :
    dot3 a b = a ⬝ᵥ b ∧ cross3 a b = a ⨯₃ b := by
  constructor
  · rw [Matrix.vec3_dotProduct]
    rfl
  · rfl

theorem triple_is_signed_volume_determinant (a b c : Vec3) :
    triple a b c = Matrix.det (Matrix.of ![a, b, c]) := by
  rw [Matrix.det_fin_three]
  dsimp [triple, dot3, cross3]
  ring

theorem singleton_distance_is_euclidean (a b : Space) :
    distance (primitiveRegion (fun _ : Fin 1 => a))
      (primitiveRegion (fun _ : Fin 1 => b)) = dist a b := by
  have hA : (primitiveRegion (fun _ : Fin 1 => a)).points = {a} := by
    simp [primitiveRegion]
  have hB : (primitiveRegion (fun _ : Fin 1 => b)).points = {b} := by
    simp [primitiveRegion]
  obtain ⟨x, hx, y, hy, hd⟩ := distance_attained
    (primitiveRegion (fun _ : Fin 1 => a)) (primitiveRegion (fun _ : Fin 1 => b))
  rw [hA] at hx
  rw [hB] at hy
  obtain rfl := Set.mem_singleton_iff.mp hx
  obtain rfl := Set.mem_singleton_iff.mp hy
  simpa only [dist_eq_norm] using hd

theorem nonzero_vertex_motion_is_affine (t : ℝ) :
    triple ![1, 0, 0] ![0, 1, 0] (![0, 0, 1] + t • ![0, 0, -1]) = 1 - t := by
  have h := (vertex_triangle_linear ![1, 0, 0] ![0, 1, 0] ![0, 0, 1]
    0 0 ![0, 0, -1] (Or.inl ⟨rfl, rfl⟩)).2.2 t
  convert h using 1 <;> dsimp [triple, dot3, cross3, linearCoeff] <;> ring

theorem edge_formula_meets_supporting_lines (A C e h : Vec3)
    (hplane : triple e h (C - A) = 0)
    (hden : dot3 (cross3 e h) (cross3 e h) ≠ 0) :
    A + (dot3 (cross3 (C - A) h) (cross3 e h) /
        dot3 (cross3 e h) (cross3 e h)) • e =
      C + (dot3 (cross3 (C - A) e) (cross3 e h) /
        dot3 (cross3 e h) (cross3 e h)) • h := by
  have hp := edge_parameters e h (C - A) hplane hden
  rw [sub_eq_iff_eq_add] at hp
  rw [hp]
  abel

noncomputable def twoPointModel : CollisionModel (Fin 2) Unit where
  support _ := Finset.univ
  pairDistance _ x := ‖x 0 - x 1‖
  nonnegative _ _ := norm_nonneg _
  locality := by
    intro _ x y h
    rw [h 0 (Finset.mem_univ 0), h 1 (Finset.mem_univ 1)]

def initial (u : Space) : Config (Fin 2) := ![u, -u]

def simultaneousPath (u : Space) (t : ℝ) : Config (Fin 2) :=
  ![(1 - t) • u, -((1 - t) • u)]

theorem coloring_is_essential (u : Space) (hu : u ≠ 0) :
    CollisionFree twoPointModel (initial u) ∧
      (∀ b : Fin 2, ∀ t ∈ Set.Icc (0 : ℝ) 1,
        CollisionFree twoPointModel
          (singleBlockPath id (initial u) (simultaneousPath u) b t)) ∧
      ¬CollisionFree twoPointModel (simultaneousPath u 1) := by
  have hdelta (b : Fin 2) (t : ℝ) :
      (singleBlockPath id (initial u) (simultaneousPath u) b t) 0 -
        (singleBlockPath id (initial u) (simultaneousPath u) b t) 1 = (2 - t) • u := by
    fin_cases b <;> simp [singleBlockPath, initial, simultaneousPath] <;> module
  refine ⟨?_, ?_, ?_⟩
  · intro _
    change 0 < ‖u - -u‖
    rw [sub_neg_eq_add, ← two_smul ℝ u]
    exact norm_pos_iff.mpr (smul_ne_zero (by norm_num) hu)
  · intro b t ht _
    change 0 < ‖(singleBlockPath id (initial u) (simultaneousPath u) b t) 0 -
      (singleBlockPath id (initial u) (simultaneousPath u) b t) 1‖
    rw [hdelta]
    exact norm_pos_iff.mpr (smul_ne_zero (by linarith [ht.2]) hu)
  · intro h
    have hbad := h ()
    simp [twoPointModel, simultaneousPath] at hbad

theorem paper_ccd_safety_factor (T : Finset ℝ)
    (ht : ∀ τ ∈ T, 0 < τ ∧ τ ≤ 1) :
    let s := if h : T.Nonempty then ccdSafetyFactor * T.min' h else 1
    0 < s ∧ s ≤ 1 ∧ ∀ τ ∈ T, s < τ := by
  exact step_filtering T ccdSafetyFactor
    (by norm_num [ccdSafetyFactor]) (by norm_num [ccdSafetyFactor]) ht

/-- The native quaternion conjugation convention agrees with the paper's
quadratic map (w^2-|v|^2)I + 2vv^T + 2w[v]_cross. -/
theorem rotation_matches_quadratic_map (q : RotationQuaternion) (x : Space) :
    rotate q x =
      (q.re^2 - q.imI^2 - q.imJ^2 - q.imK^2) • x +
      (2 * dot3 (vectorPart q).ofLp x.ofLp) • vectorPart q +
      (2 * q.re) • WithLp.toLp 2 (cross3 (vectorPart q).ofLp x.ofLp) := by
  ext i
  fin_cases i <;> simp [rotate, pureVector, vectorPart, dot3, cross3] <;> ring

/-- A 240-degree, non-shortened arc starts and ends inside a 120-degree
principal-angle trust region but leaves it at an intermediate point. -/
theorem endpoint_only_arc_test_is_insufficient :
    (1 / 2 : ℝ) ≤ |Real.cos 0| ∧
      (1 / 2 : ℝ) ≤ |Real.cos ((4 * Real.pi / 3) / 2)| ∧
      |Real.cos ((3 / 4 : ℝ) * (4 * Real.pi / 3) / 2)| < 1 / 2 := by
  have hend : (4 * Real.pi / 3) / 2 = 2 * Real.pi / 3 := by ring
  have hmid : (3 / 4 : ℝ) * (4 * Real.pi / 3) / 2 = Real.pi / 2 := by ring
  have hcos : Real.cos (2 * Real.pi / 3) = -1 / 2 := by
    have harg : 2 * Real.pi / 3 = Real.pi - Real.pi / 3 := by ring
    rw [harg, Real.cos_pi_sub, Real.cos_pi_div_three]
    norm_num
  rw [hend, hmid, Real.cos_zero, hcos, Real.cos_pi_div_two]
  norm_num

#print axioms coordinate_products_are_standard
#print axioms triple_is_signed_volume_determinant
#print axioms singleton_distance_is_euclidean
#print axioms nonzero_vertex_motion_is_affine
#print axioms edge_formula_meets_supporting_lines
#print axioms coloring_is_essential
#print axioms paper_ccd_safety_factor
#print axioms rotation_matches_quadratic_map
#print axioms endpoint_only_arc_test_is_insufficient
end ProofCheck.PropertyAudit
