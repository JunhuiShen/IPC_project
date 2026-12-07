module
public import Proofs.P01VertexTriangle
public import Proofs.P04EdgeParameters
public import Proofs.P07ColorUpdate
public import Proofs.P05StepFiltering
public import Proofs.P21RigidArcContainment
public import Proofs.P10BarrierFiltering
public import Proofs.P27RotationalCandidates
public import Proofs.P28RotationalContact
public import Proofs.P29RigidDifferentials
public import Proofs.P32PlanarPointSegmentCCD
public import Mathlib.LinearAlgebra.CrossProduct

@[expose] public section
namespace ProofCheck.PropertyAudit

open Matrix
open scoped InnerProductSpace
open scoped RealInnerProductSpace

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

/-- Positive conservative prefix bounds suffice for the entire accepted
trajectory, provided every remaining pair has a full-path certificate.
The certificates are premises: this theorem does not implement CCD. -/
theorem conservative_prefix_filter_is_safe {Pair : Type*}
    (T : Finset ℝ) (γ : ℝ) (hγ0 : 0 < γ) (hγ1 : γ < 1)
    (ht : ∀ τ ∈ T, 0 < τ ∧ τ ≤ 1)
    (restricted : Pair → Prop) (bound : Pair → ℝ) (d : Pair → ℝ → ℝ)
    (hbound : ∀ p, restricted p → bound p ∈ T)
    (hprefix : ∀ p, restricted p → ∀ t ∈ Set.Icc (0 : ℝ) 1,
      t < bound p → 0 < d p t)
    (hclear : ∀ p, ¬restricted p → ∀ t ∈ Set.Icc (0 : ℝ) 1, 0 < d p t) :
    let s := if h : T.Nonempty then γ * T.min' h else 1
    ∀ p t, t ∈ Set.Icc (0 : ℝ) s → 0 < d p t := by
  classical
  dsimp
  obtain ⟨hs0, hs1, hsbound⟩ := step_filtering T γ hγ0 hγ1 ht
  intro p t htime
  have hunit : t ∈ Set.Icc (0 : ℝ) 1 :=
    ⟨htime.1, le_trans htime.2 hs1⟩
  by_cases hp : restricted p
  · exact hprefix p hp t hunit
      (lt_of_le_of_lt htime.2 (hsbound (bound p) (hbound p hp)))
  · exact hclear p hp t hunit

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

theorem vertex_triangle_plane_bound_matches_distance (h : ℝ) :
    vertexTriangleDistance
      ![h • EuclideanSpace.single 2 1, 0, EuclideanSpace.single 0 1,
        EuclideanSpace.single 1 1] = |h| := by
  let e : Space := EuclideanSpace.single 2 1
  let z : ContactConfiguration :=
    ![h • e, 0, EuclideanSpace.single 0 1, EuclideanSpace.single 1 1]
  have he : ‖e‖ = 1 := by simp [e, EuclideanSpace.single, PiLp.norm_single]
  have hne : e ≠ 0 := by intro hz; simp [hz] at he
  have hb : ⟪e, z 2 - z 1⟫_ℝ = 0 := by
    simp [z, e, EuclideanSpace.inner_single_left]
  have hc : ⟪e, z 3 - z 1⟫_ℝ = 0 := by
    simp [z, e, EuclideanSpace.inner_single_left]
  have hlo := ((conservative_barrier_friction_filtering (fun _ => 0)
    1 1 1 1 (by norm_num)).1 z e hne hb hc).1
  have hD : vertexTriangleBound z e = |h| := by
    simp [vertexTriangleBound, z, e, EuclideanSpace.inner_single_left,
      EuclideanSpace.single, PiLp.norm_single]
  rw [hD] at hlo
  have hv : z 0 ∈ (vertexRegion (z 0)).points := by simp [vertexRegion, primitiveRegion]
  have ht : z 1 ∈ (triangleRegion (z 1) (z 2) (z 3)).points :=
    subset_convexHull ℝ _ (Set.mem_range_self (0 : Fin 3))
  have hup := distance_le (vertexRegion (z 0)) (triangleRegion (z 1) (z 2) (z 3)) hv ht
  have hup' : vertexTriangleDistance z ≤ |h| := by
    simpa [vertexTriangleDistance, z, norm_smul, he, Real.norm_eq_abs] using hup
  exact le_antisymm hup' hlo

theorem edge_edge_line_bound_matches_distance (h : ℝ) :
    edgeEdgeDistance ![0, EuclideanSpace.single 0 1, h • EuclideanSpace.single 2 1,
      h • EuclideanSpace.single 2 1 + EuclideanSpace.single 1 1] = |h| := by
  let e : Space := EuclideanSpace.single 2 1
  let z : ContactConfiguration :=
    ![0, EuclideanSpace.single 0 1, h • e, h • e + EuclideanSpace.single 1 1]
  have he : ‖e‖ = 1 := by simp [e, EuclideanSpace.single, PiLp.norm_single]
  have hnormal : edgeEdgeNormal z = e := by
    ext i
    fin_cases i <;> simp [edgeEdgeNormal, crossSpace, cross_apply, z, e,
      EuclideanSpace.single]
  have hne : edgeEdgeNormal z ≠ 0 := by
    rw [hnormal]
    intro hz
    simp [hz] at he
  have hlo := ((conservative_barrier_friction_filtering (fun _ => 0)
    1 1 1 1 (by norm_num)).2 z hne).1
  have hD : edgeEdgeBound z = |h| := by
    simp [edgeEdgeBound, hnormal, z, e, EuclideanSpace.inner_single_left,
      EuclideanSpace.single, PiLp.norm_single]
  rw [hD] at hlo
  have ha : z 0 ∈ (edgeRegion (z 0) (z 1)).points :=
    subset_convexHull ℝ _ (Set.mem_range_self (0 : Fin 2))
  have hb : z 2 ∈ (edgeRegion (z 2) (z 3)).points :=
    subset_convexHull ℝ _ (Set.mem_range_self (0 : Fin 2))
  have hup := distance_le (edgeRegion (z 0) (z 1)) (edgeRegion (z 2) (z 3)) ha hb
  have hup' : edgeEdgeDistance z ≤ |h| := by
    simpa [edgeEdgeDistance, z, norm_smul, he, Real.norm_eq_abs] using hup
  exact le_antisymm hup' hlo

theorem inactive_barrier_does_not_cancel_a_frozen_force :
    ipcBarrier 2 1 = 0 ∧ barrierNormalForce 1 1 2 = 0 ∧
      0 < (1 : ℝ) * 1 * frictionRegularizer 1 1 := by
  refine ⟨by norm_num [ipcBarrier], barrierNormalForce_zero_above 1 1 2 (by norm_num), ?_⟩
  norm_num [frictionRegularizer]

/-- A tangent root has no sign change; the complete candidate set includes it. -/
theorem rotational_tangency_is_retained :
    (1 / 2 : ℝ) ∈ rotationCandidates 0 1 (-1) Real.pi := by
  have hM : arcMagnitude 0 1 = 1 := by norm_num [arcMagnitude, Complex.norm_def]
  have hz : rotationEquation 0 1 (-1) Real.pi (1 / 2) = 0 := by
    unfold rotationEquation
    rw [show (1 / 2 : ℝ) * Real.pi = Real.pi / 2 by ring, Real.sin_pi_div_two]
    ring
  have h := (rotational_roots_correct 0 1 (-1) Real.pi Real.pi_pos.le
    (by linarith [Real.pi_pos]) (1 / 2) (by constructor <;> norm_num)).mp hz
  simpa [rotationalRoots, hM, Real.pi_ne_zero] using h

theorem persistent_rotation_is_identified :
    rotationalRoots 0 0 0 1 = none ∧ quadraticRoots 0 0 0 = none := by
  have hz : (⟨0, 0⟩ : ℂ) = 0 := rfl
  simp [rotationalRoots, arcMagnitude, quadraticRoots, hz]

/-- The unique radial root has zero radius: both segments already meet on the rotation axis. -/
theorem rotational_axis_hit_is_initial :
    let axis : Space := WithLp.toLp 2 ![0, 0, 1]
    let p : Space := WithLp.toLp 2 ![-1, 0, -1]
    let d : Space := WithLp.toLp 2 ![2, 0, 2]
    let q : Space := WithLp.toLp 2 ![0, -1, 0]
    let e : Space := WithLp.toLp 2 ![0, 2, 0]
    edgeRadialRoots axis p d q e = some {(1 / 2 : ℝ)} ∧
      rotationalEdgeEdgeCCD axis p d q e (Real.pi / 4) = .impact 0 := by
  intro axis p d q e
  constructor
  · norm_num [axis, p, d, q, e, edgeRadialRoots, radialPart, axialHeight, PiLp.inner_apply,
      EuclideanSpace.real_norm_sq_eq, Fin.sum_univ_three, quadraticRoots]
  · have h : rotationalEEContact axis p d q e (Real.pi / 4) 0 := by
      apply (rotational_ee_contact_iff axis p d q e _ _).mpr
      refine ⟨1 / 2, by norm_num [Set.mem_Icc], 1 / 2, by norm_num [Set.mem_Icc], ?_⟩
      rw [zero_mul, rotateAboutAxis_zero_angle]
      ext i
      fin_cases i <;> norm_num [p, d, q, e, edgePoint]
    simp [rotationalEdgeEdgeCCD, h]

/-- A point on the axis stays in contact with the segment through the axis. -/
theorem planar_point_on_axis_hits_at_zero :
    let axis : Space := WithLp.toLp 2 ![0, 0, 1]
    let p : Space := WithLp.toLp 2 ![-1, 0, 0]
    let e : Space := WithLp.toLp 2 ![2, 0, 0]
    planarSegmentLineRoots axis 0 p e 1 = none ∧ planarPointSegmentCCD axis 0 p e 1 = .impact 0 := by
  intro axis p e
  have hz : (⟨0, 0⟩ : ℂ) = 0 := rfl
  have hroots : planarSegmentLineRoots axis 0 p e 1 = none := by
    norm_num [axis, p, e, planarSegmentLineRoots, planarSegmentNormal, radialPart, axialHeight,
      axisCross, cross3, PiLp.inner_apply, Fin.sum_univ_three, rotationalRoots, arcMagnitude, hz]
  have hcontact : planarPointSegmentContact axis 0 p e 1 0 := by
    rw [planarPointSegmentContact, zero_mul, rotateAboutAxis_zero_angle,
      segment_eq_image', add_sub_cancel_left, Set.mem_image]
    refine ⟨1 / 2, by norm_num [Set.mem_Icc], ?_⟩
    ext i
    fin_cases i <;> norm_num [p, e]
  exact ⟨hroots, by simp [planarPointSegmentCCD, hroots, hcontact]⟩

/-- The kinematic second derivative is nonzero even for a linear world-space
potential, so dropping it does not give the exact energy Hessian. -/
theorem rigid_rotation_curvature_is_nonzero :
    rotationHessian (EuclideanSpace.single 0 1)
      (pureVector (EuclideanSpace.single 2 1))
      (pureVector (EuclideanSpace.single 2 1)) =
        (-2 : ℝ) • EuclideanSpace.single 0 1 := by
  rw [rotation_hessian_formula]
  rw [vectorPart_pure]
  have horth : ⟪(EuclideanSpace.single 2 1 : Space), EuclideanSpace.single 0 1⟫ = 0 := by
    rw [PiLp.inner_apply]
    norm_num [Fin.sum_univ_three, EuclideanSpace.single]
  simp [pureVector, horth]

#print axioms coordinate_products_are_standard
#print axioms triple_is_signed_volume_determinant
#print axioms singleton_distance_is_euclidean
#print axioms nonzero_vertex_motion_is_affine
#print axioms edge_formula_meets_supporting_lines
#print axioms coloring_is_essential
#print axioms paper_ccd_safety_factor
#print axioms conservative_prefix_filter_is_safe
#print axioms rotation_matches_quadratic_map
#print axioms endpoint_only_arc_test_is_insufficient
#print axioms vertex_triangle_plane_bound_matches_distance
#print axioms edge_edge_line_bound_matches_distance
#print axioms inactive_barrier_does_not_cancel_a_frozen_force
#print axioms rotational_tangency_is_retained
#print axioms persistent_rotation_is_identified
#print axioms rotational_axis_hit_is_initial
#print axioms planar_point_on_axis_hits_at_zero
#print axioms rigid_rotation_curvature_is_nonzero
end ProofCheck.PropertyAudit
