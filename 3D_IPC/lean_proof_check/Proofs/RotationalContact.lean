module
public import Proofs.RotationalAngle
public import Proofs.P13BarycentricContainment

@[expose] public noncomputable section
namespace ProofCheck

open Set
open scoped Classical RealInnerProductSpace

inductive RotationalCCDResult
  | clear
  | impact (s : ℝ)
  | unresolved

/-- A clear result certifies the whole arc. An impact is its first actual contact.
An unresolved result supplies no positive clearance bound. -/
def RotationalCCDResult.Valid (contact : ℝ → Prop) : RotationalCCDResult → Prop
  | .clear => ∀ s ∈ Icc 0 1, ¬contact s
  | .impact t => t ∈ Icc 0 1 ∧ contact t ∧ ∀ s ∈ Icc 0 1, s < t → ¬contact s
  | .unresolved => True

def RotationalCCDResult.step (γ : ℝ) : RotationalCCDResult → ℝ
  | .clear => 1
  | .impact t => γ * t
  | .unresolved => 0

lemma rotational_step_mem {contact : ℝ → Prop} {result : RotationalCCDResult}
    (h : result.Valid contact) {γ : ℝ} (hγ₀ : 0 ≤ γ) (hγ₁ : γ ≤ 1) :
    result.step γ ∈ Icc 0 1 := by
  cases result with
  | clear => exact ⟨zero_le_one, le_rfl⟩
  | unresolved => exact ⟨le_rfl, zero_le_one⟩
  | impact t =>
      obtain ⟨ht, _, _⟩ := h
      exact ⟨mul_nonneg hγ₀ ht.1, (mul_le_of_le_one_left ht.1 hγ₁).trans ht.2⟩

lemma rotational_step_safe {contact : ℝ → Prop} {result : RotationalCCDResult}
    (h : result.Valid contact) (hstart : ¬contact 0) {γ : ℝ} (hγ : γ < 1) :
    ∀ s ∈ Icc 0 (result.step γ), ¬contact s := by
  cases result with
  | clear => exact h
  | unresolved =>
      intro s hs
      change s ∈ Icc (0 : ℝ) 0 at hs
      simpa only [le_antisymm hs.2 hs.1] using hstart
  | impact t =>
      obtain ⟨ht, hit, hfirst⟩ := h
      have htpos : 0 < t := lt_of_le_of_ne ht.1 (fun he => hstart (he ▸ hit))
      intro s hs
      have hst : s < t := lt_of_le_of_lt hs.2 (mul_lt_of_lt_one_left htpos hγ)
      exact hfirst s ⟨hs.1, hst.le.trans ht.2⟩ hst

def firstRotationalCandidate (times : Finset ℝ) : RotationalCCDResult :=
  if h : times.Nonempty then .impact (times.min' h) else .clear

lemma firstRotationalCandidate_valid {contact : ℝ → Prop} {times : Finset ℝ}
    (h : ∀ s, s ∈ times ↔ s ∈ Icc 0 1 ∧ contact s) :
    (firstRotationalCandidate times).Valid contact := by
  unfold firstRotationalCandidate
  split_ifs with hn
  · obtain ⟨ht, hc⟩ := (h _).mp (times.min'_mem hn)
    refine ⟨ht, hc, fun s hs hst hhit => (not_le_of_gt hst) ?_⟩
    exact times.min'_le s ((h s).mpr ⟨hs, hhit⟩)
  · exact fun s hs hhit => hn ⟨s, (h s).mpr ⟨hs, hhit⟩⟩

private lemma firstRotationalCandidate_resolved (times : Finset ℝ) :
    firstRotationalCandidate times ≠ .unresolved := by
  unfold firstRotationalCandidate
  split_ifs <;> simp

private lemma initial_impact_valid {contact : ℝ → Prop} (h : contact 0) :
    (RotationalCCDResult.impact 0).Valid contact :=
  ⟨⟨le_rfl, zero_le_one⟩, h, fun _ hs hlt => (not_lt_of_ge hs.1 hlt).elim⟩

private lemma distance_pos_iff (A B : Region) :
    0 < distance A B ↔ ¬(A.points ∩ B.points).Nonempty := by
  constructor
  · rintro h ⟨x, hxA, hxB⟩
    have hdist := distance_le (A := A) (B := B) hxA hxB
    simp at hdist
    exact (not_le_of_gt h) hdist
  · intro h
    obtain ⟨a, ha, b, hb, he⟩ := distance_attained A B
    rw [he]
    apply norm_pos_iff.mpr
    intro hzero
    exact h ⟨a, ha, (sub_eq_zero.mp hzero).symm ▸ hb⟩

def rotationalVTContact (axis x : Space) (triangle : Fin 3 → Space) (Θ s : ℝ) : Prop :=
  rotateAboutAxis axis (s * Θ) x ∈ (primitiveRegion triangle).points

def rotationalVTDistance (axis x : Space) (triangle : Fin 3 → Space) (Θ s : ℝ) : ℝ :=
  distance (primitiveRegion (fun _ : Fin 1 => rotateAboutAxis axis (s * Θ) x))
    (primitiveRegion triangle)

lemma rotational_vt_distance_pos (axis x : Space) (triangle : Fin 3 → Space) (Θ s : ℝ) :
    0 < rotationalVTDistance axis x triangle Θ s ↔ ¬rotationalVTContact axis x triangle Θ s := by
  rw [rotationalVTDistance, distance_pos_iff]
  change ¬(convexHull ℝ (Set.range (fun _ : Fin 1 => rotateAboutAxis axis (s * Θ) x)) ∩
    (primitiveRegion triangle).points).Nonempty ↔ _
  simp [rotationalVTContact, convexHull_singleton]

def triangleNormal (triangle : Fin 3 → Space) : Space :=
  axisCross (triangle 1 - triangle 0) (triangle 2 - triangle 0)

private lemma triangle_plane {triangle : Fin 3 → Space} {x : Space}
    (hx : x ∈ (primitiveRegion triangle).points) :
    ⟪triangleNormal triangle, x - triangle 0⟫ = 0 := by
  obtain ⟨w, _, hsum, rfl⟩ := (barycentric_containment triangle x).mp hx
  have hn (i : Fin 3) : ⟪triangleNormal triangle, triangle i - triangle 0⟫ = 0 := by
    fin_cases i
    · simp
    · exact (real_inner_comm _ _).trans (axisCross_inner_left _ _)
    · exact (real_inner_comm _ _).trans (axisCross_inner_right _ _)
  have hi (i : Fin 3) : ⟪triangleNormal triangle, triangle i⟫ =
      ⟪triangleNormal triangle, triangle 0⟫ := by
    simpa only [inner_sub_right, sub_eq_zero] using hn i
  simp only [inner_sub_right, inner_sum, real_inner_smul_right, hi, ← Finset.sum_mul,
    hsum, one_mul, sub_self]

def vertexTriangleRotationRoots (axis x : Space) (triangle : Fin 3 → Space) (Θ : ℝ) :
    Option (Finset ℝ) :=
  let n := triangleNormal triangle
  rotationalRoots ⟪n, radialPart axis x⟫ ⟪n, axisCross axis (radialPart axis x)⟫
    ⟪n, axialHeight axis x • axis - triangle 0⟫ Θ

lemma rotational_vt_contact_candidates (axis x : Space) (triangle : Fin 3 → Space) (ha : ‖axis‖ = 1)
    {Θ : ℝ} (hΘ : 0 ≤ Θ) (hΘπ : Θ < 2 * Real.pi) {roots : Finset ℝ}
    (hroots : vertexTriangleRotationRoots axis x triangle Θ = some roots) :
    ∀ s, s ∈ roots.filter (fun s => s ∈ Icc 0 1 ∧ rotationalVTContact axis x triangle Θ s) ↔
      s ∈ Icc 0 1 ∧ rotationalVTContact axis x triangle Θ s := by
  intro s
  rw [Finset.mem_filter]
  refine ⟨fun h => h.2, fun ⟨hs, hcontact⟩ => ⟨?_, hs, hcontact⟩⟩
  have h := rotational_roots_correct ⟪triangleNormal triangle, radialPart axis x⟫
    ⟪triangleNormal triangle, axisCross axis (radialPart axis x)⟫
    ⟪triangleNormal triangle, axialHeight axis x • axis - triangle 0⟫ Θ hΘ hΘπ s hs
  change _ ↔ (match vertexTriangleRotationRoots axis x triangle Θ with
    | none => True
    | some candidates => s ∈ candidates) at h
  rw [hroots] at h
  apply h.mp
  rw [← circular_plane_equation, ← rotateAboutAxis_eq_circular axis x ha]
  exact triangle_plane hcontact

def rotationalVertexTriangleCCD (axis x : Space) (triangle : Fin 3 → Space) (Θ : ℝ) :
    RotationalCCDResult :=
  if rotationalVTContact axis x triangle Θ 0 then .impact 0
  else if Θ = 0 then .clear
  else match vertexTriangleRotationRoots axis x triangle Θ with
    | none => .unresolved
    | some roots => firstRotationalCandidate
        (roots.filter (fun s => s ∈ Icc 0 1 ∧ rotationalVTContact axis x triangle Θ s))

lemma rotational_vertex_triangle_correct (axis x : Space) (triangle : Fin 3 → Space)
    (ha : ‖axis‖ = 1) {Θ : ℝ} (hΘ : 0 ≤ Θ) (hΘπ : Θ < 2 * Real.pi) :
    (rotationalVertexTriangleCCD axis x triangle Θ).Valid (rotationalVTContact axis x triangle Θ) := by
  unfold rotationalVertexTriangleCCD
  split_ifs with hinit hz
  · exact initial_impact_valid hinit
  · subst Θ
    intro s _
    simpa [rotationalVTContact, rotateAboutAxis_zero_angle] using hinit
  · split
    · trivial
    · exact firstRotationalCandidate_valid (rotational_vt_contact_candidates axis x triangle ha hΘ hΘπ ‹_›)

lemma rotational_vertex_triangle_finite (axis x : Space) (triangle : Fin 3 → Space) {Θ : ℝ}
    {roots : Finset ℝ} (hroots : vertexTriangleRotationRoots axis x triangle Θ = some roots) :
    rotationalVertexTriangleCCD axis x triangle Θ ≠ .unresolved := by
  unfold rotationalVertexTriangleCCD
  split_ifs
  · simp
  · simp
  · rw [hroots]
    exact firstRotationalCandidate_resolved _

def edgePoint (p d : Space) (t : ℝ) : Space := p + t • d

private lemma rotate_edgePoint (axis p d : Space) (θ t : ℝ) :
    rotateAboutAxis axis θ (edgePoint p d t) =
      edgePoint (rotateAboutAxis axis θ p) (rotateAboutAxis axis θ d) t := by
  have hadd (q : RotationQuaternion) (x y : Space) : rotate q (x + y) = rotate q x + rotate q y := by
    ext i
    fin_cases i <;> simp [rotate, vectorPart, pureVector] <;> ring
  simp [edgePoint, rotateAboutAxis, hadd, rotate_smul]

private lemma edgeRegion_points (p d : Space) :
    (primitiveRegion ![p, p + d]).points = edgePoint p d '' Icc 0 1 := by
  have hp : Set.range ![p, p + d] = {p, p + d} := by
    rw [Fin.range_fin_succ, Fin.range_fin_succ]
    simp
  change convexHull ℝ (Set.range ![p, p + d]) = _
  rw [hp, convexHull_pair, segment_eq_image', add_sub_cancel_left]
  rfl

def rotatingEdge (axis p d : Space) (Θ s : ℝ) : Region :=
  let rot := rotateAboutAxis axis (s * Θ)
  primitiveRegion ![rot p, rot (p + d)]

def rotationalEEContact (axis p d q e : Space) (Θ s : ℝ) : Prop :=
  ((rotatingEdge axis p d Θ s).points ∩ (primitiveRegion ![q, q + e]).points).Nonempty

def rotationalEEDistance (axis p d q e : Space) (Θ s : ℝ) : ℝ :=
  distance (rotatingEdge axis p d Θ s) (primitiveRegion ![q, q + e])

lemma rotational_ee_distance_pos (axis p d q e : Space) (Θ s : ℝ) :
    0 < rotationalEEDistance axis p d q e Θ s ↔ ¬rotationalEEContact axis p d q e Θ s :=
  distance_pos_iff _ _

lemma rotational_ee_contact_iff (axis p d q e : Space) (Θ s : ℝ) :
    rotationalEEContact axis p d q e Θ s ↔
      ∃ t ∈ Icc (0 : ℝ) 1, ∃ u ∈ Icc (0 : ℝ) 1,
        rotateAboutAxis axis (s * Θ) (edgePoint p d t) = edgePoint q e u := by
  have h := rotate_edgePoint axis p d (s * Θ) 1
  simp only [edgePoint, one_smul] at h
  dsimp [rotationalEEContact, rotatingEdge]
  rw [h, edgeRegion_points, edgeRegion_points]
  constructor
  · rintro ⟨_, ⟨t, ht, rfl⟩, u, hu, he⟩
    exact ⟨t, ht, u, hu, (rotate_edgePoint axis p d _ _).trans he.symm⟩
  · rintro ⟨t, ht, u, hu, he⟩
    exact ⟨edgePoint q e u, ⟨t, ht, (rotate_edgePoint axis p d _ _).symm.trans he⟩, u, hu, rfl⟩

lemma rotational_ee_inverse_iff (axis p d q e : Space) (ha : ‖axis‖ = 1) (Θ s : ℝ) :
    rotationalEEContact axis p d q e Θ s ↔ rotationalEEContact (-axis) q e p d Θ s := by
  rw [rotational_ee_contact_iff, rotational_ee_contact_iff]
  constructor
  · rintro ⟨t, ht, u, hu, h⟩
    exact ⟨u, hu, t, ht, h ▸ rotateAboutAxis_inverse axis _ ha _⟩
  · rintro ⟨u, hu, t, ht, h⟩
    have hn : ‖-axis‖ = 1 := by simpa using ha
    have hh : rotateAboutAxis (-(-axis)) (s * Θ) (edgePoint p d t) = edgePoint q e u :=
      h ▸ rotateAboutAxis_inverse (-axis) _ hn _
    exact ⟨t, ht, u, hu, by simpa only [neg_neg] using hh⟩

private lemma axialHeight_edgePoint (axis p d : Space) (t : ℝ) :
    axialHeight axis (edgePoint p d t) = axialHeight axis p + t * axialHeight axis d := by
  simp [axialHeight, edgePoint, inner_add_right, real_inner_smul_right]

private lemma radialPart_edgePoint (axis p d : Space) (t : ℝ) :
    radialPart axis (edgePoint p d t) = edgePoint (radialPart axis p) (radialPart axis d) t := by
  rw [radialPart, axialHeight_edgePoint]
  simp only [radialPart, edgePoint, add_smul, smul_sub, smul_smul]
  abel

def axialMatchParameter (axis p d q e : Space) (u : ℝ) : ℝ :=
  (axialHeight axis q + u * axialHeight axis e - axialHeight axis p) / axialHeight axis d

lemma axialMatchParameter_correct (axis p d q e : Space) (hd : axialHeight axis d ≠ 0) (t u : ℝ) :
    axialHeight axis (edgePoint p d t) = axialHeight axis (edgePoint q e u) ↔
      t = axialMatchParameter axis p d q e u := by
  rw [axialHeight_edgePoint, axialHeight_edgePoint, axialMatchParameter, eq_div_iff hd]
  constructor <;> intro h <;> linarith

def edgeRadialRoots (axis p d q e : Space) : Option (Finset ℝ) :=
  let p' := radialPart axis p + ((axialHeight axis q - axialHeight axis p) / axialHeight axis d) •
    radialPart axis d
  let v := (axialHeight axis e / axialHeight axis d) • radialPart axis d
  let q' := radialPart axis q
  let e' := radialPart axis e
  quadraticRoots (‖e'‖ ^ 2 - ‖v‖ ^ 2) (2 * (⟪q', e'⟫ - ⟪p', v⟫)) (‖q'‖ ^ 2 - ‖p'‖ ^ 2)

lemma edgeRadialRoots_correct (axis p d q e : Space) (hd : axialHeight axis d ≠ 0) (u : ℝ) :
    ‖radialPart axis (edgePoint p d (axialMatchParameter axis p d q e u))‖ ^ 2 =
      ‖radialPart axis (edgePoint q e u)‖ ^ 2 ↔
      match edgeRadialRoots axis p d q e with
      | none => True
      | some roots => u ∈ roots := by
  rw [radialPart_edgePoint, radialPart_edgePoint]
  have h := axial_radial_reduction (radialPart axis p) (radialPart axis d)
    (radialPart axis q) (radialPart axis e) (axialHeight axis p)
    (axialHeight axis p + axialHeight axis d) (axialHeight axis q) (axialHeight axis e) u
    (by simpa using hd)
  rw [eq_comm]
  unfold edgeRadialRoots
  refine Iff.trans ?_ (quadratic_roots_correct _ _ _ u)
  simpa only [edgePoint, axialMatchParameter, add_sub_cancel_left] using h

def matchingRadial (axis p d q e : Space) (u : ℝ) : Space :=
  radialPart axis (edgePoint p d (axialMatchParameter axis p d q e u))

def edgeImpactFraction (axis p d q e : Space) (Θ u : ℝ) : ℝ :=
  forwardAngle axis (matchingRadial axis p d q e u) (radialPart axis (edgePoint q e u)) / Θ

def finiteEdgeImpactTimes (axis p d q e : Space) (Θ : ℝ) (roots : Finset ℝ) : Finset ℝ :=
  (roots.filter (fun u => u ∈ Icc 0 1 ∧ axialMatchParameter axis p d q e u ∈ Icc 0 1 ∧
    matchingRadial axis p d q e u ≠ 0 ∧ edgeImpactFraction axis p d q e Θ u ∈ Icc 0 1)).image
      (edgeImpactFraction axis p d q e Θ)

private lemma angle_mem_turn {Θ s : ℝ} (hΘ : 0 ≤ Θ) (hΘπ : Θ < 2 * Real.pi)
    (hs : s ∈ Icc 0 1) : s * Θ ∈ Ico 0 (2 * Real.pi) :=
  ⟨mul_nonneg hs.1 hΘ, (mul_le_of_le_one_left hΘ hs.2).trans_lt hΘπ⟩

lemma rotational_ee_contact_candidates (axis p d q e : Space) (ha : ‖axis‖ = 1)
    {Θ : ℝ} (hΘ : 0 < Θ) (hΘπ : Θ < 2 * Real.pi) (hd : axialHeight axis d ≠ 0)
    (hstart : ¬rotationalEEContact axis p d q e Θ 0) {roots : Finset ℝ}
    (hroots : edgeRadialRoots axis p d q e = some roots) :
    ∀ s, s ∈ finiteEdgeImpactTimes axis p d q e Θ roots ↔
      s ∈ Icc 0 1 ∧ rotationalEEContact axis p d q e Θ s := by
  intro s
  have hr (u : ℝ) := edgeRadialRoots_correct axis p d q e hd u
  simp only [hroots] at hr
  rw [finiteEdgeImpactTimes, Finset.mem_image]
  constructor
  · rintro ⟨u, hu, rfl⟩
    obtain ⟨hroot, hu, ht, _, hs⟩ := Finset.mem_filter.mp hu
    refine ⟨hs, (rotational_ee_contact_iff axis p d q e Θ _).mpr ⟨_, ht, u, hu, ?_⟩⟩
    apply (rotateAboutAxis_eq_iff axis _ _ ha (angle_mem_turn hΘ.le hΘπ hs)).mpr
    refine ⟨(axialMatchParameter_correct axis p d q e hd _ _).mpr rfl, (hr u).mpr hroot, Or.inr ?_⟩
    exact div_mul_cancel₀ _ hΘ.ne'
  · rintro ⟨hs, hhit⟩
    obtain ⟨t, ht, u, hu, he⟩ := (rotational_ee_contact_iff axis p d q e Θ s).mp hhit
    obtain ⟨hheight, _, _⟩ := (rotateAboutAxis_eq_iff axis _ _ ha (angle_mem_turn hΘ.le hΘπ hs)).mp he
    obtain rfl := (axialMatchParameter_correct axis p d q e hd t u).mp hheight
    obtain ⟨hh, hrad, hor⟩ :=
      (rotateAboutAxis_eq_iff axis _ _ ha (angle_mem_turn hΘ.le hΘπ hs)).mp he
    have hne : matchingRadial axis p d q e u ≠ 0 := by
      intro hz
      refine hstart ((rotational_ee_contact_iff axis p d q e Θ 0).mpr ⟨_, ht, u, hu, ?_⟩)
      exact (rotateAboutAxis_eq_iff axis _ _ ha (angle_mem_turn hΘ.le hΘπ ⟨le_rfl, zero_le_one⟩)).mpr
        ⟨hh, hrad, Or.inl hz⟩
    have hangle := hor.resolve_left hne
    have htime : edgeImpactFraction axis p d q e Θ u = s := by
      rw [edgeImpactFraction, matchingRadial, ← hangle, mul_div_cancel_right₀ _ hΘ.ne']
    exact ⟨u, Finset.mem_filter.mpr ⟨(hr u).mp hrad, hu, ht, hne, htime ▸ hs⟩, htime⟩

def axialEdgeEdgeCCD (axis p d q e : Space) (Θ : ℝ) : RotationalCCDResult :=
  match edgeRadialRoots axis p d q e with
  | none => .unresolved
  | some roots => firstRotationalCandidate (finiteEdgeImpactTimes axis p d q e Θ roots)

private lemma axialEdgeEdgeCCD_valid (axis p d q e : Space) (ha : ‖axis‖ = 1) {Θ : ℝ}
    (hΘ : 0 < Θ) (hΘπ : Θ < 2 * Real.pi) (hd : axialHeight axis d ≠ 0)
    (hinit : ¬rotationalEEContact axis p d q e Θ 0) :
    (axialEdgeEdgeCCD axis p d q e Θ).Valid (rotationalEEContact axis p d q e Θ) := by
  unfold axialEdgeEdgeCCD
  split
  · trivial
  · exact firstRotationalCandidate_valid
      (rotational_ee_contact_candidates axis p d q e ha hΘ hΘπ hd hinit ‹_›)

def rotationalEdgeEdgeCCD (axis p d q e : Space) (Θ : ℝ) : RotationalCCDResult :=
  if rotationalEEContact axis p d q e Θ 0 then .impact 0
  else if Θ = 0 then .clear
  else if axialHeight axis d ≠ 0 then axialEdgeEdgeCCD axis p d q e Θ
  else if axialHeight axis e ≠ 0 then axialEdgeEdgeCCD (-axis) q e p d Θ
  else if axialHeight axis p ≠ axialHeight axis q then .clear
  else .unresolved

lemma rotational_edge_edge_correct (axis p d q e : Space) (ha : ‖axis‖ = 1) {Θ : ℝ}
    (hΘ : 0 ≤ Θ) (hΘπ : Θ < 2 * Real.pi) :
    (rotationalEdgeEdgeCCD axis p d q e Θ).Valid (rotationalEEContact axis p d q e Θ) := by
  unfold rotationalEdgeEdgeCCD
  split_ifs with hinit hz hd he hheight
  · exact initial_impact_valid hinit
  · subst Θ
    intro s _
    simpa [rotationalEEContact, rotatingEdge] using hinit
  · exact axialEdgeEdgeCCD_valid axis p d q e ha (lt_of_le_of_ne hΘ (Ne.symm hz)) hΘπ hd hinit
  · have hsame : rotationalEEContact axis p d q e Θ = rotationalEEContact (-axis) q e p d Θ :=
      funext (fun s => propext (rotational_ee_inverse_iff axis p d q e ha Θ s))
    rw [hsame] at hinit ⊢
    have hn : ‖-axis‖ = 1 := by simpa using ha
    have hne : axialHeight (-axis) e ≠ 0 := by simpa [axialHeight] using he
    exact axialEdgeEdgeCCD_valid (-axis) q e p d hn (lt_of_le_of_ne hΘ (Ne.symm hz)) hΘπ hne hinit
  · intro s _ hhit
    obtain ⟨t, _, u, _, h⟩ := (rotational_ee_contact_iff axis p d q e Θ s).mp hhit
    have hh := congrArg (axialHeight axis) h
    rw [rotateAboutAxis_axialHeight axis _ ha, axialHeight_edgePoint, axialHeight_edgePoint,
      not_not.mp hd, not_not.mp he, mul_zero, mul_zero, add_zero, add_zero] at hh
    exact hheight hh
  · trivial

lemma rotational_edge_edge_finite (axis p d q e : Space) (Θ : ℝ)
    {roots : Finset ℝ} (hroots : edgeRadialRoots axis p d q e = some roots)
    (hd : axialHeight axis d ≠ 0) : rotationalEdgeEdgeCCD axis p d q e Θ ≠ .unresolved := by
  unfold rotationalEdgeEdgeCCD
  split_ifs
  · simp
  · simp
  · rw [axialEdgeEdgeCCD, hroots]
    exact firstRotationalCandidate_resolved _

end ProofCheck
