module
public import Proofs.Rigid
public import Proofs.P19DistanceContinuity
public import Proofs.RootIsolation
public import Mathlib.Analysis.SpecialFunctions.Trigonometric.Bounds

@[expose] public noncomputable section
namespace ProofCheck
open scoped RealInnerProductSpace

lemma norm_vectorPart_le (q : RotationQuaternion) : ‖vectorPart q‖ ≤ ‖q‖ := by
  have hv : ‖vectorPart q‖^2 = q.imI^2 + q.imJ^2 + q.imK^2 := by
    rw [EuclideanSpace.real_norm_sq_eq]
    simp [vectorPart, Fin.sum_univ_three]
  have hq := Quaternion.normSq_eq_norm_mul_self q
  rw [Quaternion.normSq_def'] at hq
  nlinarith [sq_nonneg q.re, norm_nonneg q, norm_nonneg (vectorPart q)]

lemma rotation_motion_bound (q p : RotationQuaternion) (hq : ‖q‖ = 1) (hp : ‖p‖ = 1)
    (X : Space) : ‖rotate q X - rotate p X‖ ≤ 2 * ‖X‖ * ‖q - p‖ := by
  have heq : rotate q X - rotate p X =
      vectorPart ((q - p) * pureVector X * star q + p * pureVector X * star (q - p)) := by
    ext i
    fin_cases i <;> simp [rotate, vectorPart, pureVector] <;> ring
  rw [heq]
  calc
    _ ≤ ‖(q - p) * pureVector X * star q + p * pureVector X * star (q - p)‖ :=
      norm_vectorPart_le _
    _ ≤ ‖(q - p) * pureVector X * star q‖ + ‖p * pureVector X * star (q - p)‖ :=
      norm_add_le _ _
    _ = 2 * ‖X‖ * ‖q - p‖ := by
      simp only [norm_mul, Quaternion.norm_star, norm_pure, hq, hp]
      ring

lemma quaternionArc_motion_bound (q : RotationQuaternion) (axis : Space)
    (hq : ‖q‖ = 1) (ha : ‖axis‖ = 1) (Θ s t : ℝ) :
    ‖quaternionArc q axis Θ s - quaternionArc q axis Θ t‖ ≤ |Θ| * |s - t| := by
  have hv : ‖pureVector axis * q‖ = 1 := by simp [norm_mul, norm_pure, ha, hq]
  have heq : quaternionArc q axis Θ s - quaternionArc q axis Θ t =
      (Real.cos (s * Θ / 2) - Real.cos (t * Θ / 2)) • q +
      (Real.sin (s * Θ / 2) - Real.sin (t * Θ / 2)) • (pureVector axis * q) := by
    unfold quaternionArc
    module
  rw [heq]
  calc
    _ ≤ ‖(Real.cos (s * Θ / 2) - Real.cos (t * Θ / 2)) • q‖ +
        ‖(Real.sin (s * Θ / 2) - Real.sin (t * Θ / 2)) • (pureVector axis * q)‖ := norm_add_le _ _
    _ = |Real.cos (s * Θ / 2) - Real.cos (t * Θ / 2)| +
        |Real.sin (s * Θ / 2) - Real.sin (t * Θ / 2)| := by simp [norm_smul, hq, hv]
    _ ≤ |s * Θ / 2 - t * Θ / 2| + |s * Θ / 2 - t * Θ / 2| :=
      add_le_add (Real.abs_cos_sub_cos_le _ _) (Real.abs_sin_sub_sin_le _ _)
    _ = |Θ| * |s - t| := by
      rw [show s * Θ / 2 - t * Θ / 2 = Θ * (s - t) / 2 by ring, abs_div, abs_mul]
      norm_num

def rotatingVertices {ι : Type*} (q : RotationQuaternion) (axis : Space) (Θ : ℝ)
    (c : Space) (X fixed : ι → Space) (moving : ι → Bool) (s : ℝ) : ι → Space :=
  fun i => if moving i then c + rotate (quaternionArc q axis Θ s) (X i) else fixed i

lemma rotating_vertices_bound {ι : Type*} [Fintype ι]
    (q : RotationQuaternion) (axis : Space) (Θ R : ℝ) (c : Space)
    (X fixed : ι → Space) (moving : ι → Bool) (hq : ‖q‖ = 1) (ha : ‖axis‖ = 1)
    (hR : 0 ≤ R) (hX : ∀ i, ‖X i‖ ≤ R) (s t : ℝ) :
    ‖rotatingVertices q axis Θ c X fixed moving s -
      rotatingVertices q axis Θ c X fixed moving t‖ ≤ 2 * R * |Θ| * |s - t| := by
  apply (pi_norm_le_iff_of_nonneg (by positivity)).mpr
  intro i
  change ‖rotatingVertices q axis Θ c X fixed moving s i -
    rotatingVertices q axis Θ c X fixed moving t i‖ ≤ _
  unfold rotatingVertices
  split_ifs
  · simp only [add_sub_add_left_eq_sub]
    calc
      _ ≤ 2 * ‖X i‖ * ‖quaternionArc q axis Θ s - quaternionArc q axis Θ t‖ :=
        rotation_motion_bound _ _ (quaternionArc_unit q axis hq ha Θ s)
          (quaternionArc_unit q axis hq ha Θ t) (X i)
      _ ≤ 2 * R * (|Θ| * |s - t|) :=
        mul_le_mul (by nlinarith [hX i]) (quaternionArc_motion_bound q axis hq ha Θ s t)
          (norm_nonneg _) (by positivity)
      _ = _ := by ring
  · simp only [sub_self, norm_zero]
    positivity

def rotatingPairDistance {n m : ℕ} (q : RotationQuaternion) (axis : Space) (Θ : ℝ)
    (c : Space) (X fixedX : Fin (n + 1) → Space) (Y fixedY : Fin (m + 1) → Space)
    (movingX : Fin (n + 1) → Bool) (movingY : Fin (m + 1) → Bool) (s : ℝ) : ℝ :=
  distance (primitiveRegion (rotatingVertices q axis Θ c X fixedX movingX s))
    (primitiveRegion (rotatingVertices q axis Θ c Y fixedY movingY s))

lemma rotating_pair_lipschitz {n m : ℕ} (q : RotationQuaternion) (axis : Space)
    (Θ R : ℝ) (c : Space) (X fixedX : Fin (n + 1) → Space) (Y fixedY : Fin (m + 1) → Space)
    (movingX : Fin (n + 1) → Bool) (movingY : Fin (m + 1) → Bool)
    (hq : ‖q‖ = 1) (ha : ‖axis‖ = 1) (hR : 0 ≤ R)
    (hX : ∀ i, ‖X i‖ ≤ R) (hY : ∀ i, ‖Y i‖ ≤ R) (s t : ℝ) :
    |rotatingPairDistance q axis Θ c X fixedX Y fixedY movingX movingY s -
      rotatingPairDistance q axis Θ c X fixedX Y fixedY movingX movingY t| ≤
      (4 * R * |Θ|) * |s - t| := by
  let v := rotatingVertices q axis Θ c X fixedX movingX
  let w := rotatingVertices q axis Θ c Y fixedY movingY
  have hv := rotating_vertices_bound q axis Θ R c X fixedX movingX hq ha hR hX s t
  have hw := rotating_vertices_bound q axis Θ R c Y fixedY movingY hq ha hR hY s t
  have hp : ‖(v s, w s) - (v t, w t)‖ ≤ 2 * R * |Θ| * |s - t| := by
    exact max_le hv hw
  have hd := (primitive_distance_lipschitz (n := n) (m := m)).dist_le_mul (v s, w s) (v t, w t)
  change |rotatingPairDistance q axis Θ c X fixedX Y fixedY movingX movingY s -
    rotatingPairDistance q axis Θ c X fixedX Y fixedY movingX movingY t| ≤
      2 * ‖(v s, w s) - (v t, w t)‖ at hd
  nlinarith

end ProofCheck
