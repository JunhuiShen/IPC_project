module
public import Proofs.P13BarycentricContainment

@[expose] public section
namespace ProofCheck

/-!
This Lean file checks the following property: Continuity of Euclidean distance between
finite primitives.

Statement checked: The Euclidean distance between the convex hulls of two nonempty finite
vertex families is a continuous function of all vertex coordinates.

Scope and assumptions: The proof derives a Lipschitz bound with constant 2 for the product
sup norm. Degenerate primitives are included, providing the distance-continuity premise
used by P10.

Lean declaration: `ProofCheck.primitive_distance_continuous`.

Reference: Conservative Contact Culling / Barrier Filtering.
-/
lemma primitive_distance_lipschitz {n m : ℕ} :
    LipschitzWith 2 (fun z : (Fin (n + 1) → Space) × (Fin (m + 1) → Space) =>
      distance (primitiveRegion z.1) (primitiveRegion z.2)) := by
  classical
  have hcomb : ∀ {k : ℕ} (v v' : Fin (k + 1) → Space) (w : Fin (k + 1) → ℝ),
      (∀ i, 0 ≤ w i) → (∑ i, w i) = 1 →
      ‖(∑ i, w i • v i) - ∑ i, w i • v' i‖ ≤ ‖v - v'‖ := by
    intro k v v' w hw hsum
    calc
      _ = ‖∑ i, w i • (v i - v' i)‖ := by
        simp only [smul_sub, Finset.sum_sub_distrib]
      _ ≤ ∑ i, ‖w i • (v i - v' i)‖ := norm_sum_le _ _
      _ = ∑ i, w i * ‖v i - v' i‖ := by
        apply Finset.sum_congr rfl
        intro i _
        rw [norm_smul, Real.norm_eq_abs, abs_of_nonneg (hw i)]
      _ ≤ ∑ i, w i * ‖v - v'‖ := by
        apply Finset.sum_le_sum
        intro i _
        exact mul_le_mul_of_nonneg_left (norm_le_pi_norm (v - v') i) (hw i)
      _ = ‖v - v'‖ := by rw [← Finset.sum_mul, hsum, one_mul]
  have hstep : ∀ (v v' : Fin (n + 1) → Space) (w w' : Fin (m + 1) → Space),
      distance (primitiveRegion v') (primitiveRegion w') ≤
        distance (primitiveRegion v) (primitiveRegion w) + ‖v - v'‖ + ‖w - w'‖ := by
    intro v v' w w'
    obtain ⟨a, ha, b, hb, hd⟩ := distance_attained (primitiveRegion v) (primitiveRegion w)
    obtain ⟨wA, hwA, hwAsum, hwAa⟩ := (barycentric_containment v a).mp ha
    obtain ⟨wB, hwB, hwBsum, hwBb⟩ := (barycentric_containment w b).mp hb
    let a' : Space := ∑ i, wA i • v' i
    let b' : Space := ∑ i, wB i • w' i
    have ha' : a' ∈ (primitiveRegion v').points :=
      (barycentric_containment v' a').mpr ⟨wA, hwA, hwAsum, rfl⟩
    have hb' : b' ∈ (primitiveRegion w').points :=
      (barycentric_containment w' b').mpr ⟨wB, hwB, hwBsum, rfl⟩
    have hea : ‖a' - a‖ ≤ ‖v - v'‖ := by
      simpa only [hwAa, norm_sub_rev v' v] using hcomb v' v wA hwA hwAsum
    have heb : ‖b - b'‖ ≤ ‖w - w'‖ := by
      simpa only [hwBb] using hcomb w w' wB hwB hwBsum
    have htriangle : ‖a' - b'‖ ≤ ‖a' - a‖ + ‖a - b‖ + ‖b - b'‖ := by
      calc
        _ = ‖(a' - a) + (a - b) + (b - b')‖ := by congr 1; abel
        _ ≤ ‖(a' - a) + (a - b)‖ + ‖b - b'‖ := norm_add_le _ _
        _ ≤ _ := by linarith [norm_add_le (a' - a) (a - b)]
    have hd' := distance_le (primitiveRegion v') (primitiveRegion w') ha' hb'
    linarith
  let f := fun z : (Fin (n + 1) → Space) × (Fin (m + 1) → Space) =>
    distance (primitiveRegion z.1) (primitiveRegion z.2)
  have hlip : LipschitzWith 2 f := by
    apply LipschitzWith.of_dist_le_mul
    intro x y
    have hxy := hstep x.1 y.1 x.2 y.2
    have hyx := hstep y.1 x.1 y.2 x.2
    rw [norm_sub_rev y.1 x.1, norm_sub_rev y.2 x.2] at hyx
    have hf := norm_fst_le (x - y)
    have hs := norm_snd_le (x - y)
    change ‖x.1 - y.1‖ ≤ ‖x - y‖ at hf
    change ‖x.2 - y.2‖ ≤ ‖x - y‖ at hs
    change |f x - f y| ≤ (2 : ℝ) * ‖x - y‖
    dsimp [f]
    apply abs_le.mpr
    constructor <;> linarith
  exact hlip

theorem primitive_distance_continuous {n m : ℕ} :
    Continuous (fun z : (Fin (n + 1) → Space) × (Fin (m + 1) → Space) =>
      distance (primitiveRegion z.1) (primitiveRegion z.2)) :=
  primitive_distance_lipschitz.continuous

#print axioms primitive_distance_continuous
end ProofCheck
