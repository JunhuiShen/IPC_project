module
public import Mathlib.Analysis.InnerProductSpace.PiL2
public import Mathlib.Analysis.Convex.Topology
public import Mathlib.Topology.Order.Compact
public import Mathlib.Tactic

@[expose] public section

/-! Shared geometry. Distances are actual Euclidean distances between nonempty
compact sets; minimum attainment is proved below, rather than postulated. -/
namespace ProofCheck

open Set
open scoped RealInnerProductSpace

abbrev Space := EuclideanSpace ℝ (Fin 3)

structure Region where
  points : Set Space
  nonempty : points.Nonempty
  compact : IsCompact points

def distanceValues (A B : Region) : Set ℝ :=
  {r | ∃ a ∈ A.points, ∃ b ∈ B.points, r = ‖a - b‖}

noncomputable def distance (A B : Region) : ℝ := sInf (distanceValues A B)

lemma distanceValues_nonempty (A B : Region) : (distanceValues A B).Nonempty := by
  obtain ⟨a, ha⟩ := A.nonempty
  obtain ⟨b, hb⟩ := B.nonempty
  exact ⟨‖a - b‖, a, ha, b, hb, rfl⟩

lemma distanceValues_bddBelow (A B : Region) : BddBelow (distanceValues A B) := by
  refine ⟨0, ?_⟩
  rintro r ⟨a, _, b, _, rfl⟩
  exact norm_nonneg _

lemma distance_le (A B : Region) {a b : Space}
    (ha : a ∈ A.points) (hb : b ∈ B.points) : distance A B ≤ ‖a - b‖ := by
  exact csInf_le (distanceValues_bddBelow A B) ⟨a, ha, b, hb, rfl⟩

lemma le_distance (A B : Region) {r : ℝ}
    (h : ∀ a ∈ A.points, ∀ b ∈ B.points, r ≤ ‖a - b‖) : r ≤ distance A B := by
  apply le_csInf (distanceValues_nonempty A B)
  rintro d ⟨a, ha, b, hb, rfl⟩
  exact h a ha b hb

lemma distance_nonneg (A B : Region) : 0 ≤ distance A B :=
  le_distance A B (fun _ _ _ _ => norm_nonneg _)

lemma distance_attained (A B : Region) :
    ∃ a ∈ A.points, ∃ b ∈ B.points, distance A B = ‖a - b‖ := by
  have hcont : Continuous (fun z : Space × Space => ‖z.1 - z.2‖) :=
    (continuous_fst.sub continuous_snd).norm
  obtain ⟨z, hz, hmin⟩ := IsCompact.exists_isMinOn
    (s := A.points ×ˢ B.points) (A.compact.prod B.compact)
    (f := fun z : Space × Space => ‖z.1 - z.2‖)
    (A.nonempty.prod B.nonempty) hcont.continuousOn
  refine ⟨z.1, hz.1, z.2, hz.2, le_antisymm (distance_le A B hz.1 hz.2) ?_⟩
  exact le_distance A B (fun a ha b hb => (isMinOn_iff.mp hmin) (a, b) ⟨ha, hb⟩)

lemma distance_mono (A B H K : Region)
    (hA : A.points ⊆ H.points) (hB : B.points ⊆ K.points) :
    distance H K ≤ distance A B := by
  exact le_distance A B (fun _ ha _ hb => distance_le H K (hA ha) (hB hb))

/-- The paper's Minkowski sum with the coordinate cube [-d,d]^3. -/
def expandedCube (R : Set Space) (d : ℝ) : Set Space :=
  {x | ∃ y ∈ R, ∀ k : Fin 3, |x k - y k| ≤ d}

lemma mem_expandedCube_of_norm_le {R : Set Space} {d : ℝ} {x y : Space}
    (hy : y ∈ R) (h : ‖x - y‖ ≤ d) : x ∈ expandedCube R d := by
  refine ⟨y, hy, fun k => ?_⟩
  exact le_trans (by simpa [Real.norm_eq_abs] using
    (PiLp.norm_apply_le (x - y) k)) h

/-- A finite primitive (vertex, edge, or triangle) is the convex hull of its vertices. -/
noncomputable def primitiveRegion {n : ℕ} (v : Fin (n + 1) → Space) : Region where
  points := convexHull ℝ (Set.range v)
  nonempty := ⟨v 0, subset_convexHull ℝ _ (Set.mem_range_self 0)⟩
  compact := (Set.finite_range v).isCompact_convexHull ℝ

lemma primitive_subset_reachable {n : ℕ} (v : Fin (n + 1) → Space)
    (boxes : Fin (n + 1) → Set Space) (hv : ∀ i, v i ∈ boxes i) :
    (primitiveRegion v).points ⊆ convexHull ℝ (⋃ i, boxes i) := by
  apply convexHull_mono
  rintro x ⟨i, rfl⟩
  exact Set.mem_iUnion.mpr ⟨i, hv i⟩

end ProofCheck
