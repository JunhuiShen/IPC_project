module
public import Proofs.P06Registration

@[expose] public section
namespace ProofCheck

open Set
open scoped InnerProductSpace

/-!
This Lean file checks the following theorem: Completeness under convex hull culling.

Statement checked: Suppose A is contained in H, B in K, and H and K lie in convex hulls
whose projections along a nonzero n have bounds [Lp,Up] and [Lq,Uq]. With g =
max(Lp-Uq,Lq-Up), distance(A,B) >= distance(H,K) >= g/||n||. If original registration is
complete, every pair with distance(A,B) <= dhat remains registered and fails the culling
test g > ||n||*dhat.

Scope and assumptions: The projection bounds and original-registration implication are
premises. The geometric distance bound and preservation under culling are proved. P06
supplies the separate registration argument.

Proof correspondence: Extend valid linear projection bounds from the union of vertex boxes
to its convex hull. Apply Cauchy–Schwarz to bound every hull-point distance, then
minimize. Enclosing-set monotonicity gives the primitive-distance bound. Combine it with
the previously established registration implication to show that a near pair fails the
strict culling test.

Lean declaration: `ProofCheck.convex_hull_culling`.

Reference: Conservative Contact Culling / Convex Hull Culling / `thm:pruning_complete`.
-/
theorem convex_hull_culling (A B H K : Region) (S T : Set Space)
    (hA : A.points ⊆ H.points) (hB : B.points ⊆ K.points)
    (hH : H.points ⊆ convexHull ℝ S) (hK : K.points ⊆ convexHull ℝ T)
    (n : Space) (hn : n ≠ 0) (Lp Up Lq Uq dhat : ℝ)
    (hp : ∀ a ∈ S, Lp ≤ ⟪n, a⟫_ℝ ∧ ⟪n, a⟫_ℝ ≤ Up)
    (hq : ∀ b ∈ T, Lq ≤ ⟪n, b⟫_ℝ ∧ ⟪n, b⟫_ℝ ≤ Uq)
    (registered : Prop) (hreg : distance A B ≤ dhat → registered) :
    let g := max (Lp - Uq) (Lq - Up)
    distance H K ≤ distance A B ∧ g / ‖n‖ ≤ distance H K ∧
      (distance A B ≤ dhat → registered ∧ ¬(g > ‖n‖ * dhat)) := by
  dsimp
  have hnpos : 0 < ‖n‖ := norm_pos_iff.mpr hn
  have hpc : Convex ℝ {a : Space | Lp ≤ ⟪n, a⟫_ℝ ∧ ⟪n, a⟫_ℝ ≤ Up} :=
    (convex_Icc Lp Up).linear_preimage (innerSL ℝ n).toLinearMap
  have hqc : Convex ℝ {b : Space | Lq ≤ ⟪n, b⟫_ℝ ∧ ⟪n, b⟫_ℝ ≤ Uq} :=
    (convex_Icc Lq Uq).linear_preimage (innerSL ℝ n).toLinearMap
  have hpe : convexHull ℝ S ⊆ {a : Space | Lp ≤ ⟪n, a⟫_ℝ ∧ ⟪n, a⟫_ℝ ≤ Up} :=
    convexHull_min (fun a ha => hp a ha) hpc
  have hqe : convexHull ℝ T ⊆ {b : Space | Lq ≤ ⟪n, b⟫_ℝ ∧ ⟪n, b⟫_ℝ ≤ Uq} :=
    convexHull_min (fun b hb => hq b hb) hqc
  have hlower : max (Lp - Uq) (Lq - Up) / ‖n‖ ≤ distance H K := by
    apply le_distance H K
    intro a ha b hb
    rcases hpe (hH ha) with ⟨hpaL, hpaU⟩
    rcases hqe (hK hb) with ⟨hqbL, hqbU⟩
    have hdot : ⟪n, a - b⟫_ℝ = ⟪n, a⟫_ℝ - ⟪n, b⟫_ℝ := inner_sub_right _ _ _
    have hcs := abs_real_inner_le_norm n (a - b)
    have hleft := le_abs_self ⟪n, a - b⟫_ℝ
    have hright := neg_le_abs ⟪n, a - b⟫_ℝ
    apply (div_le_iff₀ hnpos).2
    have hg : max (Lp - Uq) (Lq - Up) ≤ ‖n‖ * ‖a - b‖ := by
      apply max_le <;> linarith
    nlinarith
  have hmono := distance_mono A B H K hA hB
  refine ⟨hmono, hlower, ?_⟩
  intro hd
  refine ⟨hreg hd, ?_⟩
  have hg := (div_le_iff₀ hnpos).1 (le_trans hlower hmono)
  have hmul := mul_le_mul_of_nonneg_left hd hnpos.le
  intro hculled
  nlinarith

#print axioms convex_hull_culling
end ProofCheck
