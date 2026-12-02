module
public import Proofs.Geometry

@[expose] public section
namespace ProofCheck

open Set

/-!
This Lean file checks the following lemma: Safety of swept-AABB culling.

Statement checked: If convex swept containers S and T are disjoint and contain every
vertex of their respective primitives at every time in [0,1], the Euclidean distance
between those primitives is strictly positive at every such time.

Scope and assumptions: The theorem applies to AABBs and more general convex containers.
Full-trajectory containment is an explicit premise, including for rigid rotational arcs.

Proof correspondence: Convexity and containment of all moving vertices imply containment
of both whole primitives in their swept sets at every time. A common point would violate
disjointness. Compactness of finite primitives and an attained minimum yield strictly
positive distance.

Lean declaration: `ProofCheck.swept_aabb_culling`.

Reference: Conservative Contact Culling / CCD Culling / `lem:swept_culling`.
-/
theorem swept_aabb_culling {n m : ℕ}
    (p : Fin (n + 1) → ℝ → Space) (q : Fin (m + 1) → ℝ → Space)
    (S T : Set Space) (hS : Convex ℝ S) (hT : Convex ℝ T)
    (hp : ∀ t ∈ Icc (0 : ℝ) 1, ∀ i, p i t ∈ S)
    (hq : ∀ t ∈ Icc (0 : ℝ) 1, ∀ j, q j t ∈ T)
    (hdisj : Disjoint S T) :
    ∀ t ∈ Icc (0 : ℝ) 1,
      0 < distance (primitiveRegion (fun i => p i t)) (primitiveRegion (fun j => q j t)) := by
  intro t ht
  let A := primitiveRegion (fun i => p i t)
  let B := primitiveRegion (fun j => q j t)
  have hA : A.points ⊆ S := convexHull_min (by
    rintro a ⟨i, rfl⟩
    exact hp t ht i) hS
  have hB : B.points ⊆ T := convexHull_min (by
    rintro b ⟨j, rfl⟩
    exact hq t ht j) hT
  obtain ⟨a, ha, b, hb, heq⟩ := distance_attained A B
  have hne : a ≠ b := by
    intro hab
    subst b
    exact Set.disjoint_left.mp hdisj (hA ha) (hB hb)
  rw [heq]
  exact norm_pos_iff.mpr (sub_ne_zero.mpr hne)

#print axioms swept_aabb_culling
end ProofCheck
