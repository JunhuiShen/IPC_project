module
public import Proofs.Geometry

@[expose] public section
namespace ProofCheck

open scoped InnerProductSpace

/-!
This Lean file checks the following property: Validity of AABB and supporting-plane or
supporting-line distance bounds.

Statement checked: If A is contained in H and B in K, distance(H,K) <= distance(A,B). If a
nonzero n is orthogonal to every a-a0 in A and b-b0 in B, then |inner(n,a0-b0)|/||n|| is
also a lower bound on distance(A,B).

Scope and assumptions: AABBs are enclosing-set instances. Point–plane and nonparallel
supporting-line tests are instances of the stated orthogonality conditions.

Lean declaration: `ProofCheck.supporting_distance_bounds`.

Reference: Conservative Contact Culling / Barrier Filtering.
-/
theorem supporting_distance_bounds (A B H K : Region)
    (hAH : A.points ⊆ H.points) (hBK : B.points ⊆ K.points)
    (n a₀ b₀ : Space) (hn : n ≠ 0)
    (hA : ∀ a ∈ A.points, ⟪n, a - a₀⟫_ℝ = 0)
    (hB : ∀ b ∈ B.points, ⟪n, b - b₀⟫_ℝ = 0) :
    distance H K ≤ distance A B ∧ |⟪n, a₀ - b₀⟫_ℝ| / ‖n‖ ≤ distance A B := by
  refine ⟨distance_mono A B H K hAH hBK, ?_⟩
  apply le_distance A B
  intro a ha b hb
  have hpa := hA a ha
  have hpb := hB b hb
  have heq : ⟪n, a - b⟫_ℝ = ⟪n, a₀ - b₀⟫_ℝ := by
    simp only [inner_sub_right] at hpa hpb ⊢
    linarith
  have hcs := abs_real_inner_le_norm n (a - b)
  rw [heq] at hcs
  apply (div_le_iff₀ (norm_pos_iff.mpr hn)).2
  nlinarith

#print axioms supporting_distance_bounds
end ProofCheck
