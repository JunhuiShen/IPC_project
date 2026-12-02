module
public import Proofs.Solver

@[expose] public section
namespace ProofCheck

/-!
This Lean file checks the following lemma: Safety of one color update.

Statement checked: Starting from a collision-free configuration, every point of a
simultaneous color update is collision-free if trajectories remain box-valid, the retained
pair set is complete, other blocks stay fixed, each retained pair has at most one updated
block, and every relevant single-block path is certified collision-free.

Scope and assumptions: ColorUpdateConditions states each premise explicitly. The theorem
proves that independently certified block paths compose safely. It accepts the actual
paths of rigid and deformable blocks as inputs.

Proof correspondence: For each pair and time, split retained from unretained pairs. A
retained pair has either no updated block, so locality preserves initial safety, or one
updated block, so locality reduces it to its certified single-block path. Coloring
excludes two updated blocks. Completeness excludes any unretained colliding pair. The text
selects a first collision; this file applies the same cases at arbitrary time, and P26
separately proves the first-time existence step.

Lean declaration: `ProofCheck.color_update_safe`.

Reference: Collision-Free Guarantee / Safety of Parallel Updates /
`lem:color_update_safe`.
-/
theorem color_update_safe {Vertex Pair Block : Type*} [DecidableEq Block]
    (M : CollisionModel Vertex Pair) (β : Vertex → Block)
    (x : Config Vertex) (path : ℝ → Config Vertex)
    (hfree : CollisionFree M x) (c : ColorUpdateConditions M β x path)
    (t : ℝ) (ht : t ∈ Set.Icc (0 : ℝ) 1) : CollisionFree M (path t) := by
  classical
  intro p
  by_cases hp : p ∈ c.retained
  · by_cases hm : ∃ i ∈ M.support p, β i ∈ c.color
    · obtain ⟨i, hi, hci⟩ := hm
      have hagree : ∀ j ∈ M.support p,
          path t j = singleBlockPath β x path (β i) t j := by
        intro j hj
        by_cases hcj : β j ∈ c.color
        · have heq := c.coloring p hp j hj i hi hcj hci
          simp [singleBlockPath, heq]
        · have hneq : β j ≠ β i := by
            intro heq
            apply hcj
            rwa [heq]
          simpa [singleBlockPath, hneq] using c.fixed t ht j hcj
      rw [M.locality p (path t) (singleBlockPath β x path (β i) t) hagree]
      exact c.ccd p hp (β i) hci ⟨i, hi, rfl⟩ t ht
    · have hagree : ∀ j ∈ M.support p, path t j = x j := by
        intro j hj
        exact c.fixed t ht j (fun hcj => hm ⟨j, hj, hcj⟩)
      rw [M.locality p (path t) x hagree]
      exact hfree p
  · apply lt_of_not_ge
    intro h
    exact hp (c.complete (path t) (c.box_valid t ht) p (le_trans h c.activation_nonneg))

#print axioms color_update_safe
end ProofCheck
