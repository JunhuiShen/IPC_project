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

Proof correspondence: The paper states the result and refers to this complete Lean proof.
Fix an arbitrary pair and time.
An unretained pair has distance greater than the activation distance by
unretained_pair_separated. A retained pair with no updated block has unchanged geometry.
For a retained pair with an updated block, color_update_pair_locality proves equality of
its simultaneous and isolated-block distances, using coloring on every incident vertex.
The isolated-block CCD premise then supplies strict positivity. P26 separately checks
first-collision existence for the step-filter discussion; P07 needs no first-time argument.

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
      -- The pair-path identity: other same-color blocks do not alter
      -- any vertex of this retained pair.
      rw [color_update_pair_locality M β x path c hp hci ⟨i, hi, rfl⟩ t ht]
      exact c.ccd p hp (β i) hci ⟨i, hi, rfl⟩ t ht
    · have hagree : ∀ j ∈ M.support p, path t j = x j := by
        intro j hj
        exact c.fixed t ht j (fun hcj => hm ⟨j, hj, hcj⟩)
      rw [M.locality p (path t) x hagree]
      exact hfree p
  · exact lt_of_le_of_lt c.activation_nonneg
      (unretained_pair_separated M β x path c hp (c.box_valid t ht))

#print axioms color_update_safe
end ProofCheck
