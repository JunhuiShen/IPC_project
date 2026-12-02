module
public import Proofs.P07ColorUpdate

@[expose] public section
namespace ProofCheck

/-!
This Lean file checks the following theorem: Collision-free invariant.

Statement checked: If the initial configuration is collision-free, each color-update path
has a ColorUpdateConditions certificate, and each path ends at the next iterate, then
every iterate and every intermediate point of every update path is collision-free.

Scope and assumptions: Boxes, pair sets, colors and step sizes may vary between updates.
The proof applies color_update_safe by induction; it assumes the CCD and enclosure
conditions in each certificate.

Proof correspondence: Flatten the ordered color updates of all sweeps into an index k. The
base case is the assumed safe initial configuration. The induction step applies P07, then
identifies the endpoint with the next iterate. Finally apply P07 at every intermediate
time. Rebuilding boxes, registration or colors is represented by changing the certificate
while keeping the linked configuration fixed.

Lean declaration: `ProofCheck.collision_free_invariant`.

Reference: Collision-Free Guarantee / Safety of Parallel Updates /
`thm:collision_free_invariant`.
-/
theorem collision_free_invariant {Vertex Pair Block : Type*} [DecidableEq Block]
    (M : CollisionModel Vertex Pair) (β : Vertex → Block)
    (x : ℕ → Config Vertex) (paths : ℕ → ℝ → Config Vertex)
    (cert : ∀ k, ColorUpdateConditions M β (x k) (paths k))
    (hend : ∀ k, paths k 1 = x (k + 1)) (h0 : CollisionFree M (x 0)) :
    (∀ k, CollisionFree M (x k)) ∧
      ∀ k t, t ∈ Set.Icc (0 : ℝ) 1 → CollisionFree M (paths k t) := by
  -- The sweep/color indices in the text are flattened into ordered updates k.
  have hi : ∀ k, CollisionFree M (x k) := by
    intro k
    induction k with
    | zero => exact h0  -- Base case: the assumed safe initial configuration.
    | succ k ih =>
      -- Induction step: apply the one-color lemma to this certified update.
      have hs := color_update_safe M β (x k) (paths k) ih (cert k) 1
        (show (1 : ℝ) ∈ Set.Icc 0 1 by constructor <;> norm_num)
      simpa only [hend k] using hs
  -- The same lemma establishes safety at every intermediate path parameter.
  exact ⟨hi, fun k t ht => color_update_safe M β (x k) (paths k) (hi k) (cert k) t ht⟩

#print axioms collision_free_invariant
end ProofCheck
