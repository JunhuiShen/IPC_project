module
public import Proofs.Algebra

@[expose] public section
namespace ProofCheck

/-!
This Lean file checks the following property: Complete classification of roots of the
affine coplanarity equation.

Statement checked: The equation d + c*t = 0 holds exactly when either c is nonzero and t =
-d/c, or c = 0 and d = 0. Thus a nonzero c gives one candidate, c = 0 with d nonzero gives
none, and c = d = 0 gives every real t.

Scope and assumptions: An accepted collision additionally requires a time in [0,1] and
primitive containment. Persistent coplanarity requires a separate geometric test.

Lean declaration: `ProofCheck.linear_coplanarity_roots`.

Reference: Linear Continuous Collision Detection / affine coplanarity candidate equation.
-/
theorem linear_coplanarity_roots (d c t : ℝ) :
    d + c * t = 0 ↔ (c ≠ 0 ∧ t = -d / c) ∨ (c = 0 ∧ d = 0) := by
  by_cases hc : c = 0
  · simp [hc]
  · simp only [hc, false_and, or_false, ne_eq, not_false_eq_true, true_and]
    constructor
    · intro h
      apply (eq_div_iff hc).2
      linarith
    · intro h
      have he := (eq_div_iff hc).1 h
      linarith

#print axioms linear_coplanarity_roots
end ProofCheck
