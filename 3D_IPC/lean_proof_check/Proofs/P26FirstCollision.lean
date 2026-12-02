module
public import Proofs.Geometry

@[expose] public noncomputable section
namespace ProofCheck

abbrev UnitTime := Set.Icc (0 : ℝ) 1

def initialTime : UnitTime := ⟨0, by constructor <;> norm_num⟩

/-!
This Lean file checks the following property: Existence of a first collision on a
continuous finite-pair path.

Statement checked: For finitely many continuous nonnegative pair distances on [0,1], if
all distances are initially positive and a collision occurs, there is a first positive
collision time, some pair has distance zero there, and every pair distance is positive at
every earlier time.

Scope and assumptions: Continuity is required only on the interval itself. Finiteness and
continuity are the conditions used in the revised prose first-collision argument. P07
retains a more general pointwise case proof that does not require selecting a first time.

Lean declaration: `ProofCheck.first_collision_exists`.

Reference: Collision-Free Guarantee / Safety of Parallel Updates / first-collision
argument.
-/
theorem first_collision_exists {Pair : Type*} [Finite Pair]
    (d : Pair → UnitTime → ℝ) (hcont : ∀ p, Continuous (d p))
    (hnonneg : ∀ p t, 0 ≤ d p t) (hinit : ∀ p, 0 < d p initialTime)
    (hhit : ∃ t : UnitTime, ∃ p, d p t = 0) :
    ∃ τ : UnitTime, 0 < (τ : ℝ) ∧ (∃ p, d p τ = 0) ∧
      ∀ t : UnitTime, (t : ℝ) < (τ : ℝ) → ∀ p, 0 < d p t := by
  have hclosed : IsClosed {t : UnitTime | ∃ p, d p t = 0} := by
    have h : IsClosed (⋃ p : Pair, {t : UnitTime | d p t = 0}) :=
      isClosed_iUnion_of_finite (fun p => isClosed_eq (hcont p) continuous_const)
    simpa only [Set.ofPred_exists] using h
  obtain ⟨τ, hτ, hmin⟩ := hclosed.isCompact.exists_isMinOn hhit
    (f := fun t : UnitTime => (t : ℝ)) continuous_subtype_val.continuousOn
  have hne : (τ : ℝ) ≠ 0 := by
    intro heq
    have ht : τ = initialTime := Subtype.ext heq
    obtain ⟨p, hp⟩ := hτ
    rw [ht] at hp
    exact (ne_of_gt (hinit p)) hp
  refine ⟨τ, lt_of_le_of_ne τ.property.1 (Ne.symm hne), hτ, ?_⟩
  intro t ht p
  by_contra h
  have heq : d p t = 0 := le_antisymm (le_of_not_gt h) (hnonneg p t)
  have hle := (isMinOn_iff.mp hmin) t ⟨p, heq⟩
  linarith

#print axioms first_collision_exists
end ProofCheck
