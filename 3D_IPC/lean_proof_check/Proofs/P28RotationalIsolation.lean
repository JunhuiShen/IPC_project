module
public import Proofs.RotationalMotion

@[expose] public noncomputable section
namespace ProofCheck

/-!
This Lean file checks the following property: Conservative root isolation on actual rigid rotation paths.

Statement checked: For finite primitives whose selected vertices follow the stated unit-quaternion rotation arc and whose material offsets have norm at most R, the distance has Lipschitz constant 4*R*abs(Theta). Midpoint subdivision retains every zero in [0,1], returns intervals of width at most 2^(-depth), and gives a collision-free accepted prefix using a safety factor in (0,1) and positive initial distance.

Scope and assumptions: The proof derives the distance bound from quaternion motion and actual convex-hull distances; it assumes no CCD certificate or nondegeneracy. Unresolved intervals are retained and the step may be zero. This is an exact-real reference algorithm, not a verification of the CPU/GPU arithmetic or equivalence to its production search.

Lean declaration: `ProofCheck.rotational_root_isolation`.

Reference: Rigid Body Continuous Collision Detection / Rotational CCD / conservative reference isolation
-/

theorem rotational_root_isolation {n m : ℕ} (q : RotationQuaternion) (axis : Space)
    (Θ R γ : ℝ) (c : Space) (X fixedX : Fin (n + 1) → Space) (Y fixedY : Fin (m + 1) → Space)
    (movingX : Fin (n + 1) → Bool) (movingY : Fin (m + 1) → Bool) (depth : ℕ)
    (hq : ‖q‖ = 1) (ha : ‖axis‖ = 1) (hR : 0 ≤ R)
    (hX : ∀ i, ‖X i‖ ≤ R) (hY : ∀ i, ‖Y i‖ ≤ R)
    (hγ0 : 0 < γ) (hγ1 : γ < 1)
    (hinit : 0 < rotatingPairDistance q axis Θ c X fixedX Y fixedY movingX movingY 0) :
    let d := rotatingPairDistance q axis Θ c X fixedX Y fixedY movingX movingY
    let intervals := isolateRoots d (4 * R * |Θ|) depth 0 1
    let step := isolatedSafeStep γ intervals
    (∀ t ∈ Set.Icc (0 : ℝ) 1, d t = 0 →
      ∃ I ∈ intervals, t ∈ Set.Icc I.1 I.2) ∧
    (∀ I ∈ intervals, 0 ≤ I.1 ∧ I.1 ≤ I.2 ∧ I.2 ≤ 1 ∧ I.2-I.1 ≤ 1/2^depth) ∧
    0 ≤ step ∧ step ≤ 1 ∧ ∀ t ∈ Set.Icc (0 : ℝ) step, 0 < d t := by
  dsimp only
  let d := rotatingPairDistance q axis Θ c X fixedX Y fixedY movingX movingY
  have hK : 0 ≤ 4 * R * |Θ| := by positivity
  have hL : ∀ s t, |d s - d t| ≤ (4 * R * |Θ|) * |s-t| :=
    rotating_pair_lipschitz q axis Θ R c X fixedX Y fixedY movingX movingY hq ha hR hX hY
  refine ⟨?_, ?_, isolated_safe_step d (4*R*|Θ|) γ depth hK hγ0 hγ1 hL ?_ hinit⟩
  · intro t ht hz
    exact isolate_roots_complete d (4*R*|Θ|) hK hL depth 0 1 t ht hz
  · intro I hI
    simpa using isolate_roots_bounds d (4*R*|Θ|) depth 0 1 (by norm_num) I hI
  · intro t _
    exact distance_nonneg _ _

#print axioms rotational_root_isolation
end ProofCheck
