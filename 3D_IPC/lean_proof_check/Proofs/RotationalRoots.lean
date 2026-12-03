module
public import Proofs.P25ArcFirstExit
public import Mathlib.Analysis.SpecialFunctions.Trigonometric.Complex
public import Mathlib.Algebra.QuadraticDiscriminant

@[expose] public noncomputable section
namespace ProofCheck

def rotationEquation (A B C Θ s : ℝ) : ℝ :=
  A * Real.cos (s * Θ) + B * Real.sin (s * Θ) + C

def rotationCandidates (A B C Θ : ℝ) : Finset ℝ := by
  classical
  let φ := arcPhase A B
  let δ := Real.arccos (-C / arcMagnitude A B)
  exact (((Finset.Icc (-2 : ℤ) 2).image (fun (k : ℤ) => (φ + δ + 2 * (k : ℝ) * Real.pi) / Θ)) ∪
    ((Finset.Icc (-2 : ℤ) 2).image (fun (k : ℤ) => (φ - δ + 2 * (k : ℝ) * Real.pi) / Θ))).filter
      (fun s => s ∈ Set.Icc (0 : ℝ) 1)

/-- `none` denotes persistent coplanarity, which must be sent to a geometric
fallback. `some ∅` denotes a certified empty scalar root set. -/
def rotationalRoots (A B C Θ : ℝ) : Option (Finset ℝ) :=
  if Θ = 0 then (if A + C = 0 then none else some ∅)
  else if arcMagnitude A B = 0 then (if C = 0 then none else some ∅)
  else if arcMagnitude A B < |C| then some ∅
  else some (rotationCandidates A B C Θ)

lemma rotation_phasor (A B u : ℝ) (hM : arcMagnitude A B ≠ 0) :
    A * Real.cos u + B * Real.sin u =
      arcMagnitude A B * Real.cos (u - arcPhase A B) := by
  have hz : (⟨A, B⟩ : ℂ) ≠ 0 := norm_ne_zero_iff.mp hM
  unfold arcPhase
  rw [Real.cos_sub, Complex.cos_arg hz, Complex.sin_arg]
  dsimp [arcMagnitude]
  field_simp

lemma rotation_equation_bound (A B C Θ s : ℝ) :
    rotationEquation A B C Θ s = 0 → |C| ≤ arcMagnitude A B := by
  intro h
  by_cases hM : arcMagnitude A B = 0
  · have hz : (⟨A, B⟩ : ℂ) = 0 := norm_eq_zero.mp hM
    have hA := congrArg Complex.re hz
    have hB := congrArg Complex.im hz
    simp only [Complex.zero_re, Complex.zero_im] at hA hB
    simp [rotationEquation, hA, hB] at h
    simp [h, hM]
  · have heq : C = -(arcMagnitude A B * Real.cos (s * Θ - arcPhase A B)) := by
      rw [rotationEquation, rotation_phasor A B (s * Θ) hM] at h
      linarith
    rw [heq, abs_neg, abs_mul, abs_of_nonneg (show 0 ≤ arcMagnitude A B from norm_nonneg _)]
    simpa only [mul_one] using mul_le_mul_of_nonneg_left
      (Real.abs_cos_le_one (s * Θ - arcPhase A B)) (show 0 ≤ arcMagnitude A B from norm_nonneg _)

lemma rotation_candidates_complete (A B C Θ s : ℝ)
    (hΘ : 0 < Θ) (hΘπ : Θ < 2 * Real.pi)
    (hM : arcMagnitude A B ≠ 0) (hC : |C| ≤ arcMagnitude A B)
    (hs : s ∈ Set.Icc (0 : ℝ) 1) :
    rotationEquation A B C Θ s = 0 ↔ s ∈ rotationCandidates A B C Θ := by
  classical
  let M := arcMagnitude A B
  let φ := arcPhase A B
  let δ := Real.arccos (-C / M)
  have hMpos : 0 < M := lt_of_le_of_ne (norm_nonneg _) (Ne.symm hM)
  have hr : -1 ≤ -C / M ∧ -C / M ≤ 1 := by
    constructor
    · apply (le_div_iff₀ hMpos).2
      linarith [(abs_le.mp hC).2]
    · apply (div_le_iff₀ hMpos).2
      linarith [(abs_le.mp hC).1]
  have hδcos : Real.cos δ = -C / M := Real.cos_arccos hr.1 hr.2
  have hδ0 : 0 ≤ δ := Real.arccos_nonneg _
  have hδπ : δ ≤ Real.pi := Real.arccos_le_pi _
  have hφlo : -Real.pi < φ := Complex.neg_pi_lt_arg _
  have hφhi : φ ≤ Real.pi := Complex.arg_le_pi _
  have hscalar : rotationEquation A B C Θ s = 0 ↔
      Real.cos δ = Real.cos (s * Θ - φ) := by
    rw [rotationEquation, rotation_phasor A B (s * Θ) hM, hδcos]
    change M * Real.cos (s * Θ - φ) + C = 0 ↔ -C / M = _
    constructor
    · intro h
      apply (div_eq_iff hM).2
      linarith
    · intro h
      have heq := (div_eq_iff hM).1 h
      linarith
  have ht0 : 0 ≤ s * Θ := mul_nonneg hs.1 hΘ.le
  have htπ : s * Θ < 2 * Real.pi :=
    lt_of_le_of_lt (by nlinarith [hs.2] : s * Θ ≤ Θ) hΘπ
  constructor
  · intro heq
    obtain ⟨k, hk | hk⟩ := Real.cos_eq_cos_iff.mp (hscalar.mp heq)
    all_goals
      have hklo : (-2 : ℤ) ≤ k := by
        by_contra h
        have hki : k ≤ -3 := by omega
        have hkr : (k : ℝ) ≤ -3 := by exact_mod_cast hki
        nlinarith [Real.pi_pos]
      have hkhi : k ≤ (2 : ℤ) := by
        by_contra h
        have hki : 3 ≤ k := by omega
        have hkr : (3 : ℝ) ≤ k := by exact_mod_cast hki
        nlinarith [Real.pi_pos]
      apply Finset.mem_filter.mpr
      refine ⟨?_, hs⟩
    · apply Finset.mem_union.mpr
      left
      apply Finset.mem_image.mpr
      refine ⟨k, Finset.mem_Icc.mpr ⟨hklo, hkhi⟩, ?_⟩
      apply (div_eq_iff hΘ.ne').2
      dsimp [φ, δ, M] at hk ⊢
      linarith
    · apply Finset.mem_union.mpr
      right
      apply Finset.mem_image.mpr
      refine ⟨k, Finset.mem_Icc.mpr ⟨hklo, hkhi⟩, ?_⟩
      apply (div_eq_iff hΘ.ne').2
      dsimp [φ, δ, M] at hk ⊢
      linarith
  · intro h
    obtain ⟨h, _⟩ := Finset.mem_filter.mp h
    apply hscalar.mpr
    apply Real.cos_eq_cos_iff.mpr
    rcases Finset.mem_union.mp h with h | h
    all_goals
      obtain ⟨k, _, hk⟩ := Finset.mem_image.mp h
      have heq := (div_eq_iff hΘ.ne').1 hk
      refine ⟨k, ?_⟩
    · left
      dsimp [φ, δ, M] at *
      linarith
    · right
      dsimp [φ, δ, M] at *
      linarith

lemma rotational_roots_correct (A B C Θ : ℝ) (hΘ : 0 ≤ Θ)
    (hΘπ : Θ < 2 * Real.pi) (s : ℝ) (hs : s ∈ Set.Icc (0 : ℝ) 1) :
    rotationEquation A B C Θ s = 0 ↔
      match rotationalRoots A B C Θ with
      | none => True
      | some roots => s ∈ roots := by
  classical
  unfold rotationalRoots
  split_ifs with hz hconst hM hC hlarge
  · simp [rotationEquation, hz, hconst]
  · simp [rotationEquation, hz, hconst]
  · have hzero : (⟨A, B⟩ : ℂ) = 0 := norm_eq_zero.mp hM
    have ha : A = 0 := congrArg Complex.re hzero
    have hb : B = 0 := congrArg Complex.im hzero
    simp [rotationEquation, ha, hb, hC]
  · have hzero : (⟨A, B⟩ : ℂ) = 0 := norm_eq_zero.mp hM
    have ha : A = 0 := congrArg Complex.re hzero
    have hb : B = 0 := congrArg Complex.im hzero
    simp [rotationEquation, ha, hb, hC]
  · have hn : rotationEquation A B C Θ s ≠ 0 :=
      fun h => (not_le_of_gt hlarge) (rotation_equation_bound A B C Θ s h)
    simp [hn]
  · exact rotation_candidates_complete A B C Θ s (lt_of_le_of_ne hΘ (Ne.symm hz))
      hΘπ hM (le_of_not_gt hlarge) hs

def quadraticRoots (a b c : ℝ) : Option (Finset ℝ) := by
  classical
  exact if a = 0 then
    (if b = 0 then (if c = 0 then none else some ∅) else some {-c / b})
  else if b^2 - 4*a*c < 0 then some ∅
  else some {(-b + Real.sqrt (b^2 - 4*a*c)) / (2*a),
    (-b - Real.sqrt (b^2 - 4*a*c)) / (2*a)}

lemma quadratic_roots_correct (a b c x : ℝ) :
    a*x^2 + b*x + c = 0 ↔
      match quadraticRoots a b c with
      | none => True
      | some roots => x ∈ roots := by
  classical
  unfold quadraticRoots
  split_ifs with ha hb hc hD
  · simp [ha, hb, hc]
  · simp [ha, hb, hc]
  · simp only [ha, zero_mul, zero_add, Finset.mem_singleton]
    constructor
    · intro h
      apply (eq_div_iff hb).2
      linarith
    · intro h
      have hmul := (eq_div_iff hb).1 h
      linarith
  · have hn : a*x^2 + b*x + c ≠ 0 := by
      intro h
      have hsq : b^2 - 4*a*c = (2*a*x+b)^2 := by
        calc
          _ = (2*a*x+b)^2 - 4*a*(a*x^2+b*x+c) := by ring
          _ = _ := by rw [h]; ring
      nlinarith [sq_nonneg (2*a*x+b)]
    simp [hn]
  · have hd : discrim a b c = Real.sqrt (b^2 - 4*a*c) * Real.sqrt (b^2 - 4*a*c) := by
      rw [Real.mul_self_sqrt (le_of_not_gt hD)]
      rfl
    simpa [pow_two] using quadratic_eq_zero_iff ha hd x

end ProofCheck
