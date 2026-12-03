module
public import Proofs.Geometry

@[expose] public noncomputable section
namespace ProofCheck

/-- Conservative subdivision. An unresolved leaf is retained at the depth
limit, including an even-multiplicity root or an identically zero function. -/
def isolateRoots (f : ℝ → ℝ) (K : ℝ) : ℕ → ℝ → ℝ → List (ℝ × ℝ)
  | 0, a, b =>
      if K * ((b - a) / 2) < |f ((a + b) / 2)| then [] else [(a, b)]
  | n + 1, a, b =>
      if K * ((b - a) / 2) < |f ((a + b) / 2)| then []
      else isolateRoots f K n a ((a + b) / 2) ++ isolateRoots f K n ((a + b) / 2) b

lemma midpoint_root_not_excluded (f : ℝ → ℝ) (K a b t : ℝ) (hK : 0 ≤ K)
    (hL : ∀ s t, |f s - f t| ≤ K * |s - t|)
    (ht : t ∈ Set.Icc a b) (hroot : f t = 0) :
    ¬K * ((b - a) / 2) < |f ((a + b) / 2)| := by
  have hmid : |(a + b) / 2 - t| ≤ (b - a) / 2 := by
    apply abs_le.mpr
    constructor <;> linarith [ht.1, ht.2]
  have h := hL ((a + b) / 2) t
  rw [hroot, sub_zero] at h
  exact not_lt_of_ge (le_trans h (mul_le_mul_of_nonneg_left hmid hK))

lemma isolate_roots_complete (f : ℝ → ℝ) (K : ℝ) (hK : 0 ≤ K)
    (hL : ∀ s t, |f s - f t| ≤ K * |s - t|) (n : ℕ) :
    ∀ a b t, t ∈ Set.Icc a b → f t = 0 →
      ∃ I ∈ isolateRoots f K n a b, t ∈ Set.Icc I.1 I.2 := by
  induction n with
  | zero =>
      intro a b t ht hz
      simp only [isolateRoots, ite_eq_right (midpoint_root_not_excluded f K a b t hK hL ht hz)]
      exact ⟨(a, b), by simp, ht⟩
  | succ n ih =>
      intro a b t ht hz
      simp only [isolateRoots, ite_eq_right (midpoint_root_not_excluded f K a b t hK hL ht hz)]
      by_cases hmid : t ≤ (a + b) / 2
      · obtain ⟨I, hI, hIt⟩ := ih a ((a + b) / 2) t ⟨ht.1, hmid⟩ hz
        exact ⟨I, List.mem_append.mpr (Or.inl hI), hIt⟩
      · obtain ⟨I, hI, hIt⟩ := ih ((a + b) / 2) b t ⟨(le_of_not_ge hmid), ht.2⟩ hz
        exact ⟨I, List.mem_append.mpr (Or.inr hI), hIt⟩

lemma isolate_roots_bounds (f : ℝ → ℝ) (K : ℝ) (n : ℕ) :
    ∀ a b, a ≤ b → ∀ I ∈ isolateRoots f K n a b,
      a ≤ I.1 ∧ I.1 ≤ I.2 ∧ I.2 ≤ b ∧ I.2 - I.1 ≤ (b - a) / 2^n := by
  induction n with
  | zero =>
      intro a b hab I hI
      simp only [isolateRoots] at hI
      split_ifs at hI with hc
      · simp at hI
      · have heq : I = (a, b) := by simpa using hI
        subst I
        simp [hab]
  | succ n ih =>
      intro a b hab I hI
      simp only [isolateRoots] at hI
      split_ifs at hI with hc
      · simp at hI
      · rcases List.mem_append.mp hI with hI | hI
        · obtain ⟨ha, horder, hb, hw⟩ := ih a ((a + b) / 2) (by linarith) I hI
          refine ⟨ha, horder, by linarith, ?_⟩
          calc
            I.2 - I.1 ≤ ((a + b) / 2 - a) / 2^n := hw
            _ = (b - a) / 2^(n + 1) := by rw [pow_succ]; ring
        · obtain ⟨ha, horder, hb, hw⟩ := ih ((a + b) / 2) b (by linarith) I hI
          refine ⟨by linarith, horder, hb, ?_⟩
          calc
            I.2 - I.1 ≤ (b - (a + b) / 2) / 2^n := hw
            _ = (b - a) / 2^(n + 1) := by rw [pow_succ]; ring

def firstUnresolved (intervals : List (ℝ × ℝ)) : ℝ :=
  intervals.foldr (fun I t => min I.1 t) 1

lemma firstUnresolved_le (intervals : List (ℝ × ℝ)) (I : ℝ × ℝ)
    (hI : I ∈ intervals) : firstUnresolved intervals ≤ I.1 := by
  induction intervals with
  | nil => simp at hI
  | cons J intervals ih =>
      rcases List.mem_cons.mp hI with h | h
      · subst I
        exact min_le_left _ _
      · exact le_trans (min_le_right _ _) (ih h)

lemma firstUnresolved_bounds (intervals : List (ℝ × ℝ))
    (h : ∀ I ∈ intervals, 0 ≤ I.1) :
    0 ≤ firstUnresolved intervals ∧ firstUnresolved intervals ≤ 1 := by
  induction intervals with
  | nil => norm_num [firstUnresolved]
  | cons I intervals ih =>
      obtain ⟨hlo, hhi⟩ := ih (by intros; exact h _ (by simp_all))
      exact ⟨le_min (h I (by simp)) hlo, le_trans (min_le_right _ _) hhi⟩

def isolatedSafeStep (γ : ℝ) (intervals : List (ℝ × ℝ)) : ℝ :=
  if intervals = [] then 1 else γ * firstUnresolved intervals

lemma isolated_safe_step (f : ℝ → ℝ) (K γ : ℝ) (n : ℕ)
    (hK : 0 ≤ K) (hγ0 : 0 < γ) (hγ1 : γ < 1)
    (hL : ∀ s t, |f s - f t| ≤ K * |s - t|)
    (hnonneg : ∀ t ∈ Set.Icc (0 : ℝ) 1, 0 ≤ f t) (hinit : 0 < f 0) :
    let intervals := isolateRoots f K n 0 1
    let step := isolatedSafeStep γ intervals
    0 ≤ step ∧ step ≤ 1 ∧ ∀ t ∈ Set.Icc (0 : ℝ) step, 0 < f t := by
  dsimp only
  let intervals := isolateRoots f K n 0 1
  have hleft : ∀ I ∈ intervals, 0 ≤ I.1 := by
    intro I hI
    exact (isolate_roots_bounds f K n 0 1 (by norm_num) I hI).1
  obtain ⟨hfirst0, hfirst1⟩ := firstUnresolved_bounds intervals hleft
  have hstep0 : 0 ≤ isolatedSafeStep γ intervals := by
    unfold isolatedSafeStep
    split_ifs <;> positivity
  have hstep1 : isolatedSafeStep γ intervals ≤ 1 := by
    unfold isolatedSafeStep
    split_ifs
    · exact le_rfl
    · nlinarith
  refine ⟨hstep0, hstep1, ?_⟩
  intro t ht
  by_cases ht0 : t = 0
  · simpa [ht0] using hinit
  have htunit : t ∈ Set.Icc (0 : ℝ) 1 := ⟨ht.1, le_trans ht.2 hstep1⟩
  apply lt_of_le_of_ne (hnonneg t htunit)
  intro hz
  obtain ⟨I, hI, hIt⟩ := isolate_roots_complete f K hK hL n 0 1 t htunit hz.symm
  by_cases hempty : intervals = []
  · change I ∈ intervals at hI
    simp [hempty] at hI
  · have hfirst := firstUnresolved_le intervals I hI
    have hts : t ≤ γ * firstUnresolved intervals := by
      have htt : t ≤ isolatedSafeStep γ intervals := ht.2
      simpa only [isolatedSafeStep, ite_eq_right hempty] using htt
    have hpos : 0 < firstUnresolved intervals := by
      by_contra h
      have hzero : firstUnresolved intervals = 0 := le_antisymm (le_of_not_gt h) hfirst0
      rw [hzero, mul_zero] at hts
      exact ht0 (le_antisymm hts ht.1)
    nlinarith [hIt.1]

end ProofCheck
