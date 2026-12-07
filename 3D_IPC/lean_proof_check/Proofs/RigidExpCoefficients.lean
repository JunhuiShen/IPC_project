module
public import Proofs.RigidDerivatives
public import Mathlib.Analysis.Calculus.MeanValue
public import Mathlib.Analysis.SpecialFunctions.Trigonometric.Deriv

@[expose] public noncomputable section
namespace ProofCheck

open Asymptotics Filter
open scoped Topology

def rigidExpH (a r : ℝ) : ℝ :=
  if r = 0 then a else Real.sin (a * r) / r

def rigidExpA (a r : ℝ) : ℝ :=
  if r = 0 then -a ^ 3 / 3 else (a * r * Real.cos (a * r) - Real.sin (a * r)) / r ^ 3

def rigidExpB (a r : ℝ) : ℝ :=
  if r = 0 then a ^ 5 / 15 else -a ^ 2 * Real.sin (a * r) / r ^ 3 -
    3 * (a * r * Real.cos (a * r) - Real.sin (a * r)) / r ^ 5

lemma rigidExpH_hasDerivAt (a r : ℝ) (hr : r ≠ 0) :
    HasDerivAt (rigidExpH a) (r * rigidExpA a r) r := by
  have hlin := (hasDerivAt_id r).const_mul a
  have h := ((Real.hasDerivAt_sin (a * r)).comp r hlin).div (hasDerivAt_id r) hr
  have hnear : rigidExpH a =ᶠ[𝓝 r] (fun t => Real.sin (a * t) / t) := by
    filter_upwards [isOpen_compl_singleton.mem_nhds (show r ∈ ({0} : Set ℝ)ᶜ from hr)] with t ht
    exact ite_eq_right ht
  convert h.congr_of_eventuallyEq hnear using 1
  simp only [rigidExpA, ite_eq_right hr, id_eq, mul_one, Function.comp_apply]
  field_simp

lemma rigidExpA_hasDerivAt (a r : ℝ) (hr : r ≠ 0) :
    HasDerivAt (rigidExpA a) (r * rigidExpB a r) r := by
  have hlin := (hasDerivAt_id r).const_mul a
  have hsin := (Real.hasDerivAt_sin (a * r)).comp r hlin
  have hcos := (Real.hasDerivAt_cos (a * r)).comp r hlin
  have h := ((hlin.mul hcos).sub hsin).div ((hasDerivAt_id r).pow 3) (pow_ne_zero 3 hr)
  have hnear : rigidExpA a =ᶠ[𝓝 r] (fun t => (a * t * Real.cos (a * t) - Real.sin (a * t)) / t ^ 3) := by
    filter_upwards [isOpen_compl_singleton.mem_nhds (show r ∈ ({0} : Set ℝ)ᶜ from hr)] with t ht
    exact ite_eq_right ht
  convert h.congr_of_eventuallyEq hnear using 1
  norm_num [rigidExpB, ite_eq_right hr, id, Function.comp_apply, Pi.pow_apply, Pi.mul_apply,
    Pi.sub_apply]
  field_simp
  ring

private lemma littleO_of_derivative {f f' : ℝ → ℝ} {n : ℕ} (h0 : f 0 = 0)
    (hd : ∀ r, HasDerivAt f (f' r) r) (h : f' =o[𝓝 (0 : ℝ)] (fun r => r ^ n)) :
    f =o[𝓝 (0 : ℝ)] (fun r => r ^ (n + 1)) := by
  have hwithin : f' =o[𝓝[Set.univ] (0 : ℝ)] (fun r => (r - 0) ^ n) := by simpa using h
  simpa [h0] using convex_univ.isLittleO_pow_succ_real (Set.mem_univ (0 : ℝ))
    (fun r _ => (hd r).hasDerivWithinAt) hwithin

private lemma sinc_taylor_sin_one :
    (fun r => Real.sin r - r) =o[𝓝 (0 : ℝ)] (fun r => r ^ 1) := by
  apply littleO_of_derivative (f' := fun r => Real.cos r - 1) (n := 0) (by simp)
  · intro r
    exact (Real.hasDerivAt_sin r).sub (hasDerivAt_id r)
  · simp only [pow_zero, isLittleO_one_iff]
    simpa using (Real.continuous_cos.continuousAt (x := (0 : ℝ))).sub_const 1

private lemma sinc_taylor_cos_two :
    (fun r => Real.cos r - (1 - r ^ 2 / 2)) =o[𝓝 (0 : ℝ)] (fun r => r ^ 2) := by
  apply littleO_of_derivative (f' := fun r => -(Real.sin r - r)) (n := 1) (by norm_num)
  · intro r
    have h := (Real.hasDerivAt_cos r).sub
      ((hasDerivAt_const r (1 : ℝ)).sub (((hasDerivAt_id r).pow 2).div_const 2))
    convert h using 1
    · rfl
    · norm_num [id]; ring
  · exact sinc_taylor_sin_one.neg_left

private lemma sinc_taylor_sin_three :
    (fun r => Real.sin r - (r - r ^ 3 / 6)) =o[𝓝 (0 : ℝ)] (fun r => r ^ 3) := by
  apply littleO_of_derivative (f' := fun r => Real.cos r - (1 - r ^ 2 / 2)) (n := 2) (by norm_num)
  · intro r
    have h := (Real.hasDerivAt_sin r).sub
      ((hasDerivAt_id r).sub (((hasDerivAt_id r).pow 3).div_const 6))
    convert h using 1
    · rfl
    · norm_num [id]; ring
  · exact sinc_taylor_cos_two

private lemma sinc_taylor_cos_four :
    (fun r => Real.cos r - (1 - r ^ 2 / 2 + r ^ 4 / 24)) =o[𝓝 (0 : ℝ)] (fun r => r ^ 4) := by
  apply littleO_of_derivative (f' := fun r => -(Real.sin r - (r - r ^ 3 / 6))) (n := 3) (by norm_num)
  · intro r
    have h := (Real.hasDerivAt_cos r).sub
      (((hasDerivAt_const r (1 : ℝ)).sub (((hasDerivAt_id r).pow 2).div_const 2)).add
        (((hasDerivAt_id r).pow 4).div_const 24))
    convert h using 1
    · rfl
    · norm_num [id]; ring
  · exact sinc_taylor_sin_three.neg_left

private lemma sinc_taylor_sin_five :
    (fun r => Real.sin r - (r - r ^ 3 / 6 + r ^ 5 / 120)) =o[𝓝 (0 : ℝ)] (fun r => r ^ 5) := by
  apply littleO_of_derivative (f' := fun r => Real.cos r - (1 - r ^ 2 / 2 + r ^ 4 / 24))
    (n := 4) (by norm_num)
  · intro r
    have h := (Real.hasDerivAt_sin r).sub
      (((hasDerivAt_id r).sub (((hasDerivAt_id r).pow 3).div_const 6)).add
        (((hasDerivAt_id r).pow 5).div_const 120))
    convert h using 1
    · rfl
    · norm_num [id]; ring
  · exact sinc_taylor_cos_four

private lemma sinc_numerator_taylor :
    (fun r => r * Real.cos r - Real.sin r - (-(r ^ 3) / 3 + r ^ 5 / 30))
      =o[𝓝 (0 : ℝ)] (fun r => r ^ 5) := by
  have hc := (isBigO_refl (fun r : ℝ => r) (𝓝 0)).mul_isLittleO sinc_taylor_cos_four
  have hc' : (fun r => r * (Real.cos r - (1 - r ^ 2 / 2 + r ^ 4 / 24)))
      =o[𝓝 (0 : ℝ)] (fun r => r ^ 5) :=
    hc.congr' (EventuallyEq.rfl) (Eventually.of_forall (fun r => by simp [pow_succ, mul_comm]))
  refine (hc'.sub sinc_taylor_sin_five).congr' (Eventually.of_forall fun r => ?_) EventuallyEq.rfl
  dsimp
  ring

private lemma continuousAt_quotient_of_littleO {f : ℝ → ℝ} {n : ℕ} {c : ℝ} (hn : n ≠ 0)
    (h : (fun r => f r - c * r ^ n) =o[𝓝 (0 : ℝ)] (fun r => r ^ n)) :
    ContinuousAt (fun r => if r = 0 then c else f r / r ^ n) 0 := by
  have ht := (tendsto_const_nhds (x := c)).add h.tendsto_div_nhds_zero
  simp only [add_zero] at ht
  change Tendsto _ (𝓝 0) (𝓝 (if (0 : ℝ) = 0 then c else f 0 / 0 ^ n))
  rw [ite_eq_left rfl]
  refine ht.congr' (Eventually.of_forall fun r => ?_)
  by_cases hr : r = 0
  · simp [hr, zero_pow hn]
  · simp only [ite_eq_right hr]
    field_simp
    ring

private lemma rigidExpH_one_zero : ContinuousAt (rigidExpH 1) 0 := by
  have h := continuousAt_quotient_of_littleO (f := Real.sin) (n := 1) (c := 1) (by decide)
    (by simpa only [one_mul, pow_one] using sinc_taylor_sin_one)
  exact h.congr (Eventually.of_forall fun r => by simp [rigidExpH])

private lemma rigidExpA_one_zero : ContinuousAt (rigidExpA 1) 0 := by
  have h := sinc_numerator_taylor.trans_isBigO
    (isLittleO_pow_pow (𝕜 := ℝ) (m := 3) (n := 5) (by decide)).isBigO
  have hpow := (isLittleO_pow_pow (𝕜 := ℝ) (m := 3) (n := 5) (by decide)).const_mul_left (1 / 30 : ℝ)
  have hr : (fun r => r * Real.cos r - Real.sin r - (-1 / 3) * r ^ 3)
      =o[𝓝 (0 : ℝ)] (fun r => r ^ 3) := by
    refine (h.add hpow).congr' (Eventually.of_forall fun r => ?_) EventuallyEq.rfl
    dsimp
    ring
  exact (continuousAt_quotient_of_littleO (by decide) hr).congr
    (Eventually.of_forall fun r => by simp [rigidExpA])

private lemma rigidExpB_one_zero : ContinuousAt (rigidExpB 1) 0 := by
  have hs := (isBigO_refl (fun r : ℝ => r ^ 2) (𝓝 0)).mul_isLittleO sinc_taylor_sin_three
  have hs' : (fun r => r ^ 2 * (Real.sin r - (r - r ^ 3 / 6)))
      =o[𝓝 (0 : ℝ)] (fun r => r ^ 5) :=
    hs.congr' EventuallyEq.rfl (Eventually.of_forall fun r => by ring)
  have hr : (fun r => -(r ^ 2 * Real.sin r) - 3 * (r * Real.cos r - Real.sin r) - (1 / 15) * r ^ 5)
      =o[𝓝 (0 : ℝ)] (fun r => r ^ 5) := by
    refine (hs'.neg_left.sub (sinc_numerator_taylor.const_mul_left 3)).congr'
      (Eventually.of_forall fun r => ?_) EventuallyEq.rfl
    dsimp
    ring
  have h := continuousAt_quotient_of_littleO (by decide) hr
  apply h.congr
  filter_upwards [] with r
  by_cases hr : r = 0
  · simp [hr, rigidExpB]
  · simp only [rigidExpB, ite_eq_right hr, one_pow, one_mul, neg_mul]
    field_simp

lemma rigid_exp_coefficients_continuous (a : ℝ) :
    Continuous (rigidExpH a) ∧ Continuous (rigidExpA a) ∧ Continuous (rigidExpB a) := by
  have hscale (r : ℝ) : rigidExpH a r = a * rigidExpH 1 (a * r) ∧
      rigidExpA a r = a ^ 3 * rigidExpA 1 (a * r) ∧
      rigidExpB a r = a ^ 5 * rigidExpB 1 (a * r) := by
    by_cases ha : a = 0
    · subst a
      by_cases hr : r = 0 <;> simp [rigidExpH, rigidExpA, rigidExpB, hr]
    by_cases hr : r = 0
    · subst r
      simp only [mul_zero, rigidExpH, rigidExpA, rigidExpB, ite_true, one_pow]
      constructor
      · ring
      constructor <;> ring
    have har : a * r ≠ 0 := mul_ne_zero ha hr
    simp only [rigidExpH, rigidExpA, rigidExpB, ite_eq_right hr, ite_eq_right har, one_mul, one_pow, mul_pow]
    constructor
    · field_simp
    constructor <;> field_simp
  have hlin : ContinuousAt (fun r : ℝ => a * r) 0 := continuousAt_const.mul continuousAt_id
  refine ⟨continuous_iff_continuousAt.mpr (fun r => ?_),
    continuous_iff_continuousAt.mpr (fun r => ?_), continuous_iff_continuousAt.mpr (fun r => ?_)⟩
  · by_cases hr : r = 0
    · subst r
      have h := rigidExpH_one_zero.comp_of_eq hlin (mul_zero a)
      exact (continuousAt_const.mul h).congr (Eventually.of_forall fun r => (hscale r).1.symm)
    · exact (rigidExpH_hasDerivAt a r hr).continuousAt
  · by_cases hr : r = 0
    · subst r
      have h := rigidExpA_one_zero.comp_of_eq hlin (mul_zero a)
      exact (continuousAt_const.mul h).congr (Eventually.of_forall fun r => (hscale r).2.1.symm)
    · exact (rigidExpA_hasDerivAt a r hr).continuousAt
  · by_cases hr : r = 0
    · subst r
      have h := rigidExpB_one_zero.comp_of_eq hlin (mul_zero a)
      exact (continuousAt_const.mul h).congr (Eventually.of_forall fun r => (hscale r).2.2.symm)
    · have h : ContinuousAt (fun t : ℝ => -a ^ 2 * Real.sin (a * t) / t ^ 3 -
          3 * (a * t * Real.cos (a * t) - Real.sin (a * t)) / t ^ 5) r := by
        fun_prop (disch := solve_by_elim [pow_ne_zero])
      apply h.congr_of_eventuallyEq
      filter_upwards [isOpen_compl_singleton.mem_nhds (show r ∈ ({0} : Set ℝ)ᶜ from hr)] with t ht
      exact ite_eq_right ht

end ProofCheck
