module
public import Proofs.Geometry
public import Mathlib.Analysis.SpecialFunctions.Complex.Arg

@[expose] public noncomputable section
namespace ProofCheck

def arcMagnitude (A B : ℝ) : ℝ := ‖(⟨A, B⟩ : ℂ)‖

/-- Complex.arg(A+iB) is the atan2(B,A) phase; A is positive below. -/
def arcPhase (A B : ℝ) : ℝ := Complex.arg ⟨A, B⟩

def arcExit (A B c₀ : ℝ) : ℝ := arcPhase A B + Real.arccos (c₀ / arcMagnitude A B)

def arcClip (A B c₀ Θ : ℝ) : ℝ :=
  if Θ = 0 then 1 else min 1 (2 * arcExit A B c₀ / Θ)

/-!
This Lean file checks the following property: Containment of the first-exit-clipped
trigonometric arc.

Statement checked: For c0 > 0, A >= c0 and Theta >= 0, set M = sqrt(A^2+B^2), phi =
atan2(B,A) and sTR = min(1,2*(phi+arccos(c0/M))/Theta), with sTR = 1 for zero motion. Then
sTR lies in [0,1] and A*cos(s*Theta/2)+B*sin(s*Theta/2) >= c0 for every s in [0,sTR].

Scope and assumptions: The amplitude is the complex norm and the phase is
Complex.arg(A+iB), which implements the stated atan2 branch when A is positive. The safe
prefix is proved from these definitions and trigonometric inequalities.

Lean declaration: `ProofCheck.first_exit_arc_prefix`.

Reference: Rigid Body Trust Regions / Angular Trust Region Step Size Limitation /
eq:supp_arc_clip.
-/
theorem first_exit_arc_prefix (A B c₀ Θ : ℝ) (hc : 0 < c₀)
    (hA : c₀ ≤ A) (hΘ : 0 ≤ Θ) :
    0 ≤ arcClip A B c₀ Θ ∧ arcClip A B c₀ Θ ≤ 1 ∧
      ∀ s ∈ Set.Icc (0 : ℝ) (arcClip A B c₀ Θ),
        c₀ ≤ A * Real.cos (s * Θ / 2) + B * Real.sin (s * Θ / 2) := by
  by_cases hzero : Θ = 0
  · subst Θ
    simp only [arcClip, Set.mem_Icc]
    refine ⟨by norm_num, le_rfl, ?_⟩
    intro s _
    simpa using hA
  have hΘpos : 0 < Θ := lt_of_le_of_ne hΘ (Ne.symm hzero)
  let z : ℂ := ⟨A, B⟩
  let M := arcMagnitude A B
  let φ := arcPhase A B
  let δ := Real.arccos (c₀ / M)
  have hApos : 0 < A := lt_of_lt_of_le hc hA
  have hz : z ≠ 0 := by
    intro h
    have h' := congrArg Complex.re h
    change A = 0 at h'
    linarith
  have hM : 0 < M := norm_pos_iff.mpr hz
  have hAM : A ≤ M := le_trans (le_abs_self A) (Complex.abs_re_le_norm z)
  have hrpos : 0 < c₀ / M := div_pos hc hM
  have hrle : c₀ / M ≤ 1 := (div_le_one hM).2 (le_trans hA hAM)
  have hcosφ : Real.cos φ = A / M := Complex.cos_arg hz
  have hsinφ : Real.sin φ = B / M := Complex.sin_arg z
  have hφabs : |φ| < Real.pi / 2 :=
    Complex.abs_arg_lt_pi_div_two_iff.mpr (Or.inl hApos)
  have hφπ : |φ| ≤ Real.pi := by linarith [Real.pi_pos]
  have hδ0 : 0 ≤ δ := Real.arccos_nonneg _
  have hδπ : δ ≤ Real.pi := Real.arccos_le_pi _
  have hcosδ : Real.cos δ = c₀ / M :=
    Real.cos_arccos (by linarith) hrle
  have hφδ : |φ| ≤ δ := by
    calc
      |φ| = Real.arccos (Real.cos φ) := by
        rw [← Real.cos_abs φ, Real.arccos_cos (abs_nonneg φ) hφπ]
      _ = Real.arccos (A / M) := by rw [hcosφ]
      _ ≤ δ := Real.arccos_le_arccos (div_le_div_of_nonneg_right hA hM.le)
  have hexit : 0 ≤ arcExit A B c₀ := by
    change 0 ≤ φ + δ
    linarith [(abs_le.mp hφδ).1]
  have hclip0 : 0 ≤ arcClip A B c₀ Θ := by
    simp only [arcClip, ite_eq_right hzero]
    exact le_min (by norm_num) (div_nonneg (by linarith) hΘpos.le)
  have hclip1 : arcClip A B c₀ Θ ≤ 1 := by
    simp only [arcClip, ite_eq_right hzero]
    exact min_le_left _ _
  have hclipExit : arcClip A B c₀ Θ ≤ 2 * arcExit A B c₀ / Θ := by
    simp only [arcClip, ite_eq_right hzero]
    exact min_le_right _ _
  have hphasor (u : ℝ) : A * Real.cos u + B * Real.sin u = M * Real.cos (u - φ) := by
    rw [Real.cos_sub, hcosφ, hsinφ]
    field_simp
  refine ⟨hclip0, hclip1, ?_⟩
  intro s hs
  have hsExit := le_trans hs.2 hclipExit
  have hmul := (le_div_iff₀ hΘpos).1 hsExit
  have hu0 : 0 ≤ s * Θ / 2 := div_nonneg (mul_nonneg hs.1 hΘ) (by norm_num)
  have huexit : s * Θ / 2 ≤ φ + δ := by
    change s * Θ ≤ 2 * (φ + δ) at hmul
    linarith
  have habs : |s * Θ / 2 - φ| ≤ δ := by
    apply abs_le.mpr
    constructor <;> linarith [(abs_le.mp hφδ).1, (abs_le.mp hφδ).2]
  have hcos := Real.cos_le_cos_of_nonneg_of_le_pi
    (abs_nonneg (s * Θ / 2 - φ)) hδπ habs
  rw [Real.cos_abs, hcosδ] at hcos
  rw [hphasor]
  have hscale := mul_le_mul_of_nonneg_left hcos hM.le
  have hcancel : M * (c₀ / M) = c₀ := by field_simp
  rwa [hcancel] at hscale

#print axioms first_exit_arc_prefix
end ProofCheck
