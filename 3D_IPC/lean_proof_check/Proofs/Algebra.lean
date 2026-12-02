module
public import Mathlib.Basic.Real.Basic
public import Mathlib.Data.Fin.VecNotation
public import Mathlib.Tactic

@[expose] public section

/-! Shared coordinate definitions for the exact-arithmetic CCD derivations. -/
namespace ProofCheck

abbrev Vec3 := Fin 3 → ℝ

def dot3 (a b : Vec3) : ℝ := a 0 * b 0 + a 1 * b 1 + a 2 * b 2

def cross3 (a b : Vec3) : Vec3 :=
  ![a 1 * b 2 - a 2 * b 1,
    a 2 * b 0 - a 0 * b 2,
    a 0 * b 1 - a 1 * b 0]

def triple (a b c : Vec3) : ℝ := dot3 (cross3 a b) c

def cubicCoeff (dp dq dr : Vec3) : ℝ := triple dp dq dr

def quadraticCoeff (p q r dp dq dr : Vec3) : ℝ :=
  triple dp dq r + triple dp q dr + triple p dq dr

def linearCoeff (p q r dp dq dr : Vec3) : ℝ :=
  triple dp q r + triple p dq r + triple p q dr

/-- The four possibilities induced by at most one moving original vertex.
The last case is motion of the common triangle anchor: dp = dq = dr. -/
def OneMovingVertex (dp dq dr : Vec3) : Prop :=
  (dp = 0 ∧ dq = 0) ∨ (dq = 0 ∧ dr = 0) ∨
  (dp = 0 ∧ dr = 0) ∨ (dp = dq ∧ dq = dr)

end ProofCheck
