module
public import Proofs.Algebra

@[expose] public section
namespace ProofCheck

/-!
This Lean file checks the following property: Affine coplanarity for rigid translational
CCD.

Statement checked: A triangle whose vertices share one translation keeps both edge
directions fixed; its coplanarity polynomial against a fixed vertex is affine and uses the
inverse relative translation. An edge whose endpoints share one translation also gives an
affine coplanarity polynomial against a fixed edge.

Scope and assumptions: The result checks the exact signed-volume identities.
Finite-primitive intersection classification and conservative handling of degeneracy
remain separate requirements.

Lean declaration: `ProofCheck.rigid_translation_coplanarity`.

Reference: Rigid Body Continuous Collision Detection / Translational CCD.
-/
theorem rigid_translation_coplanarity (x a b c d v : Vec3) (t : ℝ) :
    (triple ((b + t • v) - (a + t • v)) ((c + t • v) - (a + t • v))
      (x - (a + t • v)) =
      triple (b - a) (c - a) (x - a) - t * triple (b - a) (c - a) v) ∧
    (triple ((b + t • v) - (a + t • v)) (d - c) (c - (a + t • v)) =
      triple (b - a) (d - c) (c - a) - t * triple (b - a) (d - c) v) := by
  constructor <;> dsimp [triple, dot3, cross3] <;> ring

#print axioms rigid_translation_coplanarity
end ProofCheck
