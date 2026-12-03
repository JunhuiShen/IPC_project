module
public import Proofs.RotationalGeometry

@[expose] public noncomputable section
namespace ProofCheck

/-!
This Lean file checks the following property: Complete rotational scalar candidate roots.

Statement checked: For 0 <= Theta < 2*pi, rotationalRoots classifies every zero of A*cos(s*Theta)+B*sin(s*Theta)+C on [0,1], including zero motion, zero amplitude, tangency, and persistent coplanarity. quadraticRoots likewise classifies every real zero of a*x^2+b*x+c, including all affine and constant cases.

Scope and assumptions: These are complete scalar candidate sets in exact real arithmetic. A none result denotes a persistent equation and must not be interpreted as no collision. The supporting checks derive the plane equation, the axial parameter, and the radial quadratic. P28 supplies a conservative reference isolator for the actual finite primitives.

Lean declaration: `ProofCheck.rotational_candidate_roots`.

Reference: Rigid Body Continuous Collision Detection / Rotational CCD / eq:supp_rotation_roots and eq:supp_rotation_radial
-/

theorem rotational_candidate_roots (A B C Θ : ℝ) (hΘ : 0 ≤ Θ)
    (hΘπ : Θ < 2 * Real.pi) :
    (∀ s ∈ Set.Icc (0 : ℝ) 1, rotationEquation A B C Θ s = 0 ↔
      match rotationalRoots A B C Θ with
      | none => True
      | some roots => s ∈ roots) ∧
    (∀ a b c x : ℝ, a*x^2 + b*x + c = 0 ↔
      match quadraticRoots a b c with
      | none => True
      | some roots => x ∈ roots) :=
  ⟨fun s hs => rotational_roots_correct A B C Θ hΘ hΘπ s hs, quadratic_roots_correct⟩

#print axioms rotational_candidate_roots
#print axioms circular_plane_equation
#print axioms axial_parameter
#print axioms radial_quadratic
#print axioms axial_radial_reduction
end ProofCheck
