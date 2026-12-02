module
public import Proofs.Algebra

@[expose] public section
namespace ProofCheck

/-!
This Lean file checks the following property: General cubic expansion of the coplanarity
polynomial.

Statement checked: For arbitrary p,q,r,dp,dq,dr and real t, triple(p+t*dp,q+t*dq,r+t*dr) =
triple(p,q,r) + linearCoeff*t + quadraticCoeff*t^2 + cubicCoeff*t^3, with the coefficient
definitions in Algebra.lean.

Scope and assumptions: No single-moving-vertex assumption is made in this identity. P01
proves the higher-order coefficients vanish under that additional condition.

Lean declaration: `ProofCheck.cubic_coplanarity_expansion`.

Reference: Linear Continuous Collision Detection / Vertex–triangle.
-/
theorem cubic_coplanarity_expansion (p q r dp dq dr : Vec3) (t : ℝ) :
    triple (p + t • dp) (q + t • dq) (r + t • dr) =
      triple p q r + linearCoeff p q r dp dq dr * t +
        quadraticCoeff p q r dp dq dr * t^2 + cubicCoeff dp dq dr * t^3 := by
  dsimp [triple, dot3, cross3, linearCoeff, quadraticCoeff, cubicCoeff]
  ring

#print axioms cubic_coplanarity_expansion
end ProofCheck
