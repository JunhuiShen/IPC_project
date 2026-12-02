module
public import Proofs.SphericalCaps

@[expose] public section
namespace ProofCheck

open scoped RealInnerProductSpace

/-!
This Lean file checks the following property: Conservative spherical-cap coordinate
bounds.

Statement checked: For unit directions u0 and u and theta >= 0, if theta < pi implies
cos(theta) <= inner(u0,u), every coordinate u_k lies between capLower(u0_k,theta) and
capUpper(u0_k,theta), using the stated piecewise formulas and full-sphere bounds when
theta >= pi.

Scope and assumptions: The result proves a universal conservative bound, including theta =
0 and theta >= pi. It does not assert attainment or optimality of the extrema.

Lean declaration: `ProofCheck.spherical_cap_coordinate_bounds`.

Reference: Rigid Body Trust Regions / Spherical-Cap Bounding Boxes / eq:supp_cap_extrema.
-/
theorem spherical_cap_coordinate_bounds (u₀ u : Space)
    (h₀ : ‖u₀‖ = 1) (hu : ‖u‖ = 1) (θ : ℝ) (hθ : 0 ≤ θ)
    (hcap : θ < Real.pi → Real.cos θ ≤ ⟪u₀, u⟫) :
    ∀ k : Fin 3, capLower (u₀ k) θ ≤ u k ∧ u k ≤ capUpper (u₀ k) θ := by
  intro k
  exact cap_coordinate_bounds u₀ u h₀ hu θ hθ hcap k

#print axioms spherical_cap_coordinate_bounds
end ProofCheck
