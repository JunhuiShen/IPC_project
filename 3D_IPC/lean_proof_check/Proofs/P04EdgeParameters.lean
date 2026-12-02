module
public import Proofs.Algebra

@[expose] public section
namespace ProofCheck

/-!
This Lean file checks the following property: Correctness of the coplanar nonparallel
supporting-line intersection formulas.

Statement checked: Let e and h be edge directions, w the offset between their starting
points, n = cross3(e,h), and D = dot3(n,n). Assuming triple(e,h,w) = 0 and D is nonzero,
alpha = dot3(cross3(w,h),n)/D and beta = dot3(cross3(w,e),n)/D satisfy alpha*e - beta*h =
w.

Scope and assumptions: This is the supporting-line equation. A segment intersection also
requires alpha and beta to lie in [0,1].

Lean declaration: `ProofCheck.edge_parameters`.

Reference: Linear Continuous Collision Detection / Edge–edge.
-/
theorem edge_parameters (e h w : Vec3)
    (hplane : triple e h w = 0)
    (hden : dot3 (cross3 e h) (cross3 e h) ≠ 0) :
    (dot3 (cross3 w h) (cross3 e h) / dot3 (cross3 e h) (cross3 e h)) • e -
      (dot3 (cross3 w e) (cross3 e h) / dot3 (cross3 e h) (cross3 e h)) • h = w := by
  have identity :
      dot3 (cross3 e h) (cross3 e h) • w =
        dot3 (cross3 w h) (cross3 e h) • e -
        dot3 (cross3 w e) (cross3 e h) • h + triple e h w • cross3 e h := by
    ext i
    fin_cases i <;> simp [triple, dot3, cross3] <;> ring
  rw [hplane, zero_smul, add_zero] at identity
  ext i
  have hi := congrFun identity i
  simp only [Pi.smul_apply, Pi.sub_apply, smul_eq_mul] at hi ⊢
  field_simp
  exact hi.symm

#print axioms edge_parameters
end ProofCheck
