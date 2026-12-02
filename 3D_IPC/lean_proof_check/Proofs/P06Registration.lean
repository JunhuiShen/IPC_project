module
public import Proofs.Geometry

@[expose] public section
namespace ProofCheck

/-!
This Lean file checks the following lemma: Completeness of pair registration.

Statement checked: For nonempty compact primitives A and B contained in reachable sets R
and S, distance(A,B) <= dhat implies that R intersects the expansion of S by the
axis-aligned cube [-dhat,dhat]^3.

Scope and assumptions: The container inclusions express box validity. The result applies
to both vertex–triangle and edge–edge pairs, using the registration overlap criterion.

Proof correspondence: Realize the minimum distance by two primitive points; use their
reachable-container membership; convert the Euclidean norm bound into coordinate bounds;
obtain the overlap used for registration. These are the vertex–triangle and edge–edge
arguments in one compact-set proof.

Lean declaration: `ProofCheck.registration_complete`.

Reference: Collision-Free Guarantee / Conservative Pair Registration /
`lem:registration_complete`.
-/
theorem registration_complete (A B : Region) (R S : Set Space) (dhat : ℝ)
    (hA : A.points ⊆ R) (hB : B.points ⊆ S) (hd : distance A B ≤ dhat) :
    (R ∩ expandedCube S dhat).Nonempty := by
  obtain ⟨a, ha, b, hb, heq⟩ := distance_attained A B
  refine ⟨a, hA ha, mem_expandedCube_of_norm_le (hB hb) ?_⟩
  exact heq ▸ hd

#print axioms registration_complete
end ProofCheck
