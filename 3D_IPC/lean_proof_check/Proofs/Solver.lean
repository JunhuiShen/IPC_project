module
public import Proofs.Geometry

@[expose] public section

/-! Explicit interface between the geometric proofs and an optimization solver.
`locality` says that a pair's distance depends only on its incident vertices.
The CCD assumption below is the manuscript's conservative-query contract,
including the actual translational and rotational paths of rigid bodies. -/
namespace ProofCheck

abbrev Config (Vertex : Type*) := Vertex → Space

structure CollisionModel (Vertex Pair : Type*) where
  support : Pair → Finset Vertex
  pairDistance : Pair → Config Vertex → ℝ
  nonnegative : ∀ p x, 0 ≤ pairDistance p x
  locality : ∀ p x y, (∀ i ∈ support p, x i = y i) →
    pairDistance p x = pairDistance p y

/-- A mesh primitive pair, restricted by the caller to its admissible pairs.
Arity indices 0, 1, 2 represent a vertex, edge, triangle respectively. -/
structure PrimitivePair (Vertex : Type*) where
  leftArity : ℕ
  rightArity : ℕ
  leftVertex : Fin (leftArity + 1) → Vertex
  rightVertex : Fin (rightArity + 1) → Vertex

/-- Concrete Euclidean mesh geometry instantiates the abstract solver interface;
the locality property is proved from incident vertex membership. -/
noncomputable def geometricCollisionModel {Vertex Pair : Type*} [DecidableEq Vertex]
    (pairs : Pair → PrimitivePair Vertex) : CollisionModel Vertex Pair where
  support p := Finset.univ.image (pairs p).leftVertex ∪ Finset.univ.image (pairs p).rightVertex
  pairDistance p x := distance
    (primitiveRegion (fun i => x ((pairs p).leftVertex i)))
    (primitiveRegion (fun i => x ((pairs p).rightVertex i)))
  nonnegative p x := distance_nonneg _ _
  locality := by
    intro p x y hagree
    have hl : (fun i => x ((pairs p).leftVertex i)) =
        (fun i => y ((pairs p).leftVertex i)) := by
      funext i
      apply hagree
      exact Finset.mem_union_left _ (Finset.mem_image.mpr ⟨i, Finset.mem_univ i, rfl⟩)
    have hr : (fun i => x ((pairs p).rightVertex i)) =
        (fun i => y ((pairs p).rightVertex i)) := by
      funext i
      apply hagree
      exact Finset.mem_union_right _ (Finset.mem_image.mpr ⟨i, Finset.mem_univ i, rfl⟩)
    rw [hl, hr]

def CollisionFree {Vertex Pair : Type*} (M : CollisionModel Vertex Pair)
    (x : Config Vertex) : Prop := ∀ p, 0 < M.pairDistance p x

def BoxValid {Vertex : Type*} (boxes : Vertex → Set Space) (x : Config Vertex) : Prop :=
  ∀ i, x i ∈ boxes i

noncomputable def singleBlockPath {Vertex Block : Type*} [DecidableEq Block]
    (β : Vertex → Block) (x : Config Vertex) (path : ℝ → Config Vertex)
    (b : Block) (t : ℝ) : Config Vertex :=
  fun i => if β i = b then path t i else x i

structure ColorUpdateConditions {Vertex Pair Block : Type*} [DecidableEq Block]
    (M : CollisionModel Vertex Pair) (β : Vertex → Block)
    (x : Config Vertex) (path : ℝ → Config Vertex) where
  boxes : Vertex → Set Space
  retained : Set Pair
  color : Set Block
  activation : ℝ
  activation_nonneg : 0 ≤ activation
  start : path 0 = x
  box_valid : ∀ t ∈ Set.Icc (0 : ℝ) 1, BoxValid boxes (path t)
  complete : ∀ y, BoxValid boxes y → ∀ p,
    M.pairDistance p y ≤ activation → p ∈ retained
  fixed : ∀ t ∈ Set.Icc (0 : ℝ) 1, ∀ i, β i ∉ color → path t i = x i
  coloring : ∀ p ∈ retained, ∀ i ∈ M.support p, ∀ j ∈ M.support p,
    β i ∈ color → β j ∈ color → β i = β j
  ccd : ∀ p ∈ retained, ∀ b ∈ color,
    (∃ i ∈ M.support p, β i = b) → ∀ t ∈ Set.Icc (0 : ℝ) 1,
      0 < M.pairDistance p (singleBlockPath β x path b t)

/-- Uniform completeness has a uniform contrapositive: an unretained pair
is separated by more than the activation distance at every box-valid state.
This uses no CCD premise and is not restricted to the rebuild configuration. -/
theorem unretained_pair_separated {Vertex Pair Block : Type*} [DecidableEq Block]
    (M : CollisionModel Vertex Pair) (β : Vertex → Block)
    (x : Config Vertex) (path : ℝ → Config Vertex)
    (c : ColorUpdateConditions M β x path) {p : Pair} (hp : p ∉ c.retained)
    {y : Config Vertex} (hy : BoxValid c.boxes y) :
    c.activation < M.pairDistance p y := by
  exact lt_of_not_ge (fun h => hp (c.complete y hy p h))

/-- A retained pair with an updated incident block has exactly the same
geometry along the simultaneous color path as along that block's isolated
path. This equality is derived from coloring and vertex locality, without
assuming the simultaneous path is safe. -/
theorem color_update_pair_locality {Vertex Pair Block : Type*} [DecidableEq Block]
    (M : CollisionModel Vertex Pair) (β : Vertex → Block)
    (x : Config Vertex) (path : ℝ → Config Vertex)
    (c : ColorUpdateConditions M β x path) {p : Pair} (hp : p ∈ c.retained)
    {b : Block} (hb : b ∈ c.color) (hinc : ∃ i ∈ M.support p, β i = b)
    (t : ℝ) (ht : t ∈ Set.Icc (0 : ℝ) 1) :
    M.pairDistance p (path t) =
      M.pairDistance p (singleBlockPath β x path b t) := by
  classical
  obtain ⟨i, hi, rfl⟩ := hinc
  apply M.locality
  intro j hj
  by_cases hcj : β j ∈ c.color
  · have heq := c.coloring p hp j hj i hi hcj hb
    simp [singleBlockPath, heq]
  · have hneq : β j ≠ β i := by
      intro heq
      apply hcj
      rwa [heq]
    simpa [singleBlockPath, hneq] using c.fixed t ht j hcj

end ProofCheck
