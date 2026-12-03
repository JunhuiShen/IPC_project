module
public import Proofs.RigidDerivatives
public import Mathlib.LinearAlgebra.Matrix.Trace

@[expose] public noncomputable section
namespace ProofCheck
open scoped RealInnerProductSpace

abbrev RigidMatrix := Matrix (Fin 3) (Fin 3) ℝ

def secondMoment {ι : Type*} [Fintype ι] (m : ι → ℝ) (X : ι → Space) : RigidMatrix :=
  ∑ i, m i • Matrix.vecMulVec (X i).ofLp (X i).ofLp

lemma second_moment_trace_pair {ι : Type*} [Fintype ι]
    (m : ι → ℝ) (X : ι → Space) (A B : RigidMatrix) :
    Matrix.trace (A * secondMoment m X * B.transpose) =
      ∑ i, m i * ⟪WithLp.toLp 2 (A.mulVec (X i).ofLp),
        WithLp.toLp 2 (B.mulVec (X i).ofLp)⟫ := by
  classical
  simp only [secondMoment, Matrix.mul_sum, Matrix.sum_mul, Matrix.trace_sum]
  apply Finset.sum_congr rfl
  intro i _
  rw [Matrix.mul_smul, Matrix.smul_mul, Matrix.trace_smul, Matrix.mul_vecMulVec,
    Matrix.vecMulVec_mul, Matrix.trace_vecMulVec, Matrix.vecMul_transpose]
  simp only [smul_eq_mul, PiLp.inner_apply, dotProduct]
  congr 1
  apply Finset.sum_congr rfl
  intro j _
  simp [mul_comm]

def quaternionRotationMatrix (q : RotationQuaternion) : RigidMatrix :=
  fun i j => rotate q (EuclideanSpace.single j 1) i

lemma rotation_matrix_action (q : RotationQuaternion) (X : Space) :
    WithLp.toLp 2 ((quaternionRotationMatrix q).mulVec X.ofLp) = rotate q X := by
  ext i
  fin_cases i <;>
    simp [quaternionRotationMatrix, Matrix.mulVec, dotProduct, Fin.sum_univ_three,
      rotate, pureVector, vectorPart, EuclideanSpace.single] <;> ring

lemma rotation_moment_energy {ι : Type*} [Fintype ι] (m : ι → ℝ) (X : ι → Space)
    (q : RotationQuaternion) (P : RigidMatrix) :
    (∑ i, m i * halfSquaredNorm (rotate q (X i) - WithLp.toLp 2 (P.mulVec (X i).ofLp))) =
      (1 / 2 : ℝ) * Matrix.trace ((quaternionRotationMatrix q - P) * secondMoment m X *
        (quaternionRotationMatrix q - P).transpose) := by
  rw [second_moment_trace_pair, Finset.mul_sum]
  apply Finset.sum_congr rfl
  intro i _
  have hv : WithLp.toLp 2 ((quaternionRotationMatrix q - P).mulVec (X i).ofLp) =
      rotate q (X i) - WithLp.toLp 2 (P.mulVec (X i).ofLp) := by
    rw [Matrix.sub_mulVec]
    change WithLp.toLp 2 ((quaternionRotationMatrix q).mulVec (X i).ofLp) -
      WithLp.toLp 2 (P.mulVec (X i).ofLp) = _
    rw [rotation_matrix_action]
  rw [hv, real_inner_self_eq_norm_sq]
  unfold halfSquaredNorm
  ring

end ProofCheck
