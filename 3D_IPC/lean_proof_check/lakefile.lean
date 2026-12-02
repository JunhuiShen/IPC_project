import Lake
open Lake DSL

package lean_proof_check where
  leanOptions := #[⟨`autoImplicit, false⟩]

require mathlib from git
  "https://github.com/leanprover-community/mathlib4.git" @ "v4.36.0"

@[default_target]
lean_lib Proofs where
  globs := #[`Proofs.+]
