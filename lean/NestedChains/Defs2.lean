import NestedChains.Defs

/-!
# The simple case of the nested-chain rate: definitions

Definitions used in the statement of Proposition 1 of the SROM-TSE paper (`methods.tex`, label
`prop:nested`), the simple case of Proposition SM2.1 (`NestedChains/Defs.lean`, `Challenge.lean`).
`Challenge2.lean` imports this file and states the theorem, so these definitions are part of the
trusted statement, together with those of `NestedChains/Defs.lean`.

Correspondence with the paper:
* `cone z u θ h` is the closed cone with tip `z`, axis the unit vector `u`, half-angle `θ` and
  length `h`: the part of the ball of radius `h` about `z` within the angle `θ` of the axis.
* `ConeCondition S θ h` is the uniform interior cone condition: such a cone fits inside `S` with
  its tip at any point of `S`. That a bounded support with a Lipschitz boundary satisfies it
  (Grisvard's Theorem 1.2.2.2) is cited in the paper, not formalized here.
* `coneG` is the constant `g` with which condition (i) of Proposition SM2.1 then holds, and
  `coneConstant` the resulting constant `C` of Proposition 1.
-/

open Metric
open scoped InnerProductSpace

noncomputable section

namespace NestedChains

variable {d : ℕ}

/-- The closed cone with tip `z`, axis `u`, half-angle `θ` and length `h`: the points `y` within
`h` of `z` whose direction `y - z` makes an angle of at most `θ` with `u`. -/
def cone (z u : Space d) (θ h : ℝ) : Set (Space d) :=
  {y | ‖y - z‖ ≤ h ∧ Real.cos θ * ‖y - z‖ ≤ ⟪y - z, u⟫_ℝ}

/-- Uniform interior cone condition: a cone of one half-angle `θ` and one length `h` fits inside
`S` with its tip at any point of `S`. -/
def ConeCondition (S : Set (Space d)) (θ h : ℝ) : Prop :=
  ∀ z ∈ S, ∃ u : Space d, ‖u‖ = 1 ∧ cone z u θ h ⊆ S

/-- The factor `g` of condition (i), a constant in the simple case:
`g = b (min(1, h / (c R)) sin θ / 2)^d`. -/
def coneG (d : ℕ) (c θ h R b : ℝ) : ℝ :=
  b * (min 1 (h / (c * R)) * Real.sin θ / 2) ^ d

/-- The constant of Proposition 1: `C = (d κ g / q)^{-q/d}`, with `κ = ((1 - c)^q - c^q) c^d V_d`
(`kappa`) and `g` as in `coneG`. -/
def coneConstant (d : ℕ) (q c θ h R b : ℝ) : ℝ :=
  (d * kappa d q c * coneG d c θ h R b / q) ^ (-(q / d))

end NestedChains
