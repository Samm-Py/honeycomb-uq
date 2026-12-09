import Mathlib

/-!
# Nested anchor chains keep the quantization rate: definitions

Definitions used in the statement of Proposition B.1 of the SROM-TSE paper (Appendix B,
`appendix_nested.tex`; research note `paper/notes/dq_seeding_rate.tex`). `Challenge.lean` imports
this file and states the theorem, so these definitions are part of the trusted statement: the
comparator checks that `Solution.lean` proves the theorem about exactly these definitions.

Correspondence with the paper:
* `Space d` is `ℝ^d` with the Euclidean norm: the standardized coordinates `z = W x`.
* `J P q a` is the coverage objective `J_q` of the anchors `a 0, …, a (n-1)`.
* `dqKernel` draws a new anchor with density `r_a(y)^q / J_q(a)` with respect to `P`
  (`D^q` sampling).
* `chainLaw` is the law of the anchors after `N` steps, each step adding one `D^q` anchor and then
  applying `descent N`, any step that keeps the first anchor and does not increase `J_q`.
* The conclusion is the bound of Proposition B.1, with `K - m = N`, and also that the chain's law
  is a probability measure: without it the bound could hold only because some kernel degenerated to
  zero (Mathlib returns the zero kernel for a non-measurable density or map).
-/

open MeasureTheory ProbabilityTheory Metric
open scoped ENNReal NNReal

noncomputable section

namespace NestedChains

/-- The input space: `d`-dimensional Euclidean space. -/
abbrev Space (d : ℕ) := EuclideanSpace ℝ (Fin d)

variable {d : ℕ}

/-- Coverage objective `J_q(a) = ∫ r_a(z)^q dP(z)`, where `r_a(z)` is the distance from `z` to the
nearest anchor. Extended-real valued, so no integrability is assumed. -/
def J (P : Measure (Space d)) (q : ℝ) {n : ℕ} (a : Fin n → Space d) : ℝ≥0∞ :=
  ∫⁻ z, ENNReal.ofReal (infDist z (Set.range a) ^ q) ∂P

/-- Density, with respect to `P`, of a new anchor drawn by `D^q` sampling given the anchors `a`:
`r_a(y)^q / J_q(a)`. When `J_q(a)` is zero or infinite, the draw falls back to `P` itself. -/
def dqDensity (P : Measure (Space d)) (q : ℝ) {n : ℕ} (a : Fin n → Space d) (y : Space d) : ℝ≥0 :=
  if J P q a = 0 ∨ J P q a = ∞ then 1
  else (infDist y (Set.range a) ^ q).toNNReal / (J P q a).toNNReal

/-- The `D^q` draw, as a kernel from anchor tuples to points. -/
def dqKernel (P : Measure (Space d)) [IsFiniteMeasure P] (q : ℝ) (n : ℕ) :
    Kernel (Fin n → Space d) (Space d) :=
  (Kernel.const _ P).withDensity fun a y => ((dqDensity P q a y : ℝ≥0) : ℝ≥0∞)

/-- One seeding step: keep the anchors and append one drawn by `dqKernel`. -/
def seedKernel (P : Measure (Space d)) [IsFiniteMeasure P] (q : ℝ) (n : ℕ) :
    Kernel (Fin n → Space d) (Fin (n + 1) → Space d) :=
  (Kernel.id ×ₖ dqKernel P q n).map fun p => (Fin.snoc p.1 p.2 : Fin (n + 1) → Space d)

/-- The law of the anchors after `N` steps: start from the law `μ₀` of `m` anchors; step `N` adds
one `D^q` anchor and then applies `descent N`. -/
def chainLaw (P : Measure (Space d)) [IsFiniteMeasure P] (q : ℝ) {m : ℕ}
    (μ₀ : Measure (Fin m → Space d))
    (descent : (N : ℕ) → Kernel (Fin (m + N + 1) → Space d) (Fin (m + N + 1) → Space d)) :
    (N : ℕ) → Measure (Fin (m + N) → Space d)
  | 0 => μ₀
  | N + 1 => (descent N ∘ₖ seedKernel P q (m + N)) ∘ₘ chainLaw P q μ₀ descent N

/-- The volume `V_d` of the unit ball. -/
def unitBallVolume (d : ℕ) : ℝ := (volume (closedBall (0 : Space d) 1)).toReal

/-- `G = ∫ g^{-q/(q+d)} dP`, with `0^{-s} = ∞`. -/
def Gint (P : Measure (Space d)) (q : ℝ) (g : Space d → ℝ≥0) : ℝ≥0∞ :=
  ∫⁻ z, (g z : ℝ≥0∞) ^ (-(q / (q + d))) ∂P

/-- `κ = ((1 - c)^q - c^q) c^d V_d`. -/
def kappa (d : ℕ) (q c : ℝ) : ℝ := ((1 - c) ^ q - c ^ q) * c ^ d * unitBallVolume d

end NestedChains
