import NestedChains.Defs

/-!
# Nested anchor chains keep the quantization rate: the challenge

The trusted statement of Proposition B.1 (definitions in `NestedChains/Defs.lean`), with the proof
left as `sorry`. A proof counts only if `lake comparator` accepts `Solution.lean` against this file
(`comparator.json`): the same statement, the standard axioms only, and the kernel's approval.
-/

open MeasureTheory ProbabilityTheory Metric
open scoped ENNReal NNReal

namespace NestedChains

variable {d : ℕ}

/-- **Proposition B.1.** If small balls about `P`-almost every `z` have probability at least
`g(z) V_d t^d` up to the radius `c ‖z - a₁‖`, and `G = ∫ g^{-q/(q+d)} dP` is finite, then a chain
that starts from anchors containing `a₁`, adds `D^q` anchors, and in between applies steps that keep
the first anchor and do not increase `J_q`, has after `N ≥ 1` steps
`E[J_q] ≤ (d κ / q)^{-q/d} G^{(q+d)/d} N^{-q/d}`. -/
theorem nested_chain_rate
    (P : Measure (Space d)) [IsProbabilityMeasure P] (hd : 0 < d) (q : ℝ) (hq : 0 < q)
    (a₁ : Space d) (hmom : ∫⁻ z, ENNReal.ofReal (dist z a₁ ^ q) ∂P < ∞)
    (c : ℝ) (hc₀ : 0 < c) (hc₁ : c < 1 / 2)
    (g : Space d → ℝ≥0) (hg : Measurable g)
    (hball : ∀ᵐ z ∂P, ∀ t : ℝ, 0 ≤ t → t ≤ c * dist z a₁ →
      ENNReal.ofReal (g z * unitBallVolume d * t ^ d) ≤ P (closedBall z t))
    (hG : Gint P q g < ∞)
    {m : ℕ} (hm : 0 < m) (μ₀ : Measure (Fin m → Space d)) [IsProbabilityMeasure μ₀]
    (hμ₀ : ∀ᵐ a ∂μ₀, a ⟨0, hm⟩ = a₁)
    (descent : (N : ℕ) → Kernel (Fin (m + N + 1) → Space d) (Fin (m + N + 1) → Space d))
    [∀ N, IsMarkovKernel (descent N)]
    (hdescent : ∀ (N : ℕ) (a : Fin (m + N + 1) → Space d), ∀ᵐ b ∂(descent N a),
      b ⟨0, by omega⟩ = a ⟨0, by omega⟩ ∧ J P q b ≤ J P q a)
    (N : ℕ) (hN : 0 < N) :
    IsProbabilityMeasure (chainLaw P q μ₀ descent N) ∧
    ∫⁻ a, J P q a ∂(chainLaw P q μ₀ descent N) ≤
      ENNReal.ofReal ((d * kappa d q c / q) ^ (-(q / d)) * (Gint P q g).toReal ^ ((q + d) / d)
        * (N : ℝ) ^ (-(q / d))) := by
  sorry

end NestedChains
