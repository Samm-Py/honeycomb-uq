import NestedChains.Defs2

/-!
# The simple case of the nested-chain rate: the challenge

The trusted statement of Proposition 1 (definitions in `NestedChains/Defs.lean` and
`NestedChains/Defs2.lean`), with the proof left as `sorry`. A proof counts only if `lake comparator`
accepts `Solution2.lean` against this file (`comparator2.json`).
-/

open MeasureTheory ProbabilityTheory Metric
open scoped ENNReal NNReal Real

namespace NestedChains

variable {d : ℕ}

/-- **Proposition 1.** Let the input law `P` be carried by a set `S` of diameter at most `R` that
satisfies the cone condition (half-angle `θ`, length `h`), and let `P(A) ≥ b vol(A ∩ S)` for every
measurable `A`: a density at least `b > 0` on `S`. Then a chain that starts from anchors containing
`a₁ ∈ S`, adds `D^q` anchors, and in between applies steps that keep the first anchor and do not
increase `J_q`, has after `N ≥ 1` steps `E[J_q] ≤ C N^{-q/d}`, with
`C = coneConstant d q c θ h R b` for any `c` in `(0, 1/2)`. -/
theorem nested_chain_rate_cone
    (P : Measure (Space d)) [IsProbabilityMeasure P] (hd : 0 < d) (q : ℝ) (hq : 0 < q)
    (c : ℝ) (hc₀ : 0 < c) (hc₁ : c < 1 / 2)
    -- the support: of full probability, bounded, with the cone condition
    (S : Set (Space d)) (hS : ∀ᵐ z ∂P, z ∈ S)
    (R : ℝ) (hR : ∀ x ∈ S, ∀ y ∈ S, dist x y ≤ R)
    (θ h : ℝ) (hθ₀ : 0 < θ) (hθ₁ : θ ≤ π / 2) (hh : 0 < h) (hcone : ConeCondition S θ h)
    -- the density stays above the level `b` on the support
    (b : ℝ) (hb : 0 < b)
    (hdens : ∀ A : Set (Space d), MeasurableSet A → ENNReal.ofReal b * volume (A ∩ S) ≤ P A)
    -- the chain, with its first anchor in the support
    (a₁ : Space d) (ha₁ : a₁ ∈ S)
    {m : ℕ} (hm : 0 < m) (μ₀ : Measure (Fin m → Space d)) [IsProbabilityMeasure μ₀]
    (hμ₀ : ∀ᵐ a ∂μ₀, a ⟨0, hm⟩ = a₁)
    (descent : (N : ℕ) → Kernel (Fin (m + N + 1) → Space d) (Fin (m + N + 1) → Space d))
    [∀ N, IsMarkovKernel (descent N)]
    (hdescent : ∀ (N : ℕ) (a : Fin (m + N + 1) → Space d), ∀ᵐ a' ∂(descent N a),
      a' ⟨0, by omega⟩ = a ⟨0, by omega⟩ ∧ J P q a' ≤ J P q a)
    (N : ℕ) (hN : 0 < N) :
    IsProbabilityMeasure (chainLaw P q μ₀ descent N) ∧
    ∫⁻ a, J P q a ∂(chainLaw P q μ₀ descent N) ≤
      ENNReal.ofReal (coneConstant d q c θ h R b * (N : ℝ) ^ (-(q / d))) := by
  sorry

end NestedChains
