import NestedChains

/-!
# Nested anchor chains keep the quantization rate: the solution

The proof of Proposition B.1, stated exactly as in `Challenge.lean`. It imports the definitions and
the proof modules, never `Challenge.lean`; `lake comparator` checks that the two statements agree.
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
  refine ⟨isProbabilityMeasure_chainLaw P q μ₀ descent N, ?_⟩
  set ρ : ℝ := (d : ℝ) / q with hρ_def
  have hρ : 0 < ρ := by positivity
  set I : ℕ → ℝ≥0∞ := fun N => ∫⁻ a, J P q a ∂(chainLaw P q μ₀ descent N) with hI
  set G := Gint P q g with hG_def
  set K := kappa d q c with hK
  -- E[J] is finite along the chain
  have hfin : ∀ N, I N ≠ ∞ := by
    intro N
    refine ne_top_of_le_ne_top hmom.ne ?_
    calc I N ≤ ∫⁻ _, ∫⁻ z, ENNReal.ofReal (dist z a₁ ^ q) ∂P ∂(chainLaw P q μ₀ descent N) :=
          lintegral_mono_ae ((chain_first P q hm μ₀ hμ₀ descent hdescent N).mono
            fun a ha => J_le_moment P hq (by omega) a ha)
      _ = ∫⁻ z, ENNReal.ofReal (dist z a₁ ^ q) ∂P := by
          have := isProbabilityMeasure_chainLaw P q μ₀ descent N
          rw [lintegral_const, measure_univ, mul_one]
  -- the constant
  have hV : 0 < unitBallVolume d :=
    ENNReal.toReal_pos (measure_closedBall_pos _ _ one_pos).ne' measure_closedBall_lt_top.ne
  have hKpos : 0 < K := by
    have hpow : c ^ q < (1 - c) ^ q := Real.rpow_lt_rpow hc₀.le (by linarith) hq
    exact mul_pos (mul_pos (sub_pos.mpr hpow) (pow_pos hc₀ d)) hV
  have hG0 : G ≠ 0 := Gint_ne_zero P hq hg
  have hGr : 0 < G.toReal := ENNReal.toReal_pos hG0 hG.ne
  set C' := ENNReal.ofReal K * G ^ (-((q + d) / q)) with hC'
  have hC'top : C' ≠ ∞ :=
    ENNReal.mul_ne_top ENNReal.ofReal_ne_top (ENNReal.rpow_ne_top_of_ne_zero hG0 hG.ne)
  have hCr : C'.toReal = K * G.toReal ^ (-((q + d) / q)) := by
    rw [hC', ENNReal.toReal_mul, ENNReal.toReal_ofReal hKpos.le, ← ENNReal.toReal_rpow]
  have hCpos : 0 < C'.toReal := by rw [hCr]; exact mul_pos hKpos (Real.rpow_pos_of_pos hGr _)
  -- the recursion in reals
  have hrec : ∀ N, (I (N + 1)).toReal ≤ (I N).toReal - C'.toReal * (I N).toReal ^ (1 + ρ) := by
    intro N
    have h := chain_recursion P hd hq hc₀ hc₁ hg hball hG hm μ₀ hμ₀ descent hdescent N
    have := isProbabilityMeasure_chainLaw P q μ₀ descent N
    have hjen := rpow_lintegral_le (chainLaw P q μ₀ descent N) (measurable_J P q (m + N)) hρ
    have h' : I (N + 1) + C' * I N ^ (1 + ρ) ≤ I N := le_trans (by gcongr) h
    have hreal := ENNReal.toReal_mono (hfin N) h'
    rw [ENNReal.toReal_add (hfin _) (ENNReal.mul_ne_top hC'top
      (ENNReal.rpow_ne_top_of_nonneg (by positivity) (hfin N))), ENNReal.toReal_mul,
      ← ENNReal.toReal_rpow] at hreal
    linarith
  have hseq := sequence_bound hρ hCpos (fun N => ENNReal.toReal_nonneg) hrec hN
  -- conclude
  rw [show ∫⁻ a, J P q a ∂(chainLaw P q μ₀ descent N) = I N from rfl,
    ← ENNReal.ofReal_toReal (hfin N)]
  refine ENNReal.ofReal_le_ofReal (hseq.trans (le_of_eq ?_))
  have hN0 : (0 : ℝ) ≤ N := Nat.cast_nonneg N
  have hs : -(1 / ρ) = -(q / d) := by rw [hρ_def]; field_simp
  have hdK : (d : ℝ) * K / q = ρ * K := by rw [hρ_def]; ring
  rw [hs, hCr, hdK, Real.mul_rpow (by positivity) hN0, Real.mul_rpow hρ.le
      (mul_nonneg hKpos.le (Real.rpow_nonneg hGr.le _)),
    Real.mul_rpow hKpos.le (Real.rpow_nonneg hGr.le _), Real.mul_rpow hρ.le hKpos.le,
    ← Real.rpow_mul hGr.le]
  have he : -((q + d) / q) * -(q / d) = (q + d) / d := by field_simp
  rw [he]
  ring

end NestedChains
