import Solution
import NestedChains.Cone

/-!
# The simple case of the nested-chain rate: the solution

The proof of Proposition 1, stated exactly as in `Challenge2.lean`, from Proposition SM2.1
(`NestedChains.nested_chain_rate` in `Solution.lean`). It imports the definitions and the proof
modules, never `Challenge2.lean`; `lake comparator` checks that the two statements agree.
-/

open MeasureTheory ProbabilityTheory Metric
open scoped ENNReal NNReal Real

namespace NestedChains

variable {d : ℕ}

/-- A slightly more general form, not part of the trusted statement: `a₁` need not lie in `S`, and
`R` bounds the distance from `a₁` to the points of `S` (not the diameter of `S`). The constant then
depends on `a₁` through `R`.

The index proofs are written `Nat.succ_pos _` here, not `by omega` as in the statement below: Lean
names the proof a tactic leaves in a statement after the first theorem of the file that needs it,
so `by omega` here would put this theorem's name into the statement of `nested_chain_rate_cone`,
and `lake comparator` would (rightly) report that it differs from `Challenge2.lean`. -/
theorem nested_chain_rate_cone_of_dist_le
    (P : Measure (Space d)) [IsProbabilityMeasure P] (hd : 0 < d) (q : ℝ) (hq : 0 < q)
    (c : ℝ) (hc₀ : 0 < c) (hc₁ : c < 1 / 2)
    (S : Set (Space d)) (hS : ∀ᵐ z ∂P, z ∈ S)
    (a₁ : Space d) (R : ℝ) (hR : ∀ z ∈ S, dist z a₁ ≤ R)
    (θ h : ℝ) (hθ₀ : 0 < θ) (hθ₁ : θ ≤ π / 2) (hh : 0 < h) (hcone : ConeCondition S θ h)
    (b : ℝ) (hb : 0 < b)
    (hdens : ∀ A : Set (Space d), MeasurableSet A → ENNReal.ofReal b * volume (A ∩ S) ≤ P A)
    {m : ℕ} (hm : 0 < m) (μ₀ : Measure (Fin m → Space d)) [IsProbabilityMeasure μ₀]
    (hμ₀ : ∀ᵐ a ∂μ₀, a ⟨0, hm⟩ = a₁)
    (descent : (N : ℕ) → Kernel (Fin (m + N + 1) → Space d) (Fin (m + N + 1) → Space d))
    [∀ N, IsMarkovKernel (descent N)]
    (hdescent : ∀ (N : ℕ) (a : Fin (m + N + 1) → Space d), ∀ᵐ a' ∂(descent N a),
      a' ⟨0, Nat.succ_pos _⟩ = a ⟨0, Nat.succ_pos _⟩ ∧ J P q a' ≤ J P q a)
    (N : ℕ) (hN : 0 < N) :
    IsProbabilityMeasure (chainLaw P q μ₀ descent N) ∧
    ∫⁻ a, J P q a ∂(chainLaw P q μ₀ descent N) ≤
      ENNReal.ofReal (coneConstant d q c θ h R b * (N : ℝ) ^ (-(q / d))) := by
  -- `S` is not empty and holds two points `h` apart (a tip and the end of its cone's axis), so
  -- `R > 0`
  obtain ⟨z₀, hz₀⟩ := hS.exists
  obtain ⟨u, hu, hsub⟩ := hcone z₀ hz₀
  have hy : z₀ + h • u ∈ S := by
    refine hsub ⟨?_, ?_⟩
    · rw [add_sub_cancel_left, norm_smul, hu, mul_one, Real.norm_of_nonneg hh.le]
    · rw [add_sub_cancel_left, norm_smul, hu, mul_one, Real.norm_of_nonneg hh.le,
        real_inner_smul_left, real_inner_self_eq_norm_sq, hu]
      nlinarith [Real.cos_le_one θ]
  have hRpos : 0 < R := by
    have h1 : dist (z₀ + h • u) z₀ = h := by
      rw [dist_eq_norm, add_sub_cancel_left, norm_smul, hu, mul_one, Real.norm_of_nonneg hh.le]
    have h2 := dist_triangle_right (z₀ + h • u) z₀ a₁
    linarith [hR _ hy, hR _ hz₀]
  -- conditions (i)-(iii) with the constant `g = coneG`
  have hg₀ : 0 < coneG d c θ h R b := coneG_pos d hc₀ hθ₀ hθ₁ hh hRpos hb
  have hball : ∀ᵐ z ∂P, ∀ t : ℝ, 0 ≤ t → t ≤ c * dist z a₁ →
      ENNReal.ofReal (((coneG d c θ h R b).toNNReal : ℝ) * unitBallVolume d * t ^ d)
        ≤ P (closedBall z t) := by
    filter_upwards [hS] with z hz t ht₀ ht
    rw [Real.coe_toNNReal _ hg₀.le]
    exact cone_ball_bound P hc₀ hθ₀ hθ₁ hh hcone hb hdens hz (hR z hz) ht₀ ht
  have hG := Gint_const P q (d := d) hg₀
  have main := nested_chain_rate P hd q hq a₁ (moment_lt_top P hq hS hR) c hc₀ hc₁
    (fun _ => (coneG d c θ h R b).toNNReal) measurable_const hball
    (by rw [hG]; exact ENNReal.ofReal_lt_top) hm μ₀ hμ₀ descent hdescent N hN
  refine ⟨main.1, main.2.trans (le_of_eq ?_)⟩
  rw [hG, ENNReal.toReal_ofReal (Real.rpow_nonneg hg₀.le _), constant_eq hd hq hc₀ hc₁ hg₀]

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
      ENNReal.ofReal (coneConstant d q c θ h R b * (N : ℝ) ^ (-(q / d))) :=
  nested_chain_rate_cone_of_dist_le P hd q hq c hc₀ hc₁ S hS a₁ R (fun z hz => hR z hz a₁ ha₁)
    θ h hθ₀ hθ₁ hh hcone b hb hdens hm μ₀ hμ₀ descent hdescent N hN

end NestedChains
