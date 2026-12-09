import NestedChains.ExpectedGain
import NestedChains.Sequence

/-!
# Milestone 5b: the chain

The first anchor stays `a₁` almost surely, `E[J_q]` stays finite, and the expected recursion
`E[J_q(A_{N+1})] + C E[J_q(A_N)^(1+d/q)] ≤ E[J_q(A_N)]` holds. With Jensen's inequality (from Hölder
against the constant `1`) it becomes the recursion of the sequence lemma.
-/

open MeasureTheory ProbabilityTheory Metric
open scoped ENNReal NNReal

namespace NestedChains

variable {d : ℕ}

lemma measurableSet_first_eq {n : ℕ} (hn : 0 < n) (x : Space d) :
    MeasurableSet {b : Fin n → Space d | b ⟨0, hn⟩ = x} :=
  measurableSet_eq_fun (measurable_pi_apply (⟨0, hn⟩ : Fin n)) measurable_const

/-- A seeding step keeps the first anchor. -/
lemma seed_first (P : Measure (Space d)) [IsProbabilityMeasure P] (q : ℝ) {n : ℕ} (hn : 0 < n)
    (a : Fin n → Space d) :
    ∀ᵐ b ∂(seedKernel P q n a), b ⟨0, by omega⟩ = a ⟨0, hn⟩ := by
  have hS : MeasurableSet {x : (Fin n → Space d) × Space d |
      (Fin.snoc x.1 x.2 : Fin (n + 1) → Space d) ⟨0, by omega⟩ = a ⟨0, hn⟩} :=
    (measurableSet_first_eq (n := n + 1) (by omega) (a ⟨0, hn⟩)).preimage (measurable_snoc n)
  rw [seedKernel, Kernel.map_apply _ (measurable_snoc n),
    ae_map_iff (measurable_snoc n).aemeasurable (measurableSet_first_eq (by omega) _),
    Kernel.prod_apply, Kernel.id_apply, Measure.dirac_prod,
    ae_map_iff measurable_prodMk_left.aemeasurable hS]
  refine Filter.Eventually.of_forall fun y => ?_
  have h0 : (⟨0, by omega⟩ : Fin (n + 1)) = Fin.castSucc ⟨0, hn⟩ := rfl
  simp only [h0, Fin.snoc_castSucc]

/-- Along the chain, the first anchor is `a₁` almost surely. -/
lemma chain_first (P : Measure (Space d)) [IsProbabilityMeasure P] (q : ℝ) {a₁ : Space d}
    {m : ℕ} (hm : 0 < m) (μ₀ : Measure (Fin m → Space d)) (hμ₀ : ∀ᵐ a ∂μ₀, a ⟨0, hm⟩ = a₁)
    (descent : (N : ℕ) → Kernel (Fin (m + N + 1) → Space d) (Fin (m + N + 1) → Space d))
    (hdescent : ∀ (N : ℕ) (a : Fin (m + N + 1) → Space d), ∀ᵐ b ∂(descent N a),
      b ⟨0, by omega⟩ = a ⟨0, by omega⟩ ∧ J P q b ≤ J P q a) (N : ℕ) :
    ∀ᵐ a ∂(chainLaw P q μ₀ descent N), a ⟨0, by omega⟩ = a₁ := by
  induction N with
  | zero => exact hμ₀
  | succ N ih =>
    rw [chainLaw]
    refine Measure.ae_comp_of_ae_ae (measurableSet_first_eq (by omega) _) ?_
    filter_upwards [ih] with a ha
    refine Kernel.ae_comp_of_ae_ae (measurableSet_first_eq (by omega) _) ?_
    filter_upwards [seed_first P q (by omega) a] with b hb
    filter_upwards [hdescent N b] with b' hb'
    exact hb'.1.trans (hb.trans ha)

/-- With `a₁` among the anchors, `J_q` is at most the `q`-th moment about `a₁`. -/
lemma J_le_moment (P : Measure (Space d)) {q : ℝ} (hq : 0 < q) {n : ℕ} (hn : 0 < n)
    (a : Fin n → Space d) {a₁ : Space d} (ha : a ⟨0, hn⟩ = a₁) :
    J P q a ≤ ∫⁻ z, ENNReal.ofReal (dist z a₁ ^ q) ∂P := by
  refine lintegral_mono fun z => ENNReal.ofReal_le_ofReal ?_
  exact Real.rpow_le_rpow infDist_nonneg (ha ▸ infDist_le_dist_of_mem (Set.mem_range_self _)) hq.le

/-- Jensen's inequality `(∫ f)^p ≤ ∫ f^p` for a probability measure and `p ≥ 1`, via Hölder. -/
lemma rpow_lintegral_le {α : Type*} [MeasurableSpace α] (μ : Measure α) [IsProbabilityMeasure μ]
    {f : α → ℝ≥0∞} (hf : Measurable f) {ρ : ℝ} (hρ : 0 < ρ) :
    (∫⁻ x, f x ∂μ) ^ (1 + ρ) ≤ ∫⁻ x, f x ^ (1 + ρ) ∂μ := by
  have hpq : (1 + ρ).HolderConjugate ((1 + ρ) / ρ) :=
    { inv_add_inv_eq_inv := by field_simp
      left_pos := by positivity
      right_pos := by positivity }
  have h := ENNReal.lintegral_mul_le_Lp_mul_Lq μ hpq hf.aemeasurable
    (aemeasurable_const (b := (1 : ℝ≥0∞)))
  simp only [Pi.mul_apply, mul_one, ENNReal.one_rpow, lintegral_const, measure_univ,
    ENNReal.one_rpow] at h
  have h1 : 0 < 1 + ρ := by positivity
  calc (∫⁻ x, f x ∂μ) ^ (1 + ρ) ≤ ((∫⁻ x, f x ^ (1 + ρ) ∂μ) ^ (1 / (1 + ρ))) ^ (1 + ρ) := by
        gcongr
    _ = ∫⁻ x, f x ^ (1 + ρ) ∂μ := by
        rw [← ENNReal.rpow_mul, one_div_mul_cancel h1.ne', ENNReal.rpow_one]

/-- The expected recursion along the chain. -/
lemma chain_recursion (P : Measure (Space d)) [IsProbabilityMeasure P] (hd : 0 < d) {q : ℝ}
    (hq : 0 < q) {a₁ : Space d} {c : ℝ} (hc₀ : 0 < c) (hc₁ : c < 1 / 2) {g : Space d → ℝ≥0}
    (hg : Measurable g)
    (hball : ∀ᵐ z ∂P, ∀ t : ℝ, 0 ≤ t → t ≤ c * dist z a₁ →
      ENNReal.ofReal (g z * unitBallVolume d * t ^ d) ≤ P (closedBall z t))
    (hG : Gint P q g < ∞) {m : ℕ} (hm : 0 < m) (μ₀ : Measure (Fin m → Space d))
    (hμ₀ : ∀ᵐ a ∂μ₀, a ⟨0, hm⟩ = a₁)
    (descent : (N : ℕ) → Kernel (Fin (m + N + 1) → Space d) (Fin (m + N + 1) → Space d))
    [∀ N, IsMarkovKernel (descent N)]
    (hdescent : ∀ (N : ℕ) (a : Fin (m + N + 1) → Space d), ∀ᵐ b ∂(descent N a),
      b ⟨0, by omega⟩ = a ⟨0, by omega⟩ ∧ J P q b ≤ J P q a) (N : ℕ) :
    ∫⁻ a, J P q a ∂(chainLaw P q μ₀ descent (N + 1))
      + ENNReal.ofReal (kappa d q c) * Gint P q g ^ (-((q + d) / q))
        * ∫⁻ a, J P q a ^ (1 + d / q) ∂(chainLaw P q μ₀ descent N)
      ≤ ∫⁻ a, J P q a ∂(chainLaw P q μ₀ descent N) := by
  set μ := chainLaw P q μ₀ descent N with hμ
  set C' := ENNReal.ofReal (kappa d q c) * Gint P q g ^ (-((q + d) / q))
  have hJ1 : Measurable fun b : Fin (m + N + 1) → Space d => J P q b := measurable_J P q _
  have hJ0 : Measurable fun b : Fin (m + N) → Space d => J P q b := measurable_J P q _
  have h1 : ∫⁻ a, J P q a ∂(chainLaw P q μ₀ descent (N + 1))
      ≤ ∫⁻ a, ∫⁻ b, J P q b ∂(seedKernel P q (m + N) a) ∂μ := by
    change ∫⁻ a : Fin (m + N + 1) → Space d, J P q a ∂((descent N ∘ₖ seedKernel P q (m + N)) ∘ₘ μ)
      ≤ _
    rw [Measure.lintegral_bind (Kernel.aemeasurable _) hJ1.aemeasurable]
    refine lintegral_mono fun a => ?_
    rw [Kernel.lintegral_comp _ _ _ hJ1]
    refine lintegral_mono fun b => ?_
    calc ∫⁻ b', J P q b' ∂(descent N b) ≤ ∫⁻ _, J P q b ∂(descent N b) :=
          lintegral_mono_ae ((hdescent N b).mono fun b' hb' => hb'.2)
      _ = J P q b := by rw [lintegral_const, measure_univ, mul_one]
  have h2 : ∀ᵐ a ∂μ,
      ∫⁻ b, J P q b ∂(seedKernel P q (m + N) a) + C' * J P q a ^ (1 + d / q) ≤ J P q a := by
    filter_upwards [chain_first P q hm μ₀ hμ₀ descent hdescent N] with a ha
    exact expected_gain P hd hq hc₀ hc₁ hg hball hG (by omega) a ha
  have hseed : Measurable fun a : Fin (m + N) → Space d =>
      ∫⁻ b, J P q b ∂(seedKernel P q (m + N) a) := hJ1.lintegral_kernel
  calc ∫⁻ a, J P q a ∂(chainLaw P q μ₀ descent (N + 1)) + C' * ∫⁻ a, J P q a ^ (1 + d / q) ∂μ
      ≤ ∫⁻ a, ∫⁻ b, J P q b ∂(seedKernel P q (m + N) a) ∂μ
          + C' * ∫⁻ a, J P q a ^ (1 + d / q) ∂μ := by gcongr
    _ = ∫⁻ a, (∫⁻ b, J P q b ∂(seedKernel P q (m + N) a) + C' * J P q a ^ (1 + d / q)) ∂μ := by
        rw [lintegral_add_left hseed, lintegral_const_mul _ (hJ0.pow_const _)]
    _ ≤ ∫⁻ a, J P q a ∂μ := lintegral_mono_ae h2

end NestedChains
