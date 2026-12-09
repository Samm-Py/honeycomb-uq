import NestedChains.Measurability

/-!
# Milestone 2: the kernels are Markov, so the chain's law is a probability measure
-/

open MeasureTheory ProbabilityTheory Metric
open scoped ENNReal NNReal

namespace NestedChains

variable {d : ℕ}

lemma measurable_dqDensity_coe (P : Measure (Space d)) [SFinite P] (q : ℝ) (n : ℕ) :
    Measurable (Function.uncurry fun (a : Fin n → Space d) (y : Space d) =>
      ((dqDensity P q a y : ℝ≥0) : ℝ≥0∞)) :=
  measurable_coe_nnreal_ennreal.comp (measurable_dqDensity P q n)

lemma dqKernel_apply (P : Measure (Space d)) [IsFiniteMeasure P] (q : ℝ) {n : ℕ}
    (a : Fin n → Space d) :
    dqKernel P q n a = P.withDensity fun y => ((dqDensity P q a y : ℝ≥0) : ℝ≥0∞) := by
  rw [dqKernel, Kernel.withDensity_apply _ (measurable_dqDensity_coe P q n), Kernel.const_apply]

/-- The `D^q` density integrates to one. -/
lemma lintegral_dqDensity (P : Measure (Space d)) [IsProbabilityMeasure P] (q : ℝ) {n : ℕ}
    (a : Fin n → Space d) : ∫⁻ y, ((dqDensity P q a y : ℝ≥0) : ℝ≥0∞) ∂P = 1 := by
  by_cases h : J P q a = 0 ∨ J P q a = ∞
  · simp [dqDensity, h]
  · rw [not_or] at h
    obtain ⟨h0, htop⟩ := h
    have hJ : ((J P q a).toNNReal : ℝ≥0∞) = J P q a := ENNReal.coe_toNNReal htop
    have hJ0 : (J P q a).toNNReal ≠ 0 := by
      rwa [Ne, ENNReal.toNNReal_eq_zero_iff, not_or, ← Ne, ← Ne, and_iff_left htop]
    simp only [dqDensity, h0, htop, or_self, ↓reduceIte]
    simp_rw [ENNReal.coe_div hJ0, hJ, div_eq_mul_inv]
    rw [lintegral_mul_const' _ _ (ENNReal.inv_ne_top.mpr h0)]
    change (∫⁻ y, ENNReal.ofReal (infDist y (Set.range a) ^ q) ∂P) * (J P q a)⁻¹ = 1
    exact ENNReal.mul_inv_cancel h0 htop

instance (P : Measure (Space d)) [IsProbabilityMeasure P] (q : ℝ) (n : ℕ) :
    IsMarkovKernel (dqKernel P q n) :=
  ⟨fun a => ⟨by rw [dqKernel_apply, withDensity_apply _ MeasurableSet.univ, Measure.restrict_univ,
    lintegral_dqDensity]⟩⟩

instance (P : Measure (Space d)) [IsProbabilityMeasure P] (q : ℝ) (n : ℕ) :
    IsMarkovKernel (seedKernel P q n) :=
  Kernel.IsMarkovKernel.map _ (measurable_snoc n)

/-- The chain's law is a probability measure (the first half of the conclusion). -/
lemma isProbabilityMeasure_chainLaw (P : Measure (Space d)) [IsProbabilityMeasure P] (q : ℝ)
    {m : ℕ} (μ₀ : Measure (Fin m → Space d)) [IsProbabilityMeasure μ₀]
    (descent : (N : ℕ) → Kernel (Fin (m + N + 1) → Space d) (Fin (m + N + 1) → Space d))
    [∀ N, IsMarkovKernel (descent N)] (N : ℕ) :
    IsProbabilityMeasure (chainLaw P q μ₀ descent N) := by
  induction N with
  | zero => simpa [chainLaw]
  | succ N ih =>
    rw [chainLaw]
    infer_instance

end NestedChains
