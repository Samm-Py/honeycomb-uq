import NestedChains.Markov

/-!
# Milestone 3: the micro–macro inequality (Lemma 1 of the note)

Adding a point `y` to anchors `a` lowers `J_q` by at least `((1-c)^q - c^q) r^q P(B(y, c r))`,
where `r = r_a(y)`: inputs within `c r` of `y` move from at least `(1-c) r` to at most `c r`
from an anchor. Stated additively, to avoid subtraction in `ℝ≥0∞`. It needs at least one
anchor: Mathlib sets the distance to the empty set to `0`, so with no anchors `J_q = 0` and
the inequality fails.
-/

open MeasureTheory ProbabilityTheory Metric
open scoped ENNReal NNReal

namespace NestedChains

variable {d : ℕ}

lemma range_subset_range_snoc {n : ℕ} (a : Fin n → Space d) (y : Space d) :
    Set.range a ⊆ Set.range (Fin.snoc a y : Fin (n + 1) → Space d) := by
  rintro _ ⟨i, rfl⟩
  exact ⟨i.castSucc, by simp⟩

lemma mem_range_snoc {n : ℕ} (a : Fin n → Space d) (y : Space d) :
    y ∈ Set.range (Fin.snoc a y : Fin (n + 1) → Space d) :=
  ⟨Fin.last n, by simp⟩

/-- Adding an anchor never increases the distance to the nearest anchor. -/
lemma infDist_snoc_le {n : ℕ} (hn : 0 < n) (a : Fin n → Space d) (y z : Space d) :
    infDist z (Set.range (Fin.snoc a y : Fin (n + 1) → Space d)) ≤ infDist z (Set.range a) := by
  have : Nonempty (Fin n) := ⟨⟨0, hn⟩⟩
  exact infDist_le_infDist_of_subset (range_subset_range_snoc a y) (Set.range_nonempty a)

/-- The pointwise form of the micro–macro inequality. -/
lemma pointwise_gain {q : ℝ} (hq : 0 < q) {c : ℝ} (hc₀ : 0 ≤ c) (hc₁ : c ≤ 1 / 2) {n : ℕ}
    (hn : 0 < n) (a : Fin n → Space d) (y z : Space d) :
    ENNReal.ofReal (infDist z (Set.range (Fin.snoc a y : Fin (n + 1) → Space d)) ^ q)
      + (closedBall y (c * infDist y (Set.range a))).indicator
          (fun _ => ENNReal.ofReal (((1 - c) ^ q - c ^ q) * infDist y (Set.range a) ^ q)) z
      ≤ ENNReal.ofReal (infDist z (Set.range a) ^ q) := by
  set r := infDist y (Set.range a)
  have hr : 0 ≤ r := infDist_nonneg
  by_cases hz : z ∈ closedBall y (c * r)
  · rw [Set.indicator_of_mem hz]
    have hzy : dist z y ≤ c * r := mem_closedBall.mp hz
    have h₁ : infDist z (Set.range (Fin.snoc a y : Fin (n + 1) → Space d)) ≤ c * r :=
      (infDist_le_dist_of_mem (mem_range_snoc a y)).trans hzy
    have h₂ : (1 - c) * r ≤ infDist z (Set.range a) := by
      have := infDist_le_infDist_add_dist (x := y) (y := z) (s := Set.range a)
      rw [dist_comm] at this
      linarith
    have hpow : c ^ q ≤ (1 - c) ^ q := Real.rpow_le_rpow hc₀ (by linarith) hq.le
    rw [← ENNReal.ofReal_add (Real.rpow_nonneg infDist_nonneg q)
      (mul_nonneg (sub_nonneg.mpr hpow) (Real.rpow_nonneg hr q))]
    apply ENNReal.ofReal_le_ofReal
    calc infDist z (Set.range (Fin.snoc a y : Fin (n + 1) → Space d)) ^ q
          + ((1 - c) ^ q - c ^ q) * r ^ q
        ≤ (c * r) ^ q + ((1 - c) ^ q - c ^ q) * r ^ q := by
          gcongr
          exact infDist_nonneg
      _ = ((1 - c) * r) ^ q := by
          rw [Real.mul_rpow hc₀ hr, Real.mul_rpow (by linarith) hr]
          ring
      _ ≤ infDist z (Set.range a) ^ q :=
          Real.rpow_le_rpow (mul_nonneg (by linarith) hr) h₂ hq.le
  · rw [Set.indicator_of_notMem hz, add_zero]
    exact ENNReal.ofReal_le_ofReal
      (Real.rpow_le_rpow infDist_nonneg (infDist_snoc_le hn a y z) hq.le)

/-- **Lemma 1 (micro–macro inequality).** -/
lemma micro_macro (P : Measure (Space d)) {q : ℝ} (hq : 0 < q) {c : ℝ} (hc₀ : 0 ≤ c)
    (hc₁ : c ≤ 1 / 2) {n : ℕ} (hn : 0 < n) (a : Fin n → Space d) (y : Space d) :
    J P q (Fin.snoc a y : Fin (n + 1) → Space d)
      + ENNReal.ofReal (((1 - c) ^ q - c ^ q) * infDist y (Set.range a) ^ q)
        * P (closedBall y (c * infDist y (Set.range a)))
      ≤ J P q a := by
  rw [← lintegral_indicator_const measurableSet_closedBall, J, J,
    ← lintegral_add_right _ ((measurable_const.indicator measurableSet_closedBall))]
  exact lintegral_mono fun z => pointwise_gain hq hc₀ hc₁ hn a y z

end NestedChains
