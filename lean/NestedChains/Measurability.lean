import NestedChains.Defs

/-!
# Milestone 1: measurability of the objects in the statement
-/

open MeasureTheory ProbabilityTheory Metric
open scoped ENNReal NNReal

namespace NestedChains

variable {d : ℕ}

/-- The distance to the nearest anchor is the finite infimum of the distances to the anchors. -/
lemma infDist_range_eq_iInf {n : ℕ} (a : Fin n → Space d) (y : Space d) :
    infDist y (Set.range a) = ⨅ i, dist y (a i) := by
  rcases isEmpty_or_nonempty (Fin n) with h | h
  · simp [Set.range_eq_empty, infDist_empty]
  · apply le_antisymm
    · exact le_ciInf fun i => infDist_le_dist_of_mem (Set.mem_range_self i)
    · rw [infDist_eq_iInf]
      have : Nonempty (Set.range a) := ⟨⟨a (Classical.arbitrary _), Set.mem_range_self _⟩⟩
      refine le_ciInf fun z => ?_
      obtain ⟨_, i, rfl⟩ := z
      exact ciInf_le (Finite.bddBelow_range _) i

/-- Joint measurability of `(a, y) ↦ r_a(y)`. -/
lemma measurable_infDist_range (n : ℕ) :
    Measurable fun p : (Fin n → Space d) × Space d => infDist p.2 (Set.range p.1) := by
  simp_rw [infDist_range_eq_iInf]
  exact Measurable.iInf fun i => measurable_snd.dist ((measurable_pi_apply i).comp measurable_fst)

/-- `J_q` is measurable in the anchors. -/
lemma measurable_J (P : Measure (Space d)) [SFinite P] (q : ℝ) (n : ℕ) :
    Measurable fun a : Fin n → Space d => J P q a :=
  (ENNReal.measurable_ofReal.comp ((measurable_infDist_range n).pow_const q)).lintegral_prod_right'

/-- The `D^q` density is jointly measurable. -/
lemma measurable_dqDensity (P : Measure (Space d)) [SFinite P] (q : ℝ) (n : ℕ) :
    Measurable fun p : (Fin n → Space d) × Space d => dqDensity P q p.1 p.2 := by
  have hJ : Measurable fun p : (Fin n → Space d) × Space d => J P q p.1 :=
    (measurable_J P q n).comp measurable_fst
  refine Measurable.ite ?_ measurable_const ?_
  · exact (hJ (measurableSet_singleton 0)).union (hJ (measurableSet_singleton ∞))
  · exact (measurable_real_toNNReal.comp ((measurable_infDist_range n).pow_const q)).div
      (ENNReal.measurable_toNNReal.comp hJ)

/-- Appending a point is measurable. -/
lemma measurable_snoc (n : ℕ) :
    Measurable fun p : (Fin n → Space d) × Space d =>
      (Fin.snoc p.1 p.2 : Fin (n + 1) → Space d) := by
  rw [measurable_pi_iff]
  intro i
  cases i using Fin.lastCases with
  | last => simpa using measurable_snd
  | cast j =>
    simp only [Fin.snoc_castSucc]
    exact (measurable_pi_apply j).comp measurable_fst

end NestedChains
