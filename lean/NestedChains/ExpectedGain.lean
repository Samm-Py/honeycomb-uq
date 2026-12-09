import NestedChains.MicroMacro
import NestedChains.Holder

/-!
# Milestone 4: the expected gain of one `D^q` draw (Lemma 2 of the note)
-/

open MeasureTheory ProbabilityTheory Metric
open scoped ENNReal NNReal

namespace NestedChains

variable {d : ℕ}

lemma measurable_snoc_right {n : ℕ} (a : Fin n → Space d) :
    Measurable fun y : Space d => (Fin.snoc a y : Fin (n + 1) → Space d) :=
  (measurable_snoc n).comp (measurable_const.prodMk measurable_id)

/-- Integrals against one seeding step are integrals against the `D^q` draw. -/
lemma lintegral_seedKernel (P : Measure (Space d)) [IsProbabilityMeasure P] (q : ℝ) {n : ℕ}
    (a : Fin n → Space d) {f : (Fin (n + 1) → Space d) → ℝ≥0∞} (hf : Measurable f) :
    ∫⁻ b, f b ∂(seedKernel P q n a) = ∫⁻ y, f (Fin.snoc a y) ∂(dqKernel P q n a) := by
  rw [seedKernel, Kernel.map_apply _ (measurable_snoc n), lintegral_map hf (measurable_snoc n),
    Kernel.prod_apply, Kernel.id_apply, Measure.dirac_prod]
  exact lintegral_map (hf.comp (measurable_snoc n)) measurable_prodMk_left

/-- Adding an anchor never increases `J_q`. -/
lemma J_snoc_le (P : Measure (Space d)) {q : ℝ} (hq : 0 < q) {n : ℕ} (hn : 0 < n)
    (a : Fin n → Space d) (y : Space d) :
    J P q (Fin.snoc a y : Fin (n + 1) → Space d) ≤ J P q a :=
  le_self_add.trans (micro_macro P hq le_rfl (by norm_num) hn a y)

/-- The gain from adding `y`, for `P`-almost every `y`: micro–macro plus the ball condition. -/
lemma gain_ae (P : Measure (Space d)) {q : ℝ} (hq : 0 < q) {a₁ : Space d} {c : ℝ} (hc₀ : 0 < c)
    (hc₁ : c < 1 / 2) {g : Space d → ℝ≥0}
    (hball : ∀ᵐ z ∂P, ∀ t : ℝ, 0 ≤ t → t ≤ c * dist z a₁ →
      ENNReal.ofReal (g z * unitBallVolume d * t ^ d) ≤ P (closedBall z t))
    {n : ℕ} (hn : 0 < n) (a : Fin n → Space d) (ha : a ⟨0, hn⟩ = a₁) :
    ∀ᵐ y ∂P, J P q (Fin.snoc a y : Fin (n + 1) → Space d)
      + ENNReal.ofReal (kappa d q c * g y * infDist y (Set.range a) ^ (q + d)) ≤ J P q a := by
  filter_upwards [hball] with y hy
  set r := infDist y (Set.range a)
  have hr : 0 ≤ r := infDist_nonneg
  have hra : r ≤ dist y a₁ := ha ▸ infDist_le_dist_of_mem (Set.mem_range_self _)
  have hB := hy (c * r) (by positivity) (mul_le_mul_of_nonneg_left hra hc₀.le)
  have hpow : c ^ q ≤ (1 - c) ^ q := Real.rpow_le_rpow hc₀.le (by linarith) hq.le
  have hcoef : 0 ≤ ((1 - c) ^ q - c ^ q) * r ^ q :=
    mul_nonneg (sub_nonneg.mpr hpow) (Real.rpow_nonneg hr q)
  refine le_trans ?_ (micro_macro P hq hc₀.le hc₁.le hn a y)
  gcongr
  calc ENNReal.ofReal (kappa d q c * g y * r ^ (q + d))
      = ENNReal.ofReal (((1 - c) ^ q - c ^ q) * r ^ q)
          * ENNReal.ofReal (g y * unitBallVolume d * (c * r) ^ d) := by
        rw [← ENNReal.ofReal_mul hcoef]
        congr 1
        rw [kappa, Real.rpow_add' hr (by positivity), Real.rpow_natCast, mul_pow]
        ring
    _ ≤ ENNReal.ofReal (((1 - c) ^ q - c ^ q) * r ^ q) * P (closedBall y (c * r)) :=
        by gcongr

/-- `G = ∫ g^{-q/(q+d)} dP` finite forces `g > 0` almost everywhere. -/
lemma ae_ne_zero_of_Gint_lt_top {P : Measure (Space d)} {q : ℝ} (hq : 0 < q) {g : Space d → ℝ≥0}
    (hg : Measurable g) (hG : Gint P q g < ∞) : ∀ᵐ x ∂P, (g x : ℝ≥0∞) ≠ 0 := by
  have hneg : -(q / (q + d)) < 0 := neg_neg_of_pos (by positivity)
  have hgE : Measurable fun x => (g x : ℝ≥0∞) := measurable_coe_nnreal_ennreal.comp hg
  filter_upwards [ae_lt_top (hgE.pow_const _) hG.ne] with x hx h0
  rw [h0, ENNReal.zero_rpow_of_neg hneg] at hx
  exact lt_irrefl _ hx

/-- `G` is positive. -/
lemma Gint_ne_zero (P : Measure (Space d)) [IsProbabilityMeasure P] {q : ℝ} (hq : 0 < q)
    {g : Space d → ℝ≥0} (hg : Measurable g) : Gint P q g ≠ 0 := by
  have hneg : -(q / (q + d)) < 0 := neg_neg_of_pos (by positivity)
  have hgE : Measurable fun x => (g x : ℝ≥0∞) := measurable_coe_nnreal_ennreal.comp hg
  intro h
  rw [Gint, lintegral_eq_zero_iff (hgE.pow_const _)] at h
  obtain ⟨x, hx⟩ := h.exists
  rw [Pi.zero_apply, ENNReal.rpow_eq_zero_iff] at hx
  rcases hx with ⟨-, h⟩ | ⟨h, -⟩
  · exact absurd h (not_lt.mpr hneg.le)
  · exact ENNReal.coe_ne_top h

/-- **Lemma 2 (expected gain of one `D^q` draw).** -/
lemma expected_gain (P : Measure (Space d)) [IsProbabilityMeasure P] (hd : 0 < d) {q : ℝ}
    (hq : 0 < q)
    {a₁ : Space d} {c : ℝ} (hc₀ : 0 < c) (hc₁ : c < 1 / 2) {g : Space d → ℝ≥0}
    (hg : Measurable g)
    (hball : ∀ᵐ z ∂P, ∀ t : ℝ, 0 ≤ t → t ≤ c * dist z a₁ →
      ENNReal.ofReal (g z * unitBallVolume d * t ^ d) ≤ P (closedBall z t))
    (hG : Gint P q g < ∞) {n : ℕ} (hn : 0 < n) (a : Fin n → Space d) (ha : a ⟨0, hn⟩ = a₁) :
    ∫⁻ b, J P q b ∂(seedKernel P q n a)
      + ENNReal.ofReal (kappa d q c) * Gint P q g ^ (-((q + d) / q)) * J P q a ^ (1 + d / q)
      ≤ J P q a := by
  rw [lintegral_seedKernel P q a (measurable_J P q (n + 1))]
  by_cases hJ0 : J P q a = 0
  · rw [hJ0, ENNReal.zero_rpow_of_pos (by positivity), mul_zero, add_zero]
    calc ∫⁻ y, J P q (Fin.snoc a y : Fin (n + 1) → Space d) ∂(dqKernel P q n a)
        ≤ ∫⁻ _, 0 ∂(dqKernel P q n a) :=
          lintegral_mono fun y => (J_snoc_le P hq hn a y).trans hJ0.le
      _ = 0 := lintegral_zero
  by_cases hJtop : J P q a = ∞
  · rw [hJtop]
    exact le_top
  set J₀ := J P q a with hJ₀
  set r : Space d → ℝ := fun y => infDist y (Set.range a) with hr_def
  have hr_meas : Measurable r := measurable_infDist
  have hr0 : ∀ y, 0 ≤ r y := fun y => infDist_nonneg
  -- the D^q draw as a density with respect to P
  have hdens : ∀ y, ((dqDensity P q a y : ℝ≥0) : ℝ≥0∞) = ENNReal.ofReal (r y ^ q) / J₀ := by
    intro y
    have hJ0' : J₀.toNNReal ≠ 0 := by
      rwa [Ne, ENNReal.toNNReal_eq_zero_iff, not_or, ← Ne, ← Ne, and_iff_left hJtop]
    simp only [dqDensity, ← hJ₀, hJ0, hJtop, or_self, ↓reduceIte]
    rw [ENNReal.coe_div hJ0', ENNReal.coe_toNNReal hJtop]
    rfl
  have hν : dqKernel P q n a = P.withDensity fun y => ENNReal.ofReal (r y ^ q) / J₀ := by
    rw [dqKernel_apply]
    simp_rw [hdens]
  -- the gain, almost everywhere under the draw
  have hgain := (withDensity_absolutelyContinuous P fun y => ENNReal.ofReal (r y ^ q) / J₀).ae_le
    (gain_ae P hq hc₀ hc₁ hball hn a ha)
  rw [← hν] at hgain
  have hint : ∫⁻ y, J P q (Fin.snoc a y : Fin (n + 1) → Space d) ∂(dqKernel P q n a)
      + ∫⁻ y, ENNReal.ofReal (kappa d q c * g y * r y ^ (q + d)) ∂(dqKernel P q n a) ≤ J₀ := by
    have hJs : Measurable fun y => J P q (Fin.snoc a y : Fin (n + 1) → Space d) :=
      (measurable_J P q (n + 1)).comp (measurable_snoc_right a)
    rw [← lintegral_add_left hJs]
    calc ∫⁻ y, (J P q (Fin.snoc a y : Fin (n + 1) → Space d)
          + ENNReal.ofReal (kappa d q c * g y * r y ^ (q + d))) ∂(dqKernel P q n a)
        ≤ ∫⁻ _, J₀ ∂(dqKernel P q n a) := lintegral_mono_ae hgain
      _ = J₀ := by rw [lintegral_const, measure_univ, mul_one]
  refine le_trans ?_ hint
  gcongr
  -- the Hölder bound on the second integral
  set R : Space d → ℝ≥0∞ := fun y => ENNReal.ofReal (r y) with hR
  have hR_meas : Measurable R := ENNReal.measurable_ofReal.comp hr_meas
  have hJR : ∫⁻ y, R y ^ q ∂P = J₀ := by
    rw [hJ₀, J]
    refine lintegral_congr fun y => ?_
    rw [hR, ENNReal.ofReal_rpow_of_nonneg (hr0 y) hq.le]
  have hX := holder_lower P hq (s := d) (by exact_mod_cast hd) (g := fun x => (g x : ℝ≥0∞))
    (measurable_coe_nnreal_ennreal.comp hg) hR_meas (ae_ne_zero_of_Gint_lt_top hq hg hG)
    (fun _ => ENNReal.coe_ne_top) (Gint_ne_zero P hq hg) hG.ne
  have hκ : 0 ≤ kappa d q c := by
    have hpow : c ^ q ≤ (1 - c) ^ q := Real.rpow_le_rpow hc₀.le (by linarith) hq.le
    exact mul_nonneg (mul_nonneg (sub_nonneg.mpr hpow) (pow_nonneg hc₀.le d)) ENNReal.toReal_nonneg
  have hdens_meas : Measurable fun y => ENNReal.ofReal (r y ^ q) / J₀ :=
    (ENNReal.measurable_ofReal.comp (hr_meas.pow_const q)).div_const J₀
  have hf_meas : Measurable fun y => ENNReal.ofReal (kappa d q c * g y * r y ^ (q + d)) :=
    ENNReal.measurable_ofReal.comp
      ((measurable_const.mul hg.coe_nnreal_real).mul (hr_meas.pow_const _))
  have hpt : ∀ y, ENNReal.ofReal (r y ^ q) / J₀ * ENNReal.ofReal (kappa d q c * g y * r y ^ (q + d))
      = ENNReal.ofReal (kappa d q c) / J₀ * ((g y : ℝ≥0∞) * R y ^ (2 * q + d)) := by
    intro y
    have hsplit : R y ^ (2 * q + d) = R y ^ q * R y ^ (q + d) := by
      rw [← ENNReal.rpow_add_of_nonneg _ _ hq.le (by positivity)]
      ring_nf
    rw [hsplit, ENNReal.ofReal_mul (mul_nonneg hκ (NNReal.coe_nonneg _)), ENNReal.ofReal_mul hκ,
      ENNReal.ofReal_coe_nnreal, ← ENNReal.ofReal_rpow_of_nonneg (hr0 y) hq.le,
      ← ENNReal.ofReal_rpow_of_nonneg (hr0 y) (by positivity)]
    simp only [div_eq_mul_inv, hR]
    ring
  rw [hν, lintegral_withDensity_eq_lintegral_mul _ hdens_meas hf_meas]
  simp only [Pi.mul_apply]
  have hgR : Measurable fun x => (g x : ℝ≥0∞) * R x ^ (2 * q + d) :=
    (measurable_coe_nnreal_ennreal.comp hg).mul (hR_meas.pow_const _)
  rw [lintegral_congr hpt, lintegral_const_mul _ hgR]
  calc ENNReal.ofReal (kappa d q c) * Gint P q g ^ (-((q + d) / q)) * J₀ ^ (1 + d / q)
      = ENNReal.ofReal (kappa d q c) / J₀
          * (J₀ ^ ((2 * q + d) / q) * Gint P q g ^ (-((q + d) / q))) := by
        rw [show (1 : ℝ) + d / q = (2 * q + d) / q - 1 by field_simp; ring,
          ENNReal.rpow_sub _ _ hJ0 hJtop, ENNReal.rpow_one]
        simp only [div_eq_mul_inv]
        ring
    _ ≤ ENNReal.ofReal (kappa d q c) / J₀
          * ∫⁻ x, (g x : ℝ≥0∞) * R x ^ (2 * q + d) ∂P := by
        gcongr
        rw [← hJR, Gint]
        exact hX

end NestedChains
