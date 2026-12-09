import Mathlib

/-!
# The Hölder step of Lemma 2

`∫ r^q ≤ (∫ g r^(2q+s))^(q/(2q+s)) · (∫ g^(-q/(q+s)))^((q+s)/(2q+s))`, from Hölder's inequality
applied to `r^q = (g r^(2q+s))^α · g^(-α)` with `α = q/(2q+s)`. In `ℝ≥0∞` that split fails where
`g = 0` (there `0 · ∞ = 0`), so it is used only almost everywhere, which needs `g > 0` a.e.
-/

open MeasureTheory
open scoped ENNReal

namespace NestedChains

lemma holderConjugate_split {q s : ℝ} (hq : 0 < q) (hs : 0 < s) :
    ((2 * q + s) / q).HolderConjugate ((2 * q + s) / (q + s)) where
  inv_add_inv_eq_inv := by field_simp; ring
  left_pos := by positivity
  right_pos := by positivity

lemma holder_split {α : Type*} [MeasurableSpace α] (μ : Measure α) {q s : ℝ} (hq : 0 < q)
    (hs : 0 < s) {g r : α → ℝ≥0∞} (hg : Measurable g) (hr : Measurable r)
    (hg0 : ∀ᵐ x ∂μ, g x ≠ 0) (hgtop : ∀ x, g x ≠ ∞) :
    ∫⁻ x, r x ^ q ∂μ ≤ (∫⁻ x, g x * r x ^ (2 * q + s) ∂μ) ^ (q / (2 * q + s))
      * (∫⁻ x, g x ^ (-(q / (q + s))) ∂μ) ^ ((q + s) / (2 * q + s)) := by
  have h2 : 0 < 2 * q + s := by positivity
  set a := q / (2 * q + s) with ha
  have ha0 : 0 ≤ a := by positivity
  -- the split, almost everywhere
  have key : ∀ᵐ x ∂μ, r x ^ q = (g x * r x ^ (2 * q + s)) ^ a * g x ^ (-a) := by
    filter_upwards [hg0] with x hx
    rw [ENNReal.mul_rpow_of_nonneg _ _ ha0, ← ENNReal.rpow_mul, mul_assoc, mul_comm _ (g x ^ (-a)),
      ← mul_assoc, ← ENNReal.rpow_add _ _ hx (hgtop x), add_neg_cancel, ENNReal.rpow_zero, one_mul]
    congr 1
    rw [ha]; field_simp
  rw [lintegral_congr_ae key]
  have hH := ENNReal.lintegral_mul_le_Lp_mul_Lq μ (holderConjugate_split hq hs)
    ((hg.mul (hr.pow_const (2 * q + s))).pow_const a).aemeasurable (hg.pow_const (-a)).aemeasurable
  refine hH.trans (le_of_eq ?_)
  congr 1
  · rw [one_div_div, ← ha]
    congr 1
    refine lintegral_congr fun x => ?_
    simp only [Pi.mul_apply]
    rw [← ENNReal.rpow_mul, ha, div_mul_div_cancel₀ h2.ne' |>.trans (div_self hq.ne'),
      ENNReal.rpow_one]
  · rw [one_div_div]
    congr 1
    refine lintegral_congr fun x => ?_
    rw [← ENNReal.rpow_mul]
    congr 1
    rw [ha]; field_simp

/-- The Hölder step solved for `∫ g r^(2q+s)`: `J^((2q+s)/q) G^(-(q+s)/q) ≤ ∫ g r^(2q+s)`, where
`J = ∫ r^q` and `G = ∫ g^(-q/(q+s))`, for `0 < G < ∞`. -/
lemma holder_lower {α : Type*} [MeasurableSpace α] (μ : Measure α) {q s : ℝ} (hq : 0 < q)
    (hs : 0 < s) {g r : α → ℝ≥0∞} (hg : Measurable g) (hr : Measurable r)
    (hg0 : ∀ᵐ x ∂μ, g x ≠ 0) (hgtop : ∀ x, g x ≠ ∞)
    (hG0 : ∫⁻ x, g x ^ (-(q / (q + s))) ∂μ ≠ 0) (hGtop : ∫⁻ x, g x ^ (-(q / (q + s))) ∂μ ≠ ∞) :
    (∫⁻ x, r x ^ q ∂μ) ^ ((2 * q + s) / q) * (∫⁻ x, g x ^ (-(q / (q + s))) ∂μ) ^ (-((q + s) / q))
      ≤ ∫⁻ x, g x * r x ^ (2 * q + s) ∂μ := by
  set J := ∫⁻ x, r x ^ q ∂μ
  set X := ∫⁻ x, g x * r x ^ (2 * q + s) ∂μ
  set G := ∫⁻ x, g x ^ (-(q / (q + s))) ∂μ
  have h2 : 0 < 2 * q + s := by positivity
  have hp : 0 < (2 * q + s) / q := by positivity
  have hJ : J ^ ((2 * q + s) / q) ≤ X * G ^ ((q + s) / q) := by
    have := ENNReal.rpow_le_rpow (holder_split μ hq hs hg hr hg0 hgtop) hp.le
    refine this.trans (le_of_eq ?_)
    rw [ENNReal.mul_rpow_of_nonneg _ _ hp.le, ← ENNReal.rpow_mul, ← ENNReal.rpow_mul]
    congr 1
    · rw [div_mul_div_cancel₀ h2.ne' |>.trans (div_self hq.ne'), ENNReal.rpow_one]
    · congr 1; field_simp
  calc J ^ ((2 * q + s) / q) * G ^ (-((q + s) / q))
      ≤ X * G ^ ((q + s) / q) * G ^ (-((q + s) / q)) := by gcongr
    _ = X := by
      rw [mul_assoc, ← ENNReal.rpow_add _ _ hG0 hGtop, add_neg_cancel, ENNReal.rpow_zero, mul_one]

end NestedChains
