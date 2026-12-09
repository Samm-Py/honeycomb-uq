import NestedChains.Cone

/-!
# The simple case: a closed form of the constant

`coneConstant` written out, for quoting in the paper. Not used by `Solution2.lean`, and not part of
the trusted statement.
-/

open MeasureTheory ProbabilityTheory Metric
open scoped ENNReal NNReal Real InnerProductSpace

namespace NestedChains

variable {d : ℕ}

/-- A closed form of the constant: `C = (q / (d κ b))^{q/d} (2 max(1, c R / h) / sin θ)^q`. -/
lemma coneConstant_eq (hd : 0 < d) {q c : ℝ} (hq : 0 < q) (hc₀ : 0 < c) (hc₁ : c < 1 / 2)
    {θ h R b : ℝ} (hθ₀ : 0 < θ) (hθ₁ : θ ≤ π / 2) (hh : 0 < h) (hR : 0 < R) (hb : 0 < b) :
    coneConstant d q c θ h R b =
      (q / (d * kappa d q c * b)) ^ (q / d) * (2 * max 1 (c * R / h) / Real.sin θ) ^ q := by
  have hκ := kappa_pos d hq hc₀ hc₁
  have hd' : (0 : ℝ) < d := Nat.cast_pos.mpr hd
  have hsin : 0 < Real.sin θ := Real.sin_pos_of_pos_of_lt_pi hθ₀ (by linarith [Real.pi_pos])
  have hcR : 0 < c * R := mul_pos hc₀ hR
  have hmin : 0 < min 1 (h / (c * R)) := lt_min one_pos (div_pos hh hcR)
  -- `1 / min(1, h / (c R)) = max(1, c R / h)`
  have hmax : max 1 (c * R / h) = (min 1 (h / (c * R)))⁻¹ := by
    rcases le_total 1 (h / (c * R)) with h1 | h1
    · rw [min_eq_left h1, inv_one, max_eq_left]
      rw [div_le_one hh]
      rwa [one_le_div hcR] at h1
    · rw [min_eq_right h1, inv_div, max_eq_right]
      rw [one_le_div hh]
      rwa [div_le_one hcR] at h1
  have hx0 : 0 < min 1 (h / (c * R)) * Real.sin θ / 2 := by positivity
  have e1 : d * kappa d q c * (b * (min 1 (h / (c * R)) * Real.sin θ / 2) ^ d) / q
      = (d * kappa d q c * b / q) * (min 1 (h / (c * R)) * Real.sin θ / 2) ^ d := by ring
  have e2 : ((min 1 (h / (c * R)) * Real.sin θ / 2) ^ d) ^ (-(q / d))
      = ((min 1 (h / (c * R)) * Real.sin θ / 2)⁻¹) ^ q := by
    rw [← Real.rpow_natCast, ← Real.rpow_mul hx0.le, Real.inv_rpow hx0.le, ← Real.rpow_neg hx0.le]
    congr 1
    field_simp
  have e3 : (d * kappa d q c * b / q) ^ (-(q / d)) = (q / (d * kappa d q c * b)) ^ (q / d) := by
    rw [Real.rpow_neg (by positivity), ← Real.inv_rpow (by positivity), inv_div]
  rw [coneConstant, coneG, e1, Real.mul_rpow (by positivity) (by positivity), e2, e3, hmax]
  congr 2
  field_simp

end NestedChains
