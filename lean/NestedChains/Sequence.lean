import Mathlib

/-!
# Milestone 5a: the sequence lemma (Lemma 3 of the note)

If `0 ≤ x (n+1) ≤ x n - C x n^(1+ρ)` for all `n`, then `x n ≤ (ρ C n)^(-1/ρ)` for `n ≥ 1`. The step
`x_{n+1}^{-ρ} ≥ x_n^{-ρ} + ρ C` uses `t^{-ρ} ≥ 1 + ρ (1 - t)`, a Bernoulli-type inequality for a
negative exponent, derived from `exp x ≥ 1 + x` and `log t ≤ t - 1`.
-/

namespace NestedChains

/-- `t^{-ρ} ≥ 1 + ρ (1 - t)` for `t > 0` and `ρ ≥ 0`. -/
lemma one_add_mul_le_rpow_neg {t ρ : ℝ} (ht : 0 < t) (hρ : 0 ≤ ρ) :
    1 + ρ * (1 - t) ≤ t ^ (-ρ) := by
  rw [Real.rpow_def_of_pos ht]
  have h1 := Real.add_one_le_exp (Real.log t * -ρ)
  have h2 := Real.log_le_sub_one_of_pos ht
  nlinarith [mul_nonneg hρ (sub_nonneg.mpr h2)]

/-- One step: if `0 < y ≤ x - C x^(1+ρ)`, then `x^{-ρ} + ρ C ≤ y^{-ρ}`. -/
lemma rpow_neg_step {x y C ρ : ℝ} (hρ : 0 < ρ) (_hC : 0 ≤ C) (hy : 0 < y) (hx : 0 < x)
    (h : y ≤ x - C * x ^ (1 + ρ)) : x ^ (-ρ) + ρ * C ≤ y ^ (-ρ) := by
  set t := y / x with ht_def
  have ht : 0 < t := div_pos hy hx
  have hyt : y = x * t := by rw [ht_def]; field_simp
  have hxρ : x ^ (-ρ) * x ^ ρ = 1 := by
    rw [← Real.rpow_add hx, neg_add_cancel, Real.rpow_zero]
  have h1t : C * x ^ ρ ≤ 1 - t := by
    rw [Real.rpow_add hx, Real.rpow_one] at h
    have hsub : 1 - t = (x - y) / x := by rw [ht_def]; field_simp
    rw [hsub, le_div_iff₀ hx]
    nlinarith
  have hxneg : 0 ≤ x ^ (-ρ) := Real.rpow_nonneg hx.le _
  rw [hyt, Real.mul_rpow hx.le ht.le]
  calc x ^ (-ρ) + ρ * C = x ^ (-ρ) + ρ * C * (x ^ (-ρ) * x ^ ρ) := by rw [hxρ, mul_one]
    _ = x ^ (-ρ) * (1 + ρ * (C * x ^ ρ)) := by ring
    _ ≤ x ^ (-ρ) * (1 + ρ * (1 - t)) := by gcongr
    _ ≤ x ^ (-ρ) * t ^ (-ρ) := by gcongr; exact one_add_mul_le_rpow_neg ht hρ.le

/-- **Lemma 3 (sequence lemma).** -/
lemma sequence_bound {x : ℕ → ℝ} {C ρ : ℝ} (hρ : 0 < ρ) (hC : 0 < C) (hx0 : ∀ n, 0 ≤ x n)
    (hrec : ∀ n, x (n + 1) ≤ x n - C * x n ^ (1 + ρ)) {n : ℕ} (hn : 0 < n) :
    x n ≤ (ρ * C * n) ^ (-(1 / ρ)) := by
  have key : ∀ n, x n = 0 ∨ ρ * C * n ≤ x n ^ (-ρ) := by
    intro n
    induction n with
    | zero =>
      right
      simpa using Real.rpow_nonneg (hx0 0) _
    | succ n ih =>
      rcases (hx0 (n + 1)).eq_or_lt with h | h
      · exact Or.inl h.symm
      · right
        have hxn : 0 < x n := by
          rcases (hx0 n).eq_or_lt with h' | h'
          · have := hrec n
            rw [← h', Real.zero_rpow (by positivity), mul_zero, sub_zero] at this
            linarith
          · exact h'
        have step := rpow_neg_step hρ hC.le h hxn (hrec n)
        rcases ih with ih | ih
        · exact absurd ih hxn.ne'
        · push_cast
          linarith
  have hpos : 0 < ρ * C * n := by positivity
  rcases key n with h | h
  · rw [h]
    exact Real.rpow_nonneg hpos.le _
  · have hxn : 0 < x n := by
      rcases (hx0 n).eq_or_lt with h' | h'
      · rw [← h', Real.zero_rpow (by linarith)] at h
        linarith
      · exact h'
    calc x n = (x n ^ (-ρ)) ^ (-(1 / ρ)) := by
          rw [← Real.rpow_mul hxn.le]
          field_simp
          simp
      _ ≤ (ρ * C * n) ^ (-(1 / ρ)) :=
          Real.rpow_le_rpow_of_nonpos hpos h (by have := one_div_pos.mpr hρ; linarith)

end NestedChains
