import NestedChains.Defs2

/-!
# The simple case: a ball inside the cone, and conditions (i)-(iii) with a constant `g`

Proof module for `Solution2.lean`. For `z ∈ S` with its cone of axis `u`, the ball about
`z + (s/2) u` of radius `(s/2) sin θ` lies in the cone of length `s`, hence in `S` and in the ball
about `z` of radius `s`. With a density above `b` on `S` this gives condition (i) of Proposition
SM2.1 with the constant `g = coneG`; (ii) and (iii) are then immediate.
-/

open MeasureTheory ProbabilityTheory Metric
open scoped ENNReal NNReal Real InnerProductSpace

namespace NestedChains

variable {d : ℕ}

/-- A cone of a shorter length lies in the longer one. -/
lemma cone_subset_cone (z u : Space d) (θ : ℝ) {s h : ℝ} (hsh : s ≤ h) :
    cone z u θ s ⊆ cone z u θ h :=
  fun _ hy => ⟨hy.1.trans hsh, hy.2⟩

/-- The ball about `z + (s/2) u` of radius `(s/2) sin θ` lies in the cone with tip `z`, axis `u`,
half-angle `θ` and length `s`. -/
lemma closedBall_subset_cone (z : Space d) {u : Space d} (hu : ‖u‖ = 1) {θ : ℝ} (hθ₀ : 0 < θ)
    (hθ₁ : θ ≤ π / 2) {s : ℝ} (hs : 0 ≤ s) :
    closedBall (z + (s / 2) • u) (s / 2 * Real.sin θ) ⊆ cone z u θ s := by
  intro y hy
  rw [mem_closedBall, dist_eq_norm] at hy
  have hsin0 : 0 ≤ Real.sin θ :=
    Real.sin_nonneg_of_nonneg_of_le_pi hθ₀.le (by linarith [Real.pi_pos])
  have hsin1 : Real.sin θ ≤ 1 := Real.sin_le_one θ
  have hcos0 : 0 ≤ Real.cos θ :=
    Real.cos_nonneg_of_neg_pi_div_two_le_of_le (by linarith [Real.pi_pos]) hθ₁
  set w : Space d := y - (z + (s / 2) • u) with hw
  set ρ : ℝ := s / 2 with hρ
  have hρ0 : 0 ≤ ρ := by positivity
  have hyz : y - z = ρ • u + w := by rw [hw]; abel
  set α : ℝ := ⟪w, u⟫_ℝ with hα_def
  have hα : |α| ≤ ‖w‖ := by simpa [hu] using abs_real_inner_le_norm w u
  have hα' := abs_le.mp hα
  have hinner : ⟪y - z, u⟫_ℝ = ρ + α := by
    rw [hyz, inner_add_left, real_inner_smul_left, real_inner_self_eq_norm_sq, hu]; ring
  have hnorm : ‖y - z‖ ^ 2 = ρ ^ 2 + 2 * ρ * α + ‖w‖ ^ 2 := by
    rw [hyz, norm_add_sq_real, norm_smul, hu, real_inner_smul_left, real_inner_comm,
      Real.norm_of_nonneg hρ0]
    ring
  refine ⟨?_, ?_⟩
  · calc ‖y - z‖ = ‖ρ • u + w‖ := by rw [hyz]
      _ ≤ ‖ρ • u‖ + ‖w‖ := norm_add_le _ _
      _ ≤ ρ + ρ * Real.sin θ := by
          rw [norm_smul, hu, Real.norm_of_nonneg hρ0, mul_one]; linarith
      _ ≤ s := by nlinarith
  · rw [hinner]
    have h0 : 0 ≤ ρ + α := by nlinarith
    have hw2 : ‖w‖ ^ 2 ≤ ρ ^ 2 * Real.sin θ ^ 2 := by
      have := pow_le_pow_left₀ (norm_nonneg w) hy 2
      nlinarith
    have hcs : Real.cos θ ^ 2 = 1 - Real.sin θ ^ 2 := by
      have := Real.sin_sq_add_cos_sq θ; linarith
    have key : (Real.cos θ * ‖y - z‖) ^ 2 ≤ (ρ + α) ^ 2 := by
      rw [mul_pow, hnorm, hcs]
      have h1 : 0 ≤ (1 - Real.sin θ ^ 2) * (ρ ^ 2 * Real.sin θ ^ 2 - ‖w‖ ^ 2) :=
        mul_nonneg (by rw [← hcs]; positivity) (by linarith)
      nlinarith [sq_nonneg (ρ * Real.sin θ ^ 2 + α)]
    exact (le_abs_self _).trans (abs_le_of_sq_le_sq key h0)

/-- The volume of a ball of radius `r` is `r^d V_d`. -/
lemma volume_closedBall_eq (x : Space d) {r : ℝ} (hr : 0 ≤ r) :
    volume (closedBall x r) = ENNReal.ofReal (r ^ d * unitBallVolume d) := by
  rw [Measure.addHaar_closedBall' volume x hr, finrank_euclideanSpace_fin, unitBallVolume,
    ENNReal.ofReal_mul (by positivity), ENNReal.ofReal_toReal measure_closedBall_lt_top.ne]

lemma unitBallVolume_pos (d : ℕ) : 0 < unitBallVolume d :=
  ENNReal.toReal_pos (measure_closedBall_pos _ _ one_pos).ne' measure_closedBall_lt_top.ne

lemma kappa_pos (d : ℕ) {q c : ℝ} (hq : 0 < q) (hc₀ : 0 < c) (hc₁ : c < 1 / 2) :
    0 < kappa d q c := by
  have hpow : c ^ q < (1 - c) ^ q := Real.rpow_lt_rpow hc₀.le (by linarith) hq
  exact mul_pos (mul_pos (sub_pos.mpr hpow) (pow_pos hc₀ d)) (unitBallVolume_pos d)

lemma coneG_pos (d : ℕ) {c θ h R b : ℝ} (hc₀ : 0 < c) (hθ₀ : 0 < θ) (hθ₁ : θ ≤ π / 2)
    (hh : 0 < h) (hR : 0 < R) (hb : 0 < b) : 0 < coneG d c θ h R b := by
  have hsin : 0 < Real.sin θ := Real.sin_pos_of_pos_of_lt_pi hθ₀ (by linarith [Real.pi_pos])
  have hmin : 0 < min 1 (h / (c * R)) := lt_min one_pos (div_pos hh (mul_pos hc₀ hR))
  unfold coneG
  positivity

/-- Condition (i) at a point `z` of `S`, with the constant `g = coneG`: balls about `z` of radius
`t ≤ c ‖z - a₁‖ ≤ c R` have probability at least `g V_d t^d`. -/
lemma cone_ball_bound (P : Measure (Space d)) {S : Set (Space d)} {c θ h R b : ℝ} (hc₀ : 0 < c)
    (hθ₀ : 0 < θ) (hθ₁ : θ ≤ π / 2) (hh : 0 < h) (hcone : ConeCondition S θ h) (hb : 0 < b)
    (hdens : ∀ A : Set (Space d), MeasurableSet A → ENNReal.ofReal b * volume (A ∩ S) ≤ P A)
    {z a₁ : Space d} (hz : z ∈ S) (hzR : dist z a₁ ≤ R) {t : ℝ} (ht₀ : 0 ≤ t)
    (ht : t ≤ c * dist z a₁) :
    ENNReal.ofReal (coneG d c θ h R b * unitBallVolume d * t ^ d) ≤ P (closedBall z t) := by
  obtain ⟨u, hu, hsub⟩ := hcone z hz
  have hsin0 : 0 ≤ Real.sin θ :=
    Real.sin_nonneg_of_nonneg_of_le_pi hθ₀.le (by linarith [Real.pi_pos])
  have hV := (unitBallVolume_pos d).le
  have hR0 : 0 ≤ R := dist_nonneg.trans hzR
  have htR : t ≤ c * R := ht.trans (mul_le_mul_of_nonneg_left hzR hc₀.le)
  set s : ℝ := min t h with hs_def
  have hs0 : 0 ≤ s := le_min ht₀ hh.le
  set μ : ℝ := min 1 (h / (c * R)) with hμ_def
  have hμ0 : 0 ≤ μ := le_min zero_le_one (div_nonneg hh.le (mul_nonneg hc₀.le hR0))
  -- the radius allowed by (i), scaled by `μ`, is at most `s`
  have hts : t * μ ≤ s := by
    refine le_min ?_ ?_
    · calc t * μ ≤ t * 1 := mul_le_mul_of_nonneg_left (min_le_left _ _) ht₀
        _ = t := mul_one t
    · rcases ht₀.eq_or_lt with h0 | h0
      · rw [← h0, zero_mul]; exact hh.le
      · have hcR : 0 < c * R := h0.trans_le htR
        calc t * μ ≤ t * (h / (c * R)) := mul_le_mul_of_nonneg_left (min_le_right _ _) ht₀
          _ = h * (t / (c * R)) := by ring
          _ ≤ h * 1 := mul_le_mul_of_nonneg_left ((div_le_one hcR).mpr htR) hh.le
          _ = h := mul_one h
  -- a ball inside `S` and inside the ball about `z`
  have hball : closedBall (z + (s / 2) • u) (s / 2 * Real.sin θ) ⊆ closedBall z t ∩ S := by
    intro y hy
    have hyc := closedBall_subset_cone z hu hθ₀ hθ₁ hs0 hy
    refine ⟨?_, hsub (cone_subset_cone z u θ (min_le_right _ _) hyc)⟩
    rw [mem_closedBall, dist_eq_norm]
    exact hyc.1.trans (min_le_left _ _)
  have hr0 : 0 ≤ s / 2 * Real.sin θ := by positivity
  calc ENNReal.ofReal (coneG d c θ h R b * unitBallVolume d * t ^ d)
      ≤ ENNReal.ofReal (b * ((s / 2 * Real.sin θ) ^ d * unitBallVolume d)) := by
        refine ENNReal.ofReal_le_ofReal ?_
        have hpow : (t * μ * Real.sin θ / 2) ^ d ≤ (s / 2 * Real.sin θ) ^ d := by
          refine pow_le_pow_left₀ (by positivity) ?_ d
          nlinarith
        calc coneG d c θ h R b * unitBallVolume d * t ^ d
            = b * ((t * μ * Real.sin θ / 2) ^ d * unitBallVolume d) := by
              unfold coneG; rw [← hμ_def]; ring
          _ ≤ b * ((s / 2 * Real.sin θ) ^ d * unitBallVolume d) := by gcongr
    _ = ENNReal.ofReal b * volume (closedBall (z + (s / 2) • u) (s / 2 * Real.sin θ)) := by
        rw [ENNReal.ofReal_mul hb.le, volume_closedBall_eq _ hr0]
    _ ≤ ENNReal.ofReal b * volume (closedBall z t ∩ S) := by gcongr
    _ ≤ P (closedBall z t) := hdens _ measurableSet_closedBall

/-- Condition (ii) for a constant `g > 0`: `G = g^{-q/(q+d)}`. -/
lemma Gint_const (P : Measure (Space d)) [IsProbabilityMeasure P] (q : ℝ) {g₀ : ℝ} (hg₀ : 0 < g₀) :
    Gint P q (fun _ => g₀.toNNReal) = ENNReal.ofReal (g₀ ^ (-(q / (q + d)))) := by
  rw [Gint, lintegral_const, measure_univ, mul_one, ENNReal.ofNNReal_toNNReal,
    ENNReal.ofReal_rpow_of_pos hg₀]

/-- Condition (iii) on a set within `R` of `a₁`: the moment is at most `R^q`. -/
lemma moment_lt_top (P : Measure (Space d)) [IsProbabilityMeasure P] {q : ℝ} (hq : 0 < q)
    {S : Set (Space d)} (hS : ∀ᵐ z ∂P, z ∈ S) {a₁ : Space d} {R : ℝ}
    (hR : ∀ z ∈ S, dist z a₁ ≤ R) :
    ∫⁻ z, ENNReal.ofReal (dist z a₁ ^ q) ∂P < ∞ := by
  calc ∫⁻ z, ENNReal.ofReal (dist z a₁ ^ q) ∂P ≤ ∫⁻ _, ENNReal.ofReal (R ^ q) ∂P :=
        lintegral_mono_ae (hS.mono fun z hz =>
          ENNReal.ofReal_le_ofReal (Real.rpow_le_rpow dist_nonneg (hR z hz) hq.le))
    _ = ENNReal.ofReal (R ^ q) := by rw [lintegral_const, measure_univ, mul_one]
    _ < ∞ := ENNReal.ofReal_lt_top

/-- The constant of Proposition SM2.1 with `G = g^{-q/(q+d)}` is `coneConstant`. -/
lemma constant_eq (hd : 0 < d) {q c : ℝ} (hq : 0 < q) (hc₀ : 0 < c) (hc₁ : c < 1 / 2) {θ h R b : ℝ}
    (hg : 0 < coneG d c θ h R b) :
    (d * kappa d q c / q) ^ (-(q / d)) *
      (coneG d c θ h R b ^ (-(q / (q + d)))) ^ ((q + d) / d) = coneConstant d q c θ h R b := by
  have hκ := kappa_pos d hq hc₀ hc₁
  have hd' : (0 : ℝ) < d := Nat.cast_pos.mpr hd
  have he : -(q / (q + d)) * ((q + d) / d) = -(q / d) := by field_simp
  rw [← Real.rpow_mul hg.le, he, ← Real.mul_rpow (by positivity) hg.le, coneConstant]
  congr 1
  ring

end NestedChains
