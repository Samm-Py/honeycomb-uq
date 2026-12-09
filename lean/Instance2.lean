import Solution2
import NestedChains.ConeConstant

/-!
# The simple case is not vacuous: the uniform law on the unit ball

One concrete instance that meets every hypothesis of `NestedChains.nested_chain_rate_cone`: the
uniform law on the closed unit ball of `ℝ^d`, with `a₁` its centre, the cone of half-angle `π/3` and
length `1` pointing at the centre, diameter `2`, density level `1 / V_d`, a chain that starts from
the single anchor `a₁`, and no polish (the identity step). Not part of the trusted statement.
-/

open MeasureTheory ProbabilityTheory Metric
open scoped ENNReal NNReal Real InnerProductSpace

noncomputable section

namespace NestedChains

variable {d : ℕ}

/-- The uniform law on the closed unit ball. -/
def uniformBall (d : ℕ) : Measure (Space d) := volume[|closedBall (0 : Space d) 1]

instance (d : ℕ) : IsProbabilityMeasure (uniformBall d) :=
  cond_isProbabilityMeasure_of_finite (measure_closedBall_pos volume _ one_pos).ne'
    measure_closedBall_lt_top.ne

/-- The unit ball satisfies the cone condition with half-angle `π/3` and length `1`: at `z ≠ 0` the
cone points at the centre. -/
lemma coneCondition_unitBall (hd : 0 < d) :
    ConeCondition (closedBall (0 : Space d) 1) (π / 3) 1 := by
  intro z hz
  rw [mem_closedBall, dist_zero_right] at hz
  by_cases hz0 : z = 0
  · refine ⟨EuclideanSpace.single ⟨0, hd⟩ 1, by simp, fun y hy => ?_⟩
    rw [mem_closedBall, dist_zero_right]
    simpa [hz0] using hy.1
  · have hzpos : 0 < ‖z‖ := norm_pos_iff.mpr hz0
    refine ⟨(-‖z‖⁻¹) • z, ?_, fun y hy => ?_⟩
    · rw [norm_smul, norm_neg, norm_inv, norm_norm, inv_mul_cancel₀ hzpos.ne']
    · obtain ⟨hy1, hy2⟩ := hy
      rw [Real.cos_pi_div_three, real_inner_smul_right] at hy2
      rw [mem_closedBall, dist_zero_right]
      have hnorm : ‖y‖ ^ 2 = ‖z‖ ^ 2 + 2 * ⟪y - z, z⟫_ℝ + ‖y - z‖ ^ 2 := by
        have := norm_add_sq_real z (y - z)
        rw [add_sub_cancel, real_inner_comm] at this
        exact this
      have hβ : ⟪y - z, z⟫_ℝ ≤ -(‖z‖ * ‖y - z‖) / 2 := by
        have h1 := mul_le_mul_of_nonneg_left hy2 hzpos.le
        have h2 : ‖z‖ * (-‖z‖⁻¹ * ⟪y - z, z⟫_ℝ) = -⟪y - z, z⟫_ℝ := by
          field_simp
        linarith
      have hs0 := norm_nonneg (y - z)
      have hsq : ‖y‖ ^ 2 ≤ 1 := by
        rw [hnorm]
        rcases le_total ‖y - z‖ ‖z‖ with hle | hle
        · nlinarith
        · nlinarith
      exact (pow_le_one_iff_of_nonneg (norm_nonneg y) two_ne_zero).mp hsq

/-- Every hypothesis of `nested_chain_rate_cone` holds for the uniform law on the unit ball, with
`c = 1/4`, so the theorem's conclusion holds for it. -/
theorem unitBall_example (hd : 0 < d) (q : ℝ) (hq : 0 < q) (N : ℕ) (hN : 0 < N) :
    ∫⁻ a, J (uniformBall d) q a
        ∂(chainLaw (uniformBall d) q (Measure.dirac fun _ : Fin 1 => (0 : Space d))
          (fun _ => Kernel.id) N) ≤
      ENNReal.ofReal (coneConstant d q (1 / 4) (π / 3) 1 2 (unitBallVolume d)⁻¹
        * (N : ℝ) ^ (-(q / d))) := by
  have hV : 0 < unitBallVolume d :=
    ENNReal.toReal_pos (measure_closedBall_pos _ _ one_pos).ne' measure_closedBall_lt_top.ne
  refine (nested_chain_rate_cone (uniformBall d) hd q hq (1 / 4) (by norm_num) (by norm_num)
    (closedBall 0 1) (ae_cond_mem measurableSet_closedBall) 2 ?_ (π / 3) 1 (by positivity)
    (by linarith [Real.pi_pos]) one_pos (coneCondition_unitBall hd) (unitBallVolume d)⁻¹
    (inv_pos.mpr hV) ?_ 0 (mem_closedBall_self zero_le_one) one_pos
    (Measure.dirac fun _ : Fin 1 => (0 : Space d)) ?_ (fun _ => Kernel.id) ?_ N hN).2
  · -- the diameter of the unit ball is at most 2
    intro x hx y hy
    rw [mem_closedBall, dist_zero_right] at hx hy
    calc dist x y ≤ ‖x‖ + ‖y‖ := by rw [dist_eq_norm]; exact norm_sub_le x y
      _ ≤ 2 := by linarith
  · -- the density is `1 / V_d` on the ball
    intro A _
    rw [uniformBall, cond_apply measurableSet_closedBall, Set.inter_comm,
      ENNReal.ofReal_inv_of_pos hV, unitBallVolume,
      ENNReal.ofReal_toReal measure_closedBall_lt_top.ne]
  · -- the chain starts at the centre
    rw [ae_dirac_eq]
    exact Filter.eventually_pure.mpr rfl
  · -- the identity step keeps the first anchor and `J_q`
    intro N a
    rw [Kernel.id_apply, ae_dirac_eq]
    exact Filter.eventually_pure.mpr ⟨rfl, le_rfl⟩

end NestedChains
