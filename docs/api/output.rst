Output CDFs and quantiles
===========================

.. automethod:: honeycomb_uq.SROM.output_distribution

One sample serves every threshold and probability level. The results describe
the surrogate under its declared law; the original model is never called.

.. code-block:: python

   result = surrogate.output_distribution(100_000, thresholds=[2.5, 4.0], seed=7)
   result.cdf, result.cdf_interval              # P(Y <= y) at each threshold
   result.quantiles, result.quantile_interval   # at result.probabilities
   result.cdf_at(3.0), result.quantile_at([0.001, 0.999])   # later, from the kept sample
   result.diagnostics["tail_cells"]["upper"]["cells"][:3]

**IID sampling (default).** The ``n_samples`` outputs are kept and sorted, so
the empirical CDF and quantiles are exact for the sample.

- The quantile at level ``p`` is the order statistic :math:`X_{(k)}` with the
  smallest :math:`k` such that :math:`k/n \ge p`, with no interpolation. This
  inverse-CDF definition stays correct when the output has atoms, which order-0
  cells and flat regions produce. Ranks are computed so that, for example,
  :math:`0.07 \times 5000` counts as exactly 350.
- CDF values get Clopper-Pearson (exact binomial) intervals. Their coverage never
  falls below the nominal level, and they stay informative when no draw lies
  beyond a threshold.
- Quantile intervals are distribution-free order-statistic intervals
  :math:`[X_{(l)}, X_{(u)}]`, with each end holding with probability at least
  :math:`1-\alpha/2`, atoms included. An end beyond the sample is ``-inf`` or
  ``+inf``: a level below :math:`1/n` cannot be estimated from ``n`` draws.
- ``band`` is the DKW half-width :math:`\sqrt{\log(2/\alpha)/(2n)}`. With
  probability at least ``confidence``, the whole CDF lies within it.
- The sample depends on ``seed`` only, not on ``batch_size`` or ``threads``.

**Randomized QMC** (``sampler="rqmc"``). Each of ``replicates`` (default 8)
independent scrambles has ``n_samples`` scrambled Sobol' points (a power of two),
mapped through the law's ``transform_uniform``.

- A CDF value is the mean over scrambles, with a t-interval from their spread.
  The half-width is at least :math:`1/n`, the resolution of ``n`` points: in one
  dimension all scrambles can give the same count.
- Quantiles invert the pooled CDF. Their intervals collect the sample values whose
  CDF interval contains ``p``.
- ``cdf_standard_error`` is the replicate standard error, without the floor.
- RQMC was far more precise than IID at equal points for low-dimensional
  responses. Variance ratios for CDF values were about 2-1000 at three or fewer
  inputs and 1.2-2.9 at 20. Replicate intervals covered at 0.87-1.00 in repeated
  trials. There is no DKW band for RQMC.

**Not included.** The stratified sampler is not offered here. Its cell proposals
under-covered tail probabilities: 0.59-0.74 coverage even with ample tail draws
(see UQ_DESIGN.md, "Output CDFs and quantiles"). Tail-targeted importance
sampling is a possible later addition. Because surrogate evaluation is cheap,
IID with a large ``n_samples`` reaches small tail probabilities directly.

**Tail cells.** For the outermost requested levels below and above the median,
``diagnostics["tail_cells"]`` lists the cells holding the sample points beyond
those quantiles. Each entry has the cell's count, share and order and, for a
surrogate built with ``StagedOrder``, its order-selection status.
``cells_for_90_percent`` counts the cells that together hold 90% of the tail
points, and ``not_resolved`` lists tail cells whose order selection did not
resolve. Tails usually rest on very few cells: in the 120-D benchmark-6
surrogate, 1-2 of 48 cells held 90% of the 1% tails. Those cells are where
surrogate error matters most, so they are the first candidates for refinement,
validation, or a closer look at rare events.

Intervals cover integration error only. Tail estimates also inherit the
surrogate's error in its outer cells, where Taylor polynomials are evaluated
furthest from their anchors.

.. autoclass:: honeycomb_uq.OutputDistribution
   :members: cdf_at, quantile_at, sample_kept

``diagnostics`` also records ``cell_counts`` (sample points per cell), the
backend, threads, batch size, interval method, and elapsed time.
:meth:`honeycomb_uq.PreparedPoints.output_distribution` applies the IID
estimators to a fixed point set, which must be an IID sample of the law.
