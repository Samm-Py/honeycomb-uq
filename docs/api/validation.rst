Validation against the original model
=======================================

.. automethod:: honeycomb_uq.SROM.validate

Every statistic in this library describes the surrogate, and its interval covers
only sampling error. ``validate`` measures how far the surrogate is from the
original model, at fresh points and within an explicit budget of model runs.
Validation never changes the surrogate. If its points are later used to build
or refine a surrogate, they become construction data, and an independent check
of the result needs fresh points.

.. code-block:: python

   report = surrogate.validate(model, max_model_evaluations=200, seed=46, tolerance=1e-3)
   report.summary()               # status, RMSE, Q^2, tolerance verdict, ...
   report.order_rmse              # RMSE if every cell stopped at order 0, 1, 2, ...
   report.per_cell[:3]            # cells with the largest share of the squared error

   # Focus model runs on the cells that determine a tail estimate.
   tails = surrogate.output_distribution(1_000_000).diagnostics["tail_cells"]
   lower = [c["cell"] for c in tails["lower"]["cells"]]
   targeted = surrogate.validate(model, max_model_evaluations=200, cells=lower)

**Model values.**

- Values come from ``model.values(x)`` if it exists, else from order-0 jets,
  which are the values with no derivative work. That covers ``SparrowModel``
  and every jet provider. Otherwise ``model(x)`` is called.
- ``model`` must be passed explicitly, because a surrogate records its
  provider's identity, not the provider itself. A different, value-only model
  is allowed.
- Points are sent in batches of ``batch_size``. Every point sent counts against
  ``max_model_evaluations``, and the budget is never exceeded.
- A non-finite value fails its point. An exception fails its whole batch, its
  message is recorded, and validation continues.
- Failed points are not replaced: replacements would bias the sample toward
  regions where the model succeeds. Metrics use the successful points and the
  status becomes ``"incomplete"``. ``failures`` and
  ``diagnostics["failed_cells"]`` show what failed and where.

**Where to validate.** By default, points are IID from the joint input law, so
the metrics are global. With ``cells``, points are IID from the law
conditioned on those cells:

- Points are drawn from the joint law and kept if they fall in those cells. The
  rejected draws cost only cell lookups; only accepted points reach the model.
- Every metric is then conditional on those cells, and ``scope`` says so.
- ``diagnostics["estimated_mass"]`` is the cells' probability. If
  ``max_rejection_draws`` is reached first, the report gives the cells that were
  never reached.

On the 120-D benchmark-6 surrogate, the two cells holding the lower 1% tail had
7 times the global RMSE (12 times at the tail points themselves). A global
sample of 300 points places only about 10 points there.

**Metrics.**

- Bias with an interval, and RMSE with a log-scale interval. Also normalized
  RMSE (over the standard deviation of the model values) and
  :math:`Q^2 = 1 - \sum e^2 / \sum (f-\bar f)^2`.
- Absolute-error quantiles (50, 90, 95, 99%) with exact order-statistic
  intervals, and ``max_abs_error``, the largest error in the sample. It is a
  sampled maximum, not a bound.
- ``moments``: the surrogate's and the model's mean, variance and requested raw
  moments on the same points, with paired standard errors on their differences.
- ``per_cell``: count, order, RMSE, bias, sampled maximum, share of the squared
  error, and RMSE by truncation order. Cells are sorted by share, and carry the
  order-selection status after ``StagedOrder``.
- ``order_rmse``: the RMSE of every Taylor truncation, at no extra model cost.
  Errors that keep falling with order suggest raising the order. Errors that
  stall at the top orders mean the order is not the limit. On the benchmark
  surrogate the error fell tenfold per order up to order 2 and then stalled,
  the floor of its rank-3 directions.

**Heavy-tailed errors.** Surrogate errors are often extremely heavy-tailed:
most points have tiny errors and rare points have far larger ones. A few hundred
points then usually miss the rare errors, so the sample RMSE runs low and its
interval under-covers. On the benchmark surrogate, nominal 95% intervals covered
0.75-0.87 globally and 0.36-0.70 in tail cells, whatever the interval method.

- ``largest_error_share`` is the share of the summed squared error from the
  single largest error.
- ``rmse_dominated`` (share above 0.2) flags that the RMSE and its interval rest
  on a few points.
- The error quantiles and the tolerance verdict use exact binomial intervals,
  which remain valid for any error distribution.

**Tolerance.** With ``tolerance`` (absolute, or relative to the standard
deviation of the model values with ``relative=True``), the report asks whether
at least ``tolerance_level`` (default 0.95) of points have
:math:`|e| \le` ``tolerance``.

- ``tolerance["status"]`` is ``"met"`` when the Clopper-Pearson interval for
  that fraction lies at or above the level, ``"not_met"`` when it lies below,
  and ``"inconclusive"`` otherwise.
- When inconclusive, ``successful_points_needed`` estimates how many points
  would decide it.
- There is no tolerance on the maximum error, because a finite sample cannot
  confirm one.

**With fit.** ``SROM.fit(..., validation={"max_model_evaluations": 200,
"seed": 46})`` runs the same step after construction with the model ``fit``
already has, and attaches the report as ``surrogate.validation``.

.. autoclass:: honeycomb_uq.ValidationReport
   :members: summary
