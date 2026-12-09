Automatic order selection and cell sampling
===============================================

Staged band refinement
--------------------------

.. autoclass:: sparrow_srom.StagedOrder
   :members: validate, run

Pass a ``StagedOrder`` as ``order`` to ``SROM.build`` or ``SROM.fit``. Every cell
is built at ``base_order`` (at least 1); each round then tests the last
``guard_bands`` Taylor bands of every open cell on a weighted pilot sample and
raises the highest-ranked failing cells by ``order_step`` through ``SROM.refine``.
Higher-order jets are therefore generated only where needed, and a provider that
implements the residual method extends its saved states instead of rerunning.

.. code-block:: python

   policy = ss.StagedOrder(max_order=6, atol=1e-8, rtol=0.0, seed=2)
   surrogate = ss.SROM.build(input_srom, model, order=policy, distribution=law)
   surrogate.order_selection.statuses      # one per cell
   ss.SROM.build(input_srom, model, order=surrogate.order_selection, distribution=law)  # rebuild

Before any model work, ``build`` freezes directions (running a ``LocalPCA`` policy
if given), preflights every provider shape from ``base_order`` to ``max_order``,
and checks the per-cell coefficient limit at ``max_order``. Construction budgets
(``max_model_evaluations``, ``max_generated_coefficients``) and
``release_states`` belong to the policy and are cumulative, including the base
build; passing them to ``build`` as well is an error.

**Band scores and tests.** Band m of cell k is the degree-m part of its Taylor
polynomial; its score is the estimated :math:`\mathbb E[1\{X\in\Gamma_k\}\,
\mathrm{band}_m(X)^2]`. A band passes when the one-sided normal interval of the
per-draw observations :math:`\omega\,1_{\Gamma_k}(\mathrm{band}_m^2 - atol - rtol\,T^2)`
lies at or below zero, so ``atol`` is shared across cells by estimated mass and
``rtol`` is relative to the cell's second-moment contribution. The default
``multiplicity="bonferroni"`` divides ``1-confidence`` by the number of band tests
in the round; the correction holds within a round, not across rounds. Ranking and
the not-decaying flag use point estimates.

**Cell statuses.** ``resolved`` (every guard band passed; the cell keeps its
order, including those bands), ``order_limit`` (reached ``max_order`` without
resolving), ``not_decaying`` (band scores stopped shrinking over the last
``guard_bands`` orders; the cell backs off to the order in ``[guard_bands, P_k]``
with the smallest guard-window score, a truncation needing no model work, and
``backed_off`` records the choice; with ``on_nondecay="continue"`` the cell keeps
refining, is only flagged, and keeps its final order), ``insufficient_samples`` (effective sample size below
``min_effective_samples`` after the pilot budget; ``fallback_order="current"``
keeps the current order, an integer truncates or refines to it), ``unresolved``
(tests still inconclusive at the pilot budget; the cell keeps its order), and
``budget_exhausted`` (the construction budget stopped the policy). None of these
certifies model accuracy.

**Pilot sampling.** By default (``sampler="iid"``) the pilot is one shared IID
sample of ``pilot_samples`` draws from the joint law, doubled within
``max_pilot_samples`` (total draws) whenever a cell's effective sample size is
inadequate or its tests are inconclusive below ``max_order``. With
``sampler="stratified"``, ``pilot_samples`` draws are split equally across cells
and only the cells that need more draws grow. The Bonferroni divisor is fixed at the start of each round.

.. autoclass:: sparrow_srom.OrderSelection
   :members: summary

``rounds`` records, per round, the number of band tests and the normal quantile,
eligible and selected cells (``[cell, old, new, score]``), newly terminal
statuses, pilot draws, pilot estimates of the output mean and variance, and
cumulative construction cost. ``sampler`` holds the sampler diagnostics.

.. autoclass:: sparrow_srom.CellPilot
   :members: band, score, second_moment, band_test

Limitations
^^^^^^^^^^^^^^^

Band decay is a heuristic, not an error estimate. A vanishing band can make a
cell look resolved (``guard_bands`` reduces but does not remove this). Growing
bands are detected only once a cell has ``2*guard_bands`` bands. Band scores come
from the surrogate itself, so where the Taylor series is not converging over a
cell they cannot identify its most accurate order: back-off helps but can still
leave a cell at a higher order than the best one, and cells whose bands rise and
then shrink are not flagged at all. Check selected surrogates against
independent model evaluations.

Cell samplers
-----------------

.. autoclass:: sparrow_srom.CellStratifiedSampler
   :members: grow, points, weights, draws, estimate, mass, ess, acceptance, diagnostics

.. autoclass:: sparrow_srom.IIDSampler
   :members: grow, points, weights, draws, estimate, mass, ess, diagnostics

.. autofunction:: sparrow_srom.cell_sampler

Both samplers store only in-cell draws and their weights; ``draws(k)`` counts all
draws behind cell k's estimator, so out-of-cell draws contribute zero
observations. ``estimate(k, values)`` returns an unbiased estimate of
:math:`\mathbb E[1\{X\in\Gamma_k\}h(X)]` and its standard error from ``h`` at the
in-cell draws. Stratified estimates for different cells are independent; IID
estimates share one sample. Importance weights are density ratios; they are
unrelated to fitted input SROM probabilities.
