Sensitivity analysis
======================

Sobol indices
-------------

.. automethod:: sparrow_srom.SROM.sobol_indices

Sobol indices describe the surrogate under its declared input law; the original
model is never called, so surrogate error carries into the indices. Estimates are
Monte Carlo: a closed form exists only for a single global polynomial, because
Voronoi cells are not product sets.

.. code-block:: python

   result = surrogate.sobol_indices(n_samples=16384, seed=5)
   result.first_order, result.first_order_standard_error
   result.total, result.total_standard_error
   result.scheme                     # "independent" or "gaussian_dependent"

   surrogate.sobol_indices(n_samples=4096, seed=5, sampler="rqmc")      # 8 scrambles
   surrogate.sobol_indices(n_samples=100_000, seed=5, estimator="rank")  # first order only

**Scheme selection.** ``dependence_scheme(law)`` picks the scheme from the law:

- ``Independent`` laws, and ``MultivariateNormal`` laws with a diagonal
  covariance, use classical indices. The Saltelli pick-freeze design costs
  :math:`N(d+2)` surrogate evaluations, with the Janon first-order and Jansen
  total estimators. The indices of an additive response sum to one.
- A ``MultivariateNormal`` with correlations uses dependent-input indices:
  :math:`S_i=\mathrm{Var}(\mathbb E[Y\mid X_i])/\mathrm{Var}(Y)` and
  :math:`S_{T_i}=\mathbb E[\mathrm{Var}(Y\mid X_{-i})]/\mathrm{Var}(Y)`. Partners
  are exact conditional draws (Matheron's rule), costing :math:`N(2d+2)`
  evaluations. :math:`S_i` includes effects carried through correlated inputs,
  :math:`S_{T_i}` is the input's own contribution, the indices need not sum to
  one, and :math:`S_i>S_{T_i}` is possible. Under strong correlation every
  :math:`S_i` can approach one, in which case the indices say little; Shapley
  effects (below) share the variance among the inputs.
- Any other law raises ``ValueError``. The limitation applies to dependent laws
  only: exact conditional sampling is implemented for correlated Gaussians and
  for nothing else. The rank estimator needs no conditional sampling, so it gives
  first-order indices for any law the surrogate can sample.

**Standard errors.**

- One IID run: delta-method errors from streaming per-row sums.
- Randomized QMC (``sampler="rqmc"``; ``n_samples`` must be a power of two): the
  spread over ``replicates`` independent scrambles.
- Rank estimator: an approximate subsample spread.

Calibration was checked over repeated seeds. Estimates are not clipped to
``[0, 1]``, and every index is NaN when the variance is zero
(``diagnostics["zero_variance"]``).

**Reproducibility.** Results depend on ``seed``, ``n_samples``, ``sampler``,
``replicates``, and ``estimator``, but not on ``threads``, ``lookup``, or
``backend`` (beyond floating-point rounding). The IID sample does not depend on
``batch_rows`` either: changing it alters only summation rounding.

**Performance.** All partners of one base sample A share a cell search:

- Swap partners and dependent total partners differ from A in one column.
- Dependent first-order partners move A along one fixed direction,
  :math:`\Sigma_{:,i}/\Sigma_{ii}`.

On the CPU (``lookup="auto"``), each partner's nearest anchor comes from A's
squared distances in O(anchors) instead of O(anchors × dimension). A winner is
accepted only when it clears a conservative roundoff envelope; otherwise the
partner uses the full lookup. Cell assignments therefore always match
``predict``, including ties, and ``lookup="full"`` reproduces the same indices.

On a 120-D surrogate (48 anchors, rank-3 directions, order 3, ``n_samples=4096``,
one thread), the update lookup took the independent case from 1.0 s to 0.26 s
and the correlated case from 2.2 s to 0.72 s. A batch holds at most
``batch_rows`` base rows, capped so that A's distance table stays under 64 MiB.
``backend="cuda"`` evaluates every partner on the GPU with full lookup.

.. autoclass:: sparrow_srom.SobolIndices

``evaluations`` counts surrogate evaluations over all replicates.
``diagnostics`` records the backend, threads, lookup, batch rows, output shift
(the first batch mean; the estimators are shift invariant), standard-error
method, evaluations per row, and elapsed time.

.. autofunction:: sparrow_srom.dependence_scheme

Shapley effects
---------------

.. automethod:: sparrow_srom.SROM.shapley_effects

Shapley effects divide :math:`\mathrm{Var}(Y)` among the inputs, including
interaction and dependence contributions. They are nonnegative in exact
arithmetic and sum to one; estimates sum to one exactly, though individual
estimates can be slightly negative. For independent inputs an interaction is
shared equally among its members, so with two inputs
:math:`\mathrm{Sh}_i=(S_i+S_{T_i})/2`. The cost function is
:math:`c(J)=\mathbb E[\mathrm{Var}(Y\mid X_{-J})]` with :math:`c(\emptyset)=0`
and :math:`c(\text{all})=\mathrm{Var}(Y)`.

.. code-block:: python

   result = surrogate.shapley_effects(n_permutations=2048, seed=5)
   result.effects, result.standard_error, result.method

The same law support as for Sobol indices applies: conditional draws of any
subset of inputs are needed, so the law must be independent or a multivariate
normal. No rank-type alternative is offered.

**Random permutations** (Song, Nelson, and Staum; the default). Each permutation adds the
inputs one at a time, and the change in :math:`c` is credited to the input just
added. Each :math:`c(J)` is the sample variance of ``n_inner`` conditional draws
of :math:`X_J` given ``n_outer`` draws of the other inputs. The final step uses
:math:`\mathrm{Var}(Y)` from ``n_variance`` separate IID draws. Two refinements
of the published estimator reduce its noise while keeping it unbiased:

- Permutations come in blocks of :math:`d` cyclic rotations of a random
  permutation. Every input then takes every position once per block, and each
  rotation is still a uniform random permutation. ``n_permutations`` is rounded
  up to whole blocks (at least two), and standard errors use the spread over
  blocks.
- The steps of one permutation share their outer draws and inner noise (common
  random numbers). Consecutive :math:`c(J)` estimates are then positively
  correlated, so their differences are less noisy.

For correlated Gaussians, every step's conditional draw comes from a single
factorization of the permuted precision matrix, plus a cumulative sum costing
:math:`O(d^2)` per inner draw. The total cost is
``n_variance + n_permutations (d-1) n_outer n_inner`` evaluations.

**Exact method** (``exact_permutations=True``). Every nonempty proper subset is
estimated with ``n_outer`` outer draws (all subsets share them) and combined
with the Shapley weights. This is equivalent to enumerating all permutations.
By default ``n_outer`` matches the random-permutation budget. The method allows
at most 12 inputs.

**Measured efficiency.** At equal evaluation budgets (20 seeds; linear
correlated-Gaussian and interacting independent-uniform responses, :math:`d=2`
to 6), the rotation-blocked random permutations were as accurate as the exact
method or better. Their empirical standard errors were 0.6–1.0 times those of
the exact method, which spends its budget on fewer outer draws. Common random
numbers reduced the spread by 20–30% in five of six cases (tied in the sixth),
and rotation blocks reduced it by up to 2.6 times for small :math:`d`. Reported
standard errors agreed with the spread over seeds to within about 20%. Random
permutations are therefore the default for every :math:`d`; the exact method
remains for comparison and for checking.

**Performance.** On the 120-D benchmark-6 surrogate, 1200 permutations (about
0.49 million evaluations) took 1.4 s for independent inputs and 2.1 s for
correlated ones. Points are drawn in chunks of whole permutations from
separate permutation, outer, and inner streams. Changing ``batch_rows`` or
``threads`` therefore changes only rounding.

.. autoclass:: sparrow_srom.ShapleyEffects
