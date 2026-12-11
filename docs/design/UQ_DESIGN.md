# Fixed-cell order selection and Python UQ interface

This design began from section 2.3 of an early manuscript draft.
Local covariance selection is now implemented as `LocalPCA`, with a frozen
`DirectionSelection`; see [its API](../api/directions.rst). The automatic order
policy names and later UQ signatures below remain proposed interfaces. Order
selection was revised on 2026-09-30: staged refinement, which generates
higher-order jets only in selected cells, replaced computing order-B jets in every
cell as the default automatic strategy. On the same date, Bonferroni correction
became the default for order tests, and cell-stratified defensive importance
sampling was adopted as the default for pilot samples and final output moments.
Efficiency tests later that day reversed the sampler choice: IID sampling is the
default for both, and stratified sampling is an option.

## Scope

Phase 1 includes automatic order selection on a fixed Euclidean Voronoi
partition. Optimize the input SROM first, then choose each response polynomial's
order. For DD-SROM, direction bases and their ranks may differ across cells and
are supplied or selected from local input covariance before jet generation.
The support points, partition, derivative strategy, and resulting direction
bases stay fixed during order selection. Phase 2 adds response-driven anchor
acquisition/partition changes and adaptive GP comparisons.

Offer these order configurations:

- A fixed order for every cell.
- An explicit array of orders, one per cell.
- Targeted refinement: raise the orders of chosen cells on an existing surrogate,
  generating jets only for those anchors (`refine`).
- Staged band refinement, the default automatic policy: start every cell at a base
  order and repeatedly refine the cells whose most recent Taylor bands remain
  large on a pilot sample.
- Reference mode: local successive-second-moment stabilization, based on equation
  (28), using jets precomputed through a maximum order B in every cell.

Decided (2026-09-30): construction efficiency is a primary goal.
Automatic selection therefore generates higher-order jets only in the cells it
selects, instead of computing order-B jets everywhere and truncating them. The
reference mode reproduces the proposal's policy and provides a comparison on
identical anchors and bases; its jet cost equals a uniform order-B build. The
proposal's iterative bulk selection (the third method) survives as the staged
policy's cell-selection step.

Pilot samples for order decisions and final output moments are IID draws from
the joint input law by default. Drawing each cell from its own defensive
importance-sampling proposal is an option; see "Cell-stratified defensive
importance sampling" below.

## Variable directional rank and local covariance selection

Each DD-SROM cell has its own basis `B_k` of shape `(D,r_k)` and order `P_k`,
requiring `binomial(r_k+P_k,P_k)` coefficients. Accept a list of per-anchor bases
or a callback receiving the finalized optimized support and stable anchor IDs.
One shared basis remains a convenience option. Validate linear independence and
provider support for every required rank/order pair before model execution.

The simple automatic baseline is local PCA. Draw a separate, seeded geometry
sample from the original joint input distribution, assign it to the fixed
Euclidean cells, and estimate

```text
mu_k = E[X | X in Gamma_k]
Sigma_k = E[(X-mu_k)(X-mu_k)^T | X in Gamma_k]
```

Use the points within the cell to estimate these quantities; neither a single
anchor nor its optimized SROM weight determines conditional covariance. Even for
Gaussian inputs, a cell-conditioned law is generally truncated, so do not reuse
the unconditional covariance as every cell's covariance.

Sort eigenvalues `lambda_1 >= ... >= lambda_D >= 0` and take their orthonormal
eigenvectors as candidate directions. For positive trace, choose the smallest
`r_k` satisfying

```text
sum_{j=1}^{r_k} lambda_j / sum_{j=1}^D lambda_j >= variance_fraction
```

Expose `variance_fraction`, `min_directions`, and `max_directions`, with
`1 <= min_directions <= max_directions <= D`. A fraction such as 0.99 is an
illustrative setting, not an output-accuracy tolerance. If the user's explicit
rank cap prevents reaching it, report the achieved fraction and capped status.
If the selected rank/order is unsupported by the provider or exceeds a resource
limit, stop with diagnostics rather than lowering it automatically. Never silently
claim the variance target was reached or change to a different basis.

Covariance selection uses physical input coordinates without feature scaling or
whitening. Its result depends on input units, as does the chosen Euclidean
geometry. It only chooses derivative directions; nearest-anchor distances remain
full-dimensional and Euclidean.

Covariance is centered at the cell mean, but TSEs are anchored at `x_k`. The
anchor-relative displacement second moment is

```text
E[(X-x_k)(X-x_k)^T | Gamma_k]
  = Sigma_k + (mu_k-x_k)(mu_k-x_k)^T
```

Thus local PCA controls centered input spread, not necessarily displacement from
the anchor. Report the discarded component of `mu_k-x_k`. An anchor-centered
second-moment selection policy can be considered later as an explicit alternative;
do not silently substitute it for covariance or move the Taylor expansion point.

Require occupancy/rank diagnostics and a bounded geometry-sampling budget.
An empirical zero eigenvalue can reflect too few samples, not true lack of
variation. Increase input-only sampling within the budget for inadequate cells.
If the covariance remains unidentifiable, has effectively zero trace, or has an
ambiguous cutoff in a tied/near-tied eigenvalue cluster, report the condition.
Where allowed by rank limits, retain an entire tied cluster rather than arbitrarily
splitting it. Fix eigenvector sign conventions and compare invariant subspaces in
tests, since eigenvectors within a repeated-eigenvalue subspace are not unique.

Require an explicit user fallback basis for unresolved automatic selection, or
stop construction with affected anchor IDs. Do not automatically choose a costly
full-dimensional jet, pretend there are zero required directions, or reuse the
order fallback as a direction-selection rule. A constant cell requires only its
anchor value at prediction, but raising its order requires a resolved basis.

Freeze bases/ranks before generating jets. Order selection then uses independent
pilot draws conditional on that frozen construction; changing bases after jet
generation requires compatible transformed or newly generated coefficients.
Record geometry-sampling and eigensolve work separately. Stream moments or use
appropriate SVD/eigenvalue algorithms under explicit memory limits; no covariance
computation is needed in the final prediction loop.

This is a geometry-based heuristic, not response-sensitive dimension reduction.
A direction with tiny input variance can dominate `f(X)` if the function is very
sensitive along it. Include such counterexamples and assess retained directions
through optional model validation. Higher Taylor order cannot compensate for
discarding that direction. Response-sensitive selection is a later extension.

PCA reference for covariance eigenvectors and explained variance:
[scikit-learn PCA documentation](https://scikit-learn.org/stable/modules/generated/sklearn.decomposition.PCA.html).

## Cell-stratified defensive importance sampling

Decided (2026-09-30, revising an earlier decision the same day):
IID sampling from the joint input law is the default for order-selection pilots
and final output moments, and cell-stratified defensive importance sampling is an
option (`sampler="stratified"`). It was first adopted as the default, but tests
showed it less efficient than IID for global moments of well-behaved responses
and ineffective for a nearly degenerate correlated law in high dimension (see the
findings below and under "Stratified final-moment estimator"). It pays off for
tail-dominated statistics and per-cell quantities of rare cells. Local PCA geometry samples,
validation samples, and Sobol/Shapley designs remain IID or use their own
joint/conditional designs; weighted geometry covariances are a later option.

### Stratum estimators

Each Voronoi cell is a stratum. For cell k, draw `n_k` IID points `Y_k,i` from a
proposal density `q_k` and weight them by the density ratio

```text
omega_k,i = rho(Y_k,i) / q_k(Y_k,i)
```

where `rho` is the joint input density. For an integrand `h`, the stratum estimator

```text
I_hat_k[h] = (1/n_k) sum_i omega_k,i 1_Gamma_k(Y_k,i) h(Y_k,i)
```

is unbiased for `I_k[h] = E[1_{X in Gamma_k} h(X)]` whenever `q_k>0` wherever
`rho*1_Gamma_k*h` is nonzero. Draws landing in other cells contribute zero to
stratum k. With `h=1` it estimates the cell mass `w_k=P(X in Gamma_k)` directly, as
`w_hat_k=I_hat_k[1]`, so a rare cell needs no large global sample to estimate its
probability. Standard errors follow from the per-draw observations as
`sd/sqrt(n_k)`. Strata use independent draws, so sums over cells have
`SE^2 = sum_k SE_k^2`.

IID sampling is the special case `q_k=rho`, `omega=1`, with one sample of size N
shared by all cells; then `I_hat_k[h] = (1/N) sum_{j: X_j in Gamma_k} h(X_j)` and
`w_hat_k=n_k/N`. Shared IID samples make cell estimates dependent, so sums over
cells use the global sample variance rather than a sum of per-cell variances.

Keep three kinds of weight distinct: optimized input SROM probabilities `p_k`,
cell masses `w_k`, and importance weights `omega`. Importance weights are density
ratios that make proposal draws represent the input law. They are not SROM
probabilities, and neither SROM probabilities nor cell masses multiply them again.

### Defensive proposals

Use the defensive mixture

```text
q_k = beta*rho + (1-beta)*g_k,   0 < beta <= 1
```

Because `q_k >= beta*rho`, every weight satisfies `omega <= 1/beta`. The mixture
covers the whole input support, including unbounded outer cells, so estimators
stay unbiased with bounded weights even where the local component fits poorly.
`beta=1` reduces to IID sampling from `rho` with rejection outside the cell.
Proposed default `defensive_fraction=beta=0.2`, to be tuned in benchmarks.

Proposed default local component: a Gaussian `g_k` centered at the anchor with
isotropic covariance `sigma_k^2 I`, with `sigma_k*sqrt(D) = h_k`, where `h_k` is the
distance from `x_k` to its nearest other anchor. The cell contains the ball of
radius `h_k/2` about its anchor, and a D-dimensional Gaussian's typical radius is
about `sigma*sqrt(D)`, so this scale needs no samples and does not spread draws
further as dimension grows. Options:

- A covariance-informed component from a frozen local PCA selection, using the
  anchor-relative second moment `Sigma_k+(mu_k-x_k)(mu_k-x_k)^T` so the proposal
  follows both the spread of the cell's input mass and its offset from the anchor.
- A Student-t local component for heavier tails.

For bounded product laws, truncate `g_k` to the support box; a diagonal covariance
keeps its normalizing constant exact as a product of one-dimensional normal CDF
differences. Otherwise, draws outside the support receive zero weight.

**Finding (2026-09-30): the isotropic default fails for nearly degenerate
correlated laws in high dimension.** For benchmark 6 (120 inputs, squared-
exponential covariance with about three effective dimensions, 48 cells), draws
from the isotropic local component land where the input density is negligible
and receive near-zero weight, so only the `beta` fraction drawn from `rho` counts.
With 4000 draws per cell, acceptance was 0.2-1% and effective sample sizes
(7, 2, 32, 40, 11, 12 for six cells) fell below those of IID sampling with the
same draws (62, 8, 138, 113, 62, 63). The staged policy then marked 36 of 48
cells as having insufficient samples. Two candidate fixes were prototyped:

- A local component shaped like the law, `N(x_k, c^2 Sigma)`, raised acceptance
  to 10-60% but left effective sample sizes unchanged: shrinking all 120 whitened
  dimensions makes `g_k` exceed `rho` by a factor near `e^98` at `c=0.5`, so its
  draws again get negligible weight. Voronoi cells are narrow only along the
  dominant directions and span the law along the others.
- Shrinking only in the law's dominant subspace (whitened top-r directions, r=4
  here) and keeping `rho` elsewhere makes weights depend on r coordinates. It
  helped the rare cell (effective sample size 63 against 8 for IID) but not the
  others (for example 35 against 62): a Gaussian at the anchor is too narrow for
  the cell, so most of each cell is still covered only by `rho` draws.

Open decision: a proposal fitted to each cell's input cloud (for example the
cell's conditional mean and covariance in the dominant subspace, estimated from
a pilot, with `rho` in the remaining directions) is the likely remedy; it is
parked for now. IID sampling, the default, is used for such laws.

### Requirements

Each input law used with this sampler evaluates its joint log density.
Independent products sum marginal log densities; multivariate Gaussians use the
joint density through the covariance factorization. Weights must use the joint
density: product-of-marginals weights for a correlated law would break the
dependence the plan requires preserving. Compute weights in log space. Laws
available only through a sampler require `sampler="iid"`.

### Adequacy and diagnostics

Replace raw cell counts with the effective sample size of each stratum's in-cell
weights,

```text
ESS_k = (sum_i omega_k,i 1_Gamma_k(Y_k,i))^2 / sum_i (omega_k,i 1_Gamma_k(Y_k,i))^2
```

with proposed default `min_effective_samples=32`, matching local PCA's
`min_cell_samples`. For IID sampling, ESS equals the raw in-cell count. Report per
stratum the acceptance rate (the fraction of draws from `q_k` landing in the
cell), ESS, maximum weight, and `w_hat_k` with its standard error. Report the
mass-sum check `sum_k w_hat_k - 1` with its standard error; a large discrepancy
signals a proposal or lookup problem. Acceptance can be low in high dimensions;
rejected draws cost only input sampling and lookup, never model calls, and count
against the draw budget.

### Growth, allocation, and reproducibility

Grow samples per stratum: add draws only to cells whose decisions are
inconclusive or whose ESS is inadequate, leaving other strata unchanged. Derive
each stratum's random stream from the seed and the stable anchor ID, so growing
one stratum never changes another's draws. Sample budgets count all proposal
draws, including those landing outside their cell.

For per-cell decisions, start with equal draws per stratum. For global estimates,
use Neyman allocation. Because the weighted observations already carry cell mass,
the variance of a sum over strata is `sum_k sigma_k^2/n_k`, where `sigma_k` is the
standard deviation of `omega*1_Gamma_k*h` under `q_k`; it is minimized by
`n_k proportional to sigma_k`. Reserve a per-stratum minimum first, round the
remainder to integers by largest remainder, and record the allocation. Allocation
may use pilot estimates; the estimates themselves use fresh draws, so the choice
of allocation does not bias them.

The first implementation discards stratum-k draws that land in other cells.
Reweighting every draw against the full mixture of proposals (the
deterministic-mixture or balance-heuristic estimator) would reuse them at the cost
of evaluating every proposal density at every draw; it is a later option.

### Limits

Unbiasedness and bounded weights do not guarantee low variance: a poorly matched
local component degrades toward rejection sampling from `rho`. The normal
approximation used by the decision tests relies on finite weight variance, which
the defensive bound provides. The classical result that proportional
stratification never increases variance assumes exact conditional sampling with
known cell masses; it does not transfer automatically when masses are estimated
and proposals are mixtures. Compare samplers at matched draw budgets in the
benchmarks. Claims of novelty for this construction require a literature check.

## Pilot samples, moments, and band scores

Draw and retain a seeded pilot sample: IID from the joint input law by default,
or cell-stratified with `sampler="stratified"`. Reuse the same points, weights, and
assignments for every candidate order and refinement round. At cell k and order p,
define the estimated contribution to the global raw second moment as

```text
C[k,p] = I_hat_k[T[k,p]^2]
mu2 = sum_k C[k,P_k]
```

With IID sampling, `C[k,p] = (1/N) sum_{j: X_j in Gamma_k} T[k,p](X_j)^2`. This is
an unconditional cell contribution. The conditional second moment divides by the
estimated cell mass `w_hat_k`. Relative changes agree when `w_hat_k>0` and no
absolute tolerance is used; absolute tolerances must specify which quantity they
scale.

At order zero, `C[k,0]=w_hat_k*f(x_k)^2`. Optimized input SROM probabilities can
replace `w_hat_k` here only if equality with cell masses is established or a
different integration rule is explicitly intended.

Maintain first moments as well: variance is `E[T^2]-E[T]^2`, not `E[T^2]`.
Use stable variance accumulation for reporting. The contribution of a cell to
variance at a fixed stage can be defined as `E[(T-E[T])^2 1_Gamma_k]`, but the
global mean changes with refinement, so all such contributions can change.

### Taylor bands and band scores

Split cell k's expansion by total degree in its local coordinates `t`, where
`t=x-x_k` for FD-SROM and `t=B_k^+(x-x_k)` for DD-SROM:

```text
band[k,m](x) = sum_{|beta|=m} b_k,beta t^beta
T[k,p](x) = sum_{m=0}^{p} band[k,m](x)
```

`band[k,0]` is the anchor value. For `m>=1`, `band[k,m]=T[k,m]-T[k,m-1]` is the
change produced by raising the cell from order m-1 to m. Graded coefficient
storage makes each band a contiguous coefficient slice, so evaluating bands on
pilot points requires no model or provider call. Define the band score

```text
s[k,m] = I_hat_k[band[k,m]^2],   m >= 1
```

With IID sampling, `s[k,m] = (1/N) sum_{j: X_j in Gamma_k} band[k,m](X_j)^2`.
Properties relied on by the staged policy:

- Like `C[k,p]`, it is an unconditional contribution: `s[k,m]` equals the cell
  mass times the conditional mean-square band, so low-probability cells score low.
- Scores are nonnegative, so contributions cannot cancel across cells. Their sum
  over cells, `sum_k s[k,P_k]`, is the pilot mean-square change of the surrogate
  that removing every cell's highest retained band would cause.
- Scores measure the surrogate change directly. The second-moment change
  `C[k,m]-C[k,m-1] = I_hat_k[2 T[k,m-1] band[k,m] + band[k,m]^2]` has a cross
  term that scales with the response offset and can cancel.
- Scores grow with cell size through `|t|^m`, so large cells with slowly decaying
  coefficients rank high without a separate size factor.

For example, `f(x)=exp(x)` at anchor 0 has bands `x^m/m!`. On a uniform cell
`[-0.5,0.5]` their conditional mean squares for m=1,2,3 are 0.083, 0.0031, and
6.2e-5; on `[-2,2]` they are 1.33, 0.80, 0.25, 0.049, and 0.0065 for m=1,...,5.
The small cell resolves at low order and the large cell continues to refine.

The band score is a coefficient-decay indicator, analogous to decay indicators
used for p-refinement. It measures the most recent change, not the remaining
truncation error: the degree-p band is not generally an estimate or bound for
the order-p remainder.
Its use assumes bands continue to shrink; the staged policy's guards below
address vanishing and growing bands but do not make it a certificate.

### Occupancy and budgets

Require pilot sample and construction budgets. Report sample counts, ESS, and a
configurable minimum effective sample size (the raw in-cell count for IID
sampling). If a cell's ESS is inadequate, grow its stratum (or, for IID sampling,
the common pilot) up to the budget; then apply the configured `fallback_order` and
label those cells "insufficient samples."

- Staged refinement: default `fallback_order="current"` (confirmed 2026-09-30).
  The cell keeps its current order, normally `base_order`, and is not refined
  further. Choosing `base_order` already accepts that order in every cell before
  any test, so keeping it where no test is possible adds no model work and
  discards no computed band. With stratified sampling this status is rare and
  usually signals poor proposal acceptance, so report it with the ESS diagnostics.
- Reference mode: default `min(1,B)`, since every cell holds jets through B and a
  predictable low order is safer than B where accuracy cannot be assessed.
- An explicit integer fallback must lie in `[0,B]`. At or below the cell's
  current order it truncates the stored jet without a provider call; above it,
  staged refinement applies it through `refine`.

Neither default is an accuracy guarantee. Do not interpret an
empty pilot cell or zero accepted draws as evidence of zero probability or zero
error. Use separate samples for final moment/sensitivity estimation and validation.

## Sampling uncertainty and tolerance budgets

Confirmed default: use budget-controlled sampling-uncertainty checks for automatic
order selection. Expose the initial `pilot_samples` and total
`max_pilot_samples`, counting all draws. Grow samples in batches only when needed
to resolve decisions: per stratum for the stratified sampler, or the common pilot
for IID sampling. Recompute affected scores, comparisons, and cell-mass
allocations on the grown samples. All candidate orders use the same points. This
evaluates stored jets and does not call the original model or the jet provider.

Staged refinement tests band scores against cell tolerances. Each stratum draw
contributes `Y_k,i = omega_k,i*1_Gamma_k(Y_k,i)*band[k,m](Y_k,i)^2`, whose mean is
`s[k,m]`; estimate uncertainty from these observations. The reference mode
compares orders p and q in cell k using paired contributions
`Z_k,i = omega_k,i*1_Gamma_k(Y_k,i)*(T[k,q]^2-T[k,p]^2)` at the same draws. Their
mean is the estimated moment change. Estimate uncertainty from these paired
observations rather than treating the two order estimates as independent. With
IID sampling, `omega=1` and the observations run over the shared pilot. Minimum
ESS remains necessary: no observed contribution is not proof of zero uncertainty
in a rare cell. Appropriate finite moments and sample adequacy are prerequisites
for the selected uncertainty estimator.

Interpret the public `atol` as a global absolute tolerance in response-squared
units: on band scores for staged refinement and on second-moment changes for the
reference mode. Set `atol_k=atol*w_hat_k`, using the estimated cell masses, so the
allocations sum to `atol` up to the mass-sum discrepancy. Because `s[k,m]` and
`atol_k` both scale with the cell mass, `s[k,m] <= atol_k` in a cell with positive
mass means a conditional mean-square band of at most `atol`. These are estimated
cell masses, not optimized input SROM weights. Cells without adequate ESS remain
unresolved rather than passing a zero-budget test. Keep `rtol` relative to each
cell's current second-moment contribution `C[k,P_k]`.

Use an uncertainty-aware pass/inconclusive/fail decision for each test, assessing
uncertainty jointly in the tested quantity (band score or moment difference), the
reference contribution, and the estimated cell-mass allocation. Confirmed
(2026-09-30): fold all three into one per-draw observation. For a staged band test,

```text
D_k,i = omega_k,i * 1_Gamma_k(Y_k,i) * ( band[k,m]^2 - atol - rtol*T[k,P_k]^2 )
```

evaluated at stratum draw `Y_k,i`. Its mean over the `n_k` draws equals
`s[k,m] - atol_k - rtol*C[k,P_k]`. The reference mode's two-sided test
`|C[k,q]-C[k,p]| <= atol_k + rtol*C[k,p]` uses the pair of observations
`+/-Z_k,i - omega_k,i*1_Gamma_k(Y_k,i)*(atol + rtol*T[k,p]^2)`; it passes when both
one-sided tests pass and fails when either fails. With mean `D_bar`,
standard error `SE = sd(D)/sqrt(n_k)`, and one-sided normal quantile `z`:

- pass if `D_bar + z*SE <= 0`;
- fail if `D_bar - z*SE > 0`;
- inconclusive otherwise, which triggers sample growth within the budget.

A staged cell is resolved only when every band in its guard window passes.
Defaults: `confidence=0.95` and `multiplicity="bonferroni"` (confirmed
2026-09-30). With K tests performed in a round (cells tested times guard bands,
or the reference mode's comparisons), each test uses level `(1-confidence)/K`,
bounding the chance of any wrong call in that round by `1-confidence`.
`multiplicity="pointwise"` uses `1-confidence` per test. The correction applies
within a round, not across rounds or sample growth: it is not a sequential
convergence guarantee, and must not be advertised as one. Point estimates suffice
for ranking and for the not-decaying flag, which order or halt work rather than
declaring a cell resolved. Record uncertainty settings, K, and the resulting
quantiles. These checks concern pilot band and moment comparisons, not true-model
accuracy.

Squared bands are nonnegative and can be heavy-tailed, so the normal
approximation is rough at small ESS; the minimum-ESS guard applies before any
test. A bootstrap interval is a later option if calibration studies over repeated
seeds show undercoverage.

In the reference mode, at `max_pilot_samples`, unresolved comparisons receive a
sampling-budget status and the configured fallback when no order can be accepted.
Resolved failures through B retain B with the distinct order-limit status. If a
passing order is selected while a lower-order comparison remains inconclusive,
report that its minimality was not established. In staged refinement, a cell
whose decision remains inconclusive at `max_pilot_samples` keeps its current
order, is not refined further, and reports an unresolved sampling-budget status
(confirmed 2026-09-30). A decision stays inconclusive only when the band score
lies within about `z*SE` of the cell tolerance, so the accuracy at stake is small
and further jet work on an unresolved call is poor value. This matches the
staged default for insufficient samples. Do not conflate numerical overflow or invalid
jets with ordinary sampling uncertainty.

## Targeted refinement

`refine` raises the orders of chosen cells on an existing surrogate:

```python
refined = surrogate.refine(model, orders={2: 4, 5: 4, 8: 4})
```

Only the listed anchors receive new jets. All other cells keep their stored
coefficients, bases, ranks, and orders unchanged. A requested order at or below
a cell's current order truncates its stored jet without a provider call. A higher
order requires either a new jet at that order or, for a provider that supports
incremental extension, lifting from its retained state (see "Jet acquisition and
cost"); the stored output coefficients alone do not supply higher bands.
Anchors, bases, ranks, and the partition stay fixed; changing a basis is not a
refinement.

Preflight every requested shape, coefficient count, storage estimate, and the
remaining construction budget before any provider call, reporting affected cell
IDs and violated limits. On provider failure, leave the original surrogate
unchanged and report the failed anchors; completed jets may be preserved through
the checkpoint records described below. Return a new surrogate rather than
mutating the original, so earlier results remain reproducible. Record each cell's
order history, provider calls, and cumulative construction cost, including
superseded jets.

`refine` requires a jet provider for the new orders. A surrogate built from
supplied jets can instead accept supplied higher-order jets for the same anchors
and bases. Users can call `refine` directly to target cells; the staged policy
uses it to apply its selections.

## Default policy: staged band refinement

Proposed parameters (names not frozen): `base_order` (default 2), `max_order` B,
`order_step` (default 1), `guard_bands` g (default 2), `decay_ratio` (default 1),
`on_nondecay` (default `"stop"`), `atol`, `rtol`, `bulk_fraction`, `ranking`,
`sampler` (default `"iid"`), `defensive_fraction` (default 0.2, stratified only),
`confidence` (default 0.95), `multiplicity` (default `"bonferroni"`),
`min_effective_samples` (default 32), `fallback_order` (default `"current"`),
`release_states` (default False, used only by incremental providers), pilot
sample budgets, a seed, and
construction budgets. Require `base_order <= B` and `1 <= g`.

1. Preflight provider shape support for every `(r_k,q)` with `q <= B` that the
   policy may request, and report the worst-case cost of raising every cell to B.
   Build every cell at `base_order`.
2. Draw the seeded pilot: one IID sample from the joint law by default, or equal
   proposal draws per stratum with `sampler="stratified"`. Assign draws to the fixed cells by Euclidean lookup.
   Grow individual strata (or the IID sample) within `max_pilot_samples` where ESS
   or decisions require.
3. For each adequately sampled cell with current order `P_k`, compute the scores of
   its last g bands and the guard-window maximum
   `S_k = max_{m=max(1,P_k-g+1),...,P_k} s[k,m]`.
4. Classify each cell. Cells with no other status remain eligible for refinement.
   - Resolved (bands decayed): `P_k >= g` and `S_k <= atol_k + rtol*C[k,P_k]`,
     passing the sampling-uncertainty check.
   - Order limit reached: `P_k = B` and not resolved; retain B.
   - Not decaying: defined below; with `on_nondecay="stop"`, keep the current
     order and refine no further.
   - Insufficient samples: ESS still inadequate at `max_pilot_samples`; by default
     keep the current order and refine no further (`fallback_order="current"`).
   - Unresolved: decision inconclusive at `max_pilot_samples`; keep the current
     order.
5. Rank eligible cells by score, select the smallest prefix covering at least
   `bulk_fraction` of the eligible score sum, resolve ties by anchor ID, and
   `refine` the selection to `min(P_k+order_step, B)`.
6. Recompute scores for refined cells and for cells whose samples grew (all cells
   when a shared IID pilot grows), and repeat from step 4 until no cells are
   eligible or the construction budget stops the loop.

Interpret `bulk_fraction=alpha` in `(0,1]` as a cumulative fraction, not a
requirement that each selected cell individually exceed alpha of the total.
`alpha=1` refines every eligible cell each round.

**Guard bands.** Using the maximum of the last g bands prevents a single
vanishing band from resolving a cell: `sin(x)` at anchor 0 has zero even bands,
and `x^2` at its anchor has a zero first band. The guard reduces but does not
eliminate this failure: `x^4` at its anchor has three consecutive zero bands.
A cell with fewer than g bands cannot be resolved. `g=1` gives an adjacent
single-band test.

**Not decaying.** Once a cell has at least 2g bands, flag it when its guard-window
maximum fails to shrink by the factor `decay_ratio` over the last g orders:
`S_k(P_k) > decay_ratio*S_k(P_k-g)`. Growing bands mean the Taylor series is not
converging over the cell at the orders tried, so further order increases are
likely wasted jet work; the flag points to cells that need additional anchors,
which is phase-2 anchor refinement. Even for entire functions, bands can grow
before they decay when the cell is wide relative to the scale over which the
function varies. For `sin(x)` at anchor 0 on uniform `[-4,4]`, the conditional
guard-window maxima are 5.3, 16.3, and 6.6 at orders 2, 4, and 6: the cell is
flagged at order 4 although order 6 would reduce the band again. The default
stops refinement in such cells; `on_nondecay="continue"` keeps refining them up
to B.

**Back-off (decided 2026-09-30).** A cell stopped as not
decaying is truncated to the order q in `[g, P_k]` with the smallest guard-window
score `S(q)`, ties going to the lower order. Truncation needs no model work.
Cells flagged under `on_nondecay="continue"` keep their final order: applying
the back-off there made an Ishigami run worse.

This was prompted by a smoke run of benchmark 6 (placeholder input-law values,
12 anchors, local-PCA rank 3 in 120 inputs). There, uniform order 1 gave RMSE
0.092 against fresh solves, order 2 gave 0.099, order 4 gave 0.45, and order 6
gave 11.9, against a response standard deviation of 0.22. Without back-off the
policy ended at orders 4 to 6 (RMSE 0.75); with it, at orders 2 to 4 (RMSE 0.36).

Known limitation, still open: band scores are computed from the surrogate itself
and cannot identify the most accurate order where the Taylor series is not
converging over a cell. Per-cell errors against true model values showed:

- In the smoke run, the best order in every cell was 1 or 2 (occasionally 3).
  Back-off mostly chose 3, and two cells that were never flagged (their bands
  rose and then shrank) ended at order 6 with RMSE near 0.3 to 0.5, against
  about 0.045 at order 1.
- In Ishigami cells that are not settling, accuracy varies erratically with
  order (one cell: 0.24 at order 5, 6.74 at order 2, 1.43 at order 6).

Options: true-model spot checks within cells to choose orders by measured error
(costs value evaluations, not jets); more anchors for such cells (phase 2); or
benchmark settings in which Taylor models converge over the cells.

A related limitation, measured in benchmark 6 (2026-09-30): band scores measure
convergence along the retained directions only, so they cannot see error from
omitted directions. With every cell capped at rank 3 (median 98.7% of cell input
variance retained), accuracy plateaued from about order 2 to 4, yet tolerances
of 1e-8 and 1e-9 kept refining cells to orders 4 to 6. Choose `atol` relative to
the error floor that the retained ranks allow, or lift the rank cap.

**Ranking.** The default `ranking="band"` ranks eligible cells by `S_k`.
`ranking="second_moment_mass"` ranks by `C[k,P_k]`, reproducing the proposal's
emphasis on regions contributing most to the current raw second moment. It is
sensitive to constant output offsets: a large nearly constant response can
dominate it while needing no additional polynomial terms. Preserve it as a
comparison baseline and document the distinction from variance- or error-based
ranking. Both rankings use band scores for classification and stopping, so a
zero ranking sum cannot be mistaken for convergence.

**Budgets.** Before each round, check the round's jet requests against the
remaining construction budget. If the full selection does not fit, refine the
highest-ranked prefix that fits, stopping at the first cell that does not fit
rather than skipping to cheaper lower-ranked cells, then stop the policy with a
budget-exhausted status (confirmed 2026-09-30). List the eligible cells left
unrefined with their scores, so they can be finished with `refine` or a rerun
with a larger budget. Never lower `order_step`, ranks, or `max_order` to fit a
budget.

**Retained order.** A resolved cell keeps its order `P_k`, including the guard
bands that were just judged small (confirmed 2026-09-30). Those bands are already
paid for and slightly improve accuracy; trimming to `P_k-g` would reduce only
storage and prediction work. This differs from the reference mode, which keeps
the lowest passing order.

**Results.** Stop with distinct policy statuses for tolerance reached (no eligible
cells) and construction budget exhausted, alongside the per-cell statuses above.
Record per round the selected cells, their scores and tolerances, pilot size,
jet requests and costs, and the resulting changes in pilot mean and variance,
monitored separately from the band scores. Reaching B or resolving every cell
is not evidence that the true model is accurate. The frozen selection record
(final orders, statuses, history, costs) can be passed back as explicit orders
to rebuild directly at the selected orders on the same anchors and bases.

**Implementation choices (2026-09-30).** `StagedOrder` implements this policy.
Choices made during implementation, open to revision:

- `base_order >= 1`, so every cell has a band to rank by.
- Defaults `atol=0`, `rtol=1e-6`, `bulk_fraction=0.5`, `pilot_samples=4096`
  (split equally across cells), and `max_pilot_samples=262144` (total draws).
- An inadequate or inconclusive cell has its draws doubled within the pilot
  budget. A cell already at B is tested once and not grown: passing makes it
  resolved, anything else makes it `order_limit`.
- The Bonferroni divisor is fixed at the start of each round and reused for
  retests after growth. With IID sampling, growth re-evaluates only the cells
  that asked for it.
- Construction budgets and `release_states` live on the policy and are
  cumulative, including the base build. `build` freezes directions and preflights
  every shape from `base_order` to B before the base build.

## Reference policy: precomputed local moment stabilization

This mode computes jets through B at every cell before selection and then
truncates, so its construction cost equals a uniform order-B build; selection
reduces only final storage and prediction work. It reproduces equation (28) and
serves as a comparison for staged refinement on identical anchors and bases.

For candidate retained order `p` with `0 <= p < B`, the guarded adjacent test is

```text
abs(C[k,p+1]-C[k,p]) <= atol_k + rtol*abs(C[k,p])
```

Choose the lowest passing retained order, subject to the checks below; otherwise,
for an adequately sampled cell, use B and report "order limit reached; moment
stabilization not achieved." Insufficiently sampled cells follow the separate
fallback rule above. Comparing p with p+1 requires the latter jet band even
when p is retained. With `B=0`, use the constant approximation and report that no
order comparison was possible. `atol` has units of response squared and is a
global tolerance, allocated as `atol_k` above. The displayed inequality defines
the target condition; acceptance also uses the sampling-uncertainty check.

Offer a literal adjacent-comparison mode for reproducing the proposal. The
recommended initial mode uses all already-computed orders through B:

```text
max_{q=p+1,...,B} abs(C[k,q]-C[k,p]) <= atol_k + rtol*abs(C[k,p])
```

This prevents a single missing intermediate Taylor band from terminating the
search when a later available band changes the moment. For example, at anchor
zero, `f(x)=x^2` has identical order-zero and order-one approximations.

Neither test certifies actual model accuracy or even pointwise agreement among
surrogates. Equal second moments can conceal different functions. Also record
first-moment changes and squared prediction differences against the maximum-order
reference on the pilot sample. Validation against true model values, when
available, assesses accuracy; agreement with the B-order surrogate alone does not.

The earlier precomputed bulk-refinement variant (the third method with all
orders through B available) is superseded by the staged policy, whose
`ranking="second_moment_mass"` option preserves the proposal's cell-selection
emphasis.

## Jet acquisition and cost

Staged refinement generates jets per round. How a cell's order is raised depends
on the provider. The stored output coefficients alone never provide higher bands.

**Rerun providers.** Verified against the SPARROW source (2026-09-30): SPARROW is
tapeless operator-overloading forward mode with compile-time shapes `otinum<M,N>`.
A jet at a new order is a fresh model execution with a different scalar type,
which supplies all lower bands as its coefficient prefix; no intermediate state
survives to extend a lower-order jet. Superseded lower-order jets therefore
count toward construction cost. As an operation-count estimate, a truncated
product in r variables through order q has `binomial(q+2r,2r)` terms. For
multiplication-dominated models, raising a cell from order 2 to 6 one step at a
time costs about 2.9 times a direct order-6 build at rank 1 and 1.9 times at rank
3; steps of two reduce this to 1.75 and 1.26. For a full 20-dimensional jet,
raising from order 2 to 3 costs 1.07 times a direct order-3 build. Overhead is
largest where jets are cheapest.

**Incremental providers: residual lifting.** Decided
(2026-09-30): this library does not implement the residual method. A model that
supports incremental jets implements it internally, for example an OTI-enabled
MFEM application, and exposes the incremental provider interface described
under "Model adapters". This library orchestrates open, extend, and release calls
and receives only response jets. The method, for context: for implicitly defined
models, where a state `u` solves `R(u(p),p)=0` and the response is
`f(p)=Q(u(p),p)`, the residual method computes the state jet one total degree at
a time. After solving the real problem at the
anchor and factorizing the state Jacobian `A=R_u(u_0,p_0)` once, each degree k
evaluates the residual in OTI arithmetic with the known lower-degree state
coefficients, extracts its degree-k coefficients `g_alpha`, and solves
`A c_alpha = -g_alpha` for all degree-k multi-indices as multiple right-hand sides
of the same factorization. The response jet then follows from evaluating Q at
the new order. A direct build to order q runs this loop for k=1,...,q, so staged
refinement performs the same computation paused between degrees and adds no jet
work, provided the provider retains the anchor's state. Directional seeds
`P = x_k + B_k epsilon` give coefficients `D^|beta| u[...]/beta!` in the cell's
basis, matching the DD-SROM convention, with `binomial(r_k+q,q)` coefficient
vectors per state component. Requirements: a smooth residual, a nonsingular and
reasonably conditioned `A`, a base state converged close to machine precision,
and linear-solver tolerances tight enough for the requested order. Report the
residual coefficients through each degree as a jet-quality check. An explicit
model gains nothing: written as `u - f(p) = 0` it has `A = I`, and `g_k` requires
evaluating f at order k, which is a rerun. The paper's implicit benchmark is a separate C++ application that implements this method itself
and connects through the provider interface, mimicking a real MFEM workflow.

**Retained state.** An incremental provider holds per-anchor continuation state
between rounds: the converged base state, the factorization of `A` (or the data
needed to rebuild it), and the state coefficients through the current degree,
`n*binomial(r_k+q,q)` values for n state components. This can be large for
finite-element models, and it may be distributed across MPI ranks, so it stays in
the model; only response jets cross the interface. Confirmed (2026-09-30, revising
the earlier library-side `retain` setting): how the model stores its state, for
example whether it keeps the factorization or refactorizes `A` on demand, is the
model's internal choice. This library controls only lifetime. States stay open
until their cell reaches a terminal status (resolved, order limit, not decaying,
unresolved) and at the end of the policy, unless the user asks to keep them for
later `refine` calls. `release_states=True` opts out: the rerun path is used and
no states are kept. Include the model's retained-state estimates in resource
preflight and enforce a state-storage limit when one is configured.

**Step size.** Confirmed default `order_step=1` (2026-09-30). With incremental
providers it adds no work and never overshoots. With rerun providers, the
overhead concentrates where jets are cheap, while a step of two wastes the most
expensive band whenever one more order suffices. Benchmarks should compare steps
of one and two for rerun providers. Measure actual costs, which include non-OTI
model work and memory.

Report the cumulative cost alongside the cost of a direct build at the final
orders. Release superseded jets unless the user requests a retained construction
record. Preserve selected orders, policy settings, statistics, and status history.

The reference mode computes jets through B at every anchor, evaluates candidate
truncations using stored coefficients, then packs only the retained orders in the
final atlas. Support importing jets through B as well. Report the full construction
cost: this strategy reduces final storage and inference work, not initial AD cost.
Both strategies remain subject to combinatorial coefficient growth and compiled
SPARROW shape support.

Confirmed resource policy: inspect required provider shapes, coefficient counts,
and storage before model calls. Before staged refinement starts, verify provider
support for every `(r_k,q)` with `q <= B` that the policy may request and report
the worst-case cost of raising every cell to B, which requires
`binomial(r_k+B,B)` coefficients per OTI scalar at cell k. Enforce cost limits
against cumulative usage, including superseded jets, before each refinement
round. The reference mode incurs the order-B cost at every cell up front,
regardless of retained orders. Distinguish final jet storage from temporary
buffers, the model's intermediate OTI state, and retained continuation state.
Use provider estimates for model working memory when available and report
unknown requirements honestly.

Expose coefficient/storage and model-evaluation limits. Reject unsupported or
predicted over-budget constructions before affected model execution, reporting
cell IDs, requested ranks/orders, estimated requirements, and violated limits.
Do not silently reduce ranks, maximum orders, or requested accuracy. The user
explicitly changes settings to proceed. Check evaluation budgets before each
provider call; a batched request consumes the number of anchor evaluations it
contains. This is distinct from the input optimizer's budget, the input-only
pilot-sampling budget, and the optional original-model validation budget.

For staged refinement, the construction budget is cumulative across rounds:
jet requests (`max_model_evaluations`, counting superseded jets) and total
generated coefficients, a proxy for OTI work because jet cost grows with rank
and order. An incremental extension counts as one request and charges only its
newly generated coefficients. Model-call counts alone do not measure that cost.

## Optional original-model validation

Decided: provide optional validation with an explicit
model-evaluation budget. Validation is disabled unless requested. It is separate
from the pilot samples used for order selection and from final surrogate-only
moment/sensitivity sampling.

After the surrogate is frozen, draw independent samples from the original joint
input law and evaluate the model and surrogate at the same points. The budget
counts attempted original-model evaluations at individual input points, including
failed attempts/retries; a vectorized call at n points consumes n evaluations.
Report attempted and successful counts and never exceed the requested budget.
Do not silently omit failed model evaluations from an otherwise unqualified
accuracy report. Values alone suffice; validation does not request derivative jets.

Report RMSE, signed mean prediction error, absolute-error quantiles, sampled
maximum absolute error, and paired discrepancies in requested raw moments and
variance where the sample size permits. Label sampling uncertainty and the sample
count. These are empirical assessments, not universal error bounds or guarantees
on individual Sobol/Shapley estimates.

Keep moment-stabilization status and original-model validation status separate:

- No validation requested: "model accuracy not assessed."
- Validation completed: report measured errors and diagnostics; do not imply
  an accuracy tolerance was met unless the user supplied a corresponding tolerance.
- Missing value provider or incomplete evaluation budget due to failures: report
  validation as unavailable/incomplete, retaining any qualified partial results.

Validation samples do not select orders or otherwise modify the surrogate. If
they are later used to revise a construction, treat them as construction data and
obtain a fresh holdout for a new independent validation assessment.

Proposed interface: `surrogate.validate(model=model, max_model_evaluations=100,
seed=46)`, with an equivalent optional validation configuration on `SROM.fit`.
The example budget is illustrative. External-jet users may supply a value-only
provider for this step; without one, the surrogate remains usable without
original-model validation.

### Validation API implementation (confirmed 2026-10-02)

Phase 1 item 3 of the implementation plan, implementing the confirmed contract above. The
decisions were confirmed one at a time.

**1. Model values and failures.**

- Value source, in order of preference: `model.values(x)`; else
  `model.jets(x, 0)[:, 0]`, since an order-0 jet is the value with no
  derivative work (this covers `SparrowModel` and every jet provider); else a
  plain callable `f(x)`. `model` is required: a surrogate records its provider's
  identity, not the provider object (as for `refine`). A value-only provider
  different from the jet provider is allowed, for example an executable
  validating an external-jet surrogate. The report records the model's name.
- Calls go in batches of `batch_size` points. Every point sent counts against
  `max_model_evaluations`, and the budget is never exceeded.
- Failures: a non-finite returned value fails that point. An exception fails
  every point in its batch; the exception text is recorded and validation
  continues with the next batch.
- Failed points are not replaced. Replacement would bias the sample toward
  regions where the model succeeds, and failures often cluster, for example at
  extreme loads. Metrics use the successful points. The status is then
  `"incomplete"`, and the report gives the failure count and the cells where the
  failures lie.

Decided (2026-10-02).

**2. Where to validate.**

- Default: IID points from the joint law (global errors), as specified above.
- `cells=[...]`: IID points from the law conditioned on those cells, drawn by
  rejection from the joint law using the cheap cell assignment. Only accepted
  points reach the model, and rejection costs surrogate-side lookups only. This
  targets tail cells from `output_distribution` or cells whose order selection
  did not resolve. Metrics are then conditional on those cells and labeled as
  such, never as global errors. A cap on rejection draws (default 10^7, lookups
  only) reports cells too rare to reach, with their estimated masses.

Evidence (2026-10-02, 120-D benchmark-6 surrogate, 300 model runs each):

| Points | RMSE | Ratio to global |
|---|---|---|
| Global IID | 2.8e-4 | 1 |
| Lower-tail cells 14 and 33 (mass 0.034) | 1.9e-3 | 7 |
| Their points beyond the 1% quantile | 3.4e-3 | 12 |
| Upper-tail cell 32 | 1.0e-4 | 0.37 |

A global sample of 300 points puts about 10 in the lower-tail cells, so the error
that the 1% quantile depends on is hidden in the global RMSE. The targeted
sample needed 20,000 cheap law draws for 300 accepted points.

Decided (2026-10-02): support both, global by default and
`cells=[...]` for targeted validation.

**3. Metrics.** With errors `e = f_hat(x) - f(x)` at the successful points:

- Bias: the signed mean error, with its standard error.
- RMSE, with an interval from the delta method on the mean squared error. Also
  normalized RMSE (RMSE over the standard deviation of the true values) and
  `Q^2 = 1 - MSE/Var(f)`.
- Absolute errors: quantiles (50, 90, 95, 99%) with order-statistic intervals, and
  the sampled maximum, labeled as a sampled maximum.
- Paired moment discrepancies on the same points: mean, variance, and requested
  raw moments, with paired standard errors.
- Per cell: counts, RMSE, bias, and the sampled maximum, sorted by each cell's
  share of the total squared error. These cells are the refinement candidates.
- Error by truncation order: from `predict_truncations` at the same points, the
  RMSE of every truncation up to each cell's order, at no extra model cost. Errors
  that stop decreasing at a cell's top orders mean that raising its order will not
  help, and that it needs more anchors (or a higher rank) instead. This addresses
  the open "series not converging" milestone.

Evidence (2026-10-02): the 120-D benchmark-6 surrogate built at order 4 (rank-3
local PCA), RMSE of each truncation at 2000 points:

| Points | Order 0 | Order 1 | Order 2 | Order 3 | Order 4 |
|---|---|---|---|---|---|
| Global | 1.9e-2 | 1.8e-3 | 6.0e-4 | 5.4e-4 | 3.5e-4 |
| Lower-tail cells | 5.3e-2 | 6.6e-3 | 2.1e-3 | 2.4e-3 | 1.3e-3 |

The error falls tenfold per order up to order 2, then stalls (in the tail cells
order 3 is slightly worse than order 2). That is a floor that order cannot fix,
here most likely the rank-3 directions that the benchmark study had flagged.

Decided (2026-10-02).

**4. Optional tolerance (revised 2026-10-02).** Without a tolerance the report
states errors only, following the confirmed rule. With `tolerance` (absolute, or
relative to the standard deviation of the true values with `relative=True`) the
question is whether at least `tolerance_level` (default 0.95) of points have
`|error| <= tolerance`.

- Verdict: from the count of points within the tolerance and its exact
  Clopper-Pearson interval. `"met"` when the lower end is at or above the level,
  `"not_met"` when the upper end is below it, `"inconclusive"` otherwise. When
  inconclusive, the report estimates how many successful points would decide it,
  using a normal approximation at the current fraction.
- This verdict is valid for any error distribution. There is no tolerance on the
  maximum error, because a finite sample cannot confirm one.
- Why not an RMSE tolerance, as first confirmed: real surrogate errors are
  extremely heavy-tailed, and RMSE intervals under-cover. On the 120-D benchmark
  surrogate (order 4, rank 3), pools of 20,000 model runs gave a kurtosis of the
  squared errors of about 3000 globally and 2300 in the lower-tail cells.
  Nominal 95% RMSE intervals from 50-300 points, over 400 resamples, covered
  0.75-0.87 globally and 0.36-0.70 in the tail cells. This held for every method
  tried: t, log-scale, bootstrap percentile, and BCa. Gaussian errors covered
  0.91-0.95. Small samples usually miss the rare large errors, so the sample RMSE
  is usually low. In one 300-point tail-cell run, a single point carried about
  90% of the squared error.
- RMSE stays a reported metric, with the log-scale interval (the best simple
  method), `largest_error_share` (the single largest share of the summed squared
  error), and `rmse_dominated` when that share exceeds 0.2, meaning the RMSE and
  its interval rest on a few points and are unreliable.

Decided (2026-10-02), revising the earlier RMSE tolerance.

**5. Record and workflow.**

- `surrogate.validate(model, max_model_evaluations=100, seed=46,
  cells=None, batch_size=64, confidence=0.95, orders=(1, 2), tolerance=None,
  tolerance_level=0.95, relative=False)` returns a `ValidationReport`. The report holds metrics,
  status, budget use (attempted and successful), failure records, seed, and the
  points, model values, predictions, and cell IDs. Keeping the points allows
  reuse, but that reuse makes them construction data, as specified above.
- The surrogate is never modified.
- `SROM.fit(..., validation=dict(...))` runs the same step after construction,
  with the model `fit` already has, and attaches the report as
  `surrogate.validation` (as `StagedOrder` attaches `order_selection`).
- The report labels its scope (global or the targeted cells), so conditional
  and global errors are never mistaken for each other.

Decided (2026-10-02), including the `fit` option.

Implemented 2026-10-02 (`SROM.validate`, `ValidationReport`, `fit(validation=...)`).
On the 120-D benchmark surrogate with a 10^-3 tolerance, the global check (300
points) was `"met"`: 98.7% within, interval [0.966, 0.996]. The lower-tail cells
were `"not_met"`: 89% within, interval [0.853, 0.926], with the RMSE flagged
because one point carried 92% of the squared error.

## Model adapters

The Python UQ workflow accepts a model provider with explicit capabilities:

- Value evaluation, preferably batched, for reference validation.
- Normalized jet evaluation at a physical anchor, requested order, and optional
  direction basis, with documented coefficient ordering and provenance.
- Supported dimensions/ranks/orders and whether repeated order requests rerun
  the underlying model.
- Optional incremental extension, for models that implement the residual method
  themselves. Providers without it are rerun. Confirmed interface (2026-09-30):
  - `open(keys, anchors, bases, order)`: build and keep each anchor's state at
    `order` and return the response jets, shape `(n, choose(r+order, order))`.
    `bases` is an `(n, D, r)` array, or None for full derivatives.
  - `extend(keys, order)`: return jets at `order` from the saved states, lifting
    further when `order` exceeds a state's saved order and returning the prefix
    otherwise. Raise `KeyError` for a key without a saved state.
  - `release(keys)`: discard saved states; unknown keys are ignored.
  - `estimate_state_nbytes(rank, order)`: optional per-anchor storage estimate,
    used for preflight; without it, retained storage is reported as unknown.

  Keys are `(construction_id, anchor_id)` pairs issued by this library: `build`
  creates the construction ID and `refine` carries it forward. A state is
  determined by the model, anchor, and basis, so immutable surrogates that share
  a construction can share states consistently. When `extend` raises `KeyError`,
  the library opens a fresh state at the new order for the affected anchors and
  records the rerun. Extended jets must match a direct build at the same order
  to rounding; testing the lifting itself is the model's responsibility.

Prefer a scalar-templated C++ model compiled with SPARROW and exposed as a Python
extension. Its adapter seeds physical variables/directions and returns normalized
coefficients. Dispatch/provider calls happen at construction, outside the final
surrogate prediction loop. Do not assume a `double`-only C++ function can accept
OTI scalars, or that arbitrary template shapes can be instantiated at runtime.

Also support supplied Python jet providers and external executables via a
versioned request/response protocol specifying anchors, order, basis, coefficient
layout, and errors. The protocol must accommodate incremental providers such as
OTI-enabled MFEM applications. A value-only executable can supply anchor
values or validation data but cannot supply exact arbitrary-order derivatives
automatically. Numerical differentiation would be a separate explicit backend,
not implicit SPARROW AD.

## Proposed Python workflow

### Failure handling and persistence

Confirmed behavior: stop failed required-jet construction, preserve completed
work, and allow compatible resume. Record each request's stable anchor ID,
location, basis, requested order, provider/model identity, status, returned
coefficients, and errors. Validate coefficient metadata and numerical validity
before marking a jet complete. Never silently drop an anchor, substitute missing
derivatives, or finalize an atlas with required jets absent.

Retries are opt-in, bounded, recorded, and charged to construction evaluation
budgets. Checkpoint completed jets incrementally, using atomic replacement or an
equivalent integrity-preserving mechanism so a partial write cannot masquerade
as a completed checkpoint. Preserve the original support, selected/frozen bases,
seeds, configuration, and budget usage when resuming.

Resume checks include model/provider version or explicit user-supplied model
identifier, anchor locations/IDs, bases, physical-coordinate conventions, scalar
precision, derivative normalization, multi-index ordering, and requested orders.
A stored higher-order compatible jet may supply its lower-order prefix; lower-order
data cannot satisfy a higher-order request. Do not assume a new executable or
callback represents the same model merely because it has the same filename.

Provide `save`/`load` for complete surrogates, storing portable versioned arrays
and metadata rather than requiring live model callbacks. Include the input law,
support weights, bases/ranks/orders, seeds, provider provenance, and diagnostics.
Rebuild lookup/schedules for the available backend after loading. A completed
surrogate remains usable without its original model; optional validation failures
are separate diagnostics. Partial checkpoints are not completed surrogate files.

### Persistence implementation (confirmed 2026-10-02)

Phase 1 item 4 of the implementation plan, implementing the contract above. A surrogate is fully
determined by its anchors, coefficient rows, orders, ranks, bases, and input law.
Loading rebuilds the C++ atlas from those through the `from_jets` path, so
predictions match bit for bit, and no model is needed. The decisions were
confirmed one at a time.

**1. File format.** One `.npz` file (NumPy's zip of arrays), with the
metadata as a JSON string inside it:

- No pickle, and loading uses `allow_pickle=False`, so a file cannot run code
  when opened. The format is portable across machines and Python/NumPy versions.
- A `format_version`. Loading refuses newer versions it does not know and
  migrates older ones.
- A SHA-256 checksum of every array, verified on load, so corruption is detected
  rather than silently producing wrong predictions.
- Atomic writes: write a temporary file in the same directory, then rename it
  over the target. A crash mid-save never leaves a half-written file that looks
  complete.

Alternatives considered: pickle (can execute code when loaded; fragile across
versions) and HDF5 (needs h5py; its partial reads are unnecessary at the
256 MB default coefficient limit).

Decided (2026-10-02).

**2. Contents.**

- Included: anchors and SROM probabilities, the input law (type and
  parameters), orders, ranks, bases, coefficient rows, `construction_id`,
  provider identity, construction diagnostics, the order selection (orders,
  statuses, round summaries), direction-selection diagnostics, the library
  version, and an attached `surrogate.validation` report (its model runs are
  expensive to repeat).
- Not included: analysis results (`output_distribution`, Sobol, Shapley), which
  are cheap to recompute from the surrogate, and the model itself.
- `construction_id` is kept, for provenance. An incremental provider's states
  live in the model process, so after loading, `refine` opens fresh states
  (recorded as reruns), as it already does when a state is missing.

Decided (2026-10-02).

**3. Construction checkpoints and resume.** `build(..., checkpoint="run.ckpt")`
(also `fit`, `refine`, and `StagedOrder` builds):

- Jets are requested in chunks of `checkpoint_every` anchors (default 1 when
  checkpointing; without a checkpoint, calls stay grouped as now). After each
  chunk, the completed jets are written atomically.
- Rerunning with the same path reuses compatible completed jets and requests only
  the missing ones. Compatibility requires the same provider identity,
  dimension, anchors (exact), bases (exact), ranks, and coefficient convention.
  A stored jet of higher order supplies its prefix, but a lower-order one cannot
  satisfy a higher request. Any mismatch raises an error naming what differs;
  checkpoints are never mixed silently.
- Staged order selection checkpoints each round's new jets. Rerunning repeats
  the deterministic policy (same seeds) and takes jets from the checkpoint.
- A checkpoint is not a surrogate file, and `load` refuses it.
- Provider states are not checkpointed: they live in the model.

Per-anchor calls cost nothing measurable: for the benchmark-6 application,
48 anchors took 0.020 s in one call or one at a time at order 3, and 0.12 s
against 0.10 s at order 6. For cheap models the checkpoint writes would dominate,
so `checkpoint_every` can group anchors.

Decided (2026-10-02).

**4. Input laws and custom objects.** The built-in laws (`Normal`, `Uniform`,
`Independent`, `MultivariateNormal`, and the item-5 families when added) save
their parameters. Saving a surrogate whose law is a custom object raises an error
that names the law, unless `include_distribution=False`, in which case the
surrogate loads without a law. Prediction then still works, but statistics
need a law.

Decided (2026-10-02). A plug-in mechanism for custom laws can
come later if needed.

Implemented 2026-10-02 (`SROM.save`, `SROM.load`, and `checkpoint`/`checkpoint_every`
on `build` and `refine`). Coordinate maps are also stored: they are SVD
pseudo-inverses whose last bits can differ between LAPACK builds, so loading checks
the recomputed maps against the saved ones and uses the saved ones. The 120-D
benchmark-6 surrogate saves to 1.1 MB and predicts identically after loading.

### Example workflow

The following illustrates API responsibilities; names are not frozen:

```python
import honeycomb_uq as hc
from my_problem import model  # Registered SPARROW model provider

inputs = hc.MultivariateNormal(
    mean=[0.0, 0.0],
    covariance=[[1.0, 0.7], [0.7, 2.0]],
)

surrogate = hc.SROM.fit(
    inputs=inputs,
    n_support=32,
    input_optimizer=hc.InputSROMOptimizer(
        method="joint_smooth", smoothing_widths=[0.1, 0.1],
    ),
    model=model,
    derivatives=hc.FullDerivatives(),
    order=hc.StagedOrder(
        base_order=2, max_order=6, atol=1e-6, rtol=1e-3,
        bulk_fraction=0.5, guard_bands=2,
        confidence=0.95, multiplicity="bonferroni",
        pilot_samples=100_000, max_pilot_samples=500_000,
        max_model_evaluations=200, seed=41,
    ),
    seed=42,
)

# Target specific cells directly; only anchors 2, 5, and 8 receive new jets.
refined = surrogate.refine(model, orders={2: 4, 5: 4, 8: 4})

predictions = surrogate.predict([[0.1, 0.2], [1.0, -0.5]])
moments = surrogate.moments(orders=[1, 2, 3, 4], n_samples=200_000, seed=43)
variance = surrogate.variance(n_samples=200_000, seed=43)
effects = surrogate.shapley_effects(
    n_permutations=256, n_outer=512, n_inner=64, seed=44,
)
diagnostics = surrogate.diagnostics()
```

Moment orders refer to raw moments; variance has its own named method. Numeric
budgets/tolerances above are illustrative and not universal defaults. Fixed order
uses `order=3` and explicit orders use a per-anchor sequence `order=[...]`; both
are implemented. The reference mode uses `hc.LocalMomentOrder(max_order=6,
rtol=1e-3, atol=1e-10, lookahead="all_available", fallback_order=1)`. As with
`LocalPCA`, the policy carries its own pilot settings and seed, and the surrogate
records a frozen order selection that can be passed back as `order=` to rebuild
directly at the selected orders. The implemented `moments` currently uses IID
sampling; existing tutorials and the baseline driver should pin `sampler="iid"`
to reproduce their recorded results once the default changes.
DD-SROM uses `hc.DirectionalDerivatives(basis=V)`,
`hc.DirectionalDerivatives(bases=[V_0, V_1, ...])`, or a per-anchor callback, with
different column counts allowed. Proposed automatic selection uses
`hc.LocalCovarianceDirections(variance_fraction=0.99, max_directions=4)` for a
problem with at least four inputs. Direction-count and sampling limits must be
consistent with the dimension, provider, and construction budget. Specify how
per-cell configuration maps to the returned
optimized support ordering; a callback receiving finalized support is useful when
the support is not known before `fit`.

For independent inputs use `hc.Independent([...])` and call
`surrogate.sobol_indices(n_samples=100_000, seed=45)` for first-order and total-effect
indices. Input SROM fitting, pilot selection, and final statistics use separate
recorded random streams. Return estimates with sampling diagnostics/uncertainty,
not only unannotated arrays. Stored diagnostics expose support, probabilities,
orders, input-fit residuals, provider work, selection history, and unresolved cells.

## Integration samples, cell masses, and distance geometry

Final output statistics use fresh draws, independent of pilot, geometry, and
validation samples. Two samplers are available: IID sampling from the joint
input law (the default) and the cell-stratified estimator below.

For IID draws, fixed cells, and any integrable response `h`, the global-sample
cell estimator is

```text
I_k = E[1_{X in Gamma_k} h(X)]
I_hat_k = (1/N) sum_{j: X_j in Gamma_k} h(X_j)
sum_k I_hat_k = (1/N) sum_j h(X_j)
```

This is unbiased for fixed `h` and cells. Empty cells contribute
zero to this empirical sum, not proof of zero probability. Division by `N_k`
instead would estimate a conditional mean for occupied cells, requiring the
separate mass factor `N_k/N`. No extra density factor or fitted discrete SROM
probability belongs in these IID target-law sample averages.

### Stratified final-moment estimator (optional)

Optional (`sampler="stratified"`); IID is the default. Draw each stratum from its defensive
proposal and estimate raw moments of order `ell >= 1` as

```text
mu_hat_ell = sum_k I_hat_k[T[k,P_k]^ell]
SE(mu_hat_ell)^2 = sum_k Var_hat_k / n_k
```

where `Var_hat_k` is the sample variance of stratum k's weighted observations
`omega*1_Gamma_k*T^ell`. The mean is `mu_hat_1`. Estimate the centered variance
with a fixed shift `c` near the mean, such as a pilot estimate, to avoid
cancellation:

```text
Var_hat = sum_k I_hat_k[(T[k,P_k]-c)^2] - (mu_hat_1-c)^2
```

This is consistent because `E[(f_hat-c)^2] = Var(f_hat) + (E[f_hat]-c)^2`. Obtain its
standard error by the delta method from each stratum's sample covariance of the
first- and second-power observations. Document that this plug-in differs from the
IID path's denominator-N convention.

For thresholds y, estimate the output CDF as (not implemented: see "Output CDFs
and quantiles" below for the measured tail failure of these proposals)
`F_hat(y) = sum_k I_hat_k[1{T[k,P_k] <= y}]`. On fixed draws with nonnegative
weights it is nondecreasing in y, but its upper limit is `sum_k w_hat_k`, not
exactly one. Report it as computed, with standard errors and the mass-sum check;
do not clip silently. A self-normalized variant dividing by `sum_k w_hat_k` is
consistent but biased and may be offered explicitly.

Allocate draws by Neyman allocation on a configurable target statistic,
defaulting to the second raw moment, with a per-stratum minimum so every cell
is represented; `allocation="equal"` and `"proportional"` (to `w_hat_k`) are
alternatives. Allocation may use pilot estimates; the estimates use fresh draws.
Report per-stratum draws, acceptance, ESS, `w_hat_k` with standard errors, and
the mass-sum check alongside the moments. Stratified cell diagnostics replace IID
cell counts.

**Implementation (2026-09-30).** `SROM.moments(sampler="stratified")` implements
this estimator with one refinement: the cell masses sum to exactly one, so each
statistic is estimated as `c + sum_k I_hat_k[h - c]` with `c` from an independent
pilot stream. This stays unbiased and stops mass-estimation noise from
multiplying a large response offset; the raw moment of order zero is exactly 1.
The same pilot sets the variance shift and the allocation (Neyman on the
controlled second-moment observations `T^2 - c_2`, with `min_cell_draws` per
cell and largest-remainder rounding). Standard errors were calibrated in a
repeated-seed check (|z| < 2 in 95-98% of 60 runs for the mean and variance).

**Finding (2026-09-30): stratified moments are usually less efficient than IID.**
Efficiency `(SE_iid/SE_stratified)^2` at equal final draws, with Neyman
allocation: 0.49 (mean) and 0.87 (raw second moment) for the correlated quadratic
in 2 dimensions with 8 cells; 0.08 and 0.20 for Ishigami (bounded uniform, 16
cells); 1.3 and 8.7 for `exp` under a standard normal (8 cells). About half of
each stratum's proposal draws land in other cells, and weights vary, while IID
uses every draw with exact masses. Stratification pays off for tail-dominated
statistics and per-cell quantities of rare cells, not for global moments of
well-behaved responses. With the high-dimensional proposal failure above, this
made IID the default for both final moments and order-selection
pilots (2026-09-30), keeping stratified sampling as an option. Existing
tutorials, the baseline driver, and tests that rely on IID behavior also pass
`sampler="iid"` explicitly.

RQMC within strata is a later option. Sobol and Shapley estimators keep their own
joint and conditional sampling designs; the stratified estimator does not apply
to them directly.

### Cell-geometry coordinates (confirmed 2026-10-02)

Cells (Voronoi lookup) and coverage anchor placement measured distance in
physical units, so inputs with large units dominated the partition. On the
thermal fin's Case 2 law, 32 coverage anchors spread over 2.0 standard
deviations in rho (sd 886) and 0.95 in Cp (sd 116), but only 0.06-0.17 in Tinf,
hU, k, Tw, and b. For those five inputs each cell kept 99-100% of the input's
variance; the anchors did not resolve them at all. These are the inputs that
drive the tip temperature; rho and Cp only set the transient's time scale.

Decisions (decided 2026-10-02):

- A, the default: distances for cell lookup and anchor placement are measured in
  standardized coordinates, each input divided by its marginal standard
  deviation. Correlated Gaussians are scaled per input, not whitened. Taylor
  polynomials, predictions, inputs, and outputs stay in physical units.
  Implementation: the library works internally in scaled coordinates and
  converts at the boundaries (queries in, jets and direction bases by the chain
  rule), so the C++ and CUDA distance kernels are unchanged. Laws whose inputs
  share one scale (Ishigami, benchmark 6) are unaffected.
- C: user-supplied per-input scales as an option.
- Implemented 2026-10-02 differently from the first sketch above. The C++ atlas
  stores per-input weights (normalized by their geometric mean), and lookups run
  the unchanged kernels on scaled copies of queries and anchors. Equal-scale laws
  take the unweighted path bit for bit.
- Reduced-rank directional cells project into their local coordinates in the
  metric, `t = pinv(D B) D (x - a)` with `D = diag(w)`. A physical projection
  would again be dominated by large-unit inputs. It would also make directions
  estimated in metric coordinates inconsistent: a ridge function `g(U^T x)` is
  reproduced exactly when its directions are converted as `B = V/w`, which only
  the metric projection satisfies. Full-rank bases are unaffected (`B^-1`).
  Jets and Taylor polynomials stay physical.
- Caveat (found 2026-10-02 in the local-PCA tutorial). When inputs share units
  and their physical geometry carries the structure, per-input standardization
  can distort it, or erase axis-aligned anisotropy entirely. The tutorial's
  rotated anisotropic Gaussian with an isotropic response `sum x^2` lost about a
  factor 25 in reduced-surrogate accuracy (normalized RMSE 4.4e-4 to 1.1e-2).
  It now states `metric="physical"`, and the API guidance says: physical when
  units are shared and meaningful, standardized (the default) when they differ.
- The same principle applies to direction estimation: local PCA, and the
  planned active subspaces, work in the metric coordinates and return physical
  bases. Otherwise PCA would follow the large-unit inputs and gradients the
  small-unit ones.
- B, response-informed scaling (for example `|df/dx_a| sigma_a` from a gradient at
  the mean, which a mean expansion provides), is a phase-2 experiment for the
  fin comparison.

### Two uses of directional derivatives (agreed 2026-10-02)

Directional jets pay off for two different reasons, and the paper highlights
both:

- Input-driven: the input law concentrates in a few directions, which local PCA
  finds.
- Response-driven: the inputs may be isotropic, but the response varies along a
  few directions. Only the response's gradients reveal them, for example the
  active subspace `C = E[grad f grad f^T]`.

Measured on the 120-D implicit system (400 gradient samples from order-1
directional jets):

| Loads | Input covariance, top 1/2/3 eigenvalue share | Active subspace, top 1/2/3 share | Alignment of leading directions |
|---|---|---|---|
| Correlated (length 0.7) | 86% / 99.1% / 99.96% | 98.5% / 99.7% / 99.9% | cos = 0.98 |
| Independent | 0.8% / 1.7% / 2.5% | 99.8% / 99.9% / 99.9% | cos = 0.04 |

With correlated loads both views agree. With independent loads input PCA finds
nothing (isotropic), while the response is essentially one-dimensional. The same
model therefore demonstrates both uses by switching the load correlation. For the
thermal fin, time-specific active subspaces (early versus late times) are the
promising directional variant. This needs a response-driven direction policy
(gradient sampling through order-1 jets, with model-call budgets and reporting).
That is a phase-2 prerequisite; the library so far offers local PCA and
supplied directions.

Implemented 2026-10-02 as `ActiveSubspace`, global first; per-cell active
subspaces are planned. On the 20-D ridge polynomial with
isotropic inputs it found the exact rank-2 ridge from 100 gradient jets
(surrogate exact to 1e-15). Local PCA capped at rank 3 retained under half the
input variance there.

### Anchor placement by goal (confirmed 2026-10-02)

Background: the findings of implementation-plan item 6. The input-SROM objective, which matches
marginal CDFs and moments of the input law, did not predict surrogate accuracy.
Coverage-based placement (`coverage_anchors`) did better in every test case.

**What "coverage" means.** `coverage_anchors` minimizes `E_X[d(X)^r]`, with `X`
drawn from the input law and `d` the distance to the nearest anchor, by
generalized Lloyd iterations. It is probability-weighted: dense regions dominate,
and tails count only in proportion to their probability. The power `r` does not
aim at the tails. It sets how harshly large distances are penalized, mirroring
Taylor error growth `d^(P+1)`: a few moderately far points can carry most of a
probability-weighted error.

**The right placement depends on the goal.** Measured 2026-10-02 against exact
values:

- For the mean, signed errors partly cancel, so a surrogate can get the mean
  right while being inaccurate. On Ishigami (order 3, 12 anchors), the SROM
  optimizer had the best mean error (0.19 sd, against 0.27-0.37) and the worst
  RMSE (7.5, against 3.2-3.3).
- Variance and higher moments follow the probability-weighted squared error,
  which coverage approximates. Variance error fell from 9.2% (SROM) to 3.3%
  (r=4) and 1.1% (r=6) for 1-D exp, and from 486% to 115-146% for the
  under-resolved Ishigami case.
- Rare-event probabilities depend on accuracy near the threshold's level set in
  the tail, which probability-weighted criteria do not target. For exp the
  1-in-1000 probability error fell from 32% (SROM) to 1.6% (r=6), but only
  because that event lies where the far points are. In general the rare-event
  region depends on the response, so input-only criteria cannot find it.

**Decisions (decided 2026-10-02):**

- Moments and global statistics: `coverage_anchors` defaults to power 4 with an
  anchor fixed at the input mean (`fixed="mean"`). Power 4 beat the SROM
  optimizer in every test case (0.38-0.75x RMSE) without creating starved
  cells. The mean anchor helped or was neutral everywhere, and it nests the
  expansion-at-the-mean baseline that the paper compares against.
- Rare events: a two-stage, response-aware approach is deferred to phase II.
  Build a first surrogate, locate the tail cells (`output_distribution`) and
  check them (`validate` with `cells=`), then add or refine anchors there.
- Phase I adds a general initial anchor set that targets low-probability
  regions, as a starting point to iterate from (proposal below).

**Tail-oriented initial anchors (confirmed 2026-10-02).**
`coverage_anchors(..., spread=s)` places anchors by coverage under a widened
law. Standard normals are scaled by `s >= 1` and mapped through the law's inverse
transform (`transform_uniform`), which works for every marginal family and for
correlated Gaussians. `s = 1` is the law itself. Cell probabilities remain true
cell masses, computed from a separate sample of the actual law. Measured
(medians; the tails are each side's 1-in-1000 output events of the true model):

| Case | Spread | Global RMSE | Variance error | Tail-probability error (lower/upper) | RMSE in output tails (lower/upper) |
|---|---|---|---|---|---|
| 1-D exp, order 2, 6 anchors | 1 | 0.157 | 4.1% | 100% / 7.2% | 0.034 / 4.9 |
| | 1.5 | 0.163 | 2.6% | 19% / 0.3% | 0.001 / 2.3 |
| | 2 | 0.358 | 10.6% | 0.1% / 12% | 0.001 / 10 |
| 3-D Ishigami, order 4, 24 anchors | 1 | 0.43 | 3.7% | 4.8% / 6.8% | 0.29 / 0.23 |
| | 1.5 | 0.65 | 2.2% | 33% / 24% | 0.10 / 0.56 |
| Benchmark 6, 120-D, 48 anchors | 1 | 2.25e-4 | 0.01% | 0.3% / 0.0% | 1.6e-3 / 5.3e-5 |
| | 1.5 | 2.11e-4 | 0.00% | 0.4% / 0.0% | 4.1e-4 / 4.7e-5 |

Spreads of 3 were worse everywhere.

- A modest widening (`s = 1.5`) helps the output tails when output extremes come
  from input extremes: exp, and benchmark 6's lower tail (four times smaller tail
  RMSE). It does so at no global cost.
- It hurts when they do not. Ishigami's extremes arise from interior
  combinations of bounded inputs, so widening moved anchors to the box edges and
  tripled or worsened its tail-probability errors.
- Input rarity is not output rarity. An input-only tail emphasis is a starting
  point for the phase-II response-aware iteration, not a rare-event method.

Proposal: keep the default `spread=1` (moments), document `spread=1.5` as the
tail-oriented starting set for unbounded laws whose extremes follow input
extremes, and state the Ishigami counterexample.

Decided (2026-10-02), including the name `spread`. Restarts and
subset candidate search from the original item-6 plan are dropped: restarts do
not improve surrogates, and `coverage_anchors` supersedes candidate search.
`SROM.fit(..., anchors="coverage")` uses coverage placement. Decided
the same day: coverage is the `fit` default, since it gave the best results in
general; `anchors="srom"` selects the input-SROM optimizer. The phase-2
benchmarks still compare both under the full protocol.

**Importance draws for unbounded laws (decided 2026-10-16).** Two review
findings led here. Placement from 50,000 plain draws barely samples the tails that high
powers aim at: for Gaussian inputs at order 5 and K = 128-256, about ten of 1e5
evaluation points near 5 sd carried 84-100% of the squared error, and the error
stalled or "rose" with K. `coverage_anchors(importance=True)`, now the default, draws
the unbounded coordinates (in the law's normal transform) widened by
`s = sqrt(1 + power/m)`, the width of a Gaussian's optimal anchor density (`m` the
covered dimension), and weights each draw by the density ratio, so Lloyd minimizes the
law's own objective at the same `n_samples` and placement time. Bounded laws are drawn
exactly as before; `importance=False` restores the old draws. `spread` composes with it
(the target is then the widened law).
- Gaussian inputs, order 5, K = 256 (median of two placements, 1e6 evaluation points):
  2D 1e-5 / 4.4e-5 -> 2.8e-6 / 2.3e-6 (one-cell prediction 1.9e-6); 1D 4.5e-9 / 1.4e-6
  -> 3.1e-13 / 3.9e-13, falling at the predicted 2^-6 per doubling. 10x more plain
  draws cost 10-20x the time and did less. Effect map (old/new RMSE): large only for
  d <= 2 with q >= 4 and K >= 64; d >= 4 within about 10-30%; the go/no-go's
  sigma_hat (16 anchors, q = 4) unchanged to three decimals.
- Skewed laws (lognormal cv 0.6, gamma, exponential): the new draws minimize the true
  objective far better (lognormal cv 0.6, q = 6, exact quadrature: 1.1 -> 4e-7), and
  for a heavy tail that objective spreads anchors far out (log-space anchor density
  centred at mu + q sigma_L^2, width sigma_L sqrt(1+q): top anchor 35.7 against a
  1-in-10,000 quantile of 3.4). Whether that pays depends on the response's tail
  (lognormal cv 0.6, K = 64, old/new): a response that flattens (Genz gaussian) loses
  1.2-10x; one that keeps varying (oscillatory) gains 8-45,000x, because the old
  placement's implicit cap at its largest draw leaves rare inputs beyond the outermost
  anchor, where the polynomial extrapolates and blows up (relative RMSE 2.85, unseen by
  the cross-check, whose blind spot this is); a chirp defeats both. Lognormal cv 0.2
  behaves like a Gaussian (large gains).
- Decided: the new draws for every unbounded law, as the worst-case hedge the coverage
  objective encodes; the paper states the cost on responses that flatten (up to about
  10x in these tests). Parked idea: a deliberate cap at a far quantile, which might
  recover that cost but adds a tuning knob.

**Cap and clamping, together (decided 2026-10-16).** A third review finding: the
uncapped placement put anchors at inputs no simulator should be asked to run (lognormal cv 0.6:
35.7 against a mean of 0.5). Two questions were separated: where the model is valid (the user's
knowledge; if the law puts mass there, fix the law, as Monte Carlo would hit it too) and where a
run is worth spending (statistical). For the second, anchors stay inside the sphere of normal-space
radius r_alpha with tail probability alpha (the reliability-index sphere of FORM), and beyond it
the surrogate clamps: it evaluates at the nearest point on the sphere instead of extrapolating.
alpha depends on the goal: 1e-4 for statistics of Y, 1e-6 for tail goals such as a
probability of failure. Rate studies stay uncapped.
- Evidence (cap test; lognormal cv 0.6, K = 64, orders 3 and 5, d = 1, 2; errors
  over sd(Y) on importance-weighted evaluation reaching the far tail): a cap without clamping is the
  worst choice (outer polynomials blow up beyond it: RMSE up to 7e2); cap 1e-4 with clamping is the
  only placement that never fails badly (order 5: RMSE 9e-3 to 2e-2 and mean/sd errors 3e-6 to 1e-4
  for responses that keep varying or grow in 1D, against 4e-3 to 4e5 uncapped), at an RMSE floor
  near sqrt(alpha) x (the response's change beyond the cap) for one that flattens (4e-4 instead of
  1e-8; its mean/sd errors 2e-6). Uncapped placement also extrapolates somewhere in 2D (RMSE 1 on the
  varying response; clamped 1e-2). The growing chirp at order 5 in 2D still fails (RMSE 1). The
  outermost anchor drops from 20-35 to 3.6-4.2. One law, K = 64: to confirm on more.
- The paper states the floor. Library design (decided the same day: option A, the cap is part of
  the surrogate). `coverage_anchors(cap=1e-4)` by default (statistics; `cap=None` for none, `1e-6` for tail
  goals) keeps the draws, hence the anchors, inside the sphere over the unbounded coordinates
  (`law.normal_scores`, new on `Independent` and `MultivariateNormal`, with closed forms for normal and
  lognormal marginals); fixed anchors beyond it are refused. The cap travels in the anchors' diagnostics, so
  `SROM.build`/`from_jets`/`load` pick it up; a capped surrogate needs its law (construction without one, or
  saving without it, is refused) and clamps every query beyond the sphere in `predict`, `predict_into`,
  `predict_truncations`, prepared points (stored clamped; reuse checks the cap), the samplers behind
  moments, output distributions and Sobol indices (column updates included), and the CUDA path (clamped on
  the host). `assign` stays geometric; `predict(..., return_cells=True)` reports the evaluated cell. Cost of
  the clamping pass at 1e6 queries, d = 6: +20% for normal and lognormal laws, about 3x through the CDF
  (gamma). Consequence to state: polynomials of degree <= p are reproduced exactly inside the cap only. Rate
  studies pass `cap=None` (convergence, placement), so their saved results stand.
- **The cap follows an RMSE target (decided 2026-10-16; a fourth review finding).** The clamped
  floor scales like sqrt(alpha) (cap test: 4e-4 -> 2e-5 for a response that flattens, 9e-3 -> 1e-3 for one that
  keeps varying, from alpha = 1e-4 to 1e-6), so a fixed 1e-4 cap would put the recipe studies' tighter targets
  (3e-3, 1e-3, 1e-4) out of reach for responses that keep varying, and the cross-check, whose anchors all lie
  inside the cap, would not see it. Rule: alpha = min(alpha_goal, (eps/4)^2), with alpha_goal 1e-4 for
  statistics and 1e-6 for tails; the floor sqrt(alpha) D stays below eps/2 while the response's change beyond
  the cap, D (relative to sd(Y); 0.04-2 in the cap test), is at most 2. eps = 0.1 / 0.03 / 0.01 / 1e-3 / 1e-4
  give alpha = 1e-4 / 6e-5 / 6e-6 / 6e-8 / 6e-10 (1D radius 3.9 to 6.2 sd). A tight RMSE target pulls anchors
  further out because it asks for the whole law; if the simulator cannot run there, the target is not reachable
  for that law, and the paper says so. Responses that grow without bound break D <= 2 (the chirp got worse
  with a wider cap). No library change: the workflow sets `cap` from eps; the docstring states the rule.

### Locality, effective dimension, and anchor budgets (confirmed 2026-10-02)

Found on the 120-D implicit system with independent loads: the mean anchor's cell
held all of the probability, so the SROM silently became the mean expansion.
Dropping the mean anchor balanced the masses (2.2% per cell) but did not help.
Points were still 96% as far, in squared distance, from their own anchor as from
the mean (93% with 480 anchors). Cell mass is the wrong diagnostic; locality is
the right one.

- Locality ratio: `rho = E[|x - own anchor|^2] / E[|x - mean|^2]`, in the cell
  metric. It is 1 when anchors are no closer than the mean expansion's single
  center and small when cells localize. Measured at 48 anchors: 0.19 (2-D, 8
  anchors), 0.04 (correlated loads), 0.96 (independent loads). The mean anchor
  made no difference except in the isotropic case (1.00 with, 0.96 without).
- Scaling: quantization theory gives `rho(K) ~ K^(-2/d_eff)`. Fitting the slope over
  K = 8..256 coverage placements (no model calls) recovered d_eff about 2.2 (2-D),
  3.0 (3-D uniform), 11 (10-D isotropic), 2.9 (correlated loads, matching their
  three input modes), and about 150 (independent loads).
- Consequences: a target locality needs `K ~ rho*^(-d_eff/2)` anchors, and since
  Taylor error grows like `d^(P+1)`, a factor-G RMS gain over the mean expansion at
  order P needs roughly `K ~ G^(d_eff/(P+1))`. For G = 10 at order 3: about 6
  anchors at d_eff = 3, about 300 at 10, impossible at 120. Higher order reduces
  the anchors needed, which is the fin's anchors-versus-order trade-off. This is
  a heuristic: it assumes a convergent series and similar derivative sizes across
  cells.

Decisions (decided 2026-10-02):

- Keep the mean anchor on by default. Dropping it does not help when cells cannot
  localize, and it is harmless when they can.
- `coverage_anchors` reports the locality ratio and warns when it exceeds 0.8,
  recommending directional reduction.
- `coverage_anchors(..., directions=B)` places anchors in the mean plus span(B) (in
  the cell metric). Cells are then slabs across those directions: the
  full-space lookup depends only on the projection. They localize in the reduced
  coordinates, and the mean anchor is just one point there.
- `anchor_budget(law, order=P, gain=G)` fits d_eff from cheap coverage placements
  and recommends K for a target locality or gain. It reports infeasibility, and
  suggests directions, when the count is impractical. Given `directions`, it
  works on the reduced law.
- The response-driven academic demonstration uses the manufactured ridge example
  (former benchmark 4, exact references). The implicit system's independent-loads
  case is kept as the limits result: its projection floor (true model on the
  rank-3 active subspace: relative RMSE 0.041) matches every surrogate's floor.
- Tail probabilities in studies use millions of draws against a reference of
  matching size. With 200k draws and a 10^6-solve reference, the noise was about
  7% (shared across methods); with 4M on both sides, coverage-surrogate errors
  were within 1-2 standard deviations of zero (2.3% each).

### Coverage power tied to the Taylor order in SROM.fit (decided 2026-10-04)

The error-scaling argument: the order-p error is bounded by the (p+1)-th moment
quantization error, so by Zador's theorem it decays like `K^(-(p+1)/d)` and the
optimal point density is `rho^(d/(d+p+1))`. Coverage anchors with power q target
`rho^(d/(d+q))`, so `q = p+1` matches the theory; the 2026-10-02 default q = 4
matches p = 3. The error-scaling study measured: bounded laws, q
within 6-16% of q = p+1; Gaussian laws at p = 5-6, q = 4 gives 1.6-14x and q = 2 gives
2.4-55x the error of q = p+1; at p <= 3, q = 4 is within about 1.2x.

Options: A, `SROM.fit` uses q = max(2, p+1) for one fixed order, q = 4 otherwise;
B, also q = max_order+1 for staged orders (up to 1.6x worse in low-order cells);
C, keep q = 4 and document. Decided: A. `coverage_anchors` keeps
`power=4` (it does not know the order); `fit` passes the power unless
`optimizer_options["power"]` is set. Orders 3 keep the earlier behavior exactly.

### Anchors along a subspace in a bounded support (decided 2026-10-04)

`coverage_anchors(directions=B)` clusters the projections of input draws onto the
subspace through the mean. For a bounded law (uniform, triangular, beta inputs) a
projection can leave the support, and `SROM.build` rejects anchors outside it. On
the fin's Case 2 law, 1.6-5.3% of projected draws fell outside, and rank-1 subspaces
produced 1 to 4 outside anchors of 8-16.

Options: A, clip outside anchors into the support (they leave the subspace
slightly); B, place from the projected draws that stay inside the support; C, keep
the error. Measured on fin Case 2 (ranks 1-3, K = 8 and 16, t = 60 and 450 s):
clipping and in-support placement agree to within 0.7% of the RMSE.

Decided (2026-10-04): B. The support of every supported law is a box
or all of space, hence convex, and every Lloyd step (k-means++-style starts from
draws, weighted-mean targets, steps toward them, empty-cell restarts at a draw) is a
convex combination of in-support points, mapped affinely back to physical inputs, so
anchors lie in both the subspace and the support. Diagnostics report
`projected_outside_fraction`; fewer than `max(size, 2)` inside draws is an error
("the subspace barely meets the support"). Unbounded laws are unchanged. The fin
study's earlier clipping workaround was removed and Case 2 rerun.

### Projection floors of response-driven ranks (observed 2026-10-02; decided 2026-10-04)

Phase-2 finding, for discussion before any change to defaults.
For a rank-r active subspace, the best ridge approximation `E[f | V_r^T z]` obeys
the Poincare bound `E[(f - E[f | V_r^T z])^2] <= C_P sum_{j>r} lambda_j`
(Constantine et al.), with `C_P = sigma^2` for independent normals whose
metric-coordinate standard deviation is sigma (the standardized metric makes it
common to all inputs). Surrogates with anchors along the subspace converge to the
model at the projection through the mean, which is close to that ridge function.
Measured:

- Thermal fin, Case 1: the observed projection floor tracks the bound at every
  time and rank 1-3 (`fin_case1_active_subspace` figure, panel c). At 450 s the
  rank-2 subspace holds 99.6% of the gradient energy yet leaves a floor of 9%;
  rank 3 leaves 1.5-2.2% from 75 s on.
- Implicit system, independent loads: one direction holds 99.8% of the gradient
  energy; floors are 0.067, 0.052, 0.043, 0.032 for ranks 1-4.
- Manufactured ridge: trailing eigenvalues at rounding level and a floor of 1e-15
  at rank 2.

Consequence: the default 99% (or 99.9%) explained-energy rule can retain too few
directions for accurate surrogates, since the relative RMSE floor scales like
`sqrt(sigma^2 sum_{j>r} lambda_j) / std(f)`, the square root of the unexplained
share.

Decided (2026-10-04), option A of three (A: optional target with the
energy rule as default; B: a target as the default; C: document only):

- `ActiveSubspace(target=None)`: with `target` set (a relative RMSE, e.g. 0.01), the
  rank is the smallest within `[min_directions, max_directions]` whose predicted
  floor is at most `target`, replacing the energy rule; a cap that prevents it gives
  status `"target_not_met"`. Without it, the `variance_fraction` rule is unchanged.
- Every selection reports `predicted_floor` (per rank), `floor_at_rank`,
  `poincare_constant`, `response_std`, and `floor_bound`. `std(f)` comes from the
  response values in the order-1 jets, so there are no extra model calls.
- `floor_bound` is `"rigorous"` for Gaussian laws (independent normals or
  `MultivariateNormal`; `C_P` is the largest eigenvalue of the metric-coordinate
  covariance, since the conditional law of the inactive coordinates is Gaussian with
  smaller covariance) and `"indicative"` otherwise (largest metric-coordinate
  variance; for non-Gaussian products the conditional law of the inactive
  coordinates is not a product, and a lognormal has no finite constant).
- Checked on f = x1 + c x2^2 with x ~ N(0, I): predicted 2c/std(f) against the exact
  floor sqrt(2) c/std(f).

### Output CDFs and quantiles (confirmed 2026-10-01)

Phase 1 item 2 of the implementation plan. The statistics are CDF values `F(y) = P(f_hat(X) <= y)`
at chosen thresholds and quantiles `q_p = inf{y : F(y) >= p}` at chosen
probability levels. Both describe the surrogate. Their intervals cover
integration error only, not surrogate error, and tails are where the surrogate is
least certain: outer cells extrapolate Taylor polynomials furthest from their
anchors. The decisions below were confirmed one at a time.

**1. One method returning one record.** Proposed:

```python
result = surrogate.output_distribution(n_samples=100_000, thresholds=None,
    probabilities=(0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99), confidence=0.95,
    seed=1, sampler="iid", replicates=None, batch_size=8192, threads=1, backend="cpu",
    keep_sample=True)
result.cdf, result.cdf_interval            # at result.thresholds
result.quantiles, result.quantile_interval # at result.probabilities
result.cdf_at(y), result.quantile_at(p)    # any level later, if the sample is kept
```

- The record (`OutputDistribution`) also carries the mean and variance of the same
  sample, the IID simultaneous band, settings, and diagnostics.
- `PreparedPoints.output_distribution(surrogate)` covers fixed point sets,
  treated as an IID sample, as `PreparedPoints.moments` does.
- One sample serves every threshold and level. Separate `cdf()`/`quantiles()`
  methods would resample for each call. `moments` stays as it is: the streaming
  path for very large N.

Decided (2026-10-01), including the name `output_distribution`.

**2. IID estimators (default): store and sort.**

- Keep all N outputs (8 bytes each: 0.8 MB at the default, 80 MB at 10^7) and sort
  once. The empirical CDF and quantiles are then exact for the sample, and any
  level can be queried later. Streaming sketches (P-square, t-digest) are
  approximate and unnecessary at these sizes.
- Quantile definition: the inverse empirical CDF, `X_(ceil(N p))`, with no
  interpolation. Order-0 cells and flat regions give the surrogate output atoms,
  and interpolated definitions are wrong at atoms. This definition also matches
  the order-statistic intervals.
- CDF uncertainty: standard error `sqrt(F(1-F)/N)` and Clopper-Pearson (exact
  binomial) intervals. Exact 95% coverages from binomial sums: at N = 10^4 and
  p = 10^-4 (one expected event), Wald 0.63, Wilson 0.92, Clopper-Pearson 0.98;
  at p = 10^-3, 0.93 / 0.96 / 0.98; at N = 10^5 and p = 0.01, all 0.95.
  Clopper-Pearson never under-covers and costs width only at tiny counts. It
  inverts the same exact binomial test as the quantile intervals, so the
  interval at a threshold and at the matching level agree.
- Quantile intervals: distribution-free order-statistic intervals
  `[X_(l), X_(u)]`, with l and u from Binomial(N, p) quantiles. They give
  binomial coverage without a density estimate. An end beyond the sample is
  reported as -inf or +inf, not clipped, so `p < 1/N` is visibly not estimable.
  No quantile standard error is reported: one would require estimating the output
  density at the quantile.
- Simultaneous band (DKW): the whole empirical CDF lies within
  `sqrt(log(2/alpha)/(2N))` of the true CDF with probability at least
  `1-alpha`. It is cheap and suits plots.
- Draws come from row-major streams (as for Sobol and Shapley), so results do not
  depend on `batch_size` or `threads`.

Decided (2026-10-01), with Clopper-Pearson rather than Wilson
intervals for CDF values.

**3. No stratified option in the first version (revised recommendation).** The
first draft proposed `sampler="stratified"` for tail probabilities. It used a
self-normalized weighted CDF, Neyman allocation on the requested thresholds,
and a flag for estimates resting on fewer than 10 minority-side draws. The
measurements do not support it:

- Apparent efficiency, from estimated standard errors: `(SE_iid/SE_stratified)^2`
  at 40k draws, with threshold-tuned Neyman allocation, for p = 0.001 / 0.01 /
  0.5 / 0.99 / 0.999:
  - `exp` (1-D normal, 8 cells): 50 / 9.8 / 0.56 / 7.5 / 11.
  - Correlated quadratic (8 cells): 3.1 / 2.3 / 0.44 / 1.4 / 47.
  - Ishigami (16 cells): degenerate / 1.6 / 0.17 / 0.00 / 0.34.

  Proportional allocation lost to IID almost everywhere.
- Coverage of the nominal 95% intervals (60 seeds per case; N = 2k and 20k;
  levels 0.001 / 0.01 / 0.99 / 0.999), counting only estimates with at least 10
  minority-side draws: 0.94 for `exp`, 0.74 for the quadratic, 0.59 for Ishigami.
  The minority-draw flag does not catch the failures. Coverage was 0.78-0.82
  even with 30 or more such draws.
- Cause: underestimated standard errors in the tails, not bias in the bulk. For
  the quadratic at p = 0.999 the empirical spread was 2.3 times the reported
  standard error (coverage 0.23). For Ishigami at p = 0.001 the spread was about
  100% of the probability, roughly 20 times IID's variance. The cell proposals
  (a local Gaussian at each anchor plus 20% draws from the law) are built for
  cell masses and moments. They reach tail regions far from an anchor almost
  only through the law component, at weights up to 1/0.2. The weighted
  indicators are therefore heavy-tailed, and their sample variance misses rare
  large contributions. The 1-D `exp` case worked because the local proposal
  covers its tail.
- IID is cheap for a surrogate. The 120-D benchmark surrogate evaluates more
  than 0.5 M points per second per thread. At that rate 10^7 draws (about 100
  events at p = 10^-5) take seconds with threads, and the outputs need 80 MB.

Recommendation: `output_distribution` is IID only (and prepared points) in the
first version. Tail-targeted importance sampling (proposals shifted toward the
tail, for example by the cross-entropy method) is the right tool for smaller
probabilities and is a later option. `moments(sampler="stratified")` is
unaffected.

Decided (2026-10-01): no stratified CDFs in the first version,
revising the plan's earlier "stratified as an option".

**4. Randomized QMC option and backends (revised after measurement).**

- `sampler="rqmc"`, opt-in like the Sobol option: `replicates` independent
  scrambles of scrambled Sobol' points (default 8), each with `n_samples` points
  (a power of two), mapped through `transform_uniform`. The jump in
  `1{f_hat <= y}` does not cancel the gain. Measured `Var_iid/Var_rqmc` for CDF
  values at 2^14 points, for p = 0.001 / 0.01 / 0.5 / 0.99 / 0.999:
  - `exp` 1-D: 64 / 634 / very large / 1095 / 655.
  - Quadratic 2-D: 12 / 23 / 137 / 20 / 4.1.
  - Ishigami 3-D: 3.1 / 5.6 / 15 / 7.5 / 8.2.
  - Ridge 20-D: 1.2 / 1.9 / 2.9 / 1.9 / 1.6.
- RQMC intervals:
  - CDF values: t-intervals from the spread over replicates. Measured coverage
    of the nominal 95% intervals (8 scrambles; 60 repeats at 2^12 and 2^15
    points; references from 32 scrambles of 2^20 points): 0.87-1.00 (mostly
    about 0.95) for d >= 2.
  - The 1-D monotone `exp` case failed: all scrambles often gave exactly the same
    count (zero spread). In 1-D each scramble's error is below 1/n, so the
    half-width gets a floor of 1/n, the resolution of n points per scramble.
  - Quantiles: inversion of the pooled CDF, with intervals from inverting the
    pointwise CDF intervals.
  - The DKW band is IID only.
- IID stays the default: exact (Clopper-Pearson and order-statistic) intervals,
  any `n_samples`, and no assumption on the response's regularity.
- Backends: CPU (threads) and CUDA evaluation, with sorting on the host. Only
  outputs return from the device, 8 bytes per point. Prepared points are treated
  as an IID sample.
- Not in the first version: stratified CDFs (decision 3) and density estimates.

Decided (2026-10-01).

**5. Tail diagnostics.** Tail estimates rest on a few cells, so the record says
which ones:

- For the outermost requested levels on each side of the median (0.01 and 0.99 by
  default), `diagnostics["tail_cells"]` lists the cells holding the sample points
  beyond those quantiles. Cells are sorted by share, with each cell's count and
  share, and the record gives the number of cells that hold 90% of the tail
  points.
- If the surrogate came from `StagedOrder`, each tail cell also carries its order
  and its order-selection status. Tail cells that are not `resolved` (order
  limit, not decaying, unresolved, insufficient samples) are listed separately,
  since their band tests gave no support there.
- These cells are the first candidates for `refine` and for the validation API
  (item 3), which can then spend true-model calls where the tail estimates
  depend on them.
- Measured concentration (10^6 IID draws, 1% tails): 90% of the tail points lay
  in 1-2 of 48 cells for the 120-D benchmark-6 surrogate (one cell held 98% of
  the upper tail). It was 1-2 of 8 for the correlated quadratic and 2-3 of 16
  for Ishigami. Only the 20-D ridge spread out, over 18-20 of 40 cells.

Decided (2026-10-01). The same cell list is also a
natural starting point for investigating rare events, for example as the region
a later tail-targeted importance-sampling proposal (decision 3) would focus on.

**Validation plan.**

- Exact surrogates of known output laws: a linear function of Gaussians gives a
  Gaussian output with known quantiles; a 1-D monotone polynomial has a CDF that
  follows from the input CDF.
- Interval coverage over repeated seeds: Clopper-Pearson, order-statistic, and
  DKW intervals (IID); replicate t-intervals with the 1/n floor and inverted
  quantile intervals (RQMC), against references far more accurate than the
  estimates.
- Atoms: an order-0 surrogate with a discrete output law.
- Ends of the sample: levels below 1/N and thresholds outside the sample range.
- Batch and thread invariance, `keep_sample=False`, prepared points, and CUDA
  against CPU.

### Geometry and integration

When evaluating the true response on IID samples, cell assignment merely groups
summands and cannot change the global estimate on the same samples. When
evaluating the surrogate, assignment chooses the Taylor polynomial, so distance
geometry can change the integrand itself. Sampling from the correct law, or
weighting proposal draws to it, supplies probability weights but does not
normalize distances or guarantee accurate local models.
Distinguish sampling error about `E[f_hat(X)]` from surrogate error relative to
`E[f(X)]`. Physical-coordinate Euclidean assignment remains the phase-1 choice;
scaling is a future empirical comparison, not a prerequisite for valid integration.

Proposed QMC option: scrambled Sobol points with powers-of-two sample counts,
mapped to the target law. Use inverse marginal CDFs for independent inputs and
a joint Gaussian construction for correlated normals. Mapping integration
points is separate from changing the coordinates used for Voronoi distances.
Use independent scrambles to assess integration uncertainty; individual points
within a scramble are not IID. Order-selection uncertainty logic must account
for that dependence if QMC is used for pilot samples.

Do not claim universal finite-sample superiority over MC or automatically apply
the usual bounded-variation QMC rate to a piecewise Taylor atlas. Cell-boundary
jumps and probability transformations require checking the theorem's assumptions.
See the [SciPy QMC overview](https://docs.scipy.org/doc/scipy/reference/stats.qmc.html)
for randomized replication, sample-size constraints, and regularity qualifications.

## Sensitivity analysis

Implement first-order and total-effect Sobol estimators for independent inputs
and, with explicit dependent-input definitions, for correlated Gaussians (see the
implementation design below). Never break dependence by swapping columns and
report the results as the requested sensitivities; reject dependent laws for
which no exact conditional sampler exists.

For dependent inputs, implement global Shapley effects under the original joint
law. Use the variance game `v(S)=Var(E[f_hat(X)|X_S])`; average marginal increments
over variable permutations and normalize by `Var(f_hat(X))` when it is positive.
This allocates interaction and dependence contributions and is not a causal
interpretation or a local SHAP explanation of an individual prediction.

Provide conditional sampling first for independent products and nonsingular
multivariate Gaussians. Gaussian conditional samples use conditional means and
covariances from the specified joint covariance; this does not whiten the Voronoi
metric. Cache reusable subset factorizations within a bounded memory budget.
Expose permutation/outer/inner sample budgets and report estimator uncertainty
and convergence diagnostics; nested estimation also has finite-sample bias.
Sensitivity estimates describe the surrogate and retain its approximation error.
Do not silently clip negative finite-sample estimates or normalize them to hide
failure. Report normalized indices as undefined for zero output variance.

Primary references for these sensitivity semantics:

- Owen and Prieur, *On Shapley Value for Measuring Importance of Dependent Inputs*:
  https://arxiv.org/abs/1610.02080
- Iooss and Prieur, *Shapley effects for sensitivity analysis with correlated
  inputs: comparisons with Sobol' indices, numerical estimation and applications*:
  https://arxiv.org/abs/1707.01334
- Song, Nelson, and Staum, *Shapley Effects for Global Sensitivity Analysis:
  Theory and Computation*:
  https://users.iems.northwestern.edu/~nelsonb/Publications/SongNelsonStaum.pdf

Neither band decay nor stabilization of the overall second moment validates
individual sensitivity indices or tail probabilities. Compare selected-order and higher-order
surrogates for the requested UQ outputs and include analytic benchmark models.

### Implementation design (confirmed and implemented 2026-10-01)

**Why Monte Carlo rather than closed forms.** Closed-form Sobol indices for
polynomials (for example through polynomial chaos) rely on one global polynomial
and independent inputs, so that conditional expectations reduce to moments. The
surrogate is `f_hat(x) = sum_k 1{x in Gamma_k} T_k(x)` over Voronoi cells, which
are not product sets: `E[f_hat | X_i = t]` integrates each cell polynomial over the
cell's slice at `X_i = t`, a (D-1)-dimensional polytope, and mixes cells. Exact
polynomial integration over polytopes exists for uniform densities but grows
quickly with dimension and facet count; Gaussian densities would need Gaussian
probabilities of polytopes, which have no closed form. Reduced directional cells
do not change this, since the cells stay full-dimensional. The surrogate is
instead very cheap to evaluate, which is the setting where pick-freeze Monte
Carlo estimators are efficient. A single-cell surrogate is one global polynomial
and has closed-form indices; it serves as a validation case.

**Sobol indices.** Decided (2026-10-01): the scheme is chosen
automatically from the input law. Independent laws (products of marginals, or a
multivariate normal with diagonal covariance) use the standard design below;
correlated multivariate normals use the dependent-input design further below.
Any other dependent law is rejected with a clear error (none exists yet).

- Design (Saltelli): two independent sample matrices A and B (N rows) and, for
  each input i, `A_B(i)`, which is A with column i taken from B. All first-order
  and total indices cost `N(d+2)` surrogate evaluations.
- Variance: pooled over `f(A)` and `f(B)`.
- First order: the Janon et al. (2014) pick-freeze estimator on `Y = f(B)` and
  `Y' = f(A_B(i))`, which share only `X_i`:
  `S_i = [mean(Y Y') - m^2] / [mean((Y^2+Y'^2)/2) - m^2]`, `m = mean((Y+Y')/2)`.
  It is asymptotically efficient among pick-freeze estimators; the Saltelli
  (2010) estimator `mean(f(B) (f(A_B(i)) - f(A)))/V` is an alternative.
- Total: Jansen (1999), `S_Ti = mean((f(A) - f(A_B(i)))^2)/(2V)`.
- Standard errors: rows are independent, so each index is a smooth function of
  row means. Accumulate per-row sums and cross-products in streaming batches
  (about 30 numbers per input) and use the delta method; no per-row storage is
  needed. An independent-replicate mode supports calibration checks.
- Randomized QMC option: scrambled Sobol' points in 2d dimensions (A from the
  first d, B from the last d) mapped through inverse marginal CDFs; standard
  errors then come from independent scrambles, not the delta method.
- Given-data first-order option for high-dimensional screening: the rank-based
  estimator of Gamboa, Klein, and Lagnoux (2022) uses one sample of N evaluations
  for all d first-order indices (sort by each `X_i` and correlate each output with
  its neighbor in that order). It has finite-sample bias and gives no total
  indices.
- Report indices as computed: negative or above-one finite-sample estimates are
  not clipped, and normalized indices are undefined when the estimated variance
  is zero.

**Dependent-input Sobol indices (correlated Gaussians).** With dependence the
variance no longer splits into orthogonal per-input and interaction pieces, so
indices need not sum to one. The definitions stay meaningful:

- First order `S_i = Var(E[Y|X_i])/Var(Y)`: the share explained by `X_i`,
  including what it carries for correlated inputs.
- Total `S_Ti = E[Var(Y|X_{-i})]/Var(Y)`: the share left once all other inputs are
  known, that is, `X_i`'s own contribution beyond its correlates. A first-order
  index can exceed its total.

Column swaps would sample the wrong law, so pairs are built by exact conditional
resampling (Matheron's rule), with A and B independent joint draws, covariance
`Sigma`, and precision `Q = Sigma^-1`:

- First-order partner of B: `F_i = A + Sigma[:,i]/Sigma_ii (B_i - A_i)`. It shares
  `X_i = B_i` and draws the other inputs from their conditional law given `B_i`;
  the Janon estimator applies to `(f(B), f(F_i))`.
- Total partner of A: A with column i replaced by
  `B_i - sum_{j != i} (Q_ij/Q_ii)(A_j - B_j)`, a draw of `X_i` given `A_{-i}`; the
  Jansen estimator applies to `(f(A), f(T_i))`.

Both cost `O(d)` per sample and reduce to `A_B(i)` for independent inputs. The
dependent design costs `N(2d+2)` evaluations, since first-order and total
partners differ. `T_i` changes a single column and `F_i` moves A along the fixed
direction `Sigma[:,i]/Sigma_ii`, so both use the update lookups below. The Mara and Tarantola "full" and
"independent" indices, which separate correlated from uncorrelated
contributions but depend on an input ordering, are a later option.

**Current limitation.** Dependent-input Sobol indices are available only for
correlated Gaussians, because total indices (and pick-freeze first-order indices)
need exact conditional sampling, which the library provides only for independent
laws and multivariate Gaussians. The rank-based given-data estimator needs only a
joint sample, so first-order indices work for any law that can be sampled.

**Efficient evaluation of pick-freeze matrices** (implemented 2026-10-01). The
points are evaluated in batches through the C++ path (threads) or the CUDA path.
Lookup dominates in high dimension: brute force costs `O(K d)` per point for K
anchors. Each batch computes A's squared anchor distances once (`O(K d)` per row)
and every partner reuses them:

- Column update (`A_B(i)`, `T_i`):
  `|a' - x_k|^2 = |a - x_k|^2 - (a_i - x_ki)^2 + (b_i - x_ki)^2`, `O(K)` per point.
- Direction update (`F_i = a + delta r`, `r = Sigma[:,i]/Sigma_ii`):
  `|a + delta r - x_k|^2 = |a - x_k|^2 + 2 delta (a.r - x_k.r) + delta^2 |r|^2`,
  with `x_k.r` precomputed per input, `O(d)` per row plus `O(K)` per point.

Updated distances lose exactness at near ties. A winner is accepted only if it
beats every other anchor by a conservative roundoff envelope: `eps (8d+40)` times
the magnitudes of the column terms for the column update, and
`eps (16d+64) (|a| + |x_k| + |delta| |r|)^2` for the direction update. The
direction-update envelope covers the dot products, the update itself, the
caller's rounding of `F_i` (checked against `a + delta r`), and
`nearest_anchor`'s own sum. Otherwise the point goes through `nearest_anchor`
with its long-double fallback. Assignments therefore always equal `predict`,
including exact ties (first anchor). Tests compare both kernels with
`nearest_anchor` on random, gridded (tie-heavy), offset, and inconsistent rows,
and require bit-identical indices with and without them.

On the 120-D benchmark-6 surrogate (48 anchors, rank-3 directions, order 3,
N = 4096, one thread), independent inputs dropped from 1.0 s to 0.26 s and
correlated inputs from 2.2 s to 0.72 s. Assigned Taylor evaluation now dominates.
An `O(r)` update of directional local coordinates is possible but not
implemented. IID draws come from separate row-major uniform streams for A and B
(through `transform_uniform`), so the sample does not depend on the batch size
or on the 64 MiB cap the distance table imposes on it.

**Shapley effects (dependent or independent inputs).**

- Estimator: Song, Nelson, and Staum (2016) random permutations with the cost
  `c(J) = E[Var(Y | X_{-J})]`. For each permutation, walk the inputs in order;
  the increment `c(J + {i}) - c(J)` is input i's contribution. `c(J)` is estimated
  with `n_outer` draws of `X_{-J}` and `n_inner` conditional draws of `X_J`
  (defaults 1 and 3, their recommendation); `c(all)` is the output variance from
  `n_variance` separate draws. Cost: `n_variance + m (d-1) n_outer n_inner`
  evaluations for m permutations. Standard errors come from the spread across
  independent permutations. Enumerate all permutations when `d!` is small
  (proposed: d <= 6) to remove permutation noise. Superseded 2026-10-01: random
  permutations are the default for every d; see the implementation notes below.
- Conditional sampling: independent laws resample `X_J` from their marginals.
  Correlated Gaussians use the precision matrix `Q = Sigma^-1`:
  `X_J | x_{-J} ~ N(mu_J - Q_JJ^-1 Q_{J,-J} (x_{-J} - mu_{-J}), Q_JJ^-1)`. Along a
  permutation J grows by one input per step, so the Cholesky factor of `Q_JJ` is
  extended by one row in `O(|J|^2)`, `O(d^3)` per permutation, with no subset
  cache.
- The same limitation applies: Shapley effects need conditional draws for many
  subsets, so they are available for independent laws and multivariate Gaussians
  only. Given-data Shapley estimators (for example nearest-neighbor schemes of
  Broto, Bachoc, and Depecker, 2020) avoid conditional sampling at the cost of
  bias and are a later option for other dependent laws.

Implemented 2026-10-01, with three refinements that keep the estimators unbiased:

- Rotation blocks: random permutations come in blocks of d cyclic rotations of
  one uniform permutation. Each rotation is itself uniform, and every input takes
  every position, and so every preceding-set size, once per block. This removes
  the noise in which input comes last, which carries the `Var(Y)` term. Standard
  errors use the spread over blocks. `n_permutations` is rounded up to whole
  blocks, with at least two.
- Common random numbers: the steps of one permutation share their outer draw W
  and inner noise, so consecutive `c(J)` estimates are positively correlated and
  their differences less noisy. The exact method likewise shares W and the inner
  draws across all subsets.
- Factor once per permutation: with `Q_pi = U^T U` the permuted precision (U upper
  triangular), the draw of `X_J` (J the first j permuted inputs) given
  `X_-J = W_-J` is `W_J + (U^-1)[:j,:j] (eta - U (W - mu))[:j]`. The leading block
  of a triangular inverse is the inverse of the leading block, so one Cholesky
  factorization and one triangular inverse per permutation, followed by a
  cumulative sum, give every step in `O(d^2)` per inner draw.
  The design above extended a Cholesky factor one row per step.

Measured at equal budgets (20 seeds; linear correlated-Gaussian and interacting
independent-uniform responses, d = 2 to 6):

- Rotation-blocked random permutations matched or beat the exact-subset method,
  with empirical standard errors 0.6-1.0 times the exact method's. The exact
  method spends its budget on fewer outer draws, and outer-draw noise dominates.
- Common random numbers cut the spread by 20-30% in five of six cases, tying in
  the sixth.
- Rotation blocks cut it by up to 2.6 times at small d.
- Reported standard errors matched the spread over seeds to within about 20%.

On the 120-D benchmark-6 surrogate, 1200 permutations (0.49 M evaluations) take
1.4 s for independent inputs and 2.1 s for correlated ones.

Decided (2026-10-01), revising the earlier "exact permutations for
d <= 6": given these measurements, rotation-blocked random permutations are the
default for every d, and `exact_permutations=True` remains an option (at most 12
inputs).

**API.** Implemented: `surrogate.sobol_indices(n_samples=16384, seed=0,
estimator="pick_freeze" | "rank", sampler="iid" | "rqmc", replicates=None,
batch_rows=8192, threads=1, backend="cpu" | "cuda", lookup="auto" | "column" |
"full")` returns a `SobolIndices` record (first-order and total indices with
standard errors, variance, scheme, evaluation count, settings, diagnostics).
Implemented: `surrogate.shapley_effects(n_permutations=2048, seed=0,
n_outer=None, n_inner=3, n_variance=65536, exact_permutations=False,
batch_rows=8192, threads=1, backend="cpu" | "cuda")` returns a `ShapleyEffects`
record (normalized effects with standard errors, variance, method, scheme,
evaluation count, settings, diagnostics). Both use only the surrogate, never the original model.

**Validation.** Exact surrogates of known functions isolate estimator error:
polynomials reproduced exactly by the surrogate (analytic Sobol indices under
independent normal or uniform inputs), additive functions (first-order indices
equal totals), interaction functions, a single-cell surrogate (closed form from
its coefficients and marginal moments), and linear functions of correlated
Gaussians (analytic Shapley effects by subset enumeration of
`Var(E[Y|X_u]) = beta^T Sigma_{.,u} Sigma_uu^-1 Sigma_{u,.} beta`). Check
standard-error coverage over repeated seeds, zero-variance handling, rejection of
unsupported dependent laws, and identical results with and without the
column-update kernel. Dependent-input Sobol indices of a linear function
`Y = beta^T X` of correlated Gaussians have closed forms:
`S_i = (beta^T Sigma[:,i])^2/(Sigma_ii Var(Y))` and `S_Ti = beta_i^2/(Q_ii Var(Y))`. Ishigami's analytic indices then test a real surrogate in
the benchmarks.

Decided (2026-10-01): the Janon first-order default,
delta-method standard errors, the column-update kernel in the first version
(after the plain batched path), the rank-based given-data estimator now, the
Shapley defaults (`n_outer=1`, `n_inner=3`; exact permutations for d <= 6 was
later replaced by random permutations for every d, see above), and
automatic selection of the dependent-input scheme for correlated Gaussians.

Additional references (verify before citing in the paper): Saltelli et al.
(2010), Comput. Phys. Commun. 181:259-270; Jansen (1999), Comput. Phys. Commun.
117:35-43; Janon et al. (2014), ESAIM: Probab. Stat. 18:342-364; Gamboa, Klein,
and Lagnoux (2022), Bernoulli 28:2345-2374; Song, Nelson, and Staum (2016),
SIAM/ASA J. Uncertainty Quantification 4:1060-1083; Kucherenko, Tarantola, and
Annoni (2012), Comput. Phys. Commun. 183:937-946 (dependent-input Sobol indices);
Mara, Tarantola, and Annoni (2015), Environ. Model. Softw. 72:173-183; Broto,
Bachoc, and Depecker (2020), SIAM/ASA J. Uncertainty Quantification 8:693-716.

In the paper's benchmark suite, Ishigami provides
analytic independent-input sensitivity references. Two manufactured examples
separate input concentration (anisotropic Gaussian inputs and a rotationally
symmetric quadratic response) from low-dimensional response structure (isotropic
Gaussian inputs and a rotated ridge function). Neither input variance nor response
derivative magnitude alone determines contribution to output uncertainty. Verify
that the target response has finite variance before interpreting variance-based
sensitivities. The proposed Borehole baseline uses a bounded independent uniform
law with finite output moments; its numerical sensitivity references must use
that exact law, not the source page's separate normal/lognormal UQ variant.
