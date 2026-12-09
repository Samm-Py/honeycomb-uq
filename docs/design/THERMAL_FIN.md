# Transient thermal-fin capstone: proposed specification

Status: capstone and comparison of fixed versus time-specific response-informed
directions agreed in principle. Specification based on an excerpt (Sections 3.1–3.3) supplied during design and
[HYPAD-UQ, DOI 10.1115/1.4062459](https://doi.org/10.1115/1.4062459), particularly
Sections 3.1, 3.2, 3.4, and 4.2. The paper confirms deterministic thickness
`delta=4.75 mm`, depth `L=1 m`, independent inputs, and a simulation horizon of
450 s with 1 s FEA steps. Distribution-shape details and the geometric coefficient
convention below remain to be resolved. No new simulation or direction-selection
results have been established for this project.

## Response and physical time

Use dimensional tip temperature as the scalar response at a fixed physical time:

```text
xi = (k, Cp, rho, hU, Tinf, Tw, b)
f_t(xi) = Ttip(t; xi) = Tinf + (Tw-Tinf)*theta(0, tau)
tau = t*k / (b^2*rho*Cp)
theta(X,tau) = cosh(omega*X)/cosh(omega) + theta_transient(X,tau)
lambda_j = pi*(2*j-1)/2
theta_transient = -2*sum_{j=1}^J [(-1)^(j+1)*lambda_j /
    (omega^2+lambda_j^2) * cos(lambda_j*X) *
    exp(-(omega^2+lambda_j^2)*tau)]
```

This is the supplied series with `theta0=0`. Its coordinate convention places
the insulated tip at `X=0` and the heated wall at `X=1`: the steady solution has
zero derivative at 0 and value 1 at 1, and every transient cosine vanishes at 1.
Confirm this convention against the original diagram before implementation.
Negligible tip loss is the imposed insulated-tip boundary condition, not the
same assumption as an infinitely long fin.

Time is an external deterministic parameter, not an eighth random input. Hold
physical `t` fixed across realizations: holding `tau` fixed would change the
experiment and remove the stated transient dependence on `rho` and `Cp`.
Use a separate scalar surrogate per selected time initially. Reuse anchors,
input geometry samples, and evaluation points; derivative coefficients must be
computed for each requested response time unless a verified reuse method exists.

At the initial tip condition, evaluate `Ttip(0)=Tinf` exactly instead of using a
truncated series with cancellation error. At the steady limit use the exact
steady expression. Computing dimensional temperature this way also avoids
dividing by `Tw-Tinf` when the two temperatures approach one another.

## Geometry and dimensional consistency

The excerpt states `omega^2 = 2*hU*b^2/(k*delta*L)`, with `delta` a thickness and
`L` a plate depth. With the listed units that expression has units of inverse
length, rather than being dimensionless. Do not silently adopt or correct it.
The paper prints the same expression and fixes `delta=0.00475 m`, `L=1 m`.
Resolve the geometric convention before generalizing it to a different depth;
the numerical factor from the printed L is one for the paper's SI-valued setup.

For the usual one-dimensional fin equation, the dimensionless coefficient is

```text
omega^2 = hU * P * b^2 / (k * Ac)
```

where `P` is exposed perimeter and `Ac` is cross-sectional area. For a thin plate
with only its two broad faces convecting, `P=2L` and `Ac=delta*L`, giving
`omega^2=2*hU*b^2/(k*delta)`. Including narrow edges changes the perimeter.
This is a proposed physical interpretation, not a silent correction to the
published expression. With the paper's unit-depth setup the two forms have
the same numerical value in SI units. Background on the perimeter/area formulation:
[MIT fin heat-transfer notes](https://web.mit.edu/16.unified/www/FALL/thermodynamics/notes/node128.html).

## Changing dependence and directional rank

For fixed positive geometry and dimensional tip temperature:

| Regime | Exact structural dependence |
| --- | --- |
| Initial, t=0 | Tinf only |
| Transient, t>0 | Potential dependence on all seven parameters |
| Steady limit | k, hU, b, Tinf, Tw; no Cp or rho dependence |

The steady expression is `Tinf+(Tw-Tinf)/cosh(omega)`. Therefore a claim of exactly
four original variables at steady state needs a held-fixed parameter or a
different quantity of interest. Four dominant variables/directions could still
be an observed approximation under a stated tolerance. A finite late time is
not the infinite-time limit: heat capacity/density effects decay rather than
vanish exactly.

The paper's Section 4.2 explicitly identifies rho and Cp as noninfluential at
steady state and retains five first-order sensitivities in its sparse comparison.
This agrees with the five-variable structural dependence above; it does not
establish a particular effective linear rank.

If normalized temperature were the response instead, its initial value would
be the constant zero, and its steady value would depend on `k,hU,b` through
`omega`. Do not mix these claims with dimensional-temperature sensitivities.

The scalar response uses nonlinear groups such as `omega^2` and `tau`. A small
number of such groups does not automatically give a fixed low-dimensional
linear ridge subspace in the original variables. In particular, seven-variable
dependence does not imply seven equally significant active directions, and a
rank-one gradient at one point does not establish a rank-one local Taylor model
through higher orders.

For time-dependent directions, a proposed experimental diagnostic is the
conditional gradient second-moment matrix

```text
C_cell(t) = E[grad_xi f_t(X) grad_xi f_t(X)^T | X in cell]
```

Its leading eigenvectors can be supplied through the existing per-cell basis
interface. Record gradient-sampling budgets, eigenvalue uncertainty, rank rule,
coordinate units, and basis construction costs. These are uncentered gradient
second moments, not input covariance. They use first-order response information
and must be assessed by independent higher-order surrogate accuracy.
Reference: [Constantine and Gleich, Computing active subspaces with Monte Carlo](https://arxiv.org/abs/1408.0545).

Keep the physical-coordinate Euclidean assignment. Any later rescaled sensitivity
coordinates require explicit reporting and conversion of supplied directions;
do not silently change either derivative coordinates or the distance metric.
With fixed input laws and anchors, the existing local-input-covariance selector
has the same population basis and rank at every time. It is a comparison method,
not a detector of temporal changes in response sensitivity. A general automatic
response-informed selector is a separate implementation decision; the capstone
can initially supply independently estimated bases through the existing API.

## Input distributions from the excerpt

Use `delta_x` as coefficient of variation `std/mean`, consistent with the case
descriptions. The paper identifies both cases as having independent inputs.

| Parameter | Mean | Case 1 family | Case 1 CV | Case 2 family | Case 2 CV |
| --- | ---: | --- | ---: | --- | ---: |
| k | 7.1 W/(m K) | Normal | 0.10 | Lognormal | 0.20 |
| Cp | 580 J/(kg K) | Normal | 0.03 | Lognormal | 0.20 |
| rho | 4430 kg/m^3 | Normal | 0.03 | Lognormal | 0.20 |
| hU | 114 W/(m^2 K) | Normal | 0.10 | Lognormal | 0.20 |
| Tinf | 283 K | Normal | 0.001 | Triangular | 0.01 |
| Tw | 389 K | Normal | 0.05 | Uniform | 0.20 |
| b | 0.051 m | Normal | 0.01 | Uniform | 0.20 |

Lognormal means/CVs refer to physical arithmetic moments. For a lognormal with
mean `mu` and CV `c`, use log-variance `log(1+c^2)` and log-mean
`log(mu)-log(1+c^2)/2`. For a uniform law with mean `mu` and standard deviation
`sigma=mu*c`, endpoints are `mu +/- sqrt(3)*sigma`. A triangular law also needs
its shape: if symmetric, mode `mu` and endpoints `mu +/- sqrt(6)*sigma` give
the stated moments. Confirm symmetry before selecting this parameterization.

Decided (2026-10-02): the paper assumes a symmetric triangular law,
so Case 2 uses `Triangular.symmetric(283, 2.83)` (mode 283 K, 276.07 to 289.93 K).
This is the paper's assumption, not a library default.

Add triangular distribution support for Case 2. Case 1's unbounded Gaussian laws
assign nonzero probability to nonphysical material/geometric values. Establish
an explicit admissibility/law convention before treating this as a population
UQ reference; silently rejecting samples changes the target law. Positive
truncation also requires specifying bounds and whether tabulated moments are
pre- or post-truncation. Use the physically positive Case 2 as a possible first
implementation while Case 1 is resolved. Case 2's temperature ranges can permit
`Tw<Tinf`, so the declared experiment is not necessarily heating for every draw;
the linear solution also describes cooling, unless the desired law conditions
on heating only. Such conditioning would introduce dependence.

## Reference accuracy and paper experiments

- Use `J=100` to reproduce the reported starting point, but establish convergence
  by increasing the truncation at early/transient times. Check both response
  values and the requested derivative coefficients: value convergence alone
  does not guarantee convergence of high-order jets. Use a fixed verified J
  within a differentiated model call rather than differentiating through an
  unexamined parameter-dependent stopping branch.
- Verify wall, insulated-tip, initial, and steady conditions. Compare selected
  transient values with an independent converged numerical PDE solution where
  practical. Distinguish series/PDE error, surrogate error, and sampling error.
- Use exact initial and steady formulas plus a log-spaced physical-time grid
  spanning the transition within the paper's 0–450 s horizon. Include its 450 s
  endpoint, but check residual transient effects under each law rather than
  treating that finite time as exact steady state for every sample. Define any nominal
  nondimensional labels from fixed nominal parameters, not each random draw.
- Optimize one input SROM per input law, then share anchors across times and
  methods. Compare FD-SROM, input-PCA DD-SROM, a fixed response-informed DD basis,
  and time-specific response-informed DD bases, with both fixed and selected
  orders. Use per-cell ranks where supported and report all selection costs.
- Include a single Taylor expansion about the input mean as a baseline related
  to HYPAD-UQ. This isolates the benefit of multiple local expansion centers
  before attributing additional savings to order or direction selection. Keep
  the same analytical model/provider for matched comparisons; do not equate
  analytical-model timing with the paper's finite-element timing.
- Report pointwise temperature error, mean, variance, third/fourth central
  moments, and dimensionless skewness/kurtosis with an explicit kurtosis convention.
  The first central moment is identically zero, so report the mean separately.
  Add Sobol/Shapley curves under the declared joint laws and separately quantify
  their estimator uncertainty.
- At the independent-input initial condition, ambient temperature has Sobol
  and Shapley effect one and all other inputs zero. At steady state Cp and rho
  have zero effects under independence. Dependence can give an input Shapley
  information value even without direct functional dependence; do not transfer
  these exact checks blindly to a correlated variant.
- Show eigenvalue spectra, selected rank/order distributions, approximation error,
  and total cost versus time. Assess whether time-specific directions outperform
  a fixed basis rather than assuming that they will. A changing effective rank
  is an empirical result with a stated accuracy threshold.
- The excerpt's one-million-point LHS study is a useful reproduction target,
  not an exact reference certificate. Use independent replicated sampling and
  report uncertainty and series truncation checks. Shared evaluation points
  across times/methods support paired comparisons, but remain independent of
  fitting, direction estimation, and order-selection samples.

## Outstanding specifications

Resolve the exposed-surface/coefficient convention if varying depth, triangular
shape/endpoints, and Case 1's treatment of nonphysical Gaussian tails. Geometry,
independence, and the reproduction time horizon are now sourced from the paper.
The paper supports five-variable steady dependence; any separate four-direction
claim needs its numerical importance threshold. These remaining details block
an exact reproduction, not inclusion of the capstone in the research plan.

## Implementation (2026-10-02)

Module `benchmarks/thermal_fin/` (commit c148132): `TipTemperature` in
`thermal_fin.hpp` is the scalar-templated model above with `J = 100`, the paper's
`delta = 0.00475 m`, `L = 1 m`, and `T_tip(0) = Tinf` exactly. Inputs are
`(k, Cp, rho, hU, Tinf, Tw, b)`; Case 1 and Case 2 laws are in `thermal_fin.py`.
Verified (`test_thermal_fin.py`): `t = 0` and steady limits, monotone tip heating,
`J = 100` against `J = 200` for values (1e-12 K) and order-4 jets (1e-12 relative)
at t = 1-20 s, jets against finite differences, an order-5 Taylor polynomial
against the model at a 2% perturbation, and directional jets against contracted
full jets.

- **Order limits (revised 2026-10-04).** SPARROW builds its product
  tables at compile time, with cost growing in the number of product terms
  `C(2m+P, P)` for `m` jet variables. On the 2026-10-02 build full 7-D jets
  stopped at order 5. After the runtime-table fix (below), order 6 (38760 terms)
  compiles in under a minute at about 3 GB and multiplies in 30 us, so full jets
  now reach order 6 (an order-6 fin jet takes 2.7 ms). Order 7 (116280 terms)
  exhausts memory while building its tables: "virtual memory exhausted" at a
  9.8 GB cap on the 11 GB workstation, even for a minimal program. Lifting that
  limit would need SPARROW to build large tables at run time instead of compile
  time (not pursued). Directional jets reach order 8 at rank <= 3 and order 6 at
  rank 4. The cap on expansion about the mean remains part of the comparison: the
  SROM refines through K when the order cannot grow.
- **Series regrouping.** With `omega^2 = w0 + n` and `tau = t0 + m` (n, m the
  nilpotent parts), each series term is a scalar combination of `n^a m^b`, `a + b <=
  P`. The 100 terms therefore reduce to scalar weights summed in double precision
  and about 3P SPARROW multiplies, instead of an exp and a division per term. The
  algebra is identical; jets agree with the direct form to 1e-14 relative except
  at t = 3 s, where theta ~ 1e-30 and derivatives are cancellation-level (1e-10).
- **Compilation.** Each expensive shape is its own translation unit
  (`generate_shapes.py`) built with SPARROW's runtime-table product path
  (`OTI_BENCHMARK_ARITHMETIC_PATH=1`); the default unrolled path needs more than
  10 GB to compile a single 7-D order-4 shape. Cheap shapes keep the unrolled path.
- **SPARROW finding, fixed on a branch (decided 2026-10-04).** The
  runtime-table accessors (`tables<M,N>::product_term_value` and its siblings in
  `detail/multi_index.hpp`) declared their table as a non-static local
  `constexpr auto values = make_...();`, which GCC rebuilds on every call, so each
  multiply cost time quadratic in the table size (a 7-D order-4 multiply took
  2.2 ms). Branch `fix-runtime-table-accessors` in `cpp_oti_lib` (commit d474c97)
  reads the static members on the host and keeps the local copy only in device
  passes (new `OTI_DEVICE_PASS`). Measured: <7,4> multiply 2226 -> 2.42 us; an
  order-5 fin jet 2.5 s -> 0.9 ms. Results agree bit for bit with SPARROW's naive
  path; all 20 SPARROW host tests and its Kokkos CUDA tests pass. The 2026-10-02
  fin results were computed before the fix; they are unaffected (same arithmetic),
  only slower.
- **Costs reported.** Generated Taylor coefficients and SPARROW product terms per
  jet (the arithmetic work of one multiplication), both including active-subspace
  gradient samples (64 order-1 full jets per time), plus jet wall time.
