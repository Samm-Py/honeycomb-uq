How the workflow fits together
==================================

Input law and discrete SROM
-------------------------------

The joint input law describes the uncertain physical parameters. An input SROM
approximates selected statistics of that law using anchor locations
:math:`a_k` and probabilities :math:`p_k`, with :math:`p_k\geq0` and
:math:`\sum_k p_k=1`. The optimizer fits marginal CDFs, marginal raw moments,
and off-diagonal raw cross-moments.

The smooth CDF used during optimization is a numerical fitting device. Reported
diagnostics also evaluate the actual discrete CDF. The optimized support does
not replace the joint law used for Monte Carlo integration.

The local response approximation
------------------------------------

At anchor :math:`a_k`, a full-derivative cell stores the Taylor
polynomial of its specified total order :math:`p_k`:

.. math::

   T_k(x)=\sum_{|\alpha|\leq p_k} c_{k,\alpha}(x-a_k)^\alpha,
   \qquad c_{k,\alpha}=\frac{D^\alpha f(a_k)}{\alpha!}.

For a directional cell, choose an independent-column matrix :math:`B_k` with
rank :math:`r_k`. Expand :math:`g_k(t)=f(a_k+B_k t)` using all mixed terms, and
evaluate at :math:`t=B_k^+(x-a_k)`. Each cell may have a different rank and order.
A full-rank basis changes coordinates; a reduced basis projects away displacement
and may miss important response variation. The :doc:`tutorials/directional`
example demonstrates both outcomes.

SPARROW computes the coefficients through overloaded model evaluation. This is
one jet evaluation per anchor, whose cost depends on algebra rank and order; it is
not equivalent in cost to one scalar model evaluation.

At a query :math:`x`, the C++ core selects

.. math::

   k(x)=\operatorname*{arg\,min}_k\|x-a_k\|_2^2,
   \qquad \widehat f(x)=T_{k(x)}(x).

Distances use physical coordinates. Ties select the lowest original anchor
index. No explicit Voronoi mesh is constructed. Distinct zero-weight anchors
remain available for lookup and receive jets. Neighboring Taylor polynomials
need not agree at cell boundaries.

Three different orders and budgets
--------------------------------------

Do not confuse these choices:

* ``moment_orders`` in the input optimizer selects which input statistics to fit.
* ``order`` in surrogate construction selects the Taylor polynomial degree.
* ``orders`` in ``moments`` selects which output raw moments to estimate.

Likewise, optimizer iterations/evaluations, derivative-model evaluations, and
surrogate integration samples are different costs. The tutorials report them
separately. Input optimization does not call the response model.

Moments and cell probabilities
----------------------------------

For fresh joint-law samples :math:`X_j`, output moments are estimated by

.. math::

   \widehat\mu_r=\frac1N\sum_{j=1}^N\widehat f(X_j)^r.

Grouping the summands by cell gives the same result. Empirical cell masses are
:math:`N_k/N`; they are not generally equal to fitted SROM weights :math:`p_k`.
Do not multiply these sample values by either the density or the SROM weights.

``moments`` also computes variance with a centered streaming accumulator. Its
``mean_standard_error`` describes IID integration uncertainty for the surrogate
mean. It does not include approximation error in :math:`\widehat f`.

What the diagnostics establish
----------------------------------

An optimizer status of ``converged`` concerns its numerical fitting problem,
not global optimality or output accuracy. A budget-limited solve returns the
best feasible result with an explicit nonconverged status.

Use independent original-model values to assess surrogate error. The polynomial
tutorial has exact reconstruction and therefore isolates integration noise;
the Ishigami tutorial deliberately retains a configuration with substantial
Taylor extrapolation error. Higher order need not improve a general problem.

Current limits
------------------

The bundled SPARROW provider has explicitly compiled shapes; see
:doc:`api/surrogate` for full/directional rank and order limits. Supplied jets and
separately compiled C++ adapters can use additional shapes. Bases and cell orders
can be supplied explicitly; local input-covariance direction selection is also
available, as are automatic order selection (:doc:`api/orders`), output CDFs and
quantiles (:doc:`api/output`), validation against the original model
(:doc:`api/validation`), Sobol indices, and Shapley effects
(:doc:`api/sensitivity`). Consult
:doc:`IMPLEMENTATION_STATUS` before using interfaces shown only in the research
planning documents.
