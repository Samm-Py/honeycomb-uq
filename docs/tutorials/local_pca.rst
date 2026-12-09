Choosing directions from local input covariance
===================================================

This tutorial estimates a basis from each cell's input samples, then uses the
same bases for two different responses. It demonstrates why retaining nearly all
input variance can still give a poor response surrogate.

Run the complete example:

.. code-block:: console

   PYTHONPATH=python python examples/tutorial_local_pca.py

Use ``--no-plot`` to omit Matplotlib. ``--n-samples`` controls final integration;
``--validation-samples`` controls independent original-model checks. Geometry has
its own explicit budget in the script. Results go to
``examples/results/tutorial_local_pca/`` unless ``--output-dir`` is supplied.

Sample the joint law and select cell bases
----------------------------------------------

The input is a rotated three-dimensional Gaussian with principal variances
:math:`1, 0.04, 0.0004`. The rotation makes its physical components dependent.
Eight candidate locations are drawn jointly and their SROM probabilities are
optimized with the locations held fixed. This isolates geometry selection from
location optimization; both input-SROM construction paths remain supported.

.. literalinclude:: ../../examples/tutorial_local_pca.py
   :language: python
   :start-after: # [geometry]
   :end-before: # [/geometry]
   :dedent: 4

The selector draws a separate geometry sample, assigns it to cells, and computes
covariance centered at each cell's sample mean. This example uses
``metric="physical"``. Its three inputs share units, and their rotated anisotropy
is exactly what PCA should exploit. The default standardized metric divides each
input by its own standard deviation, which suits inputs in different units but
would distort this geometry. With it, the reduced surrogate of the ordinary
response was about 25 times less accurate here.
The basis rank can differ by cell. The basis does not move the Taylor anchor or
change its region. Selection makes no response-model calls.

You can also pass ``directions=selector`` directly to ``SROM.build`` or
``SROM.fit``. Selecting first makes the geometry diagnostics available before
jet generation and lets several response models reuse exactly the same bases.

Use the same bases for different responses
----------------------------------------------

The first response, :math:`f_1(x)=\|x\|_2^2`, has equal quadratic curvature in
every physical direction. Its variation is dominated by the input directions
with large spread. The second response amplifies the direction :math:`w_3`
with the smallest input variance:

.. math::

   f_2(x)=\frac{(w_3^T x)^2}{0.0004}.

Under this input law, :math:`\mathbb E[f_2]=1` and
:math:`\operatorname{Var}(f_2)=2`. Discarding :math:`w_3` can therefore lose
substantial response variation despite retaining over 99% of the input variance.

.. literalinclude:: ../../examples/tutorial_local_pca.py
   :language: python
   :start-after: # [responses]
   :end-before: # [/responses]
   :dedent: 4

``quadratic`` uses SPARROW. The sensitive response uses the example's external
analytic ``QuadraticForm`` provider to demonstrate the same normalized-jet
contract. It supplies full and mixed directional coefficients analytically;
it does not use numerical differentiation. Each build has an eight-anchor
provider-evaluation budget.

Validate independently
--------------------------

Full quadratic surrogates reproduce both responses to numerical precision.
The PCA-reduced surrogates need not. This example uses independent samples with
seed 102 to measure RMSE, normalized by each response's exact standard deviation.
That normalization makes the two responses easier to compare.

.. literalinclude:: ../../examples/tutorial_local_pca.py
   :language: python
   :start-after: # [validation]
   :end-before: # [/validation]
   :dedent: 4

Final moments use seed 103, separate from anchor candidates (11) and geometry
(701). Monte Carlo noise remains even for the exact full surrogate. The mean
standard error concerns integration uncertainty and does not cover projection
error in the reduced surrogate.

.. literalinclude:: ../_static/tutorials/local_pca/output.txt
   :language: text

.. image:: ../_static/tutorials/local_pca/local_pca.svg
   :alt: Each cell retains at least 99 percent of input variance, while the reduced surrogate error depends strongly on the response.

These are observations for the recorded tutorial configuration, not a universal
PCA guarantee or a repeated-seed paper benchmark. The selector cannot discover
response sensitivity from input samples alone. Combining input- and
response-informed directions remains a separate investigation.

Inspect decisions and handle unresolved cells
-------------------------------------------------

``selected.diagnostics['cells']`` reports each cell's occupancy, eigenvalue rank,
retained fraction, cap/fallback status, and discarded cell-mean offset relative
to its anchor. The last quantity matters because covariance is centered at the
cell mean while the Taylor expansion is centered at the anchor.

Sparse or unresolved cells receive more geometry samples within the configured
budget. Tied eigenvalue groups are retained together when allowed by the rank
cap. Remaining unresolved cells raise ``DirectionSelectionError`` unless an
explicit fallback basis is supplied. There is no automatic full-rank fallback.
An intentionally low ``max_directions`` can instead produce ``rank_capped`` cells
when the cutoff itself is unambiguous; their target failures are reported.

See :doc:`../api/directions` for exact thresholds, fallback syntax, memory bounds,
and failure diagnostics. A variance target is a rule for input geometry, not an
output-error tolerance. Higher Taylor order alone cannot recover a missing
response direction.

Download the :download:`numeric summary <../_static/tutorials/local_pca/summary.json>`
or the :download:`complete program <../../examples/tutorial_local_pca.py>`.
