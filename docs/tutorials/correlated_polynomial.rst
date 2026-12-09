Correlated inputs and your first surrogate
==============================================

This tutorial builds a complete surrogate for

.. math::

   f(x_1,x_2)=1+x_1+2x_2+x_1^2+x_1x_2+2x_2^2.

Because this is quadratic, a complete second-order Taylor expansion about any
anchor reconstructs the function exactly in exact arithmetic. This lets us
check the full workflow without confounding Taylor truncation and integration
error.

Run the example
-------------------

.. code-block:: console

   PYTHONPATH=python python examples/tutorial_polynomial.py

The complete program is :download:`tutorial_polynomial.py <../../examples/tutorial_polynomial.py>`.
It uses eight derivative-model evaluations, 20,000 independent original-model
values for validation, and 100,000 surrogate samples for moments. Change the
last two budgets with ``--validation-samples`` and ``--n-samples``.

1. Specify the joint input law
----------------------------------

.. literalinclude:: ../../examples/tutorial_polynomial.py
   :language: python
   :start-after: # [distribution]
   :end-before: # [/distribution]
   :dedent: 4

The off-diagonal covariance introduces dependence. Sampling uses this full
covariance; it does not independently sample the two marginal normals. The
covariance is also not a distance metric: nearest-anchor lookup remains
Euclidean in the original coordinates.

2. Optimize anchors and construct the jets
----------------------------------------------

.. literalinclude:: ../../examples/tutorial_polynomial.py
   :language: python
   :start-after: # [construction]
   :end-before: # [/construction]
   :dedent: 4

The example uses fixed work limits and ``max_seconds=None`` to make repeated
runs more comparable. Interactive applications can set an explicit
``max_seconds=5.0`` budget. Always inspect the optimizer's status; a feasible
budget-limited fit is still distinguishable from a converged solve.

``SparrowModel("polynomial")`` is the compiled scalar-templated model for the
equation above. SPARROW supplies all pure and mixed coefficients through order
two. See :doc:`../MODEL_INTEGRATION` when introducing your own model.

3. Check predictions independently
--------------------------------------

.. literalinclude:: ../../examples/tutorial_polynomial.py
   :language: python
   :start-after: # [validation]
   :end-before: # [/validation]
   :dedent: 4

``model_values`` is an ordinary NumPy evaluation of the stated polynomial.
The validation stream is separate from the optimizer's stream. Agreement should
be at floating-point precision, including the mixed term. This would not be an
appropriate exactness assertion for a general nonlinear response.

4. Estimate and check the moments
-------------------------------------

.. literalinclude:: ../../examples/tutorial_polynomial.py
   :language: python
   :start-after: # [moments]
   :end-before: # [/moments]
   :dedent: 4

For :math:`f(X)=1+\ell^T X+X^T A X` and Gaussian :math:`X` with mean
:math:`\mu` and covariance :math:`\Sigma`, direct Gaussian moment identities give

.. math::

   \mathbb E[f]=1+\ell^T\mu+\operatorname{tr}(A\Sigma)+\mu^TA\mu,

.. math::

   \operatorname{Var}(f)=2\operatorname{tr}(A\Sigma A\Sigma)
   +(\ell+2A\mu)^T\Sigma(\ell+2A\mu).

Here the exact mean is **3.56** and variance is **14.69**. The sampled estimates
will differ even though the polynomial is reconstructed exactly. The reported
standard error applies to the mean, not to the variance or to surrogate error.
Increase ``--n-samples`` or use independent repetitions to examine integration
uncertainty. Record seed and batch size when reproducing a run.

Generated example output
----------------------------

.. literalinclude:: ../_static/tutorials/polynomial/output.txt
   :language: text

.. figure:: ../_static/tutorials/polynomial/polynomial.svg
   :alt: Correlated Gaussian samples and optimized anchors, beside matching original and surrogate polynomial values.

   The left panel shows the joint input geometry. The right compares 1,000
   independent values from the validation sample with their predictions.

The :download:`JSON summary <../_static/tutorials/polynomial/summary.json>` records
sample budgets and estimates. The :download:`generation manifest <../_static/tutorials/manifest.json>`
records source hashes and software versions. These are snapshots from the
included program, not universal expected optimizer results.

Next, try :doc:`ishigami`, where the same workflow has real approximation error.
