Ishigami: comparing Taylor orders
=====================================

The Ishigami function is

.. math::

   f(x)=\sin x_1+7\sin^2x_2+0.1x_3^4\sin x_1,
   \qquad X_i\overset{\mathrm{iid}}{\sim}\mathcal U(-\pi,\pi).

Unlike the previous polynomial, this response is not exactly represented by a
finite Taylor order. We compare orders two, four, and six using identical
anchors and validation samples.

Run the example
-------------------

.. code-block:: console

   PYTHONPATH=python python examples/tutorial_ishigami.py

Download :download:`tutorial_ishigami.py <../../examples/tutorial_ishigami.py>`.
The example performs 32 jet evaluations per order. It evaluates 20,000 original
model values once and reuses them across orders, and integrates 100,000 surrogate
samples per order. These costs are separate from input optimization.

1. Fit the input SROM once
------------------------------

.. literalinclude:: ../../examples/tutorial_ishigami.py
   :language: python
   :start-after: # [input_fit]
   :end-before: # [/input_fit]
   :dedent: 4

The recorded run reaches the optimizer's iteration budget. Its best feasible
fit is returned and remains labeled ``iteration_budget_exhausted``. A smaller
input-fitting objective does not establish response accuracy, regardless of
whether the solver converges.

2. Establish independent reference values
---------------------------------------------

.. literalinclude:: ../../examples/tutorial_ishigami.py
   :language: python
   :start-after: # [references]
   :end-before: # [/references]
   :dedent: 4

The analytic mean is **3.5**, and the variance is approximately **13.844588**.
See the `OpenTURNS Ishigami reference
<https://openturns.github.io/openturns/latest/usecases/use_case_ishigami.html>`_
for the analytic decomposition. ``model_values`` in the program evaluates the
equation directly with NumPy.

3. Change order while preserving the comparison
---------------------------------------------------

.. literalinclude:: ../../examples/tutorial_ishigami.py
   :language: python
   :start-after: # [comparison]
   :end-before: # [/comparison]
   :dedent: 4

The input fit and validation points are shared. Reusing the moment seed and
batch size gives the same integration points at each order, enabling paired
comparisons. The displayed mean error still combines surrogate and integration
error. ``paired_mean_bias`` instead averages predicted-minus-original values
on the independent validation sample.

There are :math:`\binom{3+p}{p}` coefficients per anchor: 10, 35, and 84 for
the three orders. Coefficient counts alone do not determine total runtime.

Interpret the result
------------------------

.. literalinclude:: ../_static/tutorials/ishigami/output.txt
   :language: text

.. figure:: ../_static/tutorials/ishigami/ishigami.png
   :alt: Validation errors for Taylor orders two, four, and six, and a scatter showing errors in the order-six surrogate.

   This 32-anchor configuration retains substantial errors even at order six.
   All validation points are shown in the right panel, including large errors.

Some cells require evaluating a Taylor polynomial far from its anchor. The
input optimizer does not use response information, and its fitted statistics
do not guarantee good joint coverage. Higher order helps this particular run
but is not guaranteed to improve every sample or problem. A small mean error
can also coexist with large pointwise and variance errors.

The library's correctness tests independently verify all Ishigami coefficients
through order six. That separates coefficient-construction correctness from
the accuracy of using those local polynomials throughout their assigned cells.

``sampled_max_absolute_error`` is a maximum over the validation sample, not a
bound over the entire input domain. ``mean_standard_error`` is not an error bar
for the discrepancy between the surrogate and the physical model.

Download the :download:`JSON summary <../_static/tutorials/ishigami/summary.json>`
and :download:`generation manifest <../_static/tutorials/manifest.json>` to inspect
the configuration. Local order selection and response-driven anchor refinement
are not applied in this example; consult :doc:`../IMPLEMENTATION_STATUS` for
their implementation status.

For a broader timing/configuration report, the original ``examples/baseline.py``
driver remains available. The tutorials focus on the steps and interpretation.
