The workflow, start to finish
=============================

This tutorial runs the SROM-TSE workflow on a function of two inputs and follows each of its steps in a figure. The
function is a honeycomb pattern, three cosine waves at 120 degrees, with independent normal inputs:

.. math::

   f(\mathbf x)=\frac13\sum_{i=1}^{3}\cos(2\pi\,\mathbf u_i\cdot\mathbf x),\qquad
   \mathbf u_i=\bigl(\cos\tfrac{2\pi i}{3},\ \sin\tfrac{2\pi i}{3}\bigr),\qquad
   X_1, X_2\overset{\mathrm{iid}}{\sim}\mathcal N(0,\,0.2^2).

``SparrowModel("honeycomb")`` computes its TSEs with SPARROW. The workflow calls a model through ``jets(x, order)``,
its TSEs at the points ``x``, and ``values(x)`` for plain runs when the model has it
(:func:`honeycomb_uq.study.run_model`); any Python object with these methods will do.

.. figure:: ../_static/tutorials/workflow/problem.png
   :alt: The honeycomb function on a square around the origin, with dashed circles at one, two and three standard
         deviations of the input distribution.

   The function, with circles at one, two and three standard deviations of the inputs.

Run the example
---------------

.. code-block:: console

   PYTHONPATH=python python examples/tutorial_workflow.py

Download :download:`tutorial_workflow.py <../../examples/tutorial_workflow.py>`. It takes about half a minute and
writes its figures to ``examples/results/workflow/``.

1. Describe the problem
-----------------------

.. literalinclude:: ../../examples/tutorial_workflow.py
   :language: python
   :start-after: # [problem]
   :end-before: # [/problem]
   :dedent: 4

The workflow needs four things: the input distribution, a target error, the highest order of TSE that the derivative
tool gives, and the cost ``c(p)`` of a TSE of each order, counted in runs.

The target ``eps`` is the largest *relative RMS error* to accept from the surrogate :math:`\hat f`, here 1%:

.. math::

   \frac{1}{\sigma_Y}\Bigl(\mathbb E\bigl[(\hat f(\mathbf X)-f(\mathbf X))^2\bigr]\Bigr)^{1/2}
   =\frac{1}{\sigma_Y}\Bigl(\int\bigl(\hat f(\mathbf x)-f(\mathbf x)\bigr)^2 f_{\mathbf X}(\mathbf x)\,
   d\mathbf x\Bigr)^{1/2}\le\varepsilon,

where :math:`f_{\mathbf X}` is the input density and :math:`\sigma_Y` the output's standard deviation. The difference
:math:`\hat f(\mathbf x)-f(\mathbf x)` at one input is the *pointwise error*. The RMS error averages its square over the
input distribution, so each input counts by its density.

The costs decide which order the workflow uses, so time them on your own tool. This test function has no meaningful run
time, so the example uses ``workflow.measured_costs``, costs measured for one hypercomplex automatic differentiation
tool, where a TSE of order 6 in two inputs costs about 1.3 runs.

2. Run the workflow
-------------------

.. literalinclude:: ../../examples/tutorial_workflow.py
   :language: python
   :start-after: # [run]
   :end-before: # [/run]
   :dedent: 4

``drive`` asks for the runs each step needs, makes them with the model, and tells the results back until the
workflow finishes. For a model that runs outside Python, a study kept in a folder does the same with files (see
:doc:`files`). The report records each step:

.. literalinclude:: ../../examples/tutorial_workflow.py
   :language: python
   :start-after: # [report]
   :end-before: # [/report]
   :dedent: 4

.. literalinclude:: ../_static/tutorials/workflow/output.txt
   :language: text
   :lines: 1-6

The rest of this tutorial follows these lines one step at a time.

3. The pilot
------------

The workflow starts with a pilot: the TSE at the input mean, to order ``P``, and plain runs at 15 more anchors spread
over the input distribution. The plain runs test the TSE: from its misses at these anchors, the pilot estimates its
error at each order, :math:`e_p`, relative to the output's standard deviation. If the TSE met the target, the workflow
would stop here (section 7). On this distribution every order misses it, the best by a factor of 17. More in
:ref:`hiw-pilot`.

.. figure:: ../_static/tutorials/workflow/pilot.png
   :alt: Left, the pilot's sixteen anchors on the honeycomb function, one at the mean. Right, the error estimate of
         the TSE at the mean for orders 0 to 6, all above the target.

   \(a) The pilot's anchors. (b) The error estimate of the TSE at the mean, by order.

4. The rule: order and number of cells
--------------------------------------

With :math:`K` cells of order :math:`p`, the error falls roughly like :math:`K^{-(p+1)/d_\mathrm{eff}}`, where
:math:`d_\mathrm{eff}` is an effective number of inputs that the workflow computes from the input distribution (2.2
here; see :ref:`hiw-rate`). Starting from the pilot's single TSE, the rule predicts how many cells each order needs to meet the target,
:math:`K(p)=(e_p/\varepsilon)^{d_\mathrm{eff}/(p+1)}`, and how many runs they cost, :math:`N(p)`. A new anchor costs a
TSE, :math:`c(p)`. The pilot's 15 plain runs are kept, and their anchors only need the derivatives added,
:math:`c(p)-c(0)`, with a derivative tool that can add them to a finished run (the default). The rule takes the order
of least :math:`N(p)`.

.. literalinclude:: ../../examples/tutorial_workflow.py
   :language: python
   :start-after: # [rule]
   :end-before: # [/rule]
   :dedent: 4

.. literalinclude:: ../_static/tutorials/workflow/output.txt
   :language: text
   :lines: 7-8

.. figure:: ../_static/tutorials/workflow/rule.png
   :alt: Bar chart of the predicted runs for orders 0 to 6 on a log scale, with order 3 the smallest.

   The predicted runs of each order.

Low orders need many cells: order 0 would need about 84,000. From order 3 on, the pilot's 16 anchors are about
enough, so the cost is mostly the derivatives added to them, and these grow with the order: order 3 is the cheapest.
:math:`K(3)` is 16.1, just above the pilot's 16, so the first build places 17 cells.

5. The builds
-------------

Each build keeps the anchors before it, with their runs, and places new ones where the inputs fall far from every
existing anchor. Every cell carries the TSE of order 3 at its anchor. A cross-check then
estimates the error: it compares each cell's TSE with the runs at the neighbouring anchors, so it needs no new runs.
If the estimate misses the target, the rule asks for more cells, :math:`K'=K\,(e/\varepsilon)^{d_\mathrm{eff}/(p+1)}`,
and the workflow builds again (:ref:`hiw-checks`).

.. figure:: ../_static/tutorials/workflow/builds.png
   :alt: Four panels of Voronoi cells on the honeycomb function, with 17, 28, 37 and 38 cells; each build's new
         anchors are blue.

   The builds, with each build's new anchors in blue.

The first build adds one anchor to the pilot's 16 and turns their plain runs into TSEs of order 3. The third build
misses the target by a hair, 0.01003, so the fourth adds a single anchor, and its estimate, 0.0083, meets the target.

6. The result
-------------

.. figure:: ../_static/tutorials/workflow/result.png
   :alt: Four panels with circles at one, two and three standard deviations of the inputs. The honeycomb function; the
         surrogate, close to it inside the circles and visibly off far outside them; the pointwise error relative to
         the output's standard deviation on a log scale, with the cell edges, small inside the circles and large all
         around them; the squared error times the input density, near zero except in a few patches outside the circles.

   The function and the surrogate, with circles at one, two and three standard deviations of the inputs. (c) The
   pointwise error relative to the output's standard deviation, with the cell edges. (d) The squared pointwise error
   times the input density, relative to its largest value: where the RMS error comes from.

Each TSE is exact at its anchor, and its error grows towards the cell's edges. The target is on the RMS error, and the
mean square is the integral of panel (d), not of panel (c). The pointwise error can therefore be far larger than the
target where the inputs rarely fall: within three standard deviations it stays below 4% of the output's standard
deviation, and further out it passes 100%. Nine tenths of the mean squared error comes from the 1% of inputs beyond
three standard deviations, most of it from 3.5 to 5 standard deviations out.

Statistics come from the surrogate, which is cheap to evaluate, so they can use millions of samples:

.. literalinclude:: ../../examples/tutorial_workflow.py
   :language: python
   :start-after: # [statistics]
   :end-before: # [/statistics]
   :dedent: 4

.. literalinclude:: ../_static/tutorials/workflow/output.txt
   :language: text
   :lines: 9-11

The mean and variance agree with their exact values to three digits. The true error, computed here on fresh draws of
the function, is close to the estimate. The estimate is not a bound, though: it can fall below the true error, and on
functions that are not smooth it can miss it badly.

.. figure:: ../_static/tutorials/workflow/cdf.png
   :alt: Left, the output CDF of the function and of the surrogate, indistinguishable. Right, their difference on the
         same draws, below 0.002 everywhere.

   The output distribution. (b) The two CDFs on the same draws, so that the difference is the surrogate's error.

On the same draws, the two CDFs differ by at most 0.0015, near :math:`y=0.9`, just below the function's maximum of 1.

7. The early exit
-----------------

With a narrower input distribution, a standard deviation of 0.05, the TSE at the mean alone can be enough:

.. literalinclude:: ../../examples/tutorial_workflow.py
   :language: python
   :start-after: # [early]
   :end-before: # [/early]
   :dedent: 4

.. literalinclude:: ../_static/tutorials/workflow/output.txt
   :language: text
   :lines: 12-13

The pilot accepts the TSE at the mean only when two estimates meet the target: its error at the best order, and the
size of its highest terms. Large highest terms mean the series has not settled, so the next terms may be large too.
With :math:`P=6`, both meet the target: the workflow stops after the pilot and delivers the TSE at the mean,
shifted in each cell to pass through the pilot's runs. With :math:`P=4`, the error estimate is small but the order-4
terms are not, so the workflow builds 16 cells instead. Here the highest order the tool gives decides whether the pilot
can stop.

.. figure:: ../_static/tutorials/workflow/early_exit.png
   :alt: Bar chart of the pilot's two estimates on the narrow distribution, for P = 6 and P = 4, against the target.

   The pilot's two estimates on the narrow distribution.
