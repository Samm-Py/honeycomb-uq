Inside the surrogate
====================

In :doc:`workflow`, the workflow chose the order of the TSEs and the number of cells. This tutorial makes those choices
by hand, on the same function and inputs, to show what each part of the surrogate does. The function is cheap, so
every surrogate here is checked against the function's true values, which the workflow never sees.

Run the example
---------------

.. code-block:: console

   PYTHONPATH=python python examples/tutorial_surrogate.py

Download :download:`tutorial_surrogate.py <../../examples/tutorial_surrogate.py>`. It takes about a minute and writes
its figures to ``examples/results/surrogate/``.

1. Anchors and cells
--------------------

.. literalinclude:: ../../examples/tutorial_surrogate.py
   :language: python
   :start-after: # [anchors]
   :end-before: # [/anchors]
   :dedent: 4

.. literalinclude:: ../_static/tutorials/surrogate/output.txt
   :language: text
   :lines: 1-2

The anchors quantize the input distribution (:ref:`hiw-anchors`): one sits at the mean, and the others form two rings,
at about one and two standard deviations. Each input belongs to the cell of its nearest anchor, and ``probabilities`` holds each
cell's probability under the inputs. Cells near the mean are small and likely; cells in the tails are large and
unlikely. The power 4 spreads the anchors further out than the power 2 of k-means, towards the inputs where a TSE of
order 3 errs most.

.. figure:: ../_static/tutorials/surrogate/anchors.png
   :alt: Sixteen anchors and their Voronoi cells on the honeycomb function, one anchor at the mean, with dashed
         circles at one, two and three standard deviations.

   The 16 anchors and their cells, with circles at one, two and three standard deviations.

2. A TSE in each cell
---------------------

.. literalinclude:: ../../examples/tutorial_surrogate.py
   :language: python
   :start-after: # [cells]
   :end-before: # [/cells]
   :dedent: 4

.. literalinclude:: ../_static/tutorials/surrogate/output.txt
   :language: text
   :lines: 3-4

``SROM.build`` asks the model for the TSE at each anchor, here from SPARROW, and the surrogate's value at an input is
its cell's TSE (:ref:`hiw-surrogate`). Order 0 is a constant in each cell, the model's value at the anchor. Order 3
follows the function inside each cell: on the same 16 cells, it lowers the :ref:`RMS error <hiw-error>` from 0.50 to
0.03 of the output's standard deviation. Beyond the outer anchors, a TSE drifts away from the function, but few inputs fall there.

.. figure:: ../_static/tutorials/surrogate/orders.png
   :alt: The surrogate on the same sixteen cells: at order 0 a flat value in each cell, at order 3 close to the
         honeycomb function.

   The surrogate on the same 16 cells, at orders 0 and 3.

3. Order or cells
-----------------

.. literalinclude:: ../../examples/tutorial_surrogate.py
   :language: python
   :start-after: # [trade]
   :end-before: # [/trade]
   :dedent: 4

.. literalinclude:: ../_static/tutorials/surrogate/output.txt
   :language: text
   :lines: 5-11

``SROM.fit`` places the anchors and builds the TSEs in one call. A TSE of order :math:`p` costs :math:`c(p)` runs,
with the costs of Tutorial 1, so :math:`K` cells cost :math:`K\,c(p)` runs.

.. figure:: ../_static/tutorials/surrogate/trade.png
   :alt: The true error against runs on log axes, one line per order from 0 to 6, each at 8, 16, 32, 64 and 128
         cells, with the target as a dashed line.

   The true RMS error against runs, for each order at 8, 16, 32, 64 and 128 cells.

Low orders need many cells: orders 0 and 1 miss the target even with 128. A higher order costs a little more per
cell and needs far fewer cells. Here the cap is lifted (``"cap": None``), so that the error keeps falling. By default
the anchors stay inside a cap that leaves one input in 10,000 outside, and the surrogate is clamped beyond it
(:ref:`hiw-anchors`). Whether the clamp helps depends on how well the TSEs extrapolate beyond the cap: here the high
orders extrapolate well, and the clamp would set a floor that they reach well below the target.

Knowing the true error, order 6 meets the target on 8 cells, in 10.5 runs, and order 4 on 16 cells, in 18.6. The
workflow in Tutorial 1 spent 42 runs, for two reasons. It cannot see the true error, so it spends 16 runs on the
pilot to estimate it. And it predicts each order's cells from the pilot's single TSE: it expected orders 3 to 6 to
need about the pilot's 16 anchors, took order 3 as the cheapest, and its builds found that order 3 needed 38 cells.

4. Statistics from the surrogate
--------------------------------

.. literalinclude:: ../../examples/tutorial_surrogate.py
   :language: python
   :start-after: # [statistics]
   :end-before: # [/statistics]
   :dedent: 4

.. literalinclude:: ../_static/tutorials/surrogate/output.txt
   :language: text
   :lines: 12-16

The surrogate is cheap to evaluate, so its statistics can use millions of draws without calling the model. The
order-3 surrogate on 16 cells, with an error of 3%, gives the mean and the variance within 0.5% of their exact values,
and quantiles and Sobol indices close to the function's, which come here from draws of the function itself. Each
input explains about half the variance alone, and their interaction the remaining 4%.

5. The classical SROM
---------------------

A classical stochastic reduced order model (SROM) uses no derivatives. It fits anchors and probabilities to the
inputs' statistics, runs the model once at each anchor, and treats the output as taking each run's value with its
anchor's probability:

.. literalinclude:: ../../examples/tutorial_surrogate.py
   :language: python
   :start-after: # [classical]
   :end-before: # [/classical]
   :dedent: 4

.. literalinclude:: ../_static/tutorials/surrogate/output.txt
   :language: text
   :lines: 17

Its variance is 7% too large, and its output distribution is a staircase, one step per run:

.. literalinclude:: ../../examples/tutorial_surrogate.py
   :language: python
   :start-after: # [cdf]
   :end-before: # [/cdf]
   :dedent: 4

.. literalinclude:: ../_static/tutorials/surrogate/output.txt
   :language: text
   :lines: 18

.. figure:: ../_static/tutorials/surrogate/classical.png
   :alt: Left, the output CDF of the function, of the classical SROM, a staircase, and of SROM-TSE, on top of the
         function's. Right, their differences from the function's CDF.

   The output CDFs of the classical SROM and of SROM-TSE on 16 anchors.

With TSEs of order 3 on the same number of anchors, 17.7 runs, the CDF stays within 0.004 of the function's; the
classical SROM's misses it by up to 0.17. The derivatives carry the model's shape into each cell, where the classical
SROM has a single value. To build TSEs on the classical SROM's anchors, pass ``anchors="srom"`` to ``SROM.fit``; the
surrogate's statistics then come from draws of the inputs, as for any surrogate, and do not use the optimizer's
probabilities.

Where next
----------

- :doc:`../how_it_works`: the anchors, the rate and the checks, explained.
- :doc:`../api/surrogate`: every option of ``SROM.build`` and ``SROM.fit``.
