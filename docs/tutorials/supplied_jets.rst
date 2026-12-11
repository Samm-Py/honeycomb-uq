Supplying jets and reusing prediction buffers
=================================================

This tutorial constructs a surrogate from normalized Taylor coefficients,
without a derivative-model call. It also demonstrates the low-allocation
prediction interface.

.. code-block:: console

   PYTHONPATH=python python examples/tutorial_supplied_jets.py

Download :download:`tutorial_supplied_jets.py <../../examples/tutorial_supplied_jets.py>`.

Supply a complete polynomial
--------------------------------

.. literalinclude:: ../../examples/tutorial_supplied_jets.py
   :language: python
   :start-after: # [coefficients]
   :end-before: # [/coefficients]
   :dedent: 4

At order two in two variables, the multi-indices are
``(0,0), (1,0), (0,1), (2,0), (1,1), (0,2)``. Each stored coefficient is
:math:`D^\alpha f/\alpha!`. For this example, the two pure second derivatives
are 2 and 4, so their coefficients are 1 and 2. The mixed derivative is 1 and
its coefficient is also 1.

The example uses a single anchor at the origin. It is an explicitly supplied
SROM, not an optimized input distribution. No input law is attached, so
``moments`` would require constructing a surrogate with an explicit
``distribution=...``. Prediction alone does not need a probability law.

Reuse output and scratch storage
------------------------------------

.. literalinclude:: ../../examples/tutorial_supplied_jets.py
   :language: python
   :start-after: # [buffers]
   :end-before: # [/buffers]
   :dedent: 4

Buffers must be native, aligned, contiguous arrays with the documented dtypes.
They must not overlap. Allocate a separate scratch array for each concurrent
caller. The C++ evaluation loop performs no per-query allocation; Python-side
validation and per-call overhead still exist.

``cell_ids`` identifies the chosen anchor. ``squared_distances`` reports physical
Euclidean distances squared. Neither fitted probabilities nor derivative order
affects the nearest-anchor decision.

Expected output
-------------------

.. literalinclude:: ../_static/tutorials/supplied_jets/output.txt
   :language: text

Quick coefficient-layout check
----------------------------------

This small example is also executed by the documentation's doctest builder:

.. doctest::

   >>> hc.multi_indices(2, 2).tolist()
   [[0, 0], [1, 0], [0, 1], [2, 0], [1, 1], [0, 2]]
   >>> support = hc.InputSROM([[0.0]], [1.0])
   >>> constant = hc.SROM.from_jets(support, [[3.0]], order=0)
   >>> constant.predict([[0.0], [2.0]]).tolist()
   [3.0, 3.0]

See :doc:`../MODEL_INTEGRATION` for generating compatible jets from a custom
C++ model or a separate derivative provider.
