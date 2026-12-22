Many inputs
===========

The first four tutorials have two inputs. This one lifts Tutorial 1's honeycomb function into 20 inputs:

.. math::

   f(\mathbf x)=h(\mathbf w_1^T\mathbf x,\ \mathbf w_2^T\mathbf x)+0.003\,\lVert\mathbf x\rVert^2,
   \qquad \mathbf x\in\mathbb R^{20},

where :math:`h` is Tutorial 1's function and :math:`\mathbf w_1, \mathbf w_2` are two orthonormal directions that
involve every input, an equal weighting and a linear ramp:

.. literalinclude:: ../../examples/tutorial_many_inputs.py
   :language: python
   :start-after: # [basis]
   :end-before: # [/basis]
   :dedent: 4

The response varies mostly along the plane of these two directions; the small bowl adds a little variation along
every other direction. ``SparrowModel("honeycomb_ridge")`` computes its TSEs with SPARROW. The tutorial runs the
workflow on it under two input distributions, one for each way of reducing the inputs.

Run the example
---------------

.. code-block:: console

   PYTHONPATH=python python examples/tutorial_many_inputs.py

Download :download:`tutorial_many_inputs.py <../../examples/tutorial_many_inputs.py>`. It takes about three minutes
and writes its figures to ``examples/results/many_inputs/``.

1. Why many inputs are hard
---------------------------

With many inputs, cells shrink slowly. With :math:`K` anchors placed over the input distribution, the mean squared
distance from an input to its anchor, relative to its distance to the mean, falls like
:math:`K^{-2/d_\mathrm{eff}}`, where :math:`d_\mathrm{eff}` is the effective dimension (see :ref:`hiw-rate`).
``anchor_budget`` measures it at 4 to 64 cells, without running the model:

.. literalinclude:: ../../examples/tutorial_many_inputs.py
   :language: python
   :start-after: # [budget]
   :end-before: # [/budget]
   :dedent: 4

.. literalinclude:: ../_static/tutorials/many_inputs/output.txt
   :language: text
   :lines: 1-2

With two inputs, as in Tutorial 1, five cells give a TSE of order 3 a tenfold gain over the TSE at the mean. With 20
independent inputs, :math:`d_\mathrm{eff}` is about 24 and the cells barely shrink: the same gain needs about two
million cells.

Raising the order does not rescue this. From the same rate, the cells a :math:`G`-fold gain needs grow roughly like

.. math::

   K\approx G^{\,d_\mathrm{eff}/(p+1)}:

the dimension multiplies the exponent, and the order divides it. A higher order needs fewer cells, but each TSE has
more coefficients, and in many inputs far more: in 20 inputs, order 3 has 1,771 and order 6 has 230,230. The same fit
gives the cells at orders 0 to 8, and with them the coefficients over all cells:

.. literalinclude:: ../../examples/tutorial_many_inputs.py
   :language: python
   :start-after: # [orders]
   :end-before: # [/orders]
   :dedent: 4

.. literalinclude:: ../_static/tutorials/many_inputs/output.txt
   :language: text
   :lines: 3

.. figure:: ../_static/tutorials/many_inputs/budget.png
   :alt: Left, the mean squared distance to the anchor against the number of cells, on log scales: a steep line for
         two inputs and a nearly flat one for twenty. Right, the coefficients over all cells against the order,
         each curve relative to its own fewest: both fall and rise again, with the fewest at order 2 for two inputs
         and at order 5 for twenty.

   For 2 and 20 independent normal inputs. Panel (b) uses the fits of panel (a), extrapolated past 64 cells, and
   divides each curve by its fewest count.

Both totals fall and then rise again: past some order, each TSE grows faster than the number of cells falls. With two
inputs the fewest is a few dozen coefficients, at order 2; with 20 it is about a billion, at order 5.

The way out is a directional TSE: each cell expands the model along a few directions only, so its cost depends on
the number of directions :math:`r`, not on the number of inputs (see :ref:`hiw-directions`). This works when the
input distribution varies along few directions (section 2) or when the response does (section 3).

2. The inputs vary along few directions
---------------------------------------

The function stays the same; only the input distribution changes. In section 1 the 20 inputs were independent, so
they spread equally in every direction. Values of one quantity measured at many points, such as a temperature or a
load along a beam, are not independent: neighbouring values move together, so most of the spread lies along a few
combinations of the inputs. Here the 20 inputs are a smooth Gaussian field at 20 equally spaced points of
:math:`[0, 1]`, with correlation length 0.5. The field is scaled so that :math:`u=\mathbf w_1^T\mathbf x` has standard
deviation 0.2, as in section 1 and Tutorial 1:

.. literalinclude:: ../../examples/tutorial_many_inputs.py
   :language: python
   :start-after: # [covariance]
   :end-before: # [/covariance]
   :dedent: 4

.. literalinclude:: ../../examples/tutorial_many_inputs.py
   :language: python
   :start-after: # [field]
   :end-before: # [/field]
   :dedent: 4

.. literalinclude:: ../_static/tutorials/many_inputs/output.txt
   :language: text
   :lines: 4

.. figure:: ../_static/tutorials/many_inputs/field.png
   :alt: Left, five draws of the 20 inputs, smooth curves over the input index. Right, the share of the inputs'
         variance along each principal direction, falling by about a factor of ten per direction.

   \(a) Five draws of the field. (b) The share of the inputs' variance along each principal direction.

Three directions hold 99.7% of the inputs' variance, and the effective dimension falls to about 3. With ``rank``
set in :func:`honeycomb_uq.problem`, each cell's TSE runs along the ``rank`` directions in which the input
distribution varies most inside that cell (a local principal component analysis). The workflow also measures the
reduction floor, the error that the discarded directions leave, from TSEs along a few of them at its first anchors
(see :ref:`hiw-reduction`). The script tries rank 2, then rank 3:

.. literalinclude:: ../../examples/tutorial_many_inputs.py
   :language: python
   :start-after: # [rank]
   :end-before: # [/rank]
   :dedent: 4

.. literalinclude:: ../_static/tutorials/many_inputs/output.txt
   :language: text
   :lines: 5-7

Rank 2 keeps 96.6% of the inputs' variance, yet its floor is 3.8%, nearly four times the target. No number of cells
can remove it, so the workflow reports it after its first step, 19 runs. The floor depends on how the response varies along
the discarded directions, not on how much of the inputs' variance they hold. Rank 3 brings the floor down to 0.65%,
and the workflow accepts 16 cells of order 4 in 26 runs, with an estimated error of 0.74%. The true
error (the :ref:`relative RMS error <hiw-error>`), from 200,000 fresh runs, is 0.76%.

3. The response varies along few directions
-------------------------------------------

The response, too, can vary along few directions while the inputs vary along all of them. Back to 20 independent
inputs: the function varies almost only along the plane of :math:`\mathbf w_1` and :math:`\mathbf w_2`, which no
analysis of the inputs can find. With supplied directions :math:`B`, every anchor lies on the plane through the
mean spanned by :math:`B`, and each cell's TSE runs along :math:`B`.

.. figure:: ../_static/tutorials/many_inputs/prisms.png
   :alt: A honeycomb of seven hexagonal cells on a plane, with an anchor at the centre of each, and the cells' prisms
         drawn as wireframe columns through the plane. A point below the plane and its projection onto the plane lie
         in the same prism.

   Cells along supplied directions, for three inputs and two directions: the anchors lie on the plane, and their
   cells extend unchanged along the discarded direction. A point :math:`x` and its projection :math:`Px` lie in the
   same cell.

Since every anchor lies on the plane, the squared distance from a point :math:`x` to an anchor splits into two
parts: the distance from :math:`x` to the plane, the same for every anchor, and the distance from its projection
:math:`Px` to the anchor. The nearest anchor of :math:`x` is therefore the nearest anchor of :math:`Px`. Each cell
is a cell of the plane, extended unchanged along the discarded directions: a prism. With two directions, the cells
in the plane approach regular hexagons as their number grows, and the prisms stack into a honeycomb. That picture,
hexagons extending out through the page, gave the library its name.

The directions can come from the physics, from an earlier study, or from the response itself. ``ActiveSubspace``
finds the directions along which the response changes most: the leading eigenvectors of the average outer product
of its gradient, from TSEs of order 1 at 200 random draws.

.. literalinclude:: ../../examples/tutorial_many_inputs.py
   :language: python
   :start-after: # [active]
   :end-before: # [/active]
   :dedent: 4

.. literalinclude:: ../_static/tutorials/many_inputs/output.txt
   :language: text
   :lines: 8-9

Two eigenvalues stand out by six orders of magnitude, and the plane they span lies within 0.01 degrees of the true
one. Passing the selection as ``directions`` in :func:`honeycomb_uq.problem` runs the workflow along them:

.. literalinclude:: ../../examples/tutorial_many_inputs.py
   :language: python
   :start-after: # [supplied]
   :end-before: # [/supplied]
   :dedent: 4

.. literalinclude:: ../_static/tutorials/many_inputs/output.txt
   :language: text
   :lines: 10-11

The workflow accepts 44 cells of order 3 in 52 runs, with an estimated error of 0.96% and a reduction floor of
0.57%. In the
plane, the cells look like Tutorial 1's: the same function, now one plane of a 20-input space. The cap and the clamp
act in the plane too. The true error is 1.29%, over the target; section 4 explains why.

.. figure:: ../_static/tutorials/many_inputs/active.png
   :alt: Left, twenty bars on a log scale: two near one half, eighteen near one in ten million. Right, the honeycomb
         function on the plane with the 44 cells and their anchors.

   \(a) Each direction's share of the average outer product of the gradient. (b) The 44 cells in the plane, on the
   function.

4. Limits
---------

**The estimates are not bounds** (see :ref:`hiw-limits`). In section 3 the true error, 1.29%, exceeds both the
estimate, 0.96%, and the target. The script repeats the run with seeds 1 to 4:

.. literalinclude:: ../../examples/tutorial_many_inputs.py
   :language: python
   :start-after: # [seeds]
   :end-before: # [/seeds]
   :dedent: 4

.. literalinclude:: ../_static/tutorials/many_inputs/output.txt
   :language: text
   :lines: 12

The estimates stay between 0.93% and 0.97%, while the true errors range from 0.89% to 1.30%: over the target in four
of the five runs. The cross-check estimates each cell's error from runs at its neighbouring anchors. How much of the
error those runs reveal depends on how the anchor pattern sits against the function's hexagons, and here they miss
part of it. When the requirement is strict, check the surrogate against fresh runs (``SROM.validate``).

**The floor stays.** Anchors on the plane give the response with the discarded directions frozen at the plane,
:math:`f(Px)`, so no number of cells or order removes the floor. Here it is 0.57%, while ``ActiveSubspace``'s own
bound predicts 0.26%. The bound covers the best function of the plane's coordinates, which would also average the
bowl over the discarded directions; anchors on the plane freeze them instead. The workflow measures the floor that
applies.

**Directions have a cost.** ``ActiveSubspace`` took 200 TSEs of order 1, more than the workflow's own runs. Directions
from the physics or from an earlier study come free.

**Supplied directions take any input distribution, but their cap is exact only for Gaussian inputs.** Their anchors and
their cap lie in the plane, so the workflow needs the distribution of the plane's coordinates. For Gaussian inputs that
distribution is Gaussian, so the cap's radius is exact. For other unbounded inputs, such as lognormal ones, the workflow
estimates the radius from draws of the inputs projected onto the plane; bounded inputs, empirical ones included, need no
cap. When the inputs' spreads differ, a basis written down by hand needs ``directions_kind``: ``"gradient"`` if the
response depends on its combinations, ``"plane"`` if it spans the plane the anchors lie on, as an ``ActiveSubspace``
selection does. Reduced cells (``rank``) keep their anchors in the full space. Both choose the number of directions by
hand; the floor shows when it is too small, as for rank 2 in section 2.

Download the :download:`numeric summary <../_static/tutorials/many_inputs/summary.json>` or the
:download:`complete program <../../examples/tutorial_many_inputs.py>`.
