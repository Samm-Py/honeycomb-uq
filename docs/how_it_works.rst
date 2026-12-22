How it works
============

Honeycomb UQ builds a surrogate of a model from Taylor series expansions (TSEs) and checks it against the runs it has
already made. This page explains each step of the workflow, without proofs; :doc:`tutorials/workflow` runs it on an
example. Click a box to jump to its section.

.. raw:: html
   :file: _static/flowchart/workflow.svg

Dashed boxes apply only with directional TSEs, shaded boxes end the workflow, and the costs in model runs are in
italics.

.. _hiw-surrogate:

The surrogate
-------------

The surrogate splits the inputs into cells around :math:`K` points called anchors, :math:`\mathbf a_1,\dots,\mathbf
a_K`: each input belongs to the cell of its nearest anchor. Each cell carries the model's TSE of order :math:`p` about
its anchor,

.. math::

   T_k(\mathbf x)=\sum_{|\alpha|\le p} c_{k,\alpha}\,(\mathbf x-\mathbf a_k)^\alpha,
   \qquad c_{k,\alpha}=\frac{D^\alpha f(\mathbf a_k)}{\alpha!},

and the surrogate's value at :math:`\mathbf x` is its cell's TSE, :math:`\hat f(\mathbf x)=T_{k(\mathbf x)}(\mathbf
x)`. Distances are measured in standard deviations of each input by default (``metric="standardized"``), so that
inputs in large units do not dominate; the TSEs stay in physical units. Neighbouring TSEs need not agree at the
cells' edges.

.. figure:: _static/how_it_works/surrogate.png
   :alt: The slice of the honeycomb function with eight anchors and shaded cells; left, a constant in each cell;
         right, a TSE of order 2 in each cell, close to the function.

   Eight anchors on :math:`g(x)=(\cos 2\pi x+2\cos\pi x)/3` with :math:`X\sim\mathcal N(0,0.2^2)`, cells shaded
   alternately.

.. _hiw-error:

The *pointwise error* of the surrogate at an input is :math:`\hat f(\mathbf x)-f(\mathbf x)`. The *relative RMS error*
averages its square over the input distribution and compares it with the spread of the output :math:`Y=f(\mathbf X)`,

.. math::

   \frac{1}{\sigma_Y}\Bigl(\mathbb E\bigl[(\hat f(\mathbf X)-f(\mathbf X))^2\bigr]\Bigr)^{1/2}
   =\frac{1}{\sigma_Y}\Bigl(\int\bigl(\hat f(\mathbf x)-f(\mathbf x)\bigr)^2 f_{\mathbf X}(\mathbf x)\,
   d\mathbf x\Bigr)^{1/2},

where :math:`f_{\mathbf X}` is the input density and :math:`\sigma_Y` the standard deviation of :math:`Y`. Each input
counts by its density. The workflow's target and its error estimates are for the relative RMS error.

Order 0 is a constant per cell, as in a classical stochastic reduced order model (SROM). A TSE follows the model inside
its cell: on the same eight anchors, order 2 lowers the RMS error from 0.30 to 0.006 of the output's spread. A
derivative tool such as SPARROW computes all the coefficients of a TSE in one evaluation, at a cost :math:`c(p)`
counted in runs of the model. For a smooth response, a higher order reaches the same accuracy with fewer cells.

.. _hiw-inputs:

What the workflow needs
-----------------------

Four things (:func:`honeycomb_uq.problem`): the input distribution; the target :math:`\varepsilon`, the
largest :ref:`relative RMS error <hiw-error>` to accept; the highest order :math:`P` of TSE that the derivative tool
gives; and the costs :math:`c(0),\dots,c(P)`, with :math:`c(0)=1` a plain run. The costs decide the order, so time
them on your tool. Optional settings include the budget, the most cells the workflow may build (128 by default), and
the batch size :math:`B`, the number of anchors a build adds at a time.

.. _hiw-anchors:

Anchors from quantization
-------------------------

The anchors quantize the input distribution: they minimize the average distance from the inputs to their nearest
anchor, raised to a power :math:`q`,

.. math::

   \mathbb E\Bigl[\min_k \|\mathbf X-\mathbf a_k\|^q\Bigr]

(``coverage_anchors``). A TSE of order :math:`p` errs like the distance to its anchor to the power :math:`p+1`, so
the builds use :math:`q=p+1`, and at least 2; the pilot, placed before the order is chosen, uses :math:`q=4`. One
anchor sits at the mean. A larger power spreads the anchors further out, where a high-order TSE's error would grow
fastest.

.. figure:: _static/how_it_works/anchors.png
   :alt: Sixteen anchors and their cells on a standard normal in two inputs, for powers 2, 4 and 8, with circles at
         one, two and three standard deviations and the cap at about 4.9.

   Sixteen anchors on a standard normal in two inputs, with circles at one, two and three standard deviations and the
   cap a 1% target sets.

New anchors are added to those already placed and never move them, so every run made stays in use. Each new anchor is
drawn at random, favouring inputs far from every anchor, and the new anchors are then improved with the old ones held
fixed.

For inputs with unbounded support, such as normal ones, the anchors stay inside a cap: a ball in the inputs' normal
scores that leaves probability :math:`\alpha=\min\{10^{-4},(\varepsilon/4)^2\}` outside, so that no anchor lands where
a simulator should not be run; for a 1% target in two inputs it lies 4.9 standard deviations out. Beyond the cap, the
surrogate is evaluated at the nearest point on it.

.. _hiw-rate:

How the error falls with cells and order
----------------------------------------

With :math:`K` cells of order :math:`p`, the surrogate's error falls roughly like

.. math::

   K^{-(p+1)/d_\mathrm{eff}},

because a TSE's error grows like the distance to its anchor to the power :math:`p+1`, and the cells shrink like
:math:`K^{-1/d_\mathrm{eff}}`. The effective dimension :math:`d_\mathrm{eff}` measures how fast the cells shrink. The
locality check computes it before any run (``anchor_budget``): it places anchors for a few values of :math:`K`,
measures the mean squared distance from the inputs to their nearest anchor relative to their spread,

.. math::

   \rho(K)=\frac{\mathbb E\,\|\mathbf X-\mathbf a_{k(\mathbf X)}\|^2}{\mathbb E\,\|\mathbf X-\boldsymbol\mu\|^2},

and fits :math:`\rho(K)\propto K^{-2/d_\mathrm{eff}}`. For independent inputs, :math:`d_\mathrm{eff}` is close to
their number; strongly correlated inputs give less. The rate is a prediction for many cells and a smooth response, and
the workflow checks every surrogate it builds rather than trusting it.

.. figure:: _static/how_it_works/rate.png
   :alt: The RMS error against the number of cells on log axes for orders 0, 2, 4 and 6, each close to its predicted
         slope.

   The tutorial's problem, the honeycomb function with independent :math:`\mathcal N(0,0.2^2)` inputs
   (:math:`d_\mathrm{eff}=2.2`), without a cap.

On the tutorial's problem, the measured errors follow their predicted slopes, order 4 less evenly than the others:
order 6 falls from :math:`5\times10^{-3}` at 8 cells to :math:`5\times10^{-7}` at 128. With a cap, the error beyond
it stops this fall (:ref:`hiw-refine`).

.. _hiw-pilot:

The pilot
---------

The workflow starts with the TSE at the input mean :math:`\boldsymbol\mu`, to order :math:`P`, and :math:`K_0-1`
plain runs at anchors spread over the input distribution, :math:`K_0=\max(16,\,2d+1)` for :math:`d` inputs. From these
runs it computes two estimates of how well the TSE at the mean, truncated to each order :math:`p\le P`, would do on
its own. Both are relative to :math:`\hat\sigma`, the standard deviation of the pilot's run values, each weighted by
its cell's probability.

.. figure:: _static/how_it_works/pilot_estimate.png
   :alt: Left, the slice of the honeycomb function, its TSE at the mean of order 2, the plain runs and the misses.
         Right, the true pointwise error of that TSE and the estimator's model through the misses, one piece per cell.

   The pilot on :math:`g(x)=(\cos 2\pi x+2\cos\pi x)/3`, the tutorial's function along :math:`x_2=0`, with
   :math:`X\sim\mathcal N(0,0.1^2)`, at order 2. (b) The pointwise error, before any weighting by the input density.

**The error estimate** :math:`e_p` comes from the misses at the plain runs. At anchor :math:`\mathbf a_k`, a
distance :math:`r_k` from the mean, the miss :math:`m_k=|T_p(\mathbf a_k)-f(\mathbf a_k)|` gives the size of the
TSE's remainder in that direction, :math:`\theta_k=m_k/r_k^{p+1}`. The error grows like the distance to the power
:math:`p+1`, so over the pilot's cells

.. math::

   e_p=\frac{1}{\hat\sigma}\Bigl(\sum_k P_k\,\theta_k^2\;\mathbb E\bigl[r^{2(p+1)}\,\big|\,\text{cell } k\bigr]\Bigr)^{1/2},

where :math:`P_k` is the probability of cell :math:`k` and :math:`r` the distance of an input from the mean; the
mean's own cell takes the average :math:`\theta`. In the figure, the model :math:`\theta_k r^{3}` follows the true
error closely, and :math:`e_2=0.18` is close to the TSE's true RMS error, 0.19.

**The term sizes** measure each order's part of the TSE, :math:`H_j(\mathbf x)=\sum_{|\alpha|=j}c_\alpha(\mathbf
x-\boldsymbol\mu)^\alpha`, over the input distribution: :math:`s_j=\sqrt{\mathbb E[H_j(\mathbf X)^2]}/\hat\sigma`.
They need no runs.

.. figure:: _static/how_it_works/pilot_decision.png
   :alt: Left, the error estimate and the term sizes by order against the target, the order-6 terms above it. Right,
         the TSE at the mean of order 2 shifted in each cell to pass through that cell's run.

   The same pilot. Odd terms vanish here, since :math:`g` is even about the mean.

The TSE at the mean is accepted, an early exit, when both meet the target at the order :math:`p^*` of least
:math:`e_p`: :math:`e_{p^*}\le\varepsilon`, and the larger of the next two term sizes,
:math:`\max(s_{p^*+1},s_{p^*+2})`, is within :math:`\varepsilon` too (at the top, the last two, :math:`s_{P-1}` and
:math:`s_P`). Large highest terms mean the series has not settled. An exactly zero term size never counts as small,
since terms can vanish by symmetry, as the odd ones do here. In the figure, :math:`e_6` meets the target but
:math:`s_6` does not, so the workflow goes on to build cells.

An early exit delivers the TSE at the mean, shifted in each of the pilot's cells to pass through that cell's run:
:math:`\hat f(\mathbf x)=T(\mathbf x)+f(\mathbf a_k)-T(\mathbf a_k)` in cell :math:`k`. Its error is the TSE's error
less the miss at the cell's run, zero at every run. Here, at order 2, the shift lowers the RMS error from 0.19 to 0.06.
The workflow reports the larger of the two estimates, :math:`e_{p^*}` and the highest term size, for the shifted
expansion.

.. _hiw-rule:

The rule: order and number of cells
-----------------------------------

If the pilot cannot stop, the rule predicts from the :math:`e_p` how many cells each order needs,

.. math::

   K(p)=\max\Bigl\{1,\ \Bigl(\frac{e_p}{\varepsilon}\Bigr)^{d_\mathrm{eff}/(p+1)}\Bigr\},

and how many runs they cost,

.. math::

   N(p)=\bigl(\max\{K(p),K_0\}-K_0\bigr)\,c(p)+(K_0-1)\bigl(c(p)-c(0)\bigr).

A new anchor pays a full TSE. The pilot's plain runs are kept, so their anchors pay only for the derivatives added,
with a tool that can add derivatives to a finished run (``resumable``, the default); otherwise they pay :math:`c(p)`.
The rule takes the order of least :math:`N(p)`, the lower one on a tie. It needs no runs.

.. _hiw-build:

Building
--------

Each build places anchors for the chosen order around the ones before (:ref:`hiw-anchors`), and asks for TSEs of
order :math:`p` at the new anchors and for the derivatives that kept anchors still lack. The first build starts from
the pilot's anchors: :math:`K_0` cells if :math:`K(p)\le K_0`, otherwise :math:`K(p)` rounded up to whole batches of
:math:`B`.

.. _hiw-checks:

Checking
--------

.. figure:: _static/how_it_works/cross_check.png
   :alt: Left, one cell's TSE of order 1 extended to its two neighbouring anchors, with its misses there. Right, the
         true pointwise error of the surrogate and the estimated one in every cell, on a log scale, with the cell edges.

   The cross-check on the slice, with the eight anchors of the first figure at order 1. (b) The pointwise error, before
   any weighting by the input density.

The cross-check estimates each cell's error from the runs already made, the way the pilot does for the TSE at the
mean. The TSE at :math:`\mathbf a_k` predicts the runs at its :math:`2d` nearest anchors. Its misses, divided by the
distance to the power :math:`p+1`, give the size of its remainder, :math:`\theta_k`, and integrating the model
:math:`\theta_k r^{p+1}` over the cell gives the cell's share of the mean squared error. Summed over the cells and
taken relative to :math:`\hat\sigma`, this is the estimate :math:`e`. It needs no new runs. In the figure, the model
tracks the true error cell by cell, and :math:`e=0.044` against a true RMS error of 0.054.

For inputs with unbounded support, the error beyond the cap is estimated too, as the slope of the surrogate at the
cap's edge times the distance beyond it, :math:`F`. The surrogate is accepted when

.. math::

   \sqrt{e^2+F^2}\le\varepsilon.

.. _hiw-refine:

Refining and stopping
---------------------

If the estimate misses the target, its larger part decides. When the error beyond the cap dominates, more cells inside
the cap cannot lower it: the workflow delivers the surrogate and reports this floor. On the tutorial's problem with
the cap of a 1% target, the order-6 surrogate of the rate figure stops falling at about :math:`4\times10^{-4}` of the
output's standard deviation, well within the target. Otherwise it asks for

.. math::

   K'=K\,\Bigl(\frac{e}{\varepsilon}\Bigr)^{d_\mathrm{eff}/(p+1)}

cells, adds them in whole batches of :math:`B`, at least one batch, and builds again. If :math:`K'` exceeds the
budget, the workflow fills the budget, checks the result, and delivers it with its estimate and the number of cells
the target would need.

.. _hiw-directions:

Many inputs: directional TSEs
-----------------------------

With many inputs, a full TSE has many coefficients, and the cells shrink slowly. Directional TSEs expand each cell's
model along a few directions only. With a basis :math:`B_k` of :math:`r` columns, the cell carries the TSE of

.. math::

   g_k(\mathbf t)=f(\mathbf a_k+B_k\mathbf t),\qquad\text{evaluated at}\quad \mathbf t=B_k^{+}(\mathbf x-\mathbf a_k),

so its cost depends on its rank :math:`r` and order, not on the number of inputs. By default each cell takes the
:math:`r` directions in which the input distribution varies most inside it (a local principal component analysis). Set
``rank`` in :func:`honeycomb_uq.problem`, the largest rank worth its cost; the pilot and the cross-check then count
:math:`r` in place of :math:`d`. Directions can also be supplied (``directions``: from the physics, an earlier study, or
the response with ``ActiveSubspace``): one basis :math:`B` for every cell, with the anchors on the plane through the
mean :math:`\boldsymbol\mu` that it spans. With :math:`P` the projection onto that plane, orthogonal in the cells'
distances, the squared distance from an input to an anchor splits in two,

.. math::

   \|\mathbf x-\mathbf a_k\|^2=\|P(\mathbf x-\boldsymbol\mu)-(\mathbf a_k-\boldsymbol\mu)\|^2
   +\|(I-P)(\mathbf x-\boldsymbol\mu)\|^2,

by Pythagoras, since :math:`\mathbf a_k-\boldsymbol\mu` lies in the plane. The second part, the distance from
:math:`\mathbf x` to the plane, is the same for every anchor, so the nearest anchor of :math:`\mathbf x` is the nearest
anchor of its projection, and each cell extends unchanged along the discarded directions: a prism. Because the
projection is orthogonal in standard deviations, the directions a response depends on (:math:`f=g(B^T\mathbf x)`) span
a plane with each input's component scaled by its variance: when the inputs' spreads differ, ``directions_kind`` says
which kind a basis is (``ActiveSubspace``'s are already planes). :doc:`tutorials/many_inputs` shows both.

.. _hiw-reduction:

The reduction floor
~~~~~~~~~~~~~~~~~~~

Directional TSEs leave out the response's variation along the discarded directions, an error that no cell or order
can remove. The pilot estimates this floor, :math:`F_\mathrm{red}`, from TSEs along discarded directions at its
anchors, relative to :math:`\hat\sigma`: by default four directions per anchor, at order 4, or at :math:`P` when the
derivative tool stops below 4 (``floor_samples`` and ``floor_order`` in :func:`honeycomb_uq.problem`). Like the
error estimates, it is an estimate, not a bound (see :ref:`hiw-limits`). It joins every estimate,
:math:`\sqrt{e^2+F^2+F_\mathrm{red}^2}`, and if it alone reaches :math:`\varepsilon`, the workflow reports it before
building any cells.

.. _hiw-failed:

Failed runs
-----------

A run that raises or returns a non-finite value has failed. A failed run at the mean stops the workflow, since the
pilot expands about it. Any other failed anchor is dropped: its neighbours' cells take over its inputs, and the checks
use the anchors that remain. Failed anchors count against the budget, so a model that keeps failing still ends.

.. _hiw-limits:

What the estimates are not
--------------------------

The estimates are not bounds. They assume a smooth response: across a kink or a jump, a TSE's misses at neighbouring
anchors understate its error, and the workflow overstates its accuracy. A feature that no anchor reaches, such as a
response that bends only in a corner of the input distribution, is invisible to every check. For an independent check,
compare the surrogate with fresh runs of the model (``SROM.validate``).

The reduction floor is an estimate too, made at the first step's anchors from a few TSE steps across the kept
directions. Each step sees only the terms up to its order. At order 1 it sees only the response's slope across the kept
directions, so a response that is flat across them at the anchors gives a floor of zero: for example, a response
symmetric about the plane of supplied directions, on which the anchors lie. The report's ``floor_last``, the last
term's share of the floor, cannot show this. It is always 1 at order 1, and it is also 1 when the response along the
steps is exactly a polynomial of the floor's order. A large ``floor_last`` says that the order may cut the steps short,
not that it does.

Statistics on the surrogate
---------------------------

Moments, the output distribution and sensitivity indices are computed on the surrogate by sampling, without calling
the model (``moments``, ``output_distribution``, ``sobol_indices``, ``shapley_effects``). Their standard errors and
intervals cover the sampling only; the workflow's estimate covers the surrogate's error.
