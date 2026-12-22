Computing TSEs
==============

The workflow asks for Taylor series expansions (TSEs) of the model at its anchors (:doc:`how_it_works`). This page
explains where they come from: from code that computes its answer directly, and from code that solves an equation,
where the residual method gives exact coefficients for little more than the model's own solve. As in
:doc:`how_it_works`, there are no proofs; the references at the end have them.

What a TSE holds
----------------

A TSE of order :math:`p` about an anchor :math:`\mathbf a` holds the model's value and its scaled derivatives,

.. math::

   c_\alpha=\frac{D^\alpha f(\mathbf a)}{\alpha!},\qquad |\alpha|\le p,

one for each multi-index :math:`\alpha`: :math:`\binom{d+p}{p}` numbers in :math:`d` inputs, in the order of
:func:`honeycomb_uq.multi_indices`. The workflow counts what a TSE costs in plain runs of the model, :math:`c(p)`, with
:math:`c(0)=1`.

Code that computes its answer directly
--------------------------------------

Hypercomplex numbers carry a value and the Taylor coefficients of a function of :math:`d` small perturbations
:math:`\epsilon_1,\dots,\epsilon_d`, up to order :math:`p`. Their arithmetic and elementary functions combine the
coefficients by the rules of calculus and drop every term above order :math:`p`. Run a model's code on the inputs
:math:`x_i=a_i+\epsilon_i`, and its output holds the model's TSE about :math:`\mathbf a`: every coefficient, from one
run, exact to rounding. There is no step size to choose, as there is for finite differences.

In C++, `SPARROW <https://ornl-mdf.github.io/Sparrow/>`_ provides these numbers (order-truncated imaginary numbers,
``oti::otinum``). Write the code once, templated on its number type, and it runs on ``double`` for a plain run and on
``otinum`` for a TSE. SPARROW's guide `Checking An Integration
<https://ornl-mdf.github.io/Sparrow/tutorials/checking_an_integration.html>`_ gives two checks to run after the change:
the values against the ``double`` build, bit for bit, and the derivatives against finite differences.

Code that solves an equation
----------------------------

Many models find a state :math:`\mathbf u` from an equation :math:`\mathbf R(\mathbf u,\mathbf x)=\mathbf 0`, such as
:math:`\mathbf K(\mathbf x)\,\mathbf u=\mathbf f` in a linear finite element model, and the response
:math:`f(\mathbf x)=h(\mathbf u(\mathbf x),\mathbf x)` from that state. Running the whole solver on hypercomplex numbers
gives the TSE only if the solver converges in every coefficient. A solver that stops when the value stops changing
stops too early: the derivatives converge more slowly than the value, and the higher orders lag the most.

The residual method uses the solver only for the value. The state's TSE, :math:`\mathbf U=\sum_{|\alpha|\le p}\mathbf
u_\alpha\epsilon^\alpha`, satisfies the equation in every coefficient,

.. math::

   \mathbf R(\mathbf U,\mathbf a+\boldsymbol\epsilon)=\mathbf 0,

and the method solves this for the unknown :math:`\mathbf u_\alpha`, one degree at a time:

1. **Degree 0.** The model's own solver finds the state at the anchor, :math:`\mathbf u_0`. The Jacobian
   :math:`\mathbf J=\partial\mathbf R/\partial\mathbf u` at :math:`(\mathbf u_0,\mathbf a)` is factorized once.
2. **Degree** :math:`k=1,\dots,p`. With :math:`\mathbf U_{<k}` the state known so far, one evaluation of the residual
   in hypercomplex arithmetic gives the right-hand sides of degree :math:`k`:

   .. math::

      \mathbf J\,\mathbf u_\alpha=-\bigl[\mathbf R(\mathbf U_{<k},\mathbf a+\boldsymbol\epsilon)\bigr]_\alpha,
      \qquad |\alpha|=k,

   where :math:`[\,\cdot\,]_\alpha` is the coefficient of :math:`\epsilon^\alpha`. The coefficients of lower degree
   are already zero, so each degree needs only its own.
3. **The response.** Evaluating :math:`h(\mathbf U,\mathbf a+\boldsymbol\epsilon)` in hypercomplex arithmetic gives
   the model's TSE.

Only the residual and the response run on hypercomplex numbers; the solver stays real, and every degree reuses the one
factorization. The state can therefore come from software whose source is closed: Rincon-Tabares et al. [1] took it
from a commercial finite element code and evaluated only the residual in hypercomplex arithmetic. Raising the order
later resumes from the stored coefficients.

**An example by hand.** Take :math:`R(u,x)=u^2-x`, whose solution is :math:`u=\sqrt x`, at the anchor :math:`a=4`.
Degree 0 gives :math:`u_0=2` and :math:`J=2u_0=4`. At degree 1, the residual at the real state is
:math:`R(2,4+\epsilon)=4-4-\epsilon=-\epsilon`, so :math:`4u_1=1` and :math:`u_1=1/4`. At degree 2, with
:math:`U_{<2}=2+\epsilon/4`, the residual is :math:`(2+\epsilon/4)^2-4-\epsilon=\epsilon^2/16`, so :math:`4u_2=-1/16`
and :math:`u_2=-1/64`. These are the coefficients of :math:`\sqrt{4+\epsilon}=2+\epsilon/4-\epsilon^2/64+\dots`

.. figure:: _static/computing_tses/by_hand.png
   :alt: Three columns, degrees 0, 1 and 2. Top: the square root of x and the TSE so far, a constant, then a tangent,
         then a parabola that follows the curve. Bottom: the residual U squared minus x, a line through zero, then a
         parabola touching zero, then a curve flat at the anchor.

   The example, one degree per column: each degree makes the residual vanish at the anchor to one more order.

**One equation, one unknown.** When the state is a single number, as in a scalar equation solved by iteration,
:math:`J` is a number too, and the method fits in a loop of :math:`p` corrections,

.. math::

   U\leftarrow U-\frac{R(U,\mathbf a+\boldsymbol\epsilon)-R_0}{J},\qquad\text{starting from }U=u_0,

with :math:`R_0` the residual's value, subtracted so that the value stays :math:`u_0`. Each correction leaves the
degrees already found unchanged and makes the next one exact, so after :math:`p` corrections the coefficients are those
of the degree-by-degree method. For a system, the degree-by-degree form is cheaper: each solve then has only one
degree's right-hand sides. Tutorial 4's example code runs this loop on an equation of pipe flow; its last section,
:ref:`cpp-model-inside`, shows the loop at work beside a solver run whole on SPARROW's numbers, which stops too early.

The method has a history. Factorizing one matrix for every order is the classical perturbation method of
computational mechanics (Kamiński [2], for a linear system whose stiffness and load depend on one parameter).
Aristizabal et al. [3] evaluated the right-hand sides of each degree as hypercomplex residuals, for finite element
models at arbitrary order.

Why not Newton's method in hypercomplex numbers?
------------------------------------------------

Newton's method can also run in hypercomplex arithmetic (Aristizabal et al. [4]). Started from the real solution, each
iteration solves with the Jacobian at the current hypercomplex state, and the exact orders double: 1, 3, 7, and so on,
so order :math:`p` takes about :math:`\log_2(p+1)` iterations against the residual method's :math:`p` steps.

.. figure:: _static/computing_tses/newton.png
   :alt: Two grids of degrees 0 to 7 against iterations 0 to 7, blue where a coefficient of the square root's TSE is
         exact. Left, Newton's method: one, then two, four and all eight degrees exact. Right, the residual method:
         one more degree per iteration.

   The example's TSE to degree 7, from :math:`u_0=2`.

Fewer iterations, but each one costs more. Newton's Jacobian is a hypercomplex matrix, formed and factorized again at
every iteration, and in the factorization each multiplication becomes a product of two hypercomplex numbers:
:math:`\binom{2d+p}{p}` real multiply-adds in SPARROW (`its product terms
<https://ornl-mdf.github.io/Sparrow/api/choosing_m_and_n.html>`_), 210 for two inputs at order 6. The residual method
factorizes the real Jacobian once, at the solution, and reuses it for every order; only the residual runs in
hypercomplex arithmetic. For a single equation either route is cheap. For a model whose cost is its factorization,
such as a large finite element model, the one real factorization is why the derivatives cost little more than the
solve.

What a TSE costs
----------------

The cost :math:`c(p)` is the time of a TSE over the time of a plain run, and it depends on what a plain run spends its
time on. Hypercomplex arithmetic does more work than real arithmetic, more as :math:`p` and :math:`d` grow. In code
that computes its answer directly, all of that work is extra. With the residual method, a plain run is the model's
solve, and each degree adds one residual evaluation and one solve with the factorization already made. When the solve
dominates a plain run, as in a large finite element model, the extra degrees are cheap and :math:`c(p)` stays close to
1; ``workflow.measured_costs`` is such a measurement, for a model solved on a GPU. When a plain run is cheap, as for a
closed-form function or a single equation, the hypercomplex arithmetic is most of the time and :math:`c(p)` grows to
several runs. The costs decide the order the workflow chooses, so time them on your own model:
:func:`honeycomb_uq.workflow.timed_costs` does it for a model Python can call.

In this library
---------------

- :class:`honeycomb_uq.SparrowModel`: the compiled examples, run on SPARROW's numbers.
- :class:`honeycomb_uq.CppModel`: your own C++ code, templated on its number type and exported with
  ``HONEYCOMB_EXPORT_MODEL`` (:doc:`api/cpp`).
- :doc:`tutorials/files`: a model that runs elsewhere returns its TSEs in request files, from any tool.
- A code that implements the residual method itself can keep its state at each anchor and extend the TSE when the
  workflow raises the order (incremental providers, :doc:`MODEL_INTEGRATION`).

References
----------

1. J.-S. Rincon-Tabares, M. Aristizabal, M. Balcer, A. Montoya, H. Millwater, D. Restrepo. Efficient sensitivity
   analysis of the thermal profile in powder bed fusion of metals using hypercomplex automatic differentiation finite
   element method. *Additive Manufacturing* 94 (2024). https://doi.org/10.1016/j.addma.2024.104488
2. M. Kamiński. *The Stochastic Perturbation Method for Computational Mechanics.* Wiley (2013).
   https://doi.org/10.1002/9781118481844
3. M. Aristizabal, H. Millwater, A. Montoya. A fast method for computing arbitrary order stress-intensity factor
   derivatives of 3D finite element simulations using hypercomplex automatic differentiation. Presentation, WCCM 2024
   / PANACM 2024, Vancouver (2024).
4. M. Aristizabal, J. L. Hernández-Estrada, M. Garcia, H. Millwater. Solution and sensitivity analysis of nonlinear
   equations using a hypercomplex-variable Newton-Raphson method. *Applied Mathematics and Computation* 451 (2023).
   https://doi.org/10.1016/j.amc.2023.127981
