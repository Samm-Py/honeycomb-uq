Your own C++ code
=================

Tutorials 1 to 3 used a model compiled into the library. This tutorial links a model of your own: C++ code written
once for any number type, which SPARROW runs on its hypercomplex numbers to give the TSEs (:doc:`../computing_tses`).
The model is the friction factor of a pipe, defined by an equation solved by iteration, so the tutorial also shows the
residual method in code. The library builds with CMake into a shared library that Python loads; nothing in it depends
on Python.

Run the example
---------------

The example needs a C++17 compiler, CMake 3.16 or later, and `SPARROW <https://github.com/ORNL-MDF/Sparrow>`_ (its
headers are enough: clone it and point ``SPARROW_ROOT`` at the clone):

.. code-block:: console

   SPARROW_ROOT=/path/to/Sparrow PYTHONPATH=python python examples/tutorial_cpp_model.py

Download :download:`tutorial_cpp_model.py <../../examples/tutorial_cpp_model.py>` and the model's folder:
:download:`colebrook.hpp <../../examples/cpp_model/colebrook.hpp>`, :download:`module.cpp
<../../examples/cpp_model/module.cpp>` and :download:`CMakeLists.txt <../../examples/cpp_model/CMakeLists.txt>`. It
takes about a minute and writes the build, the figures and the output to ``examples/results/cpp_model/``.

1. What ``drive`` asks of a model
---------------------------------

``Study.drive`` calls a model through one method, ``jets(x, order)``: the TSEs of ``order`` at the points ``x``, one
row of coefficients :math:`D^\alpha f/\alpha!` per point, in the order of :func:`honeycomb_uq.multi_indices`. A model
may also have ``values(x)`` for plain runs; without it, plain runs are TSEs of order 0. Any Python object with these
methods will do. Here is one whose TSEs are known in closed form:

.. literalinclude:: ../../examples/tutorial_cpp_model.py
   :language: python
   :start-after: # [python_route]
   :end-before: # [/python_route]

.. literalinclude:: ../../examples/tutorial_cpp_model.py
   :language: python
   :start-after: # [drive_python]
   :end-before: # [/drive_python]
   :dedent: 4

.. literalinclude:: ../_static/tutorials/cpp_model/output.txt
   :language: text
   :lines: 1

``costs`` here is :func:`honeycomb_uq.workflow.coefficient_costs`, the number of coefficients, for a model with nothing
meaningful to time. The rest of the tutorial makes such an object from C++ code.

2. The model, written once for any number type
----------------------------------------------

The Darcy friction factor :math:`f` of a full pipe in turbulent flow is given by the Colebrook equation,

.. math::

   \frac1{\sqrt f}=-2\log_{10}\Bigl(\frac{\epsilon/D}{3.7}+\frac{2.51}{Re\,\sqrt f}\Bigr),

from the Reynolds number :math:`Re` and the pipe's relative roughness :math:`\epsilon/D`. The inputs here describe a
steel pipe of 100 mm, with an uncertain flow and a roughness known within a factor of about two:

.. literalinclude:: ../../examples/tutorial_cpp_model.py
   :language: python
   :start-after: # [law]
   :end-before: # [/law]
   :dedent: 4

.. figure:: ../_static/tutorials/cpp_model/model.png
   :alt: Left: the friction factor against the Reynolds number for three roughnesses, falling and levelling off, with
         the inputs' range of Reynolds numbers shaded. Right: draws of the two inputs on log axes, with 16 anchors.

   The model, and the anchors of the surrogate built in step 7.

The model's code:

.. literalinclude:: ../../examples/cpp_model/colebrook.hpp
   :language: cpp

``FrictionFactor`` is ordinary C++ with its number type left open: ``x`` holds doubles for a plain run, and SPARROW's
numbers, ``oti::otinum<2, p>``, for a TSE of order :math:`p`. The line ``using std::log10; using oti::log10;`` lets the
same call work on both. Comparisons read a number's value, and arithmetic between a SPARROW number and a double works
as written.

3. An equation solved by iteration
----------------------------------

The friction factor is defined by an equation, solved for :math:`w=1/\sqrt f` by fixed-point iteration. Run on
SPARROW's numbers, the iteration's stopping test reads only the value, which converges before the derivatives, and the
higher orders later still (a): a test at :math:`10^{-6}` stops while the coefficients of order 6 are about 1% off. The
model therefore solves for the value in doubles and then lifts the derivatives by the residual method: one correction
per order, with the Jacobian :math:`dR/dw` at the solution, each correction making one more order exact (b).
:doc:`../computing_tses` explains the method, and how it compares with Newton's method run on hypercomplex numbers.

.. figure:: ../_static/tutorials/cpp_model/routes.png
   :alt: Left: errors of the TSE's orders 0, 2, 4 and 6 against iterations of the solver run on SPARROW numbers; the
         higher the order, the later it converges, and tests on the value stop at iterations 5 and 10. Right: the
         same errors against the residual method's corrections; order k drops to rounding at correction k.

   The TSE of order 6 at :math:`Re=10^5` and :math:`\epsilon/D=4.5\times10^{-4}`. Errors below :math:`10^{-16}` are
   drawn at :math:`10^{-16}`.

4. Build and load
-----------------

A second source file exports the model for Python, with its number of inputs and the highest order to compile:

.. literalinclude:: ../../examples/cpp_model/module.cpp
   :language: cpp

``HONEYCOMB_EXPORT_MODEL`` (from ``honeycomb_uq/export.hpp``) compiles each order once, so a higher order takes longer
to build, and it turns a C++ exception into a failed run that keeps its message. CMake builds the file into a shared
library:

.. literalinclude:: ../../examples/cpp_model/CMakeLists.txt
   :language: cmake

.. code-block:: console

   cmake -S examples/cpp_model -B build-colebrook -DSPARROW_ROOT=/path/to/Sparrow -DPython3_EXECUTABLE=$(which python)
   cmake --build build-colebrook

The CMake file takes SPARROW from an installed package or from ``SPARROW_ROOT``, and asks Python for Honeycomb UQ's
headers (:func:`honeycomb_uq.include_dir`). The script runs the same two commands, then loads the library:

.. literalinclude:: ../../examples/tutorial_cpp_model.py
   :language: python
   :start-after: # [load]
   :end-before: # [/load]
   :dedent: 4

.. literalinclude:: ../_static/tutorials/cpp_model/output.txt
   :language: text
   :lines: 2

The library's name depends on the system (``libcolebrook.so`` on Linux, ``libcolebrook.dylib`` on macOS,
``colebrook.dll`` on Windows); ``CppModel`` takes its path.

5. Check it
-----------

Two checks catch the two ways a conversion to SPARROW's numbers can go wrong (SPARROW's guide, `Checking An
Integration <https://ornl-mdf.github.io/Sparrow/tutorials/checking_an_integration.html>`_): the values must match the
plain runs, bit for bit, and the derivatives must match finite differences.

.. literalinclude:: ../../examples/tutorial_cpp_model.py
   :language: python
   :start-after: # [check]
   :end-before: # [/check]
   :dedent: 4

.. literalinclude:: ../_static/tutorials/cpp_model/output.txt
   :language: text
   :lines: 3-5

The first derivatives agree to about :math:`10^{-8}`, as closely as differences with this step can tell.

6. What a TSE costs
-------------------

The workflow chooses the order by its cost, so time the TSEs on the model itself:

.. literalinclude:: ../../examples/tutorial_cpp_model.py
   :language: python
   :start-after: # [costs]
   :end-before: # [/costs]
   :dedent: 4

.. literalinclude:: ../_static/tutorials/cpp_model/output.txt
   :language: text
   :lines: 6-8

:func:`honeycomb_uq.workflow.timed_costs` divides the time of the TSEs of each order by that of the plain runs. A TSE of
order 6 costs about 8 plain runs here, against the 1.3 assumed in Tutorial 1. That assumption fits a large model
whose run is dominated by its solve, where the residual method's extra orders cost little; this model's run is a few
microseconds of arithmetic, so the hypercomplex arithmetic is most of a TSE's time (:doc:`../computing_tses`). The
script uses the costs timed when this page was written, so its output matches the page; yours will differ a little,
and the end of the next step shows what that can change.

7. Run the workflow
-------------------

.. literalinclude:: ../../examples/tutorial_cpp_model.py
   :language: python
   :start-after: # [run]
   :end-before: # [/run]
   :dedent: 4

.. literalinclude:: ../../examples/tutorial_cpp_model.py
   :language: python
   :start-after: # [truth]
   :end-before: # [/truth]
   :dedent: 4

.. literalinclude:: ../_static/tutorials/cpp_model/output.txt
   :language: text
   :lines: 9-11

The workflow accepts order 2 on 16 cells, and fresh plain runs put the surrogate's error at 0.41% of the output's
spread, inside the 1% target.

This model sits close to a tie between orders 1 and 2. With a TSE of order 2 timed 12% dearer, the workflow chooses
order 1:

.. literalinclude:: ../../examples/tutorial_cpp_model.py
   :language: python
   :start-after: # [tie]
   :end-before: # [/tie]
   :dedent: 4

.. literalinclude:: ../_static/tutorials/cpp_model/output.txt
   :language: text
   :lines: 12

That surrogate, on 40 cells, misses the target: its error is 1.31% while its estimate says 0.99%, and more than half of
its squared error comes from the 1.1% of inputs beyond 3 standard deviations. The workflow's estimates are not bounds;
when the accuracy matters, check the surrogate against fresh runs, as here.

Where next
----------

- :doc:`../computing_tses`: where TSEs come from, the residual method, and what a TSE costs.
- :doc:`files`: a model that cannot be linked, run elsewhere through request files.
- :doc:`../api/cpp` and :doc:`../MODEL_INTEGRATION`: the export header in full, and codes that implement the residual
  method themselves and keep their state between orders.
