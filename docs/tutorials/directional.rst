Directional expansions and variable cell shapes
===================================================

This tutorial constructs a twenty-dimensional function that depends on two
known directions. It separates response structure from input structure: the
input is isotropic Gaussian, so input covariance does not identify a preferred
two-dimensional subspace. The directions are supplied from the model definition.
This polynomial check complements the planned nonpolynomial ridge benchmark.

Run it from the repository root:

.. code-block:: console

   PYTHONPATH=python python examples/tutorial_directional.py

Use ``--no-plot`` to omit Matplotlib, or ``--output-dir`` to change the result
folder. ``--n-samples`` controls moment integration and ``--validation-samples``
controls independent original-model validation. The script writes a JSON summary
and, when plotting, SVG and PNG figures.

The response and its directions
-----------------------------------

Let :math:`X\sim\mathcal N(0,I_{20})`, :math:`U=w_1^T X`, and
:math:`V=w_2^T X`, with orthonormal columns :math:`W=[w_1,w_2]`. Define

.. math::

   f(X)=1+U+2V+U^2+UV+2V^2.

Then :math:`U,V` are independent standard normals, giving
:math:`\mathbb E[f]=4` and :math:`\operatorname{Var}(f)=16`.
Both directions involve every physical input:

.. literalinclude:: ../../examples/tutorial_directional.py
   :language: python
   :start-after: # [basis]
   :end-before: # [/basis]
   :dedent: 4

A full quadratic uses :math:`\binom{20+2}{2}=231` coefficients per cell. A
rank-two quadratic uses :math:`\binom{2+2}{2}=6`, including the mixed term.
Both represent this response exactly in real arithmetic, regardless of where
the anchors are placed.

Build on identical anchors
------------------------------

.. literalinclude:: ../../examples/tutorial_directional.py
   :language: python
   :start-after: # [construction]
   :end-before: # [/construction]
   :dedent: 4

The input optimizer has explicit iteration/evaluation budgets. Its status is
reported even when a budget is exhausted; exactness here follows from polynomial
structure, not input-fit convergence. The model budget is twelve OTI executions
per build. These executions have different arithmetic costs in ranks twenty and
two. ``directions=basis`` supplies one shared matrix; SPARROW seeds its columns
directly in a rank-two algebra without constructing a full jet first.

Explicitly vary rank and order by cell
------------------------------------------

.. literalinclude:: ../../examples/tutorial_directional.py
   :language: python
   :start-after: # [variable]
   :end-before: # [/variable]
   :dedent: 4

A list of orders corresponds to the original anchor ordering. A list of basis
matrices can contain different column counts. These choices illustrate the API;
no adaptive selection has occurred. ``surrogate.orders``, ``ranks``,
``coefficient_counts``, and ``coefficient_offsets`` describe the finalized atlas.
The implementation packs coefficient rows without padding them to the largest
cell shape, and shares evaluation schedules for repeated shapes.

``SROM.from_jets`` accepts the same ``order`` and ``directions`` arguments.
Supply one complete normalized coefficient row for each anchor, using
``multi_indices(rank, order)``. A directional jet describes
:math:`g_k(t)=f(a_k+B_k t)` and must include all mixed terms.

Coordinates and discarded variation
---------------------------------------

Prediction selects the nearest anchor in the original twenty-dimensional
Euclidean metric, then evaluates the polynomial at

.. math::

   t=B_k^+(x-a_k).

For orthonormal columns this is :math:`B_k^T(x-a_k)`. General independent columns
are supported using a precomputed SVD pseudoinverse. Basis magnitudes are retained;
rank deficiency and excessive condition numbers are rejected before model work.
See :doc:`../api/surrogate` for the condition threshold and provider limits.

Reducing the rank projects away some displacement. Increasing the Taylor order
cannot generally recover variation in discarded directions. The rank-one and
variable-shape examples intentionally lose accuracy; the figure makes that cost
visible alongside the coefficient savings.

Independent validation and observed cost
--------------------------------------------

.. literalinclude:: ../../examples/tutorial_directional.py
   :language: python
   :start-after: # [validation]
   :end-before: # [/validation]
   :dedent: 4

Validation samples use seed 102, independent of input optimization (seed 11).
The script checks full and rank-two predictions against the original response.
It warms prediction once and reports the median of three buffer-based batches,
including physical lookup, projection, polynomial evaluation, and input support
checks. Construction time includes preflight, jets, and atlas preparation.
Input optimization time is reported separately. These local measurements are
not a repeated-seed performance study or a promised speedup.

.. literalinclude:: ../_static/tutorials/directional/output.txt
   :language: text

.. image:: ../_static/tutorials/directional/directional.svg
   :alt: Coefficient counts and validation errors for full, rank-two, rank-one, and variable rank/order surrogates.

Coefficient counts measure Taylor storage only. Directional bases, coordinate
maps, shared schedules, and temporary/provider memory also occupy space.

Moments under the original joint law
----------------------------------------

.. literalinclude:: ../../examples/tutorial_directional.py
   :language: python
   :start-after: # [moments]
   :end-before: # [/moments]
   :dedent: 4

Seed 103 supplies a separate integration stream. The rank-two surrogate is
exact up to floating-point error for this example, but Monte Carlo moments still
have sampling error. The reported mean standard error measures integration
uncertainty. Fitted input SROM weights are not used to reweight these draws.

Download the :download:`numeric summary <../_static/tutorials/directional/summary.json>`
or read the :download:`complete program <../../examples/tutorial_directional.py>`.
Continue with :doc:`local_pca` to select directions from input covariance.
Automatic order policies remain the next milestone.
