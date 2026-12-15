Models that run elsewhere
=========================

In :doc:`workflow`, ``drive`` called the model from Python. Many models run elsewhere: in a commercial code, on a
cluster's queue, or in someone else's lab. For them, a study keeps its state in a folder, writes the runs each step
needs to a file, and reads their results back from a file. This tutorial runs Tutorial 1's problem this way, so the
result is the one Tutorial 1 delivered; only the route changes.

Run the example
---------------

.. code-block:: console

   PYTHONPATH=python python examples/tutorial_files.py

Download :download:`tutorial_files.py <../../examples/tutorial_files.py>`. It takes about a minute and a half and
writes the study's folder, the returned files and the figure to ``examples/results/files/``.

1. A study in a folder
----------------------

.. literalinclude:: ../../examples/tutorial_files.py
   :language: python
   :start-after: # [create]
   :end-before: # [/create]
   :dedent: 4

.. literalinclude:: ../_static/tutorials/files/output.txt
   :language: text
   :lines: 1

``Study.create`` makes the folder and records the problem in it: the settings in ``study.json``, the input
distribution in ``law.npz``, and the software each request is asked under in ``environment.json``. Beyond these, the
study keeps only the requests it writes and the answers it is told (:doc:`../api/study`).

2. The first request
--------------------

.. literalinclude:: ../../examples/tutorial_files.py
   :language: python
   :start-after: # [first]
   :end-before: # [/first]
   :dedent: 4

.. literalinclude:: ../_static/tutorials/files/output.txt
   :language: text
   :lines: 2-5

``ask`` writes the runs the first step needs to ``requests/request-01.csv``: the TSE at the input mean to order 6 and
15 plain runs, the pilot of Tutorial 1. Each row is one run:

.. literalinclude:: ../_static/tutorials/files/request-01-head.txt
   :language: text

A row gives the run's ``id``, the ``order`` of its TSE (0 for a plain run) and its point, ``x1`` and ``x2``, to 17
digits. Its answer goes in the blank columns: ``status`` (``ok`` or ``failed``), a ``reason`` for a failure, the
model's ``value``, and the TSE's coefficients :math:`D^\alpha f/\alpha!`, one column per multi-index, named by its
exponents: ``c_1_0`` is :math:`\partial f/\partial x_1` and ``c_2_0`` is :math:`\tfrac12\,\partial^2 f/\partial
x_1^2`. A row fills the columns up to its own order.

3. The other side
-----------------

Whoever runs the model fills in the blanks. Here a short function does it, with SPARROW standing in for your tool:

.. literalinclude:: ../../examples/tutorial_files.py
   :language: python
   :start-after: # [other_side]
   :end-before: # [/other_side]

Your tool replaces the line that computes the coefficients. The column names carry the exponents, so their order
does not matter, and a tool that gives the derivatives :math:`D^\alpha f` themselves can write them in columns named
``d_1_0``, ``d_2_0``, ... instead. A run that fails is marked ``failed``, with its reason. Write the file from a
program or a text editor, not a spreadsheet: a spreadsheet can round the points when it saves, and a point that
differs from the one asked for is refused. The filled file:

.. literalinclude:: ../_static/tutorials/files/returned-01-head.txt
   :language: text

A plain run fills only ``value``.

4. Tell, ask, repeat
--------------------

.. literalinclude:: ../../examples/tutorial_files.py
   :language: python
   :start-after: # [rounds]
   :end-before: # [/rounds]
   :dedent: 4

.. literalinclude:: ../_static/tutorials/files/output.txt
   :language: text
   :lines: 6-11

Each round opens the study from its folder, as a new process would days later, asks for the next runs, and is told
the filled file. ``tell`` keeps a copy of each answer in ``answers/``, and each ``ask`` replays the workflow from the
start against every run told so far, so the folder alone is enough to resume.

.. figure:: ../_static/tutorials/files/requests.png
   :alt: Five panels on the honeycomb function, one per request: the pilot's TSE at the mean and plain runs; then the
         plain runs raised to order 3 and one new TSE; then the new TSEs of the later builds.

   What each request asks for.

Request 2 asks for the first build: the pilot's 15 plain runs again, now at order 3, and one new anchor. A run asked
for at a higher order keeps its id, so a derivative tool that can add derivatives to a finished run only adds them
(``resumable``, the default). Requests 3 to 5 add the anchors of the later builds.

When the workflow finishes, ``ask`` returns None and writes ``result/``: the report in ``summary.json`` and the
surrogate in ``surrogate.npz``, which ``SROM.load`` reads. It is Tutorial 1's surrogate, with the same four builds,
the same 42.2 runs and the same predictions.

5. Runs that come back late or fail
-----------------------------------

Runs rarely all come back together. This second study gets its first build back in part, and its second build meets
a run that fails:

.. literalinclude:: ../../examples/tutorial_files.py
   :language: python
   :start-after: # [rough]
   :end-before: # [/rough]
   :dedent: 4

.. literalinclude:: ../_static/tutorials/files/output.txt
   :language: text
   :lines: 12-19

A file returned in part is fine: its blank rows stay asked for, and the next ``ask`` writes them again under the same
request number. A failed run is dropped: its neighbours take over its cell, the warning names it, and the build's
entry in the report records it with its reason. Here the later builds make up for it, and the workflow still meets
the target at order 3, with 39 cells in 44.4 runs. The run at the mean is the exception: the pilot expands the model
there, so the workflow cannot go on without it.

If the software changes between rounds, a resumed study can compute its points slightly differently. ``ask`` matches
told runs within a tolerance, and raises ``DivergedError`` if the workflow took another path (:doc:`../api/study`).

Where next
----------

- :doc:`../api/study`: the request files, the folder and resuming, in full.
- :doc:`surrogate`: inside the surrogate, with anchors, cells and order chosen by hand.
