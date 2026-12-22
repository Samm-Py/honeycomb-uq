Ask-tell studies
==================

A study runs the SROM-TSE workflow without calling the model itself. It asks
for the model runs one step needs, as a list of points (with the derivative
order, and directions for reduced cells), and waits. The runs can be made
anywhere, in any tool, by anyone; their results are told back, and the next
``ask`` returns either the next step's runs or the finished surrogate.

.. code-block:: python

   import honeycomb_uq as hc

   problem = hc.problem(law, eps=1e-2, P=4, costs=[1.0, 1.3, 1.8, 2.6, 3.9])
   study = hc.Study.create("bracket_study", problem)

   request = study.ask()          # writes bracket_study/requests/request-01.csv
   # ... the runs are made and the file's answer columns filled in ...
   study = hc.Study.open("bracket_study")       # days later, a new process
   study.tell("returned/request-01.csv")
   request = study.ask()          # request-02.csv, or None when finished
   surrogate = study.surrogate    # also saved in bracket_study/result/

The study keeps nothing but the runs it asked for and the results it was told.
Each ``ask`` replays the workflow from the start against them, so a study can be
resumed from its folder alone, in a new process, on another day.

The problem
-----------

.. autofunction:: honeycomb_uq.problem

``costs`` are the cost of a TSE of each order in runs, c(0) = 1 being a plain
run. Time them on the derivative tool where possible; the workflow uses them to
choose the order of least cost and to count what a request spends. For a model
Python can call, ``timed_costs`` does the timing:

.. autofunction:: honeycomb_uq.workflow.timed_costs

Where nothing meaningful can be timed, two fallbacks give costs from the number of Taylor coefficients:

.. autofunction:: honeycomb_uq.workflow.coefficient_costs

.. autofunction:: honeycomb_uq.workflow.measured_costs

The batch size ``B`` trades runs for round trips: each build is one request, and a larger
batch rounds each build up to whole batches of anchors.

The study
---------

.. autoclass:: honeycomb_uq.Study
   :members: create, open, ask, tell, result, surrogate, drive

.. autofunction:: honeycomb_uq.study.run_model

.. autoclass:: honeycomb_uq.Run
   :members: coordinates, size

.. autoclass:: honeycomb_uq.Request

.. autoexception:: honeycomb_uq.DivergedError

What a request asks for
-------------------------

One request holds every run one step needs: the first step's TSE at the input
mean, its plain runs and, for reduced cells, the reduction floor's TSEs along
discarded directions; then, per build, the new anchors' TSEs and the higher
orders of anchors kept from earlier steps. A run asked for again at a higher
order keeps its id, so a derivative tool that can add derivatives to a finished
run (``resumable``, the default) only adds them. ``same_point_as`` names an
earlier run at the same point with other directions, whose solution such a tool
can also reuse.

The files
---------

A folder study writes ``requests/request-NN.csv`` for runs in every input and
``requests/request-NN_rR.csv`` for directional runs of rank R, with their
directions in ``requests/request-NN_rR_directions.csv`` (``id``, ``direction``,
``v1`` ... ``vd``, physical units). A request file has one row per run:

``id``
   the run's name, fixed for the study.
``order``
   the TSE order asked for; 0 is a plain run.
``same_point_as``
   an earlier run at the same point, or empty.
``x1`` ... ``xd``
   the point, in physical units, written to 17 digits so it reads back exactly.
``status``, ``reason``
   empty; to be filled with ``ok`` or ``failed`` (and, for a failed run, why).
``value``, ``c_1_0``, ``c_0_1``, ``c_2_0``, ...
   empty; to be filled with the normalized Taylor coefficients
   D^alpha f / alpha! (see :doc:`../MODEL_INTEGRATION`), one column per
   multi-index, named by its exponents, up to the row's order. For a
   directional run the indices run over the directions: the row is the TSE of
   f(x + B t) in t. A column named ``d_1_0`` holds the derivative D^alpha f
   instead, divided by alpha! on reading.

The returned file may be the request file with its blanks filled in, or any CSV
with the columns ``id``, ``status``, ``reason`` and the coefficient columns, in
any order (a program can write them in its own order, each named by its
exponents); ``order`` and ``x1`` ... ``xd`` are checked when present. Without
``order``, a row's order is the highest it gives in full; a row that gives part
of an order is refused, and one answered below the order asked for stays asked
for. A file may be returned in part: rows left blank stay asked for, and
``ask`` returns them again. Rows are matched by ``id``; an unknown id, a point
that differs from the one asked for, a missing coefficient or an unknown status
is refused with the file's line.

.. code-block:: text

   id,status,reason,value,c_1_0,c_0_1,c_2_0,c_1_1,c_0_2
   s1-001,ok,,3.2415,0.0112,-1.73,0.00021,0.0040,0.95
   s1-002,ok,,3.1987,,,,,
   s1-007,failed,Newton did not converge,,,,,,

A failed run follows the workflow's rule for
failed runs (its anchor is dropped and its cell taken over by its neighbours);
its ``reason`` appears in the workflow's warnings and report.

The folder
----------

``study.json``
   the settings (every ``Problem`` field but the model, the draws, the tolerance).
``law.npz``
   the input distribution (built-in distributions).
``requests/``, ``answers/``
   the requests as written and the answers as returned, in the order told.
``environment.json``
   per request, the library version, its compiled extension's digest, numpy,
   scipy, Python and the BLAS threads.
``result/``
   once finished, ``summary.json`` (the workflow's report) and
   ``surrogate.npz`` (load with ``SROM.load``).

``Study.create`` on a folder that already holds the same problem opens it; a
different problem in the same folder is refused.

Resuming and the tolerance
----------------------------

Replay recomputes every step's anchors, directions and decisions, so the points
a resumed study asks for can differ from the recorded ones in the last digits
when the software changed between rounds (changing the BLAS thread count alone
moved them by about 1e-15 on a 120-input case). Told runs are matched within
``tolerance`` (1e-9 by default) in standardized units, each input over its
standard deviation; a changed environment is warned about. If the replay does
not use every told run, the workflow took another path than the one the runs
were asked for, and ``ask`` raises ``DivergedError`` naming the runs, their
distance from the nearest point asked for, and the software recorded when they
were asked for: running in that setup resumes the study.

Limits
------

- One scalar output per study: several quantities of interest need a study
  each.
- Each ``ask`` recomputes the workflow from the start: seconds on small
  problems, about a minute on 120 inputs with reduced cells. Model runs are
  assumed to cost far more.
- A failed first-step node changes the draws behind the reduction floor's
  directions, so some of that step's floor runs are asked for again; the runs
  they replace are recorded in ``superseded.json``.
