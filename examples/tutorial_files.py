"""Tutorial 3: models that run elsewhere, through a study kept in a folder and its request files."""
import argparse
from collections import Counter
import csv
import json
from pathlib import Path
import shutil
import numpy as np
import honeycomb_uq as hc


# [other_side]
def run_requests(request_file, returned_file, model, limit=None):
    """Where the model runs: fill in the blanks of each row of a request file (only the first `limit` rows, if given:
    the runs that have finished), and save the filled file."""
    with open(request_file, newline="") as handle:
        reader = csv.DictReader(handle)
        columns, rows = reader.fieldnames, list(reader)
    for row in rows[:limit]:
        x = np.array([[float(row["x1"]), float(row["x2"])]])
        order = int(row["order"])
        try:
            coefficients = model.jets(x, order)[0]              # your tool here: D^alpha f / alpha! at x
        except RuntimeError as error:
            row["status"], row["reason"] = "failed", str(error)
            continue
        for alpha, c in zip(hc.multi_indices(2, order), coefficients):
            name = "value" if sum(alpha) == 0 else "c_" + "_".join(map(str, alpha))
            row[name] = repr(float(c))                          # every digit
        row["status"] = "ok"
    with open(returned_file, "w", newline="") as handle:
        writer = csv.DictWriter(handle, columns)
        writer.writeheader()
        writer.writerows(rows)
# [/other_side]


class Unlucky:
    """The model, with a solver that fails at one point."""
    def __init__(self, model, fails_at):
        self.model, self.fails_at = model, np.asarray(fails_at)

    def jets(self, x, order):
        if np.allclose(x[0], self.fails_at):
            raise RuntimeError("the solver did not converge")
        return self.model.jets(x, order)


def _head(path, lines=3, width=104):
    """The first lines of a CSV file, cut at `width` characters, for the page."""
    text = Path(path).read_text().splitlines()[:lines]
    return "\n".join(line if len(line) <= width else line[:width]+" ..." for line in text)+"\n"


def run(output_dir, make_plot=True):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    for name in ("honeycomb_study", "returned", "rough_study", "rough_returned"):
        shutil.rmtree(output_dir/name, ignore_errors=True)            # a fresh start on every run
    folder = output_dir/"honeycomb_study"
    model = hc.SparrowModel("honeycomb")                              # stands in for a model run elsewhere

    # [create]
    law = hc.Independent([hc.Normal(0.0, 0.2)]*2)
    problem = hc.problem(law, eps=1e-2, P=6, costs=hc.workflow.measured_costs(2, 6))
    study = hc.Study.create(folder, problem)
    print("the study's folder:", ", ".join(sorted(p.name for p in folder.iterdir())))
    # [/create]

    # [first]
    request = study.ask()
    print(f"request {request.number}: {len(request.runs)} runs, written to {Path(request.files[0]).name}")
    for run in request.runs[:3]:
        print(f"  {run.id}: order {run.order} at x = {run.x}")
    # [/first]
    (output_dir/"request-01-head.txt").write_text(_head(request.files[0]))

    # [rounds]
    returned = output_dir/"returned"
    returned.mkdir()
    asked = []                                         # what each request asked for, for the figure
    while True:
        study = hc.Study.open(folder)                  # each round in a new process, as on another day
        request = study.ask()
        if request is None:                            # finished
            break
        for path in map(Path, request.files):
            run_requests(path, returned/path.name, model)
            study.tell(returned/path.name)
        asked.append(request)
        counts = Counter(run.order for run in request.runs)
        print(f"request {request.number}:", ", ".join(f"{n} at order {p}" for p, n in sorted(counts.items(), reverse=True)))
    report, _ = study.result
    runs = report["first_runs"] + sum(build["new_runs"] for build in report["builds"])
    print(f"{report['outcome']} at order {report['final_order']}: {report['builds'][-1]['K']} cells, {runs:.1f} runs")
    surrogate = hc.SROM.load(folder/"result"/"surrogate.npz")
    # [/rounds]
    (output_dir/"returned-01-head.txt").write_text(_head(returned/"request-01.csv"))

    # [rough]
    rough, rough_returned = output_dir/"rough_study", output_dir/"rough_returned"
    rough_returned.mkdir()
    study = hc.Study.create(rough, problem)
    trouble = {2: "late", 3: "failure"}                # once each: request 2 comes back late, request 3 meets a failure
    while (request := study.ask()) is not None:
        path = Path(request.files[0])
        event = trouble.pop(request.number, None)
        if event == "late":                            # only 10 of its runs have finished
            run_requests(path, rough_returned/path.name, model, limit=10)
        elif event == "failure":                       # the solver fails at its last new anchor
            run_requests(path, rough_returned/path.name, Unlucky(model, request.runs[-1].x))
        else:
            run_requests(path, rough_returned/path.name, model)
        study.tell(rough_returned/path.name)
        print(f"request {request.number}: {len(request.runs)} run(s) asked for")
    rough_report, _ = study.result
    for build in rough_report["builds"]:
        for run in build.get("failed", []):
            print(f"the build of {build['K']} cells dropped the run at {np.round(run['x'], 4)}: {run['reason']}")
    rough_runs = rough_report["first_runs"] + sum(build["new_runs"] for build in rough_report["builds"])
    print(f"{rough_report['outcome']} at order {rough_report['final_order']}: "
          f"{rough_report['builds'][-1]['K']} cells, {rough_runs:.1f} runs")
    # [/rough]

    failed = [run for build in rough_report["builds"] for run in build.get("failed", [])]

    # Checks for the page: the files give Tutorial 1's surrogate, and the folder's saved copy is the study's own.
    direct = hc.Study(problem)
    reference, _ = direct.drive(model)
    reopened = hc.Study.open(folder)
    assert reopened.ask() is None
    points = law.sample(20_000, seed=1)
    saved = surrogate.predict(points)
    summary = {
        "requests": [{"number": r.number, "runs": len(r.runs), "orders": sorted({x.order for x in r.runs}),
                      "ids": [x.id for x in r.runs]} for r in asked],
        "outcome": report["outcome"], "order": report["final_order"],
        "builds": [b["K"] for b in report["builds"]], "runs": float(runs),
        "drive_builds": [b["K"] for b in reference["builds"]],
        "drive_runs": float(reference["first_runs"] + sum(b["new_runs"] for b in reference["builds"])),
        "saved_equals_study": bool(np.array_equal(reopened.surrogate.predict(points), saved)),
        "equals_drive": bool(np.array_equal(direct.surrogate.predict(points), saved)),
        "rough_outcome": rough_report["outcome"], "rough_order": rough_report["final_order"],
        "rough_builds": [b["K"] for b in rough_report["builds"]], "rough_runs": float(rough_runs),
        "rough_failed": [run["reason"] for run in failed],
    }
    (output_dir/"summary.json").write_text(json.dumps(summary, indent=2))
    if make_plot:
        plot(output_dir, asked, law)
    return summary


# ---- figures (not part of the tutorial's excerpts)

BLUE, ORANGE, INK, GREY = "#257de0", "#f47230", "#191919", "#8c8c8c"
EXTENT = 0.75
WAVES = np.array([[1.0, 0.0], [-0.5, np.sqrt(3)/2], [-0.5, -np.sqrt(3)/2]])


def honeycomb(x):
    return np.cos(2*np.pi*np.asarray(x) @ WAVES.T).mean(axis=1)


def plot(output_dir, asked, law):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    plt.rcParams.update({"font.size": 10, "axes.titlesize": 10, "legend.fontsize": 9})
    t = np.linspace(-EXTENT, EXTENT, 301)
    X, Y = np.meshgrid(t, t)
    Z = honeycomb(np.column_stack([X.ravel(), Y.ravel()])).reshape(X.shape)
    fig, axes = plt.subplots(1, len(asked), figsize=(7.5, 2.2), layout="constrained")
    seen = {}
    for i, (ax, request) in enumerate(zip(axes, asked)):
        ax.imshow(Z, extent=(-EXTENT, EXTENT, -EXTENT, EXTENT), origin="lower", cmap="YlOrBr", vmin=-0.5, vmax=1.0,
                  alpha=0.55)
        if seen:
            ax.plot(*np.array(list(seen.values())).T, "o", ms=2.5, color=GREY, alpha=0.8)
        for run in request.runs:
            if run.id in seen:
                ax.plot(*run.x, "o", ms=5.5, mfc="none", mec=ORANGE, mew=1.5)
            elif run.order == 0:
                ax.plot(*run.x, "o", ms=3.5, color=INK)
            else:
                ax.plot(*run.x, "o", ms=5, color=BLUE, mec="white", mew=0.5)
            seen[run.id] = run.x
        ax.set_title(f"({chr(97+i)}) Request {request.number}")
        ax.set(xticks=[], yticks=[], xlim=(-EXTENT, EXTENT), ylim=(-EXTENT, EXTENT), aspect="equal")
    handles = [Line2D([], [], ls="", marker="o", ms=3.5, color=INK, label="plain run"),
               Line2D([], [], ls="", marker="o", ms=5, color=BLUE, mec="white", label="TSE at a new point"),
               Line2D([], [], ls="", marker="o", ms=5.5, mfc="none", mec=ORANGE, mew=1.5,
                      label="higher order at an earlier run"),
               Line2D([], [], ls="", marker="o", ms=2.5, color=GREY, label="asked for before")]
    fig.legend(handles=handles, loc="outside lower center", ncol=4, frameon=False)
    fig.savefig(output_dir/"requests.png", dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", default="examples/results/files")
    parser.add_argument("--no-plot", action="store_true")
    args = parser.parse_args()
    run(args.output_dir, not args.no_plot)


if __name__ == "__main__":
    main()
