"""Tutorial 4: your own C++ code, linked through SPARROW (the friction factor of a pipe, by the Colebrook equation).

Needs a C++ compiler, CMake, and SPARROW's headers: pass --sparrow /path/to/Sparrow or set SPARROW_ROOT.
"""
import argparse
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import numpy as np
import honeycomb_uq as hc

HERE = Path(__file__).resolve().parent
BLUE, ORANGE, GREEN, PURPLE, INK, GREY = "#257de0", "#f47230", "#00b894", "#6a4ce2", "#191919", "#8c8c8c"


# [python_route]
class Exponential:
    """f(x) = exp(x1 + 2 x2), whose TSE is known in closed form: c_alpha = f(a) 2^alpha2 / (alpha1! alpha2!)."""

    def jets(self, x, order):
        x = np.asarray(x, dtype=float)
        scale = [2.0**a2/(math.factorial(a1)*math.factorial(a2)) for a1, a2 in hc.multi_indices(2, order)]
        return np.exp(x[:, 0] + 2*x[:, 1])[:, None]*np.array(scale)
# [/python_route]


def build(sparrow, build_dir):
    """Configure and build examples/cpp_model with CMake, as a reader would; return the library's path."""
    shutil.rmtree(build_dir, ignore_errors=True)
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(filter(None, [str(Path(hc.__file__).parents[1]),
                                                                     os.environ.get("PYTHONPATH")])))
    # [build]
    subprocess.run(["cmake", "-S", str(HERE/"cpp_model"), "-B", str(build_dir), f"-DSPARROW_ROOT={sparrow}",
                    f"-DPython3_EXECUTABLE={sys.executable}"], check=True, capture_output=True, env=env)
    subprocess.run(["cmake", "--build", str(build_dir)], check=True, capture_output=True, env=env)
    # [/build]
    found = [p for p in Path(build_dir).iterdir() if p.name.startswith(("libcolebrook.", "colebrook.")) and
             p.suffix in (".so", ".dylib", ".dll")]
    if len(found) != 1:
        raise RuntimeError(f"expected one colebrook library in {build_dir}, found {found}")
    return found[0]


def run(output_dir, make_plot=True, sparrow=None):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    sparrow = sparrow or os.environ.get("SPARROW_ROOT")
    if not sparrow:
        raise SystemExit("this tutorial needs SPARROW's headers: pass --sparrow /path/to/Sparrow or set SPARROW_ROOT")

    # [drive_python]
    law_small = hc.Independent([hc.Normal(0.0, 0.1)]*2)
    problem_small = hc.problem(law_small, eps=1e-2, P=4, costs=hc.workflow.coefficient_costs(2, 4))
    report, _ = hc.Study(problem_small).drive(Exponential())
    print(f"a model in Python: {report['outcome']} at order {report['final_order']}")
    # [/drive_python]

    library = build(sparrow, output_dir/"build")
    # [load]
    model = hc.CppModel(library)
    print(model.provider_id, "takes", model.dimension, "inputs, TSEs of orders 0 to", model.max_order)
    # [/load]

    # [law]
    law = hc.Independent([hc.Lognormal.from_mean_cv(1e5, 0.2),       # Re, the Reynolds number
                          hc.Lognormal.from_mean_cv(4.5e-4, 0.5)])   # eps/D, the relative roughness
    # [/law]

    # [check]
    x = law.sample(2000, seed=1)
    plain = model.values(x)                                          # the model on doubles
    tse = model.jets(x, 6)
    print("value check:", int(np.sum(plain != tse[:, 0])), "of", len(x), "values differ from the plain runs")
    for i in range(2):                                               # first derivatives, by central differences
        h = 1e-6*x[:, i]
        up, down = x.copy(), x.copy()
        up[:, i] += h
        down[:, i] -= h
        slope = (model.values(up) - model.values(down))/(2*h)
        gap = np.max(np.abs(slope - tse[:, 1+i])/np.abs(tse[:, 1+i]))
        print(f"derivative check, input {i+1}: largest relative gap {gap:.0e}")
    # [/check]

    # [costs]
    print("c(p), timed here:", np.round(hc.workflow.timed_costs(model, x, 6), 1))
    costs = [1.0, 1.3, 1.7, 2.4, 3.3, 5.5, 8.0]                     # timed when this page was written
    print("c(p), used below:", costs)
    print("c(p), Tutorial 1's assumption:", np.round(hc.workflow.measured_costs(2, 6), 2))
    # [/costs]

    # [run]
    problem = hc.problem(law, eps=1e-2, P=6, costs=costs)
    study = hc.Study(problem)
    report, _ = study.drive(model)
    surrogate = study.surrogate
    print(f"outcome: {report['outcome']}, at order {report['final_order']}")
    for b in report["builds"]:
        print(f"build: {b['K']:3d} cells, estimate {b['combined']:.4f}")
    # [/run]

    # [truth]
    fresh = law.sample(200_000, seed=7)
    y = model.values(fresh)
    error = np.sqrt(np.mean((surrogate.predict(fresh) - y)**2))/y.std()
    print(f"true error against {len(fresh)} fresh plain runs: {error:.4f}, against the target {problem.eps}")
    # [/truth]

    # [tie]
    dearer = list(costs)
    dearer[2] = 1.9                                                  # a TSE of order 2, timed 12% dearer
    tie = hc.Study(hc.problem(law, eps=1e-2, P=6, costs=dearer))
    report_tie, _ = tie.drive(model)
    miss = (tie.surrogate.predict(fresh) - y)**2
    far = np.linalg.norm(law.normal_scores(fresh), axis=1) > 3      # inputs beyond 3 standard deviations
    print(f"with c(2) = 1.9: order {report_tie['final_order']}, {report_tie['builds'][-1]['K']} cells, "
          f"estimate {report_tie['builds'][-1]['combined']:.4f}, true error {np.sqrt(miss.mean())/y.std():.4f}; "
          f"{far.mean():.1%} of the inputs, beyond 3 sd, give {miss[far].sum()/miss.sum():.0%} of its squared error")
    # [/tie]

    if make_plot:
        moody_figure(model, law, surrogate, output_dir)
        routes_figure(sparrow, output_dir)
    return {"report": report, "costs": costs, "true_error": error, "tie": report_tie}


def _style(plt):
    plt.rcParams.update({"font.size": 10, "axes.titlesize": 10, "axes.labelsize": 10, "xtick.labelsize": 9,
                         "ytick.labelsize": 9, "legend.fontsize": 9, "axes.spines.top": False,
                         "axes.spines.right": False})


def moody_figure(model, law, surrogate, output_dir):
    """(a) The model as a Moody chart, with the inputs' range; (b) the inputs and the surrogate's anchors."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    _style(plt)
    fig, (left, right) = plt.subplots(1, 2, figsize=(7.5, 3.4), layout="constrained")
    Re = np.logspace(3.7, 7, 300)
    low, high = np.quantile(law.sample(100_000, seed=3)[:, 0], [0.025, 0.975])
    left.axvspan(low, high, color="#eeeeee", lw=0)
    for roughness, colour in ((1e-4, BLUE), (4.5e-4, ORANGE), (2e-3, GREEN)):
        f = model.values(np.column_stack([Re, np.full_like(Re, roughness)]))
        left.semilogx(Re, f, color=colour, lw=2)
        left.text(Re[-1]*1.15, f[-1], f"$\\epsilon/D={roughness:g}$", color=INK, va="center", fontsize=9)
    left.set(xlabel="Reynolds number", ylabel="friction factor $f$", title="(a) The model", xlim=(Re[0], Re[-1]*9))
    draws = law.sample(3000, seed=2)
    anchors = np.asarray(surrogate.input_srom.support)
    right.loglog(draws[:, 0], draws[:, 1], ".", color=GREY, ms=2, label="inputs")
    right.loglog(anchors[:, 0], anchors[:, 1], "o", color=INK, ms=4, label="anchors")
    right.set(xlabel="Reynolds number", ylabel="relative roughness $\\epsilon/D$", title="(b) The inputs")
    handles = [plt.Rectangle((0, 0), 1, 1, color="#eeeeee"), *right.get_legend_handles_labels()[0]]
    fig.legend(handles, ["the inputs' central 95% in Re", "inputs", "the surrogate's anchors"],
               loc="outside lower center", ncol=3, frameon=False)
    fig.savefig(output_dir/"model.png", dpi=150)
    plt.close(fig)


def routes_figure(sparrow, output_dir):
    """The two routes to the TSE: the solver run on SPARROW numbers, and the residual method (colebrook_steps.cpp)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    _style(plt)
    exe = output_dir/"build"/"colebrook_steps"
    subprocess.run([os.environ.get("CXX", "c++"), "-O2", "-std=c++17", "-Wno-psabi", "-I", hc.include_dir(),
                    "-I", str(Path(sparrow)/"include"), "-I", str(HERE/"cpp_model"),
                    str(HERE/"cpp_model"/"colebrook_steps.cpp"), "-o", str(exe)], check=True)
    data = {"iteration": {}, "correction": {}, "stop": {}}
    for line in subprocess.run([str(exe)], check=True, capture_output=True, text=True).stdout.splitlines():
        label, count, *rest = line.split()
        if label == "stop":
            data["stop"][float(count)] = int(rest[0])
        elif label == "reference":
            data["reference"] = np.array(rest, float)
        else:
            data[label][int(count)] = np.array(rest, float)
    ref, degree, floor = data["reference"], hc.multi_indices(2, 6).sum(axis=1), 1e-16

    def errors(c):        # each order's largest error, over the order's largest coefficient
        return {p: np.max(np.abs(c - ref)[degree == p])/np.max(np.abs(ref)[degree == p]) for p in range(7)}
    colours = {0: BLUE, 2: ORANGE, 4: GREEN, 6: PURPLE}               # as in How it works
    fig, (left, right) = plt.subplots(1, 2, figsize=(7.5, 3.4), layout="constrained", sharey=True)
    iterations = sorted(data["iteration"])
    e = [errors(data["iteration"][n]) for n in iterations]
    for p, colour in colours.items():
        left.semilogy(iterations, np.maximum([row[p] for row in e], floor), color=colour, lw=2)
    stops = [left.axvline(data["stop"][tol], color=GREY, lw=1.2, ls=ls,
                          label=f"a test on the value stops, at $10^{{{int(round(np.log10(tol)))}}}$")
             for tol, ls in ((1e-6, "--"), (1e-12, ":"))]
    left.set(xlabel="iterations", ylabel="error, against the order's\nlargest coefficient", xlim=(0, 30),
             title="(a) The solver run on SPARROW numbers")
    corrections = sorted(data["correction"])
    e = [errors(data["correction"][k]) for k in corrections]
    for p, colour in colours.items():
        right.semilogy(corrections, np.maximum([row[p] for row in e], floor), "o-", color=colour, lw=2, ms=5,
                       label=f"order {p}")
    right.set(xlabel="corrections", title="(b) The residual method", xticks=corrections)
    left.set_ylim(0.5*floor, 5)
    handles, labels = right.get_legend_handles_labels()
    fig.legend(handles + stops, labels + [s.get_label() for s in stops], loc="outside lower center", ncol=3,
               frameon=False)
    fig.savefig(output_dir/"routes.png", dpi=150)
    plt.close(fig)
    print("a test on the value stops after", data["stop"][1e-6], "iterations at 1e-6 and", data["stop"][1e-12],
          "at 1e-12")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", default="examples/results/cpp_model")
    parser.add_argument("--sparrow", default=None, help="SPARROW's folder (default: $SPARROW_ROOT)")
    parser.add_argument("--no-plot", action="store_true")
    args = parser.parse_args()
    run(args.output_dir, not args.no_plot, args.sparrow)


if __name__ == "__main__":
    main()
