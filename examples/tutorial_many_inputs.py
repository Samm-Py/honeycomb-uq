"""Tutorial 5: many inputs, on Tutorial 1's honeycomb function lifted into 20 inputs."""
import argparse
import json
import math
from pathlib import Path
import numpy as np
import honeycomb_uq as hc

D = 20                                             # inputs
BOWL = 0.003                                       # the small term in every input
WAVES = np.array([[1.0, 0.0], [-0.5, np.sqrt(3)/2], [-0.5, -np.sqrt(3)/2]])
WAVE_NUMBER = 2*np.pi


def ridge_basis(d=D):
    """The two directions of the plane: an equal weighting of the inputs and a linear ramp (orthonormal)."""
    # [basis]
    w1 = np.ones(d)/np.sqrt(d)
    w2 = (np.arange(d)-(d-1)/2)/np.sqrt(d*(d*d-1)/12)
    return np.column_stack([w1, w2])
    # [/basis]


def honeycomb_ridge(x):
    """A NumPy copy of SparrowModel("honeycomb_ridge"), for the figures and the checks against the truth."""
    x = np.atleast_2d(x)
    uv = x @ ridge_basis(x.shape[1])
    return np.cos(WAVE_NUMBER*uv @ WAVES.T).mean(axis=1)+BOWL*np.sum(x*x, axis=1)


def field_covariance(d=D, length=0.5, sd_u=0.2):
    """A smooth Gaussian field at d equally spaced points of [0, 1] (squared-exponential kernel, correlation length
    `length`), scaled so that u = w1^T x has standard deviation sd_u, as in Tutorial 1."""
    # [covariance]
    s = np.linspace(0, 1, d)
    C = np.exp(-(s[:, None]-s[None, :])**2/(2*length**2))
    w1 = ridge_basis(d)[:, 0]
    C *= sd_u**2/(w1 @ C @ w1)
    return C+1e-10*np.trace(C)/d*np.eye(d)                # a tiny nugget keeps the law nonsingular
    # [/covariance]


def true_error(surrogate, law, n, seed):
    x = law.sample(n, seed=seed)
    y = honeycomb_ridge(x)
    return float(np.sqrt(np.mean((surrogate.predict(x)-y)**2))/y.std())


def total_runs(report):
    return float(report["first_runs"]+sum(b["new_runs"] for b in report.get("builds", [])))


def run(output_dir, n_samples=200_000, make_plot=True):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    model = hc.SparrowModel("honeycomb_ridge")
    summary = {}

    # 1. Why many inputs are hard.
    # [budget]
    independent = hc.Independent([hc.Normal(0.0, 0.2)]*D)
    budgets = {}
    for law in (hc.Independent([hc.Normal(0.0, 0.2)]*2), independent):
        budget = hc.anchor_budget(law, order=3, gain=10)    # locality at 4 to 64 cells; no model runs
        budgets[law.dimension] = budget
        cells = np.exp((np.log(budget.target_locality)-budget.intercept)/budget.slope)
        print(f"{law.dimension:2d} inputs: d_eff {budget.effective_dimension:.1f}; a tenfold gain over the TSE at "
              f"the mean, at order 3, needs about {float(f'{cells:.2g}'):,.0f} cells")
    # [/budget]
        summary[f"budget_{law.dimension}"] = {"d_eff": budget.effective_dimension, "counts": list(budget.counts),
                                               "locality": list(budget.locality),
                                               "cells": float(cells), "message": budget.message}

    # [orders]
    orders = np.arange(9)
    coefficients = {}
    for d, budget in budgets.items():    # the same fit: a tenfold gain at order p needs locality 10^(-2/(p+1))
        cells = np.exp((np.log(10.0**(-2/(orders+1)))-budget.intercept)/budget.slope)
        coefficients[d] = cells*np.array([math.comb(d+p, p) for p in orders])    # over all cells' TSEs
    fewest = [f"{float(f'{c.min():.2g}'):,.0f} at order {c.argmin()} ({d} inputs)" for d, c in coefficients.items()]
    print("fewest coefficients over all cells, orders 0-8:", ", ".join(fewest))
    # [/orders]
    for d, c in coefficients.items():
        summary[f"budget_{d}"]["coefficients"] = [float(v) for v in c]

    # 2. The law varies along few directions: correlated inputs, reduced cells.
    # [field]
    field = hc.MultivariateNormal(np.zeros(D), field_covariance())
    share = np.cumsum(np.linalg.eigvalsh(field.covariance)[::-1])/np.trace(field.covariance)
    print("inputs' variance in 1 to 4 directions:", np.round(share[:4], 3),
          f"d_eff {hc.anchor_budget(field).effective_dimension:.1f}")
    # [/field]
    summary["field_share"] = list(map(float, share))

    # [rank]
    for rank in (2, 3):
        problem = hc.problem(field, eps=1e-2, P=6, costs=hc.workflow.measured_costs(D, 6, rank=rank), rank=rank)
        study = hc.Study(problem)
        report, _ = study.drive(model)
        line = f"rank {rank}: {report['outcome']}, floor {report['floor_red']:.4f}"
        if report["outcome"] == "accepted":
            line += (f", order {report['final_order']}, {report['builds'][-1]['K']} cells, "
                     f"estimate {report['builds'][-1]['combined']:.4f}")
        print(f"{line}; {total_runs(report):.1f} runs")
    # [/rank]
        entry = {"outcome": report["outcome"], "floor": float(report["floor_red"]), "runs": total_runs(report)}
        if report["outcome"] == "accepted":
            entry.update(order=report["final_order"], builds=[b["K"] for b in report["builds"]],
                         estimate=float(report["builds"][-1]["combined"]),
                         true_error=true_error(study.surrogate, field, n_samples, 2))
            print(f"true error {entry['true_error']:.4f}")
        summary[f"rank_{rank}"] = entry

    # 3. The response varies along few directions: an active subspace, supplied directions.
    # [active]
    mean = hc.InputSROM(np.zeros((1, D)), [1.0])
    selection = hc.ActiveSubspace(gradient_samples=200, seed=0).select(mean, independent, model)
    B = selection.bases[0]                             # 20 x 2: the directions found
    print(f"active subspace: rank {selection.diagnostics['rank']}, eigenvalues",
          np.array2string(np.array(selection.diagnostics["eigenvalues"][:4]), precision=3))
    # [/active]
    Q = np.linalg.qr(B)[0]
    angle = float(np.degrees(np.arccos(min(1.0, np.linalg.svd(Q.T @ ridge_basis())[1].min()))))
    print(f"largest angle to the true plane {angle:.2f} degrees, "
          f"predicted floor {selection.diagnostics['floor_at_rank']:.4f}")

    # [supplied]
    costs = hc.workflow.measured_costs(D, 6, rank=2)
    problem = hc.problem(independent, eps=1e-2, P=6, costs=costs, directions=selection)
    study = hc.Study(problem)
    report, _ = study.drive(model)
    print(f"supplied directions: {report['outcome']}, order {report['final_order']}, "
          f"{report['builds'][-1]['K']} cells, estimate {report['builds'][-1]['combined']:.4f}, "
          f"floor {report['floor_red']:.4f}; {total_runs(report):.1f} runs")
    # [/supplied]
    surrogate = study.surrogate
    error = true_error(surrogate, independent, n_samples, 2)
    print(f"true error {error:.4f}")

    # [seeds]
    seeds = [(report, error)]
    for seed in range(1, 5):
        study = hc.Study(hc.problem(independent, eps=1e-2, P=6, costs=costs, directions=selection, seed=seed))
        other, _ = study.drive(model)
        seeds.append((other, true_error(study.surrogate, independent, n_samples, 2)))
    estimates = [r["builds"][-1]["combined"] for r, _ in seeds]
    errors = [e for _, e in seeds]
    print(f"seeds 0-4: estimates {min(estimates):.4f}-{max(estimates):.4f}, "
          f"true errors {min(errors):.4f}-{max(errors):.4f}, {sum(e > 1e-2 for e in errors)} of 5 over the target")
    # [/seeds]
    summary["active"] = {"rank": selection.diagnostics["rank"],
                         "eigenvalues": list(map(float, selection.diagnostics["eigenvalues"])),
                         "predicted_floor": float(selection.diagnostics["floor_at_rank"]), "angle": angle,
                         "evaluations": selection.diagnostics["model_evaluations"]}
    summary["supplied"] = {"outcome": report["outcome"], "order": report.get("final_order"),
                           "builds": [b["K"] for b in report["builds"]],
                           "estimate": float(report["builds"][-1]["combined"]), "floor": float(report["floor_red"]),
                           "true_error": error, "runs": total_runs(report)}
    summary["seeds"] = [{"outcome": r["outcome"], "order": r.get("final_order"), "K": r["builds"][-1]["K"],
                         "estimate": float(r["builds"][-1]["combined"]), "floor": float(r["floor_red"]),
                         "true_error": float(e), "runs": total_runs(r)} for r, e in seeds]
    (output_dir/"summary.json").write_text(json.dumps(summary, indent=2))
    if make_plot:
        plot(output_dir, summary, surrogate, B)
    return summary


# ---- figures (not part of the tutorial's excerpts)

BLUE, ORANGE, INK, GREY = "#257de0", "#f47230", "#191919", "#8c8c8c"


def _style(plt):
    plt.rcParams.update({"font.size": 10, "axes.titlesize": 10, "axes.labelsize": 10, "xtick.labelsize": 9,
                         "ytick.labelsize": 9, "legend.fontsize": 9, "axes.spines.top": False,
                         "axes.spines.right": False})


def plot(output_dir, summary, surrogate, B):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    _style(plt)
    W = ridge_basis()

    # 1. The budget: locality against cells, and the coefficients a tenfold gain needs at each order.
    fig, (left, right) = plt.subplots(1, 2, figsize=(7.5, 3.4), layout="constrained")
    for d, color in ((2, BLUE), (D, ORANGE)):
        b = summary[f"budget_{d}"]
        left.loglog(b["counts"], b["locality"], "o-", color=color, lw=2, ms=5,
                    label=f"{d} inputs: $d_\\mathrm{{eff}}$ = {b['d_eff']:.1f}")
        c = np.array(b["coefficients"])
        fewest = int(c.argmin())
        right.semilogy(np.arange(len(c)), c/c[fewest], "o-", color=color, lw=2, ms=5)
        right.plot([fewest], [1], "o", ms=11, mfc="none", mec=color, mew=1.5)
        e = int(np.floor(np.log10(c[fewest])))
        count = f"{c[fewest]:.0f}" if e < 4 else f"${c[fewest]/10**e:.1f}\\times10^{{{e}}}$"
        right.annotate(f"fewest: {count}", (fewest, 1), xytext=(0, -16), textcoords="offset points", ha="center",
                       va="top", color=color, fontsize=9)
    left.set(xlabel="cells $K$", ylabel="mean squared distance to the anchor\nrelative to the distance to the mean",
             title="(a) How fast the cells shrink")
    left.set_xticks(summary["budget_2"]["counts"], [str(k) for k in summary["budget_2"]["counts"]])
    left.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())    # only the counts on the x axis
    right.set_ylim(0.45, 100)                         # each curve's own minimum at 1; the 20-input curve starts above
    right.set(xlabel="order $p$", ylabel="coefficients over all cells,\nrelative to the fewest",
              title="(b) Coefficients for a tenfold gain")
    right.set_xticks(np.arange(len(summary["budget_2"]["coefficients"])))
    fig.legend(*left.get_legend_handles_labels(), loc="outside lower center", ncol=2, frameon=False)
    fig.savefig(output_dir/"budget.png", dpi=150)
    plt.close(fig)

    # 2. The field: draws of the 20 inputs, and the variance by direction.
    field = hc.MultivariateNormal(np.zeros(D), field_covariance())
    fig, (left, right) = plt.subplots(1, 2, figsize=(7.5, 3.0), layout="constrained")
    draws = field.sample(5, seed=4)
    for x in draws:
        left.plot(np.arange(1, D+1), x, "o-", ms=3, lw=1.2)
    left.set(xlabel="input $i$", ylabel="$x_i$", title="(a) Five draws of the 20 inputs")
    left.set_xticks([1, 5, 10, 15, 20])
    share = np.array(summary["field_share"])
    single = np.diff(np.concatenate([[0], share]))
    right.bar(np.arange(1, 9), single[:8], color=[BLUE]*3+["#c9c9c9"]*5, width=0.7)
    right.set_yscale("log")
    right.set(xlabel="direction", ylabel="share of the inputs' variance", title="(b) Variance by direction")
    right.set_xticks(np.arange(1, 9))
    fig.savefig(output_dir/"field.png", dpi=150)
    plt.close(fig)

    # 3. The prisms (a schematic).
    _prisms(plt, output_dir/"prisms.png")
    anchors = surrogate.input_srom.support @ W        # the anchors' plane coordinates (u, v)

    # 4. The active subspace and the cells in the plane.
    fig, (left, right) = plt.subplots(1, 2, figsize=(7.5, 3.4), layout="constrained",
                                      gridspec_kw={"width_ratios": [1.1, 1]})
    ev = np.array(summary["active"]["eigenvalues"])
    left.bar(np.arange(1, D+1), ev/ev.sum(), color=[BLUE]*2+["#c9c9c9"]*(D-2), width=0.7)
    left.set_yscale("log")
    left.set(xlabel="direction", ylabel="share of $E[\\nabla f\\,\\nabla f^T]$",
             title="(a) Two directions carry the response")
    left.set_xticks([1, 5, 10, 15, 20])
    extent = 0.75
    t = np.linspace(-extent, extent, 301)
    U, V = np.meshgrid(t, t)
    plane = np.column_stack([U.ravel(), V.ravel()]) @ W.T
    right.imshow(honeycomb_ridge(plane).reshape(U.shape), extent=(-extent, extent, -extent, extent), origin="lower",
                 cmap="YlOrBr", vmin=-0.5, vmax=1.0)
    _cells(right, anchors, extent)
    right.plot(*anchors.T, "o", ms=3, color=INK)
    right.set(xlabel="$u = w_1^T x$", ylabel="$v = w_2^T x$", title=f"(b) {len(anchors)} cells in the plane")
    right.set_aspect("equal")
    right.set_xticks([-0.5, 0, 0.5])
    right.set_yticks([-0.5, 0, 0.5])
    fig.savefig(output_dir/"active.png", dpi=150)
    plt.close(fig)


def _cells(ax, anchors, extent):
    from scipy.spatial import Voronoi, voronoi_plot_2d
    far = 10*extent
    frame = np.array([[far, far], [far, -far], [-far, far], [-far, -far]])
    voronoi_plot_2d(Voronoi(np.vstack([anchors, frame])), ax=ax, show_points=False, show_vertices=False,
                    line_colors=INK, line_width=0.8, line_alpha=0.8)
    ax.set_xlim(-extent, extent)
    ax.set_ylim(-extent, extent)


def _prisms(plt, path):
    """A schematic: anchors on a hexagonal lattice in the plane of the kept directions, their cells filled on the plane,
    and the cells' prisms along a discarded direction as wireframe; a point x off the plane and its projection Px share
    a cell."""
    from mpl_toolkits.mplot3d import proj3d
    from mpl_toolkits.mplot3d.art3d import Line3DCollection, Poly3DCollection
    honey, edge, height = "#f2b134", "#a8730c", 1.3
    centres = [np.zeros(2)]+[np.array([np.cos(a), np.sin(a)]) for a in np.arange(6)*np.pi/3]

    def hexagon(c):
        a = np.pi/6+np.arange(6)*np.pi/3
        return c+np.column_stack([np.cos(a), np.sin(a)])/np.sqrt(3)

    hexes = [hexagon(c) for c in centres]
    corners = np.unique(np.round(np.vstack(hexes), 9), axis=0)            # each shared corner once
    sides = {tuple(sorted([tuple(np.round(h[i], 9)), tuple(np.round(h[i-1], 9))])) for h in hexes for i in range(6)}
    fig = plt.figure(figsize=(5.4, 4.6))
    ax = fig.add_axes([0, 0, 1, 1], projection="3d", computed_zorder=False)    # drawn in the order given
    ax.set(xlim=(-1.6, 1.6), ylim=(-1.6, 1.6), zlim=(-height, height))
    ax.set_box_aspect((1, 1, 0.85))
    ax.set_axis_off()
    ax.view_init(elev=24, azim=-60)

    def wire(end, zorder, alpha):
        """The prisms' edges from the plane to `end`, and their rims there."""
        segments = [[(*v, 0.), (*v, end)] for v in corners]+[[(*a, end), (*b, end)] for a, b in sides]
        ax.add_collection3d(Line3DCollection(segments, colors=edge, linewidths=0.7, alpha=alpha, zorder=zorder))

    wire(-height, 1, 0.35)                                                # below the plane, behind it
    ax.add_collection3d(Poly3DCollection([[(*q, 0.) for q in h] for h in hexes], facecolor=honey, alpha=0.55,
                                         edgecolor=INK, linewidth=1.1, zorder=2))
    wire(height, 3, 0.6)                                                  # above the plane, in front of it
    ax.scatter(*np.array(centres).T, np.zeros(len(centres)), color=BLUE, s=24, depthshade=False, zorder=4)

    fig.canvas.draw()

    def screen(q):
        return np.array(proj3d.proj_transform(*q, ax.get_proj())[:2])

    c = min(centres, key=lambda c: screen((*c, 0.))[1])                  # the front cell: its column stands clear
    toward_viewer, rightward = np.array([0.5, -np.sqrt(3)/2]), np.array([np.sqrt(3)/2, 0.5])
    x, z = c+0.24*toward_viewer+0.04*rightward, -0.85                    # Px between the anchor and the front edge
    ax.plot([x[0]]*2, [x[1]]*2, [z, 0], color=ORANGE, lw=1.4, ls=(0, (3, 2)), zorder=1.5)    # below the plane
    ax.scatter([x[0]], [x[1]], [z], color=ORANGE, s=26, depthshade=False, zorder=6)
    ax.scatter([x[0]], [x[1]], [0], color=ORANGE, s=12, depthshade=False, zorder=6)
    ax.text(x[0]+0.12, x[1], z, "$x$", color=INK, zorder=7, va="center")
    ax.text(x[0]+0.14, x[1], 0.02, "$Px$", color=INK, zorder=7, va="bottom")

    key = fig.add_axes([0.0, 0.02, 0.24, 0.24])                           # the three directions as the view draws them
    key.set_axis_off()
    key.set(xlim=(-0.2, 1.3), ylim=(-0.3, 1.2), aspect="equal")
    origin = screen((0., 0., 0.))
    unit = np.hypot(*(screen((0.6, 0., 0.))-origin))
    for d, label in (((0.6, 0., 0.), "$t_1$"), ((0., 0.6, 0.), "$t_2$"), ((0., 0., 0.6), "a discarded\ndirection")):
        v = 0.75*(screen(d)-origin)/unit
        key.annotate("", xy=v, xytext=(0, 0), arrowprops=dict(arrowstyle="-|>", color=INK, lw=1))
        key.text(*(1.18*v), label, color=INK, ha="center", va="center", fontsize=9)
    fig.savefig(path, dpi=150, bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", default="examples/results/many_inputs")
    parser.add_argument("--n-samples", type=int, default=200_000)
    parser.add_argument("--no-plot", action="store_true")
    args = parser.parse_args()
    run(args.output_dir, args.n_samples, not args.no_plot)


if __name__ == "__main__":
    main()
