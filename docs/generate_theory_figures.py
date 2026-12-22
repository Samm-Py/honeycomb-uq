"""Draw the figures of docs/how_it_works.rst with the library itself.

Run from the repository root: PYTHONPATH=python python docs/generate_theory_figures.py

The figures use the honeycomb function of the workflow tutorial, or its slice through the mean,
g(x) = (cos 2 pi x + 2 cos pi x)/3, whose Taylor coefficients are written out below. They explain the method; they
are not results.
"""
import dataclasses
import math
import os
from pathlib import Path
import tempfile

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir())/"honeycomb_uq_mpl"))
import honeycomb_uq as hc                                                # noqa: E402
from honeycomb_uq import workflow                                        # noqa: E402

OUT = ROOT/"docs"/"_static"/"how_it_works"
BLUE, ORANGE, INK, GREY = "#257de0", "#f47230", "#191919", "#8c8c8c"


class Slice:
    """g(x) = (cos 2 pi x + 2 cos pi x)/3, the honeycomb function along x2 = 0, with exact Taylor coefficients."""

    def values(self, x):
        x = np.asarray(x, float)[:, 0]
        return (np.cos(2*np.pi*x)+2*np.cos(np.pi*x))/3

    def jets(self, x, order):
        x = np.asarray(x, float)[:, 0]
        return np.stack([((2*np.pi)**j*np.cos(2*np.pi*x+j*np.pi/2)+2*np.pi**j*np.cos(np.pi*x+j*np.pi/2))
                         / (3*math.factorial(j)) for j in range(order+1)], axis=1)


def _style(plt):
    plt.rcParams.update({"font.size": 10, "axes.titlesize": 10, "axes.labelsize": 10, "xtick.labelsize": 9,
                         "ytick.labelsize": 9, "legend.fontsize": 9, "axes.spines.top": False,
                         "axes.spines.right": False})


def taylor(coefficients, centre, x, order):
    return sum(coefficients[j]*(x-centre)**j for j in range(order+1))


def surrogate(plt):
    """The surrogate on the slice: the same eight anchors carrying TSEs of order 0 (a constant per cell, the classical
    SROM's picture) and of order 2."""
    sigma, K = 0.2, 8
    law = hc.Independent([hc.Normal(0.0, sigma)])
    inp = hc.coverage_anchors(law, K, power=3.0, seed=0)
    anchors = np.asarray(inp.support)[:, 0]
    x = np.linspace(-3.6*sigma, 3.6*sigma, 1500)
    f = Slice().values(x[:, None])
    draws = law.sample(400_000, seed=9)
    fx = Slice().values(draws)
    order_ = np.sort(anchors)
    edges = (order_[1:]+order_[:-1])/2
    fig, axes = plt.subplots(1, 2, figsize=(7.5, 3.3), layout="constrained", sharey=True)
    errors = {}
    for ax, p, title in ((axes[0], 0, "(a) Order 0: a constant per cell"), (axes[1], 2, "(b) Order 2: a TSE per cell")):
        s = hc.SROM.from_jets(inp, Slice().jets(inp.support, p), order=p, distribution=law)
        y = s.predict(x[:, None])
        errors[p] = float(np.sqrt(np.mean((s.predict(draws)-fx)**2))/fx.std())
        for i, (lo, hi) in enumerate(zip(np.concatenate([[x[0]], edges]), np.concatenate([edges, [x[-1]]]))):
            if i % 2:
                ax.axvspan(lo, hi, color="#f2f2f2", lw=0)
        ax.plot(x, f, color=ORANGE, lw=2.5, label="model")
        bx, by = _broken(x, y, edges)
        ax.plot(bx, by, color=BLUE, lw=1.6, label="surrogate")
        ax.plot(anchors, Slice().values(anchors[:, None]), "o", color=INK, ms=4.5, label="anchors")
        ax.set(xlabel="$x$", title=f"{title}\nRMS error {errors[p]:.3f} of the output's spread")
    axes[0].set_ylabel("$g(x)$")
    axes[0].set_ylim(-0.6, 1.1)
    handles, labels = axes[1].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=3, frameon=False)
    fig.savefig(OUT/"surrogate.png", dpi=150)
    plt.close(fig)
    return errors


def _broken(x, y, edges):
    """x and y with a NaN at each cell edge, so that a line plot does not join neighbouring cells' pieces."""
    cut = np.searchsorted(x, edges)
    return np.insert(x, cut, np.nan), np.insert(y, cut, np.nan)


def anchors_figure(plt):
    """Sixteen coverage anchors on a standard normal in two inputs at powers q = 2, 4 and 8, with their cells and the
    cap a 1% target sets."""
    from scipy import stats
    from scipy.spatial import Voronoi, voronoi_plot_2d
    law = hc.Independent([hc.Normal(0.0, 1.0)]*2)
    alpha = workflow.cap_for(1e-2, law)
    radius = float(stats.chi(2).isf(alpha))
    extent = 5.6
    angle = np.linspace(0, 2*np.pi, 300)
    fig, axes = plt.subplots(1, 3, figsize=(7.5, 2.9), layout="constrained")
    spread = {}
    for ax, q in zip(axes, (2, 4, 8)):
        inp = hc.coverage_anchors(law, 16, power=float(q), seed=0, cap=alpha)
        a = np.asarray(inp.support)
        spread[q] = float(np.max(np.linalg.norm(a, axis=1)))
        for r in (1, 2, 3):
            ax.plot(r*np.cos(angle), r*np.sin(angle), color=GREY, lw=0.7, ls=(0, (3, 2)))
        ax.plot(radius*np.cos(angle), radius*np.sin(angle), color=BLUE, lw=1.2, label="cap")
        far = 20*extent
        voronoi_plot_2d(Voronoi(np.vstack([a, [[far, far], [far, -far], [-far, far], [-far, -far]]])), ax=ax,
                        show_points=False, show_vertices=False, line_colors=INK, line_width=0.7, line_alpha=0.6)
        ax.plot(*a.T, "o", color=INK, ms=4)
        ax.set_xlim(-extent, extent)
        ax.set_ylim(-extent, extent)
        ax.set_aspect("equal")
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_visible(True)
            spine.set_linewidth(0.8)
        ax.set_title(f"$q = {q}$")
    axes[0].text(0, radius-0.3, "cap", color=BLUE, ha="center", va="top", fontsize=9)
    fig.savefig(OUT/"anchors.png", dpi=150)
    plt.close(fig)
    return {"cap_radius": radius, "farthest_anchor": spread}


def cross_check_figure(plt):
    """The cross-check on the slice, with the surrogate figure's eight anchors at order 1: (a) one cell's TSE reaching
    to its two nearest anchors, and its misses there; (b) every cell's error model against the true error. The estimate
    is computed here as in workflow.cross_check, and checked against it."""
    sigma, K, p = 0.2, 8, 1
    law = hc.Independent([hc.Normal(0.0, sigma)])
    inp = hc.coverage_anchors(law, K, power=3.0, seed=0)
    a = np.asarray(inp.support)[:, 0]
    rows = Slice().jets(inp.support, p)
    vals = rows[:, 0]
    s = hc.SROM.from_jets(inp, rows, order=p, distribution=law)
    draws = law.sample(400_000, seed=9)
    cells = np.argmin(np.abs(draws[:, :1]-a[None, :]), axis=1)
    share = np.bincount(cells, minlength=K)/len(draws)

    def tse(k, x):
        return taylor(rows[k], a[k], x, p)
    near = [np.argsort(np.abs(a-a[k]))[1:3] for k in range(K)]        # the 2d = 2 nearest anchors
    theta = np.array([np.sqrt(np.mean((np.abs(tse(k, a[n])-vals[n])/np.abs(a[n]-a[k])**(p+1))**2))
                      for k, n in enumerate(near)])
    r = np.abs(draws[:, 0]-a[cells])
    sigma_hat = float(np.sqrt(share @ (vals-share @ vals)**2))
    e = float(np.sqrt(np.sum(theta[cells]**2*r**(2*(p+1)))/len(draws))/sigma_hat)
    state = {"anchors": inp.support, "rows": list(rows), "bases": None, "order": p}
    reference, _ = workflow.cross_check(state, draws, cells, np.full(len(draws), 1/len(draws)),
                                        workflow.metric(law), "dimension")
    assert abs(e-reference) < 1e-9*reference, (e, reference)
    fx = Slice().values(draws)
    true = float(np.sqrt(np.mean((s.predict(draws)-fx)**2))/fx.std())

    x = np.linspace(-3.6*sigma, 3.6*sigma, 1500)
    f = Slice().values(x[:, None])
    order_ = np.sort(a)
    edges = (order_[1:]+order_[:-1])/2
    k = int(np.argsort(a)[5])                                           # a cell on the slope, right of the peak
    lo, hi = a[near[k]].min(), a[near[k]].max()
    fig, (left, right) = plt.subplots(1, 2, figsize=(7.5, 3.5), layout="constrained")
    cell_lo = max([v for v in edges if v < a[k]], default=x[0])
    cell_hi = min([v for v in edges if v > a[k]], default=x[-1])
    left.axvspan(cell_lo, cell_hi, color="#f2f2f2", lw=0)
    left.plot(x, f, color=ORANGE, lw=2.5, label="model")
    reach = np.linspace(lo-0.02, hi+0.02, 400)
    left.plot(reach, tse(k, reach), color=BLUE, lw=1.6, label="the cell's TSE")
    left.vlines(a[near[k]], tse(k, a[near[k]]), vals[near[k]], color=INK, lw=1.2, label="misses")
    left.plot(a, vals, "o", color=INK, ms=4.5, label="runs")
    left.plot([a[k]], [vals[k]], "o", color=BLUE, ms=7, mec="white", mew=0.8)
    left.set_xlim(lo-0.12, hi+0.12)
    left.set_ylim(min(f[(x > lo-0.12) & (x < hi+0.12)].min(), tse(k, reach).min())-0.05,
                  max(f[(x > lo-0.12) & (x < hi+0.12)].max(), tse(k, reach).max())+0.05)
    left.set(xlabel="$x$", ylabel="$g(x)$", title="(a) One cell's TSE at its neighbours")
    left.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2, frameon=False)
    y = s.predict(x[:, None])
    bx, by = _broken(x, np.abs(y-f), edges)
    right.semilogy(bx, np.maximum(by, 1e-5), color=ORANGE, lw=2.5, label="true error")
    kx = np.argmin(np.abs(x[:, None]-a[None, :]), axis=1)
    mx, my = _broken(x, theta[kx]*np.abs(x-a[kx])**(p+1), edges)
    right.semilogy(mx, np.maximum(my, 1e-5), color=BLUE, lw=1.5, label="model $\\theta_k r^{2}$")
    right.set_ylim(1e-4, 1)
    right.set(xlabel="$x$", ylabel="pointwise error", title="(b) Every cell's error, estimated")
    for v in edges:
        right.axvline(v, color="#d9d9d9", lw=0.8, zorder=0)
    right.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2, frameon=False)
    fig.savefig(OUT/"cross_check.png", dpi=150)
    plt.close(fig)
    return {"estimate": e, "workflow_cross_check": reference, "true_rms": true}


def rate_figure(plt):
    """The error against the number of cells on the tutorial's problem (the honeycomb function, independent N(0, 0.2^2)
    inputs) for orders 0, 2, 4 and 6, without a cap, against the predicted slopes. (With the workflow's cap for a 1%
    target, alpha = 6.25e-6, orders 4 and 6 level off at the error beyond it, about 4e-4: the floor of
    how_it_works.rst's "Refining and stopping"; `floor` below measures it.)"""
    law = hc.Independent([hc.Normal(0.0, 0.2)]*2)
    model = hc.SparrowModel("honeycomb")
    d_eff = hc.anchor_budget(law, seed=0).effective_dimension
    draws = law.sample(200_000, seed=5)
    waves = np.array([[1.0, 0.0], [-0.5, np.sqrt(3)/2], [-0.5, -np.sqrt(3)/2]])
    f = np.cos(2*np.pi*draws @ waves.T).mean(axis=1)
    counts = np.array([8, 16, 32, 64, 128])
    colours = {0: BLUE, 2: ORANGE, 4: "#00b894", 6: "#6a4ce2"}     # the palette's slots 1, 2, 3 and 7
    fig, ax = plt.subplots(figsize=(5.6, 3.6), layout="constrained")
    errors = {}
    for p, colour in colours.items():
        e = np.array([np.sqrt(np.mean((hc.SROM.fit(law, size=int(K), model=model, order=p,
                                                    optimizer_options={"cap": None}).predict(draws)-f)**2))/f.std()
                      for K in counts])
        errors[p] = e.tolist()
        ax.loglog(counts, e, "o-", color=colour, lw=2, ms=5)
        ax.loglog(counts, e[0]*(counts/counts[0])**(-(p+1)/d_eff), color=colour, lw=1, ls="--", alpha=0.7)
        nudge = 1.0
        ax.text(counts[-1]*1.12, e[-1]*nudge, f"order {p}", color=INK, va="center", fontsize=9)
    ax.set_ylim(1e-7, 1.5)
    ax.set_xlim(6, 260)
    ax.set_xticks(counts, [str(K) for K in counts])
    ax.minorticks_off()
    ax.set(xlabel="cells $K$", ylabel="RMS error / $\\sigma_Y$")
    ax.plot([], [], color=GREY, lw=1, ls="--", label="predicted, $K^{-(p+1)/d_\\mathrm{eff}}$")
    ax.plot([], [], color=GREY, lw=2, marker="o", ms=5, label="measured")
    ax.legend(loc="lower left", frameon=False)
    fig.savefig(OUT/"rate.png", dpi=150)
    plt.close(fig)
    alpha = workflow.cap_for(1e-2, law)
    floor = float(np.sqrt(np.mean((hc.SROM.fit(law, size=128, model=model, order=6, optimizer_options={"cap": alpha})
                                   .predict(draws)-f)**2))/f.std())
    return {"d_eff": d_eff, "errors": errors, "floor_with_cap_of_1%_target": floor}


def pilot(plt):
    """The pilot on the slice, in two figures: (1) the TSE at the mean of order 2, its misses at the plain runs, and the
    estimator's error model through them; (2) the two estimates by order, and the shifted expansion an early exit
    delivers, at order 2."""
    sigma, eps, P, p = 0.1, 1e-2, 6, 2
    law = hc.Independent([hc.Normal(0.0, sigma)])
    problem = dataclasses.replace(hc.problem(law, eps=eps, P=P, costs=workflow.measured_costs(1, P)), model=Slice())
    g = workflow.go_no_go(problem, workflow.law_draws(law, 100_000, 0))
    anchors, values, jet = np.asarray(g["anchors"])[:, 0], np.asarray(g["values"]), np.asarray(g["jet"])
    k_mean = g["k_mean"]
    runs = np.arange(len(anchors)) != k_mean
    order = np.argsort(anchors)
    edges = np.concatenate([[-np.inf], (anchors[order][1:]+anchors[order][:-1])/2, [np.inf]])   # the pilot's cells

    def cell(x):                                     # in one input, the nearest anchor in any metric
        return order[np.searchsorted(edges, x)-1]

    # The estimator's model of the error in cell k: m_k (r/r_k)^(p+1), through the miss m_k at r_k; the mean's cell
    # takes the probability-weighted average remainder, as workflow.go_no_go does.
    draws = law.sample(400_000, seed=9)[:, 0]
    share = np.bincount(cell(draws), minlength=len(anchors))/len(draws)
    miss = np.abs(taylor(jet, 0.0, anchors, p)-values)
    r = np.abs(anchors)
    theta = np.zeros(len(anchors))
    theta[runs] = miss[runs]/r[runs]**(p+1)
    theta[k_mean] = share[runs] @ theta[runs]/share[runs].sum()

    x = np.linspace(-3.6*sigma, 3.6*sigma, 1200)
    f = Slice().values(x[:, None])
    T = taylor(jet, 0.0, x, p)
    k = cell(x)

    # Figure 1: misses, and the error model through them.
    fig, (left, right) = plt.subplots(1, 2, figsize=(7.5, 3.5), layout="constrained")
    left.plot(x, f, color=ORANGE, lw=2.5, label="model")
    left.plot(x, T, color=BLUE, lw=1.5, ls="--", label="TSE at the mean, order 2")
    left.vlines(anchors[runs], taylor(jet, 0.0, anchors[runs], p), values[runs], color=INK, lw=1.2, label="misses")
    left.plot(anchors[runs], values[runs], "o", color=INK, ms=4.5, label="plain runs")
    left.plot([0], [jet[0]], "*", color=BLUE, ms=11, mec="white", mew=0.6)
    left.set_ylim(-0.35, 1.1)
    left.set(xlabel="$x$", ylabel="$g(x)$", title="(a) The TSE at the mean misses the runs")
    left.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2, frameon=False)
    right.plot(x, np.abs(f-T), color=ORANGE, lw=2.5, label="true error of the TSE")
    for j in range(len(anchors)):                    # one piece per cell
        inside = k == j
        right.plot(x[inside], theta[j]*np.abs(x[inside])**(p+1), color=BLUE, lw=1.5,
                   label="model $\\theta_k r^{3}$, per cell" if j == order[0] else None)
    right.plot(anchors[runs], miss[runs], "o", color=INK, ms=4.5, label="misses")
    right.set(xlabel="$x$", ylabel="pointwise error", title="(b) The misses, extended by $r^{p+1}$")
    right.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2, frameon=False)
    fig.savefig(OUT/"pilot_estimate.png", dpi=150)
    plt.close(fig)

    # Figure 2: the two estimates by order; the shifted expansion of order 2.
    fig, (left, right) = plt.subplots(1, 2, figsize=(7.5, 3.5), layout="constrained")
    orders = np.arange(P+1)
    sizes = np.asarray(g["sizes"])
    even = (sizes > 1e-12) & (orders >= 1)            # odd terms vanish (the slice is even); order 0 is no check
    left.semilogy(orders, g["e"], "o-", color=BLUE, lw=2, ms=6, label="error estimate $e_p$")
    left.semilogy(orders[even], sizes[even], "s", color=ORANGE, ms=6, label="size of the order-$p$ terms, $s_p$")
    left.axhline(eps, color=GREY, ls="--", lw=1)
    left.text(0, eps*1.25, "target", color=INK, ha="left", va="bottom", fontsize=9)
    left.annotate("highest terms\nabove the target", (P, sizes[P]), xytext=(-8, 18), textcoords="offset points",
                  ha="right", va="bottom", fontsize=9, color=INK, arrowprops={"arrowstyle": "-", "color": GREY})
    left.set(xlabel="order $p$", ylabel="relative to $\\hat\\sigma$", title="(a) The two estimates")
    left.set_xticks(orders)
    left.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=1, frameon=False)
    shift = values-taylor(jet, 0.0, anchors, p)
    right.plot(x, f, color=ORANGE, lw=2.5, label="model")
    right.plot(x, T, color=BLUE, lw=1, ls="--", alpha=0.5, label="TSE at the mean, order 2")
    for j in range(len(anchors)):
        inside = k == j
        right.plot(x[inside], T[inside]+shift[j], color=BLUE, lw=1.5,
                   label="shifted in each cell" if j == order[0] else None)
    right.plot(anchors, values, "o", color=INK, ms=4.5, label="runs")
    right.set_ylim(-0.35, 1.1)
    right.set(xlabel="$x$", ylabel="$g(x)$", title="(b) The shifted expansion, order 2")
    right.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2, frameon=False)
    fig.savefig(OUT/"pilot_decision.png", dpi=150)
    plt.close(fig)

    # The numbers the page quotes, on fresh draws.
    fx = Slice().values(draws[:, None])
    sd = fx.std()
    R = fx-taylor(jet, 0.0, draws, p)
    shifted = R-(values-taylor(jet, 0.0, anchors, p))[cell(draws)]
    return {"e": g["e"], "sizes": g["sizes"], "best": g["best"], "term": g["term"], "go": workflow.decide(problem, g),
            "true_rms_order2": float(np.sqrt(np.mean(R**2))/sd),
            "true_rms_shifted_order2": float(np.sqrt(np.mean(shifted**2))/sd)}


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    _style(plt)
    OUT.mkdir(parents=True, exist_ok=True)
    print("surrogate: RMS errors by order", surrogate(plt))
    print("anchors:", anchors_figure(plt))
    print("cross-check:", cross_check_figure(plt))
    print("rate:", rate_figure(plt))
    result = pilot(plt)
    print("pilot:", {k: (np.round(v, 4).tolist() if isinstance(v, list) else v) for k, v in result.items()})


if __name__ == "__main__":
    main()
