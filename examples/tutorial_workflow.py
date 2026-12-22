"""Tutorial 1: the workflow, start to finish, on the honeycomb function."""
import argparse
import json
from pathlib import Path
import numpy as np
import honeycomb_uq as hc

# The honeycomb function: three cosine waves at 120 degrees, wave number 2 pi. SparrowModel("honeycomb") computes its
# TSEs with SPARROW; this NumPy copy serves only the figures and the checks against the truth.
WAVES = np.array([[1.0, 0.0], [-0.5, np.sqrt(3)/2], [-0.5, -np.sqrt(3)/2]])
WAVE_NUMBER = 2*np.pi


def honeycomb(x):
    return np.cos(WAVE_NUMBER*np.asarray(x) @ WAVES.T).mean(axis=1)


def exact_moments(sigma):
    """Mean and variance for independent N(0, sigma^2) inputs, from E[cos(k w.x)] = exp(-k^2 sigma^2 |w|^2 / 2)."""
    def expected_cos(w2):
        return np.exp(-WAVE_NUMBER**2*sigma**2*w2/2)
    mean = expected_cos(1.0)
    second = (3*(expected_cos(4.0)+1) + 6*(expected_cos(1.0)+expected_cos(3.0)))/18
    return float(mean), float(second-mean**2)


def run(output_dir, n_samples=2_000_000, make_plot=True):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # [problem]
    model = hc.SparrowModel("honeycomb")
    law = hc.Independent([hc.Normal(0.0, 0.2)]*2)
    P = 6
    problem = hc.problem(
        law,
        eps=1e-2,                                  # target: RMS error relative to the output's spread
        P=P,                                       # the highest order of TSE the tool gives
        costs=hc.workflow.measured_costs(2, P),    # c(p), the cost of a TSE of order p, in runs
    )
    # [/problem]

    # [run]
    study = hc.Study(problem)
    report, state = study.drive(model)
    surrogate = study.surrogate
    # [/run]

    # [report]
    print(f"outcome: {report['outcome']}, at order {report['final_order']}")
    print("pilot's estimates e_p, p = 0..6:", np.round(report["e"], 3))
    for build in report["builds"]:
        print(f"build: {build['K']:3d} cells, estimate {build['combined']:.4g}")
    # [/report]

    # [rule]
    e = np.asarray(report["e"])
    K0 = hc.workflow.nodes(problem)                # the pilot's anchors
    cells = np.maximum(1.0, (e/problem.eps)**(problem.d_eff/(np.arange(P+1)+1)))
    predicted = [hc.workflow.runs(problem.costs, p, cells[p], problem.resumable, K0) for p in range(P+1)]
    print("cells K(p):", ", ".join(f"{k:.1f}" for k in cells))
    print("runs N(p): ", ", ".join(f"{n:.1f}" for n in predicted), "-> order", int(np.argmin(predicted)))
    # [/rule]
    assert int(np.argmin(predicted)) == report["order"]

    # [statistics]
    exact_mean, exact_variance = exact_moments(0.2)
    moments = surrogate.moments(n_samples=n_samples, seed=1)
    print(f"mean     {moments.mean:.5f} +- {moments.mean_standard_error:.5f} (exact {exact_mean:.5f})")
    print(f"variance {moments.variance:.5f} (exact {exact_variance:.5f})")

    x = law.sample(n_samples, seed=2)              # fresh draws, for the true error
    true_error = np.sqrt(np.mean((surrogate.predict(x)-honeycomb(x))**2))/np.sqrt(exact_variance)
    print(f"true relative RMS error {true_error:.4f}, estimate {report['builds'][-1]['combined']:.4f}")
    # [/statistics]
    errors = np.abs(surrogate.predict(x)-honeycomb(x))/np.sqrt(exact_variance)
    radius = np.linalg.norm(x, axis=1)/0.2          # in standard deviations
    inside, beyond = radius <= 3, radius > 3

    # [early]
    narrow = hc.Independent([hc.Normal(0.0, 0.05)]*2)
    early, _ = hc.Study(hc.problem(narrow, eps=1e-2, P=6, costs=hc.workflow.measured_costs(2, 6))).drive(model)
    lower, _ = hc.Study(hc.problem(narrow, eps=1e-2, P=4, costs=hc.workflow.measured_costs(2, 4))).drive(model)
    print(f"narrow law, P = 6: {early['outcome']} at order {early['order']}")
    print(f"narrow law, P = 4: {lower['outcome']} at order {lower['final_order']}, {lower['builds'][-1]['K']} cells")
    # [/early]

    summary = {
        "outcome": report["outcome"], "order": report["final_order"], "e": list(map(float, e)),
        "runs": float(report["first_runs"]+sum(b["new_runs"] for b in report["builds"])),
        "first_runs": float(report["first_runs"]),
        "sizes": list(map(float, report["sizes"])), "term": float(report["term"]),
        "builds": [{"K": b["K"], "estimate": float(b["combined"])} for b in report["builds"]],
        "predicted_runs": list(map(float, predicted)), "K0": int(K0), "d_eff": float(problem.d_eff),
        "mean": float(moments.mean), "variance": float(moments.variance),
        "exact_mean": exact_mean, "exact_variance": exact_variance, "true_error": float(true_error),
        "mean_standard_error": float(moments.mean_standard_error),
        "max_error_within_3sd": float(errors[inside].max()), "probability_beyond_3sd": float(beyond.mean()),
        "squared_error_share_beyond_3sd": float((errors[beyond]**2).sum()/(errors**2).sum()),
        "narrow": {"outcome": early["outcome"], "order": early["order"], "e": list(map(float, early["e"])),
                   "sizes": list(map(float, early["sizes"])), "term": float(early["term"])},
        "narrow_P4": {"outcome": lower["outcome"], "order": lower["final_order"], "K": lower["builds"][-1]["K"],
                      "e": list(map(float, lower["e"])), "sizes": list(map(float, lower["sizes"])),
                      "term": float(lower["term"])},
    }
    (output_dir/"summary.json").write_text(json.dumps(summary, indent=2))
    if make_plot:
        plot(output_dir, problem, report, surrogate, summary, law, n_samples)
    return summary


# ---- figures (not part of the tutorial's excerpts)

BLUE, ORANGE, INK, GREY = "#257de0", "#f47230", "#191919", "#8c8c8c"
EXTENT = 0.75                                     # the plotted square, [-0.75, 0.75]^2: about 3.75 standard deviations


def _style(plt):
    plt.rcParams.update({"font.size": 10, "axes.titlesize": 10, "axes.labelsize": 10, "xtick.labelsize": 9,
                         "ytick.labelsize": 9, "legend.fontsize": 9, "axes.spines.top": False,
                         "axes.spines.right": False})


def _field(ax, grid=301):
    t = np.linspace(-EXTENT, EXTENT, grid)
    X, Y = np.meshgrid(t, t)
    Z = honeycomb(np.column_stack([X.ravel(), Y.ravel()])).reshape(X.shape)
    image = ax.imshow(Z, extent=(-EXTENT, EXTENT, -EXTENT, EXTENT), origin="lower", cmap="YlOrBr", vmin=-0.5, vmax=1.0)
    _frame(ax)
    ax.set_xticks([-0.5, 0, 0.5])
    ax.set_yticks([-0.5, 0, 0.5])
    return image


def _frame(ax):
    ax.set_aspect("equal")
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_linewidth(0.8)


def _circles(ax, sigma, color=INK):
    angle = np.linspace(0, 2*np.pi, 200)
    for r in (1, 2, 3):
        ax.plot(r*sigma*np.cos(angle), r*sigma*np.sin(angle), color=color, lw=0.8, ls=(0, (3, 2)), alpha=0.7)


def _cells(ax, anchors, extent=EXTENT):
    from scipy.spatial import Voronoi, voronoi_plot_2d
    far = 10*extent                                # mirror points far away close every cell inside the plot
    frame = np.array([[far, far], [far, -far], [-far, far], [-far, -far]])
    voronoi_plot_2d(Voronoi(np.vstack([anchors, frame])), ax=ax, show_points=False, show_vertices=False,
                    line_colors=INK, line_width=0.8, line_alpha=0.8)
    ax.set_xlim(-extent, extent)
    ax.set_ylim(-extent, extent)


def plot(output_dir, problem, report, surrogate, summary, law, n_samples):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LogNorm
    _style(plt)
    anchors = surrogate.input_srom.support          # in the order the workflow added them
    K0 = summary["K0"]
    orders = np.arange(len(summary["e"]))

    # 1. The problem: the function and the input law.
    fig, ax = plt.subplots(figsize=(4.2, 3.6), layout="constrained")
    image = _field(ax)
    _circles(ax, 0.2)
    ax.set(xlabel="$x_1$", ylabel="$x_2$")
    fig.colorbar(image, ax=ax, shrink=0.85, label="$f(x)$")
    fig.savefig(output_dir/"problem.png", dpi=150)
    plt.close(fig)

    # 2. The pilot: its anchors, and its estimates against the target.
    fig, (left, right) = plt.subplots(1, 2, figsize=(7.5, 3.3), layout="constrained",
                                      gridspec_kw={"width_ratios": [1, 1.25]})
    _field(left)
    _circles(left, 0.2, GREY)
    left.plot(*anchors[1:K0].T, "o", ms=5, color=INK, label="plain runs")
    left.plot(*anchors[:1].T, "*", ms=11, color=BLUE, mec="white", mew=0.6, label="TSE of order 6")
    left.set(xlabel="$x_1$", ylabel="$x_2$", title=f"(a) The pilot's {K0} anchors")
    left.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2, frameon=False)
    right.semilogy(orders, summary["e"], "o-", color=BLUE, lw=2, ms=6)
    right.axhline(problem.eps, color=GREY, ls="--", lw=1)
    right.text(orders[-1], problem.eps*1.25, "target", color=INK, ha="right", va="bottom", fontsize=9)
    right.set(xlabel="order $p$ of the TSE at the mean", ylabel="estimated error $e_p$",
              title="(b) Every order misses the target")
    right.set_xticks(orders)
    fig.savefig(output_dir/"pilot.png", dpi=150)
    plt.close(fig)

    # 3. The rule: predicted runs per order.
    fig, ax = plt.subplots(figsize=(5.0, 3.0), layout="constrained")
    chosen = int(np.argmin(summary["predicted_runs"]))
    colors = [BLUE if p == chosen else "#c9c9c9" for p in orders]
    ax.bar(orders, summary["predicted_runs"], color=colors, width=0.7)
    ax.set_yscale("log")
    ax.set(xlabel="order $p$", ylabel="predicted runs $N(p)$")
    ax.set_xticks(orders)
    ax.annotate(f"order {chosen}: least runs", (chosen, summary["predicted_runs"][chosen]), xytext=(0, 6),
                textcoords="offset points", ha="center", va="bottom", fontsize=9, color=INK)
    fig.savefig(output_dir/"rule.png", dpi=150)
    plt.close(fig)

    # 4. The builds: cells, new anchors, and each build's estimate.
    builds = summary["builds"]
    fig, axes = plt.subplots(1, len(builds), figsize=(2.1*len(builds)+0.4, 2.6), layout="constrained",
                             squeeze=False)
    before = K0
    for i, (ax, build) in enumerate(zip(axes[0], builds)):
        K = build["K"]
        _field(ax)
        _cells(ax, anchors[:K])
        ax.plot(*anchors[:before].T, "o", ms=3.5, color=INK)
        ax.plot(*anchors[before:K].T, "o", ms=5, color=BLUE, mec="white", mew=0.6)
        verdict = "accepted" if i == len(builds)-1 and summary["outcome"] == "accepted" else "refine"
        ax.set_title(f"({chr(97+i)}) {K} cells\nestimate {build['estimate']:.4g}: {verdict}", fontsize=9)
        ax.set_xticks([])
        ax.set_yticks([])
        before = K
    fig.savefig(output_dir/"builds.png", dpi=150)
    plt.close(fig)

    # 5. The result: truth, surrogate, pointwise error, and the squared error weighted by the input density, whose
    # integral is the mean squared error. The square is wider here, 5.5 standard deviations: it holds 99.8% of that
    # integral, and the other figures' square only 47%.
    wide = 1.1
    square = (-wide, wide, -wide, wide)
    t = np.linspace(-wide, wide, 301)
    X, Y = np.meshgrid(t, t)
    points = np.column_stack([X.ravel(), Y.ravel()])
    truth = honeycomb(points).reshape(X.shape)
    approx = surrogate.predict(points).reshape(X.shape)
    error = np.abs(approx-truth)/np.sqrt(summary["exact_variance"])
    weighted = error**2*np.exp(-(X**2+Y**2)/(2*0.2**2))      # times the input density, up to a constant
    fig, axes = plt.subplots(2, 2, figsize=(7.0, 6.0), layout="constrained")
    axes = axes.ravel()
    for ax, Z, title in ((axes[0], truth, "(a) The function"), (axes[1], approx, "(b) The surrogate")):
        image = ax.imshow(Z, extent=square, origin="lower", cmap="YlOrBr", vmin=-0.5, vmax=1.0)
        ax.set_title(title)
    fig.colorbar(image, ax=axes[:2], shrink=0.8, label="$f$", extend="max")
    image = axes[2].imshow(np.maximum(error, 1e-6), extent=square, origin="lower", cmap="Blues",
                           norm=LogNorm(1e-6, 1e-1))
    axes[2].set_title("(c) Pointwise error / $\\sigma_Y$")
    fig.colorbar(image, ax=axes[2], shrink=0.8, extend="max")
    image = axes[3].imshow(weighted/weighted.max(), extent=square, origin="lower", cmap="Blues", vmin=0, vmax=1)
    axes[3].set_title("(d) Squared error $\\times$ density")
    fig.colorbar(image, ax=axes[3], shrink=0.8)
    for ax in axes[2:]:
        _cells(ax, anchors, wide)
    for ax in axes:
        _circles(ax, 0.2, GREY)
        _frame(ax)
        ax.set_xticks([])
        ax.set_yticks([])
    fig.savefig(output_dir/"result.png", dpi=150)
    plt.close(fig)

    # 6. The output distribution: the surrogate's CDF against the function's; their difference on common draws.
    x = law.sample(n_samples, seed=3)
    truth, approx = np.sort(honeycomb(x)), np.sort(surrogate.predict(x))
    thresholds = np.linspace(-0.5, 1.0, 301)
    out = surrogate.output_distribution(n_samples, thresholds=thresholds, seed=4)
    true_cdf = np.searchsorted(truth, thresholds, side="right")/len(x)
    common = np.searchsorted(approx, thresholds, side="right")/len(x)-true_cdf
    fig, (left, right) = plt.subplots(1, 2, figsize=(7.5, 3.0), layout="constrained")
    left.plot(thresholds, true_cdf, color=ORANGE, lw=2.5, label="function (Monte Carlo)")
    left.plot(thresholds, out.cdf, color=BLUE, lw=1.5, ls="--", label=f"surrogate ({len(anchors)} cells)")
    left.set(xlabel="$y$", ylabel="$P(Y \\leq y)$", title="(a) Output CDF")
    right.plot(thresholds, common, color=BLUE, lw=1.5)
    right.axhline(0, color=GREY, lw=0.8)
    right.set(xlabel="$y$", ylabel="difference", title="(b) Surrogate minus function, same draws")
    fig.legend(*left.get_legend_handles_labels(), loc="outside lower center", ncol=2, frameon=False)
    fig.savefig(output_dir/"cdf.png", dpi=150)
    plt.close(fig)

    # 7. The early exit: the pilot's two checks on the narrow law, with P = 6 and with P = 4.
    narrow, lower = summary["narrow"], summary["narrow_P4"]
    fig, ax = plt.subplots(figsize=(5.0, 3.2), layout="constrained")
    groups = np.arange(2)
    errors = [min(narrow["e"]), min(lower["e"])]     # the error estimate at the pilot's best order
    terms = [narrow["term"], lower["term"]]          # the size of its highest terms
    ax.bar(groups-0.18, errors, width=0.34, color=BLUE, label="estimated error at the best order")
    ax.bar(groups+0.18, terms, width=0.34, color=ORANGE, label="size of the highest terms")
    ax.axhline(problem.eps, color=GREY, ls="--", lw=1)
    ax.text(1.5, problem.eps*1.2, "target", color=INK, ha="right", va="bottom", fontsize=9)
    ax.set_yscale("log")
    ax.set_xticks(groups, ["$P = 6$: early exit", f"$P = 4$: {lower['K']} cells"])
    ax.set_xlim(-0.5, 1.5)
    ax.set_ylabel("relative to the output's spread")
    fig.legend(loc="outside lower center", ncol=2, frameon=False)
    fig.savefig(output_dir/"early_exit.png", dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", default="examples/results/workflow")
    parser.add_argument("--n-samples", type=int, default=2_000_000)
    parser.add_argument("--no-plot", action="store_true")
    args = parser.parse_args()
    run(args.output_dir, args.n_samples, not args.no_plot)


if __name__ == "__main__":
    main()
