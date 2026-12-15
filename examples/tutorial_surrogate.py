"""Tutorial 2: inside the surrogate, on the honeycomb function: anchors, cells and order, chosen by hand."""
import argparse
import json
from pathlib import Path
import numpy as np
import honeycomb_uq as hc

# The honeycomb function of Tutorial 1: three cosine waves at 120 degrees, wave number 2 pi. SparrowModel("honeycomb")
# computes its TSEs with SPARROW; this NumPy copy gives the plain runs and the true values to check against.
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


def _list(values):
    return ", ".join(f"{v:.3f}" for v in values)


def function_sobol(law, n_samples, seed):
    """First-order (Janon) and total (Jansen) Sobol indices of the function itself, by pick-freeze."""
    a, b = law.sample(n_samples, seed=seed), law.sample(n_samples, seed=seed+1)
    fa, fb = honeycomb(a), honeycomb(b)
    first, total = [], []
    for i in range(a.shape[1]):
        mixed = b.copy()
        mixed[:, i] = a[:, i]                      # B with column i taken from A
        fm = honeycomb(mixed)
        mean = (fa.mean()+fm.mean())/2
        first.append((np.mean(fa*fm)-mean**2)/(np.mean((fa**2+fm**2)/2)-mean**2))
        total.append(np.mean((fb-fm)**2)/2/np.var(np.concatenate([fa, fb])))
    return np.array(first), np.array(total)


def run(output_dir, n_samples=1_000_000, make_plot=True):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # [anchors]
    law = hc.Independent([hc.Normal(0.0, 0.2)]*2)
    anchors = hc.coverage_anchors(law, 16, power=4)    # 16 anchors; power 4 suits TSEs of order 3
    p = anchors.probabilities                          # each cell's probability under the inputs
    print("the first anchor:", anchors.support[0], f"its cell's probability {p[0]:.3f}")
    print(f"cell probabilities from {p.min():.3f} to {p.max():.3f}")
    # [/anchors]

    # [cells]
    model = hc.SparrowModel("honeycomb")
    constant = hc.SROM.build(anchors, model, order=0, distribution=law)
    cubic = hc.SROM.build(anchors, model, order=3, distribution=law)

    x = law.sample(n_samples, seed=1)                  # fresh draws, to measure each surrogate's true error
    y = honeycomb(x)

    def error(surrogate):                              # RMS error relative to the output's standard deviation
        return np.sqrt(np.mean((surrogate.predict(x)-y)**2))/y.std()

    print(f"order 0 on 16 cells: error {error(constant):.3f}")
    print(f"order 3 on 16 cells: error {error(cubic):.4f}")
    # [/cells]

    # [trade]
    costs = hc.workflow.measured_costs(2, 6)           # c(p): a TSE of order p, in runs, as in Tutorial 1
    target = 1e-2                                      # Tutorial 1's target: 1% of the output's spread
    sizes = (8, 16, 32, 64, 128)
    trade = {}
    for order in range(7):
        for K in sizes:
            surrogate = hc.SROM.fit(law, size=K, model=model, order=order, optimizer_options={"cap": None})
            trade[order, K] = (K*costs[order], error(surrogate))
    for order in range(7):
        met = [K for K in sizes if trade[order, K][1] <= target]       # the cell counts that meet the target
        if met:
            print(f"order {order}: meets the target on {met[0]:3d} cells, {trade[order, met[0]][0]:5.1f} runs")
        else:
            print(f"order {order}: misses the target up to {sizes[-1]} cells")
    # [/trade]

    # [statistics]
    moments = cubic.moments(n_samples=n_samples, seed=2)
    quantiles = cubic.output_distribution(n_samples, probabilities=(0.05, 0.5, 0.95), seed=3).quantiles
    sobol = cubic.sobol_indices(n_samples=2**18, seed=4)
    exact_mean, exact_variance = exact_moments(0.2)
    print(f"mean      {moments.mean:.4f}  (exact {exact_mean:.4f})")
    print(f"variance  {moments.variance:.4f}  (exact {exact_variance:.4f})")
    function_quantiles = np.quantile(y, (0.05, 0.5, 0.95))
    first, total = function_sobol(law, n_samples, seed=5)     # the function's own indices, by brute force
    print(f"quantiles 5%, 50%, 95%: {_list(quantiles)}  (function: {_list(function_quantiles)})")
    print(f"Sobol first order:      {_list(sobol.first_order)}  (function: {_list(first)})")
    print(f"Sobol total:            {_list(sobol.total)}  (function: {_list(total)})")
    # [/statistics]

    # [classical]
    classical = hc.optimize_input_srom(law, 16)        # anchors and probabilities, fitted to the inputs' statistics
    runs = honeycomb(classical.support)                # one plain run of the model at each anchor
    w = classical.probabilities
    mean = w @ runs
    variance = w @ runs**2 - mean**2
    print(f"classical SROM, 16 runs: mean {mean:.4f}, variance {variance:.4f}")
    # [/classical]

    # [cdf]
    levels = np.linspace(-0.5, 1.0, 1501)
    true_cdf = np.searchsorted(np.sort(y), levels, side="right")/len(y)
    classical_cdf = np.array([w[runs <= level].sum() for level in levels])   # a staircase: one step per run
    tse_cdf = np.searchsorted(np.sort(cubic.predict(x)), levels, side="right")/len(x)   # the same draws as y
    print(f"largest CDF gap: classical SROM {np.abs(classical_cdf-true_cdf).max():.3f}, "
          f"order 3 on 16 cells {np.abs(tse_cdf-true_cdf).max():.4f}")
    # [/cdf]

    summary = {
        "anchor_mean": anchors.support[0].tolist(), "probabilities": p.tolist(),
        "error_order0": float(error(constant)), "error_order3": float(error(cubic)),
        "costs": list(map(float, costs)), "target": target,
        "trade": [{"order": o, "K": K, "runs": float(r), "error": float(e)} for (o, K), (r, e) in trade.items()],
        "mean": float(moments.mean), "mean_standard_error": float(moments.mean_standard_error),
        "variance": float(moments.variance), "exact_mean": exact_mean, "exact_variance": exact_variance,
        "quantiles": quantiles.tolist(), "function_quantiles": function_quantiles.tolist(),
        "sobol_first": sobol.first_order.tolist(), "sobol_total": sobol.total.tolist(),
        "function_sobol_first": first.tolist(), "function_sobol_total": total.tolist(),
        "classical_mean": float(mean), "classical_variance": float(variance),
        "classical_cdf_gap": float(np.abs(classical_cdf-true_cdf).max()),
        "tse_cdf_gap": float(np.abs(tse_cdf-true_cdf).max()),
    }
    (output_dir/"summary.json").write_text(json.dumps(summary, indent=2))
    if make_plot:
        plot(output_dir, law, anchors, constant, cubic, summary, classical, runs, levels,
             true_cdf, classical_cdf, tse_cdf)
    return summary


# ---- figures (not part of the tutorial's excerpts)

BLUE, ORANGE, INK, GREY = "#257de0", "#f47230", "#191919", "#8c8c8c"
EXTENT = 0.75                                     # the plotted square, [-0.75, 0.75]^2: about 3.75 standard deviations


def _style(plt):
    plt.rcParams.update({"font.size": 10, "axes.titlesize": 10, "axes.labelsize": 10, "xtick.labelsize": 9,
                         "ytick.labelsize": 9, "legend.fontsize": 9, "axes.spines.top": False,
                         "axes.spines.right": False})


def _frame(ax):
    ax.set_aspect("equal")
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_linewidth(0.8)


def _image(ax, values):
    return ax.imshow(values, extent=(-EXTENT, EXTENT, -EXTENT, EXTENT), origin="lower", cmap="YlOrBr",
                     vmin=-0.5, vmax=1.0)


def _grid(n=301):
    t = np.linspace(-EXTENT, EXTENT, n)
    X, Y = np.meshgrid(t, t)
    return np.column_stack([X.ravel(), Y.ravel()]), X.shape


def _circles(ax, sigma, color=INK):
    angle = np.linspace(0, 2*np.pi, 200)
    for r in (1, 2, 3):
        ax.plot(r*sigma*np.cos(angle), r*sigma*np.sin(angle), color=color, lw=0.8, ls=(0, (3, 2)), alpha=0.7)


def _cells(ax, anchors):
    from scipy.spatial import Voronoi, voronoi_plot_2d
    far = 10*EXTENT                                # mirror points far away close every cell inside the plot
    frame = np.array([[far, far], [far, -far], [-far, far], [-far, -far]])
    voronoi_plot_2d(Voronoi(np.vstack([anchors, frame])), ax=ax, show_points=False, show_vertices=False,
                    line_colors=INK, line_width=0.8, line_alpha=0.8)
    ax.set_xlim(-EXTENT, EXTENT)
    ax.set_ylim(-EXTENT, EXTENT)


def _anchors(ax, support, size=4.5):
    ax.plot(*support[1:].T, "o", ms=size, color=INK, label="anchor")
    ax.plot(*support[:1].T, "*", ms=2.4*size, color=BLUE, mec="white", mew=0.6, label="anchor at the mean")


def plot(output_dir, law, anchors, constant, cubic, summary, classical, runs, levels, true_cdf, classical_cdf,
         tse_cdf):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    _style(plt)
    support = anchors.support
    points, shape = _grid()

    # 1. Anchors and cells on the function, with circles at one, two and three standard deviations.
    fig, ax = plt.subplots(figsize=(4.4, 4.0), layout="constrained")
    image = _image(ax, honeycomb(points).reshape(shape))
    _circles(ax, 0.2, GREY)
    _cells(ax, support)
    _anchors(ax, support)
    _frame(ax)
    ax.set(xlabel="$x_1$", ylabel="$x_2$", xticks=[-0.5, 0, 0.5], yticks=[-0.5, 0, 0.5])
    fig.colorbar(image, ax=ax, shrink=0.8, label="$f(x)$")
    fig.legend(*ax.get_legend_handles_labels(), loc="outside lower center", ncol=2, frameon=False)
    fig.savefig(output_dir/"anchors.png", dpi=150)
    plt.close(fig)

    # 2. The same cells at order 0 and order 3.
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.4), layout="constrained")
    for ax, surrogate, title in ((axes[0], constant, "(a) Order 0"), (axes[1], cubic, "(b) Order 3")):
        image = _image(ax, surrogate.predict(points).reshape(shape))
        _cells(ax, support)
        _anchors(ax, support, size=3.5)
        _frame(ax)
        ax.set(title=title, xticks=[], yticks=[])
    fig.colorbar(image, ax=axes, shrink=0.85, label="surrogate")
    fig.savefig(output_dir/"orders.png", dpi=150)
    plt.close(fig)

    # 3. The trade: true error against runs, one line per order.
    fig, ax = plt.subplots(figsize=(6.2, 3.6), layout="constrained")
    orders = sorted({r["order"] for r in summary["trade"]})
    shades = plt.get_cmap("Blues")(np.linspace(0.35, 1.0, len(orders)))
    for order, shade in zip(orders, shades):
        rows = [r for r in summary["trade"] if r["order"] == order]
        ax.loglog([r["runs"] for r in rows], [r["error"] for r in rows], "o-", color=shade, lw=1.6, ms=4,
                  label=f"order {order}")
    ax.axhline(summary["target"], color=GREY, ls="--", lw=1)
    ax.text(0.99, summary["target"]*1.15, "target", color=INK, ha="right", va="bottom", fontsize=9,
            transform=ax.get_yaxis_transform())    # x in axes fractions, y in data
    ax.set(xlabel="runs, $K\\,c(p)$", ylabel="true error / $\\sigma_Y$")
    ax.legend(loc="center left", bbox_to_anchor=(1.02, 0.5), frameon=False)
    fig.savefig(output_dir/"trade.png", dpi=150)
    plt.close(fig)

    # 4. The classical SROM's output CDF against the function's and SROM-TSE's; their differences.
    fig, (left, right) = plt.subplots(1, 2, figsize=(7.5, 3.2), layout="constrained")
    left.plot(levels, true_cdf, color=ORANGE, lw=2.5, label="function (Monte Carlo)")
    left.plot(levels, classical_cdf, color=INK, lw=1.2, label="classical SROM, 16 runs")
    left.plot(levels, tse_cdf, color=BLUE, lw=1.5, ls="--", label="SROM-TSE, order 3 on 16 cells")
    left.set(xlabel="$y$", ylabel="$P(Y \\leq y)$", title="(a) Output CDF")
    right.plot(levels, classical_cdf-true_cdf, color=INK, lw=1.2)
    right.plot(levels, tse_cdf-true_cdf, color=BLUE, lw=1.5)
    right.axhline(0, color=GREY, lw=0.8)
    right.set(xlabel="$y$", ylabel="difference", title="(b) Minus the function's CDF")
    fig.legend(*left.get_legend_handles_labels(), loc="outside lower center", ncol=3, frameon=False)
    fig.savefig(output_dir/"classical.png", dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", default="examples/results/surrogate")
    parser.add_argument("--n-samples", type=int, default=1_000_000)
    parser.add_argument("--no-plot", action="store_true")
    args = parser.parse_args()
    run(args.output_dir, args.n_samples, not args.no_plot)


if __name__ == "__main__":
    main()
