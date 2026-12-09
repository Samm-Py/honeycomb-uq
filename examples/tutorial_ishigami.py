"""Tutorial 2: fixed anchors, three Taylor orders, and honest error diagnostics."""
import argparse
import json
from pathlib import Path
import numpy as np
import sparrow_srom as ss


def model_values(x):
    return np.sin(x[:, 0]) + 7*np.sin(x[:, 1])**2 + 0.1*x[:, 2]**4*np.sin(x[:, 0])


def run(output_dir, n_samples=100000, validation_samples=20000, make_plot=True):
    # [input_fit]
    law = ss.Independent([ss.Uniform(-np.pi, np.pi)] * 3)
    input_srom = ss.optimize_input_srom(
        law, size=32, seed=11, max_seconds=None,
        max_iterations=150, max_evaluations=500,
    )
    # [/input_fit]

    # [references]
    exact_mean = 3.5
    exact_variance = 7**2/8 + 0.1*np.pi**4/5 + 0.1**2*np.pi**8/18 + 0.5
    validation = law.sample(validation_samples, seed=102)
    truth = model_values(validation)
    # [/references]

    reports, predictions = [], {}
    # [comparison]
    for order in (2, 4, 6):
        surrogate = ss.SROM.build(
            input_srom, ss.SparrowModel("ishigami"), order=order,
            distribution=law, max_model_evaluations=32,
        )
        prediction = surrogate.predict(validation)
        error = prediction - truth
        estimate = surrogate.moments(
            n_samples=n_samples, seed=103, batch_size=8192, orders=(1, 2), sampler="iid",
        )
        reports.append({
            "order": order,
            "coefficients_per_anchor": surrogate.coefficient_count,
            "model_evaluations_for_jets": surrogate.construction_diagnostics["model_evaluations"],
            "rmse": float(np.sqrt(np.mean(error**2))),
            "sampled_max_absolute_error": float(np.max(np.abs(error))),
            "paired_mean_bias": float(error.mean()),
            "estimated_mean": estimate.mean,
            "mean_standard_error": estimate.mean_standard_error,
            "estimated_variance": estimate.variance,
            "variance_error": estimate.variance - exact_variance,
        })
        predictions[order] = prediction
    # [/comparison]

    summary = {
        "input_fit_status": input_srom.diagnostics["status"],
        "initial_objective": input_srom.diagnostics["initial_objective"],
        "final_objective": input_srom.diagnostics["objective"],
        "anchor_count": len(input_srom.support),
        "validation_samples": validation_samples,
        "moment_samples": n_samples,
        "seeds": {"input_fit": 11, "validation": 102, "moments": 103},
        "moment_batch_size": 8192,
        "exact_mean": exact_mean,
        "exact_variance": exact_variance,
        "orders": reports,
    }
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    if make_plot:
        plot(output_dir, reports, truth, predictions[6])
    print(f"Input fit: {summary['input_fit_status']}; anchors: {summary['anchor_count']}")
    print(f"Input objective: {summary['initial_objective']:.6f} -> {summary['final_objective']:.6f}")
    print(f"Analytic mean: {exact_mean:.6f}; variance: {exact_variance:.6f}")
    print("Order  Terms/anchor  Validation RMSE  Estimated mean  Estimated variance")
    for row in reports:
        print(f"{row['order']:5d}  {row['coefficients_per_anchor']:12d}  {row['rmse']:15.6f}"
              f"  {row['estimated_mean']:14.6f}  {row['estimated_variance']:18.6f}")
    return summary


def plot(output_dir, reports, truth, prediction):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["svg.hashsalt"] = "sparrow-srom-tutorials"
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    orders = [row["order"] for row in reports]
    axes[0].plot(orders, [row["rmse"] for row in reports], "o-", color="#557b9e")
    axes[0].set(xlabel="Taylor order", ylabel="Validation RMSE", title="Same 32 anchors at every order", xticks=orders)
    axes[0].grid(alpha=.2)
    axes[1].scatter(truth, prediction, s=3, alpha=.2, color="#557b9e", rasterized=False)
    bounds = [float(min(truth.min(), prediction.min())), float(max(truth.max(), prediction.max()))]
    axes[1].plot(bounds, bounds, color="#c15435", linewidth=1, label="Exact agreement")
    axes[1].set(xlabel="Original model", ylabel="Surrogate", title="Order 6: all validation points")
    axes[1].legend(fontsize=8)
    # Raster output bounds the size of the 20,000-point scatter in the site.
    fig.savefig(output_dir / "ishigami.png", dpi=150, metadata={"Software": "SPARROW-SROM tutorial"})
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("examples/results/tutorial_ishigami"))
    parser.add_argument("--n-samples", type=int, default=100000)
    parser.add_argument("--validation-samples", type=int, default=20000)
    parser.add_argument("--no-plot", action="store_true")
    args = parser.parse_args()
    if args.n_samples < 2 or args.validation_samples < 1:
        parser.error("n-samples must be >=2 and validation-samples must be positive")
    run(args.output_dir, args.n_samples, args.validation_samples, not args.no_plot)
