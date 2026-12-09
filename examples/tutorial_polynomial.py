"""Tutorial 1: correlated inputs, a complete workflow, and analytic moment checks."""
import argparse
import json
from pathlib import Path
import numpy as np
import sparrow_srom as ss


def model_values(x):
    a, b = x.T
    return 1 + a + 2*b + a*a + a*b + 2*b*b


def run(output_dir, n_samples=100000, validation_samples=20000, make_plot=True):
    # [distribution]
    mean = np.array([0.2, -0.3])
    covariance = np.array([[1.0, 0.4], [0.4, 0.7]])
    law = ss.MultivariateNormal(mean, covariance)
    # [/distribution]

    # [construction]
    input_srom = ss.optimize_input_srom(
        law, size=8, seed=11, max_seconds=None,
        max_iterations=150, max_evaluations=500,
    )
    surrogate = ss.SROM.build(
        input_srom, ss.SparrowModel("polynomial"), order=2,
        distribution=law, max_model_evaluations=8,
    )
    # [/construction]

    # [validation]
    validation = law.sample(validation_samples, seed=102)
    truth = model_values(validation)
    prediction = surrogate.predict(validation)
    rmse = float(np.sqrt(np.mean((prediction - truth)**2)))
    np.testing.assert_allclose(prediction, truth, rtol=1e-13, atol=1e-12)
    # [/validation]

    # [moments]
    estimate = surrogate.moments(
        n_samples=n_samples, seed=103, batch_size=8192, orders=(1, 2), sampler="iid",
    )
    # The polynomial is 1 + linear.T @ X + X.T @ A @ X.
    A = np.array([[1.0, 0.5], [0.5, 2.0]])
    linear = np.array([1.0, 2.0])
    exact_mean = 1 + linear @ mean + np.trace(A @ covariance) + mean @ A @ mean
    gradient = linear + 2*A @ mean
    exact_variance = (
        2*np.trace(A @ covariance @ A @ covariance)
        + gradient @ covariance @ gradient
    )
    # [/moments]

    summary = {
        "input_fit_status": input_srom.diagnostics["status"],
        "anchor_count": len(input_srom.support),
        "order": surrogate.order,
        "model_evaluations_for_jets": surrogate.construction_diagnostics["model_evaluations"],
        "validation_samples": validation_samples,
        "moment_samples": n_samples,
        "seeds": {"input_fit": 11, "validation": 102, "moments": 103},
        "moment_batch_size": estimate.batch_size,
        "prediction_rmse": rmse,
        "exact_mean": float(exact_mean),
        "estimated_mean": estimate.mean,
        "mean_standard_error": estimate.mean_standard_error,
        "exact_variance": float(exact_variance),
        "estimated_variance": estimate.variance,
        "cell_counts": estimate.cell_counts.tolist(),
    }
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    if make_plot:
        plot(output_dir, validation, truth, prediction, input_srom.support)
    print(f"Input fit: {summary['input_fit_status']}; anchors: {summary['anchor_count']}; order: 2")
    print(f"Independent prediction RMSE: {rmse:.3e}")
    print(f"Mean:     estimate {estimate.mean:.6f}; exact {exact_mean:.6f}")
    print(f"Mean SE:  {estimate.mean_standard_error:.6f} (integration uncertainty only)")
    print(f"Variance: estimate {estimate.variance:.6f}; exact {exact_variance:.6f}")
    print(f"Integrated samples: {int(estimate.cell_counts.sum())}")
    return summary


def plot(output_dir, validation, truth, prediction, anchors):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["svg.hashsalt"] = "sparrow-srom-tutorials"
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    points = validation[:1000]
    axes[0].scatter(points[:, 0], points[:, 1], s=5, alpha=.25, color="#557b9e", label="Joint-law samples")
    axes[0].scatter(anchors[:, 0], anchors[:, 1], marker="x", s=70, color="#c15435", label="Optimized anchors")
    axes[0].set(xlabel="$X_1$", ylabel="$X_2$", title="Correlated input law")
    axes[0].legend(fontsize=8)
    axes[1].scatter(truth[:1000], prediction[:1000], s=8, alpha=.5, color="#557b9e")
    bounds = [float(truth[:1000].min()), float(truth[:1000].max())]
    axes[1].plot(bounds, bounds, color="#c15435", linewidth=1, label="Exact agreement")
    axes[1].set(xlabel="Original model", ylabel="Surrogate", title="Independent polynomial check")
    axes[1].legend(fontsize=8)
    fig.savefig(output_dir / "polynomial.svg", metadata={"Date": None})
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("examples/results/tutorial_polynomial"))
    parser.add_argument("--n-samples", type=int, default=100000)
    parser.add_argument("--validation-samples", type=int, default=20000)
    parser.add_argument("--no-plot", action="store_true")
    args = parser.parse_args()
    if args.n_samples < 2 or args.validation_samples < 1:
        parser.error("n-samples must be >=2 and validation-samples must be positive")
    run(args.output_dir, args.n_samples, args.validation_samples, not args.no_plot)
