"""Tutorial 4: mixed directional jets and per-cell rank/order on a 20-D ridge."""
import argparse
import json
from pathlib import Path
from time import perf_counter
import numpy as np
import honeycomb_uq as hc


def ridge_basis(d=20):
    # [basis]
    w1 = np.ones(d)/np.sqrt(d)
    w2 = (np.arange(d)-(d-1)/2)/np.sqrt(d*(d*d-1)/12)
    return np.column_stack([w1, w2])
    # [/basis]


def model_values(x, basis):
    u, v = (x @ basis).T
    return 1+u+2*v+u*u+u*v+2*v*v


def run(output_dir, n_samples=100000, validation_samples=20000, make_plot=True):
    # [construction]
    d, size = 20, 12
    law = hc.MultivariateNormal(np.zeros(d), np.eye(d))
    basis = ridge_basis(d)
    started = perf_counter()
    input_srom = hc.optimize_input_srom(
        law, size=size, seed=11, max_seconds=None,
        max_iterations=30, max_evaluations=100,
    )
    input_seconds = perf_counter()-started
    model = hc.SparrowModel("ridge_polynomial")
    full = hc.SROM.build(input_srom, model, order=2, distribution=law,
                         max_model_evaluations=size)
    reduced = hc.SROM.build(input_srom, model, order=2, directions=basis,
                            distribution=law, max_model_evaluations=size)
    # [/construction]

    # [variable]
    # Explicit choices illustrate the API; these are not automatic selections.
    local_orders = [k % 3 for k in range(size)]
    local_bases = [basis[:, :1] if k % 2 else basis for k in range(size)]
    variable = hc.SROM.build(input_srom, model, order=local_orders,
                             directions=local_bases, distribution=law,
                             max_model_evaluations=size)
    rank_one = hc.SROM.build(input_srom, model, order=2, directions=basis[:, :1],
                             distribution=law, max_model_evaluations=size)
    # [/variable]

    # [validation]
    x = law.sample(validation_samples, seed=102)
    truth = model_values(x, basis)
    models = {"full": full, "rank_two": reduced, "rank_one": rank_one, "variable": variable}
    rows, predictions = {}, {}
    for name, surrogate in models.items():
        prediction = surrogate.predict(x)  # warm-up; independent validation
        predictions[name] = prediction
        output, scratch = np.empty(len(x)), surrogate.make_scratch()
        timings = []
        for _ in range(3):
            started = perf_counter()
            surrogate.predict_into(x, output, scratch=scratch)
            timings.append(perf_counter()-started)
        rows[name] = {
            **surrogate.construction_diagnostics,
            "rmse": float(np.sqrt(np.mean((prediction-truth)**2))),
            "prediction_seconds_median": float(np.median(timings)),
        }
    for name in ("full", "rank_two"):
        np.testing.assert_allclose(predictions[name], truth, rtol=1e-12, atol=2e-12)
    # [/validation]

    # [moments]
    estimate = reduced.moments(n_samples=n_samples, seed=103, sampler="iid")
    # U,V are independent standard normals: E[f]=4 and Var[f]=16.
    exact_mean, exact_variance = 4., 16.
    # [/moments]
    summary = {
        "description": "Deterministic tutorial configuration, not a repeated-seed performance study.",
        "dimension": d, "anchor_count": size,
        "input_fit_status": input_srom.diagnostics['status'],
        "input_fit_seconds": input_seconds,
        "seeds": {"input_fit": 11, "validation": 102, "moments": 103},
        "validation_samples": validation_samples, "moment_samples": n_samples,
        "prediction_timing_repeats": 3,
        "models": rows,
        "exact_mean": exact_mean, "exact_variance": exact_variance,
        "estimated_mean": estimate.mean, "estimated_variance": estimate.variance,
        "mean_standard_error": estimate.mean_standard_error,
        "moment_batch_size": estimate.batch_size,
        "cell_counts": estimate.cell_counts.tolist(),
    }
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir/'summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n')
    if make_plot:
        plot(output_dir, rows)
    print(f"Input fit: {summary['input_fit_status']}; {size} anchors; {d} physical dimensions")
    print(f"Input optimization: {input_seconds:.6f} s")
    for name, row in rows.items():
        print(f"{name:>8}: {row['total_coefficients']:4d} coefficients; RMSE {row['rmse']:.3e}; "
              f"build {row['elapsed_seconds']:.6f} s; predict {row['prediction_seconds_median']:.6f} s")
    print('Timings are local observations; all builds use 12 OTI model executions of differing algebra sizes.')
    print(f'Mean {estimate.mean:.6f} (exact 4); variance {estimate.variance:.6f} (exact 16)')
    print(f'Mean SE {estimate.mean_standard_error:.6f}: integration uncertainty only')
    return summary


def plot(output_dir, rows):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams['svg.hashsalt'] = 'sparrow-srom-tutorials'
    names = ['full','rank_two','rank_one','variable']
    labels = ['Full\nrank 20','Reduced\nrank 2','Reduced\nrank 1','Variable\nrank/order']
    fig, axes = plt.subplots(1,2,figsize=(10,4),layout='constrained')
    colors = ['#557b9e','#39886c','#c15435','#9876aa']
    bars = axes[0].bar(labels,[rows[n]['total_coefficients'] for n in names],color=colors)
    axes[0].bar_label(bars,padding=3)
    axes[0].set(ylabel='Stored Taylor coefficients (12 cells)',title='Algebra size reduction',ylim=(0,3200))
    axes[1].bar(labels,[rows[n]['rmse'] for n in names],color=colors)
    axes[1].set(yscale='log',ylabel='Independent validation RMSE',title='Both active directions are needed')
    fig.savefig(output_dir/'directional.svg',metadata={'Date':None})
    # Raster preview is also useful when reviewing the generated figure locally.
    fig.savefig(output_dir/'directional.png',dpi=150)
    plt.close(fig)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir',type=Path,default=Path('examples/results/tutorial_directional'))
    parser.add_argument('--n-samples',type=int,default=100000)
    parser.add_argument('--validation-samples',type=int,default=20000)
    parser.add_argument('--no-plot',action='store_true')
    args = parser.parse_args()
    if args.n_samples < 2 or args.validation_samples < 1:
        parser.error('n-samples must be >=2 and validation-samples must be positive')
    run(args.output_dir,args.n_samples,args.validation_samples,not args.no_plot)
