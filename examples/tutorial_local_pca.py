"""Tutorial 5: local input covariance helps some responses and misses others."""
import argparse
import json
from pathlib import Path
from time import perf_counter
import numpy as np
import sparrow_srom as ss


class QuadraticForm:
    """External analytic normalized-jet provider for f(x)=x.T A x.

    The ordinary sum of squares below uses SPARROW; this provider demonstrates
    the same contract for a response amplified along a low-variance direction.
    """
    def __init__(self, matrix):
        self.matrix = np.asarray(matrix,dtype=float)
    def preflight(self, dimension, order):
        if self.matrix.shape != (dimension,dimension) or order not in (0,1,2):
            raise ValueError('quadratic-form provider supports matching dimension and orders 0..2')
    def preflight_directional(self, dimension, rank, order):
        self.preflight(dimension,order)
        if not 1 <= rank <= dimension: raise ValueError('invalid rank')
    def jets(self, anchors, order):
        return self.directional_jets(anchors,np.tile(np.eye(anchors.shape[1]),(len(anchors),1,1)),order)
    def directional_jets(self, anchors, bases, order):
        layout = ss.multi_indices(bases.shape[2],order)
        result = np.zeros((len(anchors),len(layout)))
        for k,(anchor,basis) in enumerate(zip(anchors,bases)):
            c0 = anchor @ self.matrix @ anchor
            c1 = 2*basis.T @ self.matrix @ anchor
            a = basis.T @ self.matrix @ basis
            for j,alpha in enumerate(layout):
                nz = np.flatnonzero(alpha)
                if alpha.sum() == 0: result[k,j] = c0
                elif alpha.sum() == 1: result[k,j] = c1[nz[0]]
                elif len(nz) == 1: result[k,j] = a[nz[0],nz[0]]
                else: result[k,j] = 2*a[nz[0],nz[1]]
        return result


def run(output_dir, n_samples=100000, validation_samples=20000, make_plot=True):
    # [geometry]
    rotation, _ = np.linalg.qr(np.random.default_rng(10).normal(size=(3,3)))
    variances = np.array([1.,.04,.0004])
    law = ss.MultivariateNormal(np.zeros(3),rotation @ np.diag(variances) @ rotation.T)
    # Sample candidate locations jointly, then optimize their SROM probabilities.
    input_srom = ss.optimize_input_srom(
        law,size=8,initial_support=law.sample(8,11),optimize_locations=False,
        seed=11,max_iterations=150,max_evaluations=500,max_seconds=None,
    )
    selector = ss.LocalPCA(
        variance_fraction=.99,geometry_samples=8192,max_geometry_samples=32768,
        min_cell_samples=64,batch_size=2048,seed=701,
    )
    # The inputs share units, and the anisotropy is the point: keep physical geometry.
    selected = selector.select(input_srom,law,metric="physical")
    # [/geometry]

    # [responses]
    ordinary = ss.SparrowModel('quadratic')
    low_variance_direction = rotation[:,-1]
    sensitive_matrix = np.outer(low_variance_direction,low_variance_direction)/variances[-1]
    sensitive = QuadraticForm(sensitive_matrix)
    providers = {'ordinary':ordinary,'sensitive':sensitive}
    # Freeze the same input-selected bases for both responses.
    surrogates = {}
    for name,provider in providers.items():
        surrogates[name] = {
            'full':ss.SROM.build(input_srom,provider,order=2,distribution=law,max_model_evaluations=8,
                                 metric="physical"),
            'pca':ss.SROM.build(input_srom,provider,order=2,directions=selected,
                               distribution=law,max_model_evaluations=8,metric="physical"),
        }
    # [/responses]

    # [validation]
    x = law.sample(validation_samples,102)
    truths = {'ordinary':np.sum(x*x,axis=1),
              'sensitive':(x @ low_variance_direction)**2/variances[-1]}
    exact = {'ordinary':(float(variances.sum()),float(2*np.sum(variances**2))),
             'sensitive':(1.,2.)}
    results = {}
    for name,variants in surrogates.items():
        results[name] = {}
        for label,surrogate in variants.items():
            start = perf_counter()
            prediction = surrogate.predict(x)
            prediction_seconds = perf_counter()-start
            if label == 'full':
                np.testing.assert_allclose(prediction,truths[name],rtol=1e-10,atol=2e-10)
            rmse = float(np.sqrt(np.mean((prediction-truths[name])**2)))
            estimate = surrogate.moments(n_samples=n_samples,seed=103,sampler="iid")
            results[name][label] = {
                'rmse':rmse,'normalized_rmse':rmse/np.sqrt(exact[name][1]),
                'coefficient_count':int(surrogate.coefficient_counts.sum()),
                'model_evaluations':surrogate.construction_diagnostics['model_evaluations'],
                'construction_seconds':surrogate.construction_diagnostics['elapsed_seconds'],
                'prediction_seconds':prediction_seconds,
                'estimated_mean':estimate.mean,'estimated_variance':estimate.variance,
                'mean_standard_error':estimate.mean_standard_error,
                'exact_mean':exact[name][0],'exact_variance':exact[name][1],
            }
    # [/validation]
    summary = {
        'description':'Input covariance is shared; response sensitivities differ. Local tutorial, not a paper performance study.',
        'input_fit_status':input_srom.diagnostics['status'],'optimize_locations':False,
        'input_variances':variances.tolist(),'rotation':rotation.tolist(),
        'geometry':selected.diagnostics,'ranks':selected.ranks.tolist(),
        'means':selected.means.tolist(),'eigenvalues':selected.eigenvalues.tolist(),
        'validation_samples':validation_samples,'moment_samples':n_samples,
        'seeds':{'anchor_candidates':11,'geometry':701,'validation':102,'integration':103},
        'results':results,
    }
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True,exist_ok=True)
    (output_dir/'summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n')
    if make_plot: plot(output_dir,summary)
    print(f"Input fit: {summary['input_fit_status']}; probabilities optimized on 8 fixed joint-law candidates")
    print(f"Geometry samples: {selected.diagnostics['samples']}; response-model calls for selection: 0")
    print(f"Selected ranks: {selected.ranks.tolist()}")
    print('Cell retained-variance fractions: '+str([round(c['retained_variance_fraction'],5) for c in selected.diagnostics['cells']]))
    print('Cell statuses: '+str([c['status'] for c in selected.diagnostics['cells']]))
    for name,variants in results.items():
        for label,row in variants.items():
            print(f"{name:>9}/{label:<4}: coefficients {row['coefficient_count']}; normalized RMSE {row['normalized_rmse']:.3e}; "
                  f"mean {row['estimated_mean']:.6f} (exact {row['exact_mean']:.6f})")
    print('Retained input variance is not an output-accuracy guarantee; independent response validation is essential.')
    return summary


def plot(output_dir, summary):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams['svg.hashsalt'] = 'sparrow-srom-tutorials'
    fig,axes = plt.subplots(1,2,figsize=(10,4),layout='constrained')
    cells = summary['geometry']['cells']
    axes[0].bar(np.arange(len(cells)),[c['retained_variance_fraction'] for c in cells],color='#557b9e')
    axes[0].axhline(.99,color='#c15435',linestyle='--',label='Requested fraction')
    axes[0].set(ylim=(.97,1.002),xlabel='Cell ID',ylabel='Retained centered input variance',title='Input-only local PCA')
    axes[0].legend(fontsize=8)
    positions = np.arange(2)
    for offset,label,color in ((-.18,'full','#557b9e'),(.18,'pca','#c15435')):
        errors = [summary['results'][name][label]['normalized_rmse'] for name in ('ordinary','sensitive')]
        axes[1].bar(positions+offset,errors,width=.36,label=label.upper(),color=color)
    axes[1].set(yscale='log',ylabel='RMSE / exact response standard deviation',title='Same law and bases, different responses',xticks=positions,
                xticklabels=['Sum of squares','Sensitive to low-variance direction'])
    axes[1].tick_params(axis='x',labelsize=8)
    axes[1].legend(fontsize=8)
    fig.savefig(output_dir/'local_pca.svg',metadata={'Date':None})
    fig.savefig(output_dir/'local_pca.png',dpi=150)
    plt.close(fig)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir',type=Path,default=Path('examples/results/tutorial_local_pca'))
    parser.add_argument('--n-samples',type=int,default=100000)
    parser.add_argument('--validation-samples',type=int,default=20000)
    parser.add_argument('--no-plot',action='store_true')
    args = parser.parse_args()
    if args.n_samples < 2 or args.validation_samples < 1:
        parser.error('n-samples must be >=2 and validation-samples must be positive')
    run(args.output_dir,args.n_samples,args.validation_samples,not args.no_plot)
