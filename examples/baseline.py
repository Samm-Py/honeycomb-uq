"""Reproducible first-workflow checks, not a completed paper benchmark study.

Run from a source build with: PYTHONPATH=python python examples/baseline.py
"""
import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import platform
from time import perf_counter
import numpy as np
import scipy
import honeycomb_uq as hc


def polynomial(x):
    a,b=x.T
    return 1+a+2*b+a*a+a*b+2*b*b


def ishigami(x):
    return np.sin(x[:,0])+7*np.sin(x[:,1])**2+.1*x[:,2]**4*np.sin(x[:,0])


def as_json(value):
    if isinstance(value,np.ndarray): return value.tolist()
    if isinstance(value,np.generic): return value.item()
    raise TypeError(type(value).__name__)


def run_case(law, name, model, exact_mean, exact_variance, size, orders, n_samples, n_validation):
    input_srom=hc.optimize_input_srom(law,size,seed=11,max_seconds=None,
                                     max_iterations=150,max_evaluations=500)
    # Independent from both input optimization and statistics integration.
    validation=law.sample(n_validation,102)
    truth=model(validation)
    result={"input_fit": input_srom.diagnostics,
            "support":input_srom.support,"probabilities":input_srom.probabilities,
            "reference":{"mean":exact_mean,"variance":exact_variance},
            "validation":{"n_samples":len(validation),"seed":102},"orders":{}}
    for order in orders:
        s=hc.SROM.build(input_srom,hc.SparrowModel(name),order=order,distribution=law)
        # Warm up separately before timing batch prediction.
        s.predict(validation[:100])
        started=perf_counter()
        predicted=s.predict(validation)
        prediction_seconds=perf_counter()-started
        error=predicted-truth
        started=perf_counter()
        estimate=s.moments(n_samples=n_samples,seed=103,orders=(1,2,3,4),sampler="iid")
        integration_seconds=perf_counter()-started
        result["orders"][order]={
            "construction":s.construction_diagnostics,
            "coefficient_count_per_anchor":s.coefficient_count,
            "statistics":asdict(estimate),
            "errors":{"rmse":float(np.sqrt(np.mean(error**2))),
                      "sampled_max_absolute_error":float(np.max(np.abs(error))),
                      "paired_mean_bias":float(error.mean()),
                      "mean_error":estimate.mean-exact_mean,
                      "variance_error":estimate.variance-exact_variance},
            "prediction_seconds":prediction_seconds,
            "predictions_per_second":len(validation)/prediction_seconds,
            "integration_seconds":integration_seconds,
        }
    return result


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--output',type=Path,default=Path('examples/results/baseline.json'))
    parser.add_argument('--n-samples',type=int,default=100000)
    parser.add_argument('--validation-samples',type=int,default=20000,
                        help='Explicit number of original-model values for independent validation')
    args=parser.parse_args()
    if args.n_samples < 2 or args.validation_samples < 1:
        parser.error('n-samples must be >=2 and validation-samples must be positive')
    mu=np.array([.2,-.3]);cov=np.array([[1,.4],[.4,.7]])
    A=np.array([[1,.5],[.5,2]]);linear=np.array([1.,2.])
    gradient=linear+2*A@mu
    mean=1+linear@mu+np.trace(A@cov)+mu@A@mu
    variance=2*np.trace(A@cov@A@cov)+gradient@cov@gradient
    ivar=7**2/8+.1*np.pi**4/5+.1**2*np.pi**8/18+.5
    report={
        "description":"Initial workflow verification; timing is one local run, not a paper performance claim.",
        "environment":{"python":platform.python_version(),"platform":platform.platform(),
                       "numpy":np.__version__,"scipy":scipy.__version__,"honeycomb_uq":hc.__version__,
                       "machine":platform.machine(),"processor":platform.processor()},
        "script_sha256":hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "compiled_module_sha256":hashlib.sha256(Path(hc._core.__file__).read_bytes()).hexdigest(),
        "correlated_polynomial":run_case(hc.MultivariateNormal(mu,cov),'polynomial',polynomial,
                                         mean,variance,8,(2,),args.n_samples,args.validation_samples),
        "ishigami":run_case(hc.Independent([hc.Uniform(-np.pi,np.pi)]*3),'ishigami',ishigami,
                            3.5,ivar,32,(2,4,6),args.n_samples,args.validation_samples),
    }
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(report,indent=2,default=as_json,allow_nan=False)+'\n')
    for name in ('correlated_polynomial','ishigami'):
        case=report[name]
        fit=case['input_fit']
        print(f"{name}: input fit {fit['status']}, {fit['evaluations']} evaluations, "
              f"{fit['elapsed_seconds']:.3f} s, objective {fit['initial_objective']:.3g} -> {fit['objective']:.3g}")
        for order,run in case['orders'].items():
            err=run['errors']
            print(f"  order {order}: RMSE={err['rmse']:.4g}, mean error={err['mean_error']:.4g}, "
                  f"variance error={err['variance_error']:.4g}, "
                  f"prediction rate={run['predictions_per_second']:.3g}/s")
    print(f"Detailed configuration and results: {args.output}")


if __name__=='__main__':
    main()
