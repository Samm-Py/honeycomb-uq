import math
import unittest
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import patch
import numpy as np
from numpy.testing import assert_allclose, assert_array_equal

import honeycomb_uq as ss
from honeycomb_uq.optimizer import _SmoothObjective


def polynomial(x):
    a, b = x.T
    return 1+a+2*b+a*a+a*b+2*b*b


class DistributionTests(unittest.TestCase):
    def test_correlated_gaussian_statistics(self):
        mean = np.array([.7, -.4])
        cov = np.array([[1., .6], [.6, 2.]])
        law = ss.MultivariateNormal(mean, cov)
        assert_allclose(law.cross_moments(), cov+np.outer(mean,mean))
        sample = law.sample(100000, 30)
        assert_allclose(sample.mean(0), mean, atol=.015)
        assert_allclose(np.cov(sample.T), cov, atol=.025)
        assert_array_equal(law.sample(20,42),law.sample(20,42))

    def test_independent_moments(self):
        law = ss.Independent([ss.Uniform(-2,2),ss.Normal(3,2)])
        assert_allclose(law.raw_moments([1,2]), [[0,4/3],[3,13]])
        assert_allclose(law.cross_moments(),[[4/3,0],[0,13]])
        self.assertTrue(law.contains(law.sample(100,2)).all())

    def test_invalid_laws(self):
        for cov in ([[1,1],[1,1]], [[1,2],[2,1]], [[1,0],[1,1]]):
            with self.assertRaises(ValueError): ss.MultivariateNormal([0,0],cov)
        with self.assertRaises(ValueError): ss.Normal(0,0)
        with self.assertRaises(ValueError): ss.Uniform(1,1)
        with self.assertRaises(ValueError): ss.Independent([])


class OptimizerTests(unittest.TestCase):
    def test_joint_analytic_gradient(self):
        law = ss.MultivariateNormal([.1,-.2,.3], [[1,.2,.1],[.2,.7,-.1],[.1,-.1,1.3]])
        obj = _SmoothObjective(law,4,(1,2,3,4),law.quantiles(np.linspace(.05,.95,9)),
                               np.array([.2,.3,.4]), np.array([.7,.3,1.2]),
                               {"cdf": .7, "moments": [[1,2,3,4]], "cross": [2,3,4]})
        x = np.random.default_rng(11).normal(size=(4,3))*.5
        z = np.r_[x.ravel(),[.1,.2,.3,.4]]
        value, grad = obj.evaluate(z)
        numeric = []
        for j in range(len(z)):
            step = np.zeros_like(z); step[j] = 1e-6
            numeric.append((obj.evaluate(z+step)[0]-obj.evaluate(z-step)[0])/2e-6)
        self.assertTrue(np.isfinite(value))
        assert_allclose(grad,numeric,rtol=2e-6,atol=2e-7)

    def test_fit_reproducibility_and_diagnostics(self):
        law = ss.MultivariateNormal([.2,-.1],[[1,.45],[.45,.8]])
        a = ss.optimize_input_srom(law,8,seed=12,max_seconds=None)
        b = ss.optimize_input_srom(law,8,seed=12,max_seconds=None)
        assert_array_equal(a.support,b.support)
        assert_array_equal(a.probabilities,b.probabilities)
        self.assertTrue((a.probabilities>=0).all())
        self.assertAlmostEqual(a.probabilities.sum(),1,places=8)
        self.assertLess(a.diagnostics['objective'], a.diagnostics['initial_objective']/10)
        self.assertNotEqual(a.diagnostics['smooth_residuals']['cdf'],a.diagnostics['discrete_residuals']['cdf'])
        self.assertEqual(a.diagnostics['starts'],1)

    def test_fixed_support_known_probability_solution(self):
        law = ss.Independent([ss.Normal(.4,1)])
        fitted = ss.optimize_input_srom(law,2,initial_support=[[-1],[1]],optimize_locations=False,
                                       moment_orders=(1,),objective_weights=(0,1,0),max_seconds=None)
        assert_array_equal(fitted.support,[[-1],[1]])
        assert_allclose(fitted.probabilities,[.3,.7],atol=1e-8)

    def test_feasible_budget_exit(self):
        law=ss.Independent([ss.Uniform(-1,1)])
        fit=ss.optimize_input_srom(law,5,max_evaluations=1,max_seconds=None)
        self.assertEqual(fit.diagnostics['status'],'evaluation_budget_exhausted')
        self.assertFalse(fit.diagnostics['converged'])
        self.assertEqual(fit.diagnostics['evaluations'],1)
        self.assertAlmostEqual(fit.probabilities.sum(),1)

    def test_time_exit_without_feasible_result(self):
        law=ss.Independent([ss.Uniform(-1,1)])
        with self.assertRaisesRegex(RuntimeError,'without a feasible'):
            ss.optimize_input_srom(law,3,max_seconds=1e-12)

    def test_cancellation_returns_best(self):
        calls=[]
        def stop():
            calls.append(1)
            return len(calls)>2
        fit=ss.optimize_input_srom(ss.Independent([ss.Normal(0,1)]),5,
                                  cancellation=stop,max_seconds=None)
        self.assertEqual(fit.diagnostics['status'],'cancelled')
        self.assertTrue(np.isfinite(fit.diagnostics['objective']))

    def test_invalid_fit_settings(self):
        law=ss.Independent([ss.Normal(0,1)])
        for kwargs in ({'smoothing_widths':0},{'statistic_scales':{'moments':0}},
                       {'moment_orders':(0,)},{'max_seconds':0},{'max_iterations':0},
                       {'objective_weights':(0,0,0)},{'initial_support':[[np.nan],[0]]}):
            with self.subTest(kwargs=kwargs),self.assertRaises(ValueError):
                ss.optimize_input_srom(law,2,**kwargs)


class AtlasTests(unittest.TestCase):
    def setUp(self):
        self.input=ss.InputSROM([[-1,0],[1,2],[0,-1]],[.5,.5,0])

    def test_full_mixed_jets_and_exactness(self):
        model=ss.SparrowModel('polynomial')
        jets=model.jets(self.input.support,2)
        assert_allclose(jets[:,3:],[[1,1,2]]*3)
        surrogate=ss.SROM.build(self.input,model,order=2)
        x=np.random.default_rng(5).normal(size=(1000,2))*3
        assert_allclose(surrogate.predict(x),polynomial(x),atol=5e-14)
        assert_allclose(surrogate.predict(self.input.support),polynomial(self.input.support))
        self.assertEqual(surrogate.construction_diagnostics['model_evaluations'],3)

    def test_zero_weight_anchor_is_not_pruned(self):
        s=ss.SROM.from_jets(self.input,[[1],[2],[99]],order=0)
        y,ids=s.predict([[0,-1]],return_cells=True)
        self.assertEqual(y[0],99)
        self.assertEqual(ids[0],2)

    def test_ties_and_lookup_against_numpy(self):
        s=ss.SROM.from_jets(self.input,[[1],[2],[3]],order=0)
        x=np.r_[[[0,1]],np.random.default_rng(14).normal(size=(300,2))]
        y,ids=s.predict(x,return_cells=True)
        expected=np.argmin(np.sum((x[:,None,:]-self.input.support[None,:,:])**2,axis=-1),axis=1)
        assert_array_equal(ids,expected)
        assert_array_equal(y,expected+1)
        self.assertEqual(ids[0],0)

    def test_order_zero_and_high_order_normalization(self):
        inp=ss.InputSROM([[.3]],[1])
        for order in (0,1,2,4,6):
            jets=ss.SparrowModel('exp').jets(inp.support,order)
            expected=[[math.exp(.3)/math.factorial(j) for j in range(order+1)]]
            assert_allclose(jets,expected,rtol=1e-14)
        # Supplied jets have no compiled-provider ceiling at order six.
        s=ss.SROM.from_jets(inp,[[math.exp(.3)/math.factorial(j) for j in range(11)]],order=10)
        assert_allclose(s.predict([[.2],[.4]]),np.exp([.2,.4]),rtol=1e-14)

    def test_ishigami_jet_mixed_derivatives(self):
        anchor=np.array([[.4,-.3,.8]])
        jets=ss.SparrowModel('ishigami').jets(anchor,4)[0]
        layout=list(map(tuple,ss.multi_indices(3,4)))
        x,y,z=anchor[0]
        self.assertAlmostEqual(jets[layout.index((1,0,1))], .4*z**3*np.cos(x))
        self.assertAlmostEqual(jets[layout.index((0,2,0))],7*np.cos(2*y))
        self.assertAlmostEqual(jets[layout.index((0,0,4))],.1*np.sin(x))

    def test_all_ishigami_coefficients_against_analytic_formula(self):
        anchors=np.random.default_rng(19).uniform(-3,3,size=(5,3))
        ad=ss.SparrowModel('ishigami').jets(anchors,6)
        reference=np.zeros_like(ad)
        for col,(i,j,k) in enumerate(ss.multi_indices(3,6)):
            i,j,k=int(i),int(j),int(k)
            if j==0:
                sine=np.sin(anchors[:,0]+i*np.pi/2)/math.factorial(i)
                if k==0: reference[:,col]+=sine
                if k<=4: reference[:,col]+=.1*math.comb(4,k)*anchors[:,2]**(4-k)*sine
            if i==0 and k==0:
                reference[:,col]+=-3.5*2**j*np.cos(2*anchors[:,1]+j*np.pi/2)/math.factorial(j)
                if j==0: reference[:,col]+=3.5
        assert_allclose(ad,reference,atol=2e-14,rtol=2e-14)

    def test_all_honeycomb_coefficients_against_analytic_formula(self):
        # f = (1/3) sum_i cos(k u_i.x), k = 2 pi, u_i unit vectors at 120 degrees; D^a cos(k u.x) = k^|a| u^a cos(k u.x + |a| pi/2).
        k, s = 2*np.pi, np.sqrt(3)/2
        waves = np.array([[1., 0.], [-.5, s], [-.5, -s]])
        anchors = np.random.default_rng(23).normal(0., .4, size=(5, 2))

        def reference(order, directions):          # coefficients of t -> f(anchor + directions t)
            out = np.zeros((len(anchors), len(ss.multi_indices(2, order))))
            for col, (a, b) in enumerate(ss.multi_indices(2, order)):
                a, b = int(a), int(b)
                for u in waves:
                    v = directions.T @ u
                    out[:, col] += k**(a+b)*v[0]**a*v[1]**b*np.cos(k*anchors @ u+(a+b)*np.pi/2)/(3*math.factorial(a)*math.factorial(b))
            return out

        model = ss.SparrowModel('honeycomb')
        assert_allclose(model.jets(anchors, 6), reference(6, np.eye(2)), atol=1e-12, rtol=1e-12)
        rotation = np.array([[np.cos(.7), -np.sin(.7)], [np.sin(.7), np.cos(.7)]])
        directional = model.directional_jets(anchors, np.repeat(rotation[None], len(anchors), axis=0), 6)
        assert_allclose(directional, reference(6, rotation), atol=1e-12, rtol=1e-12)

    def test_all_honeycomb_ridge_coefficients_against_analytic_formula(self):
        # f(x) = h(W^T x) + 0.003 |x|^2 in 20 inputs, h the honeycomb function, W ridge_polynomial's two orthonormal
        # directions. Along a basis B at a: each wave gives k^|a| v^a cos(k (W u).a + |a| pi/2) / (3 a!) with v = B^T W u,
        # and the bowl 0.003 (|a|^2 + 2 (B^T a).t + t^T B^T B t).
        d, k, s, delta = 20, 2*np.pi, np.sqrt(3)/2, .003
        i = np.arange(d)
        W = np.stack([np.ones(d)/np.sqrt(d), (i-(d-1)/2)/np.sqrt(d*(d*d-1)/12)], axis=1)
        waves = np.array([[1., 0.], [-.5, s], [-.5, -s]])
        rng = np.random.default_rng(29)
        anchors = rng.normal(0., .2, size=(4, d))

        def reference(order, B):
            r = B.shape[1]
            index = np.asarray(ss.multi_indices(r, order), dtype=int)
            out = np.zeros((len(anchors), len(index)))
            G, linear = B.T @ B, anchors @ B
            for col, a in enumerate(index):
                n = int(a.sum())
                for u in waves:
                    v = B.T @ (W @ u)
                    out[:, col] += (k**n*np.prod(v**a)*np.cos(k*anchors @ (W @ u)+n*np.pi/2)
                                    /(3*np.prod([math.factorial(int(m)) for m in a])))
                nz = np.flatnonzero(a)
                if n == 0: out[:, col] += delta*np.sum(anchors**2, axis=1)
                elif n == 1: out[:, col] += 2*delta*linear[:, nz[0]]
                elif n == 2: out[:, col] += delta*(G[nz[0], nz[0]] if len(nz) == 1 else 2*G[nz[0], nz[1]])
            return out

        model = ss.SparrowModel('honeycomb_ridge')
        assert_allclose(model.jets(anchors, 2), reference(2, np.eye(d)), atol=1e-12, rtol=1e-12)
        for rank in (1, 2, 3):
            B = rng.normal(0., .5, size=(d, rank))          # not orthonormal: magnitudes are kept
            directional = model.directional_jets(anchors, np.repeat(B[None], len(anchors), axis=0), 6)
            with self.subTest(rank=rank):
                assert_allclose(directional, reference(6, B), atol=1e-12, rtol=1e-12)
        with self.assertRaises(ValueError):
            model.jets(anchors, 3)

    def test_invalid_atlases(self):
        with self.assertRaises(ValueError): ss.InputSROM([[0],[1]],[.2,.2])
        for support,coefficients,order in (([[0],[0]],[[1],[2]],0),
                                           ([[0],[1]],[[1,np.nan],[2,3]],1),
                                           ([[0],[1]],[[1],[2]],2)):
            with self.subTest(support=support),self.assertRaises(ValueError):
                ss.SROM.from_jets(ss.InputSROM(support,[.5,.5]),coefficients,order=order)

    def test_preflight_before_jets(self):
        model=ss.SparrowModel('polynomial')
        with patch.object(model,'jets',side_effect=AssertionError('model called')):
            for kwargs in ({'order':2,'max_model_evaluations':2},
                           {'order':2,'max_coefficient_bytes':8},
                           {'order':2,'max_coefficients_per_cell':2}, {'order':7}):
                with self.subTest(kwargs=kwargs),self.assertRaises(ValueError):
                    ss.SROM.build(self.input,model,**kwargs)

    def test_native_buffers(self):
        s=ss.SROM.build(self.input,ss.SparrowModel('polynomial'),order=2)
        x=np.array([[0.,0.],[1.,1.]])
        out=np.empty(2);ids=np.empty(2,dtype=np.uintp);dist=np.empty(2)
        returned=s.predict_into(x,out,scratch=s.make_scratch(),cell_ids=ids,squared_distances=dist)
        self.assertIs(returned,out)
        assert_allclose(out,polynomial(x))
        assert_allclose(dist,np.min(((x[:,None]-self.input.support[None,:])**2).sum(2),axis=1))
        with self.assertRaises(ValueError): s.predict_into(x,out.astype(np.float32))
        with self.assertRaises(ValueError): s.predict_into(x,x.ravel()[:2])
        misaligned=np.ndarray((2,),dtype=np.float64,buffer=bytearray(17),offset=1)
        with self.assertRaises(ValueError): s.predict_into(x,misaligned)
        out.setflags(write=False)
        with self.assertRaises((ValueError,BufferError)): s.predict_into(x,out)
        with self.assertRaises(ValueError): s.predict([[np.nan,0]])
        self.assertEqual(len(s.predict(np.empty((0,2)))),0)

    def test_concurrent_read_only_prediction(self):
        s=ss.SROM.build(self.input,ss.SparrowModel('polynomial'),order=2)
        x=np.random.default_rng(22).normal(size=(1000,2))
        with ThreadPoolExecutor(max_workers=3) as pool:
            predictions=list(pool.map(s.predict,[x]*6))
        for y in predictions: assert_allclose(y,polynomial(x),atol=1e-13)

    def test_declared_support_rejection(self):
        law=ss.Independent([ss.Uniform(-2,2),ss.Uniform(-2,2)])
        s=ss.SROM.build(self.input,ss.SparrowModel('polynomial'),order=2,distribution=law)
        with self.assertRaises(ValueError): s.predict([[3,0]])


class WorkflowTests(unittest.TestCase):
    def test_correlated_polynomial_end_to_end(self):
        law=ss.MultivariateNormal([.2,-.3],[[1,.4],[.4,.7]])
        s=ss.SROM.fit(law,size=8,model=ss.SparrowModel('polynomial'),order=2,
                      optimizer_options={'seed':11,'max_seconds':None},anchors='srom')
        sample=law.sample(10000,102)
        assert_allclose(s.predict(sample),polynomial(sample),atol=1e-13)
        estimate=s.moments(n_samples=100000,seed=103,orders=(0,1,2,3,4),sampler="iid")
        A=np.array([[1,.5],[.5,2]])
        linear=np.array([1,2])
        mu,cov=law.mean,law.covariance
        exact_mean=1+linear@mu+np.trace(A@cov)+mu@A@mu
        g=linear+2*A@mu
        exact_var=2*np.trace(A@cov@A@cov)+g@cov@g
        self.assertLess(abs(estimate.mean-exact_mean),5*estimate.mean_standard_error)
        self.assertLess(abs(estimate.variance-exact_var),.035*exact_var)
        self.assertEqual(estimate.raw_moments[0],1.)
        self.assertEqual(estimate.cell_counts.sum(),estimate.n_samples)
        # Fitted discrete weights never replace target-law integration weights.
        alternate=ss.InputSROM(s.input_srom.support,np.r_[1.,np.zeros(7)])
        s2=ss.SROM.from_jets(alternate,s.coefficients,order=2,distribution=law)
        assert_allclose(s.moments(n_samples=10000,seed=5,sampler="iid").mean,
                        s2.moments(n_samples=10000,seed=5,sampler="iid").mean,rtol=0,atol=0)

    def test_centered_variance_large_offset(self):
        law=ss.Independent([ss.Normal(0,1)])
        s=ss.SROM.from_jets(ss.InputSROM([[0]],[1]),[[1e10,1]],order=1,distribution=law)
        result=s.moments(n_samples=100000,seed=42,sampler="iid")
        self.assertAlmostEqual(result.variance,1,delta=.02)


if __name__=='__main__':
    unittest.main()
