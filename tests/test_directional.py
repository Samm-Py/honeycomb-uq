"""Independent polynomial/coordinate-change checks for variable cell shapes."""
import math
import unittest
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import patch
import numpy as np
from numpy.testing import assert_allclose, assert_array_equal
import sparrow_srom as ss


def polynomial(x):
    a, b = x.T
    return 1+a+2*b+a*a+a*b+2*b*b


class DirectionalTests(unittest.TestCase):
    def test_shared_basis_matches_per_cell_bases_and_owns_immutable_data(self):
        rng = np.random.default_rng(73)
        law = ss.MultivariateNormal(np.zeros(3), np.diag([.01, 4., 81.]))
        inp = ss.InputSROM(law.sample(4, 3), [.25]*4)
        coefficients = rng.normal(size=(4, 6))
        queries = law.sample(200, 4)
        basis = np.array([[2., .5], [0., 1.], [-.3, .2]])
        reference = ss.SROM.from_jets(inp, coefficients, order=2, distribution=law,
                                      directions=[basis.copy() for _ in range(4)])
        expected = reference.predict_truncations(queries)
        for as_list in (False, True):
            supplied = basis.tolist() if as_list else basis.copy()
            shared = ss.SROM.from_jets(inp, coefficients, order=2, distribution=law, directions=supplied)
            assert_array_equal(shared.coordinate_maps, reference.coordinate_maps)
            assert_array_equal(shared.predict_truncations(queries), expected)
            # Neither the caller's input nor exposed shared arrays may change
            # the geometry retained for refinement and prepared-point reuse.
            supplied[0][0] = -10.
            for array in (*shared.directions, *shared.coordinate_maps):
                with self.assertRaises(ValueError):
                    array.setflags(write=True)
            assert_array_equal(shared.predict_truncations(queries), expected)
            assert_array_equal(shared.directions, reference.directions)

    def test_nonorthogonal_full_rank_polynomial_and_mixed_coefficients(self):
        inp = ss.InputSROM([[-1, .3], [.7, -2]], [.4, .6])
        bases = [np.array([[2., 1.], [0., 3.]]), np.array([[1., -.5], [.4, 2.]])]
        model = ss.SparrowModel('polynomial')
        surrogate = ss.SROM.build(inp, model, order=2, directions=bases)
        hessian = np.array([[2., 1.], [1., 4.]])
        for k, b in enumerate(bases):
            gradient = np.array([1., 2.])+hessian @ inp.support[k]
            h = b.T @ hessian @ b
            expected = [polynomial(inp.support[k:k+1])[0], *(b.T @ gradient), h[0,0]/2, h[0,1], h[1,1]/2]
            assert_allclose(surrogate.coefficients[k], expected, atol=1e-13)
            assert_allclose(surrogate.coordinate_maps[k] @ b, np.eye(2), atol=1e-14)
        x = np.random.default_rng(45).normal(size=(1000, 2))*4
        assert_allclose(surrogate.predict(x), polynomial(x), atol=2e-12)
        rebuilt = ss.SROM.from_jets(inp, surrogate.coefficients, order=2, directions=bases)
        assert_allclose(rebuilt.predict(x), surrogate.predict(x))
        self.assertEqual(surrogate.construction_diagnostics['total_coefficients'], 12)

    def test_high_order_ishigami_change_of_basis_and_projection(self):
        inp = ss.InputSROM([[.3, -.4, .7]], [1])
        x = np.random.default_rng(32).normal(size=(200,3))*.4
        model = ss.SparrowModel('ishigami')
        for order in (0, 1, 2, 4, 6):
            full = ss.SROM.build(inp, model, order=order)
            for b in (np.array([[1., .3, 0.], [0., 2., .5], [.4, 0., 1.]]),
                      np.array([[1., .3], [.4, 2.], [-.2, .5]]), np.array([[2.], [-1.], [.5]])):
                directional = ss.SROM.build(inp, model, order=order, directions=b)
                projected = inp.support + (x-inp.support) @ np.linalg.pinv(b).T @ b.T
                assert_allclose(directional.predict(x), full.predict(projected), rtol=2e-12, atol=2e-12)

    def test_rank_one_direction_magnitude_and_factorial(self):
        inp = ss.InputSROM([[.3]], [1])
        s = ss.SROM.build(inp, ss.SparrowModel('exp'), order=6, directions=[[2.]])
        assert_allclose(s.coefficients[0], [np.exp(.3)*2**j/math.factorial(j) for j in range(7)])
        assert_allclose(s.predict([[.2], [.4]]), np.exp([.2, .4]), rtol=3e-11)

    def test_mixed_ranks_orders_and_original_cell_ids(self):
        inp = ss.InputSROM([[-2,0], [0,0], [2,0], [0,3]], [.3,.4,0,.3])
        bases = [np.array([[1.],[2.]]), np.array([[2.,1.],[0.,3.]]),
                 np.array([[0.],[3.]]), np.array([[1.,.2],[.1,1.]])]
        orders = [0, 1, 2, 4]
        s = ss.SROM.build(inp, ss.SparrowModel('polynomial'), order=orders, directions=bases)
        x = np.r_[np.random.default_rng(12).normal(size=(500,2))*3, [[-1,0], [2,0]]]
        y, ids = s.predict(x, return_cells=True)
        reference_ids = np.argmin(((x[:,None,:]-inp.support)**2).sum(2),axis=1)
        assert_array_equal(ids, reference_ids)
        expected = []
        h = np.array([[2.,1.],[1.,4.]])
        for point, k in zip(x, reference_ids):
            anchor = inp.support[k]
            delta = bases[k] @ np.linalg.pinv(bases[k]) @ (point-anchor)
            value = polynomial(anchor[None,:])[0]
            if orders[k] >= 1: value += (np.array([1.,2.])+h @ anchor) @ delta
            if orders[k] >= 2: value += delta @ h @ delta/2
            expected.append(value)
        assert_allclose(y, expected, atol=2e-12)
        assert_array_equal(s.coefficient_counts, [1,3,3,15])
        assert_array_equal(s.coefficient_offsets, [0,1,4,7,22])
        self.assertEqual(sum(row.size for row in s.coefficients),22)
        self.assertEqual(s.construction_diagnostics['model_evaluations'],4)
        distances = np.empty(len(x)); output = np.empty(len(x)); outids = np.empty(len(x),dtype=np.uintp)
        s.predict_into(x, output, scratch=s.make_scratch(), cell_ids=outids, squared_distances=distances)
        assert_allclose(distances, ((x-inp.support[reference_ids])**2).sum(1))
        assert_array_equal(outids, ids)
        with ThreadPoolExecutor(4) as pool:
            for result in pool.map(s.predict, [x]*8): assert_array_equal(result,y)

    def test_nonuniform_full_orders_match_single_cell_references(self):
        inp = ss.InputSROM([[-1,0],[1,0],[0,2]], [.3,.4,.3])
        orders = [0,1,4]
        model = ss.SparrowModel('polynomial')
        s = ss.SROM.build(inp, model, order=orders)
        x = np.random.default_rng(92).normal(size=(100,2))*3
        y, ids = s.predict(x, return_cells=True)
        for k, order in enumerate(orders):
            ref = ss.SROM.build(ss.InputSROM(inp.support[k:k+1],[1]),model,order=order)
            assert_allclose(y[ids==k],ref.predict(x[ids==k]))
        self.assertIsNone(s.directions)
        self.assertEqual(s.construction_diagnostics['total_coefficients'],19)

    def test_reduced_ridge_polynomial_in_twenty_dimensions(self):
        d = 20
        b = np.column_stack([np.ones(d)/np.sqrt(d),
                             (np.arange(d)-(d-1)/2)/np.sqrt(d*(d*d-1)/12)])
        inp = ss.InputSROM(np.random.default_rng(33).normal(size=(4,d)), [.25]*4)
        model = ss.SparrowModel('ridge_polynomial')
        full = ss.SROM.build(inp,model,order=2)
        reduced = ss.SROM.build(inp,model,order=2,directions=b)
        x = np.random.default_rng(34).normal(size=(800,d))
        expected = polynomial(x @ b)
        assert_allclose(reduced.predict(x),expected,atol=1e-12)
        assert_allclose(full.predict(x),expected,atol=1e-12)
        self.assertEqual(full.construction_diagnostics['total_coefficients'],4*231)
        self.assertEqual(reduced.construction_diagnostics['total_coefficients'],4*6)

    def test_supplied_high_order_reduced_jets_and_missing_terms(self):
        inp = ss.InputSROM([[0.,0.,0.]], [1])
        s = ss.SROM.from_jets(inp, [[1/math.factorial(j) for j in range(11)]],
                             order=10, directions=[[1.],[0.],[0.]])
        assert_allclose(s.predict([[.1,100.,-20.]]),np.exp([.1]),rtol=1e-14)
        with self.assertRaisesRegex(ValueError,'including all mixed terms'):
            ss.SROM.from_jets(inp, [[1,2,3,4,5]], order=2, directions=np.eye(3)[:,:2])

    def test_supplied_rank_exceeds_compiled_registry_and_copied_coefficients(self):
        b, _ = np.linalg.qr(np.random.default_rng(7).normal(size=(7,4)))
        indices = ss.multi_indices(4,2)
        coefficients = np.zeros((1,len(indices)))
        # h(t) = t0*t3 + 2*t2^2, with both a mixed and a factorial-normalized term.
        coefficients[0,np.flatnonzero(np.all(indices==[1,0,0,1],axis=1))[0]] = 1
        coefficients[0,np.flatnonzero(np.all(indices==[0,0,2,0],axis=1))[0]] = 2
        s = ss.SROM.from_jets(ss.InputSROM(np.zeros((1,7)),[1]),coefficients,order=2,directions=b)
        coefficients[:] = 0
        x = np.random.default_rng(8).normal(size=(50,7)); t = x @ b
        assert_allclose(s.predict(x), t[:,0]*t[:,3]+2*t[:,2]**2, atol=1e-13)

    def test_all_preflight_failures_before_any_model_calls(self):
        inp = ss.InputSROM([[0.,0.],[1.,1.]], [.5,.5])
        model = ss.SparrowModel('polynomial')
        cases = [dict(order=2,directions=[np.eye(2),np.zeros((2,1))]),
                 dict(order=2,directions=np.array([[1.,0.],[0.,1e-11]])),
                 dict(order=[1,7],directions=np.eye(2)),
                 dict(order=[1,2],directions=np.eye(2),max_model_evaluations=1),
                 dict(order=[1,2],directions=np.eye(2),max_coefficient_bytes=71),
                 dict(order=[1,2],directions=np.eye(2),max_coefficients_per_cell=5),
                 dict(order=[1,2,3]), dict(order=[1,-1]), dict(order=[1,True]),
                 dict(order=2,directions=[np.eye(2)]),
                 dict(order=2,directions=np.array([[np.nan],[1.]]))]
        with patch.object(model,'directional_jets',side_effect=AssertionError('model called')), \
             patch.object(model,'jets',side_effect=AssertionError('model called')):
            for kwargs in cases:
                with self.subTest(kwargs=kwargs), self.assertRaises(ValueError): ss.SROM.build(inp,model,**kwargs)

    def test_basis_copied_and_bad_provider_output_rejected(self):
        inp = ss.InputSROM([[0.,0.]], [1])
        b = np.eye(2)
        s = ss.SROM.build(inp,ss.SparrowModel('polynomial'),order=2,directions=b)
        b[:] = 0
        assert_allclose(s.predict([[1.,2.]]),[17])
        self.assertFalse(s.directions[0].flags.writeable)
        model = ss.SparrowModel('polynomial')
        with patch.object(model,'directional_jets',return_value=np.ones((1,5))):
            with self.assertRaisesRegex(ValueError,'provider returned invalid'):
                ss.SROM.build(inp,model,order=2,directions=np.eye(2))

    def test_fit_and_moments_directional(self):
        law = ss.MultivariateNormal([0.,0.], np.eye(2))
        s = ss.SROM.fit(law,size=3,model=ss.SparrowModel('polynomial'),order=[2,3,2],
                        directions=np.array([[2.,1.],[0.,3.]]),
                        optimizer_options={'seed':4,'max_iterations':5,'max_seconds':None},anchors='srom')
        estimate = s.moments(n_samples=30000,seed=18,batch_size=4000,sampler="iid")
        self.assertLess(abs(estimate.mean-4), 5*estimate.mean_standard_error)
        self.assertEqual(estimate.cell_counts.sum(),30000)


if __name__ == '__main__': unittest.main()
