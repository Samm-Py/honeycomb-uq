"""Local PCA against direct conditional moments and known spectral edge cases."""
import unittest
import json
from unittest.mock import patch
import numpy as np
from numpy.testing import assert_allclose, assert_array_equal
import honeycomb_uq as ss


class Cloud:
    """Deterministic joint sampler for exact geometry tests, with a draw counter."""
    def __init__(self, points):
        self.points = np.asarray(points,dtype=float)
        self.dimension = self.points.shape[1]
        self.drawn = 0
    def sample(self, size, seed=None):
        values = self.points[self.drawn:self.drawn+size].copy()
        self.drawn += size
        return values
    def contains(self, x):
        return np.isfinite(x).all(axis=-1)


def policy(n, **kwargs):
    return ss.LocalPCA(geometry_samples=n,max_geometry_samples=n,min_cell_samples=3,**kwargs)


class LocalPCATests(unittest.TestCase):
    def test_conditional_covariance_not_global_covariance_or_weights(self):
        grid = np.tile([[-1,-1],[-1,1],[1,-1],[1,1]],(8,1))
        left = grid*[1.5,.1]+[-3.,.2]
        right = grid*[.1,1.5]+[3.,-.4]
        points = np.r_[left,right]
        inp = ss.InputSROM([[-3,0],[3,0]],[1,0])
        result = policy(len(points),variance_fraction=.98,batch_size=11).select(inp,Cloud(points))
        ids = np.argmin(((points[:,None,:]-inp.support)**2).sum(2),axis=1)
        assert_array_equal(result.counts,np.bincount(ids))
        for k in range(2):
            cell = points[ids==k]
            assert_allclose(result.means[k],cell.mean(0),atol=1e-14)
            values, vectors = np.linalg.eigh(np.cov(cell,rowvar=False))
            assert_allclose(result.eigenvalues[k],values[::-1],atol=1e-14)
            assert_allclose(result.bases[k] @ result.bases[k].T,np.outer(vectors[:,-1],vectors[:,-1]),atol=1e-14)
        assert_array_equal(result.ranks,[1,1])
        self.assertEqual(result.diagnostics['model_evaluations'],0)
        self.assertAlmostEqual(result.diagnostics['cells'][0]['discarded_mean_offset_norm'],.2)
        self.assertAlmostEqual(result.diagnostics['cells'][1]['discarded_mean_offset_norm'],0.)
        self.assertFalse(result.bases[0].flags.writeable)
        json.dumps(result.diagnostics,allow_nan=False)

    def test_joint_correlated_sampling_and_reproducibility(self):
        q, _ = np.linalg.qr(np.random.default_rng(9).normal(size=(3,3)))
        law = ss.MultivariateNormal([.2,-.1,.5],q @ np.diag([4.,.3,.01]) @ q.T)
        inp = ss.InputSROM([[0,0,0]],[1])
        p = policy(4096,variance_fraction=.95,batch_size=128,seed=51)
        a,b = p.select(inp,law,metric="physical"),p.select(inp,law,metric="physical")
        assert_array_equal(a.bases[0],b.bases[0])
        x = law.sample(4096,51)
        assert_allclose(a.means[0],x.mean(0),atol=1e-14)
        assert_allclose(a.eigenvalues[0],np.linalg.eigvalsh(np.cov(x,rowvar=False))[::-1],atol=1e-13)
        # Default standardized metric: PCA of the inputs in standard deviations, bases returned physically.
        s = p.select(inp,law)
        w = s.lookup_weights
        self.assertIsNotNone(w)
        values, vectors = np.linalg.eigh(np.cov(x*w,rowvar=False))
        assert_allclose(s.eigenvalues[0],values[::-1],atol=1e-12)
        assert_allclose(s.means[0],x.mean(0),atol=1e-12)
        for j,vector in enumerate(vectors[:,::-1][:,:s.ranks[0]].T):
            basis = s.bases[0][:,j]*w                       # back in metric coordinates
            self.assertAlmostEqual(abs(basis @ vector),1.,places=10)
        assert_array_equal(a.ranks,[2])
        for vector in a.bases[0].T:
            self.assertGreater(vector[np.argmax(abs(vector))],0)
        # A different batching of the same MVN stream has the same covariance.
        c = policy(4096,variance_fraction=.95,batch_size=333,seed=51).select(inp,law,metric="physical")
        assert_allclose(a.eigenvalues,c.eigenvalues,atol=1e-13)

    def test_expands_only_unresolved_geometry_within_budget(self):
        unit = np.array([[-.2,-.1],[-.2,.1],[.2,-.1],[.2,.1]])
        cloud = Cloud(np.r_[unit+[-2,0],unit+[2,0]])
        inp = ss.InputSROM([[-2,0],[2,0]],[.5,.5])
        result = ss.LocalPCA(geometry_samples=4,max_geometry_samples=8,batch_size=2,
                             min_cell_samples=3,variance_fraction=.75).select(inp,cloud)
        self.assertEqual(cloud.drawn,8)
        self.assertEqual(result.diagnostics['rounds'],[{'samples':4,'unresolved_cells':[1]},
                                                       {'samples':8,'unresolved_cells':[]}])
        self.assertEqual(result.diagnostics['samples'],8)
        self.assertEqual(result.diagnostics['eigensolves'],3)

    def test_explicit_rank_cap_is_reported_without_extra_sampling(self):
        points = np.array([[-3,-1],[-3,1],[3,-1],[3,1]])
        cloud = Cloud(points)
        p = ss.LocalPCA(geometry_samples=4,max_geometry_samples=40,min_cell_samples=3,
                         variance_fraction=.99,max_directions=1)
        result = p.select(ss.InputSROM([[0,0]],[1]),cloud)
        row = result.diagnostics['cells'][0]
        self.assertEqual(cloud.drawn,4)
        self.assertEqual(row['status'],'rank_capped')
        self.assertFalse(row['variance_target_reached'])
        self.assertAlmostEqual(row['retained_variance_fraction'],.9)
        self.assertEqual(row['required_rank'],2)

    def test_tied_cluster_retained_or_explicitly_unresolved(self):
        cloud = np.array([[1,0],[-1,0],[0,1],[0,-1]])
        inp = ss.InputSROM([[0,0]],[1])
        result = policy(4,variance_fraction=.49).select(inp,Cloud(cloud))
        assert_array_equal(result.ranks,[2])
        self.assertTrue(result.diagnostics['cells'][0]['cluster_expanded'])
        assert_allclose(result.bases[0] @ result.bases[0].T,np.eye(2))
        with self.assertRaises(ss.DirectionSelectionError) as caught:
            policy(4,variance_fraction=.49,max_directions=1).select(inp,Cloud(cloud))
        self.assertEqual(caught.exception.unresolved_cells,(0,))
        json.dumps(caught.exception.diagnostics,allow_nan=False)
        self.assertEqual(caught.exception.diagnostics['cells'][0]['pca_status'],'ambiguous_cutoff_at_rank_cap')
        result = policy(4,variance_fraction=.49,max_directions=1,
                        fallback_directions={0:[[2.],[0.]]}).select(inp,Cloud(cloud))
        row = result.diagnostics['cells'][0]
        self.assertEqual(row['status'],'fallback')
        self.assertEqual(row['pca_status'],'ambiguous_cutoff_at_rank_cap')
        assert_array_equal(result.bases[0],[[2.],[0.]])
        self.assertAlmostEqual(row['retained_variance_fraction'],.5)

    def test_zero_trace_rank_deficiency_and_empty_cells(self):
        inp = ss.InputSROM([[0,0]],[1])
        for points,reason in ((np.ones((4,2)),'zero_trace'),
                              (np.array([[-2,0],[-1,0],[1,0],[2,0]]),'rank_deficient_covariance')):
            with self.subTest(reason=reason),self.assertRaises(ss.DirectionSelectionError) as caught:
                policy(4).select(inp,Cloud(points))
            self.assertEqual(caught.exception.diagnostics['cells'][0]['pca_status'],reason)
        law = ss.MultivariateNormal([0,0],np.diag([1,.01]))
        inp = ss.InputSROM([[0,0],[100,100]],[1,0])
        with self.assertRaises(ss.DirectionSelectionError) as caught:
            ss.LocalPCA(geometry_samples=32,max_geometry_samples=96,min_cell_samples=3,batch_size=16).select(inp,law)
        self.assertEqual(caught.exception.unresolved_cells,(1,))
        self.assertEqual(caught.exception.diagnostics['samples'],96)
        result = policy(32,fallback_directions={1:np.eye(2)}).select(inp,law)
        self.assertTrue(np.isnan(result.means[1]).all())
        self.assertIsNone(result.diagnostics['cells'][1]['retained_variance_fraction'])
        self.assertIsNone(result.diagnostics['cells'][1]['discarded_mean_offset_norm'])

    def test_native_tie_assignment_and_large_offset_covariance(self):
        points = np.array([[0,0],[0,1],[-2,0],[2,0]],dtype=float)
        inp = ss.InputSROM([[-1,0],[1,0]],[.5,.5])
        result = policy(4,fallback_directions=np.eye(2)).select(inp,Cloud(points))
        assert_array_equal(result.counts,[3,1])
        offset = 1e10
        points = np.array([[-3,-1],[-3,1],[3,-1],[3,1]],dtype=float)+offset
        result = policy(4,batch_size=1,variance_fraction=.8).select(ss.InputSROM([[offset,offset]],[1]),Cloud(points))
        assert_allclose(result.means,[[offset,offset]],atol=1e-6)
        assert_allclose(result.eigenvalues,[np.linalg.eigvalsh(np.cov(points,rowvar=False))[::-1]],atol=2e-6)
        # A constant cloud needs a fallback, but its finite displacement norm
        # must not overflow solely from squaring a representable coordinate.
        result = policy(4,fallback_directions=[[1.],[0.]]).select(
            ss.InputSROM([[0,0]],[1]),Cloud(np.tile([0.,1e200],(4,1))))
        self.assertEqual(result.diagnostics['cells'][0]['discarded_mean_offset_norm'],1e200)
        json.dumps(result.diagnostics,allow_nan=False)

    def test_resource_fallback_and_config_validation_before_sampling(self):
        inp = ss.InputSROM([[0,0]],[1])
        for opts in ({'variance_fraction':0},{'variance_fraction':1.1},{'max_directions':3},
                     {'min_directions':2,'max_directions':1},{'tie_rtol':1},{'trace_atol':-1},
                     {'max_covariance_bytes':31},{'fallback_directions':np.zeros((2,1))},
                     {'fallback_directions':{1:np.eye(2)}},{'max_directions':1,'fallback_directions':np.eye(2)},
                     {'seed':None},{'batch_size':0}):
            law = Cloud(np.ones((4,2)))
            with self.subTest(opts=opts),self.assertRaises(ValueError): policy(4,**opts).select(inp,law)
            self.assertEqual(law.drawn,0)

    def test_build_freezes_selection_and_preflights_actual_provider_ranks(self):
        inp = ss.InputSROM([[0.,0.]],[1])
        law = ss.MultivariateNormal([0.,0.],np.diag([1.,.01]))
        p = policy(1024,variance_fraction=.95)
        result = p.select(inp,law)
        model = ss.SparrowModel('polynomial')
        s = ss.SROM.build(inp,model,order=2,distribution=law,directions=result)
        auto = ss.SROM.build(inp,model,order=2,distribution=law,directions=p)
        x = law.sample(100,123)
        assert_allclose(s.predict(x),auto.predict(x))
        supplied = ss.SROM.from_jets(inp,s.coefficients,order=2,directions=result,distribution=law)
        with self.assertRaisesRegex(ValueError,'different cell metric'):
            ss.SROM.from_jets(inp,s.coefficients,order=2,directions=result)   # no law: physical cells
        assert_allclose(s.predict(x),supplied.predict(x))
        with self.assertRaisesRegex(ValueError,'different ordered'):
            ss.SROM.build(ss.InputSROM([[1.,0.]],[1]),model,order=2,directions=result)
        with self.assertRaisesRegex(ValueError,'frozen directions'):
            ss.SROM.from_jets(inp,s.coefficients,order=2,directions=p)
        result.diagnostics['cells'][0]['status'] = 'changed by caller'
        self.assertEqual(s.construction_diagnostics['direction_selection']['cells'][0]['status'],'selected')
        # Rank 4 selected from geometry must fail before any derivative call;
        # the compiled registry may not silently reduce it to rank 3.
        d4 = ss.MultivariateNormal(np.zeros(4),np.eye(4))
        m4 = ss.SparrowModel('quadratic')
        with patch.object(m4,'directional_jets',side_effect=AssertionError('model called')):
            with self.assertRaisesRegex(ValueError,'unsupported directional'):
                ss.SROM.build(ss.InputSROM(np.zeros((1,4)),[1]),m4,order=2,distribution=d4,
                              directions=policy(128,variance_fraction=1.))

    def test_failures_and_model_budget_do_not_evaluate_model(self):
        inp = ss.InputSROM([[0,0]],[1])
        model = ss.SparrowModel('polynomial')
        law = Cloud(np.ones((4,2)))
        with patch.object(model,'directional_jets',side_effect=AssertionError('model called')):
            with self.assertRaises(ss.DirectionSelectionError):
                ss.SROM.build(inp,model,order=2,distribution=law,directions=policy(4))
        law = Cloud(np.ones((4,2)))
        with self.assertRaisesRegex(ValueError,'budget'):
            ss.SROM.build(inp,model,order=2,distribution=law,directions=policy(4),max_model_evaluations=0)
        self.assertEqual(law.drawn,0)

    def test_fit_uses_finalized_support_and_moments_remain_joint_law(self):
        law = ss.MultivariateNormal([0,0],np.diag([1,.01]))
        s = ss.SROM.fit(law,size=3,model=ss.SparrowModel('polynomial'),order=2,
                        directions=policy(2048,variance_fraction=.95),
                        optimizer_options={'seed':11,'max_iterations':10,'max_seconds':None},anchors='srom')
        assert_array_equal(s.direction_selection.support,s.input_srom.support)
        self.assertEqual(s.construction_diagnostics['model_evaluations'],3)
        result = s.moments(n_samples=512,seed=105,sampler="iid")
        self.assertEqual(result.cell_counts.sum(),512)
        self.assertEqual(s.direction_selection.diagnostics['samples'],2048)


if __name__ == '__main__': unittest.main()
