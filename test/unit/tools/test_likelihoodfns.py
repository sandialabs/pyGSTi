import numpy as _np

from pygsti import circuits
from pygsti.modelpacks.legacy import std1Q_XYI as std
from pygsti.tools import likelihoodfns as lfn
from . import fixtures as pkg
from ..util import BaseCase


class LikelihoodFunctionsBase(BaseCase):
    def setUp(self):
        self.ds = pkg.dataset.copy()
        self.model = pkg.mdl_lsgst_go.copy()


#We Removed the forbidden_prob function
#class LikelihoodFunctionsTester(LikelihoodFunctionsBase):
#    def test_forbidden_probablity(self):
#        prob = lfn.forbidden_prob(std.target_model(), self.ds)
#        self.assertAlmostEqual(prob, 1.276825378318927e-13)


class LogLTester(LikelihoodFunctionsBase):
    def setUp(self):
        super(LogLTester, self).setUp()
        self.circuits = circuits.to_circuits([('Gx',), ('Gy',), ('Gx', 'Gx')])

    def test_logl(self):
        L1 = lfn.logl(self.model, self.ds, self.circuits,
                      prob_clip_interval=(-1e6, 1e6),
                      poisson_picture=True)
        # Non-poisson-picture
        L2 = lfn.logl(self.model, self.ds, self.circuits,
                      prob_clip_interval=(-1e6, 1e6),
                      poisson_picture=False)
        # TODO assert correctness

    def test_logl_jacobian(self):
        dL1 = lfn.logl_jacobian(self.model, self.ds, self.circuits,
                                prob_clip_interval=(-1e6, 1e6), radius=1e-4,
                                poisson_picture=True)
        dL2 = lfn.logl_jacobian(self.model, self.ds, self.circuits,
                                prob_clip_interval=(-1e6, 1e6), radius=1e-4,
                                poisson_picture=False)
        # test None as mdl list
        dL2b = lfn.logl_jacobian(self.model, self.ds, None,
                                 prob_clip_interval=(-1e6, 1e6), radius=1e-4,
                                 poisson_picture=False)
        # TODO assert correctness

    def test_logl_hessian(self):
        # TODO optimize
        hL1 = lfn.logl_hessian(self.model, self.ds, self.circuits,
                               prob_clip_interval=(-1e6, 1e6), radius=1e-4,
                               poisson_picture=True)

        hL2 = lfn.logl_hessian(self.model, self.ds, self.circuits,
                               prob_clip_interval=(-1e6, 1e6), radius=1e-4,
                               poisson_picture=False)
        # test None as mdl list
        hL2b = lfn.logl_hessian(self.model, self.ds, None,
                                prob_clip_interval=(-1e6, 1e6), radius=1e-4,
                                poisson_picture=False)
        # TODO assert correctness

    def test_logl_max(self):
        maxL1 = lfn.logl_max(self.model, self.ds, self.circuits, poisson_picture=True)
        maxL2 = lfn.logl_max(self.model, self.ds, self.circuits, poisson_picture=False)
        # TODO assert correctness

    def test_two_delta_logl(self):
        twoDelta1 = lfn.two_delta_logl_term(n=100, p=0.5, f=0.6, min_prob_clip=1e-6, poisson_picture=True)
        twoDelta2 = lfn.two_delta_logl_term(n=100, p=0.5, f=0.6, min_prob_clip=1e-6, poisson_picture=False)
        # TODO assert correctness

    def test_two_delta_logl_non_poisson_picture(self):
        # two_delta_logl used to pass `radius` to the non-Poisson-picture objective, which raised TypeError
        expected = 2 * (lfn.logl_max(self.model, self.ds, self.circuits, poisson_picture=False)
                        - lfn.logl(self.model, self.ds, self.circuits, poisson_picture=False))
        twoDelta = lfn.two_delta_logl(self.model, self.ds, self.circuits, poisson_picture=False)
        self.assertAlmostEqual(twoDelta, expected, places=6)

    def test_two_delta_logl_per_circuit_non_poisson_picture(self):
        expected = 2 * (lfn.logl_max_per_circuit(self.model, self.ds, self.circuits, poisson_picture=False)
                        - lfn.logl_per_circuit(self.model, self.ds, self.circuits, poisson_picture=False))
        twoDelta = lfn.two_delta_logl_per_circuit(self.model, self.ds, self.circuits, poisson_picture=False)
        _np.testing.assert_allclose(twoDelta, expected, rtol=1e-10, atol=1e-8)

    def test_logl_approximate_hessian_non_poisson_picture(self):
        hL = lfn.logl_approximate_hessian(self.model, self.ds, self.circuits, poisson_picture=False)
        self.assertEqual(hL.shape, (self.model.num_params, self.model.num_params))

    def test_two_delta_logl_per_circuit_dof_with_all_circuits(self):
        # circuits=None (all of the dataset) used to fail on len(None) when dof_calc_method was given
        twoDelta, nsigma, pvalue = lfn.two_delta_logl_per_circuit(self.model, self.ds, None, dof_calc_method='all')
        all_circuits = list(self.ds.keys())
        twoDelta_expl, nsigma_expl, pvalue_expl = lfn.two_delta_logl_per_circuit(
            self.model, self.ds, all_circuits, dof_calc_method='all')
        self.assertEqual(len(twoDelta), len(all_circuits))
        _np.testing.assert_allclose(nsigma, nsigma_expl)
        _np.testing.assert_allclose(pvalue, pvalue_expl)

    def test_no_gatestrings(self):
        # TODO what edge case does this cover?
        model = std.target_model()
        L1 = lfn.logl(model, self.ds,
                      prob_clip_interval=(-1e6, 1e6),
                      poisson_picture=True)
        self.assertAlmostEqual(L1, -21393568.52986, 2)

        L2 = lfn.logl_max(model, self.ds)
        L2 = _np.array(L2)  # convert from LocalNumpyArray => ndarray so __round__ works (?)
        self.assertAlmostEqual(L2, -14028782.1039, 2)
