"""Unit tests for targeted POVM resolution and parameter-preserving marginalization
across ExplicitOpModel, LocalNoiseModel, and CloudNoiseModel.
"""
import itertools
from typing import Callable, TypeVar
import warnings
import numpy as np

from pygsti.baseobjs import Label
from pygsti.circuits import Circuit
from pygsti.modelmembers.povms import (
    ComposedPOVMEffect,
    MarginalizedPOVM,
    SumPOVMEffect,
    TensorProductPOVM,
    TPPOVM,
    UnconstrainedPOVM,
)
from pygsti.models import (
    create_cloud_crosstalk_model,
    create_crosstalk_free_model,
    create_explicit_model,
)
from pygsti.processors import QubitProcessorSpec

from ..util import BaseCase

_T = TypeVar('_T')


class TargetedPOVMResolutionTester(BaseCase):

    def test_targeted_povm_all_3q_permutations_agree_across_families(self):
        pspec = QubitProcessorSpec(3, ['Gxpi2', 'Gypi2', 'Gcnot'], geometry='line', qubit_labels=(0, 1, 2))
        lnm = create_crosstalk_free_model(pspec)
        cnm = create_cloud_crosstalk_model(pspec)
        exp_mx = create_explicit_model(pspec)
        exp_map = create_explicit_model(pspec)
        exp_map.sim = 'map'

        base_layers = [('Gxpi2', 0), ('Gxpi2', 0), ('Gypi2', 2)]
        for perm in itertools.permutations((0, 1, 2)):
            c = Circuit(base_layers + [('Mdefault',) + perm], line_labels=(0, 1, 2))
            p_lnm = lnm.probabilities(c)
            p_cnm = cnm.probabilities(c)
            p_mx = exp_mx.probabilities(c)
            p_map = exp_map.probabilities(c)
            self.assertEqual(set(p_mx.keys()), set(p_lnm.keys()))
            self.assertEqual(set(p_mx.keys()), set(p_cnm.keys()))
            self.assertEqual(set(p_mx.keys()), set(p_map.keys()))
            for k in p_mx:
                self.assertAlmostEqual(p_mx[k], p_lnm[k], places=12)
                self.assertAlmostEqual(p_mx[k], p_cnm[k], places=12)
                self.assertAlmostEqual(p_mx[k], p_map[k], places=12)

    def test_targeted_povm_subsets_and_ignores_line_labels(self):
        pspec = QubitProcessorSpec(3, ['Gxpi2', 'Gypi2', 'Gcnot'], geometry='line', qubit_labels=(0, 1, 2))
        lnm = create_crosstalk_free_model(pspec)
        cnm = create_cloud_crosstalk_model(pspec)
        exp = create_explicit_model(pspec)

        # Flip qubit 0 to |1>, leave qubits 1 and 2 in |0>
        base_layers = [('Gxpi2', 0), ('Gxpi2', 0)]
        cases = [
            (Circuit(base_layers + [('Mdefault', 0)], line_labels=(0, 1, 2)), ('1',)),
            (Circuit(base_layers + [('Mdefault', 2)], line_labels=(0, 1, 2)), ('0',)),
            (Circuit(base_layers + [('Mdefault', 0, 2)], line_labels=(2, 1, 0)), ('10',)),
            (Circuit(base_layers + [('Mdefault', 2, 0)], line_labels=(0, 1, 2)), ('01',)),
            (Circuit(base_layers + [('Mdefault', 0, 1, 2)], line_labels=(2, 1, 0)), ('100',)),
        ]
        for c, expected_outcome in cases:
            with self.subTest(circuit=c.str):
                p_lnm = lnm.probabilities(c)
                p_cnm = cnm.probabilities(c)
                p_exp = exp.probabilities(c)
                self.assertEqual(set(p_exp.keys()), set(p_lnm.keys()))
                self.assertEqual(set(p_exp.keys()), set(p_cnm.keys()))
                self.assertAlmostEqual(p_exp[expected_outcome], 1.0, places=12)
                for k in p_exp:
                    self.assertAlmostEqual(p_exp[k], p_lnm[k], places=12)
                    self.assertAlmostEqual(p_exp[k], p_cnm[k], places=12)

    def test_targeted_povm_with_string_qubit_labels(self):
        pspec = QubitProcessorSpec(2, ['Gxpi2', 'Gypi2'], geometry='line', qubit_labels=('Qd', 'Qa'))
        lnm = create_crosstalk_free_model(pspec)
        exp = create_explicit_model(pspec)

        # Qd -> |1>, Qa -> 50/50 |0>/|1>
        base = [('Gxpi2', 'Qd'), ('Gxpi2', 'Qd'), ('Gypi2', 'Qa')]
        c_swap = Circuit(base + [('Mdefault', 'Qa', 'Qd')], line_labels=('Qd', 'Qa'))
        p_exp = exp.probabilities(c_swap)
        p_lnm = lnm.probabilities(c_swap)
        self.assertEqual(set(p_exp.keys()), set(p_lnm.keys()))
        self.assertAlmostEqual(p_exp[('01',)], 0.5, places=12)
        self.assertAlmostEqual(p_exp[('11',)], 0.5, places=12)
        for k in p_exp:
            self.assertAlmostEqual(p_exp[k], p_lnm[k], places=12)

        c_sub = Circuit(base + [('Mdefault', 'Qd')], line_labels=('Qd', 'Qa'))
        p_sub = exp.probabilities(c_sub)
        self.assertEqual(set(p_sub.keys()), {('0',), ('1',)})
        self.assertAlmostEqual(p_sub[('1',)], 1.0, places=12)

    def test_targeted_nondefault_povm_name_and_multiple_povms(self):
        pspec = QubitProcessorSpec(
            2, ['Gxpi2', 'Gypi2'], geometry='line', qubit_labels=(0, 1),
            povm_names=['Mreadout', 'Malt'],
            nonstd_povms={'Mreadout': 'Mz', 'Malt': 'Mz'},
        )
        exp = create_explicit_model(pspec)
        lnm = create_crosstalk_free_model(pspec)
        cnm = create_cloud_crosstalk_model(pspec)

        c_perm = Circuit([('Gxpi2', 0), ('Gxpi2', 0), ('Mreadout', 1, 0)], line_labels=(0, 1))
        c_sub = Circuit([('Gxpi2', 0), ('Gxpi2', 0), ('Malt', 0)], line_labels=(0, 1))
        for mdl in (exp, lnm, cnm):
            p_perm = mdl.probabilities(c_perm)
            self.assertAlmostEqual(p_perm[('01',)], 1.0, places=12)
            p_sub = mdl.probabilities(c_sub)
            self.assertEqual(set(p_sub.keys()), {('0',), ('1',)})
            self.assertAlmostEqual(p_sub[('1',)], 1.0, places=12)

    def test_permuted_povm_preserves_parameters_and_dprobs(self):
        pspec = QubitProcessorSpec(2, ['Gxpi2', 'Gypi2'], geometry='line', qubit_labels=(0, 1))
        models = [
            ("LocalNoiseModel", create_crosstalk_free_model(
                pspec, ideal_spam_type='computational',
                depolarization_strengths={'Gxpi2': 0.01, 'povm': 0.02},
                depolarization_parameterization='depolarize',
            )),
            ("CloudNoiseModel", create_cloud_crosstalk_model(
                pspec, depolarization_strengths={'povm': 0.02},
                depolarization_parameterization='depolarize',
            )),
        ]
        for sim in ('matrix', 'map'):
            for spam_type in ('full TP', 'CPTPLND'):
                exp = create_explicit_model(pspec, ideal_gate_type='full TP', ideal_spam_type=spam_type)
                exp.sim = sim
                models.append((f"Explicit-{spam_type}-{sim}", exp))

        c01 = Circuit([('Gxpi2', 0), ('Gxpi2', 0), ('Gypi2', 1), ('Mdefault', 0, 1)], line_labels=(0, 1))
        c10 = Circuit([('Gxpi2', 0), ('Gxpi2', 0), ('Gypi2', 1), ('Mdefault', 1, 0)], line_labels=(0, 1))
        swap = lambda d: {(k[0][::-1],): v for k, v in d.items()}

        for tag, mdl in models:
            with self.subTest(model=tag):
                _ = mdl.num_params
                povm = mdl.povms['Mdefault'] if hasattr(mdl, 'povms') else mdl.povm_blks['layers']['Mdefault']
                idx = povm.gpindices_as_array()
                self.assertGreater(len(idx), 0)

                # Prime caches before mutating parameters
                _ = mdl.probabilities(c10)

                v = mdl.to_vector().copy()
                v[idx] += 0.03 * np.random.default_rng(42).standard_normal(len(idx))
                mdl.from_vector(v)

                p01 = mdl.probabilities(c01)
                p10 = swap(mdl.probabilities(c10))
                for k in p01:
                    self.assertAlmostEqual(p01[k], p10[k], places=12)

                d01 = mdl.sim.dprobs(c01)
                d10 = swap(mdl.sim.dprobs(c10))
                grad_norm_01 = np.linalg.norm([d01[k][idx] for k in d01])
                grad_norm_10 = np.linalg.norm([d10[k][idx] for k in d10])
                self.assertGreater(grad_norm_01, 1e-4)
                self.assertAlmostEqual(grad_norm_01, grad_norm_10, places=6)
                for k in d01:
                    np.testing.assert_allclose(d01[k], d10[k], atol=1e-6, rtol=1e-5)

                # set_parameter_value updates cached permuted effects
                mdl.set_parameter_value(int(idx[0]), float(v[idx[0]] + 0.015))
                p01_after = mdl.probabilities(c01)
                p10_after = swap(mdl.probabilities(c10))
                for k in p01_after:
                    self.assertAlmostEqual(p01_after[k], p10_after[k], places=12)

    def test_subset_marginalization_preserves_parameters_and_dprobs(self):
        pspec = QubitProcessorSpec(2, ['Gxpi2', 'Gypi2'], geometry='line', qubit_labels=(0, 1))
        models = [
            ("LocalNoiseModel-map", create_crosstalk_free_model(
                pspec, ideal_spam_type='computational',
                depolarization_strengths={'Gxpi2': 0.01, 'povm': 0.02},
                depolarization_parameterization='depolarize',
            )),
            ("CloudNoiseModel-map", create_cloud_crosstalk_model(
                pspec, depolarization_strengths={'povm': 0.02},
                depolarization_parameterization='depolarize',
            )),
        ]
        for sim in ('matrix', 'map'):
            for spam_type in ('full', 'full TP', 'CPTPLND'):
                exp = create_explicit_model(pspec, ideal_gate_type='full TP', ideal_spam_type=spam_type)
                exp.sim = sim
                models.append((f"Explicit-{spam_type}-{sim}", exp))

        # TensorProductPOVM exercises SumPOVMEffect over TensorProductPOVMEffect (both TPPOVM and UnconstrainedPOVM factors)
        tp_povm = TensorProductPOVM([TPPOVM({'0': [1, 0, 0, 1], '1': [1, 0, 0, -1]}, evotype='densitymx'),
                                     TPPOVM({'0': [1, 0, 0, 1], '1': [1, 0, 0, -1]}, evotype='densitymx')])
        unc_povm = TensorProductPOVM([UnconstrainedPOVM({'0': [1, 0, 0, 1], '1': [1, 0, 0, -1]}, evotype='densitymx'),
                                      UnconstrainedPOVM({'0': [1, 0, 0, 1], '1': [1, 0, 0, -1]}, evotype='densitymx')])
        for sim in ('matrix', 'map'):
            for label, fpovm in (('TPPOVM', tp_povm), ('UnconstrainedPOVM', unc_povm)):
                exp_tp = create_explicit_model(pspec, ideal_gate_type='full TP', ideal_spam_type='full TP')
                exp_tp.povms['Mdefault'] = fpovm.copy()
                exp_tp.sim = sim
                models.append((f"Explicit-TensorProductPOVM-{label}-{sim}", exp_tp))

        c_full = Circuit([('Gxpi2', 0), ('Gxpi2', 0), ('Mdefault', 0, 1)], line_labels=(0, 1))
        c_sub0 = Circuit([('Gxpi2', 0), ('Gxpi2', 0), ('Mdefault', 0)], line_labels=(0, 1))

        for tag, mdl in models:
            with self.subTest(model=tag):
                _ = mdl.num_params
                povm = mdl.povms['Mdefault'] if hasattr(mdl, 'povms') else mdl.povm_blks['layers']['Mdefault']
                idx = povm.gpindices_as_array()
                self.assertGreater(len(idx), 0)

                # Prime caches before parameter perturbation
                _ = mdl.probabilities(c_sub0)

                v = mdl.to_vector().copy()
                v[idx] += 0.03 * np.random.default_rng(7).standard_normal(len(idx))
                mdl.from_vector(v)

                p_full = mdl.probabilities(c_full)
                p_sub0 = mdl.probabilities(c_sub0)
                self.assertAlmostEqual(p_sub0[('0',)], p_full[('00',)] + p_full[('01',)], places=12)
                self.assertAlmostEqual(p_sub0[('1',)], p_full[('10',)] + p_full[('11',)], places=12)

                d_full = mdl.sim.dprobs(c_full)
                d_sub0 = mdl.sim.dprobs(c_sub0)
                np.testing.assert_allclose(d_sub0[('0',)], d_full[('00',)] + d_full[('01',)], atol=1e-5, rtol=1e-4)
                np.testing.assert_allclose(d_sub0[('1',)], d_full[('10',)] + d_full[('11',)], atol=1e-5, rtol=1e-4)
                povm_grad_norm = np.linalg.norm([d_sub0[k][idx] for k in d_sub0])
                self.assertGreater(povm_grad_norm, 1e-4)

                # set_parameter_value updates cached marginalized effects
                mdl.set_parameter_value(int(idx[0]), float(v[idx[0]] + 0.015))
                p_full_2 = mdl.probabilities(c_full)
                p_sub0_2 = mdl.probabilities(c_sub0)
                self.assertAlmostEqual(p_sub0_2[('0',)], p_full_2[('00',)] + p_full_2[('01',)], places=12)
                self.assertAlmostEqual(p_sub0_2[('1',)], p_full_2[('10',)] + p_full_2[('11',)], places=12)

                # circuit_parameter_dependence reports POVM params
                dep = set(mdl.circuit_parameter_dependence([c_sub0])[c_sub0])
                self.assertTrue(len(dep & set(idx.tolist())) > 0)

    def test_subset_and_permuted_hessians_explicit_matrix(self):
        pspec = QubitProcessorSpec(2, ['Gxpi2'], geometry='line', qubit_labels=(0, 1))
        # Static gates + H+S SPAM keeps parameter count small while exercising nonzero POVM Hessians
        exp = create_explicit_model(pspec, ideal_gate_type='static', ideal_spam_type='H+S')
        exp.sim = 'matrix'
        _ = exp.num_params
        v = exp.to_vector().copy()
        v += 0.02 * np.random.default_rng(11).standard_normal(len(v))
        exp.from_vector(v)

        c_full = Circuit([('Gxpi2', 0), ('Gxpi2', 0), ('Mdefault', 0, 1)], line_labels=(0, 1))
        c_swap = Circuit([('Gxpi2', 0), ('Gxpi2', 0), ('Mdefault', 1, 0)], line_labels=(0, 1))
        c_sub0 = Circuit([('Gxpi2', 0), ('Gxpi2', 0), ('Mdefault', 0)], line_labels=(0, 1))

        h_full = exp.sim.hprobs(c_full)
        h_swap = exp.sim.hprobs(c_swap)
        h_sub0 = exp.sim.hprobs(c_sub0)

        self.assertGreater(np.linalg.norm(h_sub0[('0',)]), 1e-4)
        for k in h_full:
            np.testing.assert_allclose(h_swap[(k[0][::-1],)], h_full[k], atol=1e-6, rtol=1e-5)
        np.testing.assert_allclose(h_sub0[('0',)], h_full[('00',)] + h_full[('01',)], atol=1e-6, rtol=1e-5)
        np.testing.assert_allclose(h_sub0[('1',)], h_full[('10',)] + h_full[('11',)], atol=1e-6, rtol=1e-5)

    def test_shared_error_map_and_sumeffect_internals(self):
        pspec = QubitProcessorSpec(2, ['Gxpi2'], geometry='line', qubit_labels=(0, 1))

        # CPTPLND ComposedPOVM uses shared-error-map ComposedPOVMEffect without mutating error_map
        exp_cptp = create_explicit_model(pspec, ideal_gate_type='full TP', ideal_spam_type='CPTPLND')
        _ = exp_cptp.num_params
        emap = exp_cptp.povms['Mdefault'].error_map
        orig_parent = emap.parent
        orig_gpindices = emap.gpindices

        op_exact = exp_cptp.circuit_layer_operator(Label('Mdefault', (0, 1)), 'povm')
        self.assertIs(op_exact, exp_cptp.povms['Mdefault'])

        op_sub = exp_cptp.circuit_layer_operator(Label('Mdefault', (0,)), 'povm')
        self.assertIsInstance(op_sub, MarginalizedPOVM)
        eff0 = op_sub['0']
        self.assertIsInstance(eff0, ComposedPOVMEffect)
        self.assertIs(eff0.error_map, emap)
        self.assertIs(emap.parent, orig_parent)
        self.assertEqual(emap.gpindices, orig_gpindices)
        self.assertIs(eff0.parent, orig_parent)

        # TPPOVM uses SumPOVMEffect whose to_vector works even when summing ComplementPOVMEffect
        exp_tp = create_explicit_model(pspec, ideal_gate_type='full TP', ideal_spam_type='full TP')
        _ = exp_tp.num_params
        mp_tp = exp_tp.circuit_layer_operator(Label('Mdefault', (0,)), 'povm')
        eff_tp_1 = mp_tp['1']  # sums '10' (FullPOVMEffect) + '11' (ComplementPOVMEffect)
        self.assertIsInstance(eff_tp_1, SumPOVMEffect)
        vec = eff_tp_1.to_vector()
        self.assertEqual(len(vec), eff_tp_1.num_params)
        np.testing.assert_allclose(vec, exp_tp.to_vector()[eff_tp_1.gpindices])

        # TensorProductPOVM uses SumPOVMEffect whose to_vector works cleanly
        tp_povm = TensorProductPOVM([TPPOVM({'0': [1, 0, 0, 1], '1': [1, 0, 0, -1]}, evotype='densitymx'),
                                     TPPOVM({'0': [1, 0, 0, 1], '1': [1, 0, 0, -1]}, evotype='densitymx')])
        exp_tpp = create_explicit_model(pspec, ideal_gate_type='full TP', ideal_spam_type='full TP')
        exp_tpp.povms['Mdefault'] = tp_povm
        _ = exp_tpp.num_params
        mp_tpp = exp_tpp.circuit_layer_operator(Label('Mdefault', (0,)), 'povm')
        eff_tpp_0 = mp_tpp['0']
        self.assertIsInstance(eff_tpp_0, SumPOVMEffect)
        vec_tpp = eff_tpp_0.to_vector()
        self.assertEqual(len(vec_tpp), eff_tpp_0.num_params)
        np.testing.assert_allclose(vec_tpp, exp_tpp.to_vector()[eff_tpp_0.gpindices])

    def test_marginalized_povm_errors_and_serialization(self):
        pspec = QubitProcessorSpec(2, ['Gxpi2'], geometry='line', qubit_labels=(0, 1))
        exp = create_explicit_model(pspec, ideal_gate_type='full TP', ideal_spam_type='full TP')
        _ = exp.num_params

        with self.assertRaises(ValueError):
            MarginalizedPOVM(exp.povms['Mdefault'], exp.state_space, (2,))
        with self.assertRaises(ValueError):
            MarginalizedPOVM(exp.povms['Mdefault'], exp.state_space, (0, 0))
        with self.assertRaises(KeyError):
            exp.circuit_layer_operator(Label('Gnonexistent', (0,)), 'povm')
        with self.assertRaises(KeyError):
            exp.circuit_layer_operator(Label('Mdefault_bad', (0,)), 'povm')

        # Memoized dict round-trip (checks fixed 'submembers' key)
        mp = MarginalizedPOVM(exp.povms['Mdefault'], exp.state_space, (0,))
        from pygsti.modelmembers.modelmembergraph import ModelMemberGraph
        mmg = ModelMemberGraph({'povms': {Label('Msub'): mp}})
        sdict = mmg.create_serialization_dict()
        loaded = ModelMemberGraph.load_modelmembers_from_serialization_dict(sdict, None)
        mp_loaded = loaded['povms'][Label('Msub')]
        self.assertIsInstance(mp_loaded, MarginalizedPOVM)
        self.assertEqual(tuple(mp_loaded.keys()), ('0', '1'))
        np.testing.assert_allclose(mp_loaded['0'].to_dense(), mp['0'].to_dense())
        np.testing.assert_allclose(mp_loaded['1'].to_dense(), mp['1'].to_dense())

        # Held MarginalizedPOVM delegates parameters and clears cached effects on from_vector
        self.assertEqual(mp.num_params, exp.povms['Mdefault'].num_params)
        np.testing.assert_allclose(mp.to_vector(), exp.povms['Mdefault'].to_vector())
        before = mp['0'].to_dense().copy()
        mp.from_vector(mp.to_vector() + 0.05)
        after = mp['0'].to_dense()
        self.assertGreater(np.linalg.norm(after - before), 1e-3)
        np.testing.assert_allclose(after, exp.povms['Mdefault']['00'].to_dense() + exp.povms['Mdefault']['01'].to_dense())

        # try_effect_label_to_povm and effect_label_to_povm on non-effect labels
        from pygsti.tools import optools as ot
        self.assertIsNone(ot.try_effect_label_to_povm(Label('Gnonexistent', (0,))))
        self.assertEqual(ot.try_effect_label_to_povm(Label('Mreadout_01', (1, 0))), 'Mreadout')
        with self.assertRaisesRegex(ValueError, "not a simplified effect label"):
            ot.effect_label_to_povm(Label('Gnonexistent', (0,)))

    def test_composed_povm_summed_effect_preserves_composed_rep_on_multiqubit_implicit(self):
        pspec = QubitProcessorSpec(3, ['Gxpi2'], geometry='line', qubit_labels=(0, 1, 2))
        lnm = create_crosstalk_free_model(
            pspec, ideal_spam_type='computational',
            depolarization_strengths={'povm': 0.02},
            depolarization_parameterization='depolarize',
        )
        _ = lnm.num_params
        mp = lnm.circuit_layer_operator(Label('Mdefault', (0,)), 'povm')
        self.assertIsInstance(mp, MarginalizedPOVM)
        eff0 = mp['0']
        self.assertIsInstance(eff0, ComposedPOVMEffect)
        self.assertIs(eff0.error_map, lnm.povm_blks['layers']['Mdefault'].error_map)

    def test_torch_forward_simulator_targeted_povms(self):
        from pygsti.forwardsims.torchfwdsim import TorchForwardSimulator
        if not TorchForwardSimulator.ENABLED:
            self.skipTest("PyTorch is not installed.")

        pspec = QubitProcessorSpec(
            2, ['Gxpi2', 'Gypi2'], geometry='line', qubit_labels=(0, 1),
            povm_names=['Mreadout'], nonstd_povms={'Mreadout': 'Mz'},
        )
        circuits = [
            Circuit([('Gxpi2', 0), ('Gxpi2', 0), ('Gypi2', 1), ('Mreadout', 0, 1)], line_labels=(0, 1)),
            Circuit([('Gxpi2', 0), ('Gxpi2', 0), ('Gypi2', 1), ('Mreadout', 1, 0)], line_labels=(0, 1)),
            Circuit([('Gxpi2', 0), ('Gxpi2', 0), ('Gypi2', 1), ('Mreadout', 0)], line_labels=(0, 1)),
            Circuit([('Gxpi2', 0), ('Gxpi2', 0), ('Gypi2', 1), ('Mreadout', 1)], line_labels=(0, 1)),
        ]

        from pygsti.modelmembers.povms import ComputationalBasisPOVM
        for spam_type in ('full TP', 'CPTPLND', 'computational-povm'):
            with self.subTest(spam_type=spam_type):
                base_spam = 'full TP' if spam_type == 'computational-povm' else spam_type
                exp_mx = create_explicit_model(pspec, ideal_gate_type='full TP', ideal_spam_type=base_spam)
                if spam_type == 'computational-povm':
                    exp_mx.povms['Mreadout'] = ComputationalBasisPOVM(2, evotype=exp_mx.evotype)
                exp_mx.sim = 'matrix'
                _ = exp_mx.num_params
                v = exp_mx.to_vector().copy()
                v += 0.02 * np.random.default_rng(19).standard_normal(len(v))
                exp_mx.from_vector(v)

                exp_torch = exp_mx.copy()
                exp_torch.sim = TorchForwardSimulator(device='cpu')

                # Single bulk call containing exact-order, permuted, and subset POVM targets together
                p_mx = exp_mx.sim.bulk_probs(circuits)
                p_th = exp_torch.sim.bulk_probs(circuits)
                d_mx = exp_mx.sim.bulk_dprobs(circuits)
                d_th = exp_torch.sim.bulk_dprobs(circuits)

                for c in circuits:
                    self.assertEqual(set(p_th[c].keys()), set(p_mx[c].keys()))
                    for k in p_mx[c]:
                        self.assertAlmostEqual(p_th[c][k], p_mx[c][k], places=10)
                        np.testing.assert_allclose(d_th[c][k], d_mx[c][k], atol=1e-6, rtol=1e-5)

                # Verify autograd backward() through get_torch_bases matches bulk_dprobs
                layout = exp_torch.sim.create_layout(circuits)
                smcs = exp_torch.sim._circuit_store(layout)
                fps = smcs.get_free_params(exp_torch, exp_torch.sim.dtype, exp_torch.sim.device)
                probs_t = smcs.circuit_probs_from_free_params(*fps, enable_backward=True)
                loss = (probs_t * probs_t).sum()
                loss.backward()
                grad_from_bwd = np.zeros(exp_torch.num_params)
                for fp, cols in zip(fps, smcs.param_columns):
                    if cols.num > 0 and fp.grad is not None:
                        idx = cols.index if isinstance(cols.index, slice) else cols.index.cpu().numpy()
                        grad_from_bwd[idx] += fp.grad.cpu().numpy()
                p_vec = probs_t.detach().cpu().numpy()
                J_vec = np.vstack([d_mx[c][k] for c in circuits for k in p_mx[c]])
                np.testing.assert_allclose(grad_from_bwd, 2.0 * (p_vec @ J_vec), atol=1e-6, rtol=1e-5)


class LineLabelsPOVMInferenceTester(BaseCase):
    """Tests for unified line_labels POVM target inference, BitstringConventionWarning, and errors."""

    def _catch_bitstring_warnings(self, fn: Callable[[], _T]) -> tuple[_T, list[warnings.WarningMessage]]:
        from pygsti.tools.exceptions import BitstringConventionWarning

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            result = fn()
        bw = [w for w in caught if issubclass(w.category, BitstringConventionWarning)]
        return result, bw

    def test_inferred_targets_agree_across_model_families_for_permutations_and_subsets(self):
        pspec = QubitProcessorSpec(3, ['Gxpi2', 'Gypi2', 'Gcnot'], geometry='line', qubit_labels=(0, 1, 2))
        lnm = create_crosstalk_free_model(pspec)
        cnm = create_cloud_crosstalk_model(pspec)
        exp = create_explicit_model(pspec)

        base = [('Gxpi2', 0), ('Gxpi2', 0), ('Gypi2', 2)]
        cases = [
            # Exact model order: no warning
            (Circuit(base, line_labels=(0, 1, 2)), Label('Mdefault', (0, 1, 2)), False),
            (Circuit(base + ['Mdefault'], line_labels=(0, 1, 2)), Label('Mdefault', (0, 1, 2)), False),
            # Placeholder ('*,): full register in model order, no warning
            (Circuit([], line_labels=('*',)), Label('Mdefault', (0, 1, 2)), False),
            (Circuit(['Mdefault'], line_labels=('*',)), Label('Mdefault', (0, 1, 2)), False),
            # Permutations: warn
            (Circuit(base, line_labels=(2, 1, 0)), Label('Mdefault', (2, 1, 0)), True),
            (Circuit(base + ['Mdefault'], line_labels=(1, 0, 2)), Label('Mdefault', (1, 0, 2)), True),
            # Subsets (both model-order and permuted): warn
            (Circuit([('Gxpi2', 0), ('Gxpi2', 0)], line_labels=(0,)), Label('Mdefault', (0,)), True),
            (Circuit(base, line_labels=(0, 2)), Label('Mdefault', (0, 2)), True),
            (Circuit(base + ['Mdefault'], line_labels=(2, 0)), Label('Mdefault', (2, 0)), True),
            # Explicit targeted POVM: ignores line_labels, never warns
            (Circuit(base + [('Mdefault', 2, 0)], line_labels=(0, 1, 2)), Label('Mdefault', (2, 0)), False),
            (Circuit(base + [('Mdefault', 0)], line_labels=(2, 1, 0)), Label('Mdefault', (0,)), False),
        ]

        for c, expected_povm, should_warn in cases:
            with self.subTest(circuit=c.str):
                probs = {}
                for name, mdl in (('exp', exp), ('lnm', lnm), ('cnm', cnm)):
                    comp, w_comp = self._catch_bitstring_warnings(lambda m=mdl: m.complete_circuit(c))
                    self.assertEqual(comp[-1], expected_povm)
                    self.assertEqual(len(w_comp), 1 if should_warn else 0)
                    # Completed circuit does not re-warn
                    _, w_recomp = self._catch_bitstring_warnings(lambda m=mdl, cc=comp: m.complete_circuit(cc))
                    self.assertEqual(len(w_recomp), 0)
                    p, w_prob = self._catch_bitstring_warnings(lambda m=mdl: m.probabilities(c))
                    self.assertEqual(len(w_prob), 1 if should_warn else 0)
                    probs[name] = p

                for other in ('lnm', 'cnm'):
                    self.assertEqual(set(probs['exp'].keys()), set(probs[other].keys()))
                    for k in probs['exp']:
                        self.assertAlmostEqual(probs['exp'][k], probs[other][k], places=12)

    def test_string_qubit_labels_auto_sorted_line_labels_warn_and_agree(self):
        pspec = QubitProcessorSpec(2, ['Gxpi2', 'Gypi2'], geometry='line', qubit_labels=('Qd', 'Qa'))
        lnm = create_crosstalk_free_model(pspec)
        exp = create_explicit_model(pspec)

        # Auto-inferred line_labels are ('Qa', 'Qd'), differing from model order ('Qd', 'Qa')
        c = Circuit([('Gxpi2', 'Qd'), ('Gxpi2', 'Qd'), ('Gypi2', 'Qa')])
        self.assertEqual(c.line_labels, ('Qa', 'Qd'))

        p_exp, w_exp = self._catch_bitstring_warnings(lambda: exp.probabilities(c))
        p_lnm, w_lnm = self._catch_bitstring_warnings(lambda: lnm.probabilities(c))
        self.assertEqual(len(w_exp), 1)
        self.assertEqual(len(w_lnm), 1)
        self.assertAlmostEqual(p_exp[('01',)], 0.5, places=12)
        self.assertAlmostEqual(p_exp[('11',)], 0.5, places=12)
        for k in p_exp:
            self.assertAlmostEqual(p_exp[k], p_lnm[k], places=12)

    def test_aggregated_warning_once_per_batch_across_simulators(self):
        from pygsti.forwardsims.torchfwdsim import TorchForwardSimulator

        pspec = QubitProcessorSpec(
            2, ['Gxpi2', 'Gypi2'], geometry='line', qubit_labels=(0, 1),
            povm_names=['Mreadout'], nonstd_povms={'Mreadout': 'Mz'},
        )
        circuits = [
            Circuit([('Gxpi2', 0)], line_labels=(0, 1)),              # exact order -> no warn
            Circuit([('Gxpi2', 0), ('Mreadout', 1, 0)], line_labels=(0, 1)),  # explicit -> no warn
            Circuit([('Gxpi2', 0)], line_labels=(1, 0)),              # permuted -> warn
            Circuit([('Gypi2', 0)], line_labels=(0,)),                # subset -> warn
            Circuit([('Gxpi2', 1), 'Mreadout'], line_labels=(1,)),    # bare written subset -> warn
        ]

        exp_mx = create_explicit_model(pspec)
        exp_mx.sim = 'matrix'
        exp_map = create_explicit_model(pspec)
        exp_map.sim = 'map'
        lnm = create_crosstalk_free_model(pspec)
        models = [('explicit-matrix', exp_mx), ('explicit-map', exp_map), ('local-map', lnm)]
        if TorchForwardSimulator.ENABLED:
            exp_th = create_explicit_model(pspec, ideal_gate_type='full TP', ideal_spam_type='full TP')
            exp_th.sim = TorchForwardSimulator(device='cpu')
            models.append(('explicit-torch', exp_th))

        for tag, mdl in models:
            with self.subTest(model=tag):
                comp, w_comp = self._catch_bitstring_warnings(lambda m=mdl: m.complete_circuits(circuits))
                self.assertEqual(len(w_comp), 1)
                msg = str(w_comp[0].message)
                self.assertIn("3 circuits", msg)
                self.assertIn("Mreadout:1:0", msg)

                # Running bulk_probs on uncompleted batch emits exactly 1 aggregated warning
                _, w_bulk = self._catch_bitstring_warnings(lambda m=mdl: m.sim.bulk_probs(circuits))
                self.assertEqual(len(w_bulk), 1)
                self.assertIn("3 circuits", str(w_bulk[0].message))

                # Running bulk_probs on completed batch emits 0 warnings
                _, w_done = self._catch_bitstring_warnings(lambda m=mdl, cc=comp: m.sim.bulk_probs(cc))
                self.assertEqual(len(w_done), 0)

    def test_informative_errors_for_invalid_targets_and_multiple_povms(self):
        pspec = QubitProcessorSpec(
            2, ['Gxpi2'], geometry='line', qubit_labels=(0, 1),
            povm_names=['Mdefault', 'Mreadout'],
            nonstd_povms={'Mreadout': 'Mz'},
        )
        exp_single = create_explicit_model(
            QubitProcessorSpec(2, ['Gxpi2'], geometry='line', qubit_labels=(0, 1))
        )
        lnm_single = create_crosstalk_free_model(
            QubitProcessorSpec(2, ['Gxpi2'], geometry='line', qubit_labels=(0, 1))
        )
        exp_multi = create_explicit_model(pspec)
        lnm_multi = create_crosstalk_free_model(pspec)

        for mdl in (exp_single, lnm_single):
            with self.assertRaisesRegex(ValueError, r"not in model state space"):
                mdl.complete_circuit(Circuit([], line_labels=(2,)))
            with self.assertRaisesRegex(ValueError, r"not in model state space"):
                mdl.complete_circuit(Circuit(['Mdefault'], line_labels=(0, 2)))
            with self.assertRaisesRegex(ValueError, r"not in model state space"):
                mdl.complete_circuit(Circuit([('Mdefault', 2)], line_labels=(0, 1, 2)))
            with self.assertRaisesRegex(ValueError, r"duplicate labels"):
                mdl.complete_circuit(Circuit([('Mdefault', 0, 0)], line_labels=(0, 1)))
            with self.assertRaisesRegex(ValueError, r"empty"):
                mdl.complete_circuit(Circuit([], line_labels=()))
            with self.assertRaisesRegex(ValueError, r"not a POVM of this model"):
                mdl.complete_circuit(Circuit([('Gxpi2', 0)], line_labels=(0, 1)), povm_lbl_to_append='Munknown')

        for mdl in (exp_multi, lnm_multi):
            with self.assertRaisesRegex(ValueError, r"multiple POVMs.*Mdefault.*Mreadout"):
                mdl.complete_circuit(Circuit([('Gxpi2', 0)], line_labels=(0, 1)))
            # Bare written non-default POVM works and warns on permutation/subset
            comp, w = self._catch_bitstring_warnings(
                lambda m=mdl: m.complete_circuit(Circuit([('Gxpi2', 0), 'Mreadout'], line_labels=(1, 0)))
            )
            self.assertEqual(comp[-1], Label('Mreadout', (1, 0)))
            self.assertEqual(len(w), 1)
            # Explicit targeted non-default POVM works with no warning
            comp2, w2 = self._catch_bitstring_warnings(
                lambda m=mdl: m.complete_circuit(Circuit([('Gxpi2', 0), ('Mreadout', 1, 0)], line_labels=(0, 1)))
            )
            self.assertEqual(comp2[-1], Label('Mreadout', (1, 0)))
            self.assertEqual(len(w2), 0)

    def test_circuit_sandwich_preserves_wildcard_and_line_order(self):
        c_star = Circuit("Gxpi2:1@(*)")
        s_star = c_star.sandwich((Label('rho0'),), (Label('Mdefault', (0,)),))
        self.assertEqual(s_star.line_labels, ('*',))
        self.assertEqual(s_star[-1], Label('Mdefault', (0,)))
        a_star = c_star + (Label('Mdefault', (0,)),)
        self.assertEqual(a_star.line_labels, ('*',))
        self.assertEqual(a_star[-1], Label('Mdefault', (0,)))

        c_perm = Circuit([('Gxpi2', 0)], line_labels=(1, 0))
        s_perm = c_perm.sandwich((Label('rho0'),), (Label('Mdefault', (1, 0)),))
        self.assertEqual(s_perm.line_labels, (1, 0))
        a_perm = c_perm + (Label('Mdefault', (1, 0)),)
        self.assertEqual(a_perm.line_labels, (1, 0))

        c_mixed = Circuit([('Gxpi2', 'a')], line_labels=('a', 0))
        s_mixed = c_mixed.sandwich((Label('rho0'),), (Label('Mdefault', (0,)),))
        self.assertEqual(s_mixed.line_labels, ('a', 0))
        a_mixed = c_mixed + (Label('Mdefault', (0,)),)
        self.assertEqual(a_mixed.line_labels, ('a', 0))

    def test_instruments_on_wildcard_circuits_regression(self):
        from pygsti.modelpacks import smq1Q_XYI
        from pygsti.modelpacks.legacy import std1Q_XYI
        from pygsti.modelmembers import instruments

        ref = std1Q_XYI.target_model()
        E0 = ref.povms['Mdefault']['0'].to_dense()
        E1 = ref.povms['Mdefault']['1'].to_dense()
        rho0 = ref.preps['rho0'].to_dense()
        iz_inst = instruments.Instrument({'0': np.outer(rho0, E0), '1': np.outer(rho0, E1)})

        for sim in ('matrix', 'map'):
            with self.subTest(model='std1Q_XYI', sim=sim):
                mdl = std1Q_XYI.target_model()
                mdl.instruments['Iz'] = iz_inst.copy()
                mdl.sim = sim
                c = Circuit('GxIzGx')
                probs, w = self._catch_bitstring_warnings(lambda m=mdl, ckt=c: m.probabilities(ckt))
                self.assertEqual(len(w), 0)
                self.assertAlmostEqual(sum(probs.values()), 1.0, places=10)

            with self.subTest(model='smq1Q_XYI', sim=sim):
                mdl = smq1Q_XYI.target_model()
                mdl.instruments['Iz'] = iz_inst.copy()
                mdl.sim = sim
                c = Circuit('Gxpi2:0IzGxpi2:0@(*)')
                probs, w = self._catch_bitstring_warnings(lambda m=mdl, ckt=c: m.probabilities(ckt))
                self.assertEqual(len(w), 0)
                self.assertAlmostEqual(sum(probs.values()), 1.0, places=10)

    def test_aggregated_warning_across_objectives_simple_sims_and_caches(self):
        import pygsti.tools as tools
        from pygsti.data import simulate_data
        from pygsti.forwardsims.mapforwardsim import SimpleMapForwardSimulator
        from pygsti.forwardsims.matrixforwardsim import SimpleMatrixForwardSimulator
        from pygsti.objectivefns.objectivefns import Chi2Function

        pspec = QubitProcessorSpec(2, ['Gxpi2', 'Gypi2'], geometry='line', qubit_labels=(0, 1))
        circuits = [
            Circuit([('Gxpi2', 0)], line_labels=(1, 0)),
            Circuit([('Gypi2', 0)], line_labels=(1, 0)),
        ]

        ref_mdl = create_explicit_model(pspec)
        ds, w_sim = self._catch_bitstring_warnings(
            lambda: simulate_data(ref_mdl, circuits, num_samples=100, sample_error='none')
        )
        self.assertEqual(len(w_sim), 1)

        for sim in ('map', 'matrix'):
            with self.subTest(path='objectivefns', sim=sim):
                mdl = create_explicit_model(pspec)
                mdl.sim = sim
                _, w_chi2 = self._catch_bitstring_warnings(
                    lambda m=mdl: Chi2Function.create_from(m, ds, circuits)
                )
                self.assertEqual(len(w_chi2), 1)

                _, w_logl = self._catch_bitstring_warnings(
                    lambda m=mdl: tools.logl(m, ds, circuits)
                )
                self.assertEqual(len(w_logl), 1)

                _, w_2dl = self._catch_bitstring_warnings(
                    lambda m=mdl: tools.two_delta_logl(m, ds, circuits)
                )
                self.assertEqual(len(w_2dl), 1)

                # Partial completed_circuit_cache should still aggregate misses into one warning
                comp0, _ = self._catch_bitstring_warnings(lambda m=mdl: m.complete_circuit(circuits[0]))
                cache = {'completed_circuits': {circuits[0]: comp0}, 'split_circuits': {}}
                _, w_cache = self._catch_bitstring_warnings(
                    lambda m=mdl, c=cache: m.sim.create_layout(circuits, ds, layout_creation_circuit_cache=c)
                )
                self.assertEqual(len(w_cache), 1)

        for tag, sim_cls in (('simple-map', SimpleMapForwardSimulator), ('simple-matrix', SimpleMatrixForwardSimulator)):
            with self.subTest(path=tag):
                mdl = create_explicit_model(pspec)
                mdl.sim = sim_cls()
                _, w_bp = self._catch_bitstring_warnings(lambda m=mdl: m.sim.bulk_probs(circuits))
                self.assertEqual(len(w_bp), 1)

    def test_warning_stacklevel_points_to_caller(self):
        pspec = QubitProcessorSpec(2, ['Gxpi2'], geometry='line', qubit_labels=(0, 1))
        mdl = create_explicit_model(pspec)
        c = Circuit([('Gxpi2', 0)], line_labels=(1, 0))

        for fn in (
            lambda: mdl.complete_circuit(c),
            lambda: mdl.split_circuit(c),
            lambda: mdl.probabilities(c),
            lambda: mdl.sim.bulk_probs([c]),
        ):
            _, w = self._catch_bitstring_warnings(fn)
            self.assertEqual(len(w), 1)
            self.assertEqual(w[0].filename, __file__)

    def test_non_bitstring_povm_raises_informative_value_error(self):
        import warnings
        from pygsti.modelmembers import povms
        from pygsti.tools.exceptions import BitstringConventionWarning

        pspec = QubitProcessorSpec(2, ['Gxpi2'], geometry='line', qubit_labels=(0, 1))
        mdl = create_explicit_model(pspec)
        base_povm = mdl.povms['Mdefault']
        e_even = base_povm['00'].to_dense() + base_povm['11'].to_dense()
        e_odd = base_povm['01'].to_dense() + base_povm['10'].to_dense()
        mdl.povms['Mdefault'] = povms.UnconstrainedPOVM({'even': e_even, 'odd': e_odd}, evotype=mdl.evotype)

        # Exact model order still works without warning
        p_ok, w_ok = self._catch_bitstring_warnings(
            lambda: mdl.probabilities(Circuit([('Gxpi2', 0)], line_labels=(0, 1)))
        )
        self.assertEqual(len(w_ok), 0)
        self.assertEqual(set(p_ok.keys()), {('even',), ('odd',)})

        # Subset and permutation raise informative ValueError (not bare AssertionError)
        for ll in ((0,), (1, 0)):
            with self.assertRaisesRegex(ValueError, r"Cannot marginalize or permute POVM effect label"):
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", BitstringConventionWarning)
                    mdl.probabilities(Circuit([('Gxpi2', 0)], line_labels=ll))

        # Same-length non-bitstring labels (e.g. E0..E3 on 2 qubits) also raise informative ValueError
        mdl2 = create_explicit_model(pspec)
        base2 = mdl2.povms['Mdefault']
        mdl2.povms['Mdefault'] = povms.UnconstrainedPOVM(
            {f'E{i}': base2[k].to_dense() for i, k in enumerate(('00', '01', '10', '11'))},
            evotype=mdl2.evotype,
        )
        p_ok2, w_ok2 = self._catch_bitstring_warnings(
            lambda: mdl2.probabilities(Circuit([('Gxpi2', 0)], line_labels=(0, 1)))
        )
        self.assertEqual(len(w_ok2), 0)
        self.assertEqual(set(p_ok2.keys()), {('E0',), ('E1',), ('E2',), ('E3',)})
        for ll in ((0,), (1, 0)):
            with self.assertRaisesRegex(ValueError, r"Cannot marginalize or permute POVM"):
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", BitstringConventionWarning)
                    mdl2.probabilities(Circuit([('Gxpi2', 0)], line_labels=ll))

    def test_subset_circuit_against_full_width_dataset_raises_informative_error(self):
        import warnings
        from pygsti.data import DataSet
        from pygsti.tools.exceptions import BitstringConventionWarning

        pspec = QubitProcessorSpec(2, ['Gxpi2'], geometry='line', qubit_labels=(0, 1))
        c_sub = Circuit([('Gxpi2', 0)], line_labels=(0,))
        ds = DataSet(outcome_labels=['00', '01', '10', '11'])
        ds.add_count_dict(c_sub, {'00': 50, '10': 50})
        ds.done_adding_data()

        for sim in ('map', 'matrix'):
            mdl = create_explicit_model(pspec)
            mdl.sim = sim
            with self.assertRaisesRegex(ValueError, r"None of the observed outcomes.*match the effect labels"):
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", BitstringConventionWarning)
                    mdl.sim.create_layout([c_sub], ds)

    def test_multiblock_model_inference_and_targeted_povm_error(self):
        from pygsti.baseobjs.statespace import ExplicitStateSpace
        from pygsti.models.explicitmodel import ExplicitOpModel
        from pygsti.modelmembers import states, povms

        ss = ExplicitStateSpace([('Q0',), ('L0',)], [(2,), (1,)])
        mdl = ExplicitOpModel(ss, basis='pp')
        vec0 = np.zeros(mdl.dim); vec0[0] = 1.0
        mdl.preps['rho0'] = states.FullState(vec0, evotype=mdl.evotype, state_space=ss)
        mdl.povms['Mdefault'] = povms.UnconstrainedPOVM(
            {'0': vec0, '1': vec0}, evotype=mdl.evotype, state_space=ss
        )

        c_ok = Circuit([], line_labels=('Q0', 'L0'))
        comp, w = self._catch_bitstring_warnings(lambda: mdl.complete_circuit(c_ok))
        self.assertEqual(len(w), 0)
        self.assertEqual(comp[-1], Label('Mdefault'))

        with self.assertRaisesRegex(ValueError, r"not in model state space"):
            mdl.complete_circuit(Circuit([], line_labels=('Q9',)))

        with self.assertRaisesRegex(ValueError, r"not supported on a multi-block model"):
            mdl.complete_circuit(Circuit([('Mdefault', 'Q0')], line_labels=('Q0', 'L0')))

    def test_lgst_with_targeted_povms_from_complete_and_split(self):
        from pygsti.algorithms import run_lgst
        from pygsti.algorithms.core import _lgst_matrix_dims
        from pygsti.data import simulate_data
        from pygsti.modelpacks import smq1Q_XYI

        target = smq1Q_XYI.target_model()
        prep_fids = smq1Q_XYI.prep_fiducials()
        meas_fids = smq1Q_XYI.meas_fiducials()
        # Include empty circuit and gate circuits
        circuits = [p + g + m for p in prep_fids for g in ([Circuit([], line_labels=(0,))] + [Circuit([op]) for op in target.operations]) for m in meas_fids]
        ds = simulate_data(target, circuits, num_samples=1000, sample_error='none')
        lgst_mdl = run_lgst(ds, prep_fids, meas_fids, target)
        self.assertEqual(set(lgst_mdl.povms.keys()), set(target.povms.keys()))

        # Verify _lgst_matrix_dims aggregates warnings on multi-qubit permuted fiducials
        pspec2 = QubitProcessorSpec(2, ['Gxpi2', 'Gypi2'], geometry='line', qubit_labels=(0, 1))
        mdl2 = create_explicit_model(pspec2)
        perm_fids = [
            Circuit([('Gxpi2', 0)], line_labels=(1, 0)),
            Circuit([('Gypi2', 0)], line_labels=(1, 0)),
            Circuit([('Gxpi2', 1)], line_labels=(1, 0)),
        ]
        (_, _, povm_lbls, _), w = self._catch_bitstring_warnings(
            lambda: _lgst_matrix_dims(mdl2, [], perm_fids)
        )
        self.assertEqual(len(w), 1)
        self.assertEqual(povm_lbls, [Label('Mdefault', (1, 0))] * 3)

    def test_base_model_batch_complete_and_outcomes_api(self):
        from pygsti.models.model import Model
        from pygsti.models.oplessmodel import OplessModel, SuccessFailModel

        c0 = Circuit([], line_labels=('Q0',))
        for abstract_mdl in (Model(('Q0',)), OplessModel(('Q0',))):
            with self.assertRaises(NotImplementedError):
                abstract_mdl.circuit_outcomes(c0)
            with self.assertRaises(NotImplementedError):
                abstract_mdl.bulk_circuit_outcomes([c0])

        mdl = SuccessFailModel(('Q0',), use_cache=False)
        circuits = [c0, Circuit([('Gx', 'Q0')], line_labels=('Q0',))]
        self.assertEqual(mdl.complete_circuits(circuits), circuits)
        self.assertEqual(
            mdl.bulk_circuit_outcomes(circuits, completed_circuits=circuits),
            [mdl.circuit_outcomes(c) for c in circuits],
        )
