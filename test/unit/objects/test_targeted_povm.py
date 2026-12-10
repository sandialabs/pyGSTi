"""Unit tests for targeted POVM resolution and parameter-preserving marginalization
across ExplicitOpModel, LocalNoiseModel, and CloudNoiseModel.
"""
import itertools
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
