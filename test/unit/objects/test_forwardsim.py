from collections import OrderedDict
from unittest import mock, TestCase

import numpy as np
import pytest
import scipy.linalg as la

import pygsti.models as models
from pygsti.forwardsims import ForwardSimulator, \
    MapForwardSimulator, SimpleMapForwardSimulator, \
    MatrixForwardSimulator,  SimpleMatrixForwardSimulator, \
    TorchForwardSimulator
from pygsti.models import ExplicitOpModel
from pygsti.circuits import Circuit, create_lsgst_circuit_lists
from pygsti.baseobjs import Label as L
from ..util import BaseCase
from ..modelmembers.test_instrument import z_measurement_projectors

from pygsti.data import DataSet, simulate_data
from pygsti.modelpacks import smq1Q_XYI, smq2Q_XYICNOT
from pygsti.modelmembers.operations import ComposedOp, EmbeddedOp, FullTPOp
from pygsti.modelmembers.povms import ComputationalBasisPOVM
from pygsti.modelmembers.instruments import Instrument, TPInstrument
from pygsti.evotypes import Evotype
from pygsti.protocols import gst
from pygsti.protocols.protocol import ProtocolData
from pygsti.tools import two_delta_logl


# Without pyGSTi's compiled extensions, MapForwardSimulator cannot build a layout for a circuit
# with an instrument layer, or for a model with a parameter interposer (#997). The testers below
# that compare it with the other simulators on such models are expected to fail there. The
# marks are strict, and name the exception, so that they have to come off once that is fixed.
NO_COMPILED_EXTENSIONS = Evotype.default_evotype == 'densitymx_slow'

xfail_map_layout_of_instrument = pytest.mark.xfail(
    NO_COMPILED_EXTENSIONS, strict=True, raises=ValueError,
    reason='#997: without compiled extensions, MapForwardSimulator cannot lay out an instrument layer')

xfail_map_layout_with_interposer = pytest.mark.xfail(
    NO_COMPILED_EXTENSIONS, strict=True, raises=TypeError,
    reason='#997: without compiled extensions, MapForwardSimulator cannot lay out a model with a '
           'parameter interposer')


class AbstractForwardSimTester(BaseCase):
    # XXX is it really neccessary to test an abstract base class?
    def setUp(self):
        mock_model = mock.MagicMock()
        mock_model.evotype.return_value = "densitymx"
        mock_model.circuit_outcomes.return_value = ('NA',)
        mock_model.complete_circuits.side_effect = lambda cs: list(cs)
        mock_model.bulk_circuit_outcomes.side_effect = lambda cs, **kw: [('NA',)] * len(cs)
        mock_model.num_params = 0
        self.fwdsim = ForwardSimulator(mock_model)
        self.circuit = Circuit("GxGx")

    def test_create_layout(self):
        self.fwdsim.create_layout([self.circuit])

    def test_bulk_fill_probs(self):
        layout = self.fwdsim.create_layout([self.circuit])
        with self.assertRaises(NotImplementedError):
            self.fwdsim.bulk_fill_probs(np.zeros(1), layout)

    def test_bulk_fill_dprobs(self):
        layout = self.fwdsim.create_layout([self.circuit])
        with self.assertRaises(NotImplementedError):
            self.fwdsim.bulk_fill_dprobs(np.zeros((1,0)), layout)

    def test_bulk_fill_hprobs(self):
        layout = self.fwdsim.create_layout([self.circuit])
        with self.assertRaises(NotImplementedError):
            self.fwdsim.bulk_fill_hprobs(np.zeros((1,0,0)), layout)

    def test_free_local_array_is_noop_for_numpy_array(self):
        layout = self.fwdsim.create_layout([self.circuit], array_types=('e',))
        local_array = layout.allocate_local_array('e', 'd', zero_out=True)
        local_array[0] = 1.0

        with self.assertNoWarns():
            self.assertIsNone(layout.free_local_array(local_array))

        self.assertIsInstance(local_array, np.ndarray)
        self.assertEqual(local_array.shape, (layout.num_elements,))
        self.assertEqual(local_array[0], 1.0)


class ForwardSimBase(object):
    @classmethod
    def setUpClass(cls):
        ExplicitOpModel._strict = False
        cls.model = models.create_explicit_model_from_expressions(
            [('Q0',)], ['Gi', 'Gx', 'Gy'],
            ["I(Q0)", "X(pi/8,Q0)", "Y(pi/8,Q0)"]
        )
        cls.model_matrix = cls.model.copy()
        cls.model_matrix.sim = 'matrix'

    def setUp(self):
        self.fwdsim = self.model.sim
        self.fwdsim_matrix = self.model_matrix.sim
        self.layout = self.fwdsim.create_layout([('Gx',), ('Gx', 'Gx')], array_types=('e', 'ep', 'epp'))
        self.nP = self.model.num_params
        self.nEls = self.layout.num_elements

    def test_bulk_fill_probs(self):
        pmx = np.empty(self.nEls, 'd')
        print(self.fwdsim.model._opcaches)
        self.fwdsim.bulk_fill_probs(pmx, self.layout)
        # TODO assert correctness

    def test_bulk_fill_dprobs(self):
        dmx = np.empty((self.nEls, self.nP), 'd')
        pmx = np.empty(self.nEls, 'd')
        self.fwdsim.bulk_fill_dprobs(dmx, self.layout, pr_array_to_fill=pmx)
        # TODO assert correctness

    def test_bulk_fill_dprobs_with_block_size(self):
        dmx = np.empty((self.nEls, self.nP), 'd')
        self.fwdsim.bulk_fill_dprobs(dmx, self.layout)
        # TODO assert correctness

    def test_bulk_fill_hprobs(self):
        hmx = np.zeros((self.nEls, self.nP, self.nP), 'd')
        dmx = np.zeros((self.nEls, self.nP), 'd')
        pmx = np.zeros(self.nEls, 'd')
        self.fwdsim.bulk_fill_hprobs(hmx, self.layout,
                                     pr_array_to_fill=pmx, deriv1_array_to_fill=dmx, deriv2_array_to_fill=dmx)
        # TODO assert correctness

        hmx = np.zeros((self.nEls, self.nP, self.nP), 'd')
        dmx1 = np.zeros((self.nEls, self.nP), 'd')
        dmx2 = np.zeros((self.nEls, self.nP), 'd')
        pmx = np.zeros(self.nEls, 'd')
        self.fwdsim.bulk_fill_hprobs(hmx, self.layout,
                                     pr_array_to_fill=pmx, deriv1_array_to_fill=dmx1, deriv2_array_to_fill=dmx2)
        # TODO assert correctness

    def test_iter_hprobs_by_rectangle(self):
        # TODO optimize
        mx = np.zeros((self.nEls, self.nP, self.nP), 'd')
        dmx1 = np.zeros((self.nEls, self.nP), 'd')
        dmx2 = np.zeros((self.nEls, self.nP), 'd')
        pmx = np.zeros(self.nEls, 'd')
        self.fwdsim.bulk_fill_hprobs(mx, self.layout, pr_array_to_fill=pmx,
                                     deriv1_array_to_fill=dmx1, deriv2_array_to_fill=dmx2)
        # TODO assert correctness


class MatrixForwardSimTester(ForwardSimBase, BaseCase):
    def test_doperation(self):
        dg = self.fwdsim_matrix._doperation(L('Gx'), flat=False)
        dgflat = self.fwdsim_matrix._doperation(L('Gx'), flat=True)
        # TODO assert correctness

    def test_hoperation(self):
        hg = self.fwdsim_matrix._hoperation(L('Gx'), flat=False)
        hgflat = self.fwdsim_matrix._hoperation(L('Gx'), flat=True)
        # TODO assert correctness


class CPTPMatrixForwardSimTester(MatrixForwardSimTester):
    @classmethod
    def setUpClass(cls):
        super(CPTPMatrixForwardSimTester, cls).setUpClass()
        cls.model = cls.model_matrix.copy()
        cls.model.set_all_parameterizations("CPTPLND")  # so gates have nonzero hessians


class MapForwardSimTester(ForwardSimBase, BaseCase):
    @classmethod
    def setUpClass(cls):
        super(MapForwardSimTester, cls).setUpClass()
        cls.model = cls.model.copy()
        cls.model.sim = MapForwardSimulator()


class ZeroParamModelTester(BaseCase):
    def test_dprobs_hprobs_empty_for_zero_param_model(self):
        # static model has no free params -> dprobs/hprobs return empty arrays
        # quietly instead of an opaque IndexError (#604)
        model = smq1Q_XYI.target_model('static')
        self.assertEqual(model.num_params, 0)
        circuit = Circuit([L('Gxpi2', 0)], line_labels=(0,))
        for sim in (MapForwardSimulator(), MatrixForwardSimulator()):
            model.sim = sim
            with self.assertNoWarns():
                dprobs = model.sim.bulk_dprobs([circuit])
                hprobs = model.sim.bulk_hprobs([circuit])
            for dprob in next(iter(dprobs.values())).values():
                self.assertEqual(dprob.shape, (0,))
            for hprob in next(iter(hprobs.values())).values():
                self.assertEqual(hprob.shape, (0, 0))


class BaseProtocolData:

    @classmethod
    def setUpClass(cls):
        cls.gst_design = smq1Q_XYI.create_gst_experiment_design(max_max_length=16)
        cls.mdl_target = smq1Q_XYI.target_model()
        cls.mdl_datagen = cls.mdl_target.depolarize(op_noise=0.05, spam_noise=0.025)

        ds = simulate_data(cls.mdl_datagen, cls.gst_design.all_circuits_needing_data, 20000, sample_error='none')
        cls.gst_data = ProtocolData(cls.gst_design, ds)


def dict_to_arrays(od, ravel=True):
    keys, vals = zip(*od.items())
    keys = np.array([k for k in keys], dtype=object)
    vals = np.array(vals)
    if ravel:
        return keys.ravel(), vals.ravel()
    else:
        return keys, vals


def _sorted_outcome_vals(od):
    """Stack an outcome-label dict's values in sorted-key order.

    Different forward simulators can build a circuit's per-outcome dict by iterating
    instrument members and POVM effects in different nesting orders (e.g. when a circuit
    contains instrument layers), so raw dict-iteration order isn't guaranteed to line up
    across simulators even though every (key, value) pair is individually correct. Sorting
    by the outcome-label tuple gives a canonical order all simulators can be compared against.
    """
    return np.array([od[k] for k in sorted(od.keys())])


class ForwardSimTestHelper:
    """
    Compute outcome probabilities and Jacobians by parsing all circuits in a block.
    It would be (probably?) be much more expensive to iterate through the circuits
    and compute probabilities and Jacobians one at a time.
    """

    def __init__(self, model, sims, circuits):
        assert isinstance(sims, list)
        assert len(sims) > 1, "At least two ForwardSimulators must be provided."
        assert isinstance(sims[0], ForwardSimulator)
        self.sims = sims
        self.base_model = model
        self.models = [model.copy() for _ in range(len(self.sims))]
        for i,m in enumerate(self.models):
            m.sim = sims[i]
        assert len(circuits) > 0
        assert isinstance(circuits[0], Circuit)

        self.circuits = circuits
        self.circuit_strs = np.array([str(c) for c in self.circuits])
        self.outcome_probs = None
        self.outcome_probs_jacs = None
        return
    
    def compute_outcome_probs(self):
        agg_probs = []
        for m in self.models:
            out = m.sim.bulk_probs(self.circuits)
            # ^ a dict from circuits to outcome probability dicts
            circs, probs = dict_to_arrays(out)
            curr_cstrs = np.array([str(c) for c in circs])
            assert np.all(self.circuit_strs  == curr_cstrs), "Circuits outcome probabilities were returned in a different order than given."
            temp2 = [_sorted_outcome_vals(p) for p in probs]
            probs = np.concatenate(temp2)
            agg_probs.append(probs)
        probs = np.vstack(agg_probs)
        self.outcome_probs = probs
        return
    
    def compute_outcome_probs_jac(self):
        agg_jacs = []
        for m in self.models:
            out = m.sim.bulk_dprobs(self.circuits)
            circs, jac_dicts = dict_to_arrays(out)
            curr_cstrs = np.array([str(c) for c in circs])
            assert np.all(self.circuit_strs  == curr_cstrs),  "Circuit outcome probability Jacobians were returned in a different order than given."
            temp2 = [_sorted_outcome_vals(jd) for jd in jac_dicts]
            jac = np.concatenate(temp2, axis=0)
            agg_jacs.append(jac)
        self.outcome_probs_jacs = np.stack(agg_jacs)
        return
    
    def probs_colinearities(self):
        if self.outcome_probs is None:
            self.compute_outcome_probs()
        _, _, vt = la.svd(self.outcome_probs, full_matrices=False)
        v = vt[0,:]
        row_norms = la.norm(self.outcome_probs, axis=1)
        scaled_outcome_probs = self.outcome_probs / row_norms[:, np.newaxis]
        colinearities = scaled_outcome_probs @ v
        # ^ That has a sign ambiguity that we need to resolve.
        num_neg = np.count_nonzero(colinearities < 0)
        # ^ we expect that to be zero or == colinearities.size
        if num_neg > colinearities.size/2:
            colinearities *= -1
        return colinearities
    
    def jac_colinearities(self):
        if self.outcome_probs_jacs is None:
            self.compute_outcome_probs_jac()
        assert self.outcome_probs_jacs is not None  # make linter happy
        alljacs = np.stack([J.ravel() for J in self.outcome_probs_jacs])
        # ^ Each row of alljacs is a vectorized Jacobian of circuit outcome probabilities.
        #   The length of a given row is len(self.circuits) * (number of model parameters).
        _, _, vt = la.svd(alljacs, full_matrices=False)
        v = vt[0,:]
        row_norms = la.norm(alljacs, axis=1)
        scaled_alljacs = alljacs / row_norms[:, np.newaxis]
        colinearities = scaled_alljacs @ v
        # ^ That has a sign ambiguity that we need to resolve.
        num_neg = np.count_nonzero(colinearities < 0)
        # ^ we expect that to be zero or == colinearities.size
        if num_neg > colinearities.size/2:
            colinearities *= -1
        return colinearities

    

class ForwardSimConsistencyTester(TestCase):
    """Base class for Testers that check TorchForwardSimulator agrees with the classic forward
    simulators (SimpleMap, SimpleMatrix, Map, Matrix) on circuit outcome probabilities and their
    Jacobians, for some noisy model + circuit list.

    Subclasses override `build_helper` to supply the model + circuits under test, and may
    override PROBS_TOL / JACS_TOL. The base implementation (exercised directly by this class, not
    just inherited) checks smq1Q_XYI's ideal target model under depolarizing noise.
    """

    PROBS_TOL = 1e-14
    JACS_TOL = 1e-10

    @staticmethod
    def standard_sims():
        """The 4 always-available forward simulators, plus TorchForwardSimulator when installed.
        We request float64 explicitly: PROBS_TOL/JACS_TOL are tight enough to need it, and pinning
        it here means these comparisons stay correct even if TorchForwardSimulator's own default
        dtype ever changes."""
        sims = [
            SimpleMapForwardSimulator(),
            SimpleMatrixForwardSimulator(),
            MapForwardSimulator(),
            MatrixForwardSimulator()
        ]
        if TorchForwardSimulator.ENABLED:
            import torch
            sims.append(TorchForwardSimulator(dtype=torch.float64))
        return sims

    @staticmethod
    def standard_lsgst_circuits(model, max_lengths=(4,)):
        prep_fiducials = smq1Q_XYI.prep_fiducials()
        meas_fiducials = smq1Q_XYI.meas_fiducials()
        germs = smq1Q_XYI.germs()
        return create_lsgst_circuit_lists(model, prep_fiducials, meas_fiducials, germs, list(max_lengths))[0]

    def build_helper(self):
        """Build the ForwardSimTestHelper this Tester checks. Override in subclasses to swap in a
        different model and/or circuit list; the default exercises smq1Q_XYI's target model."""
        model_ideal = smq1Q_XYI.target_model()
        if TorchForwardSimulator.ENABLED:
            # TorchForwardSimulator can only work with TP modelmembers.
            model_ideal.convert_members_inplace(to_type='full TP')
        model_noisy = model_ideal.depolarize(op_noise=0.05, spam_noise=0.025)
        circuits = self.standard_lsgst_circuits(model_noisy)
        return ForwardSimTestHelper(model_noisy, self.standard_sims(), circuits)

    def test_consistent_probs(self):
        fsth = self.build_helper()
        pcl = fsth.probs_colinearities()
        if np.any(pcl < 1 - self.PROBS_TOL):
            locs = np.where(pcl < 1 - self.PROBS_TOL)[0]
            msg = f"""
            We've compared outcome probabilities produced by each forward simulator to a reference
            value obtained with consideration to all forward simulators at once. At least one of
            the forward simulators returned a vector that points in a meaingfully different direction
            than the reference value. Specifically, we required a colinearity of at least {1 - self.PROBS_TOL},
            but ...
            """
            for idx in locs:
                msg += f"""
                The colinearity of the probabilities from {fsth.sims[idx]} and the reference was {pcl[idx]}.
                """
            self.assertTrue(False, msg)

    def test_consistent_jacs(self):
        fsth = self.build_helper()
        jcl = fsth.jac_colinearities()
        if np.any(jcl < 1 - self.JACS_TOL):
            locs = np.where(jcl < 1 - self.JACS_TOL)[0]
            msg = f"""
            We've compared the Jacobians of circuit outcome probabilities produced by each forward simulator
            to a reference value obtained with consideration to all forward simulators at once. At least one
            of the forward simulators returned a Jacobian that was meaningfully different than the reference,
            as measured by colinearity in the sense of the trace inner product. Specifically, we required a
            colinearity of at least {1 - self.JACS_TOL}, but ...
            """
            for idx in locs:
                msg += f"""
                The colinearity of the Jacobian from {fsth.sims[idx]} and the reference was {jcl[idx]}.
                """
            self.assertTrue(False, msg)


class LindbladForwardSimConsistencyTester(ForwardSimConsistencyTester):
    """End-to-end check that TorchForwardSimulator runs on a full CPTPLND (Lindblad) model and agrees
    with the other forward simulators (GitHub issue 607).  Every model member is a Lindblad-composed
    object: the prep is a ComposedState, the POVM a ComposedPOVM, and each gate a
    ComposedOp([static ideal, ExpErrorgenOp]) -- exercising the whole Torchable op + SPAM chain."""

    PROBS_TOL = 1e-12
    JACS_TOL = 1e-9

    def build_helper(self):
        # Lindblad SPAM *and* operations: ComposedState prep, ComposedPOVM, ComposedOp gates.
        model = smq1Q_XYI.target_model()
        model.set_all_parameterizations('CPTPLND')
        # perturb off the ideal so the error generators are nonzero
        rng = np.random.default_rng(7)
        model.from_vector(model.to_vector() + 0.03 * rng.standard_normal(model.num_params))
        circuits = self.standard_lsgst_circuits(model)
        return ForwardSimTestHelper(model, self.standard_sims(), circuits)


class GLNDULindbladForwardSimConsistencyTester(ForwardSimConsistencyTester):
    """Like LindbladForwardSimConsistencyTester, but with the GLNDU (unconstrained-'other'-block)
    Lindblad parameterization, to exercise _EEGVectorElements.torch_stateless_data (GitHub issue 607)."""

    PROBS_TOL = 1e-12
    JACS_TOL = 1e-9

    def build_helper(self):
        model = smq1Q_XYI.target_model()
        model.set_all_parameterizations('GLNDU')
        rng = np.random.default_rng(70)
        model.from_vector(model.to_vector() + 0.03 * rng.standard_normal(model.num_params))
        circuits = self.standard_lsgst_circuits(model)
        return ForwardSimTestHelper(model, self.standard_sims(), circuits)


class EmbeddedOpForwardSimConsistencyTester(ForwardSimConsistencyTester):
    """End-to-end check that TorchForwardSimulator agrees with the other forward simulators on a
    2-qubit model where two of the single-qubit gates are EmbeddedOp-wrapped, noisy FullTPOps
    (GitHub issue 607)."""

    PROBS_TOL = 1e-12
    JACS_TOL = 1e-9

    def build_helper(self):
        model = smq2Q_XYICNOT.target_model('full TP')
        ss = model.state_space
        rng = np.random.default_rng(21)

        def noisy_1q_tp(scale=0.05):
            mx = np.eye(4)
            mx[1:, :] += scale * rng.standard_normal((3, 4))
            return FullTPOp(mx, basis='pp')

        model.operations[L('Gxpi2', 0)] = EmbeddedOp(ss, [0], noisy_1q_tp())
        model.operations[L('Gypi2', 1)] = EmbeddedOp(ss, [1], noisy_1q_tp())

        circuits = [
            Circuit([L('Gxpi2', 0)], line_labels=(0, 1)),
            Circuit([L('Gypi2', 1)], line_labels=(0, 1)),
            Circuit([L('Gxpi2', 0), L('Gypi2', 1)], line_labels=(0, 1)),
            Circuit([L('Gxpi2', 0), L('Gcnot', (0, 1)), L('Gypi2', 1)], line_labels=(0, 1)),
            Circuit([L('Gypi2', 1), L('Gxpi2', 0), L('Gxpi2', 0)], line_labels=(0, 1)),
        ]
        return ForwardSimTestHelper(model, self.standard_sims(), circuits)


class ComputationalPOVMForwardSimConsistencyTester(ForwardSimConsistencyTester):
    """End-to-end check that TorchForwardSimulator agrees with the other forward simulators when
    the model's POVM is a 0-parameter ComputationalBasisPOVM, exercising the 0-param code path in
    StatelessModelCircuitStore.get_free_params (GitHub issue 607)."""

    PROBS_TOL = 1e-12
    JACS_TOL = 1e-9

    def build_helper(self):
        model = smq1Q_XYI.target_model('full TP')
        model = model.depolarize(op_noise=0.05, spam_noise=0.025)
        model.povms['Mdefault'] = ComputationalBasisPOVM(1, model.evotype)
        circuits = self.standard_lsgst_circuits(model)
        return ForwardSimTestHelper(model, self.standard_sims(), circuits)


def _iz_instrument_model(instrument_cls, seed):
    """A noisy 'full TP' model with a weak-Z-measurement instrument 'Iz' installed, whose two
    members are built from the ideal POVM's effect projectors."""
    model = smq1Q_XYI.target_model('full TP')
    model = model.depolarize(op_noise=0.05, spam_noise=0.025)
    _, _, Gmz_plus, Gmz_minus = z_measurement_projectors(model)
    model.instruments[L('Iz', 0)] = instrument_cls({'plus': Gmz_plus, 'minus': Gmz_minus})
    rng = np.random.default_rng(seed)
    model.from_vector(model.to_vector() + 0.01 * rng.standard_normal(model.num_params))
    return model


def _iz_instrument_circuits():
    """Circuits mixing ordinary gates and the 'Iz' instrument, including one with two Iz layers
    (so the layout expands to the *product* of both layers' member outcomes)."""
    return [
        Circuit([L('Gxpi2', 0), L('Iz', 0)], line_labels=(0,)),
        Circuit([L('Iz', 0), L('Gxpi2', 0), L('Iz', 0)], line_labels=(0,)),
        Circuit([L('Gypi2', 0), L('Iz', 0), L('Gxpi2', 0)], line_labels=(0,)),
    ]


class InstrumentForwardSimConsistencyTester(ForwardSimConsistencyTester):
    """End-to-end check that TorchForwardSimulator agrees with the other forward simulators on
    circuits containing a noisy Instrument layer, including a circuit with two Iz layers
    (GitHub issue 607)."""

    pytestmark = xfail_map_layout_of_instrument

    PROBS_TOL = 1e-12
    JACS_TOL = 1e-9

    def build_helper(self):
        model = _iz_instrument_model(Instrument, seed=51)
        return ForwardSimTestHelper(model, self.standard_sims(), _iz_instrument_circuits())


class TPInstrumentForwardSimConsistencyTester(ForwardSimConsistencyTester):
    """Like InstrumentForwardSimConsistencyTester, but the 'Iz' instrument is a TPInstrument, so
    its members are TPInstrumentOp objects (GitHub issue 607)."""

    pytestmark = xfail_map_layout_of_instrument

    PROBS_TOL = 1e-12
    JACS_TOL = 1e-9

    def build_helper(self):
        model = _iz_instrument_model(TPInstrument, seed=52)
        return ForwardSimTestHelper(model, self.standard_sims(), _iz_instrument_circuits())


class CPTRInstrumentForwardSimConsistencyTester(ForwardSimConsistencyTester):
    """End-to-end check of the full RootConjOperator / ComposedPOVMEffect chain: an Instrument
    built via Instrument.from_effects on a CPTPLND-parameterized model (GitHub issue 607). The
    effects are interior, where RootConjOperator's derivative is exact, so the Jacobian tolerance
    matches the other Lindblad Testers (whose floor is the Map simulators' finite differences)."""

    pytestmark = xfail_map_layout_of_instrument

    PROBS_TOL = 1e-12
    JACS_TOL = 1e-9

    def build_helper(self):
        model = smq1Q_XYI.target_model()
        model.set_all_parameterizations('CPTPLND')
        rng = np.random.default_rng(44)
        model.from_vector(model.to_vector() + 0.02 * rng.standard_normal(model.num_params))

        # Effects spectrally interior to (0, 1), so RootConjOperator's NumPy and Torch derivatives
        # are exact and no NumericalDomainWarning fires.
        E0 = np.diag([0.7, 0.3]).astype(complex)
        E1 = np.diag([0.3, 0.7]).astype(complex)
        instr = Instrument.from_effects({'p0': E0, 'p1': E1}, model.basis)
        model.instruments[L('Iz', 0)] = instr
        iz = model.instruments[L('Iz', 0)]
        rng2 = np.random.default_rng(45)
        iz.from_vector(iz.to_vector() + 0.01 * rng2.standard_normal(iz.num_params))

        return ForwardSimTestHelper(model, self.standard_sims(), _iz_instrument_circuits())


@pytest.mark.skipif(not TorchForwardSimulator.ENABLED, reason="PyTorch is not installed.")
def test_torch_instrument_expansion_plumbing():
    """Directly exercise StatelessModelCircuitStore's instrument-expansion bookkeeping: its
    torch_bases dict must expose each instrument member under its expanded op label (e.g.
    Iz_plus, Iz_minus), and the resulting circuit outcome probabilities must match
    model.sim.bulk_probs (GitHub issue 607)."""
    import torch
    from pygsti.forwardsims.torchfwdsim import StatelessModelCircuitStore

    model = _iz_instrument_model(Instrument, seed=53)
    circuits = _iz_instrument_circuits()
    model.sim = TorchForwardSimulator(dtype=torch.float64)
    layout = model.sim.create_layout(circuits)
    smcs = StatelessModelCircuitStore(model, layout, torch.float64, 'cpu')
    free_params = smcs.get_free_params(model, torch.float64, 'cpu')
    torch_bases = smcs.get_torch_bases(free_params)

    assert L('Iz_plus', 0) in torch_bases
    assert L('Iz_minus', 0) in torch_bases

    probs = smcs.circuit_probs_from_torch_bases(torch_bases).detach().numpy()
    ref = model.sim.bulk_probs(circuits)
    ref_probs = np.concatenate([np.array(list(p.values())) for p in ref.values()])
    assert np.allclose(probs, ref_probs, atol=1e-9)


@pytest.mark.skipif(not TorchForwardSimulator.ENABLED, reason="PyTorch is not installed.")
def test_torch_dataset_ordered_layout():
    """A dataset-built layout orders each circuit's outcomes by the dataset's observed outcomes,
    which can differ from povm.keys() order or omit unobserved outcomes entirely.
    TorchForwardSimulator must emit each probability in the layout's slot for that outcome
    (StatelessModelCircuitStore selects POVM rows by the expanded circuit's effect labels)."""
    model = smq1Q_XYI.target_model()
    model.convert_members_inplace(to_type='full TP')
    model = model.depolarize(op_noise=0.05, spam_noise=0.025)

    c1 = Circuit([L('Gxpi2', 0), L('Gxpi2', 0)], line_labels=(0,))  # ~bit flip: p('1') >> p('0')
    c2 = Circuit([L('Gxpi2', 0), L('Gypi2', 0)], line_labels=(0,))
    ds = DataSet(outcome_labels=[('0',), ('1',)])
    # add_count_dict sorts a plain dict's keys; an OrderedDict preserves insertion order, giving
    # a layout that orders c1's outcomes '1' before '0' -- the reverse of povm.keys() order.
    ds.add_count_dict(c1, OrderedDict([(('1',), 95), (('0',), 5)]))
    ds.add_count_dict(c2, {('1',): 50})  # only '1' observed: a strict subset of the POVM's effects
    ds.done_adding_data()

    ref = {c: model.probabilities(c) for c in (c1, c2)}  # computed with the default (matrix) sim

    import torch
    model.sim = TorchForwardSimulator(dtype=torch.float64)  # the 1e-12 tolerance below needs it
    layout = model.sim.create_layout([c1, c2], dataset=ds)
    probs = np.empty(layout.num_elements, 'd')
    model.sim.bulk_fill_probs(probs, layout)

    for c in (c1, c2):
        inds, outcomes = layout.indices_and_outcomes(c)
        inds = np.arange(layout.num_elements)[inds]
        for idx, outcome in zip(inds, outcomes):
            assert abs(probs[idx] - ref[c][outcome]) < 1e-12


class ForwardSimIntegrationTester(BaseProtocolData):

    def _run(self, obj : ForwardSimulator.Castable):
        self.setUpClass()
        proto = gst.GateSetTomography(smq1Q_XYI.target_model("full TP"), 'stdgaugeopt', name="testGST")
        results = proto.run(self.gst_data, simulator=obj)
        mdl_result = results.estimates["testGST"].models['stdgaugeopt']
        twoDLogL = two_delta_logl(mdl_result, self.gst_data.dataset)
        assert twoDLogL <= 0.05  # should be near 0 for perfect data
        pass

    # shared memory forward simulators
    def test_simple_matrix_fwdsim(self):
        self._run(SimpleMatrixForwardSimulator)

    def test_simple_map_fwdsim(self):
        self._run(SimpleMapForwardSimulator)

    @pytest.mark.skipif(not TorchForwardSimulator.ENABLED, reason="PyTorch is not installed.")
    def test_torch_fwdsim(self):
        self._run(TorchForwardSimulator)

    # distributed-memory forward simulators
    def test_map_fwdsim(self):
        self._run(MapForwardSimulator)

    def test_matrix_fwdsim(self):
        self._run(MatrixForwardSimulator)



# --------------------------------------------------------------------------------------------
# TorchForwardSimulator's batched evaluation plan (pygsti/forwardsims/torchfwdsim_plan.py)
# --------------------------------------------------------------------------------------------

def _dprobs_in_canonical_order(model, circuits, sim):
    """`bulk_fill_dprobs` with rows reordered to (circuits in list order, outcomes sorted by name).

    Different forward simulators build different Layout subclasses, which order elements
    differently -- MatrixCOPALayout reorders circuits to make its evaluation tree efficient. Two
    filled arrays are only comparable once both are put in a common order.
    """
    m = model.copy()
    m.sim = sim
    layout = m.sim.create_layout(circuits, array_types=('ep',))
    J = np.empty((layout.num_elements, m.num_params))
    P = np.empty(layout.num_elements)
    m.sim.bulk_fill_dprobs(J, layout, P)

    all_idx = np.arange(layout.num_elements)
    perm = []
    for c in circuits:
        inds, outcomes = layout.indices_and_outcomes(c)
        inds = all_idx[inds]
        perm.extend(inds[np.argsort([str(o) for o in outcomes], kind='stable')])
    perm = np.asarray(perm)
    return P[perm], J[perm]


def _two_prep_model_and_circuits():
    """A noisy 1-qubit model with *two* state preps, and circuits that use both."""
    model = smq1Q_XYI.target_model()
    model.convert_members_inplace(to_type='full TP')
    model = model.depolarize(op_noise=0.05, spam_noise=0.02)
    model.preps['rho1'] = model.preps['rho0'].copy()
    v = model.preps['rho1'].to_vector()
    v[1:] = -0.7 * v[1:]
    model.preps['rho1'].from_vector(v)
    circuits = [
        Circuit([L('rho0'), L('Gxpi2', 0)], line_labels=(0,)),
        Circuit([L('rho1'), L('Gxpi2', 0), L('Gypi2', 0)], line_labels=(0,)),
        Circuit([L('rho1')], line_labels=(0,)),                    # no operations at all
        Circuit([L('rho0'), L('Gypi2', 0)], line_labels=(0,)),
    ]
    return model, circuits


@pytest.mark.skipif(not TorchForwardSimulator.ENABLED, reason="PyTorch is not installed.")
def test_torch_multiple_state_preps():
    """A model with more than one state prep needs more than one root in the plan's prefix DAG.
    Those roots have to be created before any interior node, or the renumbering that puts nodes in
    (depth, gate) order no longer leaves the roots at the front."""
    import torch
    model, circuits = _two_prep_model_and_circuits()

    ref_P, ref_J = _dprobs_in_canonical_order(model, circuits, MatrixForwardSimulator())
    P, J = _dprobs_in_canonical_order(model, circuits,
                                      TorchForwardSimulator(dtype=torch.float64))
    assert np.allclose(P, ref_P, atol=1e-12)
    assert np.allclose(J, ref_J, atol=1e-9)


@pytest.mark.skipif(not TorchForwardSimulator.ENABLED, reason="PyTorch is not installed.")
def test_torch_plan_batches_gate_applications():
    """The plan must evaluate a circuit list with far fewer matrix products than there are gate
    applications -- that batching is the whole point of it -- while still reproducing a plain
    per-circuit, per-layer evaluation exactly."""
    import torch
    from pygsti.forwardsims.torchfwdsim_plan import TorchEvalPlan

    model = smq1Q_XYI.target_model()
    model.convert_members_inplace(to_type='full TP')
    model = model.depolarize(op_noise=0.05, spam_noise=0.02)
    circuits = ForwardSimConsistencyTester.standard_lsgst_circuits(model, max_lengths=(1, 2, 4, 8))

    model.sim = TorchForwardSimulator(dtype=torch.float64)
    layout = model.sim.create_layout(circuits)
    store = model.sim._circuit_store(layout)
    plan = store.eval_plan
    stats = plan.stats()

    batched = stats['forward_matmuls'] + stats['backward_matmuls']
    assert stats['gate_applications'] > 5 * batched, \
        f"expected heavy batching, got {stats['gate_applications']} applications in {batched} matmuls"
    assert stats['prefix_nodes'] < stats['gate_applications'], "no prefix sharing was found"

    # ... and the batched result equals the naive one.
    free_params = store.get_free_params(model, torch.float64, store.device)
    torch_bases = store.get_torch_bases(free_params)
    batched_probs = plan.probs(torch_bases, store.model_dim).cpu().numpy()

    naive = []
    for c in store.circuits:
        superket = torch_bases[c.prep_label]
        for op_label in c.op_labels:
            superket = torch_bases[op_label] @ superket
        povm_mat = torch_bases[c.povm_label]
        if c.effect_row_indices is not None:
            povm_mat = povm_mat[c.effect_row_indices]
        naive.append(povm_mat @ superket)
    naive = torch.concat(naive).cpu().numpy()

    assert np.allclose(batched_probs, naive, atol=1e-13)


@pytest.mark.skipif(not TorchForwardSimulator.ENABLED, reason="PyTorch is not installed.")
def test_torch_circuit_store_is_reused_across_calls():
    """Building the StatelessModelCircuitStore (and its evaluation plan) walks every circuit in
    Python. GST calls the simulator once or twice per optimizer iteration against a fixed layout,
    so that work must be done once, not once per call."""
    import torch
    model = smq1Q_XYI.target_model()
    model.convert_members_inplace(to_type='full TP')
    model = model.depolarize(op_noise=0.05, spam_noise=0.02)
    model.sim = TorchForwardSimulator(dtype=torch.float64)
    circuits = ForwardSimConsistencyTester.standard_lsgst_circuits(model, max_lengths=(1, 2))

    layout = model.sim.create_layout(circuits, array_types=('ep',))
    J = np.empty((layout.num_elements, model.num_params))
    model.sim.bulk_fill_dprobs(J, layout, None)
    first = model.sim._circuit_store(layout)
    plan = first.eval_plan
    model.sim.bulk_fill_dprobs(J, layout, None)
    assert model.sim._circuit_store(layout) is first
    assert first.eval_plan is plan

    # A different layout must not silently reuse the old plan.
    other_layout = model.sim.create_layout(circuits[:3], array_types=('ep',))
    assert model.sim._circuit_store(other_layout) is not first

    # The Jacobian must still track parameter changes through the reused store.
    J2 = np.empty_like(J)
    model.from_vector(model.to_vector() + 0.01)
    model.sim.bulk_fill_dprobs(J2, layout, None)
    assert not np.allclose(J, J2)


@pytest.mark.skipif(not TorchForwardSimulator.ENABLED, reason="PyTorch is not installed.")
def test_torch_circuit_store_is_invalidated_by_reparameterization():
    """The store bakes each modelmember's *type* and stateless data, so identity of the model
    object is not enough to key the cache on: `convert_members_inplace` swaps member objects under
    the same labels on the same model, and reusing the store then computes against stale types."""
    import torch
    model = smq1Q_XYI.target_model()
    model.convert_members_inplace(to_type='full TP')
    model = model.depolarize(op_noise=0.05, spam_noise=0.02)
    model.sim = TorchForwardSimulator(dtype=torch.float64)
    circuits = ForwardSimConsistencyTester.standard_lsgst_circuits(model, max_lengths=(1,))

    layout = model.sim.create_layout(circuits, array_types=('ep',))
    first = model.sim._circuit_store(layout)
    assert model.sim._circuit_store(layout) is first

    # Same model object, same layout object, different member types underneath.
    model.convert_members_inplace(to_type='CPTPLND')
    assert model.sim._circuit_store(layout) is not first, \
        "reparameterizing in place must invalidate the cached store"

    # ...and the answer it now produces must match a simulator that never had a stale cache.
    # Both sides use the same simulator class and their own layout, so element order agrees.
    J = np.empty((layout.num_elements, model.num_params))
    model.sim.bulk_fill_dprobs(J, layout, None)

    fresh = model.copy()
    fresh.sim = TorchForwardSimulator(dtype=torch.float64)
    fresh_layout = fresh.sim.create_layout(circuits, array_types=('ep',))
    Jfresh = np.empty((fresh_layout.num_elements, fresh.num_params))
    fresh.sim.bulk_fill_dprobs(Jfresh, fresh_layout, None)
    assert np.allclose(J, Jfresh, atol=1e-12)


@pytest.mark.skipif(not TorchForwardSimulator.ENABLED, reason="PyTorch is not installed.")
@pytest.mark.parametrize("ptype1,ptype2", [
    ('CPTPLND', 'GLND'),
    ('H', 'S'),
    ('H+S', 'H+s'),
])
def test_torch_circuit_store_invalidated_by_type_preserving_reparameterization(ptype1, ptype2):
    """A same-family Lindblad reparameterization performed while the model still sits at its
    unperturbed target point rebuilds every member as an identically-shaped `ComposedOp` on both
    sides, preserving type and parameter count even though the internal structure (which
    Lindblad coefficient blocks are active) has changed. The cached circuit store must be
    invalidated by this regardless, and a store rebuilt after conversion must still agree with
    one built completely fresh."""
    import torch
    model = smq1Q_XYI.target_model(ptype1)
    model.sim = TorchForwardSimulator(dtype=torch.float64)
    circuits = ForwardSimConsistencyTester.standard_lsgst_circuits(model, max_lengths=(1,))

    layout = model.sim.create_layout(circuits, array_types=('ep',))
    first = model.sim._circuit_store(layout)
    assert model.sim._circuit_store(layout) is first

    # Reparameterize while still at the unperturbed target point: this is exactly the collision
    # `_model_signature` can't see, since type(obj) and obj.num_params match on both sides.
    model.convert_members_inplace(to_type=ptype2, categories_to_convert='ops', flatten_structure=True)
    assert model.sim._circuit_store(layout) is not first, \
        "reparameterizing to a type/num_params-preserving parameterization must still invalidate the cached store"

    # Once correctly invalidated, the (now-fresh) store must still agree with a fully independent
    # computation built from scratch at the same perturbed parameter vector.
    np.random.seed(1234)
    model.from_vector(model.to_vector() + 0.01 * np.random.randn(model.num_params))
    J = np.empty((layout.num_elements, model.num_params))
    model.sim.bulk_fill_dprobs(J, layout, None)

    model2 = model.copy()
    model2.sim = TorchForwardSimulator(dtype=torch.float64)
    layout2 = model2.sim.create_layout(circuits, array_types=('ep',))
    J2 = np.empty((layout2.num_elements, model2.num_params))
    model2.sim.bulk_fill_dprobs(J2, layout2, None)
    assert np.allclose(J, J2, atol=1e-12)


@pytest.mark.skipif(not TorchForwardSimulator.ENABLED, reason="PyTorch is not installed.")
@pytest.mark.parametrize("instrument_cls,seed", [(Instrument, 61), (TPInstrument, 62)])
def test_torch_plan_instrument_jacobian(instrument_cls, seed):
    """An instrument is one parameterized member whose torch_base stacks several expanded ops
    (Iz_plus, Iz_minus, ...), so those ops share one column block of the Jacobian and the plan has
    to accumulate their rank-one contributions into that block before writing it. Check that the
    plan really routes more than one op into one member's block, and that the resulting Jacobian
    matches MatrixForwardSimulator's element-wise (the consistency Testers above only check
    colinearity across simulators)."""
    import torch
    model = _iz_instrument_model(instrument_cls, seed=seed)
    circuits = _iz_instrument_circuits()

    model.sim = TorchForwardSimulator(dtype=torch.float64)
    layout = model.sim.create_layout(circuits, array_types=('ep',))
    store = model.sim._circuit_store(layout)
    plan = store.eval_plan
    iz = L('Iz', 0)
    assert len(plan.instrument_expansions[iz]) == 2
    ops_in_plan = {op for g in plan.groups for op in g.positions}
    assert set(plan.instrument_expansions[iz]) <= ops_in_plan, \
        "both instrument members must appear as gate positions in the plan"

    ref_P, ref_J = _dprobs_in_canonical_order(model, circuits, MatrixForwardSimulator())
    P, J = _dprobs_in_canonical_order(model, circuits, TorchForwardSimulator(dtype=torch.float64))
    assert np.allclose(P, ref_P, atol=1e-12)
    assert np.allclose(J, ref_J, atol=1e-9)


@pytest.mark.skipif(not TorchForwardSimulator.ENABLED, reason="PyTorch is not installed.")
def test_torch_plan_scattered_output_rows_jacobian():
    """When a dataset-built layout observes a circuit's outcomes in a different order than
    povm.keys(), or only a subset of them, the plan's dense (circuit, effect) rows no longer line
    up with the layout's element indices and every write goes through the gather-and-scatter
    fallback rather than the contiguous slice. test_torch_dataset_ordered_layout covers that
    path for probabilities; this covers it for the Jacobian (and the probabilities produced
    alongside it)."""
    import torch
    model = smq1Q_XYI.target_model()
    model.convert_members_inplace(to_type='full TP')
    model = model.depolarize(op_noise=0.05, spam_noise=0.025)

    c1 = Circuit([L('Gxpi2', 0), L('Gxpi2', 0)], line_labels=(0,))
    c2 = Circuit([L('Gxpi2', 0), L('Gypi2', 0)], line_labels=(0,))
    c3 = Circuit([L('Gypi2', 0)], line_labels=(0,))
    ds = DataSet(outcome_labels=[('0',), ('1',)])
    ds.add_count_dict(c1, OrderedDict([(('1',), 95), (('0',), 5)]))   # reversed order
    ds.add_count_dict(c2, {('1',): 50})                                # strict subset
    ds.add_count_dict(c3, OrderedDict([(('0',), 50), (('1',), 50)]))   # povm.keys() order
    ds.done_adding_data()
    circuits = [c1, c2, c3]

    ref = model.copy()
    ref.sim = MatrixForwardSimulator()
    ref_J = ref.sim.bulk_dprobs(circuits)   # circuit -> {outcome: row of the Jacobian}
    ref_P = ref.sim.bulk_probs(circuits)

    model.sim = TorchForwardSimulator(dtype=torch.float64)
    layout = model.sim.create_layout(circuits, dataset=ds, array_types=('ep',))
    plan = model.sim._circuit_store(layout).eval_plan
    assert not any(g.contiguous_out for g in plan.groups), \
        "this layout is meant to exercise the scattered-write fallback"

    J = np.full((layout.num_elements, model.num_params), np.nan)
    P = np.full(layout.num_elements, np.nan)
    model.sim.bulk_fill_dprobs(J, layout, P)
    assert layout.num_elements == 5 and not np.isnan(J).any() and not np.isnan(P).any()

    all_idx = np.arange(layout.num_elements)
    for c in circuits:
        inds, outcomes = layout.indices_and_outcomes(c)
        for idx, outcome in zip(all_idx[inds], outcomes):
            assert abs(P[idx] - ref_P[c][outcome]) < 1e-12
            assert np.allclose(J[idx], ref_J[c][outcome], atol=1e-9)


# --------------------------------------------------------------------------------------------
# ModelMembers that share parameters (MemberColumns in pygsti/forwardsims/torchfwdsim_plan.py)
# --------------------------------------------------------------------------------------------

def _noisy_embedded_1q_tp(state_space, qubit, rng, scale=0.05):
    mx = np.eye(4)
    mx[1:, :] += scale * rng.standard_normal((3, 4))
    return EmbeddedOp(state_space, [qubit], FullTPOp(mx, basis='pp'))


def _shared_layer_model():
    """A noisy 2-qubit model that has an operation for each of several whole circuit *layers*,
    built by composing gates that are operations of the model in their own right. A layer's
    parameters are therefore its gates' parameters, shared with those gates and with every other
    layer that uses them. This is how an ExplicitOpModel represents a crosstalk-free model once
    its layers have been built ahead of time.

    Returns the model and a dict of the layer labels, keyed by how each layer's parameters sit in
    the model's parameter vector.
    """
    model = smq2Q_XYICNOT.target_model('full TP').depolarize(op_noise=0.03, spam_noise=0.02)
    ss = model.state_space
    rng = np.random.default_rng(1863)
    for name, q in (('Gxpi2', 1), ('Gypi2', 1), ('Gxpi2', 0), ('Gypi2', 0)):
        model.operations[L(name, q)] = _noisy_embedded_1q_tp(ss, q, rng)
    op = model.operations

    layers = {
        # Gypi2:1 and Gxpi2:0 were allocated one after the other: shared, contiguous columns.
        'contiguous': L([L('Gxpi2', 0), L('Gypi2', 1)]),
        # Gxpi2:1 and Gypi2:0 were not: shared, scattered columns.
        'scattered': L([L('Gypi2', 0), L('Gxpi2', 1)]),
        # One gate of the model and one that belongs to this layer alone.
        'partly private': L([L('Gxpi2', 0), L('Gprivate', 1)]),
    }
    op[layers['contiguous']] = ComposedOp([op[L('Gxpi2', 0)], op[L('Gypi2', 1)]])
    op[layers['scattered']] = ComposedOp([op[L('Gypi2', 0)], op[L('Gxpi2', 1)]])
    op[layers['partly private']] = ComposedOp([op[L('Gxpi2', 0)], _noisy_embedded_1q_tp(ss, 1, rng)])
    model._clean_paramvec()
    return model, layers


def _shared_layer_circuits(layers):
    cnot = L('Gcnot', (0, 1))
    ll = (0, 1)
    return [
        Circuit([layers['contiguous'], cnot, L('Gxpi2', 0)], line_labels=ll),
        Circuit([L('Gypi2', 1), layers['contiguous'], layers['contiguous']], line_labels=ll),
        Circuit([layers['scattered'], cnot, layers['contiguous']], line_labels=ll),
        Circuit([layers['partly private'], L('Gxpi2', 1), cnot, layers['scattered']], line_labels=ll),
        Circuit([L('Gxpi2', 1), cnot], line_labels=ll),
        Circuit([layers['partly private']], line_labels=ll),
        Circuit([], line_labels=ll),
    ]


class SharedParameterLayersForwardSimConsistencyTester(ForwardSimConsistencyTester):
    """End-to-end check that TorchForwardSimulator agrees with the other forward simulators on a
    model whose operations share parameters: whole-layer operations composed from the model's
    own gates."""

    PROBS_TOL = 1e-12
    JACS_TOL = 1e-9

    def build_helper(self):
        model, layers = _shared_layer_model()
        return ForwardSimTestHelper(model, self.standard_sims(), _shared_layer_circuits(layers))


@pytest.mark.skipif(not TorchForwardSimulator.ENABLED, reason="PyTorch is not installed.")
def test_torch_member_columns():
    """member_columns turns each member's model-parameter indices into where its Jacobian block
    goes: a slice for a contiguous increasing run, an index Tensor otherwise, and a flag for
    columns that more than one member writes."""
    import torch
    from pygsti.forwardsims.torchfwdsim_plan import member_columns

    cols = member_columns([np.arange(0, 3), np.array([], dtype=int), np.arange(3, 7),
                           np.array([3, 4, 9, 10]), np.array([8, 7])], 11, 'cpu')
    assert [c.num for c in cols] == [3, 0, 4, 4, 2]
    assert cols[0].index == slice(0, 3) and not cols[0].shared
    assert cols[1].index == slice(0, 0) and not cols[1].shared
    assert cols[2].index == slice(3, 7) and cols[2].shared          # 3 and 4 are also in cols[3]
    assert torch.equal(cols[3].index, torch.tensor([3, 4, 9, 10])) and cols[3].shared
    assert torch.equal(cols[4].index, torch.tensor([8, 7])) and not cols[4].shared   # not increasing

    # A repeat inside one member has to be accumulated just like a repeat between members.
    assert member_columns([np.array([2, 2, 3])], 4, 'cpu')[0].shared

    with pytest.raises(ValueError):
        member_columns([np.arange(2, 5)], 4, 'cpu')


@pytest.mark.skipif(not TorchForwardSimulator.ENABLED, reason="PyTorch is not installed.")
def test_torch_layers_sharing_gate_parameters():
    """A model can hold an operation per circuit layer whose parameters are those of the gates the
    layer is composed of. The Jacobian column of a gate parameter then collects a contribution
    from the gate's own operation and from every layer built on it."""
    import torch
    from pygsti.forwardsims.torchfwdsim_plan import MemberColumns
    model, layers = _shared_layer_model()
    circuits = _shared_layer_circuits(layers)

    # The layers do share: the model has fewer parameters than its members have between them,
    # and each kind of column layout that the plan distinguishes is present.
    member_sizes = sum(obj.num_params for _, obj in model._iter_parameterized_objs())
    assert member_sizes > model.num_params

    model.sim = TorchForwardSimulator(dtype=torch.float64)
    layout = model.sim.create_layout(circuits, array_types=('ep',))
    store = model.sim._circuit_store(layout)
    store.get_free_params(model, torch.float64, store.device)
    assert store.params_dim == model.num_params
    columns = {lbl: col for (lbl, _, _), col in zip(store.param_metadata, store.param_columns)}
    assert all(isinstance(c, MemberColumns) for c in columns.values())
    assert isinstance(columns[layers['contiguous']].index, slice) and columns[layers['contiguous']].shared
    assert not isinstance(columns[layers['scattered']].index, slice) and columns[layers['scattered']].shared
    assert not isinstance(columns[layers['partly private']].index, slice)
    assert columns[L('Gxpi2', 0)].shared and columns[L('Gypi2', 0)].shared
    assert isinstance(columns[L('Gcnot', (0, 1))].index, slice) and not columns[L('Gcnot', (0, 1))].shared

    ref_P, ref_J = _dprobs_in_canonical_order(model, circuits, MatrixForwardSimulator())
    P, J = _dprobs_in_canonical_order(model, circuits, TorchForwardSimulator(dtype=torch.float64))
    assert np.allclose(P, ref_P, atol=1e-12)
    assert np.allclose(J, ref_J, atol=1e-9)

    # Replacing each layer by its gates, one after another, is the same circuit with the same
    # parameters, so it has the same Jacobian -- but none of it now arrives through a layer.
    gates_of = {layers['contiguous']: [L('Gxpi2', 0), L('Gypi2', 1)],
                layers['scattered']: [L('Gypi2', 0), L('Gxpi2', 1)]}
    uses_private = [any(lbl == layers['partly private'] for lbl in c) for c in circuits]
    unrolled = [Circuit([g for lbl in c for g in gates_of.get(lbl, [lbl])], line_labels=(0, 1))
                for c, skip in zip(circuits, uses_private) if not skip]
    keep = np.repeat(~np.array(uses_private), 4)     # 4 outcomes per circuit
    P2, J2 = _dprobs_in_canonical_order(model, unrolled, TorchForwardSimulator(dtype=torch.float64))
    assert np.allclose(P2, P[keep], atol=1e-12)
    assert np.allclose(J2, J[keep], atol=1e-12)


@pytest.mark.skipif(not TorchForwardSimulator.ENABLED, reason="PyTorch is not installed.")
def test_torch_shared_parameters_scattered_output_rows():
    """Shared columns have to be accumulated into even when a dataset-built layout scatters the
    plan's rows (see test_torch_plan_scattered_output_rows_jacobian)."""
    import torch
    model, layers = _shared_layer_model()
    circuits = _shared_layer_circuits(layers)[:4]
    orders = [
        [('11',), ('10',), ('01',), ('00',)],     # reversed
        [('01',), ('10',)],                       # strict subset
        [('00',), ('01',), ('10',), ('11',)],     # povm.keys() order
        [('10',), ('00',), ('11',)],              # subset, shuffled
    ]
    ds = DataSet(outcome_labels=[('00',), ('01',), ('10',), ('11',)])
    for c, outcomes in zip(circuits, orders):
        ds.add_count_dict(c, OrderedDict((o, 10 + i) for i, o in enumerate(outcomes)))
    ds.done_adding_data()

    ref = model.copy()
    ref.sim = MatrixForwardSimulator()
    ref_J = ref.sim.bulk_dprobs(circuits)
    ref_P = ref.sim.bulk_probs(circuits)

    model.sim = TorchForwardSimulator(dtype=torch.float64)
    layout = model.sim.create_layout(circuits, dataset=ds, array_types=('ep',))
    plan = model.sim._circuit_store(layout).eval_plan
    assert not any(g.contiguous_out for g in plan.groups), \
        "this layout is meant to exercise the scattered-write fallback"

    J = np.full((layout.num_elements, model.num_params), np.nan)
    P = np.full(layout.num_elements, np.nan)
    model.sim.bulk_fill_dprobs(J, layout, P)
    assert layout.num_elements == 13 and not np.isnan(J).any() and not np.isnan(P).any()

    all_idx = np.arange(layout.num_elements)
    for c in circuits:
        inds, outcomes = layout.indices_and_outcomes(c)
        for idx, outcome in zip(all_idx[inds], outcomes):
            assert abs(P[idx] - ref_P[c][outcome]) < 1e-12
            assert np.allclose(J[idx], ref_J[c][outcome], atol=1e-9)


@pytest.mark.skipif(not TorchForwardSimulator.ENABLED, reason="PyTorch is not installed.")
def test_torch_unshared_member_with_scattered_parameters():
    """A member can own parameters that no other member uses and that are still not a contiguous
    run of the model's parameter vector: here, a ComposedOp left as the only user of a factor
    that was allocated before the model's other operations. Its block is assigned through an
    index rather than accumulated, with the plan's rows contiguous or scattered."""
    import torch
    model = smq1Q_XYI.target_model('full TP').depolarize(op_noise=0.05, spam_noise=0.02)
    rng = np.random.default_rng(7)

    def noisy():
        mx = np.eye(4)
        mx[1:, :] += 0.05 * rng.standard_normal((3, 4))
        return FullTPOp(mx, basis='pp')

    first = noisy()
    model.operations[L('Gfirst', 0)] = first
    model.operations[L('Gextra', 0)] = noisy()
    model.operations[L('Gcomposite', 0)] = ComposedOp([first, noisy()])
    model._clean_paramvec()
    del model.operations[L('Gfirst', 0)]
    model._clean_paramvec()

    c1 = Circuit([L('Gcomposite', 0), L('Gxpi2', 0)], line_labels=(0,))
    c2 = Circuit([L('Gextra', 0), L('Gcomposite', 0), L('Gcomposite', 0)], line_labels=(0,))
    c3 = Circuit([L('Gypi2', 0), L('Gextra', 0)], line_labels=(0,))
    circuits = [c1, c2, c3]

    model.sim = TorchForwardSimulator(dtype=torch.float64)
    store = model.sim._circuit_store(model.sim.create_layout(circuits, array_types=('ep',)))
    store.get_free_params(model, torch.float64, store.device)
    columns = {lbl: col for (lbl, _, _), col in zip(store.param_metadata, store.param_columns)}
    composite = columns[L('Gcomposite', 0)]
    assert composite.num == 24 and not composite.shared and not isinstance(composite.index, slice)

    ref_P, ref_J = _dprobs_in_canonical_order(model, circuits, MatrixForwardSimulator())
    P, J = _dprobs_in_canonical_order(model, circuits, TorchForwardSimulator(dtype=torch.float64))
    assert np.allclose(P, ref_P, atol=1e-12)
    assert np.allclose(J, ref_J, atol=1e-9)

    # ... and with a dataset-built layout that scatters the plan's rows as well.
    ds = DataSet(outcome_labels=[('0',), ('1',)])
    ds.add_count_dict(c1, OrderedDict([(('1',), 95), (('0',), 5)]))
    ds.add_count_dict(c2, {('1',): 50})
    ds.add_count_dict(c3, OrderedDict([(('0',), 50), (('1',), 50)]))
    ds.done_adding_data()
    ref = model.copy()
    ref.sim = MatrixForwardSimulator()
    ref_J = ref.sim.bulk_dprobs(circuits)
    layout = model.sim.create_layout(circuits, dataset=ds, array_types=('ep',))
    assert not any(g.contiguous_out for g in model.sim._circuit_store(layout).eval_plan.groups)
    J = np.full((layout.num_elements, model.num_params), np.nan)
    model.sim.bulk_fill_dprobs(J, layout, None)
    assert not np.isnan(J).any()
    all_idx = np.arange(layout.num_elements)
    for c in circuits:
        inds, outcomes = layout.indices_and_outcomes(c)
        for idx, outcome in zip(all_idx[inds], outcomes):
            assert np.allclose(J[idx], ref_J[c][outcome], atol=1e-9)


@pytest.mark.skipif(not TorchForwardSimulator.ENABLED, reason="PyTorch is not installed.")
def test_torch_shared_spam_parameters():
    """State preps that share an error map share its parameters, as do a POVM and a gate that is
    the POVM's error map. With two preps in one plan group, each prep's block covers only its own
    circuits' rows, so the two have to be added into their common columns."""
    import torch
    from pygsti.modelmembers.states import ComposedState, ComputationalBasisState
    from pygsti.tools.edesigntools import perturb_errorgen_rates

    model = perturb_errorgen_rates(smq1Q_XYI.target_model('CPTPLND'), scale=0.02, seed=3)
    num_params = model.num_params
    one = ComputationalBasisState([1], 'pp', model.evotype, model.state_space)
    model.preps['rho1'] = ComposedState(one, model.preps['rho0'].error_map)
    model.operations[L('Gspam', 0)] = model.povms['Mdefault'].error_map
    model._clean_paramvec()
    assert model.num_params == num_params, "the new members were meant to add no parameters"

    circuits = [
        Circuit([L('rho0'), L('Gxpi2', 0), L('Gspam', 0)], line_labels=(0,)),
        Circuit([L('rho1'), L('Gspam', 0), L('Gypi2', 0), L('Gspam', 0)], line_labels=(0,)),
        Circuit([L('rho1')], line_labels=(0,)),
        Circuit([L('rho0'), L('Gypi2', 0)], line_labels=(0,)),
    ]
    ref_P, ref_J = _dprobs_in_canonical_order(model, circuits, MatrixForwardSimulator())
    P, J = _dprobs_in_canonical_order(model, circuits, TorchForwardSimulator(dtype=torch.float64))
    assert np.allclose(P, ref_P, atol=1e-12)
    assert np.allclose(J, ref_J, atol=1e-9)


@pytest.mark.skipif(not TorchForwardSimulator.ENABLED, reason="PyTorch is not installed.")
def test_torch_gst_fit_with_shared_parameters():
    """A GST fit drives the simulator through the objective function and the optimizer rather
    than through bulk_fill_dprobs directly. Here the model has an operation that is two of its
    gates composed, sharing their parameters, and a third of the circuits use it. The fit should
    reproduce noise-free data, and stop where a fit with MapForwardSimulator stops."""
    xy = L('Gxy', 0)

    def with_composite(model):
        ops = model.operations
        ops[xy] = ComposedOp([ops[L('Gxpi2', 0)], ops[L('Gypi2', 0)]])
        model._clean_paramvec()
        return model

    def fold(circuit):
        """`circuit` with each Gxpi2-then-Gypi2 pair of layers replaced by the composite."""
        layers, out = list(circuit), []
        while layers:
            if layers[:2] == [L('Gxpi2', 0), L('Gypi2', 0)]:
                out.append(xy)
                layers = layers[2:]
            else:
                out.append(layers.pop(0))
        return Circuit(out, line_labels=circuit.line_labels)

    target = with_composite(smq1Q_XYI.target_model('full TP'))
    datagen = with_composite(smq1Q_XYI.target_model('full TP').depolarize(op_noise=0.05, spam_noise=0.025))
    assert datagen.num_params == 43, "the composite was meant to add no parameters"

    standard = smq1Q_XYI.create_gst_experiment_design(max_max_length=8).all_circuits_needing_data
    circuits = list(dict.fromkeys(list(standard) + [fold(c) for c in standard]))
    assert sum(xy in c for c in circuits) > 100
    ds = simulate_data(datagen, circuits, 20000, sample_error='none')
    design = gst.GateSetTomographyDesign(smq1Q_XYI.processor_spec(), [circuits])

    assert two_delta_logl(target, ds) > 1e6     # the fit starts far from the data

    final = {}
    for sim in (TorchForwardSimulator, MapForwardSimulator):
        proto = gst.GateSetTomography(target.copy(), gaugeopt_suite=None, name="testGST", verbosity=0)
        results = proto.run(ProtocolData(design, ds), simulator=sim)
        fit = results.estimates["testGST"].models['final iteration estimate']
        assert isinstance(fit.sim, sim)
        final[sim] = two_delta_logl(fit, ds)
    assert final[TorchForwardSimulator] <= 0.5, final   # should be near 0 for perfect data
    assert abs(final[TorchForwardSimulator] - final[MapForwardSimulator]) <= 0.05, final


# --------------------------------------------------------------------------------------------
# Models with a parameter interposer
# --------------------------------------------------------------------------------------------

def _fogi_model_and_circuits():
    """A noisy 1-qubit model after a FOGI reparameterization, which puts a LinearInterposer
    between the model's parameters and its operations' parameters (there are fewer of the
    former), together with some circuits."""
    from pygsti.baseobjs import Basis
    from pygsti.baseobjs.errorgenbasis import CompleteElementaryErrorgenBasis

    model = smq1Q_XYI.target_model('GLND')
    gauge_basis = CompleteElementaryErrorgenBasis(
        Basis.cast('pp', 4), model.state_space, elementary_errorgen_types='HSCA')
    model.setup_fogi(gauge_basis, None, None, reparameterize=True,
                     dependent_fogi_action='drop', include_spam=True)
    v = model.to_vector()
    model.from_vector(v + 0.02 * np.random.default_rng(1).standard_normal(v.size))
    circuits = ForwardSimConsistencyTester.standard_lsgst_circuits(model, max_lengths=(2,))
    return model, circuits


class ParameterInterposerForwardSimConsistencyTester(ForwardSimConsistencyTester):
    """End-to-end check that TorchForwardSimulator agrees with the other forward simulators on a
    model with a parameter interposer."""

    pytestmark = xfail_map_layout_with_interposer

    PROBS_TOL = 1e-12
    JACS_TOL = 1e-9

    def build_helper(self):
        model, circuits = _fogi_model_and_circuits()
        return ForwardSimTestHelper(model, self.standard_sims(), circuits)


@pytest.mark.skipif(not TorchForwardSimulator.ENABLED, reason="PyTorch is not installed.")
def test_torch_parameter_interposer_jacobian():
    """The model's members are parameterized by operation parameters. When an interposer makes
    those a function of the model's parameters, the Jacobian has to be carried through it, and
    comes out with one column per *model* parameter."""
    import torch
    model, circuits = _fogi_model_and_circuits()
    interposer = model.param_interposer
    assert interposer is not None and interposer.num_op_params > model.num_params

    ref_P, ref_J = _dprobs_in_canonical_order(model, circuits, MatrixForwardSimulator())
    P, J = _dprobs_in_canonical_order(model, circuits, TorchForwardSimulator(dtype=torch.float64))
    assert J.shape == (len(P), model.num_params)
    assert np.allclose(P, ref_P, atol=1e-12)
    assert np.allclose(J, ref_J, atol=1e-9)
