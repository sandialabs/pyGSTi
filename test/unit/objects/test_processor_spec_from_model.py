"""
`ExplicitOpModel.create_processor_spec` carries the model's state preparations and POVMs into
the processor specification, as ideal (pure / projective) specifiers.
"""
import json

import numpy as np
import pytest

from pygsti.baseobjs import Label
from pygsti.circuits import Circuit
from pygsti.io import write_empty_protocol_data
from pygsti.modelmembers.instruments import Instrument
from pygsti.modelmembers.povms import create_from_dmvecs, create_from_pure_vectors
from pygsti.modelpacks import smq1Q_XY, smq2Q_XYI1, smq2Q_XYI2, smq2Q_XYICNOT
from pygsti.models import modelconstruction as mc
from pygsti.processors import QubitProcessorSpec, QuditProcessorSpec
from pygsti.protocols import GateSetTomographyDesign
from pygsti.tools import change_basis, vec_to_stdmx

from ..util import BaseCase, with_temp_path


def _round_trip(pspec):
    return type(pspec).from_nice_serialization(json.loads(json.dumps(pspec.to_nice_serialization())))


class SpamInProcessorSpecTester(BaseCase):

    def test_modelpack_specs_are_unchanged(self):
        """Standard modelpacks keep default SPAM names and empty non-standard SPAM dicts."""
        for mp in (smq1Q_XY, smq2Q_XYICNOT):
            pspec = mp.processor_spec()
            self.assertEqual(tuple(pspec.prep_names), ('rho0',))
            self.assertEqual(tuple(pspec.povm_names), ('Mdefault',))
            self.assertEqual(pspec.nonstd_preps, {})
            self.assertEqual(pspec.nonstd_povms, {})

    def test_single_active_qubit_design_round_trip(self):
        """2Q single-active-qubit modelpacks round-trip through GST design spec serialization with matching probabilities."""
        labels = ('Qleft', 'Qright')
        for pack, active, flipped in ((smq2Q_XYI1, labels[0], '10'), (smq2Q_XYI2, labels[1], '01')):
            target = pack.target_model('static', qubit_labels=labels)
            design = pack.create_gst_experiment_design(1, qubit_labels=labels, verbosity=0)
            rebuilt = mc.create_explicit_model(_round_trip(design.processor_spec))
            for gate in ('Gxpi2', 'Gypi2'):
                with self.subTest(active=active, gate=gate):
                    circuit = Circuit([(gate, active)] * 2, line_labels=labels)
                    expected = target.probabilities(circuit)
                    actual = rebuilt.probabilities(circuit)
                    self.assertEqual(set(actual), set(expected))
                    for outcome in expected:
                        self.assertAlmostEqual(actual[outcome], expected[outcome])
                    self.assertAlmostEqual(actual[flipped], 1.0)

    def test_names_and_specifiers_are_carried(self):
        """Renamed/custom preps and projective POVMs export to the spec, serialize, and rebuild with identical probabilities."""
        tm = smq1Q_XY.target_model('static')
        tm.povms['Mfoo'] = tm.povms.pop('Mdefault')
        tm.preps['rho1'] = tm.preps['rho0'].copy()  # |0>, under a name that would otherwise mean |1>
        plus, minus = np.array([1, 1]) / np.sqrt(2), np.array([1, -1]) / np.sqrt(2)
        tm.povms['Mx'] = create_from_pure_vectors([('p', plus), ('m', minus)], 'static', tm.basis,
                                                  'default', tm.state_space)
        pspec = tm.create_processor_spec()

        self.assertEqual(tuple(pspec.prep_names), ('rho0', 'rho1'))
        self.assertEqual(tuple(pspec.povm_names), ('Mfoo', 'Mx'))
        self.assertEqual(pspec.nonstd_preps, {'rho1': 'rho0'})
        self.assertEqual(pspec.nonstd_povms['Mfoo'], 'Mz')
        mx = pspec.nonstd_povms['Mx']
        self.assertEqual(set(mx.keys()), {'p', 'm'})
        self.assertArraysAlmostEqual(np.outer(mx['p'][0], mx['p'][0].conj()), np.outer(plus, plus))
        self.assertArraysAlmostEqual(np.outer(mx['m'][0], mx['m'][0].conj()), np.outer(minus, minus))

        # The spec rebuilds a model with the same probabilities, through serialization too.
        rebuilt = mc.create_explicit_model(_round_trip(pspec), ideal_spam_type='full')
        for rho in ('rho0', 'rho1'):
            for layers in ([('Gxpi2', 0), ('Mfoo',)], [('Gypi2', 0), ('Mx',)]):
                c = Circuit([(rho,)] + layers, line_labels=(0,))
                expected, actual = tm.probabilities(c), rebuilt.probabilities(c)
                self.assertEqual(set(expected.keys()), set(actual.keys()))
                for k in expected:
                    self.assertAlmostEqual(expected[k], actual[k])

    def test_statevec_computational_spam(self):
        """Statevec models export renamed computational-basis preps and POVMs without losing their specifiers."""
        pspec = QubitProcessorSpec(2, ['Gxpi2'], geometry='line', nonstd_preps={'rho0': 'rho2'},
                                   povm_names=['Mread'], nonstd_povms={'Mread': 'Mz'})
        for evotype in ('statevec', 'statevec_slow'):
            with self.subTest(evotype=evotype):
                mdl = mc.create_explicit_model(pspec, evotype=evotype)
                spec = _round_trip(mdl.create_processor_spec())
                self.assertEqual(spec.prep_specifier('rho0'), 'rho2')
                self.assertEqual(spec.povm_specifier('Mread'), 'Mz')
                rebuilt = mc.create_explicit_model(spec, evotype=evotype)
                self.assertArraysAlmostEqual(rebuilt.preps['rho0'].to_dense(), mdl.preps['rho0'].to_dense())

    def test_stabilizer_computational_preps(self):
        """Compiled stabilizer models export computational-basis preps from stored bits without forming dense states."""
        pytest.importorskip('pygsti.evotypes.stabilizer')
        pspec = QubitProcessorSpec(1, ['Gxpi2'], prep_names=['rho0', 'rho2'], nonstd_preps={'rho2': 'rho1'})
        model = mc.create_explicit_model(pspec, evotype='stabilizer', ideal_gate_type='static clifford')
        exported = _round_trip(model.create_processor_spec())
        self.assertEqual(tuple(exported.prep_names), ('rho0', 'rho2'))
        self.assertEqual(exported.nonstd_preps, {'rho2': 'rho1'})

    def test_small_rotations_survive_round_trip(self):
        """Small-angle pure preps and rotated POVMs aren't snapped to computational basis states during export."""
        theta = 8e-4
        c, s = np.cos(theta), np.sin(theta)
        state = np.array([c, s])
        povm = {'0': state, '1': np.array([-s, c])}
        circuit = Circuit([('Gypi2', 0)], line_labels=(0,))
        for kwargs in (dict(nonstd_preps={'rho0': state}), dict(nonstd_povms={'Mdefault': povm})):
            with self.subTest(member=next(iter(kwargs))):
                mdl = mc.create_explicit_model(QubitProcessorSpec(1, ['Gypi2'], **kwargs), ideal_spam_type='full')
                rebuilt = mc.create_explicit_model(_round_trip(mdl.create_processor_spec()), ideal_spam_type='full')
                self.assertAlmostEqual(rebuilt.probabilities(circuit)['0'], mdl.probabilities(circuit)['0'], places=12)

    def test_computational_prep_indices(self):
        """Flat-index ('rho10') and digit-string ('rho_10') computational prep names round-trip on qubits and qudits."""
        qubit = QubitProcessorSpec(1, ['Gxpi2'], prep_names=['rho0', 'rho_1'],
                                   nonstd_preps={'rho0': 'rho1', 'rho_1': 'rho1'})
        qudit = QuditProcessorSpec([0], [11], [], prep_names=['rho_10'], nonstd_preps={'rho_10': 'rho10'},
                                   povm_names=[])
        for pspec, kwargs in ((qubit, dict(ideal_spam_type='tensor product static')),
                              (qudit, dict(basis='gm', ideal_spam_type='full'))):
            with self.subTest(dim=pspec.qudit_udims):
                mdl = mc.create_explicit_model(pspec, **kwargs)
                spec = _round_trip(mdl.create_processor_spec())
                rebuilt = mc.create_explicit_model(spec, **kwargs)
                for name in pspec.prep_names:
                    self.assertArraysAlmostEqual(mdl.preps[name].to_dense(), rebuilt.preps[name].to_dense())

    def test_zero_povm_effect_raises_at_export(self):
        """Exporting a POVM with an identically zero effect raises ValueError because specs require nonzero components."""
        mdl = smq1Q_XY.target_model('full')
        effects = {k: effect.to_dense() for k, effect in mdl.povms['Mdefault'].items()}
        effects['erasure'] = np.zeros_like(effects['0'])
        mdl.povms['Mdefault'] = create_from_dmvecs(effects, 'full', mdl.basis, state_space=mdl.state_space)
        with self.assertRaisesRegex(ValueError, "POVM 'Mdefault' has a zero effect 'erasure'"):
            mdl.create_processor_spec()

    def test_non_ideal_spam_raises(self):
        """Depolarized (non-projective) POVMs and mixed preps raise ValueError at export, mirroring non-unitary gates."""
        tm = smq1Q_XY.target_model('full')
        tm.povms['Mdefault'].depolarize(0.1)
        with self.assertRaisesRegex(ValueError, "not projective"):
            tm.create_processor_spec()

        tm = smq1Q_XY.target_model('full')
        tm.preps['rho0'].depolarize(0.1)
        with self.assertRaisesRegex(ValueError, "not a pure state"):
            tm.create_processor_spec()

    def test_model_without_spam_gives_spec_without_spam(self):
        """A model with no preps or POVMs exports empty prep_names and povm_names instead of injecting defaults."""
        tm = smq1Q_XY.target_model('static')
        tm.preps.clear()
        tm.povms.clear()
        pspec = tm.create_processor_spec()
        self.assertEqual(tuple(pspec.prep_names), ())
        self.assertEqual(tuple(pspec.povm_names), ())

    @with_temp_path
    def test_empty_protocol_data_header_with_string_povm_specifier(self, pth):
        """A renamed computational POVM ('Mz' string specifier) still writes standard bitstring columns in empty datasets."""
        tm = smq1Q_XY.target_model('static')
        tm.povms['Mfoo'] = tm.povms.pop('Mdefault')
        pspec = tm.create_processor_spec()
        self.assertEqual(pspec.nonstd_povms, {'Mfoo': 'Mz'})
        edesign = GateSetTomographyDesign(pspec, [[Circuit([('Gxpi2', 0)], line_labels=(0,))]])
        write_empty_protocol_data(pth, edesign, sparse=False)
        with open(pth + '/data/dataset.txt') as f:
            header = [line for line in f if line.startswith('## Columns')][0]
        self.assertEqual(header.strip(), '## Columns = 0 count, 1 count')


class DictPovmSpecifierTester(BaseCase):

    def test_multi_component_effects(self):
        """A dict POVM specifier with multi-vector (rank-2) effects builds the corresponding summed projectors."""
        e = np.identity(4)
        pspec = QubitProcessorSpec(2, ['Gxpi2'], geometry='line', povm_names=['Mpar'],
                                   nonstd_povms={'Mpar': {'even': [e[0], e[3]], 'odd': [e[1], e[2]]}})
        mdl = mc.create_explicit_model(pspec, ideal_spam_type='full')
        povm = mdl.povms['Mpar']
        self.assertEqual(list(povm.keys()), ['even', 'odd'])
        self.assertArraysAlmostEqual(vec_to_stdmx(povm['even'].to_dense(), mdl.basis), np.diag([1, 0, 0, 1]))
        self.assertArraysAlmostEqual(vec_to_stdmx(povm['odd'].to_dense(), mdl.basis), np.diag([0, 1, 1, 0]))


class InstrumentsInProcessorSpecTester(BaseCase):

    @staticmethod
    def _round_trip_model(pspec):
        mdl = mc.create_explicit_model(pspec)
        rebuilt = mc.create_explicit_model(_round_trip(mdl.create_processor_spec()))
        return mdl, rebuilt

    def assertSameInstruments(self, mdl, rebuilt):
        self.assertEqual(list(mdl.instruments.keys()), list(rebuilt.instruments.keys()))
        for name, inst in mdl.instruments.items():
            self.assertEqual(list(inst.keys()), list(rebuilt.instruments[name].keys()))
            for k, member in inst.items():
                self.assertArraysAlmostEqual(member.to_dense(), rebuilt.instruments[name][k].to_dense())

    def test_computational_instrument(self):
        """Standard 'Iz' exports with an empty nonstd_instruments dict, while a renamed copy exports as 'Iz'."""
        mdl, rebuilt = self._round_trip_model(QubitProcessorSpec(1, ['Gxpi2'], instrument_names=['Iz']))
        self.assertEqual(mdl.create_processor_spec().nonstd_instruments, {})
        self.assertSameInstruments(mdl, rebuilt)

        mdl.instruments['Imeas'] = mdl.instruments.pop('Iz')
        self.assertEqual(mdl.create_processor_spec().nonstd_instruments, {Label('Imeas'): 'Iz'})

    def test_measure_and_prepare_instruments(self):
        """Measure-and-prepare instruments (reset, Z/X parity, parity-reset) round-trip through export and serialization."""
        p, m = np.array([1, 1]) / np.sqrt(2), np.array([1, -1]) / np.sqrt(2)
        pp, mm, pm, mp = np.kron(p, p), np.kron(m, m), np.kron(p, m), np.kron(m, p)
        cases = [
            # measure, then reset to |0> (one term per member)
            (1, 'Ireset', {'p0': [('0', '0')], 'p1': [('1', '0')]}),
            # Z-parity: two terms per member
            (2, 'Iparity', {'even': [('00', '00'), ('11', '11')], 'odd': [('01', '01'), ('10', '10')]}),
            # X-parity: as above in a rotated basis, where the terms' weights are degenerate
            (2, 'Ixparity', {'even': [(pp, pp), (mm, mm)], 'odd': [(pm, pm), (mp, mp)]}),
            # Z-parity, then reset: a member's terms share an output, so their input states are only
            # determined up to a change of basis within their span
            (2, 'Iparityreset', {'even': [('00', '00'), ('11', '00')], 'odd': [('01', '01'), ('10', '01')]}),
        ]
        for nq, name, spec in cases:
            pspec = QubitProcessorSpec(nq, ['Gxpi2'], geometry='line', instrument_names=[name],
                                       nonstd_instruments={name: spec})
            self.assertSameInstruments(*self._round_trip_model(pspec))

    def test_prefixed_measure_and_reset_pair(self):
        """A ('E1', 'rho0') instrument pair detects |1> and prepares |0> (and annihilates |0>), directly and after JSON round-trip."""
        for member_spec in (('E1', 'rho0'), [('E1', 'rho0')]):
            with self.subTest(spec=member_spec):
                pspec = QubitProcessorSpec(1, ['Gxpi2'], instrument_names=['Ireset'],
                                           nonstd_instruments={'Ireset': {'one': member_spec}})
                for spec in (pspec, _round_trip(pspec)):
                    mdl = mc.create_explicit_model(spec)
                    member = mdl.instruments['Ireset']['one'].to_dense()
                    zero, one = (mdl.povms['Mdefault'][k].to_dense().ravel() for k in ('0', '1'))
                    self.assertArraysAlmostEqual(member @ one, zero)
                    self.assertArraysAlmostEqual(member @ zero, np.zeros_like(zero))

    def test_exported_reset_pair_has_measured_state_first(self):
        """Exporting an independently constructed reset superoperator puts the measured state first and prepared state second."""
        mdl = mc.create_explicit_model(QubitProcessorSpec(1, ['Gxpi2']))
        zero, one = (mdl.povms['Mdefault'][k].to_dense().ravel() for k in ('0', '1'))
        mdl.instruments['Ireset'] = Instrument({'zero': np.outer(zero, zero), 'one': np.outer(zero, one)})
        pairs = mdl.create_processor_spec().instrument_specifier('Ireset')
        (measured, prepared), = pairs['one']
        self.assertArraysAlmostEqual(np.outer(measured, measured.conj()), np.diag([0, 1]))
        self.assertArraysAlmostEqual(np.outer(prepared, prepared.conj()), np.diag([1, 0]))

    def test_unread_y_measurement_preserves_y_eigenstates(self):
        """Constructing a complex-ket Y-basis instrument conjugates the effect vector so Y eigenstates are preserved, not flipped."""
        y_plus = np.array([1, 1j]) / np.sqrt(2)
        y_minus = y_plus.conj()
        spec = {'unread': [(y_plus, y_plus), (y_minus, y_minus)]}
        pspec = QubitProcessorSpec(1, [], prep_names=(), povm_names=(), instrument_names=['Iy'],
                                   nonstd_instruments={'Iy': spec})
        member = mc.create_explicit_model(pspec, basis='std').instruments['Iy']['unread'].to_dense()
        for state in (y_plus, y_minus):
            projector = np.outer(state, state.conj()).ravel()
            self.assertArraysAlmostEqual(member @ projector, projector)

    def test_empty_instrument_raises_at_export(self):
        """Exporting an instrument with zero members raises ValueError because it is not trace preserving."""
        mdl = mc.create_explicit_model(QubitProcessorSpec(1, ['Gxpi2']))
        mdl.instruments['Iempty'] = Instrument({}, evotype=mdl.evotype, state_space=mdl.state_space)
        with self.assertRaisesRegex(ValueError, "Instrument 'Iempty'.*not trace preserving"):
            mdl.create_processor_spec()

    def test_zero_instrument_member_raises_at_export(self):
        """Exporting an instrument with an identically zero member raises ValueError."""
        mdl = mc.create_explicit_model(QubitProcessorSpec(1, ['Gxpi2'], instrument_names=['Iz']))
        members = {k: member.to_dense() for k, member in mdl.instruments['Iz'].items()}
        members['erasure'] = np.zeros_like(members['0'])
        mdl.instruments['Iz'] = Instrument(members)
        with self.assertRaisesRegex(ValueError, "Instrument 'Iz' member 'erasure' has a zero effect"):
            mdl.create_processor_spec()

    def test_non_ideal_instruments_raise(self):
        """Lossy (non-TP) instruments and coherent rank-2 projective (Lueders) instruments raise ValueError at export."""
        mdl = mc.create_explicit_model(QubitProcessorSpec(1, ['Gxpi2'], instrument_names=['Iz']))
        lossy = Instrument({k: 0.9 * v.to_dense() for k, v in mdl.instruments['Iz'].items()})
        mdl.instruments['Iz'] = lossy
        with self.assertRaisesRegex(ValueError, "not trace preserving"):
            mdl.create_processor_spec()

        # A coherent (Lueders) measurement of a rank-2 projector isn't measure-and-prepare.
        P = np.diag([1, 0, 0, 1.]); Q = np.identity(4) - P
        mdl = mc.create_explicit_model(QubitProcessorSpec(2, ['Gxpi2'], geometry='line'))
        mdl.instruments['Icoh'] = Instrument({
            'even': change_basis(np.kron(P, P), 'std', mdl.basis),
            'odd': change_basis(np.kron(Q, Q), 'std', mdl.basis)})
        with self.assertRaisesRegex(ValueError, "not a sum of measure-and-prepare terms"):
            mdl.create_processor_spec()


class InstrumentSpecSerializationTester(BaseCase):

    def test_single_term_members(self):
        """Single-term (effect, prep) instrument members survive JSON serialization as pair lists rather than dense ops."""
        spec = {'p0': [('0', '0')], 'p1': [('1', '0')]}
        pspec = QubitProcessorSpec(1, ['Gxpi2'], instrument_names=['Ireset'], nonstd_instruments={'Ireset': spec})
        loaded = _round_trip(pspec)
        self.assertEqual(loaded.instrument_specifier('Ireset'), spec)
