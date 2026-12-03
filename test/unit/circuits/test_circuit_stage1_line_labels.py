"""Unit tests for Phase 1 Stage 1: POVM_TARGET_DEFER, @(*), Mdefault:*, string-only
line_labels/targets/occurrence, written POVM rules, '+' on trailing POVMs, and @(*) operations.
"""
import warnings
import pytest

from pygsti.baseobjs import Label
from pygsti.circuits import Circuit, POVM_TARGET_DEFER
from pygsti.circuits.circuitparser import fastcircuitparser, slowcircuitparser
from pygsti.models import create_crosstalk_free_model, create_explicit_model_from_expressions
from pygsti.processors import QubitProcessorSpec

from ..util import BaseCase


class CircuitStage1LineLabelsTester(BaseCase):

    def test_povm_target_defer_constant_and_parser_parity(self):
        self.assertEqual(POVM_TARGET_DEFER, '*')
        for parse_fn in (fastcircuitparser.parse_circuit, slowcircuitparser.parse_circuit):
            layers, labels, occ, cmp = parse_fn("Gxpi2:0Mdefault:*", True, True)
            self.assertEqual(layers, (Label('Gxpi2', 0), Label('Mdefault', POVM_TARGET_DEFER)))
            self.assertIsNone(labels)
            self.assertIsNone(occ)
            self.assertIsNone(cmp)

            layers2, labels2, occ2, _ = parse_fn("Gxpi2:0@(*)@7", True, True)
            self.assertEqual(layers2, (Label('Gxpi2', 0),))
            self.assertEqual(labels2, (POVM_TARGET_DEFER,))
            self.assertEqual(occ2, '7')

    def test_cdot_canonical_and_asterisk_deprecated_multop(self):
        # Canonical U+22C5 multiplication emits no DeprecationWarning
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter('always')
            c_cdot = Circuit("Gxpi2:0\u22c5Gypi2:1")
        dep_warns = [x for x in w if issubclass(x.category, DeprecationWarning)]
        self.assertEqual(len(dep_warns), 0)
        self.assertEqual(c_cdot, Circuit("Gxpi2:0Gypi2:1"))

        # Deprecated '*' multiplication warns and parses identically
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter('always')
            c_star = Circuit("Gxpi2:0*Gypi2:1")
        dep_warns = [x for x in w if issubclass(x.category, DeprecationWarning)]
        self.assertGreaterEqual(len(dep_warns), 1)
        self.assertEqual(c_star, c_cdot)

        # Mdefault:* does NOT trigger the '*' multiplication deprecation warning
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter('always')
            c_m = Circuit("Gxpi2:0Mdefault:*")
        dep_warns = [x for x in w if issubclass(x.category, DeprecationWarning)]
        self.assertEqual(len(dep_warns), 0)
        self.assertEqual(c_m.line_labels, (POVM_TARGET_DEFER,))

    def test_string_only_line_labels_targets_and_occurrence(self):
        c = Circuit([('Gxpi2', 0), ('Gypi2', 2)], line_labels=(2, 0, 1), occurrence=5)
        self.assertEqual(c.line_labels, ('2', '0', '1'))
        self.assertTrue(all(isinstance(x, str) for x in c.line_labels))
        self.assertEqual(c.targets, frozenset({'0', '2'}))
        self.assertEqual(c.num_targets, 2)
        self.assertEqual(c.occurrence, '5')

        # Label-free gates have num_targets == 0
        c_free = Circuit("GxGy")
        self.assertEqual(c_free.targets, frozenset())
        self.assertEqual(c_free.num_targets, 0)
        self.assertEqual(c_free.line_labels, (POVM_TARGET_DEFER,))

        # Numerical string sorting on auto-inferred digit labels
        c_wide = Circuit([('Gx', 10), ('Gy', 2), ('Gz', 0)])
        self.assertEqual(c_wide.line_labels, ('0', '2', '10'))

    def test_defer_vs_empty_line_labels(self):
        # Empty editable circuit auto-populates (POVM_TARGET_DEFER,)
        e = Circuit([], editable=True)
        self.assertEqual(e.line_labels, (POVM_TARGET_DEFER,))

        # Explicit line_labels=() warns and is distinct from (POVM_TARGET_DEFER,)
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter('always')
            c_empty = Circuit(['Gx'], line_labels=())
        self.assertTrue(any('undefined behavior' in str(x.message).lower() for x in w))
        c_defer = Circuit(['Gx'], line_labels=(POVM_TARGET_DEFER,))
        self.assertNotEqual(c_empty, c_defer)
        self.assertNotEqual(c_empty.tup, c_defer.tup)

        # Occurrence preserves (POVM_TARGET_DEFER,) vs () distinction
        c_defer_occ = Circuit(['Gx'], occurrence=3)
        self.assertEqual(Circuit(c_defer_occ.str), c_defer_occ)
        self.assertEqual(Circuit(c_defer_occ.str).line_labels, (POVM_TARGET_DEFER,))

    def test_defer_with_labelled_gates_and_model_free_equality(self):
        c_defer = Circuit([('Gxpi2', 0), ('Gypi2', 1)], line_labels=(POVM_TARGET_DEFER,))
        c_explicit = Circuit([('Gxpi2', 0), ('Gypi2', 1)], line_labels=(0, 1))
        self.assertEqual(c_defer.line_labels, (POVM_TARGET_DEFER,))
        self.assertEqual(c_defer.targets, frozenset({'0', '1'}))
        self.assertEqual(c_defer.num_targets, 2)
        self.assertNotEqual(c_defer, c_explicit)

        # Grid rendering, editing, map_state_space_labels, delete_idling_lines do not crash or corrupt
        grid = str(c_defer)
        self.assertIn('Qubit 0', grid)
        self.assertIn('Qubit 1', grid)
        self.assertEqual(c_defer.delete_idling_lines().line_labels, (POVM_TARGET_DEFER,))
        mapped = c_defer.map_state_space_labels({0: 'Q0', 1: 'Q1'})
        self.assertEqual(mapped.line_labels, (POVM_TARGET_DEFER,))
        self.assertEqual(mapped.targets, frozenset({'Q0', 'Q1'}))

        e = c_defer.copy(editable=True)
        e.insert_layer_inplace(Label('Gxpi2', 0), 0)
        self.assertEqual(e.line_labels, (POVM_TARGET_DEFER,))

        with self.assertRaises(ValueError):
            c_defer.insert_idling_lines(None, ['2'])

    def test_exporters_reject_defer_circuits(self):
        c_defer = Circuit([('Gxpi2', 0), ('Gypi2', 1)], line_labels=(POVM_TARGET_DEFER,))
        with self.assertRaisesRegex(ValueError, "deferred line labels"):
            c_defer.convert_to_openqasm()
        with self.assertRaisesRegex(ValueError, "deferred line labels"):
            c_defer.convert_to_quil()
        with self.assertRaisesRegex(ValueError, "deferred line labels"):
            c_defer.convert_to_qiskit()
        with self.assertRaisesRegex(ValueError, "deferred line labels"):
            c_defer.convert_to_cirq(qubit_conversion={0: None, 1: None})
        with self.assertRaisesRegex(ValueError, "deferred line labels"):
            c_defer.convert_to_stim_tableau()

    def test_written_povm_overrides_and_validates_line_labels(self):
        c1 = Circuit("Gxpi2:0Mdefault:0:1")
        self.assertEqual(c1.line_labels, ('0', '1'))

        c2 = Circuit("Gxpi2:0Gxpi2:2Mdefault:0:1")
        self.assertEqual(c2.line_labels, ('0', '1'))
        self.assertEqual(c2.targets, frozenset({'0', '1', '2'}))

        c3 = Circuit("Gxpi2:0Mdefault:*")
        self.assertEqual(c3.line_labels, (POVM_TARGET_DEFER,))
        self.assertEqual(c3.targets, frozenset({'0'}))

        # Stated line_labels disagreeing with written POVM targets is rejected
        with self.assertRaises(ValueError):
            Circuit("Mdefault:0:1", line_labels=(0, 1, 2))
        with self.assertRaises(ValueError):
            Circuit("Mdefault:0:1@(1,0)")
        with self.assertRaises(ValueError):
            Circuit("Gxpi2:0Mdefault:*@(0,1)")

        # Agreeing explicit line_labels succeeds
        c4 = Circuit("Mdefault:0:1", line_labels=(0, 1))
        self.assertEqual(c4.line_labels, ('0', '1'))

    def test_add_raises_on_trailing_povm(self):
        c_povm = Circuit("Gxpi2:0Mdefault:0:1")
        with self.assertRaises(ValueError):
            _ = c_povm + Circuit("Gxpi2:1", line_labels=(0, 1))
        with self.assertRaises(ValueError):
            _ = c_povm + (Label('Gxpi2', 1),)

    def test_undeclared_idle_error_is_clear(self):
        pspec = QubitProcessorSpec(2, ['Gxpi2'], geometry='line', qubit_labels=(0, 1))
        lnm = create_crosstalk_free_model(pspec)
        with self.assertRaises(KeyError) as cm:
            lnm.probabilities(Circuit("Gxpi2:0Gi:1"))
        self.assertNotIn("Maybe you forgot the args?", str(cm.exception))
        self.assertIn("idle", str(cm.exception).lower())
