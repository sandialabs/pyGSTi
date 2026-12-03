"""Unit tests for Phase 1 Stage 2: drop _str, grammar-as-spec (0.11 warn), IEEE-754 floats,
unified Python/Cython lexer, canonicalization fixes (B6-B20, U1-U11), and file version comments.
"""
import math
import os
import tempfile
import warnings

import pygsti
from pygsti.baseobjs import Label, CircuitLabel
from pygsti.baseobjs.label import LabelTupTup
from pygsti.circuits import Circuit, CircuitList, POVM_TARGET_DEFER
from pygsti.circuits.circuitparser import fastcircuitparser, slowcircuitparser
from pygsti.data import DataSet, MultiDataSet
from pygsti.io import readers, writers

from ..util import BaseCase


class CircuitStage2GrammarAndStrTester(BaseCase):

    def test_cached_str_dropped_and_suffix_always_emitted(self):
        c = Circuit("Gx:0", line_labels=(0, 1))
        self.assertFalse(hasattr(c, '_str'))
        self.assertEqual(c.str, "Gx:0@(0,1)")
        self.assertEqual(Circuit(c.str), c)

        c_defer = Circuit([('Gx', 0)], line_labels=(POVM_TARGET_DEFER,))
        self.assertEqual(c_defer.str, "Gx:0@(*)")
        self.assertEqual(Circuit(c_defer.str), c_defer)

        c_free = Circuit("GxGy")
        self.assertEqual(c_free.str, "GxGy@(*)")
        self.assertEqual(Circuit(c_free.str), c_free)

    def test_ieee754_float_args_and_times_roundtrip(self):
        vals = [1e20, 1e-7, 1.2345678901234567, 1.0000000000000002, 0.5, 1.0]
        for v in vals:
            c_arg = Circuit([Label('Gx', 0, args=(v,))])
            rt_arg = Circuit(c_arg.str)
            self.assertEqual(rt_arg, c_arg)
            self.assertEqual(rt_arg[0].args[0], v)

            c_time = Circuit([Label('Gx', 0, time=v)])
            rt_time = Circuit(c_time.str)
            self.assertEqual(rt_time, c_time)
            self.assertEqual(rt_time[0].time, v)

    def test_fast_and_slow_parsers_agree_on_edge_cases(self):
        # B15 cases where fast and slow parsers previously diverged
        same_ok = ['Gx;nan:0', 'G;5_2[]', 'Gx;e:0', 'Gx;1.2.3:0', 'Gx;1e+5:0', 'Gx:0!1e-7', 'Gx:0!1e+5']
        for s in same_ok:
            fast_res = fastcircuitparser.parse_circuit(s, False, True)
            slow_res = slowcircuitparser.parse_circuit(s, False, True)
            self.assertEqual(fast_res, slow_res, f"Mismatch on {s!r}")

        same_err = ['Gx;:0', 'Gx;', '{', '[G:2G;:n]', 'I:x:0', '(rho0Gx)^2', '(Mdefault)^2', 'Gx:0!-1']
        for s in same_err:
            with self.assertRaises(ValueError, msg=f"fast should raise ValueError on {s!r}"):
                fastcircuitparser.parse_circuit(s, False, True)
            with self.assertRaises(ValueError, msg=f"slow should raise ValueError on {s!r}"):
                slowcircuitparser.parse_circuit(s, False, True)

    def test_canonicalization_b7_b12_b13_b16_b18_b19_b20_u11(self):
        # B7: single-component LabelTupTup collapsed
        c_b7 = Circuit([LabelTupTup.init((Label('Gx', 0),))])
        self.assertEqual(c_b7.str, "Gx:0@(0)")
        self.assertEqual(Circuit(c_b7.str), c_b7)

        # B12: compilable markers inside (...)^n match across Circuit(s) and file reader
        c_b12 = Circuit("(Gx:0~Gy:0)^2")
        self.assertEqual(c_b12.compilable_layer_indices, (0, 2))
        self.assertEqual(Circuit(c_b12.str), c_b12)

        # B13: repeat preserves shifted compilable indices
        c_b13 = Circuit([('Gx', 0), ('Gy', 0), ('Gz', 0)], compilable_layer_indices=(0, 1)) * 2
        self.assertEqual(c_b13.compilable_layer_indices, (0, 1, 3, 4))
        self.assertEqual(Circuit(c_b13.str), c_b13)

        # B14: repeat rejects circuits containing prep or POVM
        with self.assertRaises(ValueError):
            _ = Circuit(['rho0', 'Gx']) * 2
        with self.assertRaises(ValueError):
            _ = Circuit(['Gx', 'Mdefault']) * 2

        # B16: CircuitList JSON round-trip preserves expanded circuits
        cl = CircuitList([Circuit("Gx:0Gy:0") * 2, Circuit("(Gx:0~Gy:0)^2")])
        cl_rt = CircuitList.from_nice_serialization(cl.to_nice_serialization())
        self.assertEqual(list(cl_rt), list(cl))

        # B18: done_editing on static is a no-op
        c_st = Circuit("Gx:0Gy:0")
        s_before = c_st.str
        c_st.done_editing()
        self.assertEqual(c_st.str, s_before)

        # B19: editable=True respects expand_subcircuits=True
        sub = CircuitLabel('', (Label('Gx', 0),), (0,), 2)
        c_ed = Circuit([sub], editable=True)
        c_ed.done_editing()
        self.assertEqual(c_ed, Circuit([sub]))

        # B20: unsorted/duplicate compilable_layer_indices normalized
        c_cmp = Circuit([('Gx', 0), ('Gy', 0), ('Gz', 0)], compilable_layer_indices=(1, 0, 1))
        self.assertEqual(c_cmp.compilable_layer_indices, (0, 1))
        self.assertEqual(Circuit(c_cmp.str), c_cmp)

        # U11: Circuit.from_tuple(c.tup) == c with occurrence and compilable indices
        c_full = Circuit([('Gx', 0), ('Gy', 0)], line_labels=(0,), occurrence='4', compilable_layer_indices=(1,))
        self.assertEqual(Circuit.from_tuple(c_full.tup), c_full)

    def test_out_of_grammar_constructs_warn_in_0_11(self):
        cases = [
            lambda: Circuit([('Xfoo', 0)]),
            lambda: Circuit([('Gx', 0), 'rho0']),
            lambda: Circuit(['Mdefault', ('Gx', 0)]),
            lambda: Circuit([[('rho0', 0), ('rho0', 1)]]),
            lambda: Circuit([Label('Gx', 0, time=-1.0)]),
            lambda: Circuit([Label('Gx', 0, args=('0.5',))]),
            lambda: Circuit([Label('Gx', 0, args=(float('nan'),))]),
            lambda: Circuit([Label('Gx', 0, args=(True,))]),
        ]
        for idx, fn in enumerate(cases):
            with self.subTest(case=idx):
                with warnings.catch_warnings(record=True) as w:
                    warnings.simplefilter('always')
                    fn()
                self.assertTrue(
                    any('undefined behavior' in str(x.message).lower() for x in w),
                    f"Expected undefined-behavior warning for case {idx}, got {[str(x.message) for x in w]}"
                )

    def test_text_writers_emit_version_comment_and_binary_records_version(self):
        version_line = f"# pyGSTi version: {pygsti.__version__}"
        c = Circuit("Gxpi2:0@(0)")
        ds = DataSet(outcome_labels=['0', '1'])
        ds.add_count_dict(c, {'0': 5, '1': 5})
        ds.done_adding_data()
        mds = MultiDataSet(outcome_labels=['0', '1'])
        mds.add_dataset('d1', ds)

        with tempfile.TemporaryDirectory() as tmp:
            ds_path = os.path.join(tmp, 'ds.txt')
            writers.write_dataset(ds_path, ds)
            with open(ds_path) as f:
                first_line = f.readline().strip()
            self.assertEqual(first_line, version_line)
            ds_rt = readers.read_dataset(ds_path)
            self.assertIn(c, ds_rt)

            # Re-writing must not duplicate the version comment
            ds_path2 = os.path.join(tmp, 'ds2.txt')
            writers.write_dataset(ds_path2, ds_rt)
            with open(ds_path2) as f:
                lines = [f.readline().strip(), f.readline().strip()]
            self.assertEqual(lines[0], version_line)
            self.assertNotEqual(lines[1], version_line)

            cl_path = os.path.join(tmp, 'circs.txt')
            writers.write_circuit_list(cl_path, [c])
            with open(cl_path) as f:
                self.assertEqual(f.readline().strip(), version_line)
            self.assertEqual(readers.read_circuit_list(cl_path), [c])

            empty_path = os.path.join(tmp, 'empty.txt')
            writers.write_empty_dataset(empty_path, [c], header_string='## Columns = 0 count, 1 count')
            with open(empty_path) as f:
                self.assertEqual(f.readline().strip(), version_line)

            mds_path = os.path.join(tmp, 'mds.txt')
            writers.write_multidataset(mds_path, mds)
            with open(mds_path) as f:
                self.assertEqual(f.readline().strip(), version_line)

            bin_path = os.path.join(tmp, 'ds.bin')
            ds.write_binary(bin_path)
            import pickle
            with open(bin_path, 'rb') as f:
                meta = pickle.load(f)
            self.assertEqual(meta['pygsti_version'], pygsti.__version__)
