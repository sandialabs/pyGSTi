import unittest
from typing import Any, cast
import itertools
import numpy as np
import networkx as nx
import pytest
import stim

# TensorFlow/Keras are an opt-in dependency (`pip install pygsti[ml]`), and importing anything
# from `pygsti.extras.ml` pulls them in, so guard at module scope. Without this, merely
# *collecting* this file on a machine without TensorFlow -- e.g. a plain `pytest test/` -- is a
# hard collection error rather than a skip. CI installs the `ml` extra for the jobs that set
# `run-extra-tests`, so these tests are skipped only where the dependency genuinely is absent.
tf = pytest.importorskip('tensorflow', reason="requires the 'ml' extra: pip install pygsti[ml]")
keras = pytest.importorskip('keras', reason="requires the 'ml' extra: pip install pygsti[ml]")

try:
    import igraph
    IGRAPH_IMPORTED = True
except ImportError:
    IGRAPH_IMPORTED = False

try:
    import graph_tool
    GRAPH_TOOL_IMPORTED = True
except ImportError:
    GRAPH_TOOL_IMPORTED = False

import pygsti
from pygsti.processors.processorspec import QubitProcessorSpec as _ProcessorSpec
from pygsti.baseobjs.qubitgraph import QubitGraph
from pygsti.circuits import Circuit
from pygsti.extras.ml import errgentools, encoding, snippers, customlayers, qpanns
from pygsti.tools import graphs as graphtools


class MLSubpackageTester(unittest.TestCase):
    def test_errgentools(self):
        # test base conversion
        self.assertEqual(errgentools.numberToBase(0, 4), [0])
        self.assertEqual(errgentools.numberToBase(13, 4), [3, 1])

        # test paulistring_to_index and index_to_paulistring
        self.assertEqual(errgentools.paulistring_to_index('IX', 2), 1)
        self.assertEqual(errgentools.paulistring_to_index('ZZ', 2), 15)
        self.assertEqual(errgentools.index_to_paulistring(1, 2), 'IX')
        self.assertEqual(errgentools.index_to_paulistring(15, 2), 'ZZ')

        # test up_to_weight_k_paulis
        paulis = errgentools.up_to_weight_k_paulis(1, 2)
        self.assertIn('IX', paulis)
        self.assertIn('XI', paulis)
        self.assertNotIn('XX', paulis)

        # test error_generator_index and index_to_error_gen
        idx = errgentools.error_generator_index('H', ('IX',))
        self.assertEqual(idx, 1)
        eg = cast(Any, errgentools.index_to_error_gen(1, 2))
        self.assertEqual(eg[0], 'H')
        self.assertEqual(eg[1], ('IX',))

        # test up_to_weight_k_error_gens
        egs = errgentools.up_to_weight_k_error_gens(1, 2, ['H', 'S'])
        self.assertTrue(len(egs) > 0)
        self.assertEqual(egs[0][0], 'H')

        # test up_to_weight_k_error_gens_from_qubit_graph
        adjacency = np.array([[0, 1], [1, 0]])
        egs_graph = errgentools.up_to_weight_k_error_gens_from_qubit_graph(1, 2, adjacency, 1)
        self.assertTrue(len(egs_graph) > 0)

    def test_errgentools_pauli_pairs(self):
        # 'C' (Pauli-correlation) and 'A' (active) type error generators are indexed by an
        # UNORDERED pair of two DISTINCT, non-identity Paulis (see "A Taxonomy of Small Errors",
        # Blume-Kohout et al., Sec. V.C-V.D), unlike 'H'/'S' which are each indexed by a single
        # Pauli. This tests the pair-indexing utilities added to support 'C'/'A'.

        # canonical_pauli_pair: sorts into lexicographic order, tracks whether a swap occurred.
        P, Q, swapped = errgentools.canonical_pauli_pair('ZZ', 'XY')
        self.assertEqual((P, Q, swapped), ('XY', 'ZZ', True))
        P, Q, swapped = errgentools.canonical_pauli_pair('XY', 'ZZ')
        self.assertEqual((P, Q, swapped), ('XY', 'ZZ', False))
        with self.assertRaises(ValueError):
            errgentools.canonical_pauli_pair('XY', 'XY')  # P == Q is disallowed

        # error_generator_canonicalization_sign: nontrivial (+-1) ONLY for 'A', since
        # A_{P,Q} = -A_{Q,P} (antisymmetric), whereas C_{P,Q} = C_{Q,P} (symmetric) and 'H'/'S'
        # have no ordering ambiguity (single Pauli).
        self.assertEqual(errgentools.error_generator_canonicalization_sign('C', ('ZZ', 'XY')), 1)
        self.assertEqual(errgentools.error_generator_canonicalization_sign('A', ('XY', 'ZZ')), 1)
        self.assertEqual(errgentools.error_generator_canonicalization_sign('A', ('ZZ', 'XY')), -1)
        self.assertEqual(errgentools.error_generator_canonicalization_sign('H', ('X',)), 1)

        # num_pauli_pairs: matches "A Taxonomy of Small Errors"'s own stated total of 105 for n=2
        # (Sec. V.G: "There are 105 linearly independent two-qubit Pauli-correlation generators").
        self.assertEqual(errgentools.num_pauli_pairs(1), 3)
        self.assertEqual(errgentools.num_pauli_pairs(2), 105)

        # pauli_pair_to_index / index_to_pauli_pair: exhaustive round-trip for small n, order
        # invariance, and full coverage of [0, num_pauli_pairs(n)) with no duplicates.
        import itertools
        for n in [1, 2, 3]:
            nonident = [errgentools.index_to_paulistring(i, n) for i in range(1, 4**n)]
            M = errgentools.num_pauli_pairs(n)
            seen = set()
            for p1, p2 in itertools.combinations(nonident, 2):
                idx = errgentools.pauli_pair_to_index(p1, p2, n)
                self.assertEqual(idx, errgentools.pauli_pair_to_index(p2, p1, n))  # order-invariant
                self.assertNotIn(idx, seen)
                seen.add(idx)
                self.assertEqual(errgentools.index_to_pauli_pair(idx, n), tuple(sorted((p1, p2))))
            self.assertEqual(seen, set(range(M)))

        # up_to_weight_k_pauli_pairs: cross-validate against a slow/naive reference for small n,k.
        def naive_pauli_pairs(k, n):
            nonident = [errgentools.index_to_paulistring(i, n) for i in range(1, 4**n)]
            pairs = set()
            for p1, p2 in itertools.combinations(nonident, 2):
                support = set(i for i, c in enumerate(p1) if c != 'I') | set(i for i, c in enumerate(p2) if c != 'I')
                if len(support) <= k:
                    pairs.add(tuple(sorted((p1, p2))))
            return pairs

        for n in [1, 2, 3]:
            for k in range(1, n + 1):
                fast = set(errgentools.up_to_weight_k_pauli_pairs(k, n))
                self.assertEqual(fast, naive_pauli_pairs(k, n))
                self.assertTrue(all(p1 < p2 for p1, p2 in fast))  # canonical order

        # up_to_weight_k_pauli_pairs_from_qubit_graph: a weight-1 pair should always be allowed
        # (single-qubit support is trivially "connected"); a weight-2 pair split across two
        # UNCONNECTED qubits (no edge, and no path within num_hops) should be excluded, but
        # included once num_hops is large enough to connect them.
        n = 3
        line_adjacency = np.array([[0, 1, 0], [1, 0, 1], [0, 1, 0]])  # 0-1-2 line graph
        pairs_hop1 = errgentools.up_to_weight_k_pauli_pairs_from_qubit_graph(2, n, line_adjacency, 1)
        # A pair spanning qubits {0,2} (not adjacent in the line graph) should NOT appear at hops=1.
        self.assertFalse(any(
            (set(i for i, c in enumerate(p1) if c != 'I') | set(i for i, c in enumerate(p2) if c != 'I')) == {0, 2}
            for p1, p2 in pairs_hop1
        ))
        pairs_hop2 = errgentools.up_to_weight_k_pauli_pairs_from_qubit_graph(2, n, line_adjacency, 2)
        self.assertTrue(any(
            (set(i for i, c in enumerate(p1) if c != 'I') | set(i for i, c in enumerate(p2) if c != 'I')) == {0, 2}
            for p1, p2 in pairs_hop2
        ))

    def test_errgentools_enumeration_order_is_stable(self):
        # The *order* of these lists is load-bearing, not incidental: it fixes the order of the
        # error-generator list, which in turn indexes QPANN parameters (`stochastic_mask` in
        # qpanns.py), the last axis of encoding.py's index tensors, and the `prior_indices`
        # incremental contract -- so reordering it silently invalidates any trained or saved
        # network. The other tests in this file compare sets or lengths, which would not catch
        # a reordering; these assertions pin the order itself.
        import itertools

        n = 3
        line_adjacency = np.array([[0, 1, 0], [1, 0, 1], [0, 1, 0]])  # 0-1-2 line graph

        # Exact expected list, weight-major then support-lexicographic then XYZ-product order.
        # {0,2} is absent at hops=1 (0 and 2 are not adjacent), which is why there are 9 + 18
        # entries rather than 9 + 27.
        self.assertEqual(
            errgentools.up_to_weight_k_paulis_from_qubit_graph(2, n, line_adjacency, 1),
            ['XII', 'YII', 'ZII', 'IXI', 'IYI', 'IZI', 'IIX', 'IIY', 'IIZ',
             'XXI', 'XYI', 'XZI', 'YXI', 'YYI', 'YZI', 'ZXI', 'ZYI', 'ZZI',
             'IXX', 'IXY', 'IXZ', 'IYX', 'IYY', 'IYZ', 'IZX', 'IZY', 'IZZ'])

        pairs = errgentools.up_to_weight_k_pauli_pairs_from_qubit_graph(2, n, line_adjacency, 1)
        self.assertEqual(len(pairs), 207)
        self.assertEqual(pairs[:9],
                         [('XII', 'YII'), ('XII', 'ZII'), ('YII', 'ZII'),
                          ('IXI', 'IYI'), ('IXI', 'IZI'), ('IYI', 'IZI'),
                          ('IIX', 'IIY'), ('IIX', 'IIZ'), ('IIY', 'IIZ')])
        self.assertEqual(pairs[-3:],
                         [('IZX', 'IZY'), ('IZX', 'IZZ'), ('IZY', 'IZZ')])

        self.assertEqual(
            errgentools.up_to_weight_k_error_gens_from_qubit_graph(
                1, n, line_adjacency, 1, egtypes=['H', 'S']),
            [('H', (p,)) for p in ['XII', 'YII', 'ZII', 'IXI', 'IYI', 'IZI', 'IIX', 'IIY', 'IIZ']]
            + [('S', (p,)) for p in ['XII', 'YII', 'ZII', 'IXI', 'IYI', 'IZI', 'IIX', 'IIY', 'IIZ']])

        # The graph-restricted enumeration must agree *as an ordered list* with a brute-force
        # "enumerate every support, keep the connected ones" scan. This is the contract that
        # lets the supports be enumerated by growth (`graphtools.connected_supports`) rather
        # than by filtering, and it is the thing most at risk from a future optimization.
        def brute_force_supports(adjacency, k, hops):
            close = graphtools.within_hops_matrix(adjacency, hops)
            size = close.shape[0]

            def connected(support):
                seen, stack = {support[0]}, [support[0]]
                while stack:
                    u = stack.pop()
                    for v in support:
                        if v not in seen and close[u, v]:
                            seen.add(v)
                            stack.append(v)
                return len(seen) == len(support)

            return [s for w in range(1, k + 1)
                    for s in itertools.combinations(range(size), w) if connected(s)]

        for adjacency, size in ((line_adjacency, 3),
                                (np.array([[0, 1, 1, 1], [1, 0, 0, 0],
                                           [1, 0, 0, 0], [1, 0, 0, 0]]), 4)):  # star, center 0
            for hops in (1, 2):
                for k in (1, 2, 3):
                    supports = brute_force_supports(adjacency, k, hops)
                    expected_paulis = []
                    expected_pairs = []
                    for support in supports:
                        base = ['I'] * size
                        for letters in itertools.product('XYZ', repeat=len(support)):
                            s = base[:]
                            for q, letter in zip(support, letters):
                                s[q] = letter
                            expected_paulis.append(''.join(s))
                        expected_pairs.extend(
                            errgentools._pauli_pairs_for_support(support, size, False))
                    self.assertEqual(
                        errgentools.up_to_weight_k_paulis_from_qubit_graph(k, size, adjacency, hops),
                        expected_paulis, f"paulis differ for hops={hops}, k={k}")
                    self.assertEqual(
                        errgentools.up_to_weight_k_pauli_pairs_from_qubit_graph(
                            k, size, adjacency, hops),
                        expected_pairs, f"pairs differ for hops={hops}, k={k}")

        # On a complete graph every support is connected, so the graph-restricted enumeration
        # must reduce exactly (order included) to the unrestricted one.
        for size in (2, 3):
            complete = np.ones((size, size), int) - np.eye(size, dtype=int)
            for k in range(1, size + 1):
                self.assertEqual(
                    errgentools.up_to_weight_k_paulis_from_qubit_graph(k, size, complete, 1),
                    errgentools.up_to_weight_k_paulis(k, size))
                self.assertEqual(
                    errgentools.up_to_weight_k_pauli_pairs_from_qubit_graph(k, size, complete, 1),
                    errgentools.up_to_weight_k_pauli_pairs(k, size))

    def test_errgentools_pauli_pairs_for_support(self):
        # Pins the properties of `_pauli_pairs_for_support` independently of the callers above.
        for w in range(1, 5):
            size = max(w, 5)
            support = tuple(range(w))
            pairs = errgentools._pauli_pairs_for_support(support, size, False)
            # Count follows the inclusion-exclusion in the function's own docstring.
            self.assertEqual(len(pairs), (15**w - 3**(w + 1)) // 2, f"w={w}")
            self.assertEqual(len(set(pairs)), len(pairs), f"duplicates at w={w}")
            for P, Q in pairs:
                self.assertEqual(len(P), size)
                self.assertEqual(len(Q), size)
                self.assertLess(P, Q)  # canonically ordered, and hence distinct
                # The union support must be the requested support EXACTLY, not a subset.
                union = {i for i, c in enumerate(P) if c != 'I'} | {i for i, c in enumerate(Q) if c != 'I'}
                self.assertEqual(union, set(support))

        # reverse_index flips qubit q to string position n-1-q, and nothing else.
        for w in (1, 2, 3):
            size = 5
            support = tuple(range(w))
            forward = errgentools._pauli_pairs_for_support(support, size, False)
            reversed_ = errgentools._pauli_pairs_for_support(support, size, True)
            self.assertEqual(len(forward), len(reversed_))
            self.assertEqual({tuple(sorted((P[::-1], Q[::-1]))) for P, Q in reversed_},
                             {(P, Q) for P, Q in forward})

        # Non-contiguous and offset supports place letters at the right string positions.
        self.assertEqual(errgentools._pauli_pairs_for_support((1,), 3, False),
                         [('IXI', 'IYI'), ('IXI', 'IZI'), ('IYI', 'IZI')])
        self.assertEqual(errgentools._pauli_pairs_for_support((1,), 3, True),
                         [('IXI', 'IYI'), ('IXI', 'IZI'), ('IYI', 'IZI')])
        self.assertEqual(errgentools._pauli_pairs_for_support((0,), 3, True),
                         [('IIX', 'IIY'), ('IIX', 'IIZ'), ('IIY', 'IIZ')])
        self.assertEqual(len(errgentools._pauli_pairs_for_support((0, 3), 5, False)), 99)
        self.assertTrue(all(P[1:3] == 'II' and Q[1:3] == 'II'
                            for P, Q in errgentools._pauli_pairs_for_support((0, 3), 5, False)))

    def test_errgentools_error_generator_index_ca(self):
        # 'H'/'S' backward compatibility: exact same index values as before 'C'/'A' were added.
        self.assertEqual(errgentools.error_generator_index('H', ('IX',)), 1)
        self.assertEqual(errgentools.error_generator_index('H', ('ZZ',)), 15)
        self.assertEqual(errgentools.error_generator_index('S', ('IX',)), 17)
        self.assertEqual(errgentools.index_to_error_gen(1, 2), ('H', ('IX',)))
        self.assertEqual(errgentools.index_to_error_gen(17, 2), ('S', ('IX',)))

        # 'C'/'A': index is invariant to input order (internally canonicalized), and
        # index_to_error_gen's round trip always returns the canonical (sorted) order.
        for typ in ['C', 'A']:
            idx1 = errgentools.error_generator_index(typ, ('XY', 'ZZ'))
            idx2 = errgentools.error_generator_index(typ, ('ZZ', 'XY'))
            self.assertEqual(idx1, idx2)
            self.assertEqual(errgentools.index_to_error_gen(idx1, 2), (typ, ('XY', 'ZZ')))

        # Full index range [0, num_error_generators(n)) round-trips exactly and without overlap
        # between the H/S/C/A sub-ranges, for a small n.
        n = 2
        total = errgentools.num_error_generators(n)
        self.assertEqual(total, 2 * 4**n + 2 * errgentools.num_pauli_pairs(n))
        seen_indices = set()
        for i in range(total):
            typ, paulis = errgentools.index_to_error_gen(i, n)
            self.assertEqual(errgentools.error_generator_index(typ, paulis), i)
            self.assertNotIn(i, seen_indices)
            seen_indices.add(i)
        self.assertEqual(seen_indices, set(range(total)))
        with self.assertRaises(ValueError):
            errgentools.index_to_error_gen(total, n)  # one past the end

        # Validity checks: 'C'/'A' with P==Q or an identity Pauli must raise.
        with self.assertRaises(ValueError):
            errgentools.error_generator_index('C', ('XY', 'XY'))
        with self.assertRaises(ValueError):
            errgentools.error_generator_index('A', ('II', 'XY'))
        with self.assertRaises(ValueError):
            errgentools.error_generator_index('Q', ('XY',))  # unknown type

    def test_errgentools_up_to_weight_k_error_gens_ca(self):
        n = 3
        adjacency = np.array([[0, 1, 0], [1, 0, 1], [0, 1, 0]])  # 0-1-2 line graph

        # Mixed H/S/C/A dispatch: correct counts and correct tuple "shape" per type.
        egs = errgentools.up_to_weight_k_error_gens(2, n, egtypes=['H', 'S', 'C', 'A'])
        h = [eg for eg in egs if eg[0] == 'H']
        s = [eg for eg in egs if eg[0] == 'S']
        c = [eg for eg in egs if eg[0] == 'C']
        a = [eg for eg in egs if eg[0] == 'A']
        self.assertEqual(len(h), len(errgentools.up_to_weight_k_paulis(2, n)))
        self.assertEqual(len(s), len(h))
        self.assertEqual(len(c), len(errgentools.up_to_weight_k_pauli_pairs(2, n)))
        self.assertEqual(len(a), len(c))
        self.assertTrue(all(len(eg[1]) == 1 for eg in h + s))
        self.assertTrue(all(len(eg[1]) == 2 for eg in c + a))

        # Graph-restricted dispatch, single type ('C' only).
        egs_c_only = errgentools.up_to_weight_k_error_gens_from_qubit_graph(2, n, adjacency, 1, egtypes=['C'])
        self.assertTrue(all(eg[0] == 'C' for eg in egs_c_only))
        self.assertEqual(len(egs_c_only), len(errgentools.up_to_weight_k_pauli_pairs_from_qubit_graph(2, n, adjacency, 1)))

        # Backward compatibility: default egtypes=['H','S'] is unaffected by the 'C'/'A' additions.
        egs_default = errgentools.up_to_weight_k_error_gens(2, n)
        self.assertTrue(all(eg[0] in ('H', 'S') for eg in egs_default))

        # Unknown types raise a clear error (both dispatch functions).
        with self.assertRaises(ValueError):
            errgentools.up_to_weight_k_error_gens(2, n, egtypes=['H', 'Q'])
        with self.assertRaises(ValueError):
            errgentools.up_to_weight_k_error_gens_from_qubit_graph(2, n, adjacency, 1, egtypes=['Q'])

    def test_encoding(self):
        nonstd_gate_unitaries = {}
        availability = {}
        pspec = _ProcessorSpec(2, ['{idle}', 'Gx', 'Gy'], nonstd_gate_unitaries, availability, geometry="line")

        encoder = encoding.StandardCircuitEncoder(pspec)
        self.assertEqual(encoder.length, len(encoder.gate_indexing))

        layer = encoder.layer_encoding(None)
        self.assertEqual(len(layer), encoder.length)
        self.assertTrue(all(val == 0.0 for val in layer))

        circ = Circuit(cast(Any, [('Gx', 0)]))
        encoded = encoder(circ)
        self.assertEqual(encoded.shape, (encoder.depth(circ.depth), encoder.length))

        circs = [Circuit(cast(Any, [('Gx', 0)])), Circuit(cast(Any, [('Gy', 1)]))]
        tensor = encoding.circuits_to_tensor(circs, encoder)
        self.assertEqual(tensor.shape[0], 2)

    def test_encoding_active_generator_canonicalization_sign(self):
        # Regression/correctness test for a subtlety in `circuit_error_propagation_matrices`
        # specific to 'A'-type (active) error generators: A_{P,Q} = -A_{Q,P} (antisymmetric
        # under swapping its two indexing Paulis -- see "A Taxonomy of Small Errors", Sec. V.D,
        # Eq. 16), so if Clifford propagation happens to produce a non-canonically-ordered pair
        # (Q,P) with Q > P, reindexing it into the canonical index for (P,Q) requires ALSO
        # flipping the sign of the propagated rate to compensate -- otherwise the wrong sign
        # would be used. ('C'-type generators need no such correction, since C_{P,Q}=C_{Q,P}.)
        #
        # Hand-derived example: propagating A_{X,Y} through a single-qubit "Gzpi2" layer (whose
        # stim tableau is exactly the S/phase gate: X->Y with sign +1, Y->-X with sign -1) gives
        # propagated basis labels (Y, X) [i.e. bel_to_strings() = ('Y','X')] with raw propagated
        # weightmod = sign(X->Y) * sign(Y->-X) = (+1)*(-1) = -1. Since (Y,X) is NOT in canonical
        # order (X < Y), canonicalizing it to (X,Y) requires an additional sign flip of -1
        # (A_{Y,X} = -A_{X,Y}). Combined: (-1) * (-1) = +1.
        pspec = _ProcessorSpec(1, ['Gzpi2', 'Gh'], {}, {}, geometry="line", qubit_labels=[0])
        # 2-layer circuit: the layer-0 error generator propagates through layer 1 (Gzpi2).
        circuit = Circuit('[Gh:0][Gzpi2:0]@(0)')
        indices, signs = encoding.circuit_error_propagation_matrices(circuit, [('A', ('X', 'Y'))])
        expected_index = errgentools.error_generator_index('A', ('X', 'Y'))
        self.assertEqual(indices[0, 0], expected_index)
        self.assertEqual(signs[0, 0], 1)

        # Cross-check against a DIRECT, independent computation of the physical alpha value
        # (using the RAW, non-canonicalized propagated label) to confirm the canonicalized
        # index+sign gives the exact same physically-meaningful result -- not just that the
        # sign bookkeeping is internally self-consistent.
        from pygsti.errorgenpropagation.errorpropagator import ErrorGeneratorPropagator
        from pygsti.errorgenpropagation.localstimerrorgen import LocalStimErrorgenLabel as LSE

        # Empty fixed_errorgen_layer: we only want the stateless propagation helpers.
        # See the note in encoding.circuit_error_propagation_matrices.
        prop = ErrorGeneratorPropagator(fixed_errorgen_layer={})
        stim_layers = prop.construct_stim_layers(circuit, drop_first_layer=True)
        propagation_layers = prop.construct_propagation_layers(stim_layers)
        lse = LSE('A', [stim.PauliString('X'), stim.PauliString('Y')])
        raw_propagated, raw_weightmod = lse.propagate_error_gen_tableau(propagation_layers[0], 1.0)

        tableau = circuit.convert_to_stim_tableau()
        canonical_label = errgentools.index_to_error_gen(indices[0, 0], 1, as_label=True)
        for bs in ['0', '1']:
            from pygsti.tools import errorgenpropagation as ep
            raw_alpha = raw_weightmod * ep.alpha(raw_propagated, tableau, bs).real
            canonical_alpha = signs[0, 0] * ep.alpha(canonical_label, tableau, bs).real
            self.assertAlmostEqual(raw_alpha, canonical_alpha)

        # A parallel 'C'-type check: same propagation math (weightmod), but NO canonicalization
        # sign correction should ever be applied (C is symmetric under swapping P,Q).
        indices_c, signs_c = encoding.circuit_error_propagation_matrices(circuit, [('C', ('X', 'Y'))])
        self.assertEqual(indices_c[0, 0], errgentools.error_generator_index('C', ('X', 'Y')))
        self.assertEqual(signs_c[0, 0], -1)  # the raw weightmod itself, uncorrected

    def test_encoding_error_generator_tensors_with_ca(self):
        # End-to-end test of the default ('concise') `error_generator_tensors` pipeline with a
        # mix of all four error generator types, including weight-2 'C'/'A' pairs whose two
        # Paulis act on different qubits. Cross-validates every entry of the resulting alpha
        # tensor against a direct, independent `alpha_coefficient` computation.
        pspec = _ProcessorSpec(2, ['Gxpi2', 'Gypi2', 'Gcphase'], {}, {'Gcphase': [(0, 1)]},
                                geometry="line", qubit_labels=[0, 1])
        circuits = [
            Circuit('[Gxpi2:0][Gcphase:0:1]@(0,1)'),
            Circuit('[Gypi2:0Gxpi2:1][Gcphase:0:1]@(0,1)'),
        ]
        modelled_error_generators = [('H', ('XI',)), ('S', ('IX',)), ('C', ('XI', 'YZ')), ('A', ('XI', 'YZ'))]

        tensors = encoding.error_generator_tensors(circuits, modelled_error_generators, pspec,
                                                     alpha_representation='concise')
        probabilities, alphas = tensors['probabilities'], tensors['alphas']
        indices, signs = tensors['indices'], tensors['signs']
        nbit_strings = ['00', '01', '10', '11']

        for c_idx, circuit in enumerate(circuits):
            tableau = circuit.convert_to_stim_tableau()
            scale = 1 / 2 ** encoding._egptools.random_support(tableau)
            for l, bs in enumerate(nbit_strings):
                for layer in range(circuit.depth):
                    for j in range(len(modelled_error_generators)):
                        idx = indices[c_idx, layer, j]
                        sign = signs[c_idx, layer, j]
                        expected = sign * scale * encoding.alpha_coefficient(idx, 2, tableau, bs)
                        self.assertAlmostEqual(alphas[c_idx, l, layer, j], expected, places=10)

    def test_encoding_matrix_representation_rejects_ca(self):
        # The dense ('matrix'/'expanded') alpha representation only supports 'H'/'S' (its fixed
        # `2*4**n`-wide array would need to grow by `2*num_pauli_pairs(n)` -- which is O(16**n)
        # -- to accommodate 'C'/'A'; see `dense_alpha_matrix`'s docstring). It should raise a
        # clear, early `NotImplementedError` if asked to include 'C'/'A' generators, rather than
        # silently producing wrong results or an opaque IndexError from array overflow.
        pspec = _ProcessorSpec(2, ['Gxpi2', 'Gypi2', 'Gcphase'], {}, {'Gcphase': [(0, 1)]},
                                geometry="line", qubit_labels=[0, 1])
        circuits = [Circuit('[Gxpi2:0][Gcphase:0:1]@(0,1)')]

        with self.assertRaises(NotImplementedError):
            encoding.error_generator_tensors(circuits, [('C', ('XI', 'YZ'))], pspec, alpha_representation='matrix')
        with self.assertRaises(NotImplementedError):
            encoding.error_generator_tensors(circuits, [('A', ('XI', 'YZ'))], pspec, alpha_representation='matrix')

        # 'H'/'S'-only 'matrix' usage must still work (backward compatibility).
        result = encoding.error_generator_tensors(circuits, [('H', ('XI',)), ('S', ('IZ',))], pspec,
                                                    alpha_representation='matrix')
        self.assertEqual(result['alphas'].shape, (1, 4, 2 * 4**2))

        # dense_alpha_matrix itself should also raise directly if given an out-of-range (C/A) index.
        tableau = circuits[0].convert_to_stim_tableau()
        with self.assertRaises(NotImplementedError):
            encoding.dense_alpha_matrix(tableau, 2, populate_for_error_generators=[2 * 4**2])

    def test_snippers(self):
        adj = snippers.undirected_adjacency_matrix_from_edges([(0, 1)], [0, 1])
        np.testing.assert_array_equal(adj, np.array([[0, 1], [1, 0]]))

        nonstd_gate_unitaries = {}
        availability = {}
        pspec = _ProcessorSpec(2, ['{idle}', 'Gx', 'Gy'], nonstd_gate_unitaries, availability, geometry="line")
        encoder = encoding.StandardCircuitEncoder(pspec)
        error_generators = [('H', ('IX',)), ('S', ('ZZ',))]
        snipper = snippers.layer_snipper_from_qubit_graph(error_generators, encoder, adj, 1)
        self.assertEqual(len(snipper), len(error_generators))

    def test_snippers_ca_union_support(self):
        # For 'C'/'A' error generators (indexed by a pair of two Paulis), the "support" a
        # snipper should look at is the UNION of the qubits acted on by BOTH Paulis in the pair
        # (see "A Taxonomy of Small Errors", Sec. VIII: "The support of a generator C_{P,Q} or
        # A_{P,Q} is the union of the supports of P and Q"), not just the first Pauli's support
        # (which is all that the pre-'C'/'A' implementation looked at).
        nonstd_gate_unitaries = {}
        availability = {}
        pspec = _ProcessorSpec(4, ['{idle}', 'Gx', 'Gy'], nonstd_gate_unitaries, availability, geometry="line")
        encoder = encoding.StandardCircuitEncoder(pspec)
        adj = snippers.undirected_adjacency_matrix_from_edges([(0, 1), (1, 2), (2, 3)], [0, 1, 2, 3])

        # 'IIIX' touches qubit 3 only; 'IYII' touches qubit 1 only. Union support = {1, 3}.
        error_generators_ca = [('C', ('IIIX', 'IYII'))]
        snip_ca = snippers.layer_snipper_from_qubit_graph(error_generators_ca, encoder, adj, hops=0)
        expected = encoder.indices_for_qubits([1, 3])
        self.assertEqual(snip_ca[0], expected)

        # With hops=1, should pick up neighbors of BOTH qubits 1 and 3 (i.e. also 0, 2 -- the
        # full line graph), not just neighbors of one of them.
        snip_ca_hops1 = snippers.layer_snipper_from_qubit_graph(error_generators_ca, encoder, adj, hops=1)
        expected_hops1 = encoder.indices_for_qubits([0, 1, 2, 3])
        self.assertEqual(snip_ca_hops1[0], expected_hops1)

        # A same-qubit 'A' pair (both Paulis on qubit 3 only) should behave like a weight-1
        # single-Pauli generator on that qubit.
        error_generators_a_1q = [('A', ('IIIX', 'IIIY'))]
        snip_a_1q = snippers.layer_snipper_from_qubit_graph(error_generators_a_1q, encoder, adj, hops=0)
        self.assertEqual(snip_a_1q[0], encoder.indices_for_qubits([3]))

        # A mix of H/S (1-tuple) and C/A (2-tuple) generators in the same call should still work
        # (regression check that the H/S code path is unaffected by the 2-tuple support).
        mixed = [('H', ('IIIX',)), ('C', ('IIIX', 'IYII'))]
        snip_mixed = snippers.layer_snipper_from_qubit_graph(mixed, encoder, adj, hops=0)
        self.assertEqual(snip_mixed[0], encoder.indices_for_qubits([3]))
        self.assertEqual(snip_mixed[1], encoder.indices_for_qubits([1, 3]))

    def test_qpanns_and_customlayers(self):
        layer = customlayers.SelectiveDense(units=5, input_indices=[[0, 1], [1, 2]])
        layer.build((None, 3))
        self.assertEqual(len(layer.kernels), 2)

        model = qpanns.QPANN(encoding_length=10, modelled_error_generators=[('H', ('IX',))], snipper=[[0, 1]])
        self.assertEqual(model.encoding_length, 10)
        self.assertEqual(model.probability_computation, 'concise')
        config = model.get_config()
        self.assertEqual(config['encoding_length'], 10)

    def test_customdense_kernel_init_is_per_errorgen(self):
        # Keras' fan-based initializers (e.g. the default 'glorot_uniform') fold the leading
        # `num_errorgens` axis of CustomDense's (num_errorgens, input_dim, units) kernel into
        # fan_in and fan_out, which made the initial weights ~sqrt(num_errorgens) too small.
        # Each error generator's kernel must instead get the distribution of a standalone
        # (input_dim, units) kernel.
        input_dim, units = 21, 30
        glorot_std = np.sqrt(2 / (input_dim + units))  # std of glorot_uniform for (input_dim, units)
        for num_errorgens in (1, 96):
            layer = customlayers.CustomDense(units, num_errorgens)
            layer.build((None, num_errorgens, input_dim))
            kernel = layer.kernel.numpy()
            self.assertEqual(kernel.shape, (num_errorgens, input_dim, units))
            self.assertAlmostEqual(kernel.std() / glorot_std, 1.0, delta=0.1)

        # Non-fan-based initializers (e.g. the tiny RandomUniform QPANNs use for output layers)
        # are left unchanged.
        layer = customlayers.CustomDense(1, 96, kernel_initializer=keras.initializers.RandomUniform(-1e-4, 1e-4))
        layer.build((None, 96, input_dim))
        self.assertLessEqual(np.abs(layer.kernel.numpy()).max(), 1e-4)
        self.assertGreater(np.abs(layer.kernel.numpy()).max(), 5e-5)

        # A user-specified seed is carried through the correction.
        kernels = []
        for _ in range(2):
            layer = customlayers.CustomDense(units, 96, kernel_initializer=keras.initializers.GlorotUniform(seed=3))
            layer.build((None, 96, input_dim))
            kernels.append(layer.kernel.numpy())
        np.testing.assert_array_equal(kernels[0], kernels[1])

    def test_qpann_initial_rates_depend_on_inputs(self):
        # Regression test: with the too-small default kernel initialization (see
        # test_customdense_kernel_init_is_per_errorgen), the input signal vanished through the
        # default 5 hidden layers, so a freshly initialized QPANN predicted (almost) the same
        # rates for every circuit layer, and the hidden layers barely trained.
        pspec = _ProcessorSpec(2, ['Gxpi2', 'Gypi2', 'Gcphase'], {}, {'Gcphase': [(0, 1)]},
                                geometry="line", qubit_labels=[0, 1])
        modelled_error_generators = errgentools.up_to_weight_k_error_gens(2, 2, ['H'])
        encoder = encoding.StandardCircuitEncoder(pspec)
        adjacency_matrix = snippers.undirected_adjacency_matrix_from_edges([(0, 1)], [0, 1])
        snipper = snippers.layer_snipper_from_qubit_graph(modelled_error_generators, encoder,
                                                            adjacency_matrix, hops=1)
        L = pygsti.baseobjs.Label
        layers = tf.constant(np.array([encoder.layer_encoding(layer) for layer in
                                       [[L('Gxpi2', 0)], [L('Gypi2', 0), L('Gxpi2', 1)],
                                        [L('Gcphase', (0, 1))], [L('Gypi2', 1)]]], np.float32))
        tf.keras.utils.set_random_seed(1)
        model = qpanns.QPANN(encoder.length, modelled_error_generators, snipper)
        model.build()
        rates = model.dense_layer(layers).numpy().reshape(len(layers), -1)
        # Relative spread of each generator's rate across the four layers (~3e-2 with the
        # correct initialization; ~3e-5 with the old one).
        relative_spread = (rates.std(0) / np.abs(rates).mean(0)).mean()
        self.assertGreater(relative_spread, 3e-3)

    def test_customdense_forward(self):
        # Regression test for a Keras-3 incompatibility: `CustomDense` used to subclass
        # `keras.layers.Dense`, whose `kernel` attribute is a read-only `@property` under
        # Keras 3 (added to support LoRA), so `build()`'s `self.kernel = self.add_weight(...)`
        # raised `AttributeError: property 'kernel' of 'CustomDense' object has no setter`.
        # `CustomDense` now subclasses `keras.layers.Layer` directly (like `SelectiveDense`
        # elsewhere in this same module), which has no such property. This bug only manifested
        # when the layer was actually called (forward pass), not at construction time, so a
        # test that never calls the layer (as `test_qpanns_and_customlayers` above does not)
        # would not catch it.
        num_errorgens = 3
        layer = customlayers.CustomDense(units=4, num_errorgens=num_errorgens, activation='linear')
        inputs = tf.random.normal((5, num_errorgens, 2))  # (batch, num_errorgens, input_dim)
        outputs = layer(inputs)
        self.assertEqual(tuple(outputs.shape), (5, num_errorgens, 4))
        self.assertTrue(len(layer.trainable_variables) > 0)
        self.assertTrue(np.all(np.isfinite(outputs.numpy())))

    def test_qpann_forward_and_fit(self):
        # Regression test: a QPANN must be not just constructible (as in
        # test_qpanns_and_customlayers above) but actually callable and *trainable*. This
        # would have caught two Keras-3-specific bugs that the old test did not exercise:
        #   1. The `CustomDense`/`Dense.kernel` property conflict (see test_customdense_forward
        #      above) -- raised on the very first forward pass.
        #   2. `QPANN`/`CircuitToErrorRatesEinSum` used to cache `self.stochastic_mask` as a
        #      `tf.constant(...)`, created eagerly at construction time. Keras 3's `Model.fit`
        #      wraps `train_step` in nested `tf.function`s, and referencing a `tf.constant` from
        #      a different (already-closed) graph context inside one of those raised
        #      `InaccessibleTensorError: ... is out of scope`. This only manifested during
        #      `.fit()` (not a bare forward pass), so it required both fixes to be applied
        #      together in order to write a passing end-to-end test. The mask is now a plain
        #      numpy array.
        pspec = _ProcessorSpec(2, ['Gxpi2', 'Gypi2'], {}, {}, geometry="line", qubit_labels=[0, 1])
        circuits = [Circuit('[Gxpi2:0Gypi2:1]@(0,1)'), Circuit('[Gypi2:0][Gxpi2:1]@(0,1)')]
        modelled_error_generators = [('H', ('XI',)), ('S', ('IX',))]

        tensors = encoding.error_generator_tensors(circuits, modelled_error_generators, pspec,
                                                     alpha_representation='concise')
        probabilities, alphas = tensors['probabilities'], tensors['alphas']

        encoder = encoding.StandardCircuitEncoder(pspec)
        circuits_tensor = encoding.circuits_to_tensor(circuits, encoder)
        adjacency_matrix = snippers.undirected_adjacency_matrix_from_edges([(0, 1)], [0, 1])
        snipper = snippers.layer_snipper_from_qubit_graph(modelled_error_generators, encoder,
                                                            adjacency_matrix, hops=1)

        model = qpanns.QPANN(encoder.length, modelled_error_generators, snipper)
        x = [circuits_tensor, alphas, probabilities]

        # A bare forward pass -- would have raised AttributeError pre-fix (bug 1 above).
        output = model(x)
        self.assertEqual(tuple(output.shape), (len(circuits), 2 ** pspec.num_qubits))
        self.assertTrue(np.all(np.isfinite(output.numpy())))

        # Actually train -- would have raised InaccessibleTensorError pre-fix (bug 2 above),
        # even with bug 1 already fixed.
        initial_weights = [w.numpy().copy() for w in model.trainable_variables]
        self.assertTrue(len(initial_weights) > 0)
        model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=1e-1), loss='mse')
        model.fit(x, probabilities + 0.01, epochs=2, verbose=0)

        # At least one weight should have actually changed, proving gradients flowed through
        # training (not just that .fit() ran without crashing).
        changed = any(not np.allclose(w0, w1.numpy())
                      for w0, w1 in zip(initial_weights, model.trainable_variables))
        self.assertTrue(changed)

    def test_qpann_activation(self):
        # The hidden layers of the rate-prediction network must use the requested activation
        # (default 'gelu'), and the output layer must stay linear. Regression test for the
        # hidden-layer activation having been left hard-coded to 'linear', which silently makes
        # the whole rate network affine in its inputs.
        pspec = _ProcessorSpec(2, ['Gxpi2', 'Gypi2', 'Gcphase'], {}, {'Gcphase': [(0, 1)]},
                                geometry="line", qubit_labels=[0, 1])
        modelled_error_generators = [('H', ('XI',)), ('H', ('IZ',)), ('H', ('XZ',))]  # no 'S': no squaring
        encoder = encoding.StandardCircuitEncoder(pspec)
        adjacency_matrix = snippers.undirected_adjacency_matrix_from_edges([(0, 1)], [0, 1])
        snipper = snippers.layer_snipper_from_qubit_graph(modelled_error_generators, encoder,
                                                            adjacency_matrix, hops=1)

        # Three single-layer encodings: two different single gates, and both together.
        x1 = np.array(encoder.layer_encoding([pygsti.baseobjs.Label('Gxpi2', 0)]), np.float32)
        x2 = np.array(encoder.layer_encoding([pygsti.baseobjs.Label('Gypi2', 1)]), np.float32)
        x0 = np.zeros_like(x1)
        layers = tf.constant(np.stack([x0, x1, x2, x1 + x2]))

        def additivity_defect(model):
            # For an affine rate network f: f(x1 + x2) - f(x1) - f(x2) + f(0) = 0.
            model.build()  # creates model.dense_layer
            _ = model.dense_layer(layers)  # builds its weights
            for w in model.dense_layer.trainable_variables:  # O(1) weights, so nonlinearity is visible
                w.assign(tf.random.stateless_normal(w.shape, seed=[1, 2]))
            f0, f1, f2, f12 = model.dense_layer(layers).numpy().reshape(4, -1)
            return np.max(np.abs(f12 - f1 - f2 + f0)) / np.max(np.abs(np.stack([f0, f1, f2, f12])))

        default_model = qpanns.QPANN(encoder.length, modelled_error_generators, snipper)
        self.assertEqual(default_model.activation, 'gelu')
        self.assertEqual(default_model.get_config()['activation'], 'gelu')
        self.assertGreater(additivity_defect(default_model), 1e-3)
        dense_layers = default_model.dense_layer.dense.sequential.layers
        self.assertTrue(all(layer.activation is keras.activations.gelu for layer in dense_layers[:-1]))
        self.assertIs(dense_layers[-1].activation, keras.activations.linear)

        linear_model = qpanns.QPANN(encoder.length, modelled_error_generators, snipper, activation='linear')
        self.assertLess(additivity_defect(linear_model), 1e-5)

    def test_qpann_forward_and_fit_with_ca_generators(self):
        # Full end-to-end test that the entire pipeline (encoding -> tensors -> QPANN -> forward
        # pass + training) works correctly with 'C' (Pauli-correlation) and 'A' (active) type
        # error generators mixed in with 'H'/'S', including weight-2 'C'/'A' pairs whose two
        # Paulis act on DIFFERENT qubits (exercising the snipper's union-support logic and
        # encoding's canonicalization-sign logic together, in the full model context).
        pspec = _ProcessorSpec(2, ['Gxpi2', 'Gypi2', 'Gcphase'], {}, {'Gcphase': [(0, 1)]},
                                geometry="line", qubit_labels=[0, 1])
        circuits = [
            Circuit('[Gxpi2:0Gypi2:1]Gcphase:0:1[Gxpi2:1Gypi2:0]@(0,1)'),
            Circuit('[Gypi2:0][Gcphase:0:1][Gxpi2:1]@(0,1)'),
            Circuit('[Gxpi2:0Gxpi2:1]Gcphase:0:1@(0,1)'),
        ]
        modelled_error_generators = [
            ('H', ('XI',)), ('S', ('IX',)),
            ('C', ('XI', 'YZ')), ('A', ('XI', 'YZ')),  # weight-2 pair spanning both qubits
        ]

        tensors = encoding.error_generator_tensors(circuits, modelled_error_generators, pspec,
                                                     alpha_representation='concise')
        probabilities, alphas = tensors['probabilities'], tensors['alphas']

        encoder = encoding.StandardCircuitEncoder(pspec)
        circuits_tensor = encoding.circuits_to_tensor(circuits, encoder)
        adjacency_matrix = snippers.undirected_adjacency_matrix_from_edges([(0, 1)], [0, 1])
        snipper = snippers.layer_snipper_from_qubit_graph(modelled_error_generators, encoder,
                                                            adjacency_matrix, hops=1)

        model = qpanns.QPANN(encoder.length, modelled_error_generators, snipper)
        x = [circuits_tensor, alphas, probabilities]

        # Forward pass.
        output = model(x)
        self.assertEqual(tuple(output.shape), (len(circuits), 2 ** pspec.num_qubits))
        self.assertTrue(np.all(np.isfinite(output.numpy())))

        # 'C'/'A' should be treated as unconstrained/linear (like 'H'), NOT squared (like 'S').
        self.assertEqual(list(model.stochastic_mask), [False, True, False, False])

        # Train.
        initial_weights = [w.numpy().copy() for w in model.trainable_variables]
        self.assertTrue(len(initial_weights) > 0)
        model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=1e-1), loss='mse')
        model.fit(x, probabilities + 0.01, epochs=2, verbose=0)
        changed = any(not np.allclose(w0, w1.numpy())
                      for w0, w1 in zip(initial_weights, model.trainable_variables))
        self.assertTrue(changed)

    @staticmethod
    def _dense_spam_model_probabilities(circuit, num_qubits, rows):
        """Exact outcome probabilities of `circuit` with error generator layers exp(L_r) applied
        after state preparation (r = 0), after each circuit layer (r = 1..depth) and before
        measurement (r = depth + 1); `rows` maps r -> list of (rate, (type, paulis))."""
        from scipy.linalg import expm
        from pygsti.baseobjs.basis import BuiltinBasis
        from pygsti.tools.optools import create_elementary_errorgen_nqudit, state_to_dmvec
        basis_1q = BuiltinBasis('PP', 4)
        d = 2 ** num_qubits

        def gen(r):
            L = np.zeros((d * d, d * d), complex)
            for rate, (typ, paulis) in rows.get(r, []):
                L += rate * create_elementary_errorgen_nqudit(typ, paulis, basis_1q, normalize=False, sparse=False,
                                                               tensorprod_basis=False)
            return expm(L)

        rho = gen(0) @ state_to_dmvec(np.eye(d)[:, 0].astype(complex))
        for l, tab in enumerate(circuit.convert_to_stim_tableau_layers()):
            U = tab.to_unitary_matrix(endian='big')
            rho = gen(l + 1) @ (np.kron(U, U.conj()) @ rho)
        rho = gen(circuit.depth + 1) @ rho
        effects = [state_to_dmvec(np.eye(d)[:, i].astype(complex)).conj() for i in range(d)]
        return np.real(np.array([e @ rho for e in effects]))

    def test_spam_error_generator_tensors_match_dense_simulation(self):
        # The SPAM rows of the QPANN tensors (state-preparation errors, row 0; measurement errors,
        # last row), and the circuit-layer rows in between, must give the exact first-order
        # sensitivity of every outcome probability to each error generator's rate -- including
        # 'C'/'A' generators (e.g. the A term of asymmetric, amplitude-damping-like readout error)
        # and weight-2 'C'/'A' pairs. Checked against central finite differences of a dense
        # density-matrix simulation.
        pspec = _ProcessorSpec(2, ['Gxpi2', 'Gypi2', 'Gcphase'], {}, {'Gcphase': [(0, 1)]},
                                geometry="line", qubit_labels=[0, 1])
        circuits = [Circuit('[Gxpi2:0Gypi2:1]Gcphase:0:1[Gxpi2:1Gypi2:0]@(0,1)'),
                    Circuit('[Gypi2:0][Gcphase:0:1]@(0,1)'),
                    Circuit('[Gxpi2:0Gxpi2:1]@(0,1)')]
        gens = [('H', ('XI',)), ('H', ('IY',)), ('S', ('XI',)), ('S', ('ZZ',)),
                ('C', ('XI', 'YI')), ('A', ('XI', 'YI')), ('A', ('IX', 'IY')),  # amplitude-damping-like terms
                ('C', ('XI', 'YZ')), ('A', ('XI', 'YZ'))]
        tensors = encoding.error_generator_tensors(circuits, gens, pspec, include_spam=True, process_num=1)
        alphas, probabilities = tensors['alphas'], tensors['probabilities']
        max_depth = max(c.depth for c in circuits)
        self.assertEqual(alphas.shape, (len(circuits), 4, max_depth + 2, len(gens)))

        eps = 1e-6
        for ci, circuit in enumerate(circuits):
            p0 = self._dense_spam_model_probabilities(circuit, 2, {})
            self.assertTrue(np.allclose(p0, probabilities[ci], atol=1e-10))
            # rows of the dense model: 0 = prep, 1..depth = layers, depth + 1 = measurement
            # rows of the tensors:     0 = prep, 1..depth = layers, max_depth + 1 = measurement
            for dense_row, tensor_row in [(0, 0), (1, 1), (circuit.depth, circuit.depth),
                                          (circuit.depth + 1, max_depth + 1)]:
                for j, g in enumerate(gens):
                    plus = self._dense_spam_model_probabilities(circuit, 2, {dense_row: [(eps, g)]})
                    minus = self._dense_spam_model_probabilities(circuit, 2, {dense_row: [(-eps, g)]})
                    derivative = (plus - minus) / (2 * eps)
                    self.assertTrue(np.allclose(alphas[ci, :, tensor_row, j], derivative, atol=1e-6),
                                    f"circuit {ci}, row {tensor_row}, generator {g}: "
                                    f"{alphas[ci, :, tensor_row, j]} vs {derivative}")
            # padding rows (between the last layer and the measurement row) contribute nothing
            for r in range(circuit.depth + 1, max_depth + 1):
                self.assertTrue(np.all(alphas[ci, :, r, :] == 0))

    def test_spam_rows_without_spam_unchanged(self):
        # include_spam=True must leave the circuit-layer rows identical to include_spam=False.
        pspec = _ProcessorSpec(2, ['Gxpi2', 'Gypi2', 'Gcphase'], {}, {'Gcphase': [(0, 1)]},
                                geometry="line", qubit_labels=[0, 1])
        circuits = [Circuit('[Gxpi2:0Gypi2:1]Gcphase:0:1@(0,1)'), Circuit('[Gypi2:0]@(0,1)')]
        gens = [('H', ('XI',)), ('S', ('IX',)), ('A', ('XI', 'YZ'))]
        idx0, sg0 = encoding.error_propagation_tensors(circuits, gens, pspec)
        idx1, sg1 = encoding.error_propagation_tensors(circuits, gens, pspec, include_spam=True)
        self.assertEqual(idx1.shape, (2, idx0.shape[1] + 2, len(gens)))
        self.assertTrue(np.array_equal(idx1[:, 1:-1], idx0) and np.array_equal(sg1[:, 1:-1], sg0))
        # measurement errors are not propagated: index of the generator itself
        expected = [errgentools.error_generator_index(t, p) for t, p in gens]
        self.assertTrue(np.array_equal(idx1[:, -1], np.array([expected, expected])))

    def test_encoder_with_spam(self):
        pspec = _ProcessorSpec(3, ['Gxpi2', 'Gcphase'], {}, {'Gcphase': [(0, 1), (1, 2)]},
                                geometry="line", qubit_labels=[0, 1, 2])
        plain = encoding.StandardCircuitEncoder(pspec)
        encoder = encoding.StandardCircuitEncoder(pspec, include_spam=True)
        ng = len(encoder.gate_indexing)
        self.assertEqual(encoder.length, ng + 6)
        self.assertEqual(encoder.depth(4), 6)
        circ = Circuit('[Gxpi2:0Gcphase:1:2]Gxpi2:1@(0,1,2)')
        enc = encoder(circ, padded_depth=3)
        self.assertEqual(enc.shape, (5, ng + 6))
        self.assertTrue(np.array_equal(enc[0], [0] * ng + [1, 1, 1, 0, 0, 0]))       # preparation row
        self.assertTrue(np.array_equal(enc[-1], [0] * ng + [0, 0, 0, 1, 1, 1]))      # measurement row
        self.assertTrue(np.array_equal(enc[1:3, :ng], plain(circ)))                  # circuit layers
        self.assertTrue(np.all(enc[1:4, ng:] == 0) and np.all(enc[3] == 0))          # padding row
        # snipper windows include the preparation/measurement indicators of their qubits
        self.assertEqual(encoder.indices_for_qubits([2]), plain.indices_for_qubits([2]) + [ng + 2, ng + 5])
        # Regression test: circuits_to_tensor used to pass the total encoding depth (including the
        # initialization/measurement rows) as the encoder's layer-padding depth, which broke any
        # encoder with non-empty initialization/measurement encodings.
        circs = [circ, Circuit('Gxpi2:2@(0,1,2)')]
        tensor = encoding.circuits_to_tensor(circs, encoder)
        self.assertEqual(tensor.shape, (2, 2 + 2, ng + 6))
        self.assertTrue(np.array_equal(tensor[0], encoder(circ)))
        self.assertTrue(np.array_equal(tensor[1, -1], enc[-1]) and np.all(tensor[1, 2] == 0))

    def test_qpann_forward_and_fit_with_spam(self):
        # End-to-end: SPAM-aware encoder + tensors -> QPANN forward pass and training, with an
        # A-type (non-unital) generator for asymmetric readout error.
        pspec = _ProcessorSpec(2, ['Gxpi2', 'Gypi2', 'Gcphase'], {}, {'Gcphase': [(0, 1)]},
                                geometry="line", qubit_labels=[0, 1])
        circuits = [Circuit('[Gxpi2:0Gypi2:1]Gcphase:0:1@(0,1)'), Circuit('[Gypi2:0][Gxpi2:1]@(0,1)'),
                    Circuit('Gcphase:0:1@(0,1)')]
        gens = [('H', ('XI',)), ('S', ('XI',)), ('S', ('IX',)), ('A', ('XI', 'YI'))]
        tensors = encoding.error_generator_tensors(circuits, gens, pspec, include_spam=True, process_num=1)
        encoder = encoding.StandardCircuitEncoder(pspec, include_spam=True)
        circuits_tensor = encoding.circuits_to_tensor(circuits, encoder)
        self.assertEqual(circuits_tensor.shape[1], tensors['alphas'].shape[2])   # rows line up
        adjacency_matrix = snippers.undirected_adjacency_matrix_from_edges([(0, 1)], [0, 1])
        snipper = snippers.layer_snipper_from_qubit_graph(gens, encoder, adjacency_matrix, hops=0)
        model = qpanns.QPANN(encoder.length, gens, snipper)
        x = [circuits_tensor, tensors['alphas'], tensors['probabilities']]
        output = model(x)
        self.assertEqual(tuple(output.shape), (len(circuits), 4))
        initial_weights = [w.numpy().copy() for w in model.trainable_variables]
        model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=1e-1), loss='mse')
        model.fit(x, tensors['probabilities'] + 0.01, epochs=2, verbose=0)
        self.assertTrue(any(not np.allclose(w0, w1.numpy()) for w0, w1 in zip(initial_weights, model.trainable_variables)))

    def test_spam_empty_circuit_and_unexpanded_subcircuits(self):
        # Regression test: (1) a depth-0 (empty) circuit (prepare |00>, apply no gates, measure)
        # used to return None from convert_to_stim_tableau() and crash error_generator_tensors,
        # and returned a 1D (0,)-shaped array from circuit_error_propagation_matrices when
        # include_spam=False; (2) a circuit with unexpanded subcircuits (depth != num_layers)
        # was expanded in CircuitEncoder.__call__ but not in circuit_error_propagation_matrices
        # or _get_tableau.
        pspec = _ProcessorSpec(2, ['Gxpi2', 'Gypi2', 'Gcphase'], {}, {'Gcphase': [(0, 1)]},
                                geometry="line", qubit_labels=[0, 1])
        c_empty = Circuit([], line_labels=[0, 1])
        c_sub = Circuit('([Gxpi2:0][Gypi2:1])^2@(0,1)', expand_subcircuits=False)
        c_exp = c_sub.expand_subcircuits()
        gens = [('H', ('XI',)), ('S', ('XI',)), ('S', ('IX',)), ('A', ('XI', 'YI'))]

        encoder = encoding.StandardCircuitEncoder(pspec, include_spam=True)
        # Depth-0 circuit with include_spam=True has 2 rows (prep and meas) and matches dense simulation
        t_empty = encoding.error_generator_tensors([c_empty], gens, pspec, include_spam=True, process_num=1)
        x_empty = encoding.circuits_to_tensor([c_empty], encoder)
        self.assertEqual(x_empty.shape, (1, 2, encoder.length))
        self.assertEqual(t_empty['alphas'].shape, (1, 4, 2, len(gens)))
        np.testing.assert_allclose(t_empty['probabilities'][0], [1., 0., 0., 0.])
        eps = 1e-6
        for row in (0, 1):
            for j, g in enumerate(gens):
                plus = self._dense_spam_model_probabilities(c_empty, 2, {row: [(eps, g)]})
                minus = self._dense_spam_model_probabilities(c_empty, 2, {row: [(-eps, g)]})
                np.testing.assert_allclose(t_empty['alphas'][0, :, row, j], (plus - minus) / (2 * eps), atol=1e-6)

        # Depth-0 circuit with include_spam=False and in a mixed-depth batch (both concise and matrix)
        t_no_spam = encoding.error_generator_tensors([c_empty, c_exp], gens[:3], pspec,
                                                      include_spam=False, alpha_representation='matrix')
        self.assertEqual(t_no_spam['indices'].shape, (2, c_exp.depth, 3))
        self.assertTrue(np.all(t_no_spam['signs'][0] == 0))

        # Unexpanded subcircuit produces identical encodings and propagation/alpha tensors to expanded
        for inc_spam in (False, True):
            enc_i = encoding.StandardCircuitEncoder(pspec, include_spam=inc_spam)
            np.testing.assert_array_equal(encoding.circuits_to_tensor([c_sub], enc_i),
                                          encoding.circuits_to_tensor([c_exp], enc_i))
            t_sub = encoding.error_generator_tensors([c_sub], gens, pspec, include_spam=inc_spam, process_num=1)
            t_ref = encoding.error_generator_tensors([c_exp], gens, pspec, include_spam=inc_spam, process_num=1)
            for k in ('indices', 'signs', 'probabilities', 'alphas'):
                np.testing.assert_array_equal(t_sub[k], t_ref[k])

    def test_snipper_nonstandard_qubit_labels_with_spam(self):
        # Regression test: layer_snipper_from_qubit_graph passed positional indices (0..n-1)
        # from qubits_within_hops directly to encoder.indices_for_qubits, which expects actual
        # qubit labels from pspec.qubit_labels. That returned empty snippers for string labels
        # (e.g. ['Q0', 'Q1']) and swapped qubits for reordered integer labels (e.g. [1, 0]).
        pspec_str = _ProcessorSpec(2, ['Gxpi2', 'Gcphase'], {}, {'Gcphase': [('Q0', 'Q1')]},
                                    qubit_labels=['Q0', 'Q1'])
        enc_str = encoding.StandardCircuitEncoder(pspec_str, include_spam=True)
        snip_str = snippers.layer_snipper_from_qubit_graph([('H', ('XI',)), ('S', ('IX',))],
                                                            enc_str, pspec_str, hops=0)
        self.assertEqual(snip_str[0], enc_str.indices_for_qubits(['Q0']))
        self.assertEqual(snip_str[1], enc_str.indices_for_qubits(['Q1']))

        pspec_rev = _ProcessorSpec(2, ['Gxpi2', 'Gcphase'], {}, {'Gcphase': [(1, 0)]},
                                    qubit_labels=[1, 0])
        enc_rev = encoding.StandardCircuitEncoder(pspec_rev, include_spam=True)
        snip_rev = snippers.layer_snipper_from_qubit_graph([('H', ('XI',)), ('S', ('IX',))],
                                                            enc_rev, pspec_rev, hops=0)
        # Position 0 in Pauli string 'XI' corresponds to pspec_rev.qubit_labels[0] == 1
        self.assertEqual(snip_rev[0], enc_rev.indices_for_qubits([1]))
        self.assertEqual(snip_rev[1], enc_rev.indices_for_qubits([0]))

    @staticmethod
    def _dense_pauli_expectations(circuit, num_qubits, layer_rates, paulis):
        """Exact <P> for each Pauli in `paulis` after `circuit`, with error generator layers exp(L_l)
        after each layer l; `layer_rates` maps l -> list of (rate, (type, paulis))."""
        from scipy.linalg import expm
        from pygsti.baseobjs.basis import BuiltinBasis
        from pygsti.tools.optools import create_elementary_errorgen_nqudit, state_to_dmvec
        basis_1q = BuiltinBasis('PP', 4)
        d = 2 ** num_qubits
        rho = state_to_dmvec(np.eye(d)[:, 0].astype(complex))
        for l, tab in enumerate(circuit.convert_to_stim_tableau_layers()):
            U = tab.to_unitary_matrix(endian='big')
            L = np.zeros((d * d, d * d), complex)
            for rate, (typ, labels) in layer_rates.get(l, []):
                L += rate * create_elementary_errorgen_nqudit(typ, labels, basis_1q, normalize=False, sparse=False,
                                                               tensorprod_basis=False)
            rho = expm(L) @ (np.kron(U, U.conj()) @ rho)
        # kron(U, U.conj()) acts on the row-stacked vectorization of rho, so un-stack row-major
        # (column-major would give rho^T, flipping the sign of <P> for P with an odd number of Y's).
        rho_mat = rho.reshape(d, d)
        return np.array([np.real(np.trace(stim.PauliString(p).to_unitary_matrix(endian='big') @ rho_mat)) for p in paulis])

    def test_pauli_expectation_tensors_match_dense_simulation(self):
        # Ideal Pauli expectation values and their first-order sensitivities to every layer's error
        # generator rates must match a dense density-matrix simulation (central finite differences),
        # for all four generator types (incl. same-qubit and cross-qubit 'C'/'A' pairs) and all
        # 15 non-identity two-qubit Pauli observables, including the signs of 'H' sensitivities.
        pspec = _ProcessorSpec(2, ['Gxpi2', 'Gypi2', 'Gcphase'], {}, {'Gcphase': [(0, 1)]},
                                geometry="line", qubit_labels=[0, 1])
        circuits = [Circuit('[Gxpi2:0Gypi2:1]Gcphase:0:1[Gxpi2:1Gypi2:0]@(0,1)'),
                    Circuit('[Gypi2:0][Gcphase:0:1][Gxpi2:0]@(0,1)')]
        gens = [('H', ('XI',)), ('H', ('ZY',)), ('S', ('XI',)), ('S', ('ZZ',)),
                ('C', ('XI', 'YI')), ('A', ('XI', 'YI')), ('C', ('IY', 'XI')), ('A', ('IY', 'XI'))]
        paulis = [''.join(p) for p in itertools.product('IXYZ', repeat=2)][1:]
        T = encoding.error_generator_tensors(circuits, gens, pspec, pauli_observables=paulis, process_num=1)
        self.assertNotIn('probabilities', T)
        self.assertEqual(T['alphas'].shape, (2, 15, 3, len(gens)))
        eps = 1e-6
        for ci, circuit in enumerate(circuits):
            # atol: stim's to_unitary_matrix is single precision (1/sqrt(2) rounded at ~1e-7)
            np.testing.assert_allclose(T['expectations'][ci],
                                       self._dense_pauli_expectations(circuit, 2, {}, paulis), atol=1e-6)
            for layer in range(circuit.depth):
                for j, g in enumerate(gens):
                    plus = self._dense_pauli_expectations(circuit, 2, {layer: [(eps, g)]}, paulis)
                    minus = self._dense_pauli_expectations(circuit, 2, {layer: [(-eps, g)]}, paulis)
                    np.testing.assert_allclose(T['alphas'][ci, :, layer, j], (plus - minus) / (2 * eps), atol=1e-6,
                                               err_msg=f"circuit {ci}, layer {layer}, generator {g}")

    def test_pauli_observables_per_circuit_and_validation(self):
        pspec = _ProcessorSpec(2, ['Gxpi2', 'Gypi2'], {}, {}, geometry="line", qubit_labels=[0, 1])
        circuits = [Circuit('[Gxpi2:0Gypi2:1]@(0,1)'), Circuit('[Gypi2:0][Gxpi2:1]@(0,1)')]
        gens = [('H', ('XI',)), ('S', ('IZ',))]
        shared = encoding.error_generator_tensors(circuits, gens, pspec, pauli_observables=['ZI', 'XY'], process_num=1)
        per = encoding.error_generator_tensors(circuits, gens, pspec, process_num=1,
                                               pauli_observables=[['ZI', 'XY'], [stim.PauliString('XY'), 'ZI']])
        # per-circuit lists: circuit 1's observables are circuit 0's in reverse order
        np.testing.assert_allclose(per['expectations'][0], shared['expectations'][0])
        np.testing.assert_allclose(per['expectations'][1], shared['expectations'][1][::-1])
        np.testing.assert_allclose(per['alphas'][1], shared['alphas'][1][::-1])
        with self.assertRaises(ValueError):    # wrong number of per-circuit lists
            encoding.error_generator_tensors(circuits, gens, pspec, pauli_observables=[['ZI']], process_num=1)
        with self.assertRaises(ValueError):    # ragged per-circuit lists
            encoding.error_generator_tensors(circuits, gens, pspec, pauli_observables=[['ZI'], ['ZI', 'XX']], process_num=1)
        with self.assertRaises(ValueError):    # wrong number of qubits
            encoding.error_generator_tensors(circuits, gens, pspec, pauli_observables=['ZII'], process_num=1)
        with self.assertRaises(ValueError):    # signed observable
            encoding.error_generator_tensors(circuits, gens, pspec, pauli_observables=[stim.PauliString('-ZI')], process_num=1)
        with self.assertRaises(NotImplementedError):
            encoding.error_generator_tensors(circuits, gens, pspec, alpha_representation='matrix', pauli_observables=['ZI'])

    def test_qpann_forward_and_fit_with_pauli_observables(self):
        pspec = _ProcessorSpec(2, ['Gxpi2', 'Gypi2', 'Gcphase'], {}, {'Gcphase': [(0, 1)]},
                                geometry="line", qubit_labels=[0, 1])
        circuits = [Circuit('[Gxpi2:0Gypi2:1]Gcphase:0:1@(0,1)'), Circuit('[Gypi2:0][Gxpi2:1]@(0,1)'),
                    Circuit('Gcphase:0:1[Gxpi2:0]@(0,1)')]
        gens = [('H', ('XI',)), ('S', ('IX',)), ('A', ('XI', 'YI'))]
        observables = ['ZI', 'IZ', 'ZZ', 'XY', 'YX']
        tensors = encoding.error_generator_tensors(circuits, gens, pspec, pauli_observables=observables, process_num=1)
        encoder = encoding.StandardCircuitEncoder(pspec)
        circuits_tensor = encoding.circuits_to_tensor(circuits, encoder)
        adjacency_matrix = snippers.undirected_adjacency_matrix_from_edges([(0, 1)], [0, 1])
        snipper = snippers.layer_snipper_from_qubit_graph(gens, encoder, adjacency_matrix, hops=1)
        model = qpanns.QPANN(encoder.length, gens, snipper)
        x = [circuits_tensor, tensors['alphas'], tensors['expectations']]
        output = model(x)
        self.assertEqual(tuple(output.shape), (len(circuits), len(observables)))
        initial_weights = [w.numpy().copy() for w in model.trainable_variables]
        model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=1e-1), loss='mse')
        model.fit(x, tensors['expectations'] * 0.98, epochs=2, verbose=0)
        self.assertTrue(any(not np.allclose(w0, w1.numpy()) for w0, w1 in zip(initial_weights, model.trainable_variables)))

    def test_pauli_observables_with_spam(self):
        # Pauli observables combined with SPAM modelling: the state-preparation row (0), the layer
        # rows and the measurement row (last) must give the exact first-order sensitivity of every
        # Pauli expectation value, checked against central finite differences of a dense simulation
        # with error generator layers after state preparation and before an ideal Pauli measurement.
        from scipy.linalg import expm
        from pygsti.baseobjs.basis import BuiltinBasis
        from pygsti.tools.optools import create_elementary_errorgen_nqudit, state_to_dmvec
        basis_1q = BuiltinBasis('PP', 4)
        pspec = _ProcessorSpec(2, ['Gxpi2', 'Gypi2', 'Gcphase'], {}, {'Gcphase': [(0, 1)]},
                                geometry="line", qubit_labels=[0, 1])
        circuits = [Circuit('[Gxpi2:0Gypi2:1]Gcphase:0:1[Gxpi2:1Gypi2:0]@(0,1)'),
                    Circuit('[Gypi2:0][Gcphase:0:1]@(0,1)'),
                    Circuit([], line_labels=[0, 1])]
        gens = [('H', ('XI',)), ('H', ('ZY',)), ('S', ('XI',)), ('S', ('ZZ',)),
                ('C', ('XI', 'YI')), ('A', ('XI', 'YI')), ('A', ('IX', 'IY')), ('A', ('IY', 'XI'))]
        paulis = [''.join(p) for p in itertools.product('IXYZ', repeat=2)][1:]
        pauli_matrices = [stim.PauliString(p).to_unitary_matrix(endian='big') for p in paulis]

        def expectations(circuit, rows):
            # rows: 0 = after state preparation, 1..depth = after each layer, depth + 1 = before measurement
            def gen(r):
                L = np.zeros((16, 16), complex)
                for rate, (typ, labels) in rows.get(r, []):
                    L += rate * create_elementary_errorgen_nqudit(typ, labels, basis_1q, normalize=False, sparse=False,
                                                                   tensorprod_basis=False)
                return expm(L)
            rho = gen(0) @ state_to_dmvec(np.eye(4)[:, 0].astype(complex))
            layers = circuit.convert_to_stim_tableau_layers() if circuit.depth > 0 else []
            for l, tab in enumerate(layers):
                U = tab.to_unitary_matrix(endian='big')
                rho = gen(l + 1) @ (np.kron(U, U.conj()) @ rho)
            rho_mat = (gen(circuit.depth + 1) @ rho).reshape(4, 4)
            return np.array([np.real(np.trace(P @ rho_mat)) for P in pauli_matrices])

        T = encoding.error_generator_tensors(circuits, gens, pspec, include_spam=True, pauli_observables=paulis,
                                             process_num=1)
        max_depth = max(c.depth for c in circuits)
        self.assertEqual(T['alphas'].shape, (len(circuits), 15, max_depth + 2, len(gens)))
        # the circuit-layer rows are those obtained without SPAM
        T0 = encoding.error_generator_tensors(circuits, gens, pspec, pauli_observables=paulis, process_num=1)
        np.testing.assert_array_equal(T['alphas'][:, :, 1:-1], T0['alphas'])
        np.testing.assert_array_equal(T['expectations'], T0['expectations'])
        eps = 1e-6
        for ci, circuit in enumerate(circuits):
            np.testing.assert_allclose(T['expectations'][ci], expectations(circuit, {}), atol=1e-6)
            for dense_row, tensor_row in [(0, 0), (circuit.depth + 1, max_depth + 1)]:
                for j, g in enumerate(gens):
                    derivative = (expectations(circuit, {dense_row: [(eps, g)]})
                                  - expectations(circuit, {dense_row: [(-eps, g)]})) / (2 * eps)
                    np.testing.assert_allclose(T['alphas'][ci, :, tensor_row, j], derivative, atol=1e-6,
                                               err_msg=f"circuit {ci}, row {tensor_row}, generator {g}")
            # padding rows (between the last layer and the measurement row) contribute nothing
            self.assertTrue(np.all(T['alphas'][ci, :, circuit.depth + 1:max_depth + 1] == 0))

        # End to end: SPAM-aware encoder + Pauli tensors -> QPANN forward pass
        encoder = encoding.StandardCircuitEncoder(pspec, include_spam=True)
        circuits_tensor = encoding.circuits_to_tensor(circuits, encoder)
        self.assertEqual(circuits_tensor.shape[1], T['alphas'].shape[2])
        adjacency_matrix = snippers.undirected_adjacency_matrix_from_edges([(0, 1)], [0, 1])
        snipper = snippers.layer_snipper_from_qubit_graph(gens, encoder, adjacency_matrix, hops=0)
        model = qpanns.QPANN(encoder.length, gens, snipper)
        output = model([circuits_tensor, T['alphas'], T['expectations']])
        self.assertEqual(tuple(output.shape), (len(circuits), 15))

    def test_errgentools_pauli_alphabet(self):
        # Default alphabet is unchanged.
        self.assertEqual(errgentools.up_to_weight_k_error_gens(2, 3, ['H', 'S', 'C', 'A']),
                         errgentools.up_to_weight_k_error_gens(2, 3, ['H', 'S', 'C', 'A'], pauli_alphabet='XYZ'))
        # Z-only: every Pauli is Z-type; counts are the weight-<=2 supports times 1 letter each.
        paulis = errgentools.up_to_weight_k_paulis(2, 3, pauli_alphabet='Z')
        self.assertEqual(sorted(paulis), sorted(['ZII', 'IZI', 'IIZ', 'ZZI', 'ZIZ', 'IZZ']))
        pairs = errgentools.up_to_weight_k_pauli_pairs(1, 2, pauli_alphabet='Z')
        self.assertEqual(pairs, [])                    # weight-1 supports admit no distinct Z-only pair
        pairs = errgentools.up_to_weight_k_pauli_pairs(2, 2, pauli_alphabet='Z')
        self.assertEqual(sorted(pairs), sorted([('IZ', 'ZI'), ('IZ', 'ZZ'), ('ZI', 'ZZ')]))
        # Alphabet order does not matter; results are a subset of the full alphabet's.
        xz = errgentools.up_to_weight_k_error_gens(2, 3, ['H', 'C'], pauli_alphabet='ZX')
        self.assertEqual(xz, errgentools.up_to_weight_k_error_gens(2, 3, ['H', 'C'], pauli_alphabet='XZ'))
        full = set(errgentools.up_to_weight_k_error_gens(2, 3, ['H', 'C']))
        self.assertTrue(set(xz) < full)
        self.assertTrue(all('Y' not in p for _, labels in xz for p in labels))
        # Qubit-graph variants honour the alphabet too.
        graph_gens = errgentools.up_to_weight_k_error_gens_from_qubit_graph(
            2, 3, np.array([[0, 1, 0], [1, 0, 1], [0, 1, 0]]), 1, egtypes=['S', 'A'], pauli_alphabet='Z')
        self.assertTrue(len(graph_gens) > 0 and all(set(p) <= {'I', 'Z'} for _, labels in graph_gens for p in labels))
        for bad in ('', 'XX', 'XW', 'I'):
            with self.assertRaises(ValueError):
                errgentools.up_to_weight_k_paulis(2, 3, pauli_alphabet=bad)

    def test_definite_outcome_hamiltonian_alpha_is_zero(self):
        # Regression test for a dead-code bug in `encoding._circuit_loop_probs`: it used to
        # contain
        #     if egtype == 'H' and (isclose(probabilities[l], 0.) or isclose(probabilities[l], 1.)):
        #         alpha = 0
        #     alpha = scale * alpha_coefficient(...)   # <- ran unconditionally, clobbering the above
        # so the special case never took effect. The special case is physically motivated: a
        # bitstring whose ideal probability is already exactly 0 or 1 (a "definite outcome")
        # must have zero first-order sensitivity to a Hamiltonian ('H'-type) error, because a
        # Hamiltonian rate can have either sign and the probability is bounded to [0, 1] -- if
        # the derivative were nonzero, the probability would leave [0, 1] for one sign of the
        # rate. (This argument doesn't apply to 'S'-type/stochastic rates, which are physically
        # constrained to be non-negative, so the fixed code only special-cases 'H'.)
        #
        # It was checked empirically (see git history/PR discussion) that `alpha_coefficient`
        # already independently evaluates to exactly 0 in this regime -- so this fix does not
        # change any previously-computed alpha values -- but it is still a real, worthwhile fix:
        # it removes confusing dead code, and it skips a real (and, for near-deterministic
        # circuits, often substantial) amount of otherwise-unnecessary computation, since
        # `alpha_coefficient` is not cheap and definite-outcome bitstrings are extremely common
        # for the high-fidelity circuits this codebase targets.
        pspec = _ProcessorSpec(2, ['Gxpi2', 'Gypi2'], {}, {}, geometry="line", qubit_labels=[0, 1])
        # Two full-pi rotations on each qubit: a deterministic bit flip, |00> -> |11> w.p. 1.
        circuit = Circuit('[Gxpi2:0Gxpi2:1][Gxpi2:0Gxpi2:1]@(0,1)')
        modelled_error_generators = [('H', ('XI',)), ('H', ('IX',)), ('S', ('XI',))]

        tensors = encoding.error_generator_tensors([circuit], modelled_error_generators, pspec,
                                                     alpha_representation='concise')
        probabilities, alphas = tensors['probabilities'], tensors['alphas']
        np.testing.assert_allclose(probabilities, [[0., 0., 0., 1.]])

        # Every bitstring here is a definite outcome (probability exactly 0 or 1), so every
        # 'H'-type generator's alpha should be exactly 0 for every bitstring and every layer.
        hamiltonian_columns = [j for j, eg in enumerate(modelled_error_generators) if eg[0] == 'H']
        for l in range(probabilities.shape[1]):
            for j in hamiltonian_columns:
                np.testing.assert_array_equal(alphas[0, l, :, j], 0.0)

        # Confirm the short-circuit is real (not just numerically inconsequential): with every
        # bitstring at a definite outcome, `alpha_coefficient` should never actually be called
        # for the 'H'-type generators.
        nbit_strings = ['00', '01', '10', '11']
        call_indices = []
        original_alpha_coefficient = encoding.alpha_coefficient

        def _counting_alpha_coefficient(i, *args, **kwargs):
            call_indices.append(i)
            return original_alpha_coefficient(i, *args, **kwargs)

        encoding.alpha_coefficient = _counting_alpha_coefficient
        try:
            encoding._circuit_loop_probs(circuit, tensors['indices'][0], nbit_strings, 2)
        finally:
            encoding.alpha_coefficient = original_alpha_coefficient

        hamiltonian_indices = {errgentools.error_generator_index(*eg)
                                for eg in modelled_error_generators if eg[0] == 'H'}
        self.assertFalse(any(i in hamiltonian_indices for i in call_indices))

    def test_regression_prior_axis_fix(self):
        # Regression test for Fix A: error_propagation_tensors 'prior_*' axis bug
        pspec = _ProcessorSpec(2, ['Gxpi2', 'Gypi2', 'Gcphase'], {}, {'Gcphase': [(0, 1)]},
                                geometry="line", qubit_labels=[0, 1])
        circuits = [Circuit('[Gxpi2:0Gypi2:1]Gcphase:0:1[Gxpi2:1Gypi2:0]@(0,1)'),
                    Circuit('[Gypi2:0][Gcphase:0:1][Gxpi2:1]@(0,1)')]
        base_gens = [('H', ('XI',)), ('S', ('IX',))]
        new_gens = [('S', ('ZI',))]
        full_gens = base_gens + new_gens

        indices_full, signs_full = encoding.error_propagation_tensors(circuits, full_gens, pspec)
        indices_base, signs_base = encoding.error_propagation_tensors(circuits, base_gens, pspec)
        indices_inc, signs_inc = encoding.error_propagation_tensors(
            circuits, new_gens, pspec, prior_error_generators=base_gens,
            prior_indices=indices_base, prior_signs=signs_base)
        self.assertTrue(np.array_equal(indices_inc, indices_full))
        self.assertTrue(np.array_equal(signs_inc, signs_full))

    def test_regression_reversed_indexing_fix(self):
        # Regression test for Fix B: reversed-qubit-indexing in graph-locality helpers
        # Star graph adjacency matrix: center 0 connected to leaves 1,2,3; leaves not connected
        # to each other.
        A_star = np.array([[0, 1, 1, 1],
                            [1, 0, 0, 0],
                            [1, 0, 0, 0],
                            [1, 0, 0, 0]])
        out = errgentools.up_to_weight_k_paulis_from_qubit_graph(2, 4, A_star, num_hops=1)
        supports = set(frozenset(i for i, c in enumerate(s) if c != 'I') for s in out if s.count('I') == 2)
        # Real edges are {0,1}, {0,2}, {0,3} (star centered on 0).
        # Pre-fix code wrongly returned {1,3}, {2,3}, {0,3} because L-index 0 mapped to string index 3 (n-1-0).
        expected = {frozenset({0, 1}), frozenset({0, 2}), frozenset({0, 3})}
        self.assertEqual(supports, expected)

    def test_regression_layer_snipper_typo_fix(self):
        # Regression test for Fix C: CircuitToErrorRatesEinSum get_config layer_snipper typo
        layer = qpanns.CircuitToErrorRatesEinSum(snipper=[[0, 1]], modelled_error_generators=[('H', ('IX',))])
        config = layer.get_config()
        self.assertEqual(config['layer_snipper'], [[0, 1]])

    def test_regression_padded_depth_validation_fix(self):
        # Regression test for Fix D: padded_depth < circuit.depth validation check
        pspec = _ProcessorSpec(2, ['Gxpi2', 'Gypi2'], {}, {}, geometry="line", qubit_labels=[0, 1])
        encoder = encoding.StandardCircuitEncoder(pspec)
        circuit = Circuit('[Gxpi2:0][Gxpi2:0]@(0,1)')  # depth 2
        with self.assertRaises(ValueError):
            encoder(circuit, padded_depth=1)


class GraphMLIntegrationTester(unittest.TestCase):
    # Reference data for a 4-qubit line graph 0-1-2-3, used by several tests below.
    LINE4_EDGES = [(0, 1), (1, 2), (2, 3)]
    LINE4_ADJACENCY = np.array([[0, 1, 0, 0], [1, 0, 1, 0], [0, 1, 0, 1], [0, 0, 1, 0]])

    def test_missing_required_graph_args_raise(self):
        # qubit_graph/num_hops (errgentools) and qubit_graph/hops (snippers) are required
        # arguments with a clear error message if omitted.
        adj = np.array([[0, 1], [1, 0]])
        with self.assertRaises(TypeError):
            errgentools.up_to_weight_k_error_gens_from_qubit_graph(1, 2, num_hops=1)  # missing qubit_graph
        with self.assertRaises(TypeError):
            errgentools.up_to_weight_k_error_gens_from_qubit_graph(1, 2, adj)  # missing num_hops

        pspec = _ProcessorSpec(2, ['{idle}', 'Gx', 'Gy'], {}, {}, geometry="line")
        encoder = encoding.StandardCircuitEncoder(pspec)
        error_generators = [('H', ('IX',))]
        with self.assertRaises(TypeError):
            snippers.layer_snipper_from_qubit_graph(error_generators, encoder, hops=1)  # missing qubit_graph
        with self.assertRaises(TypeError):
            snippers.layer_snipper_from_qubit_graph(error_generators, encoder, adj)  # missing hops

    def test_isolated_qubit_snipper_fix(self):
        # Qubit 2 has no edges. Previously, for hops >= 1, an isolated qubit's own index was
        # incorrectly DROPPED from its own "within hops" list: the old code's local Laplacian
        # `D - A` has a zero diagonal entry for a degree-0 qubit, so `L**hops` was zero there
        # too, even though a qubit is trivially "within any number of hops of itself".
        pspec = _ProcessorSpec(3, ['{idle}', 'Gx', 'Gy'], {}, {}, geometry="line", qubit_labels=[0, 1, 2])
        encoder = encoding.StandardCircuitEncoder(pspec)
        adj = np.array([[0, 1, 0], [1, 0, 0], [0, 0, 0]])  # edge (0,1); qubit 2 isolated
        error_generators = [('H', ('IIX',))]  # acts on the isolated qubit (2) only
        for hops in (0, 1, 2):
            snip = snippers.layer_snipper_from_qubit_graph(error_generators, encoder, adj, hops)
            expected = encoder.indices_for_qubits([2])
            self.assertEqual(snip[0], expected, f"failed for hops={hops}")

    def test_all_backends_agree(self):
        # The same 4-qubit line graph, expressed via a raw adjacency matrix, a networkx graph,
        # an igraph graph, and a graph_tool graph, must all produce identical
        # `modelled_error_generators` and identical snippers.
        qubit_labels = [0, 1, 2, 3]
        G_nx = graphtools.qubit_graph_from_edges(self.LINE4_EDGES, qubit_labels)

        graph_inputs = {
            'adjacency': self.LINE4_ADJACENCY,
            'networkx': G_nx,
        }
        if IGRAPH_IMPORTED:
            graph_inputs['igraph'] = igraph.Graph(n=4, edges=self.LINE4_EDGES)
        if GRAPH_TOOL_IMPORTED:
            g = graph_tool.Graph(directed=False)
            g.add_vertex(4)
            g.add_edge_list(self.LINE4_EDGES)
            graph_inputs['graph_tool'] = g

        results = {
            name: errgentools.up_to_weight_k_error_gens_from_qubit_graph(2, 4, g, 1, egtypes=['H', 'S'])
            for name, g in graph_inputs.items()
        }
        reference = results['adjacency']
        for name, result in results.items():
            self.assertEqual(result, reference, f"modelled_error_generators mismatch for backend {name!r}")

        pspec = _ProcessorSpec(4, ['{idle}', 'Gx', 'Gy'], {}, {'Gcphase': self.LINE4_EDGES},
                                qubit_labels=qubit_labels)
        encoder = encoding.StandardCircuitEncoder(pspec)
        snip_results = {
            name: snippers.layer_snipper_from_qubit_graph(reference, encoder, g, 1)
            for name, g in graph_inputs.items()
        }
        snip_reference = snip_results['adjacency']
        for name, result in snip_results.items():
            self.assertEqual(result, snip_reference, f"snipper mismatch for backend {name!r}")


if __name__ == '__main__':
    unittest.main()
