"""Methods for encoding circuits into arrays and creating other circuit-derived tensors for QPANNs.

This module provides:
  * Circuit encoders that map `pygsti.circuits.Circuit` objects to fixed-shape numpy arrays.
  * Utilities for batching circuits into tensors.
  * Utilities for computing error-propagation tensors and first-order probability correction
    coefficients (alpha-like quantities) used by QPANN models.

The core idea is to represent a circuit as a depth-by-features array, then compute additional
tensors that describe how error generators propagate through the circuit and how they affect
measurement outcome probabilities in a first-order approximation.
"""

#***************************************************************************************************
# Copyright 2015, 2019, 2026 National Technology & Engineering Solutions of Sandia, LLC (NTESS).
# Under the terms of Contract DE-NA0003525 with NTESS, the U.S. Government retains certain rights
# in this software.
# Licensed under the Apache License, Version 2.0 (the "License"); you may not use this file except
# in compliance with the License.  You may obtain a copy of the License at
# http://www.apache.org/licenses/LICENSE-2.0 or in the LICENSE file in the root pyGSTi directory.
#***************************************************************************************************

import numpy as _np
import itertools as _itertools
import stim as _stim
from pygsti.errorgenpropagation import errorpropagator as _ep
from pygsti.errorgenpropagation import localstimerrorgen as _lseg
from pygsti.extras.ml import errgentools as _tools
from pygsti.tools import errorgenpropagation as _egptools
from pygsti.circuits import Circuit as _Circuit
import tqdm
from multiprocessing import Pool
from typing import TYPE_CHECKING, cast, Any

if TYPE_CHECKING:
    from pygsti.processors import ProcessorSpec


class CircuitEncoder(object):
    """
   Base class for encoders that map `pygsti.circuits.Circuit` objects to numpy arrays.

    A `CircuitEncoder` defines:
      * A per-layer encoding (`layer_encoding`)
      * Optional encodings for implicit initialization/measurement layers
      * A fixed per-layer feature length (`self.length`)

    Derived classes implement `layer_encoding` and usually `indices_for_qubits`.
    """

    def __init__(self, pspec: "ProcessorSpec") -> None:
        """
        Initialize a CircuitEncoder object.

        Parameters
        ----------
        pspec : ProcessorSpec
            Describes the qubits and gates in the circuits that will be encoded.

        Returns
        -------
        CircuitEncoder

        Notes
        -----
        Derived classes should set `self.length` to the feature length of each encoded layer.
        """
        from pygsti.processors import QubitProcessorSpec
        assert isinstance(pspec, QubitProcessorSpec)
        self.pspec = pspec
        self.length: int = 0 # This should be specified in a derived class
        self.include_spam: bool = False

    def __call__(self, circuit: _Circuit, padded_depth: int | None = None) -> _np.ndarray:
        """
        Encode a circuit as a 2D numpy array.

        The returned encoding is constructed as:

            initialization_encoding(circuit)
            + [layer_encoding(layer_i) for each layer i]
            + padding layers (if padded_depth > circuit.depth)
            + measurement_encoding(circuit)

        Parameters
        ----------
        circuit : pygsti.circuits.Circuit
            Circuit to encode.
        padded_depth : int or None, optional
            If not None, pad the layer portion to this depth (padding uses
            `layer_encoding(None)`). Must be >= `circuit.depth`. If None,
            uses `circuit.depth`.

        Returns
        -------
        numpy.ndarray
            Array of shape `(encoding_depth, self.length)` where `encoding_depth`
            depends on `padded_depth` and the init/measurement encoding depths.
        """
        if padded_depth is None:
            padded_depth = circuit.depth
        elif padded_depth < circuit.depth:
            raise ValueError(
                f"padded_depth ({padded_depth}) is smaller than circuit.depth ({circuit.depth}); "
                "CircuitEncoder.__call__ pads circuits up to padded_depth, it does not (and cannot) "
                "truncate a circuit's real layers. Pass padded_depth=None or a value >= circuit.depth."
            )
        # `layer` indexes top-level layers (`num_layers`), but we encode every executed
        # layer (`depth`), which is also what the padding above is measured against.
        # Those differ only when the circuit retains a CircuitLabel; expand just then.
        if circuit.depth != circuit.num_layers:
            circuit = circuit.expand_subcircuits()
        circuit_array: list[Any] = []
        circuit_array += self.initialization_encoding(circuit)
        circuit_array += [self.layer_encoding(circuit.layer(i)) for i in range(circuit.depth)]
        circuit_array += [self.layer_encoding(None) for l in range(circuit.depth, padded_depth)]
        circuit_array += self.measurement_encoding(circuit)

        return _np.array(circuit_array, dtype=float).reshape((-1, self.length))

    def initialization_encoding(self, circuit: _Circuit) -> list[list[float]] | list[list[int]]:
        """
        This method defines the encoding of the implicit initialization layer at the end of a circuit.
        In this base class, we define this to be a trivial encoding: the implicit initialization layer
        is not represented. In general, this method should return a list of lists. If this measurement
        is not represented in the encoding, as here, this is an empty list. Otherwise each element in the
        list is contains the encoding values (typically 0 or 1)

        Parameters
        ----------
        circuit : pygsti.circuits.Circuit
            Circuit whose initialization is to be encoded.

        Returns
        -------
        list[list[float]] or list[list[int]]
            A list of per-layer feature vectors. Empty if initialization is not represented.
        """
        return []

    def measurement_encoding(self, circuit: _Circuit) -> list[list[float]] | list[list[int]]:
        """
        This method defines the encoding of the implicit measurement layer at the end of a circuit.
        In this base class, we define this to be a trivial encoding: the implicit measurement layer
        is not represented. In general, this method should return a list of lists. If this measurement
        is not represented in the encoding, as here, this is an empty list. Otherwise each element in the
        list is contains the encoding values (typically 0 or 1)

        Parameters
        ----------
        circuit : pygsti.circuits.Circuit
            Circuit whose measurement is to be encoded.

        Returns
        -------
        list[list[float]] or list[list[int]]
            A list of per-layer feature vectors. Empty if measurement is not represented.
        """
        return []

    def layer_encoding(self, layer: tuple | list | None) -> list:
        """
        This method defines the encoding of a circuit layer, return a list. The list must be of the
        same length for all layers, and it typically containing 0s and 1s, but it can contain any
        objects that can be elements of a numpy.array. This method is implemented in derived
        classes.

        Parameters
        ----------
        layer : tuple or list of pygsti.baseobjs.Label, or None
            The layer to turn into a list of numerical values. `None` is used for padding layers.

        Returns
        -------
        list
            Encoded layer as a list of length `self.length`.

        Raises
        ------
        NotImplementedError
            Always, in the base class.
        """
        raise NotImplementedError("Specified in a derived class!")

    def depth(self, max_circuit_depth: int) -> int:
        """
        The depth of the encoding, meaning the second dimension in the array returned by
        call the CircuitEncoder.

        Parameters
        ----------
        max_circuit_depth : int
            The maximum depth of the circuits that will be encoded using the encoder (excluding implicit init/measurement).

        Returns
        -------
        int
            The encoding depth, which is `max_circuit_depth` + the depths for initialization
            and measurement encoding.
        """
        # +2 when `include_spam` is True: 1 initialization row + 1 measurement row.
        return max_circuit_depth + (2 if self.include_spam else 0)

    def indices_for_qubits(self, qubits: list | set | tuple) -> list[int]:
        """
        Return encoding indices that correspond to operations touching the specified qubits.

        Derived encoders should implement this to support "snippers" and locality-based
        feature selection.

        Parameters
        ----------
        qubits : iterable
            Qubit identifiers/labels as used by `self.pspec` and the encoder.

        Returns
        -------
        list[int]
            Indices into the per-layer encoding vector.

        Raises
        ------
        NotImplementedError
            Always, in the base class.
        """
        raise NotImplementedError("Specified in a derived class!")


class StandardCircuitEncoder(CircuitEncoder):
    """
    "Standard" circuit encoder used by QPANN workflows.

    Each layer is encoded as a one-hot (or multi-hot) vector over all gate labels
    available in the `ProcessorSpec`. If multiple gates occur in a layer, multiple
    entries can be 1.

    With `include_spam=True`, the encoding also represents the implicit state-preparation and
    measurement layers, so that a QPANN can model state-preparation and measurement (SPAM)
    errors: each layer's vector gets `2 * num_qubits` extra entries, one "prepared" and one
    "measured" indicator per qubit. Every circuit's encoding then starts with an initialization
    row (all "prepared" indicators set) and ends with a measurement row (all "measured"
    indicators set); circuit layers have these entries set to 0. `indices_for_qubits` includes
    the indicators of the requested qubits, so snippers built from this encoder
    (`snippers.layer_snipper_from_qubit_graph`) let each error generator's rate depend on the
    preparation/measurement of the qubits in its window. Use with
    `error_generator_tensors(..., include_spam=True)`, whose rows line up with this encoding.

    Notes
    -----
    `self.gate_indexing` is a flat list of all available gate labels across all gate names
    and all allowed qubit placements; the per-layer encoding length is `len(self.gate_indexing)`
    (plus `2 * num_qubits` if `include_spam` is True).
    """

    def __init__(self, pspec: "ProcessorSpec", include_spam: bool = False) -> None:
        """
        Construct a StandardCircuitEncoder.

        Parameters
        ----------
        pspec : ProcessorSpec
            Processor specification that defines:
              * `gate_names`
              * `qubit_labels`
              * `available_gatelabels(...)`
        include_spam : bool, default False
            If True, also encode the implicit state-preparation and measurement layers (see the
            class docstring), for QPANNs that model SPAM errors.
        """
        from pygsti.processors import QubitProcessorSpec
        assert isinstance(pspec, QubitProcessorSpec)
        self.pspec = pspec
        all_gates = []
        for gate in pspec.gate_names:
            all_gates += list(pspec.available_gatelabels(gate, pspec.qubit_labels))
        self.gate_indexing = all_gates
        self.include_spam = include_spam
        self.num_gate_features = len(all_gates)
        num_qubits = len(pspec.qubit_labels)
        # Indicator positions: prep for qubit i at num_gate_features + i, meas at
        # num_gate_features + num_qubits + i (i = position of the qubit in pspec.qubit_labels).
        self.length = self.num_gate_features + (2 * num_qubits if include_spam else 0)

    def _spam_row(self, which: str) -> list[float]:
        row = _np.zeros(self.length, float)
        num_qubits = len(self.pspec.qubit_labels)
        start = self.num_gate_features + (0 if which == 'prep' else num_qubits)
        row[start:start + num_qubits] = 1
        return list(row)

    def initialization_encoding(self, circuit: _Circuit) -> list[list[float]]:
        """One row with every qubit's "prepared" indicator set, if `include_spam`; otherwise empty."""
        return [self._spam_row('prep')] if self.include_spam else []

    def measurement_encoding(self, circuit: _Circuit) -> list[list[float]]:
        """One row with every qubit's "measured" indicator set, if `include_spam`; otherwise empty."""
        return [self._spam_row('meas')] if self.include_spam else []

    def layer_encoding(self, layer: tuple | list | None) -> list[float]:
        """
        Encode a layer as a multi-hot vector over `self.gate_indexing`.

        Parameters
        ----------
        layer : tuple or list of pygsti.baseobjs.Label objects, or None
            The layer to encode. If None, returns an all-zeros vector.

        Returns
        -------
        list[float]
            A list of length `self.length` containing 0/1 floats (any SPAM indicator entries
            are 0 for circuit layers).
        """

        if layer is not None:
            assert(isinstance(layer, (tuple, list))), "The layer must be a list or tuple of label objects, or None!"
        if layer is not None:
            encoded_layer = _np.zeros(self.length, float)
            for gate in layer:
                encoded_layer[self.gate_indexing.index(gate)] = 1
            return list(encoded_layer)
        else:
            return list(_np.zeros(self.length, float))

    def indices_for_qubits(self, qubits: list | set | tuple) -> list[int]:
        """
        Return encoding indices for gate labels that touch any of the specified qubits (and, if
        `include_spam`, those qubits' preparation and measurement indicators).

        Parameters
        ----------
        qubits : iterable
            Qubit labels.

        Returns
        -------
        list[int]
            Indices into the per-layer encoding.
        """
        indices = [i for i, gate in enumerate(self.gate_indexing) if len(set(qubits).intersection(gate.qubits)) > 0]
        if self.include_spam:
            labels = list(self.pspec.qubit_labels)
            positions = sorted(labels.index(q) for q in set(qubits) if q in labels)
            indices += [self.num_gate_features + p for p in positions]
            indices += [self.num_gate_features + len(labels) + p for p in positions]
        return indices


def circuits_to_tensor(circuits: list[_Circuit], encoder: CircuitEncoder, encoding_depth: int | None = None) -> _np.ndarray:
    """
    Encode a list of circuits into a 3D tensor.

    Parameters
    ----------
    circuits : list[pygsti.circuits.Circuit]
        Circuits to encode.
    encoder : CircuitEncoder
        Encoder used to convert each circuit to a 2D array.
    encoding_depth : int or None, optional
        The depth of each circuit's encoding, including any initialization/measurement
        encoding rows (see `CircuitEncoder.depth`). If None, uses the maximum circuit depth in
        `circuits` and computes the corresponding encoder depth via `encoder.depth(max_depth)`.

    Returns
    -------
    numpy.ndarray
        Tensor of shape `(len(circuits), encoding_depth, encoder.length)`.
    """

    if encoding_depth is None:
        max_depth = _np.max([c.depth for c in circuits])
        encoding_depth = encoder.depth(max_depth)

    # `encoding_depth` is the depth of the whole encoding, while the encoder's `padded_depth` is the
    # depth its circuit-layer portion is padded to (excluding the 1 initialization + 1 measurement
    # rows added when `include_spam` is True).
    padded_depth = encoding_depth - (2 if encoder.include_spam else 0)
    circuits_tensor = _np.zeros((len(circuits), encoding_depth, encoder.length), float)
    for i, circuit in enumerate(circuits):
        circuits_tensor[i,:,:] = encoder(circuit, padded_depth=padded_depth)

    return circuits_tensor


def error_generator_tensors(circuits: list[_Circuit], error_generators: list, pspec: "ProcessorSpec", alpha_representation: str = 'concise',
                            process_num: int = 5, include_spam: bool = False,
                            pauli_observables: list | None = None) -> dict:
    """
    Compute the tensors needed by QPANN probability-approximation layers.

    This is a convenience wrapper that combines:
      * error-propagation tensors (`indices`, `signs`)
      * first-order outcome tensors (`probabilities`, and either dense alphas or concise coefficients)

    Parameters
    ----------
    circuits : list[pygsti.circuits.Circuit]
        Circuits of interest.
    error_generators : list
        Elementary error generators to consider (see `circuit_error_propagation_matrices`).
    pspec : ProcessorSpec
        Processor specification (used mainly for num_qubits).
    alpha_representation : {'concise', 'matrix'}, default 'concise'
        Which alpha/first-order representation to compute.
    process_num : int, default 5
        Number of worker processes used for the 'concise' representation.
    include_spam : bool, default False
        If True, the tensors include a state-preparation error row (first) and a measurement
        error row (last), so that a QPANN models SPAM errors as two extra error generator layers
        (see `error_propagation_tensors`). Use with a circuit encoder that encodes the implicit
        initialization and measurement layers, e.g. `StandardCircuitEncoder(pspec, include_spam=True)`,
        so that the rows of the circuit encoding and of these tensors line up.
    pauli_observables : list or None, default None
        If None, the QPANN outputs are the circuits' outcome (bit string) probabilities. Otherwise
        they are expectation values of Pauli observables: either one list of n-qubit Pauli strings
        (str or `stim.PauliString`) used for every circuit, or a list with one such list per
        circuit (all of the same length). See `first_order_pauli_expectation_tensors`. Requires
        `alpha_representation='concise'`. Can be combined with `include_spam=True`: the measurement
        error row then holds error generators acting right before an ideal measurement of each
        observable (i.e., after any basis-change gates that are part of the circuit).

    Returns
    -------
    dict
        Dictionary with keys:
          * 'indices' : numpy.ndarray
          * 'signs' : numpy.ndarray
          * 'probabilities' : numpy.ndarray (if `pauli_observables` is None), or
            'expectations' : numpy.ndarray (ideal Pauli expectation values, otherwise)
          * 'alphas' : numpy.ndarray
        where the meaning/shape of 'alphas' depends on `alpha_representation`. A QPANN takes
        'probabilities' or 'expectations' as its ideal-outcome input in either case.
    """
    from pygsti.processors import QubitProcessorSpec
    assert isinstance(pspec, QubitProcessorSpec)
    if alpha_representation == 'matrix' and any(eg[0] in ('C', 'A') for eg in error_generators):
        raise NotImplementedError(
            "alpha_representation='matrix' (and 'expanded' probability_computation in QPANN) only "
            "supports 'H'/'S' error generators. Its dense (2**n, 2*4**n)-shaped alpha matrix would "
            "need to grow to (2**n, 2*4**n + 2*num_pauli_pairs(n)) to accommodate 'C'/'A' generators, "
            "and num_pauli_pairs(n) grows as O(16**n) -- this is only tractable for very small n. Use "
            "alpha_representation='concise' instead (the default), which has no such scaling problem "
            "since it only ever computes alphas for the (few) error generators/indices that actually "
            "occur in each circuit, regardless of type."
        )
    if pauli_observables is not None and alpha_representation != 'concise':
        raise NotImplementedError("Pauli observables are only supported with alpha_representation='concise'.")
    indices, signs = error_propagation_tensors(circuits, error_generators, pspec, include_spam=include_spam)
    if pauli_observables is not None:
        expectations, alphas = first_order_pauli_expectation_tensors(circuits, pspec, indices, signs, pauli_observables,
                                                                     process_num=process_num)
        return {'indices': indices, 'signs': signs, 'expectations': expectations, 'alphas': alphas}
    if alpha_representation == 'matrix':
        probabilities, alphas = first_order_outcome_probabilities_tensors(circuits, pspec, indices=indices)
    elif alpha_representation == 'concise':
        probabilities, alphas = first_order_outcome_probabilities_tensors_concise(circuits, pspec, indices, signs, process_num=process_num)
    else:
        raise NotImplementedError('No other representations have been implemented yet!')
    return {'indices':indices, 'signs':signs, 'probabilities':probabilities, 'alphas':alphas}


def circuit_error_propagation_matrices(circuit: _Circuit, error_generators: list, include_spam: bool = False) -> tuple[_np.ndarray, _np.ndarray]:
    """
    Computers the `indices` and `signs` matrices used in quantum physics aware neural networks,
    for the input circuit and the error generators specified in the `error_generators` list.

    Conceptually, this function:
      1. Constructs Stim layers for the circuit.
      2. Propagates a fixed set of elementary error generators through each layer.
      3. Records (a) which end-of-layer error generator each one maps to (an index),
         and (b) the sign acquired under propagation.

    Parameters
    ----------
    circuit : pygsti.circuits.Circuit
        Circuit to compute propagation data for.
    error_generators : list
        List of error generator labels. Each element should be a tuple:
            (errorgen_type, paulis_tuple)
        where `errorgen_type` is the error generator type ('H', 'S', 'C', or 'A') and
        `paulis_tuple` is a tuple of Pauli strings. For 'H' and 'S', this is a single Pauli
        string. The Pauli strings should be length-n strings where n is the number of qubits
        on which `circuit` acts.
    include_spam : bool, default False
        If True, add a state-preparation error row and a measurement error row (see Returns),
        so that a QPANN can model SPAM errors as two extra error generator layers: one acting
        right after the ideal state preparation, the other right before the ideal measurement.

    Returns
    -------
    indices : numpy.ndarray
        Integer array of shape `(circuit.depth, len(error_generators))` giving, for each
        layer and each generator inserted after that layer, the index of the propagated
        (end-of-circuit) elementary error generator. If `include_spam` is True, the shape is
        `(circuit.depth + 2, len(error_generators))`: row 0 is for error generators acting right
        after state preparation (so propagated through every layer of the circuit), rows
        `1, ..., circuit.depth` are for the circuit's layers as above, and the last row is for
        error generators acting right before measurement (not propagated at all).
    signs : numpy.ndarray
        Integer array of the same shape giving (+-1) sign factors for each propagation.

    """
    if circuit.depth != circuit.num_layers:
        circuit = circuit.expand_subcircuits()
    if include_spam:
        # State preparation errors act before the first layer, i.e., exactly like errors "after"
        # an idle layer prepended to the circuit: they propagate through every layer. Measurement
        # errors act after the last layer and are not propagated (identity propagation).
        prepended = _Circuit([[]], line_labels=circuit.line_labels) + circuit
        indices, signs = circuit_error_propagation_matrices(prepended, error_generators)
        meas_indices = _np.array([[_tools.error_generator_index(t, paulis) for t, paulis in error_generators]])
        meas_signs = _np.array([[_tools.error_generator_canonicalization_sign(t, paulis) for t, paulis in error_generators]])
        return _np.concatenate([indices, meas_indices]), _np.concatenate([signs, meas_signs])
    if circuit.depth == 0:
        empty = _np.zeros((0, len(error_generators)), int)
        return empty, empty.copy()

    # An empty `fixed_errorgen_layer` (rather than no arguments at all) is required: the
    # constructor asserts that exactly one of `model`/`fixed_errorgen_layer` is given. We need
    # neither -- this instance is only used for its stateless propagation helpers, because the 
    # error generator layers are built explicitly below from `error_generators`.

    error_propagator = _ep.ErrorGeneratorPropagator(fixed_errorgen_layer={})
    stim_layers = error_propagator.construct_stim_layers(circuit, drop_first_layer=True)
    propagation_layers = error_propagator.construct_propagation_layers(stim_layers)
    # It's the list of error gens in every layer of the circuit.
    errorgen_layers = [{_lseg.LocalStimErrorgenLabel.cast(lbl):1 for lbl in error_generators}] * circuit.depth

    propagated_errorgen_layers = error_propagator._propagate_errorgen_layers(errorgen_layers, propagation_layers, include_spam=False) # list of dicts of error generators

    indices = _np.array([[_tools.error_generator_index(err.errorgen_type, err.bel_to_strings()) for err in propagated_errorgen_layers[l]] for  l in range(circuit.depth)])
    # Clifford propagation can return an 'A' label whose two Paulis are not in the canonical
    # order `error_generator_index` indexes by. Since A_{P,Q} = -A_{Q,P} ("A Taxonomy of Small
    # Errors", Sec. V.D, Eq. 16), reindexing must be accompanied by a compensating sign.
    # `error_generator_canonicalization_sign` supplies it (always +1 for 'H'/'S'/'C').
    signs = _np.array([[_np.sign(val) * _tools.error_generator_canonicalization_sign(err.errorgen_type, err.bel_to_strings())
                        for err, val in propagated_errorgen_layers[l].items()] for l in range(circuit.depth)])

    return indices, signs


def error_propagation_tensors(circuits: list[_Circuit], error_generators: list, pspec: "ProcessorSpec", prior_error_generators: list | None = None,
                              prior_indices: _np.ndarray | None = None, prior_signs: _np.ndarray | None = None,
                              include_spam: bool = False) -> tuple[_np.ndarray, _np.ndarray]:
    """
    Compute batched error-propagation tensors (`indices`, `signs`) for multiple circuits.

    Parameters
    ----------
    circuits : list[pygsti.circuits.Circuit]
        Circuits to process.
    error_generators : list
        New error generators to add.
    pspec : ProcessorSpec
        Processor spec; used for `num_qubits` and to determine max circuit depth.
    prior_error_generators : list or None, optional
        Previously computed generators. If provided, this function appends new generators
        after the prior ones (and checks that there is no overlap).
    prior_indices : numpy.ndarray or None, optional
        Previously computed indices tensor to copy into the left block.
    prior_signs : numpy.ndarray or None, optional
        Previously computed signs tensor to copy into the left block (computed with the same
        `include_spam` setting).
    include_spam : bool, default False
        If True, include state-preparation and measurement error rows (see
        `circuit_error_propagation_matrices`).

    Returns
    -------
    indices : numpy.ndarray
        Array of shape `(num_circuits, max_depth, num_error_generators_total)` with propagated
        indices, or `(num_circuits, max_depth + 2, num_error_generators_total)` if `include_spam`
        is True. In the latter case, row 0 is the state-preparation row, rows `1, ..., depth` are
        the circuit's layers, and row `max_depth + 1` is the measurement row -- the same row order
        as the encoding produced by a `CircuitEncoder` with initialization and measurement
        encodings of depth 1 (e.g., `StandardCircuitEncoder(pspec, include_spam=True)`).
    signs : numpy.ndarray
        Array of the same shape with (+-1) sign factors.

    Notes
    -----
    For a circuit with depth < max_depth, the trailing layers (before the measurement row, if
    `include_spam` is True) remain zero-filled.
    For more information on what a circuit's `indices` and `signs` matrix encode, see the docstring for
    the function `circuit_error_propagation_matrices`, which this function calls to compute these matrices
    for each circuit.
    """
    from pygsti.processors import QubitProcessorSpec
    assert isinstance(pspec, QubitProcessorSpec)

    if prior_error_generators is not None:
        assert(len(set(error_generators).intersection(set(prior_error_generators))) == 0), "Can only add new error generators!"
        num_pregs = len(prior_error_generators)
    else:
        num_pregs = 0

    num_qubits = pspec.num_qubits
    max_depth = _np.max([circuit.depth for circuit in circuits])

    num_rows = max_depth + 2 if include_spam else max_depth
    indices = _np.zeros((len(circuits), num_rows, len(error_generators) + num_pregs), int)
    signs = _np.zeros((len(circuits), num_rows, len(error_generators) + num_pregs), int)

    if prior_error_generators is not None:
        assert prior_indices is not None and prior_signs is not None
        assert prior_indices.shape[1] == num_rows, \
            "prior_indices has the wrong depth: was it computed with the same `include_spam` setting?"
        indices[:, :, 0:num_pregs] = prior_indices.copy()
        signs[:, :, 0:num_pregs] = prior_signs.copy()

    for i, circuit in enumerate(circuits):

        # compute the sign and indices matrices for this circuit
        indices_for_circuit, signs_for_circuit = circuit_error_propagation_matrices(circuit, error_generators,
                                                                                    include_spam=include_spam)
        if include_spam:
            # prep row and layer rows at the top; measurement row last (after any padding)
            indices[i, 0:circuit.depth + 1, num_pregs:] = indices_for_circuit[:-1]
            signs[i, 0:circuit.depth + 1, num_pregs:] = signs_for_circuit[:-1]
            indices[i, -1, num_pregs:] = indices_for_circuit[-1]
            signs[i, -1, num_pregs:] = signs_for_circuit[-1]
        else:
            indices[i, 0:circuit.depth, num_pregs:] = indices_for_circuit.copy()
            signs[i, 0:circuit.depth, num_pregs:] = signs_for_circuit.copy()

    return indices, signs


def alpha_coefficient(i: int, num_qubits: int, tableau: _stim.Tableau, bs: str) -> float:
    """
    Computes the alpha coefficient for the ith error generator, with the circuit defined by the
    input tableau and for the given bit string.

    Parameters
    ----------
    i : int
        The index of the error generator, as specified in the ordering of ml.tools.index_to_error_gen

    num_qubits : int
        The number of qubits (n)

    tableau : stim.Tableau
        The stabilizer tableau of the circuit for which we are calculating the alpha coefficient

    bs : str
        The bit string (of length n)for which the alpha coefficient is to be computed.

    Returns
    -------
    float
        The alpha coefficient
    """
    lbl = cast(_lseg.LocalStimErrorgenLabel, _tools.index_to_error_gen(i, num_qubits, as_label=True))
    return _np.float64(_egptools.alpha(lbl, tableau, bs).real)


def _get_tableau(circuit_or_tableau: _Circuit | _stim.Tableau) -> _stim.Tableau:
    """
    Helper function that returns a tableau given a Circuit or a Stim.Tableau object

    Parameters
    ----------
    circuit_or_tableau : pygsti.circuits.Circuit or stim.Tableau
        Object to convert/validate.

    Returns
    -------
    stim.Tableau
        Tableau representation of the circuit.

    Raises
    ------
    ValueError
        If input is neither a `Circuit` nor a `stim.Tableau`.
    """
    if isinstance(circuit_or_tableau, _Circuit):
        if circuit_or_tableau.depth != circuit_or_tableau.num_layers:
            circuit_or_tableau = circuit_or_tableau.expand_subcircuits()
        if circuit_or_tableau.depth == 0:
            return _stim.Tableau(len(circuit_or_tableau.line_labels))
        return circuit_or_tableau.convert_to_stim_tableau()
    elif isinstance(circuit_or_tableau, _stim.Tableau):
        return circuit_or_tableau
    else:
        raise ValueError('Input must be a Circuit or a Stim.Tableau!')


def dense_alpha_matrix(circuit: _Circuit | _stim.Tableau, num_qubits: int, populate_for_error_generators: list[int] | None = None, existing_alpha_matrix: _np.ndarray | None = None) -> _np.ndarray:
    """
    Creates the alpha matrix, a 2**n by 2 * 4**n matrix, that is used to compute the
    first-order impact of each end-of-circuit error generator on each n-bit string. Can
    be used to update an existing partially-populated alpha matrix.

    NOTE: this dense representation only supports 'H'/'S' type error generators (hence its
    fixed `2 * 4**n`-wide shape, covering exactly the 'H'+'S' index range from
    `errgentools.error_generator_index`). It is NOT extended to 'C'/'A' generators: unlike the
    'concise' representation (`first_order_outcome_probabilities_tensors_concise`), which only
    ever computes alphas for the (few) error generators that actually occur in a given circuit,
    this dense representation's width would need to grow to include 'C'/'A''s
    `2*errgentools.num_pauli_pairs(n)`-sized index range, which grows as `O(16**n)` -- making
    this representation intractable for anything but very small `n`. Use `'concise'` (the
    default `alpha_representation` in `error_generator_tensors`) for circuits/models involving
    'C'/'A' error generators.

    Parameters
    ----------
    circuit: Circuit or Stim.Tableau
        The circuit for which we are computing the alpha tensor.

    num_qubits: int
        The number of qubits in the circuit.

    populate_for_error_generators : list[int] or None, optional
        If not None, the indices of the error generators for which to compute the alpha tensor for.
        If None, the entire alpha tensor is computed. If a list of integers, this function creates
        an alpha tensor that is zero except for the alphas corresponding to the end-of-circuit
        error generators in this list. All indices must be in the 'H'/'S' range,
        `[0, 2*4**num_qubits)` -- see the note above.

    existing_alpha_matrix : None or numpy.ndarray of shape (2**n, 2 * 4**n), optional
        An existing partially-populated alpha matrix. Note that providing an existing alpha matrix
        has no purpose if `populuate_for_error_generators` is None, as then the complete alpha
        matrix is computed.

    Returns
    -------
    The alpha matrix, as a dense array. This is an array that is of shape 2**n by 2 * 4**n, with
    element [i,j] corresponding to the alpha value for the ith n-bit string and the jth end-of-circuit
    H or S type error generator, using the indexing defined in ml.tools. If an existing alpha matrix
    was provided, only elements corresponding to `populate_for_error_generators` have been changed.

    Raises
    ------
    NotImplementedError
        If `populate_for_error_generators` contains an index outside the 'H'/'S' range
        `[0, 2*4**num_qubits)` (i.e. a 'C'/'A' index) -- see the note above.
    """
    num_nq_errgens = 2 * 4 ** num_qubits # We include the S_{III} and H_{III..} in our indexing
    nbit_strings = [''.join(p) for p in _itertools.product('01', repeat=num_qubits)]
    if populate_for_error_generators is None: populate_for_error_generators = list(range(num_nq_errgens))
    elif any(idx >= num_nq_errgens for idx in populate_for_error_generators):
        raise NotImplementedError(
            "dense_alpha_matrix only supports 'H'/'S' type error generators, i.e. indices in "
            f"[0, {num_nq_errgens}) for num_qubits={num_qubits}, but `populate_for_error_generators` "
            "contains at least one index outside that range (a 'C'/'A' index). Use the 'concise' "
            "representation (`first_order_outcome_probabilities_tensors_concise`, the default in "
            "`error_generator_tensors`) instead, which supports all four error generator types."
        )

    tableau = _get_tableau(circuit)

    if existing_alpha_matrix is not None:
        alpha_matrix = existing_alpha_matrix.copy()
    else:
        alpha_matrix = _np.zeros((2 ** num_qubits, num_nq_errgens), float)

    # Python's true division of two arbitrary-precision ints handles this gracefully (correct
    # gradual underflow to 0.0) for any random_support, unlike float(2**random_support) alone,
    # which would raise OverflowError for random_support above ~1023.
    scale = 1 / 2 ** cast(Any, _egptools.random_support(tableau))
    for i in populate_for_error_generators:
        alpha_matrix[:, i] = scale * _np.array([alpha_coefficient(i, num_qubits, tableau, bs) for bs in nbit_strings])

    return alpha_matrix


def first_order_outcome_probabilities_tensors(circuits: list[_Circuit], pspec: "ProcessorSpec", indices: _np.ndarray | None = None, prior_alphas: _np.ndarray | None = None) -> tuple[_np.ndarray, _np.ndarray]:
    """
    Compute ideal outcome probabilities and dense alpha matrices for a batch of circuits.

    NOTE: only supports 'H'/'S' type error generators -- see `dense_alpha_matrix` (which this
    function calls internally) for why. Use `first_order_outcome_probabilities_tensors_concise`
    (the default in `error_generator_tensors`) for circuits/models involving 'C'/'A' generators.

    Parameters
    ----------
    circuits : list[pygsti.circuits.Circuit]
        Circuits to process.
    pspec : ProcessorSpec
        Processor spec; used for `num_qubits`.
    indices : numpy.ndarray or None, optional
        If provided, only compute alpha columns for end-of-circuit generator indices that
        appear in `indices[i,:,:]` for each circuit i. If None, the entire (2*4**n)-wide alpha
        matrix is computed for every circuit.
    prior_alphas : numpy.ndarray or None, optional
        An existing `(num_circuits, 2**n, 2*4**n)` alpha tensor to use as the starting point for
        each circuit's alpha matrix (see `dense_alpha_matrix`'s `existing_alpha_matrix`); only
        the columns selected by `indices` are (re)computed and written into it. Since every
        alpha matrix here already spans the full H/S index range regardless of which specific
        generators are of interest, this is purely a compute-reuse mechanism, not a "new
        generators" concept -- unlike `error_propagation_tensors`'s `prior_*` arguments, there is
        no separate "prior error generators" list to reconcile.

    Returns
    -------
    probabilities : numpy.ndarray
        Array of shape `(num_circuits, 2**n)` with ideal outcome probabilities.
    alphas : numpy.ndarray
        Array of shape `(num_circuits, 2**n, 2*4**n)` with dense alpha matrices.
    """
    from pygsti.processors import QubitProcessorSpec
    assert isinstance(pspec, QubitProcessorSpec)

    num_qubits = pspec.num_qubits
    nbit_strings = [''.join(p) for p in _itertools.product('01', repeat=num_qubits)]

    alphas = _np.zeros((len(circuits), 2 ** num_qubits, 2 * 4 ** num_qubits), float)
    probabilities = _np.zeros((len(circuits), 2 ** num_qubits), float)

    for i, circuit in enumerate(circuits):

        # Compute the error-free probabilities for each bit string.
        tableau = _get_tableau(circuit)
        probabilities[i, :] = _np.array([_egptools.stabilizer_probability(tableau, bs) for bs in nbit_strings]).T

        prior_alpha_matrix = prior_alphas[i, :, :] if prior_alphas is not None else None

        if indices is not None:
            unique_end_of_circuit_error_generators = list(set(indices[i,:,:].flatten()))
        else:
            # We compute the entire alpha matrix
            unique_end_of_circuit_error_generators = None

        alphas[i, :, :] = dense_alpha_matrix(tableau, num_qubits, populate_for_error_generators=unique_end_of_circuit_error_generators,
                                             existing_alpha_matrix=prior_alpha_matrix)

    return probabilities, alphas


def first_order_outcome_probabilities_tensors_concise(circuits: list[_Circuit], pspec: "ProcessorSpec", indices: _np.ndarray, signs: _np.ndarray,
                                                      process_num: int = 5) -> tuple[_np.ndarray, _np.ndarray]:
    """
    Compute ideal bitstring probabilities and the "concise" first-order sensitivity tensor for a
    batch of circuits, multiprocessed over circuits.

    Unlike `first_order_outcome_probabilities_tensors` (the dense `'matrix'`/H-S-only
    representation), this only ever computes alphas for the (few) end-of-circuit error generator
    indices that actually occur in `indices`, so it supports all four error generator types with
    no scaling problem. This is the representation used by `error_generator_tensors`'s default
    `alpha_representation='concise'`.

    Parameters
    ----------
    circuits : list[pygsti.circuits.Circuit]
        Circuits to process.
    pspec : ProcessorSpec
        Processor specification (used for `num_qubits`).
    indices : numpy.ndarray
        Propagated end-of-circuit error generator indices, of shape
        `(num_circuits, depth, num_error_generators)` (see `error_propagation_tensors`).
    signs : numpy.ndarray
        Sign factors of the same shape as `indices` (see `error_propagation_tensors`).
    process_num : int, default 5
        Number of worker processes to use (via `multiprocessing.Pool`).

    Returns
    -------
    probabilities : numpy.ndarray
        Array of shape `(num_circuits, 2**n)` with ideal outcome probabilities.
    first_order_coefficients : numpy.ndarray
        Array of shape `(num_circuits, 2**n, depth, num_error_generators)` with the alpha
        coefficient for each circuit/bitstring/layer/error-generator combination, already
        multiplied by `signs`.
    """
    from pygsti.processors import QubitProcessorSpec
    assert isinstance(pspec, QubitProcessorSpec)
    num_qubits = pspec.num_qubits
    nbit_strings = [''.join(p) for p in _itertools.product('01', repeat=num_qubits)]

    shape = (indices.shape[0], 2 ** num_qubits, indices.shape[1], indices.shape[2])
    first_order_coefficients = _np.zeros(shape, float)
    probabilities = _np.zeros((len(circuits), 2 ** num_qubits), float)
    circ_indices_tuples = [(circ, indices[idx], nbit_strings, num_qubits) for idx, circ in enumerate(circuits)]
    with Pool(process_num) as p:
        output_list = p.starmap(_circuit_loop_probs, tqdm.tqdm(circ_indices_tuples))
    for idx, tup in enumerate(output_list):
        probabilities[idx] = tup[0]
        first_order_coefficients[idx] = tup[1]

    for l, bs in enumerate(nbit_strings):
        first_order_coefficients[:, l, :, :] = first_order_coefficients[:, l, :, :] * signs

    return probabilities, first_order_coefficients


def _circuit_loop_probs(circuit: _Circuit, indices: _np.ndarray, nbit_strings: list[str], num_qubits: int) -> tuple[_np.ndarray, _np.ndarray]:
    unique_indices = set(indices.flatten())

    tableau = _get_tableau(circuit)
    shape = ( 2 ** num_qubits, indices.shape[0], indices.shape[1])
    first_order_coefficients = _np.zeros(shape, float)
    # See the identical computation in dense_alpha_matrix for why this can't overflow.
    scale = 1 / 2 ** cast(Any, _egptools.random_support(tableau))
    probabilities = _np.array([_egptools.stabilizer_probability(tableau, bs) for bs in nbit_strings]).T
    alphas_dict = {}
    for l, bs in enumerate(nbit_strings):
        for error_generator_index in unique_indices:
            egtype = cast(Any, _tools.index_to_error_gen(error_generator_index, num_qubits))[0]
            if egtype == 'H' and (_np.isclose(probabilities[l], 0.) or _np.isclose(probabilities[l], 1.)):
                # A definite-outcome bitstring has zero first-order sensitivity to an 'H'-type
                # error (its rate can take either sign, and p_bs is bounded to [0, 1]); this is
                # a worthwhile speedup since most bitstrings sit at p_bs = 0 for the
                # near-deterministic circuits this code targets. ('S' rates are one-sided, so
                # this doesn't apply to them.)
                alphas_dict[l, error_generator_index] = 0.0
                continue

            alpha = scale * alpha_coefficient(error_generator_index, num_qubits, tableau, bs)
            alphas_dict[l, error_generator_index] = alpha

    for l in range(len(nbit_strings)):
        for j in range(indices.shape[0]):
            for k in range(indices.shape[1]):
                first_order_coefficients[l, j, k] = alphas_dict[l, indices[j,k]]

    return (probabilities, first_order_coefficients)


def _validated_pauli_observables(pauli_observables: list, num_circuits: int, num_qubits: int) -> list[list[_stim.PauliString]]:
    """Normalize `pauli_observables` (one shared list, or one list per circuit) to per-circuit lists of
    unsigned `stim.PauliString`s, with input validation."""
    def as_pauli(p):
        if isinstance(p, _stim.PauliString):
            if p.sign != 1:
                raise ValueError(f"Pauli observables must be unsigned, got {p!r}.")
            return p.copy()
        return _stim.PauliString(_tools._validate_pauli_string(p, 'pauli_observables'))

    per_circuit = len(pauli_observables) > 0 and not isinstance(pauli_observables[0], (str, _stim.PauliString))
    lists = [list(obs) for obs in pauli_observables] if per_circuit else [list(pauli_observables)] * num_circuits
    if len(lists) != num_circuits:
        raise ValueError(f"Got {len(lists)} per-circuit observable lists for {num_circuits} circuits.")
    if len(lists) == 0 or len(lists[0]) == 0 or any(len(obs) != len(lists[0]) for obs in lists):
        raise ValueError("Every circuit must have the same (non-zero) number of Pauli observables.")
    out = [[as_pauli(p) for p in obs] for obs in lists]
    if any(len(p) != num_qubits for obs in out for p in obs):
        raise ValueError(f"Pauli observables must be {num_qubits}-qubit Pauli strings.")
    return out


def first_order_pauli_expectation_tensors(circuits: list[_Circuit], pspec: "ProcessorSpec", indices: _np.ndarray, signs: _np.ndarray,
                                          pauli_observables: list, process_num: int = 5) -> tuple[_np.ndarray, _np.ndarray]:
    """
    Compute ideal Pauli expectation values and their "concise" first-order sensitivity tensor for a
    batch of circuits: the Pauli-observable analogue of
    `first_order_outcome_probabilities_tensors_concise` (bit string probabilities), multiprocessed
    over circuits.

    The expectation value of each observable P is approximated, to first order in the error
    generator rates, as `<P>_ideal + sum_{layer, generator} alphas[P, layer, generator] * rate`,
    exactly as for probabilities, so a QPANN can be trained on Pauli expectation values (e.g.
    estimated from measurements in rotated bases) by passing `expectations` as its ideal-outcome
    input. Supports all four error generator types ('H', 'S', 'C', 'A').

    Parameters
    ----------
    circuits : list[pygsti.circuits.Circuit]
        Circuits to process.
    pspec : ProcessorSpec
        Processor specification (used for `num_qubits`).
    indices : numpy.ndarray
        Propagated end-of-circuit error generator indices, of shape
        `(num_circuits, depth, num_error_generators)` (see `error_propagation_tensors`).
    signs : numpy.ndarray
        Sign factors of the same shape as `indices` (see `error_propagation_tensors`).
    pauli_observables : list
        Either one list of K n-qubit Pauli strings (str, e.g. 'XZI', or unsigned `stim.PauliString`)
        used for every circuit, or a list of `num_circuits` such lists (one per circuit), each of
        length K.
    process_num : int, default 5
        Number of worker processes to use (via `multiprocessing.Pool`).

    Returns
    -------
    expectations : numpy.ndarray
        Array of shape `(num_circuits, K)` with the ideal expectation values.
    first_order_coefficients : numpy.ndarray
        Array of shape `(num_circuits, K, depth, num_error_generators)` with the first-order
        sensitivity of each circuit's k-th observable to each layer's error generator rates,
        already multiplied by `signs`.
    """
    from pygsti.processors import QubitProcessorSpec
    assert isinstance(pspec, QubitProcessorSpec)
    num_qubits = pspec.num_qubits
    observables = _validated_pauli_observables(pauli_observables, len(circuits), num_qubits)
    num_obs = len(observables[0])

    args = [(circ, indices[idx], num_qubits, [str(p) for p in observables[idx]]) for idx, circ in enumerate(circuits)]
    with Pool(process_num) as p:
        output_list = p.starmap(_circuit_loop_paulis, tqdm.tqdm(args))
    expectations = _np.zeros((len(circuits), num_obs), float)
    first_order_coefficients = _np.zeros((indices.shape[0], num_obs, indices.shape[1], indices.shape[2]), float)
    for idx, (ideal, coefficients) in enumerate(output_list):
        expectations[idx] = ideal
        first_order_coefficients[idx] = coefficients * signs[idx][None, :, :]
    return expectations, first_order_coefficients


def _circuit_loop_paulis(circuit: _Circuit, indices: _np.ndarray, num_qubits: int,
                         pauli_strings: list[str]) -> tuple[_np.ndarray, _np.ndarray]:
    # Module-level worker (multiprocessing requires a picklable function). Pauli strings are passed
    # as str (stim objects are not reliably picklable) and converted back here.
    paulis = [_stim.PauliString(p) for p in pauli_strings]
    tableau = _get_tableau(circuit)
    sim = _stim.TableauSimulator()
    sim.set_inverse_tableau(tableau ** -1)
    ideal = _np.array([sim.peek_observable_expectation(p) for p in paulis], float)
    unique_indices = sorted(set(int(i) for i in indices.flatten()))
    # `slow_bulk_alpha_pauli` needs labels whose basis element labels are `stim.PauliString`s.
    labels = []
    for i in unique_indices:
        typ, bels = cast(Any, _tools.index_to_error_gen(i, num_qubits))
        labels.append(_lseg.LocalStimErrorgenLabel(typ, [_stim.PauliString(b) for b in bels]))
    # (num paulis, num unique error generators)
    sensitivities = _egptools.slow_bulk_alpha_pauli(labels, sim, paulis)
    column = {i: c for c, i in enumerate(unique_indices)}
    lookup = _np.vectorize(lambda i: column[int(i)])(indices) if indices.size else indices
    return ideal, sensitivities[:, lookup]

