"""
Defines the QubitProcessorSpec class and supporting functionality.
"""
#***************************************************************************************************
# Copyright 2015, 2019, 2025 National Technology & Engineering Solutions of Sandia, LLC (NTESS).
# Under the terms of Contract DE-NA0003525 with NTESS, the U.S. Government retains certain rights
# in this software.
# Licensed under the Apache License, Version 2.0 (the "License"); you may not use this file except
# in compliance with the License.  You may obtain a copy of the License at
# http://www.apache.org/licenses/LICENSE-2.0 or in the LICENSE file in the root pyGSTi directory.
#***************************************************************************************************

import numpy as _np
import itertools as _itertools
import collections as _collections
import warnings as _warnings
from functools import lru_cache
from collections.abc import Callable as _Callable


from pygsti.tools import internalgates as _itgs
from pygsti.tools import symplectic as _symplectic
from pygsti.tools import optools as _ot
from pygsti.tools import basistools as _bt
from pygsti.baseobjs import qubitgraph as _qgraph
from pygsti.baseobjs.label import Label as _Lbl
from pygsti.baseobjs.nicelyserializable import NicelySerializable as _NicelySerializable
from pygsti.modelmembers.operations import LinearOperator as _LinearOp
from pygsti.modelmembers.operations import FullArbitraryOp as _FullOp


def _tuplize(x):
    if isinstance(x, (list, tuple)):
        return tuple((_tuplize(el) for el in x))
    return x


def _is_compliant_gate_name(gate_name):
    """Whether `gate_name` lies in one of the namespaces reserved for operations.

    Gate names must either begin with 'G' or be a brace-wrapped implicit name such as
    `'{idle}'`.  These are the two namespaces that the operation and factory
    `OrderedMemberDict`s of `LocalNoiseModel` and `CloudNoiseModel` accept, so a name
    outside them cannot be stored in a model built from this processor spec.

    Non-string names are checked with `Label.has_prefix`, the same predicate the member
    dicts apply, so the empty layer label `Label(())` -- which `pygsti.leakage` renames
    the implicit idle to -- is accepted as it is there.
    """
    if not isinstance(gate_name, str):
        # `LabelStr` subclasses `str` and so takes the branch below; other Label types
        # (and anything else label-like) are asked directly.
        has_prefix = getattr(gate_name, 'has_prefix', None)
        return has_prefix('G') or has_prefix('{') if callable(has_prefix) else True
    return gate_name.startswith('G') or (gate_name.startswith('{') and gate_name.endswith('}'))


def _validate_gate_names(gate_names, source):
    """Raise if any of `gate_names` is outside the reserved operation namespaces.

    Parameters
    ----------
    gate_names : iterable
        The names to check.

    source : str
        Name of the argument the names came from, used in the error message.
    """
    offenders = [gn for gn in gate_names if not _is_compliant_gate_name(gn)]
    if offenders:
        raise ValueError(
            "Invalid gate name(s) in `%s`: %s. Gate names must begin with 'G' (e.g. 'Gxpi2') "
            "or be a brace-wrapped implicit name (e.g. '{idle}'); these are the namespaces "
            "that model operation dictionaries accept."
            % (source, ", ".join(repr(gn) for gn in offenders))
        )


class ProcessorSpec(_NicelySerializable):
    """
    The API presented by a quantum processor, and possible classical control processors.

    Operation names and ideal actions (e.g. gate names and their unitaries) are stored in
    a processor specification, as is the availability of the different operations and overall
    processor geometry.  Processor specifications do not include any information about how
    operations are parameterized or can be adjusted (at least not yet).
    """
    # base class for potentially other types of processors (not composed of just qubits)
    def __init__(self):
        super().__init__()


class QuditProcessorSpec(ProcessorSpec):
    """
    The device specification for a one or more qudit quantum computer.
    """

    def __init__(self, qudit_labels, qudit_udims, gate_names, nonstd_gate_unitaries=None, availability=None,
                 geometry=None, prep_names=('rho0',), povm_names=('Mdefault',), instrument_names=(),
                 nonstd_preps=None, nonstd_povms=None, nonstd_instruments=None, aux_info=None,
                 nonstd_gate_num_qudits=None):
        """
        Parameters
        ----------
        num_qubits : int
            The number of qubits in the device.

        gate_names : list of strings
            The names of gates in the device.  This may include standard gate
            names known by pyGSTi (see below) or names which appear in the
            `nonstd_gate_unitaries` argument. The set of standard gate names
            includes, but is not limited to:

            - 'Gi' : the 1Q idle operation
            - 'Gx','Gy','Gz' : 1-qubit pi/2 rotations
            - 'Gxpi','Gypi','Gzpi' : 1-qubit pi rotations
            - 'Gh' : Hadamard
            - 'Gp' : phase or S-gate (i.e., ((1,0),(0,i)))
            - 'Gcphase','Gcnot','Gswap' : standard 2-qubit gates

            Alternative names can be used for all or any of these gates, but
            then they must be explicitly defined in the `nonstd_gate_unitaries`
            dictionary.  Including any standard names in `nonstd_gate_unitaries`
            overrides the default (builtin) unitary with the one supplied.

        nonstd_gate_unitaries: dictionary of numpy arrays
            A dictionary with keys that are gate names (strings) and values that are numpy arrays specifying
            quantum gates in terms of unitary matrices. This is an additional "lookup" database of unitaries -
            to add a gate to this `QuditProcessorSpec` its names still needs to appear in the `gate_names` list.
            This dictionary's values specify additional (target) native gates that can be implemented in the device
            as unitaries acting on ordinary pure-state-vectors, in the standard computationl basis. These unitaries
            need not, and often should not, be unitaries acting on all of the qubits. E.g., a CNOT gate is specified
            by a key that is the desired name for CNOT, and a value that is the standard 4 x 4 complex matrix for CNOT.
            All gate names must start with 'G'.  As an advanced behavior, a unitary-matrix-returning function which
            takes a single argument - a tuple of label arguments - may be given instead of a single matrix to create
            an operation *factory* which allows continuously-parameterized gates.  This function must also return
            an empty/dummy unitary when `None` is given as it's argument.

        nonstd_gate_num_qudits: dictionary, optional
            A dictionary with keys that are gate names (strings) and values that give the number of qudits the gate
            acts on. This allows non-standard gates to be included without defining a unitary matrix. Such gates must
            supply any needed non-unitary metadata elsewhere, e.g. explicit Clifford symplectic representations in
            :class:`QubitProcessorSpec`, and unitary-dependent operations will fail when no unitary is available.

        availability : dict, optional
            A dictionary whose keys are some subset of the keys (which are gate names) `nonstd_gate_unitaries` and the
            strings (which are gate names) in `gate_names` and whose values are lists of qubit-label-tuples.  Each
            qubit-label-tuple must have length equal to the number of qubits the corresponding gate acts upon, and
            causes that gate to be available to act on the specified qubits. Instead of a list of tuples, values of
            `availability` may take the special values `"all-permutations"` and `"all-combinations"`, which as their
            names imply, equate to all possible permutations and combinations of the appropriate number of qubit labels
            (deterined by the gate's dimension). If a gate name is not present in `availability`, the default is
            `"all-permutations"`.  So, the availability of a gate only needs to be specified when it cannot act in every
            valid way on the qubits (e.g., the device does not have all-to-all connectivity).

        geometry : {"line","ring","grid","torus"} or QubitGraph, optional
            The type of connectivity among the qubits, specifying a graph used to
            define neighbor relationships.  Alternatively, a :class:`QubitGraph`
            object with `qubit_labels` as the node labels may be passed directly.
            This argument is only used as a convenient way of specifying gate
            availability (edge connections are used for gates whose availability
            is unspecified by `availability` or whose value there is `"all-edges"`).

        prep_names : list or tuple of str, optional (default ('rho0',))
            List of strings corresponding to the names of the native state preparation
            operations supported by this processor specification. State preparation names
            must start with 'rho'.

        povm_names : list or tuple of str, optional (default ('Mdefault',))
            List of strings corresponding to the names of the native POVMs
            supported by this processor specification. POVM names must start with
            'M'.

        instrument_names : list or tuple of str, optional (default ())
            List of strings corresponding to the names of the quantum instruments
            supported by this processor specification. Instrument names must start with
            'I'.
        
        nonstd_preps : dict, optional (default None)
            Dictionary mapping preparation names (as specified in `prep_names`) to corresponding
            state preparations. The values of this dictionary can be the following specifiers:
                  
            - numpy ndarray: numpy vector corresponding to the dense representation of the pure
              state corresponding to this state preparation, written in the standard/computational
              basis.
            - string specifiers: For string state preparation specifiers there are two prefixes supported
              which determine the parsing applied for conversion to a corresponding state preparation.:
              The first prefix is 'rho_'. When this prefix is used, any digits proceeding in the string
              are interpreted as digits of the base d number (where d is appropriate dimensions of the qudit
              subsystems, though note this dimension might vary for each subsystem) labeling a standard basis state. 
              E.g. 'rho_01' when both subsystems are qubits corresponds to the state |01>. 'rho_12' when the two subsystems
              are qutrits is the state |12>, etc. The second prefix is 'rho' (w/o the underscore). When this
              prefix is used the following digits are interpreted as an integer. This integer is then converted
              into a base d (see comment above about mixed dimensions) number labeling the corresponding standard
              basis state (with the conversion using right-LSB convention).
        
        nonstd_povms : dict, optional (default None)
            Dictionary mapping POVM names (as specified in `povm_names`) to corresponding POVMs. The values of
            this dictionary can be the following specifiers:

            - string specifiers: Presently two special string specifiers are supported, 'Mdefault' and 'Mz',
              both of which map to POVMs for computational-basis readout with the appropriate dimensions.
            - dictionary: A dictionary whose keys are effect labels, and whose values are specifiers used to construct
              corresponding effects. Effect specifiers can themselves take two forms:
              - list of numpy arrays: List of numpy arrays corresponding to the component pure states whose corresponding
                projectors (density matrix vectors) are summed to produce this POVM effect. When there is only a single
                such pure state then one can alternatively use that numpy array directly as the value (without wrapping 
                in a list) for convenience. E.g. to construct a two-qubit, two-outcome, POVM corresponding to parity readout wherein
                each POVM effect corresponds to a rank-2 projector onto the even or odd computational subspace the complete POVM
                specifier would be:
                {'even': [np.array([1,0,0,0], np.array([0,0,0,1])], 'odd': [np.array([0,1,0,0], np.array([0,0,1,0])]}
              -list of string specifiers: Alternatively one can specify a list of effect specifiers using special string
               notation. String specifiers can take three formats:
                1. They can be strings which directly correspond to the desired output bit/ditstring in the standard basis.
                   E.g. "0000" or "2212" 
                2. Strings prefixed by either 'E_' or 'E' (w/o an underscore). In the first case any digits proceeding the
                   "E_" are interpreted as a bit/ditstring written in whatever base is appropriate given the qudit dimensions.
                   If prefixed by "E" (w/o an underscore) the proceeding digits are interpreted as an integer and converted into
                   a base d number using right-LSB convention. E.g. 'E_0000' corresponds to the state |0000>, and E15 corresponds
                   to |1111> (assuming this was acting on 4-qubits).

        nonstd_instruments : dict, optional (default None)
            Dictionary mapping instrument names (as specified in `instrument_names`) to corresponding instruments. The values
            of this dictionary can be the following specifiers:

            - string specifiers: Presently only one special string specifier is supported, 'Iz'. This corresponds to a quantum
              instrument for computational-basis readout.
            - dictionary: A dictionary whose keys are instrument effect labels, and whose values are specifiers used to construct the
              corresponding instrument effects. Instrument effect specifiers can take the following form:
              - numpy array: A numpy array corresponding to the dense representation of the instrument effect.
              - lists of 2-tuples: Each tuple in this list of 2-tuples is such that the first element corresponds to a POVM effect
                specifier (see `nonstd_povms` for supported options), and the second element is a state preparation specifier
                (see `nonstd_preps` for supported options). These specifiers are used to construct appropriate effect and preparation
                representations which are then have their outer product taken. This is done for each 2-tuple, and the outer products are
                then summed to get the overall instrument effect. In the case where there is only a single 2-tuple for an instrument effect
                this tuple can be used directly as the dictionary value (w/o being wrapped in a list) for convenience.

        qubit_labels : list or tuple, optional
            The labels (integers or strings) of the qubits.  If `None`, then the integers starting with zero are used.

        aux_info : dict, optional
            Any additional information that should be attached to this processor spec.
        """
        num_qudits = len(qudit_labels)
        assert(len(qudit_udims) == num_qudits), "length of `qudit_labels` must equal that of `qubit_udims`!"
        assert(not (len(qudit_labels) > 1 and availability is None and geometry is None)), \
            "For multi-qudit processors you must specify either the geometry or the availability!"

        if nonstd_gate_unitaries is None:
            nonstd_gate_unitaries = {}
        if nonstd_gate_num_qudits is None:
            nonstd_gate_num_qudits = {}
        arity_unitary_overlap = set(nonstd_gate_unitaries).intersection(nonstd_gate_num_qudits)
        if arity_unitary_overlap:
            raise ValueError("Non-standard gates cannot be given in both `nonstd_gate_unitaries` and "
                             "`nonstd_gate_num_qudits`: %s" % sorted(arity_unitary_overlap))

        _validate_gate_names(gate_names, 'gate_names')
        _validate_gate_names(nonstd_gate_unitaries, 'nonstd_gate_unitaries')
        _validate_gate_names(nonstd_gate_num_qudits, 'nonstd_gate_num_qudits')

        #Store inputs for adding models later
        self.gate_names = tuple(gate_names[:])  # copy & cast to tuple
        self.nonstd_gate_unitaries = nonstd_gate_unitaries.copy() if (nonstd_gate_unitaries is not None) else {}
        self.nonstd_gate_num_qudits = {
            gname: int(nqudits) for gname, nqudits in nonstd_gate_num_qudits.items()
        }
        self.prep_names = tuple(prep_names[:])
        self.nonstd_preps = nonstd_preps.copy() if (nonstd_preps is not None) else {}
        self.povm_names = tuple(povm_names[:])
        self.nonstd_povms = nonstd_povms.copy() if (nonstd_povms is not None) else {}
        self.instrument_names = tuple(instrument_names[:])
        self.nonstd_instruments = nonstd_instruments.copy() if (nonstd_instruments is not None) else {}

        # Store the unitary matrices defining the gates, as it is convenient to have these easily accessible.
        self.gate_unitaries = dict()
        std_gate_unitaries = _itgs.standard_gatename_unitaries()
        for gname in gate_names:
            if gname in nonstd_gate_unitaries:
                if callable(nonstd_gate_unitaries[gname]):
                    try:
                        assert(len(nonstd_gate_unitaries[gname].shape) == 2), \
                            "Continuously parameterized gates' `shape` attribute must be a 2-tuple!"
                    except AttributeError:
                        raise ValueError("Continuously parameterized gates must have a `shape` attribute!")
                self.gate_unitaries[gname] = nonstd_gate_unitaries[gname]
                if 'idle' in gname and (availability is None or gname not in availability):
                    # apply default availability of [None] rather than all-edges to idle gates
                    availability = {} if availability is None else availability.copy()  # get a copy of the availability
                    availability[gname] = [None]  # and update availability for later processing
            elif gname in self.nonstd_gate_num_qudits:
                if self.nonstd_gate_num_qudits[gname] <= 0:
                    raise ValueError("Gate arity for %s must be positive!" % gname)
            elif gname in std_gate_unitaries:
                self.gate_unitaries[gname] = std_gate_unitaries[gname]
            elif 'idle' in gname:  # interpret gname as an idle gate on the given number of qudits (all by default)
                availability = {} if availability is None else availability.copy()  # get a copy of the availability
                if gname in availability:
                    assert(isinstance(availability[gname], (tuple, list))), \
                        "Inferred idle gates need a tuple-like availability!"  # (can't deal with, e.g. "all-edges" yet)
                    avail = availability[gname]
                    if len(avail) == 0: nq = num_qudits  # or should we error?
                    elif avail[0] is None: nq = num_qudits
                    else: nq = len(avail[0])
                else:
                    nq = num_qudits  # if no availability is given, assume an idle on *all* the qudits
                    availability[gname] = [None]  # and update availability for later processing
                self.gate_unitaries[gname] = nq  # an identity gate
            else:
                raise ValueError(
                    str(gname) + " is not a valid 'standard' gate name, it must be given in "
                    "`nonstd_gate_unitaries` or `nonstd_gate_num_qudits`")

        # Note: do *not* store the complex vectors defining states, POVM effects, and instrument members
        # as these can be large n-qudit vectors.

        # Set self.qudit_graph  (note QubitGraph is not actually qubit specific -- works fine for labelled qudits too)
        if geometry is None:
            self.qudit_graph = _qgraph.QubitGraph(qudit_labels)  # creates a graph with no edges
        elif isinstance(geometry, _qgraph.QubitGraph):
            self.qudit_graph = geometry
            assert(set(self.qudit_graph.node_names) == set(qudit_labels))  # ordering not important
        else:  # assume geometry is a string
            self.qudit_graph = _qgraph.QubitGraph.common_graph(num_qudits, geometry, directed=True,
                                                               qubit_labels=qudit_labels, all_directions=True)
        self.qudit_labels = tuple(qudit_labels)
        self.qudit_udims = tuple(qudit_udims)
        assert(len(self.qudit_labels) == len(self.qudit_udims))

        # Set availability
        if availability is None: 
            availability = {}
        self.availability = {gatenm: availability.get(gatenm, 'all-edges') for gatenm in self.gate_names}
        # if _Lbl(gatenm).sslbls is not None NEEDED?

        self.compiled_from = None  # could hold (QuditProcessorSpec, compilations) tuple if not None
        self.aux_info = aux_info if (aux_info is not None) else {}  # can hold anything additional
        super(QuditProcessorSpec, self).__init__()

    def _to_nice_serialization(self):
        state = super()._to_nice_serialization()

        #Note:self.nonstd_gate_unitaries can contain matrices OR callable objects OR integers
        nonstd_unitaries = {k: (obj.to_nice_serialization() if isinstance(obj, _NicelySerializable)
                                else (int(obj) if isinstance(obj, (int, _np.int64)) else self._encodemx(obj)))
                            for k, obj in self.nonstd_gate_unitaries.items()}

        def _serialize_state(obj):
            return (obj.to_nice_serialization() if isinstance(obj, _NicelySerializable)
                    else (obj if isinstance(obj, str) else self._encodemx(obj)))

        # NicelySerializable is commented out while ModelMembers inherit from it but do not implement
        # a non-base to_nice_serialization() method
        def _serialize_povm_effect(obj):
            if isinstance(obj, str): return obj
            #if isinstance(obj, _NicelySerializable): return obj.to_nice_serialization()
            if isinstance(obj, (list, tuple)): return [_serialize_state(v) for v in obj]
            if isinstance(obj, _np.ndarray): return [_serialize_state(obj)]  # turn into list!
            raise ValueError("Cannot serialize POVM effect specifier of type %s!" % str(type(obj)))

        def _serialize_povm(obj):
            if isinstance(obj, str): return obj
            #if isinstance(obj, _NicelySerializable): return obj.to_nice_serialization()
            if isinstance(obj, dict): return {k: _serialize_povm_effect(v) for k, v in obj.items()}
            raise ValueError("Cannot serialize POVM specifier of type %s!" % str(type(obj)))

        def _serialize_instrument_member(obj):
            if isinstance(obj, str): return obj
            #if isinstance(obj, _NicelySerializable): return obj.to_nice_serialization()
            if isinstance(obj, (list, tuple)):
                assert(all([isinstance(rank1op_spec, (list, tuple)) and len(rank1op_spec) == 2
                           for rank1op_spec in obj]))
                return [(_serialize_state(espec), _serialize_state(rspec)) for espec, rspec in obj]
            if isinstance(obj, _LinearOp): return [_serialize_state(obj.to_dense())]
            raise ValueError("Cannot serialize Instrument member specifier of type %s!" % str(type(obj)))

        def _serialize_instrument(obj):
            if isinstance(obj, str): return obj
            #if isinstance(obj, _NicelySerializable): return obj.to_nice_serialization()
            if isinstance(obj, dict): return {k: _serialize_instrument_member(v) for k, v in obj.items()}
            raise ValueError("Cannot serialize Instrument specifier of type %s!" % str(type(obj)))

        nonstd_preps = {k: _serialize_state(obj) for k, obj in self.nonstd_preps.items()}
        nonstd_povms = {k: _serialize_povm(obj) for k, obj in self.nonstd_povms.items()}
        # Serialize as a list of [name, spec] pairs so that compound (Label/tuple) names keep
        # their structure and sslbl types.  The old format was a dict whose keys were flattened
        # with ':'.join(map(str, k)) -- a lossy transform that exploded plain-string names
        # character-by-character and coerced integer sslbls to strings.
        nonstd_instruments = [[k if isinstance(k, str) else list(k), _serialize_instrument(obj)]
                              for k, obj in self.nonstd_instruments.items()]

        state.update({'qudit_labels': list(self.qudit_labels),
                      'qudit_udims': list(self.qudit_udims),
                      'gate_names': list(self.gate_names),  # Note: not labels, just strings, so OK
                      'nonstd_gate_unitaries': nonstd_unitaries,
                      'nonstd_gate_num_qudits': self.nonstd_gate_num_qudits,
                      'availability': self.availability,  # should just have native types
                      'prep_names': list(self.prep_names),
                      'nonstd_preps': nonstd_preps,
                      'povm_names': list(self.povm_names),
                      'nonstd_povms': nonstd_povms,
                      'instrument_names': list(self.instrument_names),
                      'nonstd_instruments': nonstd_instruments,
                      'geometry': self.qudit_graph.to_nice_serialization(),
                      'aux_info': self.aux_info
                      })
        return state

    @classmethod
    def _nonstd_elements_from_serialization(cls, state):

        nonstd_gate_unitaries = {}
        for k, obj in state['nonstd_gate_unitaries'].items():
            if isinstance(obj, int):
                nonstd_gate_unitaries[k] = obj
            elif isinstance(obj, dict) and "module" in obj:  # then a NicelySerializable object
                nonstd_gate_unitaries[k] = _NicelySerializable.from_nice_serialization(obj)
            else:  # assume a matrix encoding of some sort (could be list or dict)
                nonstd_gate_unitaries[k] = cls._decodemx(obj)

        def _unserialize_state(obj):
            if isinstance(obj, str): return obj
            elif isinstance(obj, dict) and "module" in obj:  # then a NicelySerializable object
                return _NicelySerializable.from_nice_serialization(obj)
            else:  # assume a matrix encoding of some sort (could be list or dict)
                return cls._decodemx(obj)

        def _unserialize_povm_effect(obj):
            if isinstance(obj, str): return obj
            elif isinstance(obj, dict) and "module" in obj:  # then a NicelySerializable object
                return _NicelySerializable.from_nice_serialization(obj)
            elif isinstance(obj, dict): return _unserialize_state(obj)  # assume a serialized array
            elif isinstance(obj, list): return [_unserialize_state(v) for v in obj]
            raise ValueError("Cannot unserialize POVM effect specifier of type %s!" % str(type(obj)))

        def _unserialize_povm(obj):
            if isinstance(obj, str): return obj
            elif isinstance(obj, dict) and "module" in obj:  # then a NicelySerializable object
                return _NicelySerializable.from_nice_serialization(obj)
            elif isinstance(obj, dict): return {k: _unserialize_povm_effect(v) for k, v in obj.items()}
            raise ValueError("Cannot unserialize POVM specifier of type %s!" % str(type(obj)))

        def _unserialize_instrument_member(obj):
            if isinstance(obj, str): return obj
            elif isinstance(obj, dict) and "module" in obj:  # then a NicelySerializable object
                return _NicelySerializable.from_nice_serialization(obj)
            elif isinstance(obj, list):
                if len(obj) == 2:
                    return [(_unserialize_state(espec), _unserialize_state(rspec)) for espec, rspec in obj]
                else:
                    # TODO: Not quite right parameterization
                    # Problem is linking everything properly...
                    # Really should build a mmg for the pspec or something
                    return _FullOp(_unserialize_state(obj[0]))
            raise ValueError("Cannot unserialize Instrument member specifier of type %s!" % str(type(obj)))

        def _unserialize_instrument(obj):
            if isinstance(obj, str): return obj
            elif isinstance(obj, dict) and "module" in obj:  # then a NicelySerializable object
                return _NicelySerializable.from_nice_serialization(obj)
            elif isinstance(obj, dict): return {k: _unserialize_instrument_member(v) for k, v in obj.items()}
            raise ValueError("Cannot unserialize Instrument specifier of type %s!" % str(type(obj)))

        nonstd_preps = {k: _unserialize_state(obj) for k, obj in state.get('nonstd_preps', {}).items()}
        nonstd_povms = {k: _unserialize_povm(obj) for k, obj in state.get('nonstd_povms', {}).items()}

        # Note: compound (sslbls-qualified) instrument names are reconstructed as plain tuples,
        # both here and for `instrument_names` in the _from_nice_serialization methods.  This
        # differs from the symplectic_reps handling in QubitProcessorSpec._from_nice_serialization
        # and from ModelMemberGraph.load_modelmembers_from_serialization_dict, both of which
        # rebuild Label objects.
        serial_instruments = state.get('nonstd_instruments', [])
        if isinstance(serial_instruments, dict):
            # Legacy format: keys were flattened to strings with ':'.join(map(str, key)), which
            # exploded plain-string names character-by-character (e.g. 'Iparity' -> 'I:p:a:r:i:t:y')
            # and coerced integer sslbls to strings (e.g. ('Iz', 0) -> 'Iz:0').  Repair each key by
            # finding the instrument name whose flattening reproduces it -- `instrument_names`
            # round-trips faithfully, so it serves as ground truth.  Unmatched keys fall back to
            # the old split-on-colon reconstruction.
            instrument_names = [_tuplize(iname) for iname in state.get('instrument_names', [])]
            flattened_names = {':'.join(map(str, iname)): iname for iname in instrument_names}
            nonstd_instruments = {flattened_names.get(k, tuple(k.split(':'))): _unserialize_instrument(obj)
                                  for k, obj in serial_instruments.items()}
        else:
            nonstd_instruments = {_tuplize(k): _unserialize_instrument(obj) for k, obj in serial_instruments}

        return nonstd_gate_unitaries, nonstd_preps, nonstd_povms, nonstd_instruments

    @classmethod
    def _from_nice_serialization(cls, state):
        nonstd_gate_unitaries, nonstd_preps, nonstd_povms, nonstd_instruments = \
            cls._nonstd_elements_from_serialization(state)

        availability = {k: _tuplize(v) for k, v in state['availability'].items()}
        geometry = _qgraph.QubitGraph.from_nice_serialization(state['geometry'])

        return cls(state['qudit_labels'], state['qudit_udims'], state['gate_names'], nonstd_gate_unitaries,
                   availability, geometry, state['prep_names'], state['povm_names'],
                   [_tuplize(iname) for iname in state['instrument_names']],
                   nonstd_preps, nonstd_povms, nonstd_instruments, state['aux_info'],
                   nonstd_gate_num_qudits=state.get('nonstd_gate_num_qudits', {}))

    @property
    def num_qudits(self):
        """ The number of qudits. """
        return len(self.qudit_labels)

    def prep_specifier(self, name):
        """
        The specifier for a given state preparation name.

        The returned value specifies a state in one of several ways.  It can
        either be a string identifying a standard state preparation (like `"rho0"`),
        or a complex array describing a pure state.

        Parameters
        ----------
        name : str
            The name of the state preparation to access.

        Returns
        -------
        str or numpy.ndarray
        """
        if name in self.nonstd_preps:
            return self.nonstd_preps[name]
        else:
            # assert(is_standard_prep_name(name)) TODO
            return name

    def povm_specifier(self, name):
        """
        The specifier for a given POVM name.

        The returned value specifies a POVM in one of several ways.  It can
        either be a string identifying a standard POVM (like `"Mz"`),
        or a dictionary with values describing the pure states that each element
        of the POVM projects onto.  Each value can be either a string describing
        a standard state or a complex array.

        Parameters
        ----------
        name : str
            The name of the POVM to access.

        Returns
        -------
        str or numpy.ndarray
        """
        if name in self.nonstd_povms:
            return self.nonstd_povms[name]
        else:
            # assert(is_standard_povm_name(name)) TODO
            return name

    def instrument_specifier(self, name):
        """
        The specifier for a given instrument name.

        The returned value specifies an instrument in one of several ways.  It can
        either be a string identifying a standard instrument (like `"Iz"`),
        or a dictionary with values that are lists/tuples of 2-tuples describing each instrument
        member as the sum of rank-1 process matrices.  Each 2-tuple element can be a
        string describing a standard state or a complex array describing an arbitrary pure state.

        Parameters
        ----------
        name : str
            The name of the state preparation to access.

        Returns
        -------
        str or dict
        """
        if name in self.nonstd_instruments:
            return self.nonstd_instruments[name]
        else:
            # assert(is_standard_instrument_name(name)) TODO
            return name

    @property
    def primitive_op_labels(self):
        """ All the primitive operation labels derived from the gate names and availabilities """
        ret = []
        for gn in self.gate_names:
            if gn.startswith('{') and gn.endswith('}'): continue  # skip implicit gate names
            avail = self.resolved_availability(gn, 'tuple')
            ret.extend([_Lbl(gn, sslbls) for sslbls in avail])
        return tuple(ret)

    def gate_num_qudits(self, gate_name):
        """
        The number of qudits that a given gate acts upon.

        Parameters
        ----------
        gate_name : str
            The name of the gate.

        Returns
        -------
        int
        """
        if gate_name in self.nonstd_gate_num_qudits:
            return self.nonstd_gate_num_qudits[gate_name]
        unitary = self.gate_unitaries[gate_name]
        if unitary is None: return len(self.qudit_labels)  # unitary=None => identity on all qudits
        if isinstance(unitary, (int, _np.int64)): return unitary  # unitary=int => identity in n qudits
        return int(round(_np.log2(unitary.shape[0])))  # possibly factory *function* SHAPE (unitary may be callable)

    def rename_gate_inplace(self, existing_gate_name, new_gate_name):
        """
        Renames a gate within this processor specification.

        Parameters
        ----------
        existing_gate_name : str
            The existing gate name you want to change.

        new_gate_name : str
            The new gate name.

        Returns
        -------
        None
        """
        if existing_gate_name not in self.gate_names:
            raise ValueError("'%s' is not an existing gate name!" % str(existing_gate_name))
        _validate_gate_names([new_gate_name], 'new_gate_name')

        def rename(nm):
            return new_gate_name if (nm == existing_gate_name) else nm

        self.gate_names = tuple([rename(nm) for nm in self.gate_names])
        self.nonstd_gate_unitaries = {rename(k): v for k, v in self.nonstd_gate_unitaries.items()}
        self.nonstd_gate_num_qudits = {rename(k): v for k, v in self.nonstd_gate_num_qudits.items()}
        self.gate_unitaries = {rename(k): v for k, v in self.gate_unitaries.items()}
        self.availability = {rename(k): v for k, v in self.availability.items()}

    def _nonstd_gate_num_qudits_for_clone(self, gate_names=None):
        """Return arity-only gate metadata for a cloned processor spec."""
        if gate_names is None:
            return self.nonstd_gate_num_qudits.copy()
        gate_name_set = set(gate_names)
        return {
            gn: nqudits
            for gn, nqudits in self.nonstd_gate_num_qudits.items()
            if gn in gate_name_set
        }

    def resolved_availability(self, gate_name, tuple_or_function="auto"):
        """
        The availability of a given gate, resolved as either a tuple of sslbl-tuples or a function.

        This function does more than just access the `availability` attribute, as this may
        hold special values like `"all-edges"`.  It takes the value of `self.availability[gate_name]`
        and resolves and converts it into the desired format: either a tuple of state-space labels
        or a function with a single state-space-labels-tuple argument.

        Parameters
        ----------
        gate_name : str
            The gate name to get the availability of.

        tuple_or_function : {'tuple', 'function', 'auto'}
            The type of object to return.  `'tuple'` means a tuple of state space label tuples,
            e.g. `((0,1), (1,2))`.  `'function'` means a function that takes a single state
            space label tuple argument and returns `True` or `False` to indicate whether the gate
            is available on the given target labels.  If `'auto'` is given, then either a tuple or
            function is returned - whichever is more computationally convenient.

        Returns
        -------
        tuple or function
        """
        assert(tuple_or_function in ('tuple', 'function', 'auto'))
        avail_entry = self.availability.get(gate_name, 'all-edges')
        gate_nqudits = self.gate_num_qudits(gate_name)
        return self._resolve_availability(avail_entry, gate_nqudits, tuple_or_function)

    def _resolve_availability(self, avail_entry, gate_nqudits, tuple_or_function="auto"):

        if callable(avail_entry):  # a boolean function(sslbls)
            if tuple_or_function == "tuple":
                return tuple([sslbls for sslbls in _itertools.permutations(self.qudit_labels, gate_nqudits)
                              if avail_entry(sslbls)])
            return avail_entry  # "auto" also comes here

        elif avail_entry == 'all-combinations':
            if tuple_or_function == "function":
                def _f(sslbls):
                    return set(sslbls).issubset(self.qudit_labels) and tuple(sslbls) == tuple(sorted(sslbls))
                return _f
            return tuple(_itertools.combinations(self.qudit_labels, gate_nqudits))  # "auto" also comes here

        elif avail_entry == 'all-permutations':
            if tuple_or_function == "function":
                def _f(sslbls):
                    return set(sslbls).issubset(self.qudit_labels)
                return _f
            return tuple(_itertools.permutations(self.qudit_labels, gate_nqudits))  # "auto" also comes here

        elif avail_entry == 'all-edges':
            assert(gate_nqudits in (1, 2)), \
                "I don't know how to place a %d-qudit gate on graph edges yet" % gate_nqudits
            if tuple_or_function == "function":
                def _f(sslbls):
                    if len(sslbls) == 1: return True
                    elif len(sslbls) == 2: return self.qudit_graph.is_directly_connected(sslbls[0], sslbls[1])
                    else: raise NotImplementedError()
                return _f

            # "auto" also comes here:
            if gate_nqudits == 1: return tuple([(i,) for i in self.qudit_labels])
            elif gate_nqudits == 2: return tuple(self.qudit_graph.edges(double_for_undirected=True))
            else: raise NotImplementedError()

        elif avail_entry in ('arbitrary', '*'):  # indicates user supplied factory determines allowed sslbls
            return '*'  # special signal value for this case

        else:
            if not isinstance(avail_entry, (list, tuple)):
                raise ValueError("Unrecognized availability entry: " + str(avail_entry))
            if tuple_or_function == "function":
                def _f(sslbls):
                    return sslbls in avail_entry
                return _f
            return avail_entry  # "auto" also comes here

    def is_available(self, gate_label):
        """
        Check whether a gate at a given location is available.

        Parameters
        ----------
        gate_label : Label
            The gate name and target labels to check availability of.

        Returns
        -------
        bool
        """
        if not isinstance(gate_label, _Lbl):
            gate_label = _Lbl(gate_label)
        test_fn = self.resolved_availability(gate_label.name, "function")
        if test_fn == '*':
            return True  # really should check gate factory function somehow? TODO
        else:
            return test_fn(gate_label.sslbls)

    def available_gatenames(self, sslbls):
        """
        List all the gate names that are available *within* a set of state space labels.

        This function finds all the gate names that are available for at least a
        subset of `sslbls`.

        Parameters
        ----------
        sslbls : tuple
            The state space labels to find availability within.

        Returns
        -------
        tuple of strings
            A tuple of gate names (strings).
        """
        ret = []
        for gn in self.gate_names:
            gn_nqudits = self.gate_num_qudits(gn)
            avail_fn = self.resolved_availability(gn, tuple_or_function="function")
            if gn_nqudits > len(sslbls): continue  # gate has too many qudits to fit in sslbls
            if any((avail_fn(sslbls_subset) for sslbls_subset in _itertools.permutations(sslbls, gn_nqudits))):
                ret.append(gn)
        return tuple(ret)

    def available_gatelabels(self, gate_name, sslbls):
        """
        List all the gate labels that are available for `gate_name` on at least a subset of `sslbls`.

        Parameters
        ----------
        gate_name : str
            The gate name.

        sslbls : tuple
            The state space labels to find availability within.

        Returns
        -------
        tuple of Labels
            The available gate labels (all with name `gate_name`).
        """
        gate_nqudits = self.gate_num_qudits(gate_name)
        avail_fn = self.resolved_availability(gate_name, tuple_or_function="function")
        if gate_nqudits > len(sslbls): return ()  # gate has too many qudits to fit in sslbls
        return tuple((_Lbl(gate_name, sslbls_subset) for sslbls_subset in _itertools.permutations(sslbls, gate_nqudits)
                     if avail_fn(sslbls_subset)))

    @lru_cache(maxsize=100)
    def compute_ops_on_qudits(self):
        """
        Constructs a dictionary mapping tuples of state space labels to the operations available on them.

        Returns
        -------
        dict
            A dictionary with keys that are state space label tuples and values that are lists
            of gate labels, giving the available gates on those target labels.
        """
        ops_on_qudits = _collections.defaultdict(list)
        for gn in self.gate_names:
            #if gn in clifford_gates:
            for sslbls in self.resolved_availability(gn, 'tuple'):
                ops_on_qudits[sslbls].append(_Lbl(gn, sslbls))

        return ops_on_qudits

    def subset(self, gate_names_to_include='all', qudit_labels_to_keep='all'):
        """
        Construct a smaller processor specification by keeping only a select set of gates from this processor spec.

        Parameters
        ----------
        gate_names_to_include : list or tuple or set
            The gate names that should be included in the returned processor spec.

        Returns
        -------
        QuditProcessorSpec
        """
        if gate_names_to_include == 'all': gate_names_to_include = self.gate_names
        if qudit_labels_to_keep == 'all': qudit_labels_to_keep = self.qudit_labels

        gate_names = [gn for gn in gate_names_to_include if gn in self.gate_names]
        gate_unitaries = {gn: self.gate_unitaries[gn] for gn in gate_names if gn in self.gate_unitaries}
        qudit_labels = [ql for ql in qudit_labels_to_keep if ql in self.qudit_labels]
        qudit_udims_lookup = {ql: udim for ql, udim in zip(self.qudit_labels, self.qudit_udims)}
        qudit_udims = [qudit_udims_lookup[ql] for ql in qudit_labels]

        if len(qudit_labels) != len(qudit_labels_to_keep):
            raise ValueError("Some of specified qudit_labels_to_keep (%s) aren't in this procesor spec (%s)!"
                             % (str(qudit_labels_to_keep), str(self.qudit_labels)))

        def keep_avail_tuple(tup):
            if tup is None: return True  # always keep `None` availability elements
            return set(tup).issubset(qudit_labels)

        availability = {}
        for gn in gate_names:
            if isinstance(self.availability[gn], (list, tuple)):
                availability[gn] = tuple(filter(keep_avail_tuple, self.availability[gn]))
            else:
                availability[gn] = self.availability[gn]

        qudit_graph = self.qudit_graph.subgraph(qudit_labels, reset_nodes=False)

        return QuditProcessorSpec(qudit_labels, qudit_udims, gate_names, gate_unitaries, availability,
                                  qudit_graph,
                                  nonstd_gate_num_qudits=self._nonstd_gate_num_qudits_for_clone(gate_names))

    def map_qudit_labels(self, mapper):
        """
        Creates a new QuditProcessorSpec whose qudit labels are updated according to the mapping function `mapper`.

        Parameters
        ----------
        mapper : dict or function
            A dictionary whose keys are the existing self.qudit_labels values
            and whose value are the new labels, or a function which takes a
            single (existing qudit-label) argument and returns a new qudit label.

        Returns
        -------
        QuditProcessorSpec
        """
        def mapper_func(line_label): return mapper[line_label] \
            if isinstance(mapper, dict) else mapper(line_label)

        mapped_qudit_labels = tuple(map(mapper_func, self.qudit_labels))

        qudit_udims_lookup = {ql: udim for ql, udim in zip(self.qudit_labels, self.qudit_udims)}
        mapped_qudit_udims = [qudit_udims_lookup[ql] for ql in self.qudit_labels]

        availability = {}
        for gn in self.gate_names:
            if isinstance(self.availability[gn], (list, tuple)):
                availability[gn] = tuple([(tuple(map(mapper_func, avail_el)) if (avail_el is not None) else None)
                                          for avail_el in self.availability[gn]])
                #Note: above `None` handling means that a gate with `None` in its availability (e.g. a global idle) has
                # this availability retained, meaning it remains a gate that acts on *all* the qudits, even though that
                # may be fewer than it did originally.  This is similar to how non-tuple cases work, e.g. "all-edges"
            else:
                availability[gn] = self.availability[gn]

        qudit_graph = self.qudit_graph.map_qubit_labels(mapper)

        if isinstance(self, QubitProcessorSpec):  # map to a QubitProcessorSpec even if we call map_qudit_labels
            assert(all([udim == 2 for udim in mapped_qudit_udims]))
            return QubitProcessorSpec(
                self.num_qubits, self.gate_names, self.gate_unitaries, availability,
                qudit_graph, mapped_qudit_labels,
                nonstd_gate_symplecticreps=self._nonstd_gate_symplecticreps_for_clone(mapper=mapper_func),
                prep_names=self.prep_names, povm_names=self.povm_names, instrument_names=self.instrument_names,
                nonstd_preps=self.nonstd_preps, nonstd_povms=self.nonstd_povms,
                nonstd_instruments=self.nonstd_instruments, aux_info=self.aux_info,
                gate_arg_label_indices=self.gate_arg_label_indices,
                nonstd_gate_num_qubits=self.nonstd_gate_num_qudits)
        else:
            return QuditProcessorSpec(mapped_qudit_labels, mapped_qudit_udims, self.gate_names, self.gate_unitaries,
                                      availability, qudit_graph,
                                      nonstd_gate_num_qudits=self.nonstd_gate_num_qudits)

    @property
    def idle_gate_names(self):
        """The gate names that correspond to idle operations."""
        ret = []
        for gn, unitary in self.gate_unitaries.items():
            if callable(unitary): continue  # factories can't be idle gates
            #TODO: add case for (unitary is None) if this is interpreted as a global idle
            if isinstance(unitary, (int, _np.int64)) or _np.allclose(unitary, _np.identity(unitary.shape[0], 'd')):
                ret.append(gn)
        return ret

    @property
    def global_idle_gate_name(self):
        """The (first) gate name that corresponds to a global idle operation."""
        for gn in self.idle_gate_names:
            avail = self.resolved_availability(gn, 'tuple')
            if None in avail or self.qudit_labels in avail:
                return gn
        return None

    @property
    def global_idle_layer_label(self):
        """ Similar to global_idle_gate_name but include the appropriate sslbls (either `None` or all the qudits) """
        for gn in self.idle_gate_names:
            avail = self.resolved_availability(gn, 'tuple')
            if None in avail:
                return _Lbl(gn, None)
            elif self.qudit_labels in avail:
                return _Lbl(gn, self.qudit_labels)
        return None


class QubitProcessorSpec(QuditProcessorSpec):
    """
    The device specification for a one or more qudit quantum computer.
    """
    def __init__(self, num_qubits, gate_names, nonstd_gate_unitaries=None, availability=None,
                 geometry=None, qubit_labels=None, nonstd_gate_symplecticreps=None,
                 prep_names=('rho0',), povm_names=('Mdefault',), instrument_names=(),
                 nonstd_preps=None, nonstd_povms=None, nonstd_instruments=None, aux_info=None,
                 gate_arg_label_indices=None, nonstd_gate_num_qubits=None):
        """
        Parameters
        ----------
        num_qubits : int
            The number of qubits in the device.

        gate_names : list of strings
            The names of gates in the device.  This may include standard gate
            names known by pyGSTi (see below) or names which appear in the
            `nonstd_gate_unitaries` argument. The set of standard gate names
            includes, but is not limited to:

            - 'Gi' : the 1Q idle operation
            - 'Gx','Gy','Gz' : 1-qubit pi/2 rotations
            - 'Gxpi','Gypi','Gzpi' : 1-qubit pi rotations
            - 'Gh' : Hadamard
            - 'Gp' : phase or S-gate (i.e., ((1,0),(0,i)))
            - 'Gcphase','Gcnot','Gswap' : standard 2-qubit gates

            Alternative names can be used for all or any of these gates, but
            then they must be explicitly defined in the `nonstd_gate_unitaries`
            dictionary.  Including any standard names in `nonstd_gate_unitaries`
            overrides the default (builtin) unitary with the one supplied.

        nonstd_gate_unitaries: dictionary of numpy arrays
            A dictionary with keys that are gate names (strings) and values that are numpy arrays specifying
            quantum gates in terms of unitary matrices. This is an additional "lookup" database of unitaries -
            to add a gate to this `QubitProcessorSpec` its names still needs to appear in the `gate_names` list.
            This dictionary's values specify additional (target) native gates that can be implemented in the device
            as unitaries acting on ordinary pure-state-vectors, in the standard computationl basis. These unitaries
            need not, and often should not, be unitaries acting on all of the qubits. E.g., a CNOT gate is specified
            by a key that is the desired name for CNOT, and a value that is the standard 4 x 4 complex matrix for CNOT.
            All gate names must start with 'G'.  As an advanced behavior, a unitary-matrix-returning function which
            takes a single argument - a tuple of label arguments - may be given instead of a single matrix to create
            an operation *factory* which allows continuously-parameterized gates.  This function must also return
            an empty/dummy unitary when `None` is given as it's argument.

        availability : dict, optional
            A dictionary whose keys are some subset of the keys (which are gate names) `nonstd_gate_unitaries` and the
            strings (which are gate names) in `gate_names` and whose values are lists of qubit-label-tuples.  Each
            qubit-label-tuple must have length equal to the number of qubits the corresponding gate acts upon, and
            causes that gate to be available to act on the specified qubits. Instead of a list of tuples, values of
            `availability` may take the special values `"all-permutations"` and `"all-combinations"`, which as their
            names imply, equate to all possible permutations and combinations of the appropriate number of qubit labels
            (deterined by the gate's dimension). If a gate name is not present in `availability`, the default is
            `"all-permutations"`.  So, the availability of a gate only needs to be specified when it cannot act in every
            valid way on the qubits (e.g., the device does not have all-to-all connectivity).

        geometry : {"line","ring","grid","torus"} or QubitGraph, optional
            The type of connectivity among the qubits, specifying a graph used to
            define neighbor relationships.  Alternatively, a :class:`QubitGraph`
            object with `qubit_labels` as the node labels may be passed directly.
            This argument is only used as a convenient way of specifying gate
            availability (edge connections are used for gates whose availability
            is unspecified by `availability` or whose value there is `"all-edges"`).
        
        qubit_labels : list or tuple, optional
            The labels (integers or strings) of the qubits.  If `None`, then the integers starting with zero are used.

        nonstd_gate_symplecticreps : dict, optional
            A dictionary similar to `nonstd_gate_unitaries` that supplies, instead of a unitary matrix, the symplectic
            representation of a Clifford operations, given as a 2-tuple of numpy arrays. 
            Entries may be keyed by gate names or full :class:`Label` objects.  Values may also be callables that take
            a full gate label and return the symplectic representation for that label.  This is useful for gates whose
            Clifford action depends on label arguments.

        nonstd_gate_num_qubits : dict, optional
            A dictionary with keys that are gate names (strings) and values that give the number of qubits the gate
            acts on. This allows non-standard gates to be included without defining a unitary matrix. Such gates must
            supply any needed non-unitary metadata elsewhere, e.g. explicit Clifford symplectic representations, and
            unitary-dependent operations will fail when no unitary is available.

        prep_names : list or tuple of str, optional (default ('rho0',))
                List of strings corresponding to the names of the native state preparation
                operations supported by this processor specification. State preparation names
                must start with 'rho'.

        povm_names : list or tuple of str, optional (default ('Mdefault',))
            List of strings corresponding to the names of the native POVMs
            supported by this processor specification. POVM names must start with
            'M'.

        instrument_names : list or tuple of str, optional (default ())
            List of strings corresponding to the names of the quantum instruments
            supported by this processor specification. Instrument names must start with
            'I'.
        
        nonstd_preps : dict, optional (default None)
            Dictionary mapping preparation names (as specified in `prep_names`) to corresponding
            state preparations. The values of this dictionary can be the following specifiers:
                    
            - numpy ndarray: numpy vector corresponding to the dense representation of the pure
                state corresponding to this state preparation, written in the standard/computational
                basis.
            - string specifiers: For string state preparation specifiers there are two prefixes supported
                which determine the parsing applied for conversion to a corresponding state preparation.:
                The first prefix is 'rho_'. When this prefix is used, any digits proceeding in the string
                are interpreted as the bitstring labeling a standard basis state. 
                E.g. 'rho_01' corresponds to the state |01>. The second prefix is 'rho' (w/o the underscore). When this
                prefix is used the following digits are interpreted as an integer. This integer is then converted
                into a bitstring labeling the corresponding standard basis state (with the conversion using right-LSB convention).
        
        nonstd_povms : dict, optional (default None)
            Dictionary mapping POVM names (as specified in `povm_names`) to corresponding POVMs. The values of
            this dictionary can be the following specifiers:

            - string specifiers: Presently two special string specifiers are supported, 'Mdefault' and 'Mz',
                both of which map to POVMs for computational-basis readout with the appropriate dimensions.
            - dictionary: A dictionary whose keys are effect labels, and whose values are specifiers used to construct
                corresponding effects. Effect specifiers can themselves take two forms:
                - list of numpy arrays: List of numpy arrays corresponding to the component pure states whose corresponding
                projectors (density matrix vectors) are summed to produce this POVM effect. When there is only a single
                such pure state then one can alternatively use that numpy array directly as the value (without wrapping 
                in a list) for convenience. E.g. to construct a two-qubit, two-outcome, POVM corresponding to parity readout wherein
                each POVM effect corresponds to a rank-2 projector onto the even or odd computational subspace the complete POVM
                specifier would be:
                {'even': [np.array([1,0,0,0], np.array([0,0,0,1])], 'odd': [np.array([0,1,0,0], np.array([0,0,1,0])]}
                -list of string specifiers: Alternatively one can specify a list of effect specifiers using special string
                notation. String specifiers can take three formats:
                1. They can be strings which directly correspond to the desired output bit/ditstring in the standard basis.
                    E.g. "0000" or "1001". 
                2. Strings prefixed by either 'E_' or 'E' (w/o an underscore). In the first case any digits proceeding the
                    "E_" are interpreted as a bitstring.
                    If prefixed by "E" (w/o an underscore) the proceeding digits are interpreted as an integer and converted into
                    a base d number using right-LSB convention. E.g. 'E_0000' corresponds to the state |0000>, and E15 corresponds
                    to |1111> (assuming this was acting on 4-qubits).

        nonstd_instruments : dict, optional (default None)
            Dictionary mapping instrument names (as specified in `instrument_names`) to corresponding instruments. The values
            of this dictionary can be the following specifiers:

            - string specifiers: Presently only one special string specifier is supported, 'Iz'. This corresponds to a quantum
                instrument for computational-basis readout.
            - dictionary: A dictionary whose keys are instrument effect labels, and whose values are specifiers used to construct the
                corresponding instrument effects. Instrument effect specifiers can take the following form:
                - numpy array: A numpy array corresponding to the dense representation of the instrument effect.
                - lists of 2-tuples: Each tuple in this list of 2-tuples is such that the first element corresponds to a POVM effect
                specifier (see `nonstd_povms` for supported options), and the second element is a state preparation specifier
                (see `nonstd_preps` for supported options). These specifiers are used to construct appropriate effect and preparation
                representations which are then have their outer product taken. This is done for each 2-tuple, and the outer products are
                then summed to get the overall instrument effect. In the case where there is only a single 2-tuple for an instrument effect
                this tuple can be used directly as the dictionary value (w/o being wrapped in a list) for convenience.

        aux_info : dict, optional
            Any additional information that should be attached to this processor spec.

        gate_arg_label_indices : dict, optional
            A mapping from gate names to the argument indices that should be treated as state-space labels when a gate
            label is remapped into or out of compilation-template coordinates.  Arguments at these positions are mapped
            along with the label's `.sslbls`; all other arguments are left untouched.
        """
        assert(type(num_qubits) is int), "The number of qubits, n, should be an integer!"
        assert(not (num_qubits > 1 and availability is None and geometry is None)), \
            "For multi-qubit processors you must specify either the geometry or the availability!"

        #Default qubit_labels == integers
        if qubit_labels is None:
            if geometry is not None and isinstance(geometry, _qgraph.QubitGraph):  # geometry contains qubit labels
                qubit_labels = geometry.node_names
            else:
                qubit_labels = tuple(range(num_qubits))

        self._symplectic_reps = {}  # lazily-evaluated static symplectic representations for Clifford gates
        self._symplectic_rep_factories = {}
        if nonstd_gate_symplecticreps is not None:
            for key, srep in nonstd_gate_symplecticreps.items():
                if isinstance(srep, _Callable):
                    self._symplectic_rep_factories[key] = srep
                else:
                    self._symplectic_reps[key] = srep
        self.gate_arg_label_indices = {
            gate_name: tuple(indices) for gate_name, indices in (gate_arg_label_indices or {}).items()
        }

        # Checked here as well as in the base class so the error names the argument the
        # caller actually passed; the base class knows it only as `nonstd_gate_num_qudits`.
        _validate_gate_names(nonstd_gate_num_qubits or {}, 'nonstd_gate_num_qubits')

        super().__init__(qubit_labels, [2] * num_qubits, gate_names, nonstd_gate_unitaries, availability,
                         geometry, prep_names, povm_names, instrument_names,
                         nonstd_preps, nonstd_povms, nonstd_instruments, aux_info,
                         nonstd_gate_num_qudits=nonstd_gate_num_qubits)

    def _to_nice_serialization(self):
        #Just some minor tweaks to the state dict created by QuditProcessorSpec:
        state = QuditProcessorSpec._to_nice_serialization(self)
        state['qubit_labels'] = state['qudit_labels']
        static_symplectic_reps = {k: v for k, v in self._symplectic_reps.items() if v is not None}
        if any((isinstance(k, _Lbl) for k in static_symplectic_reps)):
            serialized_symplectic_reps = []
            for k, (s, p) in static_symplectic_reps.items():
                serialized_symplectic_reps.append({
                    'key_type': 'label' if isinstance(k, _Lbl) else 'name',
                    'key': k.to_native() if isinstance(k, _Lbl) else k,
                    'srep': (self._encodemx(s), self._encodemx(p))
                })
        else:
            serialized_symplectic_reps = {
                k: (self._encodemx(s), self._encodemx(p))
                for k, (s, p) in static_symplectic_reps.items()
            }
        state['symplectic_reps'] = serialized_symplectic_reps
        state['gate_arg_label_indices'] = self.gate_arg_label_indices
        state['nonstd_gate_num_qubits'] = state.pop('nonstd_gate_num_qudits')
        del state['qudit_labels']
        del state['qudit_udims']

        return state

    @classmethod
    def _from_nice_serialization(cls, state):
        nonstd_gate_unitaries, nonstd_preps, nonstd_povms, nonstd_instruments = \
            cls._nonstd_elements_from_serialization(state)

        serialized_sreps = state['symplectic_reps']
        if isinstance(serialized_sreps, list):
            symplectic_reps = {}
            for item in serialized_sreps:
                key = _Lbl(item['key']) if item['key_type'] == 'label' else item['key']
                s, p = item['srep']
                symplectic_reps[key] = (cls._decodemx(s), cls._decodemx(p))
        else:
            symplectic_reps = {k: (cls._decodemx(s), cls._decodemx(p)) for k, (s, p) in serialized_sreps.items()}
        availability = {k: _tuplize(v) for k, v in state['availability'].items()}
        geometry = _qgraph.QubitGraph.from_nice_serialization(state['geometry'])

        if 'prep_names' not in state:
            _warnings.warn(("Loading an old-format QubitProcessorSpec that doesn't contain SPAM information."
                            " You should check to make sure you don't want/need to add this information and"
                            " then re-save this processor spec."))

        instrument_names = [_tuplize(iname) for iname in state.get('instrument_names', [])]
        return cls(len(state['qubit_labels']), state['gate_names'], nonstd_gate_unitaries, availability,
                   geometry, state['qubit_labels'], symplectic_reps, state.get('prep_names', []),
                   state.get('povm_names', []), instrument_names, nonstd_preps, nonstd_povms,
                   nonstd_instruments, state['aux_info'],
                   gate_arg_label_indices=state.get('gate_arg_label_indices', {}),
                   nonstd_gate_num_qubits=state.get('nonstd_gate_num_qubits',
                                                    state.get('nonstd_gate_num_qudits', {})))

    @property
    def qubit_labels(self):
        """ The qubit labels. """
        return self.qudit_labels  # just an alias for underlying qudit labels

    @property
    def qubit_graph(self):
        """ The qubit graph (geometry). """
        return self.qudit_graph  # just an alias for underlying qudit graph

    @property
    def num_qubits(self):
        """ The number of qudits. """
        return len(self.qudit_labels)

    def gate_num_qubits(self, gate_name):
        """
        The number of qubits that a given gate acts upon.

        Parameters
        ----------
        gate_name : str
            The name of the gate.

        Returns
        -------
        int
        """
        return self.gate_num_qudits(gate_name)

    def compute_ops_on_qubits(self):
        """
        Constructs a dictionary mapping tuples of state space labels to the operations available on them.

        Returns
        -------
        dict
            A dictionary with keys that are state space label tuples and values that are lists
            of gate labels, giving the available gates on those target labels.
        """
        return self.compute_ops_on_qudits()

    def _gate_arg_label_indices_for_clone(self, gate_names=None):
        """Return label-like argument metadata for a cloned processor spec."""
        if gate_names is None:
            return self.gate_arg_label_indices
        gate_name_set = set(gate_names)
        return {gn: indices for gn, indices in self.gate_arg_label_indices.items() if gn in gate_name_set}

    def _nonstd_gate_symplecticreps_for_clone(self, gate_names=None, qubit_labels=None, mapper=None):
        """Return explicit symplectic reps and factories for a cloned processor spec.

        Exact-label entries are filtered when a subset removes labels and are
        remapped when a clone changes state-space labels.  Name-keyed entries
        are copied unchanged because they remain applicable to all labels of
        that gate name.

        For example, if `gate_arg_label_indices={'Gargp': (0,)}`, then an
        entry keyed by `Label('Gargp', (0, 1), args=(1,))` maps under
        `{0: 'Q0', 1: 'Q1'}` to `Label('Gargp', ('Q0', 'Q1'), args=('Q1',))`.
        Arguments whose indices are not listed in `gate_arg_label_indices`
        are left unchanged.
        """
        gate_name_set = None if gate_names is None else set(gate_names)
        qubit_label_set = None if qubit_labels is None else set(qubit_labels)
        ret = {}

        def keep_key(key):
            gate_name = key.name if isinstance(key, _Lbl) else key
            if gate_name_set is not None and gate_name not in gate_name_set:
                return False
            if qubit_label_set is None or not isinstance(key, _Lbl):
                return True
            if key.sslbls is not None and not set(key.sslbls).issubset(qubit_label_set):
                return False
            for arg_index in self.gate_arg_label_indices.get(key.name, ()):
                if arg_index < len(key.args) and key.args[arg_index] not in qubit_label_set:
                    return False
            return True

        def map_key(key):
            if mapper is None or not isinstance(key, _Lbl):
                return key
            return self.map_gate_label_state_space(key, mapper)

        for source in (self._symplectic_reps, self._symplectic_rep_factories):
            for key, srep in source.items():
                if srep is not None and keep_key(key):
                    ret[map_key(key)] = srep
        return ret

    def subset(self, gate_names_to_include='all', qubit_labels_to_keep='all'):
        """
        Construct a smaller processor specification by keeping only a select set of gates from this processor spec.

        Parameters
        ----------
        gate_names_to_include : list or tuple or set
            The gate names that should be included in the returned processor spec.

        Returns
        -------
        QubitProcessorSpec
        """
        if gate_names_to_include == 'all': gate_names_to_include = self.gate_names
        if qubit_labels_to_keep == 'all': qubit_labels_to_keep = self.qubit_labels

        gate_names = [gn for gn in gate_names_to_include if gn in self.gate_names]
        gate_unitaries = {gn: self.gate_unitaries[gn] for gn in gate_names if gn in self.gate_unitaries}
        qubit_labels = [ql for ql in qubit_labels_to_keep if ql in self.qubit_labels]
        if len(qubit_labels) != len(qubit_labels_to_keep):
            raise ValueError("Some of specified qubit_labels_to_keep (%s) aren't in this procesor spec (%s)!"
                             % (str(qubit_labels_to_keep), str(self.qubit_labels)))

        def keep_avail_tuple(tup):
            if tup is None: return True  # always keep `None` availability elements
            return set(tup).issubset(qubit_labels)

        availability = {}
        for gn in gate_names:
            if isinstance(self.availability[gn], (list, tuple)):
                availability[gn] = tuple(filter(keep_avail_tuple, self.availability[gn]))
            else:
                availability[gn] = self.availability[gn]

        qubit_graph = self.qubit_graph.subgraph(qubit_labels, reset_nodes=False)

        return QubitProcessorSpec(
            len(qubit_labels), gate_names, gate_unitaries, availability,
            qubit_graph, qubit_labels,
            nonstd_gate_symplecticreps=self._nonstd_gate_symplecticreps_for_clone(gate_names, qubit_labels),
            prep_names=self.prep_names, povm_names=self.povm_names, instrument_names=self.instrument_names,
            nonstd_preps=self.nonstd_preps, nonstd_povms=self.nonstd_povms,
            nonstd_instruments=self.nonstd_instruments, aux_info=self.aux_info,
            gate_arg_label_indices=self._gate_arg_label_indices_for_clone(gate_names),
            nonstd_gate_num_qubits=self._nonstd_gate_num_qudits_for_clone(gate_names))

    def map_qubit_labels(self, mapper):
        """
        Creates a new QubitProcessorSpec whose qubit labels are updated according to the mapping function `mapper`.

        Parameters
        ----------
        mapper : dict or function
            A dictionary whose keys are the existing self.qubit_labels values
            and whose value are the new labels, or a function which takes a
            single (existing qubit-label) argument and returns a new qubit label.

        Returns
        -------
        QubitProcessorSpec
        """
        def mapper_func(line_label):
            if isinstance(mapper, dict):
                if line_label in mapper:
                    return mapper[line_label]
                s = str(line_label)
                if s in mapper:
                    return mapper[s]
                if s.isdigit() and int(s) in mapper:
                    return mapper[int(s)]
                raise KeyError(line_label)
            return mapper(line_label)

        mapped_qubit_labels = tuple(map(mapper_func, self.qubit_labels))

        availability = {}
        for gn in self.gate_names:
            if isinstance(self.availability[gn], (list, tuple)):
                availability[gn] = tuple([(tuple(map(mapper_func, avail_el)) if (avail_el is not None) else None)
                                          for avail_el in self.availability[gn]])
                #Note: above `None` handling means that a gate with `None` in its availability (e.g. a global idle) has
                # this availability retained, meaning it remains a gate that acts on *all* the qubits, even though that
                # may be fewer than it did originally.  This is similar to how non-tuple cases work, e.g. "all-edges"
            else:
                availability[gn] = self.availability[gn]

        qubit_graph = self.qubit_graph.map_qubit_labels(mapper_func)

        return QubitProcessorSpec(
            self.num_qubits, self.gate_names, self.gate_unitaries, availability,
            qubit_graph, mapped_qubit_labels,
            nonstd_gate_symplecticreps=self._nonstd_gate_symplecticreps_for_clone(mapper=mapper_func),
            prep_names=self.prep_names, povm_names=self.povm_names, instrument_names=self.instrument_names,
            nonstd_preps=self.nonstd_preps, nonstd_povms=self.nonstd_povms,
            nonstd_instruments=self.nonstd_instruments, aux_info=self.aux_info,
            gate_arg_label_indices=self.gate_arg_label_indices,
            nonstd_gate_num_qubits=self.nonstd_gate_num_qudits)

    def force_recompute_gate_relationships(self):
        """
        Invalidates LRU caches for all `compute_*` methods of this object, forcing them to recompute their values.

        The `compute_*` methods of this processor spec compute various relationships and
        properties of its gates.  These routines can be computationally intensive, and so
        their values are cached for performance.  If the gates of a processor spec changes
        and its `compute_*` methods are used, `force_recompute_gate_relationships` should
        be called.
        """
        #should clear LRU cache on all @lru_cache decorated methods, which should have "compute_" prefix
        self.compute_clifford_symplectic_reps.cache_clear()
        self.compute_one_qubit_gate_relations.cache_clear()
        self.compute_multiqubit_inversion_relations.cache_clear()
        self.compute_clifford_ops_on_qubits.cache_clear()
        self.compute_ops_on_qubits.cache_clear()
        self.compute_clifford_2Q_connectivity.cache_clear()
        self.compute_2Q_connectivity.cache_clear()

    @lru_cache(maxsize=100)
    def compute_clifford_symplectic_reps(self, gatename_filter=None):
        """
        Constructs a dictionary of the symplectic representations for all the Clifford gates in this processor spec.

        Parameters
        ----------
        gatename_filter : iterable, optional
            A list, tuple, or set of gate names whose symplectic
            representations should be returned (if they exist).

        Returns
        -------
        dict
            keys are gate names or full operation labels, values are `(symplectic_matrix, phase_vector)` tuples or
            label-aware callables that return such tuples.
        """
        filter_set = set(gatename_filter) if gatename_filter is not None else None

        def matches_filter(key):
            if filter_set is None:
                return True
            if key in filter_set:
                return True
            if isinstance(key, _Lbl) and key.name in filter_set:
                return True
            if isinstance(key, str):
                return any((isinstance(filter_key, _Lbl) and filter_key.name == key for filter_key in filter_set))
            return False

        ret = {}
        for key, srep in self._symplectic_reps.items():
            if srep is not None and matches_filter(key):
                ret[key] = srep
        for key, srep_factory in self._symplectic_rep_factories.items():
            if matches_filter(key):
                ret[key] = srep_factory

        for gn, unitary in self.gate_unitaries.items():
            if not matches_filter(gn):
                continue
            if gn in ret:
                continue
            if callable(unitary):
                continue
            if gn not in self._symplectic_reps:
                if unitary is None:  # special case of n-qubit identity
                    unitary = _np.identity(2**self.num_qubits, 'd')  # TODO - more efficient in FUTURE
                if isinstance(unitary, (int, _np.int64)):
                    unitary = _np.identity(2**unitary, 'd')  # TODO - more efficient in FUTURE

                try:
                    self._symplectic_reps[gn] = _symplectic.unitary_to_symplectic(unitary)
                except ValueError:
                    self._symplectic_reps[gn] = None  # `gn` is not a Clifford
            if self._symplectic_reps[gn] is not None:
                ret[gn] = self._symplectic_reps[gn]
        return ret

    def clifford_symplectic_rep_of(self, gate_label):
        """Return the Clifford symplectic representation for a full gate label.

        The lookup first checks exact label-specific entries, then gate-name
        entries, then label-aware symplectic factories.  If no explicit
        symplectic representation is available, fixed unitary gates are
        converted to symplectic form and callable unitary factories are
        evaluated using the label's arguments.
        """
        gate_label = _Lbl(gate_label)
        for key in (gate_label, gate_label.name):
            if key in self._symplectic_reps:
                srep = self._symplectic_reps[key]
                if srep is None:
                    raise ValueError("%s is not a Clifford gate." % str(gate_label))
                return srep
            if key in self._symplectic_rep_factories:
                return self._symplectic_rep_factories[key](gate_label)

        if gate_label.name not in self.gate_unitaries:
            raise ValueError("No unitary is available for arity-only gate %s. Provide an explicit Clifford "
                             "symplectic representation for this gate label." % str(gate_label))
        unitary = self.gate_unitaries[gate_label.name]
        if callable(unitary):
            unitary = unitary(gate_label.args)
        elif unitary is None:  # special case of n-qubit identity
            unitary = _np.identity(2**self.num_qubits, 'd')  # TODO - more efficient in FUTURE
        elif isinstance(unitary, (int, _np.int64)):
            unitary = _np.identity(2**unitary, 'd')  # TODO - more efficient in FUTURE

        try:
            srep = _symplectic.unitary_to_symplectic(unitary)
        except ValueError:
            if not callable(self.gate_unitaries[gate_label.name]):
                self._symplectic_reps[gate_label.name] = None
            raise
        if not callable(self.gate_unitaries[gate_label.name]):
            self._symplectic_reps[gate_label.name] = srep
        return srep

    def map_gate_label_state_space(self, gate_label, mapper):
        """Map a gate label's state-space labels and selected label-like arguments.

        Compilation templates use local state-space labels such as `0, 1, ...`
        and then rebase those templates onto real processor labels.  Most label
        arguments are physical parameters and should not be remapped, but some
        argumented gates use arguments to identify state-space labels.  The
        `gate_arg_label_indices` constructor argument identifies those positions.
        """
        gate_label = _Lbl(gate_label)
        if isinstance(mapper, dict):
            map_label = mapper.__getitem__
        else:
            map_label = mapper

        mapped_sslbls = None if gate_label.sslbls is None else tuple((map_label(sslbl) for sslbl in gate_label.sslbls))
        label_time = getattr(gate_label, 'time', None)
        if not gate_label.args:
            return _Lbl(gate_label.name, mapped_sslbls, label_time)

        mapped_args = list(gate_label.args)
        for arg_index in self.gate_arg_label_indices.get(gate_label.name, ()):
            if arg_index >= len(mapped_args):
                raise ValueError("Cannot map argument %d of %s; the label only has %d argument(s)."
                                 % (arg_index, str(gate_label), len(mapped_args)))
            mapped_args[arg_index] = map_label(mapped_args[arg_index])
        return _Lbl(gate_label.name, mapped_sslbls, label_time, tuple(mapped_args))

    @lru_cache(maxsize=100)
    def compute_one_qubit_gate_relations(self):
        """
        Computes the basic pair-wise relationships relationships between the gates.

        1. It multiplies all possible combinations of two 1-qubit gates together, from
        the full model available to in this device. If the two gates multiple to
        another 1-qubit gate from this set of gates this is recorded in the dictionary
        self.oneQgate_relations. If the 1-qubit gate with name `name1` followed by the
        1-qubit gate with name `name2` multiple (up to phase) to the gate with `name3`,
        then self.oneQgate_relations[`name1`,`name2`] = `name3`.

        2. If the inverse of any 1-qubit gate is contained in the model, this is
        recorded in the dictionary self.gate_inverse.

        Returns
        -------
        gate_relations : dict
            Keys are `(gatename1, gatename2)` and values are either the gate name
            of the product of the two gates or `None`, signifying the identity.
        gate_inverses : dict
            Keys and values are gate names, mapping a gate name to its inverse
            gate (if one exists).
        """
        Id = _np.identity(4, float)
        nontrivial_gname_pauligate_pairs = []
        oneQgate_relations = {}
        gate_inverse = {}

        for gname in self.gate_names:
            if gname not in self.gate_unitaries:
                continue
            U = self.gate_unitaries[gname]
            if callable(U): continue  # can't pre-process factories
            if U is None: continue  # can't pre-process global idle
            if isinstance(U, (int, _np.int64)):
                U = _np.identity(2**U, 'd')  # n-qubit identity

            # We convert to process matrices, to avoid global phase problems.
            u = _ot.unitary_to_pauligate(U)
            if u.shape == (4, 4):
                #assert(not _np.allclose(u,Id)), "Identity should *not* be included in root gate names!"
                #if _np.allclose(u, Id):
                #    _warnings.warn("The identity should often *not* be included "
                #                   "in the root gate names of a QubitProcessorSpec.")
                nontrivial_gname_pauligate_pairs.append((gname, u))

        for gname1, u1 in nontrivial_gname_pauligate_pairs:
            for gname2, u2 in nontrivial_gname_pauligate_pairs:
                ucombined = _np.dot(u2, u1)
                for gname3, u3 in nontrivial_gname_pauligate_pairs:
                    if _np.allclose(u3, ucombined):
                        # If ucombined is u3, add the gate composition relation.
                        oneQgate_relations[gname1, gname2] = gname3  # != Id (asserted above)
                    if _np.allclose(ucombined, Id):
                        # If ucombined is the identity, add the inversion relation.
                        gate_inverse[gname1] = gname2
                        gate_inverse[gname2] = gname1
                        oneQgate_relations[gname1, gname2] = None
                        # special 1Q gate relation where result is the identity (~no gates)
        return oneQgate_relations, gate_inverse

    @lru_cache(maxsize=100)
    def compute_multiqubit_inversion_relations(self):
        """
        Computes the inverses of multi-qubit (>1 qubit) gates.

        Finds whether any of the multi-qubit gates in this device also have their
        inverse in the model. That is, if the unitaries for the  multi-qubit gate with
        name `name1` followed by the multi-qubit gate (of the same dimension) with
        name `name2` multiple (up to phase) to the identity, then
        gate_inverse[`name1`] = `name2` and gate_inverse[`name2`] = `name1`

        1-qubit gates are not computed by this method, as they are be computed by the method
        :meth:`compute_one_qubit_gate_relations`.

        Returns
        -------
        gate_inverse : dict
            Keys and values are gate names, mapping a gate name to its inverse
            gate (if one exists).
        """
        gate_inverse = {}
        for gname1 in self.gate_names:
            if gname1 not in self.gate_unitaries:
                continue
            U1 = self.gate_unitaries[gname1]
            if callable(U1): continue  # can't pre-process factories
            if U1 is None: continue  # can't pre-process global idle
            if isinstance(U1, (int, _np.int64)):
                U1 = _np.identity(2**U1, 'd')  # n-qubit identity

            # We convert to process matrices, to avoid global phase problems.
            u1 = _ot.unitary_to_pauligate(U1)
            if _np.shape(u1) != (4, 4):
                for gname2 in self.gate_names:
                    if gname2 not in self.gate_unitaries:
                        continue
                    U2 = self.gate_unitaries[gname2]
                    if callable(U2): continue  # can't pre-process factories
                    if U2 is None: continue  # can't pre-process global idle
                    if isinstance(U2, (int, _np.int64)):
                        U2 = _np.identity(2**U2, 'd')  # n-qubit identity

                    u2 = _ot.unitary_to_pauligate(U2)
                    if _np.shape(u2) == _np.shape(u1):
                        ucombined = _np.dot(u2, u1)
                        if _np.allclose(ucombined, _np.identity(_np.shape(u2)[0], float)):
                            gate_inverse[gname1] = gname2
                            gate_inverse[gname2] = gname1
        return gate_inverse

    ### TODO: do we still need this?
    @lru_cache(maxsize=100)
    def compute_clifford_ops_on_qubits(self):
        """
        Constructs a dictionary mapping tuples of state space labels to the clifford operations available on them.

        Returns
        -------
        dict
            A dictionary with keys that are state space label tuples and values that are lists
            of gate labels, giving the available Clifford gates on those target labels.
        """
        clifford_keys = set(self.compute_clifford_symplectic_reps().keys())
        clifford_gate_names = {key.name if isinstance(key, _Lbl) else key for key in clifford_keys}
        clifford_ops_on_qubits = _collections.defaultdict(list)
        for gn in self.gate_names:
            if gn in clifford_gate_names:
                for sslbls in self.resolved_availability(gn, 'tuple'):
                    gate_label = _Lbl(gn, sslbls)
                    try:
                        self.clifford_symplectic_rep_of(gate_label)
                    except (KeyError, TypeError, ValueError):
                        continue
                    clifford_ops_on_qubits[sslbls].append(gate_label)

        return clifford_ops_on_qubits

    @lru_cache(maxsize=100)
    def compute_clifford_2Q_connectivity(self):
        """
        Constructs a graph encoding the connectivity between qubits via 2-qubit Clifford gates.

        Returns
        -------
        QubitGraph
            A graph with nodes equal to the qubit labels and edges present whenever there is
            a 2-qubit Clifford gate between the vertex qubits.
        """
        # Generate clifford_qubitgraph for the multi-qubit Clifford gates. If there are multi-qubit gates
        # which are not Clifford gates then these are not counted as "connections".
        CtwoQ_connectivity = _np.zeros((self.num_qubits, self.num_qubits), dtype=bool)
        qubit_labels = self.qubit_labels
        clifford_keys = set(self.compute_clifford_symplectic_reps().keys())
        clifford_gate_names = {key.name if isinstance(key, _Lbl) else key for key in clifford_keys}
        for gn in self.gate_names:
            if self.gate_num_qubits(gn) == 2 and gn in clifford_gate_names:
                avail = self.resolved_availability(gn, 'tuple')
                if len(avail) == 1 and avail[0] is None and gn == '{idle}':
                    # The global idle's availability isn't expressed as qubit pairs;
                    # treat it as available on every qubit.
                    avail = [qubit_labels]
                for sslbls in avail:
                    # `gn` being in `clifford_gate_names` only means *some* label with
                    # this gate name has a registered Clifford symplectic rep --
                    # `nonstd_gate_symplecticreps` may register that rep for a specific
                    # embedding (a full Label key) rather than for every site the gate
                    # is available on. So we still have to check this specific site.
                    try:
                        self.clifford_symplectic_rep_of(_Lbl(gn, sslbls))
                    except (KeyError, TypeError, ValueError):
                        continue
                    i = qubit_labels.index(sslbls[0])
                    j = qubit_labels.index(sslbls[1])
                    CtwoQ_connectivity[i, j] = True

        return _qgraph.QubitGraph(qubit_labels, CtwoQ_connectivity)

    @lru_cache(maxsize=100)
    def compute_2Q_connectivity(self):
        """
        Constructs a graph encoding the connectivity between qubits via 2-qubit gates.

        Returns
        -------
        QubitGraph
            A graph with nodes equal to the qubit labels and edges present whenever there is
            a 2-qubit gate between the vertex qubits.
        """
        # Generate qubitgraph for the multi-qubit gates.
        twoQ_connectivity = _np.zeros((self.num_qubits, self.num_qubits), dtype=bool)
        qubit_labels = self.qubit_labels
        for gn in self.gate_names:
            if self.gate_num_qubits(gn) == 2:
                avail = self.resolved_availability(gn, 'tuple')
                if len(avail) == 1 and avail[0] is None and gn == '{idle}':
                    avail = [qubit_labels]
                for sslbls in avail:
                    i = qubit_labels.index(sslbls[0])
                    j = qubit_labels.index(sslbls[1])
                    twoQ_connectivity[i, j] = True

        return _qgraph.QubitGraph(qubit_labels, twoQ_connectivity)
    
