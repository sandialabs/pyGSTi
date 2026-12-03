"""
Defines the Circuit class
"""
#***************************************************************************************************
# Copyright 2015, 2019, 2025 National Technology & Engineering Solutions of Sandia, LLC (NTESS).
# Under the terms of Contract DE-NA0003525 with NTESS, the U.S. Government retains certain rights
# in this software.
# Licensed under the Apache License, Version 2.0 (the "License"); you may not use this file except
# in compliance with the License.  You may obtain a copy of the License at
# http://www.apache.org/licenses/LICENSE-2.0 or in the LICENSE file in the root pyGSTi directory.
#***************************************************************************************************

from __future__ import annotations
from typing import List, Sequence, Literal, Tuple, Any, Union, Optional, TYPE_CHECKING, Iterable, Dict

if TYPE_CHECKING:
    import qiskit
    import stim
    from cirq.circuits.circuit import Circuit as CirqCircuit
    from pygsti.baseobjs.label import ConcreteLabel

import copy as _copy
import itertools as _itertools
import math as _math
import re as _re
import warnings as _warnings

import numpy as _np
from pygsti.baseobjs.label import Label as _Label, CircuitLabel as _CircuitLabel, LabelTupTup as _LabelTupTup, LabelStr as _LabelStr
from pygsti.baseobjs import outcomelabeldict as _ld, _compatibility as _compat
from pygsti.tools import internalgates as _itgs
from pygsti.tools import slicetools as _slct
from pygsti.tools.exceptions import ImplicitlyDoneEditingCircuitWarning
from pygsti.tools.exceptions import QiskitInteropWarning as _QiskitInteropWarning
from pygsti.tools.exceptions import CirqInteropWarning as _CirqInteropWarning
from pygsti.tools._qiskit_interop import check_qiskit_version as _check_qiskit_version
from pygsti.tools.legacytools import deprecate as _deprecate_fn
from pygsti.circuits.circuitparser.constants import POVM_TARGET_DEFER


#Externally, we'd like to do thinks like:
# c = Circuit( LabelList )
# c.append_line("Q0")
# c.append_layer(layer_label)
# c[2]['Q0'] = 'Gx'  # puts Gx:Q0 into circuit (at 3rd layer)
# c[2,'Q0'] = 'Gx'
# c[2,('Q0','Q1')] = Label('Gcnot') # puts Gcnot:Q0:Q1 into circuit
# c[2,('Q1','Q0')] = 'Gcnot'        # puts Gcnot:Q1:Q0 into circuit
# c[2] = (Label('Gx','Q0'), Label('Gy','Q1')) # assigns a circuit layer
# c[2,:] = (Label('Gx','Q0'), Label('Gy','Q1')) # assigns a circuit layer
# del c[2]
# c.insert(2, (Label('Gx','Q0'), Label('Gy','Q1')) ) # inserts a layer
# c[:,'Q0'] = ('Gx','Gy','','Gx') # assigns the Q0 line
# c[1:3,'Q0'] = ('Gx','Gy') # assigns to a part of the Q0 line


#Add warning filter
msg = 'Could not find matching standard gate name in provided dictionary. Falling back to try and find a'\
     +' unitary from standard_gatename_unitaries which matches up to a global phase.'
_warnings.filterwarnings('module', message=msg, category=UserWarning)


##############################################################################################
# Some types
_NestedLabelSeq = Sequence[Union[_Label, Sequence[_Label]]]
#   ^ An alias to make it easier to see how subsequent types relate.
#     Don't use this in function signatures.
LayerTupLike = Union[Tuple[_LabelTupTup,    ...], _NestedLabelSeq, Tuple[_Label, ...]]
LabelsLike   = Union[Tuple[_NestedLabelSeq, ...], _NestedLabelSeq]
LinesIndex   = Union[int, slice, str, Sequence[Union[str, int]]]
LayersIndex  = Union[int, slice,      Sequence[int]]
##############################################################################################


def _np_to_quil_def_str(name, input_array):
    """
    Write a DEFGATE block for RQC quil for an arbitrary one- or two-qubit unitary gate.
    (quil/pyquil currently does not offer support for arbitrary n-qubit gates for
    n>2.)

    Parameters
    ----------
    name : str
        The name of the gate (e.g., 'Gc0' for the 0th Clifford gate)

    input_array : array_like
        The representation of the gate as a unitary map.
        E.g., for name = 'Gc0',input_array = np.array([[1,0],[0,1]])

    Returns
    -------
    output : str
        A block of quil code (as a string) that should be included before circuit
        declaration in any quil circuit that uses the specified gate.
    """
    output = 'DEFGATE {}:\n'.format(name)
    for line in input_array:
        output += '    '
        output += ', '.join(map(_num_to_rqc_str, line))
        output += '\n'
    return output


def _num_to_rqc_str(num):
    """Convert float to string to be included in RQC quil DEFGATE block
    (as written by _np_to_quil_def_str)."""
    num = _np.complex128(_np.real_if_close(num))
    if _np.imag(num) == 0:
        output = str(_np.real(num))
        return output
    else:
        real_part = _np.real(num)
        imag_part = _np.imag(num)
        if imag_part < 0:
            sgn = '-'
            imag_part = imag_part * -1
        elif imag_part > 0:
            sgn = '+'
        else:
            assert False
        return '{}{}{}i'.format(real_part, sgn, imag_part)


def _label_to_nested_lists_of_simple_labels(lbl, default_sslbls=None, always_return_list=True):
    """ Convert lbl into nested lists of *simple* labels """
    if not isinstance(lbl, _Label):  # if not a Label, make into a label,
        lbl = _Label(lbl)  # e.g. a string or list/tuple of labels, etc.
    if lbl.IS_SIMPLE:  # a *simple* label - the elements of our lists
        if lbl.sslbls is None and default_sslbls is not None:
            lbl = _Label(lbl.name, default_sslbls)
        return [lbl] if always_return_list else lbl
    return [_label_to_nested_lists_of_simple_labels(l, default_sslbls, False)
            for l in lbl.components]  # a *list*


def _copy_nested_label_lists(labels):
    """
    Copy every list level of an editable Circuit's `_labels`, sharing the `Label` leaves.

    Editable circuits store each layer as a list of components, and a compound component
    as a further nested list (see `_label_to_nested_lists_of_simple_labels`).  Copying
    only the outer list leaves those inner lists shared, so an in-place layer editor on
    one circuit reaches into another's state -- see issue #759.  `Label` objects are
    immutable, so only the lists need rebuilding.
    """
    return [_copy_nested_label_lists(el) if isinstance(el, list) else el for el in labels]


def _sslbls_of_nested_lists_of_simple_labels(obj, labels_to_ignore=None):
    """ Get state space labels from a nested lists of simple (not compound) Labels. """
    if isinstance(obj, _Label):
        if labels_to_ignore and (obj in labels_to_ignore):
            return ()
        return obj.sslbls
    else:
        sub_sslbls = [_sslbls_of_nested_lists_of_simple_labels(sub, labels_to_ignore) for sub in obj]
        return None if (None in sub_sslbls) else set(_itertools.chain(*sub_sslbls))


def _accumulate_explicit_sslbls(obj) -> set:
    """
    Get all the explicitly given state-space labels within `obj`,
    which can be a Label or a list/tuple of labels.  Returns a *set*.
    """
    ret = set()
    if isinstance(obj, _Label):
        if not obj.IS_SIMPLE:
            for lbl in obj.components:
                ret.update(_accumulate_explicit_sslbls(lbl))
        else:  # a simple label
            if obj.sslbls is not None:  # don't know how to interpret None sslbls
                return set(obj.sslbls)
    else:  # things that aren't labels we assume are iterable
        for lbl in obj:
            ret.update(_accumulate_explicit_sslbls(lbl))
    return ret


def _line_label_sort_key(lbl: str):
    """Deterministic sort key for string line labels: non-negative digit strings numerically before others."""
    return (0, int(lbl)) if lbl.isdigit() else (1, lbl)


def _coerce_line_labels(line_labels) -> tuple[str, ...]:
    """Coerce an iterable of line labels to a tuple of strings at the Circuit boundary."""
    return tuple(str(l) for l in line_labels)


def _coerce_occurrence(occurrence) -> Optional[str]:
    """Coerce an occurrence id to a string (or None), warning in 0.11 on out-of-grammar values."""
    if occurrence is None:
        return None
    if isinstance(occurrence, bool) or not isinstance(occurrence, (str, int, _np.integer)):
        _warnings.warn(
            f"Occurrence id {occurrence!r} of type {type(occurrence).__name__} is undefined behavior "
            "in pyGSTi 0.11 and will raise an error in 0.12; use an int or clean string.",
            UserWarning, stacklevel=3
        )
    s = str(occurrence)
    if '@' in s or s != s.strip() or len(s) == 0:
        _warnings.warn(
            f"Occurrence id {occurrence!r} contains '@' or leading/trailing whitespace (or is empty), "
            "which is undefined behavior in pyGSTi 0.11 and will raise an error in 0.12.",
            UserWarning, stacklevel=3
        )
    return s


def _warn_empty_line_labels():
    _warnings.warn(
        "line_labels=() is undefined behavior in pyGSTi 0.11 and will raise an error in 0.12; "
        f"use line_labels=({POVM_TARGET_DEFER!r},) (POVM_TARGET_DEFER) to defer to the model.",
        UserWarning, stacklevel=3
    )


def _is_povm_label(lbl) -> bool:
    """True if `lbl` is a simple POVM Label (name starts with 'M', excluding CircuitLabel)."""
    if isinstance(lbl, _CircuitLabel):
        return False
    if isinstance(lbl, _Label):
        return bool(lbl.IS_SIMPLE and isinstance(lbl.name, str) and lbl.name.startswith('M'))
    if isinstance(lbl, list):
        return any(_is_povm_label(x) for x in lbl)
    return False


def _extract_explicit_targets(obj) -> frozenset[str]:
    """Return unordered frozenset[str] of explicit qudit targets in `obj`, excluding POVM_TARGET_DEFER."""
    raw = _accumulate_explicit_sslbls(obj)
    return frozenset(str(q) for q in raw if str(q) != POVM_TARGET_DEFER)


_GRAMMAR_NAME_RE = _re.compile(r'^(?:[GIM][a-z0-9_]*|rho[a-z0-9_]*|\{[a-z0-9_()]+\})$')
_GRAMMAR_ARG_STR_RE = _re.compile(r'^[a-z0-9_Q./-]+$')
_GRAMMAR_FLOAT_RE = _re.compile(r'^[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?$')


def _warn_out_of_grammar(detail: str):
    _warnings.warn(
        f"Circuit construct outside the circuit grammar ({detail}) is undefined behavior in pyGSTi 0.11 "
        "and will raise an error in 0.12.",
        UserWarning, stacklevel=4
    )


def _validate_circuit_grammar(layer_labels_objs):
    """Validate every layer against the single circuit grammar (0.11 warns; 0.12 errors)."""
    n_layers = len(layer_labels_objs)
    for idx, layer in enumerate(layer_labels_objs):
        if isinstance(layer, _CircuitLabel):
            if len(layer.components) == 0:
                _warn_out_of_grammar("empty CircuitLabel")
            if layer.time < 0.0 or not _math.isfinite(layer.time):
                _warn_out_of_grammar(f"invalid CircuitLabel time {layer.time!r}")
            continue
        if isinstance(layer, _LabelTupTup):
            if getattr(layer, 'args', None):
                _warn_out_of_grammar(f"layer-level arguments {layer.args!r} on {layer!r}")
            if len(layer) == 0:
                continue  # empty idle layer '[]' is valid
            for comp in layer.components:
                if isinstance(comp, _CircuitLabel):
                    if len(comp.components) == 0:
                        _warn_out_of_grammar("empty CircuitLabel")
                    continue
                if comp.IS_SIMPLE and isinstance(comp.name, str):
                    if comp.name.startswith('rho') or comp.name.startswith('M'):
                        _warn_out_of_grammar(f"prep or POVM {comp!r} inside a parallel layer")
                _validate_simple_label_grammar(comp)
            continue
        # Simple layer
        if layer.IS_SIMPLE and isinstance(layer.name, str):
            if layer.name.startswith('rho') and idx != 0:
                _warn_out_of_grammar(f"state preparation {layer!r} not in layer 0")
            elif layer.name.startswith('M') and idx != n_layers - 1:
                _warn_out_of_grammar(f"POVM {layer!r} not in final layer")
        _validate_simple_label_grammar(layer)


def _validate_simple_label_grammar(lbl):
    if not isinstance(lbl, _Label) or not lbl.IS_SIMPLE:
        return
    name = lbl.name
    if not isinstance(name, str) or not _GRAMMAR_NAME_RE.match(name):
        _warn_out_of_grammar(f"label name {name!r}")
    time = getattr(lbl, 'time', 0.0)
    if not isinstance(time, (int, float, _np.floating, _np.integer)) or isinstance(time, bool) \
       or not _math.isfinite(float(time)) or float(time) < 0.0:
        _warn_out_of_grammar(f"label time {time!r} on {lbl!r}")
    args = getattr(lbl, 'args', None)
    if args:
        for a in args:
            if isinstance(a, bool):
                _warn_out_of_grammar(f"boolean gate argument {a!r} on {lbl!r}")
            elif isinstance(a, (int, float, _np.floating, _np.integer)):
                if not _math.isfinite(float(a)):
                    _warn_out_of_grammar(f"non-finite numeric gate argument {a!r} on {lbl!r}")
            elif isinstance(a, str):
                if len(a) == 0 or not _GRAMMAR_ARG_STR_RE.match(a) or _GRAMMAR_FLOAT_RE.match(a):
                    _warn_out_of_grammar(f"non-lexable or numeric-string gate argument {a!r} on {lbl!r}")
            else:
                _warn_out_of_grammar(f"unsupported gate argument type {type(a).__name__} ({a!r}) on {lbl!r}")


def _op_seq_str_suffix(line_labels, occurrence_id):
    """ The suffix (after the first "@") of a circuit's string rep (0.11 always emits '@(...)')."""
    if line_labels is None:
        line_labels = (POVM_TARGET_DEFER,)
    base = "@(" + ','.join(map(str, line_labels)) + ")"
    if occurrence_id is None:
        return base
    return base + "@" + str(occurrence_id)


def _op_seq_to_str(seq, line_labels, occurrence_id, compilable_layer_indices):
    """ Used for creating canonical string representations. """
    if len(seq) == 0:  # special case of empty operation sequence (for speed)
        return "{}" + _op_seq_str_suffix(line_labels, occurrence_id)

    def process_lists(el):
        if isinstance(el, list):
            return '[%s]' % ''.join(map(str, el)) if (len(el) != 1) else str(el[0])
        if isinstance(el, _LabelTupTup) and len(el) == 1:
            return str(el[0])
        return el

    if len(compilable_layer_indices) == 0:
        return ''.join(map(str, map(process_lists, seq))) + _op_seq_str_suffix(line_labels, occurrence_id)
    else:
        processed_seq = list(map(process_lists, seq))
        compilable_set = set(compilable_layer_indices)
        uncompilable_set = set(range(len(processed_seq))) - set(compilable_layer_indices)
        if not uncompilable_set or len(compilable_set) <= len(uncompilable_set):
            marker = '~'; marked_set = compilable_set
        else:
            marker = '|'; marked_set = uncompilable_set

        str_processed = [(str(layer_el) + marker) if (i in marked_set) else str(layer_el)
                         for i, layer_el in enumerate(processed_seq)]
        return ''.join(str_processed) + _op_seq_str_suffix(line_labels, occurrence_id)


def _sort_layer_labels(label_list: list[ConcreteLabel]) -> tuple[_Label]:
    """
    For every layer of the label list ensure single-component compound layers are unwrapped
    and parallel gates within each layer are sorted by increasing target qubit.
    """
    sorted_labels_list = []
    for layer_lbl in label_list:  # type: ignore
        if not isinstance(layer_lbl, _Label):
            layer_lbl = _Label(layer_lbl)
        if isinstance(layer_lbl, _LabelTupTup) and len(layer_lbl) == 1:
            layer_lbl = layer_lbl[0]
        layer_lbl = layer_lbl.with_sorted_inner_labels()
        sorted_labels_list.append(layer_lbl)
    return tuple(sorted_labels_list)


def validate_line_labels(linelabels):
    from pygsti.circuits.circuitparser import parse_label
    if len(linelabels) == 1 and str(linelabels[0]) == POVM_TARGET_DEFER:
        return
    for line_lbl in linelabels:
        s = str(line_lbl)
        if s == POVM_TARGET_DEFER:
            raise ValueError(f"POVM_TARGET_DEFER ({POVM_TARGET_DEFER!r}) cannot be combined with other line labels.")
        if any(ch in s for ch in (',', ')', '@', ' ', '\t', '\n')) or len(s) == 0:
            raise ValueError(f"Line label {line_lbl!r} contains forbidden delimiter/whitespace characters.")
        test_str = f'Gi:{s}'
        parsed = parse_label(test_str)  # can trigger a ValueError.
        if str(parsed) != test_str or parsed.sslbls is None or len(parsed.sslbls) != 1:
            msg = f"Line label '{line_lbl}' could not round-trip through the parse_label function."
            raise ValueError(msg)
    return


class Circuit(object):
    """
    A quantum circuit.

    A Circuit represents a quantum circuit, consisting of state preparation,
    gates, and measurement operations.  It is composed of some number of "lines",
    typically one per qubit, and stores the operations on these lines as a
    sequence of :class:`Label` objects, one per circuit layer, whose `.sslbls`
    members indicate which line(s) the label belongs on.  When a circuit is
    created with 'editable=True', a rich set of operations may be used to
    construct the circuit in place, after which `done_editing()` should be
    called so that the Circuit can be properly hashed as needed.

    Attributes
    ----------
    default_expand_subcircuits : bool
        By default, expand sub-circuit labels.

    line_labels : tuple
        The line labels (often qubit labels) of this circuit.

    layertup : tuple
        This Circuit's layers as a standard Python tuple of layer Labels.

    tup : tuple
        This Circuit as a standard Python tuple of layer Labels and line labels.

    str : str
        The Python string representation of this Circuit.

    layer_labels :
        When static: a tuple of Label objects labelling each top-level circuit layer
        When editable: a list of lists, one per top-level layer, holding just
        the non-LabelTupTup (non-compound) labels. I.e. in the static case a LabelTupTup
        which specifies a complete circuit layer is assumed to contain no LabelTupTups as
        sub-components. Similarly, in the  editable case a nested sublist which
        contains a set of Labels for a complete circuit layer is assumed to contain
        no further nested sublists as elements. For more complicated nested
        circuit structures, if required, circuits can contain CircuitLabel objects as elements.
        see :class:pygsti.baseobjs.label.CircuitLabel.
    """
    default_expand_subcircuits = True
    Castable = Union['Circuit', tuple, list, str]

    @staticmethod
    def cast(obj: Castable):
        """
        Convert `obj` into a :class:`Circuit`.

        Parameters
        ----------
        obj : object
            Object to convert

        Returns
        -------
        Circuit
        """
        if isinstance(obj, Circuit): return obj
        if isinstance(obj, (tuple, list)): return Circuit.from_tuple(obj)
        if isinstance(obj, str): return Circuit(obj)
        raise ValueError("Cannot create Circuit object from '%s'" % str(type(obj)))

    @staticmethod
    def from_tuple(tup: Union[List, Tuple]):
        """
        Creates a :class:`Circuit` from a tuple (inverse of :attr:`tup`).

        Parameters
        ----------
        tup : tuple
            The tuple to convert.

        Returns
        -------
        Circuit
        """
        tup = tuple(tup)
        compilable_indices = None
        if '__CMPLBL__' in tup:
            ci = tup.index('__CMPLBL__')
            compilable_indices = tup[ci + 1:]
            tup = tup[:ci]
        occurrence = None
        if '@' in tup:
            k = tup.index('@')
            layers = tup[:k]
            rest = tup[k + 1:]
            if '@' in rest:
                k2 = rest.index('@')
                line_labels = rest[:k2]
                occurrence = rest[k2 + 1] if len(rest) > k2 + 1 else None
            else:
                line_labels = rest
            return Circuit(layers, line_labels=line_labels, occurrence=occurrence,
                           compilable_layer_indices=compilable_indices)
        else:
            return Circuit(tup, compilable_layer_indices=compilable_indices)

    def __init__(self,
            layer_labels: Union[None, str, Iterable[Union[Iterable[_Label], _Label]]]=(),
            line_labels:  Union[str,Tuple[Any,...]] = 'auto',
            num_lines: Optional[int]=None,
            editable: bool=False,
            stringrep=None,
            name: Optional[str]='',
            check: bool=True,
            expand_subcircuits: Union[bool, Literal['default']]="default",
            occurrence=None,
            compilable_layer_indices=None
        ):
        """
        Creates a new Circuit object, encapsulating a quantum circuit.

        You only need to supply the first `layer_labels` argument, though
        usually (except for just 1 or 2 qubits) you'll want to also supply
        `line_labels` or `num_lines`.  If you'll be adding to or altering
        the circuit before using it, you should set `editable=True`.

        Parameters
        ----------
        layer_labels : iterable of Labels or str
            This argument provides a list of the layer labels specifying the
            state preparations, gates, and measurements for the circuit.  This
            argument can also be a :class:`Circuit` or a string, in which case
            it is parsed as a text-formatted circuit.  Internally this will
            eventually be converted to a list of `Label` objects, one per layer,
            but it may be specified using anything that can be readily converted
            to a Label objects.  For example, any of the following are allowed:

            - `['Gx','Gx']` : X gate on each of 2 layers
            - `[Label('Gx'),Label('Gx')]` : same as above
            - `[('Gx',0),('Gy',0)]` : X then Y on qubit 0 (2 layers)
            - `[[('Gx',0),('Gx',1)],[('Gy',0),('Gy',1)]]` : parallel X then Y on qubits 0 & 1

            `Note` Labels stored in an iterable type with a non-deterministic
            iteration order like dictionaries and sets, may result in unexpected layer orders.

        line_labels : iterable, optional
            The (string valued) label for each circuit line.  If `'auto'`, then
            `line_labels` is taken to be the list of all state-space labels
            present within `layer_labels`.  If there are no such labels (e.g.
            if `layer_labels` contains just gate names like `('Gx','Gy')`), then
            the special value `'*'` is used as a single line label.

        num_lines : int, optional
            Specify this instead of `line_labels` to set the latter to the
            integers between 0 and `num_lines-1`.

        editable : bool
            Whether the created `Circuit` is created in able to be modified.  If
            `True`, then you should call `done_editing()` once the circuit is
            completely assembled, as this makes the circuit read-only and
            allows it to be hashed.

        stringrep : string, optional
            A string representation for the circuit.  If `None` (the default),
            then this will be generated automatically when needed.  One
            reason you'd want to specify this is if you know of a nice compact
            string representation that you'd rather use, e.g. `"Gx^4"` instead
            of the automatically generated `"GxGxGxGx"`.  If you want to
            initialize a `Circuit` entirely from a string representation you
            can either specify the string in as `layer_labels` or set
            `layer_labels` to `None` and `stringrep` to any valid (one-line)
            circuit string.

        name : str, optional
            A name for this circuit (useful if/when used as a block within
            larger circuits).

        check : bool, optional
            Whether `stringrep` should be checked against `layer_labels` to
            ensure they are consistent, and whether the labels in `layer_labels`
            are a subset of `line_labels`.  The only reason you'd want to set
            this to `False` is if you're absolutely sure `stringrep` and
            `line_labels` are consistent and want to save computation time.

        expand_subcircuits : bool or "default"
            If `"default"`, then the value of `Circuit.default_expand_subcircuits`
            is used.  If True, then any sub-circuits (e.g. anything exponentiated
            like "(GxGy)^4") will be expanded when it is stored within the created
            Circuit.  If False, then such sub-circuits will be left as-is.  It's
            typically more robust to expand sub-circuits as this facilitates
            comparison (e.g. so "GxGx" == "Gx^2"), but in cases when you have
            massive exponents (e.g. "Gx^8192") it may improve performance to
            set `expand_subcircuits=False`.

        occurrence : hashable, optional
            A value to set as the "occurrence id" for this circuit.  This
            value doesn't affect the circuit an any way except by affecting
            it's hashing and equivalence testing.  Circuits with different
            occurrence ids are *not* equivalent.  Occurrence values effectively
            allow multiple copies of the same circuit to be stored in a
            dictionary or :class:`DataSet`.

        compilable_layer_indices : tuple, optional
            The circuit-layer indices that may be internally altered (but retaining the
            same target operation) and/or combined with the following circuit layer
            by a hardware compiler when executing this circuit.  Layers that are
            not "compilable" are effectively followed by a *barrier* which prevents
            the hardware compiler from restructuring the circuit across the layer
            boundary.
        """
        from pygsti.circuits.circuitparser import CircuitParser as _CircuitParser
        if expand_subcircuits == "default":
            expand_subcircuits = Circuit.default_expand_subcircuits
        layer_labels_objs = None  # layer_labels elements as Label objects (only if needed)
        if isinstance(layer_labels, str):
            cparser = _CircuitParser(); cparser.lookup = None
            layer_labels, chk_labels, chk_occurrence, chk_compilable_inds = cparser.parse(
                layer_labels, create_subcircuits=not expand_subcircuits
            )
            if chk_labels is not None:
                if line_labels == 'auto':
                    line_labels = chk_labels
                elif _coerce_line_labels(line_labels) != chk_labels:
                    raise ValueError(("Error initializing Circuit: "
                                      " `line_labels` and line labels in `layer_labels` do not match: %s != %s")
                                     % (line_labels, chk_labels))
            if chk_occurrence is not None:
                if occurrence is None:  # Also acts as "auto"
                    occurrence = chk_occurrence
                elif _coerce_occurrence(occurrence) != chk_occurrence:
                    raise ValueError(("Error initializing Circuit: "
                                      " `occurrence` and occurrence ID in `layer_labels` do not match: %s != %s")
                                     % (occurrence, chk_occurrence))

            if chk_compilable_inds is not None:
                if compilable_layer_indices is None:  # Also acts as "auto"
                    compilable_layer_indices = chk_compilable_inds
                elif tuple(sorted(set(compilable_layer_indices))) != tuple(sorted(set(chk_compilable_inds))):
                    raise ValueError(("Error initializing Circuit: `compilable_layer_indices` and markers"
                                      " in `layer_labels` do not match: %s != %s")
                                     % (compilable_layer_indices, chk_compilable_inds))

        if expand_subcircuits and layer_labels is not None:
            layer_labels_objs = tuple(_itertools.chain(*[x.expand_subcircuits() for x in map(_Label, layer_labels)]))

        #Parse stringrep if needed
        if stringrep is not None and (layer_labels is None or check):
            cparser = _CircuitParser()
            cparser.lookup = None  # lookup - functionality removed as it wasn't used
            chk, chk_labels, chk_occurrence, chk_compilable_inds = cparser.parse(
                stringrep, create_subcircuits=not expand_subcircuits
            )
            if expand_subcircuits and chk is not None:
                chk = tuple(_itertools.chain(*[x.expand_subcircuits() for x in map(_Label, chk)]))

            if layer_labels is None:
                layer_labels = chk
                layer_labels_objs = chk
            else:  # check == True
                if layer_labels_objs is None:
                    layer_labels_objs = tuple(map(_Label, layer_labels))
                expect_len = len(chk)
                actual_len = len(layer_labels_objs)
                if expect_len != actual_len:
                    msg = \
                    f"""
                    Error initializing Circuit: `layer_labels` and `stringrep` indicate
                    a different number of circuit layers: {expect_len} vs {actual_len}.
                    """
                    raise ValueError(msg)
                for i in range(actual_len):
                    inner_lbls_obj   = layer_labels_objs[i].with_sorted_inner_labels()
                    inner_chk        = chk[i]
                    inner_chk_parsed = _Label(inner_chk).with_sorted_inner_labels()
                    if inner_lbls_obj != inner_chk_parsed: # Check sorted against sorted.
                        msg = \
                        f"""
                        Error initializing Circuit: `layer_labels` and `stringrep` disagree at
                        layer index {i}:

                            {inner_lbls_obj} != {inner_chk_parsed}.
                        
                        Set `layer_labels` to None to infer it from `stringrep`.
                        """
                        raise ValueError(msg)
            if chk_labels is not None:
                if line_labels == 'auto':
                    line_labels = chk_labels
                elif _coerce_line_labels(line_labels) != chk_labels:
                    raise ValueError(("Error initializing Circuit: "
                                      " `line_labels` and `stringrep` do not match: %s != %s (from %s)\n"
                                      "(set `line_labels` to None to infer it from `stringrep`)")
                                     % (line_labels, chk_labels, stringrep))

            if chk_occurrence is not None:
                if occurrence is None:  # Also acts as "auto"
                    occurrence = chk_occurrence
                elif _coerce_occurrence(occurrence) != chk_occurrence:
                    raise ValueError(("Error initializing Circuit: "
                                      " `occurrence` and occurrence ID in `layer_labels` do not match: %s != %s")
                                     % (occurrence, chk_occurrence))

            if chk_compilable_inds is not None:
                if compilable_layer_indices is None:  # Also acts as "auto"
                    compilable_layer_indices = chk_compilable_inds
                elif tuple(sorted(set(compilable_layer_indices))) != tuple(sorted(set(chk_compilable_inds))):
                    raise ValueError(("Error initializing Circuit:  `compilable_layer_indices` and markers"
                                      " in `layer_labels` do not match: %s != %s")
                                     % (compilable_layer_indices, chk_compilable_inds))

        if layer_labels is None:
            raise ValueError("Must specify `stringrep` when `layer_labels` is None")

        occurrence = _coerce_occurrence(occurrence)

        # Ensure layer_labels_objs is materialized when needed for POVM / target checks
        if layer_labels_objs is None:
            layer_labels_objs = tuple(map(_Label, layer_labels))

        # Check for a written trailing POVM with explicit targets (overrides inferred line_labels
        # and rejects disagreement with stated line_labels).
        written_povm_targets = None
        if len(layer_labels_objs) > 0:
            last_layer = layer_labels_objs[-1]
            if _is_povm_label(last_layer) and last_layer.sslbls is not None and len(last_layer.sslbls) > 0:
                written_povm_targets = _coerce_line_labels(last_layer.sslbls)
                if POVM_TARGET_DEFER in written_povm_targets and len(written_povm_targets) > 1:
                    raise ValueError(
                        f"POVM_TARGET_DEFER ({POVM_TARGET_DEFER!r}) must be the sole target of a POVM label, "
                        f"got {written_povm_targets}."
                    )

        # Set self._line_labels (always tuple[str, ...] at the Circuit boundary)
        explicit_targets = _extract_explicit_targets(layer_labels_objs)
        if written_povm_targets is not None:
            if line_labels == 'auto':
                my_line_labels = written_povm_targets
            else:
                stated_line_labels = _coerce_line_labels(line_labels)
                if stated_line_labels != written_povm_targets:
                    raise ValueError(
                        f"Written POVM targets {written_povm_targets} disagree with stated "
                        f"line_labels {stated_line_labels}."
                    )
                my_line_labels = stated_line_labels
        elif line_labels == 'auto':
            if len(explicit_targets) == 0:
                if num_lines is not None:
                    assert(num_lines >= 0), "`num_lines` must be >= 0!"
                    if len(layer_labels) > 0:
                        assert(num_lines > 0), "`num_lines` must be > 0!"
                    my_line_labels = tuple(str(i) for i in range(num_lines))
                else:
                    my_line_labels = (POVM_TARGET_DEFER,)
            else:
                my_line_labels = tuple(sorted(explicit_targets, key=_line_label_sort_key))
        else:
            my_line_labels = _coerce_line_labels(line_labels)

        if (num_lines is not None) and (num_lines != len(my_line_labels)):
            if my_line_labels != (POVM_TARGET_DEFER,) and num_lines > len(my_line_labels) and \
               all(lbl.isdigit() and int(lbl) < num_lines for lbl in my_line_labels):
                # special case where we just add missing integer-labeled line(s)
                my_line_labels = tuple(str(i) for i in range(num_lines))
            else:
                raise ValueError("`num_lines` was expected to be %d but equals %d!" %
                                 (len(my_line_labels), num_lines))

        if my_line_labels == ():
            _warn_empty_line_labels()

        if POVM_TARGET_DEFER in my_line_labels and my_line_labels != (POVM_TARGET_DEFER,):
            raise ValueError(
                f"POVM_TARGET_DEFER ({POVM_TARGET_DEFER!r}) cannot be combined with other line labels: {my_line_labels}."
            )

        if check:
            if my_line_labels != (POVM_TARGET_DEFER,) and written_povm_targets is None:
                if not explicit_targets.issubset(my_line_labels):
                    raise ValueError("line labels must contain at least %s" % str(set(explicit_targets)))
            if my_line_labels != ():
                validate_line_labels(my_line_labels)

        # Canonicalize single-component compound layers (B7) and validate against grammar (0.11 warn)
        layer_labels_objs = _sort_layer_labels(layer_labels_objs)
        if check:
            _validate_circuit_grammar(layer_labels_objs)

        # Set self._labels, which is either a nested list of simple labels (non-static case)
        # or a tuple of canonical Label objects (static case).
        # Build editable labels from expanded layer_labels_objs so editable=True respects expand_subcircuits (B19).
        if not editable:
            labels = layer_labels_objs
        else:
            labels = [_label_to_nested_lists_of_simple_labels(layer_lbl)
                      for layer_lbl in layer_labels_objs]

        # check that all the compilable layer indices are valid and normalize (B20)
        if compilable_layer_indices is not None:
            max_layer_index = len(labels) - 1
            if any([(i < 0 or i > max_layer_index) for i in compilable_layer_indices]):
                raise ValueError("Entry out of range in `compilable_layer_indices`!")
            compilable_layer_indices_tup = tuple(sorted(set(compilable_layer_indices)))
        else:
            compilable_layer_indices_tup = ()

        #Set *all* class attributes (separated so can call bare_init separately for fast internal creation)
        self._bare_init(labels, my_line_labels, editable, name, None,
                        occurrence, compilable_layer_indices_tup)
        return

    @staticmethod
    def _fastinit(labels, line_labels, editable, name='', stringrep=None, occurrence=None,
                  compilable_layer_indices_tup=()):
        ret = Circuit.__new__(Circuit)
        ret._bare_init(labels, line_labels, editable, name, stringrep, occurrence, compilable_layer_indices_tup)
        return ret

    #Note: If editing _bare_init one should also check _copy_init in case changes must be propagated.
    def _bare_init(self, labels, line_labels, editable, name='', stringrep=None, occurrence=None,
                   compilable_layer_indices_tup=()):
        self._labels : LabelsLike = labels
        self._line_labels = _coerce_line_labels(line_labels)
        self._occurrence_id = str(occurrence) if occurrence is not None else None
        self._compilable_layer_indices_tup = compilable_layer_indices_tup # always a tuple, but can be empty.
        self._static = not editable
        if self._static:
            self._hashable_tup = self.tup #if static precompute and cache the hashable circuit tuple.
            self._hash = hash(self._hashable_tup)
        else:
            self._hashable_tup = None
            self._hash = None
        self._name = name  # can be None
        #self._times = None  # for FUTURE expansion
        self.auxinfo = {}  # for FUTURE expansion / user metadata
        # `saved_auxinfo["lanes"]` is a cache used by pygsti.circuits.split_circuits_into_lanes.
        # It is populated lazily (see Circuit._cache_tensor_lanes)
        self.saved_auxinfo = {}

    #Note: If editing _copy_init one should also check _bare_init in case changes must be propagated.
    #specialized codepath for copying
    def _copy_init(self, labels, line_labels, editable, name='', stringrep=None, occurrence=None,
                compilable_layer_indices_tup=(), hashable_tup=None, precomp_hash=None, saved_aux: Optional[dict[str, dict]]=None):
        self._labels = labels
        self._line_labels = _coerce_line_labels(line_labels)
        self._occurrence_id = str(occurrence) if occurrence is not None else None
        self._compilable_layer_indices_tup = compilable_layer_indices_tup # always a tuple, but can be empty.
        self._static = not editable
        if self._static:
            self._hashable_tup = hashable_tup #if static we have already precomputed and cached the hashable circuit tuple.
            self._hash = precomp_hash #Same as previous comment. Only meant to be used in settings where we're explicitly checking for self._static.
        else:
            self._hashable_tup = None
            self._hash = None
        self._name = name  # can be None
        #self._times = None  # for FUTURE expansion
        self.auxinfo = {}  # for FUTURE expansion / user metadata
        self.saved_auxinfo = _copy.deepcopy(saved_aux) if saved_aux else {}
        return self

    #pickle management functions
    def __getstate__(self):
        state_dict = self.__dict__
        return state_dict

    def __setstate__(self, state_dict):
        for k, v in state_dict.items():
            if k == '_str':
                continue  # ignore legacy cached string so stale caches cannot resurrect
            self.__dict__[k] = v
        # Normalize legacy pickles that stored integer line_labels / occurrence_id
        if '_line_labels' in self.__dict__ and self.__dict__['_line_labels'] is not None:
            self._line_labels = _coerce_line_labels(self._line_labels)
        if '_occurrence_id' in self.__dict__ and self.__dict__['_occurrence_id'] is not None:
            self._occurrence_id = str(self._occurrence_id)
        if self.__dict__['_static']:
            # Recompute _hashable_tup and _hash so unpickled circuits match freshly constructed ones
            self._hashable_tup = self.tup
            self._hash = hash(self._hashable_tup)

    def to_label(self, nreps:int=1) -> _CircuitLabel:
        """
        Construct and return this entire circuit as a :class:`CircuitLabel`.

        Note: occurrence-id information is not stored in a circuit label, so
        circuits that differ only in their `occurrence_id` will return circuit
        labels that are equal.

        Parameters
        ----------
        nreps : int, optional
            The number of times this circuit will be repeated (`CircuitLabels`
            support exponentiation and you can specify this here).

        Returns
        -------
        CircuitLabel
        """
        #Note: self._occurrence_id is NOT a held by a CircuitLabel (this seems reasonable)
        if self._line_labels == (POVM_TARGET_DEFER,):
            eff_line_labels = None
        else:
            eff_line_labels = tuple(int(l) if l.isdigit() else l for l in self._line_labels)
        return _CircuitLabel(self._name, self._labels, eff_line_labels, nreps)

    @property
    def targets(self) -> frozenset[str]:
        """
        Unordered set of explicit qudit targets appearing in this circuit's layers, as strings.
        """
        return _extract_explicit_targets(self._labels)

    @property
    def num_targets(self) -> int:
        """
        Number of distinct explicit qudit targets appearing in this circuit's layers.
        """
        return len(self.targets)

    @property
    def line_labels(self):
        """
        The line labels (often qubit labels) of this circuit, as strings.
        """
        return self._line_labels

    @line_labels.setter
    def line_labels(self, value):
        """
        The line labels (often qubit labels) of this circuit.
        """
        assert(not self._static), \
            ("Cannot edit a read-only circuit!  "
             "Set editable=True when calling pygsti.baseobjs.Circuit to create editable circuit.")
        coerced = _coerce_line_labels(value)
        if coerced == self._line_labels: return
        if coerced == ():
            _warn_empty_line_labels()
        else:
            validate_line_labels(coerced)
        if self._line_labels != (POVM_TARGET_DEFER,) and coerced != (POVM_TARGET_DEFER,):
            removed_line_labels = set(self._line_labels) - set(coerced)
            if removed_line_labels:
                idling_line_labels = set(self.idling_lines())
                removed_not_idling = removed_line_labels - idling_line_labels
                self.delete_lines(tuple(removed_not_idling))
        self._line_labels = coerced

    @property
    def name(self):
        """
        The name of this circuit.

        Note: the name is *not* a part of the hashed value.
        The name is used to name the :class:`CircuitLabel` returned from :meth:`to_label`.
        """
        return self._name

    @property
    def occurrence(self):
        """
        The occurrence id of this circuit.
        """
        return self._occurrence_id

    @occurrence.setter
    def occurrence(self, value):
        """
        The occurrence id of this circuit.
        """
        assert(not self._static), \
            ("Cannot edit a read-only circuit!  "
             "Set editable=True when calling pygsti.baseobjs.Circuit to create editable circuit.")
        self._occurrence_id = _coerce_occurrence(value)

    @property
    def layertup(self) -> LayerTupLike:
        """
        This Circuit's layers as a standard Python tuple of layer Labels.

        Returns
        -------
        tuple
        """
        if self._static:
            return self._labels
        else:
            return tuple([_Label(layer_lbl) for layer_lbl in self._labels])

    @property
    def tup(self):
        """
        This Circuit as a standard Python tuple of layer Labels and line labels.

        Returns
        -------
        tuple
        """
        comp_lbl_flag = ('__CMPLBL__',) if self._compilable_layer_indices_tup else ()
        layertup = self._labels if self._static else self.layertup

        if self._occurrence_id is None:
            if self._line_labels == (POVM_TARGET_DEFER,):
                return layertup + comp_lbl_flag + self._compilable_layer_indices_tup
            else:
                return layertup + ('@',) + self._line_labels + comp_lbl_flag\
                        + self._compilable_layer_indices_tup
        else:
            return layertup + ('@',) + self._line_labels + ('@', self._occurrence_id) \
                    + comp_lbl_flag + self._compilable_layer_indices_tup

    def _tup_copy(self, labels) -> tuple:
        """
        This Circuit as a standard Python tuple of layer Labels and line labels.
        This version takes as input a precomputed set of static layer labels
        and uses this to avoid double computing this during copy operations.
        Only presently intended for expediting copy operations.
        Returns
        -------
        tuple
        """
        comp_lbl_flag = ('__CMPLBL__',) if self._compilable_layer_indices_tup else ()
        if self._occurrence_id is None:
            if self._line_labels == (POVM_TARGET_DEFER,):
                return labels + comp_lbl_flag + self._compilable_layer_indices_tup
            else:
                return labels + ('@',) + self._line_labels + comp_lbl_flag + self._compilable_layer_indices_tup
        else:
            return labels + ('@',) + self._line_labels + ('@', self._occurrence_id) \
                    + comp_lbl_flag + self._compilable_layer_indices_tup

    @property
    def compilable_layer_indices(self):
        """ Tuple of the layer indices corresponding to "compilable" layers."""
        return self._compilable_layer_indices_tup

    @compilable_layer_indices.setter
    def compilable_layer_indices(self, val):
        assert(not self._static), \
            ("Cannot edit a read-only circuit!  "
             "Set editable=True when calling pygsti.baseobjs.Circuit to create editable circuit.")
        self._compilable_layer_indices_tup = tuple(val) if (val is not None) else ()  # always a tuple, but can be empty.

    @property
    def compilable_by_layer(self):
        """ Boolean array indicating whether each layer is "compilable" or not."""
        ret = _np.zeros(self.depth, dtype=bool)
        ret[list(self._compilable_layer_indices_tup)] = True
        return ret

    @property
    def str(self):
        """
        The canonical Python string representation of this Circuit (generated on demand).

        Returns
        -------
        str
        """
        return _op_seq_to_str(self._labels, self._line_labels, self._occurrence_id,
                              self._compilable_layer_indices_tup)

    @property
    def layerstr(self):
        """ Just the string representation of the circuit layers (no '@<line_labels>' suffix) """
        return self._labels_lines_str()[0]

    @property
    def linesstr(self):
        """ Just the string representation of the circuit's line labels (the '@<line_labels>' suffix) """
        return self._labels_lines_str()[1]

    def _labels_lines_str(self):
        """ Split the string representation up into layer-labels & line-labels parts """
        s = self.str
        if '@' in s:
            layer_part, _, rest = s.partition('@')
            lines_part = rest.partition('@')[0]
            return layer_part, lines_part
        else:
            return s, None

    def __hash__(self):
        if not self._static:
            msg = \
            """
            Editable circuit is being converted to read-only mode in order to hash it.
            You should call circuit.done_editing() beforehand.
            """
            _warnings.warn(msg, ImplicitlyDoneEditingCircuitWarning)
            self.done_editing()
        return self._hash

    def __len__(self):
        return len(self._labels)

    def __iter__(self):
        return self._labels.__iter__()

    def __contains__(self, x: Union[LabelsLike, int]):
        """Note: this is not covered by __iter__ for case of contained CircuitLabels """
        return any([(x == layer or x in layer) for layer in self._labels])

    def __radd__(self, x: Union[Circuit, Sequence[_Label]]):
        if not isinstance(x, Circuit):
            assert(all([isinstance(l, _Label) for l in x])), "Only Circuits and Label-tuples can be added to Circuits!"
            if len(x) > 0 and _is_povm_label(x[-1]):
                raise ValueError(f"Cannot concatenate onto a sequence ending with a POVM layer ({x[-1]}).")
            # our layers all shift right by len(x), so our compilable indices shift with them
            lenx = len(x)
            shifted = tuple(i + lenx for i in self._compilable_layer_indices_tup)
            return Circuit._fastinit(x + self.layertup, self._line_labels, editable=False,
                                     compilable_layer_indices_tup=shifted)
        return x.__add__(self)

    def __add__(self, x: Union[Circuit, Sequence[_Label]]):
        """
        Method for adding circuits, or labels to circuits.

        Parameters
        ----------
        x : `Circuit` or tuple of `Label` objects
            `Circuit` to add to this `Circuit`, or a tuple of Labels to add to this
            Circuit. Note: If `x` is a `Circuit` it must have line labels that are
            compatible with this it is being added to. In other words, if `x` uses
            the default '*' placeholder as its line label and this Circuit does not,
            and vice versa, a ValueError will be raised.

        Returns
        -------
        Circuit
        """
        if len(self._labels) > 0 and _is_povm_label(self.layertup[-1]):
            raise ValueError(
                f"Cannot concatenate onto a circuit that ends with a POVM layer ({self.layertup[-1]})."
            )

        if not isinstance(x, Circuit):
            assert(all([isinstance(l, _Label) for l in x])), "Only Circuits and Label-tuples can be added to Circuits!"
            if len(x) > 0 and _is_povm_label(x[-1]) and x[-1].sslbls is not None and len(x[-1].sslbls) > 0:
                new_line_labels = _coerce_line_labels(x[-1].sslbls)
            elif self._line_labels == (POVM_TARGET_DEFER,):
                new_line_labels = (POVM_TARGET_DEFER,)
            else:
                new_line_labels_set = set(self._line_labels)
                for l in x:
                    if l.sslbls is not None:
                        new_line_labels_set.update(str(q) for q in l.sslbls if str(q) != POVM_TARGET_DEFER)
                new_line_labels = tuple(sorted(new_line_labels_set, key=_line_label_sort_key))
            # x's layers are appended after ours, so our indices keep their positions
            return Circuit._fastinit(self.layertup + x, new_line_labels, editable=False,
                                     compilable_layer_indices_tup=self._compilable_layer_indices_tup)

        #Add special line label handling to deal with the special global idle circuits (which have no line labels
        # associated with them typically).
        #Check if a the circuit or labels being added are all global idles, if so inherit the
        #line labels from the circuit being added to. Otherwise, enforce compatibility.
        layertup_x = x.layertup
        gbl_idle_x= all([lbl == _Label(()) for lbl in layertup_x])
        gbl_idle_self= all([lbl == _Label(()) for lbl in self.layertup])

        if not (gbl_idle_x or gbl_idle_self):
            combined_labels = {x._line_labels, self._line_labels}
        elif not gbl_idle_x and gbl_idle_self:
            combined_labels = {x._line_labels}
        elif gbl_idle_x and not gbl_idle_self:
            combined_labels = {self._line_labels}
        else: #both are all global idles so it doesn't matter which we take.
            combined_labels = {self._line_labels}

        #check that the line labels are compatible between circuits.
        #i.e. raise error if adding circuit with * line label to one with
        #standard line labels (unless x ends with a written targeting POVM which overrides).
        x_has_written_targeting_povm = (
            len(layertup_x) > 0
            and _is_povm_label(layertup_x[-1])
            and layertup_x[-1].sslbls is not None
            and len(layertup_x[-1].sslbls) > 0
        )
        if not x_has_written_targeting_povm and (POVM_TARGET_DEFER,) in combined_labels and len(combined_labels) > 1:
            # raise the error
            msg = f"Adding circuits with incompatible line labels: {combined_labels}."  \
                    +" The problem is that one of these labels uses the placeholder value of '*', while the other label does not."\
                    +" The placeholder value arises when when a Circuit is initialized without specifying the line labels,"\
                    +" either explicitly by setting the line_labels or by num_lines kwarg, or implicitly from specifying"\
                    +" layer labels with non-None state-space labels. Circuits with '*' line labels can be used, but"\
                    +" only in conjunction with other circuits with '*' line labels (and vice-versa for circuits with"\
                    +" standard line labels)."
            raise ValueError(msg)

        # compilability is a per-layer property, and concatenation doesn't invalidate it:
        # keep both operands' indices, shifting x's past our layers (#758)
        new_compilable_indices = self._compilable_layer_indices_tup \
            + tuple(i + len(self) for i in x._compilable_layer_indices_tup)

        if x_has_written_targeting_povm:
            new_line_labels = _coerce_line_labels(layertup_x[-1].sslbls)
        elif combined_labels == {(POVM_TARGET_DEFER,)}:
            new_line_labels = (POVM_TARGET_DEFER,)
        elif len(combined_labels) == 1:
            new_line_labels = next(iter(combined_labels))
        else:
            combined_labels_unpacked = {el for tup in combined_labels for el in tup}
            new_line_labels = tuple(sorted(combined_labels_unpacked, key=_line_label_sort_key))

        return Circuit._fastinit(self.layertup + layertup_x, new_line_labels, editable=False, name='',
                                 stringrep=None, occurrence=None,
                                 compilable_layer_indices_tup=new_compilable_indices)

    def sandwich(self, x, y) -> Circuit:
        """
        Method for sandwiching labels around this circuit.

        Parameters
        ----------
        x : tuple of `Label` objects
            Tuple of Labels to prepend to this
            Circuit.

        y:  tuple of `Label` objects
            Same as `x`, but appended instead.

        Returns
        -------
        Circuit
        """

        assert(isinstance(x, tuple) and isinstance(y, tuple)), 'Only tuples of labels are currently supported by `sandwich` method.'
        combined_sandwich_labels = x + y
        assert(all([isinstance(l, _Label) for l in combined_sandwich_labels])), "Only Circuits and Label-tuples can be added to Circuits!"
        if len(y) > 0 and _is_povm_label(y[-1]) and y[-1].sslbls is not None and len(y[-1].sslbls) > 0:
            new_line_labels = _coerce_line_labels(y[-1].sslbls)
        elif self._line_labels == (POVM_TARGET_DEFER,):
            new_line_labels = (POVM_TARGET_DEFER,)
        else:
            new_line_labels_set = set(self._line_labels)
            for l in combined_sandwich_labels:
                if l.sslbls is not None:
                    new_line_labels_set.update(str(q) for q in l.sslbls if str(q) != POVM_TARGET_DEFER)
            new_line_labels = tuple(sorted(new_line_labels_set, key=_line_label_sort_key))
        return Circuit._fastinit(x + self.layertup + y, new_line_labels, editable=False)

    def repeat(self, ntimes: int, expand: Union[Literal["default"], bool]="default") -> Circuit:
        """
        Repeat this circuit `ntimes` times.

        Parameters
        ----------
        ntimes : int
            Number of repetitions.

        expand : bool or "default", optional
            When `False`, the returned circuit will contain a :class:`CircuitLabel` encapsulating
            the repetitions without explicitly storing them.  When `True`, the returned circuit will
            be expanded into the `ntimes` repetitions.  `"default"` means to use the value in the
            class variable `Circuit.default_expand_subcircuits`.
        """
        if expand == "default": expand = Circuit.default_expand_subcircuits
        assert((_compat.isint(ntimes) or _np.issubdtype(ntimes, int)) and ntimes >= 0)
        if ntimes > 1:
            for lbl in self.layertup:
                comps = lbl.components if hasattr(lbl, 'components') else (lbl,)
                for comp in comps:
                    if isinstance(comp, _Label) and comp.IS_SIMPLE and isinstance(comp.name, str):
                        if comp.name.startswith('rho') or comp.name.startswith('M'):
                            raise ValueError(
                                f"Cannot repeat a circuit containing prep or POVM layer {comp!r} with ntimes={ntimes}."
                            )
        if ntimes >= 1 and expand is False:
            reppedCircuitLbl = self.to_label(nreps=ntimes)
            return Circuit((reppedCircuitLbl,), self._line_labels, None, not self._static,
                           check=False, expand_subcircuits=False)
        else:
            new_compilable = ()
            if self._compilable_layer_indices_tup and ntimes > 0:
                n = len(self)
                new_compilable = tuple(
                    i + k * n
                    for k in range(ntimes)
                    for i in self._compilable_layer_indices_tup
                )
            return Circuit(self.layertup * ntimes, self._line_labels, None, not self._static,
                           check=False, compilable_layer_indices=new_compilable)

    def __mul__(self, x: int):
        return self.repeat(x)

    def __pow__(self, x: int):  # same as __mul__()
        return self.__mul__(x)

    def __eq__(self, x):

        if isinstance(x, Circuit):
            if len(self) != len(x):
                return False
            y = self if self._static else self.copy(editable=False)
            x = x    if    x._static else    x.copy(editable=False)
            if y._hash != x._hash:
                return False
            else:
                return y.tup == x.tup
        elif x is None: 
            return False
        else:
            tup_x = tuple(x)
            if len(self.layertup) != len(tup_x):
                return False
            else:
                return self.layertup == tup_x  # equality with non-circuits is just based on *labels*

    def __lt__(self, x):
        if isinstance(x, Circuit):
            if self._static and x._static:
                return self._hashable_tup.__lt__(x._hashable_tup)
            else:
                return self.tup.__lt__(x.tup)
        else:
            return self.layertup < tuple(x)  # comparison with non-circuits is just based on *labels*

    def __gt__(self, x):
        if isinstance(x, Circuit):
            if self._static and x._static:
                return self._hashable_tup.__gt__(x._hashable_tup)
            else:
                return self.tup.__gt__(x.tup)
        else:
            return self.layertup > tuple(x)  # comparison with non-circuits is just based on *labels*

    @property
    def num_lines(self):
        """
        The number of lines in this circuit.

        Returns
        -------
        int
        """
        return len(self._line_labels)

    def copy(self, editable: Union[bool, Literal['auto']] = 'auto') -> Circuit:
        """
        Returns a copy of the circuit.

        Parameters
        ----------
        editable : {True,False,"auto"}
            Whether returned copy is editable.  If `"auto"` is given,
            then the copy is editable if and only if this Circuit is.

        Returns
        -------
        Circuit
        """

        if editable == "auto":
            editable = not self._static

        #inline new circuit creation.
        ret = Circuit.__new__(Circuit)

        if editable:
            if self._static:
                #static and editable circuits have different conventions for _labels.
                editable_labels = [[lbl] if lbl.IS_SIMPLE else list(lbl.components) for lbl in self._labels]
                return ret._copy_init(editable_labels, self._line_labels, editable,
                                      self._name, None, self._occurrence_id,
                                      self._compilable_layer_indices_tup, saved_aux=self.saved_auxinfo)
            else:
                #copy the editable labels (avoiding shallow copy issues)
                editable_labels = _copy_nested_label_lists(self._labels)
                return ret._copy_init(editable_labels, self._line_labels, editable,
                                      self._name, None, self._occurrence_id,
                                      self._compilable_layer_indices_tup, saved_aux=self.saved_auxinfo)
        else: #create static copy
            if self._static:
                #if presently static leverage precomputed hashable_tup and hash.
                return ret._copy_init(self._labels, self._line_labels, editable,
                                      self._name, None, self._occurrence_id,
                                      self._compilable_layer_indices_tup,
                                      self._hashable_tup, self._hash, saved_aux=self.saved_auxinfo)
            else:
                static_labels = _sort_layer_labels(self._labels)
                hashable_tup = self._tup_copy(static_labels)
                return ret._copy_init(static_labels, self._line_labels,
                                      editable, self._name, None, self._occurrence_id,
                                      self._compilable_layer_indices_tup,
                                      hashable_tup, hash(hashable_tup), saved_aux=self.saved_auxinfo)
    
    def sort_layer_labels_inplace(self):
        """
        For every layer of the circuit ensure that the gates mentioned within the
        layer are sorted in increasing order of the qubits that the gate acts on.

        Note that any two qubit gate acting on i, j will not be flipped to act on j,i.
        
        If this circuit believes that the layer is already sorted then it will not
        resort the layer.

        Updates the circuit inplace.
        """
        assert(not self._static), "Cannot edit a read-only circuit!"
        self._labels = [_label_to_nested_lists_of_simple_labels(lbl)
                        for lbl in _sort_layer_labels(self._labels)]

    def clear(self):
        """
        Removes all the gates in a circuit (preserving the number of lines).

        Returns
        -------
        None
        """
        assert(not self._static), "Cannot edit a read-only circuit!"
        self._labels = []

    def _proc_layers_arg(self, layers: Optional[LayersIndex]):
        """ Pre-process the layers argument used by many methods """
        if layers is None:
            layers = list(range(len(self._labels)))
        elif isinstance(layers, slice):
            if layers.start is None and layers.stop is None:
                layers = list(range(len(self._labels)))  # e.g. circuit[:]
            else:
                layers = _slct.indices(layers, len(self._labels))
        elif not isinstance(layers, (list, tuple)):
            layers = (layers,)
        return layers

    def _proc_lines_arg(self, lines: Optional[LinesIndex]):
        """ Pre-process the lines argument used by many methods """
        if lines is None:
            lines = self._line_labels
        elif isinstance(lines, slice):
            if lines.start is None and lines.stop is None:
                lines = self._line_labels
            else:
                lines = tuple(str(i) for i in _slct.indices(lines))
        elif not isinstance(lines, (list, tuple)):
            lines = (str(lines),)
        else:
            lines = _coerce_line_labels(lines)
        return lines

    def _proc_key_arg(self, key):
        """ Pre-process the key argument used by many methods """
        if isinstance(key, tuple):
            if len(key) != 2:
                raise IndexError("Index must be of the form <layerIndex>,<lineIndex>")
            else:
                return key[0], key[1]
        else:
            return key, None

    def _layer_components(self, ilayer: int):
        """ Get the components of the `ilayer`-th layer as a list/tuple. """
        #(works for static and non-static Circuits)
        if self._static:
            if self._labels[ilayer].IS_SIMPLE: return [self._labels[ilayer]]
            else: return self._labels[ilayer].components
        else:
            return self._labels[ilayer] if isinstance(self._labels[ilayer], list) \
                else [self._labels[ilayer]]

    def _remove_layer_component(self, ilayer: int, indx: int):
        """ Removes the `indx`-th component from the `ilayer`-th layer """
        #(works for special case when layer is just a *single* component)
        assert(not self._static), "Cannot edit a read-only circuit!"
        if isinstance(self._labels[ilayer], list):
            del self._labels[ilayer][indx]
        else:
            assert(indx == 0), "Only index 0 exists for a single-simple-Label level"
            # don't remove *layer* - when final component is removed we're left with an empty layer
            self._labels[ilayer] = []

    def _append_layer_component(self, ilayer: int, val):
        """ Add `val` to the `ilayer`-th layer """
        #(works for special case when layer is just a *single* component)
        assert(not self._static), "Cannot edit a read-only circuit!"
        if isinstance(self._labels[ilayer], list):
            self._labels[ilayer].append(val)
        else:  # currently ilayer-th layer is a single component!
            self._labels[ilayer] = [self._labels[ilayer], val]

    def _replace_layer_component(self, ilayer: int, indx: int, val):
        assert(not self._static), "Cannot edit a read-only circuit!"
        """ Replace `indx`-th component of `ilayer`-th layer with `val` """
        #(works for special case when layer is just a *single* component)
        if isinstance(self._labels[ilayer], list):
            self._labels[ilayer][indx] = val
        else:
            assert(indx == 0), "Only index 0 exists for a single-simple-Label level"
            self._labels[ilayer] = val

    def extract_labels(
            self, layers: Optional[LayersIndex]=None, lines: Optional[LinesIndex]=None, strict: bool=True
        ) -> Union[Circuit, _Label]:
        """
        Get a subregion - a "rectangle" - of this Circuit.

        This can be used to select multiple layers and/or lines of this Circuit.
        The `strict` argument controls whether gates need to be entirely within
        the given rectangle or can be intersecting it.  If `layers` is a single
        integer then a :class:`Label` is returned (representing a layer or a
        part of a layer), otherwise a :class:`Circuit` is returned.

        If the returned object is a Circuit, it won't retain any of this Circuit's
        metadata (such as the compilable layer indices or occurrence id).

        Parameters
        ----------
        layers : int, slice, or list/tuple of ints
            Which layers to select (the horizontal dimension of the selection
            rectangle).  Layers are always selected by index, and this
            argument can be a single (integer) index - in which case a `Label`
            is returned - or multiple indices as given by a slice or list -
            in which case a `Circuit` is returned.  Note that, even though
            we speak of a "rectangle", layer indices do not need to be
            contiguous.  The special value `None` selects all layers.

        lines : str/int, slice, or list/tuple of strs/ints
            Which lines to select (the vertical dimension of the selection
            rectangle).  Lines are selected by their line-labels (elements
            of the circuit's `.line_labels` property), which can be strings
            and/or integers.  A single or multiple line-labels can be
            specified.  If the line labels are integers a slice can be used,
            otherwise a list or tuple of labels is the only way to select
            multiple of them.  Note that line-labels do not need to be
            contiguous. The special value `None` selects all lines.

        strict : bool, optional
            When `True`, only gates lying completely within the selected
            region are included in the return value.  If a gate straddles
            the region boundary (e.g. if we select just line `1` and the
            circuit contains `"Gcnot:1:2"`) then it is *silently* not-included
            in the returned label or circuit.  If `False`, then gates which
            straddle the region boundary *are* included.  Note that this may
            result in a `Label` or `Circuit` containing more line labels than
            where requested in the call to `extract_labels(...)`..

        Returns
        -------
        Label or Circuit
            The requested portion of this circuit, given as a `Label` if
            `layers` is a single integer and as a `Circuit` otherwise.
            Note: if you want a `Circuit` when only selecting one layer,
            set `layers` to a slice or tuple containing just a single index.
        """
        nonint_layers = not isinstance(layers, int)

        #Shortcut for common case when lines == None and when we're only taking a layer slice/index
        if lines is None and layers is not None:
            if self._static:
                if not nonint_layers:
                    return self._labels[layers]
                if isinstance(layers, slice) and strict is True:  # if strict=False, then need to recompute line labels
                    #can speed this up a measurably by manually computing the new hashable tuple value and hash
                    if self._line_labels != (POVM_TARGET_DEFER,):
                        new_hashable_tup = self._labels[layers] + ('@',) + self._line_labels
                    else:
                        new_hashable_tup = self._labels[layers]
                    ret = Circuit.__new__(Circuit)
                    return ret._copy_init(self._labels[layers], self._line_labels, not self._static, hashable_tup= new_hashable_tup, precomp_hash=hash(new_hashable_tup))
            else:
                if not nonint_layers:
                    return self.layertup[layers]
                if isinstance(layers, slice) and strict is True:  # if strict=False, then need to recompute line labels
                    # copy the nested lists: the result is editable, and sharing them with
                    # `self` lets an in-place editor on either circuit mutate the other (#759)
                    return Circuit._fastinit(_copy_nested_label_lists(self._labels[layers]),
                                             self._line_labels, not self._static)
        #otherwise assert both are not None:


        layers = self._proc_layers_arg(layers)
        lines = self._proc_lines_arg(lines)
        if len(layers) == 0 or len(lines) == 0:
            if self._static:
                return Circuit._fastinit((), tuple(lines), False)  # zero-area region
            else:
                return Circuit._fastinit([], lines, True)  # zero-area region

        ret = []
        observed_sslbls = set()  # the sslbls of all labels kept when strict=False (unused when strict=True)
        if self._static:
            def get_sslbls(lbl): return lbl.sslbls
        else:
            get_sslbls = _sslbls_of_nested_lists_of_simple_labels

        for i in layers:
            ret_layer = []
            # Equivalent to `layer_lbl = self.layertup[i]`
            raw_layer = self._labels[i]
            layer_lbl = raw_layer if isinstance(raw_layer, _Label) else _Label(raw_layer)

            components = list(layer_lbl.components)

            for l in components:
                sslbls = get_sslbls(l)
                if sslbls is None:
                    sslbls = set(self._line_labels)
                else:
                    sslbls = {str(q) for q in sslbls}
                if (strict and sslbls.issubset(lines)) or \
                   (not strict and sslbls.intersection(lines)):
                    ret_layer.append(l)
                    if not strict:
                        observed_sslbls.update(sslbls)
            ret.append(_Label(ret_layer) if len(ret_layer) != 1 else ret_layer[0])  # Labels b/c we use _fastinit

        if nonint_layers:
            if not strict:
                # Included labels may straddle the boundary of the requested lines,
                # so the result can act on more lines than requested -- extend the
                # line labels to cover them (in this circuit's line-label order).
                extra_lines = observed_sslbls - set(lines)
                # (filter, not a genexpr: a genexpr would close over extra_lines and put a
                #  MAKE_CELL prologue on every call, measurably slowing the int fast path)
                lines = tuple(lines) + tuple(filter(extra_lines.__contains__, self._line_labels))
            # don't worry about string rep for now...

            return Circuit._fastinit(tuple(ret) if self._static else ret,
                                     tuple(lines) if self._static else lines,
                                     not self._static)
        else:
            return _Label(ret[0])

    def set_labels(self, lbls, layers=None, lines: Optional[LinesIndex]=None):
        """
        Write `lbls` to the block defined by the `layers` and `lines` arguments.

        Note that `lbls` can be anything interpretable as a :class:`Label`
        or list of labels.

        Parameters
        ----------
        lbls : Label, list/tuple of Labels, or Circuit
            When `layers` is a single integer, `lbls` should be a single
            "layer label" of type `Label`.  Otherwise, `lbls` should be
            a list or tuple of `Label` objects with length equal to the
            number of layers being set.  A `Circuit` may also be used in this
            case.

        layers : int, slice, or list/tuple of ints
            Which layers to set (the horizontal dimension of the destination
            rectangle).  Layers are always selected by index, and this
            argument can be a single (integer) index  or multiple indices as
            given by a slice or list.  Note that these indices do not need to be
            contiguous.  The special value `None` stands for all layers.

        lines : str/int, slice, or list/tuple of strs/ints
            Which lines to set (the vertical dimension of the destination
            rectangle).  Lines are selected by their line-labels, which can be
            strings and/or integers.  A single or multiple line-labels can be
            specified.  If the line labels are integers a slice can be used,
            otherwise a list or tuple of labels is the only way to specify
            multiple of them.  The line-labels do not need to be contiguous.
            The special value `None` stands for all lines, and in this case
            new lines will be created if there are new state-space labels
            in `lbls` (when `lines` is not `None` an error is raised instead).

        Returns
        -------
        None
        """
        assert(not self._static), "Cannot edit a read-only circuit!"
        #Note: this means self._labels contains nested lists of simple labels

        #Convert layers to a list/tuple of layer indices
        all_layers = bool(layers is None)  # whether we're assigning to *all* layers
        int_layers = isinstance(layers, int)
        layers = self._proc_layers_arg(layers)

        #Convert lines to a list/tuple of line (state space) labels
        all_lines = bool(lines is None)  # whether we're assigning to *all* lines
        lines = self._proc_lines_arg(lines)

        #make lbls into either:
        # 1) a single Label (possibly compound) if layers is an int
        # 2) a tuple of Labels (possibly compound) otherwise
        if int_layers:
            if isinstance(lbls, Circuit):  # special case: "box" a circuit assigned to a single layer
                lbls = lbls.to_label()     # converts Circuit => CircuitLabel
            lbls = _Label(lbls)
            lbls_sslbls = None if (lbls.sslbls is None) else set(lbls.sslbls)
        else:
            if isinstance(lbls, Circuit):
                assert(set(lbls._line_labels).issubset(self._line_labels)), \
                    "Assigned circuit has lines (%s) not contained in this circuit (%s)!" \
                    % (str(lbls._line_labels), str(self._line_labels))
                lbls = lbls.layertup  # circuit layer labels as a tuple
            assert(isinstance(lbls, (tuple, list))), \
                ("When assigning to a layer range (even w/len=1) `lbls` "
                 "must be  a *list or tuple* of label-like items")
            lbls = tuple(map(_Label, lbls))
            lbls_sslbls = None if any([l.sslbls is None for l in lbls]) \
                else set(_itertools.chain(*[l.sslbls for l in lbls]))

        if len(layers) == 0 or len(lines) == 0: return  # zero-area block

        #If we're assigning to multiple layers, then divide up lbls into pieces to place in each layer
        if all_layers:  # then we'll add new layers as needed
            while len(lbls) > len(self._labels):
                self._labels.append([])
        elif len(layers) > 1:
            assert(len(layers) == len(lbls)), \
                "Block width mismatch: assigning %d layers to %d layers" % (len(lbls), len(layers))

        # when processing `lbls`: if a label has sslbls == None, then applies to all
        # the lines being assigned.  If sslbl != None, then the labels must be
        # contained within the line labels being assigned (unless we're allowed to expand)
        if lbls_sslbls is not None:
            lbls_sslbls_str = {str(q) for q in lbls_sslbls if str(q) != POVM_TARGET_DEFER}
            if self._line_labels == (POVM_TARGET_DEFER,):
                pass  # keep deferred line labels; do not corrupt into ('*', '0')
            else:
                new_line_labels = lbls_sslbls_str - set(self._line_labels)
                if all_lines:  # then allow new lines to be added
                    if len(new_line_labels) > 0:
                        self._line_labels = self._line_labels + tuple(sorted(new_line_labels, key=_line_label_sort_key))
                else:
                    assert(len(new_line_labels) == 0), "Cannot add new lines %s" % str(new_line_labels)
                    assert(lbls_sslbls_str.issubset(lines)), \
                        "Unallowed state space labels: %s" % str(lbls_sslbls_str - set(lines))

        assert(set(lines).issubset(self._line_labels)), \
            ("Specified lines (%s) must be a subset of this circuit's lines"
             " (%s).") % (str(lines), str(self._line_labels))

        #remove all labels in block to be assigned
        self._clear_labels(layers, lines)

        def_sslbls = None if all_lines else lines
        if not int_layers:
            for i, lbls_comp in zip(layers, lbls):
                self._labels[i].extend(_label_to_nested_lists_of_simple_labels(lbls_comp, def_sslbls))
        else:  # single layer using integer layer index (so lbls is a single Label)
            self._labels[layers[0]].extend(_label_to_nested_lists_of_simple_labels(lbls, def_sslbls))

    def insert_idling_layers(self, insert_before: int, num_to_insert: int, lines: Optional[LinesIndex]=None) -> Circuit:
        """
        Inserts into this circuit one or more idling (blank) layers,
        returning a copy.

        By default, complete layer(s) are inserted.  The `lines` argument
        allows you to insert partial layers (on only a subset of the lines).

        Parameters
        ----------
        insert_before : int
            The layer index to insert the new layers before.  Can be from 0
            (insert at the beginning) to `len(self)-1` (insert at end), and
            negative indexing can be used to insert relative to the last layer.
            The special value `None` inserts at the end.

        num_to_insert : int
            The number of new layers to insert.

        lines : str/int, slice, or list/tuple of strs/ints, optional
            Which lines should have new layers (blank circuit space)
            inserted into them.  A single or multiple line-labels can be
            specified, similarly as in :meth:`extract_labels`.  The default
            value `None` stands for *all* lines.

        Returns
        -------
        Circuit
        """
        cpy = self.copy(editable=True)
        cpy.insert_idling_layers_inplace(insert_before, num_to_insert, lines)
        if self._static: cpy.done_editing()
        return cpy

    def insert_idling_layers_inplace(self, insert_before: int, num_to_insert: int, lines: Optional[LinesIndex]=None):
        """
        Inserts into this circuit one or more idling (blank) layers.

        By default, complete layer(s) are inserted.  The `lines` argument
        allows you to insert partial layers (on only a subset of the lines).

        Parameters
        ----------
        insert_before : int
            The layer index to insert the new layers before.  Can be from 0
            (insert at the beginning) to `len(self)-1` (insert at end), and
            negative indexing can be used to insert relative to the last layer.
            The special value `None` inserts at the end.

        num_to_insert : int
            The number of new layers to insert.

        lines : str/int, slice, or list/tuple of strs/ints, optional
            Which lines should have new layers (blank circuit space)
            inserted into them.  A single or multiple line-labels can be
            specified, similarly as in :meth:`extract_labels`.  The default
            value `None` stands for *all* lines.

        Returns
        -------
        None
        """
        assert(not self._static), "Cannot edit a read-only circuit!"
        if insert_before is None:
            insert_before = len(self._labels)
        elif insert_before < 0:
            insert_before = len(self._labels) + insert_before
        
        assert num_to_insert >= 0
        if num_to_insert == 0:
            return

        if lines is None:  # insert complete layers
            for i in range(num_to_insert):
                self._labels.insert(insert_before, [])

            #Shift compilable layer indices as needed
            if self._compilable_layer_indices_tup:
                shifted_inds = [
                    i if (i < insert_before) else (i + num_to_insert) for i in self._compilable_layer_indices_tup
                ]
                self._compilable_layer_indices_tup = tuple(shifted_inds)

        else:  # insert layers only on given lines - shift existing labels to right
            for i in range(num_to_insert):
                self._labels.append([])  # add blank layers at end
            for i in range(insert_before, insert_before + num_to_insert):
                # move labels on `lines` to layer i+num_to_insert
                inds_to_delete = []
                for k, lbl in enumerate(self._labels[i]):
                    sslbls = _sslbls_of_nested_lists_of_simple_labels(lbl)
                    if len(sslbls.intersection(lines)) > 0:  # then we need to move this label
                        if not sslbls.issubset(lines):
                            raise ValueError("Cannot shift a block that is straddled by %s!" % _Label(lbl))
                            #FUTURE: recover from this error gracefully so we don't leave the circuit in an intermediate
                            #state?
                        inds_to_delete.append(k)  # remove it from current layer
                        self._labels[i + num_to_insert].append(lbl)  # and put it in the destination layer
                for k in reversed(inds_to_delete):
                    del self._labels[i][k]
            #Note: do not adjust compilable indices when only partial layers are inserted

    def _append_idling_layers_inplace(self, num_to_insert: int, lines: Optional[LinesIndex]=None):
        """
        Adds one or more idling (blank) layers to the end of this circuit.

        By default, complete layer(s) are appended.  The `lines` argument
        allows you to add partial layers (on only a subset of the lines).

        Parameters
        ----------
        num_to_insert : int
            The number of new layers to append.

        lines : str/int, slice, or list/tuple of strs/ints, optional
            Which lines should have new layers (blank circuit space)
            inserted into them.  A single or multiple line-labels can be
            specified, similarly as in :meth:`extract_labels`.  The default
            value `None` stands for *all* lines.

        Returns
        -------
        None
        """
        assert(not self._static), "Cannot edit a read-only circuit!"
        self.insert_idling_layers_inplace(None, num_to_insert, lines)

    def insert_labels_into_layers(self, lbls, layer_to_insert_before: Optional[int], lines: Optional[LinesIndex]=None):
        """
        Inserts into this circuit the contents of `lbls` into new full or partial layers,
        returning a copy.

        By default, complete layer(s) are inserted.  The `lines` argument
        allows you to insert partial layers (on only a subset of the lines).

        Parameters
        ----------
        lbls : list/tuple of Labels, or Circuit
            The full or partial layer labels to insert.  The length of this
            list, tuple, or circuit determines the number of layers which are
            inserted.

        layer_to_insert_before : int
            The layer index to insert `lbls` before.  Can be from 0
            (insert at the beginning) to `len(self)-1` (insert at end), and
            negative indexing can be used to insert relative to the last layer.
            The special value `None` inserts at the end.

        lines : str/int, slice, or list/tuple of strs/ints, optional
            Which lines should have `lbls` inserted into them.  Currently
            this can only be a larger set than the set of line labels present
            in `lbls` (in future versions this may allow filtering of `lbls`).
            value `None` stands for *all* lines.

        Returns
        -------
        Circuit
        """
        cpy = self.copy(editable=True)
        cpy.insert_labels_into_layers_inplace(lbls, layer_to_insert_before, lines)
        if self._static: cpy.done_editing()
        return cpy

    def insert_labels_into_layers_inplace(self, lbls, layer_to_insert_before: Optional[int], lines: Optional[LinesIndex]=None):
        """
        Inserts into this circuit the contents of `lbls` into new full or partial layers.

        By default, complete layer(s) are inserted.  The `lines` argument
        allows you to insert partial layers (on only a subset of the lines).

        Parameters
        ----------
        lbls : list/tuple of Labels, or Circuit
            The full or partial layer labels to insert.  The length of this
            list, tuple, or circuit determines the number of layers which are
            inserted.

        layer_to_insert_before : int
            The layer index to insert `lbls` before.  Can be from 0
            (insert at the beginning) to `len(self)-1` (insert at end), and
            negative indexing can be used to insert relative to the last layer.
            The special value `None` inserts at the end.

        lines : str/int, slice, or list/tuple of strs/ints, optional
            Which lines should have `lbls` inserted into them.  Currently
            this can only be a larger set than the set of line labels present
            in `lbls` (in future versions this may allow filtering of `lbls`).
            value `None` stands for *all* lines.

        Returns
        -------
        None
        """
        assert(not self._static), "Cannot edit a read-only circuit!"
        if isinstance(lbls, Circuit): lbls = tuple(lbls)
        # lbls is expected to be a list/tuple of Label-like items, one per inserted layer
        lbls = tuple(map(_Label, lbls))
        numLayersToInsert = len(lbls)
        self.insert_idling_layers_inplace(layer_to_insert_before, numLayersToInsert, lines)  # make space
        self.set_labels(lbls, slice(layer_to_insert_before, layer_to_insert_before + numLayersToInsert), lines)
        #Note: set_labels expects lbls to be a list/tuple of Label-like items b/c it's given a layer *slice*

    def insert_idling_lines(self, insert_before: Union[None, str, int], line_labels: Union[List[Union[int, str]], Tuple[Union[int, str], ...]]):
        """
        Insert one or more idling (blank) lines into this circuit, returning a copy.

        Parameters
        ----------
        insert_before : str or int
            The line label to insert new lines before.  The special value `None`
            inserts lines at the bottom of this circuit.

        line_labels : list or tuple
            A list or tuple of the new line labels to insert (can be integers
            and/or strings).

        Returns
        -------
        Circuit
        """
        cpy = self.copy(editable=True)
        cpy.insert_idling_lines_inplace(insert_before, line_labels)
        if self._static: cpy.done_editing()
        return cpy

    def insert_idling_lines_inplace(self, insert_before: Union[None, str, int], line_labels: Union[List[Union[int, str]], Tuple[Union[int, str], ...]]):
        """
        Insert one or more idling (blank) lines into this circuit.

        Parameters
        ----------
        insert_before : str or int
            The line label to insert new lines before.  The special value `None`
            inserts lines at the bottom of this circuit.

        line_labels : list or tuple
            A list or tuple of the new line labels to insert (can be integers
            and/or strings).

        Returns
        -------
        None
        """
        assert(not self._static),"Cannot edit a read-only circuit!"
        if self._line_labels == (POVM_TARGET_DEFER,):
            raise ValueError(
                f"Cannot insert idling lines into a circuit with deferred line labels '@({POVM_TARGET_DEFER})'; "
                "set explicit line_labels first."
            )
        new_lines = _coerce_line_labels(line_labels)
        validate_line_labels(new_lines)
        if insert_before is None:
            i = len(self._line_labels)
        else:
            i = self._line_labels.index(str(insert_before))
        self._line_labels = self._line_labels[0:i] + new_lines + self._line_labels[i:]

    def _append_idling_lines(self, line_labels):
        """
        Add one or more idling (blank) lines onto the bottom of this circuit.

        Parameters
        ----------
        line_labels : list or tuple
            A list or tuple of the new line labels to insert (can be integers
            and/or strings).

        Returns
        -------
        None
        """
        self.insert_idling_lines_inplace(None, line_labels)

    def insert_labels_as_lines_inplace(self, lbls, layer_to_insert_before: Optional[int]=None, line_to_insert_before: Union[None, str, int]=None,
                                       line_labels: Union[list, tuple, Literal['auto']]="auto"):
        """
        Inserts into this circuit the contents of `lbls` into new lines.

        By default, `lbls` is inserted at the beginning of the new lines(s). The
        `layer_to_insert_before` argument allows you to insert `lbls` beginning at
        a layer of your choice.

        Parameters
        ----------
        lbls : list/tuple of Labels, or Circuit
            A list of layer labels to insert as new lines.  The state-space
            (line) labels within `lbls` must not overlap with that of this
            circuit or an error is raised.  If `lbls` contains more layers
            than this circuit currently has, new layers are added automatically.

        layer_to_insert_before : int
            The layer index to insert `lbls` before.  Can be from 0
            (insert at the beginning) to `len(self)-1` (insert at end), and
            negative indexing can be used to insert relative to the last layer.
            The default value of `None` inserts at the beginning.

        line_to_insert_before : str or int
            The line label to insert the new lines before.  The default value
            of `None` inserts lines at the bottom of the circuit.

        line_labels : list, tuple, or "auto"
            The labels of the new lines being inserted.  If `"auto"`, then
            these are inferred from `lbls`.

        Returns
        -------
        None
        """
        assert(not self._static), "Cannot edit a read-only circuit!"

        if layer_to_insert_before is None: layer_to_insert_before = 0
        elif layer_to_insert_before < 0: layer_to_insert_before = len(self._labels) + layer_to_insert_before

        if isinstance(lbls, Circuit):
            if line_labels == "auto": line_labels = lbls.line_labels
            lbls = lbls.tup
        elif line_labels == "auto":
            line_labels = tuple(sorted(_extract_explicit_targets(lbls), key=_line_label_sort_key))
        else:
            line_labels = _coerce_line_labels(line_labels)

        existing_labels = set(line_labels).intersection(self._line_labels)
        if len(existing_labels) > 0:
            raise ValueError("Cannot insert line(s) labeled %s - they already exist!" % str(existing_labels))

        self.insert_idling_lines_inplace(line_to_insert_before, line_labels)

        #add additional layers to end of circuit if new lines are longer than current circuit depth
        numLayersToInsert = len(lbls)
        if layer_to_insert_before + numLayersToInsert > len(self._labels):
            self._append_idling_layers_inplace(layer_to_insert_before + numLayersToInsert - len(self._labels))

        #Note: set_labels expects lbls to be a list/tuple of Label-like items b/c it's given a layer *slice*
        self.set_labels(lbls, slice(layer_to_insert_before, layer_to_insert_before + numLayersToInsert), line_labels)

    def insert_labels_as_lines(self, lbls, layer_to_insert_before: Optional[int]=None, line_to_insert_before: Union[None, str, int]=None, line_labels: Union[list, tuple, Literal['auto']]="auto"):
        """
        Inserts into this circuit the contents of `lbls` into new lines, returning a copy.

        By default, `lbls` is inserted at the beginning of the new lines(s). The
        `layer_to_insert_before` argument allows you to insert `lbls` beginning at
        a layer of your choice.

        Parameters
        ----------
        lbls : list/tuple of Labels, or Circuit
            A list of layer labels to insert as new lines.  The state-space
            (line) labels within `lbls` must not overlap with that of this
            circuit or an error is raised.  If `lbls` contains more layers
            than this circuit currently has, new layers are added automatically.

        layer_to_insert_before : int
            The layer index to insert `lbls` before.  Can be from 0
            (insert at the beginning) to `len(self)-1` (insert at end), and
            negative indexing can be used to insert relative to the last layer.
            The default value of `None` inserts at the beginning.

        line_to_insert_before : str or int
            The line label to insert the new lines before.  The default value
            of `None` inserts lines at the bottom of the circuit.

        line_labels : list, tuple, or "auto"
            The labels of the new lines being inserted.  If `"auto"`, then
            these are inferred from `lbls`.

        Returns
        -------
        None
        """
        cpy = self.copy(editable=True)
        cpy.insert_labels_as_lines_inplace(lbls, layer_to_insert_before, line_to_insert_before, line_labels)
        if self._static: cpy.done_editing()
        return cpy

    def _append_labels_as_lines(self, lbls, layer_to_insert_before: Optional[int]=None, line_labels: Union[list, tuple, Literal['auto']]="auto"):
        """
        Adds the contents of `lbls` as new lines at the bottom of this circuit.

        By default, `lbls` is inserted at the beginning of the new lines(s). The
        `layer_to_insert_before` argument allows you to insert `lbls` beginning at
        a layer of your choice.

        Parameters
        ----------
        lbls : list/tuple of Labels, or Circuit
            A list of layer labels to append as new lines.  The state-space
            (line) labels within `lbls` must not overlap with that of this
            circuit or an error is raised.  If `lbls` contains more layers
            than this circuit currently has, new layers are added automatically.

        layer_to_insert_before : int
            The layer index to insert `lbls` before.  Can be from 0
            (insert at the beginning) to `len(self)-1` (insert at end), and
            negative indexing can be used to insert relative to the last layer.
            The default value of `None` inserts at the beginning.

        line_labels : list, tuple, or "auto"
            The labels of the new lines being added.  If `"auto"`, then
            these are inferred from `lbls`.

        Returns
        -------
        None
        """
        return self.insert_labels_as_lines(lbls, layer_to_insert_before, None, line_labels)

    def _clear_labels(self, layers: LayersIndex, lines: LinesIndex, clear_straddlers=False):
        """ remove all labels in a block given by layers and lines
            Note: layers & lines must be lists/tuples of values; they can't be slices or single vals
        """
        assert(not self._static), "Cannot edit a read-only circuit!"
        lines = _coerce_line_labels(lines)
        for i in layers:
            new_layer = []
            for l in self._layer_components(i):  # loop over labels in this layer
                sslbls = _sslbls_of_nested_lists_of_simple_labels(l)
                sslbls = set(self._line_labels) if (sslbls is None) else {str(q) for q in sslbls}
                if len(sslbls.intersection(lines)) == 0:
                    new_layer.append(l)
                elif not clear_straddlers and not sslbls.issubset(lines):
                    raise ValueError(
                        ("Cannot operate on a block that is straddled by %s.  Pass"
                         " `clear_straddlers=True` to remove straddling gates entirely --"
                         " note that this removes the whole gate rather than restricting it"
                         " to the lines that are not being cleared, which is not a"
                         " well-defined operation in general.") % str(_Label(l)))
            self._labels[i] = new_layer
        self._compilable_layer_indices_tup = ()

    def clear_labels(self, layers: Optional[LayersIndex]=None, lines: Optional[LinesIndex]=None, clear_straddlers=False):
        """
        Removes all the gates within the given circuit region.  Does not reduce the number of layers or lines.

        Parameters
        ----------
        layers : int, slice, or list/tuple of ints
            Defines the horizontal dimension of the region to clear.  See
            :meth:`extract_labels` for details.

        lines : str/int, slice, or list/tuple of strs/ints
            Defines the vertical dimension of the region to clear.  See
            :meth:`extract_labels` for details.

        clear_straddlers : bool, optional
            Whether or not gates which straddle cleared and non-cleared lines
            should be cleared.  If `False` and straddling gates exist, an error
            will be raised.  If `True` a straddling gate is removed in its
            entirety -- it is *not* restricted to the lines that were not
            cleared, since an n-qubit gate generally has no meaningful
            restriction to a subset of its qubits.

        Returns
        -------
        None
        """
        layers = self._proc_layers_arg(layers)
        lines = self._proc_lines_arg(lines)
        self._clear_labels(layers, lines, clear_straddlers)

    def delete_layers(self, layers: Optional[LayersIndex]=None):
        """
        Deletes one or more layers from the circuit.

        Parameters
        ----------
        layers : int, slice, or list/tuple of ints
            The layer index or indices to delete.  See :meth:`extract_labels`
            for details.

        Returns
        -------
        None
        """
        assert(not self._static), "Cannot edit a read-only circuit!"
        layers = self._proc_layers_arg(layers)
        for i in reversed(sorted(layers)):
            del self._labels[i]

        #Shift compilable layer indices as needed
        if self._compilable_layer_indices_tup:
            deleted_indices = set(layers)
            new_inds =  [x for x in self._compilable_layer_indices_tup if x not in deleted_indices]
            for deleted_i in reversed(sorted(deleted_indices)):
                new_inds = [i if (i < deleted_i) else (i - 1) for i in new_inds]  # Note i never == deleted_i (filtered)
            self._compilable_layer_indices_tup = tuple(new_inds)

    def delete_lines(self, lines: Optional[LinesIndex], delete_straddlers=False):
        """
        Deletes one or more lines from the circuit.

        Parameters
        ----------
        lines : str/int, slice, or list/tuple of strs/ints
            The line label(s) to delete.  See :meth:`extract_labels` for details.

        delete_straddlers : bool, optional
            Whether or not gates which straddle deleted and non-deleted lines
            should be removed.  If `False` and straddling gates exist, an error
            will be raised.

        Returns
        -------
        None
        """
        assert(not self._static), "Cannot edit a read-only circuit!"
        lines = self._proc_lines_arg(lines)
        for i in range(len(self._labels)):
            new_layer = []
            for l in self._layer_components(i):  # loop over labels in this layer
                sslbls = _sslbls_of_nested_lists_of_simple_labels(l)
                sslbls_str = None if sslbls is None else {str(q) for q in sslbls}
                if sslbls_str is None or len(sslbls_str.intersection(lines)) == 0:
                    new_layer.append(l)
                elif not delete_straddlers and not sslbls_str.issubset(lines):
                    raise ValueError(("Cannot remove a block that is straddled by "
                                      "%s when `delete_straddlers` == False!") % str(_Label(l)))
            self._labels[i] = new_layer
        self._line_labels = tuple([x for x in self._line_labels if x not in lines])

    def __getitem__(self, key):
        layers, lines = self._proc_key_arg(key)
        return self.extract_labels(layers, lines, strict=True)

    def __setitem__(self, key, val):
        layers, lines = self._proc_key_arg(key)
        return self.set_labels(val, layers, lines)

    def __delitem__(self, key):
        layers, lines = self._proc_key_arg(key)
        if layers is None:
            self.delete_lines(lines, delete_straddlers=True)
        elif lines is None:
            self.delete_layers(layers)
        else:
            raise IndexError("Can only delete entire layers or enire lines.")

    def to_pythonstr(self, op_labels):
        """
        Convert this circuit to an "encoded" python string.

        In the returned string each operation label is represented as a
        **single** character, starting with 'A' and continuing down the alphabet.
        This can be useful for processing operation sequences using python's
        string tools (regex in particular).

        Parameters
        ----------
        op_labels : tuple
            An iterable containing at least all the layer-Labels that appear
            in this Circuit, and which will be mapped to alphabet
            characters, beginning with 'A'.

        Returns
        -------
        string
            The converted operation sequence.

        Examples
        --------
        ('Gx','Gx','Gy','Gx') => "AABA"
        """
        assert(len(op_labels) < 26)  # Complain if we go beyond 'Z'
        translateDict = {}; c = 'A'
        for opLabel in op_labels:
            translateDict[opLabel] = c
            c = chr(ord(c) + 1)
        return "".join([translateDict[opLabel] for opLabel in self.layertup])

    @staticmethod
    def from_pythonstr(python_string, op_labels):
        """
        Decode an "encoded string" into a :class:`Circuit`.

        Create a Circuit from a python string where each operation label is
        represented as a **single** character, starting with 'A' and continuing
        down the alphabet.  This performs the inverse of :meth:`to_pythonstr`.

        Parameters
        ----------
        python_string : string
            string whose individual characters correspond to the operation labels of a
            operation sequence.

        op_labels : tuple
            tuple containing all the operation labels that will be mapped from alphabet
            characters, beginning with 'A'.

        Returns
        -------
        Circuit

        Examples
        --------
        "AABA" => ('Gx','Gx','Gy','Gx')
        """
        assert(len(op_labels) < 26)  # Complain if we go beyond 'Z'
        translateDict = {}; c = 'A'
        for opLabel in op_labels:
            translateDict[c] = opLabel
            c = chr(ord(c) + 1)
        return Circuit(tuple([translateDict[cc] for cc in python_string]))

    def serialize(self, expand_subcircuits=False):
        """
        Serialize the parallel gate operations of this Circuit.

        Construct a new Circuit whereby all layers containing multiple gates are
        converted to separate single-gate layers, effectively putting each
        elementary gate operation into its own layer.  Ordering is dictated by
        the ordering of the compound layer labels.

        Parameters
        ----------
        expand_subcircuits : bool
            Whether subcircuits should be expanded before performing the serialization.
            If `False`, the circuit may contain :class:`CircuitLabel` layers.

        Returns
        -------
        Circuit
        """
        if expand_subcircuits:
            layertup = self.expand_subcircuits().layertup
        else:
            layertup = self.layertup

        serial_lbls = []
        for lbl in layertup:
            if isinstance(lbl, _CircuitLabel) and not expand_subcircuits:
                serial_lbls.append(lbl) # Extending the components will create additional layers
                                        # but we did not want to expand the subcircuit.

            elif len(lbl.components) == 0:  # special case of an empty-layer label,
                serial_lbls.append(lbl)  # which we serialize as an atomic object
            else:
                serial_lbls.extend(list(lbl.components) * lbl.reps)
        return Circuit._fastinit(tuple(serial_lbls), self._line_labels, editable=False, occurrence=self.occurrence)

    def parallelize(self, can_break_labels=True, adjacent_only=False):
        """
        Compress a circuit's gates by performing them in parallel.

        Construct a circuit with the same underlying labels as this one,
        but with as many gates performed in parallel as possible (with
        some restrictions - see the Parameters section below).  Generally,
        gates are moved as far left (toward the start) of the circuit as
        possible.

        Parameters
        ----------
        can_break_labels : bool, optional
            Whether compound (parallel-gate) labels in this Circuit can be
            separated during the parallelization process.  For example, if
            `can_break_labels=True` then `"Gx:0[Gy:0Gy:1]" => "[Gx:0Gy:1]Gy:0"`
            whereas if `can_break_labels=False` the result would remain
            `"Gx:0[Gy:0Gy:1]"` because `[Gy:0Gy:1]` cannot be separated.

        adjacent_only : bool, optional
            It `True`, then operation labels are only allowed to move into an
            adjacent label, that is, they cannot move "through" other
            operation labels.  For example, if `adjacent_only=True` then
            `"Gx:0Gy:0Gy:1" => "Gx:0[Gy:0Gy:1]"` whereas if
            `adjacent_only=False` the result would be `"[Gx:0Gy:1]Gy:0`.
            Setting this to `True` is sometimes useful if you want to
            parallelize a serial string in such a way that subsequently
            calling `.serialize()` will give you back the original string.

        Returns
        -------
        Circuit
        """
        parallel_lbls = []
        first_free = {'*': 0}
        for lbl in self.layertup:
            if can_break_labels:  # then process label components individually
                for c in lbl.components:
                    if c.sslbls is None:  # ~= acts on *all* sslbls
                        pos = max(list(first_free.values()))
                        #first position where all sslbls are free
                    else:
                        inds = [v for k, v in first_free.items() if k in c.sslbls]
                        pos = max(inds) if len(inds) > 0 else first_free['*']
                        #first position where all c.sslbls are free (uses special
                        # '*' "base" key if we haven't seen any of the sslbls yet)

                    if len(parallel_lbls) < pos + 1: parallel_lbls.append([])
                    assert(pos < len(parallel_lbls))
                    parallel_lbls[pos].append(c)  # add component in proper place

                    #update first_free
                    if adjacent_only:  # all labels/components following this one must at least be at 'pos'
                        for k in first_free: first_free[k] = pos
                    if c.sslbls is None:
                        for k in first_free: first_free[k] = pos + 1  # includes '*'
                    else:
                        for k in c.sslbls: first_free[k] = pos + 1

            else:  # can't break labels - treat as a whole
                if lbl.sslbls is None:  # ~= acts on *all* sslbls
                    pos = max(list(first_free.values()))
                    #first position where all sslbls are free
                else:
                    inds = [v for k, v in first_free.items() if k in lbl.sslbls]
                    pos = max(inds) if len(inds) > 0 else first_free['*']
                    #first position where all c.sslbls are free (uses special
                    # '*' "base" key if we haven't seen any of the sslbls yet)

                if len(parallel_lbls) < pos + 1: parallel_lbls.append([])
                assert(pos < len(parallel_lbls))
                for c in lbl.components:  # add *all* components of lbl in proper place
                    parallel_lbls[pos].append(c)

                #update first_free
                if adjacent_only:  # all labels/components following this one must at least be at 'pos'
                    for k in first_free: first_free[k] = pos
                if lbl.sslbls is None:
                    for k in first_free: first_free[k] = pos + 1  # includes '*'
                else:
                    for k in lbl.sslbls: first_free[k] = pos + 1

        # Convert elements of `parallel_lbls` into Labels (needed b/c we use _fastinit below)
        parallel_lbls = [_Label(lbl_list) if len(lbl_list) != 1 else lbl_list[0] for lbl_list in parallel_lbls]
        return Circuit._fastinit(tuple(parallel_lbls), self._line_labels, editable=False, occurrence=self._occurrence_id)

    def expand_subcircuits_inplace(self):
        """
        Expands all :class:`CircuitLabel` labels within this circuit.

        This operation is done in place and so can only be performed
        on an editable :class:`Circuit`.

        Returns
        -------
        None
        """
        assert(not self._static), "Cannot edit a read-only circuit!"

        #_subcircuits_to_expand returns list of tuples
        #with the circuits to expand. The first entry of each tuple
        #is the index of the layer, with the rest of the entries the
        #CircuitLabels to expand. And these indices are given in descending
        #order.
        subcircs_to_expand = self._subcircuits_to_expand()
        while subcircs_to_expand:
            for subcirc_tup in subcircs_to_expand:
                layer_idx = subcirc_tup[0]
                subcircs = subcirc_tup[1:]
                #want a different notion of depth than that of CircuitLabel, since that depth
                #is calculated recursively, and we're handling the recursion manually.
                length_components = [len(l.components)*l.reps for l in subcircs]
                layers_to_add = max(0, *[comp_len - 1 for comp_len in length_components])
                if layers_to_add:
                    self.insert_idling_layers_inplace(layer_idx + 1, layers_to_add)
                for depth, subc in zip(length_components, subcircs):
                    self.clear_labels(slice(layer_idx, layer_idx + depth), subc.sslbls)  # remove the CircuitLabel
                    self.set_labels(subc.components * subc.reps, slice(layer_idx, layer_idx + depth), subc.sslbls)  # dump in the contents
            #loop back through the circuit and see if we need to take another pass.
            subcircs_to_expand = self._subcircuits_to_expand()

    def _subcircuits_to_expand(self):
        #Return this as a list of sparse list of tuples, giving only the layers which
        #contain CircuitLabels to be expanded. The first entry of the tuple will be the
        #original layer index, and the will be ordered in descending value to perform
        #expansion in reverse.
        subckts_to_expand = []
        for i in reversed(range(len(self._labels))):
            subckts_to_expand_for_layer = [l for l in self._labels[i] if isinstance(l, _CircuitLabel)]
            if subckts_to_expand_for_layer:
                subckts_to_expand.append(tuple([i]+subckts_to_expand_for_layer))
        return subckts_to_expand

    def expand_subcircuits(self):
        """
        Returns a new circuit with :class:`CircuitLabel` labels expanded.

        Returns
        -------
        Circuit
        """
        cpy = self.copy(editable=True)
        cpy.expand_subcircuits_inplace()
        if self._static: cpy.done_editing()
        return cpy

    def factorize_repetitions_inplace(self):
        """
        Attempt to replace repeated sub-circuits with :class:`CircuitLabel` objects.

        More or less the reverse of :meth:`expand_subcircuits`, this method
        attempts to collapse repetitions of the same labels into single
        :class:`CircuitLabel` labels within this circuit.

        This operation is done in place and so can only be performed
        on an editable :class:`Circuit`.

        Returns
        -------
        None
        """
        assert(not self._static), "Cannot edit a read-only circuit!"
        nLayers = self.num_layers
        iLayersToRemove = []
        iStart = 0
        while iStart < nLayers - 1:
            iEnd = iStart + 1
            while iEnd < nLayers and self._labels[iStart] == self._labels[iEnd]:
                iEnd += 1
            nreps = iEnd - iStart
            if nreps <= 1:  # just move to next layer
                iStart += 1; continue  # nothing to do

            #Construct a sub-circuit label that repeats layer[iStart] nreps times
            # and stick it at layer iStart
            repCircuit = _CircuitLabel('', self._labels[iStart], None, nreps)
            self.clear_labels(iStart, None)  # remove existing labels (unnecessary?)
            self.set_labels(repCircuit, iStart, None)
            iLayersToRemove.extend(list(range(iStart + 1, iEnd)))
            iStart += nreps  # advance iStart to next unprocessed layer inde

        if len(iLayersToRemove) > 0:
            self.delete_layers(iLayersToRemove)

    def insert_layer(self, circuit_layer, j: int):
        """
        Inserts a single layer into a circuit, returning a copy.

        The input layer does not need to contain a gate that acts on
        every qubit, but it should not contain more than one gate on
        a qubit.

        Passing j=-1 does not append a layer; it inserts before the
        current layer at position -1, which means it inserts to the
        second-to-last position. Pass j=len(self) to append.

        Parameters
        ----------
        circuit_layer : Label
            The layer to insert.  A (possibly compound) Label object or
            something that can be converted into one, e.g.
            `(('Gx',0),('Gcnot',1,2))` or just `'Gx'`.

        j : int
            The layer index (depth) at which to insert the `circuit_layer`.

        Returns
        -------
        Circuit
        """
        cpy = self.copy(editable=True)
        cpy.insert_layer_inplace(circuit_layer, j)
        if self._static: cpy.done_editing()
        return cpy

    def insert_layer_inplace(self, circuit_layer, j: int):
        """
        Inserts a single layer into a circuit.

        The input layer does not need to contain a gate that acts on
        every qubit, but it should not contain more than one gate on
        a qubit.

        Passing j=-1 does not append a layer; it inserts before the
        current layer at position -1, which means it inserts to the
        second-to-last position. Pass j=len(self) to append.

        Parameters
        ----------
        circuit_layer : Label
            The layer to insert.  A (possibly compound) Label object or
            something that can be converted into one, e.g.
            `(('Gx',0),('Gcnot',1,2))` or just `'Gx'`.

        j : int
            The layer index (depth) at which to insert the `circuit_layer`.

        Returns
        -------
        None
        """
        assert(not self._static), "Cannot edit a read-only circuit!"
        if self._line_labels is None or self._line_labels == ():
            #Allow insertion of a layer into an empty circuit to update the circuit's line_labels
            layer_lbl = _Label(circuit_layer)
            self.line_labels = _coerce_line_labels(layer_lbl.sslbls) if (layer_lbl.sslbls is not None) else (POVM_TARGET_DEFER,)

        self.insert_labels_into_layers_inplace([circuit_layer], j)

    def insert_circuit(self, circuit: Circuit, j: int) -> Circuit:
        """
        Inserts a circuit into this circuit, returning a copy.

        The circuit to insert can be over more qubits than this circuit, as long
        as all qubits that are not part of this circuit are idling. In this
        case, the idling qubits are all discarded. The circuit to insert can
        also be on less qubits than this circuit: all other qubits are set to
        idling. So, the labels of the circuit to insert for all non-idling
        qubits must be a subset of the labels of this circuit.

        Parameters
        ----------
        circuit : Circuit
            The circuit to be inserted.

        j : int
            The layer index (depth) at which to insert the circuit.

        Returns
        -------
        Circuit
        """
        cpy = self.copy(editable=True)
        cpy.insert_circuit_inplace(circuit, j)
        if self._static: cpy.done_editing()
        return cpy

    def insert_circuit_inplace(self, circuit: Circuit, j: int):
        """
        Inserts a circuit into this circuit.

        The circuit to insert can be over more qubits than this circuit, as long
        as all qubits that are not part of this circuit are idling. In this
        case, the idling qubits are all discarded. The circuit to insert can
        also be on less qubits than this circuit: all other qubits are set to
        idling. So, the labels of the circuit to insert for all non-idling
        qubits must be a subset of the labels of this circuit.

        Parameters
        ----------
        circuit : Circuit
            The circuit to be inserted.

        j : int
            The layer index (depth) at which to insert the circuit.

        Returns
        -------
        None
        """
        assert(not self._static), "Cannot edit a read-only circuit!"
        if self._line_labels == (POVM_TARGET_DEFER,):
            self.insert_labels_into_layers_inplace(circuit.layertup, j)
            return
        lines_to_insert = []
        for line_lbl in circuit._line_labels:
            if line_lbl in self._line_labels:
                lines_to_insert.append(line_lbl)
            else:
                assert(circuit._is_line_idling(line_lbl)), \
                    "There are non-idling lines in the circuit to insert that are *not* lines in this circuit!"

        labels_to_insert = circuit.extract_labels(layers=None, lines=lines_to_insert)
        self.insert_labels_into_layers_inplace(labels_to_insert, j)

    def append_circuit(self, circuit: Circuit) -> Circuit:
        """
        Append a circuit to the end of this circuit, returning a copy.

        This circuit must satisfy the requirements of
        :meth:`insert_circuit()`. See that method for more details.

        Parameters
        ----------
        circuit : A Circuit object
            The circuit to be appended.

        Returns
        -------
        Circuit
        """
        return self.insert_circuit(circuit, self.num_layers)

    def append_circuit_inplace(self, circuit: Circuit):
        """
        Append a circuit to the end of this circuit.

        This circuit must satisfy the requirements of
        :meth:`insert_circuit()`. See that method for more details.

        Parameters
        ----------
        circuit : A Circuit object
            The circuit to be appended.

        Returns
        -------
        None
        """
        assert(not self._static), "Cannot edit a read-only circuit!"
        self.insert_circuit_inplace(circuit, self.num_layers)

    def prefix_circuit(self, circuit: Circuit) -> Circuit:
        """
        Prefix a circuit to the beginning of this circuit, returning a copy.

        This circuit must satisfy the requirements of the
        :meth:`insert_circuit()`. See that method for more details.

        Parameters
        ----------
        circuit : A Circuit object
            The circuit to be prefixed.

        Returns
        -------
        Circuit
        """
        return self.insert_circuit(circuit, 0)

    def prefix_circuit_inplace(self, circuit: Circuit):
        """
        Prefix a circuit to the beginning of this circuit.

        This circuit must satisfy the requirements of the
        :meth:`insert_circuit()`. See that method for more details.

        Parameters
        ----------
        circuit : A Circuit object
            The circuit to be prefixed.

        Returns
        -------
        None
        """
        assert(not self._static), "Cannot edit a read-only circuit!"
        self.insert_circuit_inplace(circuit, 0)

    def tensor_circuit_inplace(self, circuit: Circuit, line_order: Union[None, List[Union[str, int]], Tuple[Union[str, int], ...]]=None, idle_gate_name: Union[str, _Label]='Gi'):
        """
        The tensor product of this circuit and `circuit`.

        That is, it adds `circuit` to this circuit as new lines.  The line
        labels of `circuit` must be disjoint from the line labels of this
        circuit, as otherwise applying the circuits in parallel does not make
        sense.

        Parameters
        ----------
        circuit : A Circuit object
            The circuit to be tensored.

        line_order : List, optional
            A list of all the line labels specifying the order of the circuit in the updated
            circuit. If None, the lines of `circuit` are added below the lines of `self`.
            Note that, for many purposes, the ordering of lines of the circuit is irrelevant.

        Returns
        -------
        None
        """
        assert(not self._static), "Cannot edit a read-only circuit!"
        #assert(self.identity == circuit.identity), "The identity labels must be the same!"

        # Implicit (None) state-space labels are interpreted as acting on *all* of a circuit's
        # lines, so a gate with implicit sslbls cannot sit in a layer that the insertion below
        # writes to (the first circuit.num_layers layers): it would straddle the new lines.
        # Layers beyond the insertion region are unaffected (e.g. a trailing global idle).
        circ_nonempty: bool = circuit.num_layers > 0 and len(circuit._line_labels) > 0
        self_nonempty: bool = self.num_layers > 0 and len(self._line_labels) > 0
        expanded_self_has_implicit_sslbls = _sslbls_of_nested_lists_of_simple_labels(self._labels[:circuit.num_layers]) is None
        expanded_circ_has_implicit_sslbls = _sslbls_of_nested_lists_of_simple_labels(circuit._labels[:self.num_layers]) is None
        implicit_idle_layer = _Label(())
        implicit_sslbls_matter = False
        for i in range(min(len(self), len(circuit))):
            lbl = self[i]
            lbl2 = circuit[i]
            assert isinstance(lbl, _Label)
            assert isinstance(lbl2, _Label)
            # Only an actual *gate* with implicit (None) sslbls straddles the new lines.
            # An empty idle layer (Label(())) contains no gates and is always safe to tensor
            # (it just idles its own circuit's lines), so it must not trip this guard --
            # SimultaneousExperimentDesign pads shorter circuits with such trailing idle layers.
            lbl_implicit_gate = (lbl != implicit_idle_layer and lbl.sslbls is None)
            lbl2_implicit_gate = (lbl2 != implicit_idle_layer and lbl2.sslbls is None)
            if lbl_implicit_gate or lbl2_implicit_gate:
                implicit_sslbls_matter = True
                break

        if circ_nonempty and self_nonempty and (expanded_self_has_implicit_sslbls or expanded_circ_has_implicit_sslbls) and (implicit_sslbls_matter):
            raise ValueError("Cannot tensor: this circuit contains gates with implicit (None) state-space "
                             "labels in the layers being tensored, which are interpreted as acting on *all* "
                             "of the circuit's lines and so cannot coexist with the new lines being added.  "
                             "Give these gates explicit state-space labels (e.g. 'Gx:0' rather than 'Gx') "
                             "before tensoring.")

        #Construct new line labels (of final circuit)
        if self._line_labels == (POVM_TARGET_DEFER,):
            raise ValueError("The line labels of 'self', are underspecified and are currently the placeholder labels.")
        if circuit._line_labels == (POVM_TARGET_DEFER,):
            raise ValueError("The line labels of 'circuit', are underspecified and are currently the placeholder labels.")
        overlap = set(self._line_labels).intersection(circuit._line_labels)
        if len(overlap) > 0:
            raise ValueError(
                "The line labels of `circuit` and this Circuit must be distinct, but overlap = %s!" % str(overlap))

        all_line_labels = set(self._line_labels + circuit._line_labels)
        if line_order is not None:
            line_order_str = _coerce_line_labels(line_order)
            line_order_set = set(line_order_str)
            if len(line_order_set) != len(line_order_str):
                raise ValueError("`line_order` == %s cannot contain duplicates!" % str(line_order))

            missing = all_line_labels - line_order_set
            if len(missing) > 0:
                raise ValueError("`line_order` is missing %s." % str(missing))

            extra = line_order_set - all_line_labels
            if len(extra) > 0:
                raise ValueError("`line_order` had nonpresent line labels %s." % str(extra))

            new_line_labels = line_order_str
        else:
            new_line_labels = self._line_labels + circuit._line_labels

        #Add circuit's labels into this circuit.
        new_layers = []
        ind = 0
        common_len = min(len(self), len(circuit))
        while ind < common_len:
            lbl = self.layer_label(ind)
            other_lbl = circuit.layer_label(ind)

            # Convert to LabelTup-esque formats.
            if isinstance(lbl, _LabelStr):
                # These lbls have no qubits associated with them because of reasons.
                # So we will assume that each line in the circuit of each has that gate applied.
                lbl = _Label(lbl.name, self.line_labels)
            if isinstance(other_lbl, _LabelStr):
                other_lbl = _Label(other_lbl.name, circuit.line_labels)

            new_layers.append(lbl.concat(other_lbl))
            ind += 1

        # One circuit may be longer than the other; walk the remaining layers of
        # whichever one is longer. If such a layer has *explicit* sslbls we must
        # also list the other (shorter, now-exhausted) circuit's lines as idling
        # explicitly, via `idle_gate_name` -- otherwise those lines would be missing
        # from the layer entirely. If the layer's sslbls are implicit (None, meaning
        # it already applies contextually to *all* lines) it needs no change: it will
        # automatically extend to cover the newly-added lines once merged.
        if len(self) != common_len or len(circuit) != common_len:
            long_circuit, short_line_labels = (
                (circuit, self._line_labels) if len(circuit) > common_len else (self, circuit._line_labels)
            )
            while ind < len(long_circuit):
                lbl = long_circuit.layer_label(ind)
                if lbl.sslbls is not None:
                    idle_lbls = [_Label(idle_gate_name, line) for line in short_line_labels]
                    for idle_lbl in idle_lbls:
                        lbl = lbl.concat(idle_lbl)
                new_layers.append(lbl)
                ind += 1

        self._labels = new_layers
        self._line_labels = new_line_labels  # essentially just reorders labels if needed

    def tensor_circuit(self, circuit: Circuit, line_order: Union[None, List[Union[str, int]], Tuple[Union[str, int], ...]]=None, idle_gate_name: Union[str, _Label]='Gi') -> Circuit:
        """
        The tensor product of this circuit and `circuit`, returning a copy.

        That is, it adds `circuit` to this circuit as new lines.  The line
        labels of `circuit` must be disjoint from the line labels of this
        circuit, as otherwise applying the circuits in parallel does not make
        sense.

        Parameters
        ----------
        circuit : A Circuit object
            The circuit to be tensored.

        line_order : List, optional
            A list of all the line labels specifying the order of the circuit in the updated
            circuit. If None, the lines of `circuit` are added below the lines of this circuit.
            Note that, for many purposes, the ordering of lines of the circuit is irrelevant.

        Returns
        -------
        Circuit
        """

        cpy = self.copy(editable=True)
        cpy.tensor_circuit_inplace(circuit, line_order, idle_gate_name)
        if self._static: cpy.done_editing()
        return cpy

    def _cache_tensor_lanes(self, sub_circuit_list: list[Circuit],
                             lane_to_qubits: dict[int, tuple[int, ...]]) -> Circuit:
        """
        Store the tensor lanes in the circuit if appropriate.
        Note that this should only be called in the case that `sub_circuit_list`
        when tensored is equivalent to the current circuit.

        This cache is only ever written to (or read from, see
        `split_circuits_into_lanes.split_into_tensor_lanes`) when the circuit is
        static (read-only). Editable circuits can be mutated in-place (e.g.
        via `__setitem__`, `replace_gatename_inplace`, `tensor_circuit_inplace`,
        etc.) without going through `done_editing()` or
        `map_state_space_labels_inplace` -- the only two places that invalidate
        this cache -- so trusting/populating a cache on an editable circuit
        could silently return stale results after such a mutation. Restricting
        the cache to static circuits is safe because a static circuit's
        `_labels`/`_line_labels` cannot be changed in place (every in-place
        mutator asserts `not self._static` before touching them).
        """
        if not self._static or len(self) == 0:
            return self

        # `saved_auxinfo["lanes"]` is populated lazily: if it hasn't been
        # computed yet the key may simply be absent (or map to an empty/
        # trivial single-lane dict), either of which we treat the same way as
        # "not yet split into lanes".
        current_lanes = self.saved_auxinfo.get("lanes")
        if current_lanes is None or len(current_lanes) <= 1:
            # We will update this because it is now believed that
            # we are able to conduct the operation in cross talk free lanes.
            qubits_used = set().union(*lane_to_qubits.values())

            if len(qubits_used) != self.num_lines:
                # Do not update.
                return self

            self.saved_auxinfo["lanes"] = {
                tuple(sorted(qubit_labels)): sub_circuit_list[i]
                for i, qubit_labels in lane_to_qubits.items()
            }

        return self

    def replace_layer_with_circuit_inplace(self, circuit: Circuit, j):
        """
        Replaces the `j`-th layer of this circuit with `circuit`.

        Parameters
        ----------
        circuit : Circuit
            The circuit to insert

        j : int
            The layer index to replace.

        Returns
        -------
        None
        """
        assert(not self._static), "Cannot edit a read-only circuit!"
        del self[j]
        self.insert_labels_into_layers_inplace(circuit, j)

    def replace_layer_with_circuit(self, circuit: Circuit, j) -> Circuit:
        """
        Replaces the `j`-th layer of this circuit with `circuit`,
        returning a copy.

        Parameters
        ----------
        circuit : Circuit
            The circuit to insert

        j : int
            The layer index to replace.

        Returns
        -------
        Circuit
        """
        cpy = self.copy(editable=True)
        cpy.replace_layer_with_circuit_inplace(circuit, j)
        if self._static: cpy.done_editing()
        return cpy

    def replace_gatename_inplace(self, old_gatename: str, new_gatename: str):
        """
        Changes the *name* of a gate throughout this Circuit.

        Note that the name is only a part of the label identifying each
        gate, and doesn't include the lines (qubits) a gate acts upon.  For
        example, the "Gx:0" and "Gx:1" labels both have the same name but
        act on different qubits.

        Parameters
        ----------
        old_gatename : str
            The gate name to replace.

        new_gatename : str
            The name to replace `old_gatename` with.

        Returns
        -------
        None
        """
        assert(not self._static), "Cannot edit a read-only circuit!"
        if not isinstance(old_gatename, str):
            _warnings.warn(f'Casting `old_gatename` of type {type(old_gatename)} to the string "{str(old_gatename)}".')
            old_gatename = str(old_gatename)
        if not isinstance(new_gatename, str):
            _warnings.warn(f'Casting `new_gatename` of type {type(new_gatename)} to the string "{str(new_gatename)}".')
            new_gatename = str(new_gatename)
        
        if ':' in old_gatename or ':' in new_gatename:
            msg = \
            """
            Gate names cannot include the character ":"! Note
            that the name of a gate like "Gx:1" is just "Gx".
            """
            raise ValueError(msg)
        
        default_sslbls = self.line_labels if len(old_gatename) == 0 else tuple()

        def replace(obj):  # obj can be a Label, a str, or a sequence thereof.
            if isinstance(obj, _Label):
                newobj = obj.replace_name(old_gatename, new_gatename)
            elif obj == old_gatename:
                # we can infer that isinstance(obj, str) == True.
                newobj = _Label(new_gatename, state_space_labels=default_sslbls)
            else:
                newobj = [replace(sub) for sub in obj]
            return newobj

        newlabels = [replace(layer) for layer in self._labels]
        self._labels = newlabels
        return

    def replace_gatename(self, old_gatename: str, new_gatename: str) -> Circuit:
        """
        Returns a copy of this Circuit except that `old_gatename` is changed to `new_gatename`.

        Note that the "name" is only a part of the "label" identifying each
        gate, and doesn't include the lines (qubits) a gate acts upon.  For
        example, the "Gx:0" and "Gx:1" labels both have the same name but
        act on different qubits.

        Parameters
        ----------
        old_gatename : str
            The gate name to replace.

        new_gatename : str
            The name to replace `old_gatename` with.

        Returns
        -------
        Circuit
        """
        if not self._static:
            #Could to this in both cases, but is slow for large static circuits
            cpy = self.copy(editable=True)
            cpy.replace_gatename_inplace(old_gatename, new_gatename)
            if self._static: cpy.done_editing()
            return cpy
        else:  # static case: so self._labels is a tuple of Labels
            return Circuit([lbl.replace_name(old_gatename, new_gatename)
                            for lbl in self._labels], self._line_labels, occurrence=self._occurrence_id)

    def replace_gatename_with_idle_inplace(self, gatename: str):
        """
        Treats a given gatename as an idle gate throughout this Circuit.

        This effectively removes this gate name from the circuit, and replaces
        a layer containing only this gate name with an idle layer.

        Parameters
        ----------
        gatename : str
            The gate name to replace.

        Returns
        -------
        None
        """
        assert(not self._static), "Cannot edit a read-only circuit!"

        def replace(obj):  # obj is either a simple label or a list
            ret = []
            for sub in obj:
                if isinstance(sub, _Label):
                    if sub.name == gatename: continue
                    ret.append(sub)
                else:
                    ret.append(replace(sub))
            return ret

        self._labels = replace(self._labels)

    def replace_gatename_with_idle(self, gatename: str) -> Circuit:
        """
        Returns a copy of this Circuit with a given gatename treated as an idle gate.

        This effectively removes this gate name from the circuit, and replaces
        a layer containing only this gate name with an idle layer.

        Parameters
        ----------
        gatename : str
            The gate name to replace.

        Returns
        -------
        Circuit
        """
        # Slow for large static circuits - maybe make a faster case?
        cpy = self.copy(editable=True)
        cpy.replace_gatename_with_idle_inplace(gatename)
        if self._static: cpy.done_editing()
        return cpy

    def replace_layer(self, old_layer, new_layer) -> Circuit:
        """
        Returns a copy of this Circuit except that `old_layer` is changed to `new_layer`.

        Parameters
        ----------
        old_layer : str or Label
            The layer to find.

        new_layer : str or Label
            The layer to replace found layers with.

        Returns
        -------
        Circuit
        """
        old_layer = _Label(old_layer)
        new_layer = _Label(new_layer)
        if not self._static:
            #Could to this in both cases, but is slow for large static circuits
            cpy = self.copy(editable=False)  # convert our layers to Labels
            return Circuit._fastinit(tuple([new_layer if lbl == old_layer else lbl
                                            for lbl in cpy._labels]), self._line_labels, editable=False,
                                     occurrence=self._occurrence_id,
                                     compilable_layer_indices_tup=self._compilable_layer_indices_tup)
        else:  # static case: so self._labels is a tuple of Labels
            return Circuit(tuple([new_layer if lbl == old_layer else lbl
                                  for lbl in self._labels]), self._line_labels, editable=False,
                           occurrence=self._occurrence_id,
                           compilable_layer_indices=self._compilable_layer_indices_tup)

    def replace_layers_with_aliases(self, alias_dict: dict[_Label, Circuit]) -> Circuit:
        """
        Performs a find and replace using layer aliases.

        Returns a copy of this Circuit except that it's layers that match
        keys of `alias_dict` are replaced with the corresponding values.

        Parameters
        ----------
        alias_dict : dict
            A dictionary whose keys are layer Labels (or equivalent tuples or
            strings), and whose values are Circuits.

        Returns
        -------
        Circuit
        """
        static_self = self if self._static else self.copy(editable=False)  # convert our layers to Labels
        if not alias_dict: return static_self
        assert(all([c._static for c in alias_dict.values()])), "Alias dict values must be *static* circuits!"
        layers = static_self._labels  # a *tuple*
        for label, c in alias_dict.items():
            while label in layers:
                i = layers.index(label)
                layers = layers[:i] + c._labels + layers[i + 1:]
        return Circuit._fastinit(layers, self._line_labels, editable=False, occurrence=self._occurrence_id)

    def change_gate_library(self, compilation, allowed_filter=None, allow_unchanged_gates=False, depth_compression=True,
                            one_q_gate_relations=None):
        """
        Re-express a circuit over a different model.

        Parameters
        ----------
        compilation : dict or CompilationLibrary.
            If a dictionary, the keys are some or all of the gates that appear in the circuit, and the values are
            replacement circuits that are normally compilations for each of these gates (if they are not, the action
            of the circuit will be changed). The circuits need not be on all of the qubits, and need only satisfy
            the requirements of the `insert_circuit` method. There must be a key for every gate except the self.identity
            gate, unless `allow_unchanged_gates` is False. In that case, gate that aren't a key in this dictionary are
            left unchanged.

            If a CompilationLibrary, this will be queried via the retrieve_compilation_of() method to find compilations
            for all of the gates in the circuit. So this CompilationLibrary must contain or be able to auto-generate
            compilations for the requested gates, except when `allow_unchanged_gates` is True. In that case, gates
            that a compilation is not returned for are left unchanged.

        allowed_filter : dict or set, optional
            Specifies which gates are allowed to be used when generating compilations from `compilation`. Can only be
            not None if `compilation` is a CompilationLibrary. If a `dict`, keys must be gate names (like `"Gcnot"`) and
            values :class:`QubitGraph` objects indicating where that gate (if it's present in the library) may be used.
            If a `set`, then it specifies a set of qubits and any gate in the current library that is confined within
            that set is allowed. If None, then all gates within the library are allowed.

        allow_unchanged_gates : bool, optional
            Whether to allow some gates to remain unchanged, and therefore to be absent from `compilation`.  When
            `True` such gates are left alone; when `False` an error is raised if any such gates are encountered.

        depth_compression : bool, optional
            Whether to perform depth compression after changing the gate library. If one_q_gate_relations is None this
            will only remove idle layers and compress the circuit by moving everything as far forward as is possible
            without knowledge of the action of any gates other than self.identity. See the `depth_compression` method
            for more details. Under most circumstances this should be true; if it is False changing gate library will
            often result in a massive increase in circuit depth.

        one_q_gate_relations : dict, optional
            Gate relations for the one-qubit gates in the new gate library, that are used in the depth compression, to
            cancel / combine gates. E.g., one key-value pair might be ('Gh','Gh') : 'I', to signify that two Hadamards c
            ompose to the idle gate 'Gi'. See the depth_compression() method for more details.

        Returns
        -------
        None
        """
        assert(not self._static), "Cannot edit a read-only circuit!"

        from pygsti.processors import CompilationRules as _CompilationRules
        from pygsti.processors import CliffordCompilationRules as _CliffordCompilationRules
        if isinstance(compilation, _CliffordCompilationRules):
            # The function we query to find compilations
            def _get_compilation(gate):
                # Use try, because it will fail if it cannot construct a compilation, and this is fine under some
                # circumstances
                try:
                    circuit = compilation.retrieve_compilation_of(gate, allowed_filter=allowed_filter, verbosity=0)
                    return circuit
                except:
                    return None

        elif isinstance(compilation, _CompilationRules):
            assert(allowed_filter is None), \
                "`allowed_filter` can only been not None if the compilation is a CliffordCompilationRules object!"

            def _get_compilation(gate):
                return compilation.retrieve_compilation_of(gate)

        else:  # Otherwise, we assume it's a dict.
            assert(allowed_filter is None), \
                "`allowed_filter` can only been not None if the compilation is a CliffordCompilationRules object!"

            def _get_compilation(gate):
                return compilation.get(gate, None)

        for ilayer in range(self.num_layers - 1, -1, -1):
            if len(self._layer_components(ilayer)):
                icomps_to_remove = []
                for icomp, l in enumerate(self._layer_components(ilayer)):  # loop over labels in this layer
                    replacement_circuit = _get_compilation(l)
                    if replacement_circuit is not None:
                        # Replace the gate with a circuit: remove the gate and add insert
                        # the replacement circuit as the following layers.
                        icomps_to_remove.append(icomp)
                        self.insert_labels_into_layers_inplace(replacement_circuit, ilayer + 1)
                    else:
                        # We never consider not having a compilation for the identity to be a failure.
                        if not allow_unchanged_gates:
                            raise ValueError(
                                "`compilation` does not contain, or cannot generate a compilation for {}!".format(l))

                for icomp in reversed(icomps_to_remove):
                    self._remove_layer_component(ilayer, icomp)
            else:
                # Also allow replacement of empty layers
                replacement_circuit = _get_compilation(_Label(()))
                if replacement_circuit is not None:
                    # This is not a layer insertion, we want to overwrite the empty layer
                    self.replace_layer_with_circuit_inplace(replacement_circuit, ilayer)

        # If specified, perform the depth compression.
        # It is better to do this *after* the identity name has been changed.
        if depth_compression:
            self.compress_depth_inplace(one_q_gate_relations=one_q_gate_relations, verbosity=0)

    def map_names_inplace(self, mapper):
        """
        The names of all of the simple labels are updated in-place according to the mapping function `mapper`.

        Parameters
        ----------
        mapper : dict or function
            A dictionary whose keys are the existing gate name values
            and whose values are the new names (strings) or a function
            which takes a single (existing name) argument and returns a new name.

        Returns
        -------
        None
        """
        assert(not self._static), "Cannot edit a read-only circuit!"

        # If the mapper is a dict, turn it into a function
        def mapper_func(gatename): return mapper.get(gatename, None) \
            if isinstance(mapper, dict) else mapper(gatename)

        def map_names(obj):  # obj is either a simple label or a list
            if isinstance(obj, _CircuitLabel):
                # CircuitLabel.IS_SIMPLE is True, but rebuilding it through the
                # simple-label branch below would silently discard its subcircuit.
                # Map only the label's own (box) name; the component labels inside
                # the subcircuit are not renamed (matching the dict-mapper behavior
                # of leaving non-matching CircuitLabels untouched).
                new_name = mapper_func(obj.name)
                newobj = _CircuitLabel(new_name, obj.components, obj.sslbls, obj.reps, obj.time) \
                    if (new_name is not None and new_name != obj.name) else obj
            elif isinstance(obj, _Label):
                if obj.IS_SIMPLE:  # *simple* label
                    new_name = mapper_func(obj.name)
                    newobj = _Label(new_name, obj.sslbls) \
                        if (new_name is not None) else obj
                else:  # compound label
                    newobj = _Label([map_names(comp) for comp in obj.components])
            else:
                newobj = [map_names(sub) for sub in obj]
            return newobj
        self._labels = map_names(self._labels)

    def map_state_space_labels_inplace(self, mapper):
        """
        The labels of all of the lines (wires/qubits) are updated according to the mapping function `mapper`.

        Parameters
        ----------
        mapper : dict or function
            A dictionary whose keys are the existing self.line_labels values
            and whose value are the new labels, or a function which takes a
            single (existing line-label) argument and returns a new line-label.

        Returns
        -------
        None
        """
        assert(not self._static), "Cannot edit a read-only circuit!"

        # If the mapper is a dict, turn it into a function supporting both int and str keys;
        # callables always receive string labels matching Circuit.line_labels.
        def mapper_func(line_label):
            if str(line_label) == POVM_TARGET_DEFER:
                return POVM_TARGET_DEFER
            if isinstance(mapper, dict):
                if line_label in mapper:
                    return mapper[line_label]
                s = str(line_label)
                if s in mapper:
                    return mapper[s]
                if s.isdigit() and int(s) in mapper:
                    return mapper[int(s)]
                raise KeyError(line_label)
            return mapper(str(line_label))

        if self._line_labels == (POVM_TARGET_DEFER,):
            self._line_labels = (POVM_TARGET_DEFER,)
        else:
            self._line_labels = _coerce_line_labels(mapper_func(l) for l in self._line_labels)

        def map_sslbls(obj):  # obj is either a simple label or a list
            if isinstance(obj, _CircuitLabel):
                newobj = obj.map_state_space_labels(mapper_func)
            elif isinstance(obj, _Label):
                new_sslbls = [mapper_func(l) for l in obj.sslbls] \
                    if (obj.sslbls is not None) else None
                newobj = _Label(obj.name, new_sslbls)
            else:
                newobj = [map_sslbls(sub) for sub in obj]
            return newobj
        self._labels = map_sslbls(self._labels)
        self.saved_auxinfo['lanes'] = {}

    def map_state_space_labels(self, mapper) -> Circuit:
        """
        Creates a new Circuit whose line labels are updated according to the mapping function `mapper`.

        Parameters
        ----------
        mapper : dict or function
            A dictionary whose keys are the existing self.line_labels values
            and whose value are the new labels, or a function which takes a
            single (existing line-label) argument and returns a new line-label.

        Returns
        -------
        Circuit
        """
        def mapper_func(line_label):
            if str(line_label) == POVM_TARGET_DEFER:
                return POVM_TARGET_DEFER
            if isinstance(mapper, dict):
                if line_label in mapper:
                    return mapper[line_label]
                s = str(line_label)
                if s in mapper:
                    return mapper[s]
                if s.isdigit() and int(s) in mapper:
                    return mapper[int(s)]
                raise KeyError(line_label)
            return mapper(str(line_label))
        if self._line_labels == (POVM_TARGET_DEFER,):
            mapped_line_labels = (POVM_TARGET_DEFER,)
        else:
            mapped_line_labels = _coerce_line_labels(map(mapper_func, self._line_labels))
        return Circuit([l.map_state_space_labels(mapper_func) for l in self.layertup],
                       mapped_line_labels, None, not self._static, occurrence=self._occurrence_id)

    def reorder_lines_inplace(self, order: Sequence[_Label]):
        """
        Reorders the lines (wires/qubits) of the circuit.

        Note that the ordering of the lines is unimportant for most purposes.

        Parameters
        ----------
        order : list
            A list containing all of the circuit line labels (self.line_labels) in the
            order that the should be converted to.

        Returns
        -------
        None
        """
        assert(not self._static), "Cannot edit a read-only circuit!"
        order_str = _coerce_line_labels(order)
        assert(set(order_str) == set(self._line_labels)), "The line labels must be the same!"
        self._line_labels = order_str

    def reorder_lines(self, order: Sequence[_Label]) -> Circuit:
        """
        Reorders the lines (wires/qubits) of the circuit, returning a copy.

        Note that the ordering of the lines is unimportant for most purposes.

        Parameters
        ----------
        order : list
            A list containing all of the circuit line labels (self.line_labels) in the
            order that the should be converted to.

        Returns
        -------
        Circuit
        """
        cpy = self.copy(editable=True)
        cpy.reorder_lines_inplace(order)
        if self._static: cpy.done_editing()
        return cpy

    def _is_line_idling(self, line_label, idle_layer_labels=None):
        """
        Whether the line in question is idling in *every* circuit layer.

        Parameters
        ----------
        line_label : str or int
            The label of the line (i.e., "wire" or qubit).

        idle_layer_labels : iterable, optional
            A list or tuple of layer-labels that should be treated
            as idle operations, so their presence will not disqualify
            a line from being "idle".  E.g. `["Gi"]` will cause `"Gi"`
            layers to be considered idle layers.

        Returns
        -------
        bool
            True if the line is idling. False otherwise.
        """
        if self._line_labels == (POVM_TARGET_DEFER,):
            return False
        if self._static:
            layers = [x for x in self._labels if x not in idle_layer_labels] if idle_layer_labels else self._labels
            all_sslbls = None if any([layer.sslbls is None for layer in layers]) \
                else set([str(sslbl) for layer in layers for sslbl in layer.sslbls])
        else:
            raw_sslbls = _sslbls_of_nested_lists_of_simple_labels(self._labels, idle_layer_labels)  # None or a set
            all_sslbls = None if raw_sslbls is None else {str(sslbl) for sslbl in raw_sslbls}

        if all_sslbls is None:
            return False  # no lines are idling
        return bool(str(line_label) not in all_sslbls)

    def idling_lines(self, idle_layer_labels=None):
        """
        Returns the line labels corresponding to idling lines.

        Parameters
        ----------
        idle_layer_labels : iterable, optional
            A list or tuple of layer-labels that should be treated
            as idle operations, so their presence will not disqualify
            a line from being "idle".  E.g. `["Gi"]` will cause `"Gi"`
            layers to be considered idle layers.

        Returns
        -------
        tuple
        """
        if self._line_labels == (POVM_TARGET_DEFER,):
            return ()
        if self._static:
            layers = [x for x in self._labels if x not in idle_layer_labels] if idle_layer_labels else self._labels
            all_sslbls = None if any([layer.sslbls is None for layer in layers]) \
                else set([str(sslbl) for layer in layers for sslbl in layer.sslbls])
        else:
            raw_sslbls = _sslbls_of_nested_lists_of_simple_labels(self._labels, idle_layer_labels)  # None or a set
            all_sslbls = None if raw_sslbls is None else {str(sslbl) for sslbl in raw_sslbls}

        if all_sslbls is None:
            return ()
        else:
            return tuple([x for x in self._line_labels
                          if x not in all_sslbls])  # preserve order

    def delete_idling_lines_inplace(self, idle_layer_labels: Optional[Sequence[_Label]]=None):
        """
        Removes from this circuit all lines that are idling at every layer.

        Parameters
        ----------
        idle_layer_labels : iterable, optional
            A list or tuple of layer-labels that should be treated
            as idle operations, so their presence will not disqualify
            a line from being "idle".  E.g. `["Gi"]` will cause `"Gi"`
            layers to be considered idle layers.

        Returns
        -------
        None
        """
        assert(not self._static),"Cannot edit a read-only circuit!"
        if self._line_labels == (POVM_TARGET_DEFER,):
            return  # deferred-register circuit has no explicit idling lines to delete

        if idle_layer_labels:
            assert(all([_Label(x).sslbls is None for x in idle_layer_labels])), "Idle layer labels must be *global*"

        raw_sslbls = _sslbls_of_nested_lists_of_simple_labels(self._labels, idle_layer_labels)  # None or a set

        if raw_sslbls is None:
            return  # no lines are idling

        all_sslbls = {str(sslbl) for sslbl in raw_sslbls}

        #All we need to do is update line_labels since there aren't any labels
        # to remove in self._labels (as all the lines are idling)
        self._line_labels = tuple([x for x in self._line_labels
                                   if x in all_sslbls])  # preserve order

    def delete_idling_lines(self, idle_layer_labels: Optional[Sequence[_Label]]=None) -> Circuit:
        """
        Removes from this circuit all lines that are idling at every layer,
        returning a copy.

        Parameters
        ----------
        idle_layer_labels : iterable, optional
            A list or tuple of layer-labels that should be treated
            as idle operations, so their presence will not disqualify
            a line from being "idle".  E.g. `["Gi"]` will cause `"Gi"`
            layers to be considered idle layers.

        Returns
        -------
        Circuit
        """
        cpy = self.copy(editable=True)
        cpy.delete_idling_lines_inplace(idle_layer_labels)
        if self._static: cpy.done_editing()
        return cpy

    def replace_with_idling_line_inplace(self, line_label: Union[int, str], clear_straddlers=True):
        """
        Converts the specified line to an idling line, by removing all its gates.

        If there are any multi-qubit gates acting on this line,
        this function will raise an error when `clear_straddlers=False`.

        Parameters
        ----------
        line_label : str or int
            The label of the line to convert to an idling line.

        clear_straddlers : bool, optional
            Whether or not gates which straddle the `line_label` should also
            be cleared.  If `False` and straddling gates exist, an error
            will be raised.

        Returns
        -------
        None
        """
        assert(not self._static), "Cannot edit a read-only circuit!"
        self.clear_labels(lines=line_label, clear_straddlers=clear_straddlers)

    def reverse_inplace(self):
        """
        Reverses the order of the circuit.

        Returns
        -------
        None
        """
        assert(not self._static), "Cannot edit a read-only circuit!"
        self._labels = list(reversed(self._labels))  # reverses the layer order
        #FUTURE: would need to reverse_inplace each layer too, if layer can have *sublayers*

        if self._compilable_layer_indices_tup:
            depth = len(self._labels)
            self._compilable_layer_indices_tup = \
                tuple([(depth - 1 - i) for i in self._compilable_layer_indices_tup])

    def _combine_one_q_gates_inplace(self, one_q_gate_relations: dict[Tuple[str,str], str]):
        """
        Compresses sequences of 1-qubit gates in the circuit, using the provided gate relations.

        One of the steps of the depth_compression() method, and in most cases that method will
        be more useful.

        Parameters
        ----------
        one_q_gate_relations : dict
            Keys that are pairs of strings, corresponding to 1-qubit gate names, with values that are
            a single string, also corresponding to a 1-qubit gate name. Whenever a 1-qubit gate with
            name `name1` is followed in the circuit by a 1-qubit gate with `name2` then, if
            one_q_gate_relations[name1,name2] = name3, name1 -> name3 and name2 -> self.identity, the
            identity name in the circuit. Moreover, this is still implemented when there are self.identity
            gates between these 1-qubit gates, and it is implemented iteratively in the sense that if there
            is a sequence of 1-qubit gates with names `name1, name2, name3, ...` and there are relations
            for all of `(name1,name2) -> name12`, `(name12,name3) -> name123` etc then the entire sequence of
            1-qubit gates will be compressed into a single possibly non-idle 1-qubit gate followed by
            idle gates in place of the previous 1-qubit gates.  Note that `None` can be used as `name3`
            to signify that the result is the identity (no gate labels).

            If a QubitProcessorSpec object has been created for the gates/device in question, the
            QubitProcessorSpec.oneQgate_relations is the appropriate (and auto-generated) `one_q_gate_relations`.

            Note that this function will not compress sequences of 1-qubit gates that cannot be compressed by
            independently inspecting sequential non-idle pairs (as would be the case with, for example,
            Gxpi Gzpi Gxpi Gzpi, if the relation did not know that (Gxpi,Gzpi) -> Gypi, even though the sequence
            is the identity).

        Returns
        -------
        bool
            False if the circuit is unchanged, and True otherwise.
        """
        assert(not self._static), "Cannot edit a read-only circuit!"

        # A flag that is turned to True if any non-trivial re-arranging is implemented by this method.
        compression_implemented = False

        # A flag telling us when to stop iterating
        productive = True

        while productive:  # keep iterating
            productive = False
            # Loop through all the qubits, to try and compress sequences of 1-qubit gates on the qubit in question.
            for ilayer in range(0, len(self._labels) - 1):
                layerA_comps = self._layer_components(ilayer)
                layerB_comps = self._layer_components(ilayer + 1)
                applies = []
                for a, lblA in enumerate(layerA_comps):
                    if not isinstance(lblA, _Label) or (lblA.sslbls is None) \
                       or (len(lblA.sslbls) != 1): continue  # only care about 1-qubit simple labels within a layer
                    #FUTURE: could relax the != 1 condition?

                    for b, lblB in enumerate(layerB_comps):
                        if isinstance(lblB, _Label) and lblB.sslbls == lblA.sslbls:
                            #queue an apply rule if one exists
                            if (lblA.name, lblB.name) in one_q_gate_relations:
                                new_Aname = one_q_gate_relations[lblA.name, lblB.name]
                                applies.append((a, b, new_Aname, lblA.sslbls))
                                break

                layerA_sslbls = _sslbls_of_nested_lists_of_simple_labels(self._labels[ilayer])
                for b, lblB in enumerate(layerB_comps):
                    if isinstance(lblB, _Label):
                        #see if layerA happens to *not* have anything on lblB.sslbls:
                        if layerA_sslbls is None or \
                           (lblB.sslbls is not None and len(set(lblB.sslbls).intersection(layerA_sslbls)) == 0):
                            applies.append((-1, b, lblB.name, lblB.sslbls))  # shift label over
                            break

                if len(applies) > 0:
                    # Record that a compression has been implemented : the circuit has been changed.
                    compression_implemented = productive = True

                #execute queued applies (outside of above loops)
                sorted_applies = sorted(applies, key=lambda x: -x[1])  # sort in order of descending 'b' for removes
                ilayer_inds_to_remove = []
                for a, b, new_Aname, sslbls in sorted_applies:
                    if a == -1:  # Note: new_Aname cannot be None here
                        self._append_layer_component(ilayer, _Label(new_Aname, sslbls))
                    elif new_Aname is None:
                        ilayer_inds_to_remove.append(a)  # remove layer component - but wait to do so in order
                    else:
                        self._replace_layer_component(ilayer, a, _Label(new_Aname, sslbls))
                    self._remove_layer_component(ilayer + 1, b)

                for a in sorted(ilayer_inds_to_remove, reverse=True):
                    self._remove_layer_component(ilayer, a)

        # returns the flag that tells us whether the algorithm achieved anything.
        return compression_implemented

    def _shift_gates_forward_inplace(self):
        """
        Shift all gates forward (left) as far as is possible.

        This operation is performed without any knowledge of what any of the
        gates are.  One of the steps of :meth:`depth_compression()`.

        Returns
        -------
        bool
            False if the circuit is unchanged, and True otherwise.
        """
        assert(not self._static), "Cannot edit a read-only circuit!"
        # Keeps track of whether any changes have been made to the circuit.
        compression_implemented = False

        used_lines = {}
        for icurlayer in range(len(self._labels)):
            #Slide labels in current layer to left ("forward")
            icomps_to_remove = []; used_lines[icurlayer] = set()
            for icomp, lbl in enumerate(self._layer_components(icurlayer)):
                #see if we can move this label forward
                sslbls = _sslbls_of_nested_lists_of_simple_labels(lbl)
                if sslbls is None: sslbls = self._line_labels

                dest_layer = icurlayer
                while dest_layer > 0 and len(used_lines[dest_layer - 1].intersection(sslbls)) == 0:
                    dest_layer -= 1
                if dest_layer < icurlayer:
                    icomps_to_remove.append(icomp)  # remove this label from current layer
                    self._append_layer_component(dest_layer, lbl)  # add it to the destination layer
                    used_lines[dest_layer].update(sslbls)  # update used_lines at dest layer
                else:
                    #can't move this label forward - update used_lines of current layer
                    used_lines[icurlayer].update(sslbls)  # update used_lines at dest layer

            #Remove components in current layer which were pushed forward
            for icomp in reversed(icomps_to_remove):
                self._remove_layer_component(icurlayer, icomp)

            if len(icomps_to_remove) > 0:  # keep track of whether we did anything
                compression_implemented = True

        # Only return the bool if requested
        return compression_implemented

    def delete_idle_layers_inplace(self):
        """
        Deletes all layers in this circuit that contain no gate operations.

        One of the steps of the `depth_compression()` method.

        Returns
        -------
        bool
            False if the circuit is unchanged, and True otherwise.
        """
        assert(not self._static), "Cannot edit a read-only circuit!"

        inds_to_remove = []
        for ilayer, layer_labels in enumerate(self._labels):
            if layer_labels == []:
                inds_to_remove.append(ilayer)
        self.delete_layers(inds_to_remove)
        return bool(len(inds_to_remove) > 0)  # whether compression was implemented

    def compress_depth_inplace(self, one_q_gate_relations=None, verbosity=0):
        """
        Compresses the depth of this circuit using very simple re-write rules.

        1. If `one_q_gate_relations` is provided, all sequences of 1-qubit gates
           in the  circuit are compressed as far as is possible using only the
           pair-wise combination rules provided by this dict (see below).
        2. All gates are shifted forwarded as far as is possible without any
           knowledge of what any of the gates are.
        3. All idle-only layers are deleted.

        Parameters
        ----------
        one_q_gate_relations : dict
            Keys that are pairs of strings, corresponding to 1-qubit gate names, with values that are
            a single string, also corresponding to a 1-qubit gate name. Whenever a 1-qubit gate with
            name `name1` is followed in the circuit by a 1-qubit gate with `name2` then, if
            one_q_gate_relations[name1,name2] = name3, name1 -> name3 and name2 -> self.identity, the
            identity name in the circuit. Moreover, this is still implemented when there are self.identity
            gates between these 1-qubit gates, and it is implemented iteratively in the sense that if there
            is a sequence of 1-qubit gates with names `name1, name2, name3, ...` and there are relations
            for all of (name1,name2) -> name12, (name12,name3) -> name123 etc then the entire sequence of
            1-qubit gates will be compressed into a single possibly non-idle 1-qubit gate followed by
            idle gates in place of the previous 1-qubit gates.

            If a QubitProcessorSpec object has been created for the gates/device in question, the
            QubitProcessorSpec.oneQgate_relations is the appropriate (and auto-generated) `one_q_gate_relations`.

            Note that this function will not compress sequences of 1-qubit gates that cannot be compressed by
            independently inspecting sequential non-idle pairs (as would be the case with, for example,
            Gxpi Gzpi Gxpi Gzpi, if the relation did not know that (Gxpi,Gzpi) -> Gypi, even though the sequence
            is the identity).

        verbosity : int, optional
            If > 0, information about the depth compression is printed to screen.

        Returns
        -------
        None
        """
        assert(not self._static), "Cannot edit a read-only circuit!"

        if verbosity > 0:
            print("- Implementing circuit depth compression")
            print("  - Circuit depth before compression is {}".format(self.num_layers))

        flag1 = False
        if one_q_gate_relations is not None:
            flag1 = self._combine_one_q_gates_inplace(one_q_gate_relations)
        flag2 = self._shift_gates_forward_inplace()
        flag3 = self.delete_idle_layers_inplace()

        if verbosity > 0:
            if not (flag1 or flag2 or flag3):
                print("  - Circuit unchanged by depth compression algorithm")
            print("  - Circuit depth after compression is {}".format(self.num_layers))

    def layer(self, j: int):
        """
        Returns a tuple of the *components*, i.e. the (non-identity) gates, in the layer at depth `j`.

        These are the `.components` of the :class:`Label` returned by indexing
        this Circuit (using square brackets) with `j`, i.e. this returns
        `this_circuit[j].components`.

        Parameters
        ----------
        j : int
            The index (depth) of the layer to be returned

        Returns
        -------
        tuple
        """
        return tuple(self.layer_label(j).components)

    def layer_label(self, j: int):
        """
        Returns the layer, as a :class:`Label`, at index j.

        This label contains as components all the (non-identity) gates in the layer..

        Note that `j` indexes *top-level* layers, so it is bounded by :meth:`num_layers`,
        not by :meth:`depth`.  The two differ when the circuit retains a
        :class:`CircuitLabel`, in which case this returns the box itself rather than
        descending into it.  To iterate over every executed layer, call
        :meth:`expand_subcircuits` first, after which the two agree.

        Parameters
        ----------
        j : int
            The index of the layer to be returned

        Returns
        -------
        Label
        """
        assert(j >= 0 and j < self.num_layers
               ), "Circuit layer index {} out of range! Circuit has only {} layer(s). (Note that " \
                  "`depth` is {}, and counts layers inside sub-circuit blocks; use " \
                  "`expand_subcircuits()` to index those.)".format(j, self.num_layers, self.depth)
        return self[j]

    def layer_with_idles(self, j, idle_gate_name: Union[str, _Label]='I'):
        """
        Returns a tuple of the components of the layer at depth `j`, with `idle_gate_name` at empty circuit locations.

        This effectively places an explicit `idle_gate_name` gates wherever there is an implied
        identity operation in the circuit.

        Parameters
        ----------
        j : int
            The index (depth) of the layer to be returned

        idle_gate_name : str, optional
            The idle gate name to use.  Note that state space (qubit) labels
            will be added to this name to form a :class:`Label`.

        Returns
        -------
        tuple
        """
        return tuple(self.layer_label_with_idles(j, idle_gate_name).components)

    def layer_label_with_idles(self, j, idle_gate_name: Union[str, _Label]='I'):
        """
        Returns the layer, as a :class:`Label`, at depth j, with `idle_gate_name` at empty circuit locations.

        This effectively places an explicit `idle_gate_name` gates wherever there is an implied
        identity operation in the circuit.

        Parameters
        ----------
        j : int
            The index (depth) of the layer to be returned

        idle_gate_name : str, optional
            The idle gate name to use.  Note that state space (qubit) labels
            will be added to this name to form a :class:`Label`.

        Returns
        -------
        Label
        """
        layer_lbl = self.layer_label(j)  # (a Label)
        if layer_lbl.sslbls is None:
            if layer_lbl == ():  # special case - the completely empty layer: sslbls=None but needs padding
                return _Label([_Label(idle_gate_name, line_lbl) for line_lbl in self._line_labels])
            return layer_lbl  # all qubits used - no idles to pad

        components = list(layer_lbl.components)
        layer_sslbls_str = {str(q) for q in layer_lbl.sslbls}
        for line_lbl in self._line_labels:
            if line_lbl not in layer_sslbls_str:
                components.append(_Label(idle_gate_name, line_lbl))
        return _Label(components)

    def insert_implicit_idles_inplace(self, layers: Optional[Iterable[int]] = None,
                                      idle_gate_name: Union[str, _Label] = 'Gi'):
        """
        Materialize implicit identity operations as explicit idle gates, in place.

        For each targeted layer, every line that isn't already acted on by that
        layer's gates has `idle_gate_name` inserted onto it (see
        :meth:`layer_label_with_idles`).  This is useful whenever a layer must be
        able to stand on its own with an explicit gate on every line -- for
        example before tensoring circuits together, so that a padded/idling
        layer becomes a real gate label instead of an implicit (`sslbls=None`)
        layer that would otherwise be interpreted as acting on *all* lines once
        new lines are added.

        Parameters
        ----------
        layers : iterable of int, optional
            The layer indices to materialize idles for.  If `None` (the
            default), every layer of the circuit is updated.

        idle_gate_name : str or Label, optional
            The idle gate name to use.  Note that state space (qubit) labels
            will be added to this name to form a :class:`Label`.

        Returns
        -------
        None
        """
        assert(not self._static), "Cannot edit a read-only circuit!"
        if layers is None:
            layers = range(self.num_layers)
        for j in layers:
            self[j] = self.layer_label_with_idles(j, idle_gate_name)

    def insert_implicit_idles(self, layers: Optional[Iterable[int]] = None,
                              idle_gate_name: Union[str, _Label] = 'Gi') -> Circuit:
        """
        Materialize implicit identity operations as explicit idle gates, returning a copy.

        See :meth:`insert_implicit_idles_inplace` for details.

        Parameters
        ----------
        layers : iterable of int, optional
            The layer indices to materialize idles for.  If `None` (the
            default), every layer of the circuit is updated.

        idle_gate_name : str or Label, optional
            The idle gate name to use.  Note that state space (qubit) labels
            will be added to this name to form a :class:`Label`.

        Returns
        -------
        Circuit
        """
        cpy = self.copy(editable=True)
        cpy.insert_implicit_idles_inplace(layers, idle_gate_name)
        if self._static: cpy.done_editing()
        return cpy

    @property
    def num_layers(self):
        """
        The number of circuit layers.

        In simple circuits, this is the same as the depth (given by :meth:`depth`).
        For circuits containing sub-circuit blocks, this gives the number of
        top-level layers in this circuit.

        Returns
        -------
        int
        """
        return len(self._labels)

    @property
    def depth(self):
        """
        The circuit depth.

        This is the number of layers in simple circuits. For circuits containing
        sub-circuit blocks, this includes the full depth of these blocks.  If you
        just want the number of top-level layers, use :meth:`num_layers`.

        Returns
        -------
        int
        """
        if self._static:
            return sum([lbl.depth for lbl in self._labels])
        else:
            return sum([_Label(layer_lbl).depth for layer_lbl in self._labels])

    @property
    def width(self):
        """
        The circuit width.

        This is the number of qubits on which the circuit acts. This includes
        qubits that only idle, but are included as part of the circuit according
        to self.line_labels.

        Returns
        -------
        int
        """
        return len(self._line_labels)

    @property
    def size(self):
        """
        Returns the circuit size.

        This is the sum of the sizes of all the gates in the circuit. A gate
        that acts on n-qubits has a size of n, with the exception of the idle
        which has a size of 0. Hence, the circuit is given by: `size = depth *
        num_lines - num_1Q_idles`.

        Returns
        -------
        int
        """
        #TODO HERE -update from here down b/c of sub-circuit blocks
        if self._static:
            def size(lbl):  # obj a Label, perhaps compound
                if lbl.IS_SIMPLE:  # a simple label
                    return len(lbl.sslbls) if (lbl.sslbls is not None) else len(self._line_labels)
                else:
                    return sum([size(sublbl) for sublbl in lbl.components])
        else:
            def size(obj):  # obj is either a simple label or a list
                if isinstance(obj, _Label):  # all Labels in editable format are simple labels
                    return len(obj.sslbls) if (obj.sslbls is not None) else len(self._line_labels)
                else:
                    return sum([size(sub) for sub in obj])

        return sum([size(layer_lbl) for layer_lbl in self._labels])

    @property
    def duration(self):
        """
        How long this circuit takes to execute.

        The sum of the layers' durations, i.e. of their `time` attributes.  A
        :class:`Label`'s `time` is a duration rather than a timestamp; see the
        :class:`~pygsti.baseobjs.label.Label` class docstring for how durations
        aggregate, including the `max` taken across a parallel layer's components.

        Layers carrying no `time` contribute zero, so this is `0.0` for the
        untimed circuits that most of pyGSTi deals in.

        Note that this is unrelated to the timestamps on a
        :class:`~pygsti.data.DataSet` row, which record *when* outcomes were
        observed and are what the time-dependent forward simulators consume.

        Returns
        -------
        float
        """
        # similar to depth()
        if self._static:
            return sum([getattr(lbl, "time", 0) for lbl in self._labels])
        else:
            return sum([getattr(_Label(layer_lbl), "time", 0.0) for layer_lbl in self._labels])

    def two_q_gate_count(self):
        """
        The number of two-qubit gates in the circuit.

        (Note that this cannot distinguish between "true" 2-qubit gates and gate
        that have been defined to act on two qubits but that represent some
        tensor-product gate.)

        Returns
        -------
        int
        """
        return self.num_nq_gates(2)

    @property
    def num_gates(self):
        """
        The number of gates in the circuit.

        Returns
        -------
        int
        """
        if self._static:
            def cnt(lbl):  # obj a Label, perhaps compound
                if lbl.IS_SIMPLE:  # a simple label
                    return 1 if (lbl.sslbls is not None) else 0
                else:
                    return sum([cnt(sublbl) for sublbl in lbl.components])
        else:
            def cnt(obj):  # obj is either a simple label or a list
                if isinstance(obj, _Label):  # all Labels are simple labels
                    return 1 if (obj.sslbls is not None) else 0
                else:
                    return sum([cnt(sub) for sub in obj])

        return sum([cnt(layer_lbl) for layer_lbl in self._labels])

    def num_nq_gates(self, nq: int):
        """
        The number of `nq`-qubit gates in the circuit.

        (Note that this cannot distinguish between "true" `nq`-qubit gates and
        gate that have been defined to act on `nq` qubits but that represent
        some tensor-product gate.)

        Parameters
        ----------
        nq : int
            The qubit-count of the gates to count.  For example, if `nq == 3`,
            this function returns the number of 3-qubit gates.

        Returns
        -------
        int
        """
        if self._static:
            def cnt(lbl):  # obj a Label, perhaps compound
                if lbl.IS_SIMPLE:  # a simple label
                    return 1 if (lbl.sslbls is not None) and (len(lbl.sslbls) == nq) else 0
                else:
                    return sum([cnt(sublbl) for sublbl in lbl.components])
        else:
            def cnt(obj):  # obj is either a simple label or a list
                if isinstance(obj, _Label):  # all Labels are simple labels
                    return 1 if (obj.sslbls is not None) and (len(obj.sslbls) == nq) else 0
                else:
                    return sum([cnt(sub) for sub in obj])

        return sum([cnt(layer_lbl) for layer_lbl in self._labels])

    @property
    def num_multiq_gates(self):
        """
        The number of multi-qubit (2+ qubits) gates in the circuit.

        (Note that this cannot distinguish between "true" multi-qubit gates and
        gate that have been defined to act on more than one qubit but that
        represent some tensor-product gate.)

        Returns
        -------
        int
        """
        if self._static:
            def cnt(lbl):  # obj a Label, perhaps compound
                if lbl.IS_SIMPLE:  # a simple label
                    return 1 if (lbl.sslbls is not None) and (len(lbl.sslbls) >= 2) else 0
                else:
                    return sum([cnt(sublbl) for sublbl in lbl.components])
        else:
            def cnt(obj):  # obj is either a simple label or a list
                if isinstance(obj, _Label):  # all Labels are simple labels
                    return 1 if (obj.sslbls is not None) and (len(obj.sslbls) >= 2) else 0
                else:
                    return sum([cnt(sub) for sub in obj])

        return sum([cnt(layer_lbl) for layer_lbl in self._labels])

    def _grid_line_labels(self):
        """Line labels to display in ASCII grid rendering (handles '@(*)' with labelled gates)."""
        if self._line_labels == (POVM_TARGET_DEFER,):
            targets = self.targets
            if targets:
                return tuple(sorted(targets, key=_line_label_sort_key))
            return (POVM_TARGET_DEFER,)
        return self._line_labels

    def _togrid(self, identity_name: str):
        """ return a list-of-lists rep? """
        d = self.num_layers
        grid_lines = self._grid_line_labels()
        line_to_idx = {ll: idx for idx, ll in enumerate(grid_lines)}
        line_items = [[_Label(identity_name, ll)] * d for ll in grid_lines]

        for ilayer in range(len(self._labels)):
            for layercomp in self._layer_components(ilayer):
                if isinstance(layercomp, _Label):
                    comp_label = layercomp
                    if layercomp.IS_SIMPLE:
                        comp_sslbls = layercomp.sslbls
                    else:
                        #We can't intelligently flatten compound labels that occur within a layer-label yet...
                        comp_sslbls = layercomp.sslbls
                else:  # layercomp must be a list (and _static == False)
                    comp_label = _Label(layercomp)
                    comp_sslbls = _sslbls_of_nested_lists_of_simple_labels(layercomp)
                if comp_sslbls is None or comp_sslbls == (POVM_TARGET_DEFER,):
                    comp_sslbls_str = grid_lines
                else:
                    comp_sslbls_str = tuple(str(q) for q in comp_sslbls)
                for sslbl in comp_sslbls_str:
                    if sslbl in line_to_idx:
                        line_items[line_to_idx[sslbl]][ilayer] = comp_label
        return line_items

    def __str__(self):
        """
        A text rendering of the circuit.
        """
        grid_lines = self._grid_line_labels()
        num_grid_lines = len(grid_lines)

        # If it's a circuit over no lines, return an empty string
        if num_grid_lines == 0: return ''

        s = ''
        Ctxt = 'C'
        Ttxt = 'T'
        identityName = 'I'  # can be anything that isn't used in circuit

        def abbrev(lbl, k):  # assumes a simple label w/ name & qubits
            """ Returns what to print on line 'k' for label 'lbl' """
            lbl_qubits = tuple(str(q) for q in lbl.qubits) if (lbl.qubits is not None) else grid_lines
            nqubits = len(lbl_qubits)
            if nqubits == 1 and lbl.name is not None:
                if isinstance(lbl, _CircuitLabel):  # HACK
                    return "|" + str(lbl) + "|"
                elif lbl.args:
                    return lbl.name + "(" + ",".join(map(str, lbl.args)) + ")"
                else:
                    return lbl.name
            elif lbl.name in ('CNOT', 'Gcnot') and nqubits == 2:  # qubit indices = (control,target)
                if k == grid_lines.index(lbl_qubits[0]):
                    return Ctxt + str(lbl_qubits[1])
                else:
                    return Ttxt + str(lbl_qubits[0])
            elif lbl.name in ('CPHASE', 'Gcphase') and nqubits == 2:
                if k == grid_lines.index(lbl_qubits[0]):
                    otherqubit = lbl_qubits[1]
                else:
                    otherqubit = lbl_qubits[0]
                return Ctxt + str(otherqubit)
            elif isinstance(lbl, _CircuitLabel):
                return "|" + str(lbl) + "|"
            else:
                return str(lbl)

        line_items = self._togrid(identityName)
        max_labellen = [max([len(abbrev(line_items[i][j], i))
                             for i in range(0, num_grid_lines)])
                        for j in range(0, self.num_layers)]

        max_linelabellen = max([len(str(llabel)) for llabel in grid_lines])

        for i in range(num_grid_lines):
            s += 'Qubit {} '.format(grid_lines[i]) + ' ' * \
                (max_linelabellen - len(str(grid_lines[i]))) + '---'
            for j, maxlbllen in enumerate(max_labellen):
                if line_items[i][j].name == identityName:
                    s += '|' + ' ' * (maxlbllen) + '|-'
                else:
                    lbl = abbrev(line_items[i][j], i)
                    pad = maxlbllen - len(lbl)
                    s += '|' + ' ' * int(_np.floor(pad / 2)) + lbl + ' ' * int(_np.ceil(pad / 2)) + '|-'
            s += '--\n'

        return s

    def __repr__(self):
        return "Circuit(%s)" % self.str

    def format_display_str(self, width=80):
        """
        Formats a string for displaying this circuit subject to a maximum `width`.

        Parameters
        ----------
        width : int, optional
            The maximum width in characters.  If the circuit is longer than this
            width it is wrapped using multiple lines (like a musical score).

        Returns
        -------
        str
        """
        ret = ""
        circuit_string = str(self).strip()  # get rid of trailing newline
        line_strings = circuit_string.split('\n')
        nLines = len(line_strings)  # e.g., number of qubits
        lineLen = len(line_strings[0])
        assert(nLines == len(self._grid_line_labels()))  # this is assumed...
        assert(all([len(linestr) == lineLen for linestr in line_strings]))  # assume all lines have same length

        iSegment = iStart = iEnd = 0
        while(iEnd < lineLen):
            iStart = iEnd  # start from our last ending point
            prefix = "" if iSegment == 0 else " >>> "
            usable_width = width - len(prefix)
            if iStart + usable_width > lineLen:
                iEnd = lineLen
            elif '-' not in line_strings[0][iStart:iStart + usable_width]:
                iEnd = iStart + usable_width
            else:
                iEnd = iStart + line_strings[0][iStart:iStart + usable_width].rfind('-')

            for iLine in range(nLines):
                ret += prefix + line_strings[iLine][iStart:iEnd] + "\n"
            ret += "\n"
            iSegment += 1

        return ret

    def _print_labelinfo(self):
        """A useful debug routine for printing the internal label structure of a circuit"""
        def plbl(x, lit):
            iscircuit = isinstance(x, _CircuitLabel)
            extra = "reps=%d" % x.reps if iscircuit else ""
            print(lit, ": str=", x, " type=", type(x), " ncomps=", len(x.components), extra)
            if len(x.components) > 1 or iscircuit:
                for i, cmp in enumerate(x.components):
                    plbl(cmp, "  %s[%d]" % (lit, i))

        print("--- LABEL INFO for %s (%d layers) ---" % (self.str, self.num_layers))
        for j in range(0, self.num_layers):
            plbl(self[j], "self[%d]" % j)

    def convert_to_stim_tableau_layers(self, gate_name_conversions: Optional[dict[str, stim.Tableau]] = None,
                                       num_qubits: Optional[int] = None,
                                       qubit_label_conversions: Optional[dict[Union[str, int], int]] = None) -> list[stim.Tableau]:
        """
        Converts this circuit to a list of stim tableau layers

        Parameters
        ----------
        gate_name_conversions : dict, optional (default None)
            A map from pygsti gatenames to standard stim tableaus.
            If None a standard set of gate names is used from
            `pygsti.tools.internalgates`

        num_qubits : int, optional (default None)
            Number of qubits which should be included in the each Tableau.
            If None this value will be attempted to be inferred from the
            Circuit's line_labels.

        qubit_label_conversions : dict, optional (default None)
            A map from the circuit's qubit labels into integers in the range 0 to N-1,
            where N is the number of qubits, where the integer indices indicate
            which qubit in the stim Tableau to map a given circuit operation into.
            If not specified an attempt will be made to infer this mapping based on the
            circuit's qubit labels and an exception will be made if this inference is not possible.

            Note: in the following line_labels = self.line_labels.

            Inference is supported for line labels with the following format.

            - Qubit labels that are either integers, or string representations of integers, prefixed by
              the character 'Q' or 'q', that are monotonically increasing.

            If num_qubits is not specified, then these qubit labels will be mapped into the range [0,N-1] based
            on their index.

            If num_qubits is specified then there are different subcases:
                If num_qubits == len(line_labels) then these qubit labels will be mapped into the range [0,N-1] based
                on their index.
                If num_qubit > len(line_labels) we have two possibilities:
                    1. If max(line_labels) <= num_qubits then the line_labels are mapped directly into their value
                       in the range [0, N-1].
                    2. If max(line_labels) > num_qubits then the line_labels are mapped into [0,N-1] using their index.
                Note if num_qubits<len(line_labels) then an exception is raised.

            If the default conversion behavior doesn't suit your needs, or doesn't support your label format then
            a manual dictionary should be specified.


        Returns
        -------
        A layer by layer list of stim tableaus
        """
        try:
            import stim
        except ImportError:
            raise ImportError("Stim is required for this operation, and it does not appear to be installed.")
        if gate_name_conversions is None:
            gate_name_conversions = _itgs.standard_gatenames_stim_conversions()
        line_labels = self._line_labels

        if line_labels == (POVM_TARGET_DEFER,):
            raise ValueError(
                f"Cannot convert a circuit with deferred line labels '@({POVM_TARGET_DEFER})' to a stim Tableau. "
                "Specify explicit line_labels first, e.g. Circuit(circuit, line_labels=...)."
            )

        if num_qubits is None:
            num_qubits = len(line_labels)

        if qubit_label_conversions is None:  # attempt to infer this.
            assert len(line_labels) <= num_qubits, 'More line labels specified than qubits, cannot infer qubit label conversion mapping.'

            # Case 1: digit string labels representing monotonically increasing integers.
            if all(lbl.isdigit() for lbl in line_labels):
                int_line_labels = [int(lbl) for lbl in line_labels]
                if all((int_line_labels[i + 1] - int_line_labels[i]) > 0 for i in range(len(line_labels) - 1)):
                    if len(int_line_labels) == num_qubits or max(int_line_labels) > num_qubits:
                        qubit_label_conversions = {lbl: i for i, lbl in enumerate(line_labels)}
                    elif max(int_line_labels) <= num_qubits:
                        qubit_label_conversions = {lbl: val for lbl, val in zip(line_labels, int_line_labels)}

            # Case 2: strings of the form 'Qi' or 'qi' with monotonically increasing integer suffixes.
            elif all(len(lbl) >= 2 and lbl[0] in ('Q', 'q') and lbl[1:].isnumeric() for lbl in line_labels):
                int_line_labels = [int(lbl[1:]) for lbl in line_labels]
                if all((int_line_labels[i + 1] - int_line_labels[i]) > 0 for i in range(len(line_labels) - 1)):
                    if len(int_line_labels) == num_qubits or max(int_line_labels) > num_qubits:
                        qubit_label_conversions = {lbl: i for i, lbl in enumerate(line_labels)}
                    elif max(int_line_labels) <= num_qubits:
                        qubit_label_conversions = {lbl: val for lbl, val in zip(line_labels, int_line_labels)}

            if qubit_label_conversions is None:  # then no automatic conversion was inferred.
                msg = 'Unable to infer a mapping from line labels of this circuit into integers in the range [0,N-1] '\
                      +'as required for conversion to a stim.Tableau object. Please see the docstring for this method for the '\
                      +'supported automatic inferencing. Please manually specify a qubit_label_conversions dictionary.'
                raise RuntimeError(msg)
        else:  # validate qubit_label_conversion dictionary has the keys we need (accept int or str keys).
            qubit_label_conversions = {str(k): v for k, v in qubit_label_conversions.items()}
            msg = 'qubit_label_conversions does not contain keys for all of the line_labels in this circuit.'
            assert all([lbl in qubit_label_conversions for lbl in line_labels]), msg
            msg1 = 'All qubit_label_conversions values should be ints in the range [0, num_qubits-1]'
            assert all([isinstance(val, int) and (0 <= val <= num_qubits - 1) for val in qubit_label_conversions.values()]), msg1

        stim_layers = []

        if self._static:
            circuit_layers = [layer.components for layer in self._labels]
        else:
            circuit_layers = self._labels
        empty_tableau = stim.Tableau(num_qubits)
        for layer in circuit_layers:
            stim_layer = empty_tableau.copy()
            for sub_lbl in layer:
                temp = gate_name_conversions[sub_lbl.name]
                stim_layer.append(temp, [qubit_label_conversions[str(qubit_lbl)] for qubit_lbl in sub_lbl.qubits])
            stim_layers.append(stim_layer)
        return stim_layers

    def convert_to_stim_tableau(self, gate_name_conversions: Optional[dict[str, stim.Tableau]] = None,
                                       num_qubits: Optional[int] = None,
                                       qubit_label_conversions: Optional[dict[Union[str, int], int]] = None) -> stim.Tableau:
        """
        Converts this circuit to a stim tableau

        Parameters
        ----------
        gate_name_conversions : dict, optional (default None)
            A map from pygsti gatenames to standard stim tableaus.
            If None a standard set of gate names is used from
            `pygsti.tools.internalgates`

        num_qubits : int, optional (default None)
            Number of qubits which should be included in the overall Tableau.
            If None this value will be attempted to be inferred from the
            Circuit's line_labels.

        qubit_label_conversions : dict, optional (default None)
            A map from the circuit's qubit labels into integers in the range 0 to N-1,
            where N is the number of qubits, where the integer indices indicate
            which qubit in the stim Tableau to map a given circuit operation into.
            If not specified an attempt will be made to infer this mapping based on the
            circuit's qubit labels and an exception will be made if this inference is not possible.

            Note: in the following line_labels = self.line_labels.

            Inference is supported for line labels with the following format.

            - Qubit labels that are either integers, or string representations of integers, prefixed by
              the character 'Q' or 'q', that are monotonically increasing.

            If num_qubits is not specified, then these qubit labels will be mapped into the range [0,N-1] based
            on their index.

            If num_qubits is specified then there are different subcases:
                If num_qubits == len(line_labels) then these qubit labels will be mapped into the range [0,N-1] based
                on their index.
                If num_qubit > len(line_labels) we have two possibilities:
                    1. If max(line_labels) <= num_qubits then the line_labels are mapped directly into their value
                       in the range [0, N-1].
                    2. If max(line_labels) > num_qubits then the line_labels are mapped into [0,N-1] using their index.
                Note if num_qubits<len(line_labels) then an exception is raised.

            If the default conversion behavior doesn't suit your needs, or doesn't support your label format then
            a manual dictionary should be specified.

        Returns
        -------
        A single stim.Tableau representing the entire circuit.
        """
        layers=self.convert_to_stim_tableau_layers(gate_name_conversions, num_qubits, qubit_label_conversions)
        if layers:
            tableau=layers[0]
            for layer in layers[1:]:
                tableau= layer*tableau
            return tableau

    def convert_to_cirq(self,
                        qubit_conversion: dict,
                        wait_duration=None,
                        gatename_conversion=None,
                        idle_gate_name='Gi',
                        mcm_label='Iz'):
        """
        Converts this circuit to a Cirq circuit.

        Parameters
        ----------
        qubit_conversion : dict
            Mapping from qubit labels (e.g. integers) to Cirq qubit objects.

        wait_duration : cirq.Duration, optional
            If no gatename_conversion dict is given, the idle operation is not
            converted to a gate. If wait_duration is specified and gatename_conversion
            is not specified, then the idle operation will be converted to a
            `cirq.WaitGate` with the specified duration.

        gatename_conversion : dict, optional
            If not None, a dictionary that converts the gatenames in the circuit to the
            Cirq gates that will appear in the Cirq circuit. If only standard pyGSTi names
            are used (e.g., 'Gh', 'Gp', 'Gcnot', 'Gcphase', etc) this dictionary need not
            be specified, and an automatic conversion to the standard Cirq names will be
            implemented. Entries may either be a fixed `cirq.Gate` object, or (for
            parameterized gates, e.g. 'Gzr') a callable that is called with the gate label's
            args (e.g. `theta -> cirq.ZPowGate(exponent=theta / np.pi)`) to produce the gate.
        idle_gate_name : str, optional
            Name to use for idle gates. Defaults to 'Gi'

        mcm_label : str, optional
            The pyGSTi instrument name (see :meth:`from_cirq`) that indicates a per-qubit
            Z-basis mid-circuit measurement, which is converted to a `cirq.measure` operation
            (with an automatically generated, layer- and qubit-unique key) rather than looked
            up in `gatename_conversion`. Defaults to 'Iz'.

        Returns
        -------
        A Cirq Circuit object.
        """

        try:
            import cirq
        except ImportError:
            raise ImportError("Cirq is required for this operation, and it does not appear to be installed.")

        if gatename_conversion is None:
            gatename_conversion = _itgs.standard_gatenames_cirq_conversions()
            if wait_duration is not None:
                gatename_conversion[idle_gate_name] = cirq.WaitGate(wait_duration)
        if self._line_labels == (POVM_TARGET_DEFER,):
            raise ValueError(
                f"Cannot convert a circuit with deferred line labels '@({POVM_TARGET_DEFER})' to Cirq. "
                "Specify explicit line_labels first, e.g. Circuit(circuit, line_labels=...)."
            )
        qubit_conversion_str = {str(k): v for k, v in qubit_conversion.items()}
        msg2 = 'Missing qubit conversions, some line labels have no corresponding cirq conversion in qubit_conversions.'
        assert set(self._line_labels).issubset(set(qubit_conversion_str.keys())), msg2

        moments = []
        for i in range(self.num_layers):
            layer = self.layer_with_idles(i, idle_gate_name)
            operations = []
            for gate in layer:
                qubits = tuple(qubit_conversion_str.get(str(q)) for q in gate.qubits)
                if gate.name == mcm_label:
                    assert len(qubits) == 1, \
                        f"Mid-circuit measurement label '{mcm_label}' is only supported acting on a single qubit at a time, but got {gate}."
                    #generate a key that is unique across both qubit and layer.
                    operations.append(cirq.measure(*qubits, key=f'{gate.qubits[0]}_{i}'))
                    continue
                conversion_entry = gatename_conversion[gate.name]
                #parameterized gate families (e.g. 'Gzr') are stored as a callable
                #(args -> cirq gate) rather than a fixed cirq.Gate object.
                operation = conversion_entry if isinstance(conversion_entry, cirq.Gate) else conversion_entry(*gate.args)
                operations.append(operation.on(*qubits))
            moments.append(cirq.Moment(operations))

        return cirq.Circuit(moments)

    @staticmethod
    def from_cirq(circuit: CirqCircuit, qubit_conversion=None, cirq_gate_conversion=None,
                  cirq_parameterized_gate_conversion=None,
                  remove_implied_idles=True, global_idle_replacement_label='auto',
                  drop_terminal_measurements=True, mcm_label='Iz',
                  lossy: Literal['warn', 'ignore', 'raise'] = 'warn') -> Circuit:
        """
        Converts and instantiates a pyGSTi Circuit object from a Cirq Circuit object.

        In addition to gates with an exact match in `cirq_gate_conversion` (see
        :func:`pygsti.tools.internalgates.standard_gatenames_cirq_conversions`), operations
        whose gate is a member of one of the following continuously parameterized gate families
        are converted using the angle(s) computed from the cirq gate's parameters (see
        :func:`pygsti.tools.internalgates.cirq_parameterized_gatenames_standard_conversions`;
        `cirq.Rx`/`Ry`/`Rz` are subclasses of `X`/`Y`/`ZPowGate` in cirq, so are covered as well):

        * `ZPowGate(exponent=t)` -> `Gzr`, args `(pi * t,)`
        * `XPowGate(exponent=t)` -> `Gxr`, args `(pi * t,)`
        * `YPowGate(exponent=t)` -> `Gyr`, args `(pi * t,)`
        * `CZPowGate(exponent=t)` -> `Gczr`, args `(pi * t,)`
        * `PhasedXZGate(a, x, z)` -> `Gu3`, args `(pi*x, pi*(z + a) - pi/2, pi/2 - pi*a)`

        A `cirq.MeasurementGate` operation converts to one `mcm_label` instrument label per
        measured qubit (see `drop_terminal_measurements` and `mcm_label` below); a nontrivial
        `invert_mask` is not supported and raises `NotImplementedError`, and the measurement key
        is discarded (see `lossy` below: a `CirqInteropWarning` by default). A
        symbolically-parameterized (sympy) operation, or an operation with no associated gate
        (e.g. a classically-controlled operation), raises a `ValueError`/`NotImplementedError`
        respectively rather than being silently mishandled.

        Parameters
        ----------
        circuit : cirq Circuit
            The cirq Circuit object to parse into a pyGSTi circuit.

        qubit_conversion : dict, optional (default None)
            A dictionary specifying a mapping between cirq qubit objects and
            pyGSTi qubit labels (either integers or strings).
            If None, then a default mapping is created.

        cirq_gate_conversion : dict, optional (default None)
            If specified a dictionary with keys given by cirq gate objects,
            and values given by pygsti gate names which overrides the built-in
            conversion dictionary used by default.

        cirq_parameterized_gate_conversion : list, optional (default None)
            If specified, a list of `(cirq gate class, pygsti gate name, args function)`
            tuples overriding the built-in dictionary
            (:func:`pygsti.tools.internalgates.cirq_parameterized_gatenames_standard_conversions`)
            used to convert cirq operations whose gate is a member of a continuously
            parameterized gate family (e.g. `cirq.ZPowGate`, arbitrary exponent) and which
            has no exact match in `cirq_gate_conversion`. Each tuple's gate class is checked
            via `isinstance`, in list order, and the corresponding args function is called on
            the cirq gate to compute the args of the resulting pyGSTi `Label`.

        remove_implied_idles : bool, optional (default True)
            A flag indicating whether to remove explicit idles
            that are part of a circuit layer containing
            other explicitly specified gates
            (i.e., whether to abide by the normal pyGSTi implicit idle convention).

        global_idle_replacement_label : string or Label or None, optional (default 'auto')
            An option specified for the handling of global idle layers.
            If None, no replacement of global idle layers is performed and a verbatim
            conversion from the cirq layer is performed.
            If the string 'auto', then the behavior is to replace global idle layers with
            the gate label Label(()), which is the special syntax for the global
            idle layer, stylized typically as '[]'. If another string then replace with a
            gate label with the specified name acting on all of the qubits
            appearing in the cirq circuit. If a Label object, use this directly,
            this does not check for compatibility so it is up to the user to ensure
            the labels are compatible.

        drop_terminal_measurements : bool, optional (default True)
            A cirq `cirq.MeasurementGate` operation is *terminal* if no later moment in the
            circuit touches any of its qubits. If True (the default), terminal measurements
            are dropped from the converted circuit (with a warning) rather than converted to
            explicit `mcm_label` instrument labels, since a terminal Z-basis measurement is
            exactly pyGSTi's implicit end-of-circuit POVM readout -- converting it as well
            would double-count outcomes in a typical GST-style analysis. Non-terminal (i.e.,
            genuinely mid-circuit) measurements are always converted, regardless of this flag.

        mcm_label : str, optional (default 'Iz')
            The pyGSTi instrument name used for each per-qubit label emitted for a (non-terminal,
            or all measurements if `drop_terminal_measurements` is False) cirq Z-basis
            mid-circuit measurement. Matches the label used by :meth:`convert_to_qiskit`.

        lossy : {'warn', 'ignore', 'raise'}, optional (default 'warn')
            Controls how lossy aspects of the conversion are reported. The conversion is lossy
            when a measurement is dropped from the converted circuit (a terminal measurement,
            see `drop_terminal_measurements`) or when a kept measurement's key is discarded (see
            `mcm_label`). If 'warn', a CirqInteropWarning is emitted for each kind of loss. If
            'ignore', the conversion silently proceeds. If 'raise', a ValueError is raised
            instead -- note that with the default `drop_terminal_measurements=True`, this means
            any circuit containing a terminal measurement raises, which is the intended semantics
            of opting into 'raise'.

        Returns
        -------
        pygsti_circuit
            A pyGSTi Circuit instance equivalent to the specified Cirq one.
        """

        try:
            import cirq
        except ImportError:
            raise ImportError("Cirq is required for this operation, and it does not appear to be installed.")

        assert lossy in ('warn', 'ignore', 'raise'), \
            f"'lossy' must be 'warn', 'ignore', or 'raise', not {lossy!r}"

        def _lossy_notice(message):
            if lossy == 'warn':
                _warnings.warn(message, _CirqInteropWarning, stacklevel=4)
            elif lossy == 'raise':
                raise ValueError(message)

        #mapping between cirq gates and pygsti gate names:
        if cirq_gate_conversion is not None:
            cirq_to_gate_name_mapping = cirq_gate_conversion
        else:
            cirq_to_gate_name_mapping = _itgs.cirq_gatenames_standard_conversions()

        #mapping between cirq parameterized-gate-family classes and pygsti (name, args) converters:
        if cirq_parameterized_gate_conversion is not None:
            cirq_to_parameterized_gate_name_mapping = cirq_parameterized_gate_conversion
        else:
            cirq_to_parameterized_gate_name_mapping = _itgs.cirq_parameterized_gatenames_standard_conversions()

        #get all of the qubits in the cirq Circuit
        all_cirq_qubits = circuit.all_qubits()

        #ensure all of these have a conversion available.
        if qubit_conversion is not None:
            assert set(all_cirq_qubits).issubset(set(qubit_conversion.keys())), 'Missing cirq to pygsti conversions for some qubit label(s).'
        #if it is None, build a default mapping.
        else:
            #default mapping is currently hardcoded for the conventions of either cirwq's
            #NamedQubit, LineQubit or GridQubit classes, other types will raise an error.
            qubit_conversion = {}
            for qubit in all_cirq_qubits:
                if isinstance(qubit, cirq.NamedQubit):
                    qubit_conversion[qubit] = f'Q{qubit.name}'
                elif isinstance(qubit, cirq.LineQubit):
                    qubit_conversion[qubit] = f'Q{qubit.x}'
                elif isinstance(qubit, cirq.GridQubit):
                    qubit_conversion[qubit] = f'Q{qubit.row}_{qubit.col}'
                else:
                    msg = 'Unsupported cirq qubit type. Currently only support for automatically creating'\
                          +'a default cirq qubit to pygsti qubit label mapping for NamedQubit, LineQubit and GridQubit.'
                    raise ValueError(msg)

        #In cirq the equivalent concept to a layer in a pygsti circuit is a Moment.
        #Circuits consist of ordered lists of moments corresponding to a set of
        #operations applied at that abstract time slice.
        #cirq Circuits can be sliced and iterated over. Iterating returns each contained
        #Moment in sequence. Slicing returns a new circuit corresponding to the
        #selected layers.
        moments = list(circuit)
        num_moments = len(moments)

        #one-time warning flags, so we don't spam a warning per-operation.
        warned_measurement_keys = [False]
        warned_dropped_terminal = [False]

        def op_to_labels(op, is_terminal_measurement):
            """Converts a single cirq Operation into a (possibly empty, usually length-1) list of pyGSTi Labels."""
            if op.gate is None:
                raise NotImplementedError(
                    f'Cannot convert cirq operation {op!r} to a pyGSTi label: operations with no '
                    'associated gate (e.g., classically-controlled operations) are not supported by from_cirq.')

            if isinstance(op.gate, cirq.MeasurementGate):
                if any(op.gate.full_invert_mask()):
                    raise NotImplementedError(
                        f'Cannot convert cirq measurement operation {op!r} to a pyGSTi label: a '
                        'nontrivial invert_mask is not supported by from_cirq.')
                if is_terminal_measurement:
                    if not warned_dropped_terminal[0]:
                        _lossy_notice(
                            "Dropping terminal Z-basis measurement(s): these correspond to pyGSTi's "
                            'implicit end-of-circuit readout. Pass drop_terminal_measurements=False '
                            f"to instead convert them to explicit '{mcm_label}' instrument labels.")
                        warned_dropped_terminal[0] = True
                    return []
                if not warned_measurement_keys[0]:
                    _lossy_notice('pyGSTi circuit mapping discards Cirq measurement keys.')
                    warned_measurement_keys[0] = True
                return [_Label(mcm_label, (qubit_conversion[qubit],)) for qubit in op.qubits]

            sslbls = tuple(qubit_conversion[qubit] for qubit in op.qubits)
            try:
                name = cirq_to_gate_name_mapping[op.gate]
            except KeyError:
                if cirq.is_parameterized(op):
                    raise ValueError(
                        f'Cannot convert symbolically-parameterized cirq operation {op!r} to a '
                        'pyGSTi label. Resolve all symbols to numerical values first, e.g. via '
                        'cirq.resolve_parameters.')
                for gate_cls, pygsti_name, args_fn in cirq_to_parameterized_gate_name_mapping:
                    if isinstance(op.gate, gate_cls):
                        return [_Label(pygsti_name, sslbls, args=args_fn(op.gate))]
                msg = 'Could not find matching standard gate name in provided dictionary, nor a matching' \
                     +' parameterized gate family. Falling back to try and find a unitary from' \
                     +' standard_gatename_unitaries which matches up to a global phase.'
                _warnings.warn(msg, _CirqInteropWarning, stacklevel=3)
                name = _itgs.unitary_to_standard_gatename(cirq.unitary(op.gate), up_to_phase=True)
                assert name is not None, f'Could not find a matching standard gate name for {op!r}.'

            return [_Label(name, state_space_labels=sslbls)]

        #initialize empty list of pygsti circuit layers
        circuit_layers = []

        #initialize a flag for indicating that we've seen a global idle to use later.
        seen_global_idle = False

        #Iterate through each of the moments and build up layers Moment by Moment.
        for i, moment in enumerate(moments):
            #resolve every operation in this moment to a (possibly empty) list of Labels, then
            #assemble the (flattened) result into a single circuit layer uniformly -- regardless
            #of how many raw cirq operations or resulting pygsti labels are involved.
            layer_label_elems = []
            for op in moment.operations:
                is_terminal_measurement = (drop_terminal_measurements
                                          and isinstance(op.gate, cirq.MeasurementGate)
                                          and not any(moments[j].operates_on(op.qubits)
                                                     for j in range(i + 1, num_moments)))
                layer_label_elems.extend(op_to_labels(op, is_terminal_measurement))

            #if every operation in this moment was dropped (e.g. only terminal measurements),
            #there is nothing left to add as a circuit layer.
            if not layer_label_elems:
                continue

            #add special handling for global idle layers and implied idles based on flags.
            all_idles = all(elem.name == 'Gi' for elem in layer_label_elems)

            if global_idle_replacement_label and all_idles:
                #set a flag indicating that we've seen a global idle to use later.
                seen_global_idle = True
                #if global idle is a string, replace this layer with the user specified one:
                if isinstance(global_idle_replacement_label, str):
                    if global_idle_replacement_label == 'auto':
                        #append the default.
                        circuit_layers.append(_Label(()))
                    else:
                        circuit_layers.append(_Label(global_idle_replacement_label,
                                                     tuple(sorted([qubit_conversion[qubit] for qubit in all_cirq_qubits]))))
                elif isinstance(global_idle_replacement_label, _Label):
                    circuit_layers.append(global_idle_replacement_label)
            #check whether any of the elements are implied idles, and if so use flag
            #to determine whether to include them. We have already checked if this layer
            #is a global idle, so if not then we only need to check if any of the layer
            #elements are implied idles. `not all_idles` together with the presence of a
            #'Gi' element already implies len(layer_label_elems) > 1 (at least one 'Gi'
            #and at least one non-'Gi'), so a lone idle in a layer -- the explicit gate for
            #that layer, not an "implied" one -- never reaches this branch.
            elif remove_implied_idles and not all_idles \
                    and any(elem.name == 'Gi' for elem in layer_label_elems):
                stripped_layer_label_elems = [elem for elem in layer_label_elems
                                              if not elem.name == 'Gi']
                #if this is length one then add this to the circuit as a bare label, otherwise
                #add as a layer label.
                if len(stripped_layer_label_elems)==1:
                    circuit_layers.append(stripped_layer_label_elems[0])
                else:
                    circuit_layers.append(_Label(stripped_layer_label_elems))
            #a single remaining label is added to the circuit as a bare gate label (i.e., not
            #wrapped in a layer label indicating parallel gates).
            elif len(layer_label_elems) == 1:
                circuit_layers.append(layer_label_elems[0])
            #otherwise, just add this layer as-is.
            else:
                circuit_layers.append(_Label(layer_label_elems))

        #if any of the circuit layers are global idles, then we'll force the circuit line
        #labels to include all of the qubits appearing in the cirq circuit, otherwise
        #we'll let the Circuit constructor figure this out.
        if seen_global_idle:
            return Circuit(circuit_layers, line_labels = tuple(sorted([qubit_conversion[qubit] for qubit in all_cirq_qubits])))
        else:
            return Circuit(circuit_layers)

    @staticmethod
    def from_qiskit(circuit: qiskit.QuantumCircuit,
                    qubit_conversion: Optional[Dict[qiskit.circuit.Qubit, str]] = None,
                    qiskit_gate_conversion: Optional[Dict[str, str]] = None,
                    use_standard_gate_conversion_as_backup: bool = True,
                    allow_different_gates_in_same_layer: bool = True,
                    lossy: Literal['warn', 'ignore', 'raise'] = 'warn',
                    verbose: bool = False
                    ) -> Tuple[Circuit, Dict[int, str]]:
        """
        Converts and instantiates a pyGSTi Circuit object from a Qiskit QuantumCircuit object.

        Parameters
        ----------
        circuit : Qiskit QuantumCircuit
            The Qiskit QuantumCircuit object to parse into a pyGSTi circuit.

        qubit_conversion : dict, optional (default None)
            A dictionary specifying a mapping between Qiskit qubit indices and
            pyGSTi qubit labels (either integers or strings).
            If None, then a default mapping is created.

        qiskit_gate_conversion : dict, optional (default None)
            If specified a dictionary with keys given by Qiskit gate objects,
            and values given by pyGSTi gate names which overrides the built-in
            conversion dictionary used by default.

        use_standard_gate_conversion_as_backup : boolean (default True)
            Determines how the circuit conversion will be handled when the custom
            Qiskit gate conversion dict does not have an entry for the encountered
            gate. If True, this method will fall back on the standard conversions
            found in qiskit_gatenames_standard_conversions(). If False, the method
            will fail.

        allow_different_gates_in_same_layer: boolean (default True)
            determines if gates with different names can be in the same layer.
            For instance, if a CZ gate and CX gate can both fit in the same layer,
            they will either be placed in the same layer (if True) or split into
            separate layers (if False).

        lossy : {'warn', 'ignore', 'raise'}, optional (default 'warn')
            Controls how lossy aspects of the conversion are reported. The conversion
            is lossy when the Qiskit circuit contains structure that a pyGSTi Circuit
            cannot represent: multiple quantum registers (qreg structure is flattened),
            classical registers/bits (discarded), or measure instructions (dropped).
            If 'warn', a QiskitInteropWarning is emitted for each kind of loss.
            If 'ignore', the conversion silently proceeds.
            If 'raise', a ValueError is raised instead.

        Returns
        -------
        Tuple:
            pygsti_circuit
                A pyGSTi Circuit instance equivalent to the specified Qiskit one.

            Dict {qiskit_qubit_idx, pyGSTi_qubit}
                Dictionary that contains the mapping from the Qiskit qubit index
                to the corresponding pyGSTi qubit.
        """

        _check_qiskit_version('Circuit.from_qiskit()')

        assert lossy in ('warn', 'ignore', 'raise'), \
            f"'lossy' must be 'warn', 'ignore', or 'raise', not {lossy!r}"

        def _lossy_notice(message):
            if lossy == 'warn':
                _warnings.warn(message, _QiskitInteropWarning, stacklevel=3)
            elif lossy == 'raise':
                raise ValueError(message)

        # mapping between qiskit gates and pygsti gate names:
        if qiskit_gate_conversion is not None:
            if use_standard_gate_conversion_as_backup == True:
                qiskit_to_gate_name_mapping = _itgs.qiskit_gatenames_standard_conversions()
                for key, value in qiskit_gate_conversion.items():
                    qiskit_to_gate_name_mapping[key] = value
            else:
                qiskit_to_gate_name_mapping = qiskit_gate_conversion
        else:
            qiskit_to_gate_name_mapping = _itgs.qiskit_gatenames_standard_conversions()

        # get all of the qubits in the Qiskit circuit
        if len(circuit.qregs) > 1:
            _lossy_notice('pyGSTi circuit mapping does not preserve Qiskit qreg structure.')

        if len(circuit.clbits):
            _lossy_notice('pyGSTi circuit mapping discards classical registers and classical bits.')

        qubits = circuit.qubits

        #ensure all of these have a conversion available.
        if qubit_conversion is not None:
            unmapped_qubits = set(qubits).difference(set(qubit_conversion.keys()))
            assert len(unmapped_qubits) == 0, f'Missing Qiskit to pygsti conversions for some qubits: {unmapped_qubits}'

            qubit_idx_conversion = {i: qubit_conversion[circuit.qubits[i]] for i in range(circuit.num_qubits)}

        #if it is None, build a default mapping.
        else:
            # default mapping is the identity mapping: qubit i in the Qiskit circuit maps to qubit i in the pyGSTi circuit
            qubit_conversion = {circuit.qubits[i]: f'Q{i}' for i in range(circuit.num_qubits)}

            qubit_idx_conversion = {i: f'Q{i}' for i in range(circuit.num_qubits)}

        line_labels = tuple(sorted([qubit_conversion[qubit] for qubit in qubits]))

        if verbose:
            print(f'qubit_conversion: {qubit_conversion}')
            print(f'line_labels: {line_labels}')

        layer_indices = {}
        for line_label in line_labels:
            layer_indices[line_label] = 0

        instructions = circuit.data

        pygsti_circ_layers = []

        if allow_different_gates_in_same_layer == False:
            layer_names = []

        for instruction in instructions:
            if verbose:
                print(f'instruction: {instruction}')

            if allow_different_gates_in_same_layer == False:
                assert len(pygsti_circ_layers) == len(layer_names), "there must be one layer name for each layer!"

            name = instruction.operation.name
            num_qubits = instruction.operation.num_qubits
            params = instruction.operation.params
            if len(params) == 0:
                params = None

            if verbose:
                print(f'qiskit instruction name: {name}')
                print(f'number of qubits in instruction: {num_qubits}')
                print(f'instruction params: {params}')

            pygsti_gate_qubits = [qubit_conversion[qubit] for qubit in instruction.qubits]

            if name == 'measure':
                _lossy_notice('Circuit.from_qiskit() drops measure instructions; measurement '
                              'outcomes are not represented in the pyGSTi circuit.')
                continue

            if name == 'barrier':
                next_index = max(layer_indices[qubit] for qubit in pygsti_gate_qubits)
                for qubit in pygsti_gate_qubits:
                    layer_indices[qubit] = next_index
                continue

            pygsti_gate_name = qiskit_to_gate_name_mapping[name][0]

            label = _Label(pygsti_gate_name, pygsti_gate_qubits, args=params)

            next_index = max(layer_indices[qubit] for qubit in pygsti_gate_qubits)
            if verbose:
                print(f'computed next index for {pygsti_gate_name} gate on lines {pygsti_gate_qubits}: {next_index}')

            if allow_different_gates_in_same_layer == True: # layers are not separated by the type of gate they contain

                if next_index < len(pygsti_circ_layers): # there is an existing layer in the circuit where the gate can be inserted
                    pygsti_circ_layers[next_index].append(label)
                    if verbose:
                        print(f"inserting {pygsti_gate_name} gate in layer {next_index} on lines {pygsti_gate_qubits}")

                    for pygsti_qubit in pygsti_gate_qubits: # update where a gate on these qubits can be placed
                        layer_indices[pygsti_qubit] = next_index + 1
                else:
                    if verbose:
                        print(f"inserting {pygsti_gate_name} gate at end of circuit, which is layer {len(pygsti_circ_layers)} on lines {pygsti_gate_qubits}")

                    pygsti_circ_layers.append([label]) # need to append gate at the end of the circuit, thus creating a new layer
                    for pygsti_qubit in pygsti_gate_qubits:
                        layer_indices[pygsti_qubit] = len(pygsti_circ_layers)

            else:
                for i in range(next_index, len(pygsti_circ_layers)): # searching for a layer where the gate can be inserted. Layer name needs to match the name of the gate being inserted
                    if name == layer_names[i]:
                        if verbose:
                            print(f'inserting gate {pygsti_gate_name} on qubits {pygsti_gate_qubits} in layer {i}')

                        pygsti_circ_layers[i].append(label)
                        for pygsti_qubit in pygsti_gate_qubits:
                            layer_indices[pygsti_qubit] = i + 1
                        break

                else: # no place to put the gate in the existing layers. New layer is added with corresponding name
                    if verbose:
                        print(f'inserting gate {pygsti_gate_name} on qubits {pygsti_gate_qubits} in layer {len(pygsti_circ_layers)}')

                    pygsti_circ_layers.append([label])
                    layer_names.append(name)
                    for pygsti_qubit in pygsti_gate_qubits:
                        layer_indices[pygsti_qubit] = len(pygsti_circ_layers)

        circuit = Circuit(pygsti_circ_layers, line_labels=line_labels)

        return (circuit, qubit_idx_conversion)

    def convert_to_quil(self,
                        num_qubits=None,
                        gatename_conversion=None,
                        qubit_conversion=None,
                        readout_conversion=None,
                        block_between_layers=True,
                        block_idles=True,
                        gate_declarations=None):  # TODO
        """
        Converts this circuit to a quil string.

        Parameters
        ----------
        num_qubits : int, optional
            The number of qubits for the quil file.  If None, then this is assumed
            to equal the number of line labels in this circuit.

        gatename_conversion : dict, optional
            A dictionary mapping gate names contained in this circuit to the corresponding
            gate names used in the rendered quil.  If None, a standard set of conversions
            is used (see :func:`standard_gatenames_quil_conversions`).

        qubit_conversion : dict, optional
            If not None, a dictionary converting the qubit labels in the circuit to the
            desired qubit labels in the quil output. Can be left as None if the qubit
            labels are either (1) integers, or (2) of the form 'Qi' for integer i. In
            this case they are converted to integers (i.e., for (1) the mapping is trivial,
            for (2) the mapping strips the 'Q').

        readout_conversion : dict, optional
            If not None, a dictionary converting the qubit labels mapped through qubit_conversion
            to the bit labels for readot.  E.g. Suppose only qubit 2 (on Rigetti hardware)
            is in use.  Then the pyGSTi string will have only one qubit (labeled 0); it
            will get remapped to 2 via qubit_conversion={0:2}.  At the end of the quil
            circuit, readout should go recorded in bit 0, so readout_conversion = {0:0}.
            (That is, qubit with pyGSTi label 0 gets read to Rigetti bit 0, even though
            that qubit has Rigetti label 2.)

        block_between_layers : bool, optional
            When `True`, add in a barrier after every circuit layer.  Including such "pragma" blocks
            can be important for QCVV testing, as this can help reduce the "behind-the-scenes"
            compilation (beyond necessary conversion to native instructions) experience by the circuit.

        block_idles : bool, optional
            In the special case of global idle gates, pragma-block barriers are inserted *even*
            when `block_between_layers=False`.  Set `block_idles=False` to disable this behavior,
            which typically results in global idle gates being removed by the compiler.

        gate_declarations : dict, optional
            If not None, a dictionary that provides unitary maps for particular gates that
            are not already in the quil syntax.

        Returns
        -------
        str
            A quil string.
        """

        if self._line_labels == (POVM_TARGET_DEFER,):
            raise ValueError(
                f"Cannot convert a circuit with deferred line labels '@({POVM_TARGET_DEFER})' to Quil. "
                "Specify explicit line_labels first, e.g. Circuit(circuit, line_labels=...)."
            )

        # create standard conversations.
        if gatename_conversion is None:
            gatename_conversion = _itgs.standard_gatenames_quil_conversions()
        if qubit_conversion is None:
            # To tell us whether we have found a standard qubit labelling type.
            standardtype = False
            if all(len(q) >= 2 and q[0] == 'Q' and q[1:].isdigit() for q in self._line_labels):
                standardtype = True
                qubit_conversion = {llabel: int(llabel[1:]) for llabel in self._line_labels}
            elif all(q.isdigit() for q in self._line_labels):
                qubit_conversion = {q: int(q) for q in self._line_labels}
                standardtype = True
            if not standardtype:
                raise ValueError(
                    "No standard qubit labelling conversion is available! Please provide `qubit_conversion`.")
        else:
            qubit_conversion = {str(k): v for k, v in qubit_conversion.items()}
        if readout_conversion is not None:
            readout_conversion = {str(k): v for k, v in readout_conversion.items()}

        if num_qubits is None:
            num_qubits = len(self._line_labels)

        # Init the quil string.
        quil = ''

        if gate_declarations is not None:
            for gate_lbl in gate_declarations.keys():
                quil += _np_to_quil_def_str(gate_lbl, gate_declarations[gate_lbl])

        depth = self.num_layers

#        quil += 'DECLARE ro BIT[{0}]\n'.format(str(self.num_lines))
        quil += 'DECLARE ro BIT[{0}]\n'.format(str(num_qubits))

        quil += 'RESET\n'

        quil += 'PRAGMA INITIAL_REWIRING "NAIVE"\n'

        # Go through the layers, and add the quil for each layer in turn.
        for l in range(depth):

            # Get the layer, without identity gates and containing each gate only once.
            layer = self.layer_label(l)
            # For keeping track of which qubits have a gate on them in the layer.
            qubits_used = []

            # Go through the (non-self.identity) gates in the layer and convert them to quil
            for gate in layer.components:
                gate_qubits = tuple(str(q) for q in gate.qubits) if (gate.qubits is not None) else self._line_labels
                assert(len(gate_qubits) <= 2 or gate.qubits is None), \
                    'Gate on more than 2 qubits given; this is currently not supported!'

                # Find the quil for the gate.
                quil_for_gate = gatename_conversion[gate.name]

                #If gate.qubits is None, gate is assumed to be single-qubit gate
                #acting in parallel on all qubits.  If the gate is a global idle, then
                #Pragma blocks are inserted (for tests like idle tomography) even
                #if block_between_layers==False.  Set block_idles=False to disable this as well.
                if gate.qubits is None:
                    if quil_for_gate == 'I':
                        if block_idles:
                            quil += 'PRAGMA PRESERVE_BLOCK\n'
                        for q in gate_qubits:
                            quil += quil_for_gate + ' ' + str(qubit_conversion[q]) + '\n'
                        if block_idles:
                            quil += 'PRAGMA END_PRESERVE_BLOCK\n'
                    else:
                        for q in gate_qubits:
                            quil += quil_for_gate + ' ' + str(qubit_conversion[q]) + '\n'

                #If gate.qubits is not None, then apply the one- or multi-qubit gate to
                #the explicitly specified qubits.
                else:
                    for q in gate_qubits: quil_for_gate += ' ' + str(qubit_conversion[q])
                    quil_for_gate += '\n'
                    # Add the quil for the gate to the quil string.
                    quil += quil_for_gate

                # Keeps track of the qubits that have been accounted for, and checks that hadn't been used
                # although that should already be checked in the .layer_label(), which checks for its a valid
                # circuit layer.
                assert(not set(gate_qubits).issubset(set(qubits_used)))
                qubits_used.extend(gate_qubits)

            # All gates that don't have a non-idle gate acting on them get an idle in the layer.
            for q in self._line_labels:
                if q not in qubits_used:
                    quil += 'I' + ' ' + str(qubit_conversion[q]) + '\n'

            # Add in a barrier after every circuit layer if block_between_layers==True.
            # Including pragma blocks are critical for QCVV testing, as circuits should usually
            # experience minimal "behind-the-scenes" compilation (beyond necessary
            # conversion to native instructions)
            # To do: Add "barrier" as native pygsti circuit instruction, and use for indicating
            # where pragma blocks should be.
            if block_between_layers:
                quil += 'PRAGMA PRESERVE_BLOCK\nPRAGMA END_PRESERVE_BLOCK\n'

        # Add in a measurement at the end.
        if readout_conversion is None:
            for q in self._line_labels:
                #            quil += "MEASURE {0} [{1}]\n".format(str(qubit_conversion[q]),str(qubit_conversion[q]))
                quil += "MEASURE {0} ro[{1}]\n".format(str(qubit_conversion[q]), str(qubit_conversion[q]))
        else:
            for q in self._line_labels:
                quil += "MEASURE {0} ro[{1}]\n".format(str(qubit_conversion[q]), str(readout_conversion[q]))

        return quil

    def convert_to_qiskit(self,
                          num_qubits: Optional[int] = None,
                          qubit_conversion: Union[None, str, Dict[str, Union[int, qiskit.circuit.Qubit]]] = None,
                          qiskit_gate_conversion: Optional[Dict[str, qiskit.circuit.Instruction]] = None,
                          block_between_layers: bool = True,
                          qubits_to_measure: Union[None, str, List[str]] = None,
                          ) -> qiskit.QuantumCircuit:

        """
        Convert a pyGSTi circuit to a Qiskit QuantumCircuit.

        Parameters
        ----------
        num_qubits : int, optional
            size of Qiskit QuantumCircuit to create from the pyGSTi circuit. If None,
            the number of line labels will set the size of the QuantumCircuit.
            It is often useful to provide this field if the pyGSTi circuit is to be
            executed on a backend that has more qubits than the pyGSTi circuit.

        qubit_conversion : dict, optional
            mapping from pyGSTi line labels to Qiskit qubits, either as indices
            or Qiskit Qubit objects. If none, a literal mapping is used. If 'remove-Q' is set,
            then the 'Q' at the beginning of the line label is removed: e.g., 'Q53' becomes 53 (integer).

        qiskit_gate_conversion : dict, optional
            A dictionary mapping gate names contained in this circuit to the corresponding
            gate names used in the rendered Qiskit QuantumCircuit.  If None, a standard set of conversions
            is used (see :func:`standard_gatenames_qiskit_conversions`).

        block_between_layers : bool, optional
            Set whether or not pyGSTi layer structure is maintained in the Qiskit circuit. Default is True.
            If set to False, Qiskit will move all gates to their earliest possible execution point.

        qubits_to_measure : str or list, optional
            Set which pyGSTi qubits should be measured in the rendered Qiskit QuantumCircuit.
            If None, no qubits are measured.
            If 'all', all qubits in the length-`num_qubits` Qiskit QuantumRegister are measured.
            If 'active', only the qubits for which a qubit conversion is specified are measured.
            If a list of pyGSTi line labels is provided, then only the corresponding Qiskit qubits are measured.


        Returns
        ---------
        qiskit.QuantumCircuit
            a Qiskit QuantumCircuit corresponding to the pyGSTi circuits.
        """

        if self._line_labels == (POVM_TARGET_DEFER,):
            raise ValueError(
                f"Cannot convert a circuit with deferred line labels '@({POVM_TARGET_DEFER})' to Qiskit. "
                "Specify explicit line_labels first, e.g. Circuit(circuit, line_labels=...)."
            )

        qiskit = _check_qiskit_version('Circuit.convert_to_qiskit()')

        depth = self.depth

        if num_qubits is None:
            num_qubits = self.width

        if qubit_conversion is None:
            qubit_conversion = {label: (int(label) if label.isdigit() else label) for label in self.line_labels}
        elif qubit_conversion == 'remove-Q':
            qubit_conversion = {label: (int(label[1:]) if (isinstance(label, str) and len(label) >= 2 and label[0] == 'Q' and label[1:].isnumeric()) else (int(label) if isinstance(label, str) and label.isdigit() else label)) for label in self.line_labels}
        else:
            qubit_conversion = {str(k): v for k, v in qubit_conversion.items()}
        assert isinstance(qubit_conversion, dict)

        # Currently only using 'Iz' as valid intermediate measurement ('IM') label.
        # TODO: Expand to all intermediate measurements.
        num_IMs = sum(1 for i in range(depth) for g in self.layer_label(i).components if g.name == 'Iz')
        num_IMs_used = 0
        im_dict = {}


        if qubits_to_measure is None:
            cr = qiskit.ClassicalRegister(num_IMs, name='cr')

        elif isinstance(qubits_to_measure, str):
            if qubits_to_measure == 'all':
                cr = qiskit.ClassicalRegister(num_IMs + num_qubits, name='cr')
            elif qubits_to_measure == 'active':
                num_active_qubits = len(qubit_conversion.values())
                cr = qiskit.ClassicalRegister(num_IMs + num_active_qubits, name='cr')
            else:
                    raise ValueError(f"unknown string option for 'qubits_to_measure': {qubits_to_measure}")
            
        elif isinstance(qubits_to_measure, list):
            num_qubits_to_measure = len(qubits_to_measure)
            cr = qiskit.ClassicalRegister(num_IMs + num_qubits_to_measure, name='cr')
        
        else:
                raise ValueError(f"could not parse argument for 'qubits_to_measure': {qubits_to_measure}")

        qr = qiskit.QuantumRegister(num_qubits)
        qiskit_qc = qiskit.QuantumCircuit(qr, cr)

        if qiskit_gate_conversion is None:
            qiskit_gate_conversion = _itgs.standard_gatenames_qiskit_conversions()

        for i in range(depth):
            layer = self.layer_label(i).components
            for gate in layer:
                if gate.name == 'Iz':
                    assert len(gate.qubits) == 1, f'Mid-circuit measurements are currently only defined for 1 qubit, but gate {gate} uses {len(gate.qubits)} qubits.'
                    qiskit_qc.measure(qubit_conversion[str(gate.qubits[0])], cr[num_IMs_used])
                    im_dict[num_IMs_used] = gate.qubits
                    num_IMs_used += 1
                else:
                    qiskit_gate, qiskit_gate_name, is_standard_gate = qiskit_gate_conversion[gate.name]
                    qiskit_qubits = [qubit_conversion[str(qubit)] for qubit in gate.qubits]
                    qiskit_qc.append(qiskit_gate(*(gate.args)), qiskit_qubits, copy=False)
            
            if block_between_layers:
                qiskit_qc.barrier()

        ordered_data_indices = None
        if qubits_to_measure is not None:
            if isinstance(qubits_to_measure, str):
                if qubits_to_measure == 'all':
                    qiskit_qc.barrier()
                    qiskit_qc.measure(qr[:], cr[num_IMs:])
                    ordered_data_indices = [qubit_conversion[k] + num_IMs for k in sorted(qubit_conversion.keys())]

                elif qubits_to_measure == 'active':
                    qiskit_qubits_to_measure = [v for v in qubit_conversion.values()]
                    qiskit_qc.barrier()
                    qiskit_qc.measure(qiskit_qubits_to_measure, cr[num_IMs:])
                    ordered_data_indices = [i + num_IMs for i in range(len(qubit_conversion.keys()))]

                else:
                    raise ValueError(f"unknown string option for 'qubits_to_measure': {qubits_to_measure}")

            elif isinstance(qubits_to_measure, list):
                qiskit_qubits_to_measure = [qubit_conversion[str(qubit)] for qubit in qubits_to_measure]
                qiskit_qc.barrier()
                qiskit_qc.measure(qiskit_qubits_to_measure, cr[num_IMs:])
                ordered_data_indices = [q + num_IMs for q in qiskit_qubits_to_measure]

            else:
                raise ValueError(f"could not parse argument for 'qubits_to_measure': {qubits_to_measure}")


        qiskit_qc.metadata = {'im_dict': im_dict if len(im_dict) > 0 else None,
                              'ordered_data_indices': ordered_data_indices}

        return qiskit_qc

    def convert_to_openqasm(self, num_qubits=None,
                            standard_gates_version='u3',
                            gatename_conversion=None, qubit_conversion=None,
                            block_between_layers=True,
                            block_between_gates=False,
                            include_delay_on_idle=False,
                            gateargs_map=None, auxiliary_lookup=None):  # TODO
        """
        Converts this circuit to an openqasm string.

        Parameters
        ----------
        num_qubits : int, optional
            The number of qubits for the openqasm file.  If None, then this is assumed
            to equal the number of line labels in this circuit.

        version : string, optional
            Either 'u3' or 'x-sx-rz'. Specifies the naming convention for the QASM
            gates. With 'u3', all single-qubit gates are specified in terms of the
            'u3' gate, used by IBM and QisKit until ~2021 (see the qasm_u3 function).
            With 'x-sx-rz', all single-gates are specified in terms of 'x' (an x pi
            rotation), 'sx' (an x pi/2 rotation) and 'rz' (a parameterized rotation
            around z by an angle theta).

        gatename_conversion : dict, optional
            If not None, a dictionary that converts the gatenames in the circuit to the
            gatenames that will appear in the openqasm output. If only standard pyGSTi names
            are used (e.g., 'Gh', 'Gp', 'Gcnot', 'Gcphase', etc) this dictionary need not
            be specified, and an automatic conversion to the standard openqasm names will be
            implemented.

        qubit_conversion : dict, optional
            If not None, a dictionary converting the qubit labels in the circuit to the
            desired qubit labels in the openqasm output. Can be left as None if the qubit
            labels are either (1) integers, or (2) of the form 'Qi' for integer i. In
            this case they are converted to integers (i.e., for (1) the mapping is trivial,
            for (2) the mapping strips the 'Q').

        block_between_layers : bool, optional
            When `True`, add in a barrier after every circuit layer.  Including such barriers
            can be important for QCVV testing, as this can help reduce the "behind-the-scenes"
            compilation (beyond necessary conversion to native instructions) experience by the circuit.

        block_between_gates: bool, optional
            When `True`, add in a barrier after every gate (effectively serializing the circuit).
            Defaults to False.

        include_delay_on_idle: bool, optional
            When `True`, includes a delay operation on implicit idles in each layer, as per
            Qiskit's OpenQASM 2.0 convention after the deprecation of the id operation.
            Defaults to False, to avoid this behaviour if generating
            actually valid OpenQASM (with no opaque delay instruction) is desired.
            Can be set to True, which is commensurate with legacy usage of this function.

        gateargs_map : dict, optional
            If not None, a dict that maps strings (representing pyGSTi standard gate names) to
            functions that map the parameters of a pyGSTi gate to a string to be combined
            with the QASM name to specify the specific gate, in QASM. If only standard pyGSTi names
            are used (e.g., 'Gh', 'Gzr', 'Gczr, etc) or none of the gates are parameterized,
            this dictionary need not be specified, and an automatic conversion to the standard
            openqasm format will be implemented.

        Returns
        -------
        str
            An openqasm string.
        """

        if self._line_labels == (POVM_TARGET_DEFER,):
            raise ValueError(
                f"Cannot convert a circuit with deferred line labels '@({POVM_TARGET_DEFER})' to OpenQASM. "
                "Specify explicit line_labels first, e.g. Circuit(circuit, line_labels=...)."
            )

        # create standard conversations.
        if gatename_conversion is None:
            gatename_conversion, gateargs_map = _itgs.standard_gatenames_openqasm_conversions(standard_gates_version)
        if qubit_conversion is None:
            # To tell us whether we have found a standard qubit labelling type.
            standardtype = False
            if all(len(q) >= 2 and q[0] == 'Q' and q[1:].isdigit() for q in self._line_labels):
                standardtype = True
                qubit_conversion = {llabel: int(llabel[1:]) for llabel in self._line_labels}
            elif all(q.isdigit() for q in self._line_labels):
                qubit_conversion = {q: int(q) for q in self._line_labels}
                standardtype = True
            if not standardtype:
                raise ValueError(
                    "No standard qubit labelling conversion is available! Please provide `qubit_conversion`.")
        else:
            qubit_conversion = {str(k): v for k, v in qubit_conversion.items()}

        if num_qubits is None:
            num_qubits = len(self._line_labels)

        #Currently only using 'Iz' as valid intermediate measurement ('IM') label.
        #Todo:  Expand to all intermediate measurements.
        num_IMs = sum(
            1 for i in range(self.num_layers) for g in self.layer_label(i).components
            if isinstance(g.name, str) and g.name.startswith('I')
        )
        num_IMs_used = 0

        # Init the openqasm string.
        openqasm = 'OPENQASM 2.0;\ninclude "qelib1.inc";\n\n'

        if include_delay_on_idle:
            # Include a delay instruction
            openqasm += 'opaque delay(t) q;\n\n'

        # Add a template for ECR commands that we will replace/remove later
        openqasm += "ECRPLACEHOLDER"

        openqasm += 'qreg q[{0}];\n'.format(str(num_qubits))
        # openqasm += 'creg cr[{0}];\n'.format(str(num_qubits))
        openqasm += 'creg cr[{0}];\n'.format(str(num_qubits + num_IMs))
        openqasm += '\n'

        depth = self.num_layers

        # Go through the layers, and add the openqasm for each layer in turn.
        for l in range(depth):

            # Get the layer, without identity gates and containing each gate only once.
            layer = self.layer_label(l)
            # For keeping track of which qubits have a gate on them in the layer.
            qubits_used = []

            # Go through the (non-self.identity) gates in the layer and convert them to openqasm
            for gate in layer.components:
                gate_qubits = tuple(str(q) for q in gate.qubits) if (gate.qubits is not None) else self._line_labels
                assert(len(gate_qubits) <= 2), 'Gates on more than 2 qubits given; this is currently not supported!'

                # Find the openqasm for the gate.
                if gate.name.__str__() != 'Iz' and gate.name.__str__() != 'Ipc' and gate.name.__str__() != 'Izr':
                    openqasmlist_for_gate = gatename_conversion.get(gate.name, None)

                    if openqasmlist_for_gate is None:
                        # Try to look up the operation in mapping dict instead
                        openqasmfn_for_gate = gateargs_map.get(gate.name, None)
                        assert openqasmfn_for_gate is not None, f"Could not look up {gate.name} as qasm list or func"
                        openqasmlist_for_gate = openqasmfn_for_gate(gate.args)

                    openqasm_for_gate = ''
                    for subopenqasm_for_gate in openqasmlist_for_gate:

                        #If gate.qubits is None, gate is assumed to be single-qubit gate
                        #acting in parallel on all qubits.
                        if gate.qubits is None:
                            for q in gate_qubits:
                                openqasm_for_gate += subopenqasm_for_gate + ' q[' + str(qubit_conversion[q]) + '];\n'
                            if block_between_gates:
                                openqasm_for_gate += 'barrier '
                                for q in self._line_labels[:-1]:
                                    openqasm_for_gate += 'q[{0}], '.format(str(qubit_conversion[q]))
                                openqasm_for_gate += 'q[{0}];\n'.format(str(qubit_conversion[self._line_labels[-1]]))

                        else:
                            openqasm_for_gate += subopenqasm_for_gate
                            for q in gate_qubits:
                                openqasm_for_gate += ' q[' + str(qubit_conversion[q]) + ']'
                                if q != gate_qubits[-1]:
                                    openqasm_for_gate += ', '
                            openqasm_for_gate += ';\n'
                            if block_between_gates:
                                openqasm_for_gate += 'barrier '
                                for q in self._line_labels[:-1]:
                                    openqasm_for_gate += 'q[{0}], '.format(str(qubit_conversion[q]))
                                openqasm_for_gate += 'q[{0}];\n'.format(str(qubit_conversion[self._line_labels[-1]]))

                else:
                    assert gate.name.__str__()[0] == 'I', "Please use instrument prefix 'I'. There may also be an object that cannot be parsed to QASM"
                    assert 'Iz' in gate.name.__str__() or 'Ipc' in gate.name.__str__(), "Only mid-circuit Z basis measurement 'Iz' and various parity checks 'Ipc' supported at present."
                    if gate.name.__str__() == 'Iz':
                        assert len(gate.qubits) == 1
                        q = str(gate.qubits[0])
                        # classical_bit = num_IMs_used
                        openqasm_for_gate = "measure q[{0}] -> cr[{1}];\n".format(str(qubit_conversion[q]), num_IMs_used)
                        num_IMs_used += 1
                    elif gate.name.__str__() == 'Izr':
                        assert len(gate.qubits) == 1
                        q = str(gate.qubits[0])
                        # classical_bit = num_IMs_used
                        openqasm_for_gate = "measure q[{0}] -> cr[{1}];\n".format(str(qubit_conversion[q]), num_IMs_used)
                        openqasm_for_gate += "reset q[{0}];\n".format(str(qubit_conversion[q]))
                        num_IMs_used += 1
                    else:
                        assert auxiliary_lookup is not None, "Parity check 'Ipc' requires an ancilla, did you forget to set 'ancilla_label'?"
                        openqasm_for_gate = ""
                        for control in gate.qubits:
                            openqasm_for_gate += 'cx q[{0}], q[{1}];\n'.format(str(qubit_conversion[str(control)]), auxiliary_lookup[gate.qubits])
                            if block_between_gates:
                                openqasm_for_gate += 'barrier '
                                for q in self._line_labels[:-1]:
                                    openqasm_for_gate += 'q[{0}], '.format(str(qubit_conversion[q]))
                                openqasm_for_gate += 'q[{0}];\n'.format(str(qubit_conversion[self._line_labels[-1]]))
                        openqasm_for_gate += "measure q[{0}] -> cr[{1}];\n".format(str(auxiliary_lookup[gate.qubits]), num_IMs_used)
                        openqasm_for_gate += "reset q[{0}];\n".format(str(auxiliary_lookup[gate.qubits]))
                        num_IMs_used += 1

                # Add the openqasm for the gate to the openqasm string.
                openqasm += openqasm_for_gate

                # Keeps track of the qubits that have been accounted for, and checks that hadn't been used
                # although that should already be checked in the .layer_label(), which checks for its a valid
                # circuit layer.
                assert(not set(gate_qubits).issubset(set(qubits_used)))
                qubits_used.extend(gate_qubits)

            # All gates that don't have a non-idle gate acting on them get an idle in the layer.
            if not block_between_gates and include_delay_on_idle:
                for q in self._line_labels:
                    if q not in qubits_used:
                        # Delay 0 works because of the barrier
                        # In OpenQASM3, this should probably be a stretch instead
                        openqasm += 'delay(0)' + ' q[' + str(qubit_conversion[q]) + '];\n'
                        pass

            # Add in a barrier after every circuit layer if block_between_layers==True.
            # Including barriers is critical for QCVV testing, circuits should usually
            # experience minimal "behind-the-scenes" compilation (beyond necessary
            # conversion to native instructions).
            # To do: Add "barrier" as native pygsti circuit instruction, and use for indicating
            # where pragma blocks should be.
            if block_between_layers:
                openqasm += 'barrier '
                for q in self._line_labels[:-1]:
                    openqasm += 'q[{0}], '.format(str(qubit_conversion[q]))
                openqasm += 'q[{0}];\n'.format(str(qubit_conversion[self._line_labels[-1]]))
                # openqasm += ';'

        # Add in a measurement at the end.
        for q in self._line_labels:
            # openqasm += "measure q[{0}] -> cr[{1}];\n".format(str(qubit_conversion[q]), str(qubit_conversion[q]))
            openqasm += "measure q[{0}] -> cr[{1}];\n".format(str(qubit_conversion[q]),
                                                              str(num_IMs_used + qubit_conversion[q]))

        # Replace ECR placeholder
        ecr_replace_str = ""
        if 'ecr' in openqasm:
            ecr_replace_str = "gate rzx(param0) q0,q1 { h q1; cx q0,q1; rz(param0) q1; cx q0,q1; h q1; }\n"
            ecr_replace_str += "gate ecr q0,q1 { rzx(pi/4) q0,q1; x q0; rzx(-pi/4) q0,q1; }\n\n"
        openqasm = openqasm.replace("ECRPLACEHOLDER", ecr_replace_str)

        return openqasm

    @_deprecate_fn('Model.probabilities or Model.sim.probs')
    def simulate(self, model, return_all_outcomes=False):
        """
        Compute the outcome probabilities of this Circuit using `model` as a model for the gates.

        The order of the outcome strings (e.g., '0100') is w.r.t. to the
        ordering of the qubits in the circuit. That is, the ith element of the
        outcome string corresponds to the qubit with label `self.line_labels[i]`.

        Parameters
        ----------
        model : Model
            A description of the gate and SPAM operations corresponding to the
            labels stored in this Circuit. If this model is over more qubits
            than the circuit, the output will be the probabilities for the qubits
            in the circuit marginalized, if possible over the other qubits. But, the
            simulation is over the full set of qubits in the model, and so the time
            taken for the simulation scales with the number of qubits in the model.
            For models where "spectator" qubits do not affect the qubits in this
            circuit (such as with perfect gates), more efficient simulations will
            be obtained by first creating a model only over the qubits in this
            circuit.

        return_all_outcomes : bool, optional
            Whether to include outcomes in the returned dictionary that have zero
            probability. When False, the threshold for discarding an outcome as z
            ero probability is 10^-12.

        Returns
        -------
        probs : dictionary
            A dictionary with keys equal to all (`return_all_outcomes` is True) or
            possibly only some (`return_all_outcomes` is False) of the possible
            outcomes, and values that are float probabilities.
        """
        # These results is a dict with strings of outcomes (normally bits) ordered according to the
        # state space ordering in the model.

        # A dict with outcomes (normally bits) ordered according to the POVM, which is ordered
        # according to the circuit's line labels when a default POVM label is generated (because
        # the default POVM will have the line labels of the circuit, and this will prompt generation
        # of a MarginalizedPOVM when possible, or an error when not).
        results = model.probabilities(self)

        # cull out zero probs when return_all_outcomes is False
        if return_all_outcomes is False:
            return _ld.OutcomeLabelDict([(outcome, pr) for outcome, pr in results.items() if abs(pr) > 1e-12])
        else:
            return results

    def done_editing(self):
        """
        Make this circuit read-only, so that it can be hashed (e.g. used as a dictionary key).

        This is done automatically when attempting to hash a :class:`Circuit`
        for the first time, so there's calling this function can usually be
        skipped (but it's good for code clarity).

        Returns
        -------
        None
        """
        if self._static:
            return
        self._static = True
        self._labels = _sort_layer_labels(self._labels)
        self._hashable_tup = self.tup
        self._hash = hash(self._hashable_tup)
        if 'lanes' in self.saved_auxinfo:
            self.saved_auxinfo['lanes'] = {}
        return


class CompressedCircuit(object):
    """
    A "compressed" Circuit that requires less disk space.

    The tuple of circuit layers is compressed using a custom algorithm which looks for
    repeated portions of the circuit.

    One place where CompressedCircuit objects can be useful is when saving
    large lists of long operation sequences in some non-human-readable format (e.g.
    pickle).  CompressedCircuit objects *cannot* be used in place of
    Circuit objects within pyGSTi, and so are *not* useful when manipulating
    and running algorithms which use operation sequences.

    Parameters
    ----------
    circuit : Circuit
        The operation sequence object which is compressed to create
        a new CompressedCircuit object.

    min_len_to_compress : int, optional
        The minimum length string to compress.  If len(circuit)
        is less than this amount its tuple is returned.

    max_period_to_look_for : int, optional
        The maximum period length to use when searching for periodic
        structure within circuit.  Larger values mean the method
        takes more time but could result in better compressing.
    """

    def __init__(self, circuit: Circuit, min_len_to_compress:int=20, max_period_to_look_for:int=20):
        """
        Create a new CompressedCircuit object

        Parameters
        ----------
        circuit : Circuit
            The operation sequence object which is compressed to create
            a new CompressedCircuit object.

        min_len_to_compress : int
            The minimum length string to compress.  If len(circuit)
            is less than this amount its tuple is returned.

        max_period_to_look_for : int
            The maximum period length to use when searching for periodic
            structure within circuit.  Larger values mean the method
            takes more time but could result in better compressing.
        """
        if not isinstance(circuit, Circuit):
            raise ValueError("CompressedCircuits can only be created from existing Circuit objects")
        self._tup = CompressedCircuit.compress_op_label_tuple(
            circuit.layertup, min_len_to_compress, max_period_to_look_for)
        self._line_labels = circuit._line_labels
        self._occurrence_id = circuit.occurrence

    def __getstate__(self):
        return self.__dict__

    def __setstate__(self, state_dict: dict):
        for k, v in state_dict.items():
            if k == 'tup':
                self._tup = state_dict['tup']  # backwards compatibility
            elif k in ('str', '_str'):
                continue  # ignore legacy cached string so stale caches cannot resurrect
            else:
                if k == "line_labels": k = "_line_labels"  # add underscore
                self.__dict__[k] = v
        if '_line_labels' not in state_dict and "line_labels" not in state_dict:
            self._line_labels = (POVM_TARGET_DEFER,)

    def expand(self) -> Circuit:
        """
        Expands this compressed operation sequence into a Circuit object.

        Returns
        -------
        Circuit
        """
        tup = CompressedCircuit.expand_op_label_tuple(self._tup)
        occurrence = self._occurrence_id if hasattr(self, '_occurrence_id') else None  # backward compatibility
        return Circuit(tup, self._line_labels, editable=False, stringrep=None,
                       check=False, occurrence=occurrence)

    @staticmethod
    def _get_num_periods(circuit, period_len: int) -> int:
        n = 0
        if len(circuit) < period_len: return 0
        while circuit[0:period_len] == circuit[n * period_len:(n + 1) * period_len]:
            n += 1
        return n

    @staticmethod
    def compress_op_label_tuple(circuit: Union[Circuit, tuple], min_len_to_compress:int=20, max_period_to_look_for:int=20):
        """
        Compress a operation sequence.

        The result is tuple with a special compressed- gate-string form form
        that is not useable by other GST methods but is typically shorter
        (especially for long operation sequences with a repetitive structure)
        than the original operation sequence tuple.

        Parameters
        ----------
        circuit : tuple of operation labels or Circuit
            The operation sequence to compress.

        min_len_to_compress : int
            The minimum length string to compress.  If len(circuit)
            is less than this amount its tuple is returned.

        max_period_to_look_for : int
            The maximum period length to use when searching for periodic
            structure within circuit.  Larger values mean the method
            takes more time but could result in better compressing.

        Returns
        -------
        tuple
            The compressed (or raw) operation sequence tuple.
        """
        circuit = tuple(circuit)  # converts from Circuit or list to tuple if needed
        L = len(circuit)
        if L < min_len_to_compress: return tuple(circuit)
        compressed = ["CCC"]  # list for appending, then make into tuple at the end
        start = 0
        while start < L:
            #print "Start = ",start
            score = _np.zeros(max_period_to_look_for + 1, 'd')
            numperiods = _np.zeros(max_period_to_look_for + 1, _np.int64)
            for periodLen in range(1, max_period_to_look_for + 1):
                n = CompressedCircuit._get_num_periods(circuit[start:], periodLen)
                if n == 0: score[periodLen] = 0
                elif n == 1: score[periodLen] = 4.1 / periodLen
                else: score[periodLen] = _np.sqrt(periodLen) * n
                numperiods[periodLen] = n
            bestPeriodLen = _np.argmax(score)
            n = numperiods[bestPeriodLen]
            bestPeriod = circuit[start:start + bestPeriodLen]
            #print "Scores = ",score
            #print "num per = ",numperiods
            #print "best = %s ^ %d" % (str(bestPeriod), n)
            assert(n > 0 and bestPeriodLen > 0)
            if start > 0 and n == 1 and compressed[-1][1] == 1:
                compressed[-1] = (compressed[-1][0] + bestPeriod, 1)
            else:
                compressed.append((bestPeriod, n))
            start = start + bestPeriodLen * n

        return tuple(compressed)

    @staticmethod
    def expand_op_label_tuple(compressed_op_labels):
        """
        Expand a compressed tuple (created with :meth:`compress_op_label_tuple`) into a tuple of operation labels.

        Parameters
        ----------
        compressed_op_labels : tuple
            a tuple in the compressed form created by
            compress_op_label_tuple(...).

        Returns
        -------
        tuple
            A tuple of operation labels specifying the uncompressed operation sequence.
        """
        if len(compressed_op_labels) == 0: return ()
        if compressed_op_labels[0] != "CCC": return compressed_op_labels
        expandedString = []
        for (period, n) in compressed_op_labels[1:]:
            expandedString += period * n
        return tuple(expandedString)


class SeparatePOVMCircuit(object):
    """
    Separately holds a POVM-less :class:`Circuit` object, a POVM label, and a list of effect labels.

    This is often used to hold "expanded" circuits whose instrument labels have been replaced with
    specific instrument members and whose POVMs have similarly been "expanded" except that we keep
    the entire expanded POVM together in this one data structure.  (There's no especially good reason
    for this other than practicality - that since almost *all* circuits end with a POVM, holding each
    POVM outcome (effect) separately would be very wasteful.
    """
    def __init__(self, circuit_without_povm: Circuit, povm_label, effect_labels):
        self.circuit_without_povm = circuit_without_povm
        self._povm_label = povm_label
        self._effect_labels = effect_labels
        self._full_effect_labels = tuple([(self.povm_label + "_" + el) for el in self._effect_labels])

    @property
    def full_effect_labels(self):
        return self._full_effect_labels

    @property
    def effect_labels(self):
        return self._effect_labels

    @property
    def povm_label(self):
        return self._povm_label

    @effect_labels.setter
    def effect_labels(self, value):
        self._effect_labels = value
        self._full_effect_labels = tuple([(self._povm_label + "_" + el) for el in value])

    @povm_label.setter
    def povm_label(self, value):
        self._povm_label = value
        self._full_effect_labels = tuple([(value + "_" + el) for el in self._effect_labels])

    @full_effect_labels.setter
    def full_effect_labels(self, value):
        self._full_effect_labels = value

    def __len__(self):
        return len(self.circuit_without_povm)  # don't count POVM in length, so slicing works as expected

    def __getitem__(self, index):
        return SeparatePOVMCircuit(self.circuit_without_povm[index], self.povm_label, self.effect_labels)

    def __lt__(self, other):  # so we can sort a list of SeparatePOVMCircuits
        return self.circuit_without_povm < other.circuit_without_povm

    def __str__(self):
        return "SeparatePOVM(" + self.circuit_without_povm.str + "," \
            + str(self.povm_label) + "," + str(self.effect_labels) + ")"

