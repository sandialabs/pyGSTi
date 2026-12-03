"""
Defines the CircuitList class, for holding meta-data alongside a list or tuple of Circuits.
"""
# ***************************************************************************************************
# Copyright 2015, 2019, 2025 National Technology & Engineering Solutions of Sandia, LLC (NTESS).
# Under the terms of Contract DE-NA0003525 with NTESS, the U.S. Government retains certain rights
# in this software.
# Licensed under the Apache License, Version 2.0 (the "License"); you may not use this file except
# in compliance with the License.  You may obtain a copy of the License at
# http://www.apache.org/licenses/LICENSE-2.0 or in the LICENSE file in the root pyGSTi directory.
# ***************************************************************************************************
from __future__ import annotations
from typing import Optional, Union
import copy as _copy
import uuid as _uuid
import numpy as _np

from pygsti.baseobjs.nicelyserializable import NicelySerializable as _NicelySerializable
from pygsti.baseobjs.label import Label as _Label
from pygsti.circuits.circuit import Circuit as _Circuit
from pygsti.tools import listtools as _lt

class CircuitList(_NicelySerializable):
    """
    A UNMUTABLE list (a tuple) of :class:`Circuit` objects and associated metadata.

    Since a CircuitList is unmutable and the circuits must be castable to a `Circuit`
    and `CircuitList` is not castable to a `Circuit`, X[i] != `CircuitList`. Thus, there
    should not be a case that recursive case with `CircuitList`.

    Parameters
    ----------
    circuits : list
        The list of circuits that constitutes the primary data held by this object.

    op_label_aliases : dict, optional
        Dictionary of circuit meta-data whose keys are operation label "aliases"
        and whose values are circuits corresponding to what that operation label
        should be expanded into before querying the dataset.  Defaults to the
        empty dictionary (no aliases defined).  e.g. op_label_aliases['Gx^3'] =
        pygsti.baseobjs.Circuit(['Gx','Gx','Gx'])

    circuit_weights : numpy.ndarray, optional
        If not None, an array of per-circuit weights (of length equal to the number of
        circuits) that are typically used to multiply the counts extracted for each circuit.

    name : str, optional
        An optional name for this list, used for status messages.
    """

    @classmethod
    def cast(cls, circuits: Union[CircuitList, list[_Circuit.Castable]]):
        """
        Convert (if needed) an object into a :class:`CircuitList`.

        Parameters
        ----------
        circuits : list or CircuitList
            The object to convert.

        Returns
        -------
        CircuitList
        """
        if isinstance(circuits, CircuitList):
            return circuits
        return cls(circuits)

    def __init__(self, circuits: list[_Circuit.Castable],
                 op_label_aliases: Optional[dict[_Label, _Circuit]]=None,
                 circuit_rules: Optional[list[tuple]]=None,
                 circuit_weights:Optional[list]=None, name:Optional[str]=None):
        """
        Create a CircuitList.

        Parameters
        ----------
        circuits : list
            The list of circuits that constitutes the primary data held by this object.

        op_label_aliases : dict, optional
            Dictionary of circuit meta-data whose keys are operation label "aliases"
            and whose values are circuits corresponding to what that operation label
            should be expanded into before querying the dataset.  Defaults to the
            empty dictionary (no aliases defined).  e.g. op_label_aliases['Gx^3'] =
            pygsti.baseobjs.Circuit(['Gx','Gx','Gx'])

        circuit_rules : list, optional
            A list of `(find,replace)` 2-tuples which specify circuit-label replacement
            rules.  Both `find` and `replace` are tuples of operation labels (or `Circuit` objects).

        circuit_weights : numpy.ndarray, optional
            If not None, an array of per-circuit weights (of length equal to the number of
            circuits) that are typically used to multiply the counts extracted for each circuit.

        name : str, optional
            An optional name for this list, used for status messages.
        """
        super().__init__()
        self._circuits = tuple(map(_Circuit.cast, circuits))  # *static* container - can't add/append
        self.op_label_aliases = op_label_aliases
        self.circuit_rules = circuit_rules
        self.circuit_weights = circuit_weights
        self.name = name  # an optional name for this circuit list
        self.uuid = _uuid.uuid4()  # like a persistent id(), useful for persistent (file) caches

    def _to_nice_serialization(self):  # memo holds already serialized objects
        from pygsti.io.writers import convert_circuits_to_strings as _convert_circuits_to_strings
        state = super()._to_nice_serialization()
        state.update({'name': self.name,
                      'op_label_aliases': _convert_circuits_to_strings(self.op_label_aliases),
                      'circuit_rules': _convert_circuits_to_strings(self.circuit_rules),
                      'circuits': [c.str for c in self._circuits],
                      'circuit_weights': list(self.circuit_weights) if (self.circuit_weights is not None) else None,
                      'uuid': str(self.uuid)
                      })
        return state

    @classmethod
    def _from_nice_serialization(cls, state):  # memo holds already de-serialized objects
        from pygsti.io.readers import convert_strings_to_circuits as _convert_strings_to_circuits
        from pygsti.io import stdinput as _stdinput
        std = _stdinput.StdInputParser()
        circuits = [std.parse_circuit(s, create_subcircuits=not _Circuit.default_expand_subcircuits)
                    for s in state['circuits']]
        circuit_weights = _np.array(state['circuit_weights'], 'd') if (state['circuit_weights'] is not None) else None
        op_label_aliases = _convert_strings_to_circuits(state['op_label_aliases'])
        circuit_rules = _convert_strings_to_circuits(state['circuit_rules'])
        ret = cls(circuits, op_label_aliases, circuit_rules, circuit_weights, state['name'])
        ret.uuid = _uuid.UUID(state['uuid'])
        return ret

    # Mimic list / tuple
    def __len__(self):
        return len(self._circuits)

    def __getitem__(self, index):
        return self._circuits[index]

    def __iter__(self):
        yield from self._circuits

    def apply_aliases(self):
        """
        Applies any operation-label aliases to this circuit list.

        Returns
        -------
        list
            A list of :class:`Circuit` objects.
        """
        return _lt.apply_aliases_to_circuits(self._circuits, self.op_label_aliases)

    def truncate(self, circuits_to_keep):
        """
        Builds a new circuit list containing only a given subset.

        This can be safer then just creating a new :class:`CircuitList`
        because it preserves the aliases, etc., of this list.

        Parameters
        ----------
        circuits_to_keep : list or set
            The circuits to retain in the returned circuit list.

        Returns
        -------
        CircuitList
        """
        new_circuits = list(filter(lambda c: c in set(circuits_to_keep), self._circuits))
        return CircuitList(new_circuits, self.op_label_aliases)  # don't transfer weights or name

    def truncate_to_dataset(self, dataset):
        """
        Builds a new circuit list containing only those elements in `dataset`.

        Parameters
        ----------
        dataset : DataSet
            The dataset to check.  Aliases are applied to the circuits in
            this circuit list before they are tested.

        Returns
        -------
        CircuitList
        """
        ret = _copy.deepcopy(self)  # so this works on derived classes too (e.g. PlaquetteGridCircuitStructure)
        if dataset is None: return ret

        ret.circuit_weights = ret.name = None  # don't transfer weights or name
        dataset_circuits = set(dataset.keys())
        circuits_in_dataset = [c for c, aliased_c in zip(self._circuits, self.apply_aliases())
                               if aliased_c in dataset_circuits]
        return ret.truncate(circuits_in_dataset)  # uses truncate method, potentially of derived class

    def __hash__(self):
        if self.uuid is not None:
            return hash(self.uuid)
        else:
            raise TypeError('Use digest hash')

    def __eq__(self, other):
        #Compare with non-CircuitLists as lists
        if isinstance(other, CircuitList):
            return self.uuid == other.uuid
        else:
            return self._circuits == other

    def __setstate__(self, state_dict):
        self.__dict__.update(state_dict)
        if 'uuid' not in state_dict:  # backward compatibility
            self.uuid = _uuid.uuid4()  # create a new uuid

    def elementvec_to_array(self, elementvec, layout, mergeop="sum"):
        """
        Form an array of values corresponding to this CircuitList from an element vector.

        An element vector holds individual-outcome elements (e.g. the bulk probabilities
        computed by a model).

        Parameters
        ----------
        elementvec : numpy array
            An array containing the values to use when constructing a
            matrix of values for this CircuitList. This array may contain more
            values than are needed by this CircuitList.  Indices into this array
            are given by `elindices_lookup`.

        layout : CircuitOutcomeProbabilityArrayLayout
            The layout of `elementvec`, giving the mapping between its elements and
            circuit outcomes.

        mergeop : "sum" or format string, optional
            Dictates how to combine the `elementvec` components corresponding to a single
            plaquette entry (circuit).  If "sum", the returned array contains summed
            values.  If a format string, e.g. `"%.2f"`, then the so-formatted components
            are joined together, and the resulting array contains string (object-type) entries.

        Returns
        -------
        numpy array
        """
        
        if mergeop == "sum":
                ret = _np.nan * _np.ones(len(self), 'd')
                for i,ckt in enumerate(self._circuits):
                    ret[i] = sum(elementvec[layout.indices(ckt)])
        elif '%' in mergeop:
            fmt = mergeop
            ret = _np.nan * _np.ones(len(self), dtype=_np.object_)
            for i,ckt in enumerate(self._circuits):
                ret[i] = "".join(["NaN" if _np.isnan(x) else
                                    (fmt % x) for x in elementvec[layout.indices(ckt)]])
        else:
            raise ValueError("Invalid `mergeop` arg: %s" % str(mergeop))
        
        return ret

    def tensor_circuits(self, other_circuitlist: CircuitList, new_name: Optional[str]=None):
        """
        Given two `CircuitList` objects, X(=self) and Y(=other_circuitlist), of the same length,
        combine the two of them so that every `Circuit` within X is tensored with the 
        corresponding `Circuit` in Y.

        Returns:
            `CircuitList` with the subcircuits tensored together.

        Notes
        -----
        TODO: Remove this function or change its behavior to something more useful.
        """
        if isinstance(other_circuitlist, _Circuit):
            raise TypeError("Cannot tensor a CircuitList with a Circuit. You must provide a CircuitList.")

        if len(self._circuits) != len(other_circuitlist._circuits):
            raise ValueError('Cannot tensor CircuitLists of different lengths.')

        circuits = []
        for c1, c2 in zip(self._circuits, other_circuitlist._circuits):
            if len(c1) != len(c2):
                raise ValueError("Cannot tensor circuits of different lengths.")
            circuits.append(c1.tensor_circuit(c2))

        out = CircuitList(circuits, name=new_name)
        return out
