# ***************************************************************************************************
# Copyright 2025 National Technology & Engineering Solutions of Sandia, LLC (NTESS).
# Under the terms of Contract DE-NA0003525 with NTESS, the U.S. Government retains certain rights
# in this software.
# Licensed under the Apache License, Version 2.0 (the "License"); you may not use this file except
# in compliance with the License.  You may obtain a copy of the License at
# http://www.apache.org/licenses/LICENSE-2.0 or in the LICENSE file in the root pyGSTi directory.
# ***************************************************************************************************

import numpy as _np

from collections.abc import Container as _Container
from pygsti.circuits import Circuit as _Circuit, CircuitList as _CircuitList
from pygsti.baseobjs.label import Label as _Label

from typing import Union, Literal

BinningStrategy = Union[
    int, Literal['auto-int'], Literal['auto'], Literal['fd'], Literal['doane'], Literal['scott'], Literal['stone'], Literal['sturges']
]
LengthTransformer = Union[
    Literal['log'], Union[Literal['none'], None], _np.ufunc
]

def histonested_circuitlists(
        circuits: Union[_CircuitList, list[_Circuit]],
        bins: BinningStrategy = 'auto-int',
        trans: LengthTransformer = 'log'
    ) -> list[list[_Circuit]]:
    """
    This is a helper function for building CircuitListsDesign objects with certain
    nested structures. If `clists` is the output of this function, then the induced
    design is canonically

        d = CircuitListsDesign(clists nested=True, remove_duplicates=True).

    If `circuits` contained no duplicates, then we'll have
     
         set(circuits) == set(d.all_circuits_needing_data).
    """
    assert len(circuits) > 0
    lengths = _np.array([len(c) + 1 for c in circuits])
    if isinstance(bins, str) and 'auto' in bins and 'int' in bins: # type: ignore
        bins = int(_np.log2(_np.max(lengths)))
    if isinstance(trans, _np.ufunc):
        lengths = trans(lengths)
    elif trans == 'log':
        lengths = _np.log2(lengths)
    elif (trans != 'none') and (trans is not None):
        raise ValueError(f'Argument `trans` had unsupported value, {trans}.')
    # get bin edges from numpy, then drop empty bins.
    counts, edges = _np.histogram(lengths, bins)
    edges = _np.concatenate([[edges[0]], edges[1:][counts > 0]])
    assignments = _np.digitize(lengths, edges)
    assignments -= 1
    # edges[ assignments[j] ] <= lengths[j] < edges[ assignments[j]+1 ]
    num_bins = edges.size - 1
    circuit_lists = [list() for _ in range(num_bins)]
    for j, c in zip(assignments, circuits):
        for i in range(j, num_bins):
            circuit_lists[i].append(c)
    return circuit_lists


def logspaced_prefix_circuits(
    c: _Circuit,
    povms_to_keep: Union[_Container[Union[str, _Label]], None] = None,
    base: Union[int, float] = 2,
    editable: bool = False
) -> list[_Circuit]:
    """Return successively shorter prefixes, retaining a trailing POVM on each.

    By default a final layer whose name starts with `M` is a POVM. Supply a
    collection of names or exact labels to override this, or an empty collection
    to prefix all layers. The POVM is excluded from the prefix length.
    """
    assert base > 1
    circuits = [c.copy(editable=editable)]
    layers = c.layertup
    if not layers:
        return circuits

    last = layers[-1]
    if povms_to_keep is None:
        keep = last.name.startswith('M')
    else:
        keep = last in povms_to_keep or last.name in povms_to_keep
    suffix = (last,) if keep else ()
    length = int((len(layers) - len(suffix)) // base)
    while length > 0:
        prefix = _Circuit(layers[:length] + suffix, line_labels=c.line_labels,
                          editable=editable, expand_subcircuits=False)
        circuits.append(prefix)
        length = int(length // base)
    return circuits
