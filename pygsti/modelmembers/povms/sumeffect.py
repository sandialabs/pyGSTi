"""
The SumPOVMEffect class and supporting functionality.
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
from typing import Any, Sequence, Tuple, TYPE_CHECKING
if TYPE_CHECKING:
    import torch as _torch

import numpy as _np

from pygsti.baseobjs.statespace import StateSpace as _StateSpace
from pygsti.evotypes.basereps import StateRep as _StateRep
from pygsti.modelmembers.povms.effect import POVMEffect as _POVMEffect
from pygsti.modelmembers import modelmember as _modelmember
from pygsti.modelmembers.povms.conjugatedeffect import ConjugatedStatePOVMEffect as _ConjugatedStatePOVMEffect
from pygsti.modelmembers.states.fullstate import FullState as _FullState
from pygsti.modelmembers.torchable import Torchable as _Torchable
from pygsti.tools import slicetools as _slct
from pygsti.tools._static_tls import import_torch as _import_torch


def _fill_leaf_member_vectors(member, target_gpindices, v, seen):
    """Populate `v` from leaf submembers without calling `to_vector` on non-owning composite effects."""
    mid = id(member)
    if mid in seen:
        return
    seen.add(mid)
    local_inds = _modelmember._decompose_gpindices(target_gpindices, member.gpindices)
    if _slct.length(local_inds) == 0:
        return
    subs = member.submembers()
    if subs:
        for sub in subs:
            _fill_leaf_member_vectors(sub, target_gpindices, v, seen)
    else:
        v[local_inds] = member.to_vector()


class _IncoherentSumRep:
    """Evaluate a coarse-grained outcome on a pure state via the Born rule for each summand."""

    effects: tuple[_POVMEffect, ...]
    state_space: _StateSpace

    def __init__(self, effects: Sequence[_POVMEffect]) -> None:
        self.effects = tuple(effects)
        self.state_space = effects[0].state_space

    def probability(self, state: _StateRep) -> float:
        return sum(effect._rep.probability(state) for effect in self.effects)


class IncoherentSumPOVMEffect(_POVMEffect):
    """Sum of pure-state measurement effects, which need not itself be rank one."""

    _rep: _IncoherentSumRep

    def __init__(self, effects: Sequence[_POVMEffect]) -> None:
        super().__init__(_IncoherentSumRep(effects), effects[0].evotype)
        self.init_gpindices()

    @classmethod
    def _from_memoized_dict(cls, mm_dict: dict, serial_memo: dict) -> IncoherentSumPOVMEffect:
        return cls([serial_memo[i] for i in mm_dict['submembers']])

    def submembers(self) -> tuple[_POVMEffect, ...]:
        return self._rep.effects

    @property
    def num_params(self) -> int:
        return len(self.gpindices_as_array())

    def to_vector(self) -> _np.ndarray:
        vector = _np.empty(self.num_params, 'd')
        seen = set()
        for effect in self.submembers():
            _fill_leaf_member_vectors(effect, self.gpindices, vector, seen)
        return vector

    def from_vector(self, v: _np.ndarray, close: bool = False, dirty_value: bool = True) -> None:
        for effect, indices in zip(self.submembers(), self._submember_rpindices):
            effect.from_vector(v[indices], close, dirty_value)
        self.dirty = dirty_value


class SumPOVMEffect(_ConjugatedStatePOVMEffect, _Torchable):
    """
    A parameterized POVM effect vector equal to the sum of a list of parent POVM effects.

    Used by :class:`MarginalizedPOVM` so that marginalized (subset) POVM effects retain
    their parent POVM's parameters, parameter updates, and derivatives rather than
    collapsing into static vectors.

    Parameters
    ----------
    effects : list of POVMEffect
        The parameterized POVM effect vectors to sum.
    """

    def __init__(self, effects, called_from_reduce=False):
        assert len(effects) > 0, "SumPOVMEffect requires at least one effect to sum!"
        self.summed_effects = list(effects)
        first = self.summed_effects[0]
        evotype = first._evotype
        state_space = first.state_space

        rep = getattr(first, 'effect_vec', first)._rep
        basis = getattr(first, '_basis', getattr(rep, 'basis', None))
        summed_vec = sum(e.to_dense() for e in self.summed_effects)
        state = _FullState(summed_vec, basis, evotype, state_space)

        _ConjugatedStatePOVMEffect.__init__(self, state, called_from_reduce=True)
        if not called_from_reduce:
            parent = next((e.parent for e in self.summed_effects if e.parent is not None), None)
            if parent is not None and all(e.gpindices_are_allocated(parent) for e in self.summed_effects):
                num_new = self.allocate_gpindices(0, parent)
                assert num_new == 0, f"SumPOVMEffect unexpectedly allocated {num_new} new parameters!"
            else:
                self.init_gpindices()
        else:
            self.allocate_gpindices(10000, None, submembers_already_allocated=True)
        self._construct_vector()

    def _construct_vector(self):
        base1d = self.state._ptr
        base1d.flags.writeable = True
        base1d[:] = sum(e.to_dense() for e in self.summed_effects)
        base1d.flags.writeable = False
        self._ptr_has_changed()

    def submembers(self):
        """
        Get the ModelMember-derived objects contained in this one.
        """
        return self.summed_effects

    @property
    def num_params(self):
        return len(self.gpindices_as_array())

    def to_vector(self):
        v = _np.empty(self.num_params, 'd')
        seen = set()
        for e in self.summed_effects:
            _fill_leaf_member_vectors(e, self.gpindices, v, seen)
        return v

    def from_vector(self, v, close=False, dirty_value=True):
        """
        Reconstruct the summed effect vector after parent effects have been updated.
        """
        self._construct_vector()
        self.dirty = dirty_value

    def deriv_wrt_params(self, wrt_filter=None):
        Np = len(self.gpindices_as_array())
        if Np == 0 or len(self.summed_effects) == 0:
            derivMx = _np.zeros((self.dim, 0), 'd')
        else:
            derivMx = _np.zeros((self.dim, Np), 'd')
            for e in self.summed_effects:
                local_inds = _modelmember._decompose_gpindices(self.gpindices, e.gpindices)
                if _slct.length(local_inds) > 0:
                    derivMx[:, local_inds] += e.deriv_wrt_params()
        if wrt_filter is None:
            return derivMx
        return _np.take(derivMx, wrt_filter, axis=1)

    def has_nonzero_hessian(self):
        return any(e.has_nonzero_hessian() for e in self.summed_effects)

    def hessian_wrt_params(self, wrt_filter1=None, wrt_filter2=None):
        Np = len(self.gpindices_as_array())
        hess = _np.zeros((self.dim, Np, Np), 'd')
        for e in self.summed_effects:
            if not e.has_nonzero_hessian():
                continue
            local_inds = _modelmember._decompose_gpindices(self.gpindices, e.gpindices)
            if _slct.length(local_inds) > 0:
                sub_h = e.hessian_wrt_params()
                ix = _np.ix_(range(self.dim), _slct.indices(local_inds), _slct.indices(local_inds))
                hess[ix] += sub_h
        if wrt_filter1 is not None:
            hess = _np.take(hess, wrt_filter1, axis=1)
        if wrt_filter2 is not None:
            hess = _np.take(hess, wrt_filter2, axis=2)
        return hess

    def stateless_data(self, real_dtype: _torch.dtype, device: _torch.Device) -> Tuple[Any, ...]:
        _torch = _import_torch()
        effect_data = []
        for eff in self.summed_effects:
            assert isinstance(eff, _Torchable), (
                f"SumPOVMEffect requires every summand effect to be Torchable; got {type(eff).__name__}"
            )
            local_inds = _modelmember._decompose_gpindices(self.gpindices, eff.gpindices)
            idx = _torch.as_tensor(_slct.to_array(local_inds), dtype=_torch.long, device=device)
            effect_data.append((type(eff), eff.stateless_data(real_dtype, device), idx))
        return (tuple(effect_data),)

    @staticmethod
    def torch_base(sd: Tuple[Any, ...], t_param: _torch.Tensor) -> _torch.Tensor:
        _torch = _import_torch()
        (effect_data,) = sd
        return _torch.stack([etype.torch_base(esd, t_param[idx]) for etype, esd, idx in effect_data]).sum(dim=0)

    def _is_similar(self, other, rtol, atol):
        return len(self.summed_effects) == len(other.summed_effects)

    @classmethod
    def _from_memoized_dict(cls, mm_dict, serial_memo):
        effects = [serial_memo[i] for i in mm_dict['submembers']]
        return cls(effects)
