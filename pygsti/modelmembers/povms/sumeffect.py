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

import numpy as _np

from pygsti.modelmembers import modelmember as _modelmember
from pygsti.modelmembers.povms.complementeffect import ComplementPOVMEffect as _ComplementPOVMEffect
from pygsti.modelmembers.povms.composedeffect import ComposedPOVMEffect as _ComposedPOVMEffect
from pygsti.modelmembers.povms.conjugatedeffect import ConjugatedStatePOVMEffect as _ConjugatedStatePOVMEffect
from pygsti.modelmembers.povms.tensorprodeffect import TensorProductPOVMEffect as _TensorProductPOVMEffect
from pygsti.modelmembers.states.fullstate import FullState as _FullState
from pygsti.tools import slicetools as _slct


def _fill_member_vector(member, target_gpindices, v):
    if isinstance(member, (_ComplementPOVMEffect, _TensorProductPOVMEffect)):
        for sub in member.submembers():
            _fill_member_vector(sub, target_gpindices, v)
    else:
        local_inds = _modelmember._decompose_gpindices(target_gpindices, member.gpindices)
        if _slct.length(local_inds) > 0:
            v[local_inds] = member.to_vector()


class SumPOVMEffect(_ConjugatedStatePOVMEffect):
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

        rep = first.effect_vec._rep if isinstance(first, _ComposedPOVMEffect) else first._rep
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
        for e in self.summed_effects:
            _fill_member_vector(e, self.gpindices, v)
        return v

    def from_vector(self, v, close=False, dirty_value=True):
        """
        Reconstruct the summed effect vector after parent effects have been updated.
        """
        for e in self.summed_effects:
            if isinstance(e, _TensorProductPOVMEffect):
                e._rep.factor_effects_have_changed()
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

    def _is_similar(self, other, rtol, atol):
        return len(self.summed_effects) == len(other.summed_effects)

    @classmethod
    def _from_memoized_dict(cls, mm_dict, serial_memo):
        effects = [serial_memo[i] for i in mm_dict['submembers']]
        return cls(effects)
