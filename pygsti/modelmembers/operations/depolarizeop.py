"""
The DepolarizeOp class and supporting functionality.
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

from typing import Tuple, TYPE_CHECKING

import numpy as _np

from pygsti.tools.legacytools import deprecate as _deprecate
from pygsti.tools.legacytools import TERM_SIM_DEPRECATION_MESSAGE as _TERM_SIM_DEPRECATION_MESSAGE
from pygsti.modelmembers.operations.stochasticop import StochasticNoiseOp as _StochasticNoiseOp
from pygsti.baseobjs import statespace as _statespace
from pygsti.baseobjs.basis import Basis as _Basis
from pygsti.tools._static_tls import import_torch as _import_torch

if TYPE_CHECKING:
    import torch as _torch


class DepolarizeOp(_StochasticNoiseOp):
    """
    A depolarizing channel.

    Parameters
    ----------
    state_space : StateSpace, optional
        The state space for this operation.

    basis : Basis or {'pp','gm','qt'}, optional
        The basis to use, defining the "principle axes"
        along which there is stochastic noise.  While strictly unnecessary
        since all complete bases yield the same operator, this affects the
        underlying :class:`StochasticNoiseOp` and so is given as an option
        to the user.

    evotype : Evotype or str, optional
        The evolution type.  The special value `"default"` is equivalent
        to specifying the value of `pygsti.evotypes.Evotype.default_evotype`.

    initial_rate : float, optional
        the initial error rate.

    seed_or_state : float or RandomState, optional
            Random seed for RandomState (or directly provided RandomState)
            for sampling stochastic superoperators with the 'chp' evotype.
    """
    def __init__(self, state_space, basis="PP", evotype="default", initial_rate=0, seed_or_state=None):
        #TODO - need to fix CHP basis dimension issue (dim ~= statevec but acts as density mx)
        #if evotype == 'chp':
        #    assert (basis == 'pp'), "Only Pauli basis is allowed for 'chp' evotype"
        #    # For chp (and statevec, etc), want full superoperator basis
        #    basis = _Basis.cast(basis, 2**dim, sparse=False)
        #else:
        state_space = _statespace.StateSpace.cast(state_space)
        self.basis = _Basis.cast(basis, state_space.dim, sparse=False)

        num_rates = self.basis.size - 1
        initial_sto_rates = [initial_rate / num_rates] * num_rates
        _StochasticNoiseOp.__init__(self, state_space, basis=self.basis, evotype=evotype,
                                    initial_rates=initial_sto_rates, seed_or_state=seed_or_state)

        # For DepolarizeOp, set params to only first element
        self.params = _np.array([self.params[0]])
        self._paramlbls = _np.array(["common stochastic error rate for depolarization"], dtype=object)

    def _rates_to_params(self, rates):
        """Note: requires rates to all be the same"""
        assert(all([rates[0] == r for r in rates[1:]]))
        return _np.array([_np.sqrt(rates[0])], 'd')

    def _params_to_rates(self, params):
        return _np.array([params[0]**2] * (self.basis.size - 1), 'd')

    def stateless_data(self, real_dtype: _torch.dtype, device: _torch.Device) -> Tuple[_torch.Tensor, _torch.Tensor]:
        """
        Returns `(constant, linear)`: the superoperator at zero error rate, and the sum of every
        rate's contribution, so that the operation's superoperator is `constant + rate * linear`
        where `rate` is the common value of all the stochastic rates.
        """
        _torch = _import_torch()
        constant, linear_terms = self._torch_superops()
        linear = _np.zeros_like(constant)
        for term in linear_terms:  # summed one at a time: the stack would hold dim**2 - 1 superoperators
            linear += term
        t_constant = _torch.from_numpy(constant).to(dtype=real_dtype, device=device)
        t_linear = _torch.from_numpy(linear).to(dtype=real_dtype, device=device)
        return (t_constant, t_linear)

    @staticmethod
    def torch_base(sd: Tuple[_torch.Tensor, _torch.Tensor], t_param: _torch.Tensor) -> _torch.Tensor:
        """Differentiable superoperator from the parameter tensor; the common rate is the parameter squared."""
        t_constant, t_linear = sd
        t_rate = t_param[0] ** 2
        return t_constant + t_rate * t_linear

    def _get_rate_poly_dicts(self):
        """ Return a list of dicts, one per rate, expressing the
            rate as a polynomial of the local parameters (tuple
            keys of dicts <=> poly terms, e.g. (1,1) <=> x1^2)

            .. deprecated:: 0.11
                Exists solely to support the deprecated `TermForwardSimulator`; will be removed
                in pyGSTi 0.12.  See https://github.com/sandialabs/pyGSTi/issues/916.
            """
        return [{(0, 0): 1.0} for i in range(self.basis.size - 1)]  # rates are all just param0 squared

    @property
    @_deprecate(message=_TERM_SIM_DEPRECATION_MESSAGE, suppress_nested=True)
    def total_term_magnitude_deriv(self):
        """
        The derivative of the sum of *all* this operator's terms.

        .. deprecated:: 0.11
            Exists solely to support the deprecated `TermForwardSimulator`; will be removed
            in pyGSTi 0.12.  See https://github.com/sandialabs/pyGSTi/issues/916.

        Computes the derivative of the total (sum) of the magnitudes of all this
        operator's terms with respect to the operators (local) parameters.

        Returns
        -------
        numpy array
            An array of length self.num_params
        """
        # abs(rate) = rate = param_0**2, and there are basis.size-1 of them,
        # so d( sum(abs(rates)) )/dparam_0 = 2*(basis.size-1)*param_0
        return 2 * (self.basis.size - 1) * self.to_vector()

    def to_memoized_dict(self, mmg_memo):
        """Create a serializable dict with references to other objects in the memo.

        Parameters
        ----------
        mmg_memo: dict
            Memo dict from a ModelMemberGraph, i.e. keys are object ids and values
            are ModelMemberGraphNodes (which contain the serialize_id). This is NOT
            the same as other memos in ModelMember (e.g. copy, allocate_gpindices, etc.).

        Returns
        -------
        mm_dict: dict
            A dict representation of this ModelMember ready for serialization
            This must have at least the following fields:
            module, class, submembers, params, state_space, evotype
            Additional fields may be added by derived classes.
        """
        mm_dict = super().to_memoized_dict(mmg_memo)

        del mm_dict['rates']
        num_rates = self.basis.size - 1
        mm_dict['strength'] = self.params[0]**2 * num_rates

        return mm_dict

    @classmethod
    def _from_memoized_dict(cls, mm_dict, serial_memo):
        state_space = _statespace.StateSpace.from_nice_serialization(mm_dict['state_space'])
        basis = _Basis.from_nice_serialization(mm_dict['basis'])
        return cls(state_space, basis, mm_dict['evotype'], mm_dict['strength'], seed_or_state=None)
        # Note: we currently don't serialize random seed/state - that gets reset w/serialization

    def __str__(self):
        s = "Depolarize noise operation map with dim = %d, num params = %d\n" % \
            (self.dim, self.num_params)
        s += 'Strength: %s\n' % (self.params**2 * (self.basis.size - 1))
        return s

    def _oneline_contents(self):
        """ Summarizes the contents of this object in a single line.  Does not summarize submembers. """
        return 'strength: %s' % (self.params**2 * (self.basis.size - 1))
