"""
Defines the interface that ModelMembers must satisfy to be compatible with
the PyTorch-backed forward simulator in pyGSTi/forwardsims/torchfwdsim.py.
"""
#***************************************************************************************************
# Copyright 2024, National Technology & Engineering Solutions of Sandia, LLC (NTESS).
# Under the terms of Contract DE-NA0003525 with NTESS, the U.S. Government retains certain rights
# in this software.
# Licensed under the Apache License, Version 2.0 (the "License"); you may not use this file except
# in compliance with the License.  You may obtain a copy of the License at
# http://www.apache.org/licenses/LICENSE-2.0 or in the LICENSE file in the root pyGSTi directory.
#***************************************************************************************************


from __future__ import annotations
from typing import Tuple, TYPE_CHECKING, Optional, Any, Sequence

if TYPE_CHECKING:
    import torch as _torch

import numpy as _np
from pygsti.tools._static_tls import import_torch as _import_torch
from pygsti.modelmembers.modelmember import ModelMember
from pygsti.tools import slicetools as _slct


class NotTorchableError(TypeError):
    """
    Raised when a model member cannot be evaluated on the dense torch path.

    Parameters
    ----------
    reason : str
        What is wrong with the member at the end of `path`, as a sentence.

    path : sequence of str, optional
        Descriptions of the members leading to the one at fault, outermost first.
    """

    def __init__(self, reason: str, path: Sequence[str] = ()):
        self.reason = reason
        self.path = tuple(path)
        location = " > ".join(self.path)
        super().__init__(f"TorchForwardSimulator cannot simulate this model. {location}: {reason}")

    def inside(self, parent: str) -> NotTorchableError:
        """The same error, located one level further out, inside the member described by `parent`."""
        return NotTorchableError(self.reason, (parent,) + self.path)


def child_stateless_data(child: Any, real_dtype: _torch.dtype, device: _torch.Device, role: str) -> Tuple[Any, ...]:
    """
    `child.stateless_data(real_dtype, device)`, or a :class:`NotTorchableError` that says where
    in the model the problem is.

    Every `Torchable` that holds other members, and `TorchForwardSimulator` itself, descends
    through this function, so an error names the whole path from a model member's label down to
    the member that has no torch path.

    Parameters
    ----------
    child : ModelMember
        The member to descend into.

    real_dtype, device
        Passed to `child.stateless_data`.

    role : str
        What `child` is to its holder, e.g. `"factor 2"` or `"error map"`.
    """
    description = f"{role} ({type(child).__name__})"
    if not isinstance(child, Torchable):
        raise NotTorchableError(f"{type(child).__name__} is not Torchable, so it has no PyTorch implementation.",
                                (description,))
    try:
        return child.stateless_data(real_dtype, device)
    except NotTorchableError as e:
        raise e.inside(description) from None


class Torchable(ModelMember):

    def stateless_data(self, real_dtype: _torch.dtype, device: _torch.Device) -> Tuple[Any, ...]:
        """
        Return this ModelMember's data that is considered constant for purposes of model fitting.

        Note: the word "stateless" here is used in the sense of object-oriented programming.
        """
        raise NotImplementedError()

    @staticmethod
    def torch_base(sd : Tuple, t_param : _torch.Tensor) -> _torch.Tensor:
        """
        Suppose "obj" is an instance of some Torchable subclass. If we compute

            vec = obj.to_vector()
            t_param = torch.from_numpy(vec)
            sd = obj.stateless_data(torch.float64, 'cpu')
            t = type(obj).torch_base(sd, t_param)

        then t will be a PyTorch Tensor that represents "obj" in a canonical numerical way.

        The meaning of "canonical" is implementation dependent. If type(obj) implements
        the ``.base`` attribute, then a reasonable implementation will probably satisfy

            np.allclose(obj.base, t.numpy()).
        """
        raise NotImplementedError()


class StaticTorchable(Torchable):
    """
    Mixin for static (non-parameterized) operations and states on the dense torch path.

    A static member contributes a constant and has no free parameters, so its `torch_base` simply
    returns the baked-in array and ignores the (empty) parameter slice. That array is whatever
    `to_dense('HilbertSchmidt')` returns: a superoperator matrix for an operation, a super-ket
    vector for a state.
    """

    def stateless_data(self, real_dtype: _torch.dtype, device: _torch.Device) -> Tuple[_torch.Tensor]:
        _torch = _import_torch()
        mx = _np.ascontiguousarray(self.to_dense('HilbertSchmidt'))
        if _np.iscomplexobj(mx):
            dtype = _torch.complex64 if real_dtype.itemsize == 4 else _torch.complex128
        else:
            dtype = real_dtype
        return (_torch.from_numpy(mx).to(dtype=dtype, device=device),)

    @staticmethod
    def torch_base(sd : Tuple, t_param : _torch.Tensor) -> _torch.Tensor:
        return sd[0]


class StackedMemberDictTorchable(Torchable):
    """
    Mixin for Torchable classes that are themselves ordered dicts of Torchable submembers sharing
    one parameter vector, keyed by ``self._submember_rpindices`` (e.g. Instrument, TPInstrument).

    ``torch_base`` stacks the members' individual torch_base tensors in ``self.keys()`` order; users
    of the stacked tensor (e.g. TorchForwardSimulator) rely on that order to recover per-member results.
    """

    def stateless_data(self, real_dtype: _torch.dtype, device: _torch.Device) -> Tuple[Any, ...]:
        _torch = _import_torch()
        member_data = []
        for (key, member), inds in zip(self.items(), self._submember_rpindices):
            idx = _torch.as_tensor(_slct.to_array(inds), dtype=_torch.long, device=device)
            member_sd = child_stateless_data(member, real_dtype, device, f"member {key!r}")
            member_data.append((type(member), member_sd, idx))
        return (tuple(member_data),)

    @staticmethod
    def torch_base(sd: Tuple[Any, ...], t_param: _torch.Tensor) -> _torch.Tensor:
        _torch = _import_torch()
        (member_data,) = sd
        mats = [mtype.torch_base(msd, t_param[idx]) for (mtype, msd, idx) in member_data]
        return _torch.stack(mats)
