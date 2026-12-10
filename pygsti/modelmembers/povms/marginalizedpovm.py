"""
Defines the MarginalizedPOVM class and supporting helpers.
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
from typing import Any, Tuple, TYPE_CHECKING
if TYPE_CHECKING:
    import torch as _torch

import collections as _collections

from pygsti.modelmembers.povms.povm import POVM as _POVM
from pygsti.modelmembers.torchable import Torchable as _Torchable
from pygsti.baseobjs.statespace import StateSpace as _StateSpace
from pygsti.baseobjs.label import Label as _Label
from pygsti.tools._static_tls import import_torch as _import_torch


def povm_on_targets(povm, state_space, sslbls):
    """
    Return `povm` acting on target state-space labels `sslbls`.

    Returns `povm` itself when `sslbls` is ``None`` or names `state_space`'s entire
    single tensor-product block in exact order (``state_space.is_entire_space(sslbls)``).
    Otherwise returns a :class:`MarginalizedPOVM` that permutes and/or marginalizes
    `povm` onto `sslbls`.

    Note that target order matters: specifying all labels in a different order is a
    relabeling of outcomes, not the identity, and therefore returns a
    :class:`MarginalizedPOVM`.

    Parameters
    ----------
    povm : POVM
        The stored full-register POVM.

    state_space : StateSpace
        The model's state space.

    sslbls : tuple or None
        The target state-space labels for the measurement, or ``None``.

    Returns
    -------
    POVM
    """
    if sslbls is None or state_space.is_entire_space(sslbls):
        return povm
    return MarginalizedPOVM(povm, state_space, sslbls)


class MarginalizedPOVM(_POVM, _Torchable):
    """
    A POVM obtained by permuting and/or marginalizing the outcomes of a parent POVM.

    Given a parent POVM on a single tensor-product block with state-space labels
    ``all_sslbls`` (one character per label in each parent effect key) and an ordered
    tuple of kept target labels ``sslbls_after_marginalizing``, each outcome ``b`` of
    the marginalized POVM has effect vector

    .. math::
        E'_b = \\sum_{a : a[i_0] a[i_1] \\cdots = b} E_a,

    where ``i_k`` is the index of ``sslbls_after_marginalizing[k]`` in ``all_sslbls``.
    For example, on a 2-qubit parent POVM with ``all_sslbls = (0, 1)``:

    - keeping ``(1,)`` sums out qubit 0, giving ``'0' -> E_00 + E_10`` and
      ``'1' -> E_01 + E_11``;
    - keeping ``(1, 0)`` permutes the outcome bits without summing, sending
      ``'01'`` directly to the parent's ``'10'`` effect object.

    Key properties:

    - **State space is unchanged:** marginalized effects still act on the parent
      POVM's full Hilbert-Schmidt space; only the classical outcome distribution is
      permuted or marginalized.
    - **Parameters belong to the parent:** a :class:`MarginalizedPOVM` owns no
      independent parameters. Its ``gpindices``, ``num_params``, ``to_vector``,
      ``from_vector``, and ``parameter_labels`` delegate to ``povm_to_marginalize``.
      Effects preserve parameterization via ``povm_to_marginalize.summed_effect``
      (returning the parent effect directly for relabel-only permutations, factoring
      out a shared error map for :class:`ComposedPOVM`, or returning a
      :class:`SumPOVMEffect` otherwise).
    - **Lazy creation and lifetime:** effect objects are constructed lazily on
      ``__getitem__`` and cached in this dict. Calling ``from_vector`` or
      ``set_gpindices`` clears the cache; effects registered into a model's opcache
      via ``simplify_effects`` are updated by ``Model.from_vector``.
    - **Assumptions and errors:** ``all_sslbls`` must be a single tensor-product
      block whose length equals the string length of each parent effect key.
      Unknown or duplicate labels in ``sslbls_after_marginalizing`` raise
      ``ValueError``.
    - **Cost:** summing over ``k`` marginalized qudits combines exponentially many
      parent effects (``d^k`` for dimension-``d`` qudits), and falls back to dense
      summation unless the parent POVM overrides ``summed_effect``.
    - **Torch support:** implements :class:`Torchable`; ``torch_base`` returns rows
      in ``self.keys()`` order, and :meth:`torch_marginalize` applies the same linear
      row map to a parent POVM's tensor or Jacobian without re-evaluating the parent.

    Note on attribute naming: ``self.sslbls_to_marginalize`` stores *all* labels of
    the parent POVM (not the labels summed out); the name is retained for
    serialization compatibility.

    Parameters
    ----------
    povm_to_marginalize : POVM
        The parent POVM to permute and/or marginalize.

    all_sslbls : StateSpace or tuple
        The ordered state-space labels of the parent POVM, one per character of its
        effect labels.

    sslbls_after_marginalizing : tuple
        The ordered subset (or permutation) of `all_sslbls` whose outcome characters
        are kept, in the desired output bitstring order.
    """

    def __init__(self, povm_to_marginalize, all_sslbls, sslbls_after_marginalizing):
        """
        Create a MarginalizedPOVM.

        Parameters
        ----------
        povm_to_marginalize : POVM
            The parent POVM to permute and/or marginalize.

        all_sslbls : StateSpace or tuple
            The ordered state-space labels of the parent POVM, one per character of
            its effect labels.

        sslbls_after_marginalizing : tuple
            The ordered subset (or permutation) of `all_sslbls` to keep.
        """
        self.povm_to_marginalize = povm_to_marginalize

        state_space = all_sslbls if isinstance(all_sslbls, _StateSpace) else self.povm_to_marginalize.state_space
        if isinstance(all_sslbls, _StateSpace):
            assert(all_sslbls.num_tensor_product_blocks == 1), \
                "all_sslbls should only have a single tensor product block!"
            all_sslbls = all_sslbls.sole_tensor_product_block_labels

        #now all_sslbls is a tuple of labels, like sslbls_after_marginalizing
        all_sslbls_list = list(all_sslbls)
        indices = []
        for l in sslbls_after_marginalizing:
            if l not in all_sslbls_list:
                raise ValueError(
                    f"Target state-space label {l!r} is not in the parent POVM's state space {tuple(all_sslbls_list)}."
                )
            indices.append(all_sslbls_list.index(l))
        if len(set(indices)) != len(indices):
            raise ValueError(
                f"Duplicate state-space labels in marginalized target {tuple(sslbls_after_marginalizing)!r}."
            )
        self.sslbls_to_marginalize = tuple(all_sslbls_list)
        self.sslbls_after_marginalizing = tuple(sslbls_after_marginalizing)
        self.indices_to_keep = tuple(indices)

        #Note: we could add special, more efficient, logic when self.povm_to_marginalize is a ComputationalBasisPOVM
        parent_keys = tuple(self.povm_to_marginalize.keys())
        elements_to_sum = {}
        for k in parent_keys:
            mk = self.marginalize_effect_label(k)
            if mk in elements_to_sum:
                elements_to_sum[mk].append(k)
            else:
                elements_to_sum[mk] = [k]
        if (
            parent_keys
            and isinstance(state_space, _StateSpace)
            and state_space.num_tensor_product_blocks == 1
        ):
            udims = state_space.tensor_product_blocks_udimensions[0]
            if len(udims) == len(self.sslbls_to_marginalize):
                for pos, (lbl, udim) in enumerate(zip(self.sslbls_to_marginalize, udims)):
                    chars = {k[pos] for k in parent_keys}
                    if len(chars) != udim:
                        raise ValueError(
                            f"Cannot marginalize or permute POVM with effect labels {parent_keys!r}: "
                            f"position {pos} (state-space label {lbl!r}, dimension {udim}) has "
                            f"{len(chars)} distinct character(s) {sorted(chars)!r}, expected {udim}. "
                            f"Use model-order line labels {self.sslbls_to_marginalize!r} or an explicit "
                            f"model-order POVM for POVMs with non-bitstring effect labels."
                        )
        self._elements_to_sum = {k: tuple(v) for k, v in elements_to_sum.items()}  # convert to tuples
        super(MarginalizedPOVM, self).__init__(self.povm_to_marginalize.state_space, self.povm_to_marginalize.evotype,
                                               rep=None)  # TODO - make marginalized POVM rep type?
        parent = self.povm_to_marginalize.parent
        if parent is not None and self.povm_to_marginalize.gpindices is not None:
            num_new = self.allocate_gpindices(0, parent)
            assert num_new == 0, f"MarginalizedPOVM unexpectedly allocated {num_new} new parameters!"
        else:
            self.init_gpindices()  # initialize gpindices and subm_rpindices from sub-members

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

        mm_dict['statespace_labels_to_marginalize'] = self.sslbls_to_marginalize
        mm_dict['statespace_labels_after_marginalizing'] = self.sslbls_after_marginalizing

        return mm_dict

    @classmethod
    def _from_memoized_dict(cls, mm_dict, serial_memo):
        return cls(serial_memo[mm_dict['submembers'][0]], mm_dict['statespace_labels_to_marginalize'],
                   mm_dict['statespace_labels_after_marginalizing'])

    def _is_similar(self, other, rtol, atol):
        """ Returns True if `other` model member (which it guaranteed to be the same type as self) has
            the same local structure, i.e., not considering parameter values or submembers """
        return (self.sslbls_to_marginalize == other.sslbls_to_marginalize
                and self.sslbls_after_marginalizing == other.sslbls_after_marginalizing)

    def submembers(self):
        """
        Get the ModelMember-derived objects contained in this one.

        Returns
        -------
        list
        """
        return [self.povm_to_marginalize]

    @property
    def parameter_labels(self):
        """
        An array of labels (usually strings) describing this model member's parameters.
        """
        return self.povm_to_marginalize.parameter_labels

    @property
    def num_params(self):
        """
        Get the number of independent parameters which specify this POVM.

        Returns
        -------
        int
            the number of independent parameters.
        """
        return self.povm_to_marginalize.num_params

    def to_vector(self):
        """
        Extract a vector of the underlying parameters from the parent POVM.

        Returns
        -------
        numpy array
            a 1D numpy array with length == num_params.
        """
        return self.povm_to_marginalize.to_vector()

    def from_vector(self, v, close=False, dirty_value=True):
        """
        Initialize the parent POVM from parameter vector `v` and clear cached effects.
        """
        self.povm_to_marginalize.from_vector(v, close, dirty_value)
        _collections.OrderedDict.clear(self)
        self.dirty = dirty_value

    def set_gpindices(self, gpindices, parent, memo=None):
        """
        Set the parent and indices into the parent's parameter vector and clear cached effects.
        """
        _collections.OrderedDict.clear(self)
        return super().set_gpindices(gpindices, parent, memo)

    def marginalize_effect_label(self, elbl):
        """
        Removes the "marginalized" characters from `elbl`, resulting in a marginalized POVM effect label.

        Parameters
        ----------
        elbl : str
            Effect label (typically of the parent POVM) to marginalize.
        """
        if len(elbl) != len(self.sslbls_to_marginalize):
            raise ValueError(
                f"Cannot marginalize or permute POVM effect label {elbl!r}: expected length "
                f"{len(self.sslbls_to_marginalize)} (one character per state-space label in "
                f"{self.sslbls_to_marginalize!r}), got {len(elbl)}. "
                f"Use model-order line labels {self.sslbls_to_marginalize!r} or an explicit "
                f"model-order POVM for POVMs with non-bitstring effect labels."
            )
        return ''.join([elbl[i] for i in self.indices_to_keep])

    def __contains__(self, key):
        """ For lazy creation of effect vectors """
        return bool(key in self._elements_to_sum)

    def __iter__(self):
        return self.keys()

    def __len__(self):
        return len(self._elements_to_sum)

    def keys(self):
        """
        An iterator over the effect (outcome) labels of this POVM.
        """
        for k in self._elements_to_sum.keys():
            yield k

    def values(self):
        """
        An iterator over the effect POVM effect vectors of this POVM.
        """
        for k in self.keys():
            yield self[k]

    def items(self):
        """
        An iterator over the (effect_label, effect_vector) items in this POVM.
        """
        for k in self.keys():
            yield k, self[k]

    def __getitem__(self, key):
        """ For lazy creation of effect vectors """
        if _collections.OrderedDict.__contains__(self, key):
            ret = _collections.OrderedDict.__getitem__(self, key)
            if ret.parent is self.parent:  # check for "stale" cached effect vector, and
                return ret  # ensure we return an effect for our parent!

        if key in self:  # calls __contains__ to efficiently check for membership
            effect = self.povm_to_marginalize.summed_effect(self._elements_to_sum[key])
            _collections.OrderedDict.__setitem__(self, key, effect)
            return effect
        else: raise KeyError("%s is not an outcome label of this MarginalizedPOVM" % key)

    def __reduce__(self):
        """ Needed for OrderedDict-derived classes (to set dict items) """
        return (MarginalizedPOVM, (self.povm_to_marginalize, self.sslbls_to_marginalize,
                                   self.sslbls_after_marginalizing),
                {'_gpindices': self._gpindices})  # preserve gpindices (but not parent)

    def simplify_effects(self, prefix=""):
        """
        Creates a dictionary of simplified effect vectors.

        Returns a dictionary of effect POVMEffects that belong to the POVM's parent
        `Model` - that is, whose `gpindices` are set to all or a subset of
        this POVM's gpindices.  Such effect vectors are used internally within
        computations involving the parent `Model`.

        Parameters
        ----------
        prefix : str or Label
            A string or Label identifying this POVM, which may be used
            to prefix the simplified effect keys.

        Returns
        -------
        OrderedDict of POVMEffects
        """
        if isinstance(prefix, _Label):  # Deal with case when prefix isn't just a string
            simplified = _collections.OrderedDict(
                [(_Label(prefix.name + '_' + k, prefix.sslbls), self[k]) for k in self.keys()])
        else:
            if prefix: prefix += "_"
            simplified = _collections.OrderedDict(
                [(prefix + k, self[k]) for k in self.keys()])
        return simplified

    def stateless_data(self, real_dtype: _torch.dtype, device: _torch.Device) -> Tuple[Any, ...]:
        _torch = _import_torch()
        parent = self.povm_to_marginalize
        assert isinstance(parent, _Torchable), (
            f"MarginalizedPOVM requires its parent POVM to be Torchable; got {type(parent).__name__}"
        )
        marginal_row_by_key = {mk: r for r, mk in enumerate(self._elements_to_sum.keys())}
        row_for_parent = [marginal_row_by_key[self.marginalize_effect_label(k)] for k in parent.keys()]
        marginal_row_of_parent_effect = _torch.tensor(row_for_parent, dtype=_torch.long, device=device)
        return (
            type(parent),
            parent.stateless_data(real_dtype, device),
            marginal_row_of_parent_effect,
            len(self),
        )

    @staticmethod
    def torch_marginalize(sd: Tuple[Any, ...], parent_tensor: _torch.Tensor) -> _torch.Tensor:
        """
        Apply the marginalization/permutation map in `sd` along axis 0 of `parent_tensor`.

        Because the map is linear along axis 0, it applies identically to both the parent
        POVM's ``torch_base`` matrix ``(n_parent, dim)`` and its Jacobian ``(n_parent, dim, n_v)``.
        """
        _, _, marginal_row_of_parent_effect, num_marginal_effects = sd
        out_shape = (num_marginal_effects,) + tuple(parent_tensor.shape[1:])
        return parent_tensor.new_zeros(out_shape).index_add(0, marginal_row_of_parent_effect, parent_tensor)

    @staticmethod
    def torch_base(sd: Tuple[Any, ...], t_param: _torch.Tensor) -> _torch.Tensor:
        parent_type, parent_sd, _, _ = sd
        return MarginalizedPOVM.torch_marginalize(sd, parent_type.torch_base(parent_sd, t_param))

    def __str__(self):
        s = "Marginalized POVM of length %d\n" \
            % (len(self))
        return s
