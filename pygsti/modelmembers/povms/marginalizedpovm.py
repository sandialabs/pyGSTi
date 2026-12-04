"""
Defines the MarginalizedPOVM class
"""
#***************************************************************************************************
# Copyright 2015, 2019, 2025 National Technology & Engineering Solutions of Sandia, LLC (NTESS).
# Under the terms of Contract DE-NA0003525 with NTESS, the U.S. Government retains certain rights
# in this software.
# Licensed under the Apache License, Version 2.0 (the "License"); you may not use this file except
# in compliance with the License.  You may obtain a copy of the License at
# http://www.apache.org/licenses/LICENSE-2.0 or in the LICENSE file in the root pyGSTi directory.
#***************************************************************************************************

import collections as _collections

# from .. import modelmember as _mm
from pygsti.modelmembers.povms.povm import POVM as _POVM
from pygsti.modelmembers.povms import ComposedPOVMEffect as _ComposedPOVMEffect
from pygsti.modelmembers.povms.staticeffect import StaticPOVMEffect as _StaticPOVMEffect
from pygsti.modelmembers.povms.sumeffect import SumPOVMEffect as _SumPOVMEffect
from pygsti.baseobjs.statespace import StateSpace as _StateSpace
from pygsti.baseobjs.label import Label as _Label


class MarginalizedPOVM(_POVM):
    """
    A POVM whose effects are the sums of sets of effect vectors in a parent POVM.

    Namely the effects of the parent POVN whose labels have the same *character*
    at certain "marginalized" indices are summed together.

    Parameters
    ----------
    povm_to_marginalize : POVM
        The POVM to marginalize (the "parent" POVM).

    all_sslbls : StateSpaceLabels or tuple
        The state space labels of the parent POVM, which should have as many
        labels (factors) as the parent POVM's outcome/effect labels have characters.

    sslbls_after_marginalizing : tuple
        The subset of `all_sslbls` that should be *kept* after marginalizing.
    """

    def __init__(self, povm_to_marginalize, all_sslbls, sslbls_after_marginalizing):
        """
        Create a MarginalizedPOVM.

        Create a marginalized POVM by adding together sets of effect vectors whose labels
        have the same *character* at marginalized indices.  This assumes that the POVM
        being marginalized has a particular (though common) effect-label structure whereby
        each state-space sector corresponds to a single character, e.g. "0010" for a 4-qubt POVM.

        Parameters
        ----------
        povm_to_marginalize : POVM
            The POVM to marginalize (the "parent" POVM).

        all_sslbls : StateSpaceLabels or tuple
            The state space labels of the parent POVM, which should have as many
            labels (factors) as the parent POVM's outcome/effect labels have characters.

        sslbls_after_marginalizing : tuple
            The subset of `all_sslbls` that should be *kept* after marginalizing.
        """
        self.povm_to_marginalize = povm_to_marginalize

        if isinstance(all_sslbls, _StateSpace):
            assert(all_sslbls.num_tensor_product_blocks == 1), \
                "all_sslbls should only have a single tensor product block!"
            all_sslbls = all_sslbls.sole_tensor_product_block_labels

        #now all_sslbls is a tuple of labels, like sslbls_after_marginalizing
        all_sslbls_list = list(all_sslbls)
        str_to_idx = {str(q): idx for idx, q in enumerate(all_sslbls_list)}
        indices = []
        matched_after = []
        for l in sslbls_after_marginalizing:
            if l in all_sslbls_list:
                idx = all_sslbls_list.index(l)
            elif str(l) in str_to_idx:
                idx = str_to_idx[str(l)]
            else:
                raise ValueError(
                    f"Target state-space label {l!r} is not in the parent POVM's state space {tuple(all_sslbls_list)}."
                )
            indices.append(idx)
            matched_after.append(all_sslbls_list[idx])
        if len(set(indices)) != len(indices):
            raise ValueError(
                f"Duplicate state-space labels in marginalized target {tuple(sslbls_after_marginalizing)!r}."
            )
        self.sslbls_to_marginalize = tuple(all_sslbls_list)
        self.sslbls_after_marginalizing = tuple(matched_after)
        self.indices_to_keep = tuple(indices)

        #Note: we could add special, more efficient, logic when self.povm_to_marginalize is a ComputationalBasisPOVM
        elements_to_sum = {}
        for k in self.povm_to_marginalize.keys():
            mk = self.marginalize_effect_label(k)
            if mk in elements_to_sum:
                elements_to_sum[mk].append(k)
            else:
                elements_to_sum[mk] = [k]
        self._elements_to_sum = {k: tuple(v) for k, v in elements_to_sum.items()}  # convert to tuples
        super(MarginalizedPOVM, self).__init__(self.povm_to_marginalize.state_space, self.povm_to_marginalize.evotype,
                                               rep=None)  # TODO - make marginalized POVM rep type?
        parent = self.povm_to_marginalize.parent
        if parent is not None:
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

    def marginalize_effect_label(self, elbl):
        """
        Removes the "marginalized" characters from `elbl`, resulting in a marginalized POVM effect label.

        Parameters
        ----------
        elbl : str
            Effect label (typically of the parent POVM) to marginalize.
        """
        assert(len(elbl) == len(self.sslbls_to_marginalize))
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
            parent_keys = self._elements_to_sum[key]
            if len(parent_keys) == 1:
                # Relabel-only permutation: hand back the parent's own (parameterized) effect object
                # directly so parameters, gpindices, and derivatives carry through unchanged.
                effect = self.povm_to_marginalize[parent_keys[0]]
                _collections.OrderedDict.__setitem__(self, key, effect)
                return effect

            # Strict subset marginalization: preserve parent parameterization & derivatives
            effects = [self.povm_to_marginalize[k] for k in parent_keys]
            if all(e.num_params == 0 for e in effects):
                effect_vec = sum(e.to_dense() for e in effects)
                e0 = effects[0]
                rep = e0.effect_vec._rep if isinstance(e0, _ComposedPOVMEffect) else e0._rep
                basis = getattr(e0, '_basis', getattr(rep, 'basis', None))
                effect = _StaticPOVMEffect(effect_vec, basis, self._evotype)
                assert(effect.allocate_gpindices(0, self.parent) == 0)
            elif all(isinstance(e, _ComposedPOVMEffect) and e.error_map is effects[0].error_map for e in effects):
                # Shared error map: sum the static ideal effect vectors and wrap once with the shared error map.
                # Preserve error_map's existing gpindices/parent since ComposedPOVMEffect.__init__ calls init_gpindices().
                e0 = effects[0]
                orig_gpindices = e0.error_map.gpindices
                orig_parent = e0.error_map.parent
                summed_static_vec = sum(e.effect_vec.to_dense() for e in effects)
                basis = getattr(e0.effect_vec, '_basis', getattr(e0.effect_vec._rep, 'basis', None))
                static_eff = _StaticPOVMEffect(summed_static_vec, basis, self._evotype)
                effect = _ComposedPOVMEffect(static_eff, e0.error_map)
                if orig_parent is not None:
                    effect.set_gpindices(orig_gpindices, orig_parent)
                elif self.parent is not None:
                    num_new = effect.allocate_gpindices(0, self.parent)
                    assert(num_new == 0)
            else:
                effect = _SumPOVMEffect(effects)
                if self.parent is not None and effect.parent is not self.parent:
                    num_new = effect.allocate_gpindices(0, self.parent)
                    assert(num_new == 0)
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
        prefix : str
            A string, usually identitying this POVM, which may be used
            to prefix the simplified gate keys.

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

    def __str__(self):
        s = "Marginalized POVM of length %d\n" \
            % (len(self))
        return s
