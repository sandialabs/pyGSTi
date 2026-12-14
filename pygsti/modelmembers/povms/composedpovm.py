"""
Defines the ComposedPOVM class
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
from typing import TYPE_CHECKING
if TYPE_CHECKING:
    import torch as _torch

import collections as _collections
from typing import Optional

import numpy as _np
from pygsti.tools._static_tls import import_torch as _import_torch
from pygsti.modelmembers.povms.composedeffect import ComposedPOVMEffect as _ComposedPOVMEffect
from pygsti.modelmembers.povms.computationalpovm import ComputationalBasisPOVM as _ComputationalBasisPOVM
from pygsti.modelmembers.povms.povm import POVM as _POVM
from pygsti.modelmembers.operations import LinearOperator as _LinearOperator
from pygsti.modelmembers.torchable import Torchable as _Torchable

from pygsti.evotypes import Evotype as _Evotype
from pygsti.modelmembers import operations as _op
from pygsti.modelmembers.errorgencontainer import ErrorGeneratorContainer as _ErrorGeneratorContainer
from pygsti.baseobjs.basis import BasisLike as _BasisLike, Basis as _Basis


class ComposedPOVM(_POVM, _Torchable):
    """
    A parameterized POVM that is effectively a *single* parameterized gate followed by
    a static (usually, computational basis) POVM.

    Parameters
    ----------
    errormap : LinearOperator
        The error generator action and parameterization, encapsulated in
        a gate object.  Usually an :class:`ExpErrorGenOp`
        or a :class:`ComposedOp` object.  (This argument is *not* copied,
        to allow ComposedPOVMEffects to share error generator
        parameters with other gates and spam vectors.)

    povm : POVM, optional
        A sub-POVM which supplies the set of "reference" effect vectors
        that `errormap` acts on to produce the final effect vectors of
        this ComposedPOVM.  This POVM must be *static*
        (have zero parameters) and its evolution type must match that of
        `errormap`.  If None, then a :class:`ComputationalBasisPOVM` is
        used on the number of qubits appropriate to `errormap`'s dimension.

    mx_basis : {'std', 'gm', 'pp', 'qt'} or Basis object
        The basis for this spam vector. Allowed values are Matrix-unit (std),
        Gell-Mann (gm), Pauli-product (pp), and Qutrit (qt) (or a custom
        basis object).  If None, then this is extracted (if possible) from
        `errormap`.
    """

    base_povm: _POVM
    error_map: _LinearOperator
    errormap: _LinearOperator
    _matrix_basis: Optional[_BasisLike]

    def __init__(self,
            errormap : _LinearOperator, povm: Optional[_POVM]=None, mx_basis: Optional[_BasisLike]=None
        ):
        self.error_map = errormap
        state_space = errormap.state_space
        evotype : _Evotype = errormap._evotype  # type: ignore
    
        if povm is None:
            povm = _ComputationalBasisPOVM(state_space.num_qubits, evotype)
        elif isinstance(povm, ComposedPOVM):
            from pygsti.modelmembers.operations import ComposedOp
            errormap = ComposedOp([povm.errormap, errormap])
            povm = povm.base_povm

        assert(povm.evotype == evotype), \
            ("Evolution type of `povm` (%s) must match that of "
                "`errormap` (%s)!") % (povm.evotype, evotype)
        assert(povm.num_params == 0), \
            "Given `povm` must be static (have 0 parameters)!"
        
        self.base_povm = povm

        # `matrix_basis` is constructed lazily (see the property below): casting a basis to
        # the full state space overflows for very large (e.g. 100-qubit) error maps, and the
        # basis is only needed by a few dense-matrix code paths and by serialization.
        self._matrix_basis = mx_basis

        self.errormap = errormap
        items = []  # init as empty (lazy creation of members)
        try:
            rep = evotype.create_composed_povm_rep(self.error_map._rep, self.base_povm._rep, state_space)
        except AttributeError:
            rep = None
        _POVM.__init__(self, state_space, evotype, rep, items)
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

        # Only serialize the matrix basis when it can be given as an explicit basis (an
        # explicitly passed `mx_basis` or one already constructed). Forcing construction here
        # would overflow for very large state spaces; on load, a missing entry is re-derived
        # lazily from the error map.
        matrix_basis = self._matrix_basis
        if isinstance(matrix_basis, _Basis):
            mm_dict['matrix_basis'] = matrix_basis.to_nice_serialization()
        elif isinstance(matrix_basis, str):
            mm_dict['matrix_basis'] = matrix_basis

        return mm_dict

    @classmethod
    def _from_memoized_dict(cls, mm_dict, serial_memo):
        errormap = serial_memo[mm_dict['submembers'][0]]
        base_povm = serial_memo[mm_dict['submembers'][1]] if len(mm_dict['submembers']) > 1 else None
        mx_basis = mm_dict.get('matrix_basis', None)
        if isinstance(mx_basis, dict):
            mx_basis = _Basis.from_nice_serialization(mx_basis)
        return cls(errormap, base_povm, mx_basis)

    @property
    def matrix_basis(self) -> _Basis:
        """
        The matrix basis of this POVM's state space.

        Taken from the `mx_basis` constructor argument if given, otherwise from the error
        map's Lindblad error generator. Constructed on first access rather than in
        `__init__` so that very large composed POVMs (whose full-dimension Basis cannot be
        built) remain usable on code paths that never need it.
        """
        if self._matrix_basis is None:
            errormap = self.error_map
            if isinstance(errormap, _ErrorGeneratorContainer) and isinstance(errormap.errorgen, _op.LindbladErrorgen):
                mx_basis = errormap.errorgen.matrix_basis
            else:
                raise ValueError(f"Cannot extract a matrix-basis from `errormap` (type {type(errormap)})")
            self._matrix_basis = _Basis.cast(mx_basis, self.state_space)
        return self._matrix_basis

    def __contains__(self, key):
        """ For lazy creation of effect vectors """
        return bool(key in self.base_povm)

    def __iter__(self):
        return self.keys()

    def __len__(self):
        return len(self.base_povm)

    def keys(self):
        """
        An iterator over the effect (outcome) labels of this POVM.
        """
        for k in self.base_povm.keys():
            yield k

    def values(self):
        """
        An iterator over the effect effect vectors of this POVM.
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
            #create effect vector now that it's been requested (lazy creation)
            pureVec = self.base_povm[key]
            effect = _ComposedPOVMEffect(pureVec, self.error_map)
            num_new = effect.allocate_gpindices(0, self.parent)
            assert(self.parent is None or num_new == 0)  # ensure effect inds are already allocated to current model
            _collections.OrderedDict.__setitem__(self, key, effect)
            return effect
        else: raise KeyError("%s is not an outcome label of this ComposedPOVM" % key)

    def summed_effect(self, effect_labels):
        """
        Return the sum of effects in `effect_labels` by factoring out the shared error map.

        Uses ``sum_k (M^dag e_k) = M^dag (sum_k e_k)`` so that marginalization keeps a
        single :class:`ComposedPOVMEffect` over the summed ideal base effect without
        densifying ``self.error_map``.
        """
        if len(effect_labels) == 1:
            return self[effect_labels[0]]
        if self.evotype.name in ('statevec', 'statevec_slow', 'stabilizer', 'stabilizer_slow'):
            # A sum of projectors cannot be the rank-one input of a composed effect rep.
            return super().summed_effect(effect_labels)
        base_eff = self.base_povm.summed_effect(effect_labels)
        err_parent = self.error_map.parent
        if err_parent is not None and self.error_map.gpindices_are_allocated(err_parent):
            if not base_eff.gpindices_are_allocated(err_parent):
                assert base_eff.allocate_gpindices(0, err_parent) == 0
        effect = _ComposedPOVMEffect(base_eff, self.error_map)
        if self.parent is not None and effect.parent is not self.parent:
            assert effect.allocate_gpindices(0, self.parent) == 0
        return effect

    def __reduce__(self):
        """ Needed for OrderedDict-derived classes (to set dict items) """
        return (ComposedPOVM, (self.error_map.copy(), self.base_povm.copy(), self._matrix_basis),
                {'_gpindices': self._gpindices})  # preserve gpindices (but not parent)

    def submembers(self):
        """
        Get the ModelMember-derived objects contained in this one.

        Returns
        -------
        list
        """
        return [self.error_map, self.base_povm] if (self.base_povm is not None) else [self.error_map]
        # Note: could also include existing valuts: ret.extend(_collections.OrderedDict.values(self))
        #  but this would also require we update self._submember_rpindices as well (tricky, but maybe
        #  do in FUTURE if it's a significant performance boost).  For now, we simply clear all the cached
        #  effects whenever our gpindices are set (see set_gpindices) so effect gpindices stay updated.

    def set_gpindices(self, gpindices, parent, memo=None):
        """
        Set the parent and indices into the parent's parameter vector that are used by this ModelMember object.

        Parameters
        ----------
        gpindices : slice or integer ndarray
            The indices of this objects parameters in its parent's array.

        parent : Model or ModelMember
            The parent whose parameter array gpindices references.

        memo : dict, optional
            A memo dict used to avoid circular references.

        Returns
        -------
        None
        """
        assert(self.base_povm.num_params == 0)  # so no need to do anything w/base_povm
        # term caches: used only by the deprecated TermForwardSimulator machinery (remove in 0.12, see #916)
        self.terms = {}  # clear terms cache since param indices have changed now
        _collections.OrderedDict.clear(self)  # since cached elements may have invalid gpindices
        return super().set_gpindices(gpindices, parent, memo)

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
        # Create "simplified" effect vectors, which infer their parent and
        # gpindices from the set of "factor-POVMs" they're constructed with.
        if prefix: prefix += "_"

        simplified = _collections.OrderedDict(
            [(prefix + k, self[k]) for k in self.keys()])
        return simplified

    @property
    def parameter_labels(self):
        """
        An array of labels (usually strings) describing this model member's parameters.
        """
        return self.error_map.parameter_labels

    @property
    def num_params(self):
        """
        Get the number of independent parameters which specify this POVM.

        Returns
        -------
        int
            the number of independent parameters.
        """
        # Recall self.base_povm.num_params == 0
        return self.error_map.num_params

    def to_vector(self):
        """
        Extract a vector of the underlying gate parameters from this POVM.

        Returns
        -------
        numpy array
            a 1D numpy array with length == num_params().
        """
        # Recall self.base_povm.num_params == 0
        return self.error_map.to_vector()

    def stateless_data(self, real_dtype: _torch.dtype, device: _torch.Device):
        """
        Returns `(base_povm, error_map_type, error_map_sd)`.  All parameters belong to the
        (Torchable) error map; the base POVM is static (0 params).  The rows of base_povm
        are ordered according to self.keys().
        """
        _torch = _import_torch()
        base_effects = [self.base_povm[k].to_dense('HilbertSchmidt') for k in self.keys()]
        base_povm_np = _np.ascontiguousarray(_np.stack(base_effects))
        base_povm    = _torch.from_numpy(base_povm_np).to(dtype=real_dtype, device=device)
        assert isinstance(self.error_map, _Torchable)
        err_sld = self.error_map.stateless_data(real_dtype, device)
        return (base_povm, type(self.error_map), err_sld)

    @staticmethod
    def torch_base(sd, t_param):
        """Differentiable POVM matrix `base_povm @ error_map_superop` from the parameter tensor."""
        t_base_rows, emap_type, emap_sd = sd
        superop = emap_type.torch_base(emap_sd, t_param)
        assert not superop.is_complex(), \
            "ComposedPOVM.torch_base assumes a real-valued error map superoperator; got a complex " \
            "dtype instead."
        return t_base_rows @ superop

    def from_vector(self, v, close=False, dirty_value=True):
        """
        Initialize this POVM using a vector of its parameters.

        Parameters
        ----------
        v : numpy array
            The 1D vector of POVM parameters.  Length
            must == num_params().

        close : bool, optional
            Whether `v` is close to this POVM's current
            set of parameters.  Under some circumstances, when this
            is true this call can be completed more quickly.

        dirty_value : bool, optional
            The value to set this object's "dirty flag" to before exiting this
            call.  This is passed as an argument so it can be updated *recursively*.
            Leave this set to `True` unless you know what you're doing.

        Returns
        -------
        None
        """
        # Recall self.base_povm.num_params == 0
        self.error_map.from_vector(v, close, dirty_value)

    def transform_inplace(self, s):
        """
        Update each POVM effect E as s^T * E.

        Note that this is equivalent to the *transpose* of the effect vectors
        being mapped as `E^T -> E^T * s`.

        Parameters
        ----------
        s : GaugeGroupElement
            A gauge group element which specifies the "s" matrix
            (and it's inverse) used in the above similarity transform.

        Returns
        -------
        None
        """
        self.error_map.spam_transform_inplace(s, 'effect')  # only do this *once*
        for lbl, effect in self.items():
            #effect._update_rep()  # these two lines mimic the bookkeeping in
            effect.dirty = True   # a "effect.transform_inplace(s, 'effect')" call.
        self.dirty = True

    def depolarize(self, amount):
        """
        Depolarize this POVM by the given `amount`.

        Parameters
        ----------
        amount : float or tuple
            The amount to depolarize by.  If a tuple, it must have length
            equal to one less than the dimension of the gate. All but the
            first element of each spam vector (often corresponding to the
            identity element) are multiplied by `amount` (if a float) or
            the corresponding `amount[i]` (if a tuple).

        Returns
        -------
        None
        """
        self.error_map.depolarize(amount)
        for lbl, effect in self.items():
            #effect._update_rep()  # these two lines mimic the bookeepging in
            effect.dirty = True   # a "effect.transform_inplace(s, 'effect')" call.
        self.dirty = True

    def __str__(self):
        s = "Lindblad-parameterized POVM of length %d\n" \
            % (len(self))
        return s

    def errorgen_coefficient_labels(self, label_type='global'):
        """
        The elementary error-generator labels corresponding to the elements of :meth:`errorgen_coefficients_array`.

        Parameters
        ----------
        label_type : str, optional (default 'global')
            String specifying which type of `ElementaryErrorgenLabel` to use
            as the keys for the returned dictionary. Allowed options are
            'global' for `GlobalElementaryErrorgenLabel` and 'local' for
            `LocalElementaryErrorgenLabel`.
        
        Returns
        -------
        tuple
            A tuple of (<type>, <basisEl1> [,<basisEl2]) elements identifying the elementary error
            generators of this gate.
        """
        return self.error_map.errorgen_coefficient_labels(label_type)

    def errorgen_coefficients_array(self):
        """
        The weighted coefficients of this POVM's error generator in terms of "standard" error generators.

        Constructs a 1D array of all the coefficients returned by :meth:`errorgen_coefficients`,
        weighted so that different error generators can be weighted differently when a
        `errorgen_penalty_factor` is used in an objective function.

        Returns
        -------
        numpy.ndarray
            A 1D array of length equal to the number of coefficients in the linear combination
            of standard error generators that is this state preparation's error generator.
        """
        return self.error_map.errorgen_coefficients_array()

    def errorgen_coefficients(self, return_basis=False, logscale_nonham=False, label_type='global'):
        """
        Constructs a dictionary of the Lindblad-error-generator coefficients of this POVM.

        Note that these are not necessarily the parameter values, as these
        coefficients are generally functions of the parameters (so as to keep
        the coefficients positive, for instance).

        Parameters
        ----------
        return_basis : bool, optional
            Whether to also return a :class:`Basis` containing the elements
            with which the error generator terms were constructed.

        logscale_nonham : bool, optional
            Whether or not the non-hamiltonian error generator coefficients
            should be scaled so that the returned dict contains:
            `(1 - exp(-d^2 * coeff)) / d^2` instead of `coeff`.  This
            essentially converts the coefficient into a rate that is
            the contribution this term would have within a depolarizing
            channel where all stochastic generators had this same coefficient.
            This is the value returned by :meth:`error_rates`.
        
        label_type : str, optional (default 'global')
            String specifying which type of `ElementaryErrorgenLabel` to use
            as the keys for the returned dictionary. Allowed options are
            'global' for `GlobalElementaryErrorgenLabel` and 'local' for
            `LocalElementaryErrorgenLabel`.

        Returns
        -------
        lindblad_term_dict : dict
            Keys are `(termType, basisLabel1, <basisLabel2>)`
            tuples, where `termType` is `"H"` (Hamiltonian), `"S"` (Stochastic),
            or `"A"` (Affine).  Hamiltonian and Affine terms always have a
            single basis label (so key is a 2-tuple) whereas Stochastic tuples
            have 1 basis label to indicate a *diagonal* term and otherwise have
            2 basis labels to specify off-diagonal non-Hamiltonian Lindblad
            terms.  Basis labels are integers starting at 0.  Values are complex
            coefficients.
        basis : Basis
            A Basis mapping the basis labels used in the
            keys of `lindblad_term_dict` to basis matrices.
        """
        return self.error_map.errorgen_coefficients(return_basis, logscale_nonham, label_type)

    def set_errorgen_coefficients(self, lindblad_term_dict, action="update", logscale_nonham=False, truncate=True):
        """
        Sets the coefficients of terms in the error generator of this POVM.

        The dictionary `lindblad_term_dict` has tuple-keys describing the type of term and the basis
        elements used to construct it, e.g. `('H','X')`.

        Parameters
        ----------
        lindblad_term_dict : dict
            Keys are `(termType, basisLabel1, <basisLabel2>)`
            tuples, where `termType` is `"H"` (Hamiltonian), `"S"` (Stochastic),
            or `"A"` (Affine).  Hamiltonian and Affine terms always have a
            single basis label (so key is a 2-tuple) whereas Stochastic tuples
            have 1 basis label to indicate a *diagonal* term and otherwise have
            2 basis labels to specify off-diagonal non-Hamiltonian Lindblad
            terms.  Values are the coefficients of these error generators,
            and should be real except for the 2-basis-label case.

        action : {"update","add","reset"}
            How the values in `lindblad_term_dict` should be combined with existing
            error-generator coefficients.

        logscale_nonham : bool, optional
            Whether or not the values in `lindblad_term_dict` for non-hamiltonian
            error generators should be interpreted as error *rates* (of an
            "equivalent" depolarizing channel, see :meth:`errorgen_coefficients`)
            instead of raw coefficients.  If True, then the non-hamiltonian
            coefficients are set to `-log(1 - d^2*rate)/d^2`, where `rate` is
            the corresponding value given in `lindblad_term_dict`.  This is what is
            performed by the function :meth:`set_error_rates`.

        truncate : bool, optional
            Whether to allow adjustment of the errogen coefficients in
            order to meet constraints (e.g. to preserve CPTP) when necessary.
            If False, then an error is thrown when the given coefficients
            cannot be set as specified.

        Returns
        -------
        None
        """
        self.error_map.set_errorgen_coefficients(lindblad_term_dict, action, logscale_nonham, truncate)
        self.dirty = True

    def errorgen_coefficients_array_deriv_wrt_params(self):
        """
        The jacobian of :meth:`errogen_coefficients_array` with respect to this POVM's parameters.

        Returns
        -------
        numpy.ndarray
            A 2D array of shape `(num_coeffs, num_params)` where `num_coeffs` is the number of
            coefficients of this operation's error generator and `num_params` is this operation's
            number of parameters.
        """
        return self.error_map.errorgen_coefficients_array_deriv_wrt_params()

    #TODO - add more errorgen coefficient related methods as in ComposedOp
