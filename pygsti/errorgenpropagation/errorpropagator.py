#***************************************************************************************************
# Copyright 2015, 2019, 2025 National Technology & Engineering Solutions of Sandia, LLC (NTESS).
# Under the terms of Contract DE-NA0003525 with NTESS, the U.S. Government retains certain rights
# in this software.
# Licensed under the Apache License, Version 2.0 (the "License"); you may not use this file except
# in compliance with the License.  You may obtain a copy of the License at
# http://www.apache.org/licenses/LICENSE-2.0 or in the LICENSE file in the root pyGSTi directory.
#***************************************************************************************************
from __future__ import annotations

import warnings
try:
    import stim
except ImportError:
    msg = "Stim is required for use of the error generator propagation module, " \
          "and it does not appear to be installed. If you intend to use this module please update" \
          " your environment."
    warnings.warn(msg)
import numpy as _np
import scipy.linalg as _spl
from .localstimerrorgen import LocalStimErrorgenLabel as _LSE, canonicalize_errorgen_layer as _canonicalize_errorgen_layer
from numpy import zeros, complex128
from numpy.linalg import multi_dot
from scipy.linalg import expm
from pygsti.tools.internalgates import standard_gatenames_stim_conversions
import copy as _copy
from pygsti.baseobjs import Label, ExplicitElementaryErrorgenBasis as _ExplicitElementaryErrorgenBasis, BuiltinBasis as _BuiltinBasis
from pygsti.baseobjs.errorgenlabel import ElementaryErrorgenLabel as _ElementaryErrorgenLabel
from pygsti.baseobjs.errorgenlabel import LocalElementaryErrorgenLabel as _LEEL 
from pygsti.baseobjs.errorgenlabel import GlobalElementaryErrorgenLabel as _GEEL
import pygsti.tools.errgenproptools as _eprop
import pygsti.tools.basistools as _bt
import pygsti.tools.matrixtools as _mt
import pygsti.tools.optools as _ot
from pygsti.tools.exceptions import pyGSTiDeprecationWarning as _pyGSTiDeprecationWarning
from pygsti.models.model import OpModel as _OpModel
from pygsti.models import ExplicitOpModel as _ExplicitOpModel, ImplicitOpModel as _ImplicitOpModel
from pygsti.modelmembers.operations import LindbladErrorgen as _LindbladErrorgen
from pygsti.tools.mptools import (
    determine_num_workers as _determine_num_workers,
    SharedWorkerPool as _SharedWorkerPool,
    warn_if_insufficient_memory as _warn_if_insufficient_memory,
    resolve_pool_workers as _resolve_pool_workers,
    _pool_scope,
    WORKER_PROCESS_BASELINE_BYTES as _WORKER_PROCESS_BASELINE_BYTES,
)
import multiprocessing.pool as _mppool
from itertools import islice

from typing import Union, Optional, Literal, Any, TYPE_CHECKING

if TYPE_CHECKING:
    from pygsti.circuits import Circuit as _Circuit
    from pygsti.baseobjs import Basis as _Basis


def estimate_propagation_peak_memory(
    n_qubits: int,
    n_layers: int,
    avg_errorgens_per_layer: int,
    num_workers: Union[int, str, None] = "auto",
) -> int:
    """
    Estimates the additional peak memory in bytes (beyond the calling process's existing
    footprint) needed for single-circuit layer propagation.

    Parameters
    ----------
    n_qubits : int
        Number of qubits in the circuit.
    n_layers : int
        Number of circuit layers (L).
    avg_errorgens_per_layer : int
        Average number of elementary error generator terms per layer (K).
    num_workers : int, str, or None, optional
        Target worker count (defaults to "auto").

    Returns
    -------
    int
        Estimated peak memory footprint in bytes.
    """
    w = _determine_num_workers(num_workers)
    if w < 1:
        raise ValueError(f"Worker count must be at least 1, got {w}.")
    master_base = 0  # the calling process's footprint is already excluded from available memory
    worker_base = _WORKER_PROCESS_BASELINE_BYTES if w > 1 else 0
    bytes_per_term = _eprop.measure_lse_entry_size(n_qubits)
    layers_per_worker = max(1, n_layers // max(1, w))
    worker_buffer = (layers_per_worker * avg_errorgens_per_layer * bytes_per_term) if w > 1 else 0
    master_layers_bytes = n_layers * avg_errorgens_per_layer * bytes_per_term
    total_bytes = master_base + master_layers_bytes + (w * worker_base) + (w * worker_buffer)
    return int(total_bytes)


def _should_parallelize_layer_prop(
    n_qubits: int,
    num_layers: int,
    avg_terms_per_layer: int,
    num_workers: Union[int, str, None] = "auto",
) -> bool:
    """
    Internal helper: determines whether layer propagation should be parallelized across layer blocks.
    """
    workers = _determine_num_workers(num_workers)
    if workers < 1:
        raise ValueError(f"Worker count must be at least 1, got {workers}.")
    if workers == 1:
        return False

    forced = _eprop._forced_parallelism_mode("layer_prop")
    if forced is not None:
        return forced

    min_depth = _eprop._MANUAL_PARALLEL_OVERRIDES.get("min_layer_prop_depth", None)
    if min_depth is not None:
        return num_layers >= min_depth

    cutoffs = _eprop.DEFAULT_PARALLEL_THRESHOLDS[_eprop._qubit_scale_tier(n_qubits)]
    return num_layers >= cutoffs['min_layer_prop_depth']


def _prop_layer_chunk_worker(chunk_items):
    """Module-level task runner for chunked layer propagation (picklable under spawn)."""
    with _eprop._cyclic_gc_paused():
        chunk_results = []
        for idx, err_l, prop_l in chunk_items:
            new_d = {}
            for lbl, rate in err_l.items():
                res = lbl.propagate_error_gen_tableau(prop_l, rate)
                new_d[res[0]] = res[1]
            chunk_results.append((idx, new_d))
        return chunk_results


class ErrorGeneratorPropagator:

    def __init__(self, model: Optional[_OpModel]=None, fixed_errorgen_layer: Optional[dict[_ElementaryErrorgenLabel,float]]=None,
                 state_space_labels: Union[list,int,None]=None):
        """
        Initialize an instance of `ErrorGeneratorPropagator`. This class is instantiated with a noise model
        and manages operations related to propagating error generators through circuits, and constructing
        effective end-of-circuit error generators.

        Parameters
        ----------
        model: `OpModel`, optional (default None) 
            This model is used to construct error generators for each layer of a circuit
            through which error generators are to be propagated. Cannot be specified in conjunction
            with `fixed_errorgen_layer`.
        
        fixed_errorgen_layer : dict, optional (default None)
            A dictionary corresponding to a fixed per-layer elementary error generator
            to use as the noise channel for each circuit layer. Keys that are `ElementaryErrorgenLabel`s 
            and values are floats for the corresponding rates.  

        state_space_labels : list or int, optional (default None)
            Complete list of qubit state space labels. Used only in conjunction with `fixed_errorgen_layer`,
            and only when the keys for the error generator labels are `GlobalElementaryErrorgenLabel`s (and thus
            need to be cast to `LocalStimErrorgenLabel`s prior to propagation. 
            When an integer the qubit labels are given by the range [0,state_space_labels).

        """ 
        msg = 'Cannot specify both `model` and `fixed_errorgen_layer` at the same time!'
        assert not (model is not None and fixed_errorgen_layer is not None), msg

        msg = 'Must specify one of either `model` or `fixed_errorgen_layer`'
        assert not (model is None and fixed_errorgen_layer is None), msg

        self.model = model

        # do some input validation on fixed_errorgen_layer, and also cast all of the labels to LSE.    
        if fixed_errorgen_layer:
            # check the first error generator label and if it is a GEEL make sure we have sslbls
            # safe to assume it is not empty since it is truthy.
            first_errgen_label = next(iter(fixed_errorgen_layer))
            if isinstance(first_errgen_label, _GEEL):
                msg = 'Must specify state_space_labels when using GlobalElementaryErrorgenLabels.'
                assert state_space_labels is not None, msg
                if isinstance(state_space_labels, int):
                    state_space_labels = list(range(state_space_labels))
            # cast all of the error generator labels to LSE, in canonical basis element label order
            # (a reordered A label has its rate negated; see `canonicalize_errorgen_layer`).
            fixed_errorgen_layer = _canonicalize_errorgen_layer(fixed_errorgen_layer, sslbls=state_space_labels)
            
            # validate that all of the new LSE keys have the same length (i.e. same number of qubits).
            msg = 'Error generators do not all have the same length!'
            assert len(set([len(lbl.basis_element_labels[0]) for lbl in fixed_errorgen_layer])) == 1, msg
                  
        self.fixed_errorgen_layer = fixed_errorgen_layer


    def eoc_error_channel(self, circuit: _Circuit, include_spam: bool=True, use_bch: bool=False,
                          bch_kwargs: dict=None, mx_basis: Union[_Basis, str]='pp', 
                          circuit_conversion_kwargs: dict=None,
                          num_workers: Union[int, str, None] = None,
                          pool: Optional[Union[_SharedWorkerPool, _mppool.Pool]] = None) -> _np.ndarray:
        """
        Propagate all of the error generators for each circuit layer to the end of the circuit
        and return the result of exponentiating these error generators, and if necessary taking
        their products, to return the end of circuit error channel.

        Parameters
        ----------
        circuit : `Circuit`
            Circuit to construct a set of post gate error generators for.

        include_spam : bool, optional (default True)
            If True then we include in the propagation the error generators associated
            with state preparation and measurement.

        use_bch : bool, optional (default False)
            If True use the BCH approximation as part of the propagation algorithm.

        bch_kwarg : dict, optional (default None)
            Only used is `use_bch` is True, this dictionary contains a set of
            BCH-specific kwargs which are passed to `propagate_errorgens_bch`.

        mx_basis : Basis or str, optional (default 'pp')
            Either a `Basis` object, or a string which can be cast to a `Basis`, specifying the
            basis in which to return the process matrix for the error channel.

        circuit_conversion_kwargs : dict, optional (default None)
            A set of optional kwargs which will be passed into the `convert_to_stim_tableau_layers`
            method of the `Circuit` class to control the behavior of the conversion. Please see the
            documentation for this method for additional information on supported arguments and
            values.

        num_workers : int, str, or None, optional
            Target worker count for parallel evaluation.

        pool : Pool or SharedWorkerPool, optional
            Existing worker pool to reuse.

        Returns
        -------
        eoc_error_channel : numpy.ndarray
            A numpy array corresponding to the end-of-circuit error channel resulting
            from the propagated error generators. 
        """

        if use_bch:
            kw = bch_kwargs.copy() if bch_kwargs is not None else {}
            kw.setdefault('num_workers', num_workers)
            kw.setdefault('pool', pool)
            propagated_error_generator = self.propagate_errorgens_bch(circuit, circuit_conversion_kwargs=circuit_conversion_kwargs, **kw)
            #convert this to a process matrix
            return _spl.expm(self.errorgen_layer_dict_to_errorgen(propagated_error_generator, mx_basis='pp'))
            
        else:
            propagated_error_generators = self.propagate_errorgens(
                circuit, include_spam=include_spam, circuit_conversion_kwargs=circuit_conversion_kwargs,
                num_workers=num_workers, pool=pool
            )
            #loop though the propagated error generator layers and construct their error generators.
            #Then exponentiate
            exp_error_generators = []
            for err_gen_layer in propagated_error_generators:
                if err_gen_layer: #if not empty.
                    #Keep the error generator in the standard basis until after the end-of-circuit
                    #channel is constructed so we can reduce the overhead of changing basis.
                    exp_error_generators.append(_spl.expm(self.errorgen_layer_dict_to_errorgen(err_gen_layer, mx_basis='pp')))
            #Next take the product of these exponentiated error generators.
            #These are in circuit ordering, so reverse for matmul.
            exp_error_generators.reverse()
            if len(exp_error_generators)>1:
                eoc_error_channel = _np.linalg.multi_dot(exp_error_generators)
            else:
                eoc_error_channel = exp_error_generators[0]
           
            if mx_basis != 'pp':
                eoc_error_channel = _bt.change_basis(eoc_error_channel, from_basis='pp', to_basis=mx_basis)

        return eoc_error_channel
    #
    #def averaged_eoc_error_channel(self, circuit, include_spam=True, mx_basis='pp'):
    #    """
    #    Propagate all of the error generators for each circuit layer to the end of the circuit,
    #    then apply a second order cumulant expansion to approximate the average of the end of circuit
    #    error channel over the values error generator rates that are stochastic processes.
#
    #    Parameters
    #    ----------
    #    circuit : `Circuit`
    #        Circuit to construct a set of post gate error generators for.
#
    #    include_spam : bool, optional (default True)
    #        If True then we include in the propagation the error generators associated
    #        with state preparation and measurement.
#
    #    mx_basis : Basis or str, optional (default 'pp')
    #        Either a `Basis` object, or a string which can be cast to a `Basis`, specifying the
    #        basis in which to return the process matrix for the error channel.
#
    #    Returns
    #    -------
    #    avg_eoc_error_channel : numpy.ndarray
    #        A numpy array corresponding to the end-of-circuit error channel resulting
    #        from the propagated error generators and averaging over the stochastic processes
    #        for the error generator rates using a second order cumulant approximation.
    #    """
#
    #    #propagate_errorgens_nonmarkovian returns a list of list of 
    #    propagated_error_generators = self.propagate_errorgens_nonmarkovian(circuit, include_spam)
    #    
    #    #construct the nonmarkovian propagators
    #    for i in range(len(propagated_error_generators)):
    #        for j in range(i+1):
    #            if i==j:
    #                #<L_s> term:
    #                pass
    #                #prop_contrib = amam
    #            else:
    #                pass
    #          
    #    
    #    #loop though the propagated error generator layers and construct their error generators.
    #    #Then exponentiate
    #    exp_error_generators = []
    #    for err_gen_layer_list in propagated_error_generators:
    #        if err_gen_layer_list: #if not empty. Should be length one if not empty.
    #            #Keep the error generator in the standard basis until after the end-of-circuit
    #            #channel is constructed so we can reduce the overhead of changing basis.
    #            exp_error_generators.append(_spl.expm(self.errorgen_layer_dict_to_errorgen(err_gen_layer_list[0], mx_basis='std')))
    #    #Next take the product of these exponentiated error generators.
    #    #These are in circuit ordering, so reverse for matmul.
    #    exp_error_generators.reverse()
    #    eoc_error_channel = _np.linalg.multi_dot(exp_error_generators)
    #    eoc_error_channel = _bt.change_basis(eoc_error_channel, from_basis='std', to_basis='pp')
#
    #    return eoc_error_channel
#

    def propagate_errorgens(self, circuit: _Circuit, include_spam: bool=True, 
                            circuit_conversion_kwargs: dict=None,
                            num_workers: Union[int, str, None] = None,
                            pool: Optional[Union[_SharedWorkerPool, _mppool.Pool]] = None):
        """
        Propagate all of the error generators for each circuit layer to the end without
        any recombinations or averaging.

        Parameters
        ----------
        circuit : `Circuit`
            Circuit to construct a set of post gate error generators for.

        include_spam : bool, optional (default True)
            If True then we include in the propagation the error generators associated
            with state preparation and measurement.

        circuit_conversion_kwargs : dict, optional (default None)
            A set of optional kwargs which will be passed into the `convert_to_stim_tableau_layers`
            method of the `Circuit` class to control the behavior of the conversion. Please see the
            documentation for this method for additional information on supported arguments and
            values.

        num_workers : int, str, or None, optional
            Target worker count (defaults to None for sequential fast-path; pass 'auto'
            or an integer to enable parallel execution across layer blocks).

        pool : Pool or SharedWorkerPool, optional
            Existing worker pool to reuse.

        Returns
        -------
        propagated_errorgen_layers : list of lists of dictionaries
            A list of lists of dictionaries, each corresponding to the result of propagating
            an error generator layer through to the end of the circuit.
        """
        #TODO: Check for proper handling of empty circuit and length 1 circuits.

        #start by converting the input circuit into a list of stim Tableaus with the 
        #first element dropped.
        stim_layers = self.construct_stim_layers(circuit, drop_first_layer = not include_spam, circuit_conversion_kwargs=circuit_conversion_kwargs)
        
        #We next want to construct a new set of Tableaus corresponding to the cumulative products
        #of each of the circuit layers with those that follow. These Tableaus correspond to the
        #clifford operations each error generator will be propagated through in order to reach the
        #end of the circuit.
        propagation_layers = self.construct_propagation_layers(stim_layers)

        #Next we take the input circuit and construct a list of dictionaries, each corresponding
        #to the error generators for a particular gate layer.
        #TODO: Add proper inferencing for number of qubits:
        from pygsti.circuits.circuitparser.constants import POVM_TARGET_DEFER
        assert circuit.line_labels is not None and circuit.line_labels != (POVM_TARGET_DEFER,)
        errorgen_layers = self.construct_errorgen_layers(circuit, len(circuit.line_labels), include_spam)

        workers = _determine_num_workers(num_workers) if pool is None else _resolve_pool_workers(pool)
        if workers < 1:
            raise ValueError(f"Worker count must be at least 1, got {workers}.")
        n_q = len(circuit.line_labels)
        avg_k = sum(len(l) for l in errorgen_layers) // max(1, len(errorgen_layers))

        # Strategic single-point memory check for layer propagation (evaluates sequential, pool, and worker configurations)
        if len(errorgen_layers) > 1:
            _warn_if_insufficient_memory(
                estimate_propagation_peak_memory(n_q, len(errorgen_layers), avg_k, workers),
                task_name="propagate_errorgens"
            )

        should_par = _should_parallelize_layer_prop(n_q, len(errorgen_layers), avg_k, num_workers=workers) if workers > 1 else False
        pass_workers = workers if should_par else 1
        propagated_errorgen_layers = self._propagate_errorgen_layers(
            errorgen_layers, propagation_layers, include_spam=include_spam,
            num_workers=pass_workers, pool=pool
        )

        return propagated_errorgen_layers
        

    def propagate_errorgens_bch(self, circuit: _Circuit, bch_order: int=1, include_spam: bool=True, truncation_threshold: float=1e-14, 
                                mode: Literal['magnus', 'pairwise']='magnus', circuit_conversion_kwargs: dict=None,
                                num_workers: Union[int, str, None] = None,
                                pool: Optional[Union[_SharedWorkerPool, _mppool.Pool]] = None):
        """
        Propagate all of the error generators for each circuit to the end,
        performing approximation/recombination using the BCH approximation.

        Parameters
        ----------
        circuit : `Circuit`
            Circuit to construct a set of post gate error generators for.

        bch_order : int, optional (default 1)
            Order of the BCH approximation to use. Up to third order is supported
            in 'magnus' mode (up to fifth order in the deprecated 'pairwise' mode).
 
        include_spam : bool, optional (default True)
            If True then we include in the propagation the error generators associated
            with state preparation and measurement.

        truncation_threshold : float, optional (default 1e-14)
            Threshold below which any error generators with magnitudes below this value
            are truncated during the BCH approximation.
        
        mode : str, optional ('magnus' default)
            This specifies whether to apply the BCH approximation using a given order
            of the Magnus expansion (default mode of 'magnus') or via repeated application of
            the pairwise BCH of the given order 'pairwise'. 'magnus' mode supports up to 
            the third-order Magnus expansion, while 'pairwise' supports up to fifth-order
            in the BCH approximation.

            .. deprecated::
                'pairwise' mode is deprecated and will be removed in a future release; using
                it emits a `pyGSTiDeprecationWarning`. Migrate to the Magnus expansion
                implementation ('magnus').
        
        circuit_conversion_kwargs : dict, optional (default None)
            A set of optional kwargs which will be passed into the `convert_to_stim_tableau_layers`
            method of the `Circuit` class to control the behavior of the conversion. Please see the
            documentation for this method for additional information on supported arguments and
            values.

        num_workers : int, str, or None, optional
            Target worker count (defaults to None for sequential fast-path; pass 'auto'
            or an integer to enable parallel execution across layer propagation and Magnus stages).

        pool : Pool or SharedWorkerPool, optional
            Existing worker pool to reuse across workflow stages.
        """

        if mode == 'pairwise':
            warnings.warn("The 'pairwise' mode of ErrorGeneratorPropagator.propagate_errorgens_bch (repeated pairwise "
                          "application of the BCH approximation) is deprecated and will be removed in a future release "
                          "of pyGSTi. Please migrate to the Magnus expansion implementation, mode='magnus' (the "
                          "default), which supports bch_order values of 1, 2 and 3.",
                          _pyGSTiDeprecationWarning, stacklevel=2)
        elif mode != 'magnus':
            raise ValueError(f"Unrecognized mode '{mode}'; expected 'magnus' or 'pairwise'.")

        # One pool shared by the propagation and Magnus stages. When the caller does not supply a
        # pool, a lazy one is used: its workers start only if (and when) a stage decides that its
        # workload merits parallelism, so an all-serial run never starts any processes, while e.g.
        # a serial propagation followed by a parallel Magnus expansion starts the pool exactly once.
        # (The deprecated pairwise mode has no parallel stage beyond propagation.)
        with _pool_scope(num_workers, pool, prewarm_packages=_eprop.EGPROP_PREWARM_PACKAGES) as stage_pool:
            propagated_errorgen_layers = self.propagate_errorgens(
                circuit, include_spam=include_spam, circuit_conversion_kwargs=circuit_conversion_kwargs,
                pool=stage_pool
            )
            #if length one no need to do anything.
            if len(propagated_errorgen_layers)==1:
                return propagated_errorgen_layers[0]

            if mode == 'magnus':
                assert bch_order<=3, f'The highest order Magnus expansion supported is currently third-order, requested {bch_order}.'
                combined_err_layer = _eprop.magnus_expansion(
                    propagated_errorgen_layers, magnus_order=bch_order,
                    truncation_threshold=truncation_threshold,
                    pool=stage_pool
                )

            else:  # 'pairwise' (deprecated, see above)
                assert bch_order<=5, f'The highest order pairwise BCH expansion supported is currently fifth-order, requested {bch_order}.'
                #iterate through in reverse order (the propagated layers are
                #in circuit ordering and not matrix multiplication ordering at the moment)
                #and combine the terms pairwise
                combined_err_layer = propagated_errorgen_layers[-1]
                for i in range(len(propagated_errorgen_layers)-2, -1, -1):
                    combined_err_layer = _eprop.bch_approximation(
                        combined_err_layer, propagated_errorgen_layers[i],
                        bch_order=bch_order, truncation_threshold=truncation_threshold
                    )

        return combined_err_layer
        
        
#    def propagate_errorgens_nonmarkovian(self, circuit, include_spam=True):
#        """
#        Propagate all of the error generators for each circuit layer to the end without
#        any recombinations or averaging. This version also only track the overall modifier/weighting
#        factor picked up by each of the final error generators over the course of the optimization,
#        with the actual rates introduced in subsequent stages.
#
#        Parameters
#        ----------
#        circuit : `Circuit`
#            Circuit to construct a set of post gate error generators for.
#
#        include_spam : bool, optional (default True)
#            If True then we include in the propagation the error generators associated
#            with state preparation and measurement.
#
#        Returns
#        -------
#        propagated_errorgen_layers : list of lists of dictionaries
#            A list of lists of dictionaries, each corresponding to the result of propagating
#            an error generator layer through to the end of the circuit.
#
#        """
#        #start by converting the input circuit into a list of stim Tableaus with the 
#        #first element dropped.
#        stim_layers = self.construct_stim_layers(circuit, drop_first_layer = not include_spam)
#        
#        #We next want to construct a new set of Tableaus corresponding to the cumulative products
#        #of each of the circuit layers with those that follow. These Tableaus correspond to the
#        #clifford operations each error generator will be propagated through in order to reach the
#        #end of the circuit.
#        propagation_layers = self.construct_propagation_layers(stim_layers)
#
#        #Next we take the input circuit and construct a list of dictionaries, each corresponding
#        #to the error generators for a particular gate layer.
#        #TODO: Add proper inferencing for number of qubits:
#        assert circuit.line_labels is not None and circuit.line_labels != ('*',)
#        errorgen_layers = self.construct_errorgen_layers(circuit, len(circuit.line_labels), include_spam, 
#                                                         include_circuit_time=True, fixed_rate=1)
#        #propagate the errorgen_layers through the propagation_layers to get a list
#        #of end of circuit error generator dictionaries.
#        propagated_errorgen_layers = self._propagate_errorgen_layers(errorgen_layers, propagation_layers, include_spam)
#
#        #in the context of doing propagation for nonmarkovianity we won't be using BCH, so do a partial flattening
#        #of this data structure.
#        propagated_errorgen_layers = [errorgen_layers[0] for errorgen_layers in propagated_errorgen_layers]
#
#        return propagated_errorgen_layers

    #TODO: Refactor this to just use the concatenation of the individual maps.
    def errorgen_transform_map(self, circuit: _Circuit, include_spam: bool=True, 
                               circuit_conversion_kwargs: dict=None) -> dict[tuple[_LSE, int], tuple[_LSE, complex]]:
        """
        Construct a map giving the relationship between input error generators and their final
        value following propagation through the circuit.  

        Parameters
        ----------
        circuit : `Circuit`
            Circuit to construct error generator transform map for.

        include_spam : bool, optional (default True)
            If True then we include in the propagation the error generators associated
            with state preparation and measurement.

        circuit_conversion_kwargs : dict, optional (default None)
            A set of optional kwargs which will be passed into the `convert_to_stim_tableau_layers`
            method of the `Circuit` class to control the behavior of the conversion. Please see the
            documentation for this method for additional information on supported arguments and
            values.
        """
        #start by converting the input circuit into a list of stim Tableaus with the 
        #first element dropped.
        stim_layers = self.construct_stim_layers(circuit, drop_first_layer = not include_spam, circuit_conversion_kwargs=circuit_conversion_kwargs)
        
        #We next want to construct a new set of Tableaus corresponding to the cumulative products
        #of each of the circuit layers with those that follow. These Tableaus correspond to the
        #clifford operations each error generator will be propagated through in order to reach the
        #end of the circuit.
        propagation_layers = self.construct_propagation_layers(stim_layers)

        #Next we take the input circuit and construct a list of dictionaries, each corresponding
        #to the error generators for a particular gate layer.
        #TODO: Add proper inferencing for number of qubits:
        from pygsti.circuits.circuitparser.constants import POVM_TARGET_DEFER
        assert circuit.line_labels is not None and circuit.line_labels != (POVM_TARGET_DEFER,)
        errorgen_layers = self.construct_errorgen_layers(circuit, len(circuit.line_labels), include_spam, fixed_rate=1)
        #propagate the errorgen_layers through the propagation_layers to get a list
        #of end of circuit error generator dictionaries.
        propagated_errorgen_layers = self._propagate_errorgen_layers(errorgen_layers, propagation_layers, include_spam)

        #there should be a one-to-one mapping between the index into propagated_errorgen_layers and the
        #index of the circuit layer where the error generators in that propagated layer originated.
        #Moreover, LocalStimErrorgenLabels remember who they were at instantiation.
        input_output_errgen_map = dict()
        for i, output_layer in enumerate(propagated_errorgen_layers):
            for output_label, output_rate in output_layer.items():
                original_label = _LSE.cast(output_label.initial_label)
                input_output_errgen_map[(original_label, i)] = (output_label, output_rate)

        return input_output_errgen_map
    
    def errorgen_transform_maps(self, circuit: _Circuit, include_spam: bool=True, 
                                circuit_conversion_kwargs: dict=None) -> list[dict[tuple[_LSE, int], tuple[_LSE, complex]]]:
        """
        Construct a list of maps giving the relationship between input error generators and their final
        value following propagation through the circuit on an input-layer-by-input-layer basis.  

        Parameters
        ----------
        circuit : `Circuit`
            Circuit to construct error generator transform map for.

        include_spam : bool, optional (default True)
            If True then we include in the propagation the error generators associated
            with state preparation and measurement.

        circuit_conversion_kwargs : dict, optional (default None)
            A set of optional kwargs which will be passed into the `convert_to_stim_tableau_layers`
            method of the `Circuit` class to control the behavior of the conversion. Please see the
            documentation for this method for additional information on supported arguments and
            values.

        Returns
        -------
        list of dicts
            A list of dictionaries whose keys are tuples consisting of input error generators and circuit layer indices
            and whose values are tuples of output error generators and the corresponding accumulated phase.
        """
        #start by converting the input circuit into a list of stim Tableaus with the 
        #first element dropped.
        stim_layers = self.construct_stim_layers(circuit, drop_first_layer = not include_spam, circuit_conversion_kwargs=circuit_conversion_kwargs)
        
        #We next want to construct a new set of Tableaus corresponding to the cumulative products
        #of each of the circuit layers with those that follow. These Tableaus correspond to the
        #clifford operations each error generator will be propagated through in order to reach the
        #end of the circuit.
        propagation_layers = self.construct_propagation_layers(stim_layers)

        #Next we take the input circuit and construct a list of dictionaries, each corresponding
        #to the error generators for a particular gate layer.
        #TODO: Add proper inferencing for number of qubits:
        from pygsti.circuits.circuitparser.constants import POVM_TARGET_DEFER
        assert circuit.line_labels is not None and circuit.line_labels != (POVM_TARGET_DEFER,)
        errorgen_layers = self.construct_errorgen_layers(circuit, len(circuit.line_labels), include_spam, fixed_rate=1)
        #propagate the errorgen_layers through the propagation_layers to get a list
        #of end of circuit error generator dictionaries.
        propagated_errorgen_layers = self._propagate_errorgen_layers(errorgen_layers, propagation_layers, include_spam)

        #there should be a one-to-one mapping between the index into propagated_errorgen_layers and the
        #index of the circuit layer where the error generators in that propagated layer originated.
        #Moreover, LocalStimErrorgenLabels remember who they were at instantiation.
        input_output_errgen_maps = [dict() for _ in range(len(propagated_errorgen_layers))]
        for i, output_layer in enumerate(propagated_errorgen_layers):
            for output_label, output_rate in output_layer.items():
                original_label = _LSE.cast(output_label.initial_label)
                input_output_errgen_maps[i][(original_label, i)] = (output_label, output_rate)

        return input_output_errgen_maps

    def construct_stim_layers(self, circuit: _Circuit, drop_first_layer: bool=True, circuit_conversion_kwargs: dict=None) -> list[stim.Tableau]:
        """
        Converts a `Circuit` to a list of stim Tableau objects corresponding to each
        gate layer.

        Parameters
        ----------
        circuit : `Circuit`
            Circuit to convert.
        
        drop_first_layer : bool, optional (default True)
            If True the first Tableau for the first gate layer is dropped in the returned output.
            This default setting is what is primarily used in the context of error generator 
            propagation.
        
        circuit_conversion_kwargs : dict, optional (default None)
            A set of optional kwargs which will be passed into the `convert_to_stim_tableau_layers`
            method of the `Circuit` class to control the behavior of the conversion. Please see the
            documentation for this method for additional information on supported arguments and
            values.

        Returns
        -------
        stim_layers : list of `stim.Tableau`
            A list of `stim.Tableau` objects, each corresponding to the ideal Clifford operation
            for each layer of the input pygsti `Circuit`, with the first layer optionally dropped.
        """

        if circuit_conversion_kwargs is None:
            circuit_conversion_kwargs = {}
        if 'gate_name_conversions' not in circuit_conversion_kwargs:
            circuit_conversion_kwargs['gate_name_conversions'] = standard_gatenames_stim_conversions()

        stim_layers=circuit.convert_to_stim_tableau_layers(**circuit_conversion_kwargs)
        if drop_first_layer and len(stim_layers)>0:
            stim_layers = stim_layers[1:]
        return stim_layers
    
    def construct_propagation_layers(self, stim_layers: list[stim.Tableau]) -> list[stim.Tableau]:
        """
        Construct a list of stim Tableau objects corresponding to the Clifford
        operation each error generator will be propagated through. This corresponds
        to a list of cumulative products of the ideal operations, but in reverse.
        I.e. the initial entry corresponds to the product (in matrix multiplication order)
        of all elements of `stim_layers`, the second entry is the product of the elements of
        `stim_layers[1:]`, then `stim_layers[2:]` and so on until the last entry which is
        `stim_layers[-1]`.

        Parameters
        ----------
        stim_layers : list of stim.Tableau
            The list of stim.Tableau objects corresponding to a set of ideal Clifford
            operation for each circuit layer through which we will be propagating error
            generators.

        Returns
        -------
        propagation_layers : list of `stim.Tableau`
            A list of `stim.Tableau` objects, each corresponding to a cumulative product of 
            ideal Clifford operations for a set of circuit layers, each corresponding to a layer
            of operations which we will be propagating error generators through. 
        """
        if len(stim_layers) > 1:
            propagation_layers = [0]*len(stim_layers)
            #if propagation_layers is empty that means that stim_layers was empty
            #final propagation layer is the final stim layer for the circuit
            propagation_layers[-1] = stim_layers[-1]
            for layer_idx in reversed(range(len(stim_layers)-1)):
                propagation_layers[layer_idx] = propagation_layers[layer_idx+1]*stim_layers[layer_idx]
        elif len(stim_layers) == 1:
            propagation_layers = stim_layers
        else:
            propagation_layers = []
        return propagation_layers

    def construct_errorgen_layers(self, circuit, num_qubits, include_spam=True, include_circuit_time=False, fixed_rate=None):
        """
        Construct a list of dictionaries corresponding to the error generators for each circuit layer.
        
        Parameters
        ----------
        circuit : `Circuit`
            Circuit to construct the error generator layers for.
        
        num_qubits : int
            Total number of qubits, used for padding out error generator coefficient labels.

        include_spam : bool, optional (default True)
            If True then include the error generators for state preparation and measurement.
        
        include_circuit_time : bool, optional (default False)
            If True then include as part of the error generator coefficient labels the circuit
            time from which that error generator arose.
        
        fixed_rate : float, optional (default None)
            If specified this rate is used for all of the error generator coefficients, overriding the
            value currently found in the model.
        Returns
        -------
        List of dictionaries, each one containing the error generator coefficients and rates for a circuit layer,
        with the error generator coefficients now represented using LocalStimErrorgenLabel.

        """
        

        #TODO: Infer the number of qubits from the model and/or the circuit somehow.
        #Pull out the error generator dictionaries for each operation (may need to generalize this for implicit models):
        #model_error_generator_dict = dict() #key will be a label and value the lindblad error generator dictionary.
        #for op_lbl, op in self.model.operations.items():
        #    #TODO add assertion that the operation is a lindblad error generator type modelmember.
        #    model_error_generator_dict[op_lbl] = op.errorgen_coefficients()
        #add in the error generators for the prep and measurement if needed.
        #if include_spam:
        #    for prep_lbl, prep in self.model.preps.items():
        #        model_error_generator_dict[prep_lbl] = prep.errorgen_coefficients()
        #    for povm_lbl, povm in self.model.povms.items():
        #        model_error_generator_dict[povm_lbl] = povm.errorgen_coefficients()

        #TODO: add circuit time handling, and add in check for conflict with fixed_rate.
        if self.fixed_errorgen_layer is not None:
            if self.fixed_errorgen_layer:
                #ensure the number of qubits for the error generator label matches the circuit.
                msg = 'Mismatch between number of qubits in support of self.fixed_errorgen_layer and the input circuit.'
                first_errorgen_label = next(iter(self.fixed_errorgen_layer))
                assert len(first_errorgen_label.basis_element_labels[0]) == circuit.width, msg
            #if include_spam is True tack on an extra two copies for the state prep and measurement layers
            num_layers = len(circuit)+2 if include_spam else len(circuit)
            
            # if using a fixed rate construct a new version of the fixed error generator dictionary with said rates.
            #TODO: I probably don't need the shallow copy operation, maybe remove this?
            if fixed_rate is not None:
                fixed_rate_errorgen = {lbl: fixed_rate for lbl in self.fixed_errorgen_layer}
                errorgen_dicts_by_layer = [fixed_rate_errorgen.copy() for _ in range(num_layers)]
            else:
                errorgen_dicts_by_layer = [self.fixed_errorgen_layer.copy() for _ in range(num_layers)]
            return errorgen_dicts_by_layer
            
        #If including spam then start by completing the circuit (i.e. adding in the explicit SPAM labels).
        if include_spam:
            circuit = self.model.complete_circuit(circuit)

        #TODO: Generalize circuit time to not be in one-to-one correspondence with the layer index.
        errorgen_dicts_by_layer = []

        #cache the error generator coefficients for a circuit layer to accelerate cases where we've already seen that layer.
        circuit_layer_errorgen_cache = dict()

        for j in range(len(circuit)):
            circuit_layer = circuit[j] # get the layer
            #can probably relax this if we detect that the model is a crosstalk free model.
            #assert isinstance(circuit_layer, Label), 'Correct support for parallel gates is still under development.'
            errorgen_layer = dict()

            layer_errorgen_coeff_dict = circuit_layer_errorgen_cache.get(circuit_layer, None)
            if layer_errorgen_coeff_dict is None:
                layer_errorgen_coeff_dict = self.model.circuit_layer_operator(circuit_layer).errorgen_coefficients(label_type='local') #get the errors for the gate
                circuit_layer_errorgen_cache[circuit_layer] = layer_errorgen_coeff_dict
            
            for errgen_coeff_lbl, rate in layer_errorgen_coeff_dict.items(): #for an error in the accompanying error dictionary 
                #only track this error generator if its rate is not exactly zero. #TODO: Add more flexible initial truncation logic.
                if rate !=0 or fixed_rate is not None:
                    initial_label = errgen_coeff_lbl
                    #TODO: Can probably replace this function call with `padded_basis_element_labels` method of `GlobalElementaryErrorgenLabel`
                    paulis = _eprop.errgen_coeff_label_to_stim_pauli_strs(errgen_coeff_lbl, num_qubits)
                    pauli_strs = errgen_coeff_lbl.basis_element_labels #get the original python string reps from local labels
                    # The model's local labels keep the pair order of the gate they were embedded from,
                    # which after padding to the full width need not be the canonical (string-sorted)
                    # order every LocalStimErrorgenLabel must have. Reorder here, negating the rate for
                    # A (A_{Q,P} = -A_{P,Q}; free for C); the label then records the canonical form as
                    # its initial label (the lazy default) so that transform maps key on it too. A
                    # `fixed_rate` is the rate *of the canonical label* and is not negated: the transform
                    # maps (fixed_rate=1) must report only the propagation sign of the canonical label.
                    if len(pauli_strs) == 2 and pauli_strs[1] < pauli_strs[0]:
                        paulis = paulis[::-1]
                        pauli_strs = pauli_strs[::-1]
                        initial_label = None
                        if errgen_coeff_lbl.errorgen_type == 'A':
                            rate = -rate
                    if fixed_rate is not None:
                        rate = fixed_rate
                    errorgen_layer[_LSE(errgen_coeff_lbl.errorgen_type, paulis, circuit_time=j if include_circuit_time else None,
                                        initial_label=initial_label, pauli_str_reps=pauli_strs)] = rate
            errorgen_dicts_by_layer.append(errorgen_layer)
        return errorgen_dicts_by_layer
    
    def _propagate_errorgen_layers(self, errorgen_layers, propagation_layers, include_spam=True,
                                   num_workers: Union[int, str, None] = None,
                                   pool: Optional[Union[_SharedWorkerPool, _mppool.Pool]] = None):
        """
        Propagates the error generator layers through each of the corresponding propagation layers
        (i.e. the clifford operations for the remainder of the circuit). This results in a list of 
        lists of dictionaries, where each sublist corresponds to an order of the BCH approximation 
        (when not using the BCH approximation this list will be length 1), and the dictionaries
        correspond to end of circuit error generators and rates.

        Parameters
        ----------
        errorgen_layers : list of lists of dicts
            Each sublist corresponds to a circuit layer, with these sublists containing dictionaries 
            of the error generator coefficients and rates for a circuit layer. Each dictionary corresponds
            to a different order of the BCH approximation (when not using the BCH approximation this list will
            be length 1).  The error generator coefficients are represented using LocalStimErrorgenLabel.

        propagation_layers : list of `stim.Tableau`
            A list of `stim.Tableau` objects, each corresponding to a cumulative product of 
            ideal Clifford operations for a set of circuit layers, each corresponding to a layer
            of operations which we will be propagating error generators through. 

        include_spam : bool, optional (default True)
            If True then include the error generators for state preparation and measurement
            are included in errogen_layers, and the state preparation error generator should
            be propagated through (the measurement one is simply appended at the end).

        num_workers : int, str, or None, optional
            Target worker count for parallel execution across layer chunks.

        pool : Pool or SharedWorkerPool, optional
            Existing worker pool to reuse.
        
        Returns
        -------
        fully_propagated_layers : list of lists of dicts
            A list of list of dicts with the same structure as errorgen_layers corresponding
            to the results of having propagated each of the error generator layers through
            the circuit to the end.
        """

        #the stopping index in errorgen_layers will depend on whether the measurement error
        #generator is included or not.
        if include_spam:
            stopping_idx = len(errorgen_layers)-2
        else:
            stopping_idx = len(errorgen_layers)-1

        if stopping_idx <= 0:
            return list(errorgen_layers)

        # An explicit num_workers=1 (e.g. passed by `propagate_errorgens` after deciding that the
        # workload does not merit parallelism) forces serial execution even when a pool is supplied.
        if pool is None or num_workers == 1:
            workers = _determine_num_workers(num_workers)
        else:
            workers = _resolve_pool_workers(pool)
        if workers < 1:
            raise ValueError(f"Worker count must be at least 1, got {workers}.")

        if workers == 1 or num_workers is None and pool is None or stopping_idx < 2:
            fully_propagated_layers = []    
            for i in range(stopping_idx):
                err_layer = errorgen_layers[i]
                prop_layer = propagation_layers[i]
                new_error_dict=dict()
                #iterate through dictionary of error generator coefficients and propagate each one.
                for errgen_coeff_lbl in err_layer:
                    propagated_error_gen = errgen_coeff_lbl.propagate_error_gen_tableau(prop_layer, err_layer[errgen_coeff_lbl])
                    new_error_dict[propagated_error_gen[0]] = propagated_error_gen[1]
                fully_propagated_layers.append(new_error_dict)
            #add the final layers which didn't require actual propagation (since they were already at the end).
            fully_propagated_layers.extend(errorgen_layers[stopping_idx:])
            return fully_propagated_layers

        # Chunked parallel propagation across layer blocks
        layer_items = [(i, errorgen_layers[i], propagation_layers[i]) for i in range(stopping_idx)]
        chunk_size = (stopping_idx + workers - 1) // workers
        chunks = [layer_items[i : i + chunk_size] for i in range(0, stopping_idx, chunk_size) if i < stopping_idx]

        if pool is not None:
            chunk_results = pool.map(_prop_layer_chunk_worker, chunks)
        else:
            with _SharedWorkerPool(num_workers=workers, prewarm_packages=_eprop.EGPROP_PREWARM_PACKAGES) as local_pool:
                chunk_results = local_pool.map(_prop_layer_chunk_worker, chunks)

        flat_results = [item for sub in chunk_results for item in sub]
        flat_results.sort(key=lambda x: x[0])
        fully_propagated_layers = [r[1] for r in flat_results]
        fully_propagated_layers.extend(errorgen_layers[stopping_idx:])
        return fully_propagated_layers
    
    
    def errorgen_layer_dict_to_errorgen(self, errorgen_layer, mx_basis='pp'):
        """
        Helper method for converting from an error generator dictionary in the format
        utilized in the `errorgenpropagation` module into a numpy array.

        Parameters
        ----------
        errorgen_layer : dict
            A dictionary containing the error generator coefficients and rates for a circuit layer,
            with the error generator coefficients labels represented using `LocalStimErrorgenLabel`.

        mx_basis : Basis or str, optional (default 'pp')
            Either a `Basis` object, or a string which can be cast to a `Basis`, specifying the
            basis in which to return the error generator.

        return_dense : bool, optional (default False)
            If True return the error generator as a dense numpy array.

        Returns
        -------
        errorgen : numpy.ndarray
            Error generator corresponding to input `errorgen_layer` dictionary as a numpy array.
        """

        #Use the keys of errorgen_layer to construct a new `ExplicitErrorgenBasis` with
        #the elements necessary for the construction of the error generator matrix.

        #Construct a list of new errorgen coefficients by looping through the keys of errorgen_layer
        #and converting them to LocalElementaryErrorgenLabels.      
        local_errorgen_coeffs = [coeff_lbl.to_local_eel() for coeff_lbl in errorgen_layer.keys()]
        eg_types = [lbl.errorgen_type for lbl in local_errorgen_coeffs]
        eg_bels = [lbl.basis_element_labels for lbl in local_errorgen_coeffs]
        basis_1q = _BuiltinBasis('PP', 4)
        if self.model is not None:
            num_qubits = len(self.model.state_space.qubit_labels)
        else: #fixed layer
            first_errorgen_label = next(iter(self.fixed_errorgen_layer))
            num_qubits = len(first_errorgen_label.basis_element_labels[0])

        errorgen = _np.zeros((4**num_qubits, 4**num_qubits), dtype=complex128)
        #do this in blocks of 1000 to reduce memory requirements.
        for eg_typ_batch, eg_bels_batch, eg_rates_batch in zip(_batched(eg_types, 1000), _batched(eg_bels, 1000), _batched(errorgen_layer.values(), 1000)):
            elemgen_matrices = _ot.bulk_create_elementary_errorgen_nqudit(eg_typ_batch, eg_bels_batch, basis_1q, normalize=False,
                                                                        sparse=False, tensorprod_basis=False)

            #Stack the arrays and then use broadcasting to weight them according to the rates
            elemgen_matrices_array = _np.stack(elemgen_matrices, axis=-1)
            weighted_elemgen_matrices_array = _np.array(eg_rates_batch)*elemgen_matrices_array
            weighted_elemgen_matrices_array = _np.real_if_close(weighted_elemgen_matrices_array)
            #The error generator is then just the sum of weighted_elemgen_matrices_array along the third axis.
            errorgen += _np.sum(weighted_elemgen_matrices_array, axis = 2)
        
        #finally need to change from the standard basis (which is what the error generator is currently in)
        #to the pauli basis.
        errorgen = _bt.change_basis(errorgen, from_basis='std', to_basis=mx_basis)#, expect_real=False)
        
        return errorgen


# There's a factor of a half missing in here. 
#def nm_propagators(corr, Elist,qubits):
#    Kms = []
#    for idm in range(len(Elist)):
#        Am=zeros([4**qubits,4**qubits],dtype=complex128)
#        for key in Elist[idm][0]:
#            Am += key.toWeightedErrorBasisMatrix()
#            # This assumes that Elist is in reverse chronological order
#        partials = []
#        for idn in range(idm, len(Elist)):
#            An=zeros([4**qubits,4**qubits],dtype=complex128)
#            for key2 in Elist[idn][0]:
#                An = key2.toWeightedErrorBasisMatrix()
#            partials += [corr[idm,idn] * Am @ An]
#        partials[0] = partials[0]/2
#        Kms += [sum(partials,0)]
#    return Kms

#def averaged_evolution(corr, Elist,qubits):
#    Kms = nm_propagators(corr, Elist,qubits)
#    return multi_dot([expm(Km) for Km in Kms])
       

def _batched(iterable, n):
    """
    Yield successive n-sized batches from an iterable.

    Parameters:
    iterable (iterable): The iterable to divide into batches.
    n (int): The batch size.

    Yields:
    iterable: An iterable containing the next batch of items.
    """
    it = iter(iterable)
    while True:
        batch = list(islice(it, n))
        if not batch:
            break
        yield batch