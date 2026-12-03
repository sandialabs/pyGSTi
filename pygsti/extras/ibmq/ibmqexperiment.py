""" Functions for sending experiments to IBMQ devices and converting the results to pyGSTi objects """
#***************************************************************************************************
# Copyright 2015, 2019 National Technology & Engineering Solutions of Sandia, LLC (NTESS).
# Under the terms of Contract DE-NA0003525 with NTESS, the U.S. Government retains certain rights
# in this software.
# Licensed under the Apache License, Version 2.0 (the "License"); you may not use this file except
# in compliance with the License.  You may obtain a copy of the License at
# http://www.apache.org/licenses/LICENSE-2.0 or in the LICENSE file in the root pyGSTi directory.
#***************************************************************************************************

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Literal, Optional, Union

if TYPE_CHECKING:
    from pygsti.protocols.protocol import ExperimentDesign as _ExperimentDesign
    from pygsti.processors import QuditProcessorSpec as _QuditProcessorSpec
    from qiskit_ibm_runtime import QiskitRuntimeService as _QiskitRuntimeService

from datetime import datetime as _datetime
from functools import partial as _partial
import json as _json
import numpy as _np
import pathlib as _pathlib
import pickle as _pickle
import time as _time
import tqdm as _tqdm
import warnings as _warnings
from collections import defaultdict as _defaultdict

from pygsti.tools._static_tls import warn_if_static_tls as _warn_if_static_tls


# Try to load Qiskit
try:
    import qiskit as _qiskit
    from qiskit.providers import JobStatus as _JobStatus
    from qiskit.providers.fake_provider import GenericBackendV2 as _GenericBackendV2
    from qiskit.transpiler import PassManager as _PassManager
    from qiskit.transpiler.preset_passmanagers import generate_preset_pass_manager as _pass_manager
except Exception as err:
    _warn_if_static_tls(err, 'qiskit')
    _qiskit = None
    _GenericBackendV2 = None

# Try to load IBM Runtime
try:
    try:
        # qiskit-ibm-runtime 0.52 repointed the top-level SamplerV2 at the new client-side
        # sampler, which needs qiskit-aer to run on fake backends and hasn't been validated
        # with this module. The server-side primitive that this module targets moved here.
        from qiskit_ibm_runtime.server_side import SamplerV2 as _Sampler
    except ImportError:
        from qiskit_ibm_runtime import SamplerV2 as _Sampler
    from qiskit_ibm_runtime import Session as _Session
    from qiskit_ibm_runtime import Batch as _Batch
    from qiskit_ibm_runtime import RuntimeJobV2 as _RuntimeJobV2
    from qiskit_ibm_runtime import IBMBackend as _IBMBackend
except ImportError:
    _Sampler = None

# The ConvertToMidCircuitMeasure pass was added in qiskit-ibm-runtime 0.44, so guard it
# separately: older runtimes can still submit jobs as long as they don't need the
# mid-circuit-measurement conversion.
try:
    from qiskit_ibm_runtime.transpiler.passes import ConvertToMidCircuitMeasure
except ImportError:
    ConvertToMidCircuitMeasure = None

try:
    from qiskit_aer import AerSimulator as _AerSimulator
except ImportError as err:
    _warn_if_static_tls(err, 'qiskit_aer')
    _AerSimulator = None

try:
    from bson import json_util as _json_util
except ImportError:
    _json_util = None

from pygsti import data as _data, io as _io
from pygsti.protocols import ProtocolData as _ProtocolData, HasProcessorSpec as _HasPSpec
from pygsti.protocols.protocol import _TreeNode
from pygsti.io import metadir as _metadir
from pygsti.tools.exceptions import pyGSTiDeprecationWarning as _pyGSTiDeprecationWarning


# IBM's currently-published per-job/per-circuit hard limits (docs.quantum.ibm.com), used to
# validate batches before submission. A fourth documented limit (26.8M weighted
# control-instructions per qubit per job) is not enforced here -- too complex to compute
# precisely for a currently-theoretical concern at typical batch sizes.
MAX_EXECUTIONS_PER_JOB = 10_000_000
MAX_TWO_QUBIT_GATES_PER_CIRCUIT = 5_000_000
MAX_RZ_GATES_PER_CIRCUIT = 30_000_000
MAX_SX_GATES_PER_CIRCUIT = 20_000_000

# Heuristic sizing for circuits_per_batch="auto": targets a job duration near IBM's
# recommended window, biased toward the top end since the estimate below is conservative.
# DEFAULT_REP_DELAY_SECONDS and CIRCUIT_OVERHEAD_SECONDS are fallback/overhead values
# used when the backend doesn't expose better timing information.
TARGET_JOB_DURATION_SECONDS = 240
DEFAULT_REP_DELAY_SECONDS = 250e-6
CIRCUIT_OVERHEAD_SECONDS = 2


# Needs to be defined first for multiprocessing reasons
def _transpile_batch(
    circs: list,
    pass_manager: _PassManager,
    direct_to_qiskit: bool,
    qasm_convert_kwargs: Optional[dict] = None,
    qiskit_convert_kwargs: Optional[dict] = None,
    mcm_pass_manager: Optional[_PassManager] = None,
) -> list:
    batch = []
    for circ in circs:
        # TODO: Replace this with direct to qiskit
        if direct_to_qiskit:
            qiskit_qc = circ.convert_to_qiskit(**qiskit_convert_kwargs)
        else:
            pygsti_openqasm_circ = circ.convert_to_openqasm(**qasm_convert_kwargs)
            qiskit_qc = _qiskit.QuantumCircuit.from_qasm_str(pygsti_openqasm_circ)

            num_IMs = sum(1 for i in range(circ.num_layers) for g in circ.layer_label(i).components if g.name == 'Iz')
            if num_IMs > 0:
                im_dict = {i: '?' for i in range(num_IMs)}
            else:
                im_dict = None

            ordered_data_indices = [
                num_IMs + (
                    int(label[1:]) if (
                        isinstance(label, str)
                        and len(label) >= 2
                        and label[0] == 'Q'
                        and label[1:].isnumeric()
                    ) else (int(label) if isinstance(label, str) and label.isdigit() else label)
                )
                for label in circ.line_labels
            ]

            qiskit_qc.metadata = {
                'im_dict': im_dict,
                'ordered_data_indices': ordered_data_indices
            }

        batch.append(qiskit_qc)

    # First run the normal transpilation flow.
    out_batch = pass_manager.run(batch)

    # Then convert eligible non-terminal measure ops to measure_2.
    if mcm_pass_manager is not None:
        out_batch = mcm_pass_manager.run(out_batch)

    return out_batch



class IBMQExperiment(_TreeNode, _HasPSpec):
    """
    A object that converts pyGSTi ExperimentDesigns into jobs to be submitted to IBM Q, submits these
    jobs to IBM Q and receives the results.
    """

    @classmethod
    def from_dir(cls, dirname: Union[str, _pathlib.Path], regen_jobs: bool = False,
                 service: Optional[_QiskitRuntimeService] = None,
                 new_checkpoint_path: Optional[Union[str, _pathlib.Path]] = None) -> IBMQExperiment:
        """
        Initialize a new IBMQExperiment object from `dirname`.

        Parameters
        ----------
        dirname : str
            The directory name.
        
        regen_jobs: bool, optional
            Whether to recreate the RuntimeJobs from IBMQ based on the job ides.
            Defaults to False. You should set this to True if you would like to
            call monitor() or retrieve_results().
        
        service: QiskitRuntimeService
            Service used to retrieve RuntimeJobs from IBMQ based on job_ids
            (if regen_jobs is True).
        
        new_checkpoint_path: str, optional
            A string for the path to use for writing intermediate checkpoint
            files to disk. If None, this defaults to using the same checkpoint
            as the serialized IBMQExperiment object. If provided, this will be
            the new checkpoint path used moving forward. Note that this can be
            the desired {dirname} for an eventual `write({dirname})` call, i.e. the
            serialized IBMQExperiment checkpoint after a successful `retrieve_results()`
            is equivalent to the serialized IBMQExperiment after `write()`.

        Returns
        -------
        IBMQExperiment
        """
        p = _pathlib.Path(dirname)
        edesign = _io.read_edesign_from_dir(dirname)
        
        try:
            exp_dir = p / 'ibmqexperiment'
            attributes_from_meta = _io.load_meta_based_dir(exp_dir)

            if attributes_from_meta['batch_results'] is None:
                attributes_from_meta['batch_results'] = []

            # Don't override checkpoint during this construction
            ret = cls(edesign, None, disable_checkpointing=True)
            ret.__dict__.update(attributes_from_meta)
            ret.edesign = edesign
        except KeyError:
            _warnings.warn("Failed to load ibmqexperiment, falling back to old serialization format logic")

            # Don't override checkpoint during this construction
            ret = cls(edesign, None, disable_checkpointing=True)
            with open(p / 'ibmqexperiment' / 'meta.json', 'r') as f:
                from_json = _json.load(f)
            ret.__dict__.update(from_json)

            # Old keys to new class members
            key_attr_map = {
                'pspec': ('processor_spec', None),
                'pygsti_circuits': ('pygsti_circuit_batches', []),
                'pygsti_openqasm_circuits': ('qasm_circuit_batches', []),
                'submit_time_calibration_data': ('submit_time_calibration_data', []),
                'batch_result_object': ('batch_results', [])
            }

            for key, (attr, def_val) in key_attr_map.items():
                with open(p / f'ibmqexperiment' / '{key}.pkl', 'rb') as f:
                    try:
                        setattr(ret, attr, _pickle.load(f))
                    except:
                        _warnings.warn(f"Couldn't unpickle {key}, so setting {attr} to {def_val}.")
                        setattr(ret, attr, def_val)

        # Handle nonstandard serialization
        try:
            data = _ProtocolData.from_dir(p, preloaded_edesign=edesign)
            ret.data = data
        except:
            pass
        
        if ret.qiskit_isa_circuit_batches is None:
            ret.qiskit_isa_circuit_batches = []
        
        # Regenerate Qiskit RuntimeJobs
        ret.qjobs = []
        if regen_jobs:
            assert _Sampler is not None, "Could not import qiskit-ibm-runtime, needed for regen_jobs=True"
            assert service is not None, "No service specified, cannot retrieve IBM jobs"
            ret._retrieve_jobs(service=service)
        
        # Update checkpoint path if requested
        if new_checkpoint_path is not None:
            ret.checkpoint_path = new_checkpoint_path
            if not ret.disable_checkpointing:
                ret.write(ret.checkpoint_path)
        
        return ret

    def __init__(self, edesign: _ExperimentDesign, pspec: Optional[Union[_QuditProcessorSpec, str]],
                 remove_duplicates: bool = True, randomized_order: bool = True,
                 circuits_per_batch: Union[int, Literal["auto"]] = 3000, num_shots: int = 1024,
                 seed: Optional[int] = None, checkpoint_path: Optional[Union[str, _pathlib.Path]] = None,
                 disable_checkpointing: bool = False, checkpoint_override: bool = False) -> None:
        _TreeNode.__init__(self, None, None)

        self.auxfile_types = {}
        _HasPSpec.__init__(self, pspec)
        self.edesign = edesign
        self.remove_duplicates = remove_duplicates
        self.randomized_order = randomized_order
        self.circuits_per_batch = circuits_per_batch
        self._auto_batch_size = (circuits_per_batch == "auto")  # Records whether "auto" was originally requested
        self.num_shots = num_shots
        self.seed = seed
        self.checkpoint_path = str(checkpoint_path) if checkpoint_path is not None else 'ibmqexperiment_checkpoint'
        self.disable_checkpointing = disable_checkpointing
        # Populated with transpiling to IBMQ with .transpile()
        self.pygsti_circuit_batches = []
        self.qiskit_isa_circuit_batches = []
        # Populated when submitting to IBM Q with .submit()
        self.qjobs = []
        self.job_ids = []
        self.submit_time_calibration_data = []
        # Populated when grabbing results from IBM Q with .retrieve_results()
        self.batch_results = []
        self.data = None

        # If not in this list, will be automatically dumped to meta.json
        # 'none' means it will not be read in, 'reset' means it will come back in as None
        # Several of these could be stored in the meta.json but are kept external for easy chkpts
        # DEV NOTE: If any of these change, make sure to update the checkpointing code appropriately
        self.auxfile_types['edesign'] = 'none'
        self.auxfile_types['data'] = 'reset'
        # self.processor_spec is handled by _HasPSpec base class
        self.auxfile_types['pygsti_circuit_batches'] = 'list:text-circuit-list'
        self.auxfile_types['qiskit_isa_circuit_batches'] = 'list:qpy'
        self.auxfile_types['qjobs'] = 'none'
        self.auxfile_types['job_ids'] = 'json'
        self.auxfile_types['batch_results'] = 'none' # TODO: Fix this
        if _json_util is not None:
            self.auxfile_types['submit_time_calibration_data'] = 'list:json'
        else:
            # Fall back to pickles if we do not have bson to deal with datetime.datetime
            self.auxfile_types['submit_time_calibration_data'] = 'pickle'

        if not self.disable_checkpointing:
            chkpath = _pathlib.Path(self.checkpoint_path)
            if chkpath.exists() and not checkpoint_override:
                raise RuntimeError(f"Checkpoint {self.checkpoint_path} already exists. Either "
                    + "specify a different checkpoint_path, set checkpoint_override=True to clobber the current checkpoint,"
                    + " or turn checkpointing off via disable_checkpointing=True (not recommended)."
                    )
            self.write(chkpath)
        
    def monitor(self) -> None:
        """
        Queries IBM Q for the status of the jobs.
        """
        assert _qiskit is not None, "Could not import qiskit, needed for monitor()"
        assert len(self.qjobs) == len(self.job_ids), \
            "Mismatch between jobs and job ids! If loading from file, use the regen_jobs=True option in from_dir()."
        
        for counter, qjob in enumerate(self.qjobs):
            status = qjob.status()
            print(f"Batch {counter + 1}: {status}")
            if status in [_JobStatus.QUEUED, 'QUEUED']:
                try:
                    print(f'  - Queue position is {qjob.queue_position(True)}')
                except Exception:
                    print('  - Unable to retrieve queue position')
                    if isinstance(self.qjobs[-1], _RuntimeJobV2):
                            print('    (because queue position not available in RuntimeJobV2)')
                            try:
                                metrics = qjob.metrics()
                                start_time = _datetime.fromisoformat(metrics["estimated_start_time"])
                                local_time = start_time.astimezone()
                                print(f'  - Estimated start time: {local_time.strftime("%Y-%m-%d %H:%M:%S")} (local timezone)')
                            except Exception:
                                print(f'  - Unable to retrieve estimated start time')
            elif status in [_JobStatus.ERROR, 'ERROR']:
                try:
                    print(f'  - Error logs: {qjob.logs()}')
                except Exception:
                    print(f'  - Unable to access error logs')

        # Print unsubmitted for any entries in qobj but not qjob
        for counter in range(len(self.qjobs), len(self.qiskit_isa_circuit_batches)):
            print(f"Batch {counter + 1}: NOT SUBMITTED")
    
    def retrieve_results(self, checkpointing_mode: Literal["data", "full", "none"] = "data") -> None:
        """
        Gets the results of the completed jobs from IBM Q, and processes
        them into a pyGSTi DataProtocol object (stored as the key 'data'),
        which can then be used in pyGSTi data analysis routines (e.g., if this
        was a GST experiment, it can input into a GST protocol object that will
        analyze the data).

        Parameters
        ----------
        checkpointing_mode : Literal["data", "full", "none"], optional
            Checkpointing writes the newly-retrieved results to disk as this method runs, so a later
            `from_dir()` load -- or a `retrieve_results()` call resumed in a separate session -- has
            this call's outcome data available without re-querying IBM. Has no effect at all when
            `self.disable_checkpointing` is True. Allowed values:
            - "data" (default): Write only the newly-retrieved outcome counts
              (ProtocolData's data/ directory), avoiding re-serialization of
              edesign, processor_spec, and circuit batches. This is fast for
              large experiments.
            - "full": Re-serialize the entire on-disk experiment state (the
              original/legacy behavior prior to this parameter).
            - "none": Skip the checkpoint write entirely. Reasonable when even the "data" write's
              disk cost is unwanted and this retrieval's results don't need to be available on disk
              immediately -- `submit()` already persists job_ids.json and calibration data
              incrementally, so the same results can still be re-retrieved from IBM on demand later.

        Raises
        ------
        ValueError
            If checkpointing_mode is not one of the three allowed values.
        """
        
        assert len(self.qjobs) == len(self.job_ids), \
            "Mismatch between jobs and job ids! If loading from file, use the regen_jobs=True option in from_dir()."
      
        def to_labeled_counts(input_dict, ordered_data_indices, mcm_dict):

            def qiskit_bitstring_to_outcome_label(bs, ordered_data_indices, mcm_dict):
                key_list = []
                if mcm_dict is not None:
                    for idx, qubits in mcm_dict.items():
                        idx = int(idx) # precaution due to qpy serialization, which will take dictionary keys that are integers and cast them to string
                        # key_list.append(f'p{qubits}:{bs[idx]}')
                        key_list.append(f'p{bs[idx]}')
                
                data_string = ''
                for idx in ordered_data_indices:
                    data_string += bs[idx]

                key_list.append(data_string)
                return tuple(key_list)
                        

            output_dict = _defaultdict(int)

            for bitstring, counts in input_dict.items():
                outcome_label = qiskit_bitstring_to_outcome_label(bs=bitstring[::-1],
                                                                ordered_data_indices=ordered_data_indices,
                                                                mcm_dict=mcm_dict)
                output_dict[outcome_label] += counts

            return output_dict
        

        # get results from backend jobs and add to dict
        ds = _data.DataSet()
        for exp_idx in range(0, len(self.qjobs)):
            qjob = self.qjobs[exp_idx]
            print(f"Querying IBMQ for results objects for batch {exp_idx + 1}...")
            batch_result = qjob.result()

            for i, circ in enumerate(self.pygsti_circuit_batches[exp_idx]):

                circ_metadata = batch_result[i].metadata['circuit_metadata']
                im_dict = circ_metadata['im_dict']
                ordered_data_indices = circ_metadata['ordered_data_indices']

                counts_data = to_labeled_counts(input_dict=batch_result[i].data.cr.get_counts(),
                                                    ordered_data_indices=ordered_data_indices,
                                                    mcm_dict=im_dict)
                
                ds.add_count_dict(circ, counts_data)

            self.batch_results.append(batch_result)

        self.data = _ProtocolData(self.edesign, ds)

        if not self.disable_checkpointing:
            if checkpointing_mode == "data":
                self.data.write(self.checkpoint_path, edesign_already_written=True)
            elif checkpointing_mode == "full":
                self.write()
            elif checkpointing_mode == "none":
                pass
            else:
                raise ValueError(
                    f"Invalid checkpointing_mode '{checkpointing_mode}'. "
                    f"Allowed values are: 'data', 'full', 'none'."
                )


    def submit(self, ibmq_backend: Union[_IBMBackend, _AerSimulator, _GenericBackendV2], start: Optional[int] = None,
               stop: Optional[int] = None, ignore_job_limit: bool = True, wait_time: int = 5, max_attempts: int = 10,
               ibmq_session: Optional[_Session] = None,
               ibmq_runtime_mode: Optional[Union[_Session, _Batch]] = None) -> None:
        """
        Submits the jobs to IBM Q, that implements the experiment specified by the ExperimentDesign
        used to create this object.

        Parameters
        ----------
        ibmq_backend: qiskit.providers.ibmq.ibmqbackend.IBMQBackend or qiskit_aer.AerSimulator
            The IBM Q backend to submit the jobs to. Should be the backend corresponding to the
            processor that this experiment has been designed for.

        start: int, optional
            Batch index to start submission (inclusive). Defaults to None,
            which will start submission on the first unsubmitted job.
            Jobs can be resubmitted by manually specifying this,
            i.e. start=0 will start resubmitting jobs from the beginning.

        stop: int, optional
            Batch index to stop submission (exclusive). Defaults to None,
            which will submit as many jobs as possible given the backend's
            maximum job limit.

        ignore_job_limit: bool, optional
            If True, then stop is set to submit all remaining jobs. This is set
            as True to maintain backwards compatibility. Note that is more jobs
            are needed than the max limit, this will enter a wait loop until all
            jobs have been successfully submitted.

        wait_time: int
            Number of seconds for each waiting step.

        wait_steps: int
            Number of steps to take before retrying job submission.

        ibmq_runtime_mode: qiskit_ibm_runtime.Session or qiskit_ibm_runtime.Batch, optional
            Runtime mode instance (Session or Batch) to use for executing jobs. If not
            provided, a new Batch is created and used. Jobs are only billed for actual
            QPU hardware time when using Batch mode (not for IBM-side preprocessing).
            If supplied by the caller, this object is NOT closed by submit(); the caller
            remains responsible for closing it themselves.

        ibmq_session: IBMQuantumRuntimeSession, optional
            Deprecated. Use ibmq_runtime_mode instead. If provided, its value is forwarded
            to ibmq_runtime_mode and a deprecation warning is emitted.

        Returns
        -------
        None
        """
        assert _qiskit is not None, "Could not import qiskit, needed for submit()"
        assert _Sampler is not None, "Could not import qiskit-ibm-runtime, needed for submit()"

        assert len(self.qiskit_isa_circuit_batches) == len(self.pygsti_circuit_batches), \
            "Transpilation missing! Either run .transpile() first, or if loading from file, " + \
            "use the regen_qiskit_circs=True option in from_dir()."
        
        # Handle deprecated ibmq_session parameter
        if ibmq_session is not None and ibmq_runtime_mode is not None:
            raise ValueError(
                "Cannot specify both 'ibmq_session' and 'ibmq_runtime_mode'. Use 'ibmq_runtime_mode' only.")

        if ibmq_session is not None:
            _warnings.warn(
                "The 'ibmq_session' parameter is deprecated in favor of 'ibmq_runtime_mode'; "
                "'ibmq_session' will be removed in a future release.",
                _pyGSTiDeprecationWarning
            )
            ibmq_runtime_mode = ibmq_session

        #Get the backend version
        backend_version = ibmq_backend.version
        assert backend_version >= 2, "IBMQExperiment no longer supports v1 backends due to their deprecation by IBM"


        if isinstance(ibmq_backend, _IBMBackend):
            is_simulator = ibmq_backend.simulator 
        elif _AerSimulator is not None and isinstance(ibmq_backend, _AerSimulator): # without lazy evaluation, this expression would throw an error if _AerSimulator is None
            is_simulator = True
        elif _GenericBackendV2 is not None and isinstance(ibmq_backend, _GenericBackendV2): # without lazy evaluation, this expression would throw an error if _AerSimulator is None
            is_simulator = True
        else:
            raise ValueError(f'ibmq_backend has an unsupported type, {type(ibmq_backend)}. Support is currently only available for arguments which are instances of `IBMBackend`, `AerSimulator`, or `GenericBackendV2`.')
        
        total_waits = 0
        self.qjobs = [] if self.qjobs is None else self.qjobs
        self.job_ids = [] if self.job_ids is None else self.job_ids

        # Set start and stop to submit the next unsubmitted jobs if not specified
        if start is None:
            start = len(self.qjobs)

        stop = len(self.qiskit_isa_circuit_batches) if stop is None else min(stop, len(self.qiskit_isa_circuit_batches))
        if not ignore_job_limit:
            job_limit = ibmq_backend.job_limit()
            allowed_jobs = job_limit.maximum_jobs - job_limit.active_jobs
            if start + allowed_jobs < stop:
                print(f'Given job limit and active jobs, only {allowed_jobs} can be submitted')

            stop = min(start + allowed_jobs, stop)
        
        caller_supplied_mode = ibmq_runtime_mode is not None
        if ibmq_runtime_mode is None:
            ibmq_runtime_mode = _Batch(backend=ibmq_backend)

        sampler = _Sampler(mode=ibmq_runtime_mode)
        
        for batch_idx, batch in enumerate(self.qiskit_isa_circuit_batches):
            if batch_idx < start or batch_idx >= stop:
                continue

            print(f"Submitting batch {batch_idx + 1}")
            submit_status = False
            batch_waits = 0
            
            while not submit_status and batch_waits < max_attempts:
                try:
                    #If submitting to a real device, get calibration data
                    try:
                        backend_properties = ibmq_backend.properties()
                        self.submit_time_calibration_data.append(backend_properties.to_dict())
                    except AttributeError:
                        # We can't get the properties
                        # Likely this is a fake backend/simulator, append empty submit data
                        self.submit_time_calibration_data.append({})

                    # Submit job
                    self.qjobs.append(sampler.run(batch, shots = self.num_shots))
                    
                    if not is_simulator:
                        status = self.qjobs[-1].status()
                        initializing = True
                        initializing_steps = 0
                        while initializing and initializing_steps < max_attempts:
                            if status in [_JobStatus.INITIALIZING, "INITIALIZING", _JobStatus.VALIDATING, "VALIDATING"]:
                                status = self.qjobs[-1].status()
                                print(f'  - {status} (query {initializing_steps})')
                                _time.sleep(wait_time)
                                initializing_steps += 1
                            else:
                                initializing = False

                        try:
                            job_id = self.qjobs[-1].job_id()
                            print(f'  - Job ID is {job_id}')
                            self.job_ids.append(job_id)
                        except Exception:            
                            print('  - Failed to get job_id.')
                            self.job_ids.append(None)
                        
                        try:
                            print(f'  - Queue position is {self.qjobs[-1].queue_position()}')
                        except Exception:
                            print(f'  - Failed to get queue position for batch {batch_idx + 1}')
                            if isinstance(self.qjobs[-1], _RuntimeJobV2):
                                print('    (because queue position not available in RuntimeJobV2)')
                                try:
                                    metrics = self.qjobs[-1].metrics()
                                    start_time = _datetime.fromisoformat(metrics["estimated_start_time"])
                                    print(f'  - Estimated start time: {start_time.astimezone()} (local timezone)')
                                except Exception:
                                    print(f'  - Unable to retrieve estimated start time')
                                
                    else:
                        job_id = self.qjobs[-1].job_id()
                        print(f'  - Job ID is {job_id}')
                        self.job_ids.append(job_id)

                    submit_status = True


                except Exception as ex:
                    template = "  An exception of type {0} occurred. Arguments:\n{1!r}"
                    message = template.format(type(ex).__name__, ex.args)
                    print(message)
                    if not is_simulator:
                        try:
                            print('  Machine status is {}.'.format(ibmq_backend.status().status_msg))
                        except Exception as ex1:
                            print('  Failed to get machine status!')
                            template = "  An exception of type {0} occurred. Arguments:\n{1!r}"
                            message = template.format(type(ex).__name__, ex1.args)
                            print(message)
                        total_waits += 1
                        batch_waits += 1
                        print(f"This batch has failed {batch_waits} times and there have been {total_waits} total failures")
                        print('Waiting', end='')
                        _time.sleep(wait_time)
                finally:
                    # Checkpoint calibration and job id data
                    if not self.disable_checkpointing:
                        chkpt_path = _pathlib.Path(self.checkpoint_path) / "ibmqexperiment"
                        with open(chkpt_path / 'meta.json', 'r') as f:
                            metadata = _json.load(f)

                        _metadir._write_auxfile_member(chkpt_path, 'job_ids', self.auxfile_types['job_ids'], self.job_ids)
                        
                        if self.auxfile_types['submit_time_calibration_data'] == 'list:json':
                            # We only need to write the last calibration data
                            filenm = f"submit_time_calibration_data{len(self.submit_time_calibration_data)-1}"
                            _metadir._write_auxfile_member(chkpt_path, filenm, 'json', self.submit_time_calibration_data[-1])
                            metadata['submit_time_calibration_data'].append(None)
                        else:
                            # We are pickling the whole thing, no option to do incremental
                            _metadir._write_auxfile_member(chkpt_path, 'submit_time_calibration_data', 'pickle', self.submit_time_calibration_data)
                        
                        with open(chkpt_path / 'meta.json', 'w') as f:
                            _json.dump(metadata, f, indent=4)
            
            if submit_status is False:
                raise RuntimeError("Ran out of max attempts and job was still not submitted successfully")

        # Close the runtime mode if it was created by this method (not supplied by caller)
        if not caller_supplied_mode:
            ibmq_runtime_mode.close()

    def _resolve_transpile_kwargs(
        self,
        direct_to_qiskit: bool,
        qiskit_pass_kwargs: Optional[dict],
        qasm_convert_kwargs: Optional[dict],
        qiskit_convert_kwargs: Optional[dict],
        ibmq_backend: Union[_IBMBackend, _AerSimulator, _GenericBackendV2],
    ) -> tuple[dict, dict, dict]:
        """Fills in transpile()'s default kwargs for whichever of qasm_convert_kwargs/qiskit_convert_kwargs
        applies (based on direct_to_qiskit) and for qiskit_pass_kwargs (always), returning all three.
        """
        if direct_to_qiskit:
            if qiskit_convert_kwargs is None:
                qiskit_convert_kwargs = {}
            qiskit_convert_kwargs['num_qubits'] = qiskit_convert_kwargs.get(
                'num_qubits', self.processor_spec.num_qubits
            )
            qiskit_convert_kwargs['qubit_conversion'] = qiskit_convert_kwargs.get(
                'qubit_conversion', 'remove-Q'
            )
            qiskit_convert_kwargs['block_between_layers'] = qiskit_convert_kwargs.get(
                'block_between_layers', True
            )
            qiskit_convert_kwargs['qubits_to_measure'] = qiskit_convert_kwargs.get(
                'qubits_to_measure', 'active'
            )

        else:
            if qasm_convert_kwargs is None:
                qasm_convert_kwargs = {}
            qasm_convert_kwargs['num_qubits'] = qasm_convert_kwargs.get(
                'num_qubits', self.processor_spec.num_qubits
            )
            qasm_convert_kwargs['standard_gates_version'] = qasm_convert_kwargs.get(
                'standard_gates_version', 'x-sx-rz'
            )

        if qiskit_pass_kwargs is None:
            qiskit_pass_kwargs = {}

        qiskit_pass_kwargs['seed_transpiler'] = qiskit_pass_kwargs.get(
            'seed_transpiler', self.seed
        )
        qiskit_pass_kwargs['layout_method'] = qiskit_pass_kwargs.get(
            'layout_method', 'trivial'
        )
        qiskit_pass_kwargs['routing_method'] = qiskit_pass_kwargs.get(
            'routing_method', 'none'
        )
        qiskit_pass_kwargs['optimization_level'] = qiskit_pass_kwargs.get(
            'optimization_level', 1
        )

        # Safety change: copy operation_names so we don't mutate the backend-owned list.
        operation_names = list(ibmq_backend.operation_names)
        for op in ['measure_2', 'reset_2']:
            if op in operation_names:
                operation_names.remove(op)

        qiskit_pass_kwargs['basis_gates'] = qiskit_pass_kwargs.get(
            'basis_gates', operation_names
        )

        print(f"transpiling to basis gates {qiskit_pass_kwargs['basis_gates']}")

        return qiskit_pass_kwargs, qasm_convert_kwargs, qiskit_convert_kwargs

    def _form_pygsti_circuit_batches(self, circuits: list, num_batches: int) -> None:
        """Splits circuits into self.pygsti_circuit_batches (num_batches batches), randomizing/deduplicating
        per self.randomized_order/self.remove_duplicates, and checkpoints the result. No-op if
        self.pygsti_circuit_batches is already populated (e.g. resuming from a checkpoint).
        """
        if not len(self.pygsti_circuit_batches):
            rand_state = _np.random.RandomState(self.seed)  # TODO: separate seed?

            if self.randomized_order:
                if self.remove_duplicates:
                    circuits = list(set(circuits))
                rand_state.shuffle(circuits)
            else:
                assert(not self.remove_duplicates), \
                    "Can only remove duplicates if randomizing order!"

            for batch_idx in range(num_batches):
                start = batch_idx * self.circuits_per_batch
                end = min(len(circuits), (batch_idx + 1) * self.circuits_per_batch)
                self.pygsti_circuit_batches.append(circuits[start:end])

            if not self.disable_checkpointing:
                chkpt_path = _pathlib.Path(self.checkpoint_path) / "ibmqexperiment"
                with open(chkpt_path / 'meta.json', 'r') as f:
                    metadata = _json.load(f)

                pcbdata = _metadir._write_auxfile_member(
                    chkpt_path,
                    'pygsti_circuit_batches',
                    self.auxfile_types['pygsti_circuit_batches'],
                    self.pygsti_circuit_batches
                )
                if 'pygsti_circuit_batches' in metadata:
                    metadata['pygsti_circuit_batches'] = pcbdata

                with open(chkpt_path / 'meta.json', 'w') as f:
                    _json.dump(metadata, f)

    def _check_batch_execution_limit(
        self,
        batch_idx: int,
        pygsti_batch: list,
        ignore_batch_limit_checks: bool,
    ) -> None:
        """Validates a pre-transpile batch's total execution count (circuits x shots) against IBM's
        published hard limit (MAX_EXECUTIONS_PER_JOB), unless ignore_batch_limit_checks is True.
        """
        if ignore_batch_limit_checks:
            return

        execution_count = len(pygsti_batch) * self.num_shots
        if execution_count > MAX_EXECUTIONS_PER_JOB:
            raise ValueError(
                f"Batch {batch_idx} would submit {execution_count:,} executions "
                f"({len(pygsti_batch)} circuits × {self.num_shots} shots), exceeding the IBM "
                f"hard limit of {MAX_EXECUTIONS_PER_JOB:,} per job. "
                f"Set ignore_batch_limit_checks=True to bypass this check."
            )

    def _check_isa_circuit_gate_limits(
        self,
        isa_circuit: Any,
        ignore_batch_limit_checks: bool,
    ) -> None:
        """Validates a post-transpile ISA circuit's two-qubit/RZ/SX gate counts against IBM's
        published hard limits (module-level MAX_* constants), unless ignore_batch_limit_checks is True.
        """
        if ignore_batch_limit_checks:
            return

        num_nonlocal = isa_circuit.num_nonlocal_gates()
        if num_nonlocal > MAX_TWO_QUBIT_GATES_PER_CIRCUIT:
            raise ValueError(
                f"Circuit has {num_nonlocal:,} two-qubit gates, exceeding the IBM "
                f"hard limit of {MAX_TWO_QUBIT_GATES_PER_CIRCUIT:,} per circuit. "
                f"Set ignore_batch_limit_checks=True to bypass this check."
            )

        rz_count = isa_circuit.count_ops().get('rz', 0)
        if rz_count > MAX_RZ_GATES_PER_CIRCUIT:
            raise ValueError(
                f"Circuit has {rz_count:,} RZ gates, exceeding the IBM hard limit "
                f"of {MAX_RZ_GATES_PER_CIRCUIT:,} RZ gates per circuit. "
                f"Set ignore_batch_limit_checks=True to bypass this check."
            )

        sx_count = isa_circuit.count_ops().get('sx', 0)
        if sx_count > MAX_SX_GATES_PER_CIRCUIT:
            raise ValueError(
                f"Circuit has {sx_count:,} SX gates, exceeding the IBM hard limit "
                f"of {MAX_SX_GATES_PER_CIRCUIT:,} SX gates per circuit. "
                f"Set ignore_batch_limit_checks=True to bypass this check."
            )

    def transpile(
        self,
        ibmq_backend: Union[_IBMBackend, _AerSimulator, _GenericBackendV2],
        direct_to_qiskit: bool = False,
        qiskit_pass_kwargs: Optional[dict] = None,
        qasm_convert_kwargs: Optional[dict] = None,
        qiskit_convert_kwargs: Optional[dict] = None,
        num_workers: int = 1,
        use_ibm_mcm: bool = True,
        ignore_batch_limit_checks: bool = False,
    ) -> None:
        """Transpile pyGSTi circuits into Qiskit circuits for submission to IBMQ.

        Parameters
        ----------
        ibmq_backend:
            IBM backend to use during Qiskit transpilation

        direct_to_qiskit: bool, optional
            Whether to use OpenQASM as an intermediary in the conversion from pyGSTi circut
            to Qiskit circuit. If True, `qiskit_convert_kwargs` is passed to
            `Circuit.convert_to_qiskit`. If False, the pyGSTi circuits are first converted to
            OpenQASM and then converted into Qiskit circuits.

        qiskit_pass_kwargs: dict, optional
            Only used if direct_to_qiskit is False.
            Additional kwargs to pass in to `generate_preset_pass_manager`.
            If not defined, the default is {'seed_transpiler': self.seed, 'layout_method': 'trivial',
            'routing_method': 'none', 'optimization_level': 1, 'basis_gates': ibmq_backend.operation_names}
            Note that "optimization_level" is a required argument to the pass manager.

        qasm_convert_kwargs: dict, optional
            Only used if direct_to_qiskit is False.
            Additional kwargs to pass in to `Circuit.convert_to_openqasm`.
            If not defined, the default is {'num_qubits': self.processor_spec.num_qubits,
            'standard_gates_version': 'x-sx-rz'}

        qiskit_convert_kwargs: dict, optional
            Only used if direct_to_qiskit is True.
            Additional kwargs to pass to `Circuit.convert_to_qiskit`.
            If not defined, the default is {'num_qubits': self.processor_spec.num_qubits,
            'qubit_conversion': 'remove-Q', 'block_between_layers': True,
            'qubits_to_measure': 'active'}.

        num_workers: int, optional
            Number of workers to use for parallel (by batch) transpilation

        ignore_batch_limit_checks: bool, optional
            If True, bypasses validation of IBM's hard limits on job executions and
            per-circuit gate counts. Defaults to False. Set to True only for advanced
            use cases such as non-IBM providers, mock-backend testing, or custom backends.
        """
        circuits = self.edesign.all_circuits_needing_data.copy()

        qiskit_pass_kwargs, qasm_convert_kwargs, qiskit_convert_kwargs = self._resolve_transpile_kwargs(
            direct_to_qiskit, qiskit_pass_kwargs, qasm_convert_kwargs, qiskit_convert_kwargs, ibmq_backend
        )

        # Build the main preset pass manager.
        pm = _pass_manager(**qiskit_pass_kwargs)

        # Build a second pass manager that converts non-terminal Measure ops
        # into measure_2, but only if the backend advertises measure_2.
        mcm_pm = None
        if 'measure_2' in ibmq_backend.operation_names and use_ibm_mcm:
            assert ConvertToMidCircuitMeasure is not None, \
                ("Converting mid-circuit measurements requires the ConvertToMidCircuitMeasure "
                 "transpiler pass, which was added in qiskit-ibm-runtime 0.44. Upgrade "
                 "qiskit-ibm-runtime or set use_ibm_mcm=False.")
            mcm_pm = _PassManager([
                ConvertToMidCircuitMeasure(
                    target=ibmq_backend.target,
                    mcm_name='measure_2',
                )
            ])

        # Resolve circuits_per_batch="auto" heuristic if requested
        if self.circuits_per_batch == "auto":
            longest_circuit = max(circuits, key=lambda c: c.depth)
            isa_circuit = _transpile_batch(
                [longest_circuit],
                pass_manager=pm,
                mcm_pass_manager=mcm_pm,
                direct_to_qiskit=direct_to_qiskit,
                qasm_convert_kwargs=qasm_convert_kwargs,
                qiskit_convert_kwargs=qiskit_convert_kwargs,
            )[0]

            try:
                rep_delay = ibmq_backend.configuration().default_rep_delay
                if rep_delay is None:
                    rep_delay = DEFAULT_REP_DELAY_SECONDS
            except AttributeError:
                rep_delay = DEFAULT_REP_DELAY_SECONDS

            per_circuit_time = isa_circuit.estimate_duration(ibmq_backend.target) + rep_delay
            raw_n = int(TARGET_JOB_DURATION_SECONDS // (self.num_shots * per_circuit_time + CIRCUIT_OVERHEAD_SECONDS))
            capped_n = MAX_EXECUTIONS_PER_JOB // self.num_shots
            self.circuits_per_batch = max(1, min(raw_n, capped_n))
            print(
                f"Auto-computed circuits_per_batch={self.circuits_per_batch} "
                f"(estimated {per_circuit_time:.4g}s per circuit)"
            )

        num_batches = int(_np.ceil(len(circuits) / self.circuits_per_batch))
        self._form_pygsti_circuit_batches(circuits, num_batches)

        # Pre-transpile: validate batch execution counts against hard IBM limit
        for batch_idx, batch in enumerate(self.pygsti_circuit_batches):
            self._check_batch_execution_limit(batch_idx, batch, ignore_batch_limit_checks)

        if len(self.qiskit_isa_circuit_batches):
            print(
                f'Already completed transpilation of '
                f'{len(self.qiskit_isa_circuit_batches)}/{num_batches} circuit batches'
            )
            if len(self.qiskit_isa_circuit_batches) == num_batches:
                return

        # Set up parallel tasks
        tasks = [
            self.pygsti_circuit_batches[i]
            for i in range(len(self.qiskit_isa_circuit_batches), num_batches)
        ]

        # We are running _transpile_batch where the only arg that changes
        # across ranks is the circuits. Thus, create a new function with
        # partially applied kwargs.
        task_fn = _partial(
            _transpile_batch,
            pass_manager=pm,
            mcm_pass_manager=mcm_pm,
            qasm_convert_kwargs=qasm_convert_kwargs,
            direct_to_qiskit=direct_to_qiskit,
            qiskit_convert_kwargs=qiskit_convert_kwargs,
        )

        for task in _tqdm.tqdm(tasks):
            self.qiskit_isa_circuit_batches.append(task_fn(task))

            # Post-transpile: validate per-circuit gate counts against hard IBM limits
            for circ in self.qiskit_isa_circuit_batches[-1]:
                self._check_isa_circuit_gate_limits(circ, ignore_batch_limit_checks)

            # Save single batch
            if not self.disable_checkpointing:
                chkpt_path = _pathlib.Path(self.checkpoint_path) / "ibmqexperiment"
                with open(chkpt_path / 'meta.json', 'r') as f:
                    metadata = _json.load(f)

                filenm = f"qiskit_isa_circuit_batches{len(self.qiskit_isa_circuit_batches)-1}"
                _metadir._write_auxfile_member(
                    chkpt_path,
                    filenm,
                    'qpy',
                    self.qiskit_isa_circuit_batches[-1]
                )
                if 'qiskit_isa_circuit_batches' in metadata:
                    metadata['qiskit_isa_circuit_batches'].append(None)

                with open(chkpt_path / 'meta.json', 'w') as f:
                    _json.dump(metadata, f)

    def write(self, dirname: Optional[Union[str, _pathlib.Path]] = None) -> None:
        """
        Writes to disk, storing both the pyGSTi ProtocolData object in pyGSTi's standard
        format and saving all of the IBM Q submission information stored in this object,
        written into the subdirectory 'ibmqexperiment'.

        Parameters
        ----------
        dirname : str
            The *root* directory to write into.  This directory will have
            an 'edesign' subdirectory, which will be created if needed and
            overwritten if present.  If None, then the path this object
            was loaded from is used (if this object wasn't loaded from disk,
            an error is raised).

        """
        if dirname is None:
            dirname = self.checkpoint_path
            if dirname is None:
                raise ValueError("`dirname` must be given because there's no checkpoint or default edesign directory")
        
        dirname = _pathlib.Path(dirname)

        self.edesign.write(dirname)
        
        if self.data is not None:
            self.data.write(dirname, edesign_already_written=True)

        self._write_checkpoint(dirname)
    
    def _write_checkpoint(self, dirname: Optional[Union[str, _pathlib.Path]] = None) -> None:
        """Write only the ibmqexperiment part of .write().
        
        Parameters
        ----------
        dirname : str
            The *root* directory to write into.  This directory will have
            an 'edesign' subdirectory, which will be created if needed and
            overwritten if present.  If None, then the path this object
            was loaded from is used (if this object wasn't loaded from disk,
            an error is raised).
        """
        dirname = dirname if dirname is not None else self.checkpoint_path
        exp_dir = _pathlib.Path(dirname) / 'ibmqexperiment'
        exp_dir.mkdir(parents=True, exist_ok=True)
        _io.metadir.write_obj_to_meta_based_dir(self, exp_dir, 'auxfile_types')

    def _retrieve_jobs(self, service: _QiskitRuntimeService) -> None:
        """Retrieves RuntimeJobs from IBMQ based on job_ids.

        Parameters
        ----------
        provider: IBMProvider
            Provider used to retrieve RuntimeJobs from IBMQ based on job_ids
        """
        for i, jid in enumerate(self.job_ids):
            print(f"Loading job {i+1}/{len(self.job_ids)}...")
            self.qjobs.append(service.job(jid))


