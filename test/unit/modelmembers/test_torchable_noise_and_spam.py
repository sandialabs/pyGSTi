"""
Unit tests for the Torchable API implementations of ComposedErrorgen, ComputationalBasisState,
StaticState, StaticPureState, StochasticNoiseOp and DepolarizeOp.

For each member we check that ``torch_base`` reproduces the numpy ``to_dense('HilbertSchmidt')``, that
its Jacobian reproduces the member's numpy derivative, and that a two-qubit model containing the member
gives the same probabilities and probability Jacobian on TorchForwardSimulator as on a reference
simulator.

These are skipped if torch is unavailable.
"""
import warnings

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from pygsti.baseobjs.statespace import QubitSpace
from pygsti.circuits import Circuit
from pygsti.forwardsims import MapForwardSimulator, MatrixForwardSimulator, TorchForwardSimulator
from pygsti.modelmembers.operations.composederrorgen import ComposedErrorgen
from pygsti.modelmembers.operations.composedop import ComposedOp
from pygsti.modelmembers.operations.depolarizeop import DepolarizeOp
from pygsti.modelmembers.operations.embeddedop import EmbeddedOp
from pygsti.modelmembers.operations.embeddederrorgen import EmbeddedErrorgen
from pygsti.modelmembers.operations.experrorgenop import ExpErrorgenOp
from pygsti.modelmembers.operations.lindbladerrorgen import LindbladErrorgen
from pygsti.modelmembers.operations.stochasticop import StochasticNoiseOp
from pygsti.modelmembers.povms import ComposedPOVM, ComputationalBasisPOVM
from pygsti.modelmembers.states import ComposedState, ComputationalBasisState, StaticPureState, StaticState
from pygsti.modelpacks import smq2Q_XYCNOT
from .torchable_test_utils import torch_base_value as _value, torch_base_jacobian


@pytest.fixture(autouse=True)
def _float64_default():
    """Run these correctness checks in double precision, then restore the global default."""
    stashed = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    yield
    torch.set_default_dtype(stashed)


def _errorgen(num_qubits, seed, parameterization='GLND', scale=0.03):
    dim = 4 ** num_qubits
    eg = LindbladErrorgen.from_error_generator(np.zeros((dim, dim)), parameterization=parameterization,
                                               mx_basis='pp')
    eg.from_vector(scale * np.random.default_rng(seed).standard_normal(eg.num_params))
    return eg


def _noisy_two_qubit_model(seed=3, scale=0.02):
    """The two-qubit XYCNOT model with H+S gates and SPAM, perturbed off the ideal."""
    model = smq2Q_XYCNOT.target_model('H+S')
    rng = np.random.default_rng(seed)
    model.from_vector(model.to_vector() + scale * rng.standard_normal(model.num_params))
    return model


TWO_QUBIT_CIRCUITS = [Circuit(s) for s in (
    "{}@(0,1)", "Gxpi2:0@(0,1)", "Gypi2:1@(0,1)", "Gxpi2:0Gcnot:0:1@(0,1)",
    "Gypi2:0Gxpi2:1Gcnot:0:1Gxpi2:0@(0,1)", "Gxpi2:1Gxpi2:1Gypi2:0Gcnot:0:1Gypi2:1@(0,1)")]


def assert_torch_matches_reference(model, reference_sim, probs_tol=1e-10, jac_tol=1e-8,
                                   circuits=TWO_QUBIT_CIRCUITS):
    """Probabilities and their Jacobian from TorchForwardSimulator agree with `reference_sim`'s."""
    ref = model.copy()
    ref.sim = reference_sim
    trial = model.copy()
    trial.sim = TorchForwardSimulator(dtype=torch.float64, use_gpu=False)
    assert trial.num_params == ref.num_params > 0
    ref_probs, trial_probs = ref.sim.bulk_probs(circuits), trial.sim.bulk_probs(circuits)
    ref_jacs, trial_jacs = ref.sim.bulk_dprobs(circuits), trial.sim.bulk_dprobs(circuits)
    for c in circuits:
        for outcome, p in ref_probs[c].items():
            assert abs(p - trial_probs[c][outcome]) < probs_tol, (c, outcome)
            assert np.allclose(ref_jacs[c][outcome], trial_jacs[c][outcome], atol=jac_tol), (c, outcome)


# --------------------------------------------------------------------------------------------------
# ComposedErrorgen
# --------------------------------------------------------------------------------------------------

def _summed_errorgen():
    """A sum over two single-qubit error generators and one two-qubit one, as a cloud-noise model with
    errcomp_type="errorgens" builds for a layer."""
    ss = QubitSpace([0, 1])
    factors = [EmbeddedErrorgen(ss, [0], _errorgen(1, 10)), EmbeddedErrorgen(ss, [1], _errorgen(1, 11)),
               _errorgen(2, 12, 'H+S')]
    return ComposedErrorgen(factors, state_space=ss)


def _numpy_deriv(obj):
    with warnings.catch_warnings():  # EmbeddedErrorgen.deriv_wrt_params emits a (benign) UserWarning
        warnings.simplefilter('ignore')
        return obj.deriv_wrt_params()


def test_composederrorgen_torch_base():
    eg = _summed_errorgen()
    assert np.allclose(_value(eg), eg.to_dense('HilbertSchmidt'), atol=1e-12)
    assert np.allclose(torch_base_jacobian(eg), _numpy_deriv(eg), atol=1e-9)


def test_composederrorgen_torch_base_repeated_factor():
    """A factor that appears twice contributes twice, with one set of parameters."""
    ss = QubitSpace([0, 1])
    shared = EmbeddedErrorgen(ss, [0], _errorgen(1, 13))
    eg = ComposedErrorgen([shared, EmbeddedErrorgen(ss, [1], _errorgen(1, 14)), shared], state_space=ss)
    assert eg.num_params == shared.num_params + 12
    assert np.allclose(_value(eg), eg.to_dense('HilbertSchmidt'), atol=1e-12)
    assert np.allclose(torch_base_jacobian(eg), _numpy_deriv(eg), atol=1e-9)


def test_exp_of_composederrorgen_torch_base():
    op = ExpErrorgenOp(_summed_errorgen())
    assert np.allclose(_value(op), op.to_dense('HilbertSchmidt'), atol=1e-10)
    assert np.allclose(torch_base_jacobian(op), _numpy_deriv(op), atol=1e-8)


def test_composederrorgen_forward_simulation():
    """Two gates whose errors are exponentials of summed generators, sharing one of the summands."""
    model = _noisy_two_qubit_model()
    ss = model.state_space
    shared = EmbeddedErrorgen(ss, [1], _errorgen(1, 20))
    for label, seed in ((('Gxpi2', 0), 21), (('Gcnot', 0, 1), 22)):
        ideal = model.operations[label].factorops[0]
        assert ideal.num_params == 0
        summed = ComposedErrorgen([EmbeddedErrorgen(ss, [0], _errorgen(1, seed)), shared, _errorgen(2, seed + 10, 'H+S')],
                                  state_space=ss)
        model.operations[label] = ComposedOp([ideal, ExpErrorgenOp(summed)])
    assert_torch_matches_reference(model, MatrixForwardSimulator())


# --------------------------------------------------------------------------------------------------
# Static states: ComputationalBasisState, StaticState, StaticPureState
# --------------------------------------------------------------------------------------------------

def _static_states():
    ss = QubitSpace([0, 1])
    ket = np.array([1.0, 1.0j, 0.0, -1.0]) / np.sqrt(3)
    superket = StaticPureState(ket, 'pp', state_space=ss).to_dense('HilbertSchmidt')
    mixed = 0.8 * superket + 0.2 * ComputationalBasisState([1, 0], 'pp', state_space=ss).to_dense('HilbertSchmidt')
    return [ComputationalBasisState([0, 1], 'pp', state_space=ss),
            StaticState(mixed, 'pp', state_space=ss),
            StaticPureState(ket, 'pp', state_space=ss)]


@pytest.mark.parametrize('index', range(3))
def test_static_state_torch_base(index):
    state = _static_states()[index]
    assert state.num_params == 0
    value = _value(state)
    assert value.dtype == np.float64 and value.shape == (16,)
    assert np.allclose(value, state.to_dense('HilbertSchmidt'), atol=1e-14)


@pytest.mark.parametrize('index', range(3))
def test_static_state_forward_simulation(index):
    """The state as a model's bare preparation, which is how the implicit-model constructors use
    ComputationalBasisState by default."""
    model = _noisy_two_qubit_model()
    model.preps['rho0'] = _static_states()[index]
    assert_torch_matches_reference(model, MatrixForwardSimulator())


# --------------------------------------------------------------------------------------------------
# StochasticNoiseOp and DepolarizeOp
# --------------------------------------------------------------------------------------------------

def _central_difference_deriv(op, eps=1e-4):
    """d(to_dense)/d(params) by central differences. These superoperators are quadratic in the
    parameters, for which a central difference is exact up to rounding."""
    v0 = op.to_vector().copy()
    columns = []
    for i in range(len(v0)):
        step = np.zeros_like(v0)
        step[i] = eps
        op.from_vector(v0 + step)
        plus = op.to_dense('HilbertSchmidt').copy()
        op.from_vector(v0 - step)
        minus = op.to_dense('HilbertSchmidt').copy()
        columns.append(((plus - minus) / (2 * eps)).ravel())
    op.from_vector(v0)
    return np.stack(columns, axis=1)


def _stochastic_op(num_qubits, seed, max_rate=0.02):
    rates = max_rate * np.random.default_rng(seed).random(4 ** num_qubits - 1)
    return StochasticNoiseOp(QubitSpace(num_qubits), initial_rates=rates)


@pytest.mark.parametrize('num_qubits', [1, 2])
def test_stochasticnoiseop_torch_base(num_qubits):
    op = _stochastic_op(num_qubits, 30 + num_qubits)
    assert op.num_params == 4 ** num_qubits - 1
    assert np.allclose(_value(op), op.to_dense('HilbertSchmidt'), atol=1e-13)
    assert np.allclose(torch_base_jacobian(op), _central_difference_deriv(op), atol=1e-9)


def test_stochasticnoiseop_torch_base_gell_mann_basis():
    """The matrix basis need not be the Pauli-product one in which these superoperators are diagonal."""
    rates = 0.02 * np.random.default_rng(33).random(3)
    op = StochasticNoiseOp(QubitSpace(1), basis='gm', initial_rates=rates)
    assert np.allclose(_value(op), op.to_dense('HilbertSchmidt'), atol=1e-13)
    assert np.allclose(torch_base_jacobian(op), _central_difference_deriv(op), atol=1e-9)


@pytest.mark.parametrize('num_qubits', [1, 2])
def test_depolarizeop_torch_base(num_qubits):
    op = DepolarizeOp(QubitSpace(num_qubits), initial_rate=0.03)
    assert op.num_params == 1
    assert np.allclose(_value(op), op.to_dense('HilbertSchmidt'), atol=1e-13)
    assert np.allclose(torch_base_jacobian(op), _central_difference_deriv(op), atol=1e-9)


def test_stochastic_and_depolarizing_noise_forward_simulation():
    """Stochastic and depolarizing noise where the implicit-model constructors put it: after a gate
    (embedded on the gate's qubit), after the preparation, and before the measurement."""
    model = _noisy_two_qubit_model()
    ss = model.state_space
    for label, noise in (
            (('Gxpi2', 0), EmbeddedOp(ss, [0], _stochastic_op(1, 40))),
            (('Gypi2', 1), EmbeddedOp(ss, [1], DepolarizeOp(QubitSpace(1), initial_rate=0.02))),
            (('Gcnot', 0, 1), _stochastic_op(2, 41, max_rate=0.005))):
        ideal = model.operations[label].factorops[0]
        assert ideal.num_params == 0
        model.operations[label] = ComposedOp([ideal, noise])
    model.preps['rho0'] = ComposedState(ComputationalBasisState([0, 0], 'pp', state_space=ss),
                                        DepolarizeOp(ss, initial_rate=0.03))
    spam_noise = ComposedOp([EmbeddedOp(ss, [0], _stochastic_op(1, 42)),
                             EmbeddedOp(ss, [1], DepolarizeOp(QubitSpace(1), initial_rate=0.01))])
    model.povms['Mdefault'] = ComposedPOVM(spam_noise, ComputationalBasisPOVM(2, 'default', state_space=ss), 'pp')
    # Neither op implements deriv_wrt_params, so the reference Jacobian is the map simulator's
    # finite-difference one.
    assert_torch_matches_reference(model, MapForwardSimulator(), jac_tol=1e-6)
