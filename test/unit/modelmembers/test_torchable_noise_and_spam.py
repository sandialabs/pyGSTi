"""
Unit tests for the Torchable API implementations of ComposedErrorgen, ComputationalBasisState,
StaticState, StaticPureState, StochasticNoiseOp, DepolarizeOp, TensorProductState and
TensorProductPOVM.

For each member we check that ``torch_base`` reproduces the numpy ``to_dense('HilbertSchmidt')``, that
its Jacobian reproduces the member's numpy derivative, and that a two-qubit model containing the member
gives the same probabilities and probability Jacobian on TorchForwardSimulator as on a reference
simulator. The last section checks the errors raised for models the simulator cannot handle.

These are skipped if torch is unavailable.
"""
import warnings

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from pygsti.baseobjs.statespace import QubitSpace
from pygsti.circuits import Circuit
from pygsti.evotypes import Evotype
from pygsti.forwardsims import MapForwardSimulator, MatrixForwardSimulator, TorchForwardSimulator
from pygsti.modelmembers.operations.composederrorgen import ComposedErrorgen
from pygsti.modelmembers.operations.composedop import ComposedOp
from pygsti.modelmembers.operations.depolarizeop import DepolarizeOp
from pygsti.modelmembers.operations.embeddedop import EmbeddedOp
from pygsti.modelmembers.operations.embeddederrorgen import EmbeddedErrorgen
from pygsti.modelmembers.operations.experrorgenop import ExpErrorgenOp
from pygsti.modelmembers.operations.identitypluserrorgenop import IdentityPlusErrorgenOp
from pygsti.modelmembers.operations.lindbladerrorgen import LindbladErrorgen
from pygsti.modelmembers.operations.stochasticop import StochasticNoiseOp
from pygsti.modelmembers.povms import ComposedPOVM, ComputationalBasisPOVM, TensorProductPOVM
from pygsti.modelmembers.torchable import NotTorchableError
from pygsti.modelmembers.states import (
    ComposedState, ComputationalBasisState, StaticPureState, StaticState, TensorProductState
)
from pygsti.models import modelconstruction
from pygsti.modelpacks import smq2Q_XYCNOT
from pygsti.processors import QubitProcessorSpec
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

def _central_difference_deriv(member, eps=1e-4, dense=lambda member: member.to_dense('HilbertSchmidt')):
    """d(dense(member))/d(params) by central differences. For the stochastic and depolarizing
    superoperators, which are quadratic in the parameters, this is exact up to rounding."""
    v0 = member.to_vector().copy()
    columns = []
    for i in range(len(v0)):
        step = np.zeros_like(v0)
        step[i] = eps
        member.from_vector(v0 + step)
        plus = dense(member).copy()
        member.from_vector(v0 - step)
        minus = dense(member).copy()
        columns.append(((plus - minus) / (2 * eps)).ravel())
    member.from_vector(v0)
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


# --------------------------------------------------------------------------------------------------
# TensorProductState and TensorProductPOVM
# --------------------------------------------------------------------------------------------------

def _tensor_product_spam(spam_type, seed):
    """The preparation and POVM that create_crosstalk_free_model builds for a tensor-product SPAM
    type on two qubits, perturbed off the ideal."""
    pspec = QubitProcessorSpec(2, ['Gxpi2', 'Gypi2', 'Gcnot'], geometry='line')
    implicit = modelconstruction.create_crosstalk_free_model(pspec, ideal_spam_type=spam_type)
    rng = np.random.default_rng(seed)
    members = []
    for member in (implicit.prep_blks['layers']['rho0'], implicit.povm_blks['layers']['Mdefault']):
        member = member.copy()
        member.from_vector(member.to_vector() + 0.02 * rng.standard_normal(member.num_params))
        members.append(member)
    return members


def _factor_effect_product(povm):
    """The POVM's effects, one per row in keys() order, as Kronecker products of the factor POVMs'
    effects. The reference is built from the factors rather than from `povm[k].to_dense()` because
    the effects a TensorProductPOVM hands out are not refreshed by `TensorProductPOVM.from_vector`."""
    rows = []
    for key in povm.keys():
        row = np.ones(1)
        for factor, factor_key in zip(povm.factorPOVMs, key):
            row = np.kron(row, factor[factor_key].to_dense('HilbertSchmidt'))
        rows.append(row)
    return np.stack(rows)


@pytest.mark.parametrize('spam_type', ['tensor product H+S', 'tensor product full TP'])
def test_tensorproductstate_torch_base(spam_type):
    state, _ = _tensor_product_spam(spam_type, 50)
    assert isinstance(state, TensorProductState) and state.num_params > 0
    assert np.allclose(_value(state), state.to_dense('HilbertSchmidt'), atol=1e-12)
    assert np.allclose(torch_base_jacobian(state), state.deriv_wrt_params(), atol=1e-8)


@pytest.mark.parametrize('spam_type', ['tensor product H+S', 'tensor product full TP'])
def test_tensorproductpovm_torch_base(spam_type):
    _, povm = _tensor_product_spam(spam_type, 51)
    assert isinstance(povm, TensorProductPOVM) and povm.num_params > 0
    assert list(povm.keys()) == ['00', '01', '10', '11']
    assert np.allclose(_value(povm), _factor_effect_product(povm), atol=1e-12)
    assert np.allclose(_value(povm), np.stack([povm[k].to_dense('HilbertSchmidt') for k in povm.keys()]), atol=1e-12)
    sd = povm.stateless_data(torch.float64, 'cpu')
    t_param = torch.from_numpy(povm.to_vector())
    jacobian = torch.func.jacfwd(lambda tp: TensorProductPOVM.torch_base(sd, tp))(t_param)
    reference = _central_difference_deriv(povm, eps=1e-5, dense=_factor_effect_product)
    assert np.allclose(jacobian.reshape(-1, povm.num_params).numpy(), reference, atol=1e-7)


def test_tensorproductstate_torch_base_unequal_factors():
    """Factors of different sizes, one of them static, so the order of the product matters."""
    one_qubit, two_qubit = QubitSpace([0]), QubitSpace([1, 2])
    noisy = ComposedState(ComputationalBasisState([1, 0], 'pp', state_space=two_qubit),
                          DepolarizeOp(two_qubit, initial_rate=0.05))
    state = TensorProductState([ComputationalBasisState([1], 'pp', state_space=one_qubit), noisy],
                               QubitSpace([0, 1, 2]))
    assert state.num_params == 1
    assert np.allclose(_value(state), state.to_dense('HilbertSchmidt'), atol=1e-12)
    reference = _central_difference_deriv(state)
    assert np.allclose(torch_base_jacobian(state), reference, atol=1e-9)


@pytest.mark.parametrize('spam_type', ['tensor product H+S', 'tensor product full TP'])
def test_tensor_product_spam_forward_simulation(spam_type):
    """The reference Jacobian is a central difference of the map simulator's probabilities taken
    through `model.from_vector`. The map simulator's own `bulk_dprobs` is not used: on an explicit
    model it returns zero for a TensorProductPOVM's parameters."""
    model = _noisy_two_qubit_model()
    model.preps['rho0'], model.povms['Mdefault'] = _tensor_product_spam(spam_type, 52)
    circuits = TWO_QUBIT_CIRCUITS

    trial = model.copy()
    trial.sim = TorchForwardSimulator(dtype=torch.float64, use_gpu=False)
    trial_probs, trial_jacs = trial.sim.bulk_probs(circuits), trial.sim.bulk_dprobs(circuits)

    ref = model.copy()
    ref.sim = MapForwardSimulator()

    def reference_probs(vector):
        ref.from_vector(vector)
        probs = ref.sim.bulk_probs(circuits)
        return np.array([probs[c][outcome] for c in circuits for outcome in trial_probs[c]])

    v0, eps = model.to_vector(), 1e-5
    spam_params = np.concatenate([model.preps['rho0'].gpindices_as_array(),
                                  model.povms['Mdefault'].gpindices_as_array()])
    assert len(spam_params) > 0
    trial_p = np.array([trial_probs[c][outcome] for c in circuits for outcome in trial_probs[c]])
    trial_J = np.stack([trial_jacs[c][outcome] for c in circuits for outcome in trial_probs[c]])
    assert np.allclose(trial_p, reference_probs(v0), atol=1e-10)
    for i in spam_params:
        step = np.zeros_like(v0)
        step[i] = eps
        reference_column = (reference_probs(v0 + step) - reference_probs(v0 - step)) / (2 * eps)
        assert np.allclose(trial_J[:, i], reference_column, atol=1e-7), i
    assert np.abs(trial_J[:, spam_params]).max() > 0.1


# --------------------------------------------------------------------------------------------------
# Errors for models the torch simulator cannot handle
# --------------------------------------------------------------------------------------------------

def _torch_probs(model):
    model = model.copy()
    model.sim = TorchForwardSimulator(dtype=torch.float64, use_gpu=False)
    return model.sim.bulk_probs(TWO_QUBIT_CIRCUITS)


def _error_message(model):
    with pytest.raises(NotTorchableError) as excinfo:
        _torch_probs(model)
    return str(excinfo.value)


def test_error_names_a_top_level_member():
    message = _error_message(smq2Q_XYCNOT.target_model('full'))
    assert "member rho0 (FullState): FullState is not Torchable" in message


def test_error_names_the_path_to_a_nested_member():
    model = _noisy_two_qubit_model()
    ss = model.state_space
    ideal = model.operations[('Gxpi2', 0)].factorops[0]
    unsupported = IdentityPlusErrorgenOp(_errorgen(1, 60))
    model.operations[('Gxpi2', 0)] = ComposedOp([ideal, EmbeddedOp(ss, [0], unsupported)])
    message = _error_message(model)
    assert ("member Gxpi2:0 (ComposedOp) > factor 1 (EmbeddedOp) > embedded operation (IdentityPlusErrorgenOp): "
            "IdentityPlusErrorgenOp is not Torchable") in message


def test_error_names_an_unsupported_tensor_product_factor():
    model = _noisy_two_qubit_model()
    model.preps['rho0'], model.povms['Mdefault'] = _tensor_product_spam('tensor product static', 61)
    message = _error_message(model)
    assert "member Mdefault (TensorProductPOVM) > factor POVM 0 (UnconstrainedPOVM)" in message


def test_error_for_sparse_error_generator_says_how_to_get_a_dense_one():
    model = _noisy_two_qubit_model()
    ideal = model.operations[('Gcnot', 0, 1)].factorops[0]
    sparse_evotype = Evotype(model.evotype.name, prefer_dense_reps=False)
    errorgen = LindbladErrorgen.from_error_generator(np.zeros((16, 16)), parameterization='H+S', mx_basis='pp',
                                                     evotype=sparse_evotype, state_space=model.state_space)
    assert errorgen._rep_type == 'sparse superop'
    model.operations[('Gcnot', 0, 1)] = ComposedOp([ideal, ExpErrorgenOp(errorgen)])
    message = _error_message(model)
    assert "member Gcnot:0:1 (ComposedOp) > factor 1 (ExpErrorgenOp) > error generator (LindbladErrorgen)" in message
    assert "sparse representation" in message and "prefer_dense_reps=True" in message


def test_error_for_implicit_model():
    pspec = QubitProcessorSpec(2, ['Gxpi2', 'Gypi2', 'Gcnot'], geometry='line')
    implicit = modelconstruction.create_crosstalk_free_model(pspec, ideal_gate_type='H+S', ideal_spam_type='H+S')
    with pytest.raises(TypeError, match="only supports ExplicitOpModel, and this model is a LocalNoiseModel"):
        _torch_probs(implicit)
