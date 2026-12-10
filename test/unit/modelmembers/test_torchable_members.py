"""
Unit tests for Torchable API implementations of FullArbitraryOp, EmbeddedOp (+EmbeddedErrorgen),
ComputationalBasisPOVM, ComposedPOVMEffect, RootConjOperator, Instrument, TPInstrument (and its
TPInstrumentOp members).

For each member we check that

  (1) ``type(obj).torch_base(obj.stateless_data(float64, 'cpu'), from_numpy(obj.to_vector()))``
      reproduces the numpy ``obj.to_dense('HilbertSchmidt')`` (or, for POVMs/instruments, the stacked
      per-effect / per-member denses); and
  (2) ``torch.func.jacrev(torch_base)`` reproduces the numpy Jacobian, ``deriv_wrt_params`` (for
      RootConjOperator also under ``torch.func.jacfwd``).

These are skipped if torch is unavailable.
"""
import warnings

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from pygsti.baseobjs import Basis
from pygsti.baseobjs.statespace import ExplicitStateSpace, QubitSpace
from pygsti.modelpacks.legacy import std1Q_XYI as std
from pygsti.modelmembers.operations.fullarbitraryop import FullArbitraryOp
from pygsti.modelmembers.operations.fulltpop import FullTPOp
from pygsti.modelmembers.operations.embeddedop import EmbeddedOp
from pygsti.modelmembers.operations.embeddederrorgen import EmbeddedErrorgen
from pygsti.modelmembers.operations.experrorgenop import ExpErrorgenOp
from pygsti.modelmembers.operations.lindbladerrorgen import LindbladErrorgen
from pygsti.modelmembers.operations import RootConjOperator
from pygsti.modelmembers.povms.computationalpovm import ComputationalBasisPOVM
from pygsti.modelmembers.povms.composedeffect import ComposedPOVMEffect
from pygsti.modelmembers.instruments import Instrument, TPInstrument
from .torchable_test_utils import torch_base_value as _value, torch_base_jacobian, noisy_full_cptplnd_model
from .test_instrument import z_measurement_projectors


@pytest.fixture(autouse=True)
def _float64_default():
    """Run these correctness checks in double precision, then restore the global default."""
    stashed = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    yield
    torch.set_default_dtype(stashed)


def _glnd_errorgen(seed, scale=0.03):
    eg = LindbladErrorgen.from_error_generator(np.zeros((4, 4)), parameterization='GLND', mx_basis='pp')
    eg.from_vector(scale * np.random.default_rng(seed).standard_normal(eg.num_params))
    return eg


# --------------------------------------------------------------------------------------------------
# FullArbitraryOp
# --------------------------------------------------------------------------------------------------

def test_fullarbitraryop_torch_base():
    rng = np.random.default_rng(0)
    op = FullArbitraryOp(np.eye(4) + 0.1 * rng.standard_normal((4, 4)), basis='pp')
    ref = op.to_dense('HilbertSchmidt')
    assert np.allclose(_value(op), ref, atol=1e-12)
    assert np.allclose(torch_base_jacobian(op), op.deriv_wrt_params(), atol=1e-10)  # jac == identity


# --------------------------------------------------------------------------------------------------
# EmbeddedOp (+ EmbeddedErrorgen)
# --------------------------------------------------------------------------------------------------

def test_embeddedop_torch_base():
    rng = np.random.default_rng(1)
    ss = QubitSpace(['Q0', 'Q1'])

    # a noisy TP op embedded on Q1
    tp1 = np.eye(4)
    tp1[1:, :] += 0.05 * rng.standard_normal((3, 4))
    emb = EmbeddedOp(ss, ['Q1'], FullTPOp(tp1, basis='pp'))
    ref = emb.to_dense('HilbertSchmidt')
    assert np.allclose(_value(emb), ref, atol=1e-12)
    assert np.allclose(torch_base_jacobian(emb), emb.deriv_wrt_params(), atol=1e-10)

    # an ExpErrorgenOp (CPTP gate) embedded on Q0
    emb2 = EmbeddedOp(ss, ['Q0'], ExpErrorgenOp(_glnd_errorgen(2)))
    ref2 = emb2.to_dense('HilbertSchmidt')
    assert np.allclose(_value(emb2), ref2, atol=1e-9)
    assert np.allclose(torch_base_jacobian(emb2), emb2.deriv_wrt_params(), atol=1e-7)


def test_embeddederrorgen_torch_base():
    ss = QubitSpace(['Q0', 'Q1'])
    emb = EmbeddedErrorgen(ss, ['Q0'], _glnd_errorgen(3))
    ref = emb.to_dense('HilbertSchmidt')
    assert np.allclose(_value(emb), ref, atol=1e-9)
    with warnings.catch_warnings():  # EmbeddedErrorgen.deriv_wrt_params emits a (benign) UserWarning
        warnings.simplefilter('ignore')
        dref = emb.deriv_wrt_params()
    assert np.allclose(torch_base_jacobian(emb), dref, atol=1e-7)


def _mixed_qudit_torch_reference(local: np.ndarray, targets: tuple[str, str], derivative: bool = False) -> np.ndarray:
    """Embed a mixed-dimension target after the untouched Qleft sector and Q0 factor."""
    if targets == ('Q2', 'T1'):
        local = local.reshape(4, 9, 4, 9).transpose(1, 0, 3, 2).reshape(36, 36)
    result = np.zeros((148, 148))  # Qleft has dimension 4; Q0 * T1 * Q2 has dimension 144.
    if not derivative:
        result[:4, :4] = np.eye(4)
    result[4:, 4:] = np.kron(np.eye(4), local)
    return result


@pytest.mark.parametrize('targets', [('T1', 'Q2'), ('Q2', 'T1')])
def test_mixed_qudit_embeddedop_torch(targets: tuple[str, str]) -> None:
    ss = ExplicitStateSpace([('Qleft',), ('Q0', 'T1', 'Q2')], [(2,), (2, 3, 2)])
    sub = ss.create_subspace(targets)
    mx = np.random.default_rng(25).normal(size=(36, 36))
    emb = EmbeddedOp(ss, targets, FullArbitraryOp(mx, evotype='densitymx_slow', state_space=sub))
    sd = emb.stateless_data(torch.float64, 'cpu')
    params = torch.tensor(emb.to_vector())
    direction = torch.zeros_like(params)
    direction[37] = 1
    value, tangent = torch.func.jvp(lambda p: EmbeddedOp.torch_base(sd, p), (params,), (direction,))
    perturbation = np.zeros((36, 36))
    perturbation.flat[37] = 1
    np.testing.assert_allclose(value.numpy(), _mixed_qudit_torch_reference(mx, targets))
    np.testing.assert_allclose(tangent.numpy(), _mixed_qudit_torch_reference(perturbation, targets, derivative=True))


def _permuted_qubit_torch_reference(local: np.ndarray, derivative: bool = False) -> np.ndarray:
    """Embed targets (2, 0) in Qleft + (0 * 1 * 2), independently of EmbeddedOp's indices."""
    active = np.kron(np.eye(4), local)  # tensor order (1, 2, 0)
    active = active.reshape((4,) * 6).transpose(2, 0, 1, 5, 3, 4).reshape(64, 64)
    result = np.zeros((68, 68))
    if not derivative:
        result[:4, :4] = np.eye(4)
    result[4:, 4:] = active
    return result


def test_permuted_qubit_embeddedop_torch() -> None:
    ss = ExplicitStateSpace([('Qleft',), (0, 1, 2)], [(2,), (2, 2, 2)])
    mx = np.random.default_rng(26).normal(size=(16, 16))
    emb = EmbeddedOp(ss, [2, 0], FullArbitraryOp(
        mx, evotype='densitymx_slow', state_space=ss.create_subspace([2, 0])))
    sd = emb.stateless_data(torch.float64, 'cpu')
    direction = torch.zeros(emb.num_params, dtype=torch.float64)
    direction[37] = 1
    perturbation = np.zeros((16, 16))
    perturbation.flat[37] = 1
    # Stateless data must remain valid as the parameters change.
    for matrix in (mx, 2 * mx):
        params = torch.tensor(matrix.ravel())
        value, tangent = torch.func.jvp(lambda p: EmbeddedOp.torch_base(sd, p), (params,), (direction,))
        np.testing.assert_allclose(value.numpy(), _permuted_qubit_torch_reference(matrix))
        np.testing.assert_allclose(tangent.numpy(), _permuted_qubit_torch_reference(perturbation, derivative=True))


# --------------------------------------------------------------------------------------------------
# ComputationalBasisPOVM (zero parameters)
# --------------------------------------------------------------------------------------------------

def test_computational_povm_torch_base():
    povm = ComputationalBasisPOVM(2, 'default')
    assert povm.num_params == 0
    rows = np.stack([povm[k].to_dense('HilbertSchmidt') for k in povm.keys()])  # effect-order duals
    assert np.allclose(_value(povm), rows, atol=1e-12)


# --------------------------------------------------------------------------------------------------
# ComposedPOVMEffect
# --------------------------------------------------------------------------------------------------

def _noisy_cptplnd_povm(seed=5):
    return noisy_full_cptplnd_model(seed).povms['Mdefault']


def test_composed_povm_effect_torch_base():
    povm = _noisy_cptplnd_povm()
    for k in povm.keys():
        eff = povm[k]
        assert isinstance(eff, ComposedPOVMEffect)
        ref = eff.to_dense('HilbertSchmidt')
        assert np.allclose(_value(eff), ref, atol=1e-9)
        assert np.allclose(torch_base_jacobian(eff), eff.deriv_wrt_params(), atol=1e-8)


# --------------------------------------------------------------------------------------------------
# RootConjOperator (via Instrument.from_effects with spectrally-interior effects)
# --------------------------------------------------------------------------------------------------

def _interior_effect_rootconj(seed=11):
    """A RootConjOperator whose effect spectrum is interior to (0, 1) and non-degenerate."""
    model = std.target_model()
    E0 = np.diag([0.7, 0.3]).astype(complex)
    E1 = np.diag([0.3, 0.7]).astype(complex)
    instr = Instrument.from_effects({'p0': E0, 'p1': E1}, model.basis)
    rng = np.random.default_rng(seed)
    instr.from_vector(instr.to_vector() + 0.02 * rng.standard_normal(instr.num_params))
    rcop = instr['p0'].factorops[0]
    assert isinstance(rcop, RootConjOperator)
    return rcop


def test_rootconj_torch_base_value():
    rcop = _interior_effect_rootconj()
    assert np.allclose(_value(rcop), rcop.to_dense('HilbertSchmidt'), atol=1e-9)


@pytest.mark.parametrize('jac', [torch.func.jacrev, torch.func.jacfwd], ids=['jacrev', 'jacfwd'])
def test_rootconj_torch_tensor_product_basis(jac):
    from pygsti.modelpacks import smq2Q_XYICNOT
    basis = smq2Q_XYICNOT.target_model('static').basis
    E0 = np.diag([0.8, 0.2, 0.2, 0.8]).astype(complex)
    instr = Instrument.from_effects({'p0': E0, 'p1': np.eye(4) - E0}, basis)
    rng = np.random.default_rng(75)
    instr.from_vector(instr.to_vector() + 0.02 * rng.standard_normal(instr.num_params))
    for member in instr.values():
        root = member.factorops[0]
        assert np.allclose(_value(root), root.to_dense('HilbertSchmidt'), atol=1e-12)
        assert np.allclose(torch_base_jacobian(root, jac=jac), root.deriv_wrt_params(), atol=1e-12)


@pytest.mark.parametrize('jac', [torch.func.jacrev, torch.func.jacfwd], ids=['jacrev', 'jacfwd'])
def test_rootconj_torch_jacobian(jac):
    rcop = _interior_effect_rootconj()
    assert np.allclose(torch_base_jacobian(rcop, jac=jac), rcop.deriv_wrt_params(), atol=1e-12)


@pytest.mark.parametrize('jac', [torch.func.jacrev, torch.func.jacfwd], ids=['jacrev', 'jacfwd'])
def test_rootconj_torch_jacobian_repeated_eigenvalues(jac):
    # A depolarized two-qubit projector has a threefold eigenvalue; autograd through eigh gave NaN here.
    E0 = 0.8 * np.diag([1.0, 0, 0, 0]).astype(complex) + 0.05 * np.eye(4)
    instr = Instrument.from_effects({'p0': E0, 'p1': np.eye(4) - E0}, Basis.cast('pp', 16))
    for member in instr.values():
        rcop = member.factorops[0]
        J = torch_base_jacobian(rcop, jac=jac)
        assert not np.isnan(J).any()
        assert np.allclose(J, rcop.deriv_wrt_params(), atol=1e-12)


@pytest.mark.parametrize('jac', [torch.func.jacrev, torch.func.jacfwd], ids=['jacrev', 'jacfwd'])
def test_rootconj_torch_jacobian_zero_effect(jac):
    model = std.target_model()
    instr = Instrument.from_effects({'p0': np.eye(2, dtype=complex), 'p1': np.zeros((2, 2), complex)}, model.basis)
    rcop = instr['p1'].factorops[0]
    assert np.array_equal(torch_base_jacobian(rcop, jac=jac), np.zeros((model.basis.dim**2, rcop.num_params)))


@pytest.mark.parametrize('jac', [torch.func.jacrev, torch.func.jacfwd], ids=['jacrev', 'jacfwd'])
@pytest.mark.parametrize('dim', [2, 4])
def test_rootconj_torch_jacobian_singular_effect(jac, dim):
    # Ideal projective effects: the Jacobian takes the same minimum-norm convention as deriv_wrt_params.
    P = np.zeros((dim, dim), complex)
    P[0, 0] = 1.0
    instr = Instrument.from_effects({'p0': P, 'p1': np.eye(dim) - P}, Basis.cast('pp', dim**2))
    for member in instr.values():
        rcop = member.factorops[0]
        J = torch_base_jacobian(rcop, jac=jac)
        assert not np.isnan(J).any()
        assert np.allclose(J, rcop.deriv_wrt_params(), atol=1e-12)


def test_rootconj_torch_base_value_boundary_spectrum():
    """
    Consider a RootConjOperator built from *typical* projective effects (spectrum at the 0/1 boundary).
    Perturbing pushes eigenvalues slightly outside [0, 1], so the numpy reference (rootconj_superop)
    emits NumericalDomainWarning that must be suppressed. The torch path clamps silently.
    Since both clip to [0, 1], the value returned by this module's private `_value` helper
    should match the result of `to_dense()`.
    """
    model = std.target_model()
    E0 = np.diag([1.0, 0.0]).astype(complex)
    E1 = np.diag([0.0, 1.0]).astype(complex)
    instr = Instrument.from_effects({'p0': E0, 'p1': E1}, model.basis)
    rcop = instr['p0'].factorops[0]
    assert isinstance(rcop, RootConjOperator)

    # Let eigenvalues stray outside [0, 1] far enough to *warn* without *raising*, so a
    # realistically-sized perturbation stays in the boundary/clamp regime we mean to exercise.
    rcop.EIGTOL_ERROR = 1.0

    rng = np.random.default_rng(19)
    v = rcop.to_vector() + 0.02 * rng.standard_normal(rcop.num_params)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')  # numpy path warns (NumericalDomainWarning) at the boundary
        rcop.from_vector(v)
        expected = rcop.to_dense('HilbertSchmidt')
    actual = _value(rcop)

    assert np.allclose(actual, expected, atol=1e-9)


# --------------------------------------------------------------------------------------------------
# Instrument
# --------------------------------------------------------------------------------------------------

def _stacked_denses(instrument):
    return np.stack([instrument[k].to_dense('HilbertSchmidt') for k in instrument.keys()])


def test_instrument_torch_base_fullarb():
    _, _, Gmz_plus, Gmz_minus = z_measurement_projectors(std.target_model())
    instr = Instrument({'plus': Gmz_plus, 'minus': Gmz_minus})  # FullArbitraryOp members
    rng = np.random.default_rng(12)
    instr.from_vector(instr.to_vector() + 0.02 * rng.standard_normal(instr.num_params))
    assert np.allclose(_value(instr), _stacked_denses(instr), atol=1e-12)


def test_instrument_torch_base_from_effects():
    model = std.target_model()
    E0 = np.diag([0.7, 0.3]).astype(complex)
    E1 = np.diag([0.3, 0.7]).astype(complex)
    instr = Instrument.from_effects({'p0': E0, 'p1': E1}, model.basis)  # ComposedOp members, shared POVM
    rng = np.random.default_rng(13)
    instr.from_vector(instr.to_vector() + 0.015 * rng.standard_normal(instr.num_params))
    assert np.allclose(_value(instr), _stacked_denses(instr), atol=1e-9)


# --------------------------------------------------------------------------------------------------
# TPInstrument + TPInstrumentOp
# --------------------------------------------------------------------------------------------------

def _noisy_tpinstrument(seed=31):
    # 3 outcomes so we exercise both TPInstrumentOp branches: index < n-1 and the last (all-param_ops).
    I4 = np.eye(4)
    tpi = TPInstrument({'a': 0.5 * I4, 'b': 0.3 * I4, 'c': 0.2 * I4})
    rng = np.random.default_rng(seed)
    tpi.from_vector(tpi.to_vector() + 0.02 * rng.standard_normal(tpi.num_params))
    return tpi


def test_tpinstrument_op_torch_base():
    tpi = _noisy_tpinstrument()
    keys = list(tpi.keys())
    n = len(keys)
    # a "middle" member (index < n-1) and the last member (the all-param_ops branch)
    for key in (keys[0], keys[-1]):
        member = tpi[key]
        ref = member.to_dense('HilbertSchmidt')
        assert np.allclose(_value(member), ref, atol=1e-10)
        assert np.allclose(torch_base_jacobian(member), member.deriv_wrt_params(), atol=1e-8)
    assert tpi[keys[0]].index < n - 1
    assert tpi[keys[-1]].index == n - 1


def test_tpinstrument_torch_base():
    tpi = _noisy_tpinstrument()
    assert np.allclose(_value(tpi), _stacked_denses(tpi), atol=1e-10)


# --------------------------------------------------------------------------------------------------
# StaticPOVMEffect, FullPOVMEffect, ComplementPOVMEffect, SumPOVMEffect, MarginalizedPOVM
# --------------------------------------------------------------------------------------------------

def test_povm_effects_and_sumeffect_torch_base():
    from pygsti.modelmembers.povms import (
        ComposedPOVM,
        FullPOVMEffect,
        MarginalizedPOVM,
        StaticPOVMEffect,
        SumPOVMEffect,
        TPPOVM,
    )
    from pygsti.models import create_explicit_model
    from pygsti.processors import QubitProcessorSpec

    # StaticPOVMEffect & FullPOVMEffect
    rng = np.random.default_rng(41)
    v0 = np.array([1.0, 0.0, 0.0, 1.0]) / np.sqrt(2)
    se = StaticPOVMEffect(v0, basis='pp', evotype='densitymx')
    assert np.allclose(_value(se), se.to_dense('HilbertSchmidt'), atol=1e-12)

    fe = FullPOVMEffect(v0 + 0.05 * rng.standard_normal(4), basis='pp', evotype='densitymx')
    assert np.allclose(_value(fe), fe.to_dense('HilbertSchmidt'), atol=1e-12)
    assert np.allclose(torch_base_jacobian(fe), fe.deriv_wrt_params(), atol=1e-10)

    # TPPOVM -> ComplementPOVMEffect + SumPOVMEffect (including FullPOVMEffect + ComplementPOVMEffect)
    pspec = QubitProcessorSpec(2, ['Gxpi2'], geometry='line', qubit_labels=(0, 1))
    exp_tp = create_explicit_model(pspec, ideal_gate_type='full TP', ideal_spam_type='full TP')
    _ = exp_tp.num_params
    v = exp_tp.to_vector().copy()
    povm = exp_tp.povms['Mdefault']
    idx = povm.gpindices_as_array()
    v[idx] += 0.03 * rng.standard_normal(len(idx))
    exp_tp.from_vector(v)

    comp_eff = povm['11']
    comp_sd = comp_eff.stateless_data(torch.float64, 'cpu')
    t_povm = torch.from_numpy(povm.to_vector()).to(torch.float64)
    comp_val = type(comp_eff).torch_base(comp_sd, t_povm).numpy()
    assert np.allclose(comp_val, comp_eff.to_dense('HilbertSchmidt'), atol=1e-12)
    comp_jac = torch.func.jacrev(lambda p: type(comp_eff).torch_base(comp_sd, p))(t_povm).numpy()
    assert np.allclose(comp_jac, comp_eff.deriv_wrt_params(), atol=1e-10)

    mp_tp = MarginalizedPOVM(povm, exp_tp.state_space, (0,))
    for k in ('0', '1'):
        eff = mp_tp[k]
        assert isinstance(eff, SumPOVMEffect)
        assert np.allclose(_value(eff), eff.to_dense('HilbertSchmidt'), atol=1e-12)
        assert np.allclose(torch_base_jacobian(eff), eff.deriv_wrt_params(), atol=1e-10)

    # SumPOVMEffect over ComposedPOVMEffects with distinct error maps
    exp_cptp = create_explicit_model(pspec, ideal_gate_type='static', ideal_spam_type='CPTPLND')
    _ = exp_cptp.num_params
    v2 = exp_cptp.to_vector().copy()
    v2 += 0.02 * rng.standard_normal(len(v2))
    exp_cptp.from_vector(v2)
    sum_composed = SumPOVMEffect([exp_cptp.povms['Mdefault']['00'], exp_cptp.povms['Mdefault']['01']])
    assert np.allclose(_value(sum_composed), sum_composed.to_dense('HilbertSchmidt'), atol=1e-10)
    assert np.allclose(torch_base_jacobian(sum_composed), sum_composed.deriv_wrt_params(), atol=1e-7)


@pytest.mark.parametrize('targets', [(1, 0), (0,), (1,)])
@pytest.mark.parametrize('spam_type', ['full TP', 'CPTPLND', 'computational'])
def test_marginalized_povm_torch_base(targets, spam_type):
    from pygsti.modelmembers.povms import MarginalizedPOVM
    from pygsti.models import create_explicit_model
    from pygsti.processors import QubitProcessorSpec

    pspec = QubitProcessorSpec(2, ['Gxpi2'], geometry='line', qubit_labels=(0, 1))
    exp = create_explicit_model(pspec, ideal_gate_type='static', ideal_spam_type=spam_type)
    _ = exp.num_params
    rng = np.random.default_rng(43)
    if exp.num_params > 0:
        v = exp.to_vector().copy()
        v += 0.02 * rng.standard_normal(len(v))
        exp.from_vector(v)

    parent = exp.povms['Mdefault']
    mp = MarginalizedPOVM(parent, exp.state_space, targets)
    expected = np.stack([mp[k].to_dense('HilbertSchmidt') for k in mp.keys()])
    assert np.allclose(_value(mp), expected, atol=1e-10)

    if mp.num_params > 0:
        sd = mp.stateless_data(torch.float64, 'cpu')
        t_param = torch.from_numpy(mp.to_vector()).to(torch.float64)
        J_rev = torch.func.jacrev(lambda p: MarginalizedPOVM.torch_base(sd, p))(t_param).numpy()
        J_fwd = torch.func.jacfwd(lambda p: MarginalizedPOVM.torch_base(sd, p))(t_param).numpy()
        parent_sd = parent.stateless_data(torch.float64, 'cpu')
        parent_J = torch.func.jacrev(lambda p: type(parent).torch_base(parent_sd, p))(t_param)
        J_from_parent = MarginalizedPOVM.torch_marginalize(sd, parent_J).numpy()
        assert np.allclose(J_rev, J_fwd, atol=1e-8)
        assert np.allclose(J_rev, J_from_parent, atol=1e-8)
        # Cross-check each marginal row against numpy deriv_wrt_params
        for r, k in enumerate(mp.keys()):
            eff = mp[k]
            local_inds = np.where(np.isin(mp.gpindices_as_array(), eff.gpindices_as_array()))[0]
            ref = np.zeros((eff.dim, mp.num_params))
            ref[:, local_inds] = eff.deriv_wrt_params()
            assert np.allclose(J_rev[r], ref, atol=1e-7)
