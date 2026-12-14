"""Regression tests for circuit identity and POVM completion through simulation and fitting."""
from typing_extensions import assert_type
import warnings

import numpy as np
import pytest

from pygsti.algorithms.core import (
    _construct_ab, _construct_x_matrix, _construct_target_ab, gram_rank_and_eigenvalues, run_lgst,
)
from pygsti.baseobjs import Label
from pygsti.circuits import Circuit
from pygsti.data import DataSet
from pygsti.forwardsims import WeakForwardSimulator
from pygsti.forwardsims.mapforwardsim import SimpleMapForwardSimulator
from pygsti.forwardsims.matrixforwardsim import SimpleMatrixForwardSimulator
from pygsti.layouts.copalayout import CircuitOutcomeProbabilityArrayLayout
from pygsti.modelmembers.instruments import Instrument
from pygsti.modelmembers.povms import ComposedPOVM, UnconstrainedPOVM
from pygsti.models import create_explicit_model, ExplicitOpModel
from pygsti.models.model import Model
from pygsti.objectivefns.objectivefns import ModelDatasetCircuitsStore
from pygsti.processors import QubitProcessorSpec
from pygsti.tools.exceptions import BitstringConventionWarning


pytestmark = pytest.mark.filterwarnings("error::pygsti.tools.exceptions.BitstringConventionWarning")


@pytest.fixture
def model() -> ExplicitOpModel:
    return create_explicit_model(QubitProcessorSpec(2, ['Gxpi2'], geometry='line'))


@pytest.mark.parametrize('sim,evotype', [('map', 'densitymx'), ('matrix', 'densitymx'), ('map', 'densitymx_slow')])
@pytest.mark.parametrize('cached', [False, True])
def test_data_rows_with_identical_completions(sim: str, evotype: str, cached: bool) -> None:
    model = create_explicit_model(QubitProcessorSpec(2, ['Gxpi2'], geometry='line'),
                                  evotype=evotype, simulator=sim, ideal_gate_type='full TP')
    c = Circuit('Gxpi2:0@(0,1)')
    circuits = [c, c + (Label('Mdefault', (0, 1)),)]
    counts = [{'00': 90, '10': 10}, {'00': 20, '10': 80, '11': 3}]
    ds = DataSet()
    for circuit, row in zip(circuits, counts):
        ds.add_count_dict(circuit, row)
    ds.done_adding_data()
    with warnings.catch_warnings():
        warnings.simplefilter('error', BitstringConventionWarning)
        assert model.complete_circuits(circuits)[0] == model.complete_circuit(circuits[1])
        cache = model.sim.create_copa_layout_circuit_cache(circuits, model, ds) if cached else None
        layout = model.sim.create_layout(circuits, ds, array_types=('ep',), layout_creation_circuit_cache=cache)
        store = ModelDatasetCircuitsStore(model, ds, circuits, precomp_layout=layout)
        store.add_count_vectors()
        probs = np.full(layout.num_elements, np.nan)
        derivs = np.full((layout.num_elements, model.num_params), np.nan)
        model.sim.bulk_fill_dprobs(derivs, layout, probs)
        assert len(probs) == 5
        assert np.isfinite(derivs).all()
        for i, row in enumerate(counts):
            indices, outcomes = layout.indices_and_outcomes_for_index(i)
            assert dict(zip((o[0] for o in outcomes), store.counts[indices])) == row
            np.testing.assert_allclose(store.total_counts[indices], sum(row.values()))
            np.testing.assert_allclose(probs[indices], [0 if o == ('11',) else 0.5 for o in outcomes], atol=1e-12)
        for common in [('00',), ('10',)]:
            rows = [derivs[layout.indices_for_index(i)][layout.outcomes_for_index(i).index(common)] for i in (0, 1)]
            np.testing.assert_allclose(*rows)


@pytest.mark.parametrize('effect_lines', [(1,), (1, 0)])
def test_lgst_projects_dataset_register(model: ExplicitOpModel, effect_lines: tuple) -> None:
    # Flip qubit 1 only. Its position in the stored bitstring differs from its fiducial position.
    prep_lines = (0,) if len(effect_lines) == 1 else (0, 1)
    prep = Circuit([('Gxpi2', 0)] * 4, line_labels=prep_lines)
    meas = Circuit([('Gxpi2', 1)] * 2, line_labels=effect_lines)
    op = Label('Gxpi2', 0)
    ds = DataSet()
    ds.add_count_dict(prep + meas, {'01': 100})
    ds.add_count_dict(prep + (op,) + meas, {'01': 50, '11': 50})
    ds.done_adding_data()
    with pytest.warns(BitstringConventionWarning):
        ab = _construct_ab([prep], [meas], model, ds)
        target_ab = _construct_target_ab([prep], [meas], model)
        x = _construct_x_matrix([prep], [meas], model, (op,), ds)
        rank, empirical, target = gram_rank_and_eigenvalues(ds, [prep], [meas], model)
    effects = list(model.circuit_layer_operator(Label('Mdefault', effect_lines), 'povm'))
    np.testing.assert_allclose(ab[:, 0], [int(e == ('1' if len(effect_lines) == 1 else '10')) for e in effects])
    np.testing.assert_allclose(target_ab, ab, atol=1e-12)
    expected_x = {'1': 1.0} if len(effect_lines) == 1 else {'10': 0.5, '11': 0.5}
    np.testing.assert_allclose(x[0, :, 0], [expected_x.get(e, 0) for e in effects])
    assert rank == 1
    np.testing.assert_allclose(empirical, target)


def test_lgst_x_reads_lines_added_by_inserted_gate(model: ExplicitOpModel) -> None:
    prep = Circuit('Gxpi2:0@(0)')
    meas = Circuit('Gxpi2:0@(0)')
    op = Label('Gxpi2', 1)
    ds = DataSet()
    ds.add_count_dict(prep + (op,) + meas, {'10': 25, '11': 75})
    ds.done_adding_data()
    with pytest.warns(BitstringConventionWarning):
        x = _construct_x_matrix([prep], [meas], model, (op,), ds)
    np.testing.assert_allclose(x[0, :, 0], [0, 1])


def test_lgst_keeps_instrument_outcomes_when_projecting(model: ExplicitOpModel) -> None:
    model.instruments['Iz'] = Instrument({'a': 0.25 * np.identity(model.dim), 'b': 0.75 * np.identity(model.dim)})
    prep, meas = Circuit('Gxpi2:0@(0)'), Circuit('Gxpi2:1@(1)')
    op = Label('Iz')
    ds = DataSet()
    ds.add_count_dict(prep + (op,) + meas, {('a', '10'): 25, ('b', '01'): 75})
    ds.done_adding_data()
    with pytest.warns(BitstringConventionWarning):
        x = _construct_x_matrix([prep], [meas], model, (op,), ds)
    np.testing.assert_allclose(x[:, :, 0], [[0.25, 0], [0, 0.75]])


def test_lgst_rejects_incompatible_row(model: ExplicitOpModel) -> None:
    prep = Circuit('Gxpi2:0@(0)')
    meas = Circuit('Gxpi2:1@(1)')
    ds = DataSet()
    ds.add_count_dict(prep + meas, {'1': 100})
    ds.done_adding_data()
    with pytest.warns(BitstringConventionWarning), pytest.raises(ValueError, match='None of the observed outcomes'):
        gram_rank_and_eigenvalues(ds, [prep], [meas], model)


def test_lgst_skips_leakage_consistently(model: ExplicitOpModel) -> None:
    # Leakage outcomes alongside modeled ones are ignored in both identity and projected paths.
    prep_id, meas_id = Circuit('Gxpi2:0@(0,1)'), Circuit('Gxpi2:1@(0,1)')
    ds_id = DataSet()
    ds_id.add_count_dict(prep_id + meas_id, {'00': 40, '01': 40, '02': 20})
    ds_id.done_adding_data()
    ab_id = _construct_ab([prep_id], [meas_id], model, ds_id)
    np.testing.assert_allclose(ab_id[:, 0], [0.4, 0.4, 0.0, 0.0])

    prep_proj, meas_proj = Circuit('Gxpi2:0@(0)'), Circuit('Gxpi2:1@(1)')
    ds_proj = DataSet()
    ds_proj.add_count_dict(prep_proj + meas_proj, {'01': 60, '11': 20, '02': 20})
    ds_proj.done_adding_data()
    with pytest.warns(BitstringConventionWarning):
        ab_proj = _construct_ab([prep_proj], [meas_proj], model, ds_proj)
    np.testing.assert_allclose(ab_proj[:, 0], [0.0, 0.8])

    # Wholly unmatched non-empty row raises on the identity path as well.
    ds_bad = DataSet()
    ds_bad.add_count_dict(prep_id + meas_id, {'02': 100})
    ds_bad.done_adding_data()
    with pytest.raises(ValueError, match='None of the observed outcomes'):
        _construct_ab([prep_id], [meas_id], model, ds_bad)


def test_run_lgst_permuted_fiducials_and_subset_error() -> None:
    from pygsti.circuits import create_lgst_circuits
    from pygsti.data import simulate_data
    from pygsti.modelpacks import smq2Q_XYICNOT

    target = smq2Q_XYICNOT.target_model()
    preps_std = [Circuit(c.layertup, line_labels=(0, 1)) for c in smq2Q_XYICNOT.prep_fiducials()]
    meas_std = [Circuit(c.layertup, line_labels=(0, 1)) for c in smq2Q_XYICNOT.meas_fiducials()]
    ckts_std = create_lgst_circuits(preps_std, meas_std, target.primitive_op_labels)
    ds_std = simulate_data(target, ckts_std, num_samples=10000, sample_error='none')
    mdl_std = run_lgst(ds_std, preps_std, meas_std, target, guess_model_for_gauge=target)

    preps_perm = [Circuit(c.layertup, line_labels=(1, 0)) for c in preps_std]
    meas_perm = [Circuit(c.layertup, line_labels=(1, 0)) for c in meas_std]
    ckts_perm = create_lgst_circuits(preps_perm, meas_perm, target.primitive_op_labels)
    with pytest.warns(BitstringConventionWarning):
        ds_perm = simulate_data(target, ckts_perm, num_samples=10000, sample_error='none')
        mdl_perm = run_lgst(ds_perm, preps_perm, meas_perm, target, guess_model_for_gauge=target)

    for eff in ('00', '01', '10', '11'):
        np.testing.assert_allclose(
            mdl_perm.povms['Mdefault'][eff].to_dense(),
            mdl_std.povms['Mdefault'][eff].to_dense(),
            atol=1e-10,
        )
    np.testing.assert_allclose(mdl_perm.frobeniusdist(target), mdl_std.frobeniusdist(target), atol=1e-10)

    # Strict-subset prep fiducials cannot determine full-register POVM effects.
    sub_prep = Circuit([('Gxpi2', 0)], line_labels=(0,))
    ds_sub = DataSet()
    ds_sub.add_count_dict(sub_prep, {'0': 50, '1': 50})
    ds_sub.add_count_dict(sub_prep + Circuit([('Gxpi2', 1)], line_labels=(1,)), {'00': 50, '10': 50})
    ds_sub.done_adding_data()
    with pytest.warns(BitstringConventionWarning), pytest.raises(ValueError, match='Cannot project'):
        run_lgst(ds_sub, [sub_prep], [Circuit([('Gxpi2', 1)], line_labels=(1,))], target,
                 op_labels=[], svd_truncate_to=1)


@pytest.mark.parametrize('evotype,sim', [
    ('statevec', 'map'), ('statevec_slow', 'map'), ('stabilizer', 'map'), ('stabilizer_slow', 'map'),
    ('statevec', SimpleMatrixForwardSimulator), ('statevec_slow', SimpleMatrixForwardSimulator),
])
@pytest.mark.parametrize('composed', [False, True])
def test_pure_state_povm_marginals(evotype: str, sim: str | type, composed: bool) -> None:
    model = create_explicit_model(QubitProcessorSpec(2, ['Gxpi2', 'Gypi2'], geometry='line'), evotype=evotype)
    model.sim = sim if isinstance(sim, str) else sim()
    if composed:
        model.povms['Mdefault'] = ComposedPOVM(model.operations['Gxpi2:1'], model.povms['Mdefault'])
    # Superpose the discarded qubit. Adding amplitudes would give the wrong probability.
    layers = [Label('Gypi2', 0), Label('Gxpi2', 1), Label('Gxpi2', 1)]
    full = model.probabilities(Circuit(layers + [Label('Mdefault', (0, 1))]))
    for lines in ((1,), (1, 0)):
        # Keep gate operations on the full space even when reading a strict subset.
        circuit = Circuit(layers, line_labels=lines, check=False)
        with pytest.warns(BitstringConventionWarning) as caught:
            probs = model.probabilities(circuit)
        assert len(caught) == 1
        expected = {}
        for (bits,), p in full.items():
            key = (''.join(bits[i] for i in lines),)
            expected[key] = expected.get(key, 0) + p
        assert probs == pytest.approx(expected)
    with pytest.warns(BitstringConventionWarning):
        ordinary = model.probabilities(Circuit('Gxpi2:0@(0)'))
    assert ordinary == pytest.approx({('0',): 0.5, ('1',): 0.5})


def test_register_concatenation_and_serialization(model: ExplicitOpModel) -> None:
    perm = Circuit('Gxpi2:0Gxpi2:0@(1,0)')
    added = perm + Circuit([], line_labels=(1, 0))
    assert added.line_labels == (1, 0)
    with pytest.warns(BitstringConventionWarning):
        assert model.probabilities(added)['01'] == pytest.approx(1)
    assert ((Label('Gxpi2', 'a'),) + perm).line_labels == (1, 0, 'a')
    assert (perm + Circuit('Gxpi2:a@(a)')).line_labels == (1, 0, 'a')
    # Containment-preserving Circuit + Circuit rules (sorted union only when neither contains the other).
    assert (Circuit('Gxpi2:1@(1)') + Circuit('Gxpi2:0@(0)')).line_labels == (0, 1)
    assert (Circuit('Gxpi2:1@(1,0)') + Circuit('Gxpi2:0@(0,1)')).line_labels == (1, 0)
    assert (Circuit('Gxpi2:1@(1,0)') + Circuit('Gxpi2:0@(0)')).line_labels == (1, 0)
    assert (Circuit('Gxpi2:0@(0)') + Circuit('Gxpi2:1@(1,0)')).line_labels == (1, 0)
    assert (Circuit('Gxpi2:2@(2)') + Circuit('Gxpi2:0@(0)') + Circuit('Gxpi2:1@(1)')).line_labels == (0, 1, 2)
    assert (Circuit([], line_labels=(0, 1)) + Circuit('Gxpi2:0@(0)')).line_labels == (0, 1)
    assert (Circuit([Label(())], line_labels=(0, 1)) + Circuit('Gxpi2:0@(0)')).line_labels == (0, 1)
    assert (Circuit([], line_labels=(0,)) + Circuit('Gxpi2:1@(1)')).line_labels == (1,)
    assert (Circuit('Gxpi2:1@(1)') + Circuit([], line_labels=(0,))).line_labels == (1,)
    assert (Circuit('Gxpi2:Q0@(Q0)') + Circuit('Gxpi2:0@(0)')).line_labels == ('Q0', 0)
    assert ((Label('Gxpi2', 1),) + Circuit('Gxpi2:0@(0)')).line_labels == (0, 1)
    wildcard = Circuit('Gxpi2:0@(*)')
    for c in (wildcard, wildcard + (Label('Gxpi2', 0),), (Label('Gxpi2', 1),) + wildcard, wildcard + wildcard):
        assert c.str.endswith('@(*)')
        assert Circuit(c.str) == c
        assert Circuit(c.str).line_labels == ('*',)
    # Old pickles stored the wildcard register and a cached string missing its suffix.
    restored = Circuit.__new__(Circuit)
    restored.__setstate__({**wildcard.__getstate__(), '_str': 'Gxpi2:0'})
    assert Circuit(restored.str).line_labels == ('*',)
    editable = wildcard.copy(editable=True)
    editable.str = 'Gxpi2:0'
    assert Circuit(editable.str).line_labels == ('*',)
    assert Circuit('Gxpi2').str == Circuit([Label('Gxpi2')]).str == 'Gxpi2'


def test_stored_povm_identity(model: ExplicitOpModel) -> None:
    target = Label('Mdefault', (0, 1))
    parent = model.povms['Mdefault']
    model.povms[target] = UnconstrainedPOVM({'foo': parent['00'].to_dense(),
                                             'bar': sum(parent[k].to_dense() for k in ('01', '10', '11'))}, evotype=model.evotype)
    with warnings.catch_warnings():
        warnings.simplefilter('error', BitstringConventionWarning)
        with pytest.raises(ValueError, match='Ambiguous POVM'):
            model.probabilities(Circuit(['Mdefault'], line_labels=(0, 1)))
        assert model.probabilities(Circuit([target])) == pytest.approx({('foo',): 1, ('bar',): 0}, abs=1e-12)


@pytest.mark.parametrize('sim', ['map', 'matrix', SimpleMapForwardSimulator, SimpleMatrixForwardSimulator])
@pytest.mark.parametrize('instrument', [False, True])
def test_dataset_outcome_validation(model: ExplicitOpModel, sim: str | type, instrument: bool) -> None:
    if instrument:
        model.instruments['Iz'] = Instrument({'a': np.identity(model.dim), 'b': np.zeros((model.dim, model.dim))})
    model.sim = sim if isinstance(sim, str) else sim()
    for prefix in ([(), ('a',)] if instrument else [()]):
        layers = ['Iz'] if prefix else []
        c = Circuit(layers + [Label('Mdefault', 0)], line_labels=(0,))
        valid, invalid = prefix + ('0',), prefix + ('11',)
        ds = DataSet()
        counts = {valid: 1, invalid: 1}
        if prefix:
            counts[('b', '11')] = 1  # no compatible final outcome on this branch
        ds.add_count_dict(c, counts)
        ds.done_adding_data()
        layout = model.sim.create_layout([c, c], ds)
        assert tuple(layout.outcomes_for_index(0)) == (valid,)
        probs = np.full(layout.num_elements, np.nan)
        model.sim.bulk_fill_probs(probs, layout)
        np.testing.assert_allclose(probs, [1.0])
        if isinstance(sim, type):
            requested = np.full(2, np.nan)
            model.sim._compute_circuit_outcome_probabilities(requested, c, [invalid, valid], None)
            np.testing.assert_allclose(requested, [0, 1])
        invalid_ds = DataSet()
        invalid_ds.add_count_dict(c, {invalid: 1})
        invalid_ds.done_adding_data()
        with pytest.raises(ValueError, match='None of the observed outcomes'):
            model.sim.create_layout([c], invalid_ds)


def test_sparse_outcome_alphabet(model: ExplicitOpModel) -> None:
    parent = model.povms['Mdefault']
    model.povms['Mdefault'] = UnconstrainedPOVM(
        {key: parent[key].to_dense() + parent['1' + key[1]].to_dense() for key in ('00', '01')}, evotype=model.evotype)
    with pytest.warns(BitstringConventionWarning):
        marginal = model.probabilities(Circuit('Gxpi2:1@(1)'))
    assert marginal == pytest.approx({('0',): 0.5, ('1',): 0.5})


@pytest.mark.parametrize('targets', [None, (1, 0)])
def test_resolver_preserves_metadata(model: ExplicitOpModel, targets: tuple | None) -> None:
    circuits = [Circuit([Label('Mdefault', targets, time=t, args=('phase',))], line_labels=(1, 0))
                for t in (1.0, 2.0)]
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always', BitstringConventionWarning)
        complete, splits = model.complete_circuits(circuits, return_split=True)
        split_only = model.split_circuits(circuits)
    assert len([w for w in caught if issubclass(w.category, BitstringConventionWarning)]) == (2 if targets is None else 0)
    for labels in ([c[-1] for c in complete], [s[-1] for s in splits], [s[-1] for s in split_only]):
        assert [(l.sslbls, l.time, l.args) for l in labels] == [((1, 0), t, ('phase',)) for t in (1.0, 2.0)]
    assert model.probabilities(complete[0]) == pytest.approx({('00',): 1, ('10',): 0, ('01',): 0, ('11',): 0},
                                                             abs=1e-12)


def test_mixed_qubit_label_batch() -> None:
    model = create_explicit_model(QubitProcessorSpec(2, ['Gxpi2'], geometry='line', qubit_labels=('a', 0)))
    circuits = [Circuit([Label('Gxpi2', q)], line_labels=(q,)) for q in ('a', 0)]
    for sim in ('matrix', 'map'):
        model.sim = sim
        with pytest.warns(BitstringConventionWarning, match='2 circuits') as caught:
            probs = model.sim.bulk_probs(circuits)
        assert len(caught) == 1
        for c in circuits:
            assert probs[c] == pytest.approx({('0',): 0.5, ('1',): 0.5})


class _CountOnlyModel(Model):
    def complete_circuit(self, circuit: Circuit) -> Circuit:
        return circuit + (Label('Mreadout'),)

    def compute_num_outcomes(self, circuit: Circuit) -> int:
        assert len(circuit) == 0  # this model indexes counts by the original dataset circuit
        return 2


def test_count_only_model_sparse_dataset() -> None:
    model = _CountOnlyModel(('Q0',))
    c = Circuit([], line_labels=('Q0',))
    ds = DataSet()
    ds.add_count_dict(c, {'seen': 10})
    ds.done_adding_data()
    layout = CircuitOutcomeProbabilityArrayLayout.create_from([c], model, ds)
    store = ModelDatasetCircuitsStore(model, ds, [c], precomp_layout=layout)
    store.add_omitted_freqs()
    assert list(store.indicesOfCircuitsWithOmittedData) == [0]


def test_complete_circuits_string_prep_and_split(model: ExplicitOpModel) -> None:
    c = Circuit('Gxpi2:0@(0,1)')
    complete = model.complete_circuits([c], prep_lbl_to_prepend='rho0')
    circuits, [(prep, ops, povm)] = model.complete_circuits([c], 'rho0', None, True)
    assert circuits == complete
    assert isinstance(prep, Label) and prep == complete[0][0] == Label('rho0')
    assert ops == c
    assert povm == Label('Mdefault', (0, 1))
    with pytest.raises(ValueError, match="not a state prep"):
        model.complete_circuits([c], prep_lbl_to_prepend="rhoMissing")
    assert_type(model.complete_circuits([c]), list[Circuit])
    assert_type(model.complete_circuits([c], return_split=True), tuple[list[Circuit], list[tuple]])


def test_weak_sampling_resolves_once_per_batch(monkeypatch: pytest.MonkeyPatch) -> None:
    model = create_explicit_model(QubitProcessorSpec(2, ['Gxpi2'], geometry='line'), evotype='statevec')
    model.sim = WeakForwardSimulator(3, base_seed=7)
    circuits = [Circuit([('Gxpi2', q)] * 2, line_labels=(1, 0)) for q in (0, 1)]
    calls = []
    complete = model.complete_circuits

    def count_calls(batch: list[Circuit]) -> list[Circuit]:
        calls.append(tuple(batch))
        return complete(batch)

    monkeypatch.setattr(model, 'complete_circuits', count_calls)
    with pytest.warns(BitstringConventionWarning, match='2 circuits') as caught:
        probs = model.sim.bulk_probs(circuits)
    assert len(caught) == 1
    assert calls == [tuple(circuits)]
    assert model.sim.base_seed == 13
    assert probs[circuits[0]] == {('01',): 1}
    assert probs[circuits[1]] == {('10',): 1}


def test_weak_direct_shot_calls_complete_uncompleted_circuits() -> None:
    model = create_explicit_model(QubitProcessorSpec(2, ['Gxpi2'], geometry='line'), evotype='statevec')
    model.sim = WeakForwardSimulator(3, base_seed=7)
    uncompleted = Circuit([('Gxpi2', 0)] * 2, line_labels=(1, 0))
    with pytest.warns(BitstringConventionWarning) as caught:
        shot = model.sim._compute_circuit_outcome_for_shot(uncompleted, None, None, np.random.RandomState(7))
    assert len(caught) == 1
    assert shot == '01'
    with pytest.warns(BitstringConventionWarning) as caught_sparse:
        sparse = model.sim._compute_sparse_circuit_outcome_probabilities(uncompleted, None)
    assert len(caught_sparse) == 1
    assert sparse == {('01',): 1}


@pytest.mark.parametrize('sim', ['matrix', 'map'])
def test_data_rows_with_identical_completions_multi_atom(sim: str) -> None:
    model = create_explicit_model(QubitProcessorSpec(2, ['Gxpi2'], geometry='line'),
                                  evotype='densitymx', simulator=sim, ideal_gate_type='full TP')
    model.sim.num_atoms = 3
    base = [Circuit([('Gxpi2', 0)] * k, line_labels=(0, 1)) for k in range(1, 5)]
    circuits = base + [c + (Label('Mdefault', (0, 1)),) for c in base]
    ds = DataSet()
    for i, c in enumerate(circuits):
        ds.add_count_dict(c, {'00': 10 + i, '10': 20 + i})
    ds.done_adding_data()
    layout = model.sim.create_layout(circuits, ds, array_types=('ep',))
    store = ModelDatasetCircuitsStore(model, ds, circuits, precomp_layout=layout)
    store.add_count_vectors()
    probs = np.full(layout.num_elements, np.nan)
    derivs = np.full((layout.num_elements, model.num_params), np.nan)
    model.sim.bulk_fill_dprobs(derivs, layout, probs)
    assert np.isfinite(probs).all() and np.isfinite(derivs).all()
    for i in range(len(circuits)):
        indices, outcomes = layout.indices_and_outcomes_for_index(i)
        assert dict(zip((o[0] for o in outcomes), store.counts[indices])) == {'00': 10 + i, '10': 20 + i}
    for k in range(len(base)):
        p_imp = probs[layout.indices_for_index(k)]
        p_exp = probs[layout.indices_for_index(k + len(base))]
        np.testing.assert_allclose(p_imp, p_exp, atol=1e-12)
