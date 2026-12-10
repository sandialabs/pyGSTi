import pytest

from pygsti.circuits import Circuit
from pygsti.tools.locking import logspaced_prefix_circuits


@pytest.mark.parametrize("editable", [False, True])
@pytest.mark.parametrize("editable_input", [False, True])
def test_prefixes_preserve_named_povm_and_target_order(editable, editable_input):
    circuit = Circuit("Gx:0Gy:1Gx:0Gy:1Mreadout:1:0@(0,1)", editable=editable_input)
    prefixes = logspaced_prefix_circuits(circuit, editable=editable)
    assert [c.layertup for c in prefixes] == [
        circuit.layertup[:n] + (circuit[-1],) for n in (4, 2, 1)]
    assert all(c.line_labels == circuit.line_labels for c in prefixes)
    assert all(c._static is not editable for c in prefixes)
    assert circuit._static is not editable_input


def test_prefix_povm_override():
    circuit = Circuit("Gx:0Gy:1Gx:0Gy:1Mreadout:1:0@(0,1)")
    for match in [('Mreadout',), (circuit[-1],)]:
        assert logspaced_prefix_circuits(circuit, match)[-1][-1] == circuit[-1]
    for no_match in [(), ('Mdefault',)]:
        assert logspaced_prefix_circuits(circuit, no_match)[-1] == circuit[:1]
