# Copyright 2026 Xanadu Quantum Technologies Inc.

# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at

#     http://www.apache.org/licenses/LICENSE-2.0

# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Tests for ``qp.transforms.decompositions.make_rz_to_phase_gradient_decomp``"""


from collections import Counter


import numpy as np
import phase_gradient_helpers
import pytest


import pennylane as qp


from pennylane.transforms.decompositions import (
    make_crz_to_phase_gradient_decomp,
    make_rz_to_phase_gradient_decomp,
    make_selectpaulirot_to_phase_gradient_decomp,
    phase_gradient_precision_stats,
    validate_phase_gradient_wires,
)


def _num_set_bits(phi, p):
    """Number of set bits in the ``p``-bit binary representation of ``phi`` (in units of 2*pi)."""
    bits = [int(b) for b in qp.math.binary_decimals(phi, p, unit=2 * np.pi)]
    return sum(bits)


def _expected_rz_specs(phi, p):
    """Expected specs for a single ``RZ``.

    The compute/uncompute fanout is a ``MultiX`` (one ``X`` per set bit) controlled by the ``RZ``
    target wire, realizing one ``CNOT`` per set bit on each of the two (compute and uncompute)
    passes (a single-control ``MultiX`` fanout that's always controlled on |1>, so it renders
    directly as ``CNOT``), so the count is ``2 * num_set_bits``. Trailing zero bits emit no gate,
    hence ``CNOT`` is absent for an angle that rounds to zero."""
    specs = {"GlobalPhase": 1, "SemiAdder": 1}
    n = _num_set_bits(phi, p)
    if n:
        specs["CNOT"] = 2 * n
    return specs


@pytest.mark.parametrize("phi", [0.5, 0.3, 1 / 2 + 1 / 4 + 1 / 8, 1.0])
@pytest.mark.parametrize("p", [2, 3, 4])
def test_as_fixed_decomps(phi, p):
    """Test that the decomposition rule from make_rz_to_phase_gradient_decomp works as expected
    as a fixed decomposition and yields the correct resources."""
    angle_wires = qp.wires.Wires([100 + i for i in range(p)])
    phase_grad_wires = qp.wires.Wires([100 + len(angle_wires) + i for i in range(p)])
    work_wires = qp.wires.Wires(
        [100 + len(angle_wires) + len(phase_grad_wires) + i for i in range(p - 1)]
    )

    kwargs = {
        "angle_wires": angle_wires,
        "phase_grad_wires": phase_grad_wires,
        "work_wires": work_wires,
    }

    custom_decomp = make_rz_to_phase_gradient_decomp(**kwargs)
    gate_set = {"SemiAdder", "CNOT", "PauliX", "GlobalPhase"}

    # pylint: disable-next=protected-access
    @qp.transforms._tape_decompose(gate_set=gate_set, fixed_decomps={qp.RZ: custom_decomp})
    @qp.qnode(qp.device("null.qubit"))
    def circuit():
        qp.RZ(phi, 0)
        return qp.state()

    tape = qp.workflow.construct_tape(circuit)()
    specs = qp.resource.resources_from_tape(tape).quantum_operations
    assert specs == _expected_rz_specs(phi, p)


@pytest.mark.parametrize("phi", [0.5, 0.3, 1 / 2 + 1 / 4 + 1 / 8, 1.0])
@pytest.mark.parametrize("p", [2, 3, 4])
def test_as_alt_decomps(phi, p):
    """Test that the decomposition rule from ``make_rz_to_phase_gradient_decomp works`` as
    expected as an alternative decomposition and yields the correct resources."""
    angle_wires = qp.wires.Wires([100 + i for i in range(p)])
    phase_grad_wires = qp.wires.Wires([100 + len(angle_wires) + i for i in range(p)])
    work_wires = qp.wires.Wires(
        [100 + len(angle_wires) + len(phase_grad_wires) + i for i in range(p - 1)]
    )

    kwargs = {
        "angle_wires": angle_wires,
        "phase_grad_wires": phase_grad_wires,
        "work_wires": work_wires,
    }

    custom_decomp = make_rz_to_phase_gradient_decomp(**kwargs)
    gate_set = {"SemiAdder", "CNOT", "PauliX", "GlobalPhase"}

    # pylint: disable-next=protected-access
    @qp.transforms._tape_decompose(gate_set=gate_set, alt_decomps={qp.RZ: [custom_decomp]})
    @qp.qnode(qp.device("null.qubit"))
    def circuit():
        qp.RZ(phi, 0)
        return qp.state()

    tape = qp.workflow.construct_tape(circuit)()
    specs = qp.resource.resources_from_tape(tape).quantum_operations
    assert specs == _expected_rz_specs(phi, p)


@pytest.mark.catalyst
def test_precision_stats_hint_weighted_resources():
    """Test that the resources estimated from the hinted branches for a batch of rotations match
    the directly emitted operators for the individual rotations if ``precision_stats`` is
    computed from the angles."""
    pytest.importorskip("catalyst")
    bits = [[0, 0, 0, 0], [0, 0, 0, 0], [1, 0, 0, 0], [1, 0, 1, 1]]
    angles = phase_gradient_helpers.bits_to_angles(bits, 2 * np.pi)
    rule = make_rz_to_phase_gradient_decomp(
        [1, 2, 3, 4],
        [5, 6, 7, 8],
        [9, 10, 11],
        phase_gradient_precision_stats(angles, 4, qp.RZ),
    )

    @qp.qjit(capture=True)
    @qp.qnode(qp.device("null.qubit", wires=12))
    def circuit(angles):
        qp.for_loop(len(angles))(lambda i: rule(angles[i], wires=[0]))()
        return qp.expval(qp.Z(0))

    expected = Counter()
    for phi in angles:
        with qp.queuing.AnnotatedQueue() as q:
            rule(phi, wires=[0])
        # Level 0 retains each basis-change block rather than decomposing its operands.
        expected.update(op.name for op in q.queue)
    assert qp.analyze(circuit, level=0)(angles).resources.counts == expected
