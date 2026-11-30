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

"""Tests for ``qp.transforms.decompositions.make_crz_to_phase_gradient_decomp``"""


import numpy as np


import pytest


import pennylane as qp


from pennylane.transforms.decompositions import make_crz_to_phase_gradient_decomp


def _num_set_bits(phi, p):
    """Number of set bits in the ``p``-bit binary representation of ``phi`` (in units of 4*pi)."""
    bits = [int(b) for b in qp.math.binary_decimals(phi, p, unit=4 * np.pi)]
    return sum(bits)


def _expected_crz_specs(phi, p):
    """Expected specs for a single ``CRZ``.

    The compute/uncompute fanout loads the angle bits onto the angle wires with a controlled
    ``MultiX`` (one single-control ``CNOT`` per *set* bit, so ``2 * num_set_bits`` across both
    passes, since it's always controlled on |1>) and flips all ``p`` phase-gradient wires with a
    single controlled ``MultiX`` controlled on |0> (``p`` ``CNOT``\\ s plus one ``PauliX`` flip of
    that control wire, independent of the angle, per pass)."""
    n = _num_set_bits(phi, p)
    return {"SemiAdder": 1, "CNOT": 2 * p + 2 * n, "PauliX": 4}


@pytest.mark.parametrize("phi", [0.5, 0.3, 1 / 2 + 1 / 4 + 1 / 8, 1.0])
@pytest.mark.parametrize("p", [2, 3, 4])
def test_as_fixed_decomps(phi, p):
    """Test that the decomposition rule from ``make_crz_to_phase_gradient_decomp`` works as
    expected as a fixed decomposition and yields the correct resources"""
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

    custom_decomp = make_crz_to_phase_gradient_decomp(**kwargs)
    gate_set = {"SemiAdder", "CNOT", "PauliX"}

    # pylint: disable-next=protected-access
    @qp.transforms._tape_decompose(gate_set=gate_set, fixed_decomps={qp.CRZ: custom_decomp})
    @qp.qnode(qp.device("null.qubit"))
    def circuit():
        qp.CRZ(phi, [0, 1])
        return qp.state()

    tape = qp.workflow.construct_tape(circuit)()
    specs = qp.resource.resources_from_tape(tape).quantum_operations
    assert specs == _expected_crz_specs(phi, p)


@pytest.mark.parametrize("phi", [0.5, 0.3, 1 / 2 + 1 / 4 + 1 / 8, 1.0])
@pytest.mark.parametrize("p", [2, 3, 4])
def test_as_alt_decomps(phi, p):
    """Test that the decomposition rule from ``make_crz_to_phase_gradient_decomp`` works as
    expected as an alternative decomposition and yields the correct resources"""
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

    custom_decomp = make_crz_to_phase_gradient_decomp(**kwargs)
    gate_set = {"SemiAdder", "CNOT", "PauliX"}

    # pylint: disable-next=protected-access
    @qp.transforms._tape_decompose(gate_set=gate_set, alt_decomps={qp.CRZ: [custom_decomp]})
    @qp.qnode(qp.device("null.qubit"))
    def circuit():
        qp.CRZ(phi, [0, 1])
        return qp.state()

    tape = qp.workflow.construct_tape(circuit)()
    specs = qp.resource.resources_from_tape(tape).quantum_operations
    assert specs == _expected_crz_specs(phi, p)
