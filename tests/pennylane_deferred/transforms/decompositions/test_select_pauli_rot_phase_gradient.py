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

"""Tests for the decomposition rule qp.transforms.decompositions.make_selectpaulirot_to_phase_gradient_decomp"""


import numpy as np


import pytest


import pennylane as qp


from pennylane.transforms.decompositions import (
    make_selectpaulirot_to_phase_gradient_decomp,
)


@pytest.mark.parametrize("prec", [2, 3, 5])
@pytest.mark.parametrize("num_controls", [1, 2])
def test_as_fixed_decomps(prec, num_controls):
    """Test that the decomposition rule from make_selectpaulirot_to_phase_gradient_decomp works as expected
    as a fixed decomposition and yields the correct resources"""
    angles = (
        np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 0]])
        @ np.array([1 / 2, 1 / 4, 1 / 8])
        * 4
        * np.pi
    )[: 2**num_controls]

    # If precision is very low, the number of control wires of the multiplexer dictate the
    # required number of work wires.
    num_work_wires = max(prec, num_controls + 1) - 1

    angle_wires = qp.wires.Wires([100 + i for i in range(prec)])
    phase_grad_wires = qp.wires.Wires([100 + len(angle_wires) + i for i in range(prec)])
    work_wires = qp.wires.Wires(
        [100 + len(angle_wires) + len(phase_grad_wires) + i for i in range(num_work_wires)]
    )

    custom_decomp = make_selectpaulirot_to_phase_gradient_decomp(
        angle_wires, phase_grad_wires, work_wires
    )

    @qp.transforms._tape_decompose(  # pylint: disable=protected-access
        gate_set={
            "QROM",
            "SemiAdder",
            "CNOT",
            "X",
            "Adjoint(X)",
            "GlobalPhase",
        },
        fixed_decomps={qp.SelectPauliRot: custom_decomp},
    )
    @qp.qnode(qp.device("null.qubit"))
    def circuit(angles):
        qp.SelectPauliRot(angles, control_wires=range(num_controls), target_wire=num_controls)
        return qp.state()

    tape = qp.workflow.construct_tape(circuit)(angles)
    specs = qp.resource.resources_from_tape(tape).quantum_operations
    expected_specs = {
        "QROM": 2,
        "CNOT": 2 * prec,
        "PauliX": 2 * prec,
        "SemiAdder": 1,
    }
    assert expected_specs == specs
