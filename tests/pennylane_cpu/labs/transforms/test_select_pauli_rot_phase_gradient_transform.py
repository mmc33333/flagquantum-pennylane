# Copyright 2025 Xanadu Quantum Technologies Inc.

# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at

#     http://www.apache.org/licenses/LICENSE-2.0

# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Tests for the transform ``qp.transform.select_pauli_rot_phase_gradient``"""


from functools import partial


import numpy as np
import pytest


import pennylane as qp
from pennylane.labs.transforms.select_pauli_rot_phase_gradient import (
    _select_pauli_rot_phase_gradient,
    select_pauli_rot_phase_gradient,
)


@pytest.mark.parametrize(
    "phis",
    [
        [
            (1 + 1 / 2 + 1 / 4 + 1 / 8) * 2 * np.pi,
            (8 - 1 / 2 + 1 / 4 + 0 / 8) * 2 * np.pi,
            (1 + 1 / 2 + 0 / 4 + 1 / 8) * 2 * np.pi,
            (-0 / 2 + 1 / 4 + 1 / 8) * 2 * np.pi,
        ],
        [
            (2 + 1 / 2 + 1 / 4 + 1 / 8) * 2 * np.pi,
            (4 - 8 - 1 / 2 + 1 / 4 + 0 / 8) * 2 * np.pi,
            (1 + 1 / 2 + 1 / 4 + 1 / 8) * 2 * np.pi,
            (-1 - 0 / 2 + 1 / 4 + 1 / 8) * 2 * np.pi,
        ],
        [
            (12 + 1 / 2 + 1 / 4 + 0 / 8) * 2 * np.pi,
            (-8 - 1 / 2 + 0 / 4 + 0 / 8) * 2 * np.pi,
            (1 + 1 / 2 + 0 / 4 + 1 / 8) * 2 * np.pi,
            (-1 - 1 / 2 + 1 / 4 + 1 / 8) * 2 * np.pi,
        ],
    ],
)
@pytest.mark.parametrize("rot_axis", ["Z", "X", "Y"])
def test_correctness_select_pauli_rot_phase_gradient(phis, rot_axis):
    """Test that decomposition produce the correct solution"""

    precision = 4
    wire = "targ"
    angle_wires = [f"ang_{i}" for i in range(precision)]
    phase_grad_wires = [f"phg_{i}" for i in range(precision)]
    work_wires = [f"work_{i}" for i in range(precision - 1)]

    @partial(
        select_pauli_rot_phase_gradient,
        angle_wires=angle_wires,
        phase_grad_wires=phase_grad_wires,
        work_wires=work_wires,
    )
    @qp.qnode(qp.device("flagquantum.qubit"))
    def select_pauli_rot_circ(phis, control_wires, target_wire):
        qp.PhaseGradientStatePrep(phase_grad_wires)  # prepare phase gradient state

        for wire in control_wires:
            qp.Hadamard(wire)

        qp.SelectPauliRot(phis, control_wires, target_wire, rot_axis=rot_axis)

        if rot_axis == "Y":
            qp.adjoint(qp.S)(target_wire)

        if rot_axis in ["X", "Y"]:
            qp.Hadamard(target_wire)

        qp.Select([qp.RZ(-phi, target_wire) for phi in phis], control=control_wires)

        if rot_axis in ["X", "Y"]:
            qp.Hadamard(target_wire)

        if rot_axis == "Y":
            qp.S(target_wire)

        for wire in control_wires:
            qp.Hadamard(wire)

        return qp.probs([target_wire] + control_wires + angle_wires)

    expected_probs = select_pauli_rot_circ(phis, control_wires=[0, 1], target_wire=wire)
    assert np.allclose(expected_probs[0], 1)
