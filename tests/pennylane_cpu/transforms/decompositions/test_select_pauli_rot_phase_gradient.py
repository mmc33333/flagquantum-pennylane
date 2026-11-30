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


import warnings


import numpy as np


import pytest


import pennylane as qp


from pennylane.transforms.decompositions import (
    make_selectpaulirot_to_phase_gradient_decomp,
)


@pytest.mark.parametrize("rot_axis", ["X", "Y", "Z"])
def test_integration_multi_wire(rot_axis, seed):
    """Numerically verify the decomposition reproduces SelectPauliRot's
    action on the system wires.

    Mirrors ``test_integration_multi_wire`` in test_rz_phase_gradient.py.
    """
    prec = 3
    num_controls = 2
    angles = np.array([0.5, 1.5, 2.0, 2.5]) * np.pi  # 2**num_controls entries

    ctrl_wires = list(range(num_controls))
    target_wire = num_controls
    sys_wires = ctrl_wires + [target_wire]

    angle_wires = qp.wires.Wires([100 + i for i in range(prec)])
    phase_grad_wires = qp.wires.Wires([100 + len(angle_wires) + i for i in range(prec)])
    num_work = max(prec, num_controls + 1) - 1
    work_wires = qp.wires.Wires(
        [100 + len(angle_wires) + len(phase_grad_wires) + i for i in range(num_work)]
    )

    all_wires = angle_wires + phase_grad_wires + work_wires + qp.wires.Wires(sys_wires)

    custom_decomp = make_selectpaulirot_to_phase_gradient_decomp(
        angle_wires, phase_grad_wires, work_wires
    )

    gs = {
        "QROM",
        "SemiAdder",
        "CNOT",
        "PauliX",
        "GlobalPhase",
        "PhaseGradientStatePrep",
        "Adjoint(PhaseGradientStatePrep)",
        "StatePrep",
    }

    # Depending on the rot_axis, additional operators
    # are expected in the decomposition
    if rot_axis == "Y":
        gs |= {
            "S",
            "Adjoint(S)",
        }
    if rot_axis in ("X", "Y"):
        gs |= {"Hadamard"}

    # pylint: disable-next=protected-access
    @qp.transforms._tape_decompose(
        gate_set=gs,
        fixed_decomps={qp.SelectPauliRot: custom_decomp},
    )
    @qp.qnode(qp.device("flagquantum.qubit", wires=all_wires))
    def circuit(in_state):
        # input state
        qp.StatePrep(in_state, wires=sys_wires)
        # phase gradient state
        qp.PhaseGradientStatePrep(wires=phase_grad_wires)
        qp.SelectPauliRot(
            angles, control_wires=ctrl_wires, target_wire=target_wire, rot_axis=rot_axis
        )
        # uncompute phase gradient state
        qp.adjoint(qp.PhaseGradientStatePrep(wires=phase_grad_wires))
        return qp.state()

    # random input state
    rng = np.random.default_rng(seed)
    in_state = rng.random(2 ** len(sys_wires)) + 1j * rng.random(2 ** len(sys_wires))
    in_state /= np.linalg.norm(in_state)

    # returned output state

    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        out_state = circuit(in_state)

    # Assert no warnings are raised from the decomposition
    assert len(record) == 0

    # expected: SelectPauliRot is applied on the system wires
    out_state_expected = (
        qp.matrix(
            qp.SelectPauliRot(
                angles, control_wires=ctrl_wires, target_wire=target_wire, rot_axis=rot_axis
            ),
            wire_order=sys_wires,
        )
        @ in_state
    )
    n_aux = len(angle_wires) + len(phase_grad_wires) + len(work_wires)
    # and aux registers back in |0...0>
    zeros = np.eye(2**n_aux, 1)[:, 0]  # |0...0> on all aux wires
    expected = np.kron(zeros, out_state_expected)

    assert np.allclose(out_state, expected), f"decomposition wrong for rot_axis={rot_axis}"
