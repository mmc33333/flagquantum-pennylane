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


import pennylane as qp


from pennylane.transforms.decompositions import make_crz_to_phase_gradient_decomp


def test_integration_multi_wire(seed):
    """
    Tests that the decomposition correctly realizes the phase gradient decomposition of CRZ as
    described in https://pennylane.ai/compilation/phase-gradient/c-control-rotations
    """

    prec = 3

    phi = (1 / 2 + 0 / 4 + 1 / 8) * 4 * np.pi
    wires = [0, 1]

    angle_wires = [100 + i for i in range(prec)]
    phase_grad_wires = [100 + len(angle_wires) + i for i in range(prec)]
    work_wires = [100 + len(angle_wires) + len(phase_grad_wires) + i for i in range(prec - 1)]

    all_wires = angle_wires + phase_grad_wires + work_wires + wires

    custom_decomp = make_crz_to_phase_gradient_decomp(angle_wires, phase_grad_wires, work_wires)

    @qp.transforms._tape_decompose(  # pylint: disable=protected-access
        gate_set={
            "StatePrep",
            "PhaseGradientStatePrep",
            "Adjoint(PhaseGradientStatePrep)",
            "CNOT",
            "PauliX",
            "SemiAdder",
        },
        fixed_decomps={qp.CRZ: custom_decomp},
    )
    @qp.qnode(qp.device("flagquantum.qubit", wires=all_wires))
    def circuit(phi, in_state):
        # Prepare input state
        qp.StatePrep(in_state, wires=wires)
        # Prepare phase gradient state
        qp.PhaseGradientStatePrep(wires=phase_grad_wires)
        qp.CRZ(phi, wires)
        # uncompute phase gradient state
        qp.adjoint(qp.PhaseGradientStatePrep(wires=phase_grad_wires))
        return qp.state()

    # random input state
    rng = np.random.default_rng(seed=seed)
    in_state = rng.random(2 ** len(wires))
    in_state /= np.linalg.norm(in_state)

    # returned output state
    out_state = circuit(phi, in_state)

    # expected output state
    zeros = np.eye(2 ** (prec * 3 - 1), 1)[:, 0]  # |000> on all the aux wires
    out_state_expected = qp.matrix(qp.CRZ(phi, wires)) @ in_state
    out_state_expected = np.kron(zeros, out_state_expected)

    assert np.allclose(out_state, out_state_expected)
