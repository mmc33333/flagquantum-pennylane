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
"""
Unit tests for the PhaseGradientStatePrep template.
"""


import numpy as np
import pytest


import pennylane as qp


from pennylane.templates.state_preparations.phase_gradient import (
    _phase_gradient_state_prep_clifford_t_decomposition,
    _phase_gradient_state_prep_ppr_decomposition,
)


def _expected_state(num_wires):
    dim = 2**num_wires
    return np.exp((-2j * np.pi / dim) * np.arange(dim)) / np.sqrt(dim)


RULES = [
    pytest.param(_phase_gradient_state_prep_ppr_decomposition, id="ppr"),
    pytest.param(_phase_gradient_state_prep_clifford_t_decomposition, id="clifford_t"),
]


GATE_SETS = {
    _phase_gradient_state_prep_ppr_decomposition: {"PPR_2", "PPR_4", "PPR_8", "GlobalPhase"},
    _phase_gradient_state_prep_clifford_t_decomposition: {
        "Hadamard",
        "S",
        "T",
        "PauliX",
        "PauliY",
        "PauliZ",
        "GlobalPhase",
    },
}


class TestDecomposition:
    """Tests that the template defines the correct decomposition."""


    @pytest.mark.parametrize("use_qjit", [False, pytest.param(True, marks=pytest.mark.catalyst)])
    @pytest.mark.parametrize("rule", RULES)
    @pytest.mark.parametrize("num_wires", [1, 2, 3, 4, 7, 14])
    def test_decomposition_prepares_state(self, rule, num_wires, use_qjit):
        """Test that executing the decomposition prepares the phase gradient state."""

        gate_set = GATE_SETS[rule]
        decompose_kwargs = {
            "gate_set": gate_set,
            "fixed_decomps": {qp.PhaseGradientStatePrep: rule},
        }

        @qp.qnode(qp.device("lightning.qubit", wires=num_wires))
        def circuit():
            qp.PhaseGradientStatePrep(wires=range(num_wires))
            return qp.state()

        if use_qjit:
            circuit = qp.transforms.to_ppr(qp.decompose(circuit, **decompose_kwargs))
            circuit = qp.qjit(circuit, capture=True)

        else:
            # pylint: disable-next=protected-access
            circuit = qp.transforms._tape_decompose(circuit, **decompose_kwargs)
            tape = qp.workflow.construct_tape(circuit)()
            assert all(op.name in gate_set for op in tape.operations)
        assert np.allclose(circuit(), _expected_state(num_wires), atol=1e-12, rtol=0)
