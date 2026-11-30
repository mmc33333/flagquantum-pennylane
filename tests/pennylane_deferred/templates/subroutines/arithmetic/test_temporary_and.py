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
"""
Tests for the TemporaryAND template.
"""


import numpy as np
import pytest


import pennylane as qp


from pennylane.templates.subroutines.arithmetic.temporary_and import (
    _adjoint_temporary_and,
    _adjoint_temporary_and_ppm,
    _adjoint_temporary_and_to_toffoli,
)


class TestTemporaryAND:
    """Tests specific to the TemporaryAND operation"""


    @pytest.mark.catalyst
    @pytest.mark.parametrize("control_values", [(0, 0), (0, 1), (1, 0), (1, 1)])
    def test_adjoint_temporary_and_ppm_decomposition(self, control_values, seed):
        """Validate the PPM-based decomposition of Adjoint(TemporaryAND)."""
        sys_wires = [0, 1, 2]
        dev = qp.device("lightning.qubit", wires=sys_wires, seed=seed)

        gate_set = {"Toffoli", "CNOT", "RX", "RY", "RZ", "PauliMeasure", "X", "CZ", "GlobalPhase"}

        @qp.qjit(capture=True)
        @qp.decompose(gate_set=gate_set)
        @qp.qnode(dev, shots=100, mcm_method="one-shot")
        def circuit(state):
            # Prepare control state
            qp.StatePrep(state, wires=sys_wires[:2])
            op = qp.TemporaryAND(wires=sys_wires, control_values=control_values)
            _adjoint_temporary_and_ppm(op)
            qp.adjoint(qp.MottonenStatePreparation.compute_decomposition)(
                state, wires=sys_wires[:2]
            )
            return qp.probs(wires=sys_wires)

        rng = np.random.default_rng(seed)
        state = rng.random(4) + 1j * rng.random(4)
        state /= np.linalg.norm(state)
        probs = circuit(state)
        assert qp.math.allclose(probs, np.eye(1, 8))


    @pytest.mark.catalyst
    @pytest.mark.parametrize("cvals", [(0, 0), (0, 1), (1, 1), (True, False)])
    def test_jax_qjit_control_values(self, cvals):
        """Tests that TemporaryAND works with jax and jit"""

        dev = qp.device("lightning.qubit")

        @qp.qnode(dev)
        def circuit(values):
            qp.Hadamard(0)
            qp.Hadamard(1)
            qp.TemporaryAND(wires=[0, 1, 2], control_values=values)
            return qp.probs([0, 1, 2])

        exp_probs = qp.math.array([1, 0, 1, 0, 1, 0, 1, 0]) / 4
        flip = 2 * int(cvals[0]) + int(cvals[1])
        exp_probs[2 * flip : 2 * flip + 2] = [0, 0.25]
        qjit_circuit = qp.qjit(circuit, capture=False)
        values = qp.math.array(cvals, like="jax")
        out = circuit(values)
        qjit_out = qjit_circuit(values)
        assert qp.math.allclose(out, exp_probs)
        assert qp.math.allclose(out, qjit_out)
