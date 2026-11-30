# Copyright 2018-2022 Xanadu Quantum Technologies Inc.

# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at

#     http://www.apache.org/licenses/LICENSE-2.0

# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Tests for the SPSA optimizer"""


import pytest


import pennylane as qp
from pennylane import numpy as np


class TestSPSAOptimizer:
    """Test the SPSA optimizer."""


    @pytest.mark.slow
    def test_lightning_device(self):
        """Test SPSAOptimizer implementation with lightning.qubit device."""
        coeffs = [0.2, -0.543, 0.4514]
        obs = [
            qp.PauliX(0) @ qp.PauliZ(1),
            qp.PauliZ(0) @ qp.Hadamard(2),
            qp.PauliX(3) @ qp.PauliZ(1),
        ]
        H = qp.Hamiltonian(coeffs, obs)
        num_qubits = 4
        dev = qp.device("lightning.qubit", wires=num_qubits)

        @qp.qnode(dev)
        def cost_fun(params, num_qubits=1):
            qp.BasisState([1, 1, 0, 0], wires=range(num_qubits))

            assert num_qubits == 4

            for i in range(num_qubits):
                qp.Rot(*params[i], wires=0)
                qp.CNOT(wires=[2, 3])
                qp.CNOT(wires=[2, 0])
                qp.CNOT(wires=[3, 1])
            return qp.expval(H)

        init_params = np.random.normal(0, np.pi, (num_qubits, 3), requires_grad=True)
        params = init_params

        init_energy = cost_fun(init_params, num_qubits)

        max_iterations = 100
        opt = qp.SPSAOptimizer(maxiter=max_iterations)
        for _ in range(max_iterations):
            params, energy = opt.step_and_cost(cost_fun, params, num_qubits=num_qubits)

        assert np.all(params != init_params)
        assert energy < init_energy
