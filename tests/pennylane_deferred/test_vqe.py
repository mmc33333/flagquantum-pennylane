# Copyright 2018-2020 Xanadu Quantum Technologies Inc.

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
Unit tests for the :mod:`pennylane.vqe` submodule.
"""


import pytest


import pennylane as qp


class TestNewVQE:
    """Test the new VQE syntax of passing the Hamiltonian as an observable."""


    @pytest.mark.catalyst
    def test_specs(self):
        """Test that the specs of a VQE circuit can be computed"""
        dev = qp.device("lightning.qubit", wires=2)
        H = qp.Hamiltonian([0.1, 0.2], [qp.PauliZ(0), qp.PauliZ(0) @ qp.PauliX(1)])

        @qp.qjit
        @qp.qnode(dev)
        def circuit():
            qp.Hadamard(wires=0)
            qp.CNOT(wires=[0, 1])
            return qp.expval(H)

        res = qp.specs(circuit, level="user")()

        assert res["resources"] == qp.resource.SpecsResources(
            num_wires=2,
            counts={"Hadamard": 1, "CNOT": 1},
            measurement_processes={"expval(Hamiltonian(num_terms=2))": 1},
            circuit_depth=None,
        )
