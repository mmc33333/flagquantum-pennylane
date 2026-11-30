# Copyright 2018-2024 Xanadu Quantum Technologies Inc.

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
Unit tests for the FABLE template.
"""


import numpy as np
import pytest


import pennylane as qp


class TestFable:
    """Tests for the FABLE template."""


    @pytest.fixture
    def input_matrix(self):
        """Common input matrix used in multiple tests."""
        return np.array(
            [
                [-0.51192128, -0.51192128, 0.6237114, 0.6237114],
                [0.97041007, 0.97041007, 0.99999329, 0.99999329],
                [0.82429855, 0.82429855, 0.98175843, 0.98175843],
                [0.99675093, 0.99675093, 0.83514837, 0.83514837],
            ]
        )


    def test_default_lightning_devices(self, input_matrix):
        """Test that FABLE executes with the default.qubit and lightning.qubit simulators."""
        dev = qp.device("flagquantum.qubit")

        @qp.qnode(dev)
        def circuit():
            qp.FABLE(input_matrix, wires=range(5), tol=0.01)
            return qp.state()

        dev2 = qp.device("lightning.qubit", wires=range(5))

        @qp.qnode(dev2)
        def circuit_lightning():
            qp.FABLE(input_matrix, wires=range(5), tol=0.01)
            return qp.state()

        expected = (
            len(input_matrix)
            * qp.matrix(circuit, wire_order=range(5))().real[
                0 : len(input_matrix), 0 : len(input_matrix)
            ]
        )

        lightning = (
            len(input_matrix)
            * qp.matrix(circuit_lightning, wire_order=range(5))().real[
                0 : len(input_matrix), 0 : len(input_matrix)
            ]
        )
        assert np.allclose(lightning, expected)
