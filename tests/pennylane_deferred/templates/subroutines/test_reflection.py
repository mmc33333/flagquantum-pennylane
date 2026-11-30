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
Tests for the Reflection Operator template
"""


import numpy as np


import pennylane as qp


@qp.prod
def hadamards(wires):
    for wire in wires:
        qp.Hadamard(wires=wire)


class TestIntegration:
    """Tests that the Reflection is executable and differentiable in a QNode context"""


    @staticmethod
    def circuit(alpha):
        """Test circuit"""
        qp.RY(1.2, wires=0)
        qp.RY(-1.4, wires=1)
        qp.RX(-2, wires=0)
        qp.CRX(1, wires=[0, 1])
        qp.Reflection(hadamards(range(3)), alpha)
        return qp.probs(wires=range(3))


    x = np.array(0.25)


    exp_result = np.array(
        [
            2.48209280e-01,
            2.79302360e-05,
            1.76417324e-01,
            2.79302360e-05,
            3.18107276e-01,
            2.79302360e-05,
            2.57154398e-01,
            2.79302360e-05,
        ]
    )


    def test_lightning_qubit(self):
        """Test that the QNode executes with the Lightning Qubit simulator."""
        dev = qp.device("lightning.qubit", wires=3)
        qnode = qp.QNode(self.circuit, dev)

        res = qnode(self.x)
        assert res.shape == (8,)
        assert np.allclose(res, self.exp_result, atol=0.002)
