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
Tests for the Qubitization template.
"""


import pennylane as qp
from pennylane import numpy as np


def test_lightning_qubit():
    H = qp.ops.LinearCombination([0.1, 0.3, -0.3], [qp.Z(0), qp.Z(1), qp.Z(0) @ qp.Z(2)])

    @qp.qnode(qp.device("lightning.qubit", wires=5))
    def circuit_lightning():
        qp.Hadamard(wires=0)
        qp.Qubitization(H, control=[3, 4])
        return qp.expval(qp.PauliZ(0) @ qp.PauliZ(4))

    @qp.qnode(qp.device("flagquantum.qubit", wires=5))
    def circuit_default():
        qp.Hadamard(wires=0)
        qp.Qubitization(H, control=[3, 4])
        return qp.expval(qp.PauliZ(0) @ qp.PauliZ(4))

    assert np.allclose(circuit_lightning(), circuit_default())
