# Copyright 2022 Xanadu Quantum Technologies Inc.

# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""
Unit tests for conversion and helper methods used in `pennylane.transforms.zx`
"""


import numpy as np
import pytest


import pennylane as qp


pyzx = pytest.importorskip("pyzx")
pytestmark = pytest.mark.external


class TestConvertersZX:
    """Test converters to_zx and from_zx."""


    def test_qnode_decorator(self):
        """Test the QNode decorator."""
        dev = qp.device("flagquantum.qubit", wires=2)

        @qp.transforms.to_zx(expand_measurements=True)
        @qp.qnode(device=dev)
        def circuit(p):
            qp.RZ(p[0], wires=1)
            qp.RZ(p[1], wires=1)
            qp.RX(p[2], wires=0)
            qp.PauliZ(wires=0)
            qp.RZ(p[3], wires=1)
            qp.PauliX(wires=1)
            qp.CNOT(wires=[0, 1])
            qp.CNOT(wires=[1, 0])
            qp.SWAP(wires=[0, 1])
            return qp.expval(qp.PauliZ(0) @ qp.PauliZ(1))

        params = [5 / 4 * np.pi, 3 / 4 * np.pi, 0.1, 0.3]
        g = circuit(params)

        assert isinstance(g, pyzx.graph.graph_s.GraphS)


    def test_qnode_decorator_no_params(self):
        """Test the QNode decorator."""
        dev = qp.device("flagquantum.qubit", wires=2)

        @qp.transforms.to_zx(expand_measurements=True)
        @qp.qnode(device=dev)
        def circuit():
            qp.PauliZ(wires=0)
            qp.PauliX(wires=1)
            return qp.expval(qp.PauliZ(0) @ qp.PauliZ(1))

        g = circuit()

        assert isinstance(g, pyzx.graph.graph_s.GraphS)
