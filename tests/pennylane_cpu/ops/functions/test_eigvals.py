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
"""
Unit tests for the eigvals transform
"""


import pytest


from gate_data import CNOT, H, I, S, X, Y, Z


import pennylane as qp
from pennylane import numpy as np


one_qubit_no_parameter = [
    qp.PauliX,
    qp.PauliY,
    qp.PauliZ,
    qp.Hadamard,
    qp.S,
    qp.T,
    qp.SX,
]


one_qubit_one_parameter = [qp.RX, qp.RY, qp.RZ, qp.PhaseShift]


class TestSingleOperation:


    @pytest.mark.parametrize("op_class", one_qubit_no_parameter)
    def test_non_parametric_gates_qnode(self, op_class):
        """Verify that the eigenvalues of non-parametric one qubit gates is correct
        when provided as a QNode"""
        dev = qp.device("flagquantum.qubit", wires=1)
        qnode = qp.QNode(lambda: op_class(wires=0) and qp.probs(wires=0), dev)
        res = qp.eigvals(qnode)()
        expected = op_class(wires=0).eigvals()
        assert np.allclose(res, expected)


    @pytest.mark.parametrize("op_class", one_qubit_one_parameter)
    def test_parametric_gates_qnode(self, op_class):
        """Verify that the eigenvalues of non-parametric one qubit gates is correct
        when provided as a QNode"""
        dev = qp.device("flagquantum.qubit", wires=1)
        qnode = qp.QNode(lambda x: op_class(x, wires=0) and qp.probs(wires=0), dev)
        res = qp.eigvals(qnode)(0.54)
        expected = op_class(0.54, wires=0).eigvals()
        assert np.allclose(res, expected)


class TestMultipleOperations:


    def test_multiple_operations_qnode(self):
        """Check the eigenvalues for a QNode containing multiple gates"""
        dev = qp.device("flagquantum.qubit", wires=["a", "b", "c"])

        @qp.qnode(dev)
        def testcircuit():
            qp.PauliX(wires="a")
            qp.adjoint(qp.S)(wires="b")
            qp.Hadamard(wires="c")
            qp.CNOT(wires=["b", "c"])
            return qp.expval(qp.PauliZ("a"))

        with pytest.warns(UserWarning, match="the eigenvalues will be computed numerically"):
            res = qp.eigvals(testcircuit)()

        expected = np.linalg.eigvals(np.kron(I, CNOT) @ np.kron(X, np.kron(np.linalg.inv(S), H)))
        assert np.allclose(res, expected)
