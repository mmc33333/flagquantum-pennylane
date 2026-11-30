# Copyright 2018-2021 Xanadu Quantum Technologies Inc.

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
Unit tests for the get_unitary_matrix transform
"""


from functools import partial, reduce
from warnings import catch_warnings


import pytest


from gate_data import CNOT, H, I


from gate_data import Roty as RY
from gate_data import S, X, Y, Z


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


I_CNOT = np.kron(I, CNOT)
S_H = np.kron(S, H)


X_S_H = np.kron(X, S_H)


one_qubit_one_parameter = [qp.RX, qp.RY, qp.RZ, qp.PhaseShift]


class TestSingleOperation:



    @pytest.mark.parametrize("op_class", one_qubit_no_parameter)
    def test_non_parametric_gates_qnode(self, op_class):
        """Verify that the matrices of non-parametric one qubit gates is correct
        when provided as a QNode"""
        dev = qp.device("flagquantum.qubit", wires=1)
        qnode = qp.QNode(lambda: op_class(wires=0) and qp.probs(wires=0), dev)
        res = qp.matrix(qnode)()
        expected = op_class(wires=0).matrix()
        assert np.allclose(res, expected)


    @pytest.mark.parametrize("op_class", one_qubit_one_parameter)
    def test_parametric_gates_qnode(self, op_class):
        """Verify that the matrices of non-parametric one qubit gates is correct
        when provided as a QNode"""
        dev = qp.device("flagquantum.qubit", wires=1)
        qnode = qp.QNode(lambda x: op_class(x, wires=0) and qp.probs(wires=0), dev)
        res = qp.matrix(qnode)(0.54)
        expected = op_class(0.54, wires=0).matrix()
        assert np.allclose(res, expected)


    def test_empty_decomposition(self):
        """Test the matrix of a single operation that has an empty list as decomposition."""

        dev = qp.device("flagquantum.qubit", wires=2)

        @qp.qnode(dev)
        def node():
            qp.Snapshot("tag")
            return qp.expval(qp.Z(0))

        mats = [
            qp.matrix(qp.Snapshot(), wire_order=[0, 1]),  # op without wires
            qp.matrix(qp.Barrier(1), wire_order=[0, 1]),  # op with wires w/ wire_order
            qp.matrix(qp.Barrier([0, 1])),  # op with wires w/o wire_order
            qp.matrix((lambda *_: qp.Barrier(1) and None), wire_order=[0, 1])(),  # qfunc
            qp.matrix(node)(),  # qnode
        ]
        assert all(np.allclose(mat, np.eye(4)) for mat in mats)


class TestMultipleOperations:



    def test_multiple_operations_qnode(self):
        """Check the total matrix for a QNode containing multiple gates"""
        dev = qp.device("flagquantum.qubit", wires=["a", "b", "c"])

        @qp.qnode(dev)
        def testcircuit():
            qp.PauliX(wires="a")
            qp.adjoint(qp.S)(wires="b")
            qp.Hadamard(wires="c")
            qp.CNOT(wires=["b", "c"])
            return qp.expval(qp.PauliZ("a"))

        matrix = qp.matrix(testcircuit)()
        expected_matrix = I_CNOT @ (X_S_H.conj().T)
        assert np.allclose(matrix, expected_matrix)


class TestCustomWireOrdering:


    def test_qnode_wireorder(self):
        """Test changing the wire order when using a QNode"""
        dev = qp.device("flagquantum.qubit", wires=[1, 0, 2, 3])

        @qp.matrix
        @qp.qnode(dev)
        def testcircuit1(x):
            qp.PauliX(wires=0)
            qp.RY(x, wires=1)
            qp.PauliZ(wires=2)
            return qp.expval(qp.PauliZ(0))

        x = 0.5

        # default wire ordering will come from the device
        expected_matrix = np.kron(RY(x), np.kron(X, np.kron(Z, I)))
        assert np.allclose(testcircuit1(x), expected_matrix)

        @partial(qp.matrix, wire_order=[1, 0, 2])
        @qp.qnode(dev)
        def testcircuit2(x):
            qp.PauliX(wires=0)
            qp.RY(x, wires=1)
            qp.PauliZ(wires=2)
            return qp.expval(qp.PauliZ(0))

        expected_matrix = np.kron(RY(x), np.kron(X, Z))
        assert np.allclose(testcircuit2(x), expected_matrix)


class TestInterfaces:

    @pytest.mark.torch
    def test_torch(self):
        """Test with torch interface"""

        import torch

        dev = qp.device("flagquantum.qubit", wires=3)

        @qp.matrix
        @qp.qnode(dev)
        def circuit(theta):
            qp.RZ(theta[0], wires=0)
            qp.RZ(theta[1], wires=1)
            qp.CRY(theta[2], wires=[1, 2])
            return qp.expval(qp.PauliZ(1))

        # input torch parameters
        theta = torch.tensor([0.1, 0.2, 0.3])
        matrix = circuit(theta)

        # expected matrix
        matrix1 = np.kron(
            qp.RZ(theta[0], wires=0).matrix(),
            np.kron(qp.RZ(theta[1], wires=1).matrix(), I),
        )
        matrix2 = np.kron(I, qp.CRY(theta[2], wires=[1, 2]).matrix())
        expected_matrix = matrix2 @ matrix1

        assert np.allclose(matrix, expected_matrix)


class TestWireOrderErrors:
    """Test that wire_order=None raises an error in qp.matrix transform."""


    def test_error_qnode(self):
        """Test that an error is raised when calling qp.matrix without wire_order on a QNode."""

        @qp.qnode(qp.device("flagquantum.qubit"))  # devices does not provide wire_order
        def circuit():
            qp.PauliX(0)
            return qp.state()

        with pytest.raises(ValueError, match=r"wire_order is required"):
            _ = qp.matrix(circuit)


    def test_no_error_cases(self):
        """Test that an error is not raised when calling qp.matrix on an operator, a
        single-wire tape, or a QNode with a device that provides wires."""

        @qp.qnode(qp.device("flagquantum.qubit", wires=2))  # device provides wire_order
        def circuit():
            qp.PauliX(0)
            return qp.state()

        with catch_warnings(record=True) as record:
            qp.matrix(qp.PauliX(0))
            qp.matrix(qp.tape.QuantumScript([qp.PauliX(1)]))
            qp.matrix(circuit)

        assert len(record) == 0
