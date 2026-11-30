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
Unit tests for the SparseHamiltonian observable.
"""


import numpy as np
import pytest
from scipy.sparse import coo_matrix, csc_matrix, csr_matrix, lil_matrix


import pennylane as qp
from pennylane.exceptions import QuantumFunctionError


H_row = np.array([0, 1, 2, 3, 3, 4, 5, 6, 6, 7, 8, 9, 9, 10, 11, 12, 12, 13, 14, 15])
H_col = np.array([0, 1, 2, 3, 12, 4, 5, 6, 9, 7, 8, 6, 9, 10, 11, 3, 12, 13, 14, 15])
H_data = np.array(
    [
        0.72004228 + 0.0j,
        0.24819411 + 0.0j,
        0.24819411 + 0.0j,
        0.47493347 + 0.0j,
        0.18092703 + 0.0j,
        -0.5363422 + 0.0j,
        -0.52452263 + 0.0j,
        -0.34359561 + 0.0j,
        -0.18092703 + 0.0j,
        0.3668115 + 0.0j,
        -0.5363422 + 0.0j,
        -0.18092703 + 0.0j,
        -0.34359561 + 0.0j,
        -0.52452263 + 0.0j,
        0.3668115 + 0.0j,
        0.18092703 + 0.0j,
        -1.11700225 + 0.0j,
        -0.44058791 + 0.0j,
        -0.44058791 + 0.0j,
        0.93441396 + 0.0j,
    ]
)
H_hydrogen = csr_matrix((H_data, (H_row, H_col)), shape=(16, 16)).toarray()


class TestSparse:
    """Tests for sparse hamiltonian observable"""


    def test_sparse_diffmethod_error(self):
        """Test that an error is raised when the observable is SparseHamiltonian and the
        differentiation method is not parameter-shift."""
        dev = qp.device("flagquantum.qubit", wires=2)

        @qp.qnode(dev, diff_method="backprop")
        def circuit(param):
            qp.RX(param, wires=0)
            return qp.expval(qp.SparseHamiltonian(csr_matrix(np.eye(4)), [0, 1]))

        with pytest.raises(
            QuantumFunctionError, match="does not support backprop with requested circuit."
        ):
            qp.grad(circuit, argnums=0)(0.5)


    @pytest.mark.parametrize("qubits, hamiltonian, expected_output", [(4, H_hydrogen, -0.18092703)])
    def test_sparse_gradient(self, qubits, hamiltonian, expected_output, tol):
        """Tests that gradients are computed correctly for a SparseHamiltonian observable."""
        dev = qp.device("flagquantum.qubit", wires=qubits)

        hamiltonian = csr_matrix(hamiltonian)

        @qp.qnode(dev, diff_method="parameter-shift")
        def circuit(param):
            qp.PauliX(0)
            qp.PauliX(1)
            qp.DoubleExcitation(param, wires=[0, 1, 2, 3])
            return qp.expval(qp.SparseHamiltonian(hamiltonian, wires=range(qubits)))

        assert np.allclose(qp.grad(circuit, argnums=0)(0.0), expected_output, atol=tol, rtol=0)


    def test_sparse_no_all_wires_error(self, tol):
        """Tests that SparseHamiltonian can be used as expected when the operator wires don't cover
        all device wires."""
        dev = qp.device("flagquantum.qubit", wires=6)

        hamiltonian = qp.SparseHamiltonian(csr_matrix(H_hydrogen), wires=range(4))

        @qp.qnode(dev, diff_method="parameter-shift")
        def circuit():
            qp.PauliX(0)
            qp.PauliX(1)
            qp.PauliZ(1)
            return qp.expval(hamiltonian)

        expected_state = np.zeros((64, 1))
        expected_state[48, 0] = -1

        expected = (
            expected_state.conj().T @ qp.matrix(hamiltonian, wire_order=range(6)) @ expected_state
        )
        assert np.allclose(circuit(), expected, atol=tol, rtol=0)


    @pytest.mark.parametrize(
        "qubits, operations, hamiltonian, expected_output",
        [
            (1, [], np.array([[1.0, 0.0], [0.0, 1.0]]), 1.0),
            (
                2,
                [qp.PauliX(0), qp.PauliY(1)],
                np.array(
                    [
                        [1.0, 0.0, 0.0, 0.0],
                        [0.0, 1.0, 0.0, 0.0],
                        [0.0, 0.0, 1.0, 0.0],
                        [0.0, 0.0, 0.0, 1.0],
                    ]
                ),
                1.0,
            ),
            (
                4,
                [
                    qp.PauliX(0),
                    qp.PauliX(1),
                    qp.DoubleExcitation(0.22350048065138242, wires=[0, 1, 2, 3]),
                ],
                H_hydrogen,
                -1.1373060481,
            ),
            (
                4,
                [
                    qp.PauliX(0),
                    qp.PauliX(1),
                    qp.DoubleExcitation(
                        np.array([0.22350048065138242, 0.22350048065138242]),
                        wires=[0, 1, 2, 3],
                    ),
                ],
                H_hydrogen,
                [-1.1373060481, -1.1373060481],
            ),
        ],
    )
    def test_sparse_hamiltonian_expval(self, qubits, operations, hamiltonian, expected_output, tol):
        """Test that expectation values of sparse hamiltonians are properly calculated."""

        hamiltonian = csr_matrix(hamiltonian)

        dev = qp.device("flagquantum.qubit", wires=qubits)
        qs = qp.tape.QuantumScript(
            operations, [qp.expval(qp.SparseHamiltonian(hamiltonian, range(qubits)))]
        )
        expval = dev.execute(qs)

        assert np.allclose(expval, expected_output, atol=tol, rtol=0)


    def test_sparse_expval_error(self):
        """Test that a DeviceError is raised when the observable is SparseHamiltonian and finite
        shots is requested."""
        hamiltonian = csr_matrix(np.array([[1.0, 0.0], [0.0, 1.0]]))

        dev = qp.device("flagquantum.qubit", wires=1)
        qs = qp.tape.QuantumScript(
            measurements=[qp.expval(qp.SparseHamiltonian(hamiltonian, [0]))], shots=1
        )

        with pytest.raises(qp.operation.DiagGatesUndefinedError):
            dev.execute(qs)
