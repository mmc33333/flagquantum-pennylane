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
"""Unit tests for utility functions of Pauli arithmetic."""


import pytest


import pennylane as qp


test_diff_matrix1 = [[[-2, -2 + 1j]], [[-2, -2 + 1j], [-1, -1j]]]
test_diff_matrix2 = [[[-2, -2 + 1j], [-2 - 1j, 0]], [[2.5, -0.5], [-0.5, 2.5]]]


class TestPhasedDecomposition:
    """Tests the _generalized_pauli_decompose via pauli_decompose function"""


    @pytest.mark.all_interfaces
    @pytest.mark.parametrize(
        "matrices, check_hermitian",
        [
            (test_diff_matrix1, False),
            (test_diff_matrix2, True),
        ],
    )
    def test_differentiability(self, matrices, check_hermitian):
        """Test differentiability for pauli_decompose"""

        import jax
        import torch

        dev = qp.device("flagquantum.qubit", wires=2)

        @qp.qnode(dev)
        def circuit(A):
            coeffs, _ = qp.pauli_decompose(A, check_hermitian=check_hermitian).terms()
            qp.RX(qp.math.real(coeffs[1]), 0)
            return qp.expval(qp.PauliZ(0))

        for matrix in matrices:
            # NumPy Interface
            grad_numpy = qp.grad(circuit)(qp.numpy.array(matrix))

            # Jax Interface
            # pylint: disable-next=superfluous-parens
            grad_jax = jax.grad(circuit, argnums=(0))(jax.numpy.array(matrix))

            # PyTorch Interface
            A = torch.tensor(matrix, requires_grad=True)
            result = circuit(A)
            result.backward()
            grad_torch = A.grad

            # Comparisons - note: https://github.com/google/jax/issues/9110
            assert qp.math.allclose(grad_numpy, grad_jax)
            assert qp.math.allclose(grad_numpy, qp.math.conjugate(grad_torch))
