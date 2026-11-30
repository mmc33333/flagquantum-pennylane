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
Unit tests for the qubit matrix-based operations.
"""


import numpy as np
import pytest
from gate_data import H, I, S, T, X, Z
from scipy.sparse import coo_matrix, csc_matrix, csr_matrix, lil_matrix


import pennylane as qp
from pennylane import numpy as pnp


class TestQubitUnitary:
    """Tests for the QubitUnitary class."""


    @pytest.mark.jax
    def test_qubit_unitary_jax_jit_decomposition(self):
        """Tests that QubitUnitary works with jitting when decomposing the operator."""

        import jax
        from jax import numpy as jnp

        matrix = jnp.array(qp.matrix(qp.QFT(wires=[0, 1, 2])))

        dev = qp.device("flagquantum.qubit", wires=3)

        @qp.qnode(dev)
        def circuit(matrix):
            qp.QubitUnitary(matrix, wires=[0, 1, 2]).decomposition()
            return qp.state()

        state_expected = circuit(matrix)
        state_jit = jax.jit(circuit)(matrix)

        assert qp.math.allclose(state_expected, state_jit)


    def test_operations_correctly_queued(self):
        """Tests that the operators in the decomposition are queued correctly"""

        dev = qp.device("flagquantum.qubit")

        matrix = qp.matrix(qp.QFT(wires=[0, 1]))
        ops_decomposition = qp.QubitUnitary.compute_decomposition(matrix, wires=[0, 1])

        @qp.qnode(dev)
        def circuit():
            qp.QubitUnitary.compute_decomposition(matrix, wires=[0, 1])
            return qp.state()

        tape = qp.workflow.construct_tape(circuit)()
        for op1, op2 in zip(tape.operations, ops_decomposition):
            qp.assert_equal(op1, op2)


class TestDiagonalQubitUnitary:  # pylint: disable=too-many-public-methods
    """Test the DiagonalQubitUnitary operation."""


    @pytest.mark.jax
    def test_jax_jit(self):
        """Test that the diagonal matrix unitary operation works
        within a QNode that uses the JAX JIT"""
        import jax

        jnp = jax.numpy

        dev = qp.device("flagquantum.qubit", wires=1)

        @jax.jit
        @qp.qnode(dev)
        def circuit(x):
            diag = jnp.exp(1j * x * jnp.array([1, -1]) / 2)
            qp.Hadamard(wires=0)
            qp.DiagonalQubitUnitary(diag, wires=0)
            return qp.expval(qp.PauliX(0))

        x = 0.654
        grad = jax.grad(circuit)(x)
        expected = -jnp.sin(x)
        assert np.allclose(grad, expected)


    @pytest.mark.jax
    @pytest.mark.pl2do(reason="PL 2.0: Parameter broadcasting will be re-visited.")
    def test_jax_jit_broadcasted(self):
        """Test that the diagonal matrix unitary operation works
        within a QNode that uses the JAX JIT and broadcasting"""
        import jax

        jnp = jax.numpy

        dev = qp.device("flagquantum.qubit", wires=1)

        @jax.jit
        @qp.qnode(dev)
        def circuit(x):
            diag = jnp.exp(1j * jnp.outer(x, jnp.array([1, -1])) / 2)
            qp.Hadamard(wires=0)
            qp.DiagonalQubitUnitary(diag, wires=0)
            return qp.expval(qp.PauliX(0))

        x = jnp.array([0.654, 0.321])
        jac = jax.jacobian(circuit)(x)
        expected = jnp.diag(-jnp.sin(x))
        assert np.allclose(jac, expected)


class TestBlockEncode:
    """Test the BlockEncode operation."""


    @pytest.mark.integration
    @pytest.mark.parametrize(
        "input_matrix",
        [
            np.array([[1, 0], [0, 1]]),
            X,
            csr_matrix([[1, 0], [0, 1]]),
        ],
    )
    def test_applicable(self, input_matrix):
        """Integration Test that BlockEncode can be applied onto a state."""
        dev = qp.device("flagquantum.qubit")

        @qp.qnode(dev)
        def circuit():
            qp.BlockEncode(input_matrix, wires=range(2))
            return qp.state()

        state = circuit()
        assert state.shape == (2**2,)


    @pytest.mark.parametrize("method", ["backprop"])
    @pytest.mark.parametrize(
        (
            "wires",
            "input_matrix",
            "expected_result",
        ),  # expected_results calculated manually
        [
            (range(1), pnp.array(0.3), 4 * 0.3),
            (range(2), pnp.diag([0.2, 0.3]), 4 * pnp.diag([0.2, 0])),
        ],
    )
    def test_blockencode_grad(self, method, wires, input_matrix, expected_result):
        """Test that BlockEncode is differentiable."""
        dev = qp.device("flagquantum.qubit", wires=wires)

        @qp.qnode(dev, diff_method=method)
        def circuit(input_matrix):
            qp.BlockEncode(input_matrix, wires=wires)
            return qp.expval(qp.PauliZ(wires=0))

        assert np.allclose(qp.grad(circuit)(input_matrix), expected_result)


    @pytest.mark.jax
    @pytest.mark.parametrize(
        (
            "wires",
            "input_matrix",
            "expected_result",
        ),  # expected_results calculated manually
        [
            (range(1), pnp.array(0.3), 4 * 0.3),
            (range(2), pnp.diag([0.2, 0.3]), 4 * pnp.diag([0.2, 0])),
        ],
    )
    def test_blockencode_grad_jax(self, wires, input_matrix, expected_result):
        """Test that block encode is differentiable when using jax."""
        import jax
        import jax.numpy as jnp

        input_matrix = jnp.array(input_matrix)
        expected_result = jnp.array(expected_result)

        dev = qp.device("flagquantum.qubit", wires=wires)

        @qp.qnode(dev)
        def circuit(input_matrix):
            qp.BlockEncode(input_matrix, wires=wires)
            return qp.expval(qp.PauliZ(wires=0))

        grad = jax.grad(circuit, argnums=0)(input_matrix)
        assert np.allclose(grad, expected_result)


    @pytest.mark.parametrize(
        ("input_matrix", "wires", "output_value"),
        [
            (1, [0], 1),
            ([[0.1, 0.2], [0.3, 0.4]], range(2), -0.8),
            (
                0.1,
                range(2),
                1,
            ),
        ],
    )
    def test_blockencode_integration(self, input_matrix, wires, output_value):
        """Test that the BlockEncode gate applied to a circuit produces the correct final state."""
        dev = qp.device("flagquantum.qubit", wires=wires)

        @qp.qnode(dev)
        def circuit(input_matrix):
            qp.BlockEncode(input_matrix, wires=wires)
            return qp.expval(qp.PauliZ(wires=0))

        assert circuit(input_matrix) == output_value
