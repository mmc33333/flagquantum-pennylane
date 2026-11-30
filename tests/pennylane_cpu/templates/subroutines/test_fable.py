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
from pennylane import numpy as pnp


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


    @pytest.mark.parametrize(
        ("input", "wires"),
        [
            (np.random.random((2, 2)), 3),
            (
                np.array(
                    [
                        [-0.51192128, -0.51192128, 0.6237114, 0.6237114],
                        [0.97041007, 0.97041007, 0.99999329, 0.99999329],
                        [0.82429855, 0.82429855, 0.98175843, 0.98175843],
                        [0.99675093, 0.99675093, 0.83514837, 0.83514837],
                    ]
                ),
                5,
            ),
            (np.random.random((8, 8)), 7),
        ],
    )
    def test_fable_real_input_matrices(self, input, wires):
        """Test that FABLE produces the right circuit given a square, real-valued matrix"""
        dev = qp.device("flagquantum.qubit")

        @qp.qnode(dev)
        def circuit():
            qp.FABLE(input_matrix=input, wires=range(wires), tol=0)
            return qp.state()

        dim = len(input)
        expected = dim * qp.matrix(circuit, wire_order=range(wires))().real[:dim, :dim]
        assert np.allclose(input, expected)


    @pytest.mark.jax
    @pytest.mark.pl2do(
        reason="FABLE resources require concrete parameters; pending Operator2 migration (sc-129901)"
    )
    def test_fable_grad_jax(self, input_matrix):
        """Test that FABLE is differentiable when using jax."""
        import jax
        import jax.numpy as jnp

        dev = qp.device("flagquantum.qubit")
        delta = 0.001
        input_matrix = np.array(
            [
                [-0.5, -0.4, 0.6, 0.7],
                [0.9, 0.9, 0.8, 0.9],
                [0.8, 0.7, 0.9, 0.8],
                [0.9, 0.7, 0.8, 0.3],
            ]
        )
        input_positive_delta = np.array(
            [
                [-0.5 + delta, -0.4, 0.6, 0.7],
                [0.9, 0.9, 0.8, 0.9],
                [0.8, 0.7, 0.9, 0.8],
                [0.9, 0.7, 0.8, 0.3],
            ]
        )
        input_negative_delta = np.array(
            [
                [-0.5 - delta, -0.4, 0.6, 0.7],
                [0.9, 0.9, 0.8, 0.9],
                [0.8, 0.7, 0.9, 0.8],
                [0.9, 0.7, 0.8, 0.3],
            ]
        )

        input_jax_positive_delta = jnp.array(input_positive_delta)
        input_jax_negative_delta = jnp.array(input_negative_delta)
        input_matrix_jax = jnp.array(input_matrix)

        @qp.qnode(dev, diff_method="backprop")
        def circuit_jax(input_matrix):
            qp.FABLE(input_matrix, wires=range(5), tol=0)
            return qp.expval(qp.PauliZ(wires=0))

        grad_fn = jax.grad(circuit_jax)
        gradient_numeric = (
            circuit_jax(input_jax_positive_delta) - circuit_jax(input_jax_negative_delta)
        ) / (2 * delta)
        gradient_jax = grad_fn(input_matrix_jax)
        assert np.allclose(gradient_numeric, gradient_jax[0, 0], rtol=0.001)


    @pytest.mark.jax
    @pytest.mark.pl2do(
        reason="FABLE resources require concrete parameters; pending Operator2 migration (sc-129901)"
    )
    def test_fable_jax_jit(self, input_matrix):
        """Test that FABLE is differentiable when using jax."""
        import jax
        import jax.numpy as jnp

        dev = qp.device("flagquantum.qubit")

        delta = 0.001
        input_matrix = np.array(
            [
                [-0.5, -0.4, 0.6, 0.7],
                [0.9, 0.9, 0.8, 0.9],
                [0.8, 0.7, 0.9, 0.8],
                [0.9, 0.7, 0.8, 0.3],
            ]
        )
        input_positive_delta = np.array(
            [
                [-0.5 + delta, -0.4, 0.6, 0.7],
                [0.9, 0.9, 0.8, 0.9],
                [0.8, 0.7, 0.9, 0.8],
                [0.9, 0.7, 0.8, 0.3],
            ]
        )
        input_negative_delta = np.array(
            [
                [-0.5 - delta, -0.4, 0.6, 0.7],
                [0.9, 0.9, 0.8, 0.9],
                [0.8, 0.7, 0.9, 0.8],
                [0.9, 0.7, 0.8, 0.3],
            ]
        )

        input_jax_positive_delta = jnp.array(input_positive_delta)
        input_jax_negative_delta = jnp.array(input_negative_delta)
        input_matrix_jax = jnp.array(input_matrix)

        @qp.qnode(dev, diff_method="backprop")
        def circuit_jax(input_matrix):
            qp.FABLE(input_matrix, wires=range(5), tol=0)
            return qp.expval(qp.PauliZ(wires=0))

        jitted_fn = jax.jit(circuit_jax)

        grad_fn = jax.grad(jitted_fn)
        gradient_numeric = (
            circuit_jax(input_jax_positive_delta) - circuit_jax(input_jax_negative_delta)
        ) / (2 * delta)
        gradient_jax = grad_fn(input_matrix_jax)

        assert qp.math.allclose(gradient_numeric, gradient_jax[0, 0], rtol=0.001)
        assert qp.math.allclose(jitted_fn(input_matrix), circuit_jax(input_matrix))


    @pytest.mark.jax
    @pytest.mark.pl2do(
        reason="FABLE resources require concrete parameters; pending Operator2 migration (sc-129901)"
    )
    def test_fable_grad_jax_jit_error(self, input_matrix):
        """Test that FABLE is differentiable when using jax."""
        import jax
        import jax.numpy as jnp

        dev = qp.device("flagquantum.qubit")
        input_matrix_jax = jnp.array(input_matrix)

        @jax.jit
        @qp.qnode(dev, diff_method="backprop")
        def circuit_jax(input_matrix):
            qp.FABLE(input_matrix, wires=range(5), tol=0.01)
            return qp.expval(qp.PauliZ(wires=0))

        with pytest.raises(
            ValueError, match="JIT is not supported for tolerance values greater than 0."
        ):
            circuit_jax(input_matrix_jax)


    @pytest.mark.autograd
    @pytest.mark.pl2do(
        reason="FABLE resources require concrete parameters; pending Operator2 migration (sc-129901)"
    )
    def test_fable_autograd(self, input_matrix):
        """Test that FABLE is differentiable when using autograd."""
        dev = qp.device("flagquantum.qubit")

        delta = 0.001
        input_matrix = np.array(
            [
                [-0.5, -0.4, 0.6, 0.7],
                [0.9, 0.9, 0.8, 0.9],
                [0.8, 0.7, 0.9, 0.8],
                [0.9, 0.7, 0.8, 0.3],
            ]
        )
        input_positive_delta = np.array(
            [
                [-0.5 + delta, -0.4, 0.6, 0.7],
                [0.9, 0.9, 0.8, 0.9],
                [0.8, 0.7, 0.9, 0.8],
                [0.9, 0.7, 0.8, 0.3],
            ]
        )
        input_negative_delta = np.array(
            [
                [-0.5 - delta, -0.4, 0.6, 0.7],
                [0.9, 0.9, 0.8, 0.9],
                [0.8, 0.7, 0.9, 0.8],
                [0.9, 0.7, 0.8, 0.3],
            ]
        )

        input_autograd_positive_delta = pnp.array(input_positive_delta)
        input_autograd_negative_delta = pnp.array(input_negative_delta)
        input_autograd = pnp.array(input_matrix)

        @qp.qnode(dev, diff_method="backprop")
        def circuit_autograd(input_matrix):
            qp.FABLE(input_matrix, wires=range(5), tol=0)
            return qp.expval(qp.PauliZ(wires=0))

        grad_fn = qp.grad(circuit_autograd)
        gradient_numeric = (
            circuit_autograd(input_autograd_positive_delta)
            - circuit_autograd(input_autograd_negative_delta)
        ) / (2 * delta)
        gradient_autograd = grad_fn(input_autograd)
        assert np.allclose(gradient_numeric, gradient_autograd[0, 0], rtol=0.001)


    @pytest.mark.filterwarnings("ignore:The input matrix should be of shape NxN")
    @pytest.mark.parametrize(
        ("input", "wires"),
        [
            (np.random.random((1, 2)), 3),
            (np.random.random((1, 1)), 3),
            (np.random.random((2, 1)), 3),
            (np.random.random((3, 2)), 5),
            (np.random.random((4, 2)), 5),
            (np.random.random((2, 3)), 5),
            (np.random.random((2, 4)), 5),
            (np.random.random((3, 4)), 5),
            (np.random.random((4, 3)), 5),
            (np.random.random((3, 5)), 7),
            (np.random.random((3, 6)), 7),
            (np.random.random((3, 7)), 7),
            (np.random.random((4, 5)), 7),
            (np.random.random((5, 5)), 7),
            (np.random.random((6, 5)), 7),
        ],
    )
    def test_variety_of_matrix_shapes(self, input, wires):
        """Test that FABLE runs without error for a variety of input shapes."""
        dev = qp.device("flagquantum.qubit")
        s = max(qp.math.ceil_log2(max(input.shape)), 1)
        dim = 2**s

        @qp.qnode(dev)
        def circuit():
            qp.FABLE(input_matrix=input, wires=range(wires), tol=0)
            return qp.state()

        circuit_mat = dim * qp.matrix(circuit, wire_order=range(wires))().real[:dim, :dim]
        # Test that the matrix was encoded up to a constant
        submat = circuit_mat[: input.shape[0], : input.shape[1]]
        assert np.allclose(input, submat)
