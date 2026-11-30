# Copyright 2024 Xanadu Quantum Technologies Inc.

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
Tests for the GQSP template.
"""


import numpy as np
import pytest
from numpy.linalg import matrix_power


import pennylane as qp


class TestGQSP:
    """Test the qp.GQSP template."""


    @pytest.mark.parametrize(
        ("unitary", "poly"),
        [
            (qp.RX(0.3, wires=1), [0.3, -0.2j, 0.1]),
            (qp.RZ(1.3, wires=1), [-0.3j, -0.2j, 0, 0, 0.2]),
            (qp.RY(0.2, wires=1), [0.4, -0, 0.2, 0, 0.2]),
            (qp.prod(qp.RX(0.3, 1), qp.RZ(0.6, 1)), [0.1, 0.2j, 0.3]),
            (qp.CNOT(wires=[1, 2]), [0.1, 0.2j, 0.3]),
        ],
    )
    @pytest.mark.parametrize("shift", [-5, -2, -1, 0, 1, 3])
    def test_correct_algorithm(self, unitary, poly, shift):
        """Test that poly_to_angles and GQSP produce the correct solution U^shift poly(U),
        including shifts larger than the degree of the polynomial."""

        angles = qp.poly_to_angles(poly, "GQSP")

        dev = qp.device("flagquantum.qubit")

        @qp.qnode(dev)
        def circuit(angles):
            qp.GQSP(unitary, angles, control=0, shift=shift)
            return qp.expval(qp.Z(0))

        dim = 2 ** len(unitary.wires)
        unitary_matrix = qp.matrix(unitary)
        expected_output = sum(
            [coeff * matrix_power(unitary_matrix, i + shift) for i, coeff in enumerate(poly)]
        )
        generated_output = qp.matrix(circuit, wire_order=[0] + list(unitary.wires))(angles)

        assert np.allclose(expected_output, generated_output[:dim, :dim])


    @pytest.mark.parametrize(
        ("unitary"),
        [
            (qp.RX(0.3, wires=1)),
            (qp.RZ(1.3, wires=1)),
            (qp.RY(0.2, wires=1)),
        ],
    )
    def test_correct_template(self, unitary):
        """Test that GQSP produce the correct solution"""

        # Precalucated angles for polynomial p(x) = 0.1 + 0.2x + 0.3x^2
        angles = [
            np.array([0.10798862, 0.22107159, 1.25635543]),
            np.array([-3.14159265, 0.0, 0.0]),
            np.array([3.14159265, 0.0, 0.0]),
        ]

        dev = qp.device("flagquantum.qubit")

        @qp.qnode(dev)
        def circuit(angles):
            qp.GQSP(unitary, angles, control=0)
            return qp.expval(qp.Z(0))

        unitary_matrix = qp.matrix(unitary)
        expected_output = sum(
            [coeff * matrix_power(unitary_matrix, i) for i, coeff in enumerate([0.1, 0.2, 0.3])]
        )
        generated_output = qp.matrix(circuit, wire_order=[0, 1])(angles)[:2, :2]

        assert np.allclose(expected_output, generated_output)


    @pytest.mark.jax
    def test_gqsp_jax(self):
        """Test that GQSP works with jax"""

        import jax.numpy as jnp

        angles = np.array([[1, 2], [3, 4], [5, 6]])

        dev = qp.device("flagquantum.qubit")

        @qp.qnode(dev)
        def circuit(angles):
            qp.GQSP(qp.RX(0.3, wires=1), angles, control=0)
            return qp.expval(qp.Z(0))

        expected_output = jnp.array(qp.matrix(circuit, wire_order=[0, 1])(angles))
        generated_output = qp.matrix(circuit, wire_order=[0, 1])(jnp.array(angles))

        assert np.allclose(expected_output, generated_output)
        assert qp.math.get_interface(generated_output) == "jax"


    @pytest.mark.torch
    def test_gqsp_torch(self):
        """Test that GQSP works with torch"""

        import torch

        angles = np.array([[1, 2], [3, 4], [5, 6]])

        dev = qp.device("flagquantum.qubit")

        @qp.qnode(dev)
        def circuit(angles):
            qp.GQSP(qp.RX(0.3, wires=1), angles, control=0)
            return qp.expval(qp.Z(0))

        expected_output = torch.tensor(qp.matrix(circuit, wire_order=[0, 1])(angles))
        generated_output = qp.matrix(circuit, wire_order=[0, 1])(torch.tensor(angles))

        assert np.allclose(expected_output, generated_output)
        assert qp.math.get_interface(generated_output) == "torch"


    @pytest.mark.jax
    @pytest.mark.parametrize("shift", [0, -3, -1, 2])
    def test_gqsp_jax_jit(self, shift):
        """Test that GQSP works with jax.jit"""

        import jax
        import jax.numpy as jnp

        angles = jnp.array([[1, 2], [3, 4], [5, 6]])

        dev = qp.device("flagquantum.qubit")

        @qp.qnode(dev)
        def circuit(angles):
            qp.GQSP(qp.RX(0.3, wires=1), angles, control=0, shift=shift)
            return qp.expval(qp.Z(0) @ qp.Z(1))

        expected_output = circuit(angles)

        jit_circuit = jax.jit(circuit)
        generated_output = jit_circuit(angles)

        assert np.allclose(expected_output, generated_output)
        assert qp.math.get_interface(generated_output) == "jax"
