# Copyright 2018-2023 Xanadu Quantum Technologies Inc.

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
Tests for the QSVT template and qsvt wrapper function.
"""


import pytest
from numpy.linalg import matrix_power


import pennylane as qp
from pennylane import numpy as np


def generate_polynomial_coeffs(degree, parity=None):
    rng = np.random.default_rng(seed=123)
    if parity is None:
        polynomial_coeffs_in_canonical_basis = rng.normal(size=degree + 1)
        return polynomial_coeffs_in_canonical_basis / np.sum(
            np.abs(polynomial_coeffs_in_canonical_basis)
        )
    if parity == 0:
        assert degree % 2 == 0.0
        polynomial_coeffs_in_canonical_basis = np.zeros(degree + 1)
        polynomial_coeffs_in_canonical_basis[0::2] = rng.normal(size=degree // 2 + 1)
        return polynomial_coeffs_in_canonical_basis / np.sum(
            np.abs(polynomial_coeffs_in_canonical_basis)
        )

    if parity == 1:
        assert degree % 2 == 1.0
        polynomial_coeffs_in_canonical_basis = np.zeros(degree + 1)
        polynomial_coeffs_in_canonical_basis[1::2] = rng.uniform(size=degree // 2 + 1)
        return polynomial_coeffs_in_canonical_basis / np.sum(
            np.abs(polynomial_coeffs_in_canonical_basis)
        )

    raise ValueError(f"parity must be None, 0 or 1 but got {parity}")


@pytest.mark.integration
class TestQSVTIntegration:
    """Test the qp.QSVT template."""


    @pytest.mark.parametrize(
        ("U_A", "lst_projectors", "wires", "operations"),
        [
            (
                qp.BlockEncode([[0.1, 0.2], [0.3, 0.4]], wires=[0, 1]),
                [qp.PCPhase(0.5, dim=2, wires=[0, 1]), qp.PCPhase(0.5, dim=2, wires=[0, 1])],
                [0, 1],
                [
                    qp.PCPhase(0.5, dim=2, wires=[0, 1]),
                    qp.BlockEncode([[0.1, 0.2], [0.3, 0.4]], wires=[0, 1]),
                    qp.PCPhase(0.5, dim=2, wires=[0, 1]),
                ],
            ),
            (
                qp.BlockEncode([[0.3, 0.1], [0.2, 0.9]], wires=[0, 1]),
                [qp.PCPhase(0.5, dim=2, wires=[0, 1]), qp.PCPhase(0.3, dim=2, wires=[0, 1])],
                [0, 1],
                [
                    qp.PCPhase(0.5, dim=2, wires=[0, 1]),
                    qp.BlockEncode([[0.3, 0.1], [0.2, 0.9]], wires=[0, 1]),
                    qp.PCPhase(0.3, dim=2, wires=[0, 1]),
                ],
            ),
            (
                qp.Hadamard(wires=0),
                [qp.RZ(-2 * theta, wires=0) for theta in [1.23, -0.5, 4]],
                [0],
                [
                    qp.RZ(-2.46, wires=0),
                    qp.Hadamard(0),
                    qp.RZ(1, wires=0),
                    qp.Hadamard(0),
                    qp.RZ(-8, wires=0),
                ],
            ),
        ],
    )
    def test_output(self, U_A, lst_projectors, wires, operations):
        """Test that qp.QSVT produces the intended measurements."""
        dev = qp.device("flagquantum.qubit", wires=len(wires))

        @qp.qnode(dev)
        def circuit():
            qp.QSVT(U_A, lst_projectors)
            return qp.expval(qp.PauliZ(wires=0))

        @qp.qnode(dev)
        def circuit_correct():
            for op in operations:
                qp.apply(op)
            return qp.expval(qp.PauliZ(wires=0))

        assert np.isclose(circuit(), circuit_correct())


class TestQSVTMatrix:
    """Tests the matrix of qsvt is correct."""


    def test_QSVT_grad(self):
        """Test that qp.grad results are the same as finite difference results"""

        @qp.qnode(qp.device("flagquantum.qubit", wires=2))
        def circuit(A, phis):
            qp.QSVT(
                qp.BlockEncode(A, wires=[0, 1]),
                [qp.PCPhase(phi, 2, wires=[0, 1]) for phi in phis],
            )
            return qp.expval(qp.PauliZ(wires=0))

        A = np.array([[0.1, 0.2], [0.3, 0.4]], dtype=complex, requires_grad=True)
        phis = np.array([0.1, 0.2, 0.3], dtype=float, requires_grad=True)
        y = circuit(A, phis)

        mat_grad_results, phi_grad_results = qp.grad(circuit)(A, phis)

        diff = 1e-8

        manual_mat_results = [
            (circuit(A + np.array([[diff, 0], [0, 0]]), phis) - y) / diff,
            (circuit(A + np.array([[0, diff], [0, 0]]), phis) - y) / diff,
            (circuit(A + np.array([[0, 0], [diff, 0]]), phis) - y) / diff,
            (circuit(A + np.array([[0, 0], [0, diff]]), phis) - y) / diff,
        ]

        for idx, result in enumerate(manual_mat_results):
            assert np.isclose(result, np.real(mat_grad_results.flatten()[idx]), atol=1e-6)

        manual_phi_results = [
            (circuit(A, phis + np.array([diff, 0, 0])) - y) / diff,
            (circuit(A, phis + np.array([0, diff, 0])) - y) / diff,
            (circuit(A, phis + np.array([0, 0, diff])) - y) / diff,
        ]

        for idx, result in enumerate(manual_phi_results):
            assert np.isclose(result, np.real(phi_grad_results[idx]), atol=1e-6)


class Testqsvt:
    """Test the qp.qsvt function."""


    @pytest.mark.parametrize(
        ("A", "poly", "block_encoding", "encoding_wires"),
        [
            (
                [[0.1, 0.2], [0.2, -0.4]],
                [0.2, 0, 0.3],
                "fable",
                [0, 1, 2],
            ),
            (
                [[0.1, 0.2], [0.2, -0.4]],
                [0.2, 0, 0.3],
                "embedding",
                [0, 1],
            ),
            (
                [[-0.1, 0, 0, 0.1], [0, 0.2, 0, 0], [0, 0, -0.2, -0.2], [0.1, 0, -0.2, -0.1]],
                [0.2, 0, 0.3],
                "embedding",
                [0, 1, 2],
            ),
            (
                [[-0.1, 0, 0, 0.1], [0, 0.2, 0, 0], [0, 0, -0.2, -0.2], [0.1, 0, -0.2, -0.1]],
                [0.2, 0, 0.3],
                "fable",
                [0, 1, 2, 3, 4],
            ),
            (
                0.3,
                [0.2, 0, 0.3],
                "embedding",
                [0],
            ),
        ],
    )
    def test_matrix_input(self, A, poly, encoding_wires, block_encoding):
        """Test that qp.qsvt produces the correct output when A is a matrix."""
        dev = qp.device("flagquantum.qubit", wires=encoding_wires)

        @qp.qnode(dev)
        def circuit():
            qp.qsvt(A, poly, encoding_wires, block_encoding)
            return qp.state()

        A_matrix = qp.math.atleast_2d(A)
        # Calculation of the polynomial transformation on the input matrix
        expected = sum(coef * matrix_power(A_matrix, i) for i, coef in enumerate(poly))

        assert np.allclose(qp.matrix(circuit)()[: len(A_matrix), : len(A_matrix)].real, expected)


    @pytest.mark.parametrize(
        ("A", "poly", "block_encoding", "encoding_wires"),
        [
            (
                qp.Z(1) + qp.X(1),
                [0.2, 0, 0.3],
                "prepselprep",
                [0],
            ),
            (
                qp.Z(2) + qp.X(2) - 0.2 * qp.X(3) @ qp.Z(2),
                [0, -0.2, 0, 0.5],
                "prepselprep",
                [0, 1],
            ),
            (
                qp.Z(1) + qp.X(1),
                [0.2, 0, 0.3],
                "qubitization",
                [0],
            ),
            (
                qp.Z(2) + qp.X(2) - 0.2 * qp.X(3) @ qp.Z(2),
                [0, -0.2, 0, 0.5],
                "qubitization",
                [0, 1],
            ),
        ],
    )
    def test_ham_input(self, A, poly, encoding_wires, block_encoding):
        """Test that qp.qsvt produces the correct output when A is a hamiltonian."""

        coeffs = A.terms()[0]
        coeffs /= np.linalg.norm(coeffs, 1)

        A = qp.dot(coeffs, A.terms()[1])
        A_matrix = qp.matrix(A)
        dev = qp.device("flagquantum.qubit", wires=encoding_wires + A.wires)

        @qp.qnode(dev)
        def circuit():
            qp.qsvt(A, poly, encoding_wires, block_encoding)
            return qp.state()

        # Calculation of the polynomial transformation on the input matrix
        expected = sum(coef * matrix_power(A_matrix, i) for i, coef in enumerate(poly))

        assert np.allclose(qp.matrix(circuit)()[: len(A_matrix), : len(A_matrix)].real, expected)


    @pytest.mark.jax
    def test_qsvt_grad(self):
        """Test that the qsvt function generates the correct output with qp.grad and jax.grad."""
        import jax
        import jax.numpy as jnp

        poly = [-0.1, 0, 0.2, 0, 0.5]
        A = [[-0.1, 0, 0, 0.1], [0, 0.2, 0, 0], [0, 0, -0.2, -0.2], [0.1, 0, -0.2, -0.1]]

        dev = qp.device("flagquantum.qubit")

        @qp.qnode(dev)
        def circuit(A):
            qp.qsvt(A, poly, [0, 1, 2], "embedding")
            return qp.expval(qp.Z(0) @ qp.Z(1))

        assert np.allclose(qp.grad(circuit)(np.array(A)), jax.grad(circuit)(jnp.array(A)))
        assert not np.allclose(qp.grad(circuit)(np.array(A)), 0.0)


    @pytest.mark.jax
    def test_qsvt_jit(self):
        """
        Test that the qsvt function works with jax.jit.
        Note that the traceable argument is A.
        """

        import jax
        import jax.numpy as jnp

        poly = [-0.1, 0, 0.2, 0, 0.5]
        A = [[-0.1, 0, 0, 0.1], [0, 0.2, 0, 0], [0, 0, -0.2, -0.2], [0.1, 0, -0.2, -0.1]]

        dev = qp.device("flagquantum.qubit")

        @qp.qnode(dev)
        def circuit(A):
            qp.qsvt(A, poly, [0, 1, 2], "embedding")
            return qp.expval(qp.Z(0) @ qp.Z(1))

        not_jitted_output = circuit(jnp.array(A))

        jitted_circuit = jax.jit(circuit)
        jitted_output = jitted_circuit(jnp.array(A))
        assert jnp.allclose(not_jitted_output, jitted_output)


class TestRootFindingSolver:


    @pytest.mark.parametrize(
        "poly",
        [
            (generate_polynomial_coeffs(4, 0)),
            (generate_polynomial_coeffs(3, 1)),
            (generate_polynomial_coeffs(11, 1)),
            (generate_polynomial_coeffs(100, 0)),
        ],
    )
    @pytest.mark.parametrize(
        "angle_solver",
        [
            ("root-finding"),
            ("iterative"),
        ],
    )
    def test_correctness_QSP_angles_finding(self, poly, angle_solver):
        """Tests that angles generate desired poly"""

        angles = qp.poly_to_angles(list(poly), "QSP", angle_solver=angle_solver)
        rng = np.random.default_rng(123)
        x = rng.uniform(low=-1.0, high=1.0)

        @qp.qnode(qp.device("flagquantum.qubit"))
        def circuit_qsp():
            qp.RX(2 * angles[0], wires=0)
            for angle in angles[1:]:
                qp.RZ(-2 * np.arccos(x), wires=0)
                qp.RX(2 * angle, wires=0)

            return qp.state()

        output = qp.matrix(circuit_qsp, wire_order=[0])()[0, 0]
        expected = sum(coef * (x**i) for i, coef in enumerate(poly))
        assert np.isclose(output.real, expected.real)


    @pytest.mark.jax
    @pytest.mark.parametrize(
        "poly",
        [
            (generate_polynomial_coeffs(4, 0)),
            (generate_polynomial_coeffs(3, 1)),
            (generate_polynomial_coeffs(6, 0)),
            (generate_polynomial_coeffs(100, 0)),
        ],
    )
    @pytest.mark.parametrize(
        "angle_solver",
        [
            ("root-finding"),
            ("iterative"),
        ],
    )
    def test_correctness_QSP_angles_finding_with_jax(self, poly, angle_solver):
        """Tests that angles generate desired poly"""

        angles = qp.poly_to_angles(list(poly), "QSP", angle_solver=angle_solver)
        rng = np.random.default_rng(123)
        x = rng.uniform(low=-1.0, high=1.0)

        @qp.qnode(qp.device("flagquantum.qubit"))
        def circuit_qsp():
            qp.RX(2 * angles[0], wires=0)
            for angle in angles[1:]:
                qp.RZ(-2 * np.arccos(x), wires=0)
                qp.RX(2 * angle, wires=0)

            return qp.state()

        output = qp.matrix(circuit_qsp, wire_order=[0])()[0, 0]
        expected = sum(coef * (x**i) for i, coef in enumerate(poly))
        assert np.isclose(output.real, expected.real)


    @pytest.mark.parametrize(
        "poly",
        [
            (generate_polynomial_coeffs(4, 0)),
            (generate_polynomial_coeffs(3, 1)),
            (generate_polynomial_coeffs(6, 0)),
            (generate_polynomial_coeffs(100, 0)),
        ],
    )
    @pytest.mark.parametrize(
        "angle_solver",
        [
            ("root-finding"),
            ("iterative"),
        ],
    )
    def test_correctness_QSVT_angles(self, poly, angle_solver):
        """Tests that angles generate desired poly"""

        angles = qp.poly_to_angles(list(poly), "QSVT", angle_solver=angle_solver)
        rng = np.random.default_rng(123)
        x = rng.uniform(low=-1.0, high=1.0)

        block_encoding = qp.RX(-2 * np.arccos(x), wires=0)
        projectors = [qp.PCPhase(angle, dim=1, wires=0) for angle in angles]

        @qp.qnode(qp.device("flagquantum.qubit"))
        def circuit_qsvt():
            qp.QSVT(block_encoding, projectors)
            return qp.state()

        output = qp.matrix(circuit_qsvt, wire_order=[0])()[0, 0]
        expected = sum(coef * (x**i) for i, coef in enumerate(poly))
        assert qp.math.isclose(output.real, expected.real)
