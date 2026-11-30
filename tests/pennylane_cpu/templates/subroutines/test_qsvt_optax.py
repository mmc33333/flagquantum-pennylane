# Copyright 2026 Xanadu Quantum Technologies Inc.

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
Tests for the QSVT Optax-based iterative angle solver.

These tests require JAX and Optax to be installed and are marked as external.
"""


import pytest


jax = pytest.importorskip("jax")


import pennylane as qp
from pennylane import numpy as np


def generate_polynomial_coeffs(degree, parity=None):
    """Generate random polynomial coefficients with specified parity."""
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


pytestmark = pytest.mark.external


class TestOptaxAngleSolver:
    """Tests for the Optax-based QSP angle solver (iterative-optax)."""


    @pytest.mark.parametrize(
        "poly",
        [
            (generate_polynomial_coeffs(4, 0)),
            (generate_polynomial_coeffs(3, 1)),
            (generate_polynomial_coeffs(6, 0)),
        ],
    )
    def test_correctness_QSP_angles_finding_optax(self, poly):
        """Tests that angles generate desired poly with iterative-optax solver"""
        jax.config.update("jax_enable_x64", True)

        angles = qp.poly_to_angles(list(poly), "QSP", angle_solver="iterative-optax")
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
        ],
    )
    def test_correctness_QSVT_angles_optax(self, poly):
        """Tests that angles generate desired poly with iterative-optax solver"""
        jax.config.update("jax_enable_x64", True)

        angles = qp.poly_to_angles(list(poly), "QSVT", angle_solver="iterative-optax")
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
