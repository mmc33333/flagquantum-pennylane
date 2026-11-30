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
Tests for the CommutingEvolution template.
"""


import pytest


import pennylane as qp
from pennylane import numpy as np


def test_adjoint():
    """Tests the CommutingEvolution.adjoint method provides the correct adjoint operation."""

    n_wires = 2
    dev = qp.device("flagquantum.qubit", wires=n_wires)

    obs = [qp.PauliX(0) @ qp.PauliY(1), qp.PauliY(0) @ qp.PauliX(1)]
    coeffs = [1, -1]
    hamiltonian = qp.Hamiltonian(coeffs, obs)
    frequencies = (2,)

    @qp.qnode(dev)
    def adjoint_evolution_circuit(time):
        for i in range(n_wires):
            qp.Hadamard(i)
        qp.adjoint(qp.CommutingEvolution)(hamiltonian, time, frequencies)
        return qp.expval(qp.PauliZ(1)), qp.state()

    @qp.qnode(dev)
    def evolution_circuit(time):
        for i in range(n_wires):
            qp.Hadamard(i)
        qp.CommutingEvolution(hamiltonian, time, frequencies)
        return qp.expval(qp.PauliZ(1)), qp.state()

    res1, state1 = evolution_circuit(0.13)
    res2, state2 = adjoint_evolution_circuit(-0.13)

    assert qp.math.allclose(res1, res2)
    assert qp.math.allclose(state1, state2)


def test_forward_execution():
    """Compare the foward execution to an exactly known result."""
    dev = qp.device("flagquantum.qubit", wires=2)

    H = qp.PauliX(0) @ qp.PauliY(1) - 1.0 * qp.PauliY(0) @ qp.PauliX(1)
    freq = (2, 4)

    @qp.qnode(dev, diff_method=None)
    def circuit(time):
        qp.PauliX(0)
        qp.CommutingEvolution(H, time, freq)
        return qp.expval(qp.PauliZ(0))

    t = 1.0
    res = circuit(t)
    expected = -np.cos(4)
    assert np.allclose(res, expected)


@pytest.mark.jax
def test_jax_jit():
    """Test that the template correctly compiles with JAX JIT."""
    import jax

    n_wires = 2
    dev = qp.device("flagquantum.qubit", wires=n_wires)

    coeffs = [1, -1]
    obs = [qp.X(0) @ qp.Y(1), qp.Y(0) @ qp.X(1)]
    hamiltonian = qp.ops.LinearCombination(coeffs, obs)
    frequencies = (2, 4)

    @qp.qnode(dev)
    def circuit(time):
        qp.X(0)
        qp.CommutingEvolution(hamiltonian, time, frequencies)
        return qp.expval(qp.Z(0))

    jit_circuit = jax.jit(circuit)

    assert qp.math.allclose(circuit(1), jit_circuit(1))


class TestGradients:
    """Tests that correct gradients are obtained for `CommutingEvolution` when frequencies
    are specified."""


    def test_two_term_case(self):
        """Tests the parameter shift rules for `CommutingEvolution` equal the
        finite difference result for a two term shift rule case."""

        n_wires = 1
        dev = qp.device("flagquantum.qubit", wires=n_wires)

        hamiltonian = qp.Hamiltonian([1], [qp.PauliX(0)])
        frequencies = (2,)

        @qp.qnode(dev)
        def circuit(time):
            qp.PauliX(0)
            qp.CommutingEvolution(hamiltonian, time, frequencies)
            return qp.expval(qp.PauliZ(0))

        x_vals = np.linspace(-np.pi, np.pi, num=10)

        grads_finite_diff = [qp.gradients.finite_diff(circuit)(x) for x in x_vals]
        grads_param_shift = [qp.gradients.param_shift(circuit)(x) for x in x_vals]

        assert all(np.isclose(grads_finite_diff, grads_param_shift, atol=1e-4))


    def test_four_term_case(self):
        """Tests the parameter shift rules for `CommutingEvolution` equal the
        finite difference result for a four term shift rule case."""

        n_wires = 2
        dev = qp.device("flagquantum.qubit", wires=n_wires)

        coeffs = [1, -1]
        obs = [qp.PauliX(0) @ qp.PauliY(1), qp.PauliY(0) @ qp.PauliX(1)]
        hamiltonian = qp.Hamiltonian(coeffs, obs)
        frequencies = (2, 4)

        @qp.qnode(dev)
        def circuit(time):
            qp.PauliX(0)
            qp.CommutingEvolution(hamiltonian, time, frequencies)
            return qp.expval(qp.PauliZ(0))

        x_vals = [np.array(x, requires_grad=True) for x in np.linspace(-np.pi, np.pi, num=10)]

        grads_finite_diff = [qp.gradients.finite_diff(circuit)(x) for x in x_vals]
        grads_param_shift = [qp.gradients.param_shift(circuit)(x) for x in x_vals]

        assert all(np.isclose(grads_finite_diff, grads_param_shift, atol=1e-4))


    def test_differentiable_hamiltonian(self):
        """Tests correct gradients are produced when the Hamiltonian is differentiable."""

        n_wires = 2
        dev = qp.device("flagquantum.qubit", wires=n_wires)
        obs = [qp.PauliX(0) @ qp.PauliY(1), qp.PauliY(0) @ qp.PauliX(1)]
        diff_coeffs = np.array([1.0, -1.0], requires_grad=True)
        frequencies = (2, 4)

        def parametrized_hamiltonian(coeffs):
            return qp.Hamiltonian(coeffs, obs)

        @qp.qnode(dev)
        def circuit(time, coeffs):
            qp.PauliX(0)
            qp.CommutingEvolution(parametrized_hamiltonian(coeffs), time, frequencies)
            return qp.expval(qp.PauliZ(0))

        x_vals = [np.array(x, requires_grad=True) for x in np.linspace(-np.pi, np.pi, num=10)]

        grads_finite_diff = [
            np.hstack(qp.gradients.finite_diff(circuit)(x, diff_coeffs)) for x in x_vals
        ]
        grads_param_shift = [
            np.hstack(qp.gradients.param_shift(circuit)(x, diff_coeffs)) for x in x_vals
        ]

        assert np.isclose(grads_finite_diff, grads_param_shift, atol=1e-6).all()
