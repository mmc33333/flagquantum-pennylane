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
Tests for the QDrift template.
"""


from functools import reduce


import pytest


import pennylane as qp
from pennylane import numpy as qnp
from pennylane.exceptions import QuantumFunctionError
from pennylane.math import allclose, isclose
from pennylane.templates.subroutines.time_evolution.qdrift import _sample_decomposition


test_hamiltonians = (
    (
        [1, 1, 1],
        [qp.PauliX(0), qp.PauliY(0), qp.PauliZ(1)],
    ),
    (
        [1.23, -0.45],
        [
            qp.s_prod(0.1, qp.PauliX(0)),
            qp.prod(qp.PauliZ(0), qp.PauliX(1)),
        ],  #  Here we chose such hamiltonian to have non-commutability
    ),  # op arith
    (
        [1, -0.5, 0.5],
        [qp.Identity(wires=[0, 1]), qp.PauliZ(0), qp.PauliZ(1)],
    ),
)


class TestIntegration:
    """Test that the QDrift template integrates well with the rest of PennyLane"""


    @pytest.mark.parametrize("n", (1, 2, 3))
    @pytest.mark.parametrize("time", (0.5, 1, 2))
    @pytest.mark.parametrize("coeffs, ops", test_hamiltonians)
    def test_execution(self, coeffs, ops, time, n, seed):
        """Test that the circuit executes as expected"""
        hamiltonian = qp.dot(coeffs, ops)
        wires = hamiltonian.wires
        dev = qp.device("reference.qubit", wires=wires)

        @qp.qnode(dev)
        def circ():
            qp.QDrift(hamiltonian, time, n=n, seed=seed)
            return qp.state()

        expected_decomp = _sample_decomposition(coeffs, ops, time, n=n, seed=seed)

        initial_state = qnp.zeros(2 ** (len(wires)))
        initial_state[0] = 1

        expected_state = (
            reduce(
                lambda x, y: x @ y,
                [qp.matrix(op, wire_order=wires) for op in expected_decomp[::-1]],
            )
            @ initial_state
        )
        state = circ()

        assert allclose(state, expected_state)


    @pytest.mark.autograd
    @pytest.mark.parametrize("coeffs, ops", test_hamiltonians)
    def test_execution_autograd(self, coeffs, ops, seed):
        """Test that the circuit executes as expected using autograd"""

        time = qnp.array(0.5)
        coeffs = qnp.array(coeffs, requires_grad=False)

        dev = qp.device("reference.qubit", wires=[0, 1])

        @qp.qnode(dev)
        def circ(time):
            hamiltonian = qp.dot(coeffs, ops)
            qp.QDrift(hamiltonian, time, n=2, seed=seed)
            return qp.state()

        expected_decomp = _sample_decomposition(coeffs, ops, time, n=2, seed=seed)

        initial_state = qnp.array([1.0, 0.0, 0.0, 0.0])

        expected_state = (
            reduce(
                lambda x, y: x @ y,
                [qp.matrix(op, wire_order=[0, 1]) for op in expected_decomp[::-1]],
            )
            @ initial_state
        )
        state = circ(time)

        assert allclose(expected_state, state)


    @pytest.mark.jax
    @pytest.mark.parametrize("coeffs, ops", test_hamiltonians)
    def test_execution_jax(self, coeffs, ops, seed):
        """Test that the circuit executes as expected using jax"""
        from jax import numpy as jnp

        time = jnp.array(0.5)
        dev = qp.device("reference.qubit", wires=[0, 1])

        @qp.qnode(dev)
        def circ(time):
            hamiltonian = qp.dot(coeffs, ops)
            qp.QDrift(hamiltonian, time, n=2, seed=seed)
            return qp.state()

        expected_decomp = _sample_decomposition(coeffs, ops, time, n=2, seed=seed)

        initial_state = jnp.array([1.0, 0.0, 0.0, 0.0])

        expected_state = (
            reduce(
                lambda x, y: x @ y,
                [qp.matrix(op, wire_order=[0, 1]) for op in expected_decomp[::-1]],
            )
            @ initial_state
        )
        state = circ(time)

        assert allclose(expected_state, state)


    @pytest.mark.jax
    @pytest.mark.parametrize("coeffs, ops", test_hamiltonians)
    def test_execution_jaxjit(self, coeffs, ops, seed):
        """Test that the circuit executes as expected using jax jit"""
        import jax
        from jax import numpy as jnp

        time = jnp.array(0.5)
        dev = qp.device("reference.qubit", wires=[0, 1])

        @jax.jit
        @qp.qnode(dev, interface="jax")
        def circ(time):
            hamiltonian = qp.sum(*(qp.s_prod(coeff, op) for coeff, op in zip(coeffs, ops)))
            qp.QDrift(hamiltonian, time, n=2, seed=seed)
            return qp.state()

        expected_decomp = _sample_decomposition(coeffs, ops, time, n=2, seed=seed)

        initial_state = jnp.array([1.0, 0.0, 0.0, 0.0])

        expected_state = (
            reduce(
                lambda x, y: x @ y,
                [qp.matrix(op, wire_order=[0, 1]) for op in expected_decomp[::-1]],
            )
            @ initial_state
        )
        state = circ(time)

        assert allclose(expected_state, state)


    @pytest.mark.jax
    def test_error_gradient_workflow_jax(self):
        """Test that an error is raised if we require a gradient of QDrift with respect to hamiltonian coefficients."""
        import jax
        from jax import numpy as jnp

        time = jnp.array(1.5)
        coeffs = jnp.array([1.23, -0.45])

        terms = [qp.PauliX(0), qp.PauliZ(0)]
        dev = qp.device("reference.qubit", wires=1)

        @qp.qnode(dev)
        def circ(time, coeffs):
            h = qp.dot(coeffs, terms)
            qp.QDrift(h, time, n=3)
            return qp.expval(qp.Hadamard(0))

        msg = "The QDrift template currently doesn't support differentiation through the coefficients of the input Hamiltonian."
        with pytest.raises(QuantumFunctionError, match=msg):
            jax.grad(circ, argnums=[1])(time, coeffs)
