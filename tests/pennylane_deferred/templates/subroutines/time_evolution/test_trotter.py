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
Tests for the TrotterProduct template and helper functions.
"""


from functools import partial, reduce


import pytest


import pennylane as qp
from pennylane import numpy as qnp
from pennylane.math import allclose, get_interface


test_hamiltonians = (
    qp.dot([1.0, 1.0, 1.0], [qp.PauliX(0), qp.PauliY(0), qp.PauliZ(1)]),
    qp.dot(
        [1.23, -0.45], [qp.s_prod(0.1, qp.PauliX(0)), qp.prod(qp.PauliX(0), qp.PauliZ(1))]
    ),  # op arith
    qp.dot([1, -0.5, 0.5], [qp.Identity(wires=[0, 1]), qp.PauliZ(0), qp.PauliZ(0)]),  # H = Identity
    qp.dot([2.0, 2.0, 2.0], [qp.PauliX(0), qp.PauliY(0), qp.PauliZ(1)]),
)


p_4 = (4 - 4 ** (1 / 3)) ** -1


test_decompositions = (
    {  # (hamiltonian_index, order): decomposition assuming t = 4.2, computed by hand
        (0, 1): [
            qp.evolve(qp.PauliX(0), -4.2),
            qp.evolve(qp.PauliY(0), -4.2),
            qp.evolve(qp.PauliZ(1), -4.2),
        ],
        (0, 2): [
            qp.evolve(qp.PauliX(0), -4.2 / 2),
            qp.evolve(qp.PauliY(0), -4.2 / 2),
            qp.evolve(qp.PauliZ(1), -4.2 / 2),
            qp.evolve(qp.PauliZ(1), -4.2 / 2),
            qp.evolve(qp.PauliY(0), -4.2 / 2),
            qp.evolve(qp.PauliX(0), -4.2 / 2),
        ],
        (0, 4): [
            qp.evolve(qp.PauliX(0), p_4 * -4.2 / 2),
            qp.evolve(qp.PauliY(0), p_4 * -4.2 / 2),
            qp.evolve(qp.PauliZ(1), p_4 * -4.2 / 2),
            qp.evolve(qp.PauliZ(1), p_4 * -4.2 / 2),
            qp.evolve(qp.PauliY(0), p_4 * -4.2 / 2),
            qp.evolve(qp.PauliX(0), p_4 * -4.2 / 2),
            qp.evolve(qp.PauliX(0), p_4 * -4.2 / 2),
            qp.evolve(qp.PauliY(0), p_4 * -4.2 / 2),
            qp.evolve(qp.PauliZ(1), p_4 * -4.2 / 2),
            qp.evolve(qp.PauliZ(1), p_4 * -4.2 / 2),
            qp.evolve(qp.PauliY(0), p_4 * -4.2 / 2),
            qp.evolve(qp.PauliX(0), p_4 * -4.2 / 2),  # S_2(p * t) ^ 2
            qp.evolve(qp.PauliX(0), (1 - 4 * p_4) * -4.2 / 2),
            qp.evolve(qp.PauliY(0), (1 - 4 * p_4) * -4.2 / 2),
            qp.evolve(qp.PauliZ(1), (1 - 4 * p_4) * -4.2 / 2),
            qp.evolve(qp.PauliZ(1), (1 - 4 * p_4) * -4.2 / 2),
            qp.evolve(qp.PauliY(0), (1 - 4 * p_4) * -4.2 / 2),
            qp.evolve(qp.PauliX(0), (1 - 4 * p_4) * -4.2 / 2),  # S_2((1 - 4p) * t)
            qp.evolve(qp.PauliX(0), p_4 * -4.2 / 2),
            qp.evolve(qp.PauliY(0), p_4 * -4.2 / 2),
            qp.evolve(qp.PauliZ(1), p_4 * -4.2 / 2),
            qp.evolve(qp.PauliZ(1), p_4 * -4.2 / 2),
            qp.evolve(qp.PauliY(0), p_4 * -4.2 / 2),
            qp.evolve(qp.PauliX(0), p_4 * -4.2 / 2),
            qp.evolve(qp.PauliX(0), p_4 * -4.2 / 2),
            qp.evolve(qp.PauliY(0), p_4 * -4.2 / 2),
            qp.evolve(qp.PauliZ(1), p_4 * -4.2 / 2),
            qp.evolve(qp.PauliZ(1), p_4 * -4.2 / 2),
            qp.evolve(qp.PauliY(0), p_4 * -4.2 / 2),
            qp.evolve(qp.PauliX(0), p_4 * -4.2 / 2),  # S_2(p * t) ^ 2
        ],
        (1, 1): [
            qp.evolve(qp.s_prod(0.1, qp.PauliX(0)), 1.23 * -4.2),
            qp.evolve(qp.prod(qp.PauliX(0), qp.PauliZ(1)), -0.45 * -4.2),
        ],
        (1, 2): [
            qp.evolve(qp.s_prod(0.1, qp.PauliX(0)), 1.23 * -4.2 / 2),
            qp.evolve(qp.prod(qp.PauliX(0), qp.PauliZ(1)), -0.45 * -4.2 / 2),
            qp.evolve(qp.prod(qp.PauliX(0), qp.PauliZ(1)), -0.45 * -4.2 / 2),
            qp.evolve(qp.s_prod(0.1, qp.PauliX(0)), 1.23 * -4.2 / 2),
        ],
        (1, 4): [
            qp.evolve(qp.s_prod(0.1, qp.PauliX(0)), p_4 * 1.23 * -4.2 / 2),
            qp.evolve(qp.prod(qp.PauliX(0), qp.PauliZ(1)), p_4 * -0.45 * -4.2 / 2),
            qp.evolve(qp.prod(qp.PauliX(0), qp.PauliZ(1)), p_4 * -0.45 * -4.2 / 2),
            qp.evolve(qp.s_prod(0.1, qp.PauliX(0)), p_4 * 1.23 * -4.2 / 2),
            qp.evolve(qp.s_prod(0.1, qp.PauliX(0)), p_4 * 1.23 * -4.2 / 2),
            qp.evolve(qp.prod(qp.PauliX(0), qp.PauliZ(1)), p_4 * -0.45 * -4.2 / 2),
            qp.evolve(qp.prod(qp.PauliX(0), qp.PauliZ(1)), p_4 * -0.45 * -4.2 / 2),
            qp.evolve(qp.s_prod(0.1, qp.PauliX(0)), p_4 * 1.23 * -4.2 / 2),
            qp.evolve(qp.s_prod(0.1, qp.PauliX(0)), (1 - 4 * p_4) * 1.23 * -4.2 / 2),
            qp.evolve(qp.prod(qp.PauliX(0), qp.PauliZ(1)), (1 - 4 * p_4) * -0.45 * -4.2 / 2),
            qp.evolve(qp.prod(qp.PauliX(0), qp.PauliZ(1)), (1 - 4 * p_4) * -0.45 * -4.2 / 2),
            qp.evolve(qp.s_prod(0.1, qp.PauliX(0)), (1 - 4 * p_4) * 1.23 * -4.2 / 2),
            qp.evolve(qp.s_prod(0.1, qp.PauliX(0)), p_4 * 1.23 * -4.2 / 2),
            qp.evolve(qp.prod(qp.PauliX(0), qp.PauliZ(1)), p_4 * -0.45 * -4.2 / 2),
            qp.evolve(qp.prod(qp.PauliX(0), qp.PauliZ(1)), p_4 * -0.45 * -4.2 / 2),
            qp.evolve(qp.s_prod(0.1, qp.PauliX(0)), p_4 * 1.23 * -4.2 / 2),
            qp.evolve(qp.s_prod(0.1, qp.PauliX(0)), p_4 * 1.23 * -4.2 / 2),
            qp.evolve(qp.prod(qp.PauliX(0), qp.PauliZ(1)), p_4 * -0.45 * -4.2 / 2),
            qp.evolve(qp.prod(qp.PauliX(0), qp.PauliZ(1)), p_4 * -0.45 * -4.2 / 2),
            qp.evolve(qp.s_prod(0.1, qp.PauliX(0)), p_4 * 1.23 * -4.2 / 2),
        ],
        (2, 1): [
            qp.evolve(qp.Identity(wires=[0, 1]), -4.2),
            qp.evolve(qp.PauliZ(0), -0.5 * -4.2),
            qp.evolve(qp.PauliZ(0), 0.5 * -4.2),
        ],
        (2, 2): [
            qp.evolve(qp.Identity(wires=[0, 1]), -4.2 / 2),
            qp.evolve(qp.PauliZ(0), -0.5 * -4.2 / 2),
            qp.evolve(qp.PauliZ(0), 0.5 * -4.2 / 2),
            qp.evolve(qp.PauliZ(0), 0.5 * -4.2 / 2),
            qp.evolve(qp.PauliZ(0), -0.5 * -4.2 / 2),
            qp.evolve(qp.Identity(wires=[0, 1]), -4.2 / 2),
        ],
        (2, 4): [
            qp.evolve(qp.Identity(wires=[0, 1]), p_4 * -4.2 / 2),
            qp.evolve(qp.PauliZ(0), p_4 * -0.5 * -4.2 / 2),
            qp.evolve(qp.PauliZ(0), p_4 * 0.5 * -4.2 / 2),
            qp.evolve(qp.PauliZ(0), p_4 * 0.5 * -4.2 / 2),
            qp.evolve(qp.PauliZ(0), p_4 * -0.5 * -4.2 / 2),
            qp.evolve(qp.Identity(wires=[0, 1]), p_4 * -4.2 / 2),
            qp.evolve(qp.Identity(wires=[0, 1]), p_4 * -4.2 / 2),
            qp.evolve(qp.PauliZ(0), p_4 * -0.5 * -4.2 / 2),
            qp.evolve(qp.PauliZ(0), p_4 * 0.5 * -4.2 / 2),
            qp.evolve(qp.PauliZ(0), p_4 * 0.5 * -4.2 / 2),
            qp.evolve(qp.PauliZ(0), p_4 * -0.5 * -4.2 / 2),
            qp.evolve(qp.Identity(wires=[0, 1]), p_4 * -4.2 / 2),
            qp.evolve(qp.Identity(wires=[0, 1]), (1 - 4 * p_4) * -4.2 / 2),
            qp.evolve(qp.PauliZ(0), (1 - 4 * p_4) * -0.5 * -4.2 / 2),
            qp.evolve(qp.PauliZ(0), (1 - 4 * p_4) * 0.5 * -4.2 / 2),
            qp.evolve(qp.PauliZ(0), (1 - 4 * p_4) * 0.5 * -4.2 / 2),
            qp.evolve(qp.PauliZ(0), (1 - 4 * p_4) * -0.5 * -4.2 / 2),
            qp.evolve(qp.Identity(wires=[0, 1]), (1 - 4 * p_4) * -4.2 / 2),
            qp.evolve(qp.Identity(wires=[0, 1]), p_4 * -4.2 / 2),
            qp.evolve(qp.PauliZ(0), p_4 * -0.5 * -4.2 / 2),
            qp.evolve(qp.PauliZ(0), p_4 * 0.5 * -4.2 / 2),
            qp.evolve(qp.PauliZ(0), p_4 * 0.5 * -4.2 / 2),
            qp.evolve(qp.PauliZ(0), p_4 * -0.5 * -4.2 / 2),
            qp.evolve(qp.Identity(wires=[0, 1]), p_4 * -4.2 / 2),
            qp.evolve(qp.Identity(wires=[0, 1]), p_4 * -4.2 / 2),
            qp.evolve(qp.PauliZ(0), p_4 * -0.5 * -4.2 / 2),
            qp.evolve(qp.PauliZ(0), p_4 * 0.5 * -4.2 / 2),
            qp.evolve(qp.PauliZ(0), p_4 * 0.5 * -4.2 / 2),
            qp.evolve(qp.PauliZ(0), p_4 * -0.5 * -4.2 / 2),
            qp.evolve(qp.Identity(wires=[0, 1]), p_4 * -4.2 / 2),
        ],
        (3, 1): [
            qp.evolve(qp.PauliX(0), -8.4),
            qp.evolve(qp.PauliY(0), -8.4),
            qp.evolve(qp.PauliZ(1), -8.4),
        ],
        (3, 2): [
            qp.evolve(qp.PauliX(0), -8.4 / 2),
            qp.evolve(qp.PauliY(0), -8.4 / 2),
            qp.evolve(qp.PauliZ(1), -8.4 / 2),
            qp.evolve(qp.PauliZ(1), -8.4 / 2),
            qp.evolve(qp.PauliY(0), -8.4 / 2),
            qp.evolve(qp.PauliX(0), -8.4 / 2),
        ],
        (3, 4): [
            qp.evolve(qp.PauliX(0), p_4 * -8.4 / 2),
            qp.evolve(qp.PauliY(0), p_4 * -8.4 / 2),
            qp.evolve(qp.PauliZ(1), p_4 * -8.4 / 2),
            qp.evolve(qp.PauliZ(1), p_4 * -8.4 / 2),
            qp.evolve(qp.PauliY(0), p_4 * -8.4 / 2),
            qp.evolve(qp.PauliX(0), p_4 * -8.4 / 2),
            qp.evolve(qp.PauliX(0), p_4 * -8.4 / 2),
            qp.evolve(qp.PauliY(0), p_4 * -8.4 / 2),
            qp.evolve(qp.PauliZ(1), p_4 * -8.4 / 2),
            qp.evolve(qp.PauliZ(1), p_4 * -8.4 / 2),
            qp.evolve(qp.PauliY(0), p_4 * -8.4 / 2),
            qp.evolve(qp.PauliX(0), p_4 * -8.4 / 2),  # S_2(p * t) ^ 2
            qp.evolve(qp.PauliX(0), (1 - 4 * p_4) * -8.4 / 2),
            qp.evolve(qp.PauliY(0), (1 - 4 * p_4) * -8.4 / 2),
            qp.evolve(qp.PauliZ(1), (1 - 4 * p_4) * -8.4 / 2),
            qp.evolve(qp.PauliZ(1), (1 - 4 * p_4) * -8.4 / 2),
            qp.evolve(qp.PauliY(0), (1 - 4 * p_4) * -8.4 / 2),
            qp.evolve(qp.PauliX(0), (1 - 4 * p_4) * -8.4 / 2),  # S_2((1 - 4p) * t)
            qp.evolve(qp.PauliX(0), p_4 * -8.4 / 2),
            qp.evolve(qp.PauliY(0), p_4 * -8.4 / 2),
            qp.evolve(qp.PauliZ(1), p_4 * -8.4 / 2),
            qp.evolve(qp.PauliZ(1), p_4 * -8.4 / 2),
            qp.evolve(qp.PauliY(0), p_4 * -8.4 / 2),
            qp.evolve(qp.PauliX(0), p_4 * -8.4 / 2),
            qp.evolve(qp.PauliX(0), p_4 * -8.4 / 2),
            qp.evolve(qp.PauliY(0), p_4 * -8.4 / 2),
            qp.evolve(qp.PauliZ(1), p_4 * -8.4 / 2),
            qp.evolve(qp.PauliZ(1), p_4 * -8.4 / 2),
            qp.evolve(qp.PauliY(0), p_4 * -8.4 / 2),
            qp.evolve(qp.PauliX(0), p_4 * -8.4 / 2),  # S_2(p * t) ^ 2
        ],
    }
)


@qp.QueuingManager.stop_recording()
def _generate_simple_decomp(coeffs, ops, time, order, n):
    """Given coeffs, ops and a time argument in a given framework, generate the
    Trotter product for order and number of trotter steps."""
    decomp = []
    if order == 1:
        decomp.extend(qp.evolve(op, -coeff * (time / n)) for coeff, op in zip(coeffs, ops))

    coeffs_ops = zip(coeffs, ops)

    if get_interface(coeffs) == "torch":
        import torch

        coeffs_ops_reversed = zip(torch.flip(coeffs, dims=(0,)), ops[::-1])
    else:
        coeffs_ops_reversed = zip(coeffs[::-1], ops[::-1])

    if order == 2:
        decomp.extend(qp.evolve(op, -coeff * (time / n) / 2) for coeff, op in coeffs_ops)
        decomp.extend(qp.evolve(op, -coeff * (time / n) / 2) for coeff, op in coeffs_ops_reversed)

    if order == 4:
        s_2 = []
        s_2_p = []

        for coeff, op in coeffs_ops:
            s_2.append(qp.evolve(op, -(p_4 * coeff) * (time / n) / 2))
            s_2_p.append(qp.evolve(op, -((1 - (4 * p_4)) * coeff) * (time / n) / 2))

        for coeff, op in coeffs_ops_reversed:
            s_2.append(qp.evolve(op, -(p_4 * coeff) * (time / n) / 2))
            s_2_p.append(qp.evolve(op, -((1 - (4 * p_4)) * coeff) * (time / n) / 2))

        decomp = (s_2 * 2) + s_2_p + (s_2 * 2)

    return decomp * n


class TestIntegration:
    """Test that the TrotterProduct can be executed and differentiated
    through all interfaces."""


    @pytest.mark.parametrize("order", (1, 2, 4))
    @pytest.mark.parametrize("hamiltonian_index, hamiltonian", list(enumerate(test_hamiltonians)))
    def test_execute_circuit(self, hamiltonian, hamiltonian_index, order):
        """Test that the gate executes correctly in a circuit."""
        wires = hamiltonian.wires
        dev = qp.device("reference.qubit", wires=wires)

        @qp.qnode(dev)
        def circ():
            qp.TrotterProduct(hamiltonian, time=4.2, order=order)
            return qp.state()

        initial_state = qnp.zeros(2 ** (len(wires)))
        initial_state[0] = 1

        expected_state = (
            reduce(
                lambda x, y: x @ y,
                [
                    qp.matrix(op, wire_order=wires)
                    for op in test_decompositions[(hamiltonian_index, order)]
                ],
            )
            @ initial_state
        )
        state = circ()

        assert qnp.allclose(expected_state, state)


    @pytest.mark.parametrize("order", (1, 2))
    @pytest.mark.parametrize("num_steps", (1, 2, 3))
    def test_execute_circuit_n_steps(self, num_steps, order):
        """Test that the circuit executes as expected when we set the number of trotter steps"""
        time = 0.5
        hamiltonian = qp.sum(qp.PauliX(0), qp.PauliZ(0))

        if order == 1:
            base_decomp = [
                qp.exp(qp.PauliZ(0), 0.5j / num_steps),
                qp.exp(qp.PauliX(0), 0.5j / num_steps),
            ]
        elif order == 2:
            base_decomp = [
                qp.exp(qp.PauliX(0), 0.25j / num_steps),
                qp.exp(qp.PauliZ(0), 0.25j / num_steps),
                qp.exp(qp.PauliZ(0), 0.25j / num_steps),
                qp.exp(qp.PauliX(0), 0.25j / num_steps),
            ]
        else:
            assert False, "Order must be 1 or 2"

        true_decomp = base_decomp * num_steps

        wires = hamiltonian.wires
        dev = qp.device("reference.qubit", wires=wires)

        @qp.qnode(dev)
        def circ():
            qp.TrotterProduct(hamiltonian, time, n=num_steps, order=order)
            return qp.state()

        initial_state = qnp.zeros(2 ** (len(wires)))
        initial_state[0] = 1

        expected_state = (
            reduce(
                lambda x, y: x @ y, [qp.matrix(op, wire_order=wires) for op in true_decomp[::-1]]
            )
            @ initial_state
        )
        state = circ()
        assert qnp.allclose(expected_state, state)


    @pytest.mark.jax
    @pytest.mark.parametrize("time", (0.5, 1, 2))
    def test_jax_execute(self, time):
        """Test that the gate executes correctly in the jax interface."""
        from jax import numpy as jnp

        time = jnp.array(time)
        coeffs = jnp.array([1.23, -0.45])
        terms = [qp.PauliX(0), qp.PauliZ(0)]

        dev = qp.device("reference.qubit", wires=2)

        @qp.qnode(dev)
        def circ(time, coeffs):
            h = qp.dot(coeffs, terms)
            qp.TrotterProduct(h, time, n=2, order=2)
            return qp.state()

        initial_state = jnp.array([1.0, 0.0, 0.0, 0.0])

        expected_product_sequence = _generate_simple_decomp(coeffs, terms, time, order=2, n=2)

        expected_state = (
            reduce(
                lambda x, y: x @ y,
                [qp.matrix(op, wire_order=range(2)) for op in expected_product_sequence],
            )
            @ initial_state
        )

        state = circ(time, coeffs)
        assert allclose(expected_state, state)


    @pytest.mark.jax
    @pytest.mark.parametrize("time", (0.5, 1, 2))
    def test_jaxjit_execute(self, time):
        """Test that the gate executes correctly in the jax interface with jit."""
        import jax
        from jax import numpy as jnp

        time = jnp.array(time)
        c1 = jnp.array(1.23)
        c2 = jnp.array(-0.45)
        terms = [qp.PauliX(0), qp.PauliZ(0)]

        dev = qp.device("reference.qubit", wires=2)

        @jax.jit
        @qp.qnode(dev, interface="jax")
        def circ(time, c1, c2):
            h = qp.sum(
                qp.s_prod(c1, terms[0]),
                qp.s_prod(c2, terms[1]),
            )
            qp.TrotterProduct(h, time, n=2, order=2, check_hermitian=False)
            return qp.state()

        initial_state = jnp.array([1.0, 0.0, 0.0, 0.0])

        expected_product_sequence = _generate_simple_decomp([c1, c2], terms, time, order=2, n=2)

        expected_state = (
            reduce(
                lambda x, y: x @ y,
                [qp.matrix(op, wire_order=range(2)) for op in expected_product_sequence],
            )
            @ initial_state
        )

        state = circ(time, c1, c2)
        assert allclose(expected_state, state)


    @pytest.mark.torch
    @pytest.mark.parametrize("time", (0.5, 1, 2))
    def test_torch_execute(self, time):
        """Test that the gate executes correctly in the torch interface."""
        import torch

        time = torch.tensor(time, dtype=torch.complex64, requires_grad=True)
        coeffs = torch.tensor([1.23, -0.45], dtype=torch.complex64, requires_grad=True)
        terms = [qp.PauliX(0), qp.PauliZ(0)]

        dev = qp.device("reference.qubit", wires=2)

        @qp.qnode(dev)
        def circ(time, coeffs):
            h = qp.dot(coeffs, terms)
            qp.TrotterProduct(h, time, n=2, order=2)
            return qp.state()

        initial_state = torch.tensor([1.0, 0.0, 0.0, 0.0], dtype=torch.complex64)

        expected_product_sequence = _generate_simple_decomp(coeffs, terms, time, order=2, n=2)

        expected_state = (
            reduce(
                lambda x, y: x @ y,
                [qp.matrix(op, wire_order=range(2)) for op in expected_product_sequence],
            )
            @ initial_state
        )

        state = circ(time, coeffs)
        assert allclose(expected_state, state, atol=1e-5)  # float 32 precision issues


    @pytest.mark.autograd
    @pytest.mark.parametrize("time", (0.5, 1, 2))
    def test_autograd_execute(self, time):
        """Test that the gate executes correctly in the autograd interface."""
        time = qnp.array(time)
        coeffs = qnp.array([1.23, -0.45])
        terms = [qp.PauliX(0), qp.PauliZ(0)]

        dev = qp.device("reference.qubit", wires=2)

        @qp.qnode(dev)
        def circ(time, coeffs):
            h = qp.dot(coeffs, terms)
            qp.TrotterProduct(h, time, n=2, order=2)
            return qp.state()

        initial_state = qnp.array([1.0, 0.0, 0.0, 0.0])

        expected_product_sequence = _generate_simple_decomp(coeffs, terms, time, order=2, n=2)

        expected_state = (
            reduce(
                lambda x, y: x @ y,
                [qp.matrix(op, wire_order=range(2)) for op in expected_product_sequence],
            )
            @ initial_state
        )

        state = circ(time, coeffs)
        assert qnp.allclose(expected_state, state)


    @pytest.mark.autograd
    @pytest.mark.parametrize("order, n", ((1, 1), (1, 2), (2, 1), (4, 1)))
    def test_autograd_gradient(self, order, n):
        """Test that the gradient is computed correctly"""
        time = qnp.array(1.5)
        coeffs = qnp.array([1.23, -0.45])
        terms = [qp.PauliX(0), qp.PauliZ(0)]

        dev = qp.device("reference.qubit", wires=1)

        @qp.qnode(dev)
        def circ(time, coeffs):
            h = qp.dot(coeffs, terms)
            qp.TrotterProduct(h, time, n=n, order=order)
            return qp.expval(qp.Hadamard(0))

        @qp.qnode(dev)
        def reference_circ(time, coeffs):
            decomp = _generate_simple_decomp(coeffs, terms, time, order, n)

            for op in decomp[::-1]:
                qp.apply(op)

            return qp.expval(qp.Hadamard(0))

        measured_time_grad, measured_coeff_grad = qp.grad(circ)(time, coeffs)
        reference_time_grad, reference_coeff_grad = qp.grad(reference_circ)(time, coeffs)
        assert allclose(measured_time_grad, reference_time_grad)
        assert allclose(measured_coeff_grad, reference_coeff_grad)


    @pytest.mark.jax
    @pytest.mark.parametrize("order, n", ((1, 1), (1, 2), (2, 1), (4, 1)))
    def test_jax_gradient(self, order, n):
        """Test that the gradient is computed correctly"""
        import jax
        from jax import numpy as jnp

        time = jnp.array(1.5)
        coeffs = jnp.array([1.23, -0.45])
        terms = [qp.PauliX(0), qp.PauliZ(0)]

        dev = qp.device("reference.qubit", wires=1)

        @qp.qnode(dev)
        def circ(time, coeffs):
            h = qp.dot(coeffs, terms)
            qp.TrotterProduct(h, time, n=n, order=order)
            return qp.expval(qp.Hadamard(0))

        @qp.qnode(dev)
        def reference_circ(time, coeffs):
            decomp = _generate_simple_decomp(coeffs, terms, time, order, n)

            for op in decomp[::-1]:
                qp.apply(op)

            return qp.expval(qp.Hadamard(0))

        measured_time_grad, measured_coeff_grad = jax.grad(circ, argnums=[0, 1])(time, coeffs)
        reference_time_grad, reference_coeff_grad = jax.grad(reference_circ, argnums=[0, 1])(
            time, coeffs
        )
        assert allclose(measured_time_grad, reference_time_grad)
        assert allclose(measured_coeff_grad, reference_coeff_grad)
