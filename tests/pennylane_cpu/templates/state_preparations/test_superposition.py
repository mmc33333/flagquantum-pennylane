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
Unit tests for the Superposition template.
"""


import numpy as np
import pytest


import pennylane as qp
from pennylane import numpy as pnp


PROBS_BASES = [
    (
        [0.1, 0.2, 0.3, 0.2, 0.2],
        [
            [0, 0, 0, 0, 0],
            [0, 1, 0, 1, 1],
            [0, 0, 0, 0, 1],
            [0, 0, 0, 1, 0],
            [1, 1, 0, 1, 1],
        ],
    ),
    (
        [0.1, 0.05, 0.25, 0.6],
        [
            [0, 0, 0, 0],
            [0, 1, 1, 1],
            [0, 0, 0, 1],
            [1, 1, 1, 1],
        ],
    ),
    (
        [0.1, 0.2, 0.3, 0.2, 0.2],
        [
            [0, 1, 1, 1, 0],
            [1, 1, 0, 1, 1],
            [0, 0, 0, 0, 1],
            [0, 0, 0, 1, 0],
            [1, 0, 0, 1, 1],
        ],
    ),
    ([0.1, 0.9], [[0, 0, 0, 0, 0, 0, 0], [0, 1, 0, 1, 1, 1, 1]]),
]


class TestSuperposition:
    """Test the Superposition template."""


    @pytest.mark.parametrize("probs, bases", PROBS_BASES)
    def test_correct_output(self, probs, bases):
        """Test the correct output of the Superposition template."""

        dev = qp.device("flagquantum.qubit")

        @qp.qnode(dev)
        def circuit():
            qp.Superposition(
                np.sqrt(probs), bases=bases, wires=range(len(bases[0])), work_wire=len(bases[0])
            )
            return qp.probs(range(len(bases[0])))

        output = circuit()
        for i, base in enumerate(bases):
            dec = int("".join(map(str, base)), 2)
            assert np.isclose(output[dec], probs[i])


    @pytest.mark.parametrize(
        "state_vector",
        [
            pnp.array([0.70710678, 0.70710678], requires_grad=True),
            pnp.array([0.70710678, 0.70710678j], requires_grad=True),
        ],
    )
    def test_gradient_evaluated(self, state_vector):
        """Test that the gradient is successfully calculated for a simple example. This test only
        checks that the gradient is calculated without an error."""
        dev = qp.device("flagquantum.qubit", wires=2)

        @qp.qnode(dev)
        def circuit(state_vector):
            qp.Superposition(state_vector, bases=[[1], [0]], wires=range(1), work_wire=1)
            return qp.expval(qp.PauliZ(0))

        qp.grad(circuit)(state_vector)


@pytest.mark.parametrize(
    "probs, bases",
    [
        (
            [0.1, 0.2, 0.3, 0.2, 0.2],
            [
                [0, 0, 0, 0, 0],
                [0, 1, 0, 1, 1],
                [0, 0, 0, 0, 1],
                [0, 0, 0, 1, 0],
                [1, 1, 0, 1, 1],
            ],
        ),
        (
            [0.1, 0.2, 0.3, 0.2, 0.2],
            [
                [0, 1, 1, 1, 0],
                [1, 1, 0, 1, 1],
                [0, 0, 0, 0, 1],
                [0, 0, 0, 1, 0],
                [1, 0, 0, 1, 1],
            ],
        ),
        ([0.1, 0.9], [[0, 0, 0, 0, 0, 0, 0], [0, 1, 0, 1, 1, 1, 1]]),
    ],
)
class TestInterfaces:
    """Test that the Superposition template ensures the compatibility with
    interfaces"""


    @pytest.mark.jax
    def test_jax(self, probs, bases):
        """Test that Superposition can be correctly used with the JAX interface."""
        from jax import numpy as jnp

        probs = jnp.array(probs)

        dev = qp.device("flagquantum.qubit")

        @qp.qnode(dev)
        def circuit():
            qp.Superposition(
                jnp.sqrt(probs), bases=bases, wires=range(len(bases[0])), work_wire=len(bases[0])
            )
            return qp.probs(range(len(bases[0])))

        output = circuit()
        for i, base in enumerate(bases):
            dec = int("".join(map(str, base)), 2)
            assert jnp.isclose(output[dec], probs[i])


    @pytest.mark.jax
    def test_jax_jit(self, probs, bases):
        """Test that Superposition can be correctly used with the JAX-JIT interface."""
        import jax
        from jax import numpy as jnp

        probs = jnp.array(probs)

        dev = qp.device("flagquantum.qubit")

        @jax.jit
        @qp.qnode(dev)
        def circuit():
            qp.Superposition(
                jnp.sqrt(probs), bases=bases, wires=range(len(bases[0])), work_wire=len(bases[0])
            )
            return qp.probs(range(len(bases[0])))

        output = circuit()
        for i, base in enumerate(bases):
            dec = int("".join(map(str, base)), 2)
            assert jnp.isclose(output[dec], probs[i])


    @pytest.mark.torch
    def test_torch(self, probs, bases):
        """Test that Superposition can be correctly used with the Torch interface."""
        import torch

        probs = torch.tensor(probs, dtype=torch.float64)

        dev = qp.device("flagquantum.qubit")

        @qp.qnode(dev)
        def circuit():
            qp.Superposition(
                torch.sqrt(probs), bases=bases, wires=range(len(bases[0])), work_wire=len(bases[0])
            )
            return qp.probs(range(len(bases[0])))

        output = circuit()
        for i, base in enumerate(bases):
            dec = int("".join(map(str, base)), 2)
            assert qp.math.isclose(output[dec], probs[i])
