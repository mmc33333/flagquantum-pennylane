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
Unit tests for the ArbitraryStatePreparation template.
"""


import numpy as np
import pytest


import pennylane as qp
from pennylane import numpy as pnp


class TestDecomposition:
    """Tests that the template defines the correct decomposition."""


    def test_GHZ_generation(self, tol):
        """Test that the template prepares a GHZ state."""
        GHZ_state = np.array([1 / np.sqrt(2), 0, 0, 0, 0, 0, 0, 1 / np.sqrt(2)])

        weights = np.zeros(14)
        weights[13] = np.pi / 2

        @qp.qnode(qp.device("flagquantum.qubit"))
        def circuit(weights):
            qp.ArbitraryStatePreparation(weights, [0, 1, 2])
            return qp.expval(qp.PauliZ(0)), qp.state()

        _, state = circuit(weights)

        assert np.allclose(state, GHZ_state, atol=tol, rtol=0)


    def test_even_superposition_generation(self, tol):
        """Test that the template prepares an even superposition state."""
        even_superposition_state = np.ones(8) / np.sqrt(8)

        weights = np.zeros(14)
        weights[1] = np.pi / 2
        weights[3] = np.pi / 2
        weights[5] = np.pi / 2

        @qp.qnode(qp.device("flagquantum.qubit"))
        def circuit(weights):
            qp.ArbitraryStatePreparation(weights, [0, 1, 2])

            return qp.expval(qp.PauliZ(0)), qp.state()

        _, state = circuit(weights)

        assert np.allclose(state, even_superposition_state, atol=tol, rtol=0)


    def test_custom_wire_labels(self, tol):
        """Test that template can deal with non-numeric, nonconsecutive wire labels."""
        weights = np.random.random(size=2**4 - 2)

        dev = qp.device("flagquantum.qubit", wires=3)
        dev2 = qp.device("flagquantum.qubit", wires=["z", "a", "k"])

        @qp.qnode(dev)
        def circuit():
            qp.ArbitraryStatePreparation(weights, wires=range(3))
            return qp.expval(qp.Identity(0)), qp.state()

        @qp.qnode(dev2)
        def circuit2():
            qp.ArbitraryStatePreparation(weights, wires=["z", "a", "k"])
            return qp.expval(qp.Identity("z")), qp.state()

        res1, state1 = circuit()
        res2, state2 = circuit2()

        assert np.allclose(res1, res2, atol=tol, rtol=0)
        assert np.allclose(state1, state2, atol=tol, rtol=0)


class TestInputs:  # pylint: disable=too-few-public-methods
    """Test inputs and pre-processing."""


    def test_exception_wrong_dim(self):
        """Verifies that exception is raised if the
        number of dimensions of features is incorrect."""
        dev = qp.device("flagquantum.qubit", wires=3)

        @qp.qnode(dev)
        def circuit(weights):
            qp.ArbitraryStatePreparation(weights, wires=range(3))
            return qp.expval(qp.PauliZ(0))

        with pytest.raises(ValueError, match="Weights tensor must be of shape"):
            weights = np.zeros(12)
            circuit(weights)


def circuit_template(weights):
    qp.ArbitraryStatePreparation(weights, range(2))
    return qp.expval(qp.PauliZ(0))


def circuit_decomposed(weights):
    qp.PauliRot(weights[0], "XI", wires=[0, 1])
    qp.PauliRot(weights[1], "YI", wires=[0, 1])
    qp.PauliRot(weights[2], "IX", wires=[0, 1])
    qp.PauliRot(weights[3], "IY", wires=[0, 1])
    qp.PauliRot(weights[4], "XX", wires=[0, 1])
    qp.PauliRot(weights[5], "XY", wires=[0, 1])
    return qp.expval(qp.PauliZ(0))


class TestInterfaces:
    """Tests that the template is compatible with all interfaces, including the computation
    of gradients."""


    def test_list_and_tuples(self, tol):
        """Tests common iterables as inputs."""

        weights = [1] * 6

        dev = qp.device("flagquantum.qubit", wires=2)

        circuit = qp.QNode(circuit_template, dev)
        circuit2 = qp.QNode(circuit_decomposed, dev)

        res = circuit(weights)
        res2 = circuit2(weights)

        assert qp.math.allclose(res, res2, atol=tol, rtol=0)

        weights_tuple = tuple(weights)
        res = circuit(weights_tuple)
        res2 = circuit2(weights_tuple)
        assert qp.math.allclose(res, res2, atol=tol, rtol=0)


    @pytest.mark.autograd
    def test_autograd(self, tol):
        """Tests the autograd interface."""

        weights = np.random.random(size=(6,))
        weights = pnp.array(weights, requires_grad=True)

        dev = qp.device("flagquantum.qubit", wires=2)

        circuit = qp.QNode(circuit_template, dev)
        circuit2 = qp.QNode(circuit_decomposed, dev)

        res = circuit(weights)
        res2 = circuit2(weights)
        assert qp.math.allclose(res, res2, atol=tol, rtol=0)

        grad_fn = qp.grad(circuit)
        grads = grad_fn(weights)

        grad_fn2 = qp.grad(circuit2)
        grads2 = grad_fn2(weights)

        assert np.allclose(grads[0], grads2[0], atol=tol, rtol=0)


    @pytest.mark.jax
    def test_jax(self, tol):
        """Tests the jax interface."""

        import jax
        import jax.numpy as jnp

        weights = jnp.array(np.random.random(size=(6,)))

        dev = qp.device("flagquantum.qubit", wires=2)

        circuit = qp.QNode(circuit_template, dev)
        circuit2 = qp.QNode(circuit_decomposed, dev)

        res = circuit(weights)
        res2 = circuit2(weights)
        assert qp.math.allclose(res, res2, atol=tol, rtol=0)

        grad_fn = jax.grad(circuit)
        grads = grad_fn(weights)

        grad_fn2 = jax.grad(circuit2)
        grads2 = grad_fn2(weights)

        assert np.allclose(grads[0], grads2[0], atol=tol, rtol=0)


    @pytest.mark.jax
    def test_jax_jit(self, tol):
        """Tests jit within the jax interface."""

        import jax
        import jax.numpy as jnp

        weights = jnp.array(np.random.random(size=(6,)))

        dev = qp.device("flagquantum.qubit", wires=2)

        circuit = qp.QNode(circuit_template, dev)
        circuit2 = jax.jit(circuit)

        res = circuit(weights)
        res2 = circuit2(weights)
        assert qp.math.allclose(res, res2, atol=tol, rtol=0)

        grad_fn = jax.grad(circuit)
        grads = grad_fn(weights)

        grad_fn2 = jax.grad(circuit2)
        grads2 = grad_fn2(weights)

        assert qp.math.allclose(grads, grads2, atol=tol, rtol=0)


    @pytest.mark.torch
    def test_torch(self, tol):
        """Tests the torch interface."""

        import torch

        weights = torch.tensor(np.random.random(size=(6,)), requires_grad=True)

        dev = qp.device("flagquantum.qubit", wires=2)

        circuit = qp.QNode(circuit_template, dev)
        circuit2 = qp.QNode(circuit_decomposed, dev)

        res = circuit(weights)
        res2 = circuit2(weights)
        assert qp.math.allclose(res, res2, atol=tol, rtol=0)

        res = circuit(weights)
        res.backward()
        grads = [weights.grad]

        res2 = circuit2(weights)
        res2.backward()
        grads2 = [weights.grad]

        assert np.allclose(grads[0], grads2[0], atol=tol, rtol=0)
