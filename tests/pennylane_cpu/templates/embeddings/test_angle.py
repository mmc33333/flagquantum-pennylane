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
Tests for the AngleEmbedding template.
"""


import numpy as np
import pytest


import pennylane as qp
from pennylane import numpy as pnp


@pytest.mark.system
class TestCorrectness:
    """Tests the correctness of the template."""


    def test_state(self):
        """Checks the state produced using the rotation='X' strategy."""

        features = [np.pi / 2, np.pi / 2, np.pi / 4, 0]
        dev = qp.device("flagquantum.qubit", wires=4)

        @qp.qnode(dev)
        def circuit(x=None):
            qp.AngleEmbedding(features=x, wires=range(4), rotation="X")
            qp.PauliX(wires=0)
            qp.AngleEmbedding(features=x, wires=range(4), rotation="X")
            return [qp.expval(qp.PauliZ(i)) for i in range(4)]

        res = circuit(x=features)
        target = [1, -1, 0, 1]

        assert np.allclose(res, target)


    def test_fewer_features(self):
        """Tests fewer features than rotation gates."""

        features = [np.pi / 2, np.pi / 2, 0, np.pi / 2]

        dev = qp.device("flagquantum.qubit", wires=5)

        @qp.qnode(dev)
        def circuit(x=None):
            qp.AngleEmbedding(features=x, wires=range(5))
            return [qp.expval(qp.PauliZ(i)) for i in range(5)]

        res = circuit(x=features)
        target = [0, 0, 1, 0, 1]
        assert np.allclose(res, target)


    def test_custom_wire_labels(self, tol):
        """Test that template can deal with non-numeric, nonconsecutive wire labels."""
        features = np.random.random(size=(3,))

        dev = qp.device("flagquantum.qubit", wires=3)
        dev2 = qp.device("flagquantum.qubit", wires=["z", "a", "k"])

        @qp.qnode(dev)
        def circuit():
            qp.AngleEmbedding(features, wires=range(3))
            return qp.expval(qp.Identity(0)), qp.state()

        @qp.qnode(dev2)
        def circuit2():
            qp.AngleEmbedding(features, wires=["z", "a", "k"])
            return qp.expval(qp.Identity("z")), qp.state()

        res1, state1 = circuit()
        res2, state2 = circuit2()

        assert np.allclose(res1, res2, atol=tol, rtol=0)
        assert np.allclose(state1, state2, atol=tol, rtol=0)


class TestInputs:
    """Test inputs and pre-processing."""


    def test_exception_fewer_rotations(self):
        """Verifies that exception is raised if there are fewer
        rotation gates than features."""

        features = [0, 0, 1, 0]
        dev = qp.device("flagquantum.qubit", wires=3)

        @qp.qnode(dev)
        def circuit(x=None):
            qp.AngleEmbedding(features=x, wires=range(3))
            return qp.expval(qp.PauliZ(0))

        with pytest.raises(ValueError, match="Features must be of"):
            circuit(x=features)


    def test_exception_wrongrot(self):
        """Verifies that exception is raised if the
        rotation strategy is unknown."""

        dev = qp.device("flagquantum.qubit", wires=1)

        @qp.qnode(dev)
        def circuit(x=None):
            qp.AngleEmbedding(features=x, wires=range(1), rotation="A")
            return qp.expval(qp.PauliZ(0))

        with pytest.raises(ValueError, match="Rotation option"):
            circuit(x=[1])


def circuit_template(features):
    qp.AngleEmbedding(features, range(3))
    qp.CNOT(wires=[2, 1])
    qp.CNOT(wires=[1, 0])
    return qp.expval(qp.PauliZ(0))


def circuit_decomposed(features):
    qp.RX(features[0], wires=0)
    qp.RX(features[1], wires=1)
    qp.RX(features[2], wires=2)
    qp.CNOT(wires=[2, 1])
    qp.CNOT(wires=[1, 0])
    return qp.expval(qp.PauliZ(0))


class TestInterfaces:
    """Tests that the template is compatible with all interfaces, including the computation
    of gradients."""


    def test_list_and_tuples(self, tol):
        """Tests common iterables as inputs."""

        features = [1.0, 1.0, 1.0]

        dev = qp.device("flagquantum.qubit", wires=3)

        circuit = qp.QNode(circuit_template, dev)
        circuit2 = qp.QNode(circuit_decomposed, dev)

        res = circuit(features)
        res2 = circuit2(features)
        assert qp.math.allclose(res, res2, atol=tol, rtol=0)

        res = circuit(tuple(features))
        res2 = circuit2(tuple(features))
        assert qp.math.allclose(res, res2, atol=tol, rtol=0)


    @pytest.mark.autograd
    def test_autograd(self, tol):
        """Tests the autograd interface."""

        features = pnp.array([1.0, 1.0, 1.0], requires_grad=True)

        dev = qp.device("flagquantum.qubit", wires=3)

        circuit = qp.QNode(circuit_template, dev)
        circuit2 = qp.QNode(circuit_decomposed, dev)

        res = circuit(features)
        res2 = circuit2(features)
        assert qp.math.allclose(res, res2, atol=tol, rtol=0)

        grad_fn = qp.grad(circuit)
        grads = grad_fn(features)

        grad_fn2 = qp.grad(circuit2)
        grads2 = grad_fn2(features)

        assert np.allclose(grads[0], grads2[0], atol=tol, rtol=0)


    @pytest.mark.jax
    def test_jax(self, tol):
        """Tests the jax interface."""

        import jax
        import jax.numpy as jnp

        features = jnp.array([1.0, 1.0, 1.0])

        dev = qp.device("flagquantum.qubit", wires=3)

        circuit = qp.QNode(circuit_template, dev)
        circuit2 = qp.QNode(circuit_decomposed, dev)

        res = circuit(features)
        res2 = circuit2(features)
        assert qp.math.allclose(res, res2, atol=tol, rtol=0)

        grad_fn = jax.grad(circuit)
        grads = grad_fn(features)

        grad_fn2 = jax.grad(circuit2)
        grads2 = grad_fn2(features)

        assert np.allclose(grads[0], grads2[0], atol=tol, rtol=0)


    @pytest.mark.jax
    def test_jax_jit(self, tol):
        """Tests jit with the jax interface."""

        import jax
        import jax.numpy as jnp

        features = jnp.array([1.0, 1.0, 1.0])

        dev = qp.device("flagquantum.qubit", wires=3)

        circuit = qp.QNode(circuit_template, dev)
        circuit2 = jax.jit(circuit)

        res = circuit(features)
        res2 = circuit2(features)
        assert qp.math.allclose(res, res2, atol=tol, rtol=0)

        grad_fn = jax.grad(circuit)
        grads = grad_fn(features)

        grad_fn2 = jax.grad(circuit2)
        grads2 = grad_fn2(features)

        assert qp.math.allclose(grads, grads2, atol=tol, rtol=0)


    @pytest.mark.torch
    def test_torch(self, tol):
        """Tests the torch interface."""

        import torch

        features = torch.tensor([1.0, 1.0, 1.0], requires_grad=True)

        dev = qp.device("flagquantum.qubit", wires=3)

        circuit = qp.QNode(circuit_template, dev)
        circuit2 = qp.QNode(circuit_decomposed, dev)

        res = circuit(features)
        res2 = circuit2(features)
        assert qp.math.allclose(res, res2, atol=tol, rtol=0)

        res = circuit(features)
        res.backward()
        grads = [features.grad]

        res2 = circuit2(features)
        res2.backward()
        grads2 = [features.grad]

        assert np.allclose(grads[0], grads2[0], atol=tol, rtol=0)
