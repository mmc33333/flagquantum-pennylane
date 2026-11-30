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
Tests for the QAOAEmbedding template.
"""


import numpy as np
import pytest


import pennylane as qp
from pennylane import numpy as pnp


@pytest.mark.system
class TestCorrectness:
    """Tests the correctness of the template in a qnode."""


    def test_state_zero_weights(self, qubit_device, n_subsystems, tol):
        """Checks the state is correct if the weights are zero."""

        features = [np.pi, np.pi / 2, np.pi / 4, 0]
        if n_subsystems == 1:
            shp = (1, 1)
        elif n_subsystems == 2:
            shp = (1, 3)
        else:
            shp = (1, 2 * n_subsystems)

        weights = np.zeros(shape=shp)

        @qp.qnode(qubit_device)
        def circuit(x=None):
            qp.QAOAEmbedding(features=x, weights=weights, wires=range(n_subsystems))
            return [qp.expval(qp.PauliZ(i)) for i in range(n_subsystems)]

        res = circuit(x=features[:n_subsystems])
        target = [1, -1, 0, 1, 1]
        assert np.allclose(res, target[:n_subsystems], atol=tol, rtol=0)


    @pytest.mark.parametrize(
        "weights, target",
        [([[np.pi, 0, 0]], [1, 1]), ([[np.pi / 2, 0, 0]], [0, 0]), ([[0, 0, 0]], [-1, -1])],
    )
    def test_output_zz(self, weights, target, tol):
        """Checks the output if the features and entangler weights are nonzero,
        which makes the circuit only depend on the ZZ gate."""

        dev = qp.device("flagquantum.qubit", wires=2)

        @qp.qnode(dev)
        def circuit(x=None):
            qp.QAOAEmbedding(features=x, weights=weights, wires=range(2))
            return [qp.expval(qp.PauliZ(i)) for i in range(2)]

        res = circuit(x=[np.pi / 2, np.pi / 2])

        assert np.allclose(res, target, atol=tol, rtol=0)


    @pytest.mark.parametrize(
        "n_wires, features, weights, target",
        [
            (2, [0], [[0, 0, np.pi / 2]], [1, 0]),
            (3, [0, 0], [[0, 0, 0, 0, 0, np.pi / 2]], [1, 1, 0]),
        ],
    )
    def test_state_more_qubits_than_features(self, n_wires, features, weights, target, tol):
        """Checks the state is correct if there are more qubits than features."""

        dev = qp.device("flagquantum.qubit", wires=n_wires)

        @qp.qnode(dev)
        def circuit(x=None):
            qp.QAOAEmbedding(features=x, weights=weights, wires=range(n_wires), local_field="Z")
            return [qp.expval(qp.PauliZ(i)) for i in range(n_wires)]

        res = circuit(x=features)
        assert np.allclose(res, target, atol=tol, rtol=0)


    def test_custom_wire_labels(self, tol):
        """Test that template can deal with non-numeric, nonconsecutive wire labels."""
        weights = np.random.random(size=(1, 6))
        features = np.random.random(size=(3,))

        dev = qp.device("flagquantum.qubit", wires=3)
        dev2 = qp.device("flagquantum.qubit", wires=["z", "a", "k"])

        @qp.qnode(dev)
        def circuit():
            qp.QAOAEmbedding(features, weights, wires=range(3))
            return qp.expval(qp.Identity(0)), qp.state()

        @qp.qnode(dev2)
        def circuit2():
            qp.QAOAEmbedding(features, weights, wires=["z", "a", "k"])
            return qp.expval(qp.Identity("z")), qp.state()

        res1, state1 = circuit()
        res2, state2 = circuit2()

        assert np.allclose(res1, res2, atol=tol, rtol=0)
        assert np.allclose(state1, state2, atol=tol, rtol=0)


class TestInputs:
    """Test inputs and pre-processing."""


    def test_exception_wrongrot(self):
        """Verifies exception raised if the rotation strategy is unknown."""

        n_wires = 1
        weights = np.zeros(shape=(1, 1))
        dev = qp.device("flagquantum.qubit", wires=n_wires)

        @qp.qnode(dev)
        def circuit(x=None):
            qp.QAOAEmbedding(features=x, weights=weights, wires=range(n_wires), local_field="A")
            return [qp.expval(qp.PauliZ(i)) for i in range(n_wires)]

        with pytest.raises(ValueError, match="did not recognize"):
            circuit(x=[1])


    def test_exception_fewer_qubits_than_features(self):
        """Verifies that exception raised if there are fewer
        wires than features."""

        features = [0, 0, 0, 0]
        n_wires = 1
        weights = np.zeros(shape=(1, 2 * n_wires))
        dev = qp.device("flagquantum.qubit", wires=n_wires)

        @qp.qnode(dev)
        def circuit(x=None):
            qp.QAOAEmbedding(features=x, weights=weights, wires=range(n_wires))
            return [qp.expval(qp.PauliZ(i)) for i in range(n_wires)]

        with pytest.raises(ValueError, match="Features must be of "):
            circuit(x=features)


    @pytest.mark.parametrize("shape", [(2, 1, 5), (3, 2, 1)])
    def test_exception_wrong_feature_shape(self, shape):
        """Verifies that exception is raised if the shape of features is incorrect."""
        n_wires = 1
        weights = np.zeros(shape=(1, 1))
        features = np.zeros(shape=shape)
        dev = qp.device("flagquantum.qubit", wires=n_wires)

        @qp.qnode(dev)
        def circuit():
            qp.QAOAEmbedding(features, weights, wires=range(n_wires))
            return [qp.expval(qp.PauliZ(i)) for i in range(n_wires)]

        with pytest.raises(ValueError, match="Features must be a one-dimensional"):
            circuit()


    @pytest.mark.parametrize(
        "weights, n_wires",
        [
            (np.zeros(shape=(1, 2)), 1),
            (np.zeros(shape=(1, 4)), 2),
            (np.zeros(shape=(1, 3)), 3),
        ],
    )
    def test_exception_wrong_weight_shape(self, weights, n_wires):
        """Verifies that exception is raised if the shape of weights is incorrect."""
        features = np.zeros(shape=(n_wires,))
        dev = qp.device("flagquantum.qubit", wires=n_wires)

        @qp.qnode(dev)
        def circuit():
            qp.QAOAEmbedding(features, weights, wires=range(n_wires))
            return qp.expval(qp.PauliZ(0))

        with pytest.raises(ValueError, match="Weights tensor must be of shape"):
            circuit()


    @pytest.mark.parametrize(
        "weights, n_wires",
        [
            (np.zeros(shape=(2, 3, 1, 2)), 1),
            (np.zeros(shape=(4,)), 2),
        ],
    )
    def test_exception_wrong_weight_ndim(self, weights, n_wires):
        """Verifies that exception is raised if the shape of weights is incorrect."""
        features = np.zeros(shape=(n_wires,))
        dev = qp.device("flagquantum.qubit", wires=n_wires)

        @qp.qnode(dev)
        def circuit():
            qp.QAOAEmbedding(features, weights, wires=range(n_wires))
            return qp.expval(qp.PauliZ(0))

        with pytest.raises(ValueError, match="Weights must be a two-dimensional tensor or three"):
            circuit()


def circuit_template(features, weights):
    qp.QAOAEmbedding(features, weights, range(2))
    return qp.expval(qp.PauliZ(0))


def circuit_decomposed(features, weights):
    qp.RX(features[0], wires=0)
    qp.RX(features[1], wires=1)
    qp.MultiRZ(weights[0, 0], wires=[0, 1])
    qp.RY(weights[0, 1], wires=0)
    qp.RY(weights[0, 2], wires=1)
    qp.RX(features[0], wires=0)
    qp.RX(features[1], wires=1)
    return qp.expval(qp.PauliZ(0))


class TestInterfaces:
    """Tests that the template is compatible with all interfaces, including the computation
    of gradients."""


    @pytest.mark.autograd
    def test_autograd(self, tol):
        """Tests the autograd interface."""

        features = np.random.random(size=(2,))
        features = pnp.array(features, requires_grad=True)

        weights = np.random.random(size=(1, 3))
        weights = pnp.array(weights, requires_grad=True)

        dev = qp.device("flagquantum.qubit", wires=2)

        circuit = qp.QNode(circuit_template, dev)
        circuit2 = qp.QNode(circuit_decomposed, dev)

        res = circuit(features, weights)
        res2 = circuit2(features, weights)
        assert qp.math.allclose(res, res2, atol=tol, rtol=0)

        grad_fn = qp.grad(circuit)
        grads = grad_fn(features, weights)

        grad_fn2 = qp.grad(circuit2)
        grads2 = grad_fn2(features, weights)

        assert np.allclose(grads[0], grads2[0], atol=tol, rtol=0)
        assert np.allclose(grads[1], grads2[1], atol=tol, rtol=0)


    @pytest.mark.jax
    def test_jax(self, tol):
        """Tests the jax interface."""

        import jax
        import jax.numpy as jnp

        features = jnp.array(np.random.random(size=(2,)))
        weights = jnp.array(np.random.random(size=(1, 3)))

        dev = qp.device("flagquantum.qubit", wires=2)

        circuit = qp.QNode(circuit_template, dev)
        circuit2 = qp.QNode(circuit_decomposed, dev)

        res = circuit(features, weights)
        res2 = circuit2(features, weights)
        assert qp.math.allclose(res, res2, atol=tol, rtol=0)

        grad_fn = jax.grad(circuit)
        grads = grad_fn(features, weights)

        grad_fn2 = jax.grad(circuit2)
        grads2 = grad_fn2(features, weights)

        assert np.allclose(grads[0], grads2[0], atol=tol, rtol=0)
        assert np.allclose(grads[1], grads2[1], atol=tol, rtol=0)


    @pytest.mark.jax
    def test_jax_jit(self, tol):
        """Tests the jax interface."""

        import jax
        import jax.numpy as jnp

        features = jnp.array(np.random.random(size=(2,)))
        weights = jnp.array(np.random.random(size=(1, 3)))

        dev = qp.device("flagquantum.qubit", wires=2)

        circuit = qp.QNode(circuit_template, dev)
        circuit2 = jax.jit(circuit)

        res = circuit(features, weights)
        res2 = circuit2(features, weights)
        assert qp.math.allclose(res, res2, atol=tol, rtol=0)

        grad_fn = jax.grad(circuit)
        grads = grad_fn(features, weights)

        grad_fn2 = jax.grad(circuit2)
        grads2 = grad_fn2(features, weights)

        assert qp.math.allclose(grads, grads2, atol=tol, rtol=0)


    @pytest.mark.torch
    def test_torch(self, tol):
        """Tests the torch interface."""

        import torch

        features = torch.tensor(np.random.random(size=(2,)), requires_grad=True)
        weights = torch.tensor(np.random.random(size=(1, 3)), requires_grad=True)

        dev = qp.device("flagquantum.qubit", wires=2)

        circuit = qp.QNode(circuit_template, dev)
        circuit2 = qp.QNode(circuit_decomposed, dev)

        res = circuit(features, weights)
        res2 = circuit2(features, weights)
        assert qp.math.allclose(res, res2, atol=tol, rtol=0)

        res = circuit(features, weights)
        res.backward()
        grads = [features.grad, weights.grad]

        res2 = circuit2(features, weights)
        res2.backward()
        grads2 = [features.grad, weights.grad]

        assert np.allclose(grads[0], grads2[0], atol=tol, rtol=0)
        assert np.allclose(grads[1], grads2[1], atol=tol, rtol=0)
