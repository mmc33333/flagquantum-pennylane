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
Tests for the k-UpCCGSD template.
"""


import numpy as np
import pytest


import pennylane as qp


class TestDecomposition:
    """Test that the template defines the correct decomposition."""


    def test_custom_wire_labels(self, tol):
        """Test that template can deal with non-numeric, nonconsecutive wire labels."""

        weights = np.random.random(size=(1, 6))

        dev = qp.device("flagquantum.qubit", wires=4)
        dev2 = qp.device("flagquantum.qubit", wires=["z", "a", "k", "e"])

        @qp.qnode(dev)
        def circuit():
            qp.kUpCCGSD(
                weights,
                wires=range(4),
                k=1,
                delta_sz=0,
                init_state=np.array([0, 1, 0, 1]),
            )
            return qp.expval(qp.Identity(0)), qp.state()

        @qp.qnode(dev2)
        def circuit2():
            qp.kUpCCGSD(
                weights,
                wires=["z", "a", "k", "e"],
                k=1,
                delta_sz=0,
                init_state=np.array([0, 1, 0, 1]),
            )
            return qp.expval(qp.Identity("z")), qp.state()

        res1, state1 = circuit()
        res2, state2 = circuit2()

        assert np.allclose(res1, res2, atol=tol, rtol=0)
        assert np.allclose(state1, state2, atol=tol, rtol=0)


    @pytest.mark.parametrize(
        ("num_wires", "k", "exp_state"),
        [
            (
                4,
                4,
                qp.math.array(
                    [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0]
                ),
            ),
            (
                6,
                6,
                qp.math.array(
                    [
                        0.0,
                        0.0,
                        0.0,
                        0.0,
                        0.0,
                        0.0,
                        0.0,
                        0.0,
                        0.0,
                        0.0,
                        0.0,
                        -0.15774685,
                        0.0,
                        0.0,
                        0.07080115,
                        0.0,
                        0.0,
                        0.0,
                        0.0,
                        0.0,
                        0.0,
                        0.0,
                        0.0,
                        0.0,
                        0.0,
                        0.0,
                        -0.17771614,
                        0.0,
                        0.0,
                        0.0,
                        0.0,
                        0.0,
                        0.0,
                        0.0,
                        0.0,
                        -0.60887963,
                        0.0,
                        0.0,
                        0.273282,
                        0.0,
                        0.0,
                        -0.09556586,
                        0.0,
                        0.0,
                        -0.0428926,
                        0.0,
                        0.0,
                        0.0,
                        0.0,
                        0.0,
                        0.68595815,
                        0.0,
                        0.0,
                        0.0,
                        0.0,
                        0.0,
                        0.10766361,
                        0.0,
                        0.0,
                        0.0,
                        0.0,
                        0.0,
                        0.0,
                        0.0,
                    ]
                ),
            ),
        ],
    )
    def test_k_layers_upccgsd(self, num_wires, k, exp_state, tol):
        """Test that the k-UpCCGSD template with multiple layers works correctly asserting the prepared state."""

        wires = range(num_wires)

        shape = qp.kUpCCGSD.shape(k=k, n_wires=num_wires, delta_sz=0)
        weight = np.pi / 2 * qp.math.ones(shape)

        dev = qp.device("flagquantum.qubit", wires=wires)

        init_state = qp.math.array([1 if x < num_wires // 2 else 0 for x in wires])

        @qp.qnode(dev)
        def circuit(weight):
            qp.kUpCCGSD(weight, wires=wires, k=k, delta_sz=0, init_state=init_state)
            return qp.state()

        res = circuit(weight)

        assert qp.math.allclose(res, exp_state, atol=tol)


class TestInputs:  # pylint: disable=too-few-public-methods
    """Test inputs and pre-processing."""


    @pytest.mark.parametrize(
        ("weights", "wires", "k", "delta_sz", "init_state", "msg_match"),
        [
            (
                np.array([[0.55, 0.72, 0.6, 0.54, 0.42, 0.65]]),
                [0, 1, 2],
                1,
                0,
                np.array([1, 1, 0, 0]),
                "Requires at least four wires",
            ),
            (
                np.array([[0.55, 0.72, 0.6, 0.54, 0.42, 0.65]]),
                [0, 1, 2, 3, 4],
                1,
                0,
                np.array([1, 1, 0, 0]),
                "Requires even number of wires",
            ),
            (
                np.array([[0.55, 0.72, 0.6, 0.54, 0.42, 0.65]]),
                [0, 1, 2, 3],
                0,
                0,
                np.array([1, 1, 0, 0]),
                "Requires k to be at least 1",
            ),
            (
                np.array([[0.55, 0.72, 0.6, 0.54, 0.42, 0.65]]),
                [0, 1, 2, 3],
                1,
                -2,
                np.array([1, 1, 0, 0]),
                "Requires delta_sz to be one of ±1 or 0",
            ),
            (
                np.array([-2.8, 1.6]),
                [0, 1, 2, 3],
                1,
                0,
                np.array([1, 1, 0, 0]),
                "Weights tensor must be of",
            ),
            (
                np.array([-2.8, 1.6]),
                [0, 1, 2, 3, 4, 5],
                2,
                -1,
                np.array([1, 1, 0, 0]),
                "Weights tensor must be of",
            ),
            (
                np.array([[0.55, 0.72, 0.6, 0.54, 0.42, 0.65]]),
                [0, 1, 2, 3],
                1,
                0,
                np.array([1.4, 1.3, 0.0, 0.0]),
                "Elements of 'init_state' must be integers",
            ),
            (
                np.array([[0.55, 0.72, 0.6, 0.54, 0.42, 0.65]]),
                [0, 1, 2, 3],
                1,
                0,
                None,
                "Requires `init_state` to be provided",
            ),
        ],
    )
    # pylint: disable-next=too-many-arguments
    def test_kupccgsd_exceptions(self, wires, weights, k, delta_sz, init_state, msg_match):
        """Test that k-UpCCGSD throws an exception if the parameters have illegal
        shapes, types or values."""

        dev = qp.device("flagquantum.qubit", wires=len(wires))

        @qp.qnode(dev)
        def circuit():
            qp.kUpCCGSD(
                weights=weights,
                wires=wires,
                k=k,
                delta_sz=delta_sz,
                init_state=init_state,
            )
            return qp.expval(qp.PauliZ(0))

        with pytest.raises(ValueError, match=msg_match):
            circuit()


def circuit_template(weights):
    qp.kUpCCGSD(
        weights,
        wires=range(4),
        k=1,
        delta_sz=0,
        init_state=np.array([1, 1, 0, 0]),
    )
    return qp.expval(qp.PauliZ(0))


def circuit_decomposed(weights):
    qp.BasisState(np.array([1, 1, 0, 0]), wires=[0, 1, 2, 3])
    qp.FermionicDoubleExcitation(weights[0][4], wires1=[0, 1], wires2=[2, 3])
    qp.FermionicDoubleExcitation(weights[0][5], wires1=[2, 3], wires2=[0, 1])
    qp.FermionicSingleExcitation(weights[0][0], wires=[0, 1, 2])
    qp.FermionicSingleExcitation(weights[0][1], wires=[1, 2, 3])
    qp.FermionicSingleExcitation(weights[0][2], wires=[2, 1, 0])
    qp.FermionicSingleExcitation(weights[0][3], wires=[3, 2, 1])
    return qp.expval(qp.PauliZ(0))


class TestInterfaces:
    """Test that the template is compatible with all interfaces, including the computation
    of gradients."""


    def test_list_and_tuples(self, tol):
        """Test common iterables as inputs."""

        dev = qp.device("flagquantum.qubit", wires=4)

        circuit = qp.QNode(circuit_template, dev)
        circuit2 = qp.QNode(circuit_decomposed, dev)

        weights = [[0.55, 0.72, 0.6, 0.54, 0.42, 0.65]]
        res = circuit(weights)
        res2 = circuit2(weights)
        assert qp.math.allclose(res, res2, atol=tol, rtol=0)

        weights_tuple = [(0.55, 0.72, 0.6, 0.54, 0.42, 0.65)]
        res = circuit(weights_tuple)
        res2 = circuit2(weights_tuple)

        assert qp.math.allclose(res, res2, atol=tol, rtol=0)


    @pytest.mark.autograd
    def test_autograd(self, tol):
        """Test the autograd interface."""

        weights = qp.numpy.random.random(size=(1, 6), requires_grad=True)

        dev = qp.device("flagquantum.qubit", wires=4)

        circuit = qp.QNode(circuit_template, dev)
        circuit2 = qp.QNode(circuit_decomposed, dev)

        res = circuit(weights)
        res2 = circuit2(weights)
        assert qp.math.allclose(res, res2, atol=tol, rtol=0)

        grad_fn = qp.grad(circuit)
        grads = grad_fn(weights)

        grad_fn2 = qp.grad(circuit2)
        grads2 = grad_fn2(weights)

        assert np.allclose(grads, grads2, atol=tol, rtol=0)


    @pytest.mark.jax
    def test_jax(self, tol):
        """Test the jax interface."""

        import jax
        import jax.numpy as jnp

        weights = jnp.array(np.random.random(size=(1, 6)))

        dev = qp.device("flagquantum.qubit", wires=4)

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
        """Test the template compiles with JAX JIT."""

        import jax
        import jax.numpy as jnp

        weights = jnp.array(np.random.random(size=(1, 6)))

        dev = qp.device("flagquantum.qubit", wires=4)

        circuit = qp.QNode(circuit_template, dev)
        circuit2 = jax.jit(circuit)

        res = circuit(weights)
        res2 = circuit2(weights)
        assert qp.math.allclose(res, res2, atol=tol, rtol=0)

        grad_fn = jax.grad(circuit)
        grads = grad_fn(weights)

        grad_fn2 = jax.grad(circuit2)
        grads2 = grad_fn2(weights)

        assert qp.math.allclose(grads[0], grads2[0], atol=tol, rtol=0)


    @pytest.mark.torch
    def test_torch(self, tol):
        """Test the torch interface."""

        import torch

        weights = torch.tensor(np.random.random(size=(1, 6)), requires_grad=True)

        dev = qp.device("flagquantum.qubit", wires=4)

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


class TestGradient:  # pylint: disable=too-few-public-methods
    """Test that the parameter-shift rule for this template matches that of backprop."""


    def test_ps_rule_gradient(self, tol):
        """Test parameter-shift rule gradient."""

        dev = qp.device("flagquantum.qubit", wires=4)

        backprop_grad = qp.grad(qp.QNode(circuit_template, dev, diff_method="backprop"))
        ps_rule_grad = qp.grad(qp.QNode(circuit_template, dev, diff_method="parameter-shift"))

        weights = qp.numpy.array([0.55, 0.72, 0.6, 0.54, 0.42, 0.65], requires_grad=True).reshape(
            1, -1
        )
        res = backprop_grad(weights)
        res2 = ps_rule_grad(weights)
        assert qp.math.allclose(res, res2, atol=tol, rtol=0)
