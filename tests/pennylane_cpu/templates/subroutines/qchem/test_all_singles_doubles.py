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
Tests for the AllSinglesDoubles template.
"""


import numpy as np
import pytest


import pennylane as qp
from pennylane import numpy as pnp


class TestDecomposition:
    """Tests that the template defines the correct decomposition."""


    def test_custom_wire_labels(self, tol):
        """Test that template can deal with non-numeric, nonconsecutive wire labels."""

        weights = [0.1, 0.2]
        dev = qp.device("flagquantum.qubit", wires=4)
        dev2 = qp.device("flagquantum.qubit", wires=["z", "a", "k", "e"])

        @qp.qnode(dev)
        def circuit():
            qp.AllSinglesDoubles(
                weights,
                wires=range(4),
                hf_state=np.array([1, 1, 0, 0]),
                singles=[[0, 1]],
                doubles=[[0, 1, 2, 3]],
            )
            return qp.expval(qp.Identity(0)), qp.state()

        @qp.qnode(dev2)
        def circuit2():
            qp.AllSinglesDoubles(
                weights,
                wires=["z", "a", "k", "e"],
                hf_state=np.array([1, 1, 0, 0]),
                singles=[["z", "a"]],
                doubles=[["z", "a", "k", "e"]],
            )
            return qp.expval(qp.Identity("z")), qp.state()

        res1, state1 = circuit()
        res2, state2 = circuit2()

        assert np.allclose(res1, res2, atol=tol, rtol=0)
        assert np.allclose(state1, state2, atol=tol, rtol=0)


class TestInputs:  # pylint: disable=too-few-public-methods
    """Test inputs and pre-processing."""


    @pytest.mark.parametrize(
        ("weights", "wires", "singles", "doubles", "hf_state", "msg_match"),
        [
            (
                np.array([-2.8]),
                range(4),
                [[0, 2]],
                None,
                np.array([1.2, 1, 0, 0]),
                "Elements of 'hf_state' must be integers",
            ),
            (
                np.array([-2.8]),
                range(4),
                None,
                None,
                np.array([1, 1, 0, 0]),
                "'singles' and 'doubles' lists can not be both empty",
            ),
            (
                np.array([-2.8]),
                range(4),
                [],
                [],
                np.array([1, 1, 0, 0]),
                "'singles' and 'doubles' lists can not be both empty",
            ),
            (
                np.array([-2.8]),
                range(4),
                None,
                [[0, 1, 2, 3, 4]],
                np.array([1, 1, 0, 0]),
                "Expected all entries of 'doubles' to be of size 4",
            ),
            (
                np.array([-2.8]),
                range(4),
                [[0, 2, 3]],
                None,
                np.array([1, 1, 0, 0]),
                "Expected all entries of 'singles' to be of size 2",
            ),
            (
                np.array([-2.8, 0.5]),
                range(4),
                [[0, 2]],
                [[0, 1, 2, 3]],
                np.array([1, 1, 0, 0, 0]),
                r"Expected length of 'hf_state' to match number of wires \(4\)",
            ),
            (
                np.array([-2.8, 1.6]),
                range(4),
                [[0, 2]],
                None,
                np.array([1, 1, 0, 0]),
                "'weights' tensor must be of shape",
            ),
            (
                np.array([-2.8, 1.6]),
                range(4),
                None,
                [[0, 1, 2, 3]],
                np.array([1, 1, 0, 0]),
                "'weights' tensor must be of shape",
            ),
            (
                np.array([-2.8, 1.6]),
                range(4),
                [[0, 2], [1, 3]],
                [[0, 1, 2, 3]],
                np.array([1, 1, 0, 0]),
                "'weights' tensor must be of shape",
            ),
            (
                np.array([-2.8, 1.6]),
                range(4),
                None,
                [[0, 1, 2, 3]],
                np.array([1, 1, 0, 0]),
                "'weights' tensor must be of shape",
            ),
            (
                np.array([-2.8, 1.6]),
                range(4),
                [[0, 2]],
                None,
                np.array([1, 1, 0, 0]),
                "'weights' tensor must be of shape",
            ),
            (
                np.array([-2.8, 1.6]),
                range(1),
                [[0, 2]],
                None,
                np.array([1, 1, 0, 0]),
                "can not be less than 2",
            ),
        ],
    )
    def test_allsinglesdoubles_exceptions(  # pylint: disable=too-many-arguments
        self, weights, wires, singles, doubles, hf_state, msg_match
    ):
        """Test that AllSinglesDoubles throws an exception if the parameters have illegal
        shapes, types or values."""

        dev = qp.device("flagquantum.qubit", wires=len(wires))

        def circuit(
            weights=weights, wires=wires, hf_state=hf_state, singles=singles, doubles=doubles
        ):
            qp.AllSinglesDoubles(
                weights=weights,
                wires=wires,
                hf_state=hf_state,
                singles=singles,
                doubles=doubles,
            )
            return qp.expval(qp.PauliZ(0))

        qnode = qp.QNode(circuit, dev)

        with pytest.raises(ValueError, match=msg_match):
            qnode(
                weights=weights,
                wires=wires,
                hf_state=hf_state,
                singles=singles,
                doubles=doubles,
            )


def circuit_template(weights):
    qp.AllSinglesDoubles(
        weights,
        wires=range(4),
        hf_state=np.array([1, 1, 0, 0]),
        singles=[[0, 1]],
        doubles=[[0, 1, 2, 3]],
    )
    return qp.expval(qp.PauliZ(0))


def circuit_decomposed(weights):
    qp.BasisState(np.array([1, 1, 0, 0]), wires=range(4))
    qp.DoubleExcitation(weights[1], wires=[0, 1, 2, 3])
    qp.SingleExcitation(weights[0], wires=[0, 1])
    return qp.expval(qp.PauliZ(0))


class TestInterfaces:
    """Tests that the template is compatible with all interfaces, including the computation
    of gradients."""


    def test_list_and_tuples(self, tol):
        """Tests common iterables as inputs."""

        weights = list(range(2))

        dev = qp.device("flagquantum.qubit", wires=4)

        circuit = qp.QNode(circuit_template, dev)
        circuit2 = qp.QNode(circuit_decomposed, dev)

        res = circuit(weights)
        res2 = circuit2(weights)
        assert qp.math.allclose(res, res2, atol=tol, rtol=0)


    @pytest.mark.autograd
    def test_autograd(self, tol):
        """Tests the autograd interface."""

        weights = pnp.array(np.random.random(size=(2,)), requires_grad=True)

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
        """Tests the jax interface."""

        import jax
        import jax.numpy as jnp

        weights = jnp.array(np.random.random(size=(2,)))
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
        """Tests jit within the jax interface."""

        import jax
        import jax.numpy as jnp

        weights = jnp.array(np.random.random(size=(2,)))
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
        """Tests the torch interface."""

        import torch

        weights = torch.tensor(np.random.random(size=(2,)), requires_grad=True)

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
