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
Tests for the UCCSD template.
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
            qp.UCCSD(
                weights,
                wires=range(4),
                s_wires=[[0, 1]],
                d_wires=[[[0, 1], [2, 3]]],
                init_state=np.array([0, 1, 0, 1]),
            )
            return qp.expval(qp.Identity(0)), qp.state()

        @qp.qnode(dev2)
        def circuit2():
            qp.UCCSD(
                weights,
                wires=["z", "a", "k", "e"],
                s_wires=[["z", "a"]],
                d_wires=[[["z", "a"], ["k", "e"]]],
                init_state=np.array([0, 1, 0, 1]),
            )
            return qp.expval(qp.Identity("z")), qp.state()

        res1, state1 = circuit()
        res2, state2 = circuit2()

        assert np.allclose(res1, res2, atol=tol, rtol=0)
        assert np.allclose(state1, state2, atol=tol, rtol=0)


@pytest.mark.parametrize(
    ("weights", "s_wires", "d_wires", "init_state", "n_repeats", "msg_match"),
    [
        (
            np.array([-2.8]),
            [[0, 1, 2]],
            [],
            np.array([1.2, 1, 0, 0]),
            1,
            "Elements of 'init_state' must be integers",
        ),
        (
            np.array([-2.8]),
            [],
            [],
            np.array([1, 1, 0, 0]),
            1,
            "s_wires and d_wires lists can not be both empty",
        ),
        (
            np.array([-2.8]),
            [],
            [[[0, 1, 2, 3]]],
            np.array([1, 1, 0, 0]),
            1,
            "expected entries of d_wires to be of size 2",
        ),
        (
            np.array([-2.8]),
            [[0, 2]],
            [],
            np.array([1, 1, 0, 0, 0]),
            1,
            r"Expected length of 'init_state' to match number of wires \(4\)",
        ),
        (
            np.array([-2.8]),
            [[0, 2]],
            [],
            None,
            1,
            r"Requires `init_state` to be provided",
        ),
        (
            np.array([-2.8, 1.6]),
            [[0, 1, 2]],
            [],
            np.array([1, 1, 0, 0]),
            1,
            "For one-dimensional weights tensor",
        ),
        (
            np.array([-2.8, 1.6]),
            [],
            [[[0, 1], [2, 3]]],
            np.array([1, 1, 0, 0]),
            1,
            "For one-dimensional weights tensor",
        ),
        (
            np.array([-2.8, 1.6]),
            [[0, 1, 2], [1, 2, 3]],
            [[[0, 1], [2, 3]]],
            np.array([1, 1, 0, 0]),
            1,
            "For one-dimensional weights tensor",
        ),
        (
            np.array([-2.8]),
            [[0, 1, 2]],
            [],
            np.array([1, 1, 0, 0]),
            0,
            "Requires n_repeats to be at least 1",
        ),
        (
            np.array([-2.8]),
            [[0, 1, 2]],
            [],
            np.array([1, 1, 0, 0]),
            -1,
            "Requires n_repeats to be at least 1",
        ),
        (
            np.array([-2.8]),
            [[0, 1, 2]],
            [],
            np.array([1, 1, 0, 0]),
            2,
            "For one-dimensional weights tensor",
        ),
        (
            np.array([[-2.8], [-1.8]]),
            [[0, 1, 2]],
            [],
            np.array([1, 1, 0, 0]),
            3,
            "Weights tensor must be of",
        ),
    ],
)
# pylint: disable-next=too-many-arguments
def test_uccsd_xceptions(weights, s_wires, d_wires, init_state, n_repeats, msg_match):
    """Test that UCCSD throws an exception if the parameters have illegal
    shapes, types or values."""
    N = 4
    wires = range(4)
    dev = qp.device("flagquantum.qubit", wires=N)

    def circuit(  # pylint: disable=too-many-arguments
        weights=weights,
        wires=wires,
        s_wires=s_wires,
        d_wires=d_wires,
        init_state=init_state,
        n_repeats=n_repeats,
    ):
        qp.UCCSD(
            weights=weights,
            wires=wires,
            s_wires=s_wires,
            d_wires=d_wires,
            init_state=init_state,
            n_repeats=n_repeats,
        )
        return qp.expval(qp.PauliZ(0))

    qnode = qp.QNode(circuit, dev)

    with pytest.raises(ValueError, match=msg_match):
        qnode(
            weights=weights,
            wires=wires,
            s_wires=s_wires,
            d_wires=d_wires,
            init_state=init_state,
            n_repeats=n_repeats,
        )


def circuit_template(weights, n_repeats=1):
    qp.UCCSD(
        weights,
        wires=range(4),
        s_wires=[[0, 1]],
        d_wires=[[[0, 1], [2, 3]]],
        init_state=np.array([1, 0, 0, 0]),
        n_repeats=n_repeats,
    )
    return qp.expval(qp.PauliZ(0))


def circuit_decomposed(weights, n_repeats=1):
    qp.BasisState(np.array([1, 0, 0, 0]), wires=range(4))

    if n_repeats == 1 and len(qp.math.shape(weights)) == 1:
        weights = qp.math.expand_dims(weights, 0)

    for layer in range(n_repeats):
        qp.FermionicDoubleExcitation(weights[layer][1], wires1=[0, 1], wires2=[2, 3])
        qp.FermionicSingleExcitation(weights[layer][0], wires=[0, 1])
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

        # Test with n_repeats=2
        weights = [list(range(2)), list(range(2))]
        res = circuit(weights, n_repeats=2)
        res2 = circuit2(weights, n_repeats=2)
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

        # Test with n_repeats=2
        weights = pnp.array(
            np.random.random(
                size=(
                    2,
                    2,
                )
            ),
            requires_grad=True,
        )
        res = circuit(weights, n_repeats=2)
        res2 = circuit2(weights, n_repeats=2)
        assert qp.math.allclose(res, res2, atol=tol, rtol=0)

        grad_fn = qp.grad(circuit)
        grads = grad_fn(weights, n_repeats=2)

        grad_fn2 = qp.grad(circuit2)
        grads2 = grad_fn2(weights, n_repeats=2)

        assert np.allclose(grads, grads2, atol=tol, rtol=0)


    @pytest.mark.jax
    @pytest.mark.slow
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

        # Test with n_repeats=2
        weights = jnp.array(
            np.random.random(
                size=(
                    2,
                    2,
                )
            )
        )
        res = circuit(weights, n_repeats=2)
        res2 = circuit2(weights, n_repeats=2)
        assert qp.math.allclose(res, res2, atol=tol, rtol=0)

        grad_fn = jax.grad(circuit)
        grads = grad_fn(weights, n_repeats=2)

        grad_fn2 = jax.grad(circuit2)
        grads2 = grad_fn2(weights, n_repeats=2)

        assert np.allclose(grads[0], grads2[0], atol=tol, rtol=0)


    @pytest.mark.jax
    @pytest.mark.slow
    def test_jax_jit(self, tol):
        """Tests the jax interface."""

        import jax
        import jax.numpy as jnp

        weights = jnp.array(np.random.random(size=(2,)))
        dev = qp.device("flagquantum.qubit", wires=4)

        circuit = qp.QNode(circuit_template, dev)
        circuit2 = jax.jit(circuit, static_argnames="n_repeats")

        res = circuit(weights)
        res2 = circuit2(weights)
        assert qp.math.allclose(res, res2, atol=tol, rtol=0)

        grad_fn = jax.grad(circuit)
        grads = grad_fn(weights)

        grad_fn2 = jax.grad(circuit2)
        grads2 = grad_fn2(weights)

        assert qp.math.allclose(grads, grads2, atol=tol, rtol=0)

        # Test with n_repeats=2
        weights = jnp.array(np.random.random(size=(2, 2)))
        res = circuit(weights, n_repeats=2)
        res2 = circuit2(weights, n_repeats=2)
        assert qp.math.allclose(res, res2, atol=tol, rtol=0)

        grad_fn = jax.grad(circuit)
        grads = grad_fn(weights, n_repeats=2)

        grad_fn2 = jax.grad(circuit2)
        grads2 = grad_fn2(weights, n_repeats=2)

        assert np.allclose(grads, grads2, atol=tol, rtol=0)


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

        # Test with n_repeats=2
        weights = torch.tensor(
            np.random.random(
                size=(
                    2,
                    2,
                )
            ),
            requires_grad=True,
        )
        circuit = qp.QNode(circuit_template, dev)
        circuit2 = qp.QNode(circuit_decomposed, dev)

        res = circuit(weights, n_repeats=2)
        res2 = circuit2(weights, n_repeats=2)
        assert qp.math.allclose(res, res2, atol=tol, rtol=0)

        res = circuit(weights, n_repeats=2)
        res.backward()
        grads = [weights.grad]

        res2 = circuit2(weights, n_repeats=2)
        res2.backward()
        grads2 = [weights.grad]

        assert np.allclose(grads[0], grads2[0], atol=tol, rtol=0)
