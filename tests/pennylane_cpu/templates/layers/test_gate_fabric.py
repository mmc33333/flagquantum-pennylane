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
Unit tests for the GateFabric template.
"""


import numpy as np
import pytest


import pennylane as qp
from pennylane import numpy as pnp


@pytest.mark.system
class TestCorrectness:
    """Tests the correctness of the template in a qnode."""


    @pytest.mark.parametrize(
        ("init_state", "exp_state"),
        [
            (
                qp.math.array([0, 0, 0, 0]),
                qp.math.array(
                    [
                        1.0 + 0.0j,
                        0.0 + 0.0j,
                        0.0 + 0.0j,
                        0.0 + 0.0j,
                        0.0 + 0.0j,
                        0.0 + 0.0j,
                        0.0 + 0.0j,
                        0.0 + 0.0j,
                        0.0 + 0.0j,
                        0.0 + 0.0j,
                        0.0 + 0.0j,
                        0.0 + 0.0j,
                        0.0 + 0.0j,
                        0.0 + 0.0j,
                        0.0 + 0.0j,
                        0.0 + 0.0j,
                    ]
                ),
            ),
            (
                qp.math.array([0, 0, 0, 1]),
                qp.math.array(
                    [
                        0.0 + 0.0j,
                        0.70710678 + 0.0j,
                        0.0 + 0.0j,
                        0.0 + 0.0j,
                        0.70710678 + 0.0j,
                        0.0 + 0.0j,
                        0.0 + 0.0j,
                        0.0 + 0.0j,
                        0.0 + 0.0j,
                        0.0 + 0.0j,
                        0.0 + 0.0j,
                        0.0 + 0.0j,
                        0.0 + 0.0j,
                        0.0 + 0.0j,
                        0.0 + 0.0j,
                        0.0 + 0.0j,
                    ]
                ),
            ),
            (
                qp.math.array([0, 0, 1, 0]),
                qp.math.array(
                    [
                        0.0 + 0.0j,
                        0.0 + 0.0j,
                        0.70710678 + 0.0j,
                        0.0 + 0.0j,
                        0.0 + 0.0j,
                        0.0 + 0.0j,
                        0.0 + 0.0j,
                        0.0 + 0.0j,
                        0.70710678 + 0.0j,
                        0.0 + 0.0j,
                        0.0 + 0.0j,
                        0.0 + 0.0j,
                        0.0 + 0.0j,
                        0.0 + 0.0j,
                        0.0 + 0.0j,
                        0.0 + 0.0j,
                    ]
                ),
            ),
            (
                qp.math.array([0, 1, 0, 0]),
                qp.math.array(
                    [
                        0.0 + 0.0j,
                        -0.70710678 + 0.0j,
                        0.0 + 0.0j,
                        0.0 + 0.0j,
                        0.70710678 + 0.0j,
                        0.0 + 0.0j,
                        0.0 + 0.0j,
                        0.0 + 0.0j,
                        0.0 + 0.0j,
                        0.0 + 0.0j,
                        0.0 + 0.0j,
                        0.0 + 0.0j,
                        0.0 + 0.0j,
                        0.0 + 0.0j,
                        0.0 + 0.0j,
                        0.0 + 0.0j,
                    ]
                ),
            ),
            (
                qp.math.array([1, 0, 0, 0]),
                qp.math.array(
                    [
                        0.0 + 0.0j,
                        0.0 + 0.0j,
                        -0.70710678 + 0.0j,
                        0.0 + 0.0j,
                        0.0 + 0.0j,
                        0.0 + 0.0j,
                        0.0 + 0.0j,
                        0.0 + 0.0j,
                        0.70710678 + 0.0j,
                        0.0 + 0.0j,
                        0.0 + 0.0j,
                        0.0 + 0.0j,
                        0.0 + 0.0j,
                        0.0 + 0.0j,
                        0.0 + 0.0j,
                        0.0 + 0.0j,
                    ]
                ),
            ),
            (
                qp.math.array([0, 0, 1, 1]),
                qp.math.array(
                    [
                        0.0 + 0.0j,
                        0.0 + 0.0j,
                        0.0 + 0.0j,
                        0.70710678 + 0.0j,
                        0.0 + 0.0j,
                        0.0 + 0.0j,
                        0.0 + 0.0j,
                        0.0 + 0.0j,
                        0.0 + 0.0j,
                        0.0 + 0.0j,
                        0.0 + 0.0j,
                        0.0 + 0.0j,
                        0.70710678 + 0.0j,
                        0.0 + 0.0j,
                        0.0 + 0.0j,
                        0.0 + 0.0j,
                    ]
                ),
            ),
            (
                qp.math.array([0, 1, 0, 1]),
                qp.math.array(
                    [
                        0.0 + 0.0j,
                        0.0 + 0.0j,
                        0.0 + 0.0j,
                        0.0 + 0.0j,
                        0.0 + 0.0j,
                        1.0 + 0.0j,
                        0.0 + 0.0j,
                        0.0 + 0.0j,
                        0.0 + 0.0j,
                        0.0 + 0.0j,
                        0.0 + 0.0j,
                        0.0 + 0.0j,
                        0.0 + 0.0j,
                        0.0 + 0.0j,
                        0.0 + 0.0j,
                        0.0 + 0.0j,
                    ]
                ),
            ),
            (
                qp.math.array([1, 0, 0, 1]),
                qp.math.array(
                    [
                        0.0 + 0.0j,
                        0.0 + 0.0j,
                        0.0 + 0.0j,
                        -0.5 + 0.0j,
                        0.0 + 0.0j,
                        0.0 + 0.0j,
                        0.5 + 0.0j,
                        0.0 + 0.0j,
                        0.0 + 0.0j,
                        0.5 + 0.0j,
                        0.0 + 0.0j,
                        0.0 + 0.0j,
                        0.5 + 0.0j,
                        0.0 + 0.0j,
                        0.0 + 0.0j,
                        0.0 + 0.0j,
                    ]
                ),
            ),
            (
                qp.math.array([1, 1, 0, 0]),
                qp.math.array(
                    [
                        0.0 + 0.0j,
                        0.0 + 0.0j,
                        0.0 + 0.0j,
                        0.0 + 0.0j,
                        0.0 + 0.0j,
                        0.0 + 0.0j,
                        0.70710678 + 0.0j,
                        0.0 + 0.0j,
                        0.0 + 0.0j,
                        -0.70710678 + 0.0j,
                        0.0 + 0.0j,
                        0.0 + 0.0j,
                        0.0 + 0.0j,
                        0.0 + 0.0j,
                        0.0 + 0.0j,
                        0.0 + 0.0j,
                    ]
                ),
            ),
            (
                qp.math.array([1, 0, 1, 0]),
                qp.math.array(
                    [
                        0.0 + 0.0j,
                        0.0 + 0.0j,
                        0.0 + 0.0j,
                        0.0 + 0.0j,
                        0.0 + 0.0j,
                        0.0 + 0.0j,
                        0.0 + 0.0j,
                        0.0 + 0.0j,
                        0.0 + 0.0j,
                        0.0 + 0.0j,
                        1.0 + 0.0j,
                        0.0 + 0.0j,
                        0.0 + 0.0j,
                        0.0 + 0.0j,
                        0.0 + 0.0j,
                        0.0 + 0.0j,
                    ]
                ),
            ),
            (
                qp.math.array([0, 1, 1, 0]),
                qp.math.array(
                    [
                        0.0 + 0.0j,
                        0.0 + 0.0j,
                        0.0 + 0.0j,
                        0.5 + 0.0j,
                        0.0 + 0.0j,
                        0.0 + 0.0j,
                        0.5 + 0.0j,
                        0.0 + 0.0j,
                        0.0 + 0.0j,
                        0.5 + 0.0j,
                        0.0 + 0.0j,
                        0.0 + 0.0j,
                        -0.5 + 0.0j,
                        0.0 + 0.0j,
                        0.0 + 0.0j,
                        0.0 + 0.0j,
                    ]
                ),
            ),
            (
                qp.math.array([1, 1, 1, 0]),
                qp.math.array(
                    [
                        0.0 + 0.0j,
                        0.0 + 0.0j,
                        0.0 + 0.0j,
                        0.0 + 0.0j,
                        0.0 + 0.0j,
                        0.0 + 0.0j,
                        0.0 + 0.0j,
                        0.0 + 0.0j,
                        0.0 + 0.0j,
                        0.0 + 0.0j,
                        0.0 + 0.0j,
                        0.70710678 + 0.0j,
                        0.0 + 0.0j,
                        0.0 + 0.0j,
                        0.70710678 + 0.0j,
                        0.0 + 0.0j,
                    ]
                ),
            ),
            (
                qp.math.array([1, 0, 1, 1]),
                qp.math.array(
                    [
                        0.0 + 0.0j,
                        -0.0 + 0.0j,
                        0.0 + 0.0j,
                        0.0 + 0.0j,
                        0.0 + 0.0j,
                        0.0 + 0.0j,
                        0.0 + 0.0j,
                        0.0 + 0.0j,
                        0.0 + 0.0j,
                        0.0 + 0.0j,
                        0.0 + 0.0j,
                        0.70710678 + 0.0j,
                        0.0 + 0.0j,
                        0.0 + 0.0j,
                        -0.70710678 + 0.0j,
                        0.0 + 0.0j,
                    ]
                ),
            ),
            (
                qp.math.array([0, 1, 1, 1]),
                qp.math.array(
                    [
                        0.0 + 0.0j,
                        0.0 + 0.0j,
                        0.0 + 0.0j,
                        0.0 + 0.0j,
                        0.0 + 0.0j,
                        0.0 + 0.0j,
                        0.0 + 0.0j,
                        0.70710678 + 0.0j,
                        0.0 + 0.0j,
                        0.0 + 0.0j,
                        0.0 + 0.0j,
                        0.0 + 0.0j,
                        0.0 + 0.0j,
                        -0.70710678 + 0.0j,
                        0.0 + 0.0j,
                        0.0 + 0.0j,
                    ]
                ),
            ),
            (
                qp.math.array([1, 1, 0, 1]),
                qp.math.array(
                    [
                        0.0 + 0.0j,
                        0.0 + 0.0j,
                        0.0 + 0.0j,
                        0.0 + 0.0j,
                        0.0 + 0.0j,
                        0.0 + 0.0j,
                        0.0 + 0.0j,
                        0.70710678 + 0.0j,
                        0.0 + 0.0j,
                        0.0 + 0.0j,
                        0.0 + 0.0j,
                        0.0 + 0.0j,
                        0.0 + 0.0j,
                        0.70710678 + 0.0j,
                        0.0 + 0.0j,
                        0.0 + 0.0j,
                    ]
                ),
            ),
            (
                qp.math.array([1, 1, 1, 1]),
                qp.math.array(
                    [
                        0.0 + 0.0j,
                        0.0 + 0.0j,
                        0.0 + 0.0j,
                        0.0 + 0.0j,
                        0.0 + 0.0j,
                        0.0 + 0.0j,
                        0.0 + 0.0j,
                        0.0 + 0.0j,
                        0.0 + 0.0j,
                        0.0 + 0.0j,
                        0.0 + 0.0j,
                        0.0 + 0.0j,
                        0.0 + 0.0j,
                        0.0 + 0.0j,
                        0.0 + 0.0j,
                        1.0 + 0.0j,
                    ]
                ),
            ),
        ],
    )
    def test_decomposition_q(self, init_state, exp_state, tol):
        """Test the decomposition of the :math:`Q_{theta, phi}` gate by asserting the prepared state."""

        N = 4
        wires = range(N)

        weight = [[[np.pi / 2, np.pi / 2]]]

        dev = qp.device("flagquantum.qubit", wires=N)

        @qp.qnode(dev)
        def circuit(weight):
            qp.GateFabric(weight, wires, init_state=init_state)
            return qp.state()

        assert qp.math.allclose(circuit(weight), exp_state, atol=tol)


    @pytest.mark.parametrize(
        ("num_qubits", "layers", "exp_state"),
        [
            (
                4,
                4,
                qp.math.array(
                    [
                        0.0,
                        0.0,
                        0.0,
                        0.25,
                        0.0,
                        0.0,
                        -0.10355,
                        0.0,
                        0.0,
                        0.10355,
                        0.0,
                        0.0,
                        0.95711,
                        0.0,
                        0.0,
                        0.0,
                    ]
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
                        0.24264,
                        0.0,
                        0.0,
                        0.31019,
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
                        0.4068,
                        0.0,
                        0.0,
                        0.0,
                        0.0,
                        0.0,
                        0.0,
                        0.0,
                        0.0,
                        0.25487,
                        0.0,
                        0.0,
                        -0.02977,
                        0.0,
                        0.0,
                        -0.37703,
                        0.0,
                        0.0,
                        0.49874,
                        0.0,
                        0.0,
                        0.0,
                        0.0,
                        0.0,
                        0.40826,
                        0.0,
                        0.0,
                        0.0,
                        0.0,
                        0.0,
                        0.23667,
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
    def test_layers_gate_fabric(self, num_qubits, layers, exp_state, tol):
        """Test that the GateFabric template with multiple layers works correctly asserting the prepared state."""

        wires = range(num_qubits)

        shape = qp.GateFabric.shape(n_layers=layers, n_wires=num_qubits)
        weight = np.pi / 2 * qp.math.ones(shape)

        dev = qp.device("flagquantum.qubit", wires=wires)

        init_state = qp.math.array([1 if x < num_qubits // 2 else 0 for x in wires])

        @qp.qnode(dev)
        def circuit(weight):
            qp.GateFabric(weight, wires, init_state=init_state, include_pi=True)
            return qp.state()

        assert qp.math.allclose(circuit(weight), exp_state, atol=tol)


    def test_custom_wire_labels(self, tol):
        """Test that template can deal with non-numeric, nonconsecutive wire labels."""
        weights = np.random.random(size=(1, 1, 2))
        init_state = qp.math.array([1, 1, 0, 0])

        dev = qp.device("flagquantum.qubit", wires=4)
        dev2 = qp.device("flagquantum.qubit", wires=["z", "a", "k", "r"])

        @qp.qnode(dev)
        def circuit():
            qp.GateFabric(weights, wires=range(4), init_state=init_state)
            return qp.expval(qp.Identity(0)), qp.state()

        @qp.qnode(dev2)
        def circuit2():
            qp.GateFabric(weights, wires=["z", "a", "k", "r"], init_state=init_state)
            return qp.expval(qp.Identity("z")), qp.state()

        res1, state1 = circuit()
        res2, state2 = circuit2()

        assert np.allclose(res1, res2, atol=tol, rtol=0)
        assert np.allclose(state1, state2, atol=tol, rtol=0)


@pytest.mark.parametrize(
    ("weights", "wires", "msg_match"),
    [
        (
            qp.math.array([[[-0.080, 2.629]]]),
            [0],
            "This template requires the number of qubits to be greater than four",
        ),
        (
            qp.math.array([[[-0.080, 2.629]]]),
            [5],
            "This template requires the number of qubits to be greater than four",
        ),
        (
            qp.math.array([[[-0.080, 2.629]]]),
            [0, 1, 2, 3, 4],
            "This template requires an even number of qubits",
        ),
        (
            qp.math.array([[[-0.080]]]),
            [0, 1, 2, 3],
            "Weights tensor must have third dimension of length 2",
        ),
        (
            qp.math.array([[[-0.080, 2.629, -0.710, 5.383]]]),
            [0, 1, 2, 3],
            "Weights tensor must have third dimension of length 2",
        ),
        (
            qp.math.array(
                [
                    [
                        [-0.080, 2.629, -0.710, 5.383, 0.646, -2.872],
                        [-0.080, 2.629, -0.710, 5.383, 0.646, -2.872],
                    ]
                ]
            ),
            [0, 1, 2, 3],
            "Weights tensor must have second dimension of length",
        ),
        (
            qp.math.array([[[-0.080, 2.629], [-0.710, 5.383]]]),
            [0, 1, 2, 3],
            "Weights tensor must have second dimension of length",
        ),
        (
            qp.math.array([-0.080, 2.629, -0.710, 5.383, 0.646, -2.872]),
            [0, 1, 2, 3],
            "Weights tensor must be 3-dimensional",
        ),
    ],
)
def test_exceptions(weights, wires, msg_match):
    """Test that GateFabric template throws an exception if the parameters have illegal
    shapes, types or values."""
    N = len(wires)
    init_state = qp.math.array([1, 1, 0, 0])

    dev = qp.device("flagquantum.qubit", wires=N)

    @qp.qnode(dev)
    def circuit():
        qp.GateFabric(
            weights=weights,
            wires=wires,
            init_state=init_state,
        )
        return qp.expval(qp.PauliZ(0))

    with pytest.raises(ValueError, match=msg_match):
        circuit()


def circuit_template(weights):
    qp.GateFabric(weights, range(4), init_state=qp.math.array([1, 1, 0, 0]), include_pi=True)
    return qp.expval(qp.PauliZ(0))


def circuit_decomposed(weights):
    wires = range(4)
    qwires = [wires[i : i + 4] for i in range(0, len(wires), 4) if len(wires[i : i + 4]) == 4]
    if len(wires) > 4:
        qwires += [wires[i : i + 4] for i in range(2, len(wires), 4) if len(wires[i : i + 4]) == 4]
    qp.BasisState(qp.math.array([1, 1, 0, 0]), wires=wires)
    include_pi_param = qp.math.array(np.pi, like=qp.math.get_interface(*weights))
    for layer in range(weights.shape[0]):
        for idx in range(weights.shape[1]):
            qp.OrbitalRotation.compute_decomposition(include_pi_param, wires=qwires[idx])
            qp.DoubleExcitation.compute_decomposition(weights[layer][idx][0], wires=qwires[idx])
            qp.OrbitalRotation.compute_decomposition(weights[layer][idx][1], wires=qwires[idx])

    return qp.expval(qp.PauliZ(0))


class TestInterfaces:
    """Tests that the GateFabric template is compatible with all interfaces, including the computation
    of gradients."""


    @pytest.mark.autograd
    def test_autograd(self, tol):
        """Tests the autograd interface."""

        weights = pnp.random.random(size=(1, 1, 2), requires_grad=True)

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

        assert qp.math.allclose(grads[0], grads2[0], atol=tol, rtol=0)


    @pytest.mark.jax
    def test_jax(self, tol):
        """Tests the jax interface."""

        import jax
        import jax.numpy as jnp

        weights = jnp.array(np.random.random(size=(1, 1, 2)))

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

        assert qp.math.allclose(grads[0], grads2[0], atol=tol, rtol=0)


    @pytest.mark.jax
    def test_jax_jit(self, tol):
        """Tests jit within the jax interface."""

        import jax
        import jax.numpy as jnp

        weights = jnp.array(np.random.random(size=(1, 1, 2)))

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

        assert qp.math.allclose(grads, grads2, atol=tol, rtol=0)


    @pytest.mark.torch
    def test_torch(self, tol):
        """Tests the torch interface."""

        import torch

        weights = torch.tensor(np.random.random(size=(1, 1, 2)), requires_grad=True)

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

        assert qp.math.allclose(grads[0], grads2[0], atol=tol, rtol=0)
