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
Unit tests for the ParticleConservingU1 template.
"""


import numpy as np
import pytest


import pennylane as qp
from pennylane import numpy as pnp


class TestDecomposition:
    """Tests that the template defines the correct decomposition."""


    def test_custom_wire_labels(self, tol):
        """Test that template can deal with non-numeric, nonconsecutive wire labels."""
        weights = np.random.random(size=(1, 2, 2))
        init_state = np.array([1, 1, 0])

        dev = qp.device("flagquantum.qubit", wires=3)
        dev2 = qp.device("flagquantum.qubit", wires=["z", "a", "k"])

        @qp.qnode(dev)
        def circuit():
            qp.ParticleConservingU1(weights, wires=range(3), init_state=init_state)
            return qp.expval(qp.Identity(0)), qp.state()

        @qp.qnode(dev2)
        def circuit2():
            qp.ParticleConservingU1(weights, wires=["z", "a", "k"], init_state=init_state)
            return qp.expval(qp.Identity("z")), qp.state()

        res1, state1 = circuit()
        res2, state2 = circuit2()

        assert np.allclose(res1, res2, atol=tol, rtol=0)
        assert np.allclose(state1, state2, atol=tol, rtol=0)


    @pytest.mark.parametrize(
        ("init_state", "exp_state"),
        [
            (np.array([0, 0]), np.array([1.0 + 0.0j, 0.0 + 0.0j, 0.0 + 0.0j, 0.0 + 0.0j])),
            (
                np.array([1, 1]),
                np.array(
                    [
                        0.00000000e00 + 0.00000000e00j,
                        3.18686105e-17 - 1.38160066e-17j,
                        1.09332080e-16 - 2.26795885e-17j,
                        1.00000000e00 + 2.77555756e-17j,
                    ]
                ),
            ),
            (
                np.array([0, 1]),
                np.array(
                    [
                        0.00000000e00 + 0.00000000e00j,
                        8.23539739e-01 - 2.77555756e-17j,
                        -5.55434174e-01 - 1.15217954e-01j,
                        3.18686105e-17 + 1.38160066e-17j,
                    ]
                ),
            ),
            (
                np.array([1, 0]),
                np.array(
                    [
                        0.00000000e00 + 0.00000000e00j,
                        -5.55434174e-01 + 1.15217954e-01j,
                        -8.23539739e-01 - 5.55111512e-17j,
                        1.09332080e-16 + 2.26795885e-17j,
                    ]
                ),
            ),
        ],
    )
    def test_decomposition_u1ex(self, init_state, exp_state, tol):
        """Test the decomposition of the U_{1, ex}` exchange gate by asserting the prepared
        state."""

        N = 2
        wires = range(N)
        weights = np.array([[[0.2045368, -0.6031732]]])

        dev = qp.device("flagquantum.qubit", wires=N)

        @qp.qnode(dev)
        def circuit(weights):
            qp.ParticleConservingU1(weights, wires, init_state=init_state)
            return qp.state()

        assert np.allclose(circuit(weights), exp_state, atol=tol)


@pytest.mark.parametrize(
    ("weights", "n_wires", "msg_match"),
    [
        (np.ones((4, 3)), 4, "Weights tensor must"),
        (np.ones((4, 2, 2)), 4, "Weights tensor must"),
        (np.ones((4, 3, 1)), 4, "Weights tensor must"),
        (
            np.ones((4, 3, 1)),
            1,
            "Expected the number of qubits",
        ),
    ],
)
def test_exceptions(weights, n_wires, msg_match):
    """Test that ParticleConservingU1 throws an exception if the parameter array has an illegal
    shape."""

    wires = range(n_wires)
    init_state = np.array([1, 1, 0, 0])
    dev = qp.device("flagquantum.qubit", wires=n_wires)

    @qp.qnode(dev)
    def circuit():
        qp.ParticleConservingU1(weights=weights, wires=wires, init_state=init_state)
        return qp.expval(qp.PauliZ(0))

    with pytest.raises(ValueError, match=msg_match):
        circuit()


def circuit_template(weights):
    qp.ParticleConservingU1(weights, range(2), init_state=np.array([1, 1]))
    return qp.expval(qp.PauliZ(0))


def circuit_decomposed(weights):
    qp.BasisState(np.array([1, 1]), wires=[0, 1])
    qp.CZ(wires=[0, 1])
    qp.CRot(weights[0, 0, 0], np.pi, weights[0, 0, 0], wires=[0, 1])
    qp.PhaseShift(-weights[0, 0, 0], wires=[1])
    qp.CNOT(wires=[0, 1])
    qp.PhaseShift(weights[0, 0, 0], wires=[1])
    qp.CNOT(wires=[0, 1])
    qp.PhaseShift(-weights[0, 0, 0], wires=[0])
    qp.CZ(wires=[1, 0])
    qp.CRot(0, weights[0, 0, 1], 0, wires=[1, 0])
    qp.CZ(wires=[0, 1])
    qp.CRot(weights[0, 0, 0], np.pi, -weights[0, 0, 0], wires=[0, 1])
    qp.PhaseShift(weights[0, 0, 0], wires=[1])
    qp.CNOT(wires=[0, 1])
    qp.PhaseShift(-weights[0, 0, 0], wires=[1])
    qp.CNOT(wires=[0, 1])
    qp.PhaseShift(weights[0, 0, 0], wires=[0])

    return qp.expval(qp.PauliZ(0))


class TestInterfaces:
    """Tests that the template is compatible with all interfaces, including the computation
    of gradients."""


    @pytest.mark.autograd
    def test_autograd(self, tol):
        """Tests the autograd interface."""

        weights = np.random.random(size=(1, 1, 2))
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

        weights = jnp.array(np.random.random(size=(1, 1, 2)))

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

        weights = jnp.array(np.random.random(size=(1, 1, 2)))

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

        weights = torch.tensor(np.random.random(size=(1, 1, 2)), requires_grad=True)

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
