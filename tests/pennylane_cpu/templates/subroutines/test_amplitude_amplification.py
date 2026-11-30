# Copyright 2018-2024 Xanadu Quantum Technologies Inc.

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
Tests for the AmplitudeAmplification template.
"""


import numpy as np
import pytest


import pennylane as qp


@qp.prod
def generator(wires):
    for wire in wires:
        qp.Hadamard(wire)


@qp.prod
def oracle(items, wires):
    for item in items:
        qp.FlipSign(item, wires=wires)


@pytest.mark.parametrize(
    "n_wires, items, iters",
    (
        (3, [0, 2], 1),
        (3, [1, 2], 2),
        (5, [4, 5, 7, 12], 3),
        (5, [0, 1, 2, 3, 4], 4),
    ),
)
def test_compare_grover(n_wires, items, iters):
    """Test that Grover's algorithm gives the same result with GroverOperator and AmplitudeAmplification."""
    U = generator(wires=range(n_wires))
    O = oracle(items, wires=range(n_wires))

    dev = qp.device("flagquantum.qubit", wires=n_wires)

    @qp.qnode(dev)
    def circuit_amplitude_amplification():
        generator(wires=range(n_wires))
        qp.AmplitudeAmplification(U, O, iters)
        return qp.probs(wires=range(n_wires))

    @qp.qnode(dev)
    def circuit_grover():
        generator(wires=range(n_wires))

        for _ in range(iters):
            oracle(items, wires=range(n_wires))
            qp.GroverOperator(wires=range(n_wires))

        return qp.probs(wires=range(n_wires))

    assert np.allclose(circuit_amplitude_amplification(), circuit_grover(), atol=1e-5)


class TestDifferentiability:
    """Test that AmplitudeAmplification is differentiable"""


    @staticmethod
    def circuit(params):
        qp.RY(params[0], wires=0)
        qp.AmplitudeAmplification(
            qp.RY(params[0], wires=0),
            qp.RZ(params[1], wires=0),
            iters=3,
            fixed_point=True,
            work_wire=2,
        )

        return qp.expval(qp.PauliZ(0))


    exp_grad = np.array([-0.88109663, -0.66429297])


    params = np.array([0.9, 0.1])


    @pytest.mark.autograd
    @pytest.mark.parametrize("shots", [None, 50000])
    def test_qnode_autograd(self, shots, seed):
        """Test that the QNode executes with Autograd."""

        dev = qp.device("flagquantum.qubit", wires=3, seed=seed)
        diff_method = "backprop" if shots is None else "parameter-shift"
        qnode = qp.set_shots(
            qp.QNode(self.circuit, dev, interface="autograd", diff_method=diff_method), shots=shots
        )

        params = qp.numpy.array(self.params, requires_grad=True)
        res = qp.grad(qnode)(params)
        assert qp.math.shape(res) == (2,)
        assert np.allclose(res, self.exp_grad, atol=0.01)


    @pytest.mark.jax
    @pytest.mark.parametrize("use_jit", [False, True])
    @pytest.mark.parametrize("shots", [None, 50000])
    def test_qnode_jax(self, shots, use_jit, seed):
        """Test that the QNode executes and is differentiable with JAX. The shots
        argument controls whether autodiff or parameter-shift gradients are used."""
        import jax

        jax.config.update("jax_enable_x64", True)

        dev = qp.device("flagquantum.qubit", seed=seed)

        diff_method = "backprop" if shots is None else "parameter-shift"
        qnode = qp.set_shots(
            qp.QNode(self.circuit, dev, interface="jax", diff_method=diff_method), shots=shots
        )
        if use_jit:
            qnode = jax.jit(qnode)

        params = jax.numpy.array(self.params)

        jac_fn = jax.jacobian(qnode)
        if use_jit:
            jac_fn = jax.jit(jac_fn)

        jac = jac_fn(params)
        assert jac.shape == (2,)
        assert np.allclose(jac, self.exp_grad, atol=0.02)


    @pytest.mark.torch
    @pytest.mark.parametrize("shots", [None, 50000])
    def test_qnode_torch(self, shots, seed):
        """Test that the QNode executes and is differentiable with Torch. The shots
        argument controls whether autodiff or parameter-shift gradients are used."""
        import torch

        dev = qp.device("flagquantum.qubit", seed=seed)

        diff_method = "backprop" if shots is None else "parameter-shift"
        qnode = qp.set_shots(
            qp.QNode(self.circuit, dev, interface="torch", diff_method=diff_method), shots=shots
        )

        params = torch.tensor(self.params, requires_grad=True)
        jac = torch.autograd.functional.jacobian(qnode, params)
        assert qp.math.shape(jac) == (2,)
        assert qp.math.allclose(jac, self.exp_grad, atol=0.01)


def test_correct_queueing():
    """Test that operations in a circuit containing AmplitudeAmplification are correctly queued"""
    dev = qp.device("flagquantum.qubit")

    @qp.qnode(dev)
    def circuit1():
        qp.Hadamard(wires=0)
        qp.Hadamard(wires=1)
        qp.Hadamard(wires=2)

        qp.AmplitudeAmplification(generator(range(3)), oracle([0], range(3)))
        return qp.state()

    @qp.qnode(dev)
    def circuit2():
        generator(wires=[0, 1, 2])

        qp.AmplitudeAmplification(generator(range(3)), oracle([0], range(3)))
        return qp.state()

    U = generator(wires=[0, 1, 2])
    O = oracle([0], wires=[0, 1, 2])

    @qp.qnode(dev)
    def circuit3():
        generator(wires=[0, 1, 2])

        qp.AmplitudeAmplification(U=U, O=O)
        return qp.state()

    assert np.allclose(circuit1(), circuit2())
    assert np.allclose(circuit1(), circuit3())


def test_amplification():
    """Test that AmplitudeAmplification amplifies a marked element."""

    U = generator(wires=range(3))
    O = oracle([2], wires=range(3))

    dev = qp.device("flagquantum.qubit")

    @qp.qnode(dev)
    def circuit():
        generator(wires=range(3))
        qp.AmplitudeAmplification(U, O, iters=5, fixed_point=True, work_wire=3)

        return qp.probs(wires=range(3))

    res = np.round(circuit(), 3)

    expected = np.array([0.013, 0.013, 0.91, 0.013, 0.013, 0.013, 0.013, 0.013])

    assert np.allclose(res, expected)


@pytest.mark.parametrize(("p_min"), [0.7, 0.8, 0.9])
def test_p_min(p_min):
    """Test that the p_min parameter works correctly."""

    dev = qp.device("flagquantum.qubit")

    U = generator(wires=range(4))
    O = oracle([0], wires=range(4))

    @qp.qnode(dev)
    def circuit():
        generator(wires=range(4))

        qp.AmplitudeAmplification(U, O, fixed_point=True, work_wire=4, p_min=p_min, iters=11)

        return qp.probs(wires=range(4))

    assert circuit()[0] >= p_min
