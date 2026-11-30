# Copyright 2018-2023 Xanadu Quantum Technologies Inc.

# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at

#     http://www.apache.org/licenses/LICENSE-2.0

# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Unit tests for the ``Exp`` class"""


import pytest


import pennylane as qp
from pennylane import numpy as np


from pennylane.ops.op_math import Evolution, Exp


class TestIntegration:
    """Test Exp with gradients in qnodes."""


    @pytest.mark.jax
    def test_jax_qnode(self):
        """Test the execution and gradient of a jax qnode."""

        import jax
        from jax import numpy as jnp

        phi = jnp.array(1.234)

        @qp.qnode(qp.device("flagquantum.qubit", wires=1))
        def circ(phi):
            Exp(qp.PauliX(0), -0.5j * phi)
            return qp.expval(qp.PauliZ(0))

        res = circ(phi)
        assert qp.math.allclose(res, jnp.cos(phi))
        grad = jax.grad(circ)(phi)
        assert qp.math.allclose(grad, -jnp.sin(phi))


    @pytest.mark.torch
    def test_torch_qnode(self):
        """Test execution with torch."""
        import torch

        phi = torch.tensor(1.2, dtype=torch.float64, requires_grad=True)

        dev = qp.device("flagquantum.qubit", wires=1)

        @qp.qnode(dev)
        def circuit(phi):
            Exp(qp.PauliX(0), -0.5j * phi)
            return qp.expval(qp.PauliZ(0))

        res = circuit(phi)
        assert qp.math.allclose(res, torch.cos(phi))

        res.backward()
        assert qp.math.allclose(phi.grad, -torch.sin(phi))


    @pytest.mark.autograd
    def test_autograd_qnode(self):
        """Test execution and gradient with pennylane numpy array."""
        phi = qp.numpy.array(1.2)

        dev = qp.device("flagquantum.qubit", wires=1)

        @qp.qnode(dev)
        def circuit(phi):
            Exp(qp.PauliX(0), -0.5j * phi)
            return qp.expval(qp.PauliZ(0))

        res = circuit(phi)
        assert qp.math.allclose(res, qp.numpy.cos(phi))

        grad = qp.grad(circuit)(phi)
        assert qp.math.allclose(grad, -qp.numpy.sin(phi))


    @pytest.mark.xfail  # related to #6333
    @pytest.mark.autograd
    def test_autograd_param_shift_qnode(self):
        """Test execution and gradient with pennylane numpy array."""

        phi = qp.numpy.array(1.2)

        dev = qp.device("flagquantum.qubit", wires=1)

        @qp.qnode(dev, diff_method=qp.gradients.param_shift)
        def circuit(phi):
            Exp(qp.PauliX(0), -0.5j * phi)
            return qp.expval(qp.PauliZ(0))

        res = circuit(phi)
        assert qp.math.allclose(res, qp.numpy.cos(phi))

        grad = qp.grad(circuit)(phi)
        assert qp.math.allclose(grad, -qp.numpy.sin(phi))


    @pytest.mark.autograd
    def test_autograd_measurement(self):
        """Test exp in a measurement with gradient and autograd."""

        x = qp.numpy.array(2.0)

        @qp.qnode(qp.device("flagquantum.qubit", wires=1))
        def circuit(x):
            qp.Hadamard(0)
            return qp.expval(Exp(qp.PauliZ(0), x))

        res = circuit(x)
        expected = 0.5 * (np.exp(x) + np.exp(-x))
        assert qp.math.allclose(res, expected)

        grad = qp.grad(circuit)(x)
        expected_grad = 0.5 * (np.exp(x) - np.exp(-x))
        assert qp.math.allclose(grad, expected_grad)


    @pytest.mark.torch
    def test_torch_measurement(self):
        """Test Exp in a measurement with gradient and torch."""

        import torch

        x = torch.tensor(2.0, requires_grad=True, dtype=float)

        @qp.qnode(qp.device("flagquantum.qubit", wires=1))
        def circuit(x):
            qp.Hadamard(0)
            return qp.expval(Exp(qp.PauliZ(0), x))

        res = circuit(x)
        expected = 0.5 * (torch.exp(x) + torch.exp(-x))
        assert qp.math.allclose(res, expected)

        res.backward()
        expected_grad = 0.5 * (torch.exp(x) - torch.exp(-x))
        assert qp.math.allclose(x.grad, expected_grad)


    @pytest.mark.jax
    def test_jax_measurement(self):
        """Test Exp in a measurement with gradient and jax."""

        import jax
        from jax import numpy as jnp

        x = jnp.array(2.0)

        @qp.qnode(qp.device("flagquantum.qubit", wires=1))
        def circuit(x):
            qp.Hadamard(0)
            return qp.expval(Exp(qp.PauliZ(0), x))

        res = circuit(x)
        expected = 0.5 * (jnp.exp(x) + jnp.exp(-x))
        assert qp.math.allclose(res, expected)

        grad = jax.grad(circuit)(x)
        expected_grad = 0.5 * (jnp.exp(x) - jnp.exp(-x))
        assert qp.math.allclose(grad, expected_grad)


    def test_exp_batching(self):
        """Test execution of a batched Exp operator."""
        dev = qp.device("flagquantum.qubit", wires=1)

        @qp.qnode(dev)
        def circuit(x):
            Exp(qp.PauliX(0), 0.5j * x)
            return qp.expval(qp.PauliY(0))

        x = qp.numpy.array([1.234, 2.34, 3.456])
        res = circuit(x)

        expected = np.sin(x)
        assert qp.math.allclose(res, expected)


class TestDifferentiation:
    """Test generator and parameter_frequency for differentiation"""


    def test_params_can_be_considered_trainable(self):
        """Tests that the parameters of an Exp are considered trainable."""
        dev = qp.device("flagquantum.qubit", wires=1)

        @qp.qnode(dev)
        def circuit(x, coeff):
            Exp(qp.RX(x, 0), coeff)
            return qp.expval(qp.PauliZ(0))

        # This test inspects tape trainability; use a unitary exponential for execution.
        @qp.qnode(dev)
        def physical(x, coeff):
            Exp(qp.X(0), 1j * x * coeff)
            return qp.expval(qp.Z(0))

        assert qp.math.allclose(physical(np.array(2.0), np.array(0.5)), np.cos(2.0))
        tape = qp.workflow.construct_tape(circuit)(np.array(2.0), np.array(0.5))
        assert tape.trainable_params == [0, 1]
