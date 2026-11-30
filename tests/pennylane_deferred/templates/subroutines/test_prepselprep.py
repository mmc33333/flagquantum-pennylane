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
Tests for the PrepSelPrep template.
"""


import numpy as np
import pytest


import pennylane as qp


class TestInterfaces:
    """Tests that the template is compatible with interfaces used to compute gradients"""


    params = np.array([0.4, 0.5, 0.1, 0.3])


    exp_grad = [-0.57485039, 0.31253535, -0.717947, 0.48489061]


    @pytest.mark.torch
    def test_torch(self):
        """Test the torch interface"""
        import torch

        dev = qp.device("reference.qubit", wires=5)

        @qp.qnode(dev)
        def circuit(coeffs):
            H = qp.ops.LinearCombination(
                coeffs, [qp.Y(0), qp.Y(1) @ qp.Y(2), qp.X(0), -1 * qp.X(1) @ qp.X(2)]
            )
            qp.PrepSelPrep(H, control=(3, 4))
            return qp.expval(qp.PauliZ(3) @ qp.PauliZ(4))

        params = torch.tensor(self.params)
        res = torch.autograd.functional.jacobian(circuit, params)
        assert qp.math.shape(res) == (4,)
        assert np.allclose(res, self.exp_grad, atol=1e-5)


    @pytest.mark.autograd
    def test_autograd(self):
        """Test the autograd interface"""

        dev = qp.device("reference.qubit", wires=5)

        @qp.qnode(dev)
        def circuit(coeffs):
            H = qp.ops.LinearCombination(
                coeffs, [qp.Y(0), qp.Y(1) @ qp.Y(2), qp.X(0), -1 * qp.X(1) @ qp.X(2)]
            )
            qp.PrepSelPrep(H, control=(3, 4))
            return qp.expval(qp.PauliZ(3) @ qp.PauliZ(4))

        params = qp.numpy.array(self.params, requires_grad=True)
        res = qp.grad(circuit)(params)

        assert qp.math.shape(res) == (4,)
        assert np.allclose(res, self.exp_grad, atol=1e-5)


    @pytest.mark.jax
    def test_jax(self):
        """Test the jax interface"""
        import jax

        dev = qp.device("reference.qubit", wires=5)

        @qp.qnode(dev)
        def circuit(coeffs):
            H = qp.ops.LinearCombination(
                coeffs, [qp.Y(0), qp.Y(1) @ qp.Y(2), qp.X(0), -1 * qp.X(1) @ qp.X(2)]
            )
            qp.PrepSelPrep(H, control=(3, 4))
            return qp.expval(qp.PauliZ(3) @ qp.PauliZ(4))

        res = jax.grad(circuit)(self.params)

        assert qp.math.shape(res) == (4,)
        assert np.allclose(res, self.exp_grad, atol=1e-5)


    @pytest.mark.jax
    def test_jit(self):
        """Test that jax jit works"""
        import jax

        dev = qp.device("reference.qubit", wires=5)

        @jax.jit
        @qp.qnode(dev)
        def circuit(coeffs):
            H = qp.ops.LinearCombination(
                coeffs, [qp.Y(0), qp.Y(1) @ qp.Y(2), qp.X(0), -1 * qp.X(1) @ qp.X(2)]
            )
            qp.PrepSelPrep(H, control=(3, 4))
            return qp.expval(qp.PauliZ(3) @ qp.PauliZ(4))

        res = jax.grad(circuit)(self.params)

        assert qp.math.shape(res) == (4,)
        assert np.allclose(res, self.exp_grad, atol=1e-5)
