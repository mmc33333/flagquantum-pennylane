# Copyright 2018-2022 Xanadu Quantum Technologies Inc.

# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at

#     http://www.apache.org/licenses/LICENSE-2.0

# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Tests for the Adjoint operator wrapper and the adjoint constructor."""


import numpy as np
import pytest


import pennylane as qp
from pennylane import numpy as np


from pennylane.ops.op_math.adjoint import Adjoint, AdjointOperation, adjoint


class TestIntegration:
    """Test the integration of the Adjoint class with qnodes and gradients."""


    @pytest.mark.parametrize(
        "diff_method", ("parameter-shift", "finite-diff", "adjoint", "backprop")
    )
    def test_gradient_adj_rx(self, diff_method):
        @qp.qnode(qp.device("flagquantum.qubit", wires=1), diff_method=diff_method)
        def circuit(x):
            Adjoint(qp.RX(x, wires=0))
            return qp.expval(qp.PauliY(0))

        x = np.array(1.2345, requires_grad=True)

        res = circuit(x)
        expected = np.sin(x)
        assert qp.math.allclose(res, expected)

        grad = qp.grad(circuit)(x)
        expected_grad = np.cos(x)

        assert qp.math.allclose(grad, expected_grad)


    def test_adj_batching(self):
        """Test execution of the adjoint of an operation with batched parameters."""
        dev = qp.device("flagquantum.qubit", wires=1)

        @qp.qnode(dev)
        def circuit(x):
            Adjoint(qp.RX(x, wires=0))
            return qp.expval(qp.PauliY(0))

        x = qp.numpy.array([1.234, 2.34, 3.456])
        res = circuit(x)

        expected = np.sin(x)
        assert qp.math.allclose(res, expected)


class TestAdjointConstructorIntegration:
    """Test circuit execution and gradients with the adjoint transform."""


    def test_single_op(self):
        """Test the adjoint of a single op against analytically expected results."""

        @qp.qnode(qp.device("flagquantum.qubit", wires=1))
        def circ():
            qp.PauliX(0)
            adjoint(qp.S)(0)
            return qp.state()

        res = circ()
        expected = np.array([0, -1j])

        assert np.allclose(res, expected)


    @pytest.mark.autograd
    @pytest.mark.parametrize("diff_method", ("backprop", "adjoint", "parameter-shift"))
    def test_gradient_autograd(self, diff_method):
        """Test gradients through the adjoint transform with autograd."""
        import autograd

        @qp.qnode(qp.device("flagquantum.qubit", wires=1), diff_method=diff_method)
        def circ(x):
            adjoint(qp.RX)(x, wires=0)
            return qp.expval(qp.PauliY(0))

        x = autograd.numpy.array(0.234)
        expected_res = np.sin(x)
        expected_grad = np.cos(x)
        assert qp.math.allclose(circ(x), expected_res)
        assert qp.math.allclose(autograd.grad(circ)(x), expected_grad)


    @pytest.mark.jax
    @pytest.mark.parametrize("diff_method", ("backprop", "adjoint", "parameter-shift"))
    def test_gradient_jax(self, diff_method):
        """Test gradients through the adjoint transform with jax."""
        import jax

        @qp.qnode(qp.device("flagquantum.qubit", wires=1), diff_method=diff_method)
        def circ(x):
            adjoint(qp.RX)(x, wires=0)
            return qp.expval(qp.PauliY(0))

        x = jax.numpy.array(0.234)
        expected_res = jax.numpy.sin(x)
        expected_grad = jax.numpy.cos(x)
        assert qp.math.allclose(circ(x), expected_res)
        assert qp.math.allclose(jax.grad(circ)(x), expected_grad)


    @pytest.mark.torch
    @pytest.mark.parametrize("diff_method", ("backprop", "adjoint", "parameter-shift"))
    def test_gradient_torch(self, diff_method):
        """Test gradients through the adjoint transform with torch."""
        import torch

        @qp.qnode(qp.device("flagquantum.qubit", wires=1), diff_method=diff_method)
        def circ(x):
            adjoint(qp.RX)(x, wires=0)
            return qp.expval(qp.PauliY(0))

        x = torch.tensor(0.234, requires_grad=True)
        y = circ(x)
        y.backward()

        assert qp.math.allclose(y, torch.sin(x))
        assert qp.math.allclose(x.grad, torch.cos(x))
