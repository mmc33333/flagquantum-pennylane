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
"""
Unit tests for the Pow arithmetic class of qubit operations
"""


import pytest


import pennylane as qp
from pennylane import numpy as pnp


from pennylane.ops.op_math.pow import Pow, PowOperation
from pennylane.ops.op_math.pow2 import Pow2


class TestIntegration:
    """Test the execution of power gates in a QNode."""


    @pytest.mark.parametrize(
        "diff_method", ("parameter-shift", "finite-diff", "adjoint", "backprop")
    )
    @pytest.mark.parametrize("z", (2, -2, 0.5))
    def test_gradient_pow_rx(self, diff_method, z):
        """Test execution and gradients for a decomposable power operator."""

        @qp.qnode(qp.device("flagquantum.qubit", wires=1), diff_method=diff_method)
        def circuit(x, z):
            Pow2(base=qp.RX(x, wires=0), z=z)
            return qp.expval(qp.PauliY(0))

        x = qp.numpy.array(1.234, requires_grad=True)

        expected = -pnp.sin(x * z)
        assert qp.math.allclose(circuit(x, z), expected)

        grad = qp.grad(circuit)(x, z)
        expected_grad = -z * pnp.cos(x * z)
        assert qp.math.allclose(grad, expected_grad)


    def test_batching_execution(self):
        """Test Pow execution with batched base gate parameters."""
        dev = qp.device("flagquantum.qubit", wires=1)

        @qp.qnode(dev)
        def circuit(x):
            Pow2(qp.RX(x, wires=0), 2.5)
            return qp.expval(qp.PauliY(0))

        x = qp.numpy.array([1.234, 2.34, 3.456])
        res = circuit(x)

        expected = -pnp.sin(x * 2.5)
        assert qp.math.allclose(res, expected)


    def test_non_decomposable_power(self):
        """Test execution of a pow operator that cannot be decomposed."""

        @qp.qnode(qp.device("flagquantum.qubit", wires=1))
        def circ():
            Pow(qp.SX(0), -1)
            return qp.state()

        circ()
