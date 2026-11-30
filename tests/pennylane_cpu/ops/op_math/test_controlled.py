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
"""Unit tests for Controlled"""


from functools import partial


import numpy as np
import pytest


import pennylane as qp
from pennylane import numpy as pnp


from pennylane.ops.op_math.controlled import Controlled, ControlledOp, ctrl


@pytest.mark.parametrize("diff_method", ["backprop", "parameter-shift", "finite-diff"])
class TestDifferentiation:
    """Tests for differentiation"""


    @pytest.mark.autograd
    def test_autograd(self, diff_method):
        """Test differentiation using autograd"""

        dev = qp.device("flagquantum.qubit", wires=2)
        init_state = pnp.array([1.0, -1.0], requires_grad=False) / pnp.sqrt(2)

        @qp.qnode(dev, diff_method=diff_method)
        def circuit(b):
            qp.StatePrep(init_state, wires=0)
            qp.ctrl(qp.RY(b, wires=1), control=0)
            return qp.expval(qp.PauliX(0))

        b = pnp.array(0.123, requires_grad=True)
        res = qp.grad(circuit)(b)
        expected = pnp.sin(b / 2) / 2

        assert pnp.allclose(res, expected)


    @pytest.mark.torch
    def test_torch(self, diff_method):
        """Test differentiation using torch"""
        import torch

        dev = qp.device("flagquantum.qubit", wires=2)
        init_state = torch.tensor(
            [1.0, -1.0], requires_grad=False, dtype=torch.complex128
        ) / pnp.sqrt(2)

        @qp.qnode(dev, diff_method=diff_method)
        def circuit(b):
            qp.StatePrep(init_state, wires=0)
            Controlled(qp.RY(b, wires=1), control_wires=0)
            return qp.expval(qp.PauliX(0))

        b = torch.tensor(0.123, requires_grad=True, dtype=torch.float64)
        loss = circuit(b)
        loss.backward()

        res = b.grad.detach()
        expected = pnp.sin(b.detach() / 2) / 2

        assert pnp.allclose(res, expected)


    @pytest.mark.jax
    @pytest.mark.parametrize("jax_interface", ["auto", "jax"])
    def test_jax(self, diff_method, jax_interface):
        """Test differentiation using JAX"""

        import jax

        jax.config.update("jax_enable_x64", True)

        jnp = jax.numpy

        dev = qp.device("flagquantum.qubit", wires=2)

        @qp.qnode(dev, diff_method=diff_method, interface=jax_interface)
        def circuit(b):
            init_state = np.array([1.0, -1.0]) / pnp.sqrt(2)
            qp.StatePrep(init_state, wires=0)
            qp.ctrl(qp.RY(b, wires=1), control=0)
            return qp.expval(qp.PauliX(0))

        b = jnp.array(0.123)
        res = jax.grad(circuit)(b)
        expected = pnp.sin(b / 2) / 2

        assert pnp.allclose(res, expected)


class TestTapeExpansionWithControlled:
    """Tests expansion of tapes containing Controlled operations"""


    def test_ctrl_with_qnode(self):
        """Test ctrl works when in a qnode cotext."""
        dev = qp.device("flagquantum.qubit", wires=3)

        def my_ansatz(params):
            qp.RY(params[0], wires=0)
            qp.RY(params[1], wires=1)
            qp.CNOT(wires=[0, 1])
            qp.RX(params[2], wires=1)
            qp.RX(params[3], wires=0)
            qp.CNOT(wires=[1, 0])

        def controlled_ansatz(params):
            qp.CRY(params[0], wires=[2, 0])
            qp.CRY(params[1], wires=[2, 1])
            qp.Toffoli(wires=[2, 0, 1])
            qp.CRX(params[2], wires=[2, 1])
            qp.CRX(params[3], wires=[2, 0])
            qp.Toffoli(wires=[2, 1, 0])

        def circuit(ansatz, params):
            qp.RX(pnp.pi / 4.0, wires=2)
            ansatz(params)
            return qp.state()

        params = [0.123, 0.456, 0.789, 1.345]
        circuit1 = qp.qnode(dev)(partial(circuit, ansatz=ctrl(my_ansatz, 2)))
        circuit2 = qp.qnode(dev)(partial(circuit, ansatz=controlled_ansatz))
        res1 = circuit1(params=params)
        res2 = circuit2(params=params)
        assert qp.math.allclose(res1, res2)


@pytest.mark.parametrize("diff_method", ["backprop", "parameter-shift", "finite-diff"])
class TestCtrlTransformDifferentiation:
    """Tests for differentiation"""


    @pytest.mark.autograd
    def test_autograd(self, diff_method):
        """Test differentiation using autograd"""

        dev = qp.device("flagquantum.qubit", wires=2)
        init_state = pnp.array([1.0, -1.0], requires_grad=False) / pnp.sqrt(2)

        @qp.qnode(dev, diff_method=diff_method)
        def circuit(b):
            qp.StatePrep(init_state, wires=0)
            qp.ctrl(qp.RY, control=0)(b, wires=[1])
            return qp.expval(qp.PauliX(0))

        b = pnp.array(0.123, requires_grad=True)
        res = qp.grad(circuit)(b)
        expected = pnp.sin(b / 2) / 2

        assert pnp.allclose(res, expected)


    @pytest.mark.torch
    def test_torch(self, diff_method):
        """Test differentiation using torch"""
        import torch

        dev = qp.device("flagquantum.qubit", wires=2)
        init_state = torch.tensor(
            [1.0, -1.0], requires_grad=False, dtype=torch.complex128
        ) / pnp.sqrt(2)

        @qp.qnode(dev, diff_method=diff_method)
        def circuit(b):
            qp.StatePrep(init_state, wires=0)
            qp.ctrl(qp.RY, control=0)(b, wires=[1])
            return qp.expval(qp.PauliX(0))

        b = torch.tensor(0.123, requires_grad=True, dtype=torch.float64)
        loss = circuit(b)
        loss.backward()

        res = b.grad.detach()
        expected = pnp.sin(b.detach() / 2) / 2

        assert pnp.allclose(res, expected)


    @pytest.mark.jax
    @pytest.mark.parametrize("jax_interface", ["auto", "jax"])
    def test_jax(self, diff_method, jax_interface):
        """Test differentiation using JAX"""

        import jax

        jax.config.update("jax_enable_x64", True)

        jnp = jax.numpy

        dev = qp.device("flagquantum.qubit", wires=2)

        @qp.qnode(dev, diff_method=diff_method, interface=jax_interface)
        def circuit(b):
            init_state = np.array([1.0, -1.0]) / np.sqrt(2)
            qp.StatePrep(init_state, wires=0)
            qp.ctrl(qp.RY, control=0)(b, wires=[1])
            return qp.expval(qp.PauliX(0))

        b = jnp.array(0.123)
        res = jax.grad(circuit)(b)
        expected = pnp.sin(b / 2) / 2

        assert pnp.allclose(res, expected)
