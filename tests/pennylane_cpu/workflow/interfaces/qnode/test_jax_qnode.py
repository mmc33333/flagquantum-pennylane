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
"""Integration tests for using the JAX-Python interface with a QNode"""

from pennylane_cpu.backend import fq_qubit


import numpy as np
import pytest


import pennylane as qp
from pennylane import qnode
from pennylane.devices import DefaultQubit
from pennylane.exceptions import DeviceError


pytestmark = pytest.mark.jax


jax = pytest.importorskip("jax")


@pytest.mark.parametrize("interface", ["auto", "jax"])
class TestShotsIntegration:
    """Test that the QNode correctly changes shot value, and
    remains differentiable."""


    def test_diff_method_None(self, interface):
        """Test device works with diff_method=None."""

        @qp.set_shots(shots=10)
        @qp.qnode(fq_qubit(), diff_method=None, interface=interface)
        def circuit(x):
            qp.RX(x, wires=0)
            return qp.expval(qp.PauliZ(0))

        assert jax.numpy.allclose(circuit(jax.numpy.array(0.0)), 1)


    def test_changing_shots(self, interface):
        """Test that changing shots works on execution"""
        a, b = jax.numpy.array([0.543, -0.654])

        @qnode(fq_qubit(), diff_method=qp.gradients.param_shift, interface=interface)
        def circuit(a, b):
            qp.RY(a, wires=0)
            qp.RX(b, wires=1)
            qp.CNOT(wires=[0, 1])
            return qp.sample(wires=(0, 1))

        # execute with device default shots (None)
        with pytest.raises(DeviceError):
            circuit(a, b)

        # execute with shots=100
        res = qp.set_shots(shots=100)(circuit)(a, b)
        assert res.shape == (100, 2)


    def test_gradient_integration(self, interface):
        """Test that temporarily setting the shots works
        for gradient computations"""
        a, b = jax.numpy.array([0.543, -0.654])

        @qp.set_shots(shots=30000)
        @qnode(fq_qubit(), diff_method=qp.gradients.param_shift, interface=interface)
        def cost_fn(a, b):
            qp.RY(a, wires=0)
            qp.RX(b, wires=1)
            qp.CNOT(wires=[0, 1])
            return qp.expval(qp.PauliY(1))

        res = jax.grad(cost_fn, argnums=[0, 1])(a, b)

        expected = [np.sin(a) * np.sin(b), -np.cos(a) * np.cos(b)]
        assert np.allclose(res, expected, atol=0.1, rtol=0)


    def test_update_diff_method(self, interface):
        """Test that temporarily setting the shots updates the diff method"""
        a, b = jax.numpy.array([0.543, -0.654])

        dev = fq_qubit()

        @qnode(dev, interface=interface)
        def cost_fn(a, b):
            qp.RY(a, wires=0)
            qp.RX(b, wires=1)
            qp.CNOT(wires=[0, 1])
            return qp.expval(qp.PauliY(1))

        with dev.tracker:
            jax.grad(qp.set_shots(shots=100)(cost_fn))(a, b)
        # since we are using finite shots, use parameter shift
        assert dev.tracker.totals["executions"] == 3

        # if we use the default shots value of None, backprop can now be used
        with dev.tracker:
            jax.grad(cost_fn)(a, b)
        assert dev.tracker.totals["executions"] == 1


def test_no_ops():
    """Test that the return value of the QNode matches in the interface
    even if there are no ops"""

    @qp.qnode(fq_qubit(), interface="jax")
    def circuit():
        qp.Hadamard(wires=0)
        return qp.state()

    res = circuit()
    assert isinstance(res, jax.numpy.ndarray)
