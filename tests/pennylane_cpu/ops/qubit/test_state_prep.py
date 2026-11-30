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
Unit tests for the available qubit state preparation operations.
"""


import numpy as np
import pytest


import pennylane as qp


class TestInputs:
    """Test inputs and pre-processing."""


    @pytest.mark.parametrize(
        "x, msg",
        [
            ([0], "State and wires must have the same length"),
            ([0, 1, 1], "State and wires must have the same length"),
        ],
    )
    def test_wrong_input_bits_exception(self, x, msg):
        """Checks exception if number of features is not same as number of qubits."""

        dev = qp.device("flagquantum.qubit", wires=2)

        @qp.qnode(dev)
        def circuit():
            qp.BasisState(x, wires=range(2))
            return qp.expval(qp.PauliZ(0))

        with pytest.raises(ValueError, match=msg):
            circuit()


    def test_input_not_binary_exception(self):
        """Checks exception if the features contain values other than zero and one."""

        dev = qp.device("flagquantum.qubit", wires=2)

        @qp.qnode(dev)
        def circuit(x=None):
            qp.BasisState(x, wires=range(2))
            return qp.expval(qp.PauliZ(0))

        with pytest.raises(ValueError, match="Basis state must only consist of"):
            circuit(x=[2, 3])


    def test_exception_wrong_dim(self):
        """Checks exception if the number of dimensions of features is incorrect."""

        dev = qp.device("flagquantum.qubit", wires=2)

        @qp.qnode(dev)
        def circuit(x=None):
            qp.BasisState(x, wires=2)
            return qp.expval(qp.PauliZ(0))

        with pytest.raises(ValueError, match="State must be one-dimensional"):
            circuit(x=[[1], [0]])


@pytest.mark.all_interfaces
@pytest.mark.parametrize("interface", ["autograd", "jax", "torch"])
def test_ml_interface(interface):
    """Tests all the ml interfaces."""

    state = qp.math.array([0, 1], like=interface)

    dev = qp.device("flagquantum.qubit", wires=2)

    @qp.qnode(dev)
    def circuit(state):
        qp.BasisState(state, wires=range(2))
        return qp.state()

    res = circuit(state)
    exp = qp.math.array([0, 1, 0, 0])  # |01>
    assert qp.math.allclose(res, exp)


class TestStatePrepIntegration:


    @pytest.mark.parametrize(
        "state, pad_with, expected",
        [
            (np.array([1, 0]), 0, np.array([1, 0, 0, 0])),
            (np.array([1j, 1]) / np.sqrt(2), 0, np.array([1j, 1, 0, 0]) / np.sqrt(2)),
            (np.array([1, 1]) / 2, 0.5, np.array([1, 1, 1, 1]) / 2),
            (np.array([1, 1]) / 2, 0.5j, np.array([1, 1, 1j, 1j]) / 2),
        ],
    )
    def test_StatePrep_padding(self, state, pad_with, expected):
        """Test that StatePrep pads the input state correctly."""

        wires = (0, 1)

        @qp.qnode(qp.device("flagquantum.qubit", wires=2))
        def circuit():
            qp.StatePrep(state, pad_with=pad_with, wires=wires)
            return qp.state()

        assert np.allclose(circuit(), expected)


    @pytest.mark.parametrize(
        "state",
        [
            (np.array([1, 1, 1, 1])),
            (np.array([1, 1j, 1j, 1])),
        ],
    )
    @pytest.mark.parametrize("validate_norm", [True, False])
    def test_StatePrep_normalize(self, state, validate_norm):
        """Test that StatePrep normalizes the input state correctly."""

        wires = (0, 1)

        @qp.qnode(qp.device("flagquantum.qubit", wires=2))
        def circuit():
            qp.StatePrep(state, normalize=True, wires=wires, validate_norm=validate_norm)
            return qp.state()

        assert np.allclose(circuit(), state / 2)


class TestStateVector:
    """Test the state_vector() method of various state-prep operations."""


    @pytest.mark.torch
    def test_StatePrep_torch_differentiable(self):
        """Test that StatePrep works with torch."""
        import torch

        @qp.qnode(qp.device("flagquantum.qubit"), interface="torch")
        def circuit(inputs, weights):
            qp.StatePrep(inputs, wires=[1, 2, 3])
            qp.RY(phi=weights, wires=[0])
            return qp.expval(qp.PauliZ(wires=0))

        features = torch.tensor(
            [[1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]],
            requires_grad=True,
        )
        weights = torch.tensor(0.1, requires_grad=True)
        result = torch.stack([circuit(row, weights) for row in features])
        assert qp.math.get_interface(result) == "torch"
        assert qp.math.shape(result) == (2,)


    def test_StatePrep_backprop_autograd(self):
        """Test backprop with autograd"""

        @qp.qnode(qp.device("flagquantum.qubit"), diff_method="backprop")
        def circuit(state):
            qp.StatePrep(state, wires=(0,))
            qp.S(1)
            return qp.expval(qp.PauliZ(0))

        state = qp.numpy.array([1.0, 0.0])
        grad = qp.jacobian(circuit)(state)
        assert np.array_equal(grad, [2.0, 0.0])


    @pytest.mark.torch
    def test_StatePrep_backprop_torch(self):
        """Test backprop with torch, getting state.grad"""
        import torch

        @qp.qnode(qp.device("flagquantum.qubit"), diff_method="backprop")
        def circuit(state):
            qp.StatePrep(state, wires=(0,))
            qp.S(1)
            return qp.expval(qp.PauliZ(0))

        state = torch.tensor([1.0, 0.0], requires_grad=True)
        res = circuit(state)
        res.backward()
        grad = state.grad
        assert qp.math.get_interface(grad) == "torch"
        assert np.array_equal(grad, [2.0, 0.0])


    @pytest.mark.jax
    def test_StatePrep_backprop_jax(self):
        """Test backprop with jax"""
        import jax

        @qp.qnode(qp.device("flagquantum.qubit"), diff_method="backprop")
        def circuit(state):
            qp.StatePrep(state, wires=(0,))
            qp.S(1)
            return qp.expval(qp.PauliZ(0))

        state = jax.numpy.array([1.0, 0.0])
        grad = jax.jacobian(circuit)(state)
        assert qp.math.get_interface(grad) == "jax"
        assert np.array_equal(grad, [2.0, 0.0])
