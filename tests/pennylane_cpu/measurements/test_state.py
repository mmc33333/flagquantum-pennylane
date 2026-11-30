# Copyright 2018-2020 Xanadu Quantum Technologies Inc.

# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at

#     http://www.apache.org/licenses/LICENSE-2.0

# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Unit tests for the state module"""

from pennylane_cpu.backend import fq_qubit, cpu_device


import numpy as np
import pytest


import pennylane as qp
from pennylane import numpy as pnp


from pennylane.measurements import DensityMatrixMP, StateMP, density_matrix, expval, state


class TestState:
    """Tests for the state function"""


    @pytest.mark.parametrize("wires", range(2, 5))
    def test_state_shape_and_dtype(self, wires):
        """Test that the state is of correct size and dtype for a trivial circuit"""

        dev = qp.device("flagquantum.qubit", wires=wires)

        @qp.qnode(dev)
        def func():
            return state()

        state_val = func()
        assert state_val.shape == (2**wires,)
        assert state_val.dtype == np.complex128


    def test_return_type_is_state(self):
        """Test that the return type of the observable is State"""

        dev = qp.device("flagquantum.qubit", wires=1)

        @qp.qnode(dev)
        def func():
            qp.Hadamard(0)
            return state()

        tape = qp.workflow.construct_tape(func)()
        obs = tape.observables
        assert len(obs) == 1
        assert isinstance(obs[0], StateMP)


    @pytest.mark.parametrize("wires", range(2, 5))
    def test_state_correct_ghz(self, wires):
        """Test that the correct state is returned when the circuit prepares a GHZ state"""

        dev = qp.device("flagquantum.qubit", wires=wires)

        @qp.qnode(dev)
        def func():
            qp.Hadamard(wires=0)
            for i in range(wires - 1):
                qp.CNOT(wires=[i, i + 1])
            return state()

        state_val = func()
        assert np.allclose(np.sum(np.abs(state_val) ** 2), 1)
        assert np.allclose(state_val[0], 1 / np.sqrt(2))
        assert np.allclose(state_val[-1], 1 / np.sqrt(2))


    def test_return_with_other_types_works(self):
        """Test that no exception is raised when a state is returned along with another return
        type"""

        dev = qp.device("flagquantum.qubit", wires=2)

        @qp.qnode(dev)
        def func():
            qp.Hadamard(wires=0)
            return state(), expval(qp.PauliZ(1))

        res = func()
        assert isinstance(res, tuple)
        assert np.allclose(res[0], np.array([1, 0, 1, 0]) / np.sqrt(2))
        assert np.isclose(res[1], 1)


    @pytest.mark.parametrize("wires", range(2, 5))
    def test_state_equal_to_expected_state(self, wires):
        """Test that the returned state is equal to the expected state for a template circuit"""

        dev = qp.device("flagquantum.qubit", wires=wires)

        weights = np.random.random(
            qp.templates.StronglyEntanglingLayers.shape(n_layers=3, n_wires=wires)
        )

        @qp.qnode(dev)
        def func():
            qp.templates.StronglyEntanglingLayers(weights, wires=range(wires))
            return state()

        state_val = func()
        program = dev.preprocess_transforms()
        scripts, _ = program([qp.workflow.construct_tape(func)()])
        assert len(scripts) == 1
        expected_state, _ = qp.devices.qubit.get_final_state(scripts[0])
        assert np.allclose(state_val, expected_state.flatten())


    @pytest.mark.torch
    def test_interface_torch(self):
        """Test that the state correctly outputs in the torch interface"""
        import torch

        dev = qp.device("flagquantum.qubit", wires=4)

        @qp.qnode(dev, interface="torch")
        def func():
            for i in range(4):
                qp.Hadamard(i)
            return state()

        dtype = torch.complex128
        state_expected = 0.25 * torch.ones(16, dtype=dtype)
        state_val = func()

        assert isinstance(state_val, torch.Tensor)
        assert state_val.dtype == dtype
        assert torch.allclose(state_expected, state_val)
        assert state_val.shape == (16,)


    @pytest.mark.autograd
    def test_jacobian_not_supported(self):
        """Test if an error is raised if the jacobian method is called via qp.grad"""
        dev = qp.device("flagquantum.qubit", wires=4)

        @qp.qnode(dev, diff_method="parameter-shift")
        def func(x):
            for i in range(4):
                qp.RX(x, wires=i)
            return state()

        d_func = qp.jacobian(func)

        with pytest.raises(
            ValueError,
            match=(
                "Computing the gradient of circuits that return the state with the "
                "parameter-shift rule gradient transform is not supported"
            ),
        ):
            d_func(pnp.array(0.1, requires_grad=True))


    @pytest.mark.parametrize("diff_method", ["best", "finite-diff", "parameter-shift"])
    def test_default_qubit(self, diff_method):
        """Test that the returned state is equal to the expected returned state for all of
        PennyLane's built in statevector devices"""

        dev = qp.device("flagquantum.qubit", wires=4)

        @qp.qnode(dev, diff_method=diff_method)
        def func():
            for i in range(4):
                qp.Hadamard(i)
            return state()

        state_val = func()
        state_expected = 0.25 * np.ones(16)

        assert np.allclose(state_val, state_expected)


    @pytest.mark.autograd
    @pytest.mark.parametrize("diff_method", ["best", "finite-diff", "parameter-shift"])
    def test_default_qubit_autograd(self, diff_method):
        """Test that the returned state is equal to the expected returned state for all of
        PennyLane's built in statevector devices"""

        dev = qp.device("flagquantum.qubit", wires=4)

        @qp.qnode(dev, interface="autograd", diff_method=diff_method)
        def func():
            for i in range(4):
                qp.Hadamard(i)
            return state()

        state_val = func()
        state_expected = 0.25 * np.ones(16)

        assert np.allclose(state_val, state_expected)


    @pytest.mark.autograd
    def test_gradient_with_passthru_autograd(self):
        """Test that the gradient of the state is accessible when using default.qubit
        with autograd interface and the backprop diff_method."""

        dev = qp.device("flagquantum.qubit", wires=1)

        @qp.qnode(dev, interface="autograd", diff_method="backprop")
        def func(x):
            qp.RY(x, wires=0)
            return state()

        x = pnp.array(0.1, requires_grad=True)

        def loss_fn(x):
            res = func(x)
            return pnp.real(res)  # This errors without the real. Likely an issue with complex
            # numbers in autograd

        d_loss_fn = qp.jacobian(loss_fn)

        grad = d_loss_fn(x)
        expected = np.array([-0.5 * np.sin(x / 2), 0.5 * np.cos(x / 2)])
        assert np.allclose(grad, expected)


    @pytest.mark.parametrize("wires", [[0, 2, 3, 1], ["a", -1, "b", 1000]])
    def test_custom_wire_labels(self, wires):
        """Test the state when custom wire labels are used"""
        dev = qp.device("flagquantum.qubit", wires=wires)

        @qp.qnode(dev, diff_method="parameter-shift")
        def func():
            for i in range(4):
                qp.Hadamard(wires[i])
            return state()

        state_expected = 0.25 * np.ones(16)
        state_val = func()

        assert np.allclose(state_expected, state_val)


    def test_return_type_is_complex(self):
        """Test that state always returns a complex value."""
        dev = fq_qubit()

        @qp.qnode(dev)
        def func():
            qp.StatePrep([1, 0, 0, 0], wires=[0, 1])
            return state()

        state_val = func()
        assert state_val.dtype == np.complex128
        assert np.array_equal(state_val, [1, 0, 0, 0])


class TestDensityMatrix:  # pylint: disable=too-many-public-methods
    """Tests for the density matrix function"""


    @pytest.mark.parametrize("wires", range(2, 5))
    @pytest.mark.parametrize("dev_name", ["default.qubit", "default.mixed"])
    def test_density_matrix_shape_and_dtype(self, dev_name, wires):
        """Test that the density matrix is of correct size and dtype for a
        trivial circuit"""

        dev = cpu_device(dev_name, wires=wires)

        @qp.qnode(dev)
        def circuit():
            return density_matrix([0])

        state_val = circuit()

        assert state_val.shape == (2, 2)
        assert state_val.dtype == np.complex128


    @pytest.mark.parametrize("dev_name", ["default.qubit", "default.mixed"])
    def test_return_type_is_state(self, dev_name):
        """Test that the return type of the observable is State"""

        dev = cpu_device(dev_name, wires=2)

        @qp.qnode(dev)
        def func():
            qp.Hadamard(0)
            return density_matrix(0)

        tape = qp.workflow.construct_tape(func)()
        obs = tape.observables
        assert len(obs) == 1
        assert isinstance(obs[0], StateMP)


    @pytest.mark.torch
    @pytest.mark.parametrize("dev_name", ["default.qubit", "default.mixed"])
    @pytest.mark.parametrize("diff_method", [None, "backprop"])
    def test_correct_density_matrix_torch(self, dev_name, diff_method):
        """Test that the correct density matrix is returned using torch interface."""
        dev = cpu_device(dev_name, wires=2)

        @qp.qnode(dev, interface="torch", diff_method=diff_method)
        def func():
            qp.Hadamard(wires=0)
            return qp.density_matrix(wires=0)

        density_mat = func()
        expected = np.array([[0.5 + 0.0j, 0.5 + 0.0j], [0.5 + 0.0j, 0.5 + 0.0j]])
        assert np.allclose(expected, density_mat)


    @pytest.mark.jax
    @pytest.mark.parametrize("dev_name", ["default.qubit", "default.mixed"])
    @pytest.mark.parametrize("diff_method", [None, "backprop"])
    def test_correct_density_matrix_jax(self, dev_name, diff_method):
        """Test that the correct density matrix is returned using JAX interface."""
        dev = cpu_device(dev_name, wires=2)

        @qp.qnode(dev, interface="jax", diff_method=diff_method)
        def func():
            qp.Hadamard(wires=0)
            return qp.density_matrix(wires=0)

        density_mat = func()
        expected = np.array([[0.5 + 0.0j, 0.5 + 0.0j], [0.5 + 0.0j, 0.5 + 0.0j]])

        assert np.allclose(expected, density_mat)


    def test_correct_density_matrix_product_state_first_default_mixed(self):
        """Test that the correct density matrix is returned when
        tracing out a product state"""

        dev = qp.device("flagquantum.qubit", wires=2, mode="density_matrix")

        @qp.qnode(dev)
        def func():
            qp.Hadamard(wires=1)
            qp.PauliY(wires=0)
            return density_matrix(0)

        density_first = func()
        expected = np.array([[0.0 + 0.0j, 0.0 + 0.0j], [0.0 + 0.0j, 1.0 + 0.0j]])

        assert np.allclose(expected, density_first)


    def test_correct_density_matrix_product_state_first_default_qubit(self):
        """Test that the correct density matrix is returned when
        tracing out a product state"""

        dev = qp.device("flagquantum.qubit", wires=2)

        @qp.qnode(dev)
        def func():
            qp.Hadamard(wires=1)
            qp.PauliY(wires=0)
            return density_matrix(0), state()

        density_first, dev_state = func()
        expected = np.array([[0.0 + 0.0j, 0.0 + 0.0j], [0.0 + 0.0j, 1.0 + 0.0j]])

        assert np.allclose(expected, density_first)
        assert np.allclose(
            expected,
            qp.density_matrix(wires=0).process_state(state=dev_state, wire_order=dev.wires),
        )


    def test_correct_density_matrix_product_state_second_default_mixed(self):
        """Test that the correct density matrix is returned when
        tracing out a product state"""

        dev = qp.device("flagquantum.qubit", wires=2, mode="density_matrix")

        @qp.qnode(dev)
        def func():
            qp.Hadamard(wires=1)
            qp.PauliY(wires=0)
            return density_matrix(1)

        density_second = func()
        expected = np.array([[0.5 + 0.0j, 0.5 + 0.0j], [0.5 + 0.0j, 0.5 + 0.0j]])
        assert np.allclose(expected, density_second)


    def test_correct_density_matrix_product_state_second_default_qubit(self):
        """Test that the correct density matrix is returned when
        tracing out a product state"""

        dev = qp.device("flagquantum.qubit", wires=2)

        @qp.qnode(dev)
        def func():
            qp.Hadamard(wires=1)
            qp.PauliY(wires=0)
            return density_matrix(1), state()

        density_second, dev_state = func()
        expected = np.array([[0.5 + 0.0j, 0.5 + 0.0j], [0.5 + 0.0j, 0.5 + 0.0j]])
        assert np.allclose(expected, density_second)

        assert np.allclose(
            expected,
            qp.density_matrix(wires=1).process_state(state=dev_state, wire_order=dev.wires),
        )


    @pytest.mark.parametrize("return_wire_order", ([0, 1], [1, 0]))
    def test_correct_density_matrix_product_state_both_default_mixed(self, return_wire_order):
        """Test that the correct density matrix is returned
        for a full product state on two wires."""

        dev = qp.device("flagquantum.qubit", wires=2, mode="density_matrix")

        @qp.qnode(dev)
        def func():
            qp.Hadamard(wires=1)
            qp.PauliY(wires=0)
            return density_matrix(return_wire_order)

        density_both = func()
        single_statevectors = [[0, 1j], [1 / np.sqrt(2), 1 / np.sqrt(2)]]
        expected_statevector = np.kron(*[single_statevectors[w] for w in return_wire_order])
        expected = np.outer(expected_statevector.conj(), expected_statevector)

        assert np.allclose(expected, density_both)


    @pytest.mark.parametrize("return_wire_order", ([0, 1], [1, 0]))
    def test_correct_density_matrix_product_state_both_default_qubit(self, return_wire_order):
        """Test that the correct density matrix is returned
        for a full product state on two wires."""

        dev = qp.device("flagquantum.qubit", wires=2)

        @qp.qnode(dev)
        def func():
            qp.Hadamard(wires=1)
            qp.PauliY(wires=0)
            return density_matrix(return_wire_order), state()

        density_both, dev_state = func()
        single_statevectors = [[0, 1j], [1 / np.sqrt(2), 1 / np.sqrt(2)]]
        expected_statevector = np.kron(*[single_statevectors[w] for w in return_wire_order])
        expected = np.outer(expected_statevector.conj(), expected_statevector)

        assert np.allclose(expected, density_both)

        assert np.allclose(
            expected,
            qp.density_matrix(wires=return_wire_order).process_state(
                state=dev_state, wire_order=dev.wires
            ),
        )


    def test_correct_density_matrix_three_wires_first_two_default_mixed(self):
        """Test that the correct density matrix is returned for an example with three wires,
        and tracing out the third wire."""

        dev = qp.device("flagquantum.qubit", wires=3, mode="density_matrix")

        @qp.qnode(dev)
        def func():
            qp.Hadamard(wires=1)
            qp.PauliY(wires=0)
            return density_matrix([0, 1])

        density_full = func()
        expected = np.array(
            [
                [0.0 + 0.0j, 0.0 + 0.0j, 0.0 + 0.0j, 0.0 + 0.0j],
                [0.0 + 0.0j, 0.0 + 0.0j, 0.0 + 0.0j, 0.0 + 0.0j],
                [0.0 + 0.0j, 0.0 + 0.0j, 0.5 + 0.0j, 0.5 + 0.0j],
                [0.0 + 0.0j, 0.0 + 0.0j, 0.5 + 0.0j, 0.5 + 0.0j],
            ]
        )
        assert np.allclose(expected, density_full)


    def test_correct_density_matrix_three_wires_first_two_default_qubit(self):
        """Test that the correct density matrix is returned for an example with three wires,
        and tracing out the third wire."""

        dev = qp.device("flagquantum.qubit", wires=3)

        @qp.qnode(dev)
        def func():
            qp.Hadamard(wires=1)
            qp.PauliY(wires=0)
            return density_matrix([0, 1]), state()

        density_full, dev_state = func()
        expected = np.array(
            [
                [0.0 + 0.0j, 0.0 + 0.0j, 0.0 + 0.0j, 0.0 + 0.0j],
                [0.0 + 0.0j, 0.0 + 0.0j, 0.0 + 0.0j, 0.0 + 0.0j],
                [0.0 + 0.0j, 0.0 + 0.0j, 0.5 + 0.0j, 0.5 + 0.0j],
                [0.0 + 0.0j, 0.0 + 0.0j, 0.5 + 0.0j, 0.5 + 0.0j],
            ]
        )
        assert np.allclose(expected, density_full)
        assert np.allclose(
            expected,
            qp.density_matrix(wires=[0, 1]).process_state(state=dev_state, wire_order=dev.wires),
        )


    @pytest.mark.parametrize("dev_name", ["default.qubit", "default.mixed"])
    def test_correct_density_matrix_three_wires_last_two(self, dev_name):
        """Test that the correct density matrix is returned for an example with three wires,
        and tracing out the first wire."""

        dev = cpu_device(dev_name, wires=3)

        @qp.qnode(dev)
        def func():
            qp.Hadamard(0)
            qp.Hadamard(1)
            qp.CNOT(wires=[1, 2])
            return qp.density_matrix(wires=[1, 2])

        density = func()
        expected = np.array(
            [
                [
                    [0.5 + 0.0j, 0.0 + 0.0j, 0.0 + 0.0j, 0.5 + 0.0j],
                    [0.0 + 0.0j, 0.0 + 0.0j, 0.0 + 0.0j, 0.0 + 0.0j],
                    [0.0 + 0.0j, 0.0 + 0.0j, 0.0 + 0.0j, 0.0 + 0.0j],
                    [0.5 + 0.0j, 0.0 + 0.0j, 0.0 + 0.0j, 0.5 + 0.0j],
                ]
            ]
        )

        assert np.allclose(expected, density)


    @pytest.mark.parametrize(
        "return_wire_order", ([0], [1], [2], [0, 1], [1, 0], [0, 2], [2, 0], [1, 2, 0], [2, 1, 0])
    )
    def test_correct_density_matrix_three_wires_product_default_mixed(self, return_wire_order):
        """Test that the correct density matrix is returned for an example with
        three wires and a product state, tracing out various combinations."""

        dev = qp.device("flagquantum.qubit", wires=3, mode="density_matrix")

        @qp.qnode(dev)
        def func():
            qp.Hadamard(0)
            qp.PauliX(1)
            qp.PauliZ(2)
            return density_matrix(return_wire_order)

        density_full = func()

        single_states = [[1 / np.sqrt(2), 1 / np.sqrt(2)], [0, 1], [1, 0]]
        if len(return_wire_order) == 1:
            exp_statevector = np.array(single_states[return_wire_order[0]])
        elif len(return_wire_order) == 2:
            i, j = return_wire_order
            exp_statevector = np.kron(single_states[i], single_states[j])
        else:  # len(return_wire_order) == 3
            i, j, k = return_wire_order
            exp_statevector = np.kron(np.kron(single_states[i], single_states[j]), single_states[k])

        expected = np.outer(exp_statevector.conj(), exp_statevector)
        assert np.allclose(expected, density_full)


    @pytest.mark.parametrize(
        "return_wire_order", ([0], [1], [2], [0, 1], [1, 0], [0, 2], [2, 0], [1, 2, 0], [2, 1, 0])
    )
    def test_correct_density_matrix_three_wires_product_default_qubit(self, return_wire_order):
        """Test that the correct density matrix is returned for an example with
        three wires and a product state, tracing out various combinations."""

        dev = qp.device("flagquantum.qubit", wires=3)

        @qp.qnode(dev)
        def func():
            qp.Hadamard(0)
            qp.PauliX(1)
            qp.PauliZ(2)
            return density_matrix(return_wire_order), state()

        density_full, dev_state = func()

        single_states = [[1 / np.sqrt(2), 1 / np.sqrt(2)], [0, 1], [1, 0]]
        if len(return_wire_order) == 1:
            exp_statevector = np.array(single_states[return_wire_order[0]])
        elif len(return_wire_order) == 2:
            i, j = return_wire_order
            exp_statevector = np.kron(single_states[i], single_states[j])
        else:  # len(return_wire_order) == 3
            i, j, k = return_wire_order
            exp_statevector = np.kron(np.kron(single_states[i], single_states[j]), single_states[k])

        expected = np.outer(exp_statevector.conj(), exp_statevector)
        assert np.allclose(expected, density_full)

        assert np.allclose(
            expected,
            qp.density_matrix(wires=return_wire_order).process_state(
                state=dev_state, wire_order=dev.wires
            ),
        )


    @pytest.mark.parametrize("dev_name", ["default.qubit", "default.mixed"])
    def test_correct_density_matrix_mixed_state(self, dev_name):
        """Test that the correct density matrix for an example with a mixed state"""

        dev = cpu_device(dev_name, wires=2)

        @qp.qnode(dev)
        def func():
            qp.Hadamard(0)
            qp.CNOT(wires=[0, 1])
            return qp.density_matrix(wires=[1])

        density = func()

        assert np.allclose(np.array([[0.5 + 0.0j, 0.0 + 0.0j], [0.0 + 0.0j, 0.5 + 0.0j]]), density)


    def test_correct_density_matrix_all_wires_default_mixed(self):
        """Test that the correct density matrix is returned when all wires are given"""

        dev = qp.device("flagquantum.qubit", wires=2, mode="density_matrix")

        @qp.qnode(dev)
        def func():
            qp.Hadamard(0)
            qp.CNOT(wires=[0, 1])
            return qp.density_matrix(wires=[0, 1])

        density = func()
        expected = np.array(
            [
                [0.5 + 0.0j, 0.0 + 0.0j, 0.0 + 0.0j, 0.5 + 0.0j],
                [0.0 + 0.0j, 0.0 + 0.0j, 0.0 + 0.0j, 0.0 + 0.0j],
                [0.0 + 0.0j, 0.0 + 0.0j, 0.0 + 0.0j, 0.0 + 0.0j],
                [0.5 + 0.0j, 0.0 + 0.0j, 0.0 + 0.0j, 0.5 + 0.0j],
            ]
        )

        assert np.allclose(expected, density)


    def test_correct_density_matrix_all_wires_default_qubit(self):
        """Test that the correct density matrix is returned when all wires are given"""

        dev = qp.device("flagquantum.qubit", wires=2)

        @qp.qnode(dev)
        def func():
            qp.Hadamard(0)
            qp.CNOT(wires=[0, 1])
            return qp.density_matrix(wires=[0, 1]), state()

        density, dev_state = func()
        expected = np.array(
            [
                [0.5 + 0.0j, 0.0 + 0.0j, 0.0 + 0.0j, 0.5 + 0.0j],
                [0.0 + 0.0j, 0.0 + 0.0j, 0.0 + 0.0j, 0.0 + 0.0j],
                [0.0 + 0.0j, 0.0 + 0.0j, 0.0 + 0.0j, 0.0 + 0.0j],
                [0.5 + 0.0j, 0.0 + 0.0j, 0.0 + 0.0j, 0.5 + 0.0j],
            ]
        )

        assert np.allclose(expected, density)
        assert np.allclose(
            expected,
            qp.density_matrix(wires=[0, 1]).process_state(state=dev_state, wire_order=dev.wires),
        )


    def test_return_with_other_types_works(self):
        """Test that no exception is raised when a state is returned along with another return
        type"""

        dev = qp.device("flagquantum.qubit", wires=2)

        @qp.qnode(dev)
        def func():
            qp.Hadamard(wires=0)
            return density_matrix(0), expval(qp.PauliZ(1))

        res = func()
        assert isinstance(res, tuple)
        assert np.allclose(res[0], np.ones((2, 2)) / 2)
        assert np.isclose(res[1], 1)


    @pytest.mark.parametrize("wires", [[0, 2], ["a", -1]])
    @pytest.mark.parametrize("dev_name", ["default.qubit", "default.mixed"])
    def test_custom_wire_labels(self, wires, dev_name):
        """Test that the correct density matrix for an example with a mixed
        state when using custom wires"""

        dev = cpu_device(dev_name, wires=wires)

        @qp.qnode(dev)
        def func():
            qp.Hadamard(wires[0])
            qp.CNOT(wires=[wires[0], wires[1]])
            return qp.density_matrix(wires=wires[1])

        density = func()
        expected = np.array([[0.5 + 0.0j, 0.0 + 0.0j], [0.0 + 0.0j, 0.5 + 0.0j]])

        assert np.allclose(expected, density)


    @pytest.mark.parametrize("wires", [[3, 1], ["b", 1000]])
    @pytest.mark.parametrize("dev_name", ["default.qubit", "default.mixed"])
    def test_custom_wire_labels_all_wires(self, wires, dev_name):
        """Test that the correct density matrix for an example with a mixed
        state when using custom wires"""
        dev = cpu_device(dev_name, wires=wires)

        @qp.qnode(dev)
        def func():
            qp.Hadamard(wires[0])
            qp.CNOT(wires=[wires[0], wires[1]])
            return qp.density_matrix(wires=[wires[0], wires[1]])

        density = func()

        assert np.allclose(
            np.array(
                [
                    [0.5 + 0.0j, 0.0 + 0.0j, 0.0 + 0.0j, 0.5 + 0.0j],
                    [0.0 + 0.0j, 0.0 + 0.0j, 0.0 + 0.0j, 0.0 + 0.0j],
                    [0.0 + 0.0j, 0.0 + 0.0j, 0.0 + 0.0j, 0.0 + 0.0j],
                    [0.5 + 0.0j, 0.0 + 0.0j, 0.0 + 0.0j, 0.5 + 0.0j],
                ]
            ),
            density,
        )
