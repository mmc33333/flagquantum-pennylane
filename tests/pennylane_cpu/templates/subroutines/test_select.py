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
Tests for the Select template.
"""


import numpy as np
import pytest
from scipy.stats import unitary_group


import pennylane as qp
from pennylane import numpy as pnp


from pennylane.templates.subroutines.select import (
    _partial_select,
    _select_decomp_multi_control_work_wire,
    _select_decomp_unary,
)


def select_rx_circuit(angles):
    """Circuit that uses Select for tests."""
    qp.RY(0.6135, 0)
    qp.Select([qp.RX(angles[0], wires=[1]), qp.RY(angles[1], wires=[1])], control=0)
    return qp.expval(qp.Z(wires=1))


def manual_rx_circuit(angles):
    """Circuit that manually creates Select for tests."""
    qp.RY(0.6135, 0)
    qp.ctrl(qp.RX(angles[0], wires=[1]), control=0, control_values=0)
    qp.ctrl(qp.RY(angles[1], wires=[1]), control=0)
    return qp.expval(qp.Z(wires=1))


class TestInterfaces:
    """Tests that the template is compatible with all interfaces, including the computation
    of gradients."""


    @pytest.mark.autograd
    def test_autograd(self):
        """Tests the autograd interface."""
        dev = qp.device("flagquantum.qubit", wires=2)

        circuit_default = qp.QNode(manual_rx_circuit, dev)
        circuit_select = qp.QNode(select_rx_circuit, dev)

        input_default = [0.5, 0.2]
        input_grad = pnp.array(input_default, requires_grad=True)

        grad_fn = qp.grad(circuit_default)
        grads = grad_fn(input_grad)

        grad_fn2 = qp.grad(circuit_select)
        grads2 = grad_fn2(input_grad)

        assert qp.math.allclose(grads, grads2)


    @pytest.mark.autograd
    def test_autograd_parameter_shift(self):
        """Tests the autograd interface using the parameter-shift method."""
        dev = qp.device("flagquantum.qubit", wires=2)

        circuit_default = qp.QNode(manual_rx_circuit, dev, diff_method="parameter-shift")
        circuit_select = qp.QNode(select_rx_circuit, dev, diff_method="parameter-shift")

        input_default = [0.5, 0.2]
        input_grad = pnp.array(input_default, requires_grad=True)

        grad_fn = qp.grad(circuit_default)
        grads = grad_fn(input_grad)

        grad_fn2 = qp.grad(circuit_select)
        grads2 = grad_fn2(input_grad)

        assert qp.math.allclose(grads, grads2)


    @pytest.mark.torch
    def test_torch(self):
        """Tests the torch interface."""
        import torch

        dev = qp.device("flagquantum.qubit", wires=2)

        circuit_default = qp.QNode(manual_rx_circuit, dev)
        circuit_torch = qp.QNode(select_rx_circuit, dev)

        input_default = [0.5, 0.2]
        input_torch = torch.tensor(input_default, requires_grad=True)

        assert qp.math.allclose(
            qp.matrix(circuit_default)(input_default), qp.matrix(circuit_torch)(input_torch)
        )
        assert qp.math.get_interface(qp.matrix(circuit_torch)(input_torch)) == "torch"

        res = circuit_default(input_torch)
        res.backward()
        grads = [input_torch.grad]

        res2 = circuit_torch(input_torch)
        res2.backward()
        grads2 = [input_torch.grad]

        assert qp.math.allclose(grads[0], grads2[0])


    @pytest.mark.jax
    @pytest.mark.slow
    def test_jax(self):
        """Tests the jax interface."""
        import jax
        import jax.numpy as jnp

        dev = qp.device("flagquantum.qubit", wires=2)

        input_default = [0.5, 0.2]
        input_jax = jnp.array(input_default)

        circuit_default = qp.QNode(manual_rx_circuit, dev)
        circuit_jax = qp.QNode(select_rx_circuit, dev)

        assert qp.math.allclose(
            qp.matrix(circuit_default)(input_default), qp.matrix(circuit_jax)(input_jax)
        )
        assert qp.math.get_interface(qp.matrix(circuit_jax)(input_jax)) == "jax"

        grad_fn = jax.grad(circuit_default)
        grads = grad_fn(input_jax)

        grad_fn2 = jax.grad(circuit_jax)
        grads2 = grad_fn2(input_jax)

        assert qp.math.allclose(grads, grads2)


    @pytest.mark.jax
    def test_jax_jit(self):
        """Tests jit within the jax interface."""
        import jax

        dev = qp.device("flagquantum.qubit", wires=4)
        ops = [qp.X(2), qp.X(3), qp.Y(2), qp.SWAP([2, 3])]

        @qp.qnode(dev)
        def circuit():
            qp.Select(ops, control=[0, 1])
            return qp.state()

        jit_circuit = jax.jit(circuit)

        assert qp.math.allclose(circuit(), jit_circuit())


num_controls_and_num_ops = (
    [(nc, i) for nc in range(1, 5) for i in range(1, 2**nc + 1)]
    + [(5, 1), (5, 2), (5, 17), (5, 24), (5, 31)]
    + [(6, 3), (6, 8), (6, 27)]
)


@pytest.mark.parametrize("partial", [False, True])
class TestUnaryIterator:
    """Tests for the auxiliary qubit-based unary iterator decomposition of Select."""


    @pytest.mark.parametrize("num_controls, num_ops", num_controls_and_num_ops)
    def test_identity_with_basis_states(self, num_controls, num_ops, partial):
        """Test that the unary iterator is correct by asserting that the identity
        matrix is created by preparing the i-th computational basis state conditioned on the
        i-th basis state in the control qubits."""

        dev = qp.device("flagquantum.qubit")

        # Create angle set so that feeding angles[i] into RX on the i-th control wire will
        # yield broadcasted BasisEmbedding (which does not support broadcasting atm)
        angles = [list(map(int, np.binary_repr(i, width=num_controls))) for i in range(num_ops)]
        angles = np.pi * np.array(angles).T
        control = list(range(num_controls))
        work = list(range(num_controls, 2 * num_controls - 1))
        target = list(range(2 * num_controls - 1, 3 * num_controls - 1))

        ops = [
            qp.BasisEmbedding(qp.math.int_to_binary(i, len(target)), wires=target)
            for i in range(num_ops)
        ]

        @qp.qnode(dev)
        def circuit():
            for w, angle in zip(control, angles, strict=True):
                qp.RX(angle, w)
            _select_decomp_unary(ops=ops, control=control, work_wires=work, partial=partial)
            return qp.probs(target)

        probs = circuit()
        assert np.allclose(probs, np.eye(2**num_controls)[:num_ops])


    @pytest.mark.parametrize("num_controls, num_ops", num_controls_and_num_ops)
    def test_comparison_with_select(self, num_controls, num_ops, seed, partial):
        """Test that the unary iterator is correct by comparing it to the standard Select
        decomposition."""

        angles = [list(map(int, np.binary_repr(i, width=num_controls))) for i in range(num_ops)]
        angles = np.pi * np.array(angles).T
        control = list(range(num_controls))
        work = list(range(num_controls, 2 * num_controls - 1))
        target = [2 * num_controls - 1, 2 * num_controls]

        dev = qp.device("flagquantum.qubit", wires=control + work + target)
        unitaries = unitary_group.rvs(4, size=num_ops, random_state=seed)
        if num_ops == 1:
            unitaries = np.array([unitaries])
        ops = [qp.QubitUnitary(U, wires=target) for U in unitaries]
        adj_ops = [qp.QubitUnitary(U.conj().T, wires=target) for U in unitaries]

        @qp.qnode(dev)
        def circuit():
            for w, angle in zip(control, angles, strict=True):
                qp.RX(angle, w)
            _select_decomp_unary(ops=ops, control=control, work_wires=work, partial=partial)
            qp.Select(adj_ops, control=control, work_wires=None, partial=partial)
            return qp.probs(target)

        probs = circuit()
        exp = np.eye(4)[0]
        assert np.allclose(probs, exp)


@pytest.mark.parametrize("partial", [False, True])
class TestSelectWithWorkWire:
    """Tests for the 1 work-wire decomposition of Select."""


    @pytest.mark.parametrize("num_controls, num_ops", num_controls_and_num_ops)
    def test_identity_with_basis_states(self, num_controls, num_ops, partial):
        """Test that the decomposition is correct by asserting that the identity
        matrix is created by preparing the i-th computational basis state conditioned on the
        i-th basis state in the control qubits."""

        dev = qp.device("flagquantum.qubit")

        # Create angle set so that feeding angles[i] into RX on the i-th control wire will
        # yield broadcasted BasisEmbedding (which does not support broadcasting atm)
        angles = [list(map(int, np.binary_repr(i, width=num_controls))) for i in range(num_ops)]
        angles = np.pi * np.array(angles).T
        control = list(range(num_controls))
        work = [3 * num_controls]
        target = list(range(2 * num_controls - 1, 3 * num_controls - 1))

        ops = [
            qp.BasisEmbedding(qp.math.int_to_binary(i, len(target)), wires=target)
            for i in range(num_ops)
        ]

        @qp.qnode(dev)
        def circuit():
            for w, angle in zip(control, angles, strict=True):
                qp.RX(angle, w)
            _select_decomp_multi_control_work_wire(
                ops=ops, control=control, work_wires=work, partial=partial
            )
            return qp.probs(target)

        probs = circuit()
        assert np.allclose(probs, np.eye(2**num_controls)[:num_ops])


    @pytest.mark.parametrize("num_controls, num_ops", num_controls_and_num_ops)
    def test_comparison_with_select(self, num_controls, num_ops, seed, partial):
        """Test that the decomposition is correct by comparing it to the standard Select
        decomposition."""

        angles = [list(map(int, np.binary_repr(i, width=num_controls))) for i in range(num_ops)]
        angles = np.pi * np.array(angles).T
        control = list(range(num_controls))
        work = [3 * num_controls]
        target = [2 * num_controls - 1, 2 * num_controls]

        dev = qp.device("flagquantum.qubit", wires=control + work + target)
        unitaries = unitary_group.rvs(4, size=num_ops, random_state=seed)
        if num_ops == 1:
            unitaries = np.array([unitaries])
        ops = [qp.QubitUnitary(U, wires=target) for U in unitaries]
        adj_ops = [qp.QubitUnitary(U.conj().T, wires=target) for U in unitaries]

        @qp.qnode(dev)
        def circuit():
            for w, angle in zip(control, angles, strict=True):
                qp.RX(angle, w)
            _select_decomp_multi_control_work_wire(
                ops=ops, control=control, work_wires=work, partial=partial
            )
            qp.Select(adj_ops, control=control, work_wires=None, partial=partial)
            return qp.probs(target)

        probs = circuit()
        exp = np.eye(4)[0]
        assert np.allclose(probs, exp)
