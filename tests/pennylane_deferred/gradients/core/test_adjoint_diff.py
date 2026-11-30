# Copyright 2022 Xanadu Quantum Technologies Inc.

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
Tests for the ``adjoint_jacobian`` method of the :mod:`pennylane` :class:`QubitDevice` class.
"""


import pytest
from default_qubit_legacy import DefaultQubitLegacy


import pennylane as qp
from pennylane import numpy as np


class TestAdjointJacobian:
    """Tests for the ``adjoint_jacobian`` method"""


    @pytest.fixture
    def dev(self):
        """Fixture that creates a device with two wires."""
        return DefaultQubitLegacy(wires=2)


    @pytest.mark.autograd
    @pytest.mark.parametrize("theta", np.linspace(-2 * np.pi, 2 * np.pi, 7))
    @pytest.mark.parametrize("G", [qp.RX, qp.RY, qp.RZ])
    def test_pauli_rotation_gradient(self, G, theta, tol, dev):
        """Tests that the automatic gradients of Pauli rotations are correct."""

        with qp.queuing.AnnotatedQueue() as q:
            qp.StatePrep(np.array([1.0, -1.0], requires_grad=False) / np.sqrt(2), wires=0)
            G(theta, wires=[0])
            qp.expval(qp.PauliZ(0))

        tape = qp.tape.QuantumScript.from_queue(q)
        tape.trainable_params = {1}

        calculated_val = dev.adjoint_jacobian(tape)

        # compare to finite differences
        tapes, fn = qp.gradients.finite_diff(tape)
        numeric_val = fn(qp.execute(tapes, dev, None))

        assert isinstance(calculated_val, np.ndarray)
        assert calculated_val.shape == ()
        assert np.allclose(calculated_val, numeric_val, atol=tol, rtol=0)


    @pytest.mark.autograd
    @pytest.mark.parametrize("theta", np.linspace(-2 * np.pi, 2 * np.pi, 7))
    def test_Rot_gradient(self, theta, tol, dev):
        """Tests that the device gradient of an arbitrary Euler-angle-parametrized gate is
        correct."""
        params = np.array([theta, theta**3, np.sqrt(2) * theta])

        with qp.queuing.AnnotatedQueue() as q:
            qp.StatePrep(np.array([1.0, -1.0], requires_grad=False) / np.sqrt(2), wires=0)
            qp.Rot(*params, wires=[0])
            qp.expval(qp.PauliZ(0))

        tape = qp.tape.QuantumScript.from_queue(q)
        tape.trainable_params = {1, 2, 3}

        calculated_val = dev.adjoint_jacobian(tape)

        # compare to finite differences
        tapes, fn = qp.gradients.finite_diff(tape)
        numeric_val = fn(qp.execute(tapes, dev, None))

        assert isinstance(calculated_val, tuple)
        assert len(calculated_val) == 3
        assert all(isinstance(val, np.ndarray) and val.shape == () for val in calculated_val)
        assert np.allclose(calculated_val, numeric_val, atol=tol, rtol=0)


    def test_ry_gradient(self, tol, dev):
        """Test that the gradient of the RY gate matches the exact analytic formula."""

        par = 0.23

        with qp.queuing.AnnotatedQueue() as q:
            qp.RY(par, wires=[0])
            qp.expval(qp.PauliX(0))

        tape = qp.tape.QuantumScript.from_queue(q)
        tape.trainable_params = {0}

        # gradients
        exact = np.cos(par)
        tapes, fn = qp.gradients.finite_diff(tape)
        grad_F = fn(qp.execute(tapes, dev, None))
        grad_A = dev.adjoint_jacobian(tape)

        # different methods must agree
        assert isinstance(grad_A, np.ndarray) and grad_A.shape == ()
        assert np.allclose(grad_F, exact, atol=tol, rtol=0)
        assert np.allclose(grad_A, exact, atol=tol, rtol=0)


    @pytest.mark.autograd
    @pytest.mark.parametrize("obs", [qp.PauliY])
    @pytest.mark.parametrize(
        "op", [qp.RX(0.4, wires=0), qp.CRZ(1.0, wires=[0, 1]), qp.Rot(0.2, -0.1, 0.2, wires=0)]
    )
    def test_gradients(self, op, obs, tol, dev):
        """Tests that the gradients of circuits match between the finite difference and device
        methods."""

        with qp.queuing.AnnotatedQueue() as q:
            qp.Hadamard(wires=0)
            qp.RX(0.543, wires=0)
            qp.CNOT(wires=[0, 1])

            qp.apply(op)

            qp.Rot(1.3, -2.3, 0.5, wires=[0])
            qp.RZ(-0.5, wires=0)
            qp.adjoint(qp.RY(0.5, wires=1))
            qp.CNOT(wires=[0, 1])

            qp.expval(obs(wires=0))
            qp.expval(qp.PauliZ(wires=1))

        tape = qp.tape.QuantumScript.from_queue(q)
        tape.trainable_params = set(range(1, 1 + op.num_params))

        tapes, fn = qp.gradients.finite_diff(tape)
        grad_F = fn(qp.execute(tapes, dev, None))
        grad_D = dev.adjoint_jacobian(tape)

        assert isinstance(grad_D, tuple)
        assert len(grad_D) == 2

        if op.num_params == 1:
            assert all(isinstance(g, np.ndarray) and g.shape == () for g in grad_D)
        else:
            assert all(isinstance(g, tuple) and len(g) == op.num_params for g in grad_D)
            assert all(all(isinstance(_g, np.ndarray) for _g in g) for g in grad_D)

        assert np.allclose(grad_D, grad_F, atol=tol, rtol=0)


    @pytest.mark.autograd
    def test_gradient_gate_with_multiple_parameters(self, tol, dev):
        """Tests that gates with multiple free parameters yield correct gradients."""
        x, y, z = [0.5, 0.3, -0.7]

        with qp.queuing.AnnotatedQueue() as q:
            qp.RX(0.4, wires=[0])
            qp.Rot(x, y, z, wires=[0])
            qp.RY(-0.2, wires=[0])
            qp.expval(qp.PauliZ(0))

        tape = qp.tape.QuantumScript.from_queue(q)
        tape.trainable_params = {1, 2, 3}

        grad_D = dev.adjoint_jacobian(tape)
        tapes, fn = qp.gradients.finite_diff(tape)
        grad_F = fn(qp.execute(tapes, dev, None))

        # gradient has the correct shape and every element is nonzero
        assert isinstance(grad_D, tuple)
        assert len(grad_D) == 3
        assert all(isinstance(g, np.ndarray) for g in grad_D)

        assert np.count_nonzero(grad_D) == 3
        # the different methods agree
        assert np.allclose(grad_D, grad_F, atol=tol, rtol=0)


    def test_use_device_state(self, tol, dev):
        """Tests that when using the device state, the correct answer is still returned."""

        x, y, z = [0.5, 0.3, -0.7]

        with qp.queuing.AnnotatedQueue() as q:
            qp.RX(0.4, wires=[0])
            qp.Rot(x, y, z, wires=[0])
            qp.RY(-0.2, wires=[0])
            qp.expval(qp.PauliZ(0))

        tape = qp.tape.QuantumScript.from_queue(q)
        tape.trainable_params = {1, 2, 3}

        dM1 = dev.adjoint_jacobian(tape)

        qp.execute([tape], dev, None)
        dM2 = dev.adjoint_jacobian(tape, use_device_state=True)

        assert np.allclose(dM1, dM2, atol=tol, rtol=0)


    def test_provide_starting_state(self, tol, dev):
        """Tests provides correct answer when provided starting state."""
        x, y, z = [0.5, 0.3, -0.7]

        with qp.queuing.AnnotatedQueue() as q:
            qp.RX(0.4, wires=[0])
            qp.Rot(x, y, z, wires=[0])
            qp.RY(-0.2, wires=[0])
            qp.expval(qp.PauliZ(0))

        tape = qp.tape.QuantumScript.from_queue(q)
        tape.trainable_params = {1, 2, 3}

        dM1 = dev.adjoint_jacobian(tape)

        qp.execute([tape], dev, None)
        # pylint: disable-next=protected-access
        dM2 = dev.adjoint_jacobian(tape, starting_state=dev._pre_rotated_state)

        assert np.allclose(dM1, dM2, atol=tol, rtol=0)


    def test_with_nontrainable_parametrized(self):
        """Test that a parametrized `QubitUnitary` is accounted for correctly
        when it is not trainable."""

        dev = DefaultQubitLegacy(wires=1)
        par = np.array(0.6)

        def circuit(x):
            qp.RY(x, wires=0)
            qp.QubitUnitary(np.eye(2, requires_grad=False), wires=0)
            return qp.expval(qp.PauliZ(0))

        circ = qp.QNode(circuit, dev, diff_method="adjoint")
        grad_adjoint = qp.jacobian(circ)(par)
        circ = qp.QNode(circuit, dev, diff_method="parameter-shift")
        grad_psr = qp.jacobian(circ)(par)
        assert np.allclose(grad_adjoint, grad_psr)
