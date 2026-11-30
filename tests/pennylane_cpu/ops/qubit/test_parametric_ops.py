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
Unit tests for the available built-in parametric qubit operations.
"""

from pennylane_cpu.backend import cpu_device


import numpy as np
import pytest


import pennylane as qp
from pennylane import numpy as npp
from pennylane.core.operator import Operator1, Operator2


PARAMETRIZED_OPERATIONS = [
    qp.RX(0.123, wires=0),
    qp.RY(1.434, wires=0),
    qp.RZ(2.774, wires=0),
    qp.PauliRot(0.123, "Y", wires=0),
    qp.IsingXX(0.123, wires=[0, 1]),
    qp.IsingYY(0.123, wires=[0, 1]),
    qp.IsingZZ(0.123, wires=[0, 1]),
    qp.IsingXY(0.123, wires=[0, 1]),
    qp.Rot(0.123, 0.456, 0.789, wires=0),
    qp.PhaseShift(2.133, wires=0),
    qp.PCPhase(1.23, dim=2, wires=[0, 1]),
    qp.ControlledPhaseShift(1.777, wires=[0, 2]),
    qp.CPhase(1.777, wires=[0, 2]),
    qp.CPhaseShift00(1.777, wires=[0, 2]),
    qp.CPhaseShift01(1.777, wires=[0, 2]),
    qp.CPhaseShift10(1.777, wires=[0, 2]),
    qp.MultiRZ(0.112, wires=[1, 2, 3]),
    qp.CRX(0.836, wires=[2, 3]),
    qp.CRY(0.721, wires=[2, 3]),
    qp.CRZ(0.554, wires=[2, 3]),
    qp.U1(0.123, wires=0),
    qp.U2(3.556, 2.134, wires=0),
    qp.U3(2.009, 1.894, 0.7789, wires=0),
    qp.CRot(0.123, 0.456, 0.789, wires=[0, 1]),
    qp.QubitUnitary(np.eye(2) * 1j, wires=0),
    qp.DiagonalQubitUnitary(np.array([1.0, 1.0j]), wires=1),
    qp.ControlledQubitUnitary(np.eye(2) * 1j, wires=[2, 0]),
    qp.SingleExcitation(0.123, wires=[0, 3]),
    qp.SingleExcitationPlus(0.123, wires=[0, 3]),
    qp.SingleExcitationMinus(0.123, wires=[0, 3]),
    qp.DoubleExcitation(0.123, wires=[0, 1, 2, 3]),
    qp.DoubleExcitationPlus(0.123, wires=[0, 1, 2, 3]),
    qp.DoubleExcitationMinus(0.123, wires=[0, 1, 2, 3]),
    qp.PSWAP(0.123, wires=[0, 1]),
    qp.GlobalPhase(0.123),
]


NON_PARAMETRIZED_OPERATIONS = [
    qp.Identity(0),
    qp.S(wires=0),
    qp.SX(wires=0),
    qp.T(wires=0),
    qp.CNOT(wires=[0, 1]),
    qp.CZ(wires=[0, 1]),
    qp.CY(wires=[0, 1]),
    qp.SWAP(wires=[0, 1]),
    qp.ISWAP(wires=[0, 1]),
    qp.SISWAP(wires=[0, 1]),
    qp.SQISW(wires=[0, 1]),
    qp.CSWAP(wires=[0, 1, 2]),
    qp.Toffoli(wires=[0, 1, 2]),
    qp.Hadamard(wires=0),
    qp.PauliX(wires=0),
    qp.PauliZ(wires=0),
    qp.PauliY(wires=0),
    qp.MultiControlledX(wires=[0, 1, 2], control_values=[0, 1]),
    qp.QubitSum(wires=[0, 1, 2]),
]


ALL_OPERATIONS = NON_PARAMETRIZED_OPERATIONS + PARAMETRIZED_OPERATIONS
SPARSE_OPERATIONS = [op for op in ALL_OPERATIONS if op.has_sparse_matrix]


class TestOperations:



    @pytest.mark.parametrize("d", [1, 2, 3, 4])
    @pytest.mark.parametrize("theta", [-np.pi, np.pi / 2, -0.5, 0, 0.5, np.pi / 2, np.pi])
    def test_pcphase_integration(self, theta, d):
        """Test that the PCPhase gate applied to a circuit produces the
        correct final state."""
        wires = [0, 1]
        dev = qp.device("flagquantum.qubit", wires=wires)

        @qp.qnode(dev)
        def circuit(phase, dim):
            for wire in wires:  # Construct equal superposition over all states
                qp.Hadamard(wire)

            qp.PCPhase(phase, dim=dim, wires=wires)  # Apply phase to the first dim entries
            return qp.state()

        def _get_expected_state(phase, dim, size):
            phase = np.exp(1j * phase)
            return np.concatenate([phase * np.ones(dim), phase.conj() * np.ones(size - dim)]) / 2

        assert np.allclose(circuit(theta, d), _get_expected_state(theta, d, 4))


class TestGrad:
    device_methods = [
        ["default.qubit", "finite-diff"],
        ["default.qubit", "parameter-shift"],
        ["default.qubit", "backprop"],
        ["default.qubit", "adjoint"],
    ]


    configuration = []


    @pytest.mark.autograd
    @pytest.mark.parametrize("dev_name,diff_method,phi", configuration)
    def test_pswap_autograd_grad(self, tol, dev_name, diff_method, phi):
        """Test the gradient with Autograd for the gate PSWAP."""

        if diff_method in {"adjoint"}:
            # PSWAP does not have a generator defined
            pytest.skip("PSWAP does not support adjoint")

        dev = cpu_device(dev_name, wires=2)

        psi_0 = 0.1
        psi_1 = 0.2
        psi_2 = 0.3
        psi_3 = 0.4

        init_state = npp.array([psi_0, psi_1, psi_2, psi_3], requires_grad=False)
        norm = np.linalg.norm(init_state)
        init_state /= norm

        @qp.qnode(dev, diff_method=diff_method)
        def circuit(phi):
            qp.StatePrep(init_state, wires=[0, 1])
            qp.PSWAP(phi, wires=[0, 1])
            return qp.expval(qp.PauliY(0))

        expected = 2 * np.cos(phi) * (psi_0 * psi_1 - psi_3 * psi_2) / norm**2

        res = qp.grad(circuit)(phi)
        assert np.allclose(res, expected, atol=tol, rtol=0)


    @pytest.mark.torch
    @pytest.mark.parametrize("dev_name,diff_method,phi", configuration)
    def test_pswap_torch_grad(self, tol, dev_name, diff_method, phi):
        """Test the gradient with Torch for the gate PSWAP."""

        if diff_method in {"adjoint"}:
            # PSWAP does not have a generator defined
            pytest.skip("PSWAP does not support adjoint")

        import torch

        dev = cpu_device(dev_name, wires=2)

        psi_0 = torch.tensor(0.1)
        psi_1 = torch.tensor(0.2)
        psi_2 = torch.tensor(0.3)
        psi_3 = torch.tensor(0.4)

        init_state = torch.tensor([psi_0, psi_1, psi_2, psi_3], requires_grad=False)
        norm = torch.norm(init_state)
        init_state /= norm

        @qp.qnode(dev, diff_method=diff_method)
        def circuit(phi):
            qp.StatePrep(init_state, wires=[0, 1])
            qp.PSWAP(phi, wires=[0, 1])
            return qp.expval(qp.PauliY(0))

        phi = torch.tensor(phi, requires_grad=True)

        expected = 2 * torch.cos(phi) * (psi_0 * psi_1 - psi_3 * psi_2) / norm**2

        result = circuit(phi)
        result.backward()
        res = phi.grad
        assert np.allclose(res, expected.detach(), atol=tol, rtol=0)


    @pytest.mark.jax
    @pytest.mark.parametrize("dev_name,diff_method,phi", configuration)
    def test_pswap_jax_grad(self, tol, dev_name, diff_method, phi):
        """Test the gradient with JAX for the gate PSWAP."""

        if diff_method in {"adjoint"}:
            # PSWAP does not have a generator defined
            pytest.skip("PSWAP does not support adjoint")

        import jax
        import jax.numpy as jnp

        dev = cpu_device(dev_name, wires=2)

        psi_0 = 0.1
        psi_1 = 0.2
        psi_2 = 0.3
        psi_3 = 0.4

        init_state = jnp.array([psi_0, psi_1, psi_2, psi_3])
        norm = jnp.linalg.norm(init_state)
        init_state = init_state / norm

        @qp.qnode(dev, diff_method=diff_method)
        def circuit(phi):
            qp.StatePrep(init_state, wires=[0, 1])
            qp.PSWAP(phi, wires=[0, 1])
            return qp.expval(qp.PauliY(0))

        phi = jnp.array(phi)

        expected = 2 * np.cos(phi) * (psi_0 * psi_1 - psi_3 * psi_2) / norm**2

        res = jax.grad(circuit, argnums=0)(phi)
        assert np.allclose(res, expected, atol=tol, rtol=0)


    @pytest.mark.autograd
    @pytest.mark.parametrize("dev_name,diff_method,phi", configuration)
    def test_isingxx_autograd_grad(self, tol, dev_name, diff_method, phi):
        """Test the gradient for the gate IsingXX."""
        dev = cpu_device(dev_name, wires=2)

        psi_0 = 0.1
        psi_1 = 0.2
        psi_2 = 0.3
        psi_3 = 0.4

        init_state = npp.array([psi_0, psi_1, psi_2, psi_3], requires_grad=False)
        norm = np.linalg.norm(init_state)
        init_state /= norm

        @qp.qnode(dev, diff_method=diff_method)
        def circuit(phi):
            qp.StatePrep(init_state, wires=[0, 1])
            qp.IsingXX(phi, wires=[0, 1])
            return qp.expval(qp.PauliZ(0))

        expected = (
            0.5
            * (1 / norm**2)
            * (
                -np.sin(phi) * (psi_0**2 + psi_1**2 - psi_2**2 - psi_3**2)
                + 2
                * np.sin(phi / 2)
                * np.cos(phi / 2)
                * (-(psi_0**2) - psi_1**2 + psi_2**2 + psi_3**2)
            )
        )

        res = qp.grad(circuit)(phi)
        assert np.allclose(res, expected, atol=tol, rtol=0)


    @pytest.mark.autograd
    @pytest.mark.parametrize("dev_name,diff_method,phi", configuration)
    def test_isingyy_autograd_grad(self, tol, dev_name, diff_method, phi):
        """Test the gradient for the gate IsingYY."""
        dev = cpu_device(dev_name, wires=2)

        psi_0 = 0.1
        psi_1 = 0.2
        psi_2 = 0.3
        psi_3 = 0.4

        init_state = npp.array([psi_0, psi_1, psi_2, psi_3], requires_grad=False)
        norm = np.linalg.norm(init_state)
        init_state /= norm

        @qp.qnode(dev, diff_method=diff_method)
        def circuit(phi):
            qp.StatePrep(init_state, wires=[0, 1])
            qp.IsingYY(phi, wires=[0, 1])
            return qp.expval(qp.PauliZ(0))

        expected = (
            0.5
            * (1 / norm**2)
            * (
                -np.sin(phi) * (psi_0**2 + psi_1**2 - psi_2**2 - psi_3**2)
                + 2
                * np.sin(phi / 2)
                * np.cos(phi / 2)
                * (-(psi_0**2) - psi_1**2 + psi_2**2 + psi_3**2)
            )
        )

        res = qp.grad(circuit)(phi)
        assert np.allclose(res, expected, atol=tol, rtol=0)


    @pytest.mark.autograd
    @pytest.mark.parametrize("dev_name,diff_method,phi", configuration)
    def test_isingzz_autograd_grad(self, tol, dev_name, diff_method, phi):
        """Test the gradient for the gate IsingZZ."""
        dev = cpu_device(dev_name, wires=2)

        psi_0 = 0.1
        psi_1 = 0.2
        psi_2 = 0.3
        psi_3 = 0.4

        init_state = npp.array([psi_0, psi_1, psi_2, psi_3], requires_grad=False)
        norm = np.linalg.norm(init_state)
        init_state /= norm

        @qp.qnode(dev, diff_method=diff_method)
        def circuit(phi):
            qp.StatePrep(init_state, wires=[0, 1])
            qp.IsingZZ(phi, wires=[0, 1])
            return qp.expval(qp.PauliX(0))

        phi = npp.array(phi, requires_grad=True)

        expected = (1 / norm**2) * (-2 * (psi_0 * psi_2 + psi_1 * psi_3) * np.sin(phi))

        res = qp.grad(circuit)(phi)
        assert np.allclose(res, expected, atol=tol, rtol=0)


    @pytest.mark.autograd
    @pytest.mark.parametrize("dev_name,diff_method,phi", configuration)
    def test_isingxy_autograd_grad(self, tol, dev_name, diff_method, phi):
        """Test the gradient with Autograd for the gate IsingXY."""
        dev = cpu_device(dev_name, wires=2)

        psi_0 = 0.1
        psi_1 = 0.2
        psi_2 = 0.3
        psi_3 = 0.4

        init_state = npp.array([psi_0, psi_1, psi_2, psi_3], requires_grad=False)
        norm = np.linalg.norm(init_state)
        init_state /= norm

        @qp.qnode(dev, diff_method=diff_method)
        def circuit(phi):
            qp.StatePrep(init_state, wires=[0, 1])
            qp.IsingXY(phi, wires=[0, 1])
            return qp.expval(qp.PauliZ(0))

        phi = npp.array(phi, requires_grad=True)

        expected = (1 / norm**2) * (psi_2**2 - psi_1**2) * np.sin(phi)

        res = qp.grad(circuit)(phi)
        assert np.allclose(res, expected, atol=tol, rtol=0)


    @pytest.mark.autograd
    @pytest.mark.parametrize("dev_name,diff_method", device_methods)
    @pytest.mark.parametrize("wires", [(0, 1), (1, 0)])
    def test_globalphase_autograd_grad(self, tol, dev_name, diff_method, wires):
        """Test the gradient with Autograd for a controlled GlobalPhase."""

        dev = cpu_device(dev_name, wires=2)

        @qp.qnode(dev, diff_method=diff_method)
        def circuit(x):
            qp.Identity(wires[0])
            qp.GlobalPhase(x)
            qp.Hadamard(wires[1])
            qp.ctrl(qp.GlobalPhase(x), control=wires[1])
            qp.Hadamard(wires[1])
            return qp.expval(qp.PauliZ(wires[1]))

        phi = npp.array(2.1, requires_grad=True)

        expected = [-0.8632093]

        res = qp.grad(circuit)(phi)
        assert np.allclose(res, expected, atol=tol, rtol=0)


    @pytest.mark.jax
    @pytest.mark.parametrize("dev_name,diff_method,phi", configuration)
    def test_isingxy_jax_grad(self, tol, dev_name, diff_method, phi):
        """Test the gradient with JAX for the gate IsingXY."""

        if diff_method in {"finite-diff"}:
            pytest.skip("Test does not support finite-diff")

        if diff_method in {"parameter-shift"}:
            pytest.skip("Test does not support parameter-shift")

        import jax
        import jax.numpy as jnp

        dev = cpu_device(dev_name, wires=2)

        psi_0 = 0.1
        psi_1 = 0.2
        psi_2 = 0.3
        psi_3 = 0.4

        init_state = jnp.array([psi_0, psi_1, psi_2, psi_3])
        norm = jnp.linalg.norm(init_state)
        init_state = init_state / norm

        @qp.qnode(dev, diff_method=diff_method)
        def circuit(phi):
            qp.StatePrep(init_state, wires=[0, 1])
            qp.IsingXY(phi, wires=[0, 1])
            return qp.expval(qp.PauliZ(0))

        phi = jnp.array(phi)

        expected = (1 / norm**2) * (psi_2**2 - psi_1**2) * np.sin(phi)

        res = jax.grad(circuit, argnums=0)(phi)
        assert np.allclose(res, expected, atol=tol, rtol=0)


    @pytest.mark.jax
    @pytest.mark.parametrize("dev_name,diff_method,phi", configuration)
    def test_isingxx_jax_grad(self, tol, dev_name, diff_method, phi):
        """Test the gradient for the gate IsingXX."""

        if diff_method in {"finite-diff"}:
            pytest.skip("Test does not support finite-diff")

        if diff_method in {"parameter-shift"}:
            pytest.skip("Test does not support parameter-shift")

        import jax
        import jax.numpy as jnp

        dev = cpu_device(dev_name, wires=2)

        psi_0 = 0.1
        psi_1 = 0.2
        psi_2 = 0.3
        psi_3 = 0.4

        init_state = jnp.array([psi_0, psi_1, psi_2, psi_3])
        norm = jnp.linalg.norm(init_state)
        init_state = init_state / norm

        @qp.qnode(dev, diff_method=diff_method)
        def circuit(phi):
            qp.StatePrep(init_state, wires=[0, 1])
            qp.IsingXX(phi, wires=[0, 1])
            return qp.expval(qp.PauliZ(0))

        phi = jnp.array(phi)

        expected = (
            0.5
            * (1 / norm**2)
            * (
                -np.sin(phi) * (psi_0**2 + psi_1**2 - psi_2**2 - psi_3**2)
                + 2
                * np.sin(phi / 2)
                * np.cos(phi / 2)
                * (-(psi_0**2) - psi_1**2 + psi_2**2 + psi_3**2)
            )
        )

        res = jax.grad(circuit, argnums=0)(phi)
        assert np.allclose(res, expected, atol=tol, rtol=0)


    @pytest.mark.jax
    @pytest.mark.parametrize("dev_name,diff_method,phi", configuration)
    def test_isingyy_jax_grad(self, tol, dev_name, diff_method, phi):
        """Test the gradient for the gate IsingYY."""

        if diff_method in {"finite-diff"}:
            pytest.skip("Test does not support finite-diff")

        if diff_method in {"parameter-shift"}:
            pytest.skip("Test does not support parameter-shift")

        import jax
        import jax.numpy as jnp

        dev = cpu_device(dev_name, wires=2)

        psi_0 = 0.1
        psi_1 = 0.2
        psi_2 = 0.3
        psi_3 = 0.4

        init_state = jnp.array([psi_0, psi_1, psi_2, psi_3])
        norm = jnp.linalg.norm(init_state)
        init_state = init_state / norm

        @qp.qnode(dev, diff_method=diff_method)
        def circuit(phi):
            qp.StatePrep(init_state, wires=[0, 1])
            qp.IsingYY(phi, wires=[0, 1])
            return qp.expval(qp.PauliZ(0))

        phi = jnp.array(phi)

        expected = (
            0.5
            * (1 / norm**2)
            * (
                -np.sin(phi) * (psi_0**2 + psi_1**2 - psi_2**2 - psi_3**2)
                + 2
                * np.sin(phi / 2)
                * np.cos(phi / 2)
                * (-(psi_0**2) - psi_1**2 + psi_2**2 + psi_3**2)
            )
        )

        res = jax.grad(circuit, argnums=0)(phi)
        assert np.allclose(res, expected, atol=tol, rtol=0)


    @pytest.mark.jax
    @pytest.mark.parametrize("dev_name,diff_method,phi", configuration)
    def test_isingzz_jax_grad(self, tol, dev_name, diff_method, phi):
        """Test the gradient for the gate IsingZZ."""

        if diff_method in {"finite-diff"}:
            pytest.skip("Test does not support finite-diff")

        if diff_method in {"parameter-shift"}:
            pytest.skip("Test does not support parameter-shift")

        import jax
        import jax.numpy as jnp

        dev = cpu_device(dev_name, wires=2)

        psi_0 = 0.1
        psi_1 = 0.2
        psi_2 = 0.3
        psi_3 = 0.4

        init_state = jnp.array([psi_0, psi_1, psi_2, psi_3])
        norm = jnp.linalg.norm(init_state)
        init_state = init_state / norm

        @qp.qnode(dev, diff_method=diff_method)
        def circuit(phi):
            qp.StatePrep(init_state, wires=[0, 1])
            qp.IsingZZ(phi, wires=[0, 1])
            return qp.expval(qp.PauliX(0))

        phi = jnp.array(phi)

        expected = (1 / norm**2) * (-2 * (psi_0 * psi_2 + psi_1 * psi_3) * np.sin(phi))

        res = jax.grad(circuit, argnums=0)(phi)
        assert np.allclose(res, expected, atol=tol, rtol=0)


    @pytest.mark.jax
    @pytest.mark.xfail(
        reason="jax.jacobian requires complex inputs which RX doesn't support anymore"
    )
    @pytest.mark.parametrize("par", np.linspace(0, 2 * np.pi, 3))
    def test_qnode_with_rx_and_state_jacobian_jax(self, par, tol):
        """Test the jacobian of a complex valued QNode that contains a rotation
        using the JAX interface."""
        import jax

        dev = qp.device("flagquantum.qubit", wires=1)

        @qp.qnode(dev, diff_method="backprop")
        def test(x):
            qp.RX(x, wires=[0])
            return qp.state()

        res = jax.jacobian(test, holomorphic=True)(par + 0j)
        expected = -1 / 2 * np.sin(par / 2), -1 / 2 * 1j * np.cos(par / 2)
        assert np.allclose(res, expected, atol=tol, rtol=0)


    @pytest.mark.parametrize("dev_name,diff_method,phi", configuration)
    def test_pcphase_grad(self, dev_name, diff_method, phi):
        """Test pcphase operator gradient"""
        if diff_method in {"adjoint"}:
            pytest.skip("PCPhase does not support adjoint diff")

        dev = cpu_device(dev_name, wires=[0, 1])
        expected_grad = -4 * npp.cos(phi) * npp.sin(phi)  # computed by hand

        @qp.qnode(dev, diff_method=diff_method)
        def circ(phi):
            qp.Hadamard(wires=0)
            qp.Hadamard(wires=1)

            qp.PCPhase(phi, dim=2, wires=[0, 1])

            qp.Hadamard(wires=0)
            qp.Hadamard(wires=1)
            return qp.expval(qp.PauliZ(wires=0))

        phi = npp.array(phi, requires_grad=True)
        computed_grad = qp.grad(circ)(phi)
        assert np.isclose(computed_grad, expected_grad)


    @pytest.mark.torch
    @pytest.mark.parametrize("dev_name,diff_method,phi", configuration)
    def test_pcphase_grad_torch(self, dev_name, diff_method, phi):
        """Test pcphase operator gradient"""
        if diff_method in {"adjoint"}:
            pytest.skip("PCPHase does not support adjoint diff")

        import torch

        dev = cpu_device(dev_name, wires=[0, 1])
        expected_grad = torch.tensor(-4 * npp.cos(phi) * npp.sin(phi))  # computed by hand
        phi = torch.tensor(phi, requires_grad=True)

        @qp.qnode(dev, diff_method=diff_method)
        def circ(phi):
            qp.Hadamard(wires=0)
            qp.Hadamard(wires=1)

            qp.PCPhase(phi, dim=2, wires=[0, 1])

            qp.Hadamard(wires=0)
            qp.Hadamard(wires=1)
            return qp.expval(qp.PauliZ(wires=0))

        res = circ(phi)
        res.backward()
        assert np.isclose(phi.grad, expected_grad)


    @pytest.mark.jax
    @pytest.mark.parametrize("dev_name,diff_method,phi", configuration)
    def test_pcphase_grad_jax(self, dev_name, diff_method, phi):
        """Test pcphase operator gradient"""
        if diff_method in {"adjoint"}:
            pytest.skip("PCPHase does not support adjoint diff")

        import jax
        import jax.numpy as jnp

        dev = cpu_device(dev_name, wires=[0, 1])
        expected_grad = jnp.array(-4 * npp.cos(phi) * npp.sin(phi))  # computed by hand
        phi = jnp.array(phi)

        @qp.qnode(dev, diff_method=diff_method)
        def circ(phi):
            qp.Hadamard(wires=0)
            qp.Hadamard(wires=1)

            qp.PCPhase(phi, dim=2, wires=[0, 1])

            qp.Hadamard(wires=0)
            qp.Hadamard(wires=1)
            return qp.expval(qp.PauliZ(wires=0))

        computed_grad = jax.grad(circ, argnums=0)(phi)
        assert np.isclose(computed_grad, expected_grad)


    @pytest.mark.jax
    @pytest.mark.parametrize("dev_name,diff_method", device_methods)
    @pytest.mark.parametrize("wires", [(1, 0), (0, 1)])
    def test_globalphase_jax_grad(self, tol, dev_name, diff_method, wires):
        """Test the gradient with JAX for a controlled GlobalPhase."""

        import jax
        import jax.numpy as jnp

        jax.config.update("jax_enable_x64", True)

        dev = cpu_device(dev_name, wires=2)

        @qp.qnode(dev, diff_method=diff_method)
        def circuit(x):
            qp.Identity(wires[0])
            qp.Hadamard(wires[1])
            qp.ctrl(qp.GlobalPhase(x), control=wires[1])
            qp.Hadamard(wires[1])
            return qp.expval(qp.PauliZ(wires[1]))

        phi = jnp.array(2.1)

        expected = [-0.8632093]

        res = jax.grad(circuit, argnums=0)(phi)
        assert np.allclose(res, expected, atol=tol, rtol=0)


    @pytest.mark.torch
    @pytest.mark.parametrize("dev_name,diff_method", device_methods)
    @pytest.mark.parametrize("wires", [(1, 0), (0, 1)])
    def test_globalphase_torch_grad(self, tol, dev_name, diff_method, wires):
        """Test the gradient with Torch for a controlled GlobalPhase."""

        import torch

        dev = cpu_device(dev_name, wires=2)

        @qp.qnode(dev, diff_method=diff_method)
        def circuit(x):
            qp.Identity(wires[0])
            qp.Hadamard(wires[1])
            qp.ctrl(qp.GlobalPhase(x), control=wires[1])
            qp.Hadamard(wires[1])
            return qp.expval(qp.PauliZ(wires[1]))

        phi = torch.tensor(2.1, requires_grad=True, dtype=torch.float64)

        expected = [-0.8632093]

        result = circuit(phi)
        result.backward()
        res = phi.grad
        assert np.allclose(res, expected, atol=tol, rtol=0)


class TestPauliRot:  # pylint: disable=too-many-public-methods
    """Test the PauliRot operation."""


    @pytest.mark.parametrize("angle", npp.linspace(0, 2 * np.pi, 7, requires_grad=True))
    @pytest.mark.parametrize("pauli_word", ["XX", "YY", "ZZ"])
    def test_differentiability(self, angle, pauli_word, tol):
        """Test that differentiation of PauliRot works."""

        dev = qp.device("flagquantum.qubit", wires=2)

        @qp.qnode(dev)
        def circuit(theta):
            qp.PauliRot(theta, pauli_word, wires=[0, 1])

            return qp.expval(qp.PauliZ(0) @ qp.PauliZ(1))

        gradient = np.squeeze(qp.grad(circuit)(angle))

        assert gradient == pytest.approx(
            0.5 * (circuit(angle + np.pi / 2) - circuit(angle - np.pi / 2)), abs=tol
        )


    @pytest.mark.parametrize("pauli_word", ["XX", "YY", "ZZ"])
    def test_differentiability_broadcasted(self, pauli_word, tol):
        """Test that differentiation of PauliRot works with broadcasted parameters."""

        dev = qp.device("flagquantum.qubit", wires=2)

        @qp.qnode(dev)
        def circuit(theta):
            qp.PauliRot(theta, pauli_word, wires=[0, 1])
            return qp.expval(qp.PauliZ(0) @ qp.PauliZ(1))

        angle = npp.linspace(0, 2 * np.pi, 7, requires_grad=True)
        jac = qp.jacobian(circuit)(angle)

        assert np.allclose(
            jac,
            0.5 * (circuit(angle + np.pi / 2) - circuit(angle - np.pi / 2)),
            atol=tol,
        )


    @pytest.mark.parametrize("angle", npp.linspace(0, 2 * np.pi, 7, requires_grad=True))
    def test_decomposition_integration(self, angle):
        """Test that the decompositon of PauliRot yields the same results."""

        dev = qp.device("flagquantum.qubit", wires=2)

        @qp.qnode(dev)
        def circuit(theta):
            qp.PauliRot(theta, "XX", wires=[0, 1])

            return qp.expval(qp.PauliZ(0))

        @qp.qnode(dev)
        def decomp_circuit(theta):
            qp.PauliRot.compute_decomposition(theta, wires=[0, 1], pauli_word="XX")
            return qp.expval(qp.PauliZ(0))

        assert np.allclose(circuit(angle), decomp_circuit(angle))
        assert np.allclose(qp.grad(circuit)(angle), qp.grad(decomp_circuit)(angle))


class TestMultiRZ:
    """Test the MultiRZ operation."""


    @pytest.mark.parametrize("angle", npp.linspace(0, 2 * np.pi, 7, requires_grad=True))
    def test_differentiability(self, angle, tol):
        """Test that differentiation of MultiRZ works."""

        dev = qp.device("flagquantum.qubit", wires=2)

        @qp.qnode(dev)
        def circuit(theta):
            qp.Hadamard(0)
            qp.MultiRZ(theta, wires=[0, 1])

            return qp.expval(qp.PauliX(0))

        gradient = np.squeeze(qp.grad(circuit)(angle))

        assert gradient == pytest.approx(
            0.5 * (circuit(angle + np.pi / 2) - circuit(angle - np.pi / 2)), abs=tol
        )


    def test_differentiability_broadcasted(self, tol):
        """Test that differentiation of MultiRZ works."""

        dev = qp.device("flagquantum.qubit", wires=2)

        @qp.qnode(dev)
        def circuit(theta):
            qp.Hadamard(0)
            qp.Hadamard(1)
            qp.MultiRZ(theta, wires=[0, 1])

            return qp.expval(qp.PauliX(0) @ qp.PauliX(1))

        angle = npp.linspace(0, 2 * np.pi, 7, requires_grad=True)
        jac = qp.jacobian(circuit)(angle)

        assert np.allclose(
            jac, 0.5 * (circuit(angle + np.pi / 2) - circuit(angle - np.pi / 2)), atol=tol
        )


    @pytest.mark.parametrize("angle", npp.linspace(0, 2 * np.pi, 7, requires_grad=True))
    def test_decomposition_integration(self, angle):
        """Test that the decompositon of MultiRZ yields the same results."""
        angle = qp.numpy.array(angle)
        dev = qp.device("flagquantum.qubit", wires=2)

        @qp.qnode(dev)
        def circuit(theta):
            qp.Hadamard(0)
            qp.MultiRZ(theta, wires=[0, 1])

            return qp.expval(qp.PauliX(0))

        @qp.qnode(dev)
        def decomp_circuit(theta):
            qp.Hadamard(0)
            qp.MultiRZ.compute_decomposition(theta, wires=[0, 1])

            return qp.expval(qp.PauliX(0))

        assert np.allclose(circuit(angle), decomp_circuit(angle))
        assert np.allclose(qp.jacobian(circuit)(angle), qp.jacobian(decomp_circuit)(angle))


rotations = [
    qp.RX,
    qp.RY,
    qp.RZ,
    qp.PhaseShift,
    qp.PCPhase,
    qp.ControlledPhaseShift,
    qp.Rot,
    qp.MultiRZ,
    qp.CRX,
    qp.CRY,
    qp.CRZ,
    qp.CRot,
    qp.U1,
    qp.U2,
    qp.U3,
    qp.IsingXX,
    qp.IsingYY,
    qp.IsingZZ,
    qp.IsingXY,
    qp.PSWAP,
]


class TestSimplify:
    """Test rotation simplification methods."""


    @staticmethod
    def get_unsimplified_op(op_class):
        # construct the parameters of the op
        if op_class.num_params == 1:
            params = npp.array([[-50.0, 3.0, 50.0]])
        elif op_class.num_params == 2:
            params = npp.array([[-50.0, 3.0, 50.0], [3.0, 50.0, -50.0]])
        else:
            params = npp.array([[-50.0, 3.0, 50.0], [3.0, 50.0, -50.0], [50.0, -50.0, 3.0]])

        # construct the wires
        if hasattr(op_class, "num_wires") and op_class.num_wires == 1:
            wires = 0
        else:
            wires = [0, 1]

        if op_class == qp.PCPhase:
            return op_class(*params, dim=2, wires=wires)
        return op_class(*params, wires)


    @staticmethod
    def _get_params_wires(op):
        return op.data, op.wires


    @pytest.mark.autograd
    @pytest.mark.parametrize("op", rotations)
    def test_simplify_rotations_grad_autograd(self, op):
        """Test the gradient of an op after simplication for the autograd interface"""
        dev = qp.device("flagquantum.qubit", wires=2)

        if issubclass(op, Operator1):

            @qp.qnode(dev)
            def circuit(simplify, wires, *params, **hyperparams):
                if simplify:
                    qp.simplify(op(*params, wires=wires, **hyperparams))
                else:
                    op(*params, wires=wires, **hyperparams)

                return qp.expval(qp.PauliZ(0))

            unsimplified_op = self.get_unsimplified_op(op)
            params, wires = self._get_params_wires(unsimplified_op)
            hyperparams = {"dim": 2} if unsimplified_op.name == "PCPhase" else {}

            for i in range(params[0].shape[0]):
                parameters = [p[i] for p in params]

                unsimplified_res = circuit(False, wires, *parameters, **hyperparams)
                simplified_res = circuit(True, wires, *parameters, **hyperparams)

                unsimplified_grad = qp.grad(circuit, argnums=list(range(2, 2 + len(parameters))))(
                    False,
                    wires,
                    *parameters,
                    **hyperparams,
                )
                simplified_grad = qp.grad(circuit, argnums=list(range(2, 2 + len(parameters))))(
                    True,
                    wires,
                    *parameters,
                    **hyperparams,
                )

                assert qp.math.allclose(unsimplified_res, simplified_res)
                assert qp.math.allclose(unsimplified_grad, simplified_grad)
        else:

            @qp.qnode(dev)
            def circuit(simplify, wires, *args, **kwargs):
                if simplify:
                    qp.simplify(op(*args, wires=wires, **kwargs))
                else:
                    op(*args, wires=wires, **kwargs)

                return qp.expval(qp.PauliZ(0))

            unsimplified_op = self.get_unsimplified_op(op)

            angle = next(iter(unsimplified_op.dynamic_args))
            for i in range(unsimplified_op.dynamic_args[angle].shape[0]):
                flat_dyn_args = [p[i] for p in unsimplified_op.dynamic_args.values()]

                unsimplified_res = circuit(
                    False,
                    unsimplified_op.wires,
                    *flat_dyn_args,
                    **unsimplified_op.static_args,
                    **unsimplified_op.compilable_args,
                    **unsimplified_op.hybrid_args,
                )
                simplified_res = circuit(
                    True,
                    unsimplified_op.wires,
                    *flat_dyn_args,
                    **unsimplified_op.static_args,
                    **unsimplified_op.compilable_args,
                    **unsimplified_op.hybrid_args,
                )

                unsimplified_grad = qp.grad(
                    circuit, argnums=list(range(2, 2 + len(flat_dyn_args)))
                )(
                    False,
                    unsimplified_op.wires,
                    *flat_dyn_args,
                    **unsimplified_op.static_args,
                    **unsimplified_op.compilable_args,
                    **unsimplified_op.hybrid_args,
                )
                simplified_grad = qp.grad(circuit, argnums=list(range(2, 2 + len(flat_dyn_args))))(
                    True,
                    unsimplified_op.wires,
                    *flat_dyn_args,
                    **unsimplified_op.static_args,
                    **unsimplified_op.compilable_args,
                    **unsimplified_op.hybrid_args,
                )

                assert qp.math.allclose(unsimplified_res, simplified_res)
                assert qp.math.allclose(unsimplified_grad, simplified_grad)


    @pytest.mark.torch
    @pytest.mark.parametrize("op", rotations)
    def test_simplify_rotations_grad_torch(self, op):
        """Test the gradient of an op after simplication for the torch interface"""
        import torch

        dev = qp.device("flagquantum.qubit", wires=2)

        if issubclass(op, Operator1):

            @qp.qnode(dev)
            def circuit(simplify, wires, *params, **hyperparams):
                if simplify:
                    qp.simplify(op(*params, wires=wires, **hyperparams))
                else:
                    op(*params, wires=wires, **hyperparams)

                return qp.expval(qp.PauliZ(0))

            unsimplified_op = self.get_unsimplified_op(op)
            params, wires = self._get_params_wires(unsimplified_op)
            hyperparams = {"dim": 2} if unsimplified_op.name == "PCPhase" else {}

            for i in range(params[0].shape[0]):
                parameters = [torch.tensor(p[i], requires_grad=True) for p in params]

                unsimplified_res = circuit(False, wires, *parameters, **hyperparams)
                unsimplified_res.backward()
                unsimplified_grad = [p.grad for p in parameters]

                simplified_res = circuit(True, wires, *parameters, **hyperparams)
                simplified_res.backward()
                simplified_grad = [p.grad for p in parameters]

                assert qp.math.allclose(unsimplified_res, simplified_res)
                assert qp.math.allclose(unsimplified_grad, simplified_grad)
        else:

            @qp.qnode(dev)
            def circuit(simplify, wires, *args, **kwargs):
                if simplify:
                    qp.simplify(op(*args, wires=wires, **kwargs))
                else:
                    op(*args, wires=wires, **kwargs)

                return qp.expval(qp.PauliZ(0))

            unsimplified_op = self.get_unsimplified_op(op)

            angle = next(iter(unsimplified_op.dynamic_args))
            for i in range(unsimplified_op.dynamic_args[angle].shape[0]):
                flat_dyn_args = [
                    torch.tensor(p[i], requires_grad=True)
                    for p in unsimplified_op.dynamic_args.values()
                ]

                unsimplified_res = circuit(
                    False,
                    unsimplified_op.wires,
                    *flat_dyn_args,
                    **unsimplified_op.static_args,
                    **unsimplified_op.compilable_args,
                    **unsimplified_op.hybrid_args,
                )
                unsimplified_res.backward()
                unsimplified_grad = [p.grad for p in flat_dyn_args]

                simplified_res = circuit(
                    True,
                    unsimplified_op.wires,
                    *flat_dyn_args,
                    **unsimplified_op.static_args,
                    **unsimplified_op.compilable_args,
                    **unsimplified_op.hybrid_args,
                )
                simplified_res.backward()
                simplified_grad = [p.grad for p in flat_dyn_args]

                assert qp.math.allclose(unsimplified_res, simplified_res)
                assert qp.math.allclose(unsimplified_grad, simplified_grad)


    @pytest.mark.jax
    @pytest.mark.parametrize("op", rotations)
    def test_simplify_rotations_grad_jax(self, op):
        """Test the gradient of an op after simplication for the JAX interface"""
        import jax
        import jax.numpy as jnp

        dev = qp.device("flagquantum.qubit")

        if issubclass(op, Operator1):

            @qp.qnode(dev, interface="jax")
            def circuit(simplify, wires, *params, **hyperparams):
                if simplify:
                    qp.simplify(op(*params, wires=wires, **hyperparams))
                else:
                    op(*params, wires=wires, **hyperparams)

                return qp.expval(qp.PauliZ(0))

            unsimplified_op = self.get_unsimplified_op(op)
            params, wires = self._get_params_wires(unsimplified_op)
            hyperparams = {"dim": 2} if unsimplified_op.name == "PCPhase" else {}

            for i in range(params[0].shape[0]):
                parameters = [jnp.array(p[i]) for p in params]

                unsimplified_res = circuit(False, wires, *parameters, **hyperparams)
                simplified_res = circuit(True, wires, *parameters, **hyperparams)

                unsimplified_grad = jax.grad(circuit, argnums=list(range(2, 2 + len(parameters))))(
                    False, wires, *parameters, **hyperparams
                )
                simplified_grad = jax.grad(circuit, argnums=list(range(2, 2 + len(parameters))))(
                    True, wires, *parameters, **hyperparams
                )

                assert qp.math.allclose(unsimplified_res, simplified_res, atol=1e-6)
                assert qp.math.allclose(unsimplified_grad, simplified_grad, atol=1e-6)

        else:

            @qp.qnode(dev, interface="jax")
            def circuit(simplify, wires, *args, **kwargs):
                if simplify:
                    qp.simplify(op(*args, wires=wires, **kwargs))
                else:
                    op(*args, wires=wires, **kwargs)

                return qp.expval(qp.PauliZ(0))

            unsimplified_op = self.get_unsimplified_op(op)

            angle = next(iter(unsimplified_op.dynamic_args))
            for i in range(unsimplified_op.dynamic_args[angle].shape[0]):
                flat_dyn_args = [jnp.array(p[i]) for p in unsimplified_op.dynamic_args.values()]

                unsimplified_res = circuit(
                    False,
                    unsimplified_op.wires,
                    *flat_dyn_args,
                    **unsimplified_op.static_args,
                    **unsimplified_op.compilable_args,
                    **unsimplified_op.hybrid_args,
                )
                simplified_res = circuit(
                    True,
                    unsimplified_op.wires,
                    *flat_dyn_args,
                    **unsimplified_op.static_args,
                    **unsimplified_op.compilable_args,
                    **unsimplified_op.hybrid_args,
                )

                unsimplified_grad = jax.grad(
                    circuit, argnums=list(range(2, 2 + len(flat_dyn_args)))
                )(
                    False,
                    unsimplified_op.wires,
                    *flat_dyn_args,
                    **unsimplified_op.static_args,
                    **unsimplified_op.compilable_args,
                    **unsimplified_op.hybrid_args,
                )
                simplified_grad = jax.grad(circuit, argnums=list(range(2, 2 + len(flat_dyn_args))))(
                    True,
                    unsimplified_op.wires,
                    *flat_dyn_args,
                    **unsimplified_op.static_args,
                    **unsimplified_op.compilable_args,
                    **unsimplified_op.hybrid_args,
                )

                assert qp.math.allclose(unsimplified_res, simplified_res, atol=1e-6)
                assert qp.math.allclose(unsimplified_grad, simplified_grad, atol=1e-6)


    @pytest.mark.jax
    def test_simplify_rotations_grad_jax_jit(self):
        """Test the gradient of an op after simplication for the JAX interface with jitting"""
        import jax
        import jax.numpy as jnp

        op = qp.U2

        dev = qp.device("flagquantum.qubit", wires=2)

        wires = 0 if op.num_wires == 1 else [0, 1]

        @jax.jit
        @qp.qnode(dev)
        def simplified_circuit(*params):
            qp.simplify(op(*params, wires=wires))
            return qp.expval(qp.PauliZ(0))

        @jax.jit
        @qp.qnode(dev)
        def unsimplified_circuit(*params):
            op(*params, wires=wires)
            return qp.expval(qp.PauliZ(0))

        unsimplified_op = self.get_unsimplified_op(op)
        params = unsimplified_op.data

        for i in range(params[0].shape[0]):
            parameters = [jnp.array(p[i]) for p in params]

            unsimplified_res = unsimplified_circuit(*parameters)
            simplified_res = simplified_circuit(*parameters)

            unsimplified_grad = jax.grad(
                unsimplified_circuit, argnums=list(range(len(parameters)))
            )(*parameters)
            simplified_grad = jax.grad(simplified_circuit, argnums=list(range(len(parameters))))(
                *parameters
            )

            assert qp.math.allclose(unsimplified_res, simplified_res, atol=1e-6)
            assert qp.math.allclose(unsimplified_grad, simplified_grad, atol=1e-6)
