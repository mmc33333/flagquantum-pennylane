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
Unit tests for the available qubit operations for quantum chemistry purposes.
"""


import numpy as np
import pytest


import pennylane as qp
from pennylane import numpy as pnp


class TestSingleExcitation:


    @pytest.mark.autograd
    @pytest.mark.parametrize(
        "excitation", [qp.SingleExcitation, qp.SingleExcitationPlus, qp.SingleExcitationMinus]
    )
    def test_autograd(self, excitation):
        """Tests that operations are computed correctly using the
        autograd interface"""

        dev = qp.device("flagquantum.qubit")
        state = np.array([0, -1 / np.sqrt(2), 1 / np.sqrt(2), 0])

        @qp.qnode(dev, interface="autograd")
        def circuit(phi):
            qp.PauliX(wires=0)
            excitation(phi, wires=[0, 1])
            return qp.state()

        assert np.allclose(state, circuit(np.pi / 2))


    @pytest.mark.autograd
    @pytest.mark.parametrize("diff_method", ["parameter-shift", "backprop"])
    @pytest.mark.parametrize(
        ("excitation", "phi"),
        [
            (qp.SingleExcitation, pnp.array(-0.1, requires_grad=True)),
            (qp.SingleExcitationPlus, pnp.array(0.2, requires_grad=True)),
            (qp.SingleExcitationMinus, pnp.array(np.pi / 4, requires_grad=True)),
        ],
    )
    def test_autograd_grad(self, diff_method, excitation, phi):
        """Tests that gradients are computed correctly using the
        autograd interface"""

        dev = qp.device("flagquantum.qubit")

        @qp.qnode(dev, diff_method=diff_method, interface="autograd")
        def circuit(phi):
            qp.PauliX(wires=0)
            excitation(phi, wires=[0, 1])
            return qp.expval(qp.PauliZ(0))

        assert np.allclose(qp.grad(circuit)(phi), np.sin(phi))


    @pytest.mark.jax
    @pytest.mark.parametrize("diff_method", ["parameter-shift", "backprop"])
    @pytest.mark.parametrize(
        ("excitation", "phi"),
        [
            (qp.SingleExcitation, -0.1),
            (qp.SingleExcitationPlus, 0.2),
            (qp.SingleExcitationMinus, np.pi / 4),
        ],
    )
    def test_jax(self, excitation, phi, diff_method):
        """Tests that gradients and operations are computed correctly using the
        jax interface"""

        import jax

        dev = qp.device("flagquantum.qubit")

        @qp.qnode(dev, diff_method=diff_method, interface="jax")
        def circuit(phi):
            qp.PauliX(wires=0)
            excitation(phi, wires=[0, 1])
            return qp.expval(qp.PauliZ(0))

        assert np.allclose(jax.grad(circuit)(phi), np.sin(phi))


class TestDoubleExcitation:


    @pytest.mark.autograd
    @pytest.mark.parametrize(
        "excitation", [qp.DoubleExcitation, qp.DoubleExcitationPlus, qp.DoubleExcitationMinus]
    )
    def test_autograd(self, excitation):
        """Tests that operations are computed correctly using the
        autograd interface"""

        dev = qp.device("flagquantum.qubit")
        state = np.array(
            [0, 0, 0, -1 / np.sqrt(2), 0, 0, 0, 0, 0, 0, 0, 0, 1 / np.sqrt(2), 0, 0, 0]
        )

        @qp.qnode(dev, interface="autograd")
        def circuit(phi):
            qp.PauliX(wires=0)
            qp.PauliX(wires=1)
            excitation(phi, wires=[0, 1, 2, 3])

            return qp.state()

        assert np.allclose(state, circuit(np.pi / 2))


    @pytest.mark.jax
    @pytest.mark.parametrize(
        "excitation", [qp.DoubleExcitation, qp.DoubleExcitationPlus, qp.DoubleExcitationMinus]
    )
    def test_jax(self, excitation):
        """Tests that operations are computed correctly using the
        jax interface"""

        dev = qp.device("flagquantum.qubit")
        state = np.array(
            [0, 0, 0, -1 / np.sqrt(2), 0, 0, 0, 0, 0, 0, 0, 0, 1 / np.sqrt(2), 0, 0, 0]
        )

        @qp.qnode(dev, interface="jax")
        def circuit(phi):
            qp.PauliX(wires=0)
            qp.PauliX(wires=1)
            excitation(phi, wires=[0, 1, 2, 3])

            return qp.state()

        assert np.allclose(state, circuit(np.pi / 2))


    @pytest.mark.autograd
    @pytest.mark.parametrize(
        ("excitation", "phi"),
        [
            (qp.DoubleExcitation, pnp.array(-0.1, requires_grad=True)),
            (qp.DoubleExcitationPlus, pnp.array(0.2, requires_grad=True)),
            (qp.DoubleExcitationMinus, pnp.array(np.pi / 4, requires_grad=True)),
        ],
    )
    def test_autograd_grad(self, excitation, phi):
        """Tests that gradients are computed correctly using the
        autograd interface"""

        dev = qp.device("flagquantum.qubit")

        @qp.qnode(dev, interface="autograd")
        def circuit(phi):
            qp.PauliX(wires=0)
            qp.PauliX(wires=1)
            excitation(phi, wires=[0, 1, 2, 3])

            return qp.expval(qp.PauliZ(0))

        assert np.allclose(qp.grad(circuit)(phi), np.sin(phi))


    @pytest.mark.jax
    @pytest.mark.parametrize("diff_method", ["parameter-shift", "backprop"])
    @pytest.mark.parametrize(
        ("excitation", "phi"),
        [
            (qp.DoubleExcitation, -0.1),
            (qp.DoubleExcitationPlus, 0.2),
            (qp.DoubleExcitationMinus, np.pi / 4),
        ],
    )
    def test_jax_grad(self, excitation, phi, diff_method):
        """Tests that gradients and operations are computed correctly using the
        jax interface"""

        import jax

        dev = qp.device("flagquantum.qubit")

        @qp.qnode(dev, diff_method=diff_method, interface="jax")
        def circuit(phi):
            qp.PauliX(wires=0)
            qp.PauliX(wires=1)
            excitation(phi, wires=[0, 1, 2, 3])
            return qp.expval(qp.PauliZ(0))

        assert np.allclose(jax.grad(circuit)(phi), np.sin(phi))


class TestOrbitalRotation:
    """Test OrbitalRotation gate operation"""


    def grad_circuit_0(self, phi):
        qp.PauliX(1)
        qp.Hadamard(2)
        qp.OrbitalRotation(phi, wires=[0, 1, 2, 3])
        return qp.expval(qp.PauliX(0) @ qp.PauliX(1) @ qp.PauliX(3))


    def grad_circuit_1(self, phi):
        qp.PauliX(0)
        qp.PauliX(1)
        qp.OrbitalRotation(phi, wires=[0, 1, 2, 3])
        return qp.expval(qp.PauliZ(0) @ qp.PauliZ(1) @ qp.PauliZ(3))


    def expected_grad_fn(self, phi):
        # The following expression is obtained using the eight-parameter shift rule mentioned in arXiv:2107.12390.
        return 1.1 * (3 * np.sin(3 * phi / 2) - np.sin(phi / 2)) * 0.25 - 0.7 * np.sin(phi)


    def test_adjoint_integration(self):
        """Test that the adjoint correctly inverts the orbital rotation operation"""
        dev = qp.device("flagquantum.qubit", wires=4)

        @qp.qnode(dev)
        def circuit(phi):
            qp.PauliX(wires=0)
            qp.PauliX(wires=1)
            qp.OrbitalRotation(phi, wires=[0, 1, 2, 3])
            qp.adjoint(qp.OrbitalRotation)(phi, wires=[0, 1, 2, 3])
            qp.PauliX(wires=0)
            qp.PauliX(wires=1)
            return qp.state()

        res = circuit(0.1)

        expected = np.zeros([2**4])
        expected[0] = 1.0

        assert np.allclose(res, expected)


    @pytest.mark.parametrize("ref_state", [np.array([1, 1, 0, 0]), np.array([0, 1, 1, 0])])
    @pytest.mark.parametrize("op", [qp.qchem.particle_number(4), qp.qchem.spin2(2, 4)])
    @pytest.mark.parametrize("phi", [-0.1, 0.2, np.pi / 4])
    def test_spin_particle_conservation(self, ref_state, op, phi):
        """Test that the total spin and particle are conserved after orbital rotation operation"""

        dev = qp.device("flagquantum.qubit", wires=4)

        @qp.qnode(dev)
        def circuit1():
            qp.BasisState(ref_state, wires=[0, 1, 2, 3])
            return qp.expval(op)

        @qp.qnode(dev)
        def circuit2(phi):
            qp.BasisState(ref_state, wires=[0, 1, 2, 3])
            qp.OrbitalRotation(phi, wires=[0, 1, 2, 3])
            return qp.expval(op)

        assert np.allclose(circuit1(), circuit2(phi))


    @pytest.mark.autograd
    def test_autograd(self):
        """Tests that operations are computed correctly using the
        autograd interface"""

        dev = qp.device("flagquantum.qubit")
        state = np.array(
            [
                0.0 + 0.0j,
                0.0 + 0.0j,
                0.0 + 0.0j,
                0.5 + 0.0j,
                0.0 + 0.0j,
                0.0 + 0.0j,
                0.5 + 0.0j,
                0.0 + 0.0j,
                0.0 + 0.0j,
                -0.5 + 0.0j,
                0.0 + 0.0j,
                0.0 + 0.0j,
                0.5 + 0.0j,
                0.0 + 0.0j,
                0.0 + 0.0j,
                0.0 + 0.0j,
            ]
        )

        @qp.qnode(dev, interface="autograd")
        def circuit(phi):
            qp.PauliX(wires=0)
            qp.PauliX(wires=1)
            qp.OrbitalRotation(phi, wires=[0, 1, 2, 3])

            return qp.state()

        assert np.allclose(state, circuit(np.pi / 2))


    @pytest.mark.jax
    def test_jax(self):
        """Tests that operations are computed correctly using the
        jax interface"""

        dev = qp.device("flagquantum.qubit")
        state = np.array(
            [
                0.0 + 0.0j,
                0.0 + 0.0j,
                0.0 + 0.0j,
                0.5 + 0.0j,
                0.0 + 0.0j,
                0.0 + 0.0j,
                0.5 + 0.0j,
                0.0 + 0.0j,
                0.0 + 0.0j,
                -0.5 + 0.0j,
                0.0 + 0.0j,
                0.0 + 0.0j,
                0.5 + 0.0j,
                0.0 + 0.0j,
                0.0 + 0.0j,
                0.0 + 0.0j,
            ]
        )

        @qp.qnode(dev, interface="jax")
        def circuit(phi):
            qp.PauliX(wires=0)
            qp.PauliX(wires=1)
            qp.OrbitalRotation(phi, wires=[0, 1, 2, 3])

            return qp.state()

        assert np.allclose(state, circuit(np.pi / 2))


    @pytest.mark.torch
    def test_torch(self):
        """Tests that operations are computed correctly using the
        torch interface"""

        dev = qp.device("flagquantum.qubit")
        state = np.array(
            [
                0.0 + 0.0j,
                0.0 + 0.0j,
                0.0 + 0.0j,
                0.5 + 0.0j,
                0.0 + 0.0j,
                0.0 + 0.0j,
                0.5 + 0.0j,
                0.0 + 0.0j,
                0.0 + 0.0j,
                -0.5 + 0.0j,
                0.0 + 0.0j,
                0.0 + 0.0j,
                0.5 + 0.0j,
                0.0 + 0.0j,
                0.0 + 0.0j,
                0.0 + 0.0j,
            ]
        )

        @qp.qnode(dev, interface="torch")
        def circuit(phi):
            qp.PauliX(wires=0)
            qp.PauliX(wires=1)
            qp.OrbitalRotation(phi, wires=[0, 1, 2, 3])

            return qp.state()

        assert np.allclose(state, circuit(np.pi / 2))


    @pytest.mark.autograd
    @pytest.mark.parametrize("diff_method", ["parameter-shift", "backprop"])
    @pytest.mark.parametrize(
        "phi",
        [
            pnp.array(-0.1, requires_grad=True),
            pnp.array(0.1421, requires_grad=True),
        ],
    )
    def test_autograd_grad(self, phi, diff_method):
        """Tests that gradients are computed correctly using the
        autograd interface"""

        dev = qp.device("flagquantum.qubit")

        circuit_0 = qp.QNode(
            self.grad_circuit_0, dev, interface="autograd", diff_method=diff_method
        )
        circuit_1 = qp.QNode(
            self.grad_circuit_1, dev, interface="autograd", diff_method=diff_method
        )
        total = lambda phi: 1.1 * circuit_0(phi) + 0.7 * circuit_1(phi)

        assert np.allclose(qp.grad(total)(phi), self.expected_grad_fn(phi))


    @pytest.mark.jax
    @pytest.mark.parametrize("diff_method", ["parameter-shift", "backprop"])
    @pytest.mark.parametrize(
        ("phi"),
        [-0.1, 0.1421],
    )
    def test_jax_grad(self, phi, diff_method):
        """Tests that gradients and operations are computed correctly using the
        jax interface"""

        import jax

        dev = qp.device("flagquantum.qubit")

        circuit_0 = qp.QNode(self.grad_circuit_0, dev, interface="jax", diff_method=diff_method)
        circuit_1 = qp.QNode(self.grad_circuit_1, dev, interface="jax", diff_method=diff_method)
        total = lambda phi: 1.1 * circuit_0(phi) + 0.7 * circuit_1(phi)

        phi_j = jax.numpy.array(phi)

        assert np.allclose(jax.grad(total)(phi_j), self.expected_grad_fn(phi))


    @pytest.mark.torch
    @pytest.mark.parametrize("diff_method", ["parameter-shift", "backprop"])
    @pytest.mark.parametrize(
        ("phi"),
        [-0.1, 0.1421],
    )
    def test_torch_grad(self, phi, diff_method):
        """Tests that gradients and operations are computed correctly using the
        torch interface"""

        import torch

        dev = qp.device("flagquantum.qubit")

        circuit_0 = qp.QNode(self.grad_circuit_0, dev, interface="torch", diff_method=diff_method)
        circuit_1 = qp.QNode(self.grad_circuit_1, dev, interface="torch", diff_method=diff_method)
        total = lambda phi: 1.1 * circuit_0(phi) + 0.7 * circuit_1(phi)

        phi_t = torch.tensor(phi, dtype=torch.float64, requires_grad=True)
        result = total(phi_t)
        result.backward()

        assert np.allclose(phi_t.grad, self.expected_grad_fn(phi))


class TestFermionicSWAP:


    def test_adjoint_integration(self):
        """Test that the adjoint correctly inverts the fermionic swap operation"""

        dev = qp.device("flagquantum.qubit", wires=2)

        @qp.qnode(dev)
        def circuit(phi):
            qp.PauliX(wires=0)
            qp.FermionicSWAP(phi, wires=[0, 1])
            qp.adjoint(qp.FermionicSWAP)(phi, wires=[0, 1])
            qp.PauliX(wires=0)
            return qp.state()

        res = circuit(0.1)

        expected = np.zeros(4)
        expected[0] = 1.0

        assert np.allclose(res, expected)


    @pytest.mark.autograd
    def test_autograd(self):
        """Tests that operations are computed correctly using the
        autograd interface"""

        dev = qp.device("flagquantum.qubit")
        state = np.array(
            [
                0,
                -1j * np.exp(1j * np.pi / 4) * np.sin(np.pi / 4),
                np.exp(1j * np.pi / 4) * np.cos(np.pi / 4),
                0,
            ]
        )

        @qp.qnode(dev, interface="autograd")
        def circuit(phi):
            qp.PauliX(wires=0)
            qp.FermionicSWAP(phi, wires=[0, 1])
            return qp.state()

        assert np.allclose(state, circuit(np.pi / 2))


    @pytest.mark.autograd
    @pytest.mark.parametrize("diff_method", ["parameter-shift", "backprop"])
    @pytest.mark.parametrize(
        ("phi"),
        [
            pnp.array(-0.1, requires_grad=True),
            pnp.array(0.2, requires_grad=True),
            pnp.array(np.pi / 4, requires_grad=True),
        ],
    )
    def test_autograd_grad(self, diff_method, phi):
        """Tests that gradients are computed correctly using the
        autograd interface"""

        dev = qp.device("flagquantum.qubit")

        @qp.qnode(dev, interface="autograd", diff_method=diff_method)
        def circuit(phi):
            qp.PauliX(wires=0)
            qp.FermionicSWAP(phi, wires=[0, 1])
            return qp.expval(qp.PauliZ(0))

        assert np.allclose(qp.grad(circuit)(phi), np.sin(phi))


    @pytest.mark.jax
    @pytest.mark.parametrize("diff_method", ["parameter-shift", "backprop"])
    @pytest.mark.parametrize(
        ("phi"),
        [
            -0.1,
            0.2,
            np.pi / 4,
        ],
    )
    def test_jax(self, phi, diff_method):
        """Tests that gradients and operations are computed correctly using the
        jax interface"""

        import jax

        dev = qp.device("flagquantum.qubit")

        @qp.qnode(dev, interface="jax", diff_method=diff_method)
        def circuit(phi):
            qp.PauliX(wires=0)
            qp.FermionicSWAP(phi, wires=[0, 1])
            return qp.expval(qp.PauliZ(0))

        assert np.allclose(jax.grad(circuit)(phi), np.sin(phi))
