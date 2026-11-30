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
"""
Unit tests for the available built-in quantum channels.
"""


import numpy as np
import pytest


import pennylane as qp
from pennylane import numpy as pnp


class TestBitFlip:
    """Tests for the quantum channel BitFlipChannel"""


    @pytest.mark.parametrize("angle", np.linspace(0, 2 * np.pi, 7))
    def test_grad_bitflip(self, angle):
        """Test that analytical gradient is computed correctly for different states. Channel
        grad recipes are independent of channel parameter"""

        dev = qp.device("flagquantum.qubit", wires=1, mode="density_matrix")
        prob = pnp.array(0.5, requires_grad=True)

        @qp.qnode(dev)
        def circuit(p):
            qp.RX(angle, wires=0)
            qp.BitFlip(p, wires=0)
            return qp.expval(qp.PauliZ(0))

        gradient = np.squeeze(qp.grad(circuit)(prob))
        assert np.allclose(gradient, circuit(1) - circuit(0))
        assert np.allclose(gradient, (-2 * np.cos(angle)))


class TestPhaseFlip:
    """Test that various values of p give correct Kraus matrices"""


    @pytest.mark.parametrize("angle", np.linspace(0, 2 * np.pi, 7)[1:])
    def test_jacobian_phaseflip(self, angle):
        """Test that analytical gradient is computed correctly for different states. Channel
        grad recipes are independent of channel parameter"""

        dev = qp.device("flagquantum.qubit", wires=1, mode="density_matrix")
        prob = pnp.array(0.5, requires_grad=True)

        @qp.qnode(dev)
        def circuit(p):
            qp.RX(angle, wires=0)
            qp.PhaseFlip(p, wires=0)
            return qp.expval(qp.PauliZ(0))

        gradient = np.squeeze(qp.grad(circuit)(prob))
        assert gradient == circuit(1) - circuit(0)
        assert np.allclose(gradient, 0.0)


class TestDepolarizingChannel:
    """Tests for the quantum channel DepolarizingChannel"""


    @pytest.mark.parametrize("angle", np.linspace(0, 2 * np.pi, 7))
    def test_grad_depolarizing(self, angle):
        """Test that analytical gradient is computed correctly for different states. Channel
        grad recipes are independent of channel parameter"""

        dev = qp.device("flagquantum.qubit", wires=1, mode="density_matrix")
        prob = pnp.array(0.5, requires_grad=True)

        @qp.qnode(dev)
        def circuit(p):
            qp.RX(angle, wires=0)
            qp.DepolarizingChannel(p, wires=0)
            return qp.expval(qp.PauliZ(0))

        gradient = np.squeeze(qp.grad(circuit)(prob))
        assert np.allclose(gradient, circuit(1) - circuit(0))
        assert np.allclose(gradient, -(4 / 3) * np.cos(angle))


class TestResetError:
    """Tests for the quantum channel ResetError"""


    @pytest.mark.parametrize("angle", np.linspace(0, 2 * np.pi, 7))
    def test_grad_reset_error(self, angle):
        """Test that gradient is computed correctly for different states. Channel
        grad recipes are independent of channel parameter"""

        dev = qp.device("flagquantum.qubit", wires=1, mode="density_matrix")
        p_0, p_1 = pnp.array([0.0, 0.5], requires_grad=True)

        @qp.qnode(dev)
        def circuit(p_0, p_1):
            qp.RX(angle, wires=0)
            qp.ResetError(p_0, p_1, wires=0)
            return qp.expval(qp.PauliZ(0))

        gradient = np.squeeze(qp.grad(circuit)(p_0, p_1))
        assert np.allclose(
            gradient,
            np.array(
                [
                    (1 / 0.1) * (circuit(0.1, p_1) - circuit(0.0, p_1)),
                    (1 / 0.1) * (circuit(p_0, 0.1) - circuit(p_0, 0.0)),
                ]
            ),
        )
        assert np.allclose(
            gradient,
            np.array(
                [
                    (2 * np.sin(angle / 2) * np.sin(angle / 2)),
                    (-2 * np.cos(angle / 2) * np.cos(angle / 2)),
                ]
            ),
        )


class TestQubitChannel:
    """Tests for the quantum channel QubitChannel"""


    @pytest.mark.jax
    def test_jit_compatibility(self):
        """Test that QubitChannel can be jitted."""

        import jax

        dev = qp.device("flagquantum.qubit", wires=1, mode="density_matrix")

        @jax.jit
        @qp.qnode(dev, interface="jax")
        def noise_channel(p):
            k0 = jax.numpy.sqrt(1 - p) * jax.numpy.eye(2)
            k1 = jax.numpy.sqrt(p) * jax.numpy.eye(2)
            qp.QubitChannel([k0, k1], wires=[0])
            return qp.expval(qp.PauliZ(0))

        # just checking it runs
        noise_channel(0.1)


class TestThermalRelaxationError:
    """Tests for the quantum channel ThermalRelaxationError"""


    @pytest.mark.parametrize("angle", np.linspace(0, 2 * np.pi, 7))
    def test_grad_thermal_relaxation_error(self, angle):
        """Test that gradient is computed correctly for different states. Channel
        grad recipes are independent of channel parameter"""

        dev = qp.device("flagquantum.qubit", wires=1, mode="density_matrix")
        pe = pnp.array(0.0, requires_grad=True)

        @qp.qnode(dev)
        def circuit(pe):
            qp.RX(angle, wires=0)
            qp.ThermalRelaxationError(pe, 120e-6, 100e-6, 20e-9, wires=0)
            return qp.expval(qp.PauliZ(0))

        gradient = np.squeeze(qp.grad(circuit)(pe))
        assert np.allclose(
            gradient,
            np.array(
                [
                    (1 / 0.1) * (circuit(0.1) - circuit(0.0)),
                ]
            ),
        )
