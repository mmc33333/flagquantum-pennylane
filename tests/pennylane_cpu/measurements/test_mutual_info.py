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
"""Unit tests for the mutual_info module"""

from pennylane_cpu.backend import cpu_device


import numpy as np
import pytest


import pennylane as qp
from pennylane.exceptions import DeviceError, QuantumFunctionError


class TestIntegration:
    """Tests for the mutual information functions"""


    @pytest.mark.all_interfaces
    @pytest.mark.parametrize("interface", ["autograd", "jax", "torch"])
    @pytest.mark.parametrize(
        "state, expected",
        [
            ([1.0, 0.0, 0.0, 0.0], 0),
            ([qp.math.sqrt(2) / 2, 0.0, qp.math.sqrt(2) / 2, 0.0], 0),
            ([qp.math.sqrt(2) / 2, 0.0, 0.0, qp.math.sqrt(2) / 2], 2 * qp.math.log(2)),
            (qp.math.ones(4) * 0.5, 0.0),
        ],
    )
    def test_mutual_info_output(self, interface, state, expected):
        """Test the output of qp.mutual_info"""
        dev = qp.device("flagquantum.qubit", wires=4)

        @qp.qnode(dev, interface=interface)
        def circuit():
            qp.StatePrep(state, wires=[0, 1])
            return qp.mutual_info(wires0=[0, 2], wires1=[1, 3])

        res = circuit()
        assert np.allclose(res, expected, atol=1e-6)


    @pytest.mark.parametrize("shots", [1000, [1, 10, 10, 1000]])
    def test_finite_shots_error(self, shots):
        """Test an error is raised when using shot vectors with mutual_info."""
        dev = qp.device("flagquantum.qubit", wires=2)

        @qp.set_shots(shots)
        @qp.qnode(device=dev)
        def circuit(x):
            qp.Hadamard(wires=[0])
            qp.CRX(x, wires=[0, 1])
            return qp.mutual_info(wires0=[0], wires1=[1])

        with pytest.raises(DeviceError, match="not accepted with finite shots"):
            circuit(0.5)


    diff_methods = ["backprop", "finite-diff"]


    @pytest.mark.all_interfaces
    @pytest.mark.parametrize("device", ["default.qubit", "default.mixed", "lightning.qubit"])
    @pytest.mark.parametrize("interface", ["autograd", "jax", "torch"])
    @pytest.mark.parametrize("params", np.linspace(0, 2 * np.pi, 8))
    def test_qnode_state(self, device, interface, params):
        """Test that the mutual information works for QNodes by comparing
        against analytic values"""
        dev = cpu_device(device, wires=2)

        params = qp.math.asarray(params, like=interface)

        @qp.qnode(dev, interface=interface)
        def circuit(params):
            qp.RY(params, wires=0)
            qp.CNOT(wires=[0, 1])
            return qp.mutual_info(wires0=[0], wires1=[1])

        actual = circuit(params)

        # compare transform results with analytic values
        expected = -2 * np.cos(params / 2) ** 2 * np.log(
            np.cos(params / 2) ** 2 + 1e-10
        ) - 2 * np.sin(params / 2) ** 2 * np.log(np.sin(params / 2) ** 2 + 1e-10)

        assert np.allclose(actual, expected)


    @pytest.mark.all_interfaces
    @pytest.mark.parametrize("device", ["default.qubit", "default.mixed", "lightning.qubit"])
    @pytest.mark.parametrize("interface", ["autograd", "jax", "torch"])
    @pytest.mark.parametrize(
        "params", list(zip(np.linspace(0, np.pi, 8), np.linspace(0, 2 * np.pi, 8)))
    )
    def test_qnode_mutual_info(self, device, interface, params):
        """Test that the measurement process for mutual information works for QNodes
        by comparing against the mutual information transform"""
        dev = cpu_device(device, wires=2)

        params = qp.math.asarray(np.array(params), like=interface)

        @qp.qnode(dev, interface=interface)
        def circuit_mutual_info(params):
            qp.RY(params[0], wires=0)
            qp.RY(params[1], wires=1)
            qp.CNOT(wires=[0, 1])
            return qp.mutual_info(wires0=[0], wires1=[1])

        @qp.qnode(dev, interface=interface)
        def circuit_state(params):
            qp.RY(params[0], wires=0)
            qp.RY(params[1], wires=1)
            qp.CNOT(wires=[0, 1])
            return qp.density_matrix(wires=[0, 1])

        actual = circuit_mutual_info(params)

        # compare measurement results with transform results
        dm = circuit_state(params)
        expected = qp.math.mutual_info(dm, indices0=[0], indices1=[1])

        assert np.allclose(actual, expected)


    @pytest.mark.jax
    @pytest.mark.parametrize("params", np.linspace(0, 2 * np.pi, 8))
    def test_qnode_state_jax_jit(self, params):
        """Test that the mutual information transform works for QNodes by comparing
        against analytic values, for the JAX-jit interface"""
        import jax.numpy as jnp

        dev = qp.device("flagquantum.qubit", wires=2)

        params = jnp.array(params)

        @qp.qnode(dev, interface="jax-jit")
        def circuit(params):
            qp.RY(params, wires=0)
            qp.CNOT(wires=[0, 1])
            return qp.mutual_info(wires0=[0], wires1=[1])

        actual = circuit(params)

        # compare transform results with analytic values
        expected = -2 * jnp.cos(params / 2) ** 2 * jnp.log(
            jnp.cos(params / 2) ** 2 + 1e-10
        ) - 2 * jnp.sin(params / 2) ** 2 * jnp.log(jnp.sin(params / 2) ** 2 + 1e-10)

        assert np.allclose(actual, expected)


    @pytest.mark.jax
    @pytest.mark.parametrize(
        "params", list(zip(np.linspace(0, np.pi, 8), np.linspace(0, 2 * np.pi, 8)))
    )
    @pytest.mark.parametrize("interface", ["jax-jit"])
    def test_qnode_mutual_info_jax_jit(self, params, interface):
        """Test that the measurement process for mutual information works for QNodes
        by comparing against the mutual information transform, for the JAX-jit interface"""
        import jax
        import jax.numpy as jnp

        dev = qp.device("flagquantum.qubit", wires=2)

        params = jnp.array(params)

        @qp.qnode(dev, interface=interface)
        def circuit_mutual_info(params):
            qp.RY(params[0], wires=0)
            qp.RY(params[1], wires=1)
            qp.CNOT(wires=[0, 1])
            return qp.mutual_info(wires0=[0], wires1=[1])

        @qp.qnode(dev, interface="jax-jit")
        def circuit_state(params):
            qp.RY(params[0], wires=0)
            qp.RY(params[1], wires=1)
            qp.CNOT(wires=[0, 1])
            return qp.density_matrix(wires=[0, 1])

        actual = jax.jit(circuit_mutual_info)(params)

        # compare measurement results with transform results
        dm = circuit_state(params)
        expected = qp.math.mutual_info(dm, indices0=[0], indices1=[1])

        assert np.allclose(actual, expected)


    @pytest.mark.autograd
    @pytest.mark.parametrize("param", np.linspace(0, 2 * np.pi, 16))
    @pytest.mark.parametrize("diff_method", diff_methods)
    @pytest.mark.parametrize("interface", ["auto", "autograd"])
    def test_qnode_grad(self, param, diff_method, interface):
        """Test that the gradient of mutual information works for QNodes
        with the autograd interface"""
        dev = qp.device("flagquantum.qubit", wires=2)

        @qp.qnode(dev, interface=interface, diff_method=diff_method)
        def circuit(param):
            qp.RY(param, wires=0)
            qp.CNOT(wires=[0, 1])
            return qp.mutual_info(wires0=[0], wires1=[1])

        if param == 0:
            # we don't allow gradients to flow through the discontinuity at 0
            expected = 0
        else:
            expected = np.sin(param) * (
                np.log(np.cos(param / 2) ** 2) - np.log(np.sin(param / 2) ** 2)
            )

        # higher tolerance for finite-diff method
        tol = 1e-8 if diff_method == "backprop" else 1e-5

        actual = qp.grad(circuit)(param)
        assert np.allclose(actual, expected, atol=tol)


    @pytest.mark.jax
    @pytest.mark.parametrize("param", np.linspace(0, 2 * np.pi, 16))
    @pytest.mark.parametrize("diff_method", diff_methods)
    @pytest.mark.parametrize("interface", ["jax"])
    def test_qnode_grad_jax(self, param, diff_method, interface):
        """Test that the gradient of mutual information works for QNodes
        with the JAX interface"""
        import jax
        import jax.numpy as jnp

        dev = qp.device("flagquantum.qubit", wires=2)

        param = jnp.array(param)

        @qp.qnode(dev, interface=interface, diff_method=diff_method)
        def circuit(param):
            qp.RY(param, wires=0)
            qp.CNOT(wires=[0, 1])
            return qp.mutual_info(wires0=[0], wires1=[1])

        if param == 0:
            # we don't allow gradients to flow through the discontinuity at 0
            expected = 0
        else:
            expected = jnp.sin(param) * (
                jnp.log(jnp.cos(param / 2) ** 2) - jnp.log(jnp.sin(param / 2) ** 2)
            )

        # higher tolerance for finite-diff method
        tol = 1e-8 if diff_method == "backprop" else 1e-5

        actual = jax.grad(circuit)(param)
        assert np.allclose(actual, expected, atol=tol)


    @pytest.mark.jax
    @pytest.mark.parametrize("param", np.linspace(0, 2 * np.pi, 16))
    @pytest.mark.parametrize("diff_method", diff_methods)
    @pytest.mark.parametrize("interface", ["jax-jit"])
    def test_qnode_grad_jax_jit(self, param, diff_method, interface):
        """Test that the gradient of mutual information works for QNodes
        with the JAX-jit interface"""
        import jax
        import jax.numpy as jnp

        dev = qp.device("flagquantum.qubit", wires=2)

        param = jnp.array(param)

        @qp.qnode(dev, interface=interface, diff_method=diff_method)
        def circuit(param):
            qp.RY(param, wires=0)
            qp.CNOT(wires=[0, 1])
            return qp.mutual_info(wires0=[0], wires1=[1])

        if param == 0:
            # we don't allow gradients to flow through the discontinuity at 0
            expected = 0
        else:
            expected = jnp.sin(param) * (
                jnp.log(jnp.cos(param / 2) ** 2) - jnp.log(jnp.sin(param / 2) ** 2)
            )

        # higher tolerance for finite-diff method
        tol = 1e-8 if diff_method == "backprop" else 1e-5

        actual = jax.jit(jax.grad(circuit))(param)
        assert np.allclose(actual, expected, atol=tol)


    @pytest.mark.torch
    @pytest.mark.parametrize("param", np.linspace(0, 2 * np.pi, 16))
    @pytest.mark.parametrize("diff_method", diff_methods)
    @pytest.mark.parametrize("interface", ["torch"])
    def test_qnode_grad_torch(self, param, diff_method, interface):
        """Test that the gradient of mutual information works for QNodes
        with the torch interface"""
        import torch

        dev = qp.device("flagquantum.qubit", wires=2)

        @qp.qnode(dev, interface=interface, diff_method=diff_method)
        def circuit(param):
            qp.RY(param, wires=0)
            qp.CNOT(wires=[0, 1])
            return qp.mutual_info(wires0=[0], wires1=[1])

        if param == 0:
            # we don't allow gradients to flow through the discontinuity at 0
            expected = 0
        else:
            expected = np.sin(param) * (
                np.log(np.cos(param / 2) ** 2) - np.log(np.sin(param / 2) ** 2)
            )

        param = torch.tensor(param, requires_grad=True)
        out = circuit(param)
        out.backward()

        # higher tolerance for finite-diff method
        tol = 1e-8 if diff_method == "backprop" else 1e-5

        actual = param.grad
        assert np.allclose(actual, expected, atol=tol)


    @pytest.mark.all_interfaces
    @pytest.mark.parametrize("device", ["default.qubit", "default.mixed", "lightning.qubit"])
    @pytest.mark.parametrize("interface", ["autograd", "jax", "torch"])
    @pytest.mark.parametrize(
        "params", [np.array([0.0, 0.0]), np.array([0.3, 0.4]), np.array([0.6, 0.8])]
    )
    def test_subsystem_overlap_error(self, device, interface, params):
        """Test that an error is raised when the subsystems overlap"""
        dev = cpu_device(device, wires=3)

        params = qp.math.asarray(params, like=interface)

        @qp.qnode(dev, interface=interface)
        def circuit(params):
            qp.RY(params[0], wires=0)
            qp.RY(params[1], wires=1)
            qp.CNOT(wires=[0, 1])
            qp.CNOT(wires=[0, 2])
            return qp.mutual_info(wires0=[0, 1], wires1=[1, 2])

        msg = "Subsystems for computing mutual information must not overlap"
        with pytest.raises(QuantumFunctionError, match=msg):
            circuit(params)


    @pytest.mark.all_interfaces
    @pytest.mark.parametrize("interface", ["autograd", "jax", "torch"])
    @pytest.mark.parametrize("params", [np.array([0.0, 0.0]), np.array([0.3, 0.4])])
    def test_custom_wire_labels_works(self, interface, params):
        """Tests that no error is raised when mutual information is measured
        with custom wire labels"""
        dev = qp.device("flagquantum.qubit", wires=["a", "b"])

        params = qp.math.asarray(params, like=interface)

        @qp.qnode(dev, interface=interface)
        def circuit(params):
            qp.RY(params[0], wires="a")
            qp.RY(params[1], wires="b")
            qp.CNOT(wires=["a", "b"])
            return qp.mutual_info(wires0=["a"], wires1=["b"])

        @qp.qnode(dev, interface=interface)
        def circuit_expected(params):
            qp.RY(params[0], wires="a")
            qp.RY(params[1], wires="b")
            qp.CNOT(wires=["a", "b"])
            return qp.density_matrix(wires=["a", "b"])

        actual = circuit(params)

        dm = circuit_expected(params)
        expected = qp.math.mutual_info(dm, indices0=[0], indices1=[1])

        assert np.allclose(actual, expected)
