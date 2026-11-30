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
"""Unit tests for the QNode"""


import copy


from dataclasses import replace


import numpy as np
import pytest


import pennylane as qp
from pennylane import QNode


from pennylane.exceptions import (
    DecompositionWarning,
    DeviceError,
    PennyLaneDeprecationWarning,
    QuantumFunctionError,
)


def dummyfunc():
    """dummy func."""
    return None


class CustomDevice(qp.devices.Device):
    """A null device that just returns 0."""

    def __repr__(self):
        return "CustomDevice"

    def execute(self, circuits, execution_config=None):  # pylint: disable=unused-argument
        return (0,)


def test_copy():
    """Test that a shallow copy also copies the execute kwargs, gradient kwargs, and transform program."""
    dev = CustomDevice()

    qn = qp.QNode(dummyfunc, dev)
    copied_qn = copy.copy(qn)
    assert copied_qn is not qn
    assert copied_qn.execute_kwargs == qn.execute_kwargs
    assert copied_qn.execute_kwargs is not qn.execute_kwargs
    assert list(copied_qn.compile_pipeline) == list(qn.compile_pipeline)
    assert copied_qn.compile_pipeline is not qn.compile_pipeline
    assert list(copied_qn.post_device_pipeline) == list(qn.post_device_pipeline)
    assert copied_qn.post_device_pipeline is not qn.post_device_pipeline
    assert copied_qn.gradient_kwargs == qn.gradient_kwargs
    assert copied_qn.gradient_kwargs is not qn.gradient_kwargs

    assert copied_qn.func is qn.func
    assert copied_qn.device is qn.device
    assert copied_qn.interface is qn.interface
    assert copied_qn.diff_method == qn.diff_method


class TestIntegration:
    """Integration tests."""


    @pytest.mark.parametrize(
        "interface",
        (
            pytest.param("autograd", marks=pytest.mark.autograd),
            pytest.param("jax", marks=pytest.mark.jax),
            pytest.param("torch", marks=pytest.mark.torch),
        ),
    )
    def test_error_if_differentiate_diff_method_None(self, interface):
        """Test that an error is raised if differentiating a qnode with diff_method=None"""

        @qp.qnode(qp.device("reference.qubit", wires=1), diff_method=None)
        def circuit(x):
            qp.RX(x, 0)
            return qp.expval(qp.Z(0))

        x = qp.math.asarray(0.5, like=interface, requires_grad=True)

        res = circuit(x)  # execution works fine
        assert qp.math.allclose(res, np.cos(0.5))

        with pytest.raises(QuantumFunctionError, match="with diff_method=None"):
            qp.math.grad(circuit)(x)


class TestNewDeviceIntegration:
    """Basic tests for integration of the new device interface and the QNode."""


    dev = CustomDevice()


    def test_initialization(self):
        """Test that a qnode can be initialized with the new device without error."""

        def f():
            return qp.expval(qp.PauliZ(0))

        qn = QNode(f, self.dev)
        assert qn.device is self.dev


    def test_repr(self):
        """Test that the repr works with the new device."""

        def f():
            return qp.expval(qp.PauliZ(0))

        qn = QNode(f, self.dev)
        assert (
            repr(qn)
            == "<QNode: device='CustomDevice', interface='auto', diff_method='best', shots='Shots(total=None)'>"
        )


    def test_device_with_custom_diff_method_name(self):
        """Test a device that has its own custom diff method."""

        class CustomDeviceWithDiffMethod2(qp.devices.DefaultQubit):
            """A device with a custom derivative named hello."""

            # pylint: disable-next=unused-argument
            def supports_derivatives(self, execution_config=None, circuit=None):
                return getattr(execution_config, "gradient_method", None) == "hello"

            def setup_execution_config(  # pylint: disable=unused-argument
                self,
                config: qp.devices.ExecutionConfig | None = None,
                circuit=None,
            ):
                if config.gradient_method in {"best", "hello"}:
                    return replace(config, gradient_method="hello", use_device_gradient=True)
                return config

            def compute_derivatives(
                self, circuits, execution_config: qp.devices.ExecutionConfig | None = None
            ):
                if self.tracker.active:
                    self.tracker.update(derivative_config=execution_config)
                    self.tracker.record()
                return super().compute_derivatives(circuits, execution_config)

        dev = CustomDeviceWithDiffMethod2()

        @qp.qnode(dev, diff_method="hello")
        def circuit(x):
            qp.RX(x, wires=0)
            return qp.expval(qp.PauliZ(0))

        assert circuit.diff_method == "hello"

        with dev.tracker:
            qp.grad(circuit)(qp.numpy.array(0.5))

        assert dev.tracker.history["derivative_config"][0].gradient_method == "hello"
        assert dev.tracker.history["derivative_batches"] == [1]


class TestMCMConfiguration:
    """Tests for MCM configuration arguments"""


    def test_single_branch_statistics_error_without_qjit(self):
        """Test that an error is raised if attempting to use mcm_method="single-branch-statistics
        without qp.qjit"""
        dev = qp.device("reference.qubit", wires=1)

        @qp.qnode(dev, mcm_method="single-branch-statistics")
        def circuit(x):
            qp.RX(x, 0)
            qp.measure(0, postselect=1)
            return qp.sample(wires=0)

        param = np.pi / 4
        with pytest.raises(ValueError, match="Cannot use mcm_method='single-branch-statistics'"):
            _ = circuit(param)
