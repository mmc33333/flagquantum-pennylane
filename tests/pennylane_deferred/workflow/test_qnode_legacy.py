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
import warnings
from functools import partial


import numpy as np
import pytest
from default_qubit_legacy import DefaultQubitLegacy
from scipy.sparse import csr_matrix


import pennylane as qp
from pennylane import QNode
from pennylane import numpy as pnp
from pennylane import qnode
from pennylane.core.qscript import QuantumScript, QuantumScriptBatch
from pennylane.exceptions import QuantumFunctionError
from pennylane.resource import SpecsResources
from pennylane.typing import PostprocessingFn


def dummyfunc():
    """dummy func."""
    return None


class TestValidation:
    """Tests for QNode creation and validation"""


    def test_invalid_interface(self):
        """Test that an exception is raised for an invalid interface"""
        dev = DefaultQubitLegacy(wires=1)
        test_interface = "something"
        expected_error = rf"'{test_interface}' is not a valid Interface\. Please use one of the supported interfaces: \[.*\]\."

        with pytest.raises(ValueError, match=expected_error):
            QNode(dummyfunc, dev, interface="something")


    def test_changing_invalid_interface(self):
        """Test that an exception is raised for an invalid interface
        on a pre-existing QNode"""
        dev = DefaultQubitLegacy(wires=1)
        test_interface = "something"

        @qnode(dev)
        def circuit(x):
            """a circuit."""
            qp.RX(x, wires=0)
            return qp.probs(wires=0)

        expected_error = rf"'{test_interface}' is not a valid Interface\. Please use one of the supported interfaces: \[.*\]\."

        with pytest.raises(ValueError, match=expected_error):
            circuit.interface = test_interface


    def test_unknown_diff_method_string(self):
        """Test that an exception is raised for an unknown differentiation method string"""
        dev = DefaultQubitLegacy(wires=1)

        with pytest.raises(
            QuantumFunctionError,
            match="Differentiation method hello not recognized",
        ):
            QNode(dummyfunc, dev, interface="autograd", diff_method="hello")


    def test_unknown_diff_method_type(self):
        """Test that an exception is raised for an unknown differentiation method type"""
        dev = DefaultQubitLegacy(wires=1)

        with pytest.raises(
            ValueError,
            match="Differentiation method 5 must be a str, Transform, or None",
        ):
            QNode(dummyfunc, dev, interface="autograd", diff_method=5)


    def test_adjoint_finite_shots(self):
        """Tests that QuantumFunctionError is raised with the adjoint differentiation method
        on QNode construction when the device has finite shots
        """

        dev = DefaultQubitLegacy(wires=1)

        with pytest.raises(
            QuantumFunctionError,
            match="does not support adjoint with requested circuit.",
        ):

            @qp.set_shots(1)
            @qnode(dev, diff_method="adjoint")
            def circ():
                return qp.expval(qp.PauliZ(0))

            circ()


    @pytest.mark.autograd
    def test_sparse_diffmethod_error(self):
        """Test that an error is raised when the observable is SparseHamiltonian and the
        differentiation method is not parameter-shift."""
        dev = DefaultQubitLegacy(wires=2)

        @qnode(dev, diff_method="backprop")
        def circuit(param):
            qp.RX(param, wires=0)
            return qp.expval(qp.SparseHamiltonian(csr_matrix(np.eye(4)), [0, 1]))

        with pytest.raises(
            QuantumFunctionError,
            match="does not support backprop with requested circuit.",
        ):
            qp.grad(circuit, argnums=0)(0.5)


    def test_qnode_print(self):
        """Test that printing a QNode object yields the right information."""
        dev = DefaultQubitLegacy(wires=1)

        def func(x):
            qp.RX(x, wires=0)
            return qp.expval(qp.PauliZ(0))

        qn = QNode(func, dev)

        assert (
            repr(qn)
            == "<QNode: wires=1, device='default.qubit.legacy', interface='auto', diff_method='best', shots='Shots(total=None)'>"
        )

        qn = QNode(func, dev, interface="autograd")

        assert (
            repr(qn)
            == "<QNode: wires=1, device='default.qubit.legacy', interface='autograd', diff_method='best', shots='Shots(total=None)'>"
        )

        # QNode can still be executed
        assert np.allclose(qn(0.5), np.cos(0.5), rtol=0)

        with pytest.warns(UserWarning, match="Attempted to differentiate a function with no"):
            grad = qp.grad(qn)(0.5)

        assert np.allclose(grad, 0)


    def test_auto_interface_tracker_device_switched(self):
        """Test that checks that the tracker is switched to the new device."""
        dev = DefaultQubitLegacy(wires=1)

        @qp.qnode(dev)
        def circuit(params):
            qp.RX(params, wires=0)
            return qp.expval(qp.PauliZ(0))

        with qp.Tracker(dev) as tracker:
            circuit(qp.numpy.array(0.1, requires_grad=True))

        assert tracker.totals == {"executions": 1, "batches": 1, "batch_len": 1}
        assert np.allclose(tracker.history.pop("results")[0], 0.99500417)
        assert tracker.history == {
            "executions": [1],
            "shots": [None],
            "batches": [1],
            "batch_len": [1],
            "resources": [
                SpecsResources(
                    num_wires=1,
                    counts={"RX": 1},
                    measurement_processes={"expval(PauliZ)": 1},
                    circuit_depth=1,
                )
            ],
        }


    def test_autograd_interface_device_switched_no_warnings(self):
        """Test that checks that no warning is raised for device switch when you define an interface,
        except for the deprecation warnings which will be caught by the fixture."""
        dev = DefaultQubitLegacy(wires=1)

        @qp.qnode(dev, interface="autograd")
        def circuit(params):
            qp.RX(params, wires=0)
            return qp.expval(qp.PauliZ(0))

        circuit(qp.numpy.array(0.1, requires_grad=True))


    def test_not_giving_mode_kwarg_does_not_raise_warning(self):
        """Test that not providing a value for mode does not raise a warning."""

        with warnings.catch_warnings(record=True) as record:
            qp.QNode(lambda f: f, DefaultQubitLegacy(wires=1))

        assert len(record) == 0


class TestTapeConstruction:
    """Tests for the tape construction"""


    def test_basic_tape_construction(self, tol):
        """Test that a quantum tape is properly constructed"""
        dev = DefaultQubitLegacy(wires=2)

        def func(x, y):
            qp.RX(x, wires=0)
            qp.RY(y, wires=1)
            qp.CNOT(wires=[0, 1])
            return qp.expval(qp.PauliZ(0))

        qn = QNode(func, dev)

        x = pnp.array(0.12, requires_grad=True)
        y = pnp.array(0.54, requires_grad=True)

        res = qn(x, y)
        tape = qp.workflow.construct_tape(qn)(x, y)

        assert isinstance(tape, QuantumScript)
        assert len(tape.operations) == 3
        assert len(tape.observables) == 1
        assert tape.num_params == 2
        assert tape.shots.total_shots is None

        expected = qp.execute([tape], dev, None)
        assert np.allclose(res, expected, atol=tol, rtol=0)

        # when called, a new quantum tape is constructed
        old_tape = tape
        res2 = qn(x, y)
        new_tape = qp.workflow.construct_tape(qn)(x, y)

        assert np.allclose(res, res2, atol=tol, rtol=0)
        assert new_tape is not old_tape


    def test_returning_non_measurements(self):
        """Test that an exception is raised if a non-measurement
        is returned from the QNode."""
        dev = DefaultQubitLegacy(wires=2)

        def func0(x, y):
            qp.RX(x, wires=0)
            qp.RY(y, wires=1)
            qp.CNOT(wires=[0, 1])
            return 5

        qn = QNode(func0, dev)

        with pytest.raises(QuantumFunctionError, match="must return either a single measurement"):
            qn(5, 1)

        def func2(x, y):
            qp.RX(x, wires=0)
            qp.RY(y, wires=1)
            qp.CNOT(wires=[0, 1])
            return qp.expval(qp.PauliZ(0)), 5

        qn = QNode(func2, dev)

        with pytest.raises(QuantumFunctionError, match="must return either a single measurement"):
            qn(5, 1)

        def func3(x, y):
            qp.RX(x, wires=0)
            qp.RY(y, wires=1)
            qp.CNOT(wires=[0, 1])
            return []

        qn = QNode(func3, dev)

        with pytest.raises(QuantumFunctionError, match="must return either a single measurement"):
            qn(5, 1)


    def test_inconsistent_measurement_order(self):
        """Test that an exception is raised if measurements are returned in an
        order different to how they were queued on the tape"""
        dev = DefaultQubitLegacy(wires=2)

        def func(x, y):
            qp.RX(x, wires=0)
            qp.RY(y, wires=1)
            qp.CNOT(wires=[0, 1])
            m = qp.expval(qp.PauliZ(0))
            return qp.expval(qp.PauliX(1)), m

        qn = QNode(func, dev)

        with pytest.raises(
            QuantumFunctionError,
            match="measurements must be returned in the order they are measured",
        ):
            qn(5, 1)


    def test_consistent_measurement_order(self):
        """Test evaluation proceeds as expected if measurements are returned in the
        same order to how they were queued on the tape"""
        dev = DefaultQubitLegacy(wires=2)

        contents = []

        def func(x, y):
            op1 = qp.RX(x, wires=0)
            op2 = qp.RY(y, wires=1)
            op3 = qp.CNOT(wires=[0, 1])
            m1 = qp.expval(qp.PauliZ(0))
            m2 = qp.expval(qp.PauliX(1))
            contents.append(op1)
            contents.append(op2)
            contents.append(op3)
            contents.append(m1)
            contents.append(m2)
            return [m1, m2]

        qn = QNode(func, dev)
        tape = qp.workflow.construct_tape(qn)(5, 1)
        assert tape.operations == contents[0:3]
        assert tape.measurements == contents[3:]


    @pytest.mark.jax
    def test_jit_counts_raises_error(self):
        """Test that returning counts in a quantum function with trainable parameters while
        jitting raises an error."""
        import jax

        dev = DefaultQubitLegacy(wires=2)

        def circuit1(param):
            qp.Hadamard(0)
            qp.RX(param, wires=1)
            qp.CNOT([1, 0])
            return qp.counts()

        qn = qp.set_shots(qp.QNode(circuit1, dev), shots=5)
        jitted_qnode1 = jax.jit(qn)

        with pytest.raises(
            NotImplementedError, match=r"The JAX-JIT interface doesn't support \w+.counts."
        ):
            jitted_qnode1(0.123)

        # Test with qnode decorator syntax
        @qp.qnode(dev)
        def circuit2(param):
            qp.Hadamard(0)
            qp.RX(param, wires=1)
            qp.CNOT([1, 0])
            return qp.counts()

        jitted_qnode2 = jax.jit(circuit2)

        with pytest.raises(
            NotImplementedError, match=r"The JAX-JIT interface doesn't support \w+.counts."
        ):
            jitted_qnode2(0.123)


def test_decorator(tol):
    """Test that the decorator correctly creates a QNode."""
    dev = DefaultQubitLegacy(wires=2)

    @qnode(dev)
    def func(x, y):
        """My function docstring"""
        qp.RX(x, wires=0)
        qp.RY(y, wires=1)
        qp.CNOT(wires=[0, 1])
        return qp.expval(qp.PauliZ(0))

    assert isinstance(func, QNode)
    assert func.__doc__ == "My function docstring"

    x = pnp.array(0.12, requires_grad=True)
    y = pnp.array(0.54, requires_grad=True)

    res = func(x, y)
    tape = qp.workflow.construct_tape(func)(x, y)

    assert isinstance(tape, QuantumScript)
    assert len(tape.operations) == 3
    assert len(tape.observables) == 1
    assert tape.num_params == 2

    expected = qp.execute([tape], dev, None)
    assert np.allclose(res, expected, atol=tol, rtol=0)

    # when called, a new quantum tape is constructed
    old_tape = tape
    res2 = func(x, y)
    new_tape = qp.workflow.construct_tape(func)(x, y)

    assert np.allclose(res, res2, atol=tol, rtol=0)
    assert new_tape is not old_tape


class TestIntegration:
    """Integration tests."""


    @pytest.mark.autograd
    def test_correct_number_of_executions_autograd(self):
        """Test that number of executions are tracked in the autograd interface."""

        def func():
            qp.Hadamard(wires=0)
            qp.CNOT(wires=[0, 1])
            return qp.expval(qp.PauliZ(0))

        dev = DefaultQubitLegacy(wires=2)
        qn = QNode(func, dev, interface="autograd")

        for _ in range(2):
            qn()

        assert dev.num_executions == 2

        qn2 = QNode(func, dev, interface="autograd")
        for _ in range(3):
            qn2()

        assert dev.num_executions == 5


    @pytest.mark.torch
    @pytest.mark.parametrize("interface", ["torch", "auto"])
    def test_correct_number_of_executions_torch(self, interface):
        """Test that number of executions are tracked in the torch interface."""

        def func():
            qp.Hadamard(wires=0)
            qp.CNOT(wires=[0, 1])
            return qp.expval(qp.PauliZ(0))

        dev = DefaultQubitLegacy(wires=2)
        qn = QNode(func, dev, interface=interface)
        for _ in range(2):
            qn()

        assert dev.num_executions == 2

        qn2 = QNode(func, dev, interface=interface)
        for _ in range(3):
            qn2()

        assert dev.num_executions == 5

        # qubit of different interface
        qn3 = QNode(func, dev, interface="autograd")
        qn3()

        assert dev.num_executions == 6


    def test_num_exec_caching_device_swap(self):
        """Tests that if we swapped the original device (e.g., when
        diff_method='backprop') then the number of executions recorded is
        correct."""
        dev = DefaultQubitLegacy(wires=2)

        cache = {}

        @qp.qnode(dev, diff_method="backprop", cache=cache)
        def circuit():
            qp.RY(0.345, wires=0)
            return qp.expval(qp.PauliZ(0))

        for _ in range(15):
            circuit()

        # Although we've evaluated the QNode more than once, due to caching,
        # there was one device execution recorded
        assert dev.num_executions == 1
        assert cache


    def test_num_exec_caching_device_swap_two_exec(self):
        """Tests that if we swapped the original device (e.g., when
        diff_method='backprop') then the number of executions recorded is
        correct even with multiple QNode evaluations."""
        dev = DefaultQubitLegacy(wires=2)

        cache = {}

        @qp.qnode(dev, diff_method="backprop", cache=cache)
        def circuit0():
            qp.RY(0.345, wires=0)
            return qp.expval(qp.PauliZ(0))

        for _ in range(15):
            circuit0()

        @qp.qnode(dev, diff_method="backprop", cache=cache)
        def circuit2():
            qp.RZ(0.345, wires=0)
            return qp.expval(qp.PauliZ(0))

        for _ in range(15):
            circuit2()

        # Although we've evaluated the QNode several times, due to caching,
        # there were two device executions recorded
        assert dev.num_executions == 2
        assert cache


    @pytest.mark.autograd
    @pytest.mark.parametrize("diff_method", ["parameter-shift", "finite-diff", "spsa", "hadamard"])
    def test_single_expectation_value_with_argnum_one(self, diff_method, tol):
        """Tests correct output shape and evaluation for a QNode
        with a single expval output where only one parameter is chosen to
        estimate the jacobian.

        This test relies on the fact that exactly one term of the estimated
        jacobian will match the expected analytical value.
        """
        dev = DefaultQubitLegacy(wires=3)

        x = pnp.array(0.543, requires_grad=True)
        y = pnp.array(-0.654, requires_grad=True)

        gradient_kwargs = {"argnum": [1]}
        if diff_method == "hadamard":
            gradient_kwargs["mode"] = "direct"

        @qnode(
            dev, diff_method=diff_method, gradient_kwargs=gradient_kwargs
        )  # <--- we only choose one trainable parameter
        def circuit(x, y):
            qp.RX(x, wires=[0])
            qp.RY(y, wires=[1])
            qp.CNOT(wires=[0, 1])
            return qp.expval(qp.PauliZ(0) @ qp.PauliX(1))

        res = qp.grad(circuit)(x, y)
        assert len(res) == 2

        expected = (0, np.cos(y) * np.cos(x))

        assert np.allclose(res, expected, atol=tol, rtol=0)


    def test_no_defer_measurements_if_supported(self, mocker):
        """Test that the defer_measurements transform is not used during
        QNode construction if the device supports mid-circuit measurements."""
        dev = DefaultQubitLegacy(wires=3)
        mocker.patch.object(
            qp.devices.LegacyDevice, "_capabilities", {"supports_mid_measure": True}
        )
        spy = mocker.spy(qp.defer_measurements, "_tape_transform")

        @qp.qnode(dev)
        def circuit():
            qp.PauliX(0)
            qp.measure(0)
            return qp.expval(qp.PauliZ(1))

        circuit.construct(tuple(), {})

        spy.assert_not_called()
        tape = qp.workflow.construct_tape(circuit)()
        assert len(tape.operations) == 2
        assert isinstance(tape.operations[1], qp.ops.MidMeasure)


    @pytest.mark.parametrize("basis_state", [[1, 0], [0, 1]])
    def test_sampling_with_mcm(self, basis_state, mocker):
        """Tests that a QNode with qp.sample and mid-circuit measurements
        returns the expected results."""
        dev = DefaultQubitLegacy(wires=3)

        first_par = np.pi

        @qp.set_shots(1000)
        @qp.qnode(dev)
        def cry_qnode(x):
            """QNode where we apply a controlled Y-rotation."""
            qp.BasisState(basis_state, wires=[0, 1])
            qp.CRY(x, wires=[0, 1])
            return qp.sample(qp.PauliZ(1))

        @qp.set_shots(1000)
        @qp.qnode(dev)
        def conditional_ry_qnode(x):
            """QNode where the defer measurements transform is applied by
            default under the hood."""
            qp.BasisState(basis_state, wires=[0, 1])
            m_0 = qp.measure(0)
            qp.cond(m_0, qp.RY)(x, wires=1)
            return qp.sample(qp.PauliZ(1))

        spy = mocker.spy(qp.defer_measurements, "_tape_transform")
        r1 = cry_qnode(first_par)
        r2 = conditional_ry_qnode(first_par)
        assert np.allclose(r1, r2)
        spy.assert_called()


    @pytest.mark.torch
    @pytest.mark.parametrize("interface", ["torch", "auto"])
    def test_conditional_ops_torch(self, interface):
        """Test conditional operations with Torch."""
        import torch

        dev = DefaultQubitLegacy(wires=3)

        @qp.qnode(dev, interface=interface, diff_method="parameter-shift")
        def cry_qnode(x):
            """QNode where we apply a controlled Y-rotation."""
            qp.Hadamard(1)
            qp.RY(1.234, wires=0)
            qp.CRY(x, wires=[0, 1])
            return qp.expval(qp.PauliZ(1))

        @qp.qnode(dev, interface=interface, diff_method="parameter-shift")
        def conditional_ry_qnode(x):
            """QNode where the defer measurements transform is applied by
            default under the hood."""
            qp.Hadamard(1)
            qp.RY(1.234, wires=0)
            m_0 = qp.measure(0)
            qp.cond(m_0, qp.RY)(x, wires=1)
            return qp.expval(qp.PauliZ(1))

        x1 = torch.tensor(-0.654, dtype=torch.float64, requires_grad=True)
        x2 = torch.tensor(-0.654, dtype=torch.float64, requires_grad=True)

        r1 = cry_qnode(x1)
        r2 = conditional_ry_qnode(x2)

        assert np.allclose(r1.detach(), r2.detach())

        r1.backward()
        r2.backward()
        assert np.allclose(x1.grad.detach(), x2.grad.detach())


    @pytest.mark.jax
    @pytest.mark.parametrize("jax_interface", ["jax", "jax-jit", "auto"])
    def test_conditional_ops_jax(self, jax_interface):
        """Test conditional operations with JAX."""
        import jax

        jnp = jax.numpy
        dev = DefaultQubitLegacy(wires=3)

        @qp.qnode(dev, interface=jax_interface, diff_method="parameter-shift")
        def cry_qnode(x):
            """QNode where we apply a controlled Y-rotation."""
            qp.Hadamard(1)
            qp.RY(1.234, wires=0)
            qp.CRY(x, wires=[0, 1])
            return qp.expval(qp.PauliZ(1))

        @qp.qnode(dev, interface=jax_interface, diff_method="parameter-shift")
        def conditional_ry_qnode(x):
            """QNode where the defer measurements transform is applied by
            default under the hood."""
            qp.Hadamard(1)
            qp.RY(1.234, wires=0)
            m_0 = qp.measure(0)
            qp.cond(m_0, qp.RY)(x, wires=1)
            return qp.expval(qp.PauliZ(1))

        x1 = jnp.array(-0.654)
        x2 = jnp.array(-0.654)

        r1 = cry_qnode(x1)
        r2 = conditional_ry_qnode(x2)

        assert np.allclose(r1, r2)
        assert np.allclose(jax.grad(cry_qnode)(x1), jax.grad(conditional_ry_qnode)(x2))


    def test_qnode_does_not_support_nested_queuing(self):
        """Test that operators in QNodes are not queued to surrounding contexts."""
        dev = DefaultQubitLegacy(wires=1)

        @qp.qnode(dev)
        def circuit():
            qp.PauliZ(0)
            return qp.expval(qp.PauliX(0))

        with qp.queuing.AnnotatedQueue() as q:
            circuit()

        tape = qp.workflow.construct_tape(circuit)()
        assert q.queue == []
        assert len(tape.operations) == 1


class TestCompilePipelineIntegration:
    def test_transform_program_modifies_circuit(self):
        """Test qnode integration with a transform that turns the circuit into just a pauli x."""
        dev = DefaultQubitLegacy(wires=1)

        def null_postprocessing(results):
            return results[0]

        @qp.transform
        def just_pauli_x_out(
            tape: QuantumScript,
        ) -> tuple[QuantumScriptBatch, PostprocessingFn]:
            return (qp.tape.QuantumScript([qp.PauliX(0)], tape.measurements),), null_postprocessing

        @just_pauli_x_out
        @qp.qnode(dev, interface=None, diff_method=None)
        def circuit(x):
            qp.RX(x, 0)
            return qp.expval(qp.PauliZ(0))

        assert circuit.compile_pipeline[0].tape_transform == just_pauli_x_out.tape_transform

        assert qp.math.allclose(circuit(0.1), -1)

        with circuit.device.tracker as tracker:
            circuit(0.1)

        assert tracker.totals["executions"] == 1
        assert tracker.history["resources"][0].quantum_operations["PauliX"] == 1
        assert "RX" not in tracker.history["resources"][0].quantum_operations


    def test_transform_order_circuit_processing(self):
        """Test that transforms are applied in the correct order in integration."""

        dev = DefaultQubitLegacy(wires=2)

        def null_postprocessing(results):
            return results[0]

        @qp.transform
        def just_pauli_x_out(
            tape: QuantumScript,
        ) -> tuple[QuantumScriptBatch, PostprocessingFn]:
            return (qp.tape.QuantumScript([qp.PauliX(0)], tape.measurements),), null_postprocessing

        @qp.transform
        def repeat_operations(
            tape: QuantumScript,
        ) -> tuple[QuantumScriptBatch, PostprocessingFn]:
            new_tape = qp.tape.QuantumScript(
                tape.operations + copy.deepcopy(tape.operations), tape.measurements
            )
            return (new_tape,), null_postprocessing

        @repeat_operations
        @just_pauli_x_out
        @qp.qnode(dev, interface=None, diff_method=None)
        def circuit1(x):
            qp.RX(x, 0)
            return qp.expval(qp.PauliZ(0))

        with circuit1.device.tracker as tracker:
            assert qp.math.allclose(circuit1(0.1), 1.0)

        assert tracker.history["resources"][0].quantum_operations["PauliX"] == 2

        @just_pauli_x_out
        @repeat_operations
        @qp.qnode(dev, interface=None, diff_method=None)
        def circuit2(x):
            qp.RX(x, 0)
            return qp.expval(qp.PauliZ(0))

        with circuit2.device.tracker as tracker:
            assert qp.math.allclose(circuit2(0.1), -1.0)

        assert tracker.history["resources"][0].quantum_operations["PauliX"] == 1


    def test_transform_order_postprocessing(self):
        """Test that transform postprocessing is called in the right order."""

        dev = DefaultQubitLegacy(wires=2)

        def scale_by_factor(results, factor):
            return results[0] * factor

        def add_shift(results, shift):
            return results[0] + shift

        @qp.transform
        def scale_output(
            tape: QuantumScript, factor
        ) -> tuple[QuantumScriptBatch, PostprocessingFn]:
            return (tape,), partial(scale_by_factor, factor=factor)

        @qp.transform
        def shift_output(tape: QuantumScript, shift) -> tuple[QuantumScriptBatch, PostprocessingFn]:
            return (tape,), partial(add_shift, shift=shift)

        @shift_output(shift=1.0)
        @scale_output(factor=2.0)
        @qp.qnode(dev, interface=None, diff_method=None)
        def circuit1():
            return qp.expval(qp.PauliZ(0))

        # first add one, then scale by 2.0.  Outer postprocessing transforms are applied first
        assert qp.math.allclose(circuit1(), 4.0)

        @scale_output(factor=2.0)
        @shift_output(shift=1.0)
        @qp.qnode(dev, interface=None, diff_method=None)
        def circuit2():
            return qp.expval(qp.PauliZ(0))

        # first scale by 2, then add one. Outer postprocessing transforms are applied first
        assert qp.math.allclose(circuit2(), 3.0)


class TestTapeExpansion:
    """Test that tape expansion within the QNode works correctly"""


    @pytest.mark.parametrize(
        "diff_method,mode",
        [("parameter-shift", False), ("adjoint", True), ("adjoint", False)],
    )
    def test_device_expansion(self, diff_method, mode, mocker):
        """Test expansion of an unsupported operation on the device"""

        dev = DefaultQubitLegacy(wires=1)

        class UnsupportedOp(qp.operation.Operation):  # pylint: disable=too-few-public-methods
            """custom unsupported op."""

            num_wires = 1

            def decomposition(self):
                return [qp.RX(3 * self.data[0], wires=self.wires)]

        @qp.register_resources({qp.RX: 1})
        def _decomp(param, wires):
            qp.RX(3 * param, wires)

        @qnode(dev, diff_method=diff_method, grad_on_execution=mode)
        def circuit(x):
            UnsupportedOp(x, wires=0)
            return qp.expval(qp.PauliZ(0))

        if diff_method == "adjoint" and mode:
            spy = mocker.spy(circuit.device, "execute_and_compute_derivatives")
        else:
            spy = mocker.spy(circuit.device, "execute")

        qp.add_decomps(UnsupportedOp, _decomp)
        x = pnp.array(0.5)
        circuit(x)

        tape = spy.call_args[0][0][0]
        assert len(tape.operations) == 1
        assert tape.operations[0].name == "RX"
        assert np.allclose(tape.operations[0].parameters, 3 * x)


    @pytest.mark.autograd
    def test_no_gradient_expansion(self, mocker):  # pylint: disable=unused-argument
        """Test that an unsupported operation with defined gradient recipe is
        not expanded"""
        dev = DefaultQubitLegacy(wires=1)

        class UnsupportedOp(qp.operation.Operation):  # pylint: disable=too-few-public-methods
            """custom unsupported op."""

            num_wires = 1

            grad_method = "A"
            grad_recipe = ([[3 / 2, 1, np.pi / 6], [-3 / 2, 1, -np.pi / 6]],)

            def decomposition(self):
                return [qp.RX(3 * self.data[0], wires=self.wires)]

        @qp.register_resources({qp.RX: 1})
        def _decomp(data, wires):
            qp.RX(3 * data, wires)

        qp.add_decomps(UnsupportedOp, _decomp)

        @qnode(dev, interface="autograd", diff_method="parameter-shift", max_diff=2)
        def circuit(x):
            UnsupportedOp(x, wires=0)
            return qp.expval(qp.PauliZ(0))

        x = pnp.array(0.5, requires_grad=True)
        qp.grad(circuit)(x)

        # check second derivative
        assert np.allclose(qp.grad(qp.grad(circuit))(x), -9 * np.cos(3 * x))


    @pytest.mark.autograd
    def test_gradient_expansion(self, mocker):  # pylint: disable=unused-argument
        """Test that a *supported* operation with no gradient recipe is
        expanded when applying the gradient transform, but not for execution."""
        dev = DefaultQubitLegacy(wires=1)

        class PhaseShift(qp.PhaseShift):  # pylint: disable=too-few-public-methods
            """custom phase shift."""

            grad_method = None

            def decomposition(self):
                return [qp.RY(3 * self.data[0], wires=self.wires)]

        @qp.register_resources({qp.RY: 1})
        def custom_decomposition(phi, wires):
            qp.RY(3 * phi, wires=wires)

        qp.add_decomps(PhaseShift, custom_decomposition)

        @qnode(dev, diff_method="parameter-shift", max_diff=2)
        def circuit(x):
            qp.Hadamard(wires=0)
            PhaseShift(x, wires=0)
            return qp.expval(qp.PauliX(0))

        x = pnp.array(0.5, requires_grad=True)
        circuit(x)

        res = qp.grad(circuit)(x)

        assert np.allclose(res, -3 * np.sin(3 * x))

        # test second order derivatives
        res = qp.grad(qp.grad(circuit))(x)
        assert np.allclose(res, -9 * np.cos(3 * x))


    def test_hamiltonian_expansion_analytic(self):
        """Test result if there are non-commuting groups and the number of shots is None"""
        dev = DefaultQubitLegacy(wires=3, shots=None)

        obs = [qp.PauliX(0), qp.PauliX(0) @ qp.PauliZ(1), qp.PauliZ(0) @ qp.PauliZ(1)]
        c = np.array([-0.6543, 0.24, 0.54])
        H = qp.Hamiltonian(c, obs)
        H.compute_grouping()

        assert len(H.grouping_indices) == 2

        @qnode(dev)
        def circuit():
            return qp.expval(H)

        res = circuit()
        assert np.allclose(res, c[2], atol=0.1)


    def test_hamiltonian_expansion_finite_shots(self, mocker):
        """Test that the Hamiltonian is expanded if there
        are non-commuting groups and the number of shots is finite"""
        dev = DefaultQubitLegacy(wires=3)

        obs = [qp.PauliX(0), qp.PauliX(0) @ qp.PauliZ(1), qp.PauliZ(0) @ qp.PauliZ(1)]
        c = np.array([-0.6543, 0.24, 0.54])
        H = qp.Hamiltonian(c, obs)
        H.compute_grouping()

        assert len(H.grouping_indices) == 2

        @qp.set_shots(50000)
        @qnode(dev)
        def circuit():
            return qp.expval(H)

        # pylint: disable-next=protected-access
        spy = mocker.spy(qp.devices._legacy_device, "split_non_commuting")
        res = circuit()
        assert np.allclose(res, c[2], atol=0.3)

        spy.assert_called()
        tapes, _ = spy.spy_return

        assert len(tapes) == 2


    @pytest.mark.parametrize("grouping", [True, False])
    def test_multiple_hamiltonian_expansion_finite_shots(self, grouping):
        """Test that multiple Hamiltonians works correctly (sum_expand should be used)"""

        dev = DefaultQubitLegacy(wires=3)

        obs = [qp.PauliX(0), qp.PauliX(0) @ qp.PauliZ(1), qp.PauliZ(0) @ qp.PauliZ(1)]
        c = np.array([-0.6543, 0.24, 0.54])
        H = qp.Hamiltonian(c, obs)

        if grouping:
            H.compute_grouping()
            assert len(H.grouping_indices) == 2

        @qp.set_shots(50000)
        @qnode(dev)
        def circuit():
            return qp.expval(H), qp.expval(H)

        res = circuit()
        assert qp.math.allclose(res, [0.54, 0.54], atol=0.05)
        assert res[0] == res[1]


class TestDefaultQubitLegacySeeding:
    """Tests for the seeding system of DefaultQubitLegacy device."""


    def test_execution_boundary_reproducibility(self):
        """Test that different device instances with the same seed produce identical results."""
        seed = 42
        num_shots = 500

        # Create two separate devices with the same seed
        # Each will start fresh, so their counters should start from 0
        dev1 = DefaultQubitLegacy(wires=2, seed=seed)
        dev2 = DefaultQubitLegacy(wires=2, seed=seed)

        @qp.set_shots(num_shots)
        @qp.qnode(dev1)
        def circuit1():
            qp.Hadamard(0)
            qp.CNOT([0, 1])
            return qp.sample(wires=[0, 1])

        @qp.set_shots(num_shots)
        @qp.qnode(dev2)
        def circuit2():
            qp.Hadamard(0)
            qp.CNOT([0, 1])
            return qp.sample(wires=[0, 1])

        # Execute both circuits - they should produce identical results
        # since both devices start fresh with the same seed
        result1 = circuit1()
        result2 = circuit2()

        # Results should be identical since both devices start with fresh execution
        assert np.array_equal(
            result1, result2
        ), "samples from different device instances with same seed differ"


    def test_reset_behavior_in_classical_shadow(self):
        """Test that device reset() calls during classical shadow don't break reproducibility."""
        seed = 42
        num_shots = 100

        # Create a circuit that performs classical shadow measurement
        # This internally calls reset() multiple times
        dev1 = DefaultQubitLegacy(wires=2, seed=seed)
        dev2 = DefaultQubitLegacy(wires=2, seed=seed)

        @qp.set_shots(num_shots)
        @qp.qnode(dev1)
        def circuit1():
            qp.Hadamard(0)
            qp.CNOT([0, 1])
            return qp.classical_shadow(wires=[0, 1], seed=seed)

        @qp.set_shots(num_shots)
        @qp.qnode(dev2)
        def circuit2():
            qp.Hadamard(0)
            qp.CNOT([0, 1])
            return qp.classical_shadow(wires=[0, 1], seed=seed)

        result1 = circuit1()
        result2 = circuit2()

        # Despite multiple reset() calls during classical shadow, results should be identical
        assert np.array_equal(
            result1[0], result2[0]
        ), "Reset calls during classical shadow broke reproducibility for bits"
        assert np.array_equal(
            result1[1], result2[1]
        ), "Reset calls during classical shadow broke reproducibility for recipes"


    def test_fresh_execution_flag_resets_counter(self):
        """Test that the fresh execution flag properly resets the counter for new executions."""
        seed = 42
        num_shots = 100

        dev = DefaultQubitLegacy(wires=2, seed=seed)

        @qp.set_shots(num_shots)
        @qp.qnode(dev)
        def circuit():
            qp.Hadamard(0)
            return qp.classical_shadow(wires=[0], seed=seed)

        # First execution
        result1 = circuit()

        # Manually simulate what happens on a new execution:
        # The execute() method sets _fresh_execution = True
        dev._fresh_execution = True  # pylint: disable=protected-access

        # Second execution should produce the same result
        result2 = circuit()

        # Should be identical due to counter reset on fresh execution
        assert np.array_equal(
            result1[0], result2[0]
        ), "Fresh execution flag failed to reset counter properly"
        assert np.array_equal(
            result1[1], result2[1]
        ), "Fresh execution flag failed to reset counter properly"


    def test_execute_method_sets_fresh_flag(self):
        """Test that calling execute() properly sets the fresh execution flag."""
        seed = 42
        num_shots = 100

        dev = DefaultQubitLegacy(wires=1, shots=num_shots, seed=seed)

        # Create a simple tape for execution
        tape = qp.tape.QuantumScript([qp.Hadamard(0)], [qp.classical_shadow(wires=[0], seed=seed)])

        # First execution
        result1 = dev.execute(tape)

        # Second execution should produce the same result due to fresh execution flag
        result2 = dev.execute(tape)

        # Results should be identical
        bits1, recipes1 = result1
        bits2, recipes2 = result2

        assert np.array_equal(bits1, bits2), "Execute method failed to provide reproducible results"
        assert np.array_equal(
            recipes1, recipes2
        ), "Execute method failed to provide reproducible results"
