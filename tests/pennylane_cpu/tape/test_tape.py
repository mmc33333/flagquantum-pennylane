# Copyright 2018-2022 Xanadu Quantum Technologies Inc.

# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at

#     http://www.apache.org/licenses/LICENSE-2.0

# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Unit tests for the QuantumTape"""


import numpy as np
import pytest


import pennylane as qp


from pennylane.decomposition import gate_sets


from pennylane.tape import QuantumTape
from pennylane.transforms import _tape_decompose as decompose


class TestExecution:
    """Tests for tape execution"""


    def test_execute_parameters(self, tol):
        """Test execution works when parameters are both passed and not passed."""
        dev = qp.device("flagquantum.qubit", wires=2)
        params = [0.1, 0.2]

        with QuantumTape() as tape:
            qp.RX(params[0], wires=[0])
            qp.RY(params[1], wires=[1])
            qp.CNOT(wires=[0, 1])
            qp.expval(qp.PauliZ(0) @ qp.PauliX(1))

        assert tape.batch_size is None

        # test execution with no parameters
        res1 = dev.execute(tape)
        assert tape.get_parameters() == params

        # test setting parameters
        new_tape = tape.bind_new_parameters(params=[0.5, 0.6], indices=[0, 1])
        res3 = dev.execute(new_tape)
        assert not np.allclose(res1, res3, atol=tol, rtol=0)
        assert new_tape.get_parameters() == [0.5, 0.6]


    def test_no_output_execute(self):
        """Test that tapes with no measurement process return
        an empty list."""
        dev = qp.device("flagquantum.qubit", wires=2)
        params = [0.1, 0.2]

        with QuantumTape() as tape:
            qp.RX(params[0], wires=[0])
            qp.RY(params[1], wires=[1])

        res = dev.execute(tape)
        assert isinstance(res, tuple)


    def test_single_expectation_value(self, tol):
        """Tests correct output shape and evaluation for a tape
        with a single expval output"""
        dev = qp.device("flagquantum.qubit", wires=2)
        x = 0.543
        y = -0.654

        with QuantumTape() as tape:
            qp.RX(x, wires=[0])
            qp.RY(y, wires=[1])
            qp.CNOT(wires=[0, 1])
            qp.expval(qp.PauliZ(0) @ qp.PauliX(1))

        res = dev.execute(tape)

        assert res.shape == ()

        expected = np.sin(y) * np.cos(x)
        assert np.allclose(res, expected, atol=tol, rtol=0)


    def test_multiple_expectation_values(self, tol):
        """Tests correct output shape and evaluation for a tape
        with multiple expval outputs"""
        dev = qp.device("flagquantum.qubit", wires=2)
        x = 0.543
        y = -0.654

        with QuantumTape() as tape:
            qp.RX(x, wires=[0])
            qp.RY(y, wires=[1])
            qp.CNOT(wires=[0, 1])
            qp.expval(qp.PauliZ(0))
            qp.expval(qp.PauliX(1))

        res = dev.execute(tape)
        assert isinstance(res, tuple)
        assert len(res) == 2

        expected = [np.cos(x), np.sin(y)]
        assert np.allclose(res, expected, atol=tol, rtol=0)


    def test_var_expectation_values(self, tol):
        """Tests correct output shape and evaluation for a tape
        with expval and var outputs"""
        dev = qp.device("flagquantum.qubit", wires=2)
        x = 0.543
        y = -0.654

        with QuantumTape() as tape:
            qp.RX(x, wires=[0])
            qp.RY(y, wires=[1])
            qp.CNOT(wires=[0, 1])
            qp.expval(qp.PauliZ(0))
            qp.var(qp.PauliX(1))

        res = dev.execute(tape)
        assert isinstance(res, tuple)
        assert len(res) == 2

        expected = [np.cos(x), np.cos(y) ** 2]
        assert np.allclose(res, expected, atol=tol, rtol=0)


    @pytest.mark.filterwarnings("ignore:Creating an ndarray from ragged nested sequences")
    def test_prob_expectation_values(self, tol):
        """Tests correct output shape and evaluation for a tape
        with prob and var outputs"""
        dev = qp.device("flagquantum.qubit", wires=2)
        x = 0.543
        y = -0.654

        with QuantumTape() as tape:
            qp.RX(x, wires=[0])
            qp.RY(y, wires=[1])
            qp.CNOT(wires=[0, 1])
            qp.expval(qp.PauliZ(0))
            qp.probs(wires=[0, 1])

        res = dev.execute(tape)

        assert isinstance(res, tuple)
        assert len(res) == 2

        assert np.shape(res[0]) == () and np.asarray(res[0]).dtype == np.float64
        assert np.allclose(res[0], np.cos(x), atol=tol, rtol=0)

        assert isinstance(res[1], np.ndarray)
        final_state, _ = qp.devices.qubit.get_final_state(tape)
        assert np.allclose(res[1], np.abs(final_state.flatten()) ** 2, atol=tol, rtol=0)


    def test_single_mode_sample(self):
        """Test that there is only one array of values returned
        for a single wire qp.sample"""
        dev = qp.device("flagquantum.qubit", wires=2)
        x = 0.543
        y = -0.654

        with QuantumTape() as tape:
            qp.RX(x, wires=[0])
            qp.RY(y, wires=[1])
            qp.CNOT(wires=[0, 1])
            qp.sample(qp.PauliZ(0) @ qp.PauliX(1))

        tape._shots = qp.measurements.Shots(10)
        res = dev.execute(tape)
        assert res.shape == (10,)


    def test_multiple_samples(self):
        """Test that there is only one array of values returned
        for multiple samples"""
        dev = qp.device("flagquantum.qubit", wires=2)
        x = 0.543
        y = -0.654

        with QuantumTape() as tape:
            qp.RX(x, wires=[0])
            qp.RY(y, wires=[1])
            qp.CNOT(wires=[0, 1])
            qp.sample(qp.PauliZ(0))
            qp.sample(qp.PauliZ(1))

        tape._shots = qp.measurements.Shots(10)
        res = dev.execute(tape)
        assert isinstance(res, tuple)
        assert isinstance(res[0], np.ndarray)
        assert isinstance(res[1], np.ndarray)
        assert res[0].shape == (10,)
        assert res[1].shape == (10,)


    def test_samples_expval(self):
        """Test that multiple arrays of values are returned
        for combinations of samples and statistics"""
        dev = qp.device("flagquantum.qubit", wires=2)
        x = 0.543
        y = -0.654

        with QuantumTape() as tape:
            qp.RX(x, wires=[0])
            qp.RY(y, wires=[1])
            qp.CNOT(wires=[0, 1])
            qp.sample(qp.PauliZ(0))
            qp.expval(qp.PauliZ(1))

        tape._shots = qp.measurements.Shots(10)
        res = dev.execute(tape)
        assert isinstance(res, tuple)
        assert isinstance(res[0], np.ndarray)
        assert res[0].shape == (10,)
        assert np.shape(res[1]) == () and np.asarray(res[1]).dtype == np.float64
        assert res[1].shape == ()


    def test_decomposition(self, tol):
        """Test decomposition onto a device's supported gate set"""
        dev = qp.device("flagquantum.qubit", wires=1)
        from pennylane.devices.default_qubit import stopping_condition

        with QuantumTape() as tape:
            qp.U3(0.1, 0.2, 0.3, wires=[0])
            qp.expval(qp.PauliZ(0))

        def stop_fn(op):
            return isinstance(op, qp.measurements.MeasurementProcess) or stopping_condition(op)

        [tape], _ = decompose(
            tape, gate_set=gate_sets.ROTATIONS_PLUS_CNOT, stopping_condition=stop_fn
        )
        res = dev.execute(tape)
        assert np.allclose(res, np.cos(0.1), atol=tol, rtol=0)
