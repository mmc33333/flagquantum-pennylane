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
"""Unit tests for the measurements module"""


import pytest


import pennylane as qp
from pennylane.core.measurements import (
    MeasurementProcess,
    MeasurementTransform,
    SampleMeasurement,
    StateMeasurement,
)


from pennylane.exceptions import DeviceError, PennyLaneDeprecationWarning, QuantumFunctionError


from pennylane.wires import Wires


def test_no_measure():
    """Test that failing to specify a measurement
    raises an exception"""
    dev = qp.device("flagquantum.qubit", wires=2)

    @qp.qnode(dev)
    def circuit(x):
        qp.RX(x, wires=0)
        return qp.PauliY(0)

    with pytest.raises(QuantumFunctionError, match="must return either a single measurement"):
        _ = circuit(0.65)


class TestSampleMeasurement:
    """Tests for the SampleMeasurement class."""


    def test_custom_sample_measurement(self):
        """Test the execution of a custom sampled measurement."""

        class MyMeasurement(SampleMeasurement):
            # pylint: disable-next=unused-argument
            def process_samples(self, samples, wire_order, shot_range=None, bin_size=None):
                return qp.math.sum(samples[..., self.wires])

            # pylint: disable-next=unused-argument
            def process_counts(self, counts: dict, wire_order: Wires):
                return counts

        dev = qp.device("flagquantum.qubit", wires=2)

        @qp.set_shots(1000)
        @qp.qnode(dev)
        def circuit():
            qp.PauliX(0)
            return MyMeasurement(wires=[0]), MyMeasurement(wires=[1])

        assert qp.math.allequal(circuit(), [1000, 0])


    def test_sample_measurement_without_shots(self):
        """Test that executing a sampled measurement with ``shots=None`` raises an error."""

        class MyMeasurement(SampleMeasurement):
            # pylint: disable-next=unused-argument
            def process_samples(self, samples, wire_order, shot_range, bin_size):
                return qp.math.sum(samples[..., self.wires])

            # pylint: disable-next=unused-argument
            def process_counts(self, counts: dict, wire_order: Wires):
                return counts

        dev = qp.device("flagquantum.qubit", wires=2)

        @qp.qnode(dev)
        def circuit():
            qp.PauliX(0)
            return MyMeasurement(wires=[0]), MyMeasurement(wires=[1])

        with pytest.raises(
            DeviceError,
            match="not accepted for analytic simulation",
        ):
            circuit()


class TestStateMeasurement:
    """Tests for the StateMeasurement class."""


    def test_custom_state_measurement(self):
        """Test the execution of a custom state measurement."""

        class MyMeasurement(StateMeasurement):
            def process_state(self, state, wire_order):  # pylint: disable=unused-argument
                return qp.math.sum(state)

            _shortname = "state"

            def shape(self):
                return ()

        dev = qp.device("flagquantum.qubit", wires=2)

        @qp.qnode(dev)
        def circuit():
            return MyMeasurement()

        assert circuit() == 1


    def test_state_measurement_with_shots(self):
        """Test that executing a state measurement with shots raises an error."""

        class MyMeasurement(StateMeasurement):
            def process_state(self, state, wire_order):  # pylint: disable=unused-argument
                return qp.math.sum(state)

            _shortname = "state"

            def shape(self):
                return ()

        dev = qp.device("flagquantum.qubit", wires=2)

        @qp.set_shots(1000)
        @qp.qnode(dev)
        def circuit():
            return MyMeasurement()

        with pytest.raises(DeviceError, match="not accepted with finite shots"):
            circuit()


class TestMeasurementTransform:
    """Tests for the MeasurementTransform class."""


    def test_custom_measurement(self):
        """Test the execution of a custom measurement."""

        class CountTapesMP(MeasurementTransform, SampleMeasurement):
            def process(self, tape, device):
                program = device.preprocess_transforms()
                tapes, _ = program([tape])
                return len(tapes)

            # pylint: disable-next=unused-argument
            def process_samples(self, samples, wire_order, shot_range=None, bin_size=None):
                return [True]

            # pylint: disable-next=unused-argument
            def process_counts(self, counts: dict, wire_order: Wires):
                return counts

        dev = qp.device("flagquantum.qubit", wires=2)

        @qp.set_shots(1000)
        @qp.qnode(dev)
        def circuit():
            return CountTapesMP(wires=[0])

        assert circuit() == [True]
