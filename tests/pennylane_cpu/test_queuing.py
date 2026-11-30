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
Unit tests for the :mod:`pennylane` :class:`QueuingManager` class.
"""


import numpy as np


import pennylane as qp
from pennylane.core.queuing import AnnotatedQueue, QueuingManager, WrappedObj


class TestStopRecording:
    """Test the stop_recording method of QueuingManager."""


    def test_stop_recording_on_function_inside_QNode(self):
        """Test that the stop_recording transform when applied to a function
        is not recorded by a QNode"""
        dev = qp.device("flagquantum.qubit", wires=1)

        @QueuingManager.stop_recording()
        def my_op():
            return [qp.RX(0.123, wires=0), qp.RY(2.32, wires=0), qp.RZ(1.95, wires=0)]

        res = []

        @qp.qnode(dev)
        def my_circuit():
            res.extend(my_op())
            return qp.expval(qp.PauliZ(0))

        tape = qp.workflow.construct_tape(my_circuit)()

        assert len(tape.operations) == 0
        assert len(res) == 3


    def test_stop_recording_directly_on_op(self):
        """Test that stop_recording transform works when directly applied to an op"""
        dev = qp.device("flagquantum.qubit", wires=1)
        res = []

        @qp.qnode(dev)
        def my_circuit():
            op1 = QueuingManager.stop_recording()(qp.RX)(np.pi / 4.0, wires=0)
            op2 = qp.RY(np.pi / 4.0, wires=0)
            res.extend([op1, op2])
            return qp.expval(qp.PauliZ(0))

        tape = qp.workflow.construct_tape(my_circuit)()

        assert len(tape.operations) == 1
        assert tape.operations[0] == res[1]
        assert len(res) == 2


    def test_nested_stop_recording_on_function(self):
        """Test that stop_recording works when nested with other stop_recordings"""

        @QueuingManager.stop_recording()
        @QueuingManager.stop_recording()
        def my_op():
            return [
                qp.RX(0.123, wires=0),
                qp.RY(2.32, wires=0),
                qp.RZ(1.95, wires=0),
            ]

        # the stop_recording function will still work outside of any queuing contexts
        res = my_op()
        assert len(res) == 3

        dev = qp.device("flagquantum.qubit", wires=1)

        @qp.qnode(dev)
        def my_circuit():
            my_op()

            with QueuingManager.stop_recording():
                qp.PauliX(wires=0)
                my_op()

            qp.Hadamard(wires=0)
            my_op()
            return qp.state()

        tape = qp.workflow.construct_tape(my_circuit)()

        assert len(tape.operations) == 1
        assert tape.operations[0].name == "Hadamard"


    def test_stop_recording_qnode(self):
        """A stop_recording QNode is unaffected"""
        dev = qp.device("flagquantum.qubit", wires=1)

        @QueuingManager.stop_recording()
        @qp.qnode(dev)
        def my_circuit():
            qp.RX(np.pi, wires=0)
            return qp.expval(qp.PauliZ(0))

        result = my_circuit()
        assert result == -1.0
