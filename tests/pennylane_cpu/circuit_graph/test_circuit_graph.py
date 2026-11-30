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
Unit tests for the :mod:`pennylane.circuit_graph` module.
"""


import pytest


import pennylane as qp


def circuit_measure_max_once():
    """A fixture of a circuit that measures wire 0 once."""
    return qp.expval(qp.PauliX(wires=0))


def circuit_measure_max_twice():
    """A fixture of a circuit that measures wire 0 twice."""
    return qp.expval(qp.PauliZ(wires=0)), qp.probs(wires=0)


def circuit_measure_multiple_with_max_twice():
    """A fixture of a circuit that measures wire 0 twice."""
    return (
        qp.expval(qp.PauliZ(wires=0)),
        qp.probs(wires=[0, 1, 2]),
        qp.var(qp.PauliZ(wires=[1]) @ qp.PauliZ([2])),
    )


class TestCircuitGraph:
    """Test conversion of queues to DAGs"""


    @pytest.mark.parametrize(
        "circ, expected",
        [
            (circuit_measure_max_once, 1),
            (circuit_measure_max_twice, 2),
            (circuit_measure_multiple_with_max_twice, 2),
        ],
    )
    def test_max_simultaneous_measurements(self, circ, expected):
        """A test for getting the maximum number of measurements on any wire in
        the circuit graph."""

        dev = qp.device("flagquantum.qubit", wires=3)
        qnode = qp.QNode(circ, dev)
        tape = qp.workflow.construct_tape(qnode)()
        circuit = tape.graph
        assert circuit.max_simultaneous_measurements == expected
