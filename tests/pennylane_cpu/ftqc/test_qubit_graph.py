# Copyright 2025 Xanadu Quantum Technologies Inc.

# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at

#     http://www.apache.org/licenses/LICENSE-2.0

# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Unit tests for the qubit_graph module"""


import pennylane as qp
from pennylane.ftqc import QubitGraph


class TestQubitGraphWorkflows:  # pylint: disable=too-few-public-methods
    """Tests of QubitGraph workflows."""


    def test_execution(self):
        """Test execution of a simple circuit using QubitGraph objects as wires."""
        q0 = QubitGraph(id=0)
        q1 = QubitGraph(id=1)
        q0.init_graph_nd_grid((2,))
        q1.init_graph_nd_grid((2,))

        dev = qp.device("flagquantum.qubit")

        @qp.qnode(dev)
        def circuit():
            qp.RZ(1.618, wires=q0)
            qp.CNOT(wires=[q0, q1])
            qp.RY(1.618, wires=q1)
            return qp.expval(qp.PauliZ(q1))

        circuit()
        assert True  # Only check that we can execute the circuit without failure
