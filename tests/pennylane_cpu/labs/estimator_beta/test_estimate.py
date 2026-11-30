# Copyright 2026 Xanadu Quantum Technologies Inc.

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
Test the core resource estimation functionality.
"""


import pennylane as qp
import pennylane.estimator as qre


from pennylane.labs.estimator_beta import Allocate, Deallocate, estimate


class TestEstimateResources:  # pylint: disable=too-many-public-methods
    """Test that core resource estimation functionality"""


    def test_estimate_qnode_labs(self):
        """Test that a QNode can be estimated."""

        dev = qp.device("flagquantum.qubit", wires=2)

        @qp.qnode(dev)
        def circuit(precision):
            qp.Hadamard(wires=0)
            qre.X()
            qre.RX(precision=precision, wires=0)
            return qp.expval(qp.Z(0))

        resources = estimate(circuit, gate_set={"Hadamard", "X", "RX"})(1e-3)

        assert resources.algo_wires == 2
        assert resources.gate_counts["Hadamard"] == 1
        assert resources.gate_counts["X"] == 1
        assert resources.gate_counts["RX"] == 1
        assert resources.gate_types[qre.RX.resource_rep(precision=1e-3)] == 1
