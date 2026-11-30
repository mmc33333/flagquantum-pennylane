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
"""
Test the core resource estimation functionality.
"""


import pennylane as qp


from pennylane.estimator.estimate import (
    _default_adjoint_decomp,
    _default_controlled_decomp,
    _get_resource_decomposition,
    _get_symbolic_resource_decomposition,
    _update_params_from_config,
    apply_default_symbolic_decomp,
    estimate,
)


from pennylane.estimator.ops.qubit.non_parametric_ops import Hadamard, T, X, Z


from pennylane.estimator.ops.qubit.parametric_ops_single_qubit import RX, RY, RZ


class TestEstimateResources:
    """Test that core resource estimation functionality"""


    def test_estimate_qnode(self):
        """Test that a QNode can be estimated."""

        dev = qp.device("flagquantum.qubit", wires=2)

        @qp.qnode(dev)
        def circuit(precision):
            qp.Hadamard(wires=0)
            X()
            RX(precision=precision, wires=0)
            return qp.expval(qp.Z(0))

        resources = estimate(circuit, gate_set={"Hadamard", "X", "RX"})(1e-3)

        assert resources.algo_wires == 2
        assert resources.gate_counts["Hadamard"] == 1
        assert resources.gate_counts["X"] == 1
        assert resources.gate_counts["RX"] == 1
        assert resources.gate_types[RX.resource_rep(precision=1e-3)] == 1
