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
Tests for quantum algorithmic subroutines resource operators.
"""


import pennylane as qp


class TestSelectOnlyQRAM:
    """Test the SelectOnlyQRAM class."""


    def test_select_value_is_optional(self):
        wires = qp.registers({"intermediate_result": 3, "final_result": 3})

        @qp.qnode(qp.device("flagquantum.qubit"))
        def circuit():
            qp.SelectOnlyQRAM(
                ["010", "111", "110", "000", "010", "111", "110", "000"],
                control_wires=wires["intermediate_result"],
                target_wires=wires["final_result"],
                # No select value provided
            )

            return qp.probs(wires=wires["final_result"])

        # should not raise
        qp.estimator.estimate(
            circuit,
            gate_set={"T", "CNOT", "S", "Hadamard", "RZ", "GlobalPhase", "Toffoli", "MidMeasure"},
        )()
