# Copyright 2018-2023 Xanadu Quantum Technologies Inc.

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
Unit tests for the iterative_qpe function
"""


import pytest


import pennylane as qp


@pytest.mark.capture
class TestCaptureIQPE:
    """Tests the capture of the function as a subroutine in jaxpr."""


    @pytest.mark.catalyst
    @pytest.mark.parametrize("num_iters", (3, 6))
    def test_qjit_integration(self, num_iters):
        """Test that this subroutine can be used with QJIT."""

        @qp.qjit(capture=True, target="mlir", collect_decomp_rules=False)
        @qp.set_shots(10)
        @qp.qnode(qp.device("null.qubit", wires=2))
        def c():
            return qp.sample(qp.iterative_qpe(qp.RX(0.5, 0), 1, num_iters))

        specs = qp.specs(c, level="top")()
        # NOTE: PauliX comes from the aux_wire reset
        expected_operations = {
            "1C(Pow2)": num_iters,
            "Hadamard": 2 * num_iters,
            "MidCircuitMeasure": num_iters,
            "PhaseShift": num_iters * (num_iters - 1) // 2,
            "PauliX": num_iters,
        }
        assert specs.resources.quantum_operations == expected_operations
