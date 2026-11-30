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
"""Tests for LeftQuantumComparator."""


import pytest


import pennylane as qp


class TestLeftQuantumComparator:
    """Test LeftQuantumComparator template."""


    @pytest.mark.catalyst
    @pytest.mark.parametrize("comparator", ["<", "<=", ">", ">="])
    @pytest.mark.parametrize(
        ("x_wires", "y_wires", "target_wire", "work_wires", "x", "y"),
        [
            ([0, 3, 6, 9], [1, 4, 7, 10], 11, [2, 5, 8], 1, 1),
            ([0, 3, 6, 9], [1, 4, 7, 10], 11, [2, 5, 8], 2, 1),
            ([0, 3, 6, 9], [1, 4, 7, 10], 11, [2, 5, 8], 1, 2),
            ([0, 3, 6], [1, 4, 7], 11, [2, 5], 2, 5),
        ],
    )
    def test_operation_result(self, comparator, x_wires, y_wires, target_wire, work_wires, x, y):
        """Test that the LeftQuantumComparator template produces the correct output."""

        @qp.qjit
        @qp.qnode(qp.device("lightning.qubit", wires=range(13)), shots=1)
        def circuit():
            qp.BasisState(qp.math.int_to_binary(x, len(x_wires)), wires=x_wires)
            qp.BasisState(qp.math.int_to_binary(y, len(y_wires)), wires=y_wires)
            qp.LeftQuantumComparator(x_wires, y_wires, target_wire, work_wires, comparator)
            qp.CNOT([11, 12])
            qp.adjoint(
                qp.LeftQuantumComparator(x_wires, y_wires, target_wire, work_wires, comparator)
            )
            return qp.sample(wires=[12])

        expected = {"<": x < y, "<=": x <= y, ">": x > y, ">=": x >= y}[comparator]
        assert bool(circuit()) == expected
