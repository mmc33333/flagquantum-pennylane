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
"""Tests for LeftClassicalComparator."""


import numpy as np
import pytest


import pennylane as qp


class TestLeftClassicalComparator:
    """Test LeftClassicalComparator template."""


    @pytest.mark.catalyst
    @pytest.mark.parametrize(
        "qjit",
        [
            True,
            False,
        ],
    )
    @pytest.mark.parametrize("comparator", ["<", "<=", ">", ">="])
    @pytest.mark.parametrize(
        ("x_wires", "value", "target_wire", "work_wires", "x"),
        [
            ([0, 3, 6, 9], 1, 11, [2, 5, 8], 1),
            ([0, 3, 6, 9], 1, 11, [2, 5, 8], 2),
            ([0, 3, 6, 9], 2, 11, [2, 5, 8], 1),
            ([0, 3, 6], 5, 11, [2, 5], 2),
        ],
    )
    def test_operation_result(self, x_wires, value, target_wire, work_wires, x, comparator, qjit):
        """Test that the LeftClassicalComparator template produces the correct output."""

        @qp.qnode(qp.device("lightning.qubit", wires=range(13)), shots=1)
        def circuit(x_wires, value):
            qp.BasisState(qp.math.int_to_binary(x, len(x_wires)), wires=x_wires)
            qp.LeftClassicalComparator(x_wires, value, target_wire, work_wires, comparator)
            qp.CNOT([11, 12])
            qp.adjoint(
                qp.LeftClassicalComparator(x_wires, value, target_wire, work_wires, comparator)
            )
            qp.BasisState(qp.math.int_to_binary(x, len(x_wires)), wires=x_wires)
            return (
                qp.sample(wires=[12]),
                qp.sample(wires=work_wires),
                qp.sample(wires=x_wires),
            )

        if qjit:
            circuit = qp.qjit(circuit)
        output = circuit(x_wires, value)
        expected = {"<": x < value, "<=": x <= value, ">": x > value, ">=": x >= value}[comparator]
        assert bool(output[0]) == expected
        assert np.isclose(sum(*output[1]), 0)  # work wires are clean
        assert np.isclose(sum(*output[2]), 0)  # x_wires are not modified


    @pytest.mark.parametrize("comparator", ["<", "<=", ">", ">="])
    @pytest.mark.parametrize("n", [2, 3, 4])
    def test_max_bound_all_inputs(self, comparator, n):
        """Test that the comparator is correct for the largest allowed bound ``value = 2 ** n - 1``."""

        x_wires = list(range(n))
        target_wire = n
        work_wires = list(range(n + 1, n + 1 + max(1, n - 1)))
        total = n + 1 + max(1, n - 1)
        value = 2**n - 1

        dev = qp.device("lightning.qubit", wires=total)

        @qp.qnode(dev)
        def circuit(x):
            qp.BasisState(qp.math.int_to_binary(x, len(x_wires)), wires=x_wires)
            qp.LeftClassicalComparator(x_wires, value, target_wire, work_wires, comparator)
            return qp.probs(wires=[target_wire])

        expected_fn = {
            "<": lambda x: x < value,
            "<=": lambda x: x <= value,
            ">": lambda x: x > value,
            ">=": lambda x: x >= value,
        }[comparator]

        for x in range(2**n):
            probs = np.asarray(circuit(x))
            got = np.isclose(probs[1], 1.0)
            assert got == expected_fn(x), (
                f"comparator={comparator} value={value} x={x}: got {got}, "
                f"expected {bool(expected_fn(x))}"
            )


@pytest.mark.catalyst
@pytest.mark.parametrize("comparator", ["<", "<=", ">", ">="])
def test_capture_dynamic_threshold(comparator):
    """A captured circuit returns the correct comparison result as the runtime threshold changes."""
    target = qp.gate_sets.CLIFFORD_T_PLUS_RZ

    @qp.qjit(capture=True)
    @qp.decompose(gate_set=target)
    @qp.qnode(qp.device("lightning.qubit", wires=4))
    def circuit(threshold):
        qp.X(1)  # x = 1
        qp.LeftClassicalComparator([0, 1], threshold, 2, [3], comparator)
        return qp.probs(wires=[2])

    max_value = 4 if comparator in ["<", ">="] else 3
    for threshold in range(max_value + 1):
        expected_bit = {
            "<": 1 < threshold,
            "<=": 1 <= threshold,
            ">": 1 > threshold,
            ">=": 1 >= threshold,
        }[comparator]
        expected = np.zeros(2)
        expected[int(expected_bit)] = 1
        assert qp.math.allclose(circuit(threshold), expected, atol=1e-8)
