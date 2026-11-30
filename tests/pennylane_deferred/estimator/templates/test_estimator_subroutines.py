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


import numpy as np
import pytest


import pennylane as qp
import pennylane.estimator as qre
from pennylane.estimator import GateCount, resource_rep


from pennylane.templates import HybridQRAM, SelectOnlyQRAM


class TestSelectOnlyQRAM:
    """Test the SelectOnlyQRAM class."""


    @pytest.mark.parametrize(
        (
            "data",
            "num_wires",
            "select_value",
            "num_select_wires",
            "num_control_wires",
            "expected",
        ),
        (
            (
                np.array(
                    [[1], [0], [1], [0], [1], [0], [1], [0], [1], [0], [1], [0], [1], [0], [1], [0]]
                ),
                7,
                0,
                2,
                2,
                [
                    GateCount(resource_rep(qre.X), 24),
                    GateCount(
                        qre.Controlled.resource_rep(
                            resource_rep(qre.X), num_ctrl_wires=4, num_zero_ctrl=0
                        ),
                        2,
                    ),
                    GateCount(resource_rep(qre.BasisState, {"num_wires": 2}), 1),
                ],
            ),
        ),
    )
    def test_resources(
        self,
        data,
        num_wires,
        select_value,
        num_select_wires,
        num_control_wires,
        expected,
    ):
        """Test that the resources are correct."""
        assert (
            qre.SelectOnlyQRAM.resource_decomp(
                data,
                num_wires,
                num_select_wires,
                num_control_wires,
                select_value,
            )
            == expected
        )

        dev = qp.device("lightning.qubit")

        # pylint: disable-next=protected-access
        @qp.transforms._tape_decompose(gate_set={qp.X, qp.MultiControlledX, qp.BasisState})
        @qp.qnode(dev)
        def circuit():
            SelectOnlyQRAM(
                bitstrings=data,
                control_wires=range(num_control_wires),
                target_wires=range(num_control_wires, num_control_wires + data.shape[1]),
                select_wires=range(
                    num_control_wires + data.shape[1],
                    num_control_wires + data.shape[1] + num_select_wires,
                ),
                select_value=select_value,
            )

        tape = qp.workflow.construct_tape(circuit)()
        resources = qp.resource.resources_from_tape(tape)

        for ty, count in resources.quantum_operations.items():
            found = False
            i = 0
            while not found and i < len(expected):
                if (
                    expected[i].gate.op_type.__name__ == ty.replace("Pauli", "")
                    or ty == "MultiControlledX"
                    and "Controlled" == expected[i].gate.op_type.__name__
                ):
                    assert expected[i].count == count
                    found = True
                i += 1
            assert found
