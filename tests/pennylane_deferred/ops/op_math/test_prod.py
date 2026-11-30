# Copyright 2018-2022 Xanadu Quantum Technologies Inc.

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
Unit tests for the Prod arithmetic class of qubit operations
"""


import pytest


import pennylane as qp


class TestDecomposition:



    @pytest.mark.catalyst
    @pytest.mark.parametrize(
        "num_control_wires, num_work_wires",
        [(3, 1), (3, 2), (4, 1), (5, 3)],
    )
    @pytest.mark.parametrize("work_wire_type", ["zeroed"])
    def test_controlled_prod_qjit(self, num_control_wires, num_work_wires, work_wire_type):
        """Test that the ``C(Prod)`` decompositions* is QJIT-compatible with JAX-traced wires.

        Decompositions this test targets:
        - _controlled_product_with_work_wires
        - _controlled_product_with_one_work_wire

        Mirrors the pattern used in
        ``tests/ops/op_math/test_controlled_decompositions.py::TestMCXDecomposition::test_mcx_qjit``
        so that the ``TemporaryAND`` ladder inside the ``C(Prod)`` rule is exercised
        under the Catalyst compiler without ``control_values`` being traced (they
        are treated as static so that ``flip_zero_control`` can branch on them).
        """

        from catalyst.device.decomposition import catalyst_decompose

        gate_set = {
            "X": 1,
            "CNOT": 1,
            "TemporaryAND": 4,
            "Adjoint(TemporaryAND)": 1,
            "Cond": 1,
            "HybridAdjoint": 1,
            "ForLoop": 1,
            "GlobalPhase": 1,
            "MultiControlledX": 1000,
        }

        num_base_wires = 3
        control_wires = list(range(num_control_wires))
        base_wires = list(range(num_control_wires, num_control_wires + num_base_wires))
        work_wires = list(
            range(
                num_control_wires + num_base_wires,
                num_control_wires + num_base_wires + num_work_wires,
            )
        )
        total_wires = int(num_control_wires + num_base_wires + num_work_wires)
        cvals = (1, 0, 1, 1, 0, 0, 1)[:num_control_wires]

        @qp.qjit(capture=False, static_argnums=3)
        @catalyst_decompose(capabilities=None, target_gates=gate_set)
        @qp.qnode(qp.device("lightning.qubit", wires=total_wires))
        def circuit(control_wires, base_wires, work_wires, cvals):
            qp.ctrl(
                qp.prod(
                    qp.X(base_wires[0]),
                    qp.X(base_wires[1]),
                    qp.X(base_wires[2]),
                ),
                control=[control_wires[i] for i in range(num_control_wires)],
                control_values=cvals,
                work_wires=[work_wires[i] for i in range(num_work_wires)],
                work_wire_type=work_wire_type,
            )
            return qp.probs()

        result = circuit(control_wires, base_wires, work_wires, cvals)
        assert result is not None
