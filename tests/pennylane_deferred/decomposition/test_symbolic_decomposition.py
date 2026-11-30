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

"""Tests the decomposition rules defined for symbolic operations other than controlled."""


import pytest


import pennylane as qp


from pennylane.ops.op_math.controlled2 import flip_zero_control as flip_zero_control2


from pennylane_cpu.support.operator2_utils import (
    DynOp,
    DynOpWithMatrix,
    NonParametricOp,
    OneWireDynOp,
)


@pytest.mark.unit
class TestControlledDecomposition:
    """Tests applying control on the decomposition of the base operator."""


    @pytest.mark.catalyst
    def test_flip_zero_control_qjit(self):
        """Tests flip_zero_control with qjit."""

        @qp.register_resources({qp.CNOT: 3, qp.H: 2})
        def _custom_controlled_rule(base, control_wires, **_):
            qp.CNOT(control_wires[:2])
            qp.H(control_wires[2])
            qp.CNOT([control_wires[-1], base.wires[0]])
            qp.H(control_wires[2])
            qp.CNOT(control_wires[:2])

        custom_rule = flip_zero_control2(_custom_controlled_rule, "custom_rule")
        op = NonParametricOp(wires=[0])

        @qp.qjit
        @qp.qnode(qp.device("null.qubit", wires=4))
        def circuit(cvals):
            custom_rule(
                base=op,
                control_wires=[1, 2, 3],
                control_values=cvals,
                work_wires=[],
                work_wire_type="borrowed",
            )
            return qp.probs()

        specs = qp.specs(circuit, level="device")([1, 1, 0])
        assert specs.resources.quantum_operations == {"CNOT": 3, "Hadamard": 2, "PauliX": 2}
