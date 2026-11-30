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

"""Tests the ``decompose`` transform with the new experimental graph-based decomposition system."""


import numpy as np
import pytest


import pennylane as qp
from pennylane.core.operator import Operation
from pennylane.decomposition.decomposition_rule import null_decomp


from pennylane.ops.mid_measure import MidMeasure
from pennylane.ops.mid_measure.pauli_measure import PauliMeasure
from pennylane.ops.op_math.condition import Conditional
from pennylane.transforms.decompose import (
    _decompose_setup_inputs,
    _resolve_gate_set,
    _tape_decompose,
)
from pennylane.typing import Float, Wire


class CustomOp1(Operation):
    resource_keys = set()

    @property
    def resource_params(self) -> dict:
        return {}


class TestDecomposeGraphEnabled:
    """Tests the graph-based decompose transform."""


    @pytest.mark.parametrize("m_type", ["mcm", "ppm"])
    def test_decompose_with_mid_measures(self, m_type):
        """Tests that circuits and decomposition rules containing MCMs and PPMs are supported."""

        measure_obj_class = MidMeasure if m_type == "mcm" else PauliMeasure
        # ``MidMeasure`` and ``PauliMeasure`` are ``Operator2``s with compilable arguments, so
        # neither can be abstractified from its bare type; abstract instances are used as the
        # resource keys.
        measure_resource = (
            MidMeasure(wires=Wire[1]) if m_type == "mcm" else PauliMeasure("XY", wires=Wire[2])
        )

        @qp.register_resources({qp.H: 2, measure_resource: 1})
        def _custom_decomp(wires, **_):
            qp.H(wires[0])
            m0 = (
                qp.measure(wires[0])
                if m_type == "mcm"
                else qp.pauli_measure("XY", wires=[wires[0], wires[1]])
            )
            qp.cond(m0, qp.H)(wires[1])

        @qp.register_resources({qp.H: 3, qp.X: 2, qp.CNOT: 1})
        def _expensive_decomp(wires, **_):
            raise NotImplementedError

        @_tape_decompose(
            gate_set={qp.RX, qp.RY, qp.RZ, qp.CNOT, "measure", "ppm"},
            fixed_decomps={qp.GlobalPhase: null_decomp},
            alt_decomps={CustomOp1: [_custom_decomp, _expensive_decomp]},
        )
        @qp.qnode(qp.device("flagquantum.qubit"))
        def circuit():
            CustomOp1(wires=[0, 1])
            m0 = qp.measure(0) if m_type == "mcm" else qp.pauli_measure("XZ", wires=[0, 1])
            qp.cond(m0, qp.X)(0)
            return qp.probs()

        decomposed_tape = qp.workflow.construct_tape(circuit, level="user")()
        assert len(decomposed_tape.operations) == 7

        def equivalent_circuit():
            qp.RZ(np.pi, wires=0)
            qp.RY(np.pi / 2, wires=0)
            m0 = qp.measure(0) if m_type == "mcm" else qp.pauli_measure("XZ", wires=[0, 1])
            qp.cond(m0, qp.RZ)(np.pi, wires=1)
            qp.cond(m0, qp.RY)(np.pi / 2, wires=1)
            m1 = qp.measure(0) if m_type == "mcm" else qp.pauli_measure("XY", wires=[0, 1])
            qp.cond(m1, qp.RX)(np.pi, wires=0)

        with qp.queuing.AnnotatedQueue() as q:
            equivalent_circuit()

        qp.assert_equal(decomposed_tape.operations[0], q.queue[0])
        qp.assert_equal(decomposed_tape.operations[1], q.queue[1])
        assert isinstance(decomposed_tape.operations[3], Conditional)
        assert isinstance(decomposed_tape.operations[4], Conditional)
        assert isinstance(decomposed_tape.operations[6], Conditional)
        qp.assert_equal(decomposed_tape.operations[3].base, q.queue[3].base)
        qp.assert_equal(decomposed_tape.operations[4].base, q.queue[4].base)
        qp.assert_equal(decomposed_tape.operations[6].base, q.queue[6].base)
        assert isinstance(decomposed_tape.operations[2], measure_obj_class)
        assert isinstance(decomposed_tape.operations[5], measure_obj_class)
