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

"""Unit tests for the decomposition transforms in the FTQC module"""


from functools import partial


import networkx as nx
import numpy as np
import pytest


import pennylane as qp


from pennylane.ftqc import (
    GraphStatePrep,
    RotXZX,
    cond_measure,
    convert_to_mbqc_formalism,
    convert_to_mbqc_gateset,
    diagonalize_mcms,
    measure_arbitrary_basis,
    measure_x,
)
from pennylane.ftqc.decomposition import (
    _rot_to_xzx,
    cnot_corrections,
    cnot_measurements,
    ppr_to_mbqc,
    queue_cnot,
    queue_corrections,
    queue_measurements,
    queue_single_qubit_gate,
)


PARAMETRIC_MCM_XFAIL = pytest.mark.pl2do(
    reason="Parametric mid-circuit measurements have not yet been migrated to Operator2 [sc-130033]."
)


class TestGateSetDecomposition:
    """Test decomposition to the MBQC gate-set"""


    def test_qnode_integration(self):
        """Test that a QNode containing Rot and other unsupported gates is decomposed as
        expected by the convert_to_mbqc_gateset"""

        @qp.qnode(qp.device("flagquantum.qubit"))
        def circuit():
            qp.RY(1.23, 0)  # RotXZX
            qp.RX(0.456, 1)  # RotXZX
            qp.Rot(np.pi / 3, -0.5, np.pi / 5, 2)  # RotXZX
            qp.CZ([0, 1])  # H(1), CNOT, H(1)
            qp.CY([1, 2])  # RotXZX(2), CNOT, RotXZX(2), CNOT, S(1)
            return qp.state()

        decomposed_circuit = convert_to_mbqc_gateset(circuit)

        tape = qp.workflow.construct_tape(decomposed_circuit)()
        expected_ops = (
            [RotXZX] * 3 + [qp.H, qp.CNOT, qp.H] + [RotXZX, qp.CNOT, RotXZX, qp.CNOT, qp.S]
        )

        for op, expected_type in zip(tape.operations, expected_ops):
            assert isinstance(op, expected_type)

        assert np.allclose(circuit(), decomposed_circuit())


    @PARAMETRIC_MCM_XFAIL
    def test_explicit_mbqc_implementation_matches(self):
        """Test that the explicit MBQC implementation of the RotXZX gate that
        a Rot gate decomposes to produces the expected analytic result"""

        dev = qp.device("flagquantum.qubit")

        state = np.random.random(2) + 1j * np.random.random(2)
        state = state / np.linalg.norm(state)

        @qp.qnode(dev)
        def rot_ref(angles):
            """Reference circuit for applying some state preparation and then
            performing a rotation, expressed using the PL Rot gate (ZYZ)"""
            qp.StatePrep(state, wires=0)
            qp.Rot(*angles, wires=0)
            return qp.expval(qp.X(0)), qp.expval(qp.Y(0)), qp.expval(qp.Z(0))

        @diagonalize_mcms
        @qp.qnode(dev, mcm_method="tree-traversal")
        def rot_mbqc(rot_xzx_gate):
            """This circuit accepts a RotXZX gate, and creates a circuit equivalent
            to performing state preparation and then applying the rotation gate,
            with the rotation expressed in the MBQC formalism"""
            # prep input node
            qp.StatePrep(state, wires=[0])

            # prep graph state
            GraphStatePrep(nx.grid_graph((4,)), wires=[1, 2, 3, 4])

            # entangle input and graph state
            qp.CZ([0, 1])

            # MBQC Z rotation: X, X, +/- angle, X
            angles = rot_xzx_gate.data
            m1 = measure_x(0)
            m2 = cond_measure(
                m1,
                partial(measure_arbitrary_basis, angle=angles[0]),
                partial(measure_arbitrary_basis, angle=-angles[0]),
            )(plane="XY", wires=1)
            m3 = cond_measure(
                m2,
                partial(measure_arbitrary_basis, angle=angles[1]),
                partial(measure_arbitrary_basis, angle=-angles[1]),
            )(plane="XY", wires=2)
            m4 = cond_measure(
                (m1 + m3) % 2,
                partial(measure_arbitrary_basis, angle=angles[2]),
                partial(measure_arbitrary_basis, angle=-angles[2]),
            )(plane="XY", wires=3)

            # corrections based on measurement outcomes
            qp.cond((m1 + m3) % 2, qp.Z)(4)
            qp.cond((m2 + m4) % 2, qp.X)(4)

            return qp.expval(qp.X(4)), qp.expval(qp.Y(4)), qp.expval(qp.Z(4))

        angles = 1.39, -0.123, np.pi / 7

        # convert Rot to XZX using the decomposition rule
        with qp.queuing.AnnotatedQueue() as q:
            _rot_to_xzx(*angles, wires=0)
        xzx_op = q.queue[0]

        assert np.allclose(rot_ref(angles), rot_mbqc(xzx_op))
