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


import numpy as np
import pytest
from flaky import flaky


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
from pennylane.ftqc.utils import QubitMgr


PARAMETRIC_MCM_XFAIL = pytest.mark.pl2do(
    reason="Parametric mid-circuit measurements have not yet been migrated to Operator2 [sc-130033]."
)


class TestMBQCFormalismConversion:
    """Test the transform convert_to_mbqc_formalism, converting to the MBQC formalism with
    online corrections immediately after each gate"""


    @PARAMETRIC_MCM_XFAIL
    @pytest.mark.parametrize(
        "op",
        [qp.H(2), qp.S(2), qp.RZ(1.23, 2), RotXZX(0, 1.23, 0, 2), RotXZX(0.12, 0.34, 0.56, 2)],
    )
    def test_queue_single_qubit_gate(self, op, seed):
        """Test that the queue_single_qubit_gate function queues state preparation, MCMs
        and byproduct corrections that are equivalent to the input operator"""

        dev = qp.device("lightning.qubit", wires=5, seed=seed)
        q_mgr = QubitMgr(num_qubits=5, start_idx=0)
        wire_map = {2: q_mgr.acquire_qubit()}
        w = op.wires[0]

        ref_tape = qp.tape.QuantumScript(
            [qp.Rot(1.2, 0.34, 0.7, w), op],
            measurements=[qp.expval(qp.X(w)), qp.expval(qp.Y(w)), qp.expval(qp.Z(w))],
        )

        # queue ops with queue_single_qubit_gate
        with qp.queuing.AnnotatedQueue() as q:
            qp.Rot(1.2, 0.34, 0.7, wire_map[w])
            wire_map[w], measurements = queue_single_qubit_gate(
                q_mgr, op=op, in_wire=wire_map[w], diagonalize_mcms=False
            )
            queue_corrections(op, measurements)(wire_map[w])
            qp.expval(qp.X(wire_map[w]))
            qp.expval(qp.Y(wire_map[w]))
            qp.expval(qp.Z(wire_map[w]))

        tape = qp.tape.QuantumScript.from_queue(q, shots=3000)

        # tape contains expected ops
        assert isinstance(tape.operations[1], GraphStatePrep)
        assert isinstance(tape.operations[2], qp.CZ)
        for tape_op in tape.operations[3:]:
            assert isinstance(tape_op, tuple([qp.ops.MidMeasure, qp.ops.Conditional]))

        # tape yields expected results
        with qp.queuing.AnnotatedQueue() as q:
            qp.Rot(1.2, 0.34, 0.7, wire_map[w])
            wire_map[w], measurements = queue_single_qubit_gate(
                q_mgr, op=op, in_wire=wire_map[w], diagonalize_mcms=True
            )
            queue_corrections(op, measurements)(wire_map[w])
            qp.expval(qp.X(wire_map[w]))
            qp.expval(qp.Y(wire_map[w]))
            qp.expval(qp.Z(wire_map[w]))

        diagonalized_tape = qp.tape.QuantumScript.from_queue(q, shots=3000)
        res, res_ref = qp.execute([diagonalized_tape, ref_tape], device=dev, mcm_method="one-shot")
        assert np.allclose(res, res_ref, atol=0.05)


    @PARAMETRIC_MCM_XFAIL
    def test_queue_cnot(self, seed):
        """Test that the queue_cnot function queues state preparation, MCMs and byproduct
        corrections that are equivalent to the input operator"""

        dev = qp.device("lightning.qubit", wires=15, seed=seed)
        q_mgr = QubitMgr(num_qubits=15, start_idx=0)

        op = qp.CNOT([2, 3])
        ctrl = op.wires[0]
        target = op.wires[1]
        wire_map = {w: q_mgr.acquire_qubit() for w in op.wires}

        ref_tape = qp.tape.QuantumScript(
            [qp.Rot(1.2, 0.34, 0.7, ctrl), qp.Rot(0.65, 0.43, 0.21, target), op],
            measurements=[
                qp.expval(qp.X(ctrl)),
                qp.expval(qp.Y(ctrl)),
                qp.expval(qp.Z(ctrl)),
                qp.expval(qp.X(target)),
                qp.expval(qp.Y(target)),
                qp.expval(qp.Z(target)),
            ],
        )

        # queue ops with queue_cnot
        with qp.queuing.AnnotatedQueue() as q:
            qp.Rot(1.2, 0.34, 0.7, wire_map[ctrl])
            qp.Rot(0.65, 0.43, 0.21, wire_map[target])
            wire_map[ctrl], wire_map[target], measurements = queue_cnot(
                q_mgr, wire_map[ctrl], wire_map[target]
            )
            cnot_corrections(measurements)(wire_map[ctrl], wire_map[target])
            qp.expval(qp.X(wire_map[ctrl]))
            qp.expval(qp.Y(wire_map[ctrl]))
            qp.expval(qp.Z(wire_map[ctrl]))
            qp.expval(qp.X(wire_map[target]))
            qp.expval(qp.Y(wire_map[target]))
            qp.expval(qp.Z(wire_map[target]))

        tape = qp.tape.QuantumScript.from_queue(q, shots=2000)

        # tape contains expected ops
        assert isinstance(tape.operations[2], GraphStatePrep)
        assert isinstance(tape.operations[3], qp.CZ)
        assert isinstance(tape.operations[4], qp.CZ)
        for op in tape.operations[5:]:
            assert isinstance(op, tuple([qp.ops.MidMeasure, qp.ops.Conditional]))

        # tape yields expected results
        (diagonalized_tape,), _ = diagonalize_mcms(tape)

        res, res_ref = qp.execute([diagonalized_tape, ref_tape], device=dev, mcm_method="one-shot")
        assert np.allclose(res, res_ref, atol=0.1)


    @flaky(max_runs=5, min_passes=3)
    @PARAMETRIC_MCM_XFAIL
    @pytest.mark.slow
    def test_conversion_of_multi_wire_circuit(self, seed):
        """Test that the transform converts the tape to the expected set of gates
        correctly, and the returned tape continues to produce the expected output"""

        dev = qp.device("lightning.qubit", seed=seed)

        theta = 2.5
        with qp.queuing.AnnotatedQueue() as q:
            RotXZX(theta, 0, theta / 2, 0)
            RotXZX(theta / 2, 0, theta / 4, 1)
            qp.RZ(theta / 3, 0)
            qp.X(0)
            qp.H(1)
            qp.S(1)
            qp.Y(1)
            qp.CNOT([0, 1])

        base_tape = qp.tape.QuantumScript.from_queue(q)
        tape = base_tape.copy(measurements=[qp.sample(wires=[0, 1])])
        reference_tape = base_tape.copy(
            measurements=[
                qp.expval(qp.X(0)),
                qp.expval(qp.X(1)),
                qp.expval(qp.Y(0)),
                qp.expval(qp.Y(1)),
                qp.expval(qp.Z(0)),
                qp.expval(qp.Z(1)),
            ]
        )

        # after transform, only state prep and MCMs are present on the tape
        (transformed_tape,), _ = convert_to_mbqc_formalism(tape)
        expected_gates = (GraphStatePrep, qp.CZ, qp.ops.MidMeasure, qp.X, qp.Y)
        for op in transformed_tape.operations:
            if isinstance(op, qp.ops.Conditional):
                assert isinstance(op.base, (qp.X, qp.Z, qp.ops.MidMeasure))
            else:
                assert isinstance(op, expected_gates)

        # diagonalize final measurements, convert to the mbqc formalism, and execute
        res = []
        for obs in (qp.X, qp.Y, qp.Z):
            ops = base_tape.operations + obs(0).diagonalizing_gates() + obs(1).diagonalizing_gates()
            tape = base_tape.copy(operations=ops, measurements=[qp.sample(wires=[0, 1])], shots=500)
            (diagonalized_tape,), _ = convert_to_mbqc_formalism(tape, diagonalize_mcms=True)

            samples = qp.execute([diagonalized_tape], dev)[0]
            for wire in (0, 1):
                mp = qp.expval(obs(wire))
                res.append(mp.process_samples(samples, wire_order=[0, 1]))

        reference_result = qp.execute([reference_tape], dev)[0]

        # analytic results, to 2 s.f., are (-0.40, 0.95, -0.37, -0.25, 0.82, 6.2e-17)
        # an atol of 0.1 is not ideal for comparing to these results, but it's enough
        # to catch changes that modify the results, and we have to choose here between
        # very slow, or fairly noisy
        assert np.allclose(res, reference_result, atol=0.1)


@pytest.mark.catalyst
def test_ppr_to_mbqc_conversion_to_mlir(seed):
    """Test that we can generate MLIR from the captured circuit and that the generated MLIR
    includes the pass name we are mapping to"""

    pytest.importorskip("catalyst")

    @qp.qjit(target="mlir", capture=True)
    @ppr_to_mbqc
    @qp.qnode(qp.device("lightning.qubit", wires=3, seed=seed), shots=1000)
    def circ():
        qp.H(0)
        qp.S(0)
        qp.T(1)
        qp.CNOT([0, 1])
        return qp.sample()

    assert "ppr-to-mbqc" in circ.mlir


@pytest.mark.catalyst
def test_ppr_to_mbqc_without_qjit_raises_error():
    """Test that trying to apply the transform without QJIT raises an error"""

    pytest.importorskip("catalyst")

    @ppr_to_mbqc
    @qp.qnode(qp.device("lightning.qubit", wires=3), shots=1000)
    def circ():
        qp.H(0)
        qp.S(0)
        qp.T(1)
        qp.CNOT([0, 1])
        return qp.sample()

    with pytest.raises(NotImplementedError, match="has no defined tape transform"):
        circ()
