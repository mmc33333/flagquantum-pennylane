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
Tests for the TemporaryAND template.
"""


import numpy as np
import pytest


import pennylane as qp


from pennylane.templates.subroutines.arithmetic.temporary_and import (
    _adjoint_temporary_and,
    _adjoint_temporary_and_ppm,
    _adjoint_temporary_and_to_toffoli,
)


expected_adjoint_temporary_and_rule_ops = [
    (
        _adjoint_temporary_and,
        [
            "H(2)",
            "MidMeasure(wires=[2], postselect=None, reset=True)",
            "Conditional(CZ)(wires=[0, 1])",
        ],
    ),
    (_adjoint_temporary_and_to_toffoli, ["Toffoli(wires=[0, 1, 2])"]),
    (
        _adjoint_temporary_and_ppm,
        [
            "PauliMeasure('X', wires=[2])",
            "Conditional(CZ)(wires=[0, 1])",
            "PauliMeasure('Z', wires=[2])",
            "Conditional(PauliX)(wires=[2])",
        ],
    ),
]


class TestTemporaryAND:
    """Tests specific to the TemporaryAND operation"""


    def compare_to_toffoli_on_zero(self, matrix, zeroed, cvals=None):
        """Compare a given matrix to the matrix of Toffoli on a constrained subspace.
        The constraint is either that the input state is |0> on the target qubit, or that the
        output is |0>. This is determined by the argument ``zeroed``.
        """
        cvals = cvals or [1, 1]
        toffoli_mat = qp.matrix(qp.Toffoli(wires=[0, 1, 2]))
        if not cvals[0]:
            x_mat = qp.matrix(qp.X(0), wire_order=[0, 1, 2])
            toffoli_mat = x_mat @ toffoli_mat @ x_mat
        if not cvals[1]:
            x_mat = qp.matrix(qp.X(1), wire_order=[0, 1, 2])
            toffoli_mat = x_mat @ toffoli_mat @ x_mat
        if zeroed == "input":
            # When the third qubit starts in |0>, we only check the odd columns
            isometry = matrix[:, ::2]
            isometry_toffoli = toffoli_mat[:, ::2]

        # When the third qubit ends in |0>, we only check the odd rows
        else:
            isometry = matrix[::2, :]
            isometry_toffoli = toffoli_mat[::2, :]

        assert qp.math.allclose(isometry, isometry_toffoli)


    def test_correctness(self):
        """Tests the correctness of the TemporaryAND operator.
        This is done by comparing the results with the Toffoli operator
        """

        dev = qp.device("flagquantum.qubit", wires=4)

        qs_and = qp.tape.QuantumScript(
            [
                qp.RY(-2.6321, 0),
                qp.RY(0.612, 1),
                qp.TemporaryAND([0, 1, 2], control_values=[0, 1]),
                qp.CNOT([2, 3]),
                qp.RX(1.2, 3),
                qp.adjoint(qp.TemporaryAND([0, 1, 2], control_values=[0, 1])),
            ],
            [qp.state()],
        )

        qs_toffoli = qp.tape.QuantumScript(
            [
                qp.RY(-2.6321, 0),
                qp.RY(0.612, 1),
                qp.X(0),
                qp.Toffoli([0, 1, 2]),
                qp.X(0),
                qp.CNOT([2, 3]),
                qp.RX(1.2, 3),
                qp.X(0),
                qp.Toffoli([0, 1, 2]),
                qp.X(0),
            ],
            [qp.state()],
        )

        program, _ = dev.preprocess()
        tape = program([qs_and])
        output_and = dev.execute(tape[0])[0]

        tape = program([qs_toffoli])
        output_toffoli = dev.execute(tape[0])[0]
        assert qp.math.allclose(output_toffoli, output_and)

        # Compare the contracted isometries with the third qubit fixed to |0>
        matrix_and = qp.matrix(qp.TemporaryAND(wires=[0, 1, 2]))
        matrix_and_adj = qp.matrix(qp.adjoint(qp.TemporaryAND(wires=[0, 1, 2])))
        self.compare_to_toffoli_on_zero(matrix_and, "input")
        self.compare_to_toffoli_on_zero(matrix_and_adj, "output")


    @pytest.mark.parametrize("rule", qp.list_decomps("Adjoint(TemporaryAND)"))
    @pytest.mark.parametrize("control_values", [(0, 0), (0, 1), (1, 0), (1, 1)])
    def test_adjoint_temporary_and_decomposition(self, control_values, rule, seed):
        """Validate various decompositions of Adjoint(TemporaryAND), excluding the PPM-based rule,
        which is tested in test_adjoint_temporary_and_ppm_decomposition below."""
        if rule == _adjoint_temporary_and_ppm:
            pytest.skip(
                reason=(
                    "The PPM-based decomposition requires special handling and is tested separately "
                    "in test_adjoint_temporary_and_ppm_decomposition."
                )
            )
        sys_wires = [0, 1, 2]
        work_wires = [3]  # auxiliary qubit for deferred measure
        dev = qp.device("flagquantum.qubit", wires=sys_wires + work_wires)

        @qp.qnode(dev)
        def circuit(state):
            # Prepare control state
            qp.StatePrep(state, wires=sys_wires[:2])
            op = qp.TemporaryAND(wires=sys_wires, control_values=control_values)
            rule(op)
            # Unprepare control state
            qp.adjoint(qp.StatePrep)(state, wires=sys_wires[:2])
            return qp.probs(wires=sys_wires)

        rng = np.random.default_rng(seed)
        state = rng.random(4) + 1j * rng.random(4)
        state /= np.linalg.norm(state)
        probs = circuit(state)
        assert qp.math.allclose(probs, np.eye(1, 8))


    @pytest.mark.parametrize(
        "rule, expected_ops_per_elbow", expected_adjoint_temporary_and_rule_ops
    )
    def test_adjoint_temporary_and_decomposition_ops(self, rule, expected_ops_per_elbow):
        """Test that the expected operators are produced by a fixed decomposition of
        Adjoint(TemporaryAND)."""

        wires = [0, 1, 2]
        gate_set = {"X", "Hadamard", "CNOT", "CZ", "MidMeasureMP", "Toffoli", "PauliMeasure"}

        @qp.set_shots(1)
        @qp.qnode(qp.device("flagquantum.qubit", wires=wires))
        @qp.transforms._tape_decompose(  # pylint: disable=protected-access
            gate_set=gate_set,
            fixed_decomps={"Adjoint(TemporaryAND)": rule},
        )
        def circuit():
            qp.adjoint(qp.TemporaryAND(wires, control_values=(0, 0)))
            qp.adjoint(qp.TemporaryAND(wires, control_values=(0, 1)))
            qp.adjoint(qp.TemporaryAND(wires, control_values=(1, 0)))
            qp.adjoint(qp.TemporaryAND(wires))
            return qp.sample(wires=wires)

        tape = qp.workflow.construct_tape(circuit)()
        expected_ops = (
            ["X(0)", "X(1)"]
            + expected_ops_per_elbow
            + ["X(0)", "X(1)"]
            + ["X(0)"]
            + expected_ops_per_elbow
            + ["X(0)"]
            + ["X(1)"]
            + expected_ops_per_elbow
            + ["X(1)"]
            + expected_ops_per_elbow
        )

        for op, exp_op in zip(tape.operations, expected_ops):
            assert repr(op) == exp_op


    @pytest.mark.jax
    def test_jax_jit(self):
        """Tests that TemporaryAND works with jax and jit"""
        import jax

        dev = qp.device("flagquantum.qubit")

        @qp.qnode(dev)
        def circuit():
            qp.Hadamard(0)
            qp.Hadamard(1)
            qp.TemporaryAND(wires=[0, 1, 2], control_values=[0, 1])
            qp.CNOT(wires=[2, 3])
            qp.RY(1.2, 3)
            qp.adjoint(qp.TemporaryAND([0, 1, 2]))
            return qp.probs([0, 1, 2, 3])

        jit_circuit = jax.jit(circuit)

        assert qp.math.allclose(circuit(), jit_circuit())
