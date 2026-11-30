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
"""Tests for the MultiX template."""


import numpy as np
import pytest


import pennylane as qp


class TestDecomposition:
    """Tests for registered and operator-level decompositions."""


    @pytest.mark.parametrize(
        ("control_values", "gate_set", "expected"),
        [
            # single control on |1>: one CNOT per set bit (PauliX covers the abstract control-value
            # branch of the general rule but is not emitted for a concrete control on |1>)
            ([1], {"CNOT", "PauliX"}, {"CNOT": 2}),
            # single control on |0>: one CNOT per set bit, plus a PauliX flip of the control wire
            # before and after.
            ([0], {"CNOT", "PauliX"}, {"CNOT": 2, "PauliX": 2}),
        ],
    )
    def test_controlled_decomposition_gate_set(self, control_values, gate_set, expected):
        """A single-control C(MultiX) fans out to one controlled-X per set bit (a CNOT for a
        control on |1>), lowering to the requested gate set."""

        @qp.transforms._tape_decompose(gate_set=gate_set)  # pylint: disable=protected-access
        @qp.qnode(qp.device("null.qubit", wires=4))
        def circuit():
            qp.ctrl(
                qp.MultiX([1, 0, 1], wires=[1, 2, 3]),
                control=0,
                control_values=control_values,
            )
            return qp.state()

        tape = qp.workflow.construct_tape(circuit)()
        resources = qp.resource.resources_from_tape(tape).quantum_operations
        assert resources == expected


    def test_controlled_multi_control_ladder_uses_fewer_non_clifford_gates(self):
        """With a work wire available, a multi-control C(MultiX) loads the multi-control
        structure once (as a TemporaryAND ladder) and fans it out to the targets with CNOTs,
        instead of repeating a MultiControlledX once per target bit."""
        bitstring = [1, 0, 1, 1]
        control = [0, 1, 2, 3]
        targets = [4, 5, 6, 7]

        @qp.transforms._tape_decompose(  # pylint: disable=protected-access
            # PauliX is required for solvability (flip_zero_control's declared resources), even
            # though this concrete, all-1-control circuit never emits one.
            gate_set={"TemporaryAND", "Adjoint(TemporaryAND)", "CNOT", "PauliX"},
            num_work_wires=len(control) - 1,
        )
        @qp.qnode(qp.device("null.qubit", wires=11))
        def circuit():
            qp.ctrl(qp.MultiX(bitstring, wires=targets), control=control)
            return qp.state()

        tape = qp.workflow.construct_tape(circuit)()
        resources = qp.resource.resources_from_tape(tape).quantum_operations
        num_controls = len(control)
        num_set_bits = sum(bitstring)
        # One CNOT per set target bit fanned out from the ladder's single work wire, instead of
        # one MultiControlledX (which itself needs O(num_controls) gates) per set target bit.
        assert resources == {
            "Allocate": 1,
            "Deallocate": 1,
            "TemporaryAND": num_controls - 1,
            "Adjoint(TemporaryAND)": num_controls - 1,
            "CNOT": num_set_bits,
        }


class TestExecution:
    """Tests execution on PennyLane devices and compilation interfaces."""


    @pytest.mark.catalyst
    def test_qjit_circuit(self):
        """Tests that a circuit containing MultiX compiles and runs correctly under qjit."""
        pytest.importorskip("catalyst")

        wires = (0, 1, 2)
        bitstring = np.array([True, False, True])

        @qp.qjit
        @qp.qnode(qp.device("lightning.qubit", wires=len(wires)))
        def circuit(bits):
            qp.MultiX(bits, wires=wires)
            return qp.state()

        expected_state = np.zeros(2 ** len(wires), dtype=complex)
        expected_state[5] = 1

        assert np.allclose(circuit(bitstring), expected_state)
