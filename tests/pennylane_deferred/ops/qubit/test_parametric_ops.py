# Copyright 2018-2021 Xanadu Quantum Technologies Inc.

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
Unit tests for the available built-in parametric qubit operations.
"""


from functools import partial, reduce


import numpy as np
import pytest


import pennylane as qp


PARAMETRIZED_OPERATIONS = [
    qp.RX(0.123, wires=0),
    qp.RY(1.434, wires=0),
    qp.RZ(2.774, wires=0),
    qp.PauliRot(0.123, "Y", wires=0),
    qp.IsingXX(0.123, wires=[0, 1]),
    qp.IsingYY(0.123, wires=[0, 1]),
    qp.IsingZZ(0.123, wires=[0, 1]),
    qp.IsingXY(0.123, wires=[0, 1]),
    qp.Rot(0.123, 0.456, 0.789, wires=0),
    qp.PhaseShift(2.133, wires=0),
    qp.PCPhase(1.23, dim=2, wires=[0, 1]),
    qp.ControlledPhaseShift(1.777, wires=[0, 2]),
    qp.CPhase(1.777, wires=[0, 2]),
    qp.CPhaseShift00(1.777, wires=[0, 2]),
    qp.CPhaseShift01(1.777, wires=[0, 2]),
    qp.CPhaseShift10(1.777, wires=[0, 2]),
    qp.MultiRZ(0.112, wires=[1, 2, 3]),
    qp.CRX(0.836, wires=[2, 3]),
    qp.CRY(0.721, wires=[2, 3]),
    qp.CRZ(0.554, wires=[2, 3]),
    qp.U1(0.123, wires=0),
    qp.U2(3.556, 2.134, wires=0),
    qp.U3(2.009, 1.894, 0.7789, wires=0),
    qp.CRot(0.123, 0.456, 0.789, wires=[0, 1]),
    qp.QubitUnitary(np.eye(2) * 1j, wires=0),
    qp.DiagonalQubitUnitary(np.array([1.0, 1.0j]), wires=1),
    qp.ControlledQubitUnitary(np.eye(2) * 1j, wires=[2, 0]),
    qp.SingleExcitation(0.123, wires=[0, 3]),
    qp.SingleExcitationPlus(0.123, wires=[0, 3]),
    qp.SingleExcitationMinus(0.123, wires=[0, 3]),
    qp.DoubleExcitation(0.123, wires=[0, 1, 2, 3]),
    qp.DoubleExcitationPlus(0.123, wires=[0, 1, 2, 3]),
    qp.DoubleExcitationMinus(0.123, wires=[0, 1, 2, 3]),
    qp.PSWAP(0.123, wires=[0, 1]),
    qp.GlobalPhase(0.123),
]


NON_PARAMETRIZED_OPERATIONS = [
    qp.Identity(0),
    qp.S(wires=0),
    qp.SX(wires=0),
    qp.T(wires=0),
    qp.CNOT(wires=[0, 1]),
    qp.CZ(wires=[0, 1]),
    qp.CY(wires=[0, 1]),
    qp.SWAP(wires=[0, 1]),
    qp.ISWAP(wires=[0, 1]),
    qp.SISWAP(wires=[0, 1]),
    qp.SQISW(wires=[0, 1]),
    qp.CSWAP(wires=[0, 1, 2]),
    qp.Toffoli(wires=[0, 1, 2]),
    qp.Hadamard(wires=0),
    qp.PauliX(wires=0),
    qp.PauliZ(wires=0),
    qp.PauliY(wires=0),
    qp.MultiControlledX(wires=[0, 1, 2], control_values=[0, 1]),
    qp.QubitSum(wires=[0, 1, 2]),
]


ALL_OPERATIONS = NON_PARAMETRIZED_OPERATIONS + PARAMETRIZED_OPERATIONS
SPARSE_OPERATIONS = [op for op in ALL_OPERATIONS if op.has_sparse_matrix]


class TestDecompositions:  # pylint: disable=too-many-public-methods


    @pytest.mark.catalyst
    def test_controlled_isingzz_qjit_without_toffoli(self):
        """Test that captured controlled IsingZZ compiles and analyzes without Toffoli (#10357)."""
        gate_set = {qp.CNOT, qp.RZ, qp.GlobalPhase, qp.PauliX}

        @qp.qjit(capture=True, target="mlir")
        @qp.decompose(gate_set=gate_set)
        @qp.qnode(qp.device("null.qubit", wires=5))
        def circuit(angle):
            qp.ctrl(qp.IsingZZ(angle, wires=[2, 3]), control=[4])
            return qp.state()

        operations = qp.analyze(circuit, level="user")(0.6931).resources.quantum_operations
        assert operations["CNOT"] > 0
        assert operations["RZ"] > 0
        assert set(operations).issubset({"CNOT", "RZ", "GlobalPhase", "PauliX"})


    @pytest.mark.catalyst
    @pytest.mark.parametrize("base_type", [qp.PhaseShift, qp.U1])
    @pytest.mark.parametrize("num_controls", [1, 2, 3])
    def test_controlled_phase_shift_single_phase_with_work_wires(self, base_type, num_controls):
        """Tests that a controlled phase shift with one zeroed work wire per control wire
        decomposes into a single PhaseShift on a work wire, computed with a TemporaryAND
        ladder, without allocating work wires."""
        control = list(range(1, 1 + num_controls))
        work_wires = list(range(1 + num_controls, 1 + 2 * num_controls))

        @qp.qjit(enable_aot_compilation=False)
        @qp.decompose(gate_set={"TemporaryAND", "Adjoint(TemporaryAND)", "PhaseShift", "PauliX"})
        @qp.qnode(qp.device("null.qubit", wires=1 + 2 * num_controls))
        def circuit():
            qp.ctrl(
                base_type(0.3, 0), control=control, work_wires=work_wires, work_wire_type="zeroed"
            )
            return qp.state()

        resources = qp.analyze(circuit)().resources.quantum_operations
        expected = {
            "TemporaryAND": num_controls,
            "Adjoint(TemporaryAND)": num_controls,
            "PauliX": 2 * num_controls,
            "PhaseShift": 1,
        }
        assert resources == expected


@pytest.mark.parametrize("cphase_op", [qp.CPhaseShift00, qp.CPhaseShift01, qp.CPhaseShift10])
class TestCPhaseShift:
    """Test the Operator2 interface of the controlled phase shifts."""


    @pytest.mark.catalyst
    @pytest.mark.parametrize("adjoint", [False, True], ids=["forward", "adjoint"])
    @pytest.mark.parametrize("controlled", [False, True], ids=["uncontrolled", "controlled"])
    def test_qjit(self, cphase_op, adjoint, controlled):
        """Test compiled gates and their symbolic forms with traced angles and wires."""

        @qp.qjit(capture=True)
        @qp.qnode(qp.device("lightning.qubit", wires=3))
        def circuit(phi, first_wire, second_wire):
            for wire in range(3):
                qp.Hadamard(wire)
            op = cphase_op(phi, wires=[first_wire, second_wire])
            if adjoint:
                op = qp.adjoint(op)
            if controlled:
                qp.ctrl(op, control=2)
            return qp.state()

        phase_bits = {
            qp.CPhaseShift00: (0, 0),
            qp.CPhaseShift01: (0, 1),
            qp.CPhaseShift10: (1, 0),
        }[cphase_op]
        for phi, first_wire, second_wire in [(0.37, 0, 1), (-0.82, 1, 0)]:
            expected = qp.math.ones((2, 2, 2), dtype=complex)
            indices = [slice(None)] * 3
            indices[first_wire], indices[second_wire] = phase_bits
            if controlled:
                indices[2] = 1
            expected[tuple(indices)] = qp.math.exp((-1 if adjoint else 1) * 1j * phi)
            expected = qp.math.reshape(expected, -1) / qp.math.sqrt(8)

            assert qp.math.allclose(
                circuit(phi, first_wire, second_wire), expected, atol=1e-8, rtol=0
            )


class TestMultiRZ:
    """Test the MultiRZ operation."""


    @pytest.mark.catalyst
    @pytest.mark.parametrize("n", [1, 2, 3, 4])
    def test_MultiRZ_decomposition_qjit_new(self, n):
        """Test that the decomposition with qjit with the new decomposition system
        produces the correct matrix."""
        wires = tuple(range(n))
        theta = 0.8362
        exp_state = np.diag(qp.MultiRZ.compute_matrix(theta, wires)) / 2 ** (n / 2)
        for rule in qp.list_decomps(qp.MultiRZ):

            @partial(qp.qjit, static_argnums=[1])
            @qp.qnode(qp.device("lightning.qubit", wires=n))
            def node(theta, rule):
                _ = [qp.H(w) for w in range(n)]
                rule(theta, wires)
                return qp.state()

            state = node(theta, rule)
            assert np.allclose(state, exp_state)
