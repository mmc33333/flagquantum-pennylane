# Copyright 2018-2020 Xanadu Quantum Technologies Inc.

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
Unit tests for Operators inheriting from ControlledOp.
"""


import numpy as np
import pytest


from scipy.stats import unitary_group


import pennylane as qp
from pennylane.ops.op_math.controlled_ops import _toffoli_elbow


from pennylane.wires import Wires


X = np.array([[0, 1], [1, 0]])
X_broadcasted = np.array([X] * 3)


class TestControlledQubitUnitary:  # pylint: disable=too-many-public-methods
    """Tests specific to the ControlledQubitUnitary operation"""


    @pytest.mark.parametrize("target_wire", list(range(3)))
    def test_toffoli(self, target_wire):
        """Test if ControlledQubitUnitary acts like a Toffoli gate when the input unitary is a
        single-qubit X. This test allows the target wire to be any of the three wires."""
        control_wires = list(range(3))
        del control_wires[target_wire]

        # pick some random unitaries (with a fixed seed) to make the circuit less trivial
        U1 = unitary_group.rvs(8, random_state=1)
        U2 = unitary_group.rvs(8, random_state=2)

        dev = qp.device("flagquantum.qubit", wires=3)

        @qp.qnode(dev)
        def f1():
            qp.QubitUnitary(U1, wires=range(3))
            qp.ControlledQubitUnitary(X, wires=control_wires + [target_wire])
            qp.QubitUnitary(U2, wires=range(3))
            return qp.state()

        @qp.qnode(dev)
        def f2():
            qp.QubitUnitary(U1, wires=range(3))
            qp.Toffoli(wires=control_wires + [target_wire])
            qp.QubitUnitary(U2, wires=range(3))
            return qp.state()

        state_1 = f1()
        state_2 = f2()

        assert np.allclose(state_1, state_2)


    def test_toffoli_elbow_decomposition(self):
        """Test that the decomposed Toffoli gate using TemporaryAnd operators works properly."""

        wires = qp.wires.Wires([0, 1, 2])

        def arbitrary_input(wires):
            for ind, wire in enumerate(wires):
                qp.RX(ind + 0.3, wire)

        dev = qp.device("flagquantum.qubit", wires=5)

        with qp.tape.QuantumTape() as tape:
            arbitrary_input(wires=wires)
            qp.Toffoli(
                wires=wires,
            )

            _toffoli_elbow(
                wires=wires,
            )

            qp.adjoint(arbitrary_input)(wires=wires)

        qs = qp.tape.QuantumScript(tape.operations, [qp.probs(wires=wires)])

        assert len(qs.wires) == 4  # one work wire has been allocated

        program, _ = dev.preprocess()
        tape = program([qs])
        output = dev.execute(tape[0])[0]

        assert np.isclose(output[0], 1.0)


    @pytest.mark.parametrize("target_wire", range(3))
    def test_toffoli_broadcasted(self, target_wire):
        """Test if ControlledQubitUnitary acts like a Toffoli gate when the input unitary is a
        broadcasted single-qubit X. Allows the target wire to be any of the three wires."""
        control_wires = list(range(3))
        del control_wires[target_wire]

        # pick some random unitaries (with a fixed seed) to make the circuit less trivial
        U1 = unitary_group.rvs(8, random_state=1)
        U2 = unitary_group.rvs(8, random_state=2)

        dev = qp.device("flagquantum.qubit", wires=3)

        @qp.qnode(dev)
        def f1():
            qp.QubitUnitary(U1, wires=range(3))
            qp.ControlledQubitUnitary(X_broadcasted, wires=control_wires + [target_wire])
            qp.QubitUnitary(U2, wires=range(3))
            return qp.state()

        @qp.qnode(dev)
        def f2():
            qp.QubitUnitary(U1, wires=range(3))
            qp.Toffoli(wires=control_wires + [target_wire])
            qp.QubitUnitary(U2, wires=range(3))
            return qp.state()

        state_1 = f1()
        state_2 = f2()

        assert np.shape(state_1) == (3, 8)
        assert np.allclose(state_1, state_1[0])  # Check that all broadcasted results are equal
        assert np.allclose(state_1, state_2)


    def test_arbitrary_multiqubit(self):
        """Test if ControlledQubitUnitary applies correctly for a 2-qubit unitary with 2-qubit
        control, where the control and target wires are not ordered."""
        control_wires = [1, 3]
        target_wires = [2, 0]

        # pick some random unitaries (with a fixed seed) to make the circuit less trivial
        U1 = unitary_group.rvs(16, random_state=1)
        U2 = unitary_group.rvs(16, random_state=2)

        # the two-qubit unitary
        U = unitary_group.rvs(4, random_state=3)

        # the 4-qubit representation of the unitary if the control wires were [0, 1] and the target
        # wires were [2, 3]
        U_matrix = np.eye(16, dtype=np.complex128)
        U_matrix[12:16, 12:16] = U

        # We now need to swap wires so that the control wires are [1, 3] and the target wires are
        # [2, 0]
        swap = qp.SWAP.compute_matrix()

        # initial wire permutation: 0123
        # target wire permutation: 1302
        swap1 = np.kron(swap, np.eye(4))  # -> 1023
        swap2 = np.kron(np.eye(4), swap)  # -> 1032
        swap3 = np.kron(np.kron(np.eye(2), swap), np.eye(2))  # -> 1302
        swap4 = np.kron(np.eye(4), swap)  # -> 1320

        all_swap = swap4 @ swap3 @ swap2 @ swap1
        U_matrix = all_swap.T @ U_matrix @ all_swap

        dev = qp.device("flagquantum.qubit", wires=4)

        @qp.qnode(dev)
        def f1():
            qp.QubitUnitary(U1, wires=range(4))
            qp.ControlledQubitUnitary(U, wires=control_wires + target_wires)
            qp.QubitUnitary(U2, wires=range(4))
            return qp.state()

        @qp.qnode(dev)
        def f2():
            qp.QubitUnitary(U1, wires=range(4))
            qp.QubitUnitary(U_matrix, wires=range(4))
            qp.QubitUnitary(U2, wires=range(4))
            return qp.state()

        state_1 = f1()
        state_2 = f2()

        assert np.allclose(state_1, state_2)


    @pytest.mark.parametrize(
        "control_wires,wires,control_values",
        [
            ([0], 1, [0]),
            ([0, 1], 2, [0, 0]),
            ([0, 1], 2, [1, 0]),
            ([0, 1], 2, [1, 1]),
            ([1, 0], 2, [0, 1]),
            ([0, 1], [2, 3], [1, 1]),
            ([0, 2], [3, 1], [1, 0]),
            ([1, 2, 0], [3, 4], [1, 0, 0]),
            ([1, 0, 2], [4, 3], [1, 1, 0]),
        ],
    )
    def test_mixed_polarity_controls(self, control_wires, wires, control_values):
        """Test if ControlledQubitUnitary properly applies mixed-polarity
        control values."""
        target_wires = Wires(wires)

        dev = qp.device("flagquantum.qubit", wires=len(control_wires + target_wires))

        # Pick a random unitary
        U = unitary_group.rvs(2 ** len(target_wires), random_state=1967)

        # Pick random starting state for the control and target qubits
        control_state_weights = np.random.normal(size=2 ** (len(control_wires) + 1) - 2)
        target_state_weights = np.random.normal(size=2 ** (len(target_wires) + 1) - 2)

        @qp.qnode(dev)
        def circuit_mixed_polarity():
            qp.templates.ArbitraryStatePreparation(control_state_weights, wires=control_wires)
            qp.templates.ArbitraryStatePreparation(target_state_weights, wires=target_wires)

            qp.ControlledQubitUnitary(
                U, wires=control_wires + target_wires, control_values=control_values
            )
            return qp.state()

        # The result of applying the mixed-polarity gate should be the same as
        # if we conjugated the specified control wires with Pauli X and applied the
        # "regular" ControlledQubitUnitary in between.

        x_locations = [x for x in range(len(control_values)) if control_values[x] == 0]

        @qp.qnode(dev)
        def circuit_pauli_x():
            qp.templates.ArbitraryStatePreparation(control_state_weights, wires=control_wires)
            qp.templates.ArbitraryStatePreparation(target_state_weights, wires=target_wires)

            for wire in x_locations:
                qp.PauliX(wires=control_wires[wire])

            qp.ControlledQubitUnitary(U, wires=control_wires + target_wires)

            for wire in x_locations:
                qp.PauliX(wires=control_wires[wire])

            return qp.state()

        mixed_polarity_state = circuit_mixed_polarity()
        pauli_x_state = circuit_pauli_x()

        assert np.allclose(mixed_polarity_state, pauli_x_state)
