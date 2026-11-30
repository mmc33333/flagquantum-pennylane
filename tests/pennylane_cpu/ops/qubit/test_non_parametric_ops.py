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
Unit tests for the available non-parametric qubit operations
"""


import itertools


import numpy as np
import pytest


from gate_data import (
    CCZ,
    CH,
    CNOT,
    CSWAP,
    CY,
    CZ,
    ECR,
    ISWAP,
    SISWAP,
    SWAP,
    SX,
    H,
    I,
    S,
    T,
    Toffoli,
    X,
    Y,
    Z,
)


from scipy.sparse import coo_matrix, csc_matrix, csr_matrix, lil_matrix
from scipy.stats import unitary_group


import pennylane as qp


from pennylane.transforms import _tape_decompose as decompose


from pennylane.wires import Wires


class TestMultiControlledX:
    """Tests for the MultiControlledX"""


    X = np.array([[0, 1], [1, 0]])


    @pytest.mark.parametrize(
        "wires,control_values",
        [
            ([0, 1], [0]),
            ([0, 1, 2], [0, 0]),
            ([0, 1, 2], [1, 0]),
            ([1, 0, 2], [1, 0]),
            ([0, 1, 2], [1, 1]),
            ([0, 2, 1], [1, 0]),
            ([1, 2, 0, 3], [1, 0, 0]),
            ([1, 0, 2, 4, 3], [1, 0, 0, 1]),
            ([0, 1, 2, 5, 3, 6, 4], [1, 0, 0, 0, 0, 1]),
        ],
    )
    def test_mixed_polarity_controls(self, wires, control_values):
        """Test if MultiControlledX properly applies mixed-polarity
        control values."""

        control_wires = Wires(wires[:-1])
        target_wires = Wires(wires[-1])

        dev = qp.device("flagquantum.qubit", wires=len(control_wires + target_wires))

        # Pick random starting state for the control and target qubits
        control_state_weights = np.random.normal(size=2 ** (len(control_wires) + 1) - 2)
        target_state_weights = np.random.normal(size=2 ** (len(target_wires) + 1) - 2)

        @qp.qnode(dev)
        def circuit_mpmct():
            qp.templates.ArbitraryStatePreparation(control_state_weights, wires=control_wires)
            qp.templates.ArbitraryStatePreparation(target_state_weights, wires=target_wires)

            qp.MultiControlledX(wires=Wires(wires), control_values=control_values)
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

            qp.ControlledQubitUnitary(X, wires=control_wires + target_wires)

            for wire in x_locations:
                qp.PauliX(wires=control_wires[wire])

            return qp.state()

        mpmct_state = circuit_mpmct()
        pauli_x_state = circuit_pauli_x()

        assert qp.math.allclose(mpmct_state, pauli_x_state)


    @pytest.mark.parametrize("control_val", [0, 1])
    @pytest.mark.parametrize("n_ctrl_wires", range(1, 6))
    def test_decomposition_with_flips(self, n_ctrl_wires, control_val):
        """Test that the decomposed MultiControlledX gate performs the same unitary as the
        matrix-based version by checking if U^dagger U applies the identity to each basis
        state. This test focuses on varying the control values."""
        control_values = [control_val] * n_ctrl_wires
        control_target_wires = list(range(n_ctrl_wires)) + [n_ctrl_wires]
        work_wires = range(n_ctrl_wires + 1, 2 * n_ctrl_wires + 1)

        dev = qp.device("flagquantum.qubit", wires=2 * n_ctrl_wires + 1)

        with qp.queuing.AnnotatedQueue() as q:
            qp.MultiControlledX(
                wires=control_target_wires,
                work_wires=work_wires,
                control_values=control_values,
            )
        tape = qp.tape.QuantumScript.from_queue(q)
        [tape], _ = decompose(tape, max_expansion=1, gate_set=qp.gate_sets.CLIFFORD_T)
        assert all(
            # MCX on three wires do not resolve to a `Toffoli` if work wires are provided
            not isinstance(op, qp.MultiControlledX) or len(getattr(op, "work_wires", [])) > 0
            for op in tape.operations
        )

        @qp.qnode(dev)
        def f(bitstring):
            qp.BasisState(bitstring, wires=range(n_ctrl_wires + 1))
            qp.MultiControlledX(wires=control_target_wires, control_values=control_values)
            for op in tape.operations:
                op.queue()
            return qp.probs(wires=range(n_ctrl_wires + 1))

        u = np.array(
            [f(np.array(b)) for b in itertools.product(range(2), repeat=n_ctrl_wires + 1)]
        ).T
        assert np.allclose(u, np.eye(2 ** (n_ctrl_wires + 1)))


    def test_worker_state_unperturbed(self):
        """Test that the state of the worker wires is unperturbed after the decomposition has used
        them. To do this, a random state over all the qubits (control, target and workers) is
        loaded and U^dagger U(decomposed) is applied. If the workers are uncomputed, the output
        state will be the same as the input."""
        control_target_wires = range(5)
        worker_wires = [5, 6]
        n_all_wires = 7

        rnd_state = unitary_group.rvs(2**n_all_wires, random_state=1)[0]
        dev = qp.device("flagquantum.qubit", wires=n_all_wires)

        with qp.queuing.AnnotatedQueue() as q:
            qp.MultiControlledX(wires=control_target_wires, work_wires=worker_wires)
        tape = qp.tape.QuantumScript.from_queue(q)
        [tape], _ = decompose(tape, max_expansion=2, gate_set=qp.gate_sets.CLIFFORD_T)
        assert all(not isinstance(op, qp.MultiControlledX) for op in tape.operations)

        @qp.qnode(dev)
        def f():
            qp.StatePrep(rnd_state, wires=range(n_all_wires))
            qp.MultiControlledX(wires=control_target_wires)
            for op in tape.operations:
                op.queue()
            return qp.state()

        assert np.allclose(f(), rnd_state)


SPARSE_MATRIX_SUPPORTED_OPERATIONS = (
    (qp.Identity(wires=0), I),
    (qp.Hadamard(wires=0), H),
    (qp.PauliZ(wires=0), Z),
    (qp.PauliX(wires=0), X),
    (qp.PauliY(wires=0), Y),
    (qp.CY(wires=[0, 1]), CY),
    (qp.CZ(wires=[0, 1]), CZ),
    (qp.SWAP(wires=(0, 1)), SWAP),
)


FORMATS = [("coo", coo_matrix), ("csr", csr_matrix), ("lil", lil_matrix), ("csc", csc_matrix)]


SPARSE_MATRIX_SUPPORTED_OPERATIONS_AND_FORMATS = [
    (*op, *f) for op in SPARSE_MATRIX_SUPPORTED_OPERATIONS for f in FORMATS
]
