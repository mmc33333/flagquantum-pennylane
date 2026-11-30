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


import numpy as np
import pytest


import pennylane as qp


from pennylane.transforms import _tape_decompose as decompose


class TestDecompositions:
    """Tests that the decomposition of non-parametrized operations is correct"""


    @pytest.mark.catalyst
    def test_hadamard_ppm_decomposition(self, seed):
        """Tests that the PPM decomposition of Hadamard is correct."""
        rule = qp.list_decomps(qp.Hadamard)["_hadamard_ppm"]
        rng = np.random.default_rng(seed)
        init_state = rng.random(2) + 1j * rng.random(2)
        init_state /= np.linalg.norm(init_state)

        @qp.qjit(capture=True)
        @qp.qnode(qp.device("lightning.qubit", wires=[0, 1]))
        def circuit():
            qp.StatePrep(init_state, [0])
            rule([0])
            qp.H(0)
            return qp.state()

        init_state_full = np.kron(init_state, np.array([1, 0], dtype=complex))
        assert np.allclose(init_state_full, circuit())


    @pytest.mark.catalyst
    @pytest.mark.parametrize(
        "base, control, custom_type, num_paulis",
        [(qp.SWAP([0, 1]), [2], "CSWAP", 2), (qp.Z(0), [1, 2], "CCZ", 4)],
    )
    def test_controlled_op_with_work_wires_to_custom_op(
        self, base, control, custom_type, num_paulis
    ):
        """Tests that a controlled op with work wires still decomposes into the custom
        controlled op, which does not have work wires, if it is in the gate set."""

        @qp.qjit(capture=True, target="mlir")
        # PauliX is needed for flipping zero-valued controls, which can't be ruled out
        # when solving the decomposition graph for abstract control values
        @qp.decompose(gate_set={custom_type, "PauliX"})
        @qp.qnode(qp.device("lightning.qubit", wires=6))
        def circuit():
            qp.ctrl(base, control=control, work_wires=[5], work_wire_type="zeroed")
            return qp.state()

        resources = qp.analyze(circuit)().resources
        assert resources.quantum_operations == {custom_type: 1, "PauliX": num_paulis}


    @pytest.mark.parametrize(
        "base, num_controls, num_work_wires",
        [
            (qp.SWAP([0, 1]), 1, 1),
            (qp.SWAP([0, 1]), 2, 2),
            (qp.SWAP([0, 1]), 3, 3),
            (qp.Z(0), 2, 1),
        ],
    )
    def test_controlled_op_t_count_with_zeroed_work_wires(self, base, num_controls, num_work_wires):
        """Tests that controlled ops decompose into 4 T gates per zeroed work wire if
        enough zeroed work wires are provided."""
        control = list(range(2, 2 + num_controls))
        work_wires = list(range(5, 5 + num_work_wires))
        gate_set = {"T": 100, "Adjoint(T)": 100, "Adjoint(S)": 1, "Hadamard": 1, "CNOT": 1}
        gate_set |= {"CZ": 1, "PauliX": 1, "MidMeasure": 1}

        @decompose(gate_set=gate_set)
        @qp.qnode(qp.device("null.qubit"))
        def circuit():
            qp.ctrl(base, control=control, work_wires=work_wires, work_wire_type="zeroed")
            return qp.state()

        tape = qp.workflow.construct_tape(circuit)()
        resources = qp.resource.resources_from_tape(tape).quantum_operations
        assert resources["T"] + resources["Adjoint(T)"] == 4 * num_work_wires
        assert "Allocate" not in resources
        assert set(tape.wires) == set(base.wires + control + work_wires)
