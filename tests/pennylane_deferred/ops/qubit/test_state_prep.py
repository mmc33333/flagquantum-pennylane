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
Unit tests for the available qubit state preparation operations.
"""


import numpy as np
import pytest


import pennylane as qp


class TestDecomposition:
    @pytest.mark.catalyst
    @pytest.mark.parametrize(
        "state",
        [
            [0, 0, 0],
            [1, 0, 0],
            [0, 1, 0],
            [1, 1, 0],
            [1, 1, 1],
        ],
    )
    def test_BasisState_abstract_decomposition_correctness(self, state):
        """Test that the abstract decomposition of BasisState produces the correct
        state vector when compiled and executed via ``qjit``."""
        n_wires = len(state)
        dev = qp.device("lightning.qubit", wires=n_wires)

        @qp.qjit
        @qp.qnode(dev)
        def circuit(s):
            qp.BasisState(s, wires=range(n_wires))
            return qp.state()

        result = circuit(qp.math.array(state, like="jax"))

        expected = np.zeros(2**n_wires, dtype=complex)
        expected[int("".join(str(b) for b in state), 2)] = 1.0

        assert np.allclose(result, expected)


class TestStatePrepIntegration:
    @pytest.mark.catalyst
    @pytest.mark.parametrize("input_type", [tuple, list])
    def test_state_prep_tuple_list_capture(self, input_type):
        """Tests that tuple or list types for 'state' can be used."""

        state = input_type([1, 0, 0, 0])

        @qp.qjit(capture=True)
        @qp.qnode(qp.device("lightning.qubit", wires=2))
        def circuit():
            qp.StatePrep(state, wires=[0, 1])
            return qp.state()

        result = circuit()
        assert np.allclose(result, state)


    @pytest.mark.catalyst
    @pytest.mark.parametrize("input_type", [tuple, list])
    def test_basis_state_tuple_list_capture(self, input_type):
        """Tests that tuple or list types for 'state' can be used."""
        # Note that this test only validates that we can compile (via AOT compilation).

        state = input_type([1, 0])

        @qp.qjit(capture=True, target="mlir")
        @qp.qnode(qp.device("lightning.qubit", wires=2))
        def circuit():
            qp.BasisState(state, wires=[0, 1])
            return qp.state()
