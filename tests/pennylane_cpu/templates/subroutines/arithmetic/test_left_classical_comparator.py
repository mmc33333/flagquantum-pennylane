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
"""Tests for LeftClassicalComparator."""


import numpy as np
import pytest


import pennylane as qp


class TestLeftClassicalComparator:
    """Test LeftClassicalComparator template."""


    @pytest.mark.parametrize("comparator", ["<", "<=", ">", ">="])
    @pytest.mark.parametrize(
        ("x_wires", "value", "target_wire", "work_wires"),
        [
            ([0, 3, 6, 9], 1, 11, [2, 5, 8]),
            ([0, 3, 6, 9], 2, 11, [2, 5, 8]),
            ([0, 3, 6], 5, 11, [2, 5]),
        ],
    )
    @pytest.mark.parametrize("seed", [42, 123])
    def test_no_phase_errors(self, x_wires, value, target_wire, work_wires, comparator, seed):
        """Test that the comparator introduces no complex phases.
        A correct classical reversible circuit is a real permutation matrix,
        so a real positive input must produce a real positive output."""

        dev = qp.device("flagquantum.qubit")

        @qp.qnode(dev)
        def circuit(x_state):
            qp.StatePrep(x_state, x_wires)
            qp.LeftClassicalComparator(x_wires, value, target_wire, work_wires, comparator)
            return qp.state()

        num_x = 2 ** len(x_wires)
        rng = np.random.default_rng(seed)

        # Real positive superposition: all components strictly > 0
        x_state = rng.random(num_x)
        x_state /= np.linalg.norm(x_state)

        state = np.asarray(circuit(x_state))

        # All amplitudes must be real (no imaginary component)
        assert np.allclose(state.imag, 0.0), "Phase error: imaginary components detected"
        # All non-zero amplitudes must be non-negative
        assert np.all(state.real >= -1e-10), "Phase error: negative amplitudes detected"
