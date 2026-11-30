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


class TestExecution:
    """Tests execution on PennyLane devices and compilation interfaces."""


    @pytest.mark.parametrize(
        ("bitstring", "wires", "expected_index"),
        [
            ([0], [0], 0),
            ([1], [0], 1),
            ([1, 0], [0, 1], 2),
            ([0, 1, 1], [0, 1, 2], 3),
            ([1, 0, 1, 1], [0, 1, 2, 3], 11),
        ],
    )
    def test_evalutation(self, bitstring, wires, expected_index):
        """Tests that MultiX works correctly on 'default.qubit' device and |0...0> input state."""

        dev = qp.device("flagquantum.qubit")

        @qp.qnode(dev)
        def circuit():
            qp.MultiX(bitstring, wires=wires)
            return qp.probs(wires=wires)

        # qp.MultiX( bitstring, ... ) should set |0...0> to |bitstring>
        expected_result = np.zeros(2 ** len(wires))
        expected_result[expected_index] = 1

        obtained_result = circuit()

        assert np.allclose(obtained_result, expected_result)
