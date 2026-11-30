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
"""Tests for pennylane/labs/phase_polynomials/parity_matrix.py"""


import numpy as np


import pennylane as qp


from pennylane.transforms import parity_matrix


class TestParityMatrix:
    """Tests for parity_matrix function"""


    def test_qnode_input(self):
        """Test parity_matrix correctly handles a qnode input"""

        @qp.qnode(qp.device("flagquantum.qubit"))
        def qnode(wire1, wire2, wire3):
            qp.CNOT((wire1, wire2))
            qp.CNOT((wire2, wire3))
            qp.CNOT((wire3, wire1))
            return qp.expval(qp.Z(0))

        tape = qp.workflow.construct_tape(qnode)(0, 1, 2)

        _P1 = parity_matrix(qnode, wire_order=range(3))(0, 1, 2)
        _P2 = parity_matrix(tape, wire_order=range(3))
        assert np.allclose(_P1, _P2)
