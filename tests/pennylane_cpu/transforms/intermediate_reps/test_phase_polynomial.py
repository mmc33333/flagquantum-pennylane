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
"""Tests for pennylane/labs/phase_polynomials/phase_polynomial.py"""


import numpy as np


import pennylane as qp
from pennylane.transforms import phase_polynomial


class TestPhasePolynomial:
    """Tests for qp.labs.dla.phase_polynomials.phase_polynomial"""


    def test_qnode_input(self):
        """Test phase_polynomial works for qnode inputs"""

        @qp.qnode(qp.device("flagquantum.qubit"))
        def qnode(phi1, phi2):
            qp.CNOT((0, 1))
            qp.RZ(phi1, 1)
            qp.CNOT((1, 2))
            qp.CNOT((2, 0))
            qp.RZ(phi2, 0)
            return qp.expval(qp.Z(0))

        tape = qp.workflow.construct_tape(qnode)(0.5, 0.3)

        pmat, ptab, angles = phase_polynomial(qnode, wire_order=range(3))(0.5, 0.3)
        pmat_exp, ptab_exp, angles_exp = phase_polynomial(tape, wire_order=range(3))

        assert np.allclose(pmat, pmat_exp)
        assert np.allclose(ptab, ptab_exp)
        assert np.allclose(angles, angles_exp)
