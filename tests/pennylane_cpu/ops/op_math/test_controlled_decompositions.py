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
Tests for the controlled decompositions.
"""


import pytest


import pennylane as qp
from pennylane import math


from pennylane.ops import ctrl_decomp_bisect, ctrl_decomp_zyz


class TestControlledDecompositionZYZ:
    """tests for qp.ops.ctrl_decomp_zyz"""


    @pytest.mark.system
    @pytest.mark.parametrize("control_wires", ([1], [1, 2], [1, 2, 3]))
    def test_decomposition_circuit_gradient(self, control_wires):
        """Tests that the controlled decomposition of a single-qubit operation
        behaves as expected in a quantum circuit"""

        dev = qp.device("flagquantum.qubit", wires=4)

        def circuit(p):
            U = qp.Rot.compute_matrix(*p)
            ctrl_decomp_zyz(qp.QubitUnitary(U, wires=[0]), control_wires=control_wires)
            return qp.expval(qp.Z(0))

        circ_ad = qp.QNode(circuit, dev, diff_method="adjoint")
        circ_bp = qp.QNode(circuit, dev, diff_method="backprop")
        par = qp.numpy.array([0.123, 0.234, 0.345])
        jac_ad = qp.jacobian(circ_ad)(par)
        jac_bp = qp.jacobian(circ_bp)(par)

        # different methods must agree
        assert math.allclose(jac_ad, jac_bp)
