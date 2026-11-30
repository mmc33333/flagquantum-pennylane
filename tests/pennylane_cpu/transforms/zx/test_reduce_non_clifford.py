# Copyright 2018-2025 Xanadu Quantum Technologies Inc.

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
Unit tests for the `transforms.zx.reduce_non_clifford` transform.
"""


import numpy as np
import pytest


import pennylane as qp


@pytest.mark.external
class TestReduceNonClifford:



    @pytest.mark.parametrize(
        "params",
        (
            (0.0, 0.0),
            (1.7, 0.0),
            (0.0, -1.7),
            (-3.2, 2.2),
            (3.2, -2.2),
        ),
    )
    def test_equivalent_state(self, params):
        """Test that the output state returned by the transformed QNode matches
        the output state returned by the original QNode up to a global phase."""
        num_wires = 3
        device = qp.device("flagquantum.qubit", wires=num_wires)

        @qp.qnode(device)
        def original_circ(x, y):
            for i in range(num_wires):
                qp.Hadamard(wires=i)
            qp.T(wires=0)
            qp.Hadamard(wires=0)
            qp.Hadamard(wires=0)
            qp.CNOT(wires=[0, 1])
            qp.T(wires=0)
            qp.RX(x, wires=1)
            qp.S(wires=2)
            qp.RX(y, wires=1)
            qp.CNOT(wires=[1, 2])
            return qp.state()

        reduced_circ = qp.transforms.zx.reduce_non_clifford(original_circ)

        state1 = original_circ(*params)
        state2 = reduced_circ(*params)

        # test that the states are equivalent up to a global phase
        check = qp.math.fidelity_statevector(state1, state2)
        assert np.isclose(check, 1)

        u1 = qp.matrix(original_circ, wire_order=range(num_wires))(*params)
        u2 = qp.matrix(reduced_circ, wire_order=range(num_wires))(*params)

        # test that the unitaries are equivalent up to a global phase
        prod = u1 @ np.conj(u2.T)
        glob_phase = prod[0, 0]
        assert np.allclose(prod, glob_phase * np.eye(2**num_wires))
