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
Tests for the Select template.
"""


import numpy as np
import pytest


import pennylane as qp


from pennylane.templates.subroutines.select import (
    _partial_select,
    _select_decomp_multi_control_work_wire,
    _select_decomp_unary,
)


num_controls_and_num_ops = (
    [(nc, i) for nc in range(1, 5) for i in range(1, 2**nc + 1)]
    + [(5, 1), (5, 2), (5, 17), (5, 24), (5, 31)]
    + [(6, 3), (6, 8), (6, 27)]
)


@pytest.mark.parametrize("partial", [False, True])
class TestUnaryIterator:
    """Tests for the auxiliary qubit-based unary iterator decomposition of Select."""


    def test_with_few_ops(self, partial):
        """Test that the unary iterator is correct when there are only a few operators compared to
        the maximal capacity of the iterator."""

        control = list(range(5))
        work = list(range(5, 9))
        ops = [qp.RY(0.1 * 2**i, 9) for i in range(4)]
        if partial:
            state = np.random.random(2**3) + 1j * np.random.random(2**3)
            state /= np.linalg.norm(state)
            state_prep_wires = [3, 4, 9]
        else:
            state = np.random.random(2**6) + 1j * np.random.random(2**6)
            state /= np.linalg.norm(state)
            state_prep_wires = control + [9]

        @qp.qnode(qp.device("lightning.qubit"))
        def node():
            qp.StatePrep(state, wires=state_prep_wires)
            _select_decomp_unary(ops=ops, control=control, work_wires=work, partial=partial)
            for i, op in enumerate(ops):
                cvals = (i >> np.arange(4, -1, -1)) & 1
                qp.ctrl(qp.adjoint(op), control=control, control_values=cvals)
            qp.adjoint(qp.StatePrep)(state, wires=state_prep_wires)
            return qp.probs(list(range(10)))

        probs = node()
        exp_probs = np.zeros(2**10)
        exp_probs[0] = 1.0
        assert np.allclose(exp_probs, probs)
