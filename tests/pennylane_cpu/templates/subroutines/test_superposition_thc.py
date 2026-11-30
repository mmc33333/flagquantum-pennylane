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
"""
Tests for the SuperpositionTHC template.
"""


import numpy as np
import pytest


import pennylane as qp
from pennylane.templates.subroutines.superposition_thc import SuperpositionTHC


def _wire_layout(n):
    """Build disjoint mu / nu / work registers for ``n`` index wires.

    The minimum number of work wires required by ``SuperpositionTHC`` is
    ``3 * n + 5``.
    """
    mu_wires = list(range(0, n))
    nu_wires = list(range(n, 2 * n))
    work_wires = list(range(2 * n, 2 * n + 3 * n + 5))
    return mu_wires, nu_wires, work_wires


class TestSuperpositionTHC:
    """Test the SuperpositionTHC template."""


    @pytest.mark.parametrize(
        ("M", "N", "n"),
        [
            (1, 2, 2),
            (2, 4, 3),
            (4, 8, 3),
        ],
    )
    def test_work_wires_clean(self, M, N, n):
        """All work wires are returned to |0> except the output flag wires
        ``work_wires[0]`` (the amplitude-amplification auxiliary wire), ``work_wires[3]``
        (the one-body sentinel) and ``work_wires[6]`` (success), which carry the
        prepared flags.

        For each work wire we ask ``qml.probs`` for its single-qubit marginal
        ``[P(0), P(1)]`` and check whether it still has any weight on |1>.
        """
        mu_wires, nu_wires, work_wires = _wire_layout(n)
        dev = qp.device("flagquantum.qubit", wires=2 * n + len(work_wires))

        @qp.qnode(dev)
        def circuit():
            SuperpositionTHC(M, N, mu_wires, nu_wires, work_wires)
            return [qp.probs(wires=[w]) for w in work_wires]

        probs = circuit()

        flag_indices = {0, 3, 6}
        for i, prob in enumerate(probs):
            prob_one = float(prob[1])
            if i in flag_indices:
                continue
            assert np.isclose(prob_one, 0.0), f"work_wires[{i}] not returned to zero"
