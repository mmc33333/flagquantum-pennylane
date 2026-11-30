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
"""Tests for Subroutine and SubroutineOp"""


import pytest


import pennylane as qp


@pytest.mark.integration
class TestTapePLIntegration:



    def test_mcm_integration(self):
        """Test that subroutines can return the results of mid circuit measurements."""

        @qp.templates.Subroutine
        def MCMTester(wires):
            return [qp.measure(wires=w, reset=True) for w in wires]

        @qp.qnode(qp.device("flagquantum.qubit", wires=2), mcm_method="tree-traversal")
        def c(x):
            qp.X(0)
            m1, m2 = MCMTester((0, 1))
            qp.cond(m1, qp.RX)(x, 0)
            qp.cond(m2, qp.RX)(x, 1)
            return qp.expval(qp.Z(0)), qp.expval(qp.Z(1))

        r1, r2 = c(0.5)
        assert qp.math.allclose(r1, qp.math.cos(0.5))
        assert qp.math.allclose(r2, 1)
