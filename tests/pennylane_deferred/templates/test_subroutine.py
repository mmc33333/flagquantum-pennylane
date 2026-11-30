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


from pennylane.templates import Subroutine, SubroutineOp, subroutine_resource_rep


@pytest.mark.integration
class TestTapePLIntegration:

    def test_basic_execution_integration(self):
        """Test that a basic subroutine can be executed by restrictive devices."""

        @Subroutine
        def Tester(x, y, wires):
            qp.RX(x, wires[0])
            qp.RY(y, wires[1])

        @qp.qnode(qp.device("reference.qubit", wires=2))
        def c(x, y):
            Tester(x, y, wires=(0, 1))
            return qp.expval(qp.Z(0)), qp.expval(qp.Z(1))

        x = 0.5
        y = 1.2
        res1, res2 = c(x, y)
        assert qp.math.allclose(res1, qp.math.cos(x))
        assert qp.math.allclose(res2, qp.math.cos(y))


    def test_subroutine_gradient(self):
        """Test that SubroutineOp can be handled by gradients (namely parameter shift.)"""

        @Subroutine
        def Tester(x, y, wires):
            qp.RX(x, wires[0])
            qp.RY(y, wires[1])

        @qp.qnode(qp.device("reference.qubit", wires=2))
        def c(x, y):
            Tester(x, y, wires=(0, 1))
            return qp.expval(qp.Z(0)), qp.expval(qp.Z(1))

        g0 = qp.grad(lambda x, y: c(x, y)[0])(qp.numpy.array(0.5), 1.2)
        assert qp.math.allclose(g0, -qp.math.sin(0.5))


    def test_drawing(self):
        """Test that subroutines can be drawn."""

        @qp.templates.Subroutine
        def Tester(x, y, wires):
            qp.RX(x, wires[0])
            qp.RY(y, wires[1])

        @qp.qnode(qp.device("reference.qubit", wires=2))
        def c(x, y):
            Tester(x, y, wires=(0, 1))
            return qp.expval(qp.Z(0)), qp.expval(qp.Z(1))

        out = qp.draw(c)(0.5, 1.2)
        assert out == "0: ─╭Tester(0.50,1.20)─┤  <Z>\n1: ─╰Tester(0.50,1.20)─┤  <Z>"

        out2 = qp.draw(c, decimals=None)(0.5, 1.2)
        assert out2 == "0: ─╭Tester─┤  <Z>\n1: ─╰Tester─┤  <Z>"
