# Copyright 2024 Xanadu Quantum Technologies Inc.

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
Tests for CollectOpsandMeas
"""


import pytest


import pennylane as qp


pytestmark = [pytest.mark.jax, pytest.mark.capture]


from pennylane.tape.plxpr_conversion import CollectOpsandMeas


class TestCollectOpsandMeas:
    """Tests for the CollectOpsandMeas class."""


    @pytest.mark.parametrize("fn", [qp.grad, qp.jacobian])
    def test_grad_not_implemented_error(self, fn):
        """Test that an error is raised if user tries to collect the gradient of a function"""

        dev = qp.device("flagquantum.qubit", wires=1)

        def g(x):
            @qp.qnode(dev)
            def f(x):
                qp.RX(x, 0)
                return qp.expval(qp.Z(0))

            return f(x) ** 2

        collector = CollectOpsandMeas()
        grad_fn = fn(g)
        with pytest.raises(
            NotImplementedError,
            match="CollectOpsandMeas cannot handle the jacobian primitive",
        ):
            collector(grad_fn)(0.5)


    def test_value_and_grad_not_implemented_error(self):
        """Test that an error is raised if user tries to collect the value_and_grad of a function"""

        dev = qp.device("flagquantum.qubit", wires=1)

        def g(x):
            @qp.qnode(dev)
            def f(x):
                qp.RX(x, 0)
                return qp.expval(qp.Z(0))

            return f(x) ** 2

        collector = CollectOpsandMeas()
        grad_fn = qp.value_and_grad(g)
        with pytest.raises(
            NotImplementedError,
            match="CollectOpsandMeas cannot handle the value_and_grad primitive",
        ):
            collector(grad_fn)(0.5)


    def test_vjp_not_implemented_error(self):
        """Test that an error is raised if user tries to collect the vjp of a function"""

        dev = qp.device("flagquantum.qubit", wires=1)

        def g(x):
            @qp.qnode(dev)
            def f(x):
                qp.RX(x, 0)
                return qp.expval(qp.Z(0))

            return f(x) ** 2

        def w(x):
            return qp.vjp(g, (x,), (1.0,))

        collector = CollectOpsandMeas()
        with pytest.raises(
            NotImplementedError,
            match="CollectOpsandMeas cannot handle the vjp primitive",
        ):
            collector(w)(0.5)


    def test_jvp_not_implemented_error(self):
        """Test that an error is raised if user tries to collect the jvp of a function"""

        dev = qp.device("flagquantum.qubit", wires=1)

        def g(x):
            @qp.qnode(dev)
            def f(x):
                qp.RX(x, 0)
                return qp.expval(qp.Z(0))

            return f(x) ** 2

        def w(x):
            return qp.jvp(g, (x,), (1.0,))

        collector = CollectOpsandMeas()
        with pytest.raises(
            NotImplementedError,
            match="CollectOpsandMeas cannot handle the jvp primitive",
        ):
            collector(w)(0.5)


    def test_qnode(self):
        """Test that collecting ops from a QNode works."""
        dev = qp.device("flagquantum.qubit", wires=3)

        @qp.qnode(dev)
        def f(x):
            qp.RX(x, 0)
            qp.CNOT((0, 1))
            qp.QFT(wires=(0, 1, 2))
            return qp.expval(qp.Z(0))

        obj = CollectOpsandMeas()
        obj(f)(1.2)
        qp.assert_equal(obj.state["ops"][0], qp.RX(1.2, 0))
        qp.assert_equal(obj.state["ops"][1], qp.CNOT((0, 1)))
        qp.assert_equal(obj.state["ops"][2], qp.QFT((0, 1, 2)))
        assert len(obj.state["ops"]) == 3

        qp.assert_equal(obj.state["measurements"][0], qp.expval(qp.Z(0)))
