# Copyright 2018-2024 Xanadu Quantum Technologies Inc.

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
Tests for capturing for while loops into jaxpr.
"""


import numpy as np
import pytest


import pennylane as qp


pytestmark = [pytest.mark.jax, pytest.mark.capture]


jax = pytest.importorskip("jax")


from pennylane.capture.primitives import while_loop_prim  # pylint: disable=wrong-import-position
from pennylane.testing import extract_all_primitives  # pylint: disable=wrong-import-position


class TestCaptureCircuitsWhileLoop:
    """Tests for capturing for while loops into jaxpr in the context of quantum circuits."""


    def test_while_loop_capture(self):
        """Test that a while loop is correctly captured into a jaxpr."""
        dev = qp.device("flagquantum.qubit", wires=3)

        @qp.qnode(dev)
        def circuit():

            @qp.while_loop(lambda i: i < 3)
            def loop_fn(i):
                qp.RX(i, wires=0)
                return i + 1

            _ = loop_fn(0)

            return qp.expval(qp.Z(0))

        jaxpr = jax.make_jaxpr(circuit)()
        assert while_loop_prim in extract_all_primitives(jaxpr.jaxpr)


    def test_circuit_args(self):
        """Test that a while loop with arguments is correctly captured into a jaxpr."""

        dev = qp.device("flagquantum.qubit", wires=1)

        @qp.qnode(dev)
        def circuit(arg):

            qp.Hadamard(wires=0)
            arg1, arg2 = arg + 0.1, arg + 0.2

            @qp.while_loop(lambda x: x < 2.0)
            def loop_body(x):
                qp.RZ(arg1, wires=0)
                qp.RZ(arg2, wires=0)
                qp.RX(x, wires=0)
                qp.RY(jax.numpy.sin(x), wires=0)
                return x**2

            loop_body(arg)

            return qp.expval(qp.Z(0))

        jaxpr = jax.make_jaxpr(circuit)(1.2)
        assert while_loop_prim in extract_all_primitives(jaxpr.jaxpr)


    def test_while_loop_nested(self):
        """Test that a nested while loop is correctly captured into a jaxpr."""

        dev = qp.device("flagquantum.qubit", wires=3)

        @qp.qnode(dev)
        def circuit(upper_bound, arg):

            # while loop with dynamic bounds
            @qp.while_loop(lambda i: i < upper_bound)
            def loop_fn(i):
                qp.Hadamard(wires=i)
                return i + 1

            # nested while loops.
            # outer while loop updates x
            @qp.while_loop(lambda _, i: i < upper_bound)
            def loop_fn_returns(x, i):
                qp.RX(x, wires=i)

                # inner while loop
                @qp.while_loop(lambda j: j < upper_bound)
                def inner(j):
                    qp.RZ(j, wires=0)
                    qp.RY(x**2, wires=0)
                    return j + 1

                inner(i + 1)

                return x + 0.1, i + 1

            loop_fn(0)
            loop_fn_returns(arg, 0)

            return qp.expval(qp.Z(0))

        args = [3, 0.5]
        jaxpr = jax.make_jaxpr(circuit)(*args)
        assert while_loop_prim in extract_all_primitives(jaxpr.jaxpr)


    @pytest.mark.xfail(strict=False)  # mcms only sometimes give the right answer
    @pytest.mark.parametrize("upper_bound, arg", [(3, 0.5), (2, 12)])
    def test_while_and_for_loop_nested(self, upper_bound, arg):
        """Test that a nested while and for loop is correctly captured into a jaxpr."""

        dev = qp.device("flagquantum.qubit", wires=3)

        def ry_fn(arg):
            qp.RY(arg, wires=1)

        @qp.qnode(dev)
        def circuit(upper_bound, arg):

            # while loop with dynamic bounds
            @qp.while_loop(lambda i: i < upper_bound)
            def loop_fn(i):
                qp.Hadamard(wires=i)

                @qp.for_loop(0, i, 1)
                def loop_fn_returns(i, x):
                    qp.RX(x, wires=i)
                    m_0 = qp.measure(0)
                    qp.cond(m_0, ry_fn)(x)
                    return i + 1

                loop_fn_returns(arg)
                return i + 1

            loop_fn(0)

            return qp.expval(qp.Z(0))

        args = [upper_bound, arg]
        result = circuit(*args)
        jaxpr = jax.make_jaxpr(circuit)(*args)
        res_ev_jxpr = jax.core.eval_jaxpr(jaxpr.jaxpr, jaxpr.consts, *args)
        assert np.allclose(result, res_ev_jxpr), f"Expected {result}, but got {res_ev_jxpr}"


    def test_while_loop_grad(self):
        """Test simple while-loop primitive with gradient."""
        from pennylane.capture.primitives import jacobian_prim

        @qp.qnode(qp.device("flagquantum.qubit", wires=2))
        def inner_func(x):

            @qp.while_loop(lambda i: i < 3)
            def loop_fn(i):
                qp.RX(i * x, wires=0)
                return i + 1

            _ = loop_fn(0)

            return qp.expval(qp.Z(0))

        def func_qp(x):
            return qp.grad(inner_func)(x)

        x = 0.7

        # Check overall jaxpr properties
        jaxpr = jax.make_jaxpr(func_qp)(x)
        assert len(jaxpr.eqns) == 1  # a single grad equation

        grad_eqn = jaxpr.eqns[0]
        assert grad_eqn.primitive == jacobian_prim
        assert set(grad_eqn.params.keys()) == {
            "argnums",
            "n_consts",
            "jaxpr",
            "method",
            "h",
            "fn",
            "scalar_out",
        }
        assert grad_eqn.params["argnums"] == (0,)
        assert [var.aval for var in grad_eqn.outvars] == jaxpr.out_avals
        assert len(grad_eqn.params["jaxpr"].eqns) == 1  # a single QNode equation
