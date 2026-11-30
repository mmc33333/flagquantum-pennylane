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
Tests for capturing for loops into jaxpr.
"""


import pytest


import pennylane as qp


pytestmark = [pytest.mark.jax, pytest.mark.capture]


jax = pytest.importorskip("jax")


from pennylane.capture.primitives import for_loop_prim
from pennylane.testing import extract_all_primitives


class TestCaptureForLoop:
    """Tests for capturing for loops into jaxpr."""


    def test_for_loop_grad(self):
        """Test simple for-loop primitive with gradient."""
        from pennylane.capture.primitives import jacobian_prim

        @qp.qnode(qp.device("flagquantum.qubit", wires=2))
        def inner_func(x):

            @qp.for_loop(0, 2)
            def loop(w):
                qp.RX(x * w, w)

            loop()
            return qp.expval(qp.Z(0) @ qp.Z(1))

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


class TestCaptureCircuitsForLoop:
    """Tests for capturing for loops into jaxpr in the context of quantum circuits."""


    def test_for_loop_capture(self):
        """Test that a for loop is correctly captured into a jaxpr."""

        dev = qp.device("flagquantum.qubit", wires=3)

        @qp.qnode(dev)
        def circuit():

            @qp.for_loop(0, 3, 1)
            def loop_fn(i):
                qp.RX(i, wires=0)

            loop_fn()

            return qp.expval(qp.Z(0))

        jaxpr = jax.make_jaxpr(circuit)()
        assert for_loop_prim in extract_all_primitives(jaxpr.jaxpr)


    def test_circuit_args(self):
        """Test that a for loop with arguments is correctly captured into a jaxpr."""

        dev = qp.device("flagquantum.qubit", wires=1)

        @qp.qnode(dev)
        def circuit(arg):

            qp.Hadamard(wires=0)

            @qp.for_loop(0, 10, 1)
            def loop_body(i, x):
                qp.RX(x, wires=0)
                qp.RY(jax.numpy.sin(x), wires=0)
                return x + i**2

            loop_body(arg)

            return qp.expval(qp.Z(0))

        jaxpr = jax.make_jaxpr(circuit)(2)
        assert for_loop_prim in extract_all_primitives(jaxpr.jaxpr)


    def test_circuit_consts(self):
        """Test that a for loop with jaxpr constants is correctly captured into a jaxpr."""

        dev = qp.device("flagquantum.qubit", wires=1)

        @qp.qnode(dev)
        def circuit(arg):

            # these are captured as consts
            arg1 = arg + 0.1
            arg2 = arg + 0.2

            qp.Hadamard(wires=0)

            @qp.for_loop(0, 10, 1)
            def loop_body(i, x):
                qp.RX(arg1, wires=0)
                qp.RX(arg2, wires=0)
                qp.RY(jax.numpy.sin(x), wires=0)
                return x + i**2

            loop_body(arg)

            return qp.expval(qp.Z(0))

        jaxpr = jax.make_jaxpr(circuit)(2)
        assert for_loop_prim in extract_all_primitives(jaxpr.jaxpr)


    def test_dynamic_circuit_arg(self):
        """Test that a for loop with dynamic bounds and argument is correctly captured into a jaxpr."""

        dev = qp.device("flagquantum.qubit", wires=1)

        @qp.qnode(dev)
        def circuit(lower_bound, upper_bound, step, arg):

            qp.Hadamard(wires=0)

            @qp.for_loop(lower_bound, upper_bound, step)
            def loop_body(i, x):
                qp.RX(x, wires=0)
                qp.RY(jax.numpy.sin(x), wires=0)
                return x + i**2

            loop_body(arg)

            return qp.expval(qp.Z(0))

        args = [0, 10, 1, 10.5]
        jaxpr = jax.make_jaxpr(circuit)(*args)
        assert for_loop_prim in extract_all_primitives(jaxpr.jaxpr)


    def test_for_loop_nested(self):
        """Test that a nested for loop is correctly captured into a jaxpr."""

        dev = qp.device("flagquantum.qubit", wires=3)

        @qp.qnode(dev)
        def circuit(upper_bound, arg):

            # for loop with dynamic bounds
            @qp.for_loop(0, upper_bound, 1)
            def loop_fn(i):
                qp.Hadamard(wires=i)

            # nested for loops.
            # outer for loop updates x
            @qp.for_loop(0, upper_bound, 1)
            def loop_fn_returns(i, x):
                qp.RX(x, wires=i)

                # inner for loop
                @qp.for_loop(i + 1, upper_bound, 1)
                def inner(j):
                    qp.RZ(j, wires=0)
                    qp.RY(x**2, wires=0)

                inner()

                return x + 0.1

            loop_fn()
            loop_fn_returns(arg)

            return qp.expval(qp.Z(0))

        args = [3, 0.5]
        jaxpr = jax.make_jaxpr(circuit)(*args)
        assert for_loop_prim in extract_all_primitives(jaxpr.jaxpr)


    def test_nested_for_and_while_loop(self):
        """Test that a nested for loop and while loop is correctly captured into a jaxpr."""
        dev = qp.device("flagquantum.qubit", wires=3)

        @qp.qnode(dev)
        def circuit(upper_bound, arg):

            # for loop with dynamic bounds
            @qp.for_loop(0, upper_bound, 1)
            def loop_fn(i):
                qp.Hadamard(wires=i)

            # nested for-while loops.
            @qp.for_loop(0, upper_bound, 1)
            def loop_fn_returns(i, x):
                qp.RX(x, wires=i)

                # inner while loop
                @qp.while_loop(lambda j: j < upper_bound)
                def inner(j):
                    qp.RZ(j, wires=0)
                    qp.RY(x**2, wires=0)
                    return j + 1

                inner(i + 1)

                return x + 0.1

            loop_fn()
            loop_fn_returns(arg)

            return qp.expval(qp.Z(0))

        args = [3, 0.5]
        jaxpr = jax.make_jaxpr(circuit)(*args)
        assert for_loop_prim in extract_all_primitives(jaxpr.jaxpr)
