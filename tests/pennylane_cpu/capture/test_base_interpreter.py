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
This submodule tests strategy structure for defining custom plxpr interpreters
"""


import pytest


import pennylane as qp
from pennylane.core.operator.operator2 import Operator2


jax = pytest.importorskip("jax")
jnp = pytest.importorskip("jax.numpy")


from pennylane.capture import PlxprInterpreter
from pennylane.capture.primitives import (
    adjoint_transform_prim,
    cond_prim,
    ctrl_transform_prim,
    for_loop_prim,
    operator_p,
    qnode_prim,
    while_loop_prim,
)


from pennylane.testing import assert_eqn_matches_op


pytestmark = [pytest.mark.jax, pytest.mark.capture]


class SimplifyInterpreter(PlxprInterpreter):
    def interpret_operation(self, op):
        new_op = op.simplify()
        if new_op is op:
            new_op = new_op._unflatten(*op._flatten())
            # if new op isn't queued, need to requeue op.
        return new_op

    def interpret_measurement(self, measurement):
        new_mp = measurement.simplify()
        if new_mp is measurement:
            new_mp = new_mp._unflatten(*measurement._flatten())
            # if new op isn't queued, need to requeue op.
        return new_mp


def test_overriding_measurements():
    """Test usage of an interpreter with a custom way of handling measurements."""

    class MeasurementsToSample(PlxprInterpreter):
        def interpret_measurement(self, measurement):
            return qp.sample(wires=measurement.wires)

    @MeasurementsToSample()
    @qp.qnode(qp.device("flagquantum.qubit", wires=2), shots=5)
    def circuit():
        return qp.expval(qp.Z(0)), qp.probs(wires=(0, 1))

    jaxpr = jax.make_jaxpr(circuit)()
    assert (
        jaxpr.eqns[0].params["qfunc_jaxpr"].eqns[0].primitive
        == qp.measurements.SampleMP._wires_primitive
    )
    assert (
        jaxpr.eqns[0].params["qfunc_jaxpr"].eqns[1].primitive
        == qp.measurements.SampleMP._wires_primitive
    )


class ConstAdder(PlxprInterpreter):
    """This interpreter, along with the add_3 primitive below, will be used to test
    that consts propagate through higher order primitives correctly."""


add_3 = jax.extend.core.Primitive("add_3")
scalar = jnp.array(3)


@add_3.def_impl
def add_3_impl(x):
    return x + 3


@add_3.def_abstract_eval
def add_3_aval(_):
    return jax.core.ShapedArray((), int)


@ConstAdder.register_primitive(add_3)
def handle_add_3(self, x):
    return x + scalar


class TestHigherOrderPrimitiveRegistrations:  # pylint: disable=too-many-public-methods


    def test_qnode(self):
        """Test transforming qnodes."""

        class AddNoise(PlxprInterpreter):
            def interpret_operation(self, op):
                new_op = op._unflatten(*op._flatten())
                if isinstance(new_op, Operator2):
                    # ``Operator2`` pytree reconstruction happens with capture paused, so the
                    # reconstructed op has to be explicitly bound into the surrounding trace.
                    new_op._bind_primitive()
                _ = [qp.RX(0.1, w) for w in op.wires]
                return new_op

        dev = qp.device("flagquantum.qubit", wires=1)

        @AddNoise()
        @qp.qnode(dev, diff_method="backprop", grad_on_execution=False)
        def f():
            qp.I(0)
            qp.I(0)
            return qp.probs(wires=0)

        jaxpr = jax.make_jaxpr(f)()
        assert jaxpr.eqns[0].primitive == qnode_prim
        inner_jaxpr = jaxpr.eqns[0].params["qfunc_jaxpr"]

        assert len(inner_jaxpr.eqns) == 5
        assert_eqn_matches_op(inner_jaxpr.eqns[0], qp.I)
        assert_eqn_matches_op(inner_jaxpr.eqns[2], qp.I)
        assert_eqn_matches_op(inner_jaxpr.eqns[1], qp.RX)
        assert_eqn_matches_op(inner_jaxpr.eqns[3], qp.RX)

        assert jaxpr.eqns[0].params["execution_config"].gradient_method == "backprop"
        assert jaxpr.eqns[0].params["execution_config"].grad_on_execution is False
        assert jaxpr.eqns[0].params["device"] == dev


    def test_qnode_consts(self):
        """Test the higher order qnode registration propagates consts correctly."""

        dev = qp.device("flagquantum.qubit", wires=1)

        @qp.qnode(dev, diff_method="backprop", grad_on_execution=False)
        def f():
            theta = add_3.bind(0)
            qp.Rot(1, theta, 1, 0)
            qp.I(0)
            return qp.probs(wires=0)

        jaxpr = jax.make_jaxpr(f)()
        assert len(jaxpr.consts) == 0
        assert len(jaxpr.eqns[0].params["qfunc_jaxpr"].constvars) == 0

        jaxpr2 = jax.make_jaxpr(ConstAdder()(f))()
        assert jaxpr2.consts == [scalar]
        assert len(jaxpr2.eqns[0].params["qfunc_jaxpr"].constvars) == 1


    @pytest.mark.parametrize("grad_f", (qp.grad, qp.jacobian, qp.value_and_grad))
    def test_grad_and_jac(self, grad_f):
        """Test interpreters can handle grad, jac, and value_and_grad HOP's."""

        @SimplifyInterpreter()
        def f(x):
            @qp.qnode(qp.device("flagquantum.qubit", wires=2))
            def circuit(y):
                _ = qp.RX(y, 0) ** 2
                return qp.expval(qp.Z(0) + qp.Z(0))

            return grad_f(circuit)(x)

        jaxpr = jax.make_jaxpr(f)(0.5)

        if grad_f == qp.value_and_grad:
            prim = qp.capture.primitives.value_and_grad_prim
        else:
            prim = qp.capture.primitives.jacobian_prim
        assert jaxpr.eqns[0].primitive == prim
        if grad_f != qp.value_and_grad:
            assert jaxpr.eqns[0].params["scalar_out"] == (grad_f == qp.grad)
        grad_jaxpr = jaxpr.eqns[0].params["jaxpr"]
        qfunc_jaxpr = grad_jaxpr.eqns[0].params["qfunc_jaxpr"]
        assert_eqn_matches_op(qfunc_jaxpr.eqns[1], qp.RX)  # eqn 0 is mul
        assert_eqn_matches_op(qfunc_jaxpr.eqns[2], qp.Z)
        assert qfunc_jaxpr.eqns[3].primitive == qp.ops.SProd._primitive


    def test_vjp(self):
        """Test interpreters can handle the vjp primitive.."""

        @SimplifyInterpreter()
        def f(x):
            @qp.qnode(qp.device("flagquantum.qubit", wires=2))
            def circuit(y):
                _ = qp.RX(y, 0) ** 2
                return qp.expval(qp.Z(0) + qp.Z(0))

            return qp.vjp(circuit, (x,), (1.0,))

        jaxpr = jax.make_jaxpr(f)(0.5)

        assert jaxpr.eqns[0].primitive == qp.capture.primitives.vjp_prim
        vjp_jaxpr = jaxpr.eqns[0].params["jaxpr"]
        qfunc_jaxpr = vjp_jaxpr.eqns[0].params["qfunc_jaxpr"]
        assert_eqn_matches_op(qfunc_jaxpr.eqns[1], qp.RX)  # eqn 0 is mul
        assert_eqn_matches_op(qfunc_jaxpr.eqns[2], qp.Z)
        assert qfunc_jaxpr.eqns[3].primitive == qp.ops.SProd._primitive


    def test_jvp(self):
        """Test interpreters can handle the jvp primitive.."""

        @SimplifyInterpreter()
        def f(x):
            @qp.qnode(qp.device("flagquantum.qubit", wires=2))
            def circuit(y):
                _ = qp.RX(y, 0) ** 2
                return qp.expval(qp.Z(0) + qp.Z(0))

            return qp.jvp(circuit, (x,), (1.0,))

        jaxpr = jax.make_jaxpr(f)(0.5)

        assert jaxpr.eqns[0].primitive == qp.capture.primitives.jvp_prim
        jvp_jaxpr = jaxpr.eqns[0].params["jaxpr"]
        qfunc_jaxpr = jvp_jaxpr.eqns[0].params["qfunc_jaxpr"]
        assert_eqn_matches_op(qfunc_jaxpr.eqns[1], qp.RX)  # eqn 0 is mul
        assert_eqn_matches_op(qfunc_jaxpr.eqns[2], qp.Z)
        assert qfunc_jaxpr.eqns[3].primitive == qp.ops.SProd._primitive


    @pytest.mark.parametrize("grad_f", (qp.grad, qp.jacobian))
    def test_grad_and_jac_consts(self, grad_f):
        """Test interpreters can handle grad and jacobian HOP's and propagate consts correctly."""

        @SimplifyInterpreter()
        def f(x):
            @qp.qnode(qp.device("flagquantum.qubit", wires=2))
            def circuit(y):
                theta = add_3.bind(0)
                qp.Rot(y, theta, y, 0)
                return qp.expval(qp.Z(0) + qp.Z(0))

            return grad_f(circuit)(x)

        jaxpr = jax.make_jaxpr(f)(0.5)
        assert len(jaxpr.consts) == 0
        assert len(jaxpr.eqns[0].params["jaxpr"].constvars) == 0

        jaxpr2 = jax.make_jaxpr(ConstAdder()(f))(0.5)
        assert jaxpr2.consts == [scalar]
        assert len(jaxpr2.eqns[0].params["jaxpr"].constvars) == 1


    def test_vjp_consts(self):
        """Test interpreters can handle vjp HOP's and propagate consts correctly."""

        @SimplifyInterpreter()
        def f(x):
            @qp.qnode(qp.device("flagquantum.qubit", wires=2))
            def circuit(y):
                theta = add_3.bind(0)
                qp.Rot(y, theta, y, 0)
                return qp.expval(qp.Z(0) + qp.Z(0))

            return qp.vjp(circuit, (x,), (1.0,))

        jaxpr = jax.make_jaxpr(f)(0.5)
        assert len(jaxpr.consts) == 0
        assert len(jaxpr.eqns[0].params["jaxpr"].constvars) == 0

        jaxpr2 = jax.make_jaxpr(ConstAdder()(f))(0.5)
        assert jaxpr2.consts == [scalar]
        assert len(jaxpr2.eqns[0].params["jaxpr"].constvars) == 0
        assert jaxpr2.eqns[0].params["argnums"] == (1,)  # shifted by one


    def test_value_and_grad_consts(self):
        """Test interpreters can handle value_and_grad HOP's and propagate consts correctly."""

        @SimplifyInterpreter()
        def f(x):
            @qp.qnode(qp.device("flagquantum.qubit", wires=2))
            def circuit(y):
                theta = add_3.bind(0)
                qp.Rot(y, theta, y, 0)
                return qp.expval(qp.Z(0) + qp.Z(0))

            return qp.value_and_grad(circuit)(x)

        jaxpr = jax.make_jaxpr(f)(0.5)
        assert len(jaxpr.consts) == 0
        assert len(jaxpr.eqns[0].params["jaxpr"].constvars) == 0

        jaxpr2 = jax.make_jaxpr(ConstAdder()(f))(0.5)
        assert jaxpr2.consts == [scalar]
        assert len(jaxpr2.eqns[0].params["jaxpr"].constvars) == 0
        assert jaxpr2.eqns[0].params["argnums"] == (1,)  # shifted by one


    def test_jvp_consts(self):
        """Test interpreters can handle jvp HOP's and propagate consts correctly."""

        @SimplifyInterpreter()
        def f(x):
            @qp.qnode(qp.device("flagquantum.qubit", wires=2))
            def circuit(y):
                theta = add_3.bind(0)
                qp.Rot(y, theta, y, 0)
                return qp.expval(qp.Z(0) + qp.Z(0))

            return qp.jvp(circuit, (x,), (1.0,))

        jaxpr = jax.make_jaxpr(f)(0.5)
        assert len(jaxpr.consts) == 0
        assert len(jaxpr.eqns[0].params["jaxpr"].constvars) == 0

        jaxpr2 = jax.make_jaxpr(ConstAdder()(f))(0.5)
        assert jaxpr2.consts == [scalar]
        assert len(jaxpr2.eqns[0].params["jaxpr"].constvars) == 0
        assert jaxpr2.eqns[0].params["argnums"] == (1,)  # shifted by one
