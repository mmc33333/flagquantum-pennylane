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
This submodule tests transforms with program capture
"""


import pytest


from pennylane.core.transforms import CompilePipeline


jax = pytest.importorskip("jax")


import pennylane as qp
from pennylane.capture.primitives import qnode_prim, transform_prim
from pennylane.testing import assert_eqn_matches_op
from pennylane.transforms.core import transform


pytestmark = [pytest.mark.jax, pytest.mark.capture]


@transform
# pylint: disable-next=unused-argument
def z_to_hadamard(tape, dummy_arg1, dummy_arg2, dummy_kwarg1=None, dummy_kwarg2=None):
    """Transform that converts Z gates to H gates."""
    new_ops = [qp.H(wires=op.wires) if isinstance(op, qp.Z) else op for op in tape.operations]
    return [tape.copy(operations=new_ops)], lambda res: res[0]


class TestCaptureTransforms:
    """Tests to verify that transforms are captured correctly."""


    @pytest.mark.usefixtures("enable_disable_dynamic_shapes")
    @pytest.mark.parametrize(
        "kwargs",
        [{"x": 0.5}, {"offset": 0.25, "x": 0.5}],
        ids=["keyword", "keyword_only"],
    )
    def test_transform_qnode_keyword_args(self, kwargs):
        """Test transformed QNode keyword inputs with dynamic-shape staging enabled."""

        @qp.transforms.cancel_inverses
        @qp.qnode(qp.device("flagquantum.qubit", wires=1))
        def circuit(x, *, offset=0.0):
            qp.RX(x + offset, wires=0)
            return qp.probs()

        jaxpr = jax.make_jaxpr(circuit)(**kwargs)

        assert jaxpr.eqns[0].primitive == transform_prim
        assert jaxpr.eqns[0].invars == jaxpr.jaxpr.invars


    def test_transform_qnode_capture(self):
        """Test that a transformed QNode is captured correctly."""
        dev = qp.device("flagquantum.qubit", wires=2)

        @qp.qnode(dev)
        def func(x):
            qp.RX(x, 0)
            return qp.expval(qp.Z(0))

        args = (1.5,)
        targs = (0, 1)
        tkwargs = {"dummy_kwarg1": "foo", "dummy_kwarg2": "bar"}

        transformed_func = z_to_hadamard(func, *targs, **tkwargs)

        jaxpr = jax.make_jaxpr(transformed_func)(*args)
        assert (transform_eqn := jaxpr.eqns[0]).primitive == transform_prim

        qnode_jaxpr = transform_eqn.params["inner_jaxpr"]
        assert transform_eqn.params["transform"] == z_to_hadamard
        assert qnode_jaxpr.eqns[0].primitive == qnode_prim

        qnode = qnode_jaxpr.eqns[0].params["qnode"]
        expected_program = CompilePipeline()
        expected_program.add_transform(z_to_hadamard, *targs, **tkwargs)
        # Manually change targs from tuple to list
        expected_program[0]._args = tuple(targs)
        assert qnode.compile_pipeline == expected_program

        qfunc_jaxpr = qnode_jaxpr.eqns[0].params["qfunc_jaxpr"]
        expected_jaxpr = jax.make_jaxpr(func)(*args).eqns[0].params["qfunc_jaxpr"]
        for eqn1, eqn2 in zip(qfunc_jaxpr.eqns, expected_jaxpr.eqns, strict=True):
            assert eqn1.primitive == eqn2.primitive


    def test_higher_order_primitives(self):
        """Test that transforms are captured correctly when used with higher-order primitives."""
        dev = qp.device("flagquantum.qubit", wires=5)

        targs = (0, 1)
        tkwargs = {"dummy_kwarg1": "foo", "dummy_kwarg2": "bar"}

        @qp.qnode(dev)
        def f():
            @z_to_hadamard(dummy_arg1=targs[0], dummy_arg2=targs[1], **tkwargs)
            @qp.for_loop(3)
            def g(i):
                qp.X(i)
                qp.X(i)

            g()
            return qp.expval(qp.Z(0))

        jaxpr = jax.make_jaxpr(f)()
        assert jaxpr.eqns[0].primitive == qnode_prim

        qfunc_jaxpr = jaxpr.eqns[0].params["qfunc_jaxpr"]
        assert qfunc_jaxpr.eqns[0].primitive == transform_prim
        assert qfunc_jaxpr.eqns[0].params["transform"] == z_to_hadamard

        loop_jaxpr = qfunc_jaxpr.eqns[0].params["inner_jaxpr"]
        assert loop_jaxpr.eqns[0].primitive == qp.capture.primitives.for_loop_prim

        loop_body_jaxpr = loop_jaxpr.eqns[0].params["jaxpr_body_fn"]
        assert_eqn_matches_op(loop_body_jaxpr.eqns[0], qp.X)
        assert_eqn_matches_op(loop_body_jaxpr.eqns[1], qp.X)

        assert_eqn_matches_op(qfunc_jaxpr.eqns[1], qp.Z)
        assert qfunc_jaxpr.eqns[2].primitive == qp.measurements.ExpectationMP._obs_primitive
