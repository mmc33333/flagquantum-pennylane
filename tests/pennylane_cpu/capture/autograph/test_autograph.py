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

"""PyTests for the integration between AutoGraph and PennyLane for the
source-to-source transformation feature."""


from functools import partial


import numpy as np
import pytest
from malt.core import converter


import pennylane as qp
from pennylane import grad, jacobian, measure
from pennylane.capture.autograph.transformer import (
    NESTED_OPTIONS,
    STANDARD_OPTIONS,
    TOPLEVEL_OPTIONS,
    TRANSFORMER,
    PennyLaneTransformer,
    autograph_source,
    disable_autograph,
    run_autograph,
)


pytestmark = pytest.mark.capture


jax = pytest.importorskip("jax")


from pennylane.testing import assert_eqn_matches_op, extract_all_primitives


check_cache = TRANSFORMER.has_cache


class TestPennyLaneTransformer:
    """Tests for the PennyLane child class of the diastatic-malt PytoPy transformer"""


    def test_transform_on_qnode(self):
        """Test the transform method on a QNode updates the qnode.func"""
        transformer = PennyLaneTransformer()
        user_context = converter.ProgramContext(TOPLEVEL_OPTIONS)

        @qp.qnode(qp.device("flagquantum.qubit", wires=3))
        def circ(x):
            qp.RX(x, 0)
            return qp.expval(qp.Z(0))

        new_circ, _, _ = transformer.transform(circ, user_context)
        assert "inner_factory.<locals>.ag__circ" in str(new_circ.func)


class TestIntegration:  # pylint: disable=too-many-public-methods
    """Test that the autograph transformations trigger correctly in different settings."""


    def test_qnode(self):
        """Test autograph on a QNode."""

        @qp.qnode(qp.device("flagquantum.qubit", wires=1))
        def circ(x: float):
            qp.RY(x, wires=0)
            return qp.expval(qp.PauliZ(0))

        ag_fn = run_autograph(circ)

        assert hasattr(ag_fn, "ag_unconverted")
        assert check_cache(circ.func)


    def test_indirect_qnode(self):
        """Test autograph on a QNode called from within a classical function."""

        @qp.qnode(qp.device("flagquantum.qubit", wires=1))
        def inner(x):
            qp.RY(x, wires=0)
            return qp.expval(qp.PauliZ(0))

        def fn(x: float):
            return inner(x)

        ag_fn = run_autograph(fn)
        # if we don't make_jaxpr, the inner function isn't found in the TRANSFORMER cache,
        # and we can't get the source for the inner function
        _ = jax.make_jaxpr(ag_fn)(2)

        assert hasattr(ag_fn, "ag_unconverted")
        assert check_cache(fn)
        assert check_cache(inner.func)


    def test_multiple_qnode(self):
        """Test autograph on multiple QNodes called from different classical functions."""

        @qp.qnode(qp.device("flagquantum.qubit", wires=1))
        def inner1(x):
            qp.RY(x, wires=0)
            return qp.expval(qp.PauliZ(0))

        @qp.qnode(qp.device("flagquantum.qubit", wires=1))
        def inner2(x):
            qp.RX(x, wires=0)
            return qp.expval(qp.PauliZ(0))

        def fn(x: float):
            return inner1(x) + inner2(x)

        ag_fn = run_autograph(fn)
        # if we don't make_jaxpr, the inner function isn't found in the TRANSFORMER cache,
        # and we can't get the source for the inner function
        _ = jax.make_jaxpr(ag_fn)(2)

        assert hasattr(ag_fn, "ag_unconverted")
        assert check_cache(fn)
        assert check_cache(inner1.func)
        assert check_cache(inner2.func)


    def test_adjoint_of_operator_instance(self):
        """Test that the adjoint of an operator successfully passes through autograph"""

        @qp.qnode(qp.device("flagquantum.qubit", wires=2))
        def circ():
            qp.adjoint(qp.X(0))
            return qp.expval(qp.Z(0))

        plxpr = qp.capture.make_plxpr(circ, autograph=True)()
        inner_jaxpr = plxpr.eqns[0].params["qfunc_jaxpr"]
        assert_eqn_matches_op(inner_jaxpr.eqns[0], qp.X)
        assert inner_jaxpr.eqns[0].params["adjoint"] is True


    def test_adjoint_of_operator_type(self):
        """Test that the adjoint of an operator successfully passes through autograph"""

        @qp.qnode(qp.device("flagquantum.qubit", wires=2))
        def circ():
            qp.adjoint(qp.X)(0)
            return qp.expval(qp.Z(0))

        plxpr = qp.capture.make_plxpr(circ, autograph=True)()
        inner_jaxpr = plxpr.eqns[0].params["qfunc_jaxpr"]
        adjoint_transform = inner_jaxpr.eqns[0]
        assert adjoint_transform.primitive.name == "adjoint_transform"
        jaxpr_inside_adjoint = adjoint_transform.params["jaxpr"]
        assert len(jaxpr_inside_adjoint.eqns) == 1
        assert_eqn_matches_op(jaxpr_inside_adjoint.eqns[0], qp.X)


    def test_adjoint_no_argument(self):
        """Test that passing no argument to qp.adjoint raises an error."""
        dev = qp.device("flagquantum.qubit", wires=2)

        @qp.qnode(dev)
        def circ():
            qp.adjoint()
            return qp.probs(wires=0)

        with pytest.raises(ValueError, match="adjoint requires at least one argument"):
            _ = qp.capture.make_plxpr(circ, autograph=True)()


    def test_adjoint_wrong_argument(self):
        """Test that passing an invalid argument to qp.adjoint raises an error."""
        dev = qp.device("flagquantum.qubit", wires=2)

        @qp.qnode(dev)
        def circ():
            qp.adjoint(3)
            return qp.probs(wires=0)

        with pytest.raises(
            ValueError, match="First argument to adjoint must be callable or an Operation"
        ):
            _ = qp.capture.make_plxpr(circ, autograph=True)()


    @pytest.mark.parametrize(
        "func1, func2, prim1, prim2",
        [
            (qp.adjoint, partial(qp.ctrl, control=0), "adjoint_transform", "ctrl_transform"),
            (partial(qp.ctrl, control=0), qp.adjoint, "ctrl_transform", "adjoint_transform"),
            (qp.adjoint, qp.adjoint, "adjoint_transform", "adjoint_transform"),
            (
                partial(qp.ctrl, control=0),
                partial(qp.ctrl, control=1),
                "ctrl_transform",
                "ctrl_transform",
            ),
        ],
    )
    def test_nested_adjoint_ctrl(self, func1, func2, prim1, prim2):
        """Test that nested adjoint and ctrl successfully pass through autograph"""

        # Build the nested operator
        op = func2(qp.X)
        final_op = func1(op)

        @qp.qnode(qp.device("flagquantum.qubit", wires=3))
        def circ():
            final_op(wires=2)
            return qp.state()

        plxpr = qp.capture.make_plxpr(circ, autograph=True)()
        qfunc_jaxpr = plxpr.eqns[0].params["qfunc_jaxpr"]
        hop_outer = qfunc_jaxpr.eqns[0].primitive
        hop_inner = qfunc_jaxpr.eqns[0].params["jaxpr"].eqns[0].primitive
        assert str(hop_outer) == prim1
        assert str(hop_inner) == prim2


    def test_ctrl_of_operator_instance(self):
        """Test that controlled operators successfully pass through autograph"""

        @qp.qnode(qp.device("flagquantum.qubit", wires=4))
        def circ():
            qp.H(0)
            qp.ctrl(qp.Y(1), control=[2, 3])
            return qp.state()

        plxpr = qp.capture.make_plxpr(circ, autograph=True)()
        inner_jaxpr = plxpr.eqns[0].params["qfunc_jaxpr"]
        assert_eqn_matches_op(inner_jaxpr.eqns[1], qp.Y)
        assert inner_jaxpr.eqns[1].params["n_ctrls"] == 2


    def test_ctrl_of_operator_type(self):
        """Test that controlled operators successfully pass through autograph"""

        @qp.qnode(qp.device("flagquantum.qubit", wires=2))
        def circ():
            qp.H(0)
            qp.ctrl(qp.X, control=0)(1)
            return qp.state()

        plxpr = qp.capture.make_plxpr(circ, autograph=True)()
        inner_jaxpr = plxpr.eqns[0].params["qfunc_jaxpr"]
        ctrl_transform = inner_jaxpr.eqns[1]
        assert ctrl_transform.primitive.name == "ctrl_transform"
        jaxpr_inside_ctrl = ctrl_transform.params["jaxpr"]
        assert len(jaxpr_inside_ctrl.eqns) == 1
        assert_eqn_matches_op(jaxpr_inside_ctrl.eqns[0], qp.X)


    def test_ctrl_no_argument(self):
        """Test that passing no argument to qp.ctrl raises an error."""
        dev = qp.device("flagquantum.qubit", wires=2)

        @qp.qnode(dev)
        def circ():
            qp.ctrl()
            return qp.probs(wires=0)

        with pytest.raises(ValueError, match="ctrl requires at least one argument"):
            _ = qp.capture.make_plxpr(circ, autograph=True)()


    def test_ctrl_wrong_argument(self):
        """Test that passing an invalid argument to qp.ctrl raises an error."""
        dev = qp.device("flagquantum.qubit", wires=2)

        @qp.qnode(dev)
        def circ():
            qp.ctrl(3)
            return qp.probs(wires=0)

        with pytest.raises(
            ValueError, match="First argument to ctrl must be callable or an Operation"
        ):
            _ = qp.capture.make_plxpr(circ, autograph=True)()


    def test_adjoint_wrapper(self):
        """Test conversion is happening successfully on functions wrapped with 'adjoint'."""

        def inner(x):
            if x > 0:
                qp.I(wires=0)  # Test will only pass if this is hit
            else:
                qp.RY(x, wires=0)
            qp.RY(x, wires=0)

        @qp.qnode(qp.device("flagquantum.qubit", wires=1))
        def circ(x: float):
            inner(x * 2)
            qp.adjoint(inner)(x)
            return qp.probs()

        ag_fn = run_autograph(circ)
        # if we don't make_jaxpr, the inner function isn't found in the TRANSFORMER cache,
        # and we can't get the source for the inner function
        _ = jax.make_jaxpr(ag_fn)(2)

        assert hasattr(ag_fn, "ag_unconverted")
        assert check_cache(circ.func)
        assert check_cache(inner)


    def test_ctrl_wrapper(self):
        """Test conversion is happening successfully on functions wrapped with 'ctrl'."""

        def inner(x):
            if x == np.pi:
                qp.I(wires=0)  # Test will only pass if this is hit
            else:
                qp.RX(x, wires=0)
            qp.RY(x, wires=0)

        @qp.qnode(qp.device("flagquantum.qubit", wires=2))
        def circ(x: float):
            qp.PauliX(1)
            qp.ctrl(inner, control=1)(x)
            return qp.probs()

        ag_fn = run_autograph(circ)
        # if we don't make_jaxpr, the inner function isn't found in the TRANSFORMER cache,
        # and we can't get the source for the inner function
        _ = jax.make_jaxpr(ag_fn)(2)

        assert hasattr(ag_fn, "ag_unconverted")
        assert check_cache(circ.func)
        assert check_cache(inner)


    def test_tape_transform(self):
        """Test if tape transform is applied when autograph is on."""

        dev = qp.device("flagquantum.qubit", wires=1)

        @qp.transform
        def my_quantum_transform(tape):
            raise NotImplementedError

        @my_quantum_transform
        @qp.qnode(dev)
        def circuit(x):
            qp.RY(x, wires=0)
            qp.RX(x, wires=0)
            return qp.expval(qp.PauliZ(0))

        ag_fn = run_autograph(circuit)

        with pytest.raises(NotImplementedError):
            ag_fn(0.5)


    @pytest.mark.xfail(
        strict=False,
        reason="MCM one shot not currently supported with program capture. See sc-83580.",
    )
    def test_mcm_one_shot(self, seed):
        """Test if mcm one-shot miss transforms."""
        dev = qp.device("flagquantum.qubit", wires=5, seed=seed)

        @qp.set_shots(20)
        @qp.qnode(dev, mcm_method="one-shot", postselect_mode="hw-like")
        def circ(x):
            qp.RX(x, wires=0)
            measure(0, postselect=1)
            return qp.sample(wires=0)

        ag_fn = run_autograph(circ)
        # If transforms are missed, the output will be all ones.
        assert not np.all(ag_fn(0.9) == 1)

        assert hasattr(ag_fn, "ag_unconverted")
        assert check_cache(circ.func)


class TestCodePrinting:
    """Test that the transformed source code can be printed in different settings."""


    def test_qnode(self):
        """Test printing on a QNode."""

        @qp.qnode(qp.device("flagquantum.qubit", wires=1))
        def fn(x: float):
            qp.RY(x, wires=0)
            return qp.expval(qp.PauliZ(0))

        fn = run_autograph(fn)

        assert autograph_source(fn)


    def test_indirect_qnode(self):
        """Test printing on a QNode called from within a classical function."""

        @qp.qnode(qp.device("flagquantum.qubit", wires=1))
        def inner(x):
            qp.RY(x, wires=0)
            return qp.expval(qp.PauliZ(0))

        def fn(x: float):
            return inner(x)

        fn = run_autograph(fn)
        # if we don't make_jaxpr, the inner function isn't found in the TRANSFORMER cache,
        # and we can't get the source for the inner function
        _ = jax.make_jaxpr(fn)(2)

        assert "def ag__fn(x" in autograph_source(fn)
        assert "def ag__inner(x" in autograph_source(inner)


    def test_multiple_qnode(self):
        """Test printing on multiple QNodes called from different classical functions."""

        @qp.qnode(qp.device("flagquantum.qubit", wires=1))
        def inner1(x):
            qp.RY(x, wires=0)
            return qp.expval(qp.PauliZ(0))

        @qp.qnode(qp.device("flagquantum.qubit", wires=1))
        def inner2(x):
            qp.RX(x, wires=0)
            return qp.expval(qp.PauliZ(0))

        def fn(x: float):
            return inner1(x) + inner2(x)

        fn = run_autograph(fn)
        # if we don't make_jaxpr, the inner function isn't found in the TRANSFORMER cache,
        # and we can't get the source for the inner function
        _ = jax.make_jaxpr(fn)(2)

        assert "def ag__fn(x" in autograph_source(fn)
        assert "def ag__inner1(x" in autograph_source(inner1)
        assert "def ag__inner2(x" in autograph_source(inner2)
