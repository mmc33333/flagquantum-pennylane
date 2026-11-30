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
Tests for capturing differentiation into jaxpr.
"""


import pytest


import pennylane as qp


pytestmark = [pytest.mark.jax, pytest.mark.capture]


jax = pytest.importorskip("jax")


from pennylane.capture.primitives import jacobian_prim, qnode_prim
from pennylane.testing import assert_eqn_matches_op


jnp = jax.numpy


def diff_eqn_assertions(eqn, scalar_out, argnums=None, n_consts=0, fn=None):
    argnums = (0,) if argnums is None else argnums
    assert eqn.primitive == jacobian_prim
    assert set(eqn.params.keys()) == {
        "argnums",
        "n_consts",
        "jaxpr",
        "method",
        "h",
        "fn",
        "scalar_out",
    }
    assert eqn.params["argnums"] == tuple(argnums)
    assert eqn.params["n_consts"] == n_consts
    assert eqn.params["method"] == "auto"
    assert eqn.params["h"] == 1e-6
    assert eqn.params["scalar_out"] == scalar_out
    if fn:
        assert eqn.params["fn"] == fn


class TestGrad:
    """Tests for capturing `qp.grad`."""


    @pytest.mark.parametrize("diff_method", ("backprop", "parameter-shift"))
    def test_grad_of_simple_qnode(self, diff_method):
        """Test capturing the gradient of a simple qnode."""
        fdtype = jax.numpy.float64 if jax.config.jax_enable_x64 else jax.numpy.float32

        dev = qp.device("flagquantum.qubit", wires=2)

        @qp.qnode(dev, diff_method=diff_method)
        def circuit(x):
            qp.RX(x[0], wires=0)
            qp.RY(x[1] ** 2, wires=0)
            return qp.expval(qp.Z(0))

        g_circuit = qp.grad(circuit)

        x = jnp.array([0.5, 0.9])
        jaxpr = jax.make_jaxpr(g_circuit)(x)

        assert len(jaxpr.eqns) == 1  # grad equation
        assert jaxpr.in_avals == [jax.core.ShapedArray((2,), fdtype)]
        assert jaxpr.out_avals == [jax.core.ShapedArray((2,), fdtype)]

        grad_eqn = jaxpr.eqns[0]
        assert grad_eqn.invars[0].aval == jaxpr.in_avals[0]
        diff_eqn_assertions(grad_eqn, scalar_out=True, fn=circuit)
        grad_jaxpr = grad_eqn.params["jaxpr"]
        assert len(grad_jaxpr.eqns) == 1  # qnode equation

        qnode_eqn = grad_jaxpr.eqns[0]
        assert qnode_eqn.primitive == qnode_prim
        assert qnode_eqn.invars[0].aval == jaxpr.in_avals[0]

        qfunc_jaxpr = qnode_eqn.params["qfunc_jaxpr"]
        # Skipping a few equations related to indexing and preprocessing
        assert_eqn_matches_op(qfunc_jaxpr.eqns[2], qp.RX)
        assert_eqn_matches_op(qfunc_jaxpr.eqns[6], qp.RY)
        assert_eqn_matches_op(qfunc_jaxpr.eqns[7], qp.Z)
        # pylint: disable-next=protected-access
        assert qfunc_jaxpr.eqns[8].primitive == qp.measurements.ExpectationMP._obs_primitive

        assert len(qnode_eqn.outvars) == 1
        assert qnode_eqn.outvars[0].aval == jax.core.ShapedArray((), fdtype)

        assert len(grad_eqn.outvars) == 1
        assert grad_eqn.outvars[0].aval == jax.core.ShapedArray((2,), fdtype)


    @pytest.mark.parametrize("argnums", ([0, 1, 2], [0, 2], [1], 0))
    def test_grad_qnode_with_pytrees(self, argnums):
        """Test capturing the gradient of a qnode that uses Pytrees."""
        fdtype = jax.numpy.float64 if jax.config.jax_enable_x64 else jax.numpy.float32

        dev = qp.device("flagquantum.qubit", wires=2)

        @qp.qnode(dev, diff_method="backprop")
        def circuit(x, y, z):
            qp.RX(x["a"], wires=0)
            qp.RY(y, wires=0)
            qp.RZ(z[1][0], wires=0)
            return qp.expval(qp.X(0))

        dcircuit = qp.grad(circuit, argnums=argnums)
        x = {"a": 0.6, "b": 0.9}
        y = 0.6
        z = ({"c": 0.5}, [0.2, 0.3])

        jaxpr = jax.make_jaxpr(dcircuit)(x, y, z)

        assert len(jaxpr.eqns) == 1  # grad equation
        assert jaxpr.in_avals == [jax.core.ShapedArray((), fdtype, weak_type=True)] * 6
        argnums = (argnums,) if isinstance(argnums, int) else tuple(argnums)
        num_out_avals = 2 * (0 in argnums) + (1 in argnums) + 3 * (2 in argnums)
        assert jaxpr.out_avals == [jax.core.ShapedArray((), fdtype, weak_type=True)] * num_out_avals

        grad_eqn = jaxpr.eqns[0]
        assert all(invar.aval == in_aval for invar, in_aval in zip(grad_eqn.invars, jaxpr.in_avals))
        flat_argnums = tuple(
            [0, 1] * (0 in argnums) + [2] * (1 in argnums) + [3, 4, 5] * (2 in argnums)
        )
        diff_eqn_assertions(grad_eqn, scalar_out=True, argnums=flat_argnums, fn=circuit)
        grad_jaxpr = grad_eqn.params["jaxpr"]
        assert len(grad_jaxpr.eqns) == 1  # qnode equation


    @pytest.mark.usefixtures("enable_disable_dynamic_shapes")
    @pytest.mark.parametrize("same_dynamic_shape", (True, False))
    def test_grad_dynamic_shape_inputs(self, same_dynamic_shape):
        """Test that qp.grad can handle dynamic shapes"""

        @qp.qnode(qp.device("flagquantum.qubit", wires=4))
        def c(x, y):
            qp.RX(x, 0)
            qp.RY(y, 0)
            return qp.expval(qp.Z(0))

        def w(n):
            x = jnp.arange(n)
            if same_dynamic_shape:
                y = jnp.arange(n)
            else:
                y = jnp.arange(n + 1)
            return qp.grad(c, argnums=(0, 1))(x, y)

        jaxpr = jax.make_jaxpr(w)(2)
        grad_eqn = jaxpr.eqns[2] if same_dynamic_shape else jaxpr.eqns[3]
        assert grad_eqn.primitive == jacobian_prim

        shift = 1 if same_dynamic_shape else 2
        assert grad_eqn.params["argnums"] == (shift, shift + 1)
        assert len(grad_eqn.outvars) == 2
        assert grad_eqn.outvars[0].aval.shape == grad_eqn.invars[shift].aval.shape
        assert grad_eqn.outvars[1].aval.shape == grad_eqn.invars[shift + 1].aval.shape


class TestJacobian:
    """Tests for capturing `qp.jacobian`."""


    @pytest.mark.parametrize("diff_method", ("backprop", "parameter-shift"))
    def test_jacobian_of_simple_qnode(self, diff_method):
        """Test capturing the gradient of a simple qnode."""
        fdtype = jax.numpy.float64 if jax.config.jax_enable_x64 else jax.numpy.float32

        dev = qp.device("flagquantum.qubit", wires=2)

        # Note the decorator
        @qp.jacobian
        @qp.qnode(dev, diff_method=diff_method)
        def circuit(x):
            qp.RX(x[0], wires=0)
            qp.RY(x[1], wires=0)
            return qp.expval(qp.Z(0)), qp.probs(0)

        x = jnp.array([0.5, 0.9])

        jaxpr = jax.make_jaxpr(circuit)(x)

        assert len(jaxpr.eqns) == 1  # Jacobian equation
        assert jaxpr.in_avals == [jax.core.ShapedArray((2,), fdtype)]
        assert jaxpr.out_avals == [jax.core.ShapedArray(sh, fdtype) for sh in [(2,), (2, 2)]]

        jac_eqn = jaxpr.eqns[0]
        assert jac_eqn.invars[0].aval == jaxpr.in_avals[0]
        diff_eqn_assertions(jac_eqn, scalar_out=False)
        jac_jaxpr = jac_eqn.params["jaxpr"]
        assert len(jac_jaxpr.eqns) == 1  # qnode equation

        qnode_eqn = jac_jaxpr.eqns[0]
        assert qnode_eqn.primitive == qnode_prim
        assert qnode_eqn.invars[0].aval == jaxpr.in_avals[0]

        qfunc_jaxpr = qnode_eqn.params["qfunc_jaxpr"]
        # Skipping a few equations related to indexing
        assert_eqn_matches_op(qfunc_jaxpr.eqns[2], qp.RX)
        assert_eqn_matches_op(qfunc_jaxpr.eqns[5], qp.RY)
        assert_eqn_matches_op(qfunc_jaxpr.eqns[6], qp.Z)
        # pylint: disable-next=protected-access
        assert qfunc_jaxpr.eqns[7].primitive == qp.measurements.ExpectationMP._obs_primitive

        assert len(qnode_eqn.outvars) == 2
        assert qnode_eqn.outvars[0].aval == jax.core.ShapedArray((), fdtype)
        assert qnode_eqn.outvars[1].aval == jax.core.ShapedArray((2,), fdtype)

        assert [outvar.aval for outvar in jac_eqn.outvars] == jaxpr.out_avals


    @pytest.mark.usefixtures("enable_disable_dynamic_shapes")
    @pytest.mark.parametrize("same_dynamic_shape", (True, False))
    def test_jacobian_dynamic_shape_inputs(self, same_dynamic_shape):
        """Test that qp.jacobian can handle dynamic shapes"""

        @qp.qnode(qp.device("flagquantum.qubit", wires=4))
        def c(x, y):
            qp.RX(x, 0)
            qp.RY(y, 0)
            return qp.probs(wires=(0, 1))

        def w(n):
            x = jnp.arange(n)
            if same_dynamic_shape:
                y = jnp.arange(n)
            else:
                y = jnp.arange(n + 1)
            return qp.jacobian(c, argnums=(0, 1))(x, y)

        jaxpr = jax.make_jaxpr(w)(2)
        grad_eqn = jaxpr.eqns[2] if same_dynamic_shape else jaxpr.eqns[3]
        assert grad_eqn.primitive == jacobian_prim

        shift = 1 if same_dynamic_shape else 2
        assert grad_eqn.params["argnums"] == (shift, shift + 1)
        assert len(grad_eqn.outvars) == 2

        assert grad_eqn.outvars[0].aval.shape == (4, *grad_eqn.invars[shift].aval.shape)
        assert grad_eqn.outvars[1].aval.shape == (4, *grad_eqn.invars[shift + 1].aval.shape)
