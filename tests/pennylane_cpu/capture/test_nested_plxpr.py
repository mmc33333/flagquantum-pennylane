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
Tests for capturing nested plxpr.
"""


import pytest


import pennylane as qp


pytestmark = [pytest.mark.jax, pytest.mark.capture]


jax = pytest.importorskip("jax")


from pennylane.capture.primitives import adjoint_transform_prim, ctrl_transform_prim, operator_p


from pennylane.testing import assert_eqn_matches_op


class TestAdjointQfunc:
    """Tests for the adjoint transform."""


    def test_adjoint_grad(self):
        """Test that adjoint differentiated with grad can be captured."""
        from pennylane.capture.primitives import jacobian_prim, qnode_prim

        @qp.grad
        @qp.qnode(qp.device("flagquantum.qubit", wires=1))
        def workflow(x):
            qp.adjoint(qp.RX)(x + 0.3, 0)
            return qp.expval(qp.Z(0))

        plxpr = jax.make_jaxpr(workflow)(0.5)

        assert len(plxpr.eqns) == 1
        grad_eqn = plxpr.eqns[0]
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
        assert grad_eqn.params["n_consts"] == 0
        assert grad_eqn.params["method"] == "auto"
        assert grad_eqn.params["h"] == 1e-6
        assert len(grad_eqn.params["jaxpr"].eqns) == 1

        qnode_eqn = grad_eqn.params["jaxpr"].eqns[0]
        assert qnode_eqn.primitive == qnode_prim
        adjoint_eqn = qnode_eqn.params["qfunc_jaxpr"].eqns[1]
        assert adjoint_eqn.primitive == adjoint_transform_prim
        assert_eqn_matches_op(adjoint_eqn.params["jaxpr"].eqns[0], qp.RX)


class TestCtrlQfunc:
    """Tests for the ctrl primitive."""


    def test_ctrl_grad(self):
        """Test that ctrl differentiated with grad can be captured."""
        from pennylane.capture.primitives import jacobian_prim, qnode_prim

        @qp.grad
        @qp.qnode(qp.device("flagquantum.qubit", wires=2))
        def workflow(x):
            qp.Hadamard(1)
            qp.ctrl(qp.RX, control=1)(x + 0.3, 0)
            return qp.expval(qp.Z(0))

        plxpr = jax.make_jaxpr(workflow)(0.5)

        assert len(plxpr.eqns) == 1
        grad_eqn = plxpr.eqns[0]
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
        assert grad_eqn.params["n_consts"] == 0
        assert grad_eqn.params["method"] == "auto"
        assert grad_eqn.params["h"] == 1e-6
        assert len(grad_eqn.params["jaxpr"].eqns) == 1

        qnode_eqn = grad_eqn.params["jaxpr"].eqns[0]
        assert qnode_eqn.primitive == qnode_prim
        ctrl_eqn = qnode_eqn.params["qfunc_jaxpr"].eqns[2]
        assert ctrl_eqn.primitive == ctrl_transform_prim
        assert_eqn_matches_op(ctrl_eqn.params["jaxpr"].eqns[0], qp.RX)
