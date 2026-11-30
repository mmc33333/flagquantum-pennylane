# Copyright 2018-2021 Xanadu Quantum Technologies Inc.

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
Unit tests for the qp.map_wires function
"""


import pytest


import pennylane as qp


from pennylane.ops import Prod
from pennylane.wires import Wires


def build_op():
    """Return function to build nested operator."""

    return qp.prod(
        qp.RX(1, 0) ** 1,
        qp.RY(1, 1),
        qp.prod(qp.adjoint(qp.PauliX(2)), qp.RZ(1, 3)),
        qp.RX(1, 4),
    )


wire_map = {0: 4, 1: 3, 3: 1, 4: 0}


mapped_op = qp.prod(
    qp.RX(1, 4) ** 1,
    qp.RY(1, 3),
    qp.prod(qp.adjoint(qp.PauliX(2)), qp.RZ(1, 1)),
    qp.RX(1, 0),
)


class TestMapWiresQNodes:  # pylint: disable=too-few-public-methods
    """Tests for the qp.map_wires method used with qnodes."""


    def test_map_wires_qnode(self):
        """Test the map_wires method with a qnode."""
        dev = qp.device("flagquantum.qubit", wires=5)

        @qp.qnode(dev)
        def qnode():
            build_op()
            return qp.expval(qp.prod(qp.PauliX(0), qp.PauliY(1), qp.PauliZ(2)))

        mapped_obs = qp.prod(qp.PauliX(4), qp.PauliY(3), qp.PauliZ(2))

        m_qnode = qp.map_wires(qnode, wire_map=wire_map)
        assert m_qnode() == qnode()
        m_tape = qp.workflow.construct_tape(m_qnode)()
        assert len(m_tape) == 2

        m_op = m_tape.operations
        m_obs = m_tape.observables
        qp.assert_equal(m_op[0], mapped_op)
        qp.assert_equal(m_obs[0], mapped_obs)


class TestMapWiresCallables:
    """Tests for the qp.map_wires method used with callables."""


    def test_map_wires_qfunc(self):
        """Test the map_wires method with a qfunc."""
        dev = qp.device("flagquantum.qubit", wires=5)

        def qfunc():
            build_op()
            qp.prod(qp.PauliX(0), qp.PauliY(1))
            return qp.probs(wires=0), qp.probs(wires=1)

        m_qfunc = qp.map_wires(qfunc, wire_map=wire_map)
        mapped_op_2 = qp.prod(qp.PauliX(4), qp.PauliY(3))
        qnode = qp.QNode(qfunc, dev)
        m_qnode = qp.QNode(m_qfunc, dev)
        m_tape = qp.workflow.construct_tape(m_qnode)()

        assert qp.math.allclose(m_qnode(), qnode())
        assert len(m_tape) == 4
        m_ops = m_tape.operations
        assert isinstance(m_ops[0], Prod)
        assert isinstance(m_ops[1], Prod)
        qp.assert_equal(m_ops[0], mapped_op)
        qp.assert_equal(m_ops[1], mapped_op_2)
        assert m_tape.observables[0].wires == Wires(wire_map[0])
        assert m_tape.observables[1].wires == Wires(wire_map[1])


    @pytest.mark.jax
    def test_jitting_simplified_qfunc(self):
        """Test that we can jit qnodes that have a mapped quantum function."""

        import jax

        @jax.jit
        @qp.map_wires(wire_map=wire_map)
        @qp.qnode(qp.device("flagquantum.qubit", wires=5))
        def circuit(x):
            qp.adjoint(qp.RX(x, wires=0))
            _ = qp.PauliX(0) ** 2
            return qp.expval(qp.PauliY(0))

        x = jax.numpy.array(4 * jax.numpy.pi + 0.1)
        res = circuit(x)
        assert qp.math.allclose(res, jax.numpy.sin(x))

        grad = jax.grad(circuit)(x)
        assert qp.math.allclose(grad, jax.numpy.cos(x))
