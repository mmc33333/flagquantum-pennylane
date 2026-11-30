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
Tests for capturing conditionals into jaxpr.
"""


import numpy as np
import pytest


import pennylane as qp


pytestmark = [pytest.mark.jax, pytest.mark.capture]


jax = pytest.importorskip("jax")


from pennylane.capture.primitives import cond_prim
from pennylane.testing import assert_eqn_matches_op, extract_all_primitives, find_eqns


dev = qp.device("flagquantum.qubit", wires=3)


@qp.qnode(dev)
def circuit(pred):
    """Quantum circuit with only a true branch."""

    def true_fn():
        qp.RX(0.1, wires=0)

    qp.cond(pred > 0, true_fn)()
    return qp.expval(qp.Z(wires=0))


@qp.qnode(dev)
def circuit_branches(pred, arg1, arg2):
    """Quantum circuit with conditional branches."""

    qp.RX(0.10, wires=0)

    def true_fn(arg1, arg2):
        qp.RY(arg1, wires=0)
        qp.RX(arg2, wires=0)
        qp.RZ(arg1, wires=0)

    def false_fn(arg1, arg2):
        qp.RX(arg1, wires=0)
        qp.RX(arg2, wires=0)

    def elif_fn1(arg1, arg2):
        qp.RZ(arg2, wires=0)
        qp.RX(arg1, wires=0)

    qp.cond(pred > 0, true_fn, false_fn, elifs=(pred == -1, elif_fn1))(arg1, arg2)
    qp.RX(0.10, wires=0)
    return qp.expval(qp.Z(wires=0))


@qp.qnode(dev)
def circuit_with_returned_operator(pred, arg1, arg2):
    """Quantum circuit with conditional branches that return operators."""

    qp.RX(0.10, wires=0)

    def true_fn(arg1, arg2):  # pylint: disable=unused-argument
        qp.RY(arg1, wires=0)
        return 7, 4.6, qp.S(wires=0), True

    def false_fn(arg1, arg2):  # pylint: disable=unused-argument
        qp.RZ(arg2, wires=0)
        return 2, 2.2, qp.T(wires=0), False

    qp.cond(pred > 0, true_fn, false_fn)(arg1, arg2)
    qp.RX(0.10, wires=0)
    return qp.expval(qp.Z(wires=0))


@qp.qnode(dev)
def circuit_multiple_cond(tmp_pred, tmp_arg):
    """Quantum circuit with multiple dynamic conditional branches."""

    dyn_pred_1 = tmp_pred > 0
    arg = tmp_arg

    def true_fn_1(arg):
        qp.RX(arg, wires=0)
        return True

    def false_fn_1(arg):  # pylint: disable=unused-argument
        qp.RY(0.1, wires=0)
        return False

    def true_fn_2(arg):
        qp.RX(arg, wires=0)

    def false_fn_2(arg):  # pylint: disable=unused-argument
        qp.RY(0.1, wires=0)

    dyn_pred_2 = qp.cond(dyn_pred_1, true_fn_1, false_fn_1, elifs=())(arg)
    qp.cond(dyn_pred_2, true_fn_2, false_fn_2, elifs=())(arg)
    return qp.expval(qp.Z(0))


@qp.qnode(dev)
def circuit_with_consts(pred, arg):
    """Quantum circuit with jaxpr constants."""

    # these are captured as consts
    arg1 = arg
    arg2 = arg + 0.2
    arg3 = arg + 0.3
    arg4 = arg + 0.4
    arg5 = arg + 0.5
    arg6 = arg + 0.6

    def true_fn():
        qp.RX(arg1, 0)

    def false_fn():
        qp.RX(arg2, 0)
        qp.RX(arg3, 0)

    def elif_fn1():
        qp.RX(arg4, 0)
        qp.RX(arg5, 0)
        qp.RX(arg6, 0)

    qp.cond(pred > 0, true_fn, false_fn, elifs=((pred == 0, elif_fn1),))()

    return qp.expval(qp.Z(0))


class TestCondCircuits:
    """Tests for conditional quantum circuits."""


    @pytest.mark.parametrize("pred", [1, 0])
    def test_circuit(self, pred):
        """Test circuit with only a true branch."""

        args = [pred]
        jaxpr = jax.make_jaxpr(circuit)(*args)
        assert cond_prim in extract_all_primitives(jaxpr.jaxpr)


    def test_circuit_branches(self):
        """Test circuit with true, false, and elif branches."""

        args = [1, 0.5, 0.6]
        jaxpr = jax.make_jaxpr(circuit_branches)(*args)
        assert cond_prim in extract_all_primitives(jaxpr.jaxpr)


    def test_circuit_with_returned_operator_raises_error(self):
        """Test circuit with returned operators in the branches raises an error."""

        args = [1, 0.5, 0.6]
        with pytest.raises(
            ValueError, match="Operator2 instances cannot be returned from conditional branches"
        ):
            _ = jax.make_jaxpr(circuit_with_returned_operator)(*args)


    def test_circuit_multiple_cond(self):
        """Test circuit with returned operators in the branches."""

        args = [1, 0.5]
        jaxpr = jax.make_jaxpr(circuit_multiple_cond)(*args)
        assert cond_prim in extract_all_primitives(jaxpr.jaxpr)


    def test_circuit_consts(self):
        """Test circuit with jaxpr constants."""

        args = [1, 0.5]
        jaxpr = jax.make_jaxpr(circuit_with_consts)(*args)
        assert cond_prim in extract_all_primitives(jaxpr.jaxpr)


    @pytest.mark.xfail(strict=False)  # might pass if postselection equal to measurement
    @pytest.mark.parametrize("reset", [True, False])
    @pytest.mark.parametrize("postselect", [None, 0, 1])
    @pytest.mark.parametrize("shots", [None, 20])
    def test_mcm_predicate_execution(self, reset, postselect, shots, seed):
        """Test that QNodes executed with mid-circuit measurement predicates for
        qp.cond give correct results."""
        device = qp.device("flagquantum.qubit", wires=3, seed=jax.random.PRNGKey(seed))

        def true_fn(arg):
            qp.RX(arg, 0)

        def false_fn(arg):
            qp.RY(3 * arg, 0)

        @qp.set_shots(shots)
        @qp.qnode(device)
        def f(x, y):
            qp.RX(x, 0)
            m = qp.measure(0, reset=reset, postselect=postselect)

            qp.cond(m, true_fn, false_fn)(y)
            return qp.expval(qp.Z(0))

        params = [2.5, 4.0]
        res = f(*params)
        qp.capture.disable()
        expected = f(*params)

        assert np.allclose(res, expected), f"Expected {expected}, but got {res}"


    @pytest.mark.xfail(
        strict=False
    )  # currently using single branch statistics, sometimes gives good results
    @pytest.mark.parametrize("shots", [None, 300])
    @pytest.mark.parametrize(
        "params, expected",
        # The parameters used here will essentially apply a PauliX just before mid-circuit
        # measurements, each of which will trigger a different conditional block. Each
        # conditional block prepares basis states in different bases, so the expectation value
        # for the measured observables will vary accordingly.
        [
            ([np.pi, 0, 0], (1, 1 / np.sqrt(2), 0, 1 / np.sqrt(2))),  # true_fn, Hadamard basis
            ([0, np.pi, 0], (1 / np.sqrt(2), 1, 0, 0)),  # elif_fn1, PauliX basis
            ([0, 0, np.pi], (0, 0, 1, 0)),  # elif_fn2, PauliY basis
            ([0, 0, 0, 0], (1 / np.sqrt(2), 0, 0, 1)),  # false_fn, PauliZ basis
        ],
    )
    def test_mcm_predicate_execution_with_elifs(self, params, expected, shots, tol, seed):
        """Test that QNodes executed with mid-circuit measurement predicates for
        qp.cond give correct results when there are also elifs present."""
        device = qp.device("flagquantum.qubit", wires=5, seed=jax.random.PRNGKey(seed))

        def true_fn():
            # Adjoint Hadamard diagonalizing gates to get Hadamard basis state
            # pylint: disable-next=expression-not-assigned
            [qp.adjoint(op) for op in qp.Hadamard.compute_diagonalizing_gates(0)[::-1]]

        def elif_fn1():
            # Adjoint PauliX diagonalizing gates to get X basis state
            # pylint: disable-next=expression-not-assigned
            [qp.adjoint(op) for op in qp.X.compute_diagonalizing_gates(0)[::-1]]

        def elif_fn2():
            # Adjoint PauliY diagonalizing gates to get Y basis state
            # pylint: disable-next=expression-not-assigned
            [qp.adjoint(op) for op in qp.Y.compute_diagonalizing_gates(0)[::-1]]

        def false_fn():
            # Adjoint PauliZ diagonalizing gates to get Z basis state
            return

        @qp.set_shots(shots)
        @qp.qnode(device)
        def f(*x):
            qp.RX(x[0], 0)
            m1 = qp.measure(0, reset=True)
            qp.RX(x[1], 0)
            m2 = qp.measure(0, reset=True)
            qp.RX(x[2], 0)
            m3 = qp.measure(0, reset=True)

            qp.cond(m1, true_fn, false_fn, elifs=((m2, elif_fn1), (m3, elif_fn2)))()
            return (
                qp.expval(qp.Hadamard(0)),
                qp.expval(qp.X(0)),
                qp.expval(qp.Y(0)),
                qp.expval(qp.Z(0)),
            )

        res = f(*params)
        atol = tol if shots is None else 0.1

        assert np.allclose(res, expected, atol=atol, rtol=0), f"Expected {expected}, but got {res}"


    @pytest.mark.xfail(strict=False)  # single-branch-statistics only sometimes gives good results
    @pytest.mark.parametrize("upper_bound, arg", [(3, [0.1, 0.3, 0.5]), (2, [2, 7, 12])])
    def test_nested_cond_for_while_loop(self, upper_bound, arg):
        """Test that a nested control flows are correctly captured into a jaxpr."""

        dev = qp.device("flagquantum.qubit", wires=3)

        # Control flow for qp.conds
        def true_fn(_):
            @qp.for_loop(0, upper_bound, 1)
            def loop_fn(i):
                qp.Hadamard(wires=i)

            loop_fn()

        def elif_fn(arg):
            qp.RY(arg**2, wires=[2])

        def false_fn(arg):
            qp.RY(-arg, wires=[2])

        @qp.qnode(dev)
        def circuit(upper_bound, arg):
            qp.RY(-np.pi / 2, wires=[2])
            m_0 = qp.measure(2)

            # NOTE: qp.cond(m_0, qp.RX)(arg[1], wires=1) doesn't work
            def rx_fn():
                qp.RX(arg[1], wires=1)

            qp.cond(m_0, rx_fn)()

            def ry_fn():
                qp.RY(arg[1] ** 3, wires=1)

            # nested for loops.
            # outer for loop updates x
            @qp.for_loop(0, upper_bound, 1)
            def loop_fn_returns(i, x):
                qp.RX(x, wires=i)
                m_1 = qp.measure(0)
                # NOTE: qp.cond(m_0, qp.RY)(arg[1], wires=1) doesn't work
                qp.cond(m_1, ry_fn)()

                # inner while loop
                @qp.while_loop(lambda j: j < upper_bound)
                def inner(j):
                    qp.RZ(j, wires=0)
                    qp.RY(x**2, wires=0)
                    m_2 = qp.measure(0)
                    qp.cond(m_2, true_fn=true_fn, false_fn=false_fn, elifs=((m_1, elif_fn)))(arg[0])
                    return j + 1

                inner(i + 1)
                return x + 0.1

            loop_fn_returns(arg[2])

            return qp.expval(qp.Z(0))

        args = [upper_bound, arg]
        result = circuit(*args)
        jaxpr = jax.make_jaxpr(circuit)(*args)
        res_ev_jxpr = jax.core.eval_jaxpr(jaxpr.jaxpr, jaxpr.consts, upper_bound, *arg)
        assert np.allclose(result, res_ev_jxpr), f"Expected {result}, but got {res_ev_jxpr}"
