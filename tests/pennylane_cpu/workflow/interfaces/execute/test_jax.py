# Copyright 2018-2023 Xanadu Quantum Technologies Inc.

# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at

#     http://www.apache.org/licenses/LICENSE-2.0

# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Jax specific tests for execute and default qubit 2."""

from pennylane_cpu.backend import fq_qubit


import numpy as np
import pytest


import pennylane as qp
from pennylane import execute


from pennylane.devices import DefaultQubit
from pennylane.gradients import param_shift


jax = pytest.importorskip("jax")
jnp = pytest.importorskip("jax.numpy")


pytestmark = pytest.mark.jax


class TestCaching:  # pylint: disable=too-few-public-methods
    """Tests for caching behaviour"""


    @pytest.mark.skip("caching is not implemented for jax")
    @pytest.mark.parametrize("num_params", [2, 3])
    def test_caching_param_shift_hessian(self, num_params):
        """Test that, when using parameter-shift transform,
        caching reduces the number of evaluations to their optimum
        when computing Hessians."""
        device = fq_qubit()
        params = jnp.arange(1, num_params + 1) / 10

        N = len(params)

        def cost(x, cache):
            with qp.queuing.AnnotatedQueue() as q:
                qp.RX(x[0], wires=[0])
                qp.RY(x[1], wires=[1])

                for i in range(2, num_params):
                    qp.RZ(x[i], wires=[i % 2])

                qp.CNOT(wires=[0, 1])
                qp.var(qp.prod(qp.PauliZ(0), qp.PauliX(1)))

            tape = qp.tape.QuantumScript.from_queue(q)
            return qp.execute(
                [tape], device, diff_method=qp.gradients.param_shift, cache=cache, max_diff=2
            )[0]

        # No caching: number of executions is not ideal
        with qp.Tracker(device) as tracker:
            hess1 = jax.jacobian(jax.grad(cost))(params, cache=False)

        if num_params == 2:
            # compare to theoretical result
            x, y, *_ = params
            expected = jnp.array(
                [
                    [2 * jnp.cos(2 * x) * jnp.sin(y) ** 2, jnp.sin(2 * x) * jnp.sin(2 * y)],
                    [jnp.sin(2 * x) * jnp.sin(2 * y), -2 * jnp.cos(x) ** 2 * jnp.cos(2 * y)],
                ]
            )
            assert np.allclose(expected, hess1)

        expected_runs = 1  # forward pass

        # Jacobian of an involutory observable:
        # ------------------------------------
        #
        # 2 * N execs: evaluate the analytic derivative of <A>
        # 1 execs: Get <A>, the expectation value of the tape with unshifted parameters.
        num_shifted_evals = 2 * N
        runs_for_jacobian = num_shifted_evals + 1
        expected_runs += runs_for_jacobian

        # Each tape used to compute the Jacobian is then shifted again
        expected_runs += runs_for_jacobian * num_shifted_evals
        assert tracker.totals["executions"] == expected_runs

        # Use caching: number of executions is ideal

        with qp.Tracker(device) as tracker2:
            hess2 = jax.jacobian(jax.grad(cost))(params, cache=True)
        assert np.allclose(hess1, hess2)

        expected_runs_ideal = 1  # forward pass
        expected_runs_ideal += 2 * N  # Jacobian
        expected_runs_ideal += N + 1  # Hessian diagonal
        expected_runs_ideal += 4 * N * (N - 1) // 2  # Hessian off-diagonal
        assert tracker2.totals["executions"] == expected_runs_ideal
        assert expected_runs_ideal < expected_runs


class TestHigherOrderDerivatives:
    """Test that the jax execute function can be differentiated"""


    @pytest.mark.parametrize(
        "params",
        [
            jnp.array([0.543, -0.654]),
            jnp.array([0, -0.654]),
            jnp.array([-2.0, 0]),
        ],
    )
    def test_parameter_shift_hessian(self, params, tol):
        """Tests that the output of the parameter-shift transform
        can be differentiated using jax, yielding second derivatives."""
        dev = fq_qubit()

        def cost_fn(x):
            ops1 = [qp.RX(x[0], 0), qp.RY(x[1], 1), qp.CNOT((0, 1))]
            tape1 = qp.tape.QuantumScript(ops1, [qp.var(qp.PauliZ(0) @ qp.PauliX(1))])

            ops2 = [qp.RX(x[0], 0), qp.RY(x[0], 1), qp.CNOT((0, 1))]
            tape2 = qp.tape.QuantumScript(ops2, [qp.probs(wires=1)])
            result = execute([tape1, tape2], dev, diff_method=param_shift, max_diff=2)
            return result[0] + result[1][0]

        res = cost_fn(params)
        x, y = params
        expected = 0.5 * (3 + jnp.cos(x) ** 2 * jnp.cos(2 * y))
        assert np.allclose(res, expected, atol=tol, rtol=0)

        res = jax.grad(cost_fn)(params)
        expected = jnp.array(
            [-jnp.cos(x) * jnp.cos(2 * y) * jnp.sin(x), -jnp.cos(x) ** 2 * jnp.sin(2 * y)]
        )
        assert np.allclose(res, expected, atol=tol, rtol=0)

        res = jax.jacobian(jax.grad(cost_fn))(params)
        expected = jnp.array(
            [
                [-jnp.cos(2 * x) * jnp.cos(2 * y), jnp.sin(2 * x) * jnp.sin(2 * y)],
                [jnp.sin(2 * x) * jnp.sin(2 * y), -2 * jnp.cos(x) ** 2 * jnp.cos(2 * y)],
            ]
        )
        assert np.allclose(res, expected, atol=tol, rtol=0)


    def test_max_diff(self, tol):
        """Test that setting the max_diff parameter blocks higher-order
        derivatives"""
        dev = fq_qubit()
        params = jnp.array([0.543, -0.654])

        def cost_fn(x):
            ops = [qp.RX(x[0], 0), qp.RY(x[1], 1), qp.CNOT((0, 1))]
            tape1 = qp.tape.QuantumScript(ops, [qp.var(qp.PauliZ(0) @ qp.PauliX(1))], shots=50000)

            ops2 = [qp.RX(x[0], 0), qp.RY(x[0], 1), qp.CNOT((0, 1))]
            tape2 = qp.tape.QuantumScript(ops2, [qp.probs(wires=1)], shots=50000)

            result = execute([tape1, tape2], dev, diff_method=param_shift, max_diff=1)
            return result[0] + result[1][0]

        res = cost_fn(params)
        x, y = params
        expected = 0.5 * (3 + jnp.cos(x) ** 2 * jnp.cos(2 * y))
        assert np.allclose(res, expected, atol=2e-2, rtol=0)

        res = jax.grad(cost_fn)(params)
        expected = jnp.array(
            [-jnp.cos(x) * jnp.cos(2 * y) * jnp.sin(x), -jnp.cos(x) ** 2 * jnp.sin(2 * y)]
        )
        assert np.allclose(res, expected, atol=2e-2, rtol=0)

        res = jax.jacobian(jax.grad(cost_fn))(params)
        expected = jnp.zeros([2, 2])
        assert np.allclose(res, expected, atol=tol, rtol=0)
