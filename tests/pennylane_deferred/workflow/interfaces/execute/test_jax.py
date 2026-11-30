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


import numpy as np
import pytest
from param_shift_dev import ParamShiftDerivativesDevice


import pennylane as qp
from pennylane import execute
from pennylane.core.shots import Shots


from pennylane.gradients import param_shift


jax = pytest.importorskip("jax")
jnp = pytest.importorskip("jax.numpy")


pytestmark = pytest.mark.jax


def get_device(device_name, seed):
    if device_name == "param_shift.qubit":
        return ParamShiftDerivativesDevice(seed=seed)
    return qp.device(device_name, seed=seed)


no_shots = Shots(None)
shots_10k = Shots(10000)
shots_2_10k = Shots((10000, 10000))
test_matrix = [
    ({"diff_method": param_shift}, shots_10k, "default.qubit"),  # 0
    ({"diff_method": param_shift}, shots_2_10k, "default.qubit"),  # 1
    ({"diff_method": param_shift}, no_shots, "default.qubit"),  # 2
    ({"diff_method": "backprop"}, no_shots, "default.qubit"),  # 3
    ({"diff_method": "adjoint"}, no_shots, "default.qubit"),  # 4
    ({"diff_method": "adjoint", "device_vjp": True}, no_shots, "default.qubit"),  # 5
    ({"diff_method": "device"}, shots_2_10k, "param_shift.qubit"),  # 6
    ({"diff_method": param_shift}, no_shots, "reference.qubit"),  # 7
    ({"diff_method": param_shift}, shots_10k, "reference.qubit"),  # 8
    ({"diff_method": param_shift}, shots_2_10k, "reference.qubit"),  # 9
    ({"diff_method": "best"}, shots_10k, "default.qubit"),  # 10
    ({"diff_method": "best"}, no_shots, "default.qubit"),  # 11
    ({"diff_method": "best"}, no_shots, "reference.qubit"),  # 12
]


def atol_for_shots(shots):
    """Return higher tolerance if finite shots."""
    return 3e-2 if shots else 1e-6


@pytest.mark.parametrize("execute_kwargs, shots, device_name", test_matrix)
class TestJaxExecuteIntegration:
    """Test the jax interface execute function
    integrates well for both forward and backward execution"""


    def test_execution(self, execute_kwargs, shots, device_name, seed):
        """Test execution"""

        device = get_device(device_name, seed)

        def cost(a, b):
            ops1 = [qp.RY(a, wires=0), qp.RX(b, wires=0)]
            tape1 = qp.tape.QuantumScript(ops1, [qp.expval(qp.PauliZ(0))], shots=shots)

            ops2 = [qp.RY(a, wires=9), qp.RX(b, wires=9)]
            tape2 = qp.tape.QuantumScript(ops2, [qp.expval(qp.PauliZ(9))], shots=shots)

            return execute([tape1, tape2], device, **execute_kwargs)

        a = jnp.array(0.1)
        b = np.array(0.2)
        with device.tracker:
            res = cost(a, b)

        if execute_kwargs.get("diff_method", None) == "adjoint":
            assert device.tracker.totals.get("execute_and_derivative_batches", 0) == 0
        else:
            assert device.tracker.totals["batches"] == 1
        assert device.tracker.totals["executions"] == 2  # different wires so different hashes

        assert len(res) == 2
        if not shots.has_partitioned_shots:
            assert res[0].shape == ()
            assert res[1].shape == ()

        assert qp.math.allclose(res[0], jnp.cos(a) * jnp.cos(b), atol=atol_for_shots(shots))
        assert qp.math.allclose(res[1], jnp.cos(a) * jnp.cos(b), atol=atol_for_shots(shots))


    def test_scalar_jacobian(self, execute_kwargs, shots, device_name, seed):
        """Test scalar jacobian calculation"""
        a = jnp.array(0.1)

        device = get_device(device_name, seed)

        def cost(a):
            tape = qp.tape.QuantumScript([qp.RY(a, 0)], [qp.expval(qp.PauliZ(0))], shots=shots)
            return execute([tape], device, **execute_kwargs)[0]

        res = jax.jacobian(cost)(a)
        if not shots.has_partitioned_shots:
            assert res.shape == ()

        expected = -qp.math.sin(a)

        assert expected.shape == ()
        assert np.allclose(res, expected, atol=atol_for_shots(shots), rtol=0)
        assert np.allclose(res, -jnp.sin(a), atol=atol_for_shots(shots))


    @pytest.mark.local_salt(1)
    def test_jacobian(self, execute_kwargs, shots, device_name, seed):
        """Test jacobian calculation"""

        a = jnp.array(0.1)
        b = jnp.array(0.2)

        device = get_device(device_name, seed)

        def cost(a, b):
            ops = [qp.RY(a, wires=0), qp.RX(b, wires=1), qp.CNOT(wires=[0, 1])]
            m = [qp.expval(qp.PauliZ(0)), qp.expval(qp.PauliY(1))]
            tape = qp.tape.QuantumScript(ops, m, shots=shots)
            return execute([tape], device, **execute_kwargs)[0]

        res = cost(a, b)
        expected = [jnp.cos(a), -jnp.cos(a) * jnp.sin(b)]
        if shots.has_partitioned_shots:
            assert np.allclose(res[0], expected, atol=atol_for_shots(shots), rtol=0)
            assert np.allclose(res[1], expected, atol=2 * atol_for_shots(shots), rtol=0)
        else:
            assert np.allclose(res, expected, atol=atol_for_shots(shots), rtol=0)

        g = jax.jacobian(cost, argnums=[0, 1])(a, b)
        assert isinstance(g, tuple) and len(g) == 2

        expected = ([-jnp.sin(a), jnp.sin(a) * jnp.sin(b)], [0, -jnp.cos(a) * jnp.cos(b)])

        if shots.has_partitioned_shots:
            for i in (0, 1):
                assert np.allclose(g[i][0][0], expected[0][0], atol=atol_for_shots(shots), rtol=0)
                assert np.allclose(g[i][1][0], expected[0][1], atol=atol_for_shots(shots), rtol=0)
                assert np.allclose(g[i][0][1], expected[1][0], atol=atol_for_shots(shots), rtol=0)
                assert np.allclose(g[i][1][1], expected[1][1], atol=atol_for_shots(shots), rtol=0)
        else:
            assert np.allclose(g[0][0], expected[0][0], atol=atol_for_shots(shots), rtol=0)
            assert np.allclose(g[1][0], expected[0][1], atol=atol_for_shots(shots), rtol=0)
            assert np.allclose(g[0][1], expected[1][0], atol=atol_for_shots(shots), rtol=0)
            assert np.allclose(g[1][1], expected[1][1], atol=atol_for_shots(shots), rtol=0)


    def test_tape_no_parameters(self, execute_kwargs, shots, device_name, seed):
        """Test that a tape with no parameters is correctly
        ignored during the gradient computation"""

        if execute_kwargs.get("diff_method") == "adjoint":
            pytest.skip("adjoint state differentiation is not supported in pl2")

        device = get_device(device_name, seed)

        def cost(params):
            tape1 = qp.tape.QuantumScript([qp.Hadamard(0)], [qp.expval(qp.PauliX(0))], shots=shots)

            tape2 = qp.tape.QuantumScript(
                [qp.RY(jnp.array(0.5), wires=0)],
                [qp.expval(qp.PauliZ(0))],
                shots=shots,
            )

            tape3 = qp.tape.QuantumScript(
                [qp.RY(params[0], 0), qp.RX(params[1], 0)],
                [qp.expval(qp.PauliZ(0))],
                shots=shots,
            )

            tape4 = qp.tape.QuantumScript(
                [qp.RY(jnp.array(0.5), 0)], [qp.probs(wires=[0, 1])], shots=shots
            )
            res = execute([tape1, tape2, tape3, tape4], device, **execute_kwargs)
            res = jax.tree_util.tree_leaves(res)
            out = sum(jnp.hstack(res))
            if shots.has_partitioned_shots:
                out = out / shots.num_copies
            return out

        params = jnp.array([0.1, 0.2])

        x, y = params

        res = cost(params)
        expected = 2 + jnp.cos(0.5) + jnp.cos(x) * jnp.cos(y)
        assert np.allclose(res, expected, atol=atol_for_shots(shots), rtol=0)

        grad = jax.grad(cost)(params)
        expected = [-jnp.cos(y) * jnp.sin(x), -jnp.cos(x) * jnp.sin(y)]
        assert np.allclose(grad, expected, atol=atol_for_shots(shots), rtol=0)


    def test_tapes_with_different_return_size(self, execute_kwargs, shots, device_name, seed):
        """Test that tapes wit different can be executed and differentiated."""

        device = get_device(device_name, seed)

        def cost(params):
            tape1 = qp.tape.QuantumScript(
                [qp.RY(params[0], 0), qp.RX(params[1], 0)],
                [qp.expval(qp.PauliZ(0)), qp.expval(qp.PauliZ(1))],
                shots=shots,
            )

            tape2 = qp.tape.QuantumScript(
                [qp.RY(np.array(0.5), 0)], [qp.expval(qp.PauliZ(0))], shots=shots
            )

            tape3 = qp.tape.QuantumScript(
                [qp.RY(params[0], 0), qp.RX(params[1], 0)],
                [qp.expval(qp.PauliZ(0))],
                shots=shots,
            )
            res = qp.execute([tape1, tape2, tape3], device, **execute_kwargs)
            leaves = jax.tree_util.tree_leaves(res)
            return jnp.hstack(leaves)

        params = jnp.array([0.1, 0.2])
        x, y = params

        res = cost(params)
        assert isinstance(res, jax.Array)
        assert res.shape == (4 * shots.num_copies,) if shots.has_partitioned_shots else (4,)

        if shots.has_partitioned_shots:
            assert np.allclose(res[0], jnp.cos(x) * jnp.cos(y), atol=atol_for_shots(shots))
            assert np.allclose(res[2], jnp.cos(x) * jnp.cos(y), atol=atol_for_shots(shots))
            assert np.allclose(res[1], 1, atol=atol_for_shots(shots))
            assert np.allclose(res[3], 1, atol=atol_for_shots(shots))
            assert np.allclose(res[4], jnp.cos(0.5), atol=atol_for_shots(shots))
            assert np.allclose(res[5], jnp.cos(0.5), atol=atol_for_shots(shots))
            assert np.allclose(res[6], jnp.cos(x) * jnp.cos(y), atol=atol_for_shots(shots))
            assert np.allclose(res[7], jnp.cos(x) * jnp.cos(y), atol=atol_for_shots(shots))
        else:
            assert np.allclose(res[0], jnp.cos(x) * jnp.cos(y), atol=atol_for_shots(shots))
            assert np.allclose(res[1], 1, atol=atol_for_shots(shots))
            assert np.allclose(res[2], jnp.cos(0.5), atol=atol_for_shots(shots))
            assert np.allclose(res[3], jnp.cos(x) * jnp.cos(y), atol=atol_for_shots(shots))

        jac = jax.jacobian(cost)(params)
        assert isinstance(jac, jnp.ndarray)
        assert jac.shape == (8, 2) if shots.has_partitioned_shots else (4, 2)

        if shots.has_partitioned_shots:
            assert np.allclose(jac[1], 0, atol=atol_for_shots(shots))
            assert np.allclose(jac[3:5], 0, atol=atol_for_shots(shots))
        else:
            assert np.allclose(jac[1:3], 0, atol=atol_for_shots(shots))

        d1 = -jnp.sin(x) * jnp.cos(y)
        if shots.has_partitioned_shots:
            assert np.allclose(jac[0, 0], d1, atol=atol_for_shots(shots))
            assert np.allclose(jac[2, 0], d1, atol=atol_for_shots(shots))
            assert np.allclose(jac[6, 0], d1, atol=atol_for_shots(shots))
            assert np.allclose(jac[7, 0], d1, atol=atol_for_shots(shots))
        else:
            assert np.allclose(jac[0, 0], d1, atol=atol_for_shots(shots))
            assert np.allclose(jac[3, 0], d1, atol=atol_for_shots(shots))

        d2 = -jnp.cos(x) * jnp.sin(y)
        if shots.has_partitioned_shots:
            assert np.allclose(jac[0, 1], d2, atol=atol_for_shots(shots))
            assert np.allclose(jac[2, 1], d2, atol=atol_for_shots(shots))
            assert np.allclose(jac[6, 1], d2, atol=atol_for_shots(shots))
            assert np.allclose(jac[7, 1], d2, atol=atol_for_shots(shots))
        else:
            assert np.allclose(jac[0, 1], d2, atol=atol_for_shots(shots))
            assert np.allclose(jac[3, 1], d2, atol=atol_for_shots(shots))


    def test_reusing_quantum_tape(self, execute_kwargs, shots, device_name, seed):
        """Test re-using a quantum tape by passing new parameters"""

        device = get_device(device_name, seed)

        a = jnp.array(0.1)
        b = jnp.array(0.2)

        tape = qp.tape.QuantumScript(
            [qp.RY(a, 0), qp.RX(b, 1), qp.CNOT((0, 1))],
            [qp.expval(qp.PauliZ(0)), qp.expval(qp.PauliY(1))],
            shots=shots,
        )
        assert tape.trainable_params == [0, 1]

        def cost(a, b):
            new_tape = tape.bind_new_parameters([a, b], [0, 1])
            return jnp.hstack(jnp.array(execute([new_tape], device, **execute_kwargs)[0]))

        jac_fn = jax.jacobian(cost, argnums=[0, 1])
        jac = jac_fn(a, b)

        a = jnp.array(0.54)
        b = jnp.array(0.8)

        # check that the cost function continues to depend on the
        # values of the parameters for subsequent calls
        res2 = cost(2 * a, b)
        expected = [jnp.cos(2 * a), -jnp.cos(2 * a) * jnp.sin(b)]
        if shots.has_partitioned_shots:
            assert np.allclose(res2[:2], expected, atol=atol_for_shots(shots), rtol=0)
            assert np.allclose(res2[2:], expected, atol=atol_for_shots(shots), rtol=0)
        else:
            assert np.allclose(res2, expected, atol=atol_for_shots(shots), rtol=0)

        jac_fn = jax.jacobian(lambda a, b: cost(2 * a, b), argnums=[0, 1])
        jac = jac_fn(a, b)
        expected = (
            [-2 * jnp.sin(2 * a), 2 * jnp.sin(2 * a) * jnp.sin(b)],
            [0, -jnp.cos(2 * a) * jnp.cos(b)],
        )
        assert isinstance(jac, tuple) and len(jac) == 2
        if shots.has_partitioned_shots:
            for offset in (0, 2):
                assert np.allclose(jac[0][0 + offset], expected[0][0], atol=atol_for_shots(shots))
                assert np.allclose(jac[0][1 + offset], expected[0][1], atol=atol_for_shots(shots))
                assert np.allclose(jac[1][0 + offset], expected[1][0], atol=atol_for_shots(shots))
                assert np.allclose(jac[1][1 + offset], expected[1][1], atol=atol_for_shots(shots))
        else:
            for _j, _e in zip(jac, expected):
                assert np.allclose(_j, _e, atol=atol_for_shots(shots), rtol=0)


    def test_classical_processing(self, execute_kwargs, shots, device_name, seed):
        """Test classical processing within the quantum tape"""
        a = jnp.array(0.1)
        b = jnp.array(0.2)
        c = jnp.array(0.3)

        device = get_device(device_name, seed)

        def cost(a, b, c):
            ops = [
                qp.RY(a * c, wires=0),
                qp.RZ(b, wires=0),
                qp.RX(c + c**2 + jnp.sin(a), wires=0),
            ]

            tape = qp.tape.QuantumScript(ops, [qp.expval(qp.PauliZ(0))], shots=shots)
            return execute([tape], device, **execute_kwargs)[0]

        res = jax.jacobian(cost, argnums=[0, 2])(a, b, c)

        # Only two arguments are trainable
        assert isinstance(res, tuple) and len(res) == 2
        if not shots.has_partitioned_shots:
            assert res[0].shape == ()
            assert res[1].shape == ()


    def test_matrix_parameter(self, execute_kwargs, device_name, seed, shots):
        """Test that the jax interface works correctly
        with a matrix parameter"""
        U = jnp.array([[0, 1], [1, 0]])
        a = jnp.array(0.1)

        device = get_device(device_name, seed)

        def cost(a, U):
            ops = [qp.QubitUnitary(U, wires=0), qp.RY(a, wires=0)]
            tape = qp.tape.QuantumScript(ops, [qp.expval(qp.PauliZ(0))], shots=shots)
            return execute([tape], device, **execute_kwargs)[0]

        res = cost(a, U)
        assert np.allclose(res, -jnp.cos(a), atol=atol_for_shots(shots), rtol=0)

        jac_fn = jax.jacobian(cost)
        jac = jac_fn(a, U)
        if not shots.has_partitioned_shots:
            assert isinstance(jac, jnp.ndarray)
        assert np.allclose(jac, jnp.sin(a), atol=atol_for_shots(shots), rtol=0)


    def test_differentiable_expand(self, execute_kwargs, device_name, seed, shots):
        """Test that operation and nested tapes expansion
        is differentiable"""

        device = get_device(device_name, seed)

        class MyU3(qp.U3):  # pylint: disable=too-few-public-methods
            """Dummy operator."""

            name = "MyU3"

            def decomposition(self):
                theta, phi, lam = self.data
                wires = self.wires
                return [
                    qp.Rot(lam, theta, -lam, wires=wires),
                    qp.PhaseShift(phi + lam, wires=wires),
                ]

        def cost_fn(a, p):
            tape = qp.tape.QuantumScript(
                [qp.RX(a, wires=0), MyU3(*p, wires=0)],
                [qp.expval(qp.PauliX(0))],
                shots=shots,
            )
            return execute([tape], device, **execute_kwargs)[0]

        @qp.register_resources({qp.Rot: 1, qp.PhaseShift: 1})
        def _decomp(theta, phi, delta, wires):
            qp.Rot(delta, theta, -delta, wires)
            qp.PhaseShift(phi + delta, wires)

        qp.add_decomps(MyU3, _decomp)

        a = jnp.array(0.1)
        p = jnp.array([0.1, 0.2, 0.3])

        res = cost_fn(a, p)
        expected = jnp.cos(a) * jnp.cos(p[1]) * jnp.sin(p[0]) + jnp.sin(a) * (
            jnp.cos(p[2]) * jnp.sin(p[1]) + jnp.cos(p[0]) * jnp.cos(p[1]) * jnp.sin(p[2])
        )
        assert np.allclose(res, expected, atol=atol_for_shots(shots), rtol=0)

        jac_fn = jax.jacobian(cost_fn, argnums=[1])
        res = jac_fn(a, p)
        expected = jnp.array(
            [
                jnp.cos(p[1])
                * (jnp.cos(a) * jnp.cos(p[0]) - jnp.sin(a) * jnp.sin(p[0]) * jnp.sin(p[2])),
                jnp.cos(p[1]) * jnp.cos(p[2]) * jnp.sin(a)
                - jnp.sin(p[1])
                * (jnp.cos(a) * jnp.sin(p[0]) + jnp.cos(p[0]) * jnp.sin(a) * jnp.sin(p[2])),
                jnp.sin(a)
                * (jnp.cos(p[0]) * jnp.cos(p[1]) * jnp.cos(p[2]) - jnp.sin(p[1]) * jnp.sin(p[2])),
            ]
        )
        assert np.allclose(res, expected, atol=atol_for_shots(shots), rtol=0)


    def test_probability_differentiation(self, execute_kwargs, device_name, seed, shots):
        """Tests correct output shape and evaluation for a tape
        with prob outputs"""

        if execute_kwargs.get("diff_method", "") == "adjoint":
            pytest.xfail("adjoint differentiation of state measurement is not to be supported.")

        device = get_device(device_name, seed)

        def cost(x, y):
            ops = [qp.RX(x, 0), qp.RY(y, 1), qp.CNOT((0, 1))]
            m = [qp.probs(wires=0), qp.probs(wires=1)]
            tape = qp.tape.QuantumScript(ops, m, shots=shots)
            return jnp.hstack(jnp.array(execute([tape], device, **execute_kwargs)[0]))

        x = jnp.array(0.543)
        y = jnp.array(-0.654)

        res = cost(x, y)
        expected = jnp.array(
            [
                [
                    jnp.cos(x / 2) ** 2,
                    jnp.sin(x / 2) ** 2,
                    (1 + jnp.cos(x) * jnp.cos(y)) / 2,
                    (1 - jnp.cos(x) * jnp.cos(y)) / 2,
                ],
            ]
        )
        if shots.has_partitioned_shots:
            assert np.allclose(res[:, 0:2].flatten(), expected, atol=atol_for_shots(shots))
            assert np.allclose(res[:, 2:].flatten(), expected, atol=atol_for_shots(shots))
        else:
            assert np.allclose(res, expected, atol=atol_for_shots(shots), rtol=0)

        jac_fn = jax.jacobian(cost, argnums=[0, 1])
        res = jac_fn(x, y)
        assert isinstance(res, tuple) and len(res) == 2
        assert res[0].shape == (2, 4) if shots.has_partitioned_shots else (4,)
        assert res[1].shape == (2, 4) if shots.has_partitioned_shots else (4,)

        expected = (
            jnp.array(
                [
                    [
                        -jnp.sin(x) / 2,
                        jnp.sin(x) / 2,
                        -jnp.sin(x) * jnp.cos(y) / 2,
                        jnp.sin(x) * jnp.cos(y) / 2,
                    ],
                ]
            ),
            jnp.array(
                [
                    [0, 0, -jnp.cos(x) * jnp.sin(y) / 2, jnp.cos(x) * jnp.sin(y) / 2],
                ]
            ),
        )

        if shots.has_partitioned_shots:
            assert np.allclose(res[0][:, 0:2].flatten(), expected[0], atol=atol_for_shots(shots))
            assert np.allclose(res[0][:, 2:].flatten(), expected[0], atol=atol_for_shots(shots))
            assert np.allclose(res[1][:, :2].flatten(), expected[1], atol=atol_for_shots(shots))
            assert np.allclose(res[1][:, 2:].flatten(), expected[1], atol=atol_for_shots(shots))
        else:
            assert np.allclose(res[0], expected[0], atol=atol_for_shots(shots), rtol=0)
            assert np.allclose(res[1], expected[1], atol=atol_for_shots(shots), rtol=0)


    def test_ragged_differentiation(self, execute_kwargs, device_name, seed, shots):
        """Tests correct output shape and evaluation for a tape
        with prob and expval outputs"""

        if execute_kwargs.get("diff_method", "") == "adjoint":
            pytest.xfail("adjoint differentiation of state measurement is not to be supported.")

        device = get_device(device_name, seed)

        def cost(x, y):
            ops = [qp.RX(x, wires=0), qp.RY(y, 1), qp.CNOT((0, 1))]
            m = [qp.expval(qp.PauliZ(0)), qp.probs(wires=1)]
            tape = qp.tape.QuantumScript(ops, m, shots=shots)
            res = qp.execute([tape], device, **execute_kwargs)[0]
            return jnp.hstack(jax.tree_util.tree_leaves(res))

        x = jnp.array(0.543)
        y = jnp.array(-0.654)

        res = cost(x, y)
        expected = jnp.array(
            [jnp.cos(x), (1 + jnp.cos(x) * jnp.cos(y)) / 2, (1 - jnp.cos(x) * jnp.cos(y)) / 2]
        )
        if shots.has_partitioned_shots:
            assert np.allclose(res[:3], expected, atol=atol_for_shots(shots), rtol=0)
            assert np.allclose(res[3:], expected, atol=atol_for_shots(shots), rtol=0)
        else:
            assert np.allclose(res, expected, atol=atol_for_shots(shots), rtol=0)

        jac_fn = jax.jacobian(cost, argnums=[0, 1])
        res = jac_fn(x, y)
        assert isinstance(res, tuple) and len(res) == 2
        assert res[0].shape == (3 * shots.num_copies,) if shots.has_partitioned_shots else (3,)
        assert res[1].shape == (3 * shots.num_copies,) if shots.has_partitioned_shots else (3,)

        expected = (
            jnp.array([-jnp.sin(x), -jnp.sin(x) * jnp.cos(y) / 2, jnp.sin(x) * jnp.cos(y) / 2]),
            jnp.array([0, -jnp.cos(x) * jnp.sin(y) / 2, jnp.cos(x) * jnp.sin(y) / 2]),
        )
        if shots.has_partitioned_shots:
            assert np.allclose(res[0][:3], expected[0], atol=atol_for_shots(shots), rtol=0)
            assert np.allclose(res[0][3:], expected[0], atol=atol_for_shots(shots), rtol=0)
            assert np.allclose(res[1][:3], expected[1], atol=atol_for_shots(shots), rtol=0)
            assert np.allclose(res[1][3:], expected[1], atol=atol_for_shots(shots), rtol=0)
        else:
            assert np.allclose(res[0], expected[0], atol=atol_for_shots(shots), rtol=0)
            assert np.allclose(res[1], expected[1], atol=atol_for_shots(shots), rtol=0)


@pytest.mark.parametrize("execute_kwargs, shots, device_name", test_matrix)
@pytest.mark.parametrize("constructor", (qp.Hamiltonian, qp.dot, "dunders"))
class TestHamiltonianWorkflows:
    """Test that tapes ending with expectations
    of Hamiltonians provide correct results and gradients"""


    @pytest.fixture
    def cost_fn(self, execute_kwargs, shots, device_name, seed, constructor):
        """Cost function for gradient tests"""

        device = get_device(device_name, seed)

        def _cost_fn(weights, coeffs1, coeffs2):
            if constructor == "dunders":
                H1 = coeffs1[0] * qp.Z(0) + coeffs1[1] * qp.Z(0) @ qp.X(1) + coeffs1[2] * qp.Y(0)
                H2 = coeffs2[0] * qp.Z(0)
            else:

                obs1 = [qp.Z(0), qp.Z(0) @ qp.X(1), qp.Y(0)]
                H1 = constructor(coeffs1, obs1)

                obs2 = [qp.PauliZ(0)]
                H2 = constructor(coeffs2, obs2)

            with qp.queuing.AnnotatedQueue() as q:
                qp.RX(weights[0], wires=0)
                qp.RY(weights[1], wires=1)
                qp.CNOT(wires=[0, 1])
                qp.expval(H1)
                qp.expval(H2)

            tape = qp.tape.QuantumScript.from_queue(q, shots=shots)
            res = execute([tape], device, **execute_kwargs)[0]
            if shots.has_partitioned_shots:
                return jnp.hstack(res[0] + res[1])
            return jnp.hstack(res)

        return _cost_fn


    @staticmethod
    def cost_fn_expected(weights, coeffs1, coeffs2):
        """Analytic value of cost_fn above"""
        a, b, c = coeffs1
        d = coeffs2[0]
        x, y = weights
        return [-c * jnp.sin(x) * jnp.sin(y) + jnp.cos(x) * (a + b * jnp.sin(y)), d * jnp.cos(x)]


    @staticmethod
    def cost_fn_jacobian(weights, coeffs1, coeffs2):
        """Analytic jacobian of cost_fn above"""
        a, b, c = coeffs1
        d = coeffs2[0]
        x, y = weights
        return jnp.array(
            [
                [
                    -c * jnp.cos(x) * jnp.sin(y) - jnp.sin(x) * (a + b * jnp.sin(y)),
                    b * jnp.cos(x) * jnp.cos(y) - c * jnp.cos(y) * jnp.sin(x),
                    jnp.cos(x),
                    jnp.cos(x) * jnp.sin(y),
                    -(jnp.sin(x) * jnp.sin(y)),
                    0,
                ],
                [-d * jnp.sin(x), 0, 0, 0, 0, jnp.cos(x)],
            ]
        )


    def test_multiple_hamiltonians_not_trainable(self, cost_fn, shots):
        """Test hamiltonian with no trainable parameters."""

        coeffs1 = jnp.array([0.1, 0.2, 0.3])
        coeffs2 = jnp.array([0.7])
        weights = jnp.array([0.4, 0.5])

        res = cost_fn(weights, coeffs1, coeffs2)
        expected = self.cost_fn_expected(weights, coeffs1, coeffs2)
        if shots.has_partitioned_shots:
            assert np.allclose(res[:2], expected, atol=atol_for_shots(shots), rtol=0)
            assert np.allclose(res[2:], expected, atol=atol_for_shots(shots), rtol=0)
        else:
            assert np.allclose(res, expected, atol=atol_for_shots(shots), rtol=0)

        res = jax.jacobian(cost_fn)(weights, coeffs1, coeffs2)
        expected = self.cost_fn_jacobian(weights, coeffs1, coeffs2)[:, :2]
        if shots.has_partitioned_shots:
            assert np.allclose(res[:2, :], expected, atol=atol_for_shots(shots), rtol=0)
            assert np.allclose(res[2:, :], expected, atol=atol_for_shots(shots), rtol=0)
        else:
            assert np.allclose(res, expected, atol=atol_for_shots(shots), rtol=0)


    def test_multiple_hamiltonians_trainable(self, execute_kwargs, cost_fn, shots):
        """Test hamiltonian with trainable parameters."""
        if execute_kwargs["diff_method"] == "adjoint":
            pytest.xfail("trainable hamiltonians not supported with adjoint")

        coeffs1 = jnp.array([0.1, 0.2, 0.3])
        coeffs2 = jnp.array([0.7])
        weights = jnp.array([0.4, 0.5])

        res = cost_fn(weights, coeffs1, coeffs2)
        expected = self.cost_fn_expected(weights, coeffs1, coeffs2)
        if shots.has_partitioned_shots:
            assert np.allclose(res[:2], expected, atol=atol_for_shots(shots), rtol=0)
            assert np.allclose(res[2:], expected, atol=atol_for_shots(shots), rtol=0)
        else:
            assert np.allclose(res, expected, atol=atol_for_shots(shots), rtol=0)

        res = jnp.hstack(jax.jacobian(cost_fn, argnums=[0, 1, 2])(weights, coeffs1, coeffs2))
        expected = self.cost_fn_jacobian(weights, coeffs1, coeffs2)
        if shots.has_partitioned_shots:
            assert np.allclose(res[:2, :], expected, atol=atol_for_shots(shots), rtol=0)
            assert np.allclose(res[2:, :], expected, atol=atol_for_shots(shots), rtol=0)
        else:
            assert np.allclose(res, expected, atol=atol_for_shots(shots), rtol=0)
