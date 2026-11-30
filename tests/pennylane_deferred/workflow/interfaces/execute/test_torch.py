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
"""Torch specific tests for execute and default qubit 2."""


import numpy as np
import pytest
from param_shift_dev import ParamShiftDerivativesDevice


import pennylane as qp
from pennylane import execute
from pennylane.core.shots import Shots


from pennylane.gradients import param_shift


torch = pytest.importorskip("torch")


pytestmark = pytest.mark.torch


@pytest.fixture(autouse=True)
def run_before_and_after_tests():
    torch.set_default_dtype(torch.float64)
    yield
    torch.set_default_dtype(torch.float32)


def get_device(dev_name, seed):
    if dev_name == "param_shift.qubit":
        return ParamShiftDerivativesDevice(seed=seed)
    return qp.device(dev_name, seed=seed)


test_matrix = [
    ({"diff_method": param_shift}, Shots(100000), "default.qubit"),
    ({"diff_method": param_shift}, Shots((100000, 100000)), "default.qubit"),
    ({"diff_method": param_shift}, Shots(None), "default.qubit"),
    ({"diff_method": "backprop"}, Shots(None), "default.qubit"),
    (
        {"diff_method": "adjoint", "grad_on_execution": True, "device_vjp": False},
        Shots(None),
        "default.qubit",
    ),
    (
        {
            "diff_method": "adjoint",
            "grad_on_execution": False,
            "device_vjp": False,
        },
        Shots(None),
        "default.qubit",
    ),
    ({"diff_method": "adjoint", "device_vjp": True}, Shots(None), "default.qubit"),
    ({"diff_method": "device", "device_vjp": False}, Shots((100000, 100000)), "param_shift.qubit"),
    ({"diff_method": "device", "device_vjp": True}, Shots((100000, 100000)), "param_shift.qubit"),
    (
        {"diff_method": param_shift},
        Shots(None),
        "reference.qubit",
    ),
    (
        {"diff_method": param_shift},
        Shots(100000),
        "reference.qubit",
    ),
    (
        {"diff_method": param_shift},
        Shots((100000, 100000)),
        "reference.qubit",
    ),
    ({"diff_method": "best"}, Shots(100000), "default.qubit"),
    ({"diff_method": "best"}, Shots(None), "default.qubit"),
    ({"diff_method": "best"}, Shots(None), "reference.qubit"),
]


def atol_for_shots(shots):
    """Return higher tolerance if finite shots."""
    return 1e-2 if shots else 1e-6


@pytest.mark.parametrize("execute_kwargs, shots, device_name", test_matrix)
class TestTorchExecuteIntegration:
    """Test the torch interface execute function
    integrates well for both forward and backward execution"""


    def test_execution(self, execute_kwargs, shots, device_name, seed):
        """Test execution"""

        device = get_device(device_name, seed)

        def cost(a, b):
            ops1 = [qp.RY(a, wires=0), qp.RX(b, wires=0)]
            tape1 = qp.tape.QuantumScript(ops1, [qp.expval(qp.PauliZ(0))], shots=shots)

            ops2 = [qp.RY(a, wires=5), qp.RX(b, wires=5)]
            tape2 = qp.tape.QuantumScript(ops2, [qp.expval(qp.PauliZ(5))], shots=shots)

            return execute([tape1, tape2], device, **execute_kwargs)

        a = torch.tensor(0.1, requires_grad=True)
        b = torch.tensor(0.2, requires_grad=False)

        with device.tracker:
            res = cost(a, b)

        if execute_kwargs.get("grad_on_execution", False):
            assert device.tracker.totals["execute_and_derivative_batches"] == 1
        else:
            assert device.tracker.totals["batches"] == 1
        assert device.tracker.totals["executions"] == 2  # different wires so different hashes

        assert len(res) == 2
        if not shots.has_partitioned_shots:
            assert res[0].shape == ()
            assert res[1].shape == ()
        exp = torch.cos(a) * torch.cos(b)
        if shots.has_partitioned_shots:
            for shot in range(2):
                for wire in range(2):
                    assert qp.math.allclose(res[shot][wire], exp, atol=atol_for_shots(shots))
        else:
            for wire in range(2):
                assert qp.math.allclose(res[wire], exp, atol=atol_for_shots(shots))


    def test_scalar_jacobian(self, execute_kwargs, shots, device_name, seed):
        """Test scalar jacobian calculation"""
        a = torch.tensor(0.1, requires_grad=True)
        device = get_device(device_name, seed)

        def cost(a):
            tape = qp.tape.QuantumScript([qp.RY(a, 0)], [qp.expval(qp.PauliZ(0))], shots=shots)
            return execute([tape], device, **execute_kwargs)[0]

        res = torch.autograd.functional.jacobian(cost, a)
        if not shots.has_partitioned_shots:
            assert res.shape == ()

        expected = -qp.math.sin(a)

        assert expected.shape == ()
        if shots.has_partitioned_shots:
            for i in range(shots.num_copies):
                assert torch.allclose(res[i], expected, atol=atol_for_shots(shots), rtol=0)
                assert torch.allclose(res[i], -torch.sin(a), atol=atol_for_shots(shots))
        else:
            assert torch.allclose(res, expected, atol=atol_for_shots(shots), rtol=0)
            assert torch.allclose(res, -torch.sin(a), atol=atol_for_shots(shots))


    def test_jacobian(self, execute_kwargs, shots, device_name, seed):
        """Test jacobian calculation"""
        a = torch.tensor(0.1, requires_grad=True)
        b = torch.tensor(0.2, requires_grad=True)

        device = get_device(device_name, seed)

        def cost(a, b):
            ops = [qp.RY(a, wires=0), qp.RX(b, wires=1), qp.CNOT(wires=[0, 1])]
            m = [qp.expval(qp.PauliZ(0)), qp.expval(qp.PauliY(1))]
            tape = qp.tape.QuantumScript(ops, m, shots=shots)
            [res] = execute([tape], device, **execute_kwargs)
            if shots.has_partitioned_shots:
                return torch.hstack(res[0] + res[1])
            return torch.hstack(res)

        res = cost(a, b)
        expected = torch.tensor([torch.cos(a), -torch.cos(a) * torch.sin(b)])
        if shots.has_partitioned_shots:
            assert torch.allclose(res[:2], expected, atol=atol_for_shots(shots), rtol=0)
            assert torch.allclose(res[2:], expected, atol=atol_for_shots(shots), rtol=0)
        else:
            assert torch.allclose(res, expected, atol=atol_for_shots(shots), rtol=0)

        res = torch.autograd.functional.jacobian(cost, (a, b))
        assert isinstance(res, tuple) and len(res) == 2

        expected = (
            torch.tensor([-torch.sin(a), torch.sin(a) * torch.sin(b)]),
            torch.tensor([0, -torch.cos(a) * torch.cos(b)]),
        )
        if shots.has_partitioned_shots:
            assert res[0].shape == (4,)
            assert res[1].shape == (4,)

            for _r, _e in zip(res, expected):
                assert torch.allclose(_r[:2], _e, atol=atol_for_shots(shots))
                assert torch.allclose(_r[2:], _e, atol=atol_for_shots(shots))

        else:
            assert res[0].shape == (2,)
            assert res[1].shape == (2,)

            for _r, _e in zip(res, expected):
                assert torch.allclose(_r, _e, atol=atol_for_shots(shots))


    def test_tape_no_parameters(self, execute_kwargs, shots, device_name, seed):
        """Test that a tape with no parameters is correctly
        ignored during the gradient computation"""

        if execute_kwargs.get("diff_method") == "adjoint":
            pytest.skip("adjoint state differentiation is not supported in pl2")

        device = get_device(device_name, seed)

        def cost(params):
            tape1 = qp.tape.QuantumScript([qp.Hadamard(0)], [qp.expval(qp.PauliX(0))], shots=shots)

            tape2 = qp.tape.QuantumScript(
                [qp.RY(np.array(0.5), wires=0)],
                [qp.expval(qp.PauliZ(0))],
                shots=shots,
            )

            tape3 = qp.tape.QuantumScript(
                [qp.RY(params[0], 0), qp.RX(params[1], 0)],
                [qp.expval(qp.PauliZ(0))],
                shots=shots,
            )

            tape4 = qp.tape.QuantumScript(
                [qp.RY(np.array(0.5), 0)],
                [qp.probs(wires=[0, 1])],
                shots=shots,
            )
            res = execute([tape1, tape2, tape3, tape4], device, **execute_kwargs)
            if shots.has_partitioned_shots:
                res = [qp.math.asarray(ri, like="torch") for r in res for ri in r]
            else:
                res = [qp.math.asarray(r, like="torch") for r in res]
            return sum(torch.hstack(res))

        params = torch.tensor([0.1, 0.2], requires_grad=True)
        x, y = params.clone().detach()

        res = cost(params)
        expected = 2 + np.cos(0.5) + np.cos(x) * np.cos(y)

        if shots.has_partitioned_shots:
            assert torch.allclose(res, 2 * expected, atol=atol_for_shots(shots), rtol=0)
        else:
            assert torch.allclose(res, expected, atol=atol_for_shots(shots), rtol=0)

        res.backward()
        expected = torch.tensor([-torch.cos(y) * torch.sin(x), -torch.cos(x) * torch.sin(y)])
        if shots.has_partitioned_shots:
            assert torch.allclose(params.grad, 2 * expected, atol=atol_for_shots(shots), rtol=0)
        else:
            assert torch.allclose(params.grad, expected, atol=atol_for_shots(shots), rtol=0)


    @pytest.mark.skip("torch cannot reuse tensors in various computations")
    def test_tapes_with_different_return_size(self, execute_kwargs, shots, device_name, seed):
        """Test that tapes wit different can be executed and differentiated."""

        if execute_kwargs["diff_method"] == "backprop":
            pytest.xfail("backprop is not compatible with something about this situation.")

        device = get_device(device_name, seed)

        def cost(params):
            tape1 = qp.tape.QuantumScript(
                [qp.RY(params[0], 0), qp.RX(params[1], 0)],
                [qp.expval(qp.PauliZ(0)), qp.expval(qp.PauliZ(1))],
                shots=shots,
            )

            tape2 = qp.tape.QuantumScript(
                [qp.RY(np.array(0.5), 0)],
                [qp.expval(qp.PauliZ(0))],
                shots=shots,
            )

            tape3 = qp.tape.QuantumScript(
                [qp.RY(params[0], 0), qp.RX(params[1], 0)],
                [qp.expval(qp.PauliZ(0))],
                shots=shots,
            )
            res = execute([tape1, tape2, tape3], device, **execute_kwargs)
            return torch.hstack([qp.math.asarray(r, like="torch") for r in res])

        params = torch.tensor([0.1, 0.2], requires_grad=True)
        x, y = params.clone().detach()

        res = cost(params)
        assert isinstance(res, torch.Tensor)
        assert res.shape == (4,)

        assert torch.allclose(res[0], torch.cos(x) * torch.cos(y), atol=atol_for_shots(shots))
        assert torch.allclose(res[1], torch.tensor(1.0), atol=atol_for_shots(shots))
        assert torch.allclose(res[2], torch.cos(torch.tensor(0.5)), atol=atol_for_shots(shots))
        assert torch.allclose(res[3], torch.cos(x) * torch.cos(y), atol=atol_for_shots(shots))

        jac = torch.autograd.functional.jacobian(cost, params)
        assert isinstance(jac, torch.Tensor)
        assert jac.shape == (4, 2)

        assert torch.allclose(jac[1:3], torch.tensor(0.0), atol=atol_for_shots(shots))

        d1 = -torch.sin(x) * torch.cos(y)
        assert torch.allclose(jac[0, 0], d1, atol=atol_for_shots(shots))  # fails for torch
        assert torch.allclose(jac[3, 0], d1, atol=atol_for_shots(shots))

        d2 = -torch.cos(x) * torch.sin(y)
        assert torch.allclose(jac[0, 1], d2, atol=atol_for_shots(shots))  # fails for torch
        assert torch.allclose(jac[3, 1], d2, atol=atol_for_shots(shots))


    def test_reusing_quantum_tape(self, execute_kwargs, shots, device_name, seed):
        """Test re-using a quantum tape by passing new parameters"""
        a = torch.tensor(0.1, requires_grad=True)
        b = torch.tensor(0.2, requires_grad=True)
        device = get_device(device_name, seed)

        tape = qp.tape.QuantumScript(
            [qp.RY(a, 0), qp.RX(b, 1), qp.CNOT((0, 1))],
            [qp.expval(qp.PauliZ(0)), qp.expval(qp.PauliY(1))],
        )
        assert tape.trainable_params == [0, 1]

        def cost(a, b):
            new_tape = tape.bind_new_parameters([a, b], [0, 1])
            return torch.hstack(execute([new_tape], device, **execute_kwargs)[0])

        jac = torch.autograd.functional.jacobian(cost, (a, b))

        a = torch.tensor(0.54, requires_grad=True)
        b = torch.tensor(0.8, requires_grad=True)

        # check that the cost function continues to depend on the
        # values of the parameters for subsequent calls
        res2 = cost(2 * a, b)
        expected = torch.tensor([torch.cos(2 * a), -torch.cos(2 * a) * torch.sin(b)])
        assert torch.allclose(res2, expected, atol=atol_for_shots(shots), rtol=0)

        jac = torch.autograd.functional.jacobian(lambda a, b: cost(2 * a, b), (a, b))
        expected = (
            torch.tensor([-2 * torch.sin(2 * a), 2 * torch.sin(2 * a) * torch.sin(b)]),
            torch.tensor([0, -torch.cos(2 * a) * torch.cos(b)]),
        )
        assert isinstance(jac, tuple) and len(jac) == 2
        for _j, _e in zip(jac, expected):
            assert torch.allclose(_j, _e, atol=atol_for_shots(shots), rtol=0)


    def test_classical_processing(self, execute_kwargs, device_name, seed, shots):
        """Test classical processing within the quantum tape"""
        a = torch.tensor(0.1, requires_grad=True)
        b = torch.tensor(0.2, requires_grad=False)
        c = torch.tensor(0.3, requires_grad=True)
        device = get_device(device_name, seed)

        def cost(a, b, c):
            ops = [
                qp.RY(a * c, wires=0),
                qp.RZ(b, wires=0),
                qp.RX(c + c**2 + torch.sin(a), wires=0),
            ]

            tape = qp.tape.QuantumScript(ops, [qp.expval(qp.PauliZ(0))], shots=shots)
            return execute([tape], device, **execute_kwargs)[0]

        # PyTorch docs suggest a lambda for cost functions with some non-trainable args
        # See for more: https://pytorch.org/docs/stable/autograd.html#functional-higher-level-api
        res = torch.autograd.functional.jacobian(lambda _a, _c: cost(_a, b, _c), (a, c))

        # Only two arguments are trainable
        assert isinstance(res, tuple) and len(res) == 2
        if not shots.has_partitioned_shots:
            assert res[0].shape == ()
            assert res[1].shape == ()


    @pytest.mark.skip("torch handles gradients and jacobians differently")
    def test_no_trainable_parameters(self, execute_kwargs, shots, device_name, seed):
        """Test evaluation and Jacobian if there are no trainable parameters"""
        a = torch.tensor(0.1, requires_grad=False)
        b = torch.tensor(0.2, requires_grad=False)

        device = get_device(device_name, seed)

        def cost(a, b):
            ops = [qp.RY(a, 0), qp.RX(b, 0), qp.CNOT((0, 1))]
            m = [qp.expval(qp.PauliZ(0)), qp.expval(qp.PauliZ(1))]
            tape = qp.tape.QuantumScript(ops, m, shots=shots)
            return torch.hstack(execute([tape], device, **execute_kwargs)[0])

        res = cost(a, b)
        assert res.shape == (2,)

        res = torch.autograd.functional.jacobian(cost, (a, b))
        assert len(res) == 0

        def loss(a, b):
            return torch.sum(cost(a, b))

        res = loss(a, b)
        res.backward()

        assert torch.allclose(torch.tensor([a.grad, b.grad]), 0)


    def test_matrix_parameter(self, execute_kwargs, device_name, seed, shots):
        """Test that the torch interface works correctly
        with a matrix parameter"""
        U = torch.tensor([[0, 1], [1, 0]], requires_grad=False, dtype=torch.float64)
        a = torch.tensor(0.1, requires_grad=True)
        device = get_device(device_name, seed)

        def cost(a, U):
            ops = [qp.QubitUnitary(U, wires=0), qp.RY(a, wires=0)]
            tape = qp.tape.QuantumScript(ops, [qp.expval(qp.PauliZ(0))])
            return execute([tape], device, **execute_kwargs)[0]

        res = cost(a, U)
        assert torch.allclose(res, -torch.cos(a), atol=atol_for_shots(shots))

        jac = torch.autograd.functional.jacobian(lambda y: cost(y, U), a)
        assert isinstance(jac, torch.Tensor)
        assert torch.allclose(jac, torch.sin(a), atol=atol_for_shots(shots), rtol=0)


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
                [qp.RX(a, wires=0), MyU3(*p, wires=0)], [qp.expval(qp.PauliX(0))]
            )
            diff_method = execute_kwargs["diff_method"]
            if diff_method is None:
                _gradient_method = None
            elif isinstance(diff_method, str):
                _gradient_method = diff_method
            else:
                _gradient_method = "gradient-transform"
            config = qp.devices.ExecutionConfig(
                interface="autograd",
                gradient_method=_gradient_method,
                grad_on_execution=execute_kwargs.get("grad_on_execution", None),
            )
            program = device.preprocess_transforms(execution_config=config)
            return execute([tape], device, **execute_kwargs, transform_program=program)[0]

        @qp.register_resources({qp.Rot: 1, qp.PhaseShift: 1})
        def _decomp(theta, phi, delta, wires):
            qp.Rot(delta, theta, -delta, wires)
            qp.PhaseShift(phi + delta, wires)

        qp.add_decomps(MyU3, _decomp)

        a = torch.tensor(0.1, requires_grad=False)
        p = torch.tensor([0.1, 0.2, 0.3], requires_grad=True)

        res = cost_fn(a, p)
        expected = torch.cos(a) * torch.cos(p[1]) * torch.sin(p[0]) + torch.sin(a) * (
            torch.cos(p[2]) * torch.sin(p[1]) + torch.cos(p[0]) * torch.cos(p[1]) * torch.sin(p[2])
        )
        assert torch.allclose(res, expected, atol=atol_for_shots(shots), rtol=0)

        res = torch.autograd.functional.jacobian(lambda _p: cost_fn(a, _p), p)

        expected = torch.tensor(
            [
                torch.cos(p[1])
                * (
                    torch.cos(a) * torch.cos(p[0])
                    - torch.sin(a) * torch.sin(p[0]) * torch.sin(p[2])
                ),
                torch.cos(p[1]) * torch.cos(p[2]) * torch.sin(a)
                - torch.sin(p[1])
                * (
                    torch.cos(a) * torch.sin(p[0])
                    + torch.cos(p[0]) * torch.sin(a) * torch.sin(p[2])
                ),
                torch.sin(a)
                * (
                    torch.cos(p[0]) * torch.cos(p[1]) * torch.cos(p[2])
                    - torch.sin(p[1]) * torch.sin(p[2])
                ),
            ]
        )
        assert torch.allclose(res, expected, atol=atol_for_shots(shots), rtol=0)


    def test_probability_differentiation(self, execute_kwargs, device_name, seed, shots):
        """Tests correct output shape and evaluation for a tape
        with prob outputs"""

        if execute_kwargs["diff_method"] == "adjoint":
            pytest.xfail("adjoint diff of probs is not supported.")

        device = get_device(device_name, seed)

        def cost(x, y):
            ops = [qp.RX(x, 0), qp.RY(y, 1), qp.CNOT((0, 1))]
            m = [qp.probs(wires=0), qp.probs(wires=1)]
            tape = qp.tape.QuantumScript(ops, m)
            return torch.hstack(execute([tape], device, **execute_kwargs)[0])

        x = torch.tensor(0.543, requires_grad=True)
        y = torch.tensor(-0.654, requires_grad=True)

        res = cost(x, y)
        expected = torch.tensor(
            [
                [
                    torch.cos(x / 2) ** 2,
                    torch.sin(x / 2) ** 2,
                    (1 + torch.cos(x) * torch.cos(y)) / 2,
                    (1 - torch.cos(x) * torch.cos(y)) / 2,
                ],
            ]
        )
        assert torch.allclose(res, expected, atol=atol_for_shots(shots), rtol=0)

        res = torch.autograd.functional.jacobian(cost, (x, y))
        assert isinstance(res, tuple) and len(res) == 2
        assert res[0].shape == (4,)
        assert res[1].shape == (4,)

        expected = (
            torch.tensor(
                [
                    [
                        -torch.sin(x) / 2,
                        torch.sin(x) / 2,
                        -torch.sin(x) * torch.cos(y) / 2,
                        torch.sin(x) * torch.cos(y) / 2,
                    ],
                ]
            ),
            torch.tensor(
                [
                    [0, 0, -torch.cos(x) * torch.sin(y) / 2, torch.cos(x) * torch.sin(y) / 2],
                ]
            ),
        )

        assert torch.allclose(res[0], expected[0], atol=atol_for_shots(shots), rtol=0)
        assert torch.allclose(res[1], expected[1], atol=atol_for_shots(shots), rtol=0)


    def test_ragged_differentiation(self, execute_kwargs, device_name, seed, shots):
        """Tests correct output shape and evaluation for a tape
        with prob and expval outputs"""

        if execute_kwargs["diff_method"] == "adjoint":
            pytest.xfail("adjoint diff of probs is not supported.")

        device = get_device(device_name, seed)

        def cost(x, y):
            ops = [qp.RX(x, wires=0), qp.RY(y, 1), qp.CNOT((0, 1))]
            m = [qp.expval(qp.PauliZ(0)), qp.probs(wires=1)]
            tape = qp.tape.QuantumScript(ops, m)
            return torch.hstack(execute([tape], device, **execute_kwargs)[0])

        x = torch.tensor(0.543, requires_grad=True)
        y = torch.tensor(-0.654, requires_grad=True)

        res = cost(x, y)
        expected = torch.tensor(
            [
                torch.cos(x),
                (1 + torch.cos(x) * torch.cos(y)) / 2,
                (1 - torch.cos(x) * torch.cos(y)) / 2,
            ]
        )
        assert torch.allclose(res, expected, atol=atol_for_shots(shots), rtol=0)

        res = torch.autograd.functional.jacobian(cost, (x, y))
        assert isinstance(res, tuple) and len(res) == 2
        assert res[0].shape == (3,)
        assert res[1].shape == (3,)

        expected = (
            torch.tensor(
                [-torch.sin(x), -torch.sin(x) * torch.cos(y) / 2, torch.sin(x) * torch.cos(y) / 2]
            ),
            torch.tensor([0, -torch.cos(x) * torch.sin(y) / 2, torch.cos(x) * torch.sin(y) / 2]),
        )
        assert torch.allclose(res[0], expected[0], atol=atol_for_shots(shots), rtol=0)
        assert torch.allclose(res[1], expected[1], atol=atol_for_shots(shots), rtol=0)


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
                return torch.hstack(res[0] + res[1])
            return torch.hstack(res)

        return _cost_fn


    @staticmethod
    def cost_fn_expected(weights, coeffs1, coeffs2):
        """Analytic value of cost_fn above"""
        a, b, c = coeffs1.clone().detach()
        d = coeffs2[0].clone().detach()
        x, y = weights.clone().detach()
        return torch.tensor(
            [
                -c * torch.sin(x) * torch.sin(y) + torch.cos(x) * (a + b * torch.sin(y)),
                d * torch.cos(x),
            ]
        )


    @staticmethod
    def cost_fn_jacobian(weights, coeffs1, coeffs2):
        """Analytic jacobian of cost_fn above"""
        a, b, c = coeffs1.clone().detach()
        d = coeffs2[0].clone().detach()
        x, y = weights.clone().detach()
        return torch.tensor(
            [
                [
                    -c * torch.cos(x) * torch.sin(y) - torch.sin(x) * (a + b * torch.sin(y)),
                    b * torch.cos(x) * torch.cos(y) - c * torch.cos(y) * torch.sin(x),
                    torch.cos(x),
                    torch.cos(x) * torch.sin(y),
                    -(torch.sin(x) * torch.sin(y)),
                    0,
                ],
                [-d * torch.sin(x), 0, 0, 0, 0, torch.cos(x)],
            ]
        )


    def test_multiple_hamiltonians_not_trainable(self, cost_fn, shots):
        """Test hamiltonian with no trainable parameters."""

        coeffs1 = torch.tensor([0.1, 0.2, 0.3], requires_grad=False)
        coeffs2 = torch.tensor([0.7], requires_grad=False)
        weights = torch.tensor([0.4, 0.5], requires_grad=True)

        res = cost_fn(weights, coeffs1, coeffs2)
        expected = self.cost_fn_expected(weights, coeffs1, coeffs2)
        if shots.has_partitioned_shots:
            assert torch.allclose(res[:2], expected, atol=atol_for_shots(shots), rtol=0)
            assert torch.allclose(res[2:], expected, atol=atol_for_shots(shots), rtol=0)
        else:
            assert torch.allclose(res, expected, atol=atol_for_shots(shots), rtol=0)

        res = torch.autograd.functional.jacobian(lambda w: cost_fn(w, coeffs1, coeffs2), weights)
        expected = self.cost_fn_jacobian(weights, coeffs1, coeffs2)[:, :2]
        if shots.has_partitioned_shots:
            assert torch.allclose(res[:2, :], expected, atol=atol_for_shots(shots), rtol=0)
            assert torch.allclose(res[2:, :], expected, atol=atol_for_shots(shots), rtol=0)
        else:
            assert torch.allclose(res, expected, atol=atol_for_shots(shots), rtol=0)


    def test_multiple_hamiltonians_trainable(self, execute_kwargs, cost_fn, shots):
        """Test hamiltonian with trainable parameters."""
        if execute_kwargs["diff_method"] == "adjoint":
            pytest.skip("trainable hamiltonians not supported with adjoint")

        coeffs1 = torch.tensor([0.1, 0.2, 0.3], requires_grad=True)
        coeffs2 = torch.tensor([0.7], requires_grad=True)
        weights = torch.tensor([0.4, 0.5], requires_grad=True)

        res = cost_fn(weights, coeffs1, coeffs2)
        expected = self.cost_fn_expected(weights, coeffs1, coeffs2)
        if shots.has_partitioned_shots:
            assert torch.allclose(res[:2], expected, atol=atol_for_shots(shots), rtol=0)
            assert torch.allclose(res[2:], expected, atol=atol_for_shots(shots), rtol=0)
        else:
            assert torch.allclose(res, expected, atol=atol_for_shots(shots), rtol=0)

        res = torch.hstack(torch.autograd.functional.jacobian(cost_fn, (weights, coeffs1, coeffs2)))
        expected = self.cost_fn_jacobian(weights, coeffs1, coeffs2)
        if shots.has_partitioned_shots:
            assert torch.allclose(res[:2, :], expected, atol=atol_for_shots(shots), rtol=0)
            assert torch.allclose(res[2:, :], expected, atol=atol_for_shots(shots), rtol=0)
        else:
            assert torch.allclose(res, expected, atol=atol_for_shots(shots), rtol=0)
