# Copyright 2023 Xanadu Quantum Technologies Inc.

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
Tests for the jacobian product calculator classes.
"""


from functools import partial


import numpy as np
import pytest


from param_shift_dev import ParamShiftDerivativesDevice


import pennylane as qp


from pennylane.measurements import Shots
from pennylane.workflow.jacobian_products import (
    DeviceDerivatives,
    DeviceJacobianProducts,
    JacobianProductCalculator,
    NoGradients,
    TransformJacobianProducts,
)


adjoint_config = qp.devices.ExecutionConfig(gradient_method="adjoint")
ps_config = qp.devices.ExecutionConfig(gradient_method="parameter-shift")


def inner_execute_numpy(tapes, seed):
    dev = qp.device("flagquantum.qubit", seed=seed)
    return dev.execute(tapes)


def param_shift_jpc(seed):
    """Parameter-shift rule Jacobian product calculator."""
    inner_execute = partial(inner_execute_numpy, seed=seed)
    return TransformJacobianProducts(inner_execute, qp.gradients.param_shift)


def param_shift_cached_jpc(seed):
    """Parameter-shift rule Jacobian product calculator with cached Jacobian."""
    inner_execute = partial(inner_execute_numpy, seed=seed)
    return TransformJacobianProducts(
        inner_execute, qp.gradients.param_shift, cache_full_jacobian=True
    )


def hadamard_grad_jpc(seed):
    """Hadamard-test Jacobian product calculator."""
    inner_execute = partial(inner_execute_numpy, seed=seed)
    kwargs = {"aux_wire": "aux", "mode": "standard"}
    return TransformJacobianProducts(inner_execute, qp.gradients.hadamard_grad, kwargs)


def device_jacs(seed):
    return DeviceDerivatives(qp.device("flagquantum.qubit", seed=seed), adjoint_config)


def device_ps_jacs(seed):
    return DeviceDerivatives(ParamShiftDerivativesDevice(seed=seed), ps_config)


def device_native_jps(seed):
    return DeviceJacobianProducts(qp.device("flagquantum.qubit", seed=seed), adjoint_config)


def device_ps_native_jps(seed):
    return DeviceJacobianProducts(ParamShiftDerivativesDevice(seed=seed), ps_config)


def lightning_vjps(seed):
    dev_lightning = qp.device("lightning.qubit", wires=5, seed=seed)
    return DeviceJacobianProducts(dev_lightning, execution_config=adjoint_config)


transform_jpc_matrix = [param_shift_jpc, param_shift_cached_jpc, hadamard_grad_jpc]
dev_deriv_matrix = [device_jacs, device_ps_jacs]
dev_jpc_matrix = [device_native_jps, device_ps_native_jps, lightning_vjps]
jpc_matrix = transform_jpc_matrix + dev_deriv_matrix + dev_jpc_matrix


def _accepts_finite_shots(jpc):
    if isinstance(jpc, TransformJacobianProducts):
        return True
    if isinstance(jpc, (DeviceDerivatives, DeviceJacobianProducts)):
        return isinstance(jpc._device, ParamShiftDerivativesDevice)
    return False


def _accepts_partitioned_shots(jpc):
    if not _accepts_finite_shots(jpc):
        return False
    if isinstance(jpc, TransformJacobianProducts):
        return not jpc._gradient_transform is qp.gradients.hadamard_grad
    return True


def _tol_for_shots(shots):
    return 0.05 if shots else 1e-6


@pytest.mark.parametrize("jpc", jpc_matrix)
@pytest.mark.parametrize("shots", (None, 10000, (10000, 10000)))
class TestJacobianProductResults:
    """Test first order results for the matrix of jpc options."""


    def test_execute_jvp_basic(self, jpc, shots, seed):
        """Test execute_and_compute_jvp for a simple single input single output."""
        jpc = jpc(seed)
        if shots and not _accepts_finite_shots(jpc):
            pytest.skip("jpc does not work with finite shots.")
        if isinstance(jpc, DeviceJacobianProducts) and "lightning" in jpc._device.name:
            pytest.xfail("Lightning devices don't have JVP method")

        x = 0.92
        tape = qp.tape.QuantumScript([qp.RX(x, 0)], [qp.expval(qp.PauliZ(0))], shots=shots)
        tangents = ((0.5,),)
        res, jvp = jpc.execute_and_compute_jvp((tape,), tangents)

        if tape.shots.has_partitioned_shots:
            assert len(res[0]) == 2
            assert len(jvp[0]) == 2
        else:
            assert qp.math.shape(res[0]) == tuple()
            assert qp.math.shape(jvp[0]) == tuple()

        assert qp.math.allclose(res[0], np.cos(x), atol=_tol_for_shots(shots))
        assert qp.math.allclose(jvp[0], -0.5 * np.sin(x), atol=_tol_for_shots(shots))

        if tape.shots.has_partitioned_shots:
            assert qp.math.allclose(res[0][1], np.cos(x), atol=_tol_for_shots(shots))
            assert qp.math.allclose(jvp[0][1], -0.5 * np.sin(x), atol=_tol_for_shots(shots))


    def test_vjp_basic(self, jpc, shots, seed):
        """Test compute_vjp for a simple single input single output."""

        jpc = jpc(seed)

        if shots and not _accepts_finite_shots(jpc):
            pytest.skip("jpc does not work with finite shots.")

        x = -0.294
        tape = qp.tape.QuantumScript([qp.RX(x, 0)], [qp.expval(qp.PauliZ(0))], shots=shots)

        dy = ((1.1, 0.7),) if tape.shots.has_partitioned_shots else (1.8,)
        vjp = jpc.compute_vjp((tape,), dy)

        assert qp.math.allclose(vjp[0], -1.8 * np.sin(x), atol=_tol_for_shots(shots))


    def test_jacobian_basic(self, jpc, shots, seed):
        """Test compute_jacobian for a simple single input single output."""
        jpc = jpc(seed)
        if shots and not _accepts_finite_shots(jpc):
            pytest.skip("jpc does not work with finite shots.")

        x = 1.62
        tape = qp.tape.QuantumScript([qp.RX(x, 0)], [qp.expval(qp.PauliZ(0))], shots=shots)
        jac = jpc.compute_jacobian((tape,))

        assert qp.math.allclose(jac, -np.sin(x), atol=_tol_for_shots(shots))


    def test_execute_jacobian_basic(self, jpc, shots, seed):
        """Test execute_and_compute_jacobian for a simple single input single output."""
        jpc = jpc(seed)
        if shots and not _accepts_finite_shots(jpc):
            pytest.skip("jpc does not work with finite shots.")

        x = 1.62
        tape = qp.tape.QuantumScript([qp.RX(x, 0)], [qp.expval(qp.PauliZ(0))], shots=shots)
        results, jacs = jpc.execute_and_compute_jacobian((tape,))
        assert qp.math.allclose(results[0], np.cos(x), atol=_tol_for_shots(shots))
        assert qp.math.allclose(jacs, -np.sin(x), atol=_tol_for_shots(shots))


    def test_batch_execute_jvp(self, jpc, shots, seed):
        """Test execute_and_compute_jvp on a batch with ragged observables and parameters.."""
        jpc = jpc(seed)
        if shots and not _accepts_finite_shots(jpc):
            pytest.skip("jpc does not work with finite shots.")
        if isinstance(jpc, DeviceJacobianProducts) and "lightning" in jpc._device.name:
            pytest.skip("Lightning devices don't have JVP method")
        x = -0.92
        y = 0.84
        phi = 1.62

        tape1 = qp.tape.QuantumScript(
            [qp.RX(x, 0), qp.RY(y, 1), qp.CNOT((0, 1))],
            [qp.expval(qp.PauliX(1)), qp.expval(qp.PauliY(0))],
        )
        tape2 = qp.tape.QuantumScript(
            [qp.Hadamard(0), qp.IsingXX(phi, wires=(0, 1))],
            [qp.expval(qp.PauliZ(1))],
            shots=shots,
        )

        tangents = ((2.0, 3.0), (0.5,))

        res, jvps = jpc.execute_and_compute_jvp((tape1, tape2), tangents)

        assert qp.math.allclose(res[0][0], np.sin(y), atol=_tol_for_shots(shots))
        assert qp.math.allclose(res[0][1], -np.sin(x) * np.sin(y), atol=_tol_for_shots(shots))
        assert qp.math.allclose(res[1], np.cos(phi), atol=_tol_for_shots(shots))

        assert qp.math.allclose(jvps[0][0], 3.0 * np.cos(y), atol=_tol_for_shots(shots))
        assert qp.math.allclose(
            jvps[0][1],
            -2.0 * np.cos(x) * np.sin(y) - 3.0 * np.sin(x) * np.cos(y),
            atol=_tol_for_shots(shots),
        )
        assert qp.math.allclose(jvps[1], -0.5 * np.sin(phi), atol=_tol_for_shots(shots))


    def test_batch_vjp(self, jpc, shots, seed):
        """Test compute_vjp on a batch with ragged observables and parameters."""

        jpc = jpc(seed)
        if shots and not _accepts_finite_shots(jpc):
            pytest.skip("jpc does not work with finite shots.")
        if Shots(shots).has_partitioned_shots and not _accepts_partitioned_shots(jpc):
            pytest.skip(
                "hadamard gradient does not support multiple measurements with partitioned shots."
            )

        x = 0.385
        y = 1.92
        phi = -1.05

        tape1 = qp.tape.QuantumScript(
            [qp.RX(x, 0), qp.RY(y, 1), qp.CNOT((0, 1))],
            [qp.expval(qp.PauliX(1)), qp.expval(qp.PauliY(0))],
            shots=shots,
        )
        tape2 = qp.tape.QuantumScript(
            [qp.Hadamard(0), qp.IsingXX(phi, wires=(0, 1))],
            [qp.expval(qp.PauliZ(1))],
            shots=shots,
        )

        if tape1.shots.has_partitioned_shots:
            dy1 = ((0.3, 0.2), (0.2, 0.4))
            dy2 = (0.4, 0.5)
            dy = (dy1, dy2)
        else:
            dy = ((0.5, 0.6), 0.9)

        vjps = jpc.compute_vjp((tape1, tape2), dy)

        assert qp.math.allclose(
            vjps[0][0], -0.6 * np.cos(x) * np.sin(y), atol=_tol_for_shots(shots)
        )  # dx
        assert qp.math.allclose(
            vjps[0][1], 0.5 * np.cos(y) - 0.6 * np.sin(x) * np.cos(y), atol=_tol_for_shots(shots)
        )  # dy
        assert qp.math.allclose(vjps[1], -0.9 * np.sin(phi), atol=_tol_for_shots(shots))


    def test_batch_jacobian(self, jpc, shots, seed):
        """Test compute_jacobian on a batch with ragged observables and parameters."""
        jpc = jpc(seed)
        if shots and not _accepts_finite_shots(jpc):
            pytest.skip("jpc does not work with finite shots.")
        if Shots(shots).has_partitioned_shots and not _accepts_partitioned_shots(jpc):
            pytest.skip(
                "hadamard gradient does not work with partitioned shots and multiple measurements."
            )

        x = np.array(0.28)
        y = np.array(1.62)
        phi = np.array(0.6293)

        tape1 = qp.tape.QuantumScript(
            [qp.RX(x, 0), qp.RY(y, 1), qp.CNOT((0, 1))],
            [qp.expval(qp.PauliX(1)), qp.expval(qp.PauliY(0))],
            shots=shots,
        )
        tape2 = qp.tape.QuantumScript(
            [qp.Hadamard(0), qp.IsingXX(phi, wires=(0, 1))],
            [qp.expval(qp.PauliZ(1))],
            shots=shots,
        )

        # note reversed order of tapes in this test
        jacs = jpc.compute_jacobian((tape2, tape1))

        if tape1.shots.has_partitioned_shots:
            for i in [0, 1]:
                assert qp.math.allclose(jacs[0][i], -np.sin(phi), atol=_tol_for_shots(shots))
                assert qp.math.allclose(jacs[1][i][0][0], 0, atol=_tol_for_shots(shots))
                assert qp.math.allclose(jacs[1][i][0][1], np.cos(y), atol=_tol_for_shots(shots))
                assert qp.math.allclose(
                    jacs[1][i][1][0], -np.cos(x) * np.sin(y), atol=_tol_for_shots(shots)
                )
                assert qp.math.allclose(
                    jacs[1][i][1][1], -np.sin(x) * np.cos(y), atol=_tol_for_shots(shots)
                )
        else:
            assert qp.math.allclose(jacs[0], -np.sin(phi), atol=_tol_for_shots(shots))
            assert qp.math.allclose(jacs[1][0][0], 0, atol=_tol_for_shots(shots))
            assert qp.math.allclose(jacs[1][0][1], np.cos(y), atol=_tol_for_shots(shots))
            assert qp.math.allclose(
                jacs[1][1][0], -np.cos(x) * np.sin(y), atol=_tol_for_shots(shots)
            )
            assert qp.math.allclose(
                jacs[1][1][1], -np.sin(x) * np.cos(y), atol=_tol_for_shots(shots)
            )


    def test_batch_execute_jacobian(self, jpc, shots, seed):
        """Test execute_and_compute_jacobian on a batch with ragged observables and parameters."""

        jpc = jpc(seed)
        if shots and not _accepts_finite_shots(jpc):
            pytest.skip("jpc does not work with finite shots.")
        if Shots(shots).has_partitioned_shots and not _accepts_partitioned_shots(jpc):
            pytest.skip(
                "hadamard gradient does not work with partitioned shots and multiple measurements."
            )

        x = np.array(0.28)
        y = np.array(1.62)
        phi = np.array(0.6293)

        tape1 = qp.tape.QuantumScript(
            [qp.RX(x, 0), qp.RY(y, 1), qp.CNOT((0, 1))],
            [qp.expval(qp.PauliX(1)), qp.expval(qp.PauliY(0))],
            shots=shots,
        )
        tape2 = qp.tape.QuantumScript(
            [qp.Hadamard(0), qp.IsingXX(phi, wires=(0, 1))],
            [qp.expval(qp.PauliZ(1))],
            shots=shots,
        )

        # note reversed order of tapes in this test
        res, jacs = jpc.execute_and_compute_jacobian((tape2, tape1))

        if tape1.shots.has_partitioned_shots:
            for i in [0, 1]:
                assert qp.math.allclose(res[1][i][0], np.sin(y), atol=_tol_for_shots(shots))
                assert qp.math.allclose(
                    res[1][i][1], -np.sin(x) * np.sin(y), atol=_tol_for_shots(shots)
                )
                assert qp.math.allclose(res[0][i], np.cos(phi), atol=_tol_for_shots(shots))

                assert qp.math.allclose(jacs[1][i][0][0], 0, atol=_tol_for_shots(shots))
                assert qp.math.allclose(jacs[1][i][0][1], np.cos(y), atol=_tol_for_shots(shots))
                assert qp.math.allclose(
                    jacs[1][i][1][0], -np.cos(x) * np.sin(y), atol=_tol_for_shots(shots)
                )
                assert qp.math.allclose(
                    jacs[1][i][1][1], -np.sin(x) * np.cos(y), atol=_tol_for_shots(shots)
                )
                assert qp.math.allclose(jacs[0][i], -np.sin(phi), atol=_tol_for_shots(shots))
        else:
            assert qp.math.allclose(res[1][0], np.sin(y), atol=_tol_for_shots(shots))
            assert qp.math.allclose(res[1][1], -np.sin(x) * np.sin(y), atol=_tol_for_shots(shots))
            assert qp.math.allclose(res[0], np.cos(phi), atol=_tol_for_shots(shots))

            assert qp.math.allclose(jacs[0], -np.sin(phi), atol=_tol_for_shots(shots))
            assert qp.math.allclose(jacs[1][0][0], 0, atol=_tol_for_shots(shots))
            assert qp.math.allclose(jacs[1][0][1], np.cos(y), atol=_tol_for_shots(shots))
            assert qp.math.allclose(
                jacs[1][1][0], -np.cos(x) * np.sin(y), atol=_tol_for_shots(shots)
            )
            assert qp.math.allclose(
                jacs[1][1][1], -np.sin(x) * np.cos(y), atol=_tol_for_shots(shots)
            )


@pytest.mark.parametrize("jpc", transform_jpc_matrix + [device_ps_jacs])
class TestProbsTransformJacobians:
    """Testing results when probabilities are returned. This only works with gradient transforms."""


    def test_execute_jvp_multi_params_multi_out(self, jpc, seed):
        """Test execute_and_compute_jvp with multiple parameters and multiple outputs"""
        x = 0.62
        y = 2.64
        ops = [qp.RY(y, 0), qp.RX(x, 0)]
        measurements = [qp.probs(wires=0), qp.expval(qp.PauliZ(0))]
        tape1 = qp.tape.QuantumScript(ops, measurements)

        phi = 0.623
        ops2 = [qp.Hadamard(0), qp.IsingXX(phi, wires=(0, 1))]
        measurements2 = [qp.expval(qp.PauliZ(0)), qp.expval(qp.PauliZ(1))]
        tape2 = qp.tape.QuantumScript(ops2, measurements2)

        tangents = (1.5, 2.5)
        tangents2 = (0.6,)
        res, jvp = jpc(seed).execute_and_compute_jvp((tape1, tape2), (tangents, tangents2))

        expected_res00 = 0.5 * np.array([1 + np.cos(x) * np.cos(y), 1 - np.cos(x) * np.cos(y)])
        assert qp.math.allclose(res[0][0], expected_res00)

        expected_res01 = np.cos(x) * np.cos(y)
        assert qp.math.allclose(res[0][1], expected_res01)

        assert qp.math.allclose(res[1][0], 0)
        assert qp.math.allclose(res[1][1], np.cos(phi))

        res0dx = 0.5 * np.array([-np.sin(x) * np.cos(y), np.sin(x) * np.cos(y)])
        res0dy = 0.5 * np.array([-np.cos(x) * np.sin(y), np.cos(x) * np.sin(y)])
        expected_jvp00 = 2.5 * res0dx + 1.5 * res0dy
        assert qp.math.allclose(expected_jvp00, jvp[0][0])

        expected_jvp01 = -2.5 * np.sin(x) * np.cos(y) - 1.5 * np.cos(x) * np.sin(y)
        assert qp.math.allclose(expected_jvp01, jvp[0][1])

        assert qp.math.allclose(jvp[1][0], 0)
        assert qp.math.allclose(jvp[1][1], -0.6 * np.sin(phi))


    def test_execute_jacobian_multi_params_multi_out(self, jpc, seed):
        """Test execute_and_compute_jacobian with multiple parameters and multiple outputs"""
        x = 0.93
        y = -0.83
        ops = [qp.RY(y, 0), qp.RX(x, 0)]
        measurements = [qp.probs(wires=0), qp.expval(qp.PauliZ(0))]
        tape1 = qp.tape.QuantumScript(ops, measurements)

        phi = 0.545
        ops2 = [qp.Hadamard(0), qp.IsingXX(phi, wires=(0, 1))]
        measurements2 = [qp.expval(qp.PauliZ(0)), qp.expval(qp.PauliZ(1))]
        tape2 = qp.tape.QuantumScript(ops2, measurements2)

        res, jac = jpc(seed).execute_and_compute_jacobian((tape1, tape2))

        expected_res00 = 0.5 * np.array([1 + np.cos(x) * np.cos(y), 1 - np.cos(x) * np.cos(y)])
        assert qp.math.allclose(res[0][0], expected_res00)

        expected_res01 = np.cos(x) * np.cos(y)
        assert qp.math.allclose(res[0][1], expected_res01)

        assert qp.math.allclose(res[1][0], 0)
        assert qp.math.allclose(res[1][1], np.cos(phi))

        # first tape, first measurement, first parameters (y)
        expected = 0.5 * np.array([-np.cos(x) * np.sin(y), np.cos(x) * np.sin(y)])
        assert qp.math.allclose(jac[0][0][0], expected)

        # first tape, first measurement, second parameter (x)
        expected = 0.5 * np.array([-np.sin(x) * np.cos(y), np.sin(x) * np.cos(y)])
        assert qp.math.allclose(jac[0][0][1], expected)

        # first tape, second measurement, first parameter(y)
        expected = -np.cos(x) * np.sin(y)
        assert qp.math.allclose(jac[0][1][0], expected)
        # first tape, second measurement, second parameter (x)
        expected = -np.sin(x) * np.cos(y)
        assert qp.math.allclose(jac[0][1][1], expected)

        # second tape, first measurement, only parameter
        assert qp.math.allclose(jac[1][0], 0)
        # second tape, second measurement, only parameter
        assert qp.math.allclose(jac[1][1], -np.sin(phi))


    def test_vjp_multi_params_multi_out(self, jpc, seed):
        """Test compute_vjp with multiple parameters and multiple outputs."""

        x = 0.62
        y = 2.64
        ops = [qp.RY(y, 0), qp.RX(x, 0)]
        measurements = [qp.probs(wires=0), qp.expval(qp.PauliZ(0))]
        tape1 = qp.tape.QuantumScript(ops, measurements)

        phi = 0.623
        ops2 = [qp.Hadamard(0), qp.IsingXX(phi, wires=(0, 1))]
        measurements2 = [qp.expval(qp.PauliZ(0)), qp.expval(qp.PauliZ(1))]
        tape2 = qp.tape.QuantumScript(ops2, measurements2)

        dy = (np.array([0.25, 0.5]), 1.5)
        dy2 = (0.7, 0.8)
        vjps = jpc(seed).compute_vjp((tape1, tape2), (dy, dy2))

        dy = (
            0.5 * 0.25 * np.cos(x) * -np.sin(y)
            + 0.5 * 0.5 * np.cos(x) * np.sin(y)
            + 1.5 * np.cos(x) * -np.sin(y)
        )
        assert qp.math.allclose(vjps[0][0], dy)

        dx = (
            0.5 * 0.25 * -np.sin(x) * np.cos(y)
            + 0.5 * 0.5 * np.sin(x) * np.cos(y)
            + 1.5 * -np.sin(x) * np.cos(y)
        )
        assert qp.math.allclose(vjps[0][1], dx)

        assert qp.math.allclose(vjps[1], -0.8 * np.sin(phi))


    def test_jac_multi_params_multi_out(self, jpc, seed):
        """Test compute_jacobian with multiple parameters and multiple measurements."""

        x = 0.62
        y = 2.64
        ops = [qp.RY(y, 0), qp.RX(x, 0)]
        measurements = [qp.probs(wires=0), qp.expval(qp.PauliZ(0))]
        tape1 = qp.tape.QuantumScript(ops, measurements)

        phi = 0.623
        ops2 = [qp.Hadamard(0), qp.IsingXX(phi, wires=(0, 1))]
        measurements2 = [qp.expval(qp.PauliZ(0)), qp.expval(qp.PauliZ(1))]
        tape2 = qp.tape.QuantumScript(ops2, measurements2)

        jac = jpc(seed).compute_jacobian((tape1, tape2))

        # first tape, first measurement, first parameters (y)
        expected = 0.5 * np.array([-np.cos(x) * np.sin(y), np.cos(x) * np.sin(y)])
        assert qp.math.allclose(jac[0][0][0], expected)

        # first tape, first measurement, second parameter (x)
        expected = 0.5 * np.array([-np.sin(x) * np.cos(y), np.sin(x) * np.cos(y)])
        assert qp.math.allclose(jac[0][0][1], expected)

        # first tape, second measurement, first parameter(y)
        expected = -np.cos(x) * np.sin(y)
        assert qp.math.allclose(jac[0][1][0], expected)
        # first tape, second measurement, second parameter (x)
        expected = -np.sin(x) * np.cos(y)
        assert qp.math.allclose(jac[0][1][1], expected)

        # second tape, first measurement, only parameter
        assert qp.math.allclose(jac[1][0], 0)
        # second tape, second measurement, only parameter
        assert qp.math.allclose(jac[1][1], -np.sin(phi))
