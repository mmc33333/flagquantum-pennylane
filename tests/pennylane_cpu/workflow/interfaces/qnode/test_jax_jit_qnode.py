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
"""Integration tests for using the JAX-JIT interface with a QNode"""

from pennylane_cpu.backend import fq_qubit


import pytest


import pennylane as qp
from pennylane import numpy as np
from pennylane import qnode
from pennylane.devices import DefaultQubit
from pennylane.exceptions import DeviceError


pytestmark = pytest.mark.jax


jax = pytest.importorskip("jax")


@pytest.mark.parametrize("interface", ["auto", "jax", "jax-jit"])
class TestShotsIntegration:
    """Test that the QNode correctly changes shot value, and
    remains differentiable."""


    def test_diff_method_None(self, interface):
        """Test device works with diff_method=None."""
        dev = fq_qubit()

        @jax.jit
        @qp.qnode(dev, diff_method=None, interface=interface)
        def circuit(x):
            qp.RX(x, wires=0)
            return qp.expval(qp.PauliZ(0))

        assert jax.numpy.allclose(circuit(jax.numpy.array(0.0)), 1)


    @pytest.mark.skip("jax.jit does not work with sample")
    def test_changing_shots(self, interface):
        """Test that changing shots works on execution"""
        a, b = jax.numpy.array([0.543, -0.654])

        @qnode(fq_qubit(), diff_method=qp.gradients.param_shift, interface=interface)
        def circuit(a, b):
            qp.RY(a, wires=0)
            qp.RX(b, wires=1)
            qp.CNOT(wires=[0, 1])
            return qp.sample(wires=(0, 1))

        # execute with device default shots (None)
        with pytest.raises(DeviceError):
            circuit(a, b)

        # execute with shots=100
        res = qp.set_shots(shots=100)(circuit)(a, b)
        assert res.shape == (100, 2)


    def test_gradient_integration(self, interface):
        """Test that temporarily setting the shots works
        for gradient computations"""
        a, b = jax.numpy.array([0.543, -0.654])

        @qp.set_shots(shots=30000)
        @qnode(fq_qubit(), diff_method=qp.gradients.param_shift, interface=interface)
        def cost_fn(a, b):
            qp.RY(a, wires=0)
            qp.RX(b, wires=1)
            qp.CNOT(wires=[0, 1])
            return qp.expval(qp.PauliY(1))

        jit_cost_fn = jax.jit(cost_fn)
        res = jax.grad(jit_cost_fn, argnums=[0, 1])(a, b)

        expected = [np.sin(a) * np.sin(b), -np.cos(a) * np.cos(b)]
        assert np.allclose(res, expected, atol=0.1, rtol=0)


    def test_update_diff_method(self, interface):
        """Test that temporarily setting the shots updates the diff method"""
        a, b = jax.numpy.array([0.543, -0.654])

        dev = fq_qubit()

        @qnode(dev, interface=interface)
        def cost_fn(a, b):
            qp.RY(a, wires=0)
            qp.RX(b, wires=1)
            qp.CNOT(wires=[0, 1])
            return qp.expval(qp.PauliY(1))

        with dev.tracker:
            jax.grad(qp.set_shots(cost_fn, shots=100))(a, b)
        # since we are using finite shots, use parameter shift
        assert dev.tracker.totals["executions"] == 3

        # if we use the default shots value of None, backprop can now be used
        with dev.tracker:
            jax.grad(cost_fn)(a, b)
        assert dev.tracker.totals["executions"] == 1


    @pytest.mark.parametrize("shots", [10000, 10005])
    def test_finite_shot_single_measurements(self, interface, shots, seed):
        """Test jax-jit can work with shot vectors and returns correct shapes."""

        dev = qp.device("flagquantum.qubit", seed=seed)

        @jax.jit
        @qp.set_shots(shots)
        @qp.qnode(dev, interface=interface, diff_method="parameter-shift")
        def circuit(x):
            qp.RX(x, wires=0)
            return qp.var(qp.PauliZ(0))

        res = circuit(0.5)
        expected = 1 - np.cos(0.5) ** 2
        assert qp.math.allclose(res, expected, atol=1 / qp.math.sqrt(shots), rtol=0.03)

        g = jax.jacobian(circuit)(0.5)
        expected_g = 2 * np.cos(0.5) * np.sin(0.5)
        assert qp.math.allclose(g, expected_g, atol=1 / qp.math.sqrt(shots), rtol=0.03)


    @pytest.mark.parametrize("shots", [10000, 10005])
    def test_finite_shot_multiple_measurements(self, interface, shots, seed):
        """Test jax-jit can work with shot vectors and returns correct shapes."""

        dev = qp.device("flagquantum.qubit", seed=seed)

        @jax.jit
        @qp.set_shots(shots)
        @qp.qnode(dev, interface=interface, diff_method="parameter-shift")
        def circuit(x):
            qp.RX(x, wires=0)
            return qp.expval(qp.PauliZ(0)), qp.probs(wires=0)

        res = circuit(0.5)
        expected = np.cos(0.5)
        assert qp.math.allclose(res[0], expected, atol=1 / qp.math.sqrt(shots), rtol=0.03)

        expected_probs = np.array([np.cos(0.25) ** 2, np.sin(0.25) ** 2])
        assert qp.math.allclose(res[1], expected_probs, atol=1 / qp.math.sqrt(shots), rtol=0.03)


    @pytest.mark.parametrize("shots", [(10, 10), (10, 15)])
    def test_shot_vectors_single_measurements(self, interface, shots, seed):
        """Test jax-jit can work with shot vectors and returns correct shapes."""

        dev = qp.device("flagquantum.qubit", seed=seed)

        @jax.jit
        @qp.set_shots(shots)
        @qp.qnode(dev, interface=interface, diff_method="parameter-shift")
        def circuit(x):
            qp.RX(x, wires=0)
            return qp.var(qp.PauliZ(0))

        res = circuit(0.5)

        # Test return shapes for shot vectors
        assert isinstance(res, tuple)
        assert len(res) == 2  # Two different shot counts
        assert all(isinstance(r, jax.numpy.ndarray) for r in res)
        assert all(r.shape == () for r in res)  # Scalar outputs

        g = jax.jacobian(circuit)(0.5)

        # Test gradient shapes for shot vectors
        assert isinstance(g, tuple)
        assert len(g) == 2  # Two different shot counts
        assert all(isinstance(gr, jax.numpy.ndarray) for gr in g)
        assert all(gr.shape == () for gr in g)  # Scalar gradients


    @pytest.mark.parametrize("shots", [(10, 10), (10, 15)])
    def test_shot_vectors_multiple_measurements(self, interface, shots, seed):
        """Test jax-jit can work with shot vectors and returns correct shapes for multiple measurements."""

        dev = qp.device("flagquantum.qubit", seed=seed)

        @jax.jit
        @qp.set_shots(shots)
        @qp.qnode(dev, interface=interface, diff_method="parameter-shift")
        def circuit(x):
            qp.RX(x, wires=0)
            return qp.expval(qp.PauliZ(0)), qp.probs(wires=0)

        res = circuit(0.5)

        # Test return shapes for shot vectors with multiple measurements
        assert isinstance(res, tuple)
        assert len(res) == 2  # Two different shot counts

        # Each shot count should return a tuple of (expval, probs)
        for shot_res in res:
            assert isinstance(shot_res, tuple)
            assert len(shot_res) == 2  # expval and probs

            # expval should be scalar
            assert isinstance(shot_res[0], jax.numpy.ndarray)
            assert shot_res[0].shape == ()

            # probs should be 1D array with 2 elements (for 1 qubit)
            assert isinstance(shot_res[1], jax.numpy.ndarray)
            assert shot_res[1].shape == (2,)


hessian_fn = [
    jax.hessian,
    lambda fn, argnums=0: jax.jacrev(jax.jacfwd(fn, argnums=argnums), argnums=argnums),
    lambda fn, argnums=0: jax.jacfwd(jax.jacrev(fn, argnums=argnums), argnums=argnums),
]


@pytest.mark.parametrize("hessian", hessian_fn)
@pytest.mark.parametrize("diff_method", ["parameter-shift", "hadamard"])
def test_jax_device_hessian_shots(hessian, diff_method):
    """The hessian of multiple measurements with a multiple param array return a single array."""

    gradient_kwargs = {}
    if diff_method == "hadamard":
        gradient_kwargs["mode"] = "direct"

    @jax.jit
    @qp.set_shots(shots=10000)
    @qp.qnode(fq_qubit(), diff_method=diff_method, max_diff=2, gradient_kwargs=gradient_kwargs)
    def circuit(x):
        qp.RY(x[0], wires=0)
        qp.RX(x[1], wires=0)
        return qp.expval(qp.PauliZ(0))

    x = jax.numpy.array([1.0, 2.0])
    a, b = x

    hess = jax.jit(hessian(circuit))(x)

    expected_hess = [
        [-np.cos(a) * np.cos(b), np.sin(a) * np.sin(b)],
        [np.sin(a) * np.sin(b), -np.cos(a) * np.cos(b)],
    ]
    shots_tol = 0.1
    assert np.allclose(hess, expected_hess, atol=shots_tol, rtol=0)


class TestSinglePrecision:
    """Tests for compatibility with single precision mode."""


    @pytest.mark.usefixtures("preserve_jax_x64")
    @pytest.mark.parametrize("diff_method", ("adjoint", "parameter-shift"))
    def test_float32_return(self, diff_method):
        """Test that jax jit works when float64 mode is disabled."""
        jax.config.update("jax_enable_x64", False)

        @jax.jit
        @qp.qnode(qp.device("flagquantum.qubit"), diff_method=diff_method)
        def circuit(x):
            qp.RX(x, wires=0)
            return qp.expval(qp.PauliZ(0))

        grad = jax.grad(circuit)(jax.numpy.array(0.1))
        assert qp.math.allclose(grad, -np.sin(0.1))


    @pytest.mark.xfail(reason="complex input to RX is not supported.")
    @pytest.mark.usefixtures("preserve_jax_x64")
    @pytest.mark.parametrize("diff_method", ("adjoint", "finite-diff"))
    def test_complex64_return(self, diff_method):
        """Test that jax jit works with differentiating the state."""
        jax.config.update("jax_enable_x64", False)

        # finite diff with float32 ...
        tol = 5e-2 if diff_method == "finite-diff" else 1e-6

        @jax.jit
        @qp.qnode(qp.device("flagquantum.qubit", wires=1), diff_method=diff_method)
        def circuit(x):
            qp.RX(x, wires=0)
            return qp.state()

        j = jax.jacobian(circuit, holomorphic=True)(jax.numpy.array(0.1 + 0j))
        assert qp.math.allclose(j, [-np.sin(0.05) / 2, -np.cos(0.05) / 2 * 1j], atol=tol)


    @pytest.mark.usefixtures("preserve_jax_x64")
    def test_int32_return(self):
        """Test that jax jit forward execution works with samples and int32"""

        jax.config.update("jax_enable_x64", False)

        @jax.jit
        @qp.qnode(qp.device("flagquantum.qubit"), diff_method=qp.gradients.param_shift, shots=10)
        def circuit(x):
            qp.RX(x, wires=0)
            return qp.sample(wires=0)

        _ = circuit(jax.numpy.array(0.1))
