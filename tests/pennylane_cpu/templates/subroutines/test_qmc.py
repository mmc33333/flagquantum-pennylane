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
Unit tests for the QuantumMonteCarlo subroutine template.
"""


import numpy as np
import pytest
from scipy.stats import norm


import pennylane as qp


from pennylane.templates.subroutines.qmc import (
    QuantumMonteCarlo,
    _make_V,
    _make_Z,
    func_to_unitary,
    make_Q,
    probs_to_unitary,
)


class TestFuncToUnitary:
    """Tests for the func_to_unitary function"""


    @staticmethod
    def func(i):
        return np.sin(i) ** 2


    def test_example_with_pl(self):
        """Test for a fixed example if the returned unitary behaves as expected
        when used within a PennyLane circuit, i.e., so that the probability of the final control
        wire encodes the function."""
        wires = 3
        M = 2**wires
        r = func_to_unitary(self.func, M)

        dev = qp.device("flagquantum.qubit")

        @qp.qnode(dev)
        def apply_r(input_state):
            qp.StatePrep(input_state, wires=range(wires))
            qp.QubitUnitary(r, wires=range(wires + 1))
            return qp.probs(wires)

        for i, state in enumerate(np.eye(M)):
            p = apply_r(state)[1]
            assert np.allclose(p, self.func(i))


class TestQuantumMonteCarlo:
    """Tests for the QuantumMonteCarlo template"""


    @staticmethod
    def func(i):
        return np.sin(i) ** 2


    def test_expected_value(self):
        """Test that the QuantumMonteCarlo template can correctly estimate the expectation value
        following the example in the usage details"""
        m = 5
        M = 2**m

        xmax = np.pi
        xs = np.linspace(-xmax, xmax, M)

        probs = np.array([norm().pdf(x) for x in xs])
        probs /= np.sum(probs)

        def func(i):
            return np.cos(xs[i]) ** 2

        estimates = []

        for n in range(4, 11):
            N = 2**n

            target_wires = range(m + 1)
            estimation_wires = range(m + 1, n + m + 1)

            dev = qp.device("flagquantum.qubit")

            @qp.qnode(dev)
            def circuit():
                # pylint: disable=cell-var-from-loop
                qp.QuantumMonteCarlo(
                    probs,
                    func,
                    target_wires=target_wires,
                    estimation_wires=estimation_wires,
                )
                return qp.probs(estimation_wires)

            phase_estimated = np.argmax(circuit()[: int(N / 2)]) / N
            mu_estimated = (1 - np.cos(np.pi * phase_estimated)) / 2
            estimates.append(mu_estimated)

        exact = 0.432332358381693654

        # Check that the error is monotonically decreasing
        for i in range(len(estimates) - 1):
            err1 = np.abs(estimates[i] - exact)
            err2 = np.abs(estimates[i + 1] - exact)
            assert err1 >= err2

        assert np.allclose(estimates[-1], exact, rtol=1e-3)


    @pytest.mark.jax
    def test_expected_value_jax_jit(self):
        """Test that the QuantumMonteCarlo template can correctly estimate the expectation value
        following the example in the usage details using JAX-JIT"""
        import jax
        from jax import numpy as jnp

        m = 5
        M = 2**m

        xmax = jnp.pi
        xs = jnp.linspace(-xmax, xmax, M)

        probs = jnp.array([norm().pdf(x) for x in xs])
        probs /= jnp.sum(probs)

        def func(i):
            return jnp.cos(xs[i]) ** 2

        estimates = []

        for n in range(4, 11):
            N = 2**n

            target_wires = range(m + 1)
            estimation_wires = range(m + 1, n + m + 1)

            dev = qp.device("flagquantum.qubit")

            @jax.jit
            @qp.qnode(dev, interface="jax")
            def circuit():
                # pylint: disable=cell-var-from-loop
                qp.QuantumMonteCarlo(
                    probs,
                    func,
                    target_wires=target_wires,
                    estimation_wires=estimation_wires,
                )
                return qp.probs(estimation_wires)

            phase_estimated = jnp.argmax(circuit()[: int(N / 2)]) / N
            mu_estimated = (1 - jnp.cos(np.pi * phase_estimated)) / 2
            estimates.append(mu_estimated)

        exact = 0.432332358381693654

        # Check that the error is monotonically decreasing
        for i in range(len(estimates) - 1):
            err1 = jnp.abs(estimates[i] - exact)
            err2 = jnp.abs(estimates[i + 1] - exact)
            assert err1 >= err2

        assert jnp.allclose(estimates[-1], exact, rtol=1e-3)


    def test_expected_value_custom_wires(self):
        """Test that the QuantumMonteCarlo template can correctly estimate the expectation value
        following the example in the usage details when the wires have custom labels"""
        m = 5
        M = 2**m

        xmax = np.pi
        xs = np.linspace(-xmax, xmax, M)

        probs = np.array([norm().pdf(x) for x in xs])
        probs /= np.sum(probs)

        def func(i):
            return np.cos(xs[i]) ** 2

        n = 10
        N = 2**n

        target_wires = [0, "a", -1.1, -10, "bbb", 1000]
        estimation_wires = ["bob", -3, 42, "penny", "lane", 247, "straw", "berry", 5.5, 6.6]

        dev = qp.device("flagquantum.qubit", wires=target_wires + estimation_wires)

        @qp.qnode(dev)
        def circuit():
            qp.QuantumMonteCarlo(
                probs, func, target_wires=target_wires, estimation_wires=estimation_wires
            )
            return qp.probs(estimation_wires)

        phase_estimated = np.argmax(circuit()[: int(N / 2)]) / N
        mu_estimated = (1 - np.cos(np.pi * phase_estimated)) / 2

        exact = 0.432332358381693654
        assert np.allclose(mu_estimated, exact, rtol=1e-3)
