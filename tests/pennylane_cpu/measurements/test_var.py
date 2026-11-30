# Copyright 2018-2020 Xanadu Quantum Technologies Inc.

# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at

#     http://www.apache.org/licenses/LICENSE-2.0

# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Unit tests for the var module"""


import numpy as np
import pytest


import pennylane as qp


class TestVar:
    """Tests for the var function"""


    @pytest.mark.parametrize("shots", [None, 5000, [5000, 5000]])
    def test_value(self, tol, shots):
        """Test that the var function works"""

        dev = qp.device("flagquantum.qubit", wires=2)

        @qp.set_shots(shots)
        @qp.qnode(dev, diff_method="parameter-shift")
        def circuit(x):
            qp.RX(x, wires=0)
            return qp.var(qp.PauliZ(0))

        x = 0.54
        res = circuit(x)
        expected = [np.sin(x) ** 2, np.sin(x) ** 2] if isinstance(shots, list) else np.sin(x) ** 2
        atol = tol if shots is None else 0.05
        rtol = 0 if shots is None else 0.05

        assert np.allclose(res, expected, atol=atol, rtol=rtol)
        r_dtype = np.float64
        if isinstance(res, tuple):
            assert res[0].dtype == r_dtype
            assert res[1].dtype == r_dtype
        else:
            assert res.dtype == r_dtype


    @pytest.mark.parametrize("shots", [None, 1111, [1111, 1111]])
    @pytest.mark.parametrize("phi", np.arange(0, 2 * np.pi, np.pi / 3))
    def test_observable_is_measurement_value(self, shots, phi, tol, tol_stochastic):
        """Test that variances for mid-circuit measurement values
        are correct for a single measurement value."""
        dev = qp.device("flagquantum.qubit", wires=2)

        @qp.set_shots(shots)
        @qp.qnode(dev)
        def circuit(phi):
            qp.RX(phi, 0)
            m0 = qp.measure(0)
            return qp.var(m0)

        atol = tol if shots is None else tol_stochastic
        expected = np.sin(phi / 2) ** 2 - np.sin(phi / 2) ** 4
        for func in [circuit, qp.defer_measurements(circuit)]:
            res = func(phi)
            assert np.allclose(np.array(res), expected, atol=atol, rtol=0)


    @pytest.mark.parametrize("shots", [None, 5555, [5555, 5555]])
    @pytest.mark.parametrize("phi", np.arange(0, 2 * np.pi, np.pi / 3))
    def test_observable_is_composite_measurement_value(self, shots, phi, tol, tol_stochastic, seed):
        """Test that expectation values for mid-circuit measurement values
        are correct for a composite measurement value."""
        dev = qp.device("flagquantum.qubit", seed=seed)

        @qp.set_shots(shots=shots)
        @qp.qnode(dev)
        def circuit(phi):
            qp.RX(phi, 0)
            m0 = qp.measure(0)
            qp.RX(0.5 * phi, 1)
            m1 = qp.measure(1)
            qp.RX(2 * phi, 2)
            m2 = qp.measure(2)
            return qp.var(m0 - 2 * m1 + m2)

        @qp.qnode(dev)
        def expected_circuit(phi):
            qp.RX(phi, 0)
            qp.RX(0.5 * phi, 1)
            qp.RX(2 * phi, 2)
            return qp.probs()

        probs = expected_circuit(phi)
        # List of possible outcomes by applying the formula to the binary repr of the indices
        outcomes = np.array([0.0, 1.0, -2.0, -1.0, 1.0, 2.0, -1.0, 0.0])
        expected = (
            sum(probs[i] * outcomes[i] ** 2 for i in range(len(probs)))
            - sum(probs[i] * outcomes[i] for i in range(len(probs))) ** 2
        )

        atol = tol if shots is None else tol_stochastic
        for func in [circuit, qp.defer_measurements(circuit)]:
            res = func(phi)
            assert np.allclose(np.array(res), expected, atol=atol, rtol=0)


    @pytest.mark.parametrize("state", [np.array([0, 0, 0]), np.array([1, 0, 0, 0, 0, 0, 0, 0])])
    @pytest.mark.parametrize("shots", [None, 1000, [1000, 1111]])
    def test_projector_var(self, state, shots):
        """Tests that the variance of a ``Projector`` object is computed correctly."""
        dev = qp.device("flagquantum.qubit", wires=3)

        @qp.set_shots(shots)
        @qp.qnode(dev)
        def circuit():
            qp.Hadamard(0)
            return qp.var(qp.Projector(state, wires=range(3)))

        res = circuit()
        expected = [0.25, 0.25] if isinstance(shots, list) else 0.25

        assert np.allclose(res, expected, atol=0.02, rtol=0.02)


    def test_permuted_wires(self):
        """Test that the variance of an operator with permuted wires is the same."""
        obs = qp.prod(qp.PauliZ(8), qp.s_prod(2, qp.PauliZ(10)), qp.s_prod(3, qp.PauliZ("h")))
        obs_2 = qp.prod(qp.s_prod(3, qp.PauliZ("h")), qp.PauliZ(8), qp.s_prod(2, qp.PauliZ(10)))

        dev = qp.device("flagquantum.qubit", wires=["h", 8, 10])

        @qp.qnode(dev)
        def circuit():
            qp.RX(1.23, wires=["h"])
            qp.RY(2.34, wires=[8])
            return qp.var(obs)

        @qp.qnode(dev)
        def circuit2():
            qp.RX(1.23, wires=["h"])
            qp.RY(2.34, wires=[8])
            return qp.var(obs_2)

        assert circuit() == circuit2()
