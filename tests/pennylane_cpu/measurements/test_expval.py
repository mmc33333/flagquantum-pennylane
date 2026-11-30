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
"""Unit tests for the expval module"""


import numpy as np
import pytest


import pennylane as qp




class TestExpval:  # pylint: disable=too-many-public-methods
    """Tests for the expval function"""


    @pytest.mark.parametrize("shots", [None, 1111, [1111, 1111]])
    def test_value(self, tol, shots, seed):
        """Test that the expval interface works"""
        dev = qp.device("flagquantum.qubit", wires=2, seed=seed)

        @qp.set_shots(shots)
        @qp.qnode(dev, diff_method="parameter-shift")
        def circuit(x):
            qp.RX(x, wires=0)
            return qp.expval(qp.PauliY(0))

        x = 0.54
        res = circuit(x)
        expected = -np.sin(x)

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
    def test_observable_is_measurement_value(self, shots, phi, tol, tol_stochastic, seed):
        """Test that expectation values for mid-circuit measurement values
        are correct for a single measurement value."""
        dev = qp.device("flagquantum.qubit", wires=2, seed=seed)

        @qp.set_shots(shots)
        @qp.qnode(dev)
        def circuit(phi):
            qp.RX(phi, 0)
            m0 = qp.measure(0)
            return qp.expval(m0)

        atol = tol if shots is None else tol_stochastic
        for func in [circuit, qp.defer_measurements(circuit)]:
            res = func(phi)
            assert np.allclose(np.array(res), np.sin(phi / 2) ** 2, atol=atol, rtol=0)


    @pytest.mark.local_salt(1)
    @pytest.mark.parametrize("shots", [None, 1111, [1111, 1111]])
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
            return qp.expval(m0 * m1 + m2)

        @qp.qnode(dev)
        def expected_circuit(phi):
            qp.RX(phi, 0)
            qp.RX(0.5 * phi, 1)
            qp.RX(2 * phi, 2)
            return (
                qp.expval(qp.Projector([1], 0)),
                qp.expval(qp.Projector([1], 1)),
                qp.expval(qp.Projector([1], 2)),
            )

        evals = expected_circuit(phi)
        expected = evals[0] * evals[1] + evals[2]

        atol = tol if shots is None else tol_stochastic
        for func in [circuit, qp.defer_measurements(circuit)]:
            res = func(phi)
            assert np.allclose(np.array(res), expected, atol=atol, rtol=0)


    @pytest.mark.parametrize("state", [np.array([0, 0, 0]), np.array([1, 0, 0, 0, 0, 0, 0, 0])])
    @pytest.mark.parametrize("shots", [None, 1000, [1000, 1111]])
    def test_projector_expval_qnode(self, state, shots, seed):
        """Tests that the expectation of a ``Projector`` object is computed correctly for both of
        its subclasses when integrating with the ``QNode``."""
        dev = qp.device("flagquantum.qubit", wires=3, seed=seed)

        @qp.set_shots(shots)
        @qp.qnode(dev)
        def circuit():
            qp.Hadamard(0)
            return qp.expval(qp.Projector(state, wires=range(3)))

        res = circuit()
        expected = [0.5, 0.5] if isinstance(shots, list) else 0.5
        assert np.allclose(res, expected, atol=0.02, rtol=0.04)


    def test_permuted_wires(self):
        """Test that the expectation value of an operator with permuted wires is the same."""
        obs = qp.prod(qp.PauliZ(8), qp.s_prod(2, qp.PauliZ(10)), qp.s_prod(3, qp.PauliZ("h")))
        obs_2 = qp.prod(qp.s_prod(3, qp.PauliZ("h")), qp.PauliZ(8), qp.s_prod(2, qp.PauliZ(10)))

        dev = qp.device("flagquantum.qubit", wires=["h", 8, 10])

        @qp.qnode(dev)
        def circuit():
            qp.RX(1.23, wires=["h"])
            qp.RY(2.34, wires=[8])
            return qp.expval(obs)

        @qp.qnode(dev)
        def circuit2():
            qp.RX(1.23, wires=["h"])
            qp.RY(2.34, wires=[8])
            return qp.expval(obs_2)

        assert circuit() == circuit2()


    def test_batched_hamiltonian(self, seed):
        """Test that the expval interface works"""
        dev = qp.device("flagquantum.qubit")
        ops = (qp.Hadamard(0), qp.PauliZ(0) @ qp.PauliY(1) @ qp.PauliY(2) @ qp.PauliX(3))
        H = qp.Hamiltonian([0.5, 1.0], ops)

        @qp.qnode(dev, interface="autograd", diff_method="parameter-shift")
        def cost_circuit(params):
            qp.RX(params, 0)
            qp.CNOT([0, 1])
            return qp.expval(H)

        rng = np.random.default_rng(seed)
        params = rng.normal(0, np.pi, 4)
        energy = [cost_circuit(p) for p in params]
        energy_batched = cost_circuit(params)

        assert qp.math.allequal(energy_batched, energy)


@pytest.mark.parametrize("coeffs", [1, 1j, 1 + 1j])
def test_qnode_expval_dtype(coeffs):
    """System level test to ensure dtype is correctly preserved."""

    @qp.qnode(qp.device("flagquantum.qubit"))
    def circuit(coeffs):
        return qp.expval(coeffs * qp.PauliZ(0))

    res = circuit(coeffs)
    assert np.allclose(res, coeffs)
