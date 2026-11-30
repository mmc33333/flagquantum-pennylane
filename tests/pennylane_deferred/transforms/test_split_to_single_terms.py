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

"""Tests for the transform ``qp.transform.split_to_single_terms``"""


import numpy as np
import pytest


import pennylane as qp
from pennylane.transforms import split_to_single_terms


single_term_obs_list = [
    qp.X(0),
    qp.Y(0),
    qp.Z(1),
    qp.X(0) @ qp.Y(1),
    qp.Y(0) @ qp.Z(1),
]


complex_obs_list = [
    qp.X(0),  # single observable
    0.5 * qp.Y(0),  # scalar product
    qp.X(0) + qp.Y(0) @ qp.Z(1) + 2.0 * qp.X(1) + qp.I(),  # sum
    qp.Hamiltonian([0.1, 0.2, 0.3, 0.4], [qp.Z(1), qp.X(0) @ qp.Y(1), qp.Y(0) @ qp.Z(1), qp.I()]),
    1.5 * qp.I(),  # identity
]


class NoTermsDevice(qp.devices.DefaultQubit):  # pylint: disable=too-few-public-methods
    """A device that builds on default.qubit, but won't accept LinearCombination or Sum"""

    def execute(self, circuits, execution_config: qp.devices.ExecutionConfig | None = None):
        for t in circuits:
            for mp in t.measurements:
                if mp.obs and isinstance(mp.obs, qp.ops.Sum):
                    raise ValueError(
                        "no terms device does not accept observables with multiple terms"
                    )
        return super().execute(circuits, execution_config)


class TestIntegration:
    """Tests the ``split_to_single_terms`` transform performed on a QNode. In these tests,
    the supported observables of ``default_qubit`` are mocked to make the device reject Sum
    and LinearCombination, to ensure the transform works as intended."""


    def test_splitting_sums(self):
        """Test that the transform takes a tape that is not executable on a device that
        doesn't support Sum, and turns it into one that is"""

        coeffs, obs = [0.1, 0.2, 0.3, 0.4, 0.5], single_term_obs_list

        dev = NoTermsDevice(wires=2)

        @qp.qnode(dev)
        def circuit():
            qp.RX(1.2, wires=0)
            return qp.expval(qp.Hamiltonian(coeffs, obs))

        @split_to_single_terms
        @qp.qnode(dev)
        def circuit_split():
            qp.RX(1.2, wires=0)
            return qp.expval(qp.Hamiltonian(coeffs, obs))

        with pytest.raises(ValueError, match="does not accept observables with multiple terms"):
            circuit()

        with dev.tracker:
            circuit_split()
        assert dev.tracker.totals["simulations"] == 1


    @pytest.mark.parametrize("shots", [None, 20000, [20000, 30000, 40000]])
    @pytest.mark.parametrize(
        "params, expected_results",
        [
            (
                [np.pi / 4, 3 * np.pi / 4],
                [
                    0.5,
                    -np.cos(np.pi / 4),
                    -0.5,
                    -0.5 * np.cos(np.pi / 4),
                    0.5 * np.cos(np.pi / 4),
                ],
            ),
            (
                [[np.pi / 4, 3 * np.pi / 4], [3 * np.pi / 4, 3 * np.pi / 4]],
                [
                    [0.5, -0.5],
                    [-np.cos(np.pi / 4), -np.cos(np.pi / 4)],
                    [-0.5, 0.5],
                    [-0.5 * np.cos(np.pi / 4), 0.5 * np.cos(np.pi / 4)],
                    [0.5 * np.cos(np.pi / 4), -0.5 * np.cos(np.pi / 4)],
                ],
            ),
        ],
    )
    def test_single_expval(self, shots, params, expected_results, seed):
        """Tests that a QNode with a single expval measurement is executed correctly"""

        coeffs = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6]
        obs = single_term_obs_list + [qp.I()]  # test constant offset

        dev = NoTermsDevice(wires=2, seed=seed)

        @qp.qnode(dev, shots=shots)
        def circuit(angles):
            qp.RX(angles[0], wires=0)
            qp.RY(angles[1], wires=0)
            qp.RX(angles[0], wires=1)
            qp.RY(angles[1], wires=1)
            return qp.expval(qp.Hamiltonian(coeffs, obs))

        circuit = split_to_single_terms(circuit)
        res = circuit(params)

        identity_results = [1] if len(np.shape(params)) == 1 else [[1, 1]]
        expected_results = expected_results + identity_results

        expected = np.dot(coeffs, expected_results)

        if isinstance(shots, list):
            assert qp.math.shape(res) == (3,) if len(np.shape(res)) == 1 else (3, 2)
            for i in range(3):
                assert qp.math.allclose(res[i], expected, atol=0.05)
        else:
            assert qp.math.allclose(res, expected, atol=0.05)


    @pytest.mark.parametrize("shots", [None, 20000, [20000, 30000, 40000]])
    @pytest.mark.parametrize(
        "params, expected_results",
        [
            (
                [np.pi / 4, 3 * np.pi / 4],
                [
                    0.5,
                    -0.5 * np.cos(np.pi / 4),
                    0.5 + np.cos(np.pi / 4) * 0.5 + 2.0 * 0.5 + 1,
                    np.dot(
                        [0.1, 0.2, 0.3, 0.4],
                        [-0.5, -0.5 * np.cos(np.pi / 4), 0.5 * np.cos(np.pi / 4), 1],
                    ),
                    1.5,
                ],
            ),
            (
                [[np.pi / 4, 3 * np.pi / 4], [3 * np.pi / 4, 3 * np.pi / 4]],
                [
                    [0.5, -0.5],
                    [-0.5 * np.cos(np.pi / 4), -0.5 * np.cos(np.pi / 4)],
                    [
                        0.5 + np.cos(np.pi / 4) * 0.5 + 2.0 * 0.5 + 1,
                        -0.5 - np.cos(np.pi / 4) * 0.5 - 2.0 * 0.5 + 1,
                    ],
                    [
                        np.dot(
                            [0.1, 0.2, 0.3, 0.4],
                            [-0.5, -0.5 * np.cos(np.pi / 4), 0.5 * np.cos(np.pi / 4), 1],
                        ),
                        np.dot(
                            [0.1, 0.2, 0.3, 0.4],
                            [0.5, 0.5 * np.cos(np.pi / 4), -0.5 * np.cos(np.pi / 4), 1],
                        ),
                    ],
                    [1.5, 1.5],
                ],
            ),
        ],
    )
    def test_multiple_expval(self, shots, params, expected_results, seed):
        """Tests that a QNode with multiple expval measurements is executed correctly"""

        dev = NoTermsDevice(wires=2, seed=seed)

        obs_list = complex_obs_list

        @qp.qnode(dev, shots=shots)
        def circuit(angles):
            qp.RX(angles[0], wires=0)
            qp.RY(angles[1], wires=0)
            qp.RX(angles[0], wires=1)
            qp.RY(angles[1], wires=1)
            return [qp.expval(obs) for obs in obs_list]

        circuit = split_to_single_terms(circuit)
        res = circuit(params)

        if isinstance(shots, list):
            assert qp.math.shape(res) == (3, *np.shape(expected_results))
            for i in range(3):
                assert qp.math.allclose(res[i], expected_results, atol=0.05)
        else:
            assert qp.math.allclose(res, expected_results, atol=0.05)


    @pytest.mark.parametrize("shots", [20000, [20000, 30000, 40000]])
    @pytest.mark.parametrize(
        "params, expected_results",
        [
            (
                [np.pi / 4, 3 * np.pi / 4],
                [
                    0.5,
                    -0.5 * np.cos(np.pi / 4),
                    0.5 + np.cos(np.pi / 4) * 0.5 + 2.0 * 0.5 + 1,
                    np.dot(
                        [0.1, 0.2, 0.3, 0.4],
                        [-0.5, -0.5 * np.cos(np.pi / 4), 0.5 * np.cos(np.pi / 4), 1],
                    ),
                    1.5,
                ],
            ),
            (
                [[np.pi / 4, 3 * np.pi / 4], [3 * np.pi / 4, 3 * np.pi / 4]],
                [
                    [0.5, -0.5],
                    [-0.5 * np.cos(np.pi / 4), -0.5 * np.cos(np.pi / 4)],
                    [
                        0.5 + np.cos(np.pi / 4) * 0.5 + 2.0 * 0.5 + 1,
                        -0.5 - np.cos(np.pi / 4) * 0.5 - 2.0 * 0.5 + 1,
                    ],
                    [
                        np.dot(
                            [0.1, 0.2, 0.3, 0.4],
                            [-0.5, -0.5 * np.cos(np.pi / 4), 0.5 * np.cos(np.pi / 4), 1],
                        ),
                        np.dot(
                            [0.1, 0.2, 0.3, 0.4],
                            [0.5, 0.5 * np.cos(np.pi / 4), -0.5 * np.cos(np.pi / 4), 1],
                        ),
                    ],
                    [1.5, 1.5],
                ],
            ),
        ],
    )
    def test_mixed_measurement_types(self, shots, params, expected_results, seed):
        """Tests that a QNode with mixed measurement types is executed correctly"""

        dev = NoTermsDevice(wires=2, seed=seed)

        obs_list = complex_obs_list

        @qp.qnode(dev, shots=shots)
        def circuit(angles):
            qp.RX(angles[0], wires=0)
            qp.RY(angles[1], wires=0)
            qp.RX(angles[0], wires=1)
            qp.RY(angles[1], wires=1)
            return (
                qp.probs(wires=0),
                qp.probs(wires=[0, 1]),
                qp.counts(wires=0),
                qp.sample(wires=0),
                *[qp.expval(obs) for obs in obs_list],
            )

        circuit = split_to_single_terms(circuit)
        res = circuit(params)

        if isinstance(shots, list):
            assert len(res) == 3
            for i in range(3):
                prob_res_0 = res[i][0]
                prob_res_1 = res[i][1]
                counts_res = res[i][2]
                sample_res = res[i][3]
                if len(qp.math.shape(params)) == 1:
                    assert qp.math.shape(prob_res_0) == (2,)
                    assert qp.math.shape(prob_res_1) == (4,)
                    assert isinstance(counts_res, dict)
                    assert qp.math.shape(sample_res) == (shots[i], 1)
                else:
                    assert qp.math.shape(prob_res_0) == (2, 2)
                    assert qp.math.shape(prob_res_1) == (2, 4)
                    assert all(isinstance(_res, dict) for _res in counts_res)
                    assert qp.math.shape(sample_res) == (2, shots[i], 1)

                expval_res = res[i][4:]
                assert qp.math.allclose(expval_res, expected_results, atol=0.05)
        else:
            prob_res_0 = res[0]
            prob_res_1 = res[1]
            counts_res = res[2]
            sample_res = res[3]
            if len(qp.math.shape(params)) == 1:
                assert qp.math.shape(prob_res_0) == (2,)
                assert qp.math.shape(prob_res_1) == (4,)
                assert isinstance(counts_res, dict)
                assert qp.math.shape(sample_res) == (shots, 1)
            else:
                assert qp.math.shape(prob_res_0) == (2, 2)
                assert qp.math.shape(prob_res_1) == (2, 4)
                assert all(isinstance(_res, dict) for _res in counts_res)
                assert qp.math.shape(sample_res) == (2, shots, 1)

            expval_res = res[4:]
            assert qp.math.allclose(expval_res, expected_results, atol=0.05)


    @pytest.mark.parametrize("shots", [None, 20000, [20000, 30000, 40000]])
    def test_sum_with_only_identity(self, shots, seed):
        """Tests that split_to_single_terms can handle Identity observables (these
        are treated separately as offsets in the transform)"""

        dev = NoTermsDevice(wires=2, seed=seed)
        H = qp.Hamiltonian([1.5, 2.5], [qp.I(), qp.I()])

        @split_to_single_terms
        @qp.qnode(dev, shots=shots)
        def circuit():
            return qp.expval(H)

        res = circuit()
        assert qp.math.allclose(res, 1.5 + 2.5)


    @pytest.mark.parametrize("shots", [None, 20000, [20000, 30000, 40000]])
    def test_sum_with_identity_and_observable(self, shots, seed):
        """Tests that split_to_single_terms can handle a combination Identity observables (these
        are treated separately as offsets in the transform) and other observables"""

        dev = NoTermsDevice(wires=2, seed=seed)
        H = qp.Hamiltonian([1.5, 2.5], [qp.I(0), qp.Y(0)])

        @split_to_single_terms
        @qp.qnode(dev, shots=shots)
        def circuit():
            qp.RX(-np.pi / 2, 0)
            return qp.expval(H)

        res = circuit()
        assert qp.math.allclose(res, 4.0)


    def test_non_pauli_obs_in_circuit(self):
        """Tests that the tape is executed correctly with non-pauli observables"""

        dev = NoTermsDevice(wires=1)

        @split_to_single_terms
        @qp.qnode(dev)
        def circuit():
            qp.Hadamard(0)
            return qp.expval(qp.Projector([0], wires=[0]) + qp.Projector([1], wires=[0]))

        with dev.tracker:
            res = circuit()
        assert dev.tracker.totals["simulations"] == 1
        assert qp.math.allclose(res, 1, atol=0.01)


class TestDifferentiability:
    """Tests the differentiability of the ``split_to_single_terms`` transform"""


    @pytest.mark.autograd
    def test_trainable_hamiltonian_autograd(self, seed):
        """Tests that measurements of trainable Hamiltonians are differentiable"""

        import pennylane.numpy as pnp

        dev = NoTermsDevice(wires=2, seed=seed)

        @split_to_single_terms
        @qp.qnode(dev, shots=50000)
        def circuit(coeff1, coeff2):
            qp.RX(np.pi / 4, wires=0)
            qp.RY(np.pi / 4, wires=1)
            return qp.expval(qp.Hamiltonian([coeff1, coeff2], [qp.Y(0) @ qp.Z(1), qp.X(1)]))

        params = pnp.array(pnp.pi / 4), pnp.array(3 * pnp.pi / 4)
        actual = qp.jacobian(circuit)(*params)

        assert qp.math.allclose(actual, [-0.5, np.cos(np.pi / 4)], rtol=0.05)


    @pytest.mark.jax
    @pytest.mark.parametrize("use_jit", [False, True])
    def test_trainable_hamiltonian_jax(self, use_jit, seed):
        """Tests that measurements of trainable Hamiltonians are differentiable with jax"""

        import jax
        import jax.numpy as jnp

        dev = NoTermsDevice(wires=2, seed=seed)

        @split_to_single_terms
        @qp.qnode(dev, shots=50000)
        def circuit(coeff1, coeff2):
            qp.RX(np.pi / 4, wires=0)
            qp.RY(np.pi / 4, wires=1)
            return qp.expval(qp.Hamiltonian([coeff1, coeff2], [qp.Y(0) @ qp.Z(1), qp.X(1)]))

        if use_jit:
            circuit = jax.jit(circuit)

        params = jnp.array(np.pi / 4), jnp.array(3 * np.pi / 4)
        actual = jax.jacobian(circuit, argnums=[0, 1])(*params)

        assert qp.math.allclose(actual, [-0.5, np.cos(np.pi / 4)], rtol=0.05)


    @pytest.mark.torch
    def test_trainable_hamiltonian_torch(self, seed):
        """Tests that measurements of trainable Hamiltonians are differentiable with torch"""

        import torch
        from torch.autograd.functional import jacobian

        dev = NoTermsDevice(wires=2, seed=seed)

        @split_to_single_terms
        @qp.qnode(dev, shots=50000)
        def circuit(coeff1, coeff2):
            qp.RX(np.pi / 4, wires=0)
            qp.RY(np.pi / 4, wires=1)
            return qp.expval(qp.Hamiltonian([coeff1, coeff2], [qp.Y(0) @ qp.Z(1), qp.X(1)]))

        params = torch.tensor(np.pi / 4), torch.tensor(3 * np.pi / 4)
        actual = jacobian(circuit, params)

        assert qp.math.allclose(actual, [-0.5, np.cos(np.pi / 4)], rtol=0.05)
