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
"""Unit tests for the probs module"""


from collections.abc import Sequence


import numpy as np
import pytest


import pennylane as qp
from pennylane import numpy as pnp


from pennylane.exceptions import QuantumFunctionError
from pennylane.measurements import ProbabilityMP


@pytest.fixture(name="init_state")
def fixture_init_state():
    """Create a normalized random state for state-preparation tests."""

    def _init_state(n, seed):
        rng = np.random.default_rng(seed)
        state = rng.random(2**n) + 1j * rng.random(2**n)
        return state / np.linalg.norm(state)

    return _init_state


class TestProbs:  # pylint: disable=too-many-public-methods
    """Tests for the probs function"""


    def test_queue(self):
        """Test that the right measurement class is queued."""
        dev = qp.device("flagquantum.qubit", wires=2)

        @qp.qnode(dev)
        def circuit():
            return qp.probs(wires=0)

        tape = qp.workflow.construct_tape(circuit)()

        assert isinstance(tape[0], ProbabilityMP)


    @pytest.mark.parametrize("shots", [None, 100])
    def test_probs_no_arguments(self, shots):
        """Test that using ``qp.probs`` with no arguments returns the probabilities of all wires."""
        dev = qp.device("flagquantum.qubit", wires=3)

        @qp.set_shots(shots)
        @qp.qnode(dev)
        def circuit():
            return qp.probs()

        res = circuit()

        assert qp.math.allequal(res, [1, 0, 0, 0, 0, 0, 0, 0])


    def test_full_prob(self, init_state, tol, seed):
        """Test that the correct probability is returned."""
        dev = qp.device("flagquantum.qubit", wires=4)

        state = init_state(4, seed)

        @qp.qnode(dev)
        def circuit():
            qp.StatePrep(state, wires=list(range(4)))
            return qp.probs(wires=range(4))

        res = circuit()
        expected = np.abs(state) ** 2
        assert np.allclose(res, expected, atol=tol, rtol=0)


    def test_marginal_prob(self, init_state, tol, seed):
        """Test that the correct marginal probability is returned."""
        dev = qp.device("flagquantum.qubit", wires=4)

        state = init_state(4, seed)

        @qp.qnode(dev)
        def circuit():
            qp.StatePrep(state, wires=list(range(4)))
            return qp.probs(wires=[1, 3])

        res = circuit()
        expected = np.reshape(np.abs(state) ** 2, [2] * 4)
        expected = np.einsum("ijkl->jl", expected).flatten()
        assert np.allclose(res, expected, atol=tol, rtol=0)


    def test_marginal_prob_more_wires(self, init_state, tol, seed):
        """Test that the correct marginal probability is returned, when the
        states_to_binary method is used for probability computations."""
        dev = qp.device("flagquantum.qubit", wires=4)
        state = init_state(4, seed)

        @qp.qnode(dev)
        def circuit():
            qp.StatePrep(state, wires=list(range(4)))
            return qp.probs(wires=[1, 0, 3])

        res = circuit()

        expected = np.reshape(np.abs(state) ** 2, [2] * 4)
        expected = np.einsum("ijkl->jil", expected).flatten()
        assert np.allclose(res, expected, atol=tol, rtol=0)


    def test_integration(self, tol):
        """Test the probability is correct for a known state preparation."""
        dev = qp.device("flagquantum.qubit", wires=2)

        @qp.qnode(dev)
        def circuit():
            qp.Hadamard(wires=1)
            qp.CNOT(wires=[0, 1])
            return qp.probs(wires=[0, 1])

        # expected probability, using [00, 01, 10, 11]
        # ordering, is [0.5, 0.5, 0, 0]

        res = circuit()
        expected = np.array([0.5, 0.5, 0, 0])
        assert np.allclose(res, expected, atol=tol, rtol=0)


    @pytest.mark.jax
    @pytest.mark.parametrize("shots", (None, 4000))
    @pytest.mark.parametrize("obs", ([0, 1], qp.PauliZ(0) @ qp.PauliZ(1)))
    @pytest.mark.parametrize("params", (np.pi / 2, [np.pi / 2, np.pi / 2, np.pi / 2]))
    def test_integration_jax(self, tol_stochastic, shots, obs, params, seed):
        """Test the probability is correct for a known state preparation when jitted with JAX."""
        jax = pytest.importorskip("jax")

        dev = qp.device("flagquantum.qubit", wires=2, seed=jax.random.PRNGKey(seed))
        params = jax.numpy.array(params)

        @qp.set_shots(shots)
        @qp.qnode(dev, diff_method=None)
        def circuit(x):
            qp.PhaseShift(x, wires=1)
            qp.RX(x, wires=1)
            qp.PhaseShift(x, wires=1)
            qp.CNOT(wires=[0, 1])
            if isinstance(obs, Sequence):
                return qp.probs(wires=obs)
            return qp.probs(op=obs)

        # expected probability, using [00, 01, 10, 11]
        # ordering, is [0.5, 0.5, 0, 0]

        res = jax.jit(circuit)(params)
        expected = np.array([0.5, 0.5, 0, 0])
        assert np.allclose(res, expected, atol=1e-10 if shots is None else tol_stochastic, rtol=0)


    @pytest.mark.parametrize("shots", [100, [1, 10, 100]])
    def test_integration_analytic_false(self, tol, shots):
        """Test the probability is correct for a known state preparation when the
        analytic attribute is set to False."""
        dev = qp.device("flagquantum.qubit", wires=3)

        @qp.set_shots(shots)
        @qp.qnode(dev)
        def circuit():
            qp.PauliX(0)
            return qp.probs(wires=dev.wires)

        res = circuit()
        expected = np.array([0, 0, 0, 0, 1, 0, 0, 0])
        assert np.allclose(res, expected, atol=tol, rtol=0)


    @pytest.mark.parametrize("shots", [None, 1111, [1111, 1111]])
    @pytest.mark.parametrize("phi", np.arange(0, 2 * np.pi, np.pi / 3))
    def test_observable_is_measurement_value(self, shots, phi, tol, tol_stochastic, seed):
        """Test that probs for mid-circuit measurement values
        are correct for a single measurement value."""
        dev = qp.device("flagquantum.qubit", wires=2, seed=seed)

        @qp.set_shots(shots)
        @qp.qnode(dev)
        def circuit(phi):
            qp.RX(phi, 0)
            m0 = qp.measure(0)
            return qp.probs(op=m0)

        atol = tol if shots is None else tol_stochastic
        expected = np.array([np.cos(phi / 2) ** 2, np.sin(phi / 2) ** 2])

        for func in [circuit, qp.defer_measurements(circuit)]:
            res = func(phi)
            if not isinstance(shots, list):
                assert np.allclose(np.array(res), expected, atol=atol, rtol=0)
            else:
                for r in res:
                    assert np.allclose(r, expected, atol=atol, rtol=0)


    @pytest.mark.parametrize("shots", [None, 1111, [1111, 1111]])
    @pytest.mark.parametrize("phi", [0.0, np.pi / 3, np.pi])
    def test_observable_is_measurement_value_list(self, shots, phi, tol, tol_stochastic, seed):
        """Test that probs for mid-circuit measurement values
        are correct for a measurement value list."""

        dev = qp.device("flagquantum.qubit", seed=seed)

        @qp.set_shots(shots=shots)
        @qp.qnode(dev)
        def circuit(phi):
            qp.RX(phi, 0)
            m0 = qp.measure(0)
            qp.RX(0.5 * phi, 1)
            m1 = qp.measure(1)
            qp.RX(2.0 * phi, 2)
            m2 = qp.measure(2)
            return qp.probs(op=[m0, m1, m2])

        res = circuit(phi)

        @qp.qnode(dev)
        def expected_circuit(phi):
            qp.RX(phi, 0)
            qp.RX(0.5 * phi, 1)
            qp.RX(2.0 * phi, 2)
            return qp.probs(wires=[0, 1, 2])

        expected = expected_circuit(phi)

        atol = tol if shots is None else tol_stochastic

        if not isinstance(shots, list):
            assert np.allclose(np.array(res), expected, atol=atol, rtol=0)
        else:
            for r in res:
                assert np.allclose(r, expected, atol=atol, rtol=0)


    @pytest.mark.parametrize("shots", [None, 100])
    def test_batch_size(self, shots, seed):
        """Test the probability is correct for a batched input."""
        dev = qp.device("flagquantum.qubit", wires=1, seed=seed)

        @qp.set_shots(shots)
        @qp.qnode(dev)
        def circuit(x):
            qp.RX(x, 0)
            return qp.probs()

        x = np.array([0, np.pi / 2])
        res = circuit(x)
        expected = [[1.0, 0.0], [0.5, 0.5]]
        assert np.allclose(res, expected, atol=0.1, rtol=0.1)


    @pytest.mark.autograd
    def test_numerical_analytic_diff_agree(self, tol):
        """Test that the finite difference and parameter shift rule
        provide the same Jacobian."""
        w = 4
        dev = qp.device("flagquantum.qubit", wires=w)

        def circuit(x, y, z):
            for i in range(w):
                qp.RX(x, wires=i)
                qp.PhaseShift(z, wires=i)
                qp.RY(y, wires=i)

            qp.CNOT(wires=[0, 1])
            qp.CNOT(wires=[1, 2])
            qp.CNOT(wires=[2, 3])

            return qp.probs(wires=[1, 3])

        params = pnp.array([0.543, -0.765, -0.3], requires_grad=True)

        circuit_F = qp.QNode(circuit, dev, diff_method="finite-diff")
        circuit_A = qp.QNode(circuit, dev, diff_method="parameter-shift")
        res_F = qp.jacobian(circuit_F)(*params)
        res_A = qp.jacobian(circuit_A)(*params)

        # Both jacobians should be of shape (2**prob.wires, num_params)
        assert isinstance(res_F, tuple) and len(res_F) == 3
        assert all(_r.shape == (2**2,) for _r in res_F)
        assert isinstance(res_A, tuple) and len(res_A) == 3
        assert all(_r.shape == (2**2,) for _r in res_A)

        # Check that they agree up to numeric tolerance
        assert all(np.allclose(_rF, _rA, atol=tol, rtol=0) for _rF, _rA in zip(res_F, res_A))


    @pytest.mark.parametrize("hermitian", [1 / np.sqrt(2) * np.array([[1, 1], [1, -1]])])
    def test_prob_generalize_param_one_qubit(self, hermitian, tol):
        """Test that the correct probability is returned."""
        dev = qp.device("flagquantum.qubit", wires=1)

        @qp.qnode(dev)
        def circuit(x):
            qp.RZ(x, wires=0)
            return qp.probs(op=qp.Hermitian(hermitian, wires=0))

        res = circuit(0.56)

        def circuit_rotated(x):
            qp.RZ(x, wires=0)
            qp.Hermitian(hermitian, wires=0).diagonalizing_gates()

        state = np.array([1, 0])
        matrix = qp.matrix(circuit_rotated, wire_order=[0])(0.56)
        state = np.dot(matrix, state)
        expected = np.reshape(np.abs(state) ** 2, [2] * 1)
        expected = expected.flatten()

        assert np.allclose(res, expected, atol=tol, rtol=0)


    @pytest.mark.parametrize("hermitian", [1 / np.sqrt(2) * np.array([[1, 1], [1, -1]])])
    def test_prob_generalize_param(self, hermitian, tol):
        """Test that the correct probability is returned."""
        dev = qp.device("flagquantum.qubit", wires=3)

        @qp.qnode(dev)
        def circuit(x, y):
            qp.RZ(x, wires=0)
            qp.CNOT(wires=[0, 1])
            qp.RY(y, wires=1)
            qp.CNOT(wires=[0, 2])
            return qp.probs(op=qp.Hermitian(hermitian, wires=0))

        res = circuit(0.56, 0.1)

        def circuit_rotated(x, y):
            qp.RZ(x, wires=0)
            qp.CNOT(wires=[0, 1])
            qp.RY(y, wires=1)
            qp.CNOT(wires=[0, 2])
            qp.Hermitian(hermitian, wires=0).diagonalizing_gates()

        state = np.array([1, 0, 0, 0, 0, 0, 0, 0])
        matrix = qp.matrix(circuit_rotated, wire_order=[0, 1, 2])(0.56, 0.1)
        state = np.dot(matrix, state)
        expected = np.reshape(np.abs(state) ** 2, [2] * 3)
        expected = np.einsum("ijk->i", expected).flatten()
        assert np.allclose(res, expected, atol=tol, rtol=0)


    @pytest.mark.parametrize("hermitian", [1 / np.sqrt(2) * np.array([[1, 1], [1, -1]])])
    def test_prob_generalize_param_multiple(self, hermitian, tol):
        """Test that the correct probability is returned."""
        dev = qp.device("flagquantum.qubit", wires=3)

        @qp.qnode(dev)
        def circuit(x, y):
            qp.RZ(x, wires=0)
            qp.CNOT(wires=[0, 1])
            qp.RY(y, wires=1)
            qp.CNOT(wires=[0, 2])
            return (
                qp.probs(op=qp.Hermitian(hermitian, wires=0)),
                qp.probs(wires=[1]),
                qp.probs(wires=[2]),
            )

        res = circuit(0.56, 0.1)
        res = np.reshape(res, (3, 2))

        def circuit_rotated(x, y):
            qp.RZ(x, wires=0)
            qp.CNOT(wires=[0, 1])
            qp.RY(y, wires=1)
            qp.CNOT(wires=[0, 2])
            qp.Hermitian(hermitian, wires=0).diagonalizing_gates()

        state = np.array([1, 0, 0, 0, 0, 0, 0, 0])
        matrix = qp.matrix(circuit_rotated, wire_order=[0, 1, 2])(0.56, 0.1)
        state = np.dot(matrix, state)

        expected = np.reshape(np.abs(state) ** 2, [2] * 3)
        expected_0 = np.einsum("ijk->i", expected).flatten()
        expected_1 = np.einsum("ijk->j", expected).flatten()
        expected_2 = np.einsum("ijk->k", expected).flatten()

        assert np.allclose(res[0], expected_0, atol=tol, rtol=0)
        assert np.allclose(res[1], expected_1, atol=tol, rtol=0)
        assert np.allclose(res[2], expected_2, atol=tol, rtol=0)


    @pytest.mark.parametrize("hermitian", [1 / np.sqrt(2) * np.array([[1, 1], [1, -1]])])
    @pytest.mark.parametrize("wire", [0, 1, 2, 3])
    def test_prob_generalize_initial_state(self, hermitian, wire, init_state, tol, seed):
        """Test that the correct probability is returned."""
        dev = qp.device("flagquantum.qubit", wires=4)

        state = init_state(4, seed)

        @qp.qnode(dev)
        def circuit():
            qp.StatePrep(state, wires=list(range(4)))
            qp.PauliX(wires=0)
            qp.PauliX(wires=1)
            qp.PauliX(wires=2)
            qp.PauliX(wires=3)
            return qp.probs(op=qp.Hermitian(hermitian, wires=wire))

        res = circuit()

        def circuit_rotated():
            qp.PauliX(wires=0)
            qp.PauliX(wires=1)
            qp.PauliX(wires=2)
            qp.PauliX(wires=3)
            qp.Hermitian(hermitian, wires=wire).diagonalizing_gates()

        matrix = qp.matrix(circuit_rotated, wire_order=[0, 1, 2, 3])()
        state = np.dot(matrix, state)
        expected = np.reshape(np.abs(state) ** 2, [2] * 4)

        if wire == 0:
            expected = np.einsum("ijkl->i", expected).flatten()
        elif wire == 1:
            expected = np.einsum("ijkl->j", expected).flatten()
        elif wire == 2:
            expected = np.einsum("ijkl->k", expected).flatten()
        elif wire == 3:
            expected = np.einsum("ijkl->l", expected).flatten()

        assert np.allclose(res, expected, atol=tol, rtol=0)


    def test_warning_hermitian(self):
        """Test that a warning is raised when using a Hermitian observable."""

        H = 1 / np.sqrt(2) * np.array([[1, 1], [1, -1]])

        @qp.qnode(device=qp.device("flagquantum.qubit", wires=1))
        def circuit():
            qp.H(0)
            return qp.probs(op=qp.Hermitian(H, wires=0))

        with pytest.warns(
            UserWarning,
            match="Using qp.probs with a Hermitian observable might return different results than expected",
        ):
            circuit()


    @pytest.mark.parametrize("operation", [qp.PauliX, qp.PauliY, qp.Hadamard])
    @pytest.mark.parametrize("wire", [0, 1, 2, 3])
    def test_operation_prob(self, operation, wire, init_state, tol, seed):
        "Test the rotated probability with different wires and rotating operations."
        dev = qp.device("flagquantum.qubit", wires=4)

        state = init_state(4, seed)

        @qp.qnode(dev)
        def circuit():
            qp.StatePrep(state, wires=list(range(4)))
            qp.PauliX(wires=0)
            qp.PauliZ(wires=1)
            qp.PauliY(wires=2)
            qp.PauliZ(wires=3)
            return qp.probs(op=operation(wires=wire))

        res = circuit()

        def circuit_rotated():
            qp.PauliX(wires=0)
            qp.PauliZ(wires=1)
            qp.PauliY(wires=2)
            qp.PauliZ(wires=3)
            operation(wires=wire).diagonalizing_gates()

        matrix = qp.matrix(circuit_rotated, wire_order=[0, 1, 2, 3])()
        state = np.dot(matrix, state)
        expected = np.reshape(np.abs(state) ** 2, [2] * 4)

        if wire == 0:
            expected = np.einsum("ijkl->i", expected).flatten()
        elif wire == 1:
            expected = np.einsum("ijkl->j", expected).flatten()
        elif wire == 2:
            expected = np.einsum("ijkl->k", expected).flatten()
        elif wire == 3:
            expected = np.einsum("ijkl->l", expected).flatten()

        assert np.allclose(res, expected, atol=tol, rtol=0)


    @pytest.mark.parametrize("observable", [(qp.PauliX, qp.PauliY)])
    def test_observable_tensor_prob(self, observable, init_state, tol, seed):
        "Test the rotated probability with a tensor observable."
        dev = qp.device("flagquantum.qubit", wires=4)

        state = init_state(4, seed)

        @qp.qnode(dev)
        def circuit():
            qp.StatePrep(state, wires=list(range(4)))
            qp.PauliX(wires=0)
            qp.PauliZ(wires=1)
            qp.PauliY(wires=2)
            qp.PauliZ(wires=3)
            return qp.probs(op=observable[0](wires=0) @ observable[1](wires=1))

        res = circuit()

        def circuit_rotated():
            qp.PauliX(wires=0)
            qp.PauliZ(wires=1)
            qp.PauliY(wires=2)
            qp.PauliZ(wires=3)
            observable[0](wires=0).diagonalizing_gates()
            observable[1](wires=1).diagonalizing_gates()

        matrix = qp.matrix(circuit_rotated, wire_order=[0, 1, 2, 3])()
        state = np.dot(matrix, state)
        expected = np.reshape(np.abs(state) ** 2, [2] * 4)

        expected = np.einsum("ijkl->ij", expected).flatten()

        assert np.allclose(res, expected, atol=tol, rtol=0)


    @pytest.mark.parametrize("coeffs, obs", [([1, 1], [qp.PauliX(wires=0), qp.PauliX(wires=1)])])
    def test_hamiltonian_error(self, coeffs, obs, init_state, seed):
        "Test that an error is returned for hamiltonians."
        H = qp.Hamiltonian(coeffs, obs)

        dev = qp.device("flagquantum.qubit", wires=4)
        state = init_state(4, seed)

        @qp.qnode(dev)
        def circuit():
            qp.StatePrep(state, wires=list(range(4)))
            qp.PauliX(wires=0)
            qp.PauliZ(wires=1)
            qp.PauliY(wires=2)
            qp.PauliZ(wires=3)
            return qp.probs(op=H)

        with pytest.raises(
            QuantumFunctionError,
            match="Hamiltonians are not supported for rotating probabilities.",
        ):
            circuit()


    @pytest.mark.parametrize(
        "operation", [qp.SingleExcitation, qp.SingleExcitationPlus, qp.SingleExcitationMinus]
    )
    def test_generalize_prob_not_hermitian(self, operation):
        """Test that Operators that do not have a diagonalizing_gates representation cannot
        be used in probability measurements."""

        dev = qp.device("flagquantum.qubit", wires=2)

        @qp.qnode(dev)
        def circuit():
            qp.PauliX(wires=0)
            qp.PauliZ(wires=1)
            return qp.probs(op=operation(0.56, wires=[0, 1]))

        with pytest.raises(
            QuantumFunctionError,
            match="does not define diagonalizing gates : cannot be used to rotate the probability",
        ):
            circuit()


    @pytest.mark.parametrize("hermitian", [1 / np.sqrt(2) * np.array([[1, 1], [1, -1]])])
    def test_prob_wires_and_hermitian(self, hermitian):
        """Test that we can cannot give simultaneously wires and a hermitian."""

        dev = qp.device("flagquantum.qubit", wires=2)

        @qp.qnode(dev)
        def circuit():
            qp.PauliX(wires=0)
            return qp.probs(op=qp.Hermitian(hermitian, wires=0), wires=1)

        with pytest.raises(
            QuantumFunctionError,
            match="Cannot specify the wires to probs if an observable is "
            "provided. The wires for probs will be determined directly from the observable.",
        ):
            circuit()


    def test_non_commuting_probs_does_not_raises_error(self):
        """Tests that non-commuting probs with expval does not raise an error."""
        dev = qp.device("flagquantum.qubit", wires=5)

        @qp.qnode(dev)
        def circuit(x, y):
            qp.RX(x, wires=[0])
            qp.RY(y, wires=[1])
            qp.CNOT(wires=[0, 1])
            return qp.expval(qp.PauliX(1)), qp.probs(wires=[0, 1])

        res = circuit(1, 2)
        assert isinstance(res, tuple) and len(res) == 2


    def test_commuting_probs_in_computational_basis(self):
        """Test that `qp.probs` can be used in the computational basis with other commuting observables."""
        dev = qp.device("flagquantum.qubit", wires=5)

        @qp.qnode(dev)
        def circuit(x, y):
            qp.RX(x, wires=[0])
            qp.RY(y, wires=[1])
            qp.CNOT(wires=[0, 1])
            return qp.expval(qp.PauliZ(0)), qp.probs(wires=[0, 1])

        res = circuit(1, 2)

        @qp.qnode(dev)
        def circuit2(x, y):
            qp.RX(x, wires=[0])
            qp.RY(y, wires=[1])
            qp.CNOT(wires=[0, 1])
            return qp.expval(qp.PauliZ(0))

        @qp.qnode(dev)
        def circuit3(x, y):
            qp.RX(x, wires=[0])
            qp.RY(y, wires=[1])
            qp.CNOT(wires=[0, 1])
            return qp.probs(wires=[0, 1])

        res2 = circuit2(1, 2)
        res3 = circuit3(1, 2)

        assert res[0] == res2
        assert qp.math.allequal(res[1:], res3)
