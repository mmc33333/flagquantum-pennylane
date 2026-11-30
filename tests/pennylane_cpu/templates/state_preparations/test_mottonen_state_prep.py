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
Unit tests for the ArbitraryStatePreparation template.
"""


import numpy as np
import pytest


import pennylane as qp
from pennylane import numpy as pnp


fixed_states = (
    [
        -0.17133152 - 0.18777771j, 0.00240643 - 0.40704011j, 0.18684538 - 0.36315606j,
        -0.07096948 + 0.104501j, 0.30357755 - 0.23831927j, -0.38735106 + 0.36075556j,
        0.12351096 - 0.0539908j, 0.27942828 - 0.24810483j,
    ],
    [
        -0.29972867 + 0.04964242j, -0.28309418 + 0.09873227j, 0.00785743 - 0.37560696j,
        -0.3825148 + 0.00674343j, -0.03008048 + 0.31119167j, 0.03666351 - 0.15935903j,
        -0.25358831 + 0.35461265j, -0.32198531 + 0.33479292j,
    ],
    [
        -0.39340123 + 0.05705932j, 0.1980509 - 0.24234781j, 0.27265585 - 0.0604432j,
        -0.42641249 + 0.25767258j, 0.40386614 - 0.39925987j, 0.03924761 + 0.13193724j,
        -0.06059103 - 0.01753834j, 0.21707136 - 0.15887973j,
    ],
    [
        -1.33865287e-01 + 0.09802308j, 1.25060033e-01 + 0.16087698j, -4.14678130e-01 - 0.00774832j,
        1.10121136e-01 + 0.37805482j, -3.21284864e-01 + 0.21521063j, -2.23121454e-04 + 0.28417422j,
        5.64131205e-02 + 0.38135286j, 2.32694503e-01 + 0.41331133j,
    ],
)


decomposition_test_cases = [
    ([1, 0], [0], np.eye(8)[0]),
    ([1, 0], [1], np.eye(8)[0]),
    ([1, 0], [2], np.eye(8)[0]),
    ([0, 1], [0], np.eye(8)[4]),
    ([0, 1], [1], np.eye(8)[2]),
    ([0, 1], [2], np.eye(8)[1]),
    ([0, 1, 0, 0], [0, 1], np.eye(8)[2]),
    ([0, 0, 0, 1], [0, 2], np.eye(8)[5]),
    ([0, 0, 0, 1], [1, 2], np.eye(8)[3]),
    ([[0, 1, 0, 0], [0, 0, 0, 1], [1, 0, 0, 0]], [0, 1], np.eye(8)[np.array([2, 6, 0])]),
    (np.eye(8)[0], [0, 1, 2], np.eye(8)[0]),
    (np.eye(8), [0, 1, 2], np.eye(8)),
    (1j * np.eye(8)[4], [0, 1, 2], 1j * np.eye(8)[4]),
    (x := np.array([1, 0, 0, 0, 1, 1j, -1, 0]) / 2, [0, 1, 2], x),
    (x := np.array([1, 0, 0, 0, 2j, 2j, 0, 0]) / 3, [0, 1, 2], x),
    (x := np.array([2, 0, 0, 0, 1, 0, 0, 2]) / 3, [0, 1, 2], x),
    (x := np.array([1, 1j, 1, -1j, 1, 1, 1, 1j]) / np.sqrt(8), [0, 1, 2], x),
    (fixed_states[0], [0, 1, 2], fixed_states[0]),
    (fixed_states[1], [0, 1, 2], fixed_states[1]),
    (fixed_states[2], [0, 1, 2], fixed_states[2]),
    (fixed_states[3], [0, 1, 2], fixed_states[3]),
    (x := np.array([1 / 2, 0, 0, 0, 1j / 2, 0, 1j / np.sqrt(2), 0]), [0, 1, 2], x),
    (np.array([1 / 2, 0, 1j / 2, 1j / np.sqrt(2)]), [0, 1], x),
    (np.array(fixed_states), [0, 1, 2], fixed_states),
    (
        D := np.diag(np.exp(1j * np.array([0.2, 0.5, -0.27, 0.73, 0.7, 0.2, -3.1, 0.1]))),
        [0, 1, 2],
        D,
    ),
]


class TestDecomposition:
    """Tests that the template defines the correct decomposition."""


    @pytest.mark.parametrize("state_vector,wires,target_state", decomposition_test_cases)
    def test_state_preparation(self, state_vector, wires, target_state):
        """Tests that the template produces correct states."""

        @qp.qnode(qp.device("flagquantum.qubit", wires=3))
        def circuit():
            qp.MottonenStatePreparation(state_vector, wires)
            return qp.state()

        state = circuit()

        assert np.allclose(state, target_state)


    @pytest.mark.parametrize("state_vector,wires,target_state", decomposition_test_cases)
    def test_state_preparation_probability_distribution(
        self, tol, state_vector, wires, target_state
    ):
        """Tests that the template produces states with correct probability distribution."""

        @qp.qnode(qp.device("flagquantum.qubit", wires=3))
        def circuit():
            qp.MottonenStatePreparation(state_vector, wires)
            return qp.probs()

        probabilities = circuit()
        target_probabilities = np.abs(target_state) ** 2

        assert np.allclose(probabilities, target_probabilities, atol=tol, rtol=0)


    @pytest.mark.parametrize(
        "state_vector, n_wires",
        [
            ([1 / 2, 1 / 2, 1 / 2, 1 / 2], 2),
            ([1, 0, 0, 0], 2),
            ([0, 1, 0, 0], 2),
            ([0, 0, 0, 1], 2),
            ([0, 1, 0, 0, 0, 0, 0, 0], 3),
            ([0, 0, 0, 0, 1, 0, 0, 0], 3),
            ([2 / 3, 0, 0, 0, 1 / 3, 0, 0, 2 / 3], 3),
            ([1 / 2, 0, 0, 0, 1 / 2, 1 / 2, 1 / 2, 0], 3),
            ([1 / 3, 0, 0, 0, 2 / 3, 2 / 3, 0, 0], 3),
            ([2 / 3, 0, 0, 0, 1 / 3, 0, 0, 2 / 3], 3),
            (
                [
                    [1 / 2, 0, 0, 0, -1 / 2, 1 / 2, -1 / 2, 0],
                    [-1 / 2, 0, 0, 0, -1 / 2, 1 / 2, 1 / 2, 0],
                ],
                3,
            ),
            ([-2 / 3, 0, 0, 0, 1 / 3, 0, 0, 2 / 3], 3),
            ([[0, 1, 0, 0, 0, 0, 0, 0], [0, 0, 0, 0, 1, 0, 0, 0]], 3),
            ([[0, -1, 0, 0, 0, 0, 0, 0], [0, 0, 0, 0, 1, 0, 0, 0]], 3),
        ],
    )
    def test_RZ_skipped(self, mocker, state_vector, n_wires):
        """Tests that the cascade of RZ gates is skipped for real-valued states."""

        n_CNOT = 2**n_wires - 2

        dev = qp.device("flagquantum.qubit", wires=n_wires)

        @qp.qnode(dev, interface="autograd")
        def circuit(state_vector):
            qp.MottonenStatePreparation(state_vector, wires=range(n_wires))
            return qp.expval(qp.PauliX(wires=0))

        # when the RZ cascade is skipped, CNOT gates should only be those required for RY cascade
        spy = mocker.spy(circuit.device, "execute")
        circuit(state_vector)
        tape = spy.call_args[0][0][0]

        assert qp.resource.resources_from_tape(tape).quantum_operations["CNOT"] == n_CNOT


    def test_custom_wire_labels(self, tol):
        """Test that template can deal with non-numeric, nonconsecutive wire labels."""
        state = np.array([1 / 2, 1 / 2, 0, 1 / 2, 0, 1 / 2, 0, 0])

        dev = qp.device("flagquantum.qubit", wires=3)
        dev2 = qp.device("flagquantum.qubit", wires=["z", "a", "k"])

        @qp.qnode(dev)
        def circuit():
            qp.MottonenStatePreparation(state, wires=range(3))
            return qp.expval(qp.Identity(0)), qp.state()

        @qp.qnode(dev2)
        def circuit2():
            qp.MottonenStatePreparation(state, wires=["z", "a", "k"])
            return qp.expval(qp.Identity("z")), qp.state()

        res1, state1 = circuit()
        res2, state2 = circuit2()

        assert np.allclose(res1, res2, atol=tol, rtol=0)
        assert np.allclose(state1, state2, atol=tol, rtol=0)


class TestGradient:  # pylint: disable=too-few-public-methods
    """Tests gradients."""


    @pytest.mark.parametrize(
        "state_vector",
        [
            pnp.array([0.70710678, 0.70710678], requires_grad=True),
            pnp.array([0.70710678, 0.70710678j], requires_grad=True),
        ],
    )
    def test_gradient_evaluated(self, state_vector):
        """Test that the gradient is successfully calculated for a simple example. This test only
        checks that the gradient is calculated without an error."""
        dev = qp.device("flagquantum.qubit", wires=1)

        @qp.qnode(dev)
        def circuit(state_vector):
            qp.MottonenStatePreparation(state_vector, wires=range(1))
            return qp.expval(qp.PauliZ(0))

        qp.grad(circuit)(state_vector)


@pytest.mark.parametrize(
    "inputs, expected",
    [
        (
            [0.0, 0.7, 0.7, 0.0],
            [0.0, 0.5, 0.5, 0.0],
        ),
        ([0.1, 0.0, 0.0, 0.1], [0.5, 0.0, 0.0, 0.5]),
    ],
)
class TestCasting:
    """Test that the Mottonen state preparation ensures the compatibility with
    interfaces by using casting'"""


    @pytest.mark.jax
    def test_jax(self, inputs, expected):
        """Test that MottonenStatePreparation can be correctly used with the JAX interface."""
        from jax import numpy as jnp

        inputs = jnp.array(inputs)
        dev = qp.device("flagquantum.qubit", wires=2)

        @qp.qnode(dev)
        def circuit(inputs):
            qp.MottonenStatePreparation(inputs, wires=[0, 1])
            return qp.probs(wires=[0, 1])

        inputs = inputs / jnp.linalg.norm(inputs)
        res = circuit(inputs)
        assert np.allclose(res, expected, atol=1e-6, rtol=0)


    @pytest.mark.jax
    def test_jax_jit(self, inputs, expected):
        """Test that MottonenStatePreparation can be correctly used with the JAX-JIT interface."""
        import jax
        from jax import numpy as jnp

        inputs = jnp.array(inputs)
        dev = qp.device("flagquantum.qubit", wires=2)

        @jax.jit
        @qp.qnode(dev)
        def circuit(inputs):
            qp.MottonenStatePreparation(inputs, wires=[0, 1])
            return qp.probs(wires=[0, 1])

        inputs = inputs / jnp.linalg.norm(inputs)
        res = circuit(inputs)
        assert np.allclose(res, expected, atol=1e-6, rtol=0)


    @pytest.mark.torch
    def test_torch(self, inputs, expected):
        """Test that MottonenStatePreparation can be correctly used with the Torch interface."""
        import torch

        inputs = torch.tensor(inputs, requires_grad=True)
        dev = qp.device("flagquantum.qubit", wires=2)

        @qp.qnode(dev)
        def circuit(inputs):
            qp.MottonenStatePreparation(inputs, wires=[0, 1])
            return qp.probs(wires=[0, 1])

        inputs = inputs / torch.linalg.norm(inputs)
        res = circuit(inputs)
        assert np.allclose(res.detach().numpy(), expected, atol=1e-6, rtol=0)


@pytest.mark.parametrize("adj_base_op", [qp.StatePrep, qp.MottonenStatePreparation])
def test_adjoint_brings_back_to_zero(adj_base_op):
    """Test that a StatePrep then its adjoint returns the device to the zero state."""

    @qp.qnode(qp.device("flagquantum.qubit", wires=3))
    def circuit(state):
        qp.StatePrep(state, wires=[0, 1, 2])
        qp.adjoint(adj_base_op(state, wires=[0, 1, 2]))
        return qp.state()

    state = np.array([-0.5, 0.2, 0.3, 0.9, 0.5, 0.2, 0.3, 0.9])
    state = state / np.linalg.norm(state)
    actual = circuit(state)
    expected = np.zeros(8)
    expected[0] = 1.0
    assert qp.math.allclose(actual, expected)


@pytest.mark.jax
def test_jacobians_with_and_without_jit_match(seed):
    """Test that the Jacobian of the circuit is the same with and without jit."""
    import jax

    shots = None
    atol = 0.005

    dev = qp.device("flagquantum.qubit", seed=seed)
    dev_no_shots = qp.device("flagquantum.qubit")

    def circuit(coeffs):
        qp.MottonenStatePreparation(coeffs, wires=[0, 1])
        return qp.probs(wires=[0, 1])

    circuit_fd = qp.set_shots(
        qp.QNode(circuit, dev, diff_method="finite-diff", gradient_kwargs={"h": 0.05}), shots=shots
    )
    circuit_ps = qp.set_shots(qp.QNode(circuit, dev, diff_method="parameter-shift"), shots=shots)
    circuit_exact = qp.set_shots(qp.QNode(circuit, dev_no_shots), shots=None)

    params = jax.numpy.array([0.5, 0.5, 0.5, 0.5], dtype=jax.numpy.float64)
    jac_exact_fn = jax.jacobian(circuit_exact)
    jac_fd_fn = jax.jacobian(circuit_fd)
    jac_fd_fn_jit = jax.jit(jac_fd_fn)
    jac_ps_fn = jax.jacobian(circuit_ps)
    jac_ps_fn_jit = jax.jit(jac_ps_fn)

    jac_exact = jac_exact_fn(params)
    jac_fd = jac_fd_fn(params)
    jac_fd_jit = jac_fd_fn_jit(params)
    jac_ps = jac_ps_fn(params)
    jac_ps_jit = jac_ps_fn_jit(params)

    for compare in [jac_fd, jac_fd_jit, jac_ps, jac_ps_jit]:
        assert qp.math.allclose(jac_exact, compare, atol=atol)


@pytest.mark.jax
class TestJaxJitSPInputs:
    """Test that the Mottonen state preparation works with input state-vectors in various
    forms of abstraction and concretization"""


    @pytest.mark.parametrize("dtype", [np.float64, np.complex128])
    def test_state_external_static_input(self, dtype):
        """
        Test definition of the state-prep operator data external to the JIT context.
        """
        import jax

        n_qubits = 3

        dev = qp.device("flagquantum.qubit", wires=n_qubits)

        def sp_func():
            psi = jax.numpy.zeros(2**n_qubits, dtype=dtype)
            psi = psi.at[jax.numpy.array(range(1, n_qubits + 1))].set(
                1 / jax.numpy.sqrt(3), indices_are_sorted=True, unique_indices=True
            )

            def apply_mottonen(wires):
                qp.MottonenStatePreparation(psi, wires=wires)

            return apply_mottonen, np.abs(psi) ** 2

        apply_mottonen, res_expected = sp_func()

        @jax.jit
        @qp.qnode(dev)
        def mottonen_external():
            apply_mottonen(wires=range(n_qubits))
            return qp.probs()

        assert np.allclose(mottonen_external(), res_expected)


    def test_state_internal_static_input(self):
        """
        Test definition of the state-prep operator data within the JIT context.
        """
        import jax

        n_qubits = 3

        dev = qp.device("flagquantum.qubit", wires=n_qubits)

        def psi_gen():
            psi = jax.numpy.zeros(2**n_qubits)
            psi = psi.at[jax.numpy.array(range(1, n_qubits + 1))].set(
                1 / jax.numpy.sqrt(3), indices_are_sorted=True, unique_indices=True
            )
            return psi

        @jax.jit
        @qp.qnode(dev)
        def mottonen_internal():
            psi = psi_gen()
            qp.MottonenStatePreparation(psi, wires=range(n_qubits))
            return qp.probs()

        assert np.allclose(mottonen_internal(), np.abs(psi_gen()) ** 2)
