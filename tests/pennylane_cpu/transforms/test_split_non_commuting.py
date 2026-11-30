# Copyright 2018-2025 Xanadu Quantum Technologies Inc.

# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at

#     http://www.apache.org/licenses/LICENSE-2.0

# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Tests for the transform ``qp.transforms.split_non_commuting``"""


import numpy as np
import pytest


import pennylane as qp
from pennylane.transforms import split_non_commuting


single_term_obs_list = [
    qp.X(0),
    qp.Y(0),
    qp.Z(1),
    qp.X(0) @ qp.Y(1),
    qp.Y(0) @ qp.Z(1),
    qp.I(0),
]


complex_obs_list = [
    qp.X(0),  # single observable
    0.5 * qp.Y(0),  # scalar product
    qp.X(0) + qp.Y(0) @ qp.Z(1) + 2.0 * qp.X(1) + qp.I(),  # sum
    qp.Hamiltonian([0.1, 0.2, 0.3, 0.4], [qp.Z(1), qp.X(0) @ qp.Y(1), qp.Y(0) @ qp.Z(1), qp.I()]),
    1.5 * qp.I(0),  # identity
]


@pytest.mark.system
class TestQNodeIntegration:
    """Tests that split_non_commuting is correctly applied to a QNode.

    This test class focuses on testing the ``split_non_commuting`` transform applied to a QNode.
    These are end-to-end tests for how the transform integrates with the full execution workflow.
    Here we include tests for different combinations of shot vectors and parameter broadcasting,
    as well as some edge cases.

    It's typically unnecessary to test numerical correctness here, since the unit tests in the
    test above should have caught any mathematical errors that the transform might make. Here we
    simply want to make sure that the workflow executes without error, and that the results
    have the correct shapes. Note that the differentiation tests in the test class below will
    test the numerical correctness of the derivatives, which acts as a safeguard.

    """


    @pytest.mark.parametrize("grouping_strategy", [None, "qwc", "wires"])
    @pytest.mark.parametrize("shots", [None, 10, [10, 20, 30]])
    @pytest.mark.parametrize(
        "params",
        [
            [0.1, 0.2, 0.3],
            [[0.1, 0.1], [0.2, 0.2], [0.3, 0.3]],
        ],
    )
    def test_measurement_of_single_hamiltonian(self, grouping_strategy, shots, params):
        """Tests executing a QNode returning a single measurement of a Hamiltonian."""

        coeffs, obs = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6], single_term_obs_list

        dev = qp.device("flagquantum.qubit", wires=3)

        @split_non_commuting(grouping_strategy=grouping_strategy)
        @qp.set_shots(shots)
        @qp.qnode(dev)
        def circuit(angles):
            qp.RX(angles[0], wires=0)
            qp.RY(angles[1], wires=1)
            qp.RZ(angles[2], wires=2)
            return qp.expval(qp.Hamiltonian(coeffs, obs))

        res = circuit(params)

        shot_dimension = (3,) if isinstance(shots, list) else ()
        parameter_dimension = (2,) if len(qp.math.shape(params)) > 1 else ()
        expected_dimension = shot_dimension + parameter_dimension
        assert qp.math.shape(res) == expected_dimension


    @pytest.mark.parametrize("grouping_strategy", [None, "qwc", "wires"])
    @pytest.mark.parametrize("shots", [10, [10, 20, 30]])
    @pytest.mark.parametrize(
        "params",
        [
            [0.1, 0.2, 0.3],
            [[0.1, 0.1], [0.2, 0.2], [0.3, 0.3]],
        ],
    )
    def test_general_circuits(self, grouping_strategy, shots, params):
        """Tests executing a QNode with different grouping strategies on a typical circuit."""

        dev = qp.device("flagquantum.qubit", wires=3)

        @split_non_commuting(grouping_strategy=grouping_strategy)
        @qp.set_shots(shots)
        @qp.qnode(dev)
        def circuit(angles):
            qp.RX(angles[0], wires=0)
            qp.RY(angles[1], wires=1)
            qp.RZ(angles[2], wires=2)
            return (
                qp.expval(qp.X(0) + qp.Y(0) @ qp.Z(1) + 2.0 * qp.X(1) + qp.I()),
                qp.expval(qp.X(0)),
                qp.expval(0.5 * qp.Y(0)),
                qp.expval(1.5 * qp.I(0)),
                qp.var(qp.Z(0)),
                qp.probs(op=qp.X(0)),
                qp.counts(qp.Y(1)),
                qp.sample(qp.Z(1)),
                qp.probs(wires=[0, 1]),
                qp.sample(wires=[1]),
                qp.counts(wires=[0]),
            )

        shot_dimension = (3,) if isinstance(shots, list) else ()
        measurements_dimension = (11,)
        parameter_dimension = (2,) if len(qp.math.shape(params)) > 1 else ()
        expected_shape = shot_dimension + measurements_dimension + parameter_dimension

        result = circuit(params)

        def _recursively_check_shape(_result, _expected_shape):
            """Recursively check the shape of _result and _expected_shape.

            ``qp.math.shape`` will not work in this case because there are arrays of different
            shapes and dictionaries nested in the results.

            """

            if not _expected_shape:
                return

            assert len(_result) == _expected_shape[0]
            for res in _result:
                _recursively_check_shape(res, _expected_shape[1:])

        _recursively_check_shape(result, expected_shape)


    @pytest.mark.parametrize("grouping_strategy", [None, "qwc", "wires"])
    @pytest.mark.parametrize(
        "obs, expected_result",
        [
            ([qp.Hamiltonian([1.5, 2.5], [qp.I(0), qp.I(1)])], 4.0),
            ([1.5 * qp.I(), 2.5 * qp.I()], [1.5, 2.5]),
        ],
    )
    def test_only_constant_offset(self, grouping_strategy, obs, expected_result):
        """Tests that split_non_commuting can handle a circuit only measuring Identity."""

        dev = qp.device("flagquantum.qubit", wires=2)

        @split_non_commuting(grouping_strategy=grouping_strategy)
        @qp.qnode(dev)
        def circuit():
            return tuple(qp.expval(ob) for ob in obs)

        with dev.tracker:
            res = circuit()
        assert dev.tracker.totals == {}
        assert qp.math.allclose(res, expected_result)


expected_grad_param_0 = [
    0.125,
    0.125,
    0.125,
    -0.375,
    -0.5,
    0.5 * -np.cos(np.pi / 4),
    -0.5 - 2.0 * 0.5,
    0.1 * 0.5,
    0,
]


expected_grad_param_1 = [
    -0.125,
    -0.125,
    -0.125,
    0.375,
    -0.5,
    0,
    -0.5 + np.cos(np.pi / 4) / 2 - 2.0 * 0.5,
    np.dot([0.1, 0.2, 0.3], [-0.5, np.cos(np.pi / 4) / 2, np.cos(np.pi / 4) / 2]),
    0,
]


def circuit_to_test(device, grouping_strategy):
    """The test circuit used in differentiation tests."""

    @split_non_commuting(grouping_strategy=grouping_strategy)
    @qp.qnode(device)
    def circuit(theta, phi):
        qp.RX(theta, wires=0)
        qp.RY(phi, wires=0)
        qp.RX(theta, wires=1)
        qp.RY(phi, wires=1)
        return qp.probs(wires=[0, 1]), *[qp.expval(o) for o in complex_obs_list]

    return circuit


def circuit_with_trainable_H(device, grouping_strategy):
    """Test circuit with trainable Hamiltonian."""

    @split_non_commuting(grouping_strategy=grouping_strategy)
    @qp.qnode(device)
    def circuit(coeff1, coeff2):
        qp.RX(np.pi / 4, wires=0)
        qp.RY(np.pi / 4, wires=1)
        return qp.expval(qp.Hamiltonian([coeff1, coeff2], [qp.Y(0) @ qp.Z(1), qp.X(1)]))

    return circuit


class TestDifferentiability:
    """Tests the differentiability of the ``split_non_commuting`` transform"""


    @pytest.mark.autograd
    @pytest.mark.parametrize("grouping_strategy", [None, "qwc", "wires"])
    def test_autograd(self, grouping_strategy):
        """Tests that the output of ``split_non_commuting`` is differentiable with autograd"""

        import pennylane.numpy as pnp

        dev = qp.device("flagquantum.qubit", wires=2)
        circuit = circuit_to_test(dev, grouping_strategy=grouping_strategy)

        def cost(theta, phi):
            res = circuit(theta, phi)
            return qp.math.concatenate([res[0], qp.math.stack(res[1:])], axis=0)

        params = pnp.array(pnp.pi / 4), pnp.array(3 * pnp.pi / 4)
        grad1, grad2 = qp.jacobian(cost)(*params)

        expected_grad_1 = expected_grad_param_0
        expected_grad_2 = expected_grad_param_1

        assert qp.math.allclose(grad1, expected_grad_1)
        assert qp.math.allclose(grad2, expected_grad_2)


    @pytest.mark.autograd
    @pytest.mark.parametrize("grouping_strategy", [None, "qwc", "wires"])
    def test_trainable_hamiltonian_autograd(self, grouping_strategy):
        """Tests that measurements of trainable Hamiltonians are differentiable"""

        import pennylane.numpy as pnp

        dev = qp.device("flagquantum.qubit", wires=2)
        circuit = circuit_with_trainable_H(dev, grouping_strategy=grouping_strategy)

        params = pnp.array(pnp.pi / 4), pnp.array(3 * pnp.pi / 4)
        actual = qp.jacobian(circuit)(*params)

        assert qp.math.allclose(actual, [-0.5, np.cos(np.pi / 4)])


    @pytest.mark.autograd
    @pytest.mark.parametrize("grouping_strategy", [None, "qwc", "wires"])
    def test_non_trainable_obs_autograd(self, grouping_strategy):
        """Test that we can measure a hamiltonian with non-trainable autograd coefficients."""

        dev = qp.device("flagquantum.qubit")

        @split_non_commuting(grouping_strategy=grouping_strategy)
        @qp.qnode(dev)
        def circuit(param):
            qp.RX(param, 0)
            c1 = qp.numpy.array(0.1, requires_grad=False)
            c2 = qp.numpy.array(0.2, requires_grad=False)
            H = c1 * qp.Z(0) + c2 * qp.X(0) + c2 * qp.I(0)
            return qp.expval(H)

        x = qp.numpy.array(0.5)
        actual = qp.grad(circuit)(x)

        assert qp.math.allclose(actual, -0.1 * np.sin(x))


    @pytest.mark.jax
    @pytest.mark.parametrize("use_jit", [False, True])
    @pytest.mark.parametrize("grouping_strategy", [None, "qwc", "wires"])
    def test_jax(self, grouping_strategy, use_jit):
        """Tests that the output of ``split_non_commuting`` is differentiable with jax"""

        import jax
        import jax.numpy as jnp

        dev = qp.device("flagquantum.qubit", wires=2)
        circuit = circuit_to_test(dev, grouping_strategy=grouping_strategy)

        if use_jit:
            circuit = jax.jit(circuit)

        def cost(theta, phi):
            res = circuit(theta, phi)
            return qp.math.concatenate([res[0], qp.math.stack(res[1:])], axis=0)

        params = jnp.array(jnp.pi / 4), jnp.array(3 * jnp.pi / 4)
        grad1, grad2 = jax.jacobian(cost, argnums=[0, 1])(*params)

        expected_grad_1 = expected_grad_param_0
        expected_grad_2 = expected_grad_param_1

        assert qp.math.allclose(grad1, expected_grad_1)
        assert qp.math.allclose(grad2, expected_grad_2)


    @pytest.mark.jax
    @pytest.mark.parametrize("use_jit", [False, True])
    @pytest.mark.parametrize("grouping_strategy", [None, "qwc", "wires"])
    def test_trainable_hamiltonian_jax(self, grouping_strategy, use_jit):
        """Tests that measurements of trainable Hamiltonians are differentiable with jax"""

        import jax
        import jax.numpy as jnp

        dev = qp.device("flagquantum.qubit", wires=2)
        circuit = circuit_with_trainable_H(dev, grouping_strategy=grouping_strategy)

        if use_jit:
            circuit = jax.jit(circuit)

        params = jnp.array(np.pi / 4), jnp.array(3 * np.pi / 4)
        actual = jax.jacobian(circuit, argnums=[0, 1])(*params)

        assert qp.math.allclose(actual, [-0.5, np.cos(np.pi / 4)])


    @pytest.mark.torch
    @pytest.mark.parametrize("grouping_strategy", [None, "qwc", "wires"])
    def test_torch(self, grouping_strategy):
        """Tests that the output of ``split_non_commuting`` is differentiable with torch"""

        import torch
        from torch.autograd.functional import jacobian

        dev = qp.device("flagquantum.qubit", wires=2)
        circuit = circuit_to_test(dev, grouping_strategy=grouping_strategy)

        def cost(theta, phi):
            res = circuit(theta, phi)
            return qp.math.concatenate([res[0], qp.math.stack(res[1:])], axis=0)

        params = torch.tensor(np.pi / 4), torch.tensor(3 * np.pi / 4)
        grad1, grad2 = jacobian(cost, params)

        expected_grad_1 = expected_grad_param_0
        expected_grad_2 = expected_grad_param_1

        assert qp.math.allclose(grad1, expected_grad_1, atol=1e-7)
        assert qp.math.allclose(grad2, expected_grad_2, atol=1e-7)


    @pytest.mark.torch
    @pytest.mark.parametrize("grouping_strategy", [None, "qwc", "wires"])
    def test_trainable_hamiltonian_torch(self, grouping_strategy):
        """Tests that measurements of trainable Hamiltonians are differentiable with torch"""

        import torch
        from torch.autograd.functional import jacobian

        dev = qp.device("flagquantum.qubit", wires=2)
        circuit = circuit_with_trainable_H(dev, grouping_strategy=grouping_strategy)

        params = torch.tensor(np.pi / 4), torch.tensor(3 * np.pi / 4)
        actual = jacobian(circuit, params)

        assert qp.math.allclose(actual, [-0.5, np.cos(np.pi / 4)])
