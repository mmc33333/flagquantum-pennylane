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
"""
Tests for the gradients.hadamard_gradient module.
"""


import pytest


import pennylane as qp
from pennylane import numpy as np
from pennylane import qnode
from pennylane.exceptions import QuantumFunctionError


def grad_fn(tape, dev, fn=qp.gradients.hadamard_grad, mode="standard", aux_wire=None, **kwargs):
    """Utility function to automate execution and processing of gradient tapes"""
    if fn == qp.gradients.hadamard_grad:
        tapes, fn = fn(tape, mode=mode, aux_wire=aux_wire, **kwargs)
    else:
        tapes, fn = fn(tape, **kwargs)
    return fn(dev.execute(tapes)), tapes


def cost1(x):
    """Cost function."""
    qp.Rot(x[0], 0.3 * x[1], x[2], wires=0)
    return qp.expval(qp.PauliZ(0))


def cost2(x):
    """Cost function."""
    qp.Rot(*x, wires=0)
    return [qp.expval(qp.PauliZ(0))]


def cost3(x):
    """Cost function."""
    qp.Rot(*x, wires=0)
    return (qp.expval(qp.PauliZ(0)), qp.expval(qp.PauliZ(1)))


def cost4(x):
    """Cost function."""
    qp.Rot(*x, wires=0)
    return qp.probs([0, 1])


def cost5(x):
    """Cost function."""
    qp.Rot(*x, wires=0)
    return [qp.probs([0, 1])]


def cost6(x):
    """Cost function."""
    qp.Rot(*x, wires=0)
    return (qp.probs([0, 1]), qp.probs([2, 3]))


def cost7(x):
    """Cost function."""
    qp.RX(x, 0)
    return qp.expval(qp.PauliZ(0))


def cost8(x):
    """Cost function."""
    qp.RX(x, 0)
    return [qp.expval(qp.PauliZ(0))]


def cost9(x):
    """Cost function."""
    qp.RX(x, 0)
    return (qp.expval(qp.PauliZ(0)), qp.expval(qp.PauliZ(1)))


def cost10(x):
    """Cost function."""
    qp.Rot(*x, wires=0)
    qp.Hadamard(1)
    qp.X(2)
    return qp.probs()


def cost11(x):
    """Cost function."""
    qp.Rot(*x, wires=0)
    qp.Hadamard(1)
    qp.X(2)
    return qp.probs(), qp.probs([0, 2, 1, 4, 3])


def cost12(x):
    """Cost function."""
    qp.Rot(*x, wires=0)
    qp.Hadamard(1)
    qp.X(2)
    return qp.probs(op=qp.Hadamard(0) @ qp.Y(1) @ qp.Y(2))


class TestHadamardGrad:  # pylint: disable=too-many-public-methods
    """Unit tests for the hadamard_grad function"""


    @pytest.mark.pl2do("batching is something we will come back to")
    @pytest.mark.parametrize("mode", ["standard", "reversed", "direct", "reversed-direct"])
    def test_nontrainable_batched_tape(self, mode):
        """Test that no error is raised for a broadcasted/batched tape if the broadcasted
        parameter is not differentiated, and that the results correspond to the stacked
        results of the single-tape derivatives."""
        dev = qp.device("flagquantum.qubit")
        x = [0.4, 0.2]
        tape = qp.tape.QuantumScript(
            [qp.RY(0.6, 0), qp.RX(x, 0)], [qp.expval(qp.PauliZ(0))], trainable_params=[0]
        )
        batched_tapes, batched_fn = qp.gradients.hadamard_grad(tape, mode=mode, aux_wire=1)
        batched_grad = batched_fn(dev.execute(batched_tapes))
        separate_tapes = [
            qp.tape.QuantumScript(
                [qp.RY(0.6, 0), qp.RX(_x, 0)], [qp.expval(qp.PauliZ(0))], trainable_params=[0]
            )
            for _x in x
        ]
        separate_tapes_and_fns = [
            qp.gradients.hadamard_grad(t, mode=mode, aux_wire=1) for t in separate_tapes
        ]
        separate_grad = [_fn(dev.execute(_tapes)) for _tapes, _fn in separate_tapes_and_fns]
        assert np.allclose(batched_grad, separate_grad)


    @pytest.mark.parametrize("theta", np.linspace(-2 * np.pi, 2 * np.pi, 7))
    @pytest.mark.parametrize("G", [qp.RX, qp.RY, qp.RZ, qp.PhaseShift, qp.U1])
    def test_pauli_rotation_gradient(self, G, theta, tol):
        """Tests that the automatic gradients of Pauli rotations are correct."""
        dev = qp.device("flagquantum.qubit", wires=2)

        with qp.queuing.AnnotatedQueue() as q:
            qp.StatePrep(np.array([1.0, -1.0], requires_grad=False) / np.sqrt(2), wires=0)
            G(theta, wires=[0])
            qp.expval(qp.PauliZ(0))

        tape = qp.tape.QuantumScript.from_queue(q)
        tape.trainable_params = {1}

        res_hadamard, tapes = grad_fn(tape, dev, aux_wire=1)

        assert len(tapes) == 1

        assert res_hadamard.shape == ()

        res_param_shift, _ = grad_fn(tape, dev, qp.gradients.param_shift, aux_wire=1)

        assert np.allclose(res_hadamard, res_param_shift, atol=tol, rtol=0)


    @pytest.mark.parametrize("theta", np.linspace(-2 * np.pi, 2 * np.pi, 7))
    def test_rot_gradient(self, theta, tol):
        """Tests that the automatic gradient of an arbitrary Euler-angle-parametrized gate is correct."""
        dev = qp.device("flagquantum.qubit", wires=2)
        params = np.array([theta, theta**3, np.sqrt(2) * theta])

        with qp.queuing.AnnotatedQueue() as q:
            qp.StatePrep(np.array([1.0, -1.0], requires_grad=False) / np.sqrt(2), wires=0)
            qp.Rot(*params, wires=[0])
            qp.expval(qp.PauliZ(0))

        tape = qp.tape.QuantumScript.from_queue(q)
        tape.trainable_params = {1, 2, 3}

        num_params = len(tape.trainable_params)
        res_hadamard, tapes = grad_fn(tape, dev, aux_wire=1)

        assert len(tapes) == num_params
        # assert isinstance(res_hadamard, tuple)
        assert len(res_hadamard) == num_params

        res_param_shift, _ = grad_fn(tape, dev, qp.gradients.param_shift, aux_wire=1)

        assert np.allclose(res_hadamard, res_param_shift, atol=tol, rtol=0)


    @pytest.mark.parametrize("theta", np.linspace(-2 * np.pi, 2 * np.pi, 7))
    @pytest.mark.parametrize("G", [qp.CRX, qp.CRY, qp.CRZ])
    def test_controlled_rotation_gradient(self, G, theta, tol):
        """Test gradient of controlled rotation gates"""
        dev = qp.device("flagquantum.qubit", wires=3)

        with qp.queuing.AnnotatedQueue() as q:
            qp.StatePrep(np.array([1.0, -1.0], requires_grad=False) / np.sqrt(2), wires=0)
            G(theta, wires=[0, 1])
            qp.expval(qp.PauliX(0))

        tape = qp.tape.QuantumScript.from_queue(q)
        tape.trainable_params = {1}

        res_hadamard = dev.execute(tape)
        assert np.allclose(res_hadamard, -np.cos(theta / 2), atol=tol, rtol=0)

        res_hadamard, _ = grad_fn(tape, dev, aux_wire=2)

        res_param_shift, _ = grad_fn(tape, dev, qp.gradients.param_shift, aux_wire=2)
        assert np.allclose(res_hadamard, res_param_shift, atol=tol, rtol=0)

        expected = np.sin(theta / 2) / 2

        assert np.allclose(res_hadamard, expected, atol=tol, rtol=0)


    def test_control_rotations(self, tol):
        """Test RX, CRX and CRY."""
        dev = qp.device("flagquantum.qubit", wires=4)

        with qp.queuing.AnnotatedQueue() as q:
            qp.RX(0.1, wires=0)
            qp.CRY(0.2, wires=[2, 0])
            qp.CRX(0.3, wires=[0, 1])
            qp.expval(qp.PauliX(0))

        tape = qp.tape.QuantumScript.from_queue(q)
        tape.trainable_params = {0, 1, 2}

        res_hadamard, _ = grad_fn(tape, dev, aux_wire=3)
        assert np.allclose(res_hadamard, np.zeros(3), atol=tol, rtol=0)


    @pytest.mark.parametrize("theta", np.linspace(-2 * np.pi, 2 * np.pi, 7))
    @pytest.mark.parametrize("G", [qp.CRX, qp.CRY, qp.CRZ])
    def test_controlled_rotation_gradient_multi(self, G, theta, tol):
        """Test gradient of controlled rotation gates with multiple measurements"""
        dev = qp.device("flagquantum.qubit", wires=3)

        with qp.queuing.AnnotatedQueue() as q:
            qp.StatePrep(np.array([1.0, -1.0], requires_grad=False) / np.sqrt(2), wires=0)
            G(theta, wires=[0, 1])
            qp.expval(qp.PauliX(0))
            qp.probs(wires=[1])

        tape = qp.tape.QuantumScript.from_queue(q)
        tape.trainable_params = {1}

        res_hadamard, _ = grad_fn(tape, dev, aux_wire=2)
        res_param_shift, _ = grad_fn(tape, dev, qp.gradients.param_shift, aux_wire=2)

        assert isinstance(res_hadamard, (list, tuple))
        assert np.allclose(res_hadamard[0], res_param_shift[0], atol=tol, rtol=0)
        assert np.allclose(res_hadamard[1], res_param_shift[1], atol=tol, rtol=0)


    @pytest.mark.parametrize("theta", np.linspace(-2 * np.pi, 2 * np.pi, 7))
    @pytest.mark.parametrize("G", [qp.IsingXX, qp.IsingYY, qp.IsingZZ, qp.IsingXY])
    def test_ising_gradient(self, G, theta, tol):
        """Test gradient of Ising coupling gates"""
        dev = qp.device("flagquantum.qubit", wires=3)

        with qp.queuing.AnnotatedQueue() as q:
            qp.StatePrep(np.array([1.0, -1.0], requires_grad=False) / np.sqrt(2), wires=0)
            G(theta, wires=[0, 1])
            qp.expval(qp.PauliZ(1))

        tape = qp.tape.QuantumScript.from_queue(q)
        tape.trainable_params = {1}

        res_hadamard, _ = grad_fn(tape, dev, aux_wire=2)

        res_param_shift, _ = grad_fn(tape, dev, qp.gradients.param_shift, aux_wire=2)

        assert np.allclose(res_hadamard, res_param_shift, atol=tol, rtol=0)


    @pytest.mark.parametrize("theta", np.linspace(-2 * np.pi, np.pi, 7))
    def test_CRot_gradient_with_expansion(self, theta, tol):
        """Tests that the automatic gradient of an arbitrary controlled Euler-angle-parametrized
        gate is correct."""
        dev = qp.device("flagquantum.qubit", wires=3)
        a, b, c = np.array([theta, theta**3, np.sqrt(2) * theta])

        with qp.queuing.AnnotatedQueue() as q:
            qp.StatePrep(np.array([1.0, -1.0], requires_grad=False) / np.sqrt(2), wires=0)
            qp.CRot(a, b, c, wires=[0, 1])
            qp.expval(qp.PauliX(0))

        tape = qp.tape.QuantumScript.from_queue(q)
        tape.trainable_params = {1, 2, 3}

        res_hadamard = dev.execute(tape)
        expected = -np.cos(b / 2) * np.cos(0.5 * (a + c))
        assert np.allclose(res_hadamard, expected, atol=tol, rtol=0)

        grad, _ = grad_fn(tape, dev, aux_wire=2)

        expected = np.array(
            [
                0.5 * np.cos(b / 2) * np.sin(0.5 * (a + c)),
                0.5 * np.sin(b / 2) * np.cos(0.5 * (a + c)),
                0.5 * np.cos(b / 2) * np.sin(0.5 * (a + c)),
            ]
        )

        assert isinstance(grad, (tuple, list))
        assert len(grad) == 5
        assert np.allclose(-grad[1] / 2, expected[0], atol=tol, rtol=0)
        assert np.allclose(-grad[2] / 2, expected[1], atol=tol, rtol=0)
        assert np.allclose(-grad[1] / 2, expected[2], atol=tol, rtol=0)


    def test_gradients_agree_finite_differences(self, tol):
        """Tests that the Hadamard test gradient agrees with the first and second
        order finite differences"""
        params = np.array([0.1, -1.6, np.pi / 5])

        with qp.queuing.AnnotatedQueue() as q:
            qp.RX(params[0], wires=[0])
            qp.CNOT(wires=[0, 1])
            qp.RY(-1.6, wires=[0])
            qp.RY(params[1], wires=[1])
            qp.CNOT(wires=[1, 0])
            qp.RX(params[2], wires=[0])
            qp.CNOT(wires=[0, 1])
            qp.expval(qp.PauliZ(0))

        tape = qp.tape.QuantumScript.from_queue(q)
        tape.trainable_params = {0, 2, 3}
        dev = qp.device("flagquantum.qubit", wires=3)

        grad_F1, _ = grad_fn(tape, dev, fn=qp.gradients.finite_diff, approx_order=1, aux_wire=2)
        grad_F2, _ = grad_fn(
            tape, dev, fn=qp.gradients.finite_diff, approx_order=2, strategy="center", aux_wire=2
        )
        grad_A, _ = grad_fn(tape, dev, aux_wire=2)

        # gradients computed with different methods must agree
        assert np.allclose(grad_A, grad_F1, atol=tol, rtol=0)
        assert np.allclose(grad_A, grad_F2, atol=tol, rtol=0)


    @pytest.mark.parametrize("angle", np.linspace(0, 2 * np.pi, 7, requires_grad=True))
    @pytest.mark.parametrize("pauli_word", ["XX", "YY", "ZZ", "XY", "YX", "ZX", "ZY", "YZ"])
    def test_differentiability_paulirot(self, angle, pauli_word, tol):
        """Test that differentiation of PauliRot works."""

        dev = qp.device("flagquantum.qubit", wires=3)
        with qp.queuing.AnnotatedQueue() as q:
            qp.PauliRot(angle, pauli_word, wires=[0, 1])
            qp.expval(qp.PauliY(0) @ qp.PauliX(1))

        tape = qp.tape.QuantumScript.from_queue(q)

        res_hadamard, _ = grad_fn(tape, dev, aux_wire=2)
        res_param_shift, _ = grad_fn(tape, dev, fn=qp.gradients.param_shift, aux_wire=2)

        assert np.allclose(res_hadamard, res_param_shift, tol)


    def test_single_expectation_value(self, tol):
        """Tests correct output shape and evaluation for a tape
        with a single expval output"""
        dev = qp.device("flagquantum.qubit", wires=3)
        x = 0.543
        y = -0.654

        with qp.queuing.AnnotatedQueue() as q:
            qp.RX(x, wires=[0])
            qp.RY(y, wires=[1])
            qp.CNOT(wires=[0, 1])
            qp.expval(qp.PauliZ(0) @ qp.PauliX(1))

        tape = qp.tape.QuantumScript.from_queue(q)

        res_hadamard, tapes = grad_fn(tape, dev, aux_wire=2)

        assert len(tapes) == 2

        assert len(res_hadamard) == 2
        assert not isinstance(res_hadamard[0], tuple)
        assert not isinstance(res_hadamard[1], tuple)

        expected = np.array([-np.sin(y) * np.sin(x), np.cos(y) * np.cos(x)])
        assert np.allclose(res_hadamard[0], expected[0], atol=tol, rtol=0)
        assert np.allclose(res_hadamard[1], expected[1], atol=tol, rtol=0)


    def test_multiple_expectation_values(self, tol):
        """Tests correct output shape and evaluation for a tape
        with multiple expval outputs"""
        dev = qp.device("flagquantum.qubit", wires=3)
        x = 0.543
        y = -0.654

        with qp.queuing.AnnotatedQueue() as q:
            qp.RX(x, wires=[0])
            qp.RY(y, wires=[1])
            qp.CNOT(wires=[0, 1])
            qp.expval(qp.PauliZ(0))
            qp.expval(qp.PauliX(1))
            qp.expval(qp.X(0))

        tape = qp.tape.QuantumScript.from_queue(q)

        res_hadamard, tapes = grad_fn(tape, dev, aux_wire=2)

        assert len(tapes) == 2

        assert len(res_hadamard) == 3
        assert len(res_hadamard[0]) == 2
        assert len(res_hadamard[1]) == 2

        expected = np.array([[-np.sin(x), 0], [0, np.cos(y)], [0, 0]])
        assert np.allclose(res_hadamard[0], expected[0], atol=tol, rtol=0)
        assert np.allclose(res_hadamard[1], expected[1], atol=tol, rtol=0)


    def test_diff_single_probs(self, tol):
        """Test diff of single probabilities."""
        dev = qp.device("flagquantum.qubit", wires=3)
        x = 0.543
        y = -0.654

        with qp.queuing.AnnotatedQueue() as q:
            qp.RX(x, wires=[0])
            qp.RY(y, wires=[1])
            qp.CNOT(wires=[0, 1])
            qp.probs(wires=[1])

        tape = qp.tape.QuantumScript.from_queue(q)

        res_hadamard, tapes = grad_fn(tape, dev, aux_wire=2)

        assert len(tapes) == 2
        assert isinstance(res_hadamard, (tuple, list))
        assert len(res_hadamard) == 2

        assert res_hadamard[0].shape == (2,)
        assert res_hadamard[1].shape == (2,)

        expected = np.array(
            [
                [-np.sin(x) * np.cos(y) / 2, -np.cos(x) * np.sin(y) / 2],
                [np.cos(y) * np.sin(x) / 2, np.cos(x) * np.sin(y) / 2],
            ]
        )

        assert np.allclose(res_hadamard[0], expected.T[0], atol=tol, rtol=0)
        assert np.allclose(res_hadamard[1], expected.T[1], atol=tol, rtol=0)


    def test_prob_expectation_values(self, tol):
        """Tests correct output shape and evaluation for a tape
        with prob and expval outputs"""

        dev = qp.device("flagquantum.qubit", wires=3)
        x = 0.543
        y = -0.654

        with qp.queuing.AnnotatedQueue() as q:
            qp.RX(x, wires=[0])
            qp.RY(y, wires=[1])
            qp.CNOT(wires=[0, 1])
            qp.expval(qp.PauliZ(0))
            qp.probs(wires=[0, 1])
            qp.probs()

        tape = qp.tape.QuantumScript.from_queue(q)

        res_hadamard, tapes = grad_fn(tape, dev, aux_wire=2)

        assert len(tapes) == 2

        assert isinstance(res_hadamard, (tuple, list))
        assert len(res_hadamard) == 3

        assert isinstance(res_hadamard[0], (tuple, list))
        assert len(res_hadamard[0]) == 2

        # assert isinstance(res_hadamard[0][0], np.ndarray)
        assert res_hadamard[0][0].shape == ()
        # assert isinstance(res_hadamard[0][1], np.ndarray)
        assert res_hadamard[0][1].shape == ()

        for res in res_hadamard[1:]:
            assert isinstance(res, (tuple, list))
            assert len(res) == 2

            assert isinstance(res[0], np.ndarray)
            assert res[0].shape == (4,)
            assert isinstance(res[1], np.ndarray)
            assert res[1].shape == (4,)

        expval_expected = [-2 * np.sin(x) / 2, 0]
        probs_expected = (
            np.array(
                [
                    [
                        -(np.cos(y / 2) ** 2 * np.sin(x)),
                        -(np.cos(x / 2) ** 2 * np.sin(y)),
                    ],
                    [
                        -(np.sin(x) * np.sin(y / 2) ** 2),
                        (np.cos(x / 2) ** 2 * np.sin(y)),
                    ],
                    [
                        (np.sin(x) * np.sin(y / 2) ** 2),
                        (np.sin(x / 2) ** 2 * np.sin(y)),
                    ],
                    [
                        (np.cos(y / 2) ** 2 * np.sin(x)),
                        -(np.sin(x / 2) ** 2 * np.sin(y)),
                    ],
                ]
            )
            / 2
        )
        # Expvals
        assert np.allclose(res_hadamard[0][0], expval_expected[0], tol)
        assert np.allclose(res_hadamard[0][1], expval_expected[1], tol)

        # Probs
        for res in res_hadamard[1:]:
            assert np.allclose(res[0], probs_expected[:, 0], tol)
            assert np.allclose(res[1], probs_expected[:, 1], tol)


    costs_and_expected_expval_scalar = [
        (cost7, (), np.ndarray),
        (cost8, (1,), list),
        (cost9, (2,), tuple),
    ]


    @pytest.mark.parametrize("mode", ["standard", "reversed", "direct", "reversed-direct"])
    @pytest.mark.parametrize("cost, exp_shape, exp_type", costs_and_expected_expval_scalar)
    def test_output_shape_matches_qnode_expval_scalar(self, cost, exp_shape, exp_type, mode):
        """Test that the transform output shape matches that of the QNode for
        expectation values and a scalar parameter."""
        if mode in {"reversed", "reversed-direct"} and exp_shape == (2,):
            pytest.xfail("reversed modes do not work with more than one output value.")
        dev = qp.device("flagquantum.qubit", wires=4)

        x = np.array(0.419)
        circuit = qp.QNode(cost, dev)

        res_hadamard = qp.gradients.hadamard_grad(circuit, mode=mode, aux_wire=2)(x)

        assert isinstance(res_hadamard, exp_type)
        assert np.array(res_hadamard).shape == exp_shape


    costs_and_expected_expval_array = [
        (cost1, [3], np.ndarray),
        (cost2, [3], list),
        (cost3, [2, 3], tuple),
    ]


    @pytest.mark.parametrize("mode", ["standard", "reversed", "direct", "reversed-direct"])
    @pytest.mark.parametrize("cost, exp_shape, exp_type", costs_and_expected_expval_array)
    def test_output_shape_matches_qnode_expval_array(self, cost, exp_shape, exp_type, mode):
        """Test that the transform output shape matches that of the QNode for
        expectation values and an array-valued parameter."""
        if mode in {"reversed", "reversed-direct"} and exp_shape == [2, 3]:
            pytest.xfail("reversed modes do not work with more than one output value.")

        dev = qp.device("flagquantum.qubit", wires=4)

        x = np.random.rand(3)
        circuit = qp.QNode(cost, dev)

        res_hadamard = qp.gradients.hadamard_grad(circuit, mode=mode, aux_wire=2)(x)

        assert isinstance(res_hadamard, exp_type)
        if len(res_hadamard) == 1:
            res_hadamard = res_hadamard[0]
        assert len(res_hadamard) == exp_shape[0]

        if len(exp_shape) > 1:
            for r in res_hadamard:
                assert isinstance(r, np.ndarray)
                assert len(r) == exp_shape[1]


    costs_and_expected_probs = [
        (cost4, [4, 3], np.ndarray),
        (cost5, [4, 3], list),
        (cost6, [2, 4, 3], tuple),
        (cost10, [8, 3], np.ndarray),  # Note that the shape here depends on the device
        (cost11, [2, 32, 3], tuple),
        (cost12, [8, 3], np.ndarray),
    ]


    @pytest.mark.parametrize(
        "mode", ["standard"]
    )  # other modes should not work with probs at the moment
    @pytest.mark.parametrize("cost, exp_shape, exp_type", costs_and_expected_probs)
    def test_output_shape_matches_qnode_probs(self, cost, exp_shape, exp_type, mode):
        """Test that the transform output shape matches that of the QNode."""
        dev = qp.device("flagquantum.qubit", wires=6)

        x = np.random.rand(3)
        circuit = qp.QNode(cost, dev)

        res_hadamard = qp.gradients.hadamard_grad(circuit, mode=mode, aux_wire=5)(x)
        assert isinstance(res_hadamard, exp_type)
        if len(res_hadamard) == 1:
            res_hadamard = res_hadamard[0]
        assert len(res_hadamard) == exp_shape[0]

        # Also check on the tape level
        tape = qp.workflow.construct_tape(circuit)(x)
        tapes, fn = qp.gradients.hadamard_grad(tape, mode=mode, aux_wire=5)
        res_hadamard_tape = qp.math.moveaxis(qp.math.stack(fn(dev.execute(tapes))), -2, -1)

        for res in [res_hadamard, res_hadamard_tape]:
            if len(exp_shape) > 2:
                for r in res:
                    assert isinstance(r, np.ndarray)
                    assert len(r) == exp_shape[1]

                    for r_ in r:
                        assert isinstance(r_, np.ndarray)
                        assert len(r_) == exp_shape[2]

            elif len(exp_shape) > 1:
                for r in res:
                    assert isinstance(r, np.ndarray)
                    assert len(r) == exp_shape[1]


    @pytest.mark.parametrize("shots", [None, 100, (1000, 1000)])
    def test_shots_attribute(self, shots):
        """Tests that the shots attribute is copied to the new tapes"""
        dev = qp.device("flagquantum.qubit", wires=3)
        x = 0.543
        y = -0.654

        with qp.queuing.AnnotatedQueue() as q:
            qp.RX(x, wires=[0])
            qp.RY(y, wires=[1])
            qp.CNOT(wires=[0, 1])
            qp.expval(qp.PauliZ(0) @ qp.PauliX(1))

        tape = qp.tape.QuantumScript.from_queue(q, shots=shots)
        _, tapes = grad_fn(tape, dev, aux_wire=2)

        assert all(new_tape.shots == tape.shots for new_tape in tapes)


    @pytest.mark.parametrize("mode", ["standard", "reversed", "direct", "reversed-direct"])
    @pytest.mark.autograd
    def test_no_trainable_params_qnode_autograd(self, mode):
        """Test that the correct output and warning is generated in the absence of any trainable
        parameters"""
        dev = qp.device("flagquantum.qubit", wires=2)

        @qp.qnode(dev, interface="autograd")
        def circuit(weights):
            qp.RX(weights[0], wires=0)
            qp.RY(weights[1], wires=0)
            return qp.expval(qp.PauliZ(0) @ qp.PauliZ(1))

        weights = [0.1, 0.2]
        with pytest.raises(QuantumFunctionError, match="No trainable parameters."):
            qp.gradients.hadamard_grad(circuit, mode=mode, aux_wire=2)(weights)


    @pytest.mark.parametrize("mode", ["standard", "reversed", "direct", "reversed-direct"])
    @pytest.mark.torch
    def test_no_trainable_params_qnode_torch(self, mode):
        """Test that the correct output and warning is generated in the absence of any trainable
        parameters"""
        dev = qp.device("flagquantum.qubit", wires=2)

        @qp.qnode(dev, interface="torch")
        def circuit(weights):
            qp.RX(weights[0], wires=0)
            qp.RY(weights[1], wires=0)
            return qp.expval(qp.PauliZ(0) @ qp.PauliZ(1))

        weights = [0.1, 0.2]
        with pytest.raises(QuantumFunctionError, match="No trainable parameters."):
            qp.gradients.hadamard_grad(circuit, mode=mode, aux_wire=2)(weights)


    @pytest.mark.parametrize("mode", ["standard", "reversed", "direct", "reversed-direct"])
    @pytest.mark.jax
    def test_no_trainable_params_qnode_jax(self, mode):
        """Test that the correct output and warning is generated in the absence of any trainable
        parameters"""
        dev = qp.device("flagquantum.qubit", wires=2)

        @qp.qnode(dev, interface="jax")
        def circuit(weights):
            qp.RX(weights[0], wires=0)
            qp.RY(weights[1], wires=0)
            return qp.expval(qp.PauliZ(0) @ qp.PauliZ(1))

        weights = [0.1, 0.2]
        with pytest.raises(QuantumFunctionError, match="No trainable parameters."):
            qp.gradients.hadamard_grad(circuit, mode=mode, aux_wire=2)(weights)


    @pytest.mark.parametrize("mode", ["standard", "reversed", "direct", "reversed-direct"])
    def test_no_trainable_params_tape(self, mode):
        """Test that the correct output and warning is generated in the absence of any trainable
        parameters"""
        dev = qp.device("flagquantum.qubit", wires=2)

        weights = [0.1, 0.2]
        with qp.queuing.AnnotatedQueue() as q:
            qp.RX(weights[0], wires=0)
            qp.RY(weights[1], wires=0)
            qp.expval(qp.PauliZ(0) @ qp.PauliZ(1))

        tape = qp.tape.QuantumScript.from_queue(q)
        # TODO: remove once #2155 is resolved
        tape.trainable_params = []

        with pytest.warns(UserWarning, match="gradient of a tape with no trainable parameters"):
            g_tapes, post_processing = qp.gradients.hadamard_grad(tape, mode=mode, aux_wire=2)
        res_hadamard = post_processing(qp.execute(g_tapes, dev, None))

        assert g_tapes == []
        assert isinstance(res_hadamard, np.ndarray)
        assert res_hadamard.shape == (0,)


class TestHadamardGradEdgeCases:
    """Test the Hadamard gradient transform and edge cases such as non diff parameters, auxiliary wires, etc..."""


    def test_independent_parameter(self):
        """Test that an independent parameter is skipped
        during the Jacobian computation."""

        with qp.queuing.AnnotatedQueue() as q:
            qp.RX(0.543, wires=[0])
            qp.RY(-0.654, wires=[1])  # does not have any impact on the expval
            qp.expval(qp.PauliZ(0))

        tape = qp.tape.QuantumScript.from_queue(q)
        dev = qp.device("flagquantum.qubit", wires=3)

        res_hadamard, tapes = grad_fn(tape, dev, aux_wire=2)

        assert len(tapes) == 1

        assert isinstance(res_hadamard, (tuple, list))
        assert len(res_hadamard) == 2
        assert res_hadamard[0].shape == ()
        assert res_hadamard[1].shape == ()


    def test_no_trainable_params_multiple_return_tape(self):
        """Test that the correct output and warning is generated in the absence of any trainable
        parameters with multiple returns."""
        dev = qp.device("flagquantum.qubit", wires=2)

        weights = [0.1, 0.2]
        with qp.queuing.AnnotatedQueue() as q:
            qp.RX(weights[0], wires=0)
            qp.RY(weights[1], wires=0)
            qp.expval(qp.PauliZ(0) @ qp.PauliZ(1))
            qp.probs(wires=[0, 1])

        tape = qp.tape.QuantumScript.from_queue(q)
        tape.trainable_params = []

        with pytest.warns(UserWarning, match="gradient of a tape with no trainable parameters"):
            res_hadamard, tapes = grad_fn(tape, dev, aux_wire=2)

        assert tapes == []
        assert isinstance(res_hadamard, tuple)
        for r in res_hadamard:
            assert isinstance(r, np.ndarray)
            assert r.shape == (0,)


    def test_all_zero_diff_methods_tape(self):
        """Test that the transform works correctly when the diff method for every parameter is
        identified to be 0, and that no tapes were generated."""
        dev = qp.device("flagquantum.qubit", wires=3)

        params = np.array([0.5, 0.5, 0.5], requires_grad=True)

        with qp.queuing.AnnotatedQueue() as q:
            qp.Rot(*params, wires=0)
            qp.probs([2, 3])

        tape = qp.tape.QuantumScript.from_queue(q)

        res_hadamard, tapes = grad_fn(tape, dev, aux_wire=1)

        assert tapes == []

        assert isinstance(res_hadamard, (list, tuple))

        assert len(res_hadamard) == 3

        assert isinstance(res_hadamard[0], np.ndarray)
        assert res_hadamard[0].shape == (4,)
        assert np.allclose(res_hadamard[0], 0)

        assert isinstance(res_hadamard[1], np.ndarray)
        assert res_hadamard[1].shape == (4,)
        assert np.allclose(res_hadamard[1], 0)

        assert isinstance(res_hadamard[2], np.ndarray)
        assert res_hadamard[2].shape == (4,)
        assert np.allclose(res_hadamard[2], 0)


    def test_all_zero_diff_methods_multiple_returns_tape(self):
        """Test that the transform works correctly when the diff method for every parameter is
        identified to be 0, and that no tapes were generated."""

        dev = qp.device("flagquantum.qubit", wires=3)

        params = np.array([0.5, 0.5, 0.5], requires_grad=True)

        with qp.queuing.AnnotatedQueue() as q:
            qp.Rot(*params, wires=0)
            qp.expval(qp.PauliZ(wires=2))
            qp.probs([2, 3])

        tape = qp.tape.QuantumScript.from_queue(q)

        res_hadamard, tapes = grad_fn(tape, dev, aux_wire=1)

        assert tapes == []

        assert isinstance(res_hadamard, tuple)

        assert len(res_hadamard) == 2

        # First elem
        assert len(res_hadamard[0]) == 3

        assert isinstance(res_hadamard[0][0], np.ndarray)
        assert res_hadamard[0][0].shape == ()
        assert np.allclose(res_hadamard[0][0], 0)

        assert isinstance(res_hadamard[0][1], np.ndarray)
        assert res_hadamard[0][1].shape == ()
        assert np.allclose(res_hadamard[0][1], 0)

        assert isinstance(res_hadamard[0][2], np.ndarray)
        assert res_hadamard[0][2].shape == ()
        assert np.allclose(res_hadamard[0][2], 0)

        # Second elem
        assert len(res_hadamard[0]) == 3

        assert isinstance(res_hadamard[1][0], np.ndarray)
        assert res_hadamard[1][0].shape == (4,)
        assert np.allclose(res_hadamard[1][0], 0)

        assert isinstance(res_hadamard[1][1], np.ndarray)
        assert res_hadamard[1][1].shape == (4,)
        assert np.allclose(res_hadamard[1][1], 0)

        assert isinstance(res_hadamard[1][2], np.ndarray)
        assert res_hadamard[1][2].shape == (4,)
        assert np.allclose(res_hadamard[1][2], 0)


    @pytest.mark.parametrize("mode", ["standard"])
    @pytest.mark.parametrize("prefactor", [1.0, 2.0])
    def test_all_zero_diff_methods(self, prefactor, mode):
        """Test that the transform works correctly when the diff method for every parameter is
        identified to be 0, and that no tapes were generated."""
        dev = qp.device("flagquantum.qubit", wires=4)

        @qp.qnode(dev)
        def circuit(params):
            qp.Rot(*(prefactor * params), wires=0)
            return qp.probs([2, 3])

        params = np.array([0.5, 0.5, 0.5], requires_grad=True)

        result = qp.gradients.hadamard_grad(circuit, mode=mode, aux_wire=1)(params)

        assert isinstance(result, np.ndarray)
        assert result.shape == (4, 3)
        assert np.allclose(result, 0)


    @pytest.mark.parametrize(
        "kwargs", [{"aux_wire": 1}, {"mode": "reversed"}, {"mode": "standard"}]
    )
    @pytest.mark.jax
    def test_higher_order_derivative_with_aux_wire_raises(self, kwargs):
        import jax

        @qnode(
            qp.device("flagquantum.qubit", wires=2),
            diff_method="hadamard",
            interface="auto",
            grad_on_execution=False,
            max_diff=2,
            device_vjp=False,
            gradient_kwargs=kwargs,
        )
        def circuit(a, b):
            qp.RY(a, wires=0)
            qp.RX(b, wires=0)
            return qp.probs(wires=0)

        a = jax.numpy.array(1.0)
        b = jax.numpy.array(2.0)

        with pytest.raises(ValueError, match="Higher order derivatives"):
            circuit(a, b)

            jac_fn = jax.jit(jax.jacobian(circuit, argnums=[0, 1]))
            jac_fn(a, b)
            jax.jit(jax.jacobian(jac_fn, argnums=[0, 1]))(a, b)


@pytest.mark.parametrize("mode", ["standard", "reversed", "direct", "reversed-direct"])
class TestHadamardTestGradDiff:
    """Test that the transform is differentiable"""


    @pytest.mark.autograd
    def test_autograd(self, mode):
        """Tests that the output of the hadamard gradient transform
        can be differentiated using autograd, yielding second derivatives."""
        dev = qp.device("flagquantum.qubit", wires=3)
        params = np.array([0.543, -0.654], requires_grad=True)

        def cost_fn_hadamard(x):
            with qp.queuing.AnnotatedQueue() as q:
                qp.RX(x[0], wires=[0])
                qp.RY(x[1], wires=[1])
                qp.CNOT(wires=[0, 1])
                qp.expval(qp.PauliZ(0) @ qp.PauliX(1))

            tape = qp.tape.QuantumScript.from_queue(q)
            tape.trainable_params = {0, 1}
            tapes, fn = qp.gradients.hadamard_grad(tape, mode=mode, aux_wire=2)
            jac = fn(dev.execute(tapes))
            return qp.math.stack(jac)

        def cost_fn_param_shift(x):
            with qp.queuing.AnnotatedQueue() as q:
                qp.RX(x[0], wires=[0])
                qp.RY(x[1], wires=[1])
                qp.CNOT(wires=[0, 1])
                qp.expval(qp.PauliZ(0) @ qp.PauliX(1))

            tape = qp.tape.QuantumScript.from_queue(q)
            tape.trainable_params = {0, 1}
            tapes, fn = qp.gradients.param_shift(tape)
            jac = fn(dev.execute(tapes))
            return qp.math.stack(jac)

        res_hadamard = qp.jacobian(cost_fn_hadamard)(params)
        res_param_shift = qp.jacobian(cost_fn_param_shift)(params)
        assert np.allclose(res_hadamard, res_param_shift)


    @pytest.mark.torch
    def test_torch(self, mode):
        """Tests that the output of the hadamard gradient transform
        can be differentiated using Torch, yielding second derivatives."""
        import torch

        dev = qp.device("flagquantum.qubit", wires=3)
        params = torch.tensor([0.543, -0.654], dtype=torch.float64, requires_grad=True)

        def cost_h(x):
            with qp.queuing.AnnotatedQueue() as q:
                qp.RX(x[0], wires=[0])
                qp.RY(x[1], wires=[1])
                qp.CNOT(wires=[0, 1])
                qp.expval(qp.PauliZ(0) @ qp.PauliX(1))

            tape = qp.tape.QuantumScript.from_queue(q)
            tapes, fn = qp.gradients.hadamard_grad(tape, mode=mode, aux_wire=2)

            return tuple(fn(dev.execute(tapes)))

        def cost_p(x):
            with qp.queuing.AnnotatedQueue() as q:
                qp.RX(x[0], wires=[0])
                qp.RY(x[1], wires=[1])
                qp.CNOT(wires=[0, 1])
                qp.expval(qp.PauliZ(0) @ qp.PauliX(1))

            tape = qp.tape.QuantumScript.from_queue(q)
            tapes, fn = qp.gradients.param_shift(tape)

            return tuple(fn(dev.execute(tapes)))

        res_hadamard = torch.autograd.functional.jacobian(cost_h, params)
        res_param_shift = torch.autograd.functional.jacobian(cost_p, params)

        assert np.allclose(res_hadamard[0].detach(), res_param_shift[0].detach())
        assert np.allclose(res_hadamard[1].detach(), res_param_shift[1].detach())


    @pytest.mark.jax
    def test_jax(self, mode):
        """Tests that the output of the hadamard gradient transform
        can be differentiated using JAX, yielding second derivatives."""
        import jax
        from jax import numpy as jnp

        dev = qp.device("flagquantum.qubit", wires=3)
        params = jnp.array([0.543, -0.654])

        def cost_h(x):
            with qp.queuing.AnnotatedQueue() as q:
                qp.RX(x[0], wires=[0])
                qp.RY(x[1], wires=[1])
                qp.CNOT(wires=[0, 1])
                qp.expval(qp.PauliZ(0) @ qp.PauliX(1))

            tape = qp.tape.QuantumScript.from_queue(q)
            tape.trainable_params = {0, 1}
            tapes, fn = qp.gradients.hadamard_grad(tape, mode=mode, aux_wire=2)

            return fn(dev.execute(tapes))

        def cost_p(x):
            with qp.queuing.AnnotatedQueue() as q:
                qp.RX(x[0], wires=[0])
                qp.RY(x[1], wires=[1])
                qp.CNOT(wires=[0, 1])
                qp.expval(qp.PauliZ(0) @ qp.PauliX(1))

            tape = qp.tape.QuantumScript.from_queue(q)
            tape.trainable_params = {0, 1}
            tapes, fn = qp.gradients.hadamard_grad(tape, mode=mode, aux_wire=2)

            return fn(dev.execute(tapes))

        res_hadamard = jax.jacobian(cost_h)(params)
        res_param_shift = jax.jacobian(cost_p)(params)
        assert np.allclose(res_hadamard, res_param_shift)


@pytest.mark.parametrize("argnums", [[0], [1], [0, 1]])
@pytest.mark.parametrize("interface", ["jax"])
@pytest.mark.parametrize("mode", ["standard", "reversed", "direct", "reversed-direct"])
@pytest.mark.jax
class TestJaxArgnums:
    """Class to test the integration of argnums (Jax) and the hadamard grad transform."""


    def test_argnum_error(self, argnums, interface, mode):
        """Test that giving argnum to Jax, raises an error."""
        import jax

        dev = qp.device("flagquantum.qubit", wires=3)

        @qp.qnode(dev, interface=interface)
        def circuit(x, y):
            qp.RX(x[0], wires=[0])
            qp.RY(y, wires=[1])
            qp.CNOT(wires=[0, 1])
            return qp.expval(qp.PauliZ(0) @ qp.PauliX(1))

        x = jax.numpy.array([0.543, 0.2])
        y = jax.numpy.array(-0.654)

        with pytest.raises(
            QuantumFunctionError,
            match="argnum does not work with the Jax interface. You should use argnums instead.",
        ):
            qp.gradients.hadamard_grad(circuit, argnum=argnums, mode=mode, aux_wire=2)(x, y)


    def test_single_expectation_value(self, argnums, interface, mode):
        """Test for single expectation value."""
        import jax

        dev = qp.device("flagquantum.qubit", wires=3)

        @qp.qnode(dev, interface=interface)
        def circuit(x, y):
            qp.RX(x[0], wires=[0])
            qp.RY(y, wires=[1])
            qp.CNOT(wires=[0, 1])
            return qp.expval(qp.PauliZ(0) @ qp.PauliX(1))

        x = jax.numpy.array([0.543, 0.2])
        y = jax.numpy.array(-0.654)

        res = qp.gradients.hadamard_grad(circuit, argnums=argnums, mode=mode, aux_wire=2)(x, y)

        expected_0 = np.array([-np.sin(y) * np.sin(x[0]), 0])
        expected_1 = np.array(np.cos(y) * np.cos(x[0]))

        if argnums == [0]:
            assert np.allclose(res, expected_0)
        if argnums == [1]:
            assert np.allclose(res, expected_1)
        if argnums == [0, 1]:
            assert np.allclose(res[0], expected_0)
            assert np.allclose(res[1], expected_1)


    def test_multi_expectation_values(self, argnums, interface, mode):
        """Test for multiple expectation values."""
        if mode in {"reversed", "reversed-direct"}:
            pytest.skip("these methods do not work with more than one observable.")
        import jax

        dev = qp.device("flagquantum.qubit", wires=3)

        @qp.qnode(dev, interface=interface)
        def circuit(x, y):
            qp.RX(x[0], wires=[0])
            qp.RY(y, wires=[1])
            qp.CNOT(wires=[0, 1])
            return qp.expval(qp.PauliZ(0)), qp.expval(qp.PauliX(1))

        x = jax.numpy.array([0.543, 0.2])
        y = jax.numpy.array(-0.654)

        res = qp.gradients.hadamard_grad(circuit, argnums=argnums, mode=mode, aux_wire=2)(x, y)

        expected_0 = np.array([[-np.sin(x[0]), 0.0], [0.0, 0.0]])
        expected_1 = np.array([0, np.cos(y)])

        if argnums == [0]:
            assert np.allclose(res[0], expected_0[0])
            assert np.allclose(res[1], expected_0[1])
        if argnums == [1]:
            assert np.allclose(res[0][0], expected_1[0])
            assert np.allclose(res[1][0], expected_1[1])
        if argnums == [0, 1]:
            assert np.allclose(res[0][0], expected_0[0])
            assert np.allclose(res[0][1], expected_0[1])
            assert np.allclose(res[1][0], expected_1[0])
            assert np.allclose(res[1][1], expected_1[1])


    def test_hessian(self, argnums, interface, mode):
        """Test for hessian."""
        import jax

        dev = qp.device("flagquantum.qubit", wires=4)

        @qp.qnode(dev, interface=interface)
        def circuit(x, y):
            qp.RX(x[0], wires=[0])
            qp.RY(x[1], wires=[1])
            qp.RY(y, wires=[1])
            return qp.expval(qp.PauliZ(0) @ qp.PauliX(1))

        x = jax.numpy.array([0.543, -0.654])
        y = jax.numpy.array(-0.123)

        res = jax.jacobian(
            qp.gradients.hadamard_grad(circuit, argnums=argnums, mode=mode, aux_wire=2),
            argnums=argnums,
        )(x, y)
        res_expected = jax.hessian(circuit, argnums=argnums)(x, y)

        if len(argnums) == 1:
            # jax.hessian produces an additional tuple axis, which we have to index away here
            assert np.allclose(res, res_expected[0])
        else:
            # The Hessian is a 2x2 nested tuple "matrix" for argnums=[0, 1]
            for r, r_e in zip(res, res_expected):
                for r_, r_e_ in zip(r, r_e):
                    assert np.allclose(r_, r_e_)
