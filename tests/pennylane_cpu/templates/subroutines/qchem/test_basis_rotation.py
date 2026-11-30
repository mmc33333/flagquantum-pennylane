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
Tests for the BasisRotation template.
"""

from pennylane_cpu.backend import cpu_device


import numpy as np
import pytest


import pennylane as qp


class TestDecomposition:
    """Test that the template defines the correct decomposition."""


    def test_custom_wire_labels(self, tol):
        """Test that BasisRotation template can deal with non-numeric, nonconsecutive wire labels."""

        weights = qp.math.array(
            [
                [-0.618452, -0.68369054 - 0.38740723j],
                [-0.78582258, 0.53807284 + 0.30489424j],
            ]
        )

        dev = qp.device("flagquantum.qubit", wires=2)
        dev2 = qp.device("flagquantum.qubit", wires=["z", "a"])

        @qp.qnode(dev)
        def circuit():
            qp.PauliX(wires=[0])
            qp.BasisRotation(
                wires=range(2),
                unitary_matrix=weights,
            )
            return qp.expval(qp.Identity(0)), qp.state()

        @qp.qnode(dev2)
        def circuit2():
            qp.PauliX(wires=["z"])
            qp.BasisRotation(
                wires=["z", "a"],
                unitary_matrix=weights,
            )
            return qp.expval(qp.Identity("z")), qp.state()

        res1, state1 = circuit()
        res2, state2 = circuit2()

        assert np.allclose(res1, res2, atol=tol, rtol=0)
        assert np.allclose(state1, state2, atol=tol, rtol=0)


    @pytest.mark.parametrize(
        ("unitary_matrix", "eigen_values", "exp_state"),
        [
            (
                qp.math.array(
                    [
                        [-0.77228482 + 0.0j, -0.02959195 + 0.63458685j],
                        [0.63527644 + 0.0j, -0.03597397 + 0.77144651j],
                    ]
                ),
                qp.math.array([-1.45183325, 3.47550075]),
                qp.math.array([0.0 + 0.0j, 0.0 + 0.0j, 0.0 + 0.0j, -0.43754907 - 0.89919453j]),
            ),
            (
                qp.math.array(
                    [
                        [0.51378719 + 0.0j, 0.0546265 + 0.79145487j, -0.2051466 + 0.2540723j],
                        [0.62651582 + 0.0j, -0.00828925 - 0.60570321j, -0.36704948 + 0.32528067j],
                        [-0.58608928 + 0.0j, 0.03902657 + 0.04633548j, -0.57220635 + 0.57044649j],
                    ]
                ),
                qp.math.array([-5.91470283, 2.16643686, 3.63229049]),
                qp.math.array(
                    [
                        0.0 + 0.0j,
                        0.0 + 0.0j,
                        0.0 + 0.0j,
                        -0.62435779 - 0.15734516j,
                        0.0 + 0.0j,
                        -0.40747865 - 0.20203303j,
                        -0.59904663 - 0.14038088j,
                        0.0 + 0.0j,
                    ]
                ),
            ),
            (
                qp.math.array(
                    [
                        [
                            -0.4544554 + 0.0j,
                            -0.42988728 + 0.08855856j,
                            0.58491507 + 0.30555973j,
                            0.1587327 - 0.37087138j,
                            -0.05022721 - 0.00823365j,
                        ],
                        [
                            0.24312842 + 0.0j,
                            0.10441764 - 0.10283026j,
                            0.14069409 - 0.3754747j,
                            0.6430079 - 0.21405862j,
                            -0.22627141 - 0.49815298j,
                        ],
                        [
                            0.44622072 + 0.0j,
                            0.05853879 - 0.10096448j,
                            0.34305113 + 0.36664395j,
                            -0.46947989 + 0.06727886j,
                            -0.40958506 - 0.37743457j,
                        ],
                        [
                            -0.3381196 + 0.0j,
                            0.06444382 - 0.77075815j,
                            0.13920109 - 0.30283802j,
                            -0.30520162 - 0.02845482j,
                            0.20586607 - 0.20006912j,
                        ],
                        [
                            0.6487843 + 0.0j,
                            -0.3469304 - 0.23167812j,
                            0.19359466 - 0.05525374j,
                            0.03406439 - 0.24067031j,
                            0.43860444 + 0.33623679j,
                        ],
                    ]
                ),
                qp.math.array([-7.74725949, -3.90779537, -1.41680735, 2.54903347, 5.60305197]),
                qp.math.array(
                    [
                        0.0 + 0.0j,
                        0.0 + 0.0j,
                        0.0 + 0.0j,
                        0.03382593 + 0.29268384j,
                        0.0 + 0.0j,
                        -0.1198482 + 0.16323789j,
                        0.13892594 - 0.22857563j,
                        0.0 + 0.0j,
                        0.0 + 0.0j,
                        -0.0291709 + 0.11823507j,
                        -0.13624626 - 0.09903234j,
                        0.0 + 0.0j,
                        -0.10912238 - 0.04514361j,
                        0.0 + 0.0j,
                        0.0 + 0.0j,
                        0.0 + 0.0j,
                        0.0 + 0.0j,
                        0.34983261 - 0.19352721j,
                        -0.47737227 - 0.24440944j,
                        0.0 + 0.0j,
                        0.23242109 - 0.29001262j,
                        0.0 + 0.0j,
                        0.0 + 0.0j,
                        0.0 + 0.0j,
                        -0.0956275 - 0.38569494j,
                        0.0 + 0.0j,
                        0.0 + 0.0j,
                        0.0 + 0.0j,
                        0.0 + 0.0j,
                        0.0 + 0.0j,
                        0.0 + 0.0j,
                        0.0 + 0.0j,
                    ]
                ),
            ),
        ],
    )
    def test_basis_rotation_unitary(self, unitary_matrix, eigen_values, exp_state):
        """Test that the BasisRotation template works correctly asserting the prepared state."""

        wires = range(len(unitary_matrix))
        dev = qp.device("flagquantum.qubit", wires=wires)

        @qp.qnode(dev)
        def circuit():
            qp.PauliX(0)
            qp.PauliX(1)
            qp.adjoint(qp.BasisRotation(wires=wires, unitary_matrix=unitary_matrix))
            for idx, eigenval in enumerate(eigen_values):
                qp.RZ(-eigenval, wires=[idx])
            qp.BasisRotation(wires=wires, unitary_matrix=unitary_matrix)
            return qp.state()

        assert np.allclose([qp.math.fidelity_statevector(circuit(), exp_state)], [1.0], atol=1e-6)


def circuit_template(unitary_matrix, check=False):
    qp.BasisState(qp.math.array([1, 1, 0]), wires=[0, 1, 2])
    qp.BasisRotation(
        wires=range(3),
        unitary_matrix=unitary_matrix,
        check=check,
    )
    return qp.expval(qp.PauliZ(0) @ qp.PauliZ(1))


def circuit_decomposed(weights):
    qp.BasisState(np.array([1, 1, 0]), wires=[0, 1, 2])
    qp.PhaseShift(weights[6], wires=[0])
    qp.PhaseShift(weights[7], wires=[1])
    qp.PhaseShift(weights[8], wires=[2])
    qp.SingleExcitation(weights[5], wires=[0, 1])
    qp.PhaseShift(weights[4], wires=[0])
    qp.SingleExcitation(weights[3], wires=[1, 2])
    qp.PhaseShift(weights[2], wires=[1])
    qp.SingleExcitation(weights[1], wires=[0, 1])
    qp.PhaseShift(weights[0], wires=[0])

    return qp.expval(qp.PauliZ(0) @ qp.PauliZ(1))


class TestInterfaces:
    """Test that the template is compatible with all interfaces, including the computation
    of gradients."""


    @pytest.mark.autograd
    def test_autograd(self, tol):
        """Test the autograd interface."""

        unitary_matrix = qp.numpy.array(
            [
                [0.51378719 + 0.0j, 0.0546265 + 0.79145487j, -0.2051466 + 0.2540723j],
                [0.62651582 + 0.0j, -0.00828925 - 0.60570321j, -0.36704948 + 0.32528067j],
                [-0.58608928 + 0.0j, 0.03902657 + 0.04633548j, -0.57220635 + 0.57044649j],
            ]
        )
        weights = qp.numpy.array(
            [
                2.2707802713289267,  # 0
                2.9355948424220206,  # 1
                -1.4869222527726533,  # 2
                1.2601662579297865,  # 3
                2.3559705032936717,  # 4
                1.1748572730890159,  # 5
                2.2500537657656356,  # 6
                -0.7251404204443089,  # 7
                2.3577346350335198,  # 8
            ]
        )

        dev = qp.device("flagquantum.qubit", wires=3)

        circuit = qp.QNode(circuit_template, dev)
        circuit2 = qp.QNode(circuit_decomposed, dev)

        res = circuit(unitary_matrix)
        res2 = circuit2(weights)
        assert qp.math.allclose(res, res2, atol=tol, rtol=0)

        grad_fn = qp.grad(circuit)
        grads = grad_fn(unitary_matrix)

        assert np.allclose(grads, np.zeros_like(unitary_matrix, dtype=complex), atol=tol, rtol=0)


    @pytest.mark.parametrize(
        "unitary",
        [
            np.array(
                [
                    [0.51378719 + 0.0j, 0.0546265 + 0.79145487j, -0.2051466 + 0.2540723j],
                    [0.62651582 + 0.0j, -0.00828925 - 0.60570321j, -0.36704948 + 0.32528067j],
                    [-0.58608928 + 0.0j, 0.03902657 + 0.04633548j, -0.57220635 + 0.57044649j],
                ]
            ),  # complex unitary
            np.array(
                [
                    [-0.22081075, -0.29306608, -0.93024453],
                    [-0.67705210, -0.64047179, 0.36248634],
                    [-0.70202783, 0.70986489, -0.05699795],
                ]
            ),  # real unitary
        ],
    )
    @pytest.mark.parametrize("device_name", ("default.qubit", "reference.qubit"))
    @pytest.mark.jax
    def test_jax_jit(self, unitary, device_name, tol):
        """Test the jax interface."""

        import jax
        import jax.numpy as jnp

        unitary_matrix = jnp.array(unitary)

        dev = cpu_device(device_name, wires=3)

        circuit = jax.jit(qp.QNode(circuit_template, dev), static_argnames="check")
        circuit2 = qp.QNode(circuit_template, dev)

        res = circuit(unitary_matrix)
        res2 = circuit2(unitary_matrix)
        res3 = circuit2(qp.math.toarray(unitary_matrix))

        assert qp.math.allclose(res, res2, atol=tol, rtol=0)
        assert qp.math.allclose(res, res3, atol=tol, rtol=0)

        grad_fn = jax.grad(circuit)
        grads = grad_fn(unitary_matrix)

        grad_fn2 = jax.grad(circuit2)
        grads2 = grad_fn2(unitary_matrix)

        assert qp.math.allclose(grads, grads2, atol=tol, rtol=0)


    @pytest.mark.parametrize("det", [1, -1])
    @pytest.mark.jax
    def test_jax_jit_real_matrix_state(self, det):
        """Test that JIT compilation preserves the state for real matrices of either determinant."""
        import jax
        import jax.numpy as jnp

        theta = 0.4
        unitary_matrix = np.array([[np.cos(theta), np.sin(theta)], [-np.sin(theta), np.cos(theta)]])
        if det < 0:
            unitary_matrix[0] *= -1
        unitary_matrix = jnp.array(unitary_matrix, dtype=jnp.float32)

        dev = qp.device("flagquantum.qubit", wires=2)

        @qp.qnode(dev)
        def circuit(matrix):
            qp.PauliX(0)
            qp.BasisRotation(unitary_matrix=matrix, wires=range(2))
            return qp.state()

        assert qp.math.allclose(
            jax.jit(circuit)(unitary_matrix), circuit(unitary_matrix), atol=1e-11, rtol=0
        )


    @pytest.mark.jax
    def test_jax_jit_float32_negative_determinant_state(self):
        """Test exact JIT agreement when a float32 determinant is only approximately negative one."""
        import jax
        import jax.numpy as jnp

        unitary_matrix = jnp.array(
            [
                [-0.9889079, -0.14836748, 0.0069464],
                [0.08414589, -0.59816617, -0.79694206],
                [-0.12239539, 0.7875178, -0.60401577],
            ],
            dtype=jnp.float32,
        )
        dev = qp.device("flagquantum.qubit", wires=3)

        @qp.qnode(dev)
        def circuit(matrix):
            qp.PauliX(0)
            qp.BasisRotation(unitary_matrix=matrix, wires=range(3))
            return qp.state()

        assert qp.math.allclose(
            jax.jit(circuit)(unitary_matrix), circuit(unitary_matrix), atol=1e-11, rtol=0
        )


    @pytest.mark.torch
    def test_torch(self, tol):
        """Test the torch interface."""

        import torch

        unitary_matrix = torch.tensor(
            [
                [0.51378719 + 0.0j, 0.0546265 + 0.79145487j, -0.2051466 + 0.2540723j],
                [0.62651582 + 0.0j, -0.00828925 - 0.60570321j, -0.36704948 + 0.32528067j],
                [-0.58608928 + 0.0j, 0.03902657 + 0.04633548j, -0.57220635 + 0.57044649j],
            ],
            requires_grad=False,
        )
        weights = torch.tensor(
            [
                2.2707802713289267,
                2.9355948424220206,
                -1.4869222527726533,
                1.2601662579297865,
                2.3559705032936717,
                1.1748572730890159,
                2.2500537657656356,
                -0.7251404204443089,
                2.3577346350335198,
            ],
            requires_grad=False,
        )

        dev = qp.device("flagquantum.qubit", wires=3)

        circuit = qp.QNode(circuit_template, dev)
        circuit2 = qp.QNode(circuit_decomposed, dev)

        res = circuit(unitary_matrix)
        res2 = circuit2(weights)
        assert qp.math.allclose(res, res2, atol=tol, rtol=0)
