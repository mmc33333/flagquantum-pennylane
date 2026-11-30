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
Tests for the MERA template.
"""


import numpy as np
import pytest


import pennylane as qp


def circuit0_block(wires):
    qp.PauliX(wires=wires[1])
    qp.PauliZ(wires=wires[0])


def circuit1_block(weights1, weights2, weights3, wires):
    qp.RX(weights1, wires=wires[0])
    qp.RX(weights2, wires=wires[1])
    qp.RY(weights3, wires=wires[1])


def circuit2_block(weights, wires):
    qp.RY(weights[0], wires=wires[0])
    qp.RY(weights[1], wires=wires[1])


def circuit2_MERA(weights, wires):
    qp.RY(weights[0][0], wires=wires[1])
    qp.RY(weights[0][1], wires=wires[0])
    qp.RY(weights[1][0], wires=wires[2])
    qp.RY(weights[1][1], wires=wires[3])
    qp.RY(weights[2][0], wires=wires[3])
    qp.RY(weights[2][1], wires=wires[1])
    qp.RY(weights[3][0], wires=wires[0])
    qp.RY(weights[3][1], wires=wires[2])
    qp.RY(weights[4][0], wires=wires[0])
    qp.RY(weights[4][1], wires=wires[1])


def circuit3_block(weights, wires):
    SELWeights = np.array(
        [[[weights[0], weights[1], weights[2]], [weights[0], weights[1], weights[2]]]]
    )
    qp.StronglyEntanglingLayers(SELWeights, wires)


def circuit3_MERA(weights, wires):
    SELWeights1 = np.array(
        [
            [
                [weights[0][0], weights[0][1], weights[0][2]],
                [weights[0][0], weights[0][1], weights[0][2]],
            ]
        ]
    )
    SELWeights2 = np.array(
        [
            [
                [weights[1][0], weights[1][1], weights[1][2]],
                [weights[1][0], weights[1][1], weights[1][2]],
            ]
        ]
    )
    SELWeights3 = np.array(
        [
            [
                [weights[2][0], weights[2][1], weights[2][2]],
                [weights[2][0], weights[2][1], weights[2][2]],
            ]
        ]
    )
    SELWeights4 = np.array(
        [
            [
                [weights[3][0], weights[3][1], weights[3][2]],
                [weights[3][0], weights[3][1], weights[3][2]],
            ]
        ]
    )
    SELWeights5 = np.array(
        [
            [
                [weights[4][0], weights[4][1], weights[4][2]],
                [weights[4][0], weights[4][1], weights[4][2]],
            ]
        ]
    )
    qp.StronglyEntanglingLayers(SELWeights1, wires=wires[1::-1])
    qp.StronglyEntanglingLayers(SELWeights2, wires=wires[2::])
    qp.StronglyEntanglingLayers(SELWeights3, wires=[wires[3], wires[1]])
    qp.StronglyEntanglingLayers(SELWeights4, wires=[wires[0], wires[2]])
    qp.StronglyEntanglingLayers(SELWeights5, wires=[wires[0], wires[1]])


class TestTemplateInputs:
    """Test template inputs and pre-processing (ensure the correct exceptions are thrown for the inputs)"""


    @pytest.mark.parametrize(
        ("block", "n_params_block", "wires", "n_block_wires", "template_weights"),
        [
            (circuit0_block, 0, [1, 2, 3, 4], 2, None),
            (
                circuit1_block,
                3,
                [1, 2, 3, 4],
                2,
                [
                    [0.1, 0.1, 0.2],
                    [0.2, 0.2, 0.3],
                    [0.2, 0.3, 0.1],
                    [0.1, 0.1, 0.2],
                    [0.2, 0.2, 0.3],
                ],
            ),
            (
                circuit2_block,
                2,
                [0, 1, 2, 3],
                2,
                [[0.1, 0.2], [-0.2, 0.3], [0.3, 0.4], [-0.2, 0.3], [0.1, 0.2]],
            ),
            (
                circuit3_block,
                3,
                [1, 2, 3, 4],
                2,
                [
                    [0.1, 0.2, 0.3],
                    [0.2, 0.3, -0.4],
                    [0.5, 0.2, 0.3],
                    [0.2, 0.3, -0.4],
                    [0.1, 0.2, 0.3],
                ],
            ),
        ],
    )
    def test_block_params(self, block, n_params_block, wires, n_block_wires, template_weights):
        """Verify that the template works with arbitrary block parameters"""
        dev = qp.device("flagquantum.qubit", wires=wires)

        @qp.qnode(dev)
        def circuit():
            qp.MERA(wires, n_block_wires, block, n_params_block, template_weights)
            return qp.expval(qp.PauliZ(wires=wires[-1]))

        circuit()


class TestDifferentiability:  # pylint: disable=too-few-public-methods
    """Test that the template is differentiable."""


    @pytest.mark.parametrize(
        ("block", "n_params_block", "wires", "n_block_wires", "template_weights"),
        [
            (
                circuit2_block,
                2,
                [0, 1, 2, 3],
                2,
                [[0.1, 0.2], [-0.2, 0.3], [0.3, 0.4], [0.1, 0.2], [-0.2, 0.3]],
            )
        ],
    )
    def test_template_differentiable(
        self, block, n_params_block, wires, n_block_wires, template_weights
    ):
        """Test that the template is differentiable for different inputs."""
        dev = qp.device("flagquantum.qubit", wires=wires)

        @qp.qnode(dev)
        def circuit(template_weights):
            qp.MERA(wires, n_block_wires, block, n_params_block, template_weights)
            return qp.expval(qp.PauliZ(wires=wires[-1]))

        qp.grad(circuit)(qp.numpy.array(template_weights, requires_grad=True))


class TestTemplateOutputs:
    @pytest.mark.parametrize(
        (
            "block",
            "n_params_block",
            "wires",
            "n_block_wires",
            "template_weights",
            "expected_circuit",
        ),
        [
            (
                circuit2_block,
                2,
                [0, 1, 2, 3],
                2,
                [[0.1, 0.2], [-0.2, 0.3], [0.3, 0.4], [0.1, 0.2], [-0.2, 0.3]],
                circuit2_MERA,
            ),
            (
                circuit3_block,
                3,
                [1, 2, 3, 4],
                2,
                [
                    [0.1, 0.2, 0.3],
                    [0.2, 0.3, -0.4],
                    [0.5, 0.2, 0.3],
                    [0.1, 0.2, 0.3],
                    [0.2, 0.3, -0.4],
                ],
                circuit3_MERA,
            ),
        ],
    )
    def test_output(  # pylint: disable=too-many-arguments
        self, block, n_params_block, wires, n_block_wires, template_weights, expected_circuit
    ):
        """Verifies that the output of the circuits is correct."""
        dev = qp.device("flagquantum.qubit", wires=wires)

        @qp.qnode(dev)
        def circuit_template():
            qp.MERA(wires, n_block_wires, block, n_params_block, template_weights)
            return qp.expval(qp.PauliZ(wires=wires[1]))

        template_result = circuit_template()

        @qp.qnode(dev)
        def circuit_manual():
            expected_circuit(template_weights, wires)
            return qp.expval(qp.PauliZ(wires=wires[1]))

        manual_result = circuit_manual()
        assert np.isclose(template_result, manual_result)


    @pytest.mark.jax
    @pytest.mark.parametrize(
        (
            "block",
            "n_params_block",
            "wires",
            "n_block_wires",
            "template_weights",
        ),
        [
            (
                circuit2_block,
                2,
                [0, 1, 2, 3],
                2,
                [[0.1, 0.2], [-0.2, 0.3], [0.3, 0.4], [0.1, 0.2], [-0.2, 0.3]],
            ),
            (
                circuit3_block,
                3,
                [1, 2, 3, 4],
                2,
                [
                    [0.1, 0.2, 0.3],
                    [0.2, 0.3, -0.4],
                    [0.5, 0.2, 0.3],
                    [0.1, 0.2, 0.3],
                    [0.2, 0.3, -0.4],
                ],
            ),
        ],
    )
    def test_jax_jit(self, block, n_params_block, wires, n_block_wires, template_weights):
        import jax

        dev = qp.device("flagquantum.qubit", wires=wires)

        @qp.qnode(dev)
        def circuit():
            qp.MERA(wires, n_block_wires, block, n_params_block, template_weights)
            return qp.expval(qp.PauliZ(wires=wires[1]))

        jit_circuit = jax.jit(circuit)

        assert qp.math.allclose(circuit(), jit_circuit())
