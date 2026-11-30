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
Tests for the MPS template.
"""


import numpy as np
import pytest


import pennylane as qp


class TestTemplateOutputs:
    """Test the output of the MPS template."""


    @staticmethod
    def circuit1_block(weights, wires):
        qp.RZ(weights[0], wires=wires[0])
        qp.RZ(weights[1], wires=wires[1])

    @staticmethod
    def circuit1_MPS(weights, wires):
        qp.RZ(weights[0][0], wires=wires[0])
        qp.RZ(weights[0][1], wires=wires[1])
        qp.RZ(weights[1][0], wires=wires[1])
        qp.RZ(weights[1][1], wires=wires[2])
        qp.RZ(weights[2][0], wires=wires[2])
        qp.RZ(weights[2][1], wires=wires[3])

    @staticmethod
    def circuit2_block(weights, wires):
        SELWeights = np.array(
            [[[weights[0], weights[1], weights[2]], [weights[0], weights[1], weights[2]]]]
        )
        qp.StronglyEntanglingLayers(SELWeights, wires)

    @staticmethod
    def circuit2_MPS(weights, wires):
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
        qp.StronglyEntanglingLayers(SELWeights1, wires=wires[0:2])
        qp.StronglyEntanglingLayers(SELWeights2, wires=wires[1:3])

    @staticmethod
    def circuit3_block(wires, k=None):
        qp.MultiControlledX(wires=[wires[i] for i in range(len(wires))])
        assert k == 2

    @staticmethod
    def circuit3_MPS(wires, **kwargs):  # pylint: disable=unused-argument
        qp.MultiControlledX(wires=[wires[0], wires[1], wires[2], wires[3]])
        qp.MultiControlledX(wires=[wires[1], wires[2], wires[3], wires[4]])
        qp.MultiControlledX(wires=[wires[2], wires[3], wires[4], wires[5]])
        qp.MultiControlledX(wires=[wires[3], wires[4], wires[5], wires[6]])
        qp.MultiControlledX(wires=[wires[4], wires[5], wires[6], wires[7]])

    @staticmethod
    def circuit4_MPS(wires, **kwargs):  # pylint: disable=unused-argument
        qp.MultiControlledX(wires=[wires[0], wires[1], wires[2], wires[3]])
        qp.MultiControlledX(wires=[wires[2], wires[3], wires[4], wires[5]])
        qp.MultiControlledX(wires=[wires[4], wires[5], wires[6], wires[7]])

    @pytest.mark.parametrize(
        (
            "block",
            "n_params_block",
            "wires",
            "n_block_wires",
            "template_weights",
            "offset",
            "kwargs",
            "expected_circuit",
        ),
        [
            (
                "circuit1_block",
                2,
                [1, 2, 3, 4],
                2,
                [[0.1, 0.2], [-0.2, 0.3], [0.3, 0.4]],
                None,
                {},
                "circuit1_MPS",
            ),
            (
                "circuit2_block",
                3,
                [1, 2, 3],
                2,
                [[0.1, 0.2, 0.3], [0.2, 0.3, -0.4]],
                None,
                {},
                "circuit2_MPS",
            ),
            (
                "circuit3_block",
                0,
                [1, 2, 3, 4, 5, 6, 7, 8],
                4,
                None,
                1,
                {"k": 2},
                "circuit3_MPS",
            ),
            (
                "circuit3_block",
                0,
                [1, 2, 3, 4, 5, 6, 7, 8, 9],
                5,
                None,
                2,
                {"k": 2},
                "circuit4_MPS",
            ),
        ],
    )
    def test_output(  # pylint: disable=too-many-arguments
        self,
        block,
        n_params_block,
        wires,
        n_block_wires,
        template_weights,
        offset,
        kwargs,
        expected_circuit,
    ):
        """Verifies that the output of the circuits is correct."""
        dev = qp.device("flagquantum.qubit", wires=wires)
        block = getattr(self, block)
        expected_circuit = getattr(self, expected_circuit)

        @qp.qnode(dev)
        def circuit_template():
            qp.MPS(
                wires,
                n_block_wires,
                block,
                n_params_block,
                template_weights,
                offset=offset,
                **kwargs,
            )
            return qp.expval(qp.PauliZ(wires=wires[-1]))

        template_result = circuit_template()

        @qp.qnode(dev)
        def circuit_manual():
            expected_circuit(weights=template_weights, wires=wires)
            return qp.expval(qp.PauliZ(wires=wires[-1]))

        manual_result = circuit_manual()
        assert np.isclose(template_result, manual_result)


    @pytest.mark.parametrize(
        (
            "block",
            "n_params_block",
            "wires",
            "n_block_wires",
            "template_weights",
            "offset",
            "kwargs",
            "expected_circuit",
        ),
        [
            (
                "circuit1_block",
                2,
                [1, 2, 3, 4],
                2,
                [[0.1, 0.2], [-0.2, 0.3], [0.3, 0.4]],
                None,
                {},
                "circuit1_MPS",
            ),
            (
                "circuit2_block",
                3,
                [1, 2, 3],
                2,
                [[0.1, 0.2, 0.3], [0.2, 0.3, -0.4]],
                None,
                {},
                "circuit2_MPS",
            ),
            (
                "circuit3_block",
                0,
                [1, 2, 3, 4, 5, 6, 7, 8],
                4,
                None,
                1,
                {"k": 2},
                "circuit3_MPS",
            ),
            (
                "circuit3_block",
                0,
                [1, 2, 3, 4, 5, 6, 7, 8, 9],
                5,
                None,
                2,
                {"k": 2},
                "circuit4_MPS",
            ),
        ],
    )
    @pytest.mark.jax
    def test_jax_jit(  # pylint: disable=too-many-arguments
        self,
        block,
        n_params_block,
        wires,
        n_block_wires,
        template_weights,
        offset,
        kwargs,
        expected_circuit,
    ):
        import jax

        dev = qp.device("flagquantum.qubit", wires=wires)
        block = getattr(self, block)
        expected_circuit = getattr(self, expected_circuit)

        @qp.qnode(dev)
        def circuit():
            qp.MPS(
                wires,
                n_block_wires,
                block,
                n_params_block,
                template_weights,
                offset=offset,
                **kwargs,
            )
            return qp.expval(qp.PauliZ(wires=wires[-1]))

        jit_circuit = jax.jit(circuit)

        assert qp.math.isclose(circuit(), jit_circuit())
