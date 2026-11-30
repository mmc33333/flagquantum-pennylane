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


import numpy as np
import pytest


import pennylane as qp


def circuit_template(unitary_matrix, check=False):
    qp.BasisState(qp.math.array([1, 1, 0]), wires=[0, 1, 2])
    qp.BasisRotation(
        wires=range(3),
        unitary_matrix=unitary_matrix,
        check=check,
    )
    return qp.expval(qp.PauliZ(0) @ qp.PauliZ(1))


class TestInterfaces:
    """Test that the template is compatible with all interfaces, including the computation
    of gradients."""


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
    @pytest.mark.parametrize("device_name", ("lightning.qubit", "null.qubit"))
    @pytest.mark.catalyst
    def test_qjit(self, unitary, device_name, tol):
        """Test with qjit interface."""
        catalyst = pytest.importorskip("catalyst")

        unitary_matrix = qp.math.array(unitary, like="jax")

        dev = qp.device(device_name, wires=3)

        circuit = qp.QNode(circuit_template, dev)

        # We compute these results with `null.qubit` even though we won't compare them. This
        # is to test error-free "execution".
        res = catalyst.qjit(circuit)(unitary_matrix)
        res2 = circuit(unitary_matrix)
        res3 = circuit(qp.math.toarray(unitary_matrix))

        if device_name == "lightning.qubit":
            assert qp.math.allclose(res, res2, atol=tol, rtol=0)
            assert qp.math.allclose(res, res3, atol=tol, rtol=0)

        gate_set = {"BasisState", "PhaseShift", "SingleExcitation"}
        # pylint: disable-next=protected-access
        circuit_dec = qp.transforms._tape_decompose(circuit, gate_set=gate_set)
        specs = qp.specs(catalyst.qjit(circuit_dec, capture=False), level="device")(unitary_matrix)
        assert all(res in gate_set for res in specs.resources.quantum_operations)
