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
"""
Unit tests for Operators inheriting from ControlledOp.
"""


import numpy as np
import pytest


import pennylane as qp


@pytest.mark.catalyst
@pytest.mark.parametrize(
    ("op_type", "rule_name"),
    [
        (qp.CNOT, "_cnot_lattice_surgery_ppm"),
        (qp.CY, "_cy_lattice_surgery_ppm"),
        (qp.CZ, "_cz_lattice_surgery_ppm"),
    ],
)
def test_ppm_decomposition(op_type, rule_name, seed):
    """Tests that the PPM decomposition of Hadamard is correct."""
    rule = qp.list_decomps(op_type)[rule_name]
    rng = np.random.default_rng(seed)
    init_state = rng.random(4) + 1j * rng.random(4)
    init_state /= np.linalg.norm(init_state)

    @qp.qjit(capture=True)
    @qp.qnode(qp.device("lightning.qubit", wires=[0, 1, 2]))
    def circuit():
        qp.StatePrep(init_state, [0, 1])
        rule([0, 1])
        op_type([0, 1])
        return qp.state()

    init_state_full = np.kron(init_state, np.array([1, 0], dtype=complex))
    assert np.allclose(init_state_full, circuit())
