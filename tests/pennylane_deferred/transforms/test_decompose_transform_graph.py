# Copyright 2025 Xanadu Quantum Technologies Inc.

# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at

#     http://www.apache.org/licenses/LICENSE-2.0

# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Tests the ``decompose`` transform with the new experimental graph-based decomposition system."""


import pytest


import pennylane as qp


@pytest.mark.catalyst
@pytest.mark.capture
@pytest.mark.parametrize("use_name", [False, True])
def test_compiled_decompose_exclusions(use_name):
    """Compiled exclusions are local to a pass."""
    pytest.importorskip("catalyst")
    registered_rules = list(qp.list_decomps(qp.CRX))
    rule = qp.list_decomps(qp.CRX)["_crx_to_h_crz"]
    gate_set = {qp.RX, qp.CZ, qp.H, qp.CRZ}

    @qp.qnode(qp.device("null.qubit", wires=2))
    def circuit():
        qp.CRX(0.5, wires=[0, 1])
        return qp.probs()

    excluded_circuit = qp.qjit(
        qp.decompose(
            circuit,
            gate_set=gate_set,
            exclude_decomps={qp.CRX: [rule.name if use_name else rule]},
        ),
        capture=True,
        target="mlir",
    )
    assert qp.analyze(excluded_circuit, level="user")().resources.quantum_operations == {
        "RX": 2,
        "CZ": 2,
    }

    unrestricted_circuit = qp.qjit(
        qp.decompose(circuit, gate_set=gate_set), capture=True, target="mlir"
    )
    assert qp.analyze(unrestricted_circuit, level="user")().resources.quantum_operations == {
        "Hadamard": 2,
        "CRZ": 1,
    }

    assert list(qp.list_decomps(qp.CRX)) == registered_rules
