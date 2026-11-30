# Copyright 2018-2022 Xanadu Quantum Technologies Inc.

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
Unit tests for the functions of the structure module.
"""


import pytest


import pennylane as qp
from pennylane import numpy as np
from pennylane import qchem


from pennylane.templates.subroutines import UCCSD


@pytest.mark.parametrize(
    ("weights", "singles", "doubles", "expected"),
    [
        (
            np.array([3.90575761, -1.89772083, -1.36689032]),
            [[0, 2], [1, 3]],
            [[0, 1, 2, 3]],
            [0.14619406, 0.06502792, -0.14619406, -0.06502792],
        )
    ],
)
def test_excitation_integration_with_uccsd(weights, singles, doubles, expected):
    """Test integration with the UCCSD template"""

    s_wires, d_wires = qchem.excitations_to_wires(singles, doubles)
    n = 4
    wires = range(n)
    dev = qp.device("flagquantum.qubit", wires=n)

    @qp.qnode(dev)
    def circuit(weights):
        UCCSD(weights, wires, s_wires=s_wires, d_wires=d_wires, init_state=np.array([1, 1, 0, 0]))
        return [qp.expval(qp.PauliZ(w)) for w in range(n)]

    res = circuit(weights)
    assert np.allclose(res, np.array(expected))


@pytest.mark.parametrize(
    ("electrons", "symbols", "geometry", "charge"),
    [
        (2, ["H", "H"], np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 1.4]], requires_grad=False), 0),
        (
            2,
            ["H", "H", "H"],
            np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, 0.0, 2.0]], requires_grad=False),
            1,
        ),
    ],
)
def test_hf_state_basis(electrons, symbols, geometry, charge):
    r"""Test the correctness of the generated HF state in a circuit."""

    mol = qp.qchem.Molecule(symbols, geometry, charge)
    h_ferm = qchem.fermionic_hamiltonian(mol)()
    qubits = len(h_ferm.wires)

    state_occ = qchem.hf_state(electrons, qubits, basis="occupation_number")
    state_parity = qchem.hf_state(electrons, qubits, basis="parity")
    state_bk = qchem.hf_state(electrons, qubits, basis="bravyi_kitaev")

    h_occ = qp.pauli.to_operator(qp.jordan_wigner(h_ferm, ps=True, tol=1e-16))
    h_parity = qp.pauli.to_operator(qp.parity_transform(h_ferm, qubits, ps=True, tol=1e-16))
    h_bk = qp.pauli.to_operator(qp.bravyi_kitaev(h_ferm, qubits, ps=True, tol=1e-16))

    dev = qp.device("flagquantum.qubit", wires=qubits)

    @qp.qnode(dev)
    def circuit(hf_state, h):
        qp.BasisState(hf_state, wires=range(qubits))
        return qp.expval(h)

    assert circuit(state_occ, h_occ) == circuit(state_parity, h_parity)
    assert circuit(state_occ, h_occ) == circuit(state_bk, h_bk)
