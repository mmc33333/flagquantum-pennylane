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
Unit tests for functions needed for computing the dipole.
"""


import pytest


import pennylane as qp


from pennylane import numpy as np
from pennylane import qchem


@pytest.mark.parametrize(
    ("symbols", "geometry", "charge", "d_ref"),
    [
        (
            ["H", "H", "H"],
            np.array(
                [[0.028, 0.054, 0.0], [0.986, 1.610, 0.0], [1.855, 0.002, 0.0]], requires_grad=False
            ),
            1,
            [0.95655073, 0.55522528, 0.0],  # x, y, z components of the dipole moment from PL-QChem
        ),
    ],
)
def test_expvalD(symbols, geometry, charge, d_ref):
    r"""Test that expval(D) is correct."""
    mol = qchem.Molecule(symbols, geometry, charge=charge)
    args = []
    dev = qp.device("flagquantum.qubit", wires=6)

    def dipole(mol, idx):
        @qp.qnode(dev)
        def circuit(*args):
            qp.PauliX(0)
            qp.PauliX(1)
            qp.DoubleExcitation(0.0, wires=[0, 1, 2, 3])
            qp.DoubleExcitation(0.0, wires=[0, 1, 4, 5])
            d_qubit = qchem.dipole_moment(mol)(*args)[idx]
            return qp.expval(d_qubit)

        return circuit

    for i in range(3):  # loop on x, y, z components
        d = dipole(mol, i)(*args)
        assert np.allclose(d, d_ref[i])


def test_gradient_expvalD():
    r"""Test that the gradient of expval(D) computed with ``qp.grad`` is equal to the value
    obtained with the finite difference method."""
    symbols = ["H", "H", "H"]
    geometry = np.array([[0.0, 0.0, 0.0], [1.0, 1.7, 0.0], [2.0, 0.0, 0.0]], requires_grad=False)
    alpha = np.array(
        [
            [3.42525091, 0.62391373, 0.1688554],
            [3.42525091, 0.62391373, 0.1688554],
            [3.42525091, 0.62391373, 0.1688554],
        ],
        requires_grad=True,
    )

    mol = qchem.Molecule(symbols, geometry, charge=1, alpha=alpha)
    args = [mol.alpha]
    dev = qp.device("flagquantum.qubit", wires=6)

    def dipole(mol):
        @qp.qnode(dev)
        def circuit(*args):
            qp.PauliX(0)
            qp.PauliX(1)
            qp.DoubleExcitation(0.0, wires=[0, 1, 2, 3])
            qp.DoubleExcitation(0.0, wires=[0, 1, 4, 5])
            d_qubit = qchem.dipole_moment(mol)(*args)
            return qp.expval(d_qubit[0])

        return circuit

    grad_qp = qp.grad(dipole(mol))(*args)

    alpha_1 = np.array(
        [
            [3.42515091, 0.62391373, 0.1688554],
            [3.42525091, 0.62391373, 0.1688554],
            [3.42525091, 0.62391373, 0.1688554],
        ],
        requires_grad=False,
    )  # alpha[0][0] -= 0.0001

    alpha_2 = np.array(
        [
            [3.42535091, 0.62391373, 0.1688554],
            [3.42525091, 0.62391373, 0.1688554],
            [3.42525091, 0.62391373, 0.1688554],
        ],
        requires_grad=False,
    )  # alpha[0][0] += 0.0001

    d_1 = dipole(mol)(*[alpha_1])
    d_2 = dipole(mol)(*[alpha_2])

    grad_finitediff = (d_2 - d_1) / 0.0002

    assert np.allclose(grad_qp[0][0], grad_finitediff)
