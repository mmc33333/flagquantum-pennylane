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
Unit tests for functions needed for computing the Hamiltonian.
"""


import pytest


import pennylane as qp


from pennylane import numpy as pnp
from pennylane import qchem


def test_gradient_expvalH():
    r"""Test that the gradient of expval(H) computed with ``qp.grad`` is equal to the value
    obtained with the finite difference method."""
    symbols = ["H", "H"]
    geometry = (
        pnp.array([[0.0, 0.0, -0.3674625962], [0.0, 0.0, 0.3674625962]], requires_grad=False)
        / 0.529177210903
    )
    alpha = pnp.array(
        [[3.42525091, 0.62391373, 0.1688554], [3.42525091, 0.62391373, 0.1688554]],
        requires_grad=True,
    )

    mol = qchem.Molecule(symbols, geometry, alpha=alpha)
    args = [alpha]
    dev = qp.device("flagquantum.qubit", wires=4)

    def energy(mol):
        @qp.qnode(dev)
        def circuit(*args):
            qp.PauliX(0)
            qp.PauliX(1)
            qp.DoubleExcitation(0.22350048111151138, wires=[0, 1, 2, 3])
            h_qubit = qchem.diff_hamiltonian(mol)(*args)
            return qp.expval(h_qubit)

        return circuit

    grad_qp = qp.grad(energy(mol), argnums=0)(*args)

    alpha_1 = pnp.array(
        [[3.42515091, 0.62391373, 0.1688554], [3.42525091, 0.62391373, 0.1688554]],
        requires_grad=False,
    )  # alpha[0][0] -= 0.0001

    alpha_2 = pnp.array(
        [[3.42535091, 0.62391373, 0.1688554], [3.42525091, 0.62391373, 0.1688554]],
        requires_grad=False,
    )  # alpha[0][0] += 0.0001

    e_1 = energy(mol)(*[alpha_1])
    e_2 = energy(mol)(*[alpha_2])

    grad_finitediff = (e_2 - e_1) / 0.0002

    assert pnp.allclose(grad_qp[0][0], grad_finitediff)


@pytest.mark.jax
class TestJax:  # pylint: disable=too-few-public-methods
    def test_gradient_jax_array(self):
        r"""Test that the gradient of expval(H) computed with ``jax.grad`` is equal to the value
        obtained with the finite difference method when using ``argnum`` and jax."""
        import jax

        symbols = ["H", "H"]
        geometry = (
            qp.math.array([[0.0, 0.0, -0.3674625962], [0.0, 0.0, 0.3674625962]], like="jax")
            / 0.529177210903
        )
        alpha = qp.math.array(
            [[3.42525091, 0.62391373, 0.1688554], [3.42525091, 0.62391373, 0.1688554]],
            like="jax",
        )
        mol = qchem.Molecule(symbols, geometry, alpha=alpha)
        args = [geometry, mol.coeff, mol.alpha]
        dev = qp.device("flagquantum.qubit", wires=4)

        def energy():
            @qp.qnode(dev, interface="jax")
            def circuit(*args):
                qp.PauliX(0)
                qp.PauliX(1)
                qp.DoubleExcitation(0.22350048111151138, wires=[0, 1, 2, 3])
                mol = qp.qchem.Molecule(symbols, geometry, alpha=args[2], coeff=args[1])
                h_qubit = qchem.diff_hamiltonian(mol)(*args)
                return qp.expval(h_qubit)

            return circuit

        grad_jax = jax.grad(energy(), argnums=2)(*args)

        # Finite Differences
        alpha_1 = qp.math.array(
            [[3.42515091, 0.62391373, 0.1688554], [3.42525091, 0.62391373, 0.1688554]],
            like="jax",
        )  # alpha[0][0] -= 0.0001

        alpha_2 = qp.math.array(
            [[3.42535091, 0.62391373, 0.1688554], [3.42525091, 0.62391373, 0.1688554]],
            like="jax",
        )  # alpha[0][0] += 0.0001

        args_1 = [geometry, mol.coeff, alpha_1]
        args_2 = [geometry, mol.coeff, alpha_2]
        e_1 = energy()(*args_1)
        e_2 = energy()(*args_2)

        grad_finitediff = (e_2 - e_1) / 0.0002

        assert qp.math.allclose(grad_jax[0][0], grad_finitediff, rtol=1e-02)
