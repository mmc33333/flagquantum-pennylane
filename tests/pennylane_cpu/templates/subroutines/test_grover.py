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
Tests for the Grover Diffusion Operator template
"""


import functools
import itertools


import numpy as np
import pytest


import pennylane as qp


def test_grover_diffusion_matrix_results():
    """Test that the matrix gives the same result as when running the example in the documentation
    `here <https://pennylane.readthedocs.io/en/stable/code/api/pennylane.templates.subroutines.GroverOperator.html>`_
    """
    n_wires = 3
    wires = list(range(n_wires))

    def oracle():
        qp.Hadamard(wires[-1])
        qp.Toffoli(wires=wires)
        qp.Hadamard(wires[-1])

    dev = qp.device("flagquantum.qubit", wires=wires)

    @qp.qnode(dev)
    def GroverSearch(num_iterations=1):
        for wire in wires:
            qp.Hadamard(wire)

        for _ in range(num_iterations):
            oracle()
            qp.GroverOperator(wires=wires)
        return qp.probs(wires)

    # Get probabilities from example
    probs_example = GroverSearch(num_iterations=1)

    # Grover diffusion matrix
    G_matrix = qp.GroverOperator(wires=wires).matrix()

    oracle_matrix = np.identity(2**n_wires)
    oracle_matrix[-1, -1] = -1

    # s1 = H|0>, Hadamard on a single qubit in the ground state
    s1 = np.array([1, 1]) / np.sqrt(2)

    # uniform superposition state
    s = functools.reduce(np.kron, list(itertools.repeat(s1, n_wires)))

    amplitudes = G_matrix @ oracle_matrix @ s
    # Check that the probabilities are the same
    probs_matrix = amplitudes**2

    assert np.allclose(probs_example, probs_matrix)


@pytest.mark.parametrize("n_wires", [6, 13])
def test_findstate(n_wires):
    """Asserts can find state marked by oracle, with operation full matrix and decomposition."""
    wires = list(range(n_wires))

    dev = qp.device("flagquantum.qubit", wires=wires)

    @qp.qnode(dev)
    def circ():
        for wire in wires:
            qp.Hadamard(wire)

        for _ in range(2):
            qp.Hadamard(wires[0])
            qp.MultiControlledX(wires=wires[1:] + wires[0:1])
            qp.Hadamard(wires[0])
            qp.GroverOperator(wires=wires)

        return qp.probs(wires=wires)

    probs = circ()

    assert np.argmax(probs) == len(probs) - 1


@pytest.mark.jax
def test_jax_jit():
    import jax

    n_wires = 3
    wires = list(range(n_wires))

    def oracle():
        qp.Hadamard(wires[-1])
        qp.Toffoli(wires=wires)
        qp.Hadamard(wires[-1])

    dev = qp.device("flagquantum.qubit", wires=wires)

    @qp.qnode(dev)
    def circuit():
        for wire in wires:
            qp.Hadamard(wire)

        oracle()
        qp.GroverOperator(wires=wires)

        oracle()
        qp.GroverOperator(wires=wires)

        return qp.probs(wires)

    jit_circuit = jax.jit(circuit)

    assert qp.math.allclose(circuit(), jit_circuit())
