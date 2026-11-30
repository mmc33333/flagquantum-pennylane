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
Unit tests for the qft template.
"""


import numpy as np
import pytest


import pennylane as qp


class TestQFT:
    """Tests for the qft operations"""


    @pytest.mark.parametrize("n_qubits", range(2, 6))
    def test_QFT_decomposition(self, n_qubits):
        """Test if the QFT operation is correctly decomposed"""
        op = qp.QFT(wires=range(n_qubits))
        decomp = op.decomposition()

        dev = qp.device("flagquantum.qubit", wires=n_qubits)

        out_states = []
        for state in np.eye(2**n_qubits):
            ops = [qp.StatePrep(state, wires=range(n_qubits))] + decomp
            qs = qp.tape.QuantumScript(ops, [qp.state()])
            out_states.append(dev.execute(qs))

        reconstructed_unitary = np.array(out_states).T
        expected_unitary = qp.QFT(wires=range(n_qubits)).matrix()

        assert np.allclose(reconstructed_unitary, expected_unitary)


    @pytest.mark.parametrize("n_qubits", range(2, 10))
    def test_QFT_adjoint_identity(self, n_qubits, tol):
        """Test if using the qp.adjoint transform the resulting operation is
        the inverse of QFT."""

        dev = qp.device("flagquantum.qubit", wires=n_qubits)

        @qp.qnode(dev)
        def circ(n_qubits):
            qp.adjoint(qp.QFT)(wires=range(n_qubits))
            qp.QFT(wires=range(n_qubits))
            return qp.state()

        assert np.allclose(1, circ(n_qubits)[0], tol)

        for i in range(1, n_qubits):
            assert np.allclose(0, circ(n_qubits)[i], tol)


    @pytest.mark.jax
    def test_jit(self):
        import jax
        import jax.numpy as jnp

        wires = 3

        dev = qp.device("flagquantum.qubit", wires=wires)

        @qp.qnode(dev)
        def circuit_qft(basis_state):
            qp.BasisState(basis_state, wires=range(wires))
            qp.QFT(wires=range(wires))
            return qp.state()

        jit_qft = jax.jit(circuit_qft)

        res = circuit_qft(jnp.array([1.0, 0.0, 0.0]))
        res2 = jit_qft(jnp.array([1.0, 0.0, 0.0]))

        assert qp.math.allclose(res, res2)
