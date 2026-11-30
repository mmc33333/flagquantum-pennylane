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
Unit tests for the aqft template.
"""


import numpy as np
import pytest


import pennylane as qp


class TestAQFT:
    """Tests for the aqft operations"""


    @pytest.mark.parametrize("order,n_qubits", [(o, w) for w in range(2, 7) for o in range(w)])
    def test_AQFT_adjoint_identity(self, order, n_qubits, tol):
        """Test if after using the qp.adjoint transform the resulting operation is
        the inverse of AQFT."""

        dev = qp.device("flagquantum.qubit", wires=n_qubits)

        @qp.qnode(dev)
        def circ(n_qubits, order):
            qp.adjoint(qp.AQFT)(order=order, wires=range(n_qubits))
            qp.AQFT(order=order, wires=range(n_qubits))
            return qp.state()

        state = circ(n_qubits, order)
        assert np.allclose(state, np.eye(1, 2**n_qubits), atol=tol)


    @pytest.mark.jax
    def test_jax_jit(self):
        import jax

        wires = 3
        dev = qp.device("flagquantum.qubit", wires=wires)

        @qp.qnode(dev)
        def circuit():
            qp.X(0)
            qp.Hadamard(1)
            qp.AQFT(order=1, wires=range(wires))
            return qp.state()

        jit_circuit = jax.jit(circuit)

        res = circuit()
        res2 = jit_circuit()
        assert qp.math.allclose(res, res2)
