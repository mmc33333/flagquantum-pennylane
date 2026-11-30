# Copyright 2022 Xanadu Quantum Technologies Inc.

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
Unit tests for the Hilbert-Schmidt templates.
"""


import numpy as np
import pytest


import pennylane as qp


class TestHilbertSchmidt:
    """Tests for the Hilbert-Schmidt template."""


    @pytest.mark.parametrize(
        ("V", "U"),
        [
            (qp.RZ(0, wires=1), qp.Hadamard(0)),
            ((qp.RZ(0, wires=1),), (qp.Hadamard(0),)),
            (qp.RZ(0, wires=1), (qp.Hadamard(0))),
            ((qp.RZ(0, wires=1),), qp.Hadamard(0)),
        ],
    )
    def test_HilbertSchmidt(self, V, U):
        """Test the HilbertSchmidt template with multiple operations format."""

        @qp.qnode(device=qp.device("flagquantum.qubit", wires=2))
        def hilbert_test(V, U):
            qp.HilbertSchmidt(V, U)
            return qp.probs()

        def cost_hst(V, U):
            return 1 - hilbert_test(V, U)[0]

        res = cost_hst(V, U)
        expected = 1.0
        assert np.isclose(res, expected)


    @pytest.mark.parametrize("param", [0.1, -np.pi / 2])
    def test_maximal_cost(self, param):
        """Test that the result is 0 when when the Hilbert-Schmidt inner product is vanishing."""

        U = [qp.Hadamard(wires=0)]
        V = [qp.Identity(wires=1), qp.GlobalPhase(param)]

        @qp.qnode(qp.device("flagquantum.qubit", wires=2))
        def hilbert_test(V, U):
            qp.HilbertSchmidt(V, U)
            return qp.probs()

        result = hilbert_test(V, U)[0]
        # This is expected to be 0, since Tr(V†U) = 0
        assert qp.math.allclose(result, 0)


    @pytest.mark.parametrize("param", [0.1, -np.pi / 2])
    def test_minimal_cost(self, param):
        """Test that the result is 1 when the Hilbert-Schmidt inner product is maximal."""

        U = [qp.Hadamard(0)]
        V = [qp.Hadamard(wires=1), qp.GlobalPhase(param)]

        @qp.qnode(qp.device("flagquantum.qubit", wires=2))
        def hilbert_test(V, U):
            qp.HilbertSchmidt(V, U)
            return qp.probs()

        result = hilbert_test(V, U)[0]
        # This is expected to be 1, since U and V are the same up to a global phase
        assert qp.math.allclose(result, 1)


    @pytest.mark.parametrize("param", [0.1, -np.pi / 2, 0.5])
    def test_intermediate_cost_1_qubits(self, param):
        """Test that Hilbert-Schmidt test provides the correct cost for a 1 qubit unitary."""

        U = [qp.Hadamard(0)]
        V = qp.RZ(param, wires=1)

        @qp.qnode(qp.device("flagquantum.qubit", wires=2))
        def hilbert_test(V, U):
            qp.HilbertSchmidt(V, U)
            return qp.probs()

        result = hilbert_test(V, U)[0]

        # We compare the result with 1/d^2 * | Tr(V†U) |^2
        # (see Section 4.1 of https://arxiv.org/pdf/1807.00800 for more details)
        d = 2
        u_matrix = qp.matrix(U[0])
        v_matrix = qp.matrix(V).reshape(d, d)

        trace = np.trace(np.conj(v_matrix).T @ u_matrix)
        expected = (1 / d**2) * abs(trace) ** 2

        assert qp.math.allclose(result, expected)


    @pytest.mark.parametrize("param", [0.1, -np.pi / 2, 0.5])
    def test_intermediate_cost_2_qubits(self, param):
        """Test that Hilbert-Schmidt test provides the correct cost for a 2 qubit unitary."""

        U = [
            qp.SWAP(wires=[0, 1]),
            qp.Hadamard(wires=0) @ qp.RY(0.1, wires=1),
            qp.CNOT(wires=[0, 1]),
        ]

        V = [
            qp.RZ(param, wires=2) @ qp.CNOT(wires=[2, 3]),
            qp.CNOT(wires=[2, 3]),
            qp.RY(param, wires=3) @ qp.Z(3),
            qp.RX(param, wires=2),
        ]

        @qp.qnode(qp.device("flagquantum.qubit", wires=4))
        def hilbert_test(V, U):
            qp.HilbertSchmidt(V, U)
            return qp.probs()

        result = hilbert_test(V, U)[0]

        u_tape = qp.tape.QuantumScript(U)
        v_tape = qp.tape.QuantumScript(V)

        # We compare the result with 1/d^2 * | Tr(V†U) |^2
        # (see Section 4.1 of https://arxiv.org/pdf/1807.00800 for more details)
        d = 4
        u_matrix = qp.matrix(u_tape, wire_order=[0, 1])
        v_matrix = qp.matrix(v_tape, wire_order=[2, 3]).reshape(d, d)

        trace = np.trace(np.conj(v_matrix).T @ u_matrix)
        expected = (1 / d**2) * abs(trace) ** 2
        assert qp.math.allclose(result, expected)


    @pytest.mark.parametrize("param", [0.1, -np.pi / 2, 0.5])
    def test_intermediate_cost_3_qubits(self, param):
        """Test that Hilbert-Schmidt test provides the correct cost for a 3 qubit unitary."""

        U = [qp.RY(0.1, wires=0), qp.CNOT(wires=[0, 1]), qp.CNOT(wires=[1, 2])]
        V = [qp.RY(param, wires=3), qp.CNOT(wires=[3, 4]), qp.Hadamard(wires=5)]

        @qp.qnode(qp.device("flagquantum.qubit", wires=6))
        def hilbert_test(V, U):
            qp.HilbertSchmidt(V, U)
            return qp.probs()

        result = hilbert_test(V, U)[0]

        u_tape = qp.tape.QuantumScript(U)
        v_tape = qp.tape.QuantumScript(V)

        # We compare the result with 1/d^2 * | Tr(V†U) |^2
        # (see Section 4.1 of https://arxiv.org/pdf/1807.00800 for more details)
        d = 8
        u_matrix = qp.matrix(u_tape, wire_order=[0, 1, 2])
        v_matrix = qp.matrix(v_tape, wire_order=[3, 4, 5]).reshape(d, d)

        trace = np.trace(np.conj(v_matrix).T @ u_matrix)
        expected = (1 / d**2) * abs(trace) ** 2
        assert qp.math.allclose(result, expected)


    @pytest.mark.jax
    def test_jax_jit(self):
        import jax

        U = qp.Hadamard(0)

        @qp.qnode(device=qp.device("flagquantum.qubit", wires=2))
        def circuit(params):
            qp.HilbertSchmidt(V=qp.RZ(params[0], wires=1), U=U)
            return qp.probs()

        jit_circuit = jax.jit(circuit)
        assert qp.math.allclose(circuit(np.array([np.pi / 2])), jit_circuit(np.array([np.pi / 2])))


class TestLocalHilbertSchmidt:
    """Tests for the Local Hilbert-Schmidt template."""


    @pytest.mark.parametrize(
        "U", [[qp.CZ(wires=(0, 1))], (qp.CZ(wires=(0, 1)),), qp.CZ(wires=(0, 1))]
    )
    def test_LocalHilbertSchmidt(self, U):
        """Test the LocalHilbertSchmidt template with multiple operations format."""

        def V_function(params):
            return [
                qp.RZ(params[0], wires=2),
                qp.RZ(params[1], wires=3),
                qp.CNOT(wires=[2, 3]),
                qp.RZ(params[2], wires=3),
                qp.CNOT(wires=[2, 3]),
            ]

        @qp.qnode(device=qp.device("flagquantum.qubit", wires=4))
        def local_hilbert_test(V, U):
            qp.LocalHilbertSchmidt(V, U)
            return qp.probs()

        def cost_lhst(V, U):
            return 1 - local_hilbert_test(V, U)[0]

        v_params = [3 * np.pi / 2, 3 * np.pi / 2, np.pi / 2]
        V = V_function(v_params)
        res = cost_lhst(V, U)
        expected = 0.5
        assert np.isclose(res, expected)


    @pytest.mark.parametrize("param", [0.1, -np.pi / 2])
    def test_maximal_cost(self, param):
        """Test that the result is 0 when when the Hilbert-Schmidt inner product is vanishing."""

        U = [qp.Hadamard(wires=0)]
        V = [qp.Identity(wires=1), qp.GlobalPhase(param)]

        @qp.qnode(qp.device("flagquantum.qubit", wires=2))
        def hilbert_test(V, U):
            qp.LocalHilbertSchmidt(V, U)
            return qp.probs()

        result = hilbert_test(V, U)[0]
        # This is expected to be 0, since Tr(V†U) = 0
        assert qp.math.allclose(result, 0)


    @pytest.mark.parametrize("param", [0.1, -np.pi / 2])
    def test_minimal_cost(self, param):
        """Test that the result is 1 when the Hilbert-Schmidt inner product is maximal."""

        U = [qp.Hadamard(0)]
        V = [qp.Hadamard(wires=1), qp.GlobalPhase(param)]

        @qp.qnode(qp.device("flagquantum.qubit", wires=2))
        def hilbert_test(V, U):
            qp.LocalHilbertSchmidt(V, U)
            return qp.probs()

        result = hilbert_test(V, U)[0]
        # This is expected to be 1, since U and V are the same up to a global phase
        assert qp.math.allclose(result, 1)


    def test_qnode_integration(self):
        """Test that the local hilbert schmidt template can be used inside a qnode."""

        U = [qp.CZ(wires=(0, 1))]

        def V_function(params):
            return [
                qp.RZ(params[0], wires=2),
                qp.RZ(params[1], wires=3),
                qp.CNOT(wires=[2, 3]),
                qp.RZ(params[2], wires=3),
                qp.CNOT(wires=[2, 3]),
            ]

        dev = qp.device("flagquantum.qubit", wires=4)

        @qp.qnode(dev)
        def local_hilbert_test(V, U):
            qp.LocalHilbertSchmidt(V, U)
            return qp.probs()

        def cost_lhst(V, U):
            return 1 - local_hilbert_test(V, U)[0]

        v_params = [3 * qp.numpy.pi / 2, 3 * qp.numpy.pi / 2, qp.numpy.pi / 2]
        V = V_function(v_params)
        res = cost_lhst(V, U)

        # The exact analytic expression to be compared against is given by eq. (25) of https://arxiv.org/pdf/1807.00800 with j=1.
        # Unfortunately, we don't have an immediate way to compute such an expression in PennyLane. However, since the
        # local Hilbert-Schmidt test is very similar to the Hilbert-Schmidt test, we compare the latter with the
        # analytic expression and use that as a proxy for correctness.

        assert qp.math.allclose(res, 0.5)


    @pytest.mark.jax
    def test_jit(self):
        import jax

        U = qp.CZ(wires=(0, 1))

        def V_function(params):
            return [
                qp.RZ(params[0], wires=2),
                qp.RZ(params[1], wires=3),
                qp.CNOT(wires=[2, 3]),
                qp.RZ(params[2], wires=3),
                qp.CNOT(wires=[2, 3]),
            ]

        dev = qp.device("flagquantum.qubit", wires=4)

        @qp.qnode(dev)
        def circuit(v_params):
            qp.LocalHilbertSchmidt(V=V_function(v_params), U=U)
            return qp.probs()

        jit_circuit = jax.jit(circuit)

        params = np.array([3 * np.pi / 2, 3 * np.pi / 2, np.pi / 2])
        assert qp.math.allclose(circuit(params), jit_circuit(params))
