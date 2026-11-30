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
"""Unit tests for the Clifford+T transform."""


import math


import pytest


import pennylane as qp
from pennylane.transforms.decompositions.clifford_t_transform import (
    _CLIFFORD_T_GATES,
    _CachedCallable,
    _map_wires,
    _merge_param_gates,
    _one_qubit_decompose,
    _rot_decompose,
    _two_qubit_decompose,
    check_clifford_t,
    clifford_t_decomposition,
)


PI = math.pi


def circuit_1():
    """Circuit 1 with quantum chemistry gates"""
    qp.RZ(1.0, wires=[0])
    qp.PhaseShift(1.0, wires=[1])
    qp.SingleExcitation(2.0, wires=[1, 2])
    qp.PauliX(0)
    return qp.expval(qp.PauliZ(1))


def circuit_7():
    """Circuit 7 with RX, RY, and RZ"""
    qp.RX(PI / 3, wires=0)
    qp.RZ(PI / 5, wires=0)
    qp.RY(PI / 8, wires=0)
    return qp.expval(qp.PauliZ(0))


def circuit_8():
    """Circuit 8 with only RZ and CNOT"""
    qp.RZ(PI / 8, wires=0)
    qp.CNOT(wires=[0, 1])
    qp.RZ(PI / 2, wires=1)
    return qp.expval(qp.PauliZ(1))


def circuit_10():
    """Circuit 10 with two RZs with same parameter that are not merged"""
    qp.RZ(0.5, 0)
    qp.T(0)
    qp.RZ(0.5, 0)
    return qp.expval(qp.Z(0))


class TestCliffordCompile:
    """Unit tests for clifford compilation function."""


    @pytest.mark.catalyst
    @pytest.mark.jax
    @pytest.mark.parametrize("circuit", [circuit_7, circuit_8, circuit_10])
    def test_decomposition_with_rs_qjit(self, circuit):
        """Test decomposition for the Clifford transform with Ross-Selinger method with QJIT enabled."""

        pytest.importorskip("jax")
        pytest.importorskip("catalyst")

        dev = qp.device("lightning.qubit", wires=4)
        qnode_cir = qp.qnode(dev)(circuit)
        decomp_cir = clifford_t_decomposition(qnode_cir, method="gridsynth")
        qjit_cir = qp.qjit(decomp_cir, capture=False)

        res1, res2 = decomp_cir(), qjit_cir()
        assert qp.math.isclose(res1, res2, atol=1e-2)


    @pytest.mark.catalyst
    @pytest.mark.jax
    @pytest.mark.parametrize(
        "circuit",
        [
            circuit_1,
            circuit_10,
        ],
    )
    def test_decomposition_with_rs_qjit_repeated_decomp(self, circuit):
        """Test decomposition for multiple Clifford transforms with Ross-Selinger method with QJIT enabled with repeated parameters."""

        pytest.importorskip("jax")
        pytest.importorskip("catalyst")

        dev = qp.device("lightning.qubit", wires=4)
        qnode_cir = qp.qnode(dev)(circuit)
        decomp_cir = clifford_t_decomposition(qnode_cir, method="gridsynth")
        qjit_cir = qp.qjit(decomp_cir, capture=False)

        decomp_cir_copy = clifford_t_decomposition(qnode_cir, method="gridsynth")
        qjit_cir_copy = qp.qjit(decomp_cir_copy, capture=False)

        res1, res2 = qjit_cir(), qjit_cir_copy()
        assert qp.math.isclose(res1, res2, atol=1e-2)


class TestCatalyst:
    """Unit tests for catalyst integration."""


    @pytest.mark.catalyst
    def test_catalyst_integration(self):
        """Test that the catalyst integration is working correctly."""

        import catalyst

        @qp.qjit(capture=False)
        @qp.qnode(qp.device("lightning.qubit", wires=3))
        @qp.clifford_t_decomposition
        def circuit():
            qp.RX(math.pi, [0])
            qp.RX(2 * math.pi, [1])
            return (catalyst.measure(0), catalyst.measure(1))

        results = circuit()
        assert results[0] and not results[1]


    @pytest.mark.catalyst
    @pytest.mark.jax
    def test_decomposition_with_rs_qjit_dynamic_param(self):
        """Test clifford T decomposition with qjit and dynamic parameters."""

        pytest.importorskip("jax")
        pytest.importorskip("catalyst")

        def circuit(angle, qb):
            qp.H(qb)
            qp.CNOT([qb, qb + 1])
            qp.RX(angle * 0.37, qb)
            qp.RZ(angle * 0.27, qb + 1)
            qp.RY(angle * 0.73, qb)
            qp.CNOT([qb + 1, qb])
            qp.H(qb)
            return qp.expval(qp.Z(0) @ qp.Z(1))

        dev = qp.device("lightning.qubit", wires=2)
        decomposed_cir = qp.QNode(clifford_t_decomposition(circuit, method="gridsynth"), dev)
        qjit_cir = qp.qjit(decomposed_cir, capture=False)

        angle, qb = PI, 0
        default_res, qjit_res = decomposed_cir(angle, qb), qjit_cir(angle, qb)

        assert qp.math.allclose(default_res, qjit_res, atol=1e-2)


    @pytest.mark.catalyst
    def test_decomposition_with_sk_qjit_raise(self):
        """Test decomposition for the Clifford transform with Solovay-Kitaev method
        with QJIT enabled raises an error."""

        pytest.importorskip("jax")
        pytest.importorskip("catalyst")

        dev = qp.device("lightning.qubit", wires=4)
        qnode_cir = qp.qnode(dev)(circuit_7)
        decomp_cir = clifford_t_decomposition(qnode_cir, method="sk")
        with pytest.raises(RuntimeError, match=r"Solovay-Kitaev decomposition"):
            _ = qp.qjit(decomp_cir, capture=False)()
