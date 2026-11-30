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
"""Tests for Ross-Selinger decomposition's implementation."""


import math


import pytest


import pennylane as qp


from pennylane.ops.op_math.decompositions.ross_selinger import (
    _domain_correction,
    _jit_rs_decomposition,
    rs_decomposition,
)


@pytest.mark.catalyst
@pytest.mark.jax
@pytest.mark.parametrize(
    ("op", "epsilon", "wires"),
    [
        (qp.RZ(math.pi / 42, wires=[1]), 1e-4, 2),
        (qp.RZ(5 * math.pi / 4, wires=[1]), 1e-2, 2),
        (qp.RZ(math.pi / 3, wires=[1]), 1e-3, 2),
        (qp.RZ(-math.pi / 3, wires=[1]), 1e-3, 2),
        (qp.PhaseShift(-math.pi / 6, wires=[0]), 1e-3, 1),
        (qp.RZ(-math.pi / 8, wires=[2]), 1e-2, 3),
        (qp.RZ(9 * math.pi / 4, wires=[0]), 1e-3, 1),
        (qp.RZ(4.434079721283546, wires=[3]), 1e-3, 4),
    ],
)
@pytest.mark.filterwarnings("ignore::pennylane.exceptions.PennyLaneDeprecationWarning")
def test_ross_selinger_qjit(op, epsilon, wires):
    """Test Ross-Selinger decomposition method with specified max-depth"""
    pytest.importorskip("catalyst")
    dev = qp.device("lightning.qubit", wires=wires)

    @qp.qjit(static_argnums=0, capture=False)
    @qp.qnode(dev)
    def circuit(is_qjit):
        rs_decomposition(op, epsilon=epsilon, is_qjit=is_qjit)
        return qp.state()

    qjit_result = circuit(True)
    non_qjit_result = circuit(False)
    assert qp.math.allclose(qjit_result, non_qjit_result)


@pytest.mark.catalyst
@pytest.mark.jax
@pytest.mark.parametrize(
    ("decomposition_info"),
    [
        # T, (SHT, HT, SHT, SHT, SHT, HT ) , I
        [1, [1, 0, 1, 1, 1, 0], 0],
        # _ ,  (SHT, HT, SHT, SHT, SHT, HT ), S, Y
        [0, [1, 0, 1, 1, 1, 0], 12],
        # _ , , H, Sd
        [0, [], 9],
    ],
)
@pytest.mark.filterwarnings("ignore::pennylane.exceptions.PennyLaneDeprecationWarning")
def test_jit_rs_decomposition(decomposition_info):
    """Test that the qjit rs decomposition is working."""
    catalyst = pytest.importorskip("catalyst")
    jax = pytest.importorskip("jax")
    jnp = jax.numpy

    # Create decomposition info using jnp
    has_leading_t = jnp.int32(decomposition_info[0])  # First element
    syllable_sequence = jnp.array(decomposition_info[1], dtype=jnp.int32)  # Second element
    clifford_op_idx = jnp.int32(decomposition_info[2])  # Third element

    decomposition_info = (has_leading_t, syllable_sequence, clifford_op_idx)

    # Get the operations from _jit_rs_decomposition
    @qp.qnode(qp.device("lightning.qubit", wires=1))
    def qjit_circuit():
        _jit_rs_decomposition(0, decomposition_info)
        return qp.state()

    @qp.qnode(qp.device("lightning.qubit", wires=1))
    def non_qjit_circuit():
        if int(decomposition_info[0].item()) == 1:
            qp.T(0)
        for i in decomposition_info[1]:
            if i == 0:
                qp.H(0)
                qp.T(0)
            elif i == 1:
                qp.S(0)
                qp.H(0)
                qp.T(0)
        if decomposition_info[2] == 12:
            qp.S(0)
            qp.Y(0)
        elif decomposition_info[2] == 9:
            qp.H(0)
            qp.adjoint(qp.S)(0)

        return qp.state()

    # Do not jit the reference circuit; it uses standard Python control flow
    non_qjit_result = non_qjit_circuit()

    for flatten_static_cond in [True, False]:
        with catalyst.utils.patching.Patcher(
            (catalyst, "compile_without_static_conditionals", flatten_static_cond)
        ):
            qjit_result = qp.qjit(qjit_circuit, capture=False)()
            assert qp.math.allclose(qjit_result, non_qjit_result)
