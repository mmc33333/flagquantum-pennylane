# Copyright 2018-2026 Xanadu Quantum Technologies Inc.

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
Tests for the Incrementer template.
"""


import numpy as np
import pytest


from pennylane import Incrementer, ctrl, device, qnode
from pennylane.measurements import state
from pennylane.ops import CNOT, PauliX
from pennylane.templates import BasisEmbedding, TemporaryAND
from pennylane.templates.subroutines.arithmetic.incrementer import (
    _adjoint_incrementer_bit_flips,
    _decompose_mcxs,
)


from pennylane.transforms import _tape_decompose as decompose


_INCREMENT_CASES = [
    # without work wires
    ([0, 1, 2], [0, 0, 0], [0, 0, 1], []),
    ([0, 1, 2], [0, 0, 1], [0, 1, 0], []),
    ([0, 1, 2], [1, 1, 0], [1, 1, 1], []),
    ([0, 1, 2], [1, 0, 1], [1, 1, 0], []),
    ([0, 1, 2, 3], [1, 0, 1, 1], [1, 1, 0, 0], []),
    ([0, 1, 2, 3], [0, 0, 1, 1], [0, 1, 0, 0], []),
    # without work wires, carry propagating into the most significant bit (fallback path)
    ([0, 1, 2], [0, 1, 1], [1, 0, 0], []),  # 3 -> 4
    ([0, 1, 2], [1, 1, 1], [0, 0, 0], []),  # 7 -> 0
    ([0, 1, 2, 3], [0, 1, 1, 1], [1, 0, 0, 0], []),  # 7 -> 8
    # insufficient work wires, carry propagating into the most significant bit (fallback path)
    ([0, 1, 2, 3], [0, 1, 1, 1], [1, 0, 0, 0], [4]),  # 7 -> 8
    # with work wires
    ([0, 1, 2], [1, 1, 0], [1, 1, 1], [3, 4]),  # enough work wires for our rule
    ([0, 1, 2], [1, 0, 1], [1, 1, 0], [3, 4, 5]),  # more than enough work wires
    ([0, 1, 2, 3], [1, 0, 1, 1], [1, 1, 0, 0], [4, 5, 6, 7, 8]),  # more than enough work wires
    ([0, 1, 2, 3], [0, 0, 1, 1], [0, 1, 0, 0], [4, 5]),  # some work wires, but not enough
    # negative numbers
    ([0, 1, 2], [1, 0, 1], [1, 1, 0], []),  # -3 -> -2
    ([0, 1, 2], [1, 1, 0], [1, 1, 1], []),  # -2 -> -1
    ([0, 1, 2], [1, 1, 1], [0, 0, 0], [3, 4]),  # -1 -> 0
]


@pytest.mark.parametrize("wires, init_state, expected, work_wires", _INCREMENT_CASES)
def test_correct(wires, init_state, expected, work_wires):
    """Validates that the incrementer adds one."""
    dev = device("flagquantum.qubit", wires=wires + work_wires)

    @qnode(dev)
    def increment(wires, init_state, work_wires=None):
        BasisEmbedding(init_state, wires)
        Incrementer(wires, work_wires)
        return state()

    result = np.array(increment(wires, init_state, work_wires))

    expected = np.concatenate([np.array(expected), np.zeros(len(work_wires))])

    value = int(2 ** np.arange(len(expected)) @ expected[::-1])
    np.testing.assert_allclose(result[value], 1, atol=1e-12, rtol=0)
    result[value] -= 1
    assert np.allclose(result, 0)


@pytest.mark.parametrize("wires, init_state, forward_output, work_wires", _INCREMENT_CASES)
def test_adjoint_decomposition_correct(wires, init_state, forward_output, work_wires):
    """Validates that the ``Adjoint(Incrementer)`` decomposition subtracts one, mapping the
    forward output of each increment case back to its input."""
    dev = device("flagquantum.qubit", wires=wires + work_wires)
    base = Incrementer(wires, work_wires)

    @qnode(dev)
    def decrement():
        BasisEmbedding(forward_output, wires)
        _adjoint_incrementer_bit_flips(base)
        return state()

    result = np.array(decrement())

    init_state = np.concatenate([np.array(init_state), np.zeros(len(work_wires))])

    value = int(2 ** np.arange(len(init_state)) @ init_state[::-1])
    assert np.isclose(result[value], 1)
    result[value] -= 1
    assert np.allclose(result, 0)


@pytest.mark.parametrize(
    "init_state, expected, work_wires, control_wires, control_values",
    [
        (
            [0, 0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0, 0],
            [6, 7, 8, 9, 10, 11],
            [12],
            [0],
        ),
        (
            [0, 0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0, 1],
            [6, 7, 8, 9, 10, 11],
            [12],
            [1],
        ),
        (
            [0, 0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0, 0],
            [6, 7, 8, 9, 10, 11, 12],
            [13, 14],
            [0, 0],
        ),
        (
            [0, 0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0, 1],
            [6, 7, 8, 9, 10, 11, 12],
            [13, 14],
            [1, 1],
        ),
        (
            [0, 0, 0, 1, 0, 1],
            [0, 0, 0, 1, 0, 1],
            [6, 7, 8, 9, 10, 11, 12, 13],
            [14, 15, 16],
            [1, 1, 0],
        ),
        (
            [1, 1, 0, 1, 0, 1],
            [1, 1, 0, 1, 1, 0],
            [6, 7, 8, 9, 10, 11, 12, 13],
            [14, 15, 16],
            [1, 1, 1],
        ),
    ],
)
def test_controlled_enough_work_wires(
    init_state, expected, work_wires, control_wires, control_values
):
    """Test decomposition of controlled incrementer where sufficiently many work wires
    are provided."""
    wires = [0, 1, 2, 3, 4, 5]

    dev = device("flagquantum.qubit", wires=wires + work_wires + control_wires)
    gate_set = {TemporaryAND: 1, CNOT: 1, "Adjoint(TemporaryAND)": 1, PauliX: 1}

    @decompose(gate_set=gate_set, num_work_wires=0)
    @qnode(dev)
    def controlled_increment(wires, init_state, work_wires, control_wires, control_values):
        BasisEmbedding(init_state, wires)
        for control_wire, control_value in zip(control_wires, control_values, strict=True):
            if control_value:
                PauliX(control_wire)
        ctrl(Incrementer(wires, work_wires), control_wires)
        return state()

    result = np.array(
        controlled_increment(wires, init_state, work_wires, control_wires, control_values)
    )

    expected = np.concatenate(
        [np.array(expected), np.zeros(len(work_wires)), np.array(control_values)]
    )
    value = int(2 ** np.arange(len(expected)) @ expected[::-1])
    assert np.isclose(result[value], 1)
    result[value] -= 1
    assert np.allclose(result, 0)


@pytest.mark.parametrize(
    "init_state, expected, work_wires, control_wires, control_values",
    [
        ([0, 0, 0, 1, 1, 0], [0, 0, 0, 1, 1, 0], [6, 7], [8], [0]),
        ([0, 0, 0, 1, 1, 0], [0, 0, 0, 1, 1, 1], [6], [7], [1]),
    ],
)
def test_controlled_allocates_work_wires(
    init_state, expected, work_wires, control_wires, control_values
):
    """Test decomposition of controlled incrementer where additional work wires are allocated."""
    wires = list(range(len(init_state)))

    num_alloc_wires = len(wires) + len(control_wires) - 1 - len(work_wires)
    gate_set = {TemporaryAND: 1, CNOT: 1, "Adjoint(TemporaryAND)": 1, PauliX: 1}

    @decompose(gate_set=gate_set, num_work_wires=num_alloc_wires)
    @qnode(device("flagquantum.qubit", wires=len(wires + work_wires + control_wires) + num_alloc_wires))
    def controlled_increment(wires, init_state, work_wires, control_wires, control_values):
        BasisEmbedding(init_state, wires)
        for control_wire, control_value in zip(control_wires, control_values, strict=True):
            if control_value:
                PauliX(control_wire)
        ctrl(Incrementer(wires, work_wires), control_wires)
        return state()

    result = np.array(
        controlled_increment(wires, init_state, work_wires, control_wires, control_values)
    )

    expected = np.concatenate(
        [
            np.array(expected),
            np.zeros(len(work_wires)),
            np.array(control_values),
            np.zeros(num_alloc_wires),
        ]
    )
    value = int(2 ** np.arange(len(expected)) @ expected[::-1])
    assert np.isclose(result[value], 1)
    result[value] -= 1
    assert np.allclose(result, 0)
