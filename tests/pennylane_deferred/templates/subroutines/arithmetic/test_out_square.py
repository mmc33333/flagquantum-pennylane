# Copyright 2026 Xanadu Quantum Technologies Inc.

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
Tests for the OutSquare template.
"""


import pytest


import pennylane as qp
from pennylane import numpy as np


from pennylane.decomposition.gate_sets import ROTATIONS_PLUS_CNOT


from pennylane.templates.subroutines.arithmetic.out_square import (
    OutSquare,
    _out_square_with_adder_zeroed,
    _out_square_with_caddsub,
)


from pennylane.testing import assert_decomposable, assert_valid_decomp_rule


def _test_square_correctness(all_wires, rule, seed, output_wires_zeroed, use_jit):
    """Test the correctness of a decomposition rule for an ``OutMultiplier`` op."""
    x_wires, output_wires, work_wires = all_wires
    total_wires = x_wires + output_wires
    if work_wires:
        total_wires += work_wires

    dev = qp.device("lightning.qubit")

    @qp.qnode(dev)
    def circuit(x_state, y_state, output_state):
        qp.StatePrep(x_state, x_wires)
        qp.StatePrep(y_state, output_wires)
        rule(x_wires, output_wires, work_wires, output_wires_zeroed)
        qp.adjoint(qp.StatePrep)(output_state, x_wires + output_wires)
        return qp.probs(wires=total_wires)

    if use_jit:
        circuit = qp.qjit(
            # pylint: disable-next=protected-access
            qp.transforms._tape_decompose(
                circuit,
                gate_set=ROTATIONS_PLUS_CNOT | {qp.StatePrep, "Adjoint(StatePrep)"},
                max_expansion=2,
            ),
            capture=False,
        )

    rng = np.random.default_rng(seed)

    num_x = 2 ** len(x_wires)
    x_state = rng.random(num_x) + 1j * rng.random(num_x)
    x_state /= np.linalg.norm(x_state)

    num_y = 2 ** len(output_wires)

    if output_wires_zeroed:
        y_state = np.zeros(num_y, dtype=complex)
        y_state[0] = 1.0
    else:
        y_state = rng.random(num_y) + 1j * rng.random(num_y)
        y_state /= np.linalg.norm(y_state)

    output_state = np.zeros((num_x, num_y), dtype=complex)
    # To compute the output state, we populate the slice of the total state corresponding to
    # basis state `x` on `x_wires` with the amplitudes of `y_state`, multiplied by that particular
    # amplitude for `x` from `x_state` and permuted by the classical reversible logic of the
    # template, which is just to add the square of `x` to the computational basis state. np.roll
    # accomplished exactly this permutation, including the periodic behaviour across the end
    # of the state vector (represented by the fact that we compute everything modulus the size of
    # the output register).
    for x in range(num_x):
        output_state[x] = x_state[x] * np.roll(y_state, x**2)
    output_state = output_state.reshape(-1)

    probs = circuit(x_state, y_state, output_state)
    assert np.isclose(probs[0], 1.0)
    assert np.allclose(probs[1:], 0.0)


class TestOutSquare:
    """Test the OutSquare template."""


    @pytest.mark.catalyst
    @pytest.mark.parametrize("output_wires_zeroed", [False, True])
    def test_qjit_dynamic_wires(self, output_wires_zeroed):
        """Test the OutSquare template with dynamic wires."""
        x_wires = np.array([0, 1, 2, 3])
        output_wires = np.array([4, 5, 6, 7, 8])
        work_wires = np.array([9, 10, 11, 12, 13, 14, 15])

        dev = qp.device("lightning.qubit")

        x = 13
        mod = 2 ** len(output_wires)
        if output_wires_zeroed:
            y = 0
        else:
            y = mod - 2  # Some number close to causing overflows

        fixed_decomps = {"C(SemiAdder)": qp.list_decomps("C(SemiAdder)")[0]}

        @qp.qjit(capture=False)
        @qp.set_shots(1)
        # pylint: disable-next=protected-access
        @qp.transforms._tape_decompose(
            gate_set=ROTATIONS_PLUS_CNOT, max_expansion=2, fixed_decomps=fixed_decomps
        )
        @qp.qnode(dev)
        def circuit(x, y, x_wires, work_wires):
            qp.BasisEmbedding(qp.math.int_to_binary(x, len(x_wires)), wires=x_wires)
            qp.BasisEmbedding(qp.math.int_to_binary(y, len(output_wires)), wires=output_wires)
            OutSquare(x_wires, output_wires, work_wires, output_wires_zeroed)
            return (
                qp.sample(wires=x_wires),
                qp.sample(wires=output_wires),
                qp.sample(wires=work_wires),
            )

        output = circuit(x, y, x_wires, work_wires)
        out_ints = [int("".join(map(str, out[0])), 2) for out in output]
        assert np.allclose(out_ints, [x, (y + x**2) % mod, 0])


    @pytest.mark.parametrize(
        ("x_wires", "output_wires", "work_wires", "output_wires_zeroed", "applicable_rules"),
        [
            ([0], [4], [], False, [1]),
            ([0], [4], [], True, [0, 1]),
            ([0], [1, 2, 3], [4, 5], False, [1]),
            ([0], [1, 2, 3], [], True, [0, 1]),
            ([0, 1], [4], [], False, [1]),
            ([0, 1, 2], [4], [], True, [0, 1]),
            ([0, 1, 2, 3], [4, 5, 6], [9], True, [0]),
            ([0, 1, 2, 3], [4, 5, 6, 7, 8], [9], True, [0]),
            ([0, 1, 2, 3], [4, 5, 6], [9, 10, 11], False, [1]),
            ([0, 1, 2, 3], [4, 5, 6], [9, 10, 11, 12, 13], True, [0, 1]),
            ([0, 1, 2, 3], [4, 5, 6], [9, 10, 11, 12, 13], False, [1]),
            ([0, 1], [3, 5], [], True, [0]),
            ([0, 1], [3, 5], [9, 10], False, [1]),
            ([0, 1], [3, 5], [9, 10, 11, 12], True, [0, 1]),
            ([0, 1], [3, 5], [9, 10, 11, 12], False, [1]),
            ([0, 1], [3, 4, 5, 6], [9], True, [0]),
            ([0, 1], [3, 4, 5, 6], [9, 10, 11, 12, 13], True, [0, 1]),
            ([0, 1], [3, 4, 5, 6], [9, 10, 11, 12, 13], False, [1]),
            ([0, 1], [3, 4, 5, 6], [9, 10, 11, 12, 13, 14], False, [1]),
            ([0, 1], [3, 4, 5, 6, 7], [9, 10, 11], True, [0]),
            ([0, 1], [3, 4, 5, 6, 7], [9, 10, 11, 12, 13, 14], True, [0, 1]),
            ([0, 1], [3, 4, 5, 6, 7], [9, 10, 11, 12, 13, 14], False, [1]),
            ([0, 1], [3, 4, 5, 6, 7], [9, 10, 11, 12, 13, 14, 15], False, [1]),
        ],
    )
    @pytest.mark.usefixtures("enable_and_disable_capture")
    @pytest.mark.parametrize(
        "use_jit",
        [
            pytest.param(True, marks=pytest.mark.catalyst),
            False,
        ],
    )
    def test_decomposition_new(  # pylint: disable=too-many-arguments
        self,
        x_wires,
        output_wires,
        work_wires,
        output_wires_zeroed,
        applicable_rules,
        use_jit,
        seed,
    ):
        """Tests the decomposition rule implemented with the new system."""

        op = OutSquare(x_wires, output_wires, work_wires, output_wires_zeroed)
        for j, rule in enumerate(qp.list_decomps(OutSquare)):
            applicable = rule.is_applicable(**op.arguments)
            assert applicable is (j in applicable_rules)
            assert_valid_decomp_rule(op, rule)

        if qp.capture.enabled():
            pytest.skip("The following test relies on executing a qnode with capture.")

        for rule in qp.list_decomps(OutSquare):
            applicable = rule.is_applicable(**op.arguments)
            if applicable:
                all_wires = (x_wires, output_wires, work_wires)
                _test_square_correctness(all_wires, rule, seed, output_wires_zeroed, use_jit)
