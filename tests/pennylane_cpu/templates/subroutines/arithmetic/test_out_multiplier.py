# Copyright 2018-2024 Xanadu Quantum Technologies Inc.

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
Tests for the OutMultiplier template.
"""


import pytest


import pennylane as qp
from pennylane import numpy as np


from pennylane.templates.subroutines.arithmetic.out_multiplier import (
    OutMultiplier,
    _add_plus_one,
    _caddsub_multiplication,
    _out_multiplier_with_cache_resources,
    _out_multiplier_with_caddsub,
    _out_multiplier_with_qft,
)


from pennylane.testing import assert_valid_decomp_rule


class TestBuildingBlocks:
    @pytest.mark.parametrize(
        "num_x_wires, num_y_wires, num_work_wires",
        [(1, 1, 0), (1, 1, 1), (2, 1, 3), (4, 1, 0), (2, 2, 1), (2, 4, 8)],
    )
    def test_add_plus_one_arithmetic(self, num_x_wires, num_y_wires, num_work_wires):
        """Test that the subroutine _add_plus_one computes the correct arithmetic."""
        x_wires = list(range(num_x_wires))
        y_wires = list(range(num_x_wires, num_x_wires + num_y_wires))
        work_wires = list(
            range(num_x_wires + num_y_wires, num_x_wires + num_y_wires + num_work_wires)
        )

        @qp.set_shots(10)
        @qp.qnode(qp.device("flagquantum.qubit"))
        def node(x, y):
            x_bin = qp.math.int_to_binary(x, len(x_wires))
            y_bin = qp.math.int_to_binary(y, len(y_wires))
            qp.BasisEmbedding(x_bin, x_wires)
            qp.BasisEmbedding(y_bin, y_wires)
            _add_plus_one(x_wires, y_wires, work_wires)
            if work_wires:
                return (
                    qp.counts(wires=x_wires),
                    qp.counts(wires=y_wires),
                    qp.counts(wires=work_wires),
                )
            return qp.counts(wires=x_wires), qp.counts(wires=y_wires)

        num_x = 2**num_x_wires
        num_y = 2**num_y_wires
        for x in range(num_x):
            for y in range(num_y):
                output = node(x, y)
                assert all(len(out) == 1 for out in output)
                output = tuple(int(list(out.keys())[0], 2) for out in output)
                if work_wires:
                    assert output == (x, (x + y + 1) % num_y, 0)
                else:
                    assert output == (x, (x + y + 1) % num_y)


    @pytest.mark.parametrize("decompose_right_elbow", [False, True])
    def test_add_plus_one_phase(self, decompose_right_elbow, seed):
        """Test that the subroutine _add_plus_one does not incur any phases."""
        x_wires = list(range(3))
        y_wires = list(range(3, 7))
        work_wires = list(range(7, 10))

        gate_set = {
            "StatePrep",
            "X",
            "CNOT",
            "TemporaryAND",
            "T",
            "S",
            "Adjoint(T)",
            "Adjoint(S)",
            "MidMeasure",
            "H",
            "Cond",
            "CZ",
            "Adjoint(StatePrep)",
        }
        if not decompose_right_elbow:
            gate_set.add("Adjoint(TemporaryAND)")

        @qp.transforms._tape_decompose(gate_set=gate_set)  # pylint: disable=protected-access
        @qp.qnode(qp.device("flagquantum.qubit"))
        def node(x_state, y_state, transformed_state):
            qp.StatePrep(x_state, x_wires)
            qp.StatePrep(y_state, y_wires)
            _add_plus_one(x_wires, y_wires, work_wires)
            qp.adjoint(qp.StatePrep)(transformed_state, x_wires + y_wires)
            return qp.probs(wires=x_wires + y_wires)

        rng = np.random.default_rng(seed)
        x_state = rng.random(8) + 1j * rng.random(8)
        x_state /= np.linalg.norm(x_state)
        y_state = rng.random(16) + 1j * rng.random(16)
        y_state /= np.linalg.norm(y_state)
        transformed_state = np.zeros(128, dtype=complex)
        for x in range(8):
            transformed_state[x * 16 : (x + 1) * 16] = np.roll(x_state[x] * y_state, x + 1)
        probs = node(x_state, y_state, transformed_state)
        assert np.isclose(probs[0], 1.0)
        assert np.allclose(probs[1:], 0.0)


    @pytest.mark.parametrize("output_wires_zeroed", [False, True])
    @pytest.mark.parametrize(
        "num_x_wires, num_y_wires, num_output_wires",
        [(1, 2, 3), (2, 2, 4), (3, 2, 4), (4, 2, 3), (2, 3, 6)],
    )
    def test_caddsub_multiplication_signed_x(
        self, num_x_wires, num_y_wires, num_output_wires, output_wires_zeroed
    ):
        """Test that ``_caddsub_multiplication`` with ``x_signed=True`` computes
        ``(z + x * y) mod 2^k`` for a two's-complement signed ``x`` and an unsigned ``y``."""
        x_wires = list(range(num_x_wires))
        y_wires = list(range(num_x_wires, num_x_wires + num_y_wires))
        output_wires = list(
            range(len(x_wires + y_wires), len(x_wires + y_wires) + num_output_wires)
        )
        num_wires = len(x_wires + y_wires + output_wires)
        work_wires = list(range(num_wires, num_wires + num_output_wires + 1))

        @qp.set_shots(1)
        @qp.qnode(qp.device("flagquantum.qubit"))
        def node(x, y, z):
            qp.BasisEmbedding(qp.math.int_to_binary(x % 2**num_x_wires, num_x_wires), x_wires)
            qp.BasisEmbedding(qp.math.int_to_binary(y, num_y_wires), y_wires)
            qp.BasisEmbedding(qp.math.int_to_binary(z, num_output_wires), output_wires)
            _caddsub_multiplication(
                x_wires, y_wires, output_wires, work_wires, output_wires_zeroed, x_signed=True
            )
            return qp.sample(wires=x_wires + y_wires + output_wires + work_wires)

        def to_int(bits):
            return int("".join(str(int(s)) for s in bits), 2)

        mod = 2**num_output_wires
        z_values = [0] if output_wires_zeroed else [0, mod - 3]
        num_inputs = num_x_wires + num_y_wires
        for x in range(-(2 ** (num_x_wires - 1)), 2 ** (num_x_wires - 1)):
            for y in range(2**num_y_wires):
                for z in z_values:
                    sample = node(x, y, z)[0]
                    assert to_int(sample[:num_x_wires]) == x % 2**num_x_wires
                    assert to_int(sample[num_x_wires:num_inputs]) == y
                    out = to_int(sample[num_inputs : num_inputs + num_output_wires])
                    assert out == (z + x * y) % mod
                    assert not any(sample[num_inputs + num_output_wires :])


def _test_mult_correctness(all_wires, mod, rule, seed, output_wires_zeroed=False):
    """Test the correctness of a decomposition rule for an ``OutMultiplier`` op."""
    x_wires, y_wires, output_wires, work_wires = all_wires
    total_wires = x_wires + y_wires + output_wires
    if work_wires:
        total_wires += work_wires

    dev = qp.device("flagquantum.qubit")

    @qp.qnode(dev)
    def circuit(x_state, y_state, z_state, output_state):
        qp.StatePrep(x_state, x_wires)
        qp.StatePrep(y_state, y_wires)
        qp.StatePrep(z_state, output_wires, pad_with=0.0)
        rule(x_wires, y_wires, output_wires, mod, work_wires, output_wires_zeroed)
        qp.adjoint(qp.StatePrep)(output_state, x_wires + y_wires + output_wires)
        return qp.probs(wires=total_wires)

    if mod is None:
        mod = 2 ** len(output_wires)

    rng = np.random.default_rng(seed)

    num_x = 2 ** len(x_wires)
    x_state = rng.random(num_x) + 1j * rng.random(num_x)
    x_state /= np.linalg.norm(x_state)

    num_y = 2 ** len(y_wires)
    y_state = rng.random(num_y) + 1j * rng.random(num_y)
    y_state /= np.linalg.norm(y_state)

    if output_wires_zeroed:
        z_state = np.zeros(mod, dtype=complex)
        z_state[0] = 1.0
    else:
        z_state = rng.random(mod) + 1j * rng.random(mod)
        z_state /= np.linalg.norm(z_state)

    num_z = 2 ** len(output_wires)
    output_state = np.zeros((num_x, num_y, mod), dtype=complex)
    for x in range(num_x):
        for y in range(num_y):
            output_state[x, y] = x_state[x] * y_state[y] * np.roll(z_state, x * y)
    output_state = np.concatenate([output_state, np.zeros((num_x, num_y, num_z - mod))], axis=2)
    output_state = output_state.reshape(-1)

    probs = circuit(x_state, y_state, z_state, output_state)
    assert np.isclose(probs[0], 1.0)
    assert np.allclose(probs[1:], 0.0)


_DECOMP_NEW_OUTPUT_WIRES_ZEROED_CASES = [
    ([0, 1, 2], [3, 5], [6, 8], 3, [9, 10, 11], [0, 4]),
    ([0, 1, 2], [3, 6], [5, 8], 4, [], [0, 4]),
    ([0, 1, 2], [3, 6], [5, 8], 4, [9], [0, 1, 4]),
    ([0, 1, 2], [3, 6], [5, 8], 4, [9, 10, 11], [0, 1, 2, 4]),
    ([0], [3, 6], [5, 8], 4, [], [0]),
    ([0], [3, 6], [5, 8], 4, [9], [0, 1]),
    ([0], [3, 6], [5, 8], 4, [9, 10, 11], [0, 1, 2]),
    ([0, 1, 2], [3], [5, 7, 8], None, [9], [0, 4]),
    ([0, 1, 2], [3], [5, 7, 8], None, [9, 10], [0, 1, 4]),
    ([0, 1, 2], [3], [5, 7, 8], None, [9, 10, 11, 12], [0, 1, 2, 4]),
    ([0, 1, 2], [3], [5, 7, 8, 9, 10], None, [11], [0, 4]),
    ([0, 1, 2], [3], [5, 7, 8, 9, 10], None, [11, 12], [0, 1, 4]),
    ([0, 1, 2], [3], [5, 7, 8, 9, 10], None, [11, 12, 13, 14, 15, 16], [0, 1, 2, 4]),
    ([0, 1, 2], [3, 6], [5, 8, 4, 11, 12], None, [9], [0, 4]),
    ([0, 1, 2], [3, 6], [5, 8, 4, 11, 12], None, [9, 10, 13], [0, 1, 4]),
    ([0, 1, 2], [3, 6], [5, 8, 4, 11, 12], None, [9, 10, 13, 14, 15, 16], [0, 1, 2, 4]),
    ([0, 1, 2], [3, 6], [5, 8, 4, 11, 12], 16, [9, 10], [0, 4]),
    ([0, 1, 2], [3, 6], [5, 8, 4, 11, 12], 16, [9, 10, 13, 14, 15, 16, 17, 18], [0, 4]),
    ([0, 1], [3, 6], [5, 8, 2, 4], 16, [9], [0]),
    ([0, 1], [3, 6], [5, 8, 2, 4], 16, [9, 10, 11], [0, 1]),
    ([0, 1], [3, 6], [5, 8, 2, 4], 16, [9, 10, 11, 12, 13], [0, 1, 2]),
]


_DECOMP_NEW_NON_ZERO_OUTPUT_WIRES_CASES = [
    ([0, 1, 2], [3, 5], [6, 8], 3, [9, 10], [0, 4]),
    ([0, 1, 2], [3, 6], [5, 8], 4, [9], [0, 4]),
    ([0, 1, 2], [3, 6], [5, 8], 4, [9, 10], [0, 1, 4]),
    ([0, 1, 2], [3, 6], [5, 8], 4, [9, 10, 11], [0, 1, 2, 3, 4]),
    ([0], [3, 6], [5, 8], 4, [9], [0]),
    ([0], [3, 6], [5, 8], 4, [9, 10], [0, 1]),
    ([0], [3, 6], [5, 8], 4, [9, 10, 11], [0, 1, 2, 3]),
    ([0], [3, 6, 4], [5, 8], 4, [9], [0]),
    ([0], [3, 6, 4], [5, 8], 4, [9, 10], [0, 1]),
    ([0], [3, 6, 4], [5, 8], 4, [9, 10, 11], [0, 1, 2, 3]),
    ([0, 1, 2], [3], [5, 7, 8], None, [9], [0, 4]),
    ([0, 1, 2], [3], [5, 7, 8], None, [9, 10], [0, 4]),
    ([0, 1, 2], [3], [5, 7, 8], None, [9, 10, 11, 12], [0, 1, 2, 4]),
    ([0, 1, 2], [3], [5, 7, 8], None, [9, 10, 11, 12, 13], [0, 1, 2, 3, 4]),
    ([0, 1, 2], [3, 6], [5, 8, 4, 11, 12], None, [9], [0, 4]),
    ([0, 1, 2], [3, 6], [5, 8, 4, 11, 12], None, [9, 10, 13], [0, 4]),
    ([0, 1, 2], [3, 6], [5, 8, 4, 11, 12], None, [9, 10, 13, 14, 15, 16], [0, 1, 2, 4]),
    ([0, 1, 2], [3, 6], [5, 8, 4, 11, 12], 16, [9, 10], [0, 4]),
    ([0, 1, 2], [3, 6], [5, 8, 4, 11, 12], 16, [9, 10, 13, 14, 15, 16, 17, 18], [0, 4]),
    ([0, 1], [2, 3], [4, 5, 6, 7], 16, [8, 9], [0]),
    ([0, 1], [3, 6], [5, 8, 2, 4], 16, [9], [0]),
    ([0, 1], [3, 6], [5, 8, 2, 4], 16, [9, 10, 11], [0]),
    ([0, 1], [3, 6], [5, 8, 2, 4], 16, [9, 10, 11, 12], [0, 1]),
    ([0, 1], [3, 6], [5, 8, 2, 4], 16, [9, 10, 11, 12, 13], [0, 1, 2]),
    ([0], [3, 6], [5, 8, 2, 4, 7, 9], None, [11, 12, 13, 14, 15, 16, 17], [0, 1, 2]),
]


class TestOutMultiplier:
    """Test the qp.OutMultiplier template."""


    @pytest.mark.parametrize(
        ("x_wires", "y_wires", "output_wires", "mod", "work_wires"),
        [
            ([0, 1, 2], [3, 4, 5], [6, 7, 8], 7, [9, 10]),
            ([0, 1], [3, 4, 5], [6, 7, 8, 2], 14, [9, 10]),
            ([0, 1, 2], [3, 4], [5, 6, 7, 8], 8, [9, 10]),
            ([0, 1, 2, 3], [4, 5], [6, 7, 8, 9, 10], 22, [11, 12]),
            ([0, 1, 2], [3, 4, 5], [6, 7, 8], None, [9, 10]),
            ([0, 1], [3, 4, 5], [6, 7, 8], None, None),
        ],
    )
    # pylint: disable-next=too-many-arguments
    def test_operation_result(self, x_wires, y_wires, output_wires, mod, work_wires, seed):
        """Test the correctness of the OutMultiplier template output."""
        all_wires = (x_wires, y_wires, output_wires, work_wires)
        _test_mult_correctness(all_wires, mod, _out_multiplier_with_qft, seed)


    @pytest.mark.parametrize(
        ("x_wires", "y_wires", "output_wires", "mod", "work_wires", "applicable_rules"),
        _DECOMP_NEW_OUTPUT_WIRES_ZEROED_CASES,
    )
    @pytest.mark.usefixtures("enable_and_disable_capture")
    def test_decomposition_new_output_wires_zeroed(  # pylint: disable=too-many-arguments
        self, x_wires, y_wires, output_wires, mod, work_wires, applicable_rules, seed
    ):
        """Tests the decomposition rules implemented with the new system
        with output_wires_zeroed=True."""

        op = qp.OutMultiplier(
            x_wires,
            y_wires,
            output_wires,
            mod,
            work_wires,
            output_wires_zeroed=True,
        )
        for j, rule in enumerate(qp.list_decomps(qp.OutMultiplier)):
            applicable = rule.is_applicable(**op.arguments)
            # TODO: ControlledSequence doesn't take traced wires [sc-128372]
            if rule.name != "_out_multiplier_with_qft":
                assert applicable is (j in applicable_rules)
            assert_valid_decomp_rule(op, rule)

        if qp.capture.enabled():
            pytest.skip("The following test relies on executing a qnode with capture.")

        for rule in qp.list_decomps(qp.OutMultiplier):
            applicable = rule.is_applicable(**op.arguments)
            if applicable:
                all_wires = (x_wires, y_wires, output_wires, work_wires)
                _test_mult_correctness(all_wires, mod, rule, seed, output_wires_zeroed=True)


    @pytest.mark.parametrize(
        ("x_wires", "y_wires", "output_wires", "mod", "work_wires", "applicable_rules"),
        _DECOMP_NEW_NON_ZERO_OUTPUT_WIRES_CASES,
    )
    @pytest.mark.usefixtures("enable_and_disable_capture")
    def test_decomposition_new_non_zero_output_wires(  # pylint: disable=too-many-arguments
        self, x_wires, y_wires, output_wires, mod, work_wires, applicable_rules, seed
    ):
        """Tests the decomposition rule implemented with the new system
        with output_wires_zeroed=False (default)."""

        op = qp.OutMultiplier(x_wires, y_wires, output_wires, mod, work_wires)
        for j, rule in enumerate(qp.list_decomps(qp.OutMultiplier)):
            applicable = rule.is_applicable(**op.arguments)
            # TODO: ControlledSequence doesn't take traced wires [sc-128372]
            if rule.name != "_out_multiplier_with_qft":
                assert applicable is (j in applicable_rules)
            assert_valid_decomp_rule(op, rule)

        if qp.capture.enabled():
            pytest.skip("The following test relies on executing a qnode with capture.")

        for rule in qp.list_decomps(qp.OutMultiplier):
            applicable = rule.is_applicable(**op.arguments)
            if applicable:
                all_wires = (x_wires, y_wires, output_wires, work_wires)
                _test_mult_correctness(all_wires, mod, rule, seed)
