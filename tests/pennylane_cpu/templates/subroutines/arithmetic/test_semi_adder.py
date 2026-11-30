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
"""
Tests for the SemiAdder template.
"""


import pytest


import pennylane as qp
from pennylane import numpy as np


from pennylane.templates.subroutines.arithmetic.semi_adder import (
    _controlled_semi_adder,
    _effective_skip_input_pos,
    _semi_adder,
    _semi_adder_resources,
)


class TestSemiAdder:
    """Test the qp.SemiAdder template."""


    @pytest.mark.parametrize(
        ("x_wires", "y_wires", "work_wires", "x", "y"),
        [
            ([0], [1], None, 1, 0),
            ([0], [1], None, 1, 1),
            ([0, 1], [2], None, 0, 1),
            ([0, 1], [2], None, 1, 1),
            ([0, 1], [2], None, 1, 0),
            ([0, 1], [2, 3], [4], 2, 0),
            ([0, 1], [2, 3], [4], 1, 2),
            ([0, 1, 2], [3, 4, 5], [6, 7], 1, 2),
            ([0, 1, 2], [3, 4, 5], [6, 7], 5, 6),
            ([0, 1], [2, 3, 4], [5, 6], 3, 2),
            ([0, 1], [2, 3, 4, 5], [6, 7, 8], 3, 10),
            ([0, 1, 2], [3, 4, 5], [6, 7], 7, 7),
            ([0, 1, 2], [3, 4, 5, 6], [7, 8, 9], 6, 5),
            ([0], [3, 4, 5, 6], [7, 8, 9], 1, 5),
            ([0, 1, 2, 3, 4], [5, 6], [7], 11, 2),
            # work_wires are optional: the missing ones are allocated dynamically
            ([0, 1], [2, 3, 4], [5], 3, 2),
            ([0, 1, 2], [3, 4, 5], [6], 5, 6),
            ([0, 1], [2, 3], None, 2, 0),
            ([0, 1], [2, 3, 4], None, 3, 2),
            ([0, 1, 2], [3, 4, 5], None, 5, 6),
            ([0, 1, 2, 3, 4], [5, 6], None, 11, 2),
            (["a", "b", "d"], ["e", "h", "p"], None, 4, 2),
            (["a", "b", "d"], ["e", "h", "p"], ["f", "z"], 4, 2),
            (["a", "b", "d"], ["e", "h", "p"], ["f", "z", "u", "q"], 4, 2),
            (["a", "b", "d"], ["e", "h", "p"], ["f", "z", "u", "q", "v"], 4, 2),
        ],
    )
    def test_operation_result(self, x_wires, y_wires, work_wires, x, y):
        """Test the correctness of the SemiAdder template output."""
        dev = qp.device("flagquantum.qubit")

        @qp.set_shots(1)
        @qp.qnode(dev)
        def circuit(x, y):
            x_bin = qp.math.int_to_binary(x, len(x_wires))
            y_bin = qp.math.int_to_binary(y, len(y_wires))
            qp.BasisEmbedding(x_bin, wires=x_wires)
            qp.BasisEmbedding(y_bin, wires=y_wires)
            qp.SemiAdder(x_wires, y_wires, work_wires)
            return qp.sample(wires=y_wires), qp.probs(wires=work_wires)

        output = circuit(x, y)

        sample = output[0]

        #  check that the output sample is the binary representation of x + y mod 2^len(y_wires)
        assert np.allclose(
            sum(bit * (2**i) for i, bit in enumerate(reversed(sample[0, :]))),
            (x + y) % 2 ** len(y_wires),
        )

        if work_wires:
            # check work_wires are in state |0>
            assert np.isclose(output[1][0], 1.0)


    @pytest.mark.jax
    def test_jit_compatible(self):
        """Test that the template is compatible with the JIT compiler."""

        import jax

        jax.config.update("jax_enable_x64", True)

        x, y = 2, 3

        x_wires = [0, 1, 4]
        y_wires = [2, 3, 5]
        work_wires = [7, 8]
        dev = qp.device("flagquantum.qubit")

        @jax.jit
        @qp.set_shots(1)
        @qp.qnode(dev)
        def circuit():
            x_bin = qp.math.int_to_binary(x, len(x_wires))
            y_bin = qp.math.int_to_binary(y, len(y_wires))
            qp.BasisEmbedding(x_bin, wires=x_wires)
            qp.BasisEmbedding(y_bin, wires=y_wires)
            qp.SemiAdder(x_wires, y_wires, work_wires)
            return qp.sample(wires=y_wires)

        assert jax.numpy.allclose(
            sum(bit * (2**i) for i, bit in enumerate(reversed(circuit()[0, :]))),
            (x + y) % 2 ** len(y_wires),
        )


    @pytest.mark.parametrize(
        (
            "x_wires",
            "y_wires",
            "work_wires",
            "control_wires",
            "x_value",
            "y_value",
            "control_values",
        ),
        [
            ([1, 2], [3, 4], [5, 6, 7], [0], 3, 0, [0]),
            ([3], [0, 1, 2], [6, 7], [8], 1, 0, [1]),
            ([3], [0, 1, 2], [6, 7, 9], [8], 1, 0, [1]),
            ([0, 1, 2], [3], [6], [8], 1, 0, [0]),
            ([0, 1, 2], [3], [6], [8], 4, 1, [1]),
            ([0, 1, 2], [3, 4], [6], [8], 1, 1, [1]),
            ([0, 1, 2], [3, 4, 5], [6, 7], [8], 2, 2, [1]),
            ([0, 1, 2], [3, 4, 5], [6, 7], [8], 3, 7, [1]),
            ([0, 1, 2, 3], [4, 5, 6], [7, 8], [10], 2, 2, [1]),
            ([0, 1, 2, 3], [4, 5, 6], [7, 8], [10], 2, 2, [0]),
            ([0, 1, 2, 3], [4, 5, 6, 7], [8, 9, 10], [11], 3, 4, [1]),
            ([0, 1, 2, 3], [4, 5, 6, 7], [8, 9, 10], [11], 3, 4, [0]),
            ([0, 1, 2, 3], [4, 5, 6, 7], [8, 9, 10, 12, 13], [11], 3, 4, [0]),
            ([0], [1], None, [2], 1, 1, [1]),
            ([0], [1], None, [2], 1, 1, [0]),
            # work_wires are optional: when not provided, they are allocated dynamically
            ([0, 1], [2, 3], None, [4], 3, 1, [1]),
            ([0, 1], [2, 3], None, [4], 3, 1, [0]),
            ([0, 1, 2], [3, 4, 5], None, [6], 5, 6, [1]),
            ([0, 1, 2], [3, 4, 5], None, [6, 7], 5, 6, [1, 0]),
            ([1, 2], [3, 4], [5, 6, 7], [0, 8], 3, 0, [0, 1]),
            ([3], [0, 1, 2], [6, 7], [8, 4], 1, 0, [1, 1]),
            ([3], [0, 1, 2], [6, 7, 9, 10], [8, 4, 5], 1, 0, [1, 0, 1]),
            ([0, 1, 2], [3], [6, 9, 10], [8, 4, 5], 1, 0, [0, 0, 0]),
            ([0, 1, 2], [3], [6], [8, 9], 1, 1, [1, 1]),
            ([0, 1, 2], [3, 4], [6], [8, 9], 7, 1, [1, 0]),
            ([0, 1, 2], [3, 4, 5], [6, 7], [8, 9], 2, 2, [1, 0]),
            ([0, 1, 2], [3, 4, 5], [6, 7], [8, 9], 3, 7, [1, 1]),
            ([0], [1], None, [2, 3], 1, 1, [1, 0]),
            ([0], [1], None, [2, 3], 1, 1, [0, 1]),
        ],
    )
    @pytest.mark.parametrize("split_work_wires", [True, False])
    def test_controlled_decomposition(  # pylint: disable=too-many-arguments
        self,
        x_wires,
        y_wires,
        work_wires,
        control_wires,
        x_value,
        y_value,
        control_values,
        split_work_wires,
    ):
        """Test correctness of C(SemiAdder) decomposition"""

        dev = qp.device("flagquantum.qubit")
        m = len(y_wires)
        k = len(control_wires)

        if split_work_wires and work_wires is not None:
            work_wires_adder = work_wires[: m - 1]
            work_wires_ctrl = work_wires[m - 1 :]
        else:
            work_wires_adder = work_wires
            work_wires_ctrl = None

        op = qp.SemiAdder(x_wires, y_wires, work_wires_adder)

        @qp.set_shots(1)
        @qp.qnode(dev)
        def circuit(c_value):
            x_value_bin = qp.math.int_to_binary(x_value, len(x_wires))
            y_value_bin = qp.math.int_to_binary(y_value, len(y_wires))
            c_value_bin = qp.math.int_to_binary(c_value, len(control_wires))
            qp.BasisState(x_value_bin, x_wires)
            qp.BasisState(y_value_bin, y_wires)
            qp.BasisState(c_value_bin, control_wires)
            _controlled_semi_adder(
                op, control_wires, control_values, work_wires_ctrl, work_wire_type="zeroed"
            )
            return (
                qp.counts(wires=x_wires),
                qp.counts(wires=y_wires),
                qp.counts(wires=control_wires),
                qp.counts(wires=work_wires),
            )

        activating_c_value = 2 ** np.arange(k - 1, -1, -1) @ control_values
        for c_value in range(2**k):
            output = circuit(c_value)
            output = tuple(int(list(out.keys())[0], 2) for out in output)
            expected_y_out = (
                (x_value + y_value) % 2 ** len(y_wires)
                if c_value == activating_c_value
                else y_value
            )
            expected_output = (x_value, expected_y_out, c_value, 0)
            # If work_wires=None, counts(work_wires) is not what we want it to be
            if work_wires is None:
                assert output[:-1] == expected_output[:-1]
            else:
                assert output == expected_output


class TestSemiAdderSkipInputPos:
    """Independent tests for the ``skip_input_pos`` feature of ``_semi_adder``."""


    @staticmethod
    def _sparse_addend(x, num_x_wires, num_y_wires, skip_input_pos):
        """Integer added to ``y`` when ``skip_input_pos`` zeros some input bit slots."""
        skip = _effective_skip_input_pos(num_x_wires, num_y_wires, skip_input_pos)
        used_x = 0
        addend = 0
        for i in range(num_y_wires):
            if i in skip:
                continue
            addend |= ((x >> used_x) & 1) << i
            used_x += 1
        return addend


    @pytest.mark.parametrize(
        ("x_wires", "y_wires", "work_wires", "x", "y", "skip_input_pos"),
        [
            ([0, 1, 2], [3, 4, 5, 6], [7, 8, 9], 5, 3, [1]),
            ([0, 1, 2], [3, 4, 5], [6, 7], 7, 1, [1]),
            ([0, 1], [2, 3, 4, 5], [6, 7, 8], 3, 2, [1, 2]),
            ([0, 1], [2, 3, 4], [5, 6], 3, 4, [2]),
            ([0, 1], [2, 3, 4, 5], [6, 7, 8], 3, 5, [1, 3]),
        ],
    )
    # pylint: disable-next=too-many-arguments
    def test_operation_result(self, x_wires, y_wires, work_wires, x, y, skip_input_pos):
        """Test that skipped input positions inject classical zeros into the addend."""
        n = len(x_wires)
        m = len(y_wires)
        expected = (y + self._sparse_addend(x, n, m, skip_input_pos)) % (2**m)
        dev = qp.device("flagquantum.qubit")

        @qp.set_shots(1)
        @qp.qnode(dev)
        def circuit():
            qp.BasisEmbedding(qp.math.int_to_binary(x, n), wires=x_wires)
            qp.BasisEmbedding(qp.math.int_to_binary(y, m), wires=y_wires)
            _semi_adder(x_wires, y_wires, work_wires, skip_input_pos=skip_input_pos)
            return qp.sample(wires=y_wires), qp.probs(wires=work_wires)

        sample, work_probs = circuit()
        int_sample = 2 ** np.arange(len(sample[0, :])) @ sample[0, ::-1]
        assert np.allclose(int_sample, expected)
        assert np.isclose(work_probs[0], 1.0)
