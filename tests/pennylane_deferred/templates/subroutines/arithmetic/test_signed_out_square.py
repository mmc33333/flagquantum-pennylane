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
Tests for the SignedeutSquare template.
"""


from itertools import product


import pytest


import pennylane as qp
from pennylane import numpy as np


from pennylane.templates.subroutines.arithmetic.signed_out_square import (
    OutSquare,
    SignedOutSquare,
    _signed_out_square_resources,
)
from pennylane.testing import assert_decomposable, assert_valid_decomp_rule


def _test_square_correctness(all_wires, rule, seed, output_wires_zeroed, use_jit):
    """Test the correctness of a decomposition rule for ``SignedOutSquare``."""
    if use_jit:
        import jax

        jax.config.update("jax_enable_x64", True)

    x_wires, output_wires, work_wires = all_wires

    dev = qp.device("lightning.qubit")

    @qp.set_shots(10)
    @qp.qnode(dev)
    def circuit(x_sign, x_u, b):
        qp.BasisEmbedding(qp.math.int_to_binary(x_sign, 1), wires=x_wires[:1])
        qp.BasisEmbedding(qp.math.int_to_binary(x_u, len(x_wires) - 1), wires=x_wires[1:])
        qp.BasisEmbedding(qp.math.int_to_binary(b, len(output_wires)), wires=output_wires)
        rule(x_wires, output_wires, work_wires, output_wires_zeroed)
        return (
            qp.sample(wires=x_wires),
            qp.sample(wires=output_wires),
            qp.sample(wires=(work_wires or None)),
        )

    if use_jit:
        circuit = jax.jit(circuit)

    mod = 2 ** len(output_wires)
    rng = np.random.default_rng(seed)
    num_x = 2 ** (len(x_wires) - 1)
    x_us = rng.choice(num_x, size=min(num_x, 5))
    x_signs = [0, 1]
    if output_wires_zeroed:
        bs = [0]
    else:
        bs = [0, mod // 2 + 1, mod - 1]

    for x_sign, x_u, b in product(x_signs, x_us, bs):
        output = circuit(x_sign, x_u, b)
        assert len(output) == 3
        out_ints = [int("".join(map(str, out[0])), 2) for out in output]
        expected = [int(x_sign * num_x + x_u), int((b + (x_u - num_x * x_sign) ** 2) % mod), 0]

        if len(work_wires) > 0:
            assert out_ints == expected, f"\n{out_ints}\n{expected} ({b=})"
        else:
            # Skip work wire check
            assert out_ints[:-1] == expected[:-1], f"\n{out_ints[:-1]}\n{expected[:-1]} ({b=})"


class TestSignedOutSquare:
    """Test the SignedOutSquare template."""


    @pytest.mark.catalyst
    @pytest.mark.parametrize("output_wires_zeroed", [False, True])
    def test_qjit_dynamic_wires(self, output_wires_zeroed):
        """Test the SignedOutSquare template with dynamic wires."""
        x_wires = np.array([0, 1, 2, 3])
        output_wires = np.array([4, 5, 6, 7, 8, 9])
        work_wires = np.array([10, 11, 12, 13, 14, 15, 16])

        dev = qp.device("lightning.qubit")

        x = 13  # = (1101)_2 => -3
        mod = 2 ** len(output_wires)
        if output_wires_zeroed:
            z = 0
        else:
            z = mod - 2  # Some number close to causing overflows

        gate_set = {
            "HybridAdjoint",
            "TemporaryAND",
            "CNOT",
            "X",
            "Adjoint(TemporaryAND)",
            "BasisEmbedding",
            "MidMeasure",
            "Cond",
            "CZ",
            "H",
        }

        @qp.set_shots(1)
        # pylint: disable-next=protected-access
        @qp.transforms._tape_decompose(gate_set=gate_set, max_expansion=3)
        @qp.qnode(dev)
        def circuit(x, z, x_wires, work_wires):
            qp.BasisEmbedding(qp.math.int_to_binary(x, len(x_wires)), wires=x_wires)
            qp.BasisEmbedding(qp.math.int_to_binary(z, len(output_wires)), wires=output_wires)
            SignedOutSquare(x_wires, output_wires, work_wires, output_wires_zeroed)
            return (
                qp.sample(wires=x_wires),
                qp.sample(wires=output_wires),
                qp.sample(wires=work_wires),
            )

        output = circuit(x, z, x_wires, work_wires)
        out_ints = [int("".join(map(str, out[0])), 2) for out in output]
        assert np.allclose(out_ints, [x, (z + (x - 16) ** 2) % mod, 0])


    @pytest.mark.parametrize(
        ("x_wires", "output_wires", "work_wires", "output_wires_zeroed"),
        [
            ([0, 1, 2, 3], [4, 5, 6], [9, 10, 11, 12, 13], True),
            ([0, 1, 2, 3], [4, 5, 6], [9, 10, 11, 12, 13], False),
            ([0, 1], [3, 5], [9, 10], True),
            ([0, 1], [3, 5], [9, 10], False),
            ([0, 1], [3, 4, 5, 6], [9, 10, 11], True),
            ([0, 1], [3, 4, 5, 6], [9, 10, 11, 12, 13], False),
            ([0, 1], [3, 4, 5, 6, 7], [9, 10, 11, 12, 13], True),
            ([0, 1], [3, 4, 5, 6, 7], [9, 10, 11, 12, 13], False),
            #
            ([0, 1], [3, 4, 5], [6, 7, 8], True),
            ([0, 1, 2], [3, 4, 5, 6, 7], [8, 9, 10, 11, 12], True),
            ([0, 1], [3, 4, 5, 6, 7], [10, 11, 12, 13, 16], False),
            ([0, 1, 2, 3], [4, 5, 6, 7], [9, 10, 11, 12, 13], False),
        ],
    )
    @pytest.mark.usefixtures("enable_and_disable_capture")
    @pytest.mark.parametrize("use_jit", [pytest.param(True, marks=pytest.mark.jax), False])
    def test_decomposition_new(  # pylint: disable=too-many-arguments
        self,
        x_wires,
        output_wires,
        work_wires,
        output_wires_zeroed,
        use_jit,
        seed,
    ):
        """Tests the decomposition rule implemented with the new system."""
        op = SignedOutSquare(x_wires, output_wires, work_wires, output_wires_zeroed)
        for rule in qp.list_decomps(SignedOutSquare):
            assert_valid_decomp_rule(op, rule)
            assert rule.is_applicable(**op.arguments)
            all_wires = (x_wires, output_wires, work_wires)

        if qp.capture.enabled():
            pytest.skip("The following test relies on executing a qnode with capture.")

        for rule in qp.list_decomps(SignedOutSquare):
            _test_square_correctness(all_wires, rule, seed, output_wires_zeroed, use_jit)
