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
Tests for the Adder template.
"""


import pytest


import pennylane as qp
from pennylane import numpy as np


class TestAdder:
    """Test the qp.Adder template."""


    @pytest.mark.parametrize(
        ("k", "x_wires", "mod", "work_wires", "x"),
        [
            (6, [0, 1, 2], 8, [4, 5], 1),
            (
                6,
                ["a", "b", "c"],
                8,
                ["d", "e"],
                2,
            ),
            (
                1,
                [0, 1, 2, 3],
                9,
                [4, 5],
                3,
            ),
            (
                2,
                [0, 1, 4],
                4,
                [3, 2],
                2,
            ),
            (
                0,
                [0, 1, 4],
                4,
                [3, 2],
                2,
            ),
            (
                1,
                [0, 1, 4],
                4,
                [3, 2],
                0,
            ),
            (
                -3,
                [0, 1, 4],
                4,
                [3, 2],
                1,
            ),
            (
                10,
                [0, 1, 2, 5],
                9,
                [3, 4],
                2,
            ),
            (
                1,
                [0, 1, 2],
                7,
                [3, 4],
                3,
            ),
            (
                1,
                [0, 1, 2],
                7,
                [3, 4, 5],
                3,
            ),
            (
                6,
                [0, 1, 2, 3],
                None,
                [4, 5],
                3,
            ),
        ],
    )
    def test_operation_result(self, k, x_wires, mod, work_wires, x):
        """Test the correctness of the PhaseAdder template output."""
        dev = qp.device("flagquantum.qubit")

        @qp.set_shots(1)
        @qp.qnode(dev)
        def circuit(x):
            x_bin = qp.math.int_to_binary(x, len(x_wires))
            qp.BasisEmbedding(x_bin, wires=x_wires)
            qp.Adder(k, x_wires, mod, work_wires)
            return qp.sample(wires=x_wires)

        if mod is None:
            mod = 2 ** len(x_wires)

        out = list(circuit(x)[0, :])
        result = sum(bit * (2**i) for i, bit in enumerate(reversed(out)))
        assert np.allclose(result, (x + k) % mod)


    @pytest.mark.jax
    def test_jit_compatible(self):
        """Test that the template is compatible with the JIT compiler."""

        import jax

        jax.config.update("jax_enable_x64", True)
        x = 2
        k = 6
        mod = 7
        x_wires = [0, 1, 2]
        work_wires = [3, 4]
        dev = qp.device("flagquantum.qubit")

        @jax.jit
        @qp.set_shots(1)
        @qp.qnode(dev)
        def circuit():
            x_bin = qp.math.int_to_binary(x, len(x_wires))
            qp.BasisEmbedding(x_bin, wires=x_wires)
            qp.Adder(k, x_wires, mod, work_wires)
            return qp.sample(wires=x_wires)

        result = sum(bit * (2**i) for i, bit in enumerate(reversed(circuit()[0, :])))
        assert jax.numpy.allclose(result, (x + k) % mod)
