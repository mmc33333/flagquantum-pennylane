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
Tests for the ModExp template.
"""


import pytest


import pennylane as qp
from pennylane import numpy as np


class TestModExp:
    """Test the qp.ModExp template."""


    @pytest.mark.parametrize(
        ("x_wires", "output_wires", "base", "mod", "work_wires", "x", "k"),
        [
            ([0, 1], [3, 4, 5], 2, 7, [7, 8, 9, 10, 11], 1, 1),
            ([0, 1, 2], [3, 4, 5], 3, 7, [7, 8, 9, 10, 11], 2, 2),
            ([0, 1, 2], [3, 4], 4, 3, [7, 8, 9, 10], 0, 0),
            (
                [0, 1, 2],
                [3, 4, 5],
                7,
                None,
                [9, 10, 11],
                3,
                2,
            ),
            ([0, 1, 2], [3, 4, 5], 5, 6, [6, 7, 8, 9, 10], 3, 0),
        ],
    )
    # pylint: disable-next=too-many-arguments
    def test_operation_result(self, x_wires, output_wires, base, mod, work_wires, x, k):
        """Test the correctness of the ModExp template output."""
        dev = qp.device("flagquantum.qubit")

        @qp.set_shots(1)
        @qp.qnode(dev)
        def circuit(x, k):
            x_bin = qp.math.int_to_binary(x, len(x_wires))
            k_bin = qp.math.int_to_binary(k, len(output_wires))
            qp.BasisEmbedding(x_bin, wires=x_wires)
            qp.BasisEmbedding(k_bin, wires=output_wires)
            qp.ModExp(x_wires, output_wires, base, mod, work_wires)
            return qp.sample(wires=output_wires)

        if mod is None:
            mod = 2 ** len(output_wires)

        assert np.allclose(
            sum(bit * (2**i) for i, bit in enumerate(reversed(circuit(x, k)[0, :]))),
            (k * (base**x)) % mod,
        )


    @pytest.mark.jax
    def test_jit_compatible(self):
        """Test that the template is compatible with the JIT compiler."""

        import jax

        jax.config.update("jax_enable_x64", True)

        x = 2
        x_list = [0, 1, 0]
        mod = 7
        x_wires = [0, 1, 2]
        base = 3
        output_wires = [3, 4, 5]
        work_wires = [11, 10, 12, 13, 14]
        dev = qp.device("flagquantum.qubit")

        @jax.jit
        @qp.set_shots(1)
        @qp.qnode(dev)
        def circuit():
            qp.BasisEmbedding(x_list, wires=x_wires)
            qp.BasisEmbedding([0, 0, 1], wires=output_wires)
            qp.ModExp(x_wires, output_wires, base, mod, work_wires)
            return qp.sample(wires=output_wires)

        assert jax.numpy.allclose(
            sum(bit * (2**i) for i, bit in enumerate(reversed(circuit()[0, :]))), (base**x) % mod
        )
