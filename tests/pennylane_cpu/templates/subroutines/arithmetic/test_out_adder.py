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
Tests for the OutAdder template.
"""


import pytest


import pennylane as qp
from pennylane import numpy as np


class TestOutAdder:
    """Test the qp.OutAdder template."""


    @pytest.mark.parametrize(
        ("x_wires", "y_wires", "output_wires", "mod", "work_wires", "x", "y", "z"),
        [
            ([0, 1, 2], [3, 4, 5], [9, 10, 11], 7, [7, 8], 1, 2, 3),
            ([0, 1, 2], [3, 4], [5, 6], 3, [7, 8], 2, 3, 0),
            ([0, 1, 2], [3, 4], [5, 6, 9, 10], 3, [7, 8], 1, 3, 1),
            (
                [0, 1, 2],
                [3, 4, 5],
                [6, 7, 8],
                None,
                [9, 10],
                1,
                2,
                3,
            ),
            (
                [0, 1],
                [3, 4, 5],
                [6, 7, 8],
                None,
                None,
                2,
                3,
                4,
            ),
        ],
    )
    # pylint: disable-next=too-many-arguments
    def test_operation_result(self, x_wires, y_wires, output_wires, mod, work_wires, x, y, z):
        """Test the correctness of the OutAdder template output."""
        dev = qp.device("flagquantum.qubit")

        @qp.set_shots(1)
        @qp.qnode(dev)
        def circuit(x, y, z):
            x_bin = qp.math.int_to_binary(x, len(x_wires))
            y_bin = qp.math.int_to_binary(y, len(y_wires))
            z_bin = qp.math.int_to_binary(z, len(output_wires))
            qp.BasisEmbedding(x_bin, wires=x_wires)
            qp.BasisEmbedding(y_bin, wires=y_wires)
            qp.BasisEmbedding(z_bin, wires=output_wires)
            qp.OutAdder(x_wires, y_wires, output_wires, mod, work_wires)
            return qp.sample(wires=output_wires)

        if mod is None:
            mod = 2 ** len(output_wires)

        assert np.allclose(
            sum(bit * (2**i) for i, bit in enumerate(reversed(circuit(x, y, z)[0, :]))),
            (x + y + z) % mod,
        )


    @pytest.mark.jax
    def test_jit_compatible(self):
        """Test that the template is compatible with the JIT compiler."""

        import jax

        jax.config.update("jax_enable_x64", True)

        x, y = 2, 3

        mod = 7
        x_wires = [0, 1, 4]
        y_wires = [2, 3, 5]
        output_wires = [6, 7, 8]
        work_wires = [11, 10]
        dev = qp.device("flagquantum.qubit")

        @jax.jit
        @qp.set_shots(1)
        @qp.qnode(dev)
        def circuit():
            x_bin = qp.math.int_to_binary(x, len(x_wires))
            y_bin = qp.math.int_to_binary(y, len(x_wires))
            qp.BasisEmbedding(x_bin, wires=x_wires)
            qp.BasisEmbedding(y_bin, wires=y_wires)
            qp.OutAdder(x_wires, y_wires, output_wires, mod, work_wires)
            return qp.sample(wires=output_wires)

        assert jax.numpy.allclose(
            sum(bit * (2**i) for i, bit in enumerate(reversed(circuit()[0, :]))), (x + y) % mod
        )
