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
Tests for the OutPoly template.
"""


import pytest


import pennylane as qp
from pennylane import numpy as np


class TestOutPoly:
    """Test the qp.OutPoly template."""


    @pytest.mark.parametrize(
        ("polynomial_function", "input_registers", "output_wires", "mod", "work_wires"),
        [
            (lambda x, y: 3 * x**3 - 3 * y, [[0, 1, 2], [3, 4, 5]], [6, 7, 8, 9], 6, [10, 11]),
            (lambda x, y: 2 * x * y - 3 * x, [[0, 1, 2], [3, 4, 5]], [6, 7, 8, 9], 7, [10, 11]),
            (lambda x, y: -2 * x - 3 * y + 1, [[0, 1, 2], [3, 4, 5]], [6, 7, 8, 9], None, None),
            (lambda x, y: 2 * x * y - 3 * x + 5, [[0, 1, 2], [3, 4, 5]], [6, 7, 8, 9], None, None),
        ],
    )
    def test_operation_result(
        self, polynomial_function, input_registers, output_wires, mod, work_wires
    ):
        """Test the correctness of the OutPoly template output."""

        x_wires, y_wires = input_registers
        dev = qp.device("flagquantum.qubit")

        @qp.qnode(dev)
        def circuit():
            x_bin = qp.math.int_to_binary(2, len(x_wires))
            y_bin = qp.math.int_to_binary(1, len(y_wires))
            qp.BasisEmbedding(x_bin, wires=x_wires)
            qp.BasisEmbedding(y_bin, wires=y_wires)
            qp.OutPoly(
                polynomial_function,
                input_registers=input_registers,
                output_wires=output_wires,
                mod=mod,
                work_wires=work_wires,
            )
            return qp.probs(wires=output_wires)

        if mod is None:
            mod = int(2 ** len(output_wires))
        assert np.isclose(np.argmax(circuit()), polynomial_function(2, 1) % mod)


    def test_non_integer_coeffs(self):
        """Test that an error is raised if the coefficient of the polynomial are not integer"""
        reg = qp.registers({"x_wires": 3, "y_wires": 3, "output_wires": 4})

        def f(x, y):
            return 2.5 * x + 2 * y

        @qp.qnode(qp.device("flagquantum.qubit"), shots=1)
        def circuit():

            qp.OutPoly(
                f,
                input_registers=(reg["x_wires"], reg["y_wires"]),
                output_wires=reg["output_wires"],
            )

            return qp.sample(wires=reg["output_wires"])

        with pytest.raises(AssertionError, match="The polynomial function must"):
            circuit()


    @pytest.mark.jax
    def test_jit_compatible(self):
        """Test that the template is compatible with the JIT compiler."""

        import jax

        wires = qp.registers({"x": 3, "y": 3, "z": 3, "output": 3, "aux": 2})

        def f(x, y, z):
            return x**2 + y * x * z**5 - z**3 + 3

        dev = qp.device("flagquantum.qubit", wires=14)

        @jax.jit
        @qp.set_shots(1)
        @qp.qnode(dev)
        def circuit():
            # loading values for x, y and z
            qp.BasisEmbedding([0, 0, 1], wires=wires["x"])
            qp.BasisEmbedding([0, 1, 0], wires=wires["y"])
            qp.BasisEmbedding([0, 1, 1], wires=wires["z"])

            # applying the polynomial
            qp.OutPoly(
                f,
                input_registers=[wires["x"], wires["y"], wires["z"]],
                output_wires=wires["output"],
                mod=6,
                work_wires=wires["aux"],
            )
            return qp.sample(wires=wires["output"])

        assert np.allclose(circuit(), [0, 0, 1])
