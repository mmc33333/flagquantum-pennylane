# Copyright 2018-2021 Xanadu Quantum Technologies Inc.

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
Tests for the FlipSign template.
"""


import numpy as np
import pytest


import pennylane as qp
from pennylane import math


class TestFlipSign:
    """Tests that the template defines the correct sign flip."""


    @pytest.mark.parametrize(
        "state, wires",
        [
            (0, 0),
            (1, 3),
            (2, range(2)),
            (6, range(3)),
            (8, range(4)),
            ([1, 0], [1, 2]),
            ([1, 1, 0], [4, 1, 2]),
            ([1, 0, 1, 0], [0, 1, 5, 4]),
        ],
    )
    def test_eval(self, state, wires):
        if isinstance(wires, int):
            wires = [wires]

        dev = qp.device("flagquantum.qubit")

        @qp.qnode(dev)
        def circuit():
            for wire in wires:
                qp.Hadamard(wire)
            qp.FlipSign(state, wires=wires)
            return qp.state()

        if isinstance(state, list):
            # convert the basis state from list of bits to integer number
            state = sum(2**i for i, bit in enumerate(state[::-1]) if bit)

        # check that only the indicated value has been changed
        out_state = circuit()
        expected = np.full(2 ** len(wires), 2 ** (-len(wires) / 2))
        expected[state] *= -1
        np.testing.assert_allclose(out_state, expected, atol=1e-12, rtol=0)


    @pytest.mark.jax
    def test_jax_jit(self):
        import jax

        num_wires = 2
        dev = qp.device("flagquantum.qubit", wires=num_wires)

        @qp.qnode(dev)
        def circuit():
            for wire in range(num_wires):
                qp.Hadamard(wire)
            qp.FlipSign([1, 0], wires=range(num_wires))
            return qp.state()

        jit_circuit = jax.jit(circuit)

        res = circuit()
        jit_res = jit_circuit()
        assert qp.math.allclose(res, jit_res)
