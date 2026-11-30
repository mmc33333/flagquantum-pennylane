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


class TestOutMultiplier:
    """Test the qp.OutMultiplier template."""


    @pytest.mark.catalyst
    @pytest.mark.parametrize("mod", [16, 12])
    def test_qjit_compatible(self, mod):
        """Test that the template is compatible with the QJIT compiler."""
        x, y = 2, 3
        x_list = [1, 0]
        y_list = [1, 1]
        x_wires = [0, 1]
        y_wires = [2, 3]
        output_wires = [6, 7, 8, 9]
        work_wires = [5, 10]
        dev = qp.device("lightning.qubit")

        @qp.qjit(capture=False)
        @qp.set_shots(1)
        @qp.qnode(dev)
        def circuit():
            qp.BasisEmbedding(x_list, wires=x_wires)
            qp.BasisEmbedding(y_list, wires=y_wires)
            OutMultiplier(x_wires, y_wires, output_wires, mod, work_wires)
            return qp.sample(wires=output_wires)

        out = circuit()[0, :]

        assert np.allclose(2 ** np.arange(3, -1, -1) @ out, (x * y) % mod)
