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
Unit tests for the get_unitary_matrix transform
"""


import pytest


import pennylane as qp
from pennylane import numpy as np


class TestInterfaces:



    @pytest.mark.catalyst
    def test_catalyst(self):
        """Test with Catalyst interface"""

        catalyst = pytest.importorskip("catalyst")

        dev = qp.device("lightning.qubit", wires=1)

        # create a plain QNode
        @qp.qnode(dev)
        def f():
            qp.PauliX(0)
            return qp.state()

        # create a qjit-compiled QNode by decorating a function
        @catalyst.qjit
        @qp.qnode(dev)
        def g():
            qp.PauliX(0)
            return qp.state()

        # create a qjit-compiled QNode by passing in the plain QNode directly
        h = catalyst.qjit(f)

        assert np.allclose(f(), g(), h())
        assert np.allclose(qp.matrix(f)(), qp.matrix(g)(), qp.matrix(h)())
