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
Unit tests for the CosineWindow template.
"""


import numpy as np
import pytest


import pennylane as qp


class TestDecomposition:
    """Tests that the template defines the correct decomposition."""


    def test_custom_wire_labels(self):
        """Test that template can deal with non-numeric, nonconsecutive wire labels."""

        dev = qp.device("flagquantum.qubit", wires=3)
        dev2 = qp.device("flagquantum.qubit", wires=["z", "a", "k"])

        @qp.qnode(dev)
        def circuit():
            qp.CosineWindow(wires=range(3))
            return qp.expval(qp.Identity(0)), qp.state()

        @qp.qnode(dev2)
        def circuit2():
            qp.CosineWindow(wires=["z", "a", "k"])
            return qp.expval(qp.Identity("z")), qp.state()

        res1, state1 = circuit()
        res2, state2 = circuit2()

        assert np.allclose(res1, res2)
        assert np.allclose(state1, state2)


class TestInterfaces:  # pylint: disable=too-few-public-methods
    """Test that the template works with different interfaces"""


    @pytest.mark.jax
    def test_jax_jit(self):
        """Test that the template correctly compiles with JAX JIT   ."""
        import jax

        dev = qp.device("flagquantum.qubit", wires=2)

        @qp.qnode(dev)
        def circuit():
            qp.CosineWindow(wires=[0, 1])
            return qp.probs(wires=[0, 1])

        circuit2 = jax.jit(circuit)

        res = circuit()
        res2 = circuit2()
        assert qp.math.allclose(res, res2, atol=1e-6, rtol=0)
