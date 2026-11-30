# Copyright 2018-2023 Xanadu Quantum Technologies Inc.

# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at

#     http://www.apache.org/licenses/LICENSE-2.0

# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Unit tests for the ``Exp`` class"""


import pytest


import pennylane as qp
from pennylane import numpy as np


class TestIntegration:
    """Test Exp with gradients in qnodes."""


    @pytest.mark.catalyst
    def test_catalyst_qnode(self):
        """Test with Catalyst interface"""

        pytest.importorskip("catalyst")

        phi = 0.345

        @qp.qjit(capture=False)
        @qp.qnode(qp.device("lightning.qubit", wires=1))
        def func(params):
            qp.exp(qp.X(0), -0.5j * params)
            return qp.expval(qp.Z(0))

        res = func(phi)
        assert qp.math.allclose(res, np.cos(phi))
        grad = qp.grad(func)(phi)
        assert qp.math.allclose(grad, -np.sin(phi))


    @pytest.mark.xfail(
        reason="change in lightning broke this test. Temporary patch to unblock CI", strict=False
    )
    @pytest.mark.jax
    def test_jax_jit_qnode(self):
        """Tests with jax.jit"""

        import jax
        from jax import numpy as jnp

        phi = jnp.array(0.345)

        @jax.jit
        @qp.qnode(qp.device("lightning.qubit", wires=1))
        def func(params):
            qp.exp(qp.X(0), -0.5j * params)
            return qp.expval(qp.Z(0))

        res = func(phi)
        assert qp.math.allclose(res, jnp.cos(phi))
        grad = jax.grad(func)(phi)
        assert qp.math.allclose(grad, -jnp.sin(phi))
