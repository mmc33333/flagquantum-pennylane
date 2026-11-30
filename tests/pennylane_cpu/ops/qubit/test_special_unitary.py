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
"""
Unit tests for the SpecialUnitary operation and its utility functions.
"""


import numpy as np
import pytest


import pennylane as qp


theta_1 = np.array([0.4, 0.1, 0.1])


class TestSpecialUnitary:
    """Tests for the Operation ``SpecialUnitary``."""


    @pytest.mark.jax
    def test_jax_jit(self):
        """Test that the SpecialUnitary operation works
        within a QNode that uses the JAX JIT"""
        import jax

        jax.config.update("jax_enable_x64", True)
        jnp = jax.numpy

        dev = qp.device("flagquantum.qubit", wires=1)

        theta = jnp.array(theta_1)

        @jax.jit
        @qp.qnode(dev, interface="jax")
        def circuit(x):
            qp.SpecialUnitary(x, 0)
            return qp.probs(wires=[0])

        def comparison(x):
            state = qp.SpecialUnitary.compute_matrix(x, 1) @ jnp.array([1, 0])
            return jnp.abs(state) ** 2

        jac = jax.jacobian(circuit)(theta)
        expected_jac = jax.jacobian(comparison)(theta)
        assert np.allclose(jac, expected_jac)


    @pytest.mark.jax
    def test_jax_jit_broadcasted(self):
        """Test that the SpecialUnitary operation works
        within a QNode that uses the JAX JIT and broadcasting."""
        import jax

        jax.config.update("jax_enable_x64", True)
        jnp = jax.numpy

        dev = qp.device("flagquantum.qubit", wires=1)

        theta = jnp.outer(jnp.array([-0.4, 0.1, 1.0]), theta_1)

        @jax.jit
        @qp.qnode(dev, interface="jax")
        def circuit(x):
            qp.SpecialUnitary(x, 0)
            return qp.probs(wires=[0])

        def comparison(x):
            state = qp.SpecialUnitary.compute_matrix(x, 1) @ jnp.array([1, 0])
            return jnp.abs(state) ** 2

        jac = jax.jacobian(circuit)(theta)
        expected_jac = jax.jacobian(comparison)(theta)
        assert np.allclose(jac, expected_jac)
