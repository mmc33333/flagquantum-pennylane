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
Tests for the QubitUnitary decomposition transforms.
"""


import numpy as np
import pytest


import pennylane as qp


class TestTwoQubitDecompositionWarnings:
    """Test suite for warning generation in two_qubit_decomposition"""


    def test_warning_parameterized_autograd(self):
        """Test warning is raised for parameterized matrix with autograd"""
        dev = qp.device("flagquantum.qubit", wires=2)

        def my_qfunc(params):
            U = qp.numpy.array(np.eye(4, dtype=np.complex128), requires_grad=True) * params
            ops = qp.ops.two_qubit_decomposition(U, wires=[0, 1])
            for op in ops:
                qp.apply(op)
            return qp.expval(qp.PauliZ(0))

        qnode = qp.QNode(my_qfunc, dev, interface="autograd")

        with pytest.warns(
            RuntimeWarning, match="The two-qubit decomposition may not be differentiable"
        ):
            qnode(1.0)


    @pytest.mark.torch
    def test_warning_parameterized_torch(self):
        """Test warning is raised for parameterized matrix with PyTorch"""
        try:
            import torch
        except ImportError:
            pytest.skip("PyTorch not installed")

        dev = qp.device("flagquantum.qubit", wires=2)

        def my_qfunc(params):
            U = torch.eye(4, dtype=torch.complex128) * params
            U.requires_grad_(True)
            ops = qp.ops.two_qubit_decomposition(U, wires=[0, 1])
            for op in ops:
                qp.apply(op)
            return qp.expval(qp.PauliZ(0))

        qnode = qp.QNode(my_qfunc, dev, interface="torch")

        with pytest.warns(
            RuntimeWarning, match="The two-qubit decomposition may not be differentiable"
        ):
            qnode(torch.tensor(1.0, dtype=torch.complex128, requires_grad=True))


    @pytest.mark.jax
    def test_warning_parameterized_jax(self):
        """Test warning is raised for parameterized matrix with JAX"""
        try:
            import jax
            import jax.numpy as jnp
        except ImportError:
            pytest.skip("JAX not installed")

        dev = qp.device("flagquantum.qubit", wires=2)

        def my_qfunc(params):
            U = jnp.array(np.eye(4, dtype=np.complex128)) * params
            ops = qp.ops.two_qubit_decomposition(U, wires=[0, 1])
            for op in ops:
                qp.apply(op)
            return qp.expval(qp.PauliZ(0))

        qnode = qp.QNode(my_qfunc, dev, interface="jax")

        # Convert function to one that JAX can differentiate
        def cost(x):
            return jnp.real(qnode(x))

        with pytest.warns(
            RuntimeWarning, match="The two-qubit decomposition may not be differentiable"
        ):
            # Use JAX's grad to create a Tracer
            jax.grad(cost)(1.0)


    def test_warning_complex_input(self):
        """Test warning is raised with complex input parameters"""
        dev = qp.device("flagquantum.qubit", wires=2)

        def my_qfunc(params):
            U = qp.numpy.array(np.eye(4, dtype=np.complex128), requires_grad=True) * params
            ops = qp.ops.two_qubit_decomposition(U, wires=[0, 1])
            for op in ops:
                qp.apply(op)
            return qp.expval(qp.PauliZ(0))

        qnode = qp.QNode(my_qfunc, dev, interface="autograd")

        with pytest.warns(
            RuntimeWarning, match="The two-qubit decomposition may not be differentiable"
        ):
            qnode(1.0 + 0.5j)
