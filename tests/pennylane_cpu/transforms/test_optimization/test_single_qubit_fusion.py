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
Unit tests for the optimization transform ``single_qubit_fusion``.
"""


import pytest
from pennylane_cpu.support.optimization_utils import check_matrix_equivalence, compare_operation_lists


import pennylane as qp
from pennylane import numpy as np
from pennylane.transforms.optimization import single_qubit_fusion
from pennylane.wires import Wires


class TestSingleQubitFusion:
    """Test that sequences of any single-qubit rotations are fully fused."""


    def test_single_qubit_full_fusion_qnode(self):
        """Test that a sequence of single-qubit gates all fuse."""

        @qp.qnode(device=dev)
        def circuit():
            qp.RZ(0.3, wires=0)
            qp.Hadamard(wires=0)
            qp.Rot(0.1, 0.2, 0.3, wires=0)
            qp.RX(0.1, wires=0)
            qp.SX(wires=0)
            qp.T(wires=0)
            qp.PauliX(wires=0)
            return qp.expval(qp.PauliZ(0))

        # Compare matrices
        matrix_expected = qp.matrix(circuit)()
        optimized_qnode = single_qubit_fusion(circuit)
        optimized_qnode()
        matrix_obtained = qp.matrix(optimized_qnode)()
        assert qp.math.allclose(matrix_obtained, matrix_expected)


dev = qp.device("flagquantum.qubit", wires=3)


def qfunc_all_ops(theta):
    qp.Hadamard(wires=0)
    qp.RZ(theta[0], wires=0)
    qp.PauliY(wires=1)
    qp.RZ(theta[1], wires=0)
    qp.CNOT(wires=[1, 2])
    qp.CRY(theta[2], wires=[1, 2])
    qp.PauliZ(wires=0)
    qp.CRY(theta[3], wires=[1, 2])
    qp.Rot(theta[0], theta[1], theta[2], wires=1)
    qp.Rot(theta[2], theta[3], theta[0], wires=1)
    return qp.expval(qp.PauliX(0) @ qp.PauliX(2))


transformed_qfunc_all_ops = single_qubit_fusion(qfunc_all_ops)


expected_op_list = ["Rot", "Rot", "CNOT", "CRY", "CRY", "Rot", "GlobalPhase"]
expected_wires_list = [
    Wires(0),
    Wires(1),
    Wires([1, 2]),
    Wires([1, 2]),
    Wires([1, 2]),
    Wires(1),
    Wires([]),
]


class TestSingleQubitFusionInterfaces:
    """Test that rotation merging works in all interfaces."""


    @pytest.mark.autograd
    def test_single_qubit_fusion_autograd(self):
        """Test QNode and gradient in autograd interface."""

        original_qnode = qp.QNode(qfunc_all_ops, dev)
        transformed_qnode = qp.QNode(transformed_qfunc_all_ops, dev)

        input = np.array([0.1, 0.2, 0.3, 0.4], requires_grad=True)

        # Check that the numerical output is the same
        assert qp.math.allclose(original_qnode(input), transformed_qnode(input))

        # Check that the gradient is the same
        assert qp.math.allclose(qp.grad(original_qnode)(input), qp.grad(transformed_qnode)(input))

        # Check operation list
        tape = qp.workflow.construct_tape(transformed_qnode)(input)
        compare_operation_lists(tape.operations, expected_op_list, expected_wires_list)


    @pytest.mark.torch
    def test_single_qubit_fusion_torch(self):
        """Test QNode and gradient in torch interface."""
        import torch

        original_qnode = qp.QNode(qfunc_all_ops, dev)
        transformed_qnode = qp.QNode(transformed_qfunc_all_ops, dev)

        original_input = torch.tensor([0.1, 0.2, 0.3, 0.4], requires_grad=True)
        transformed_input = torch.tensor([0.1, 0.2, 0.3, 0.4], requires_grad=True)

        original_result = original_qnode(original_input)
        transformed_result = transformed_qnode(transformed_input)

        # Check that the numerical output is the same
        assert qp.math.allclose(original_result, transformed_result.detach().numpy())

        # Check that the gradient is the same
        original_result.backward()
        transformed_result.backward()

        assert qp.math.allclose(original_input.grad, transformed_input.grad)

        # Check operation list
        tape = qp.workflow.construct_tape(transformed_qnode)(transformed_input)
        compare_operation_lists(tape.operations, expected_op_list, expected_wires_list)


    @pytest.mark.jax
    def test_single_qubit_fusion_jax(self):
        """Test QNode and gradient in JAX interface."""
        import jax
        from jax import numpy as jnp

        original_qnode = qp.QNode(qfunc_all_ops, dev)
        transformed_qnode = qp.QNode(transformed_qfunc_all_ops, dev)

        input = jnp.array([0.1, 0.2, 0.3, 0.4], dtype=jnp.float64)

        # Check that the numerical output is the same
        assert qp.math.allclose(original_qnode(input), transformed_qnode(input))

        # Check that the gradient is the same
        assert qp.math.allclose(jax.grad(original_qnode)(input), jax.grad(transformed_qnode)(input))

        # Check operation list
        tape = qp.workflow.construct_tape(transformed_qnode)(input)
        compare_operation_lists(tape.operations, expected_op_list, expected_wires_list)


    @pytest.mark.jax
    def test_single_qubit_fusion_jax_jit(self):
        """Test QNode and gradient in JAX interface with JIT."""
        import jax
        from jax import numpy as jnp

        original_qnode = qp.QNode(qfunc_all_ops, dev)
        jitted_qnode = jax.jit(original_qnode)

        transformed_qnode = qp.QNode(transformed_qfunc_all_ops, dev)
        jitted_transformed_qnode = jax.jit(transformed_qnode)

        input = jnp.array([0.1, 0.2, 0.3, 0.4], dtype=jnp.float64)

        # Check that the numerical output is the same
        original_output = original_qnode(input)
        assert qp.math.allclose(jitted_qnode(input), original_output)
        assert qp.math.allclose(transformed_qnode(input), original_output)
        assert qp.math.allclose(jitted_transformed_qnode(input), original_output)

        # Check that the gradients are the same even after jitting
        original_gradient = jax.grad(original_qnode)(input)
        assert qp.math.allclose(jax.grad(jitted_qnode)(input), original_gradient)
        assert qp.math.allclose(jax.grad(transformed_qnode)(input), original_gradient)
        assert qp.math.allclose(jax.grad(jitted_transformed_qnode)(input), original_gradient)

        # Check operation list
        tape = qp.workflow.construct_tape(transformed_qnode)(input)
        compare_operation_lists(tape.operations, expected_op_list, expected_wires_list)
