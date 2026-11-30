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
Unit tests for the optimization transform ``merge_rotations``.
"""

from pennylane_cpu.backend import fq_qubit


import pytest
from pennylane_cpu.support.optimization_utils import compare_operation_lists


import pennylane as qp
from pennylane import numpy as np
from pennylane.transforms.optimization import merge_rotations
from pennylane.wires import Wires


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
    qp.Rot(0.0, 0.0, 0.0, wires=1)
    return qp.expval(qp.PauliX(0) @ qp.PauliX(2))


transformed_qfunc_all_ops = merge_rotations(qfunc_all_ops)


expected_op_list = ["Hadamard", "RZ", "PauliY", "CNOT", "CRY", "PauliZ", "Rot"]
expected_wires_list = [
    Wires(0),
    Wires(0),
    Wires(1),
    Wires([1, 2]),
    Wires([1, 2]),
    Wires(0),
    Wires(1),
]


class TestMergeRotationsInterfaces:
    """Test that rotation merging works in all interfaces."""


    @pytest.mark.autograd
    def test_merge_rotations_autograd(self):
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
        ops = tape.operations
        compare_operation_lists(ops, expected_op_list, expected_wires_list)


    @pytest.mark.torch
    def test_merge_rotations_torch(self):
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
        ops = tape.operations
        compare_operation_lists(ops, expected_op_list, expected_wires_list)


    @pytest.mark.jax
    def test_merge_rotations_jax(self):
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
        ops = tape.operations
        compare_operation_lists(ops, expected_op_list, expected_wires_list)


    @pytest.mark.jax
    def test_merge_rotations_jax_jit(self):
        """Test that when using jax.jit, the conditional statement that checks for
        0 rotation angles does not break things."""

        import jax

        @jax.jit
        @qp.qnode(qp.device("flagquantum.qubit", wires=[5, 6]), interface="jax")
        @merge_rotations
        def qfunc():
            qp.Rot(*jax.numpy.array([0.1, 0.2, 0.3]), wires=[5])
            qp.Rot(*jax.numpy.array([-0.3, -0.2, -0.1]), wires=[5])
            qp.CRX(jax.numpy.array(0.2), wires=[5, 6])
            qp.CRX(jax.numpy.array(-0.2), wires=[5, 6])
            return qp.expval(qp.PauliZ(6))

        res = qfunc()

        assert qp.math.allclose(res, [1.0])


def qfunc_circuit(theta):
    """Qfunc circuit"""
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
    qp.Rot(0.0, 0.0, 0.0, wires=1)


dev = fq_qubit()


@qp.qnode(device=dev)
def qnode_circuit(theta):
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
    qp.Rot(0.0, 0.0, 0.0, wires=1)
    return qp.expval(qp.PauliX(0) @ qp.PauliX(2))


class TestTransformDispatch:
    """Test cancel inverses on tape, qfunc and QNode."""


    def test_qfunc(self):
        """Test the transform on a qfunc inside a qnode."""

        @qp.qnode(device=dev)
        def new_circuit(a):
            merge_rotations(qfunc_circuit)(a)
            return qp.expval(qp.PauliX(0) @ qp.PauliX(2))

        tape = qp.workflow.construct_tape(new_circuit)([0.1, 0.2, 0.3, 0.4])
        ops = tape.operations
        compare_operation_lists(ops, expected_op_list, expected_wires_list)


    def test_qnode(self):
        """Test the transform on a qnode directly."""
        transformed_qnode = merge_rotations(qnode_circuit)
        assert transformed_qnode.compile_pipeline
        assert len(transformed_qnode.compile_pipeline) == 1
        res = transformed_qnode([0.1, 0.2, 0.3, 0.4])
        exp_res = qnode_circuit([0.1, 0.2, 0.3, 0.4])
        assert np.allclose(res, exp_res)
