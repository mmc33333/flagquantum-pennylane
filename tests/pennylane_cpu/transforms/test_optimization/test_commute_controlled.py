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
Unit tests for the optimization transform ``commute_controlled``.
"""

from pennylane_cpu.backend import fq_qubit


import pytest
from pennylane_cpu.support.optimization_utils import check_matrix_equivalence, compare_operation_lists


import pennylane as qp
from pennylane import numpy as np
from pennylane.transforms.optimization import commute_controlled
from pennylane.wires import Wires


dev = qp.device("flagquantum.qubit", wires=3)


def qfunc_all_ops(theta):
    qp.PauliX(wires=2)
    qp.S(wires=0)
    qp.CNOT(wires=[0, 1])
    qp.PauliY(wires=1)
    qp.CRY(theta[0], wires=[2, 1])
    qp.PhaseShift(theta[1], wires=0)
    qp.T(wires=0)
    qp.Toffoli(wires=[0, 1, 2])
    return qp.expval(qp.PauliZ(0))


transformed_qfunc_all_ops = commute_controlled(qfunc_all_ops)


expected_op_list = ["PauliX", "CNOT", "CRY", "PauliY", "Toffoli", "S", "PhaseShift", "T"]
expected_wires_list = [
    Wires(2),
    Wires([0, 1]),
    Wires([2, 1]),
    Wires(1),
    Wires([0, 1, 2]),
    Wires(0),
    Wires(0),
    Wires(0),
]


class TestCommuteControlledInterfaces:
    """Test that single-qubit gates can be pushed through controlled gates in all interfaces."""


    @pytest.mark.autograd
    def test_commute_controlled_autograd(self):
        """Test QNode and gradient in autograd interface."""

        original_qnode = qp.QNode(qfunc_all_ops, dev)
        transformed_qnode = qp.QNode(transformed_qfunc_all_ops, dev)

        input = np.array([0.1, 0.2], requires_grad=True)

        # Check that the numerical output is the same
        assert qp.math.allclose(original_qnode(input), transformed_qnode(input))

        # Check that the gradient is the same
        assert qp.math.allclose(qp.grad(original_qnode)(input), qp.grad(transformed_qnode)(input))

        # Check operation list
        tape = qp.workflow.construct_tape(transformed_qnode)(input)
        ops = tape.operations
        compare_operation_lists(ops, expected_op_list, expected_wires_list)


    @pytest.mark.torch
    def test_commute_controlled_torch(self):
        """Test QNode and gradient in torch interface."""
        import torch

        original_qnode = qp.QNode(qfunc_all_ops, dev)
        transformed_qnode = qp.QNode(transformed_qfunc_all_ops, dev)

        original_input = torch.tensor([1.2, -0.35], requires_grad=True)
        transformed_input = torch.tensor([1.2, -0.35], requires_grad=True)

        original_result = original_qnode(original_input)
        transformed_result = transformed_qnode(transformed_input)

        # Check that the numerical output is the same
        assert qp.math.allclose(original_result, transformed_result)

        # Check that the gradient is the same
        original_result.backward()
        transformed_result.backward()

        assert qp.math.allclose(original_input.grad, transformed_input.grad)

        # Check operation list
        tape = qp.workflow.construct_tape(transformed_qnode)(transformed_input)
        ops = tape.operations
        compare_operation_lists(ops, expected_op_list, expected_wires_list)


    @pytest.mark.jax
    def test_commute_controlled_jax(self):
        """Test QNode and gradient in JAX interface."""
        import jax
        from jax import numpy as jnp

        original_qnode = qp.QNode(qfunc_all_ops, dev)
        transformed_qnode = qp.QNode(transformed_qfunc_all_ops, dev)

        input = jnp.array([0.3, 0.4], dtype=jnp.float64)

        # Check that the numerical output is the same
        assert qp.math.allclose(original_qnode(input), transformed_qnode(input))

        # Check that the gradient is the same
        assert qp.math.allclose(jax.grad(original_qnode)(input), jax.grad(transformed_qnode)(input))

        # Check operation list
        tape = qp.workflow.construct_tape(transformed_qnode)(input)
        ops = tape.operations
        compare_operation_lists(ops, expected_op_list, expected_wires_list)


def qfunc_circuit():
    """Qfunc circuit"""
    qp.PauliX(wires=2)
    qp.CNOT(wires=[0, 2])
    qp.RX(0.2, wires=2)
    qp.Toffoli(wires=[0, 1, 2])
    qp.SX(wires=1)
    qp.PauliX(wires=1)
    qp.CRX(0.1, wires=[0, 1])


dev = fq_qubit()


@qp.qnode(device=dev)
def qnode_circuit():
    qp.PauliX(wires=2)
    qp.CNOT(wires=[0, 2])
    qp.RX(0.2, wires=2)
    qp.Toffoli(wires=[0, 1, 2])
    qp.SX(wires=1)
    qp.PauliX(wires=1)
    qp.CRX(0.1, wires=[0, 1])
    return qp.expval(qp.PauliY(1) @ qp.PauliZ(2))


class TestTransformDispatch:
    """Test commute controlled on tape, qfunc and QNode."""


    def test_qfunc(self):
        """Test the transform on a qfunc inside a qnode."""

        @qp.qnode(device=dev)
        def new_circuit():
            commute_controlled(qfunc_circuit)()
            return qp.expval(qp.PauliX(0) @ qp.PauliX(2))

        tape = qp.workflow.construct_tape(new_circuit)()
        assert len(tape.operations) == 7

        names_expected = ["CNOT", "Toffoli", "PauliX", "RX", "CRX", "SX", "PauliX"]
        wires_expected = [
            Wires([0, 2]),
            Wires([0, 1, 2]),
            Wires(2),
            Wires(2),
            Wires([0, 1]),
            Wires(1),
            Wires(1),
        ]
        compare_operation_lists(tape.operations, names_expected, wires_expected)


    def test_qnode(self):
        """Test the transform on a qnode directly."""
        transformed_qnode = commute_controlled(qnode_circuit)
        assert transformed_qnode.compile_pipeline
        assert len(transformed_qnode.compile_pipeline) == 1
        res = transformed_qnode()
        expected = qnode_circuit()
        assert np.allclose(res, expected)
