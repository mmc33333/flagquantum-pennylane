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
Tests for the LinearCombination class.
"""


import numpy as np
import pytest


import pennylane as qp
from pennylane import X, Y, Z
from pennylane import numpy as pnp


COEFFS_PARAM_INTERFACE = [
    ([-0.05, 0.17], 1.7, "autograd"),
    (np.array([-0.05, 0.17]), np.array(1.7), "autograd"),
    (pnp.array([-0.05, 0.17], requires_grad=True), pnp.array(1.7, requires_grad=True), "autograd"),
]


try:
    import jax
    from jax import numpy as jnp

    COEFFS_PARAM_INTERFACE.append((jnp.array([-0.05, 0.17]), jnp.array(1.7), "jax"))
except ImportError:
    pass


try:
    import torch

    COEFFS_PARAM_INTERFACE.append((torch.tensor([-0.05, 0.17]), torch.tensor(1.7), "torch"))
except ImportError:
    pass


def circuit1(param):
    """First Pauli subcircuit"""
    qp.RX(param, wires=0)
    qp.RY(param, wires=0)
    return qp.expval(X(0))


def circuit2(param):
    """Second Pauli subcircuit"""
    qp.RX(param, wires=0)
    qp.RY(param, wires=0)
    return qp.expval(Z(0))


dev = qp.device("flagquantum.qubit", wires=2)


class TestLinearCombinationEvaluation:
    """Test the usage of a LinearCombination as an observable"""


    @pytest.mark.parametrize("coeffs, param, interface", COEFFS_PARAM_INTERFACE)
    def test_vqe_forward_different_coeff_types(self, coeffs, param, interface):
        """Check that manually splitting a LinearCombination expectation has the same
        result as passing the LinearCombination as an observable"""
        device = qp.device("flagquantum.qubit", wires=2)
        H = qp.ops.LinearCombination(coeffs, [X(0), Z(0)])

        @qp.qnode(device, interface=interface)
        def circuit():
            qp.RX(param, wires=0)
            qp.RY(param, wires=0)
            return qp.expval(H)

        @qp.qnode(device, interface=interface)
        def node1():
            qp.RX(param, wires=0)
            qp.RY(param, wires=0)
            return qp.expval(X(0))

        @qp.qnode(device, interface=interface)
        def node2():
            qp.RX(param, wires=0)
            qp.RY(param, wires=0)
            return qp.expval(Z(0))

        res = circuit()
        res_expected = coeffs[0] * node1() + coeffs[1] * node2()
        assert np.isclose(res, res_expected)


    def test_simplify_reduces_tape_parameters(self):
        """Test that simplifying a LinearCombination reduces the number of parameters on a tape"""
        device = qp.device("flagquantum.qubit", wires=2)

        @qp.qnode(device)
        def circuit():
            qp.RY(0.1, wires=0)
            return qp.expval(qp.simplify(qp.ops.LinearCombination([1.0, 2.0], [X(1), X(1)])))

        tape = qp.workflow.construct_tape(circuit)()
        pars = tape.get_parameters(trainable_only=False)
        # simplify worked and added 1. and 2.
        assert pars == [0.1, 3.0]


class TestLinearCombinationDifferentiation:
    """Test that the LinearCombination coefficients are differentiable"""


    @pytest.mark.parametrize("simplify", [True, False])
    @pytest.mark.parametrize("group", [None, "qwc"])
    def test_trainable_coeffs_paramshift(self, simplify, group):
        """Test the parameter-shift method by comparing the differentiation of linearly combined subcircuits
        with the differentiation of a LinearCombination expectation"""
        coeffs = pnp.array([-0.05, 0.17], requires_grad=True)
        param = pnp.array(1.7, requires_grad=True)

        # differentiating a circuit with measurement expval(H)
        @qp.qnode(dev, diff_method="parameter-shift")
        def circuit(coeffs, param):
            qp.RX(param, wires=0)
            qp.RY(param, wires=0)
            return qp.expval(
                qp.simplify(qp.ops.LinearCombination(coeffs, [X(0), Z(0)], grouping_type=group))
                if simplify
                else qp.ops.LinearCombination(coeffs, [X(0), Z(0)], grouping_type=group)
            )

        grad_fn = qp.grad(circuit)
        grad = grad_fn(coeffs, param)

        # differentiating a cost that combines circuits with
        # measurements expval(Pauli)
        half1 = qp.QNode(circuit1, dev, diff_method="parameter-shift")
        half2 = qp.QNode(circuit2, dev, diff_method="parameter-shift")

        def combine(coeffs, param):
            return coeffs[0] * half1(param) + coeffs[1] * half2(param)

        grad_fn_expected = qp.grad(combine)
        grad_expected = grad_fn_expected(coeffs, param)

        assert np.allclose(grad[0], grad_expected[0])
        assert np.allclose(grad[1], grad_expected[1])


    def test_nontrainable_coeffs_paramshift(self):
        """Test the parameter-shift method if the coefficients are explicitly set non-trainable
        by not passing them to the qnode."""
        coeffs = np.array([-0.05, 0.17])
        param = pnp.array(1.7, requires_grad=True)

        # differentiating a circuit with measurement expval(H)
        @qp.qnode(dev, diff_method="parameter-shift")
        def circuit(param):
            qp.RX(param, wires=0)
            qp.RY(param, wires=0)
            return qp.expval(
                qp.ops.LinearCombination(
                    coeffs,
                    [X(0), Z(0)],
                )
            )

        grad_fn = qp.grad(circuit)
        grad = grad_fn(param)

        # differentiating a cost that combines circuits with
        # measurements expval(Pauli)
        half1 = qp.QNode(circuit1, dev, diff_method="parameter-shift")
        half2 = qp.QNode(circuit2, dev, diff_method="parameter-shift")

        def combine(param):
            return coeffs[0] * half1(param) + coeffs[1] * half2(param)

        grad_fn_expected = qp.grad(combine)
        grad_expected = grad_fn_expected(param)

        assert np.allclose(grad, grad_expected)


    @pytest.mark.autograd
    @pytest.mark.parametrize("simplify", [True, False])
    @pytest.mark.parametrize("group", [None, "qwc"])
    def test_trainable_coeffs_autograd(self, simplify, group):
        """Test the autograd interface by comparing the differentiation of linearly combined subcircuits
        with the differentiation of a LinearCombination expectation"""
        coeffs = pnp.array([-0.05, 0.17], requires_grad=True)
        param = pnp.array(1.7, requires_grad=True)

        # differentiating a circuit with measurement expval(H)
        @qp.qnode(dev, interface="autograd")
        def circuit(coeffs, param):
            qp.RX(param, wires=0)
            qp.RY(param, wires=0)
            return qp.expval(
                qp.simplify(qp.ops.LinearCombination(coeffs, [X(0), Z(0)], grouping_type=group))
                if simplify
                else qp.ops.LinearCombination(coeffs, [X(0), Z(0)], grouping_type=group)
            )

        grad_fn = qp.grad(circuit)
        grad = grad_fn(coeffs, param)

        # differentiating a cost that combines circuits with
        # measurements expval(Pauli)
        half1 = qp.QNode(circuit1, dev, interface="autograd")
        half2 = qp.QNode(circuit2, dev, interface="autograd")

        def combine(coeffs, param):
            return coeffs[0] * half1(param) + coeffs[1] * half2(param)

        grad_fn_expected = qp.grad(combine)
        grad_expected = grad_fn_expected(coeffs, param)

        assert np.allclose(grad[0], grad_expected[0])
        assert np.allclose(grad[1], grad_expected[1])


    @pytest.mark.autograd
    def test_nontrainable_coeffs_autograd(self):
        """Test the autograd interface if the coefficients are explicitly set non-trainable"""
        coeffs = pnp.array([-0.05, 0.17], requires_grad=False)
        param = pnp.array(1.7, requires_grad=True)

        # differentiating a circuit with measurement expval(H)
        @qp.qnode(dev, interface="autograd")
        def circuit(coeffs, param):
            qp.RX(param, wires=0)
            qp.RY(param, wires=0)
            return qp.expval(qp.ops.LinearCombination(coeffs, [X(0), Z(0)]))

        grad_fn = qp.grad(circuit)
        grad = grad_fn(coeffs, param)

        # differentiating a cost that combines circuits with
        # measurements expval(Pauli)
        half1 = qp.QNode(circuit1, dev, interface="autograd")
        half2 = qp.QNode(circuit2, dev, interface="autograd")

        def combine(coeffs, param):
            return coeffs[0] * half1(param) + coeffs[1] * half2(param)

        grad_fn_expected = qp.grad(combine)
        grad_expected = grad_fn_expected(coeffs, param)

        assert np.allclose(grad, grad_expected)


    @pytest.mark.jax
    @pytest.mark.parametrize("simplify", [True, False])
    @pytest.mark.parametrize("group", [None, "qwc"])
    def test_trainable_coeffs_jax(self, simplify, group):
        """Test the jax interface by comparing the differentiation of linearly
        combined subcircuits with the differentiation of a LinearCombination expectation"""

        coeffs = jnp.array([-0.05, 0.17])
        param = jnp.array(1.7)

        # differentiating a circuit with measurement expval(H)
        @qp.qnode(dev, interface="jax", diff_method="backprop")
        def circuit(coeffs, param):
            qp.RX(param, wires=0)
            qp.RY(param, wires=0)
            return qp.expval(
                qp.simplify(qp.ops.LinearCombination(coeffs, [X(0), Z(0)], grouping_type=group))
                if simplify
                else qp.ops.LinearCombination(coeffs, [X(0), Z(0)], grouping_type=group)
            )

        grad_fn = jax.grad(circuit)
        grad = grad_fn(coeffs, param)

        # differentiating a cost that combines circuits with
        # measurements expval(Pauli)
        half1 = qp.QNode(circuit1, dev, interface="jax", diff_method="backprop")
        half2 = qp.QNode(circuit2, dev, interface="jax", diff_method="backprop")

        def combine(coeffs, param):
            return coeffs[0] * half1(param) + coeffs[1] * half2(param)

        grad_fn_expected = jax.grad(combine)
        grad_expected = grad_fn_expected(coeffs, param)

        assert np.allclose(grad[0], grad_expected[0])
        assert np.allclose(grad[1], grad_expected[1])


    @pytest.mark.jax
    def test_nontrainable_coeffs_jax(self):
        """Test the jax interface if the coefficients are explicitly set non-trainable"""
        coeffs = np.array([-0.05, 0.17])
        param = jnp.array(1.7)

        # differentiating a circuit with measurement expval(H)
        @qp.qnode(dev, interface="jax", diff_method="backprop")
        def circuit(coeffs, param):
            qp.RX(param, wires=0)
            qp.RY(param, wires=0)
            return qp.expval(qp.ops.LinearCombination(coeffs, [X(0), Z(0)]))

        grad_fn = jax.grad(circuit, argnums=1)
        grad = grad_fn(coeffs, param)

        # differentiating a cost that combines circuits with
        # measurements expval(Pauli)
        half1 = qp.QNode(circuit1, dev, interface="jax", diff_method="backprop")
        half2 = qp.QNode(circuit2, dev, interface="jax", diff_method="backprop")

        def combine(coeffs, param):
            return coeffs[0] * half1(param) + coeffs[1] * half2(param)

        grad_fn_expected = jax.grad(combine, argnums=1)
        grad_expected = grad_fn_expected(coeffs, param)

        assert np.allclose(grad, grad_expected)


    @pytest.mark.torch
    @pytest.mark.parametrize("simplify", [True, False])
    @pytest.mark.parametrize("group", [None, "qwc"])
    def test_trainable_coeffs_torch_simplify(self, group, simplify):
        """Test the torch interface by comparing the differentiation of linearly combined subcircuits
        with the differentiation of a LinearCombination expectation"""
        coeffs = torch.tensor([-0.05, 0.17], requires_grad=True)
        param = torch.tensor(1.7, requires_grad=True)

        # differentiating a circuit with measurement expval(H)
        @qp.qnode(dev, interface="torch", diff_method="backprop")
        def circuit(coeffs, param):
            qp.RX(param, wires=0)
            qp.RY(param, wires=0)
            return qp.expval(
                qp.simplify(qp.ops.LinearCombination(coeffs, [X(0), Z(0)], grouping_type=group))
                if simplify
                else qp.ops.LinearCombination(coeffs, [X(0), Z(0)], grouping_type=group)
            )

        res = circuit(coeffs, param)
        res.backward()
        grad = (coeffs.grad, param.grad)

        # differentiating a cost that combines circuits with
        # measurements expval(Pauli)

        # we need to create new tensors here
        coeffs2 = torch.tensor([-0.05, 0.17], requires_grad=True)
        param2 = torch.tensor(1.7, requires_grad=True)

        half1 = qp.QNode(circuit1, dev, interface="torch", diff_method="backprop")
        half2 = qp.QNode(circuit2, dev, interface="torch", diff_method="backprop")

        def combine(coeffs, param):
            return coeffs[0] * half1(param) + coeffs[1] * half2(param)

        res_expected = combine(coeffs2, param2)
        res_expected.backward()
        grad_expected = (coeffs2.grad, param2.grad)

        assert qp.math.allclose(grad[0], grad_expected[0])
        assert qp.math.allclose(grad[1], grad_expected[1])


    @pytest.mark.torch
    def test_nontrainable_coeffs_torch(self):
        """Test the torch interface if the coefficients are explicitly set non-trainable"""
        coeffs = torch.tensor([-0.05, 0.17], requires_grad=False)
        param = torch.tensor(1.7, requires_grad=True)

        # differentiating a circuit with measurement expval(H)
        @qp.qnode(dev, interface="torch", diff_method="backprop")
        def circuit(coeffs, param):
            qp.RX(param, wires=0)
            qp.RY(param, wires=0)
            return qp.expval(
                qp.ops.LinearCombination(
                    coeffs,
                    [X(0), Z(0)],
                )
            )

        res = circuit(coeffs, param)
        res.backward()

        # differentiating a cost that combines circuits with
        # measurements expval(Pauli)

        # we need to create new tensors here
        coeffs2 = torch.tensor([-0.05, 0.17], requires_grad=False)
        param2 = torch.tensor(1.7, requires_grad=True)

        half1 = qp.QNode(circuit1, dev, interface="torch", diff_method="backprop")
        half2 = qp.QNode(circuit2, dev, interface="torch", diff_method="backprop")

        def combine(coeffs, param):
            return coeffs[0] * half1(param) + coeffs[1] * half2(param)

        res_expected = combine(coeffs2, param2)
        res_expected.backward()

        assert coeffs.grad is None
        assert np.allclose(param.grad, param2.grad)


    def test_not_supported_by_adjoint_differentiation(self):
        """Test that error is raised when attempting the adjoint differentiation method."""
        device = qp.device("flagquantum.qubit", wires=2)

        coeffs = pnp.array([-0.05, 0.17], requires_grad=True)
        param = pnp.array(1.7, requires_grad=True)

        @qp.qnode(device, diff_method="adjoint")
        def circuit(coeffs, param):
            qp.RX(param, wires=0)
            qp.RY(param, wires=0)
            return qp.expval(
                qp.ops.LinearCombination(
                    coeffs,
                    [X(0), Z(0)],
                )
            )

        grad_fn = qp.grad(circuit)
        with pytest.raises(qp.exceptions.QuantumFunctionError, match="does not support adjoint"):
            grad_fn(coeffs, param)
