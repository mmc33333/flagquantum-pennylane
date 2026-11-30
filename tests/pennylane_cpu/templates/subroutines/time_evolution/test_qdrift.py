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
Tests for the QDrift template.
"""


from functools import reduce


import pytest


import pennylane as qp
from pennylane import numpy as qnp
from pennylane.exceptions import QuantumFunctionError
from pennylane.math import allclose, isclose
from pennylane.templates.subroutines.time_evolution.qdrift import _sample_decomposition


test_hamiltonians = (
    (
        [1, 1, 1],
        [qp.PauliX(0), qp.PauliY(0), qp.PauliZ(1)],
    ),
    (
        [1.23, -0.45],
        [
            qp.s_prod(0.1, qp.PauliX(0)),
            qp.prod(qp.PauliZ(0), qp.PauliX(1)),
        ],  #  Here we chose such hamiltonian to have non-commutability
    ),  # op arith
    (
        [1, -0.5, 0.5],
        [qp.Identity(wires=[0, 1]), qp.PauliZ(0), qp.PauliZ(1)],
    ),
)


class TestIntegration:
    """Test that the QDrift template integrates well with the rest of PennyLane"""


    @pytest.mark.torch
    @pytest.mark.parametrize("coeffs, ops", test_hamiltonians)
    def test_execution_torch(self, coeffs, ops, seed):
        """Test that the circuit executes as expected using torch"""
        import torch

        time = torch.tensor(0.5, dtype=torch.complex128, requires_grad=True)
        dev = qp.device("flagquantum.qubit", wires=[0, 1])

        @qp.qnode(dev)
        def circ(time):
            hamiltonian = qp.dot(coeffs, ops)
            qp.QDrift(hamiltonian, time, n=2, seed=seed)
            return qp.state()

        expected_decomp = _sample_decomposition(coeffs, ops, time, n=2, seed=seed)

        initial_state = torch.tensor([1.0, 0.0, 0.0, 0.0], dtype=torch.complex128)

        expected_state = (
            reduce(
                lambda x, y: x @ y,
                [qp.matrix(op, wire_order=[0, 1]) for op in expected_decomp[::-1]],
            )
            @ initial_state
        )
        state = circ(time)

        assert allclose(expected_state, state)


    @pytest.mark.autograd
    def test_error_gradient_workflow_autograd(self):
        """Test that an error is raised if we require a gradient of QDrift with respect to hamiltonian coefficients."""
        time = qnp.array(1.5)
        coeffs = qnp.array([1.23, -0.45], requires_grad=True)

        terms = [qp.PauliX(0), qp.PauliZ(0)]
        dev = qp.device("flagquantum.qubit", wires=1)

        @qp.qnode(dev)
        def circ(time, coeffs):
            h = qp.dot(coeffs, terms)
            qp.QDrift(h, time, n=3)
            return qp.expval(qp.Hadamard(0))

        msg = "The QDrift template currently doesn't support differentiation through the coefficients of the input Hamiltonian."
        with pytest.raises(QuantumFunctionError, match=msg):
            qp.grad(circ)(time, coeffs)


    @pytest.mark.torch
    def test_error_gradient_workflow_torch(self):
        """Test that an error is raised if we require a gradient of QDrift with respect to hamiltonian coefficients."""
        import torch

        time = torch.tensor(1.5, dtype=torch.complex128, requires_grad=True)
        coeffs = torch.tensor([1.23, -0.45], dtype=torch.complex128, requires_grad=True)

        terms = [qp.PauliX(0), qp.PauliZ(0)]
        dev = qp.device("flagquantum.qubit", wires=1)

        @qp.qnode(dev)
        def circ(time, coeffs):
            h = qp.dot(coeffs, terms)
            qp.QDrift(h, time, n=3)
            return qp.expval(qp.Hadamard(0))

        msg = "The QDrift template currently doesn't support differentiation through the coefficients of the input Hamiltonian."
        with pytest.raises(QuantumFunctionError, match=msg):
            res_circ = circ(time, coeffs)
            res_circ.backward()


    @pytest.mark.autograd
    @pytest.mark.parametrize("n", (1, 5, 10))
    def test_autograd_gradient(self, n, seed):
        """Test that the gradient is computed correctly"""
        time = qnp.array(1.5)
        coeffs = qnp.array([1.23, -0.45], requires_grad=False)
        terms = [qp.PauliX(0), qp.PauliZ(0)]

        dev = qp.device("flagquantum.qubit", wires=1)

        @qp.qnode(dev)
        def circ(time, coeffs):
            h = qp.dot(coeffs, terms)
            qp.QDrift(h, time, n=n, seed=seed)
            return qp.expval(qp.Hadamard(0))

        @qp.qnode(dev)
        def reference_circ(time, coeffs):
            decomp = _sample_decomposition(coeffs, terms, time, n, seed)

            for op in decomp:
                qp.apply(op)

            return qp.expval(qp.Hadamard(0))

        measured_grad = qp.grad(circ)(time, coeffs)
        reference_grad = qp.grad(reference_circ)(time, coeffs)
        assert allclose(measured_grad, reference_grad)


    @pytest.mark.torch
    @pytest.mark.parametrize("n", (1, 5, 10))
    def test_torch_gradient(self, n, seed):
        """Test that the gradient is computed correctly using torch"""
        import torch

        time = torch.tensor(1.5, dtype=torch.complex128, requires_grad=True)
        coeffs = torch.tensor([1.23, -0.45], dtype=torch.complex128, requires_grad=False)
        ref_time = torch.tensor(1.5, dtype=torch.complex128, requires_grad=True)
        ref_coeffs = torch.tensor([1.23, -0.45], dtype=torch.complex128, requires_grad=False)
        terms = [qp.PauliX(0), qp.PauliZ(0)]

        dev = qp.device("flagquantum.qubit", wires=1)

        @qp.qnode(dev)
        def circ(time, coeffs):
            h = qp.dot(coeffs, terms)
            qp.QDrift(h, time, n=n, seed=seed)
            return qp.expval(qp.Hadamard(0))

        @qp.qnode(dev)
        def reference_circ(time, coeffs):
            decomp = _sample_decomposition(coeffs, terms, time, n, seed)

            for op in decomp:
                qp.apply(op)

            return qp.expval(qp.Hadamard(0))

        res_circ = circ(time, coeffs)
        res_circ.backward()
        measured_grad = time.grad

        ref_circ = reference_circ(ref_time, ref_coeffs)
        ref_circ.backward()
        reference_grad = ref_time.grad

        assert allclose(measured_grad, reference_grad)


    @pytest.mark.jax
    @pytest.mark.parametrize("n", (1, 5, 10))
    def test_jax_gradient(self, n, seed):
        """Test that the gradient is computed correctly using jax"""
        import jax
        from jax import numpy as jnp

        time = jnp.array(1.5)
        coeffs = jnp.array([1.23, -0.45])
        terms = [qp.PauliX(0), qp.PauliZ(0)]

        dev = qp.device("flagquantum.qubit", wires=1)

        @qp.qnode(dev)
        def circ(time, coeffs):
            h = qp.dot(coeffs, terms)
            qp.QDrift(h, time, n=n, seed=seed)
            return qp.expval(qp.Hadamard(0))

        @qp.qnode(dev)
        def reference_circ(time, coeffs):
            decomp = _sample_decomposition(coeffs, terms, time, n, seed)

            for op in decomp:
                qp.apply(op)

            return qp.expval(qp.Hadamard(0))

        measured_grad = jax.grad(circ, argnums=[0])(time, coeffs)
        reference_grad = jax.grad(reference_circ, argnums=[0])(time, coeffs)
        assert allclose(measured_grad, reference_grad)
