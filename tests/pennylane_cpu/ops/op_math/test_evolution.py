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
"""Unit tests for the ``Evolution`` operator."""


import pytest
from scipy.linalg import expm


import pennylane as qp
from pennylane import numpy as np


from pennylane.ops.op_math import Evolution, Exp


class TestEvolution:  # pylint: disable=too-many-public-methods
    """Test Evolution(Exp) class that takes a parameter x and a generator G and defines an evolution exp(ixG)"""


    @pytest.mark.autograd
    def test_sum_generator_default_gradient(self):
        """Backprop gradient of evolve over a composite (Sum) generator with
        scalar coefficients must match a dense matrix-exponential reference.
        Previously this path silently produced an incorrect matrix and gradient."""

        t = np.array(0.123, requires_grad=True)

        base = 0.5 * qp.X(0) + 0.7 * qp.Z(0)
        dev = qp.device("flagquantum.qubit", wires=1)

        @qp.qnode(dev)
        def circuit(t):
            Evolution(base, t)
            return qp.expval(qp.Z(0))

        h_mat = qp.matrix(base, wire_order=[0])
        z_mat = qp.matrix(qp.Z(0), wire_order=[0])
        psi0 = np.array([1.0, 0.0], dtype=complex)
        res = circuit(t)
        grad_res = qp.grad(circuit)(t)

        def ref(tv):
            u = expm(-1j * tv * h_mat)
            psi = u @ psi0
            return np.real(np.conj(psi) @ z_mat @ psi)

        eps = 1e-6
        ref_res = ref(t)
        ref_grad = (ref(t + eps) - ref(t - eps)) / (2 * eps)

        assert qp.math.allclose(res, ref_res)
        assert qp.math.allclose(grad_res, ref_grad, atol=1e-5)


    @pytest.mark.autograd
    def test_qaoa_evolve_matches_approx_time_evolution(self):
        """Reproduces the originally reported QAOA workflow at [sc-119491]: a multi-layer QAOA circuit
        built from ``qp.evolve`` of ``Sum`` cost/mixer Hamiltonians silently gave
        wrong forward values and gradients under the default differentiation path,
        diverging during optimization. ``ApproxTimeEvolution(H, t, n=1)`` (the
        workaround at [sc-119491]) is exact here because the terms within each cost/mixer block
        commute, so it is used as the reference for both value and gradient.
        More context about QAOA can be found at https://pennylane.ai/demos/tutorial_qaoa_intro
        """
        edges = [[0, 1], [1, 2], [0, 2], [2, 3]]
        wires = sorted({w for edge in edges for w in edge})
        num_wires = len(wires)

        cost_terms = []
        for i, j in edges:
            cost_terms += [0.75 * (qp.Z(i) @ qp.Z(j)), 0.75 * qp.Z(i), 0.75 * qp.Z(j)]
        cost_terms += [-1.0 * qp.Z(w) for w in wires]
        cost_ham = qp.sum(*cost_terms)
        mixer_ham = qp.sum(*(qp.X(w) for w in wires))

        dev = qp.device("flagquantum.qubit", wires=num_wires)

        @qp.qnode(dev)
        def circuit_evolve(params):
            for w in range(num_wires):
                qp.Hadamard(wires=w)
            for gamma, beta in params:
                qp.evolve(cost_ham, gamma)
                qp.evolve(mixer_ham, beta)
            return qp.expval(cost_ham)

        @qp.qnode(dev)
        def circuit_ate(params):  # ate: ApproxTimeEvolution; happens to be exact here
            for w in range(num_wires):
                qp.Hadamard(wires=w)
            for gamma, beta in params:
                qp.ApproxTimeEvolution(cost_ham, gamma, n=1)
                qp.ApproxTimeEvolution(mixer_ham, beta, n=1)
            return qp.expval(cost_ham)

        params = np.array([[0.5, 0.5] for _ in range(4)], requires_grad=True)

        assert qp.math.allclose(circuit_evolve(params), circuit_ate(params))
        assert qp.math.allclose(qp.grad(circuit_evolve)(params), qp.grad(circuit_ate)(params))


    @pytest.mark.jax
    def test_parameter_shift_gradient_matches_jax(self):
        import jax

        dev = qp.device("flagquantum.qubit", wires=2)
        base = qp.PauliX(0)
        x = np.array(1.234)

        @qp.qnode(dev, diff_method=qp.gradients.param_shift)
        def circ_param_shift(x):
            Evolution(base, -0.5 * x)
            return qp.expval(qp.PauliZ(0))

        @qp.qnode(qp.device("flagquantum.qubit"), interface="jax")
        def circ(x):
            Evolution(qp.PauliX(0), -0.5 * x)
            return qp.expval(qp.PauliZ(0))

        grad_param_shift = qp.grad(circ_param_shift)(x)
        grad = jax.grad(circ)(x)

        assert qp.math.allclose(grad, grad_param_shift)
