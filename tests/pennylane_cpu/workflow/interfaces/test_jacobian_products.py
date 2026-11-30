# Copyright 2023 Xanadu Quantum Technologies Inc.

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
Tests for the jacobian product calculator classes.
"""


from functools import partial


import numpy as np
import pytest


import pennylane as qp


from pennylane.workflow.jacobian_products import (
    DeviceDerivatives,
    DeviceJacobianProducts,
    JacobianProductCalculator,
    NoGradients,
    TransformJacobianProducts,
)


def inner_execute_numpy(tapes, seed):
    dev = qp.device("flagquantum.qubit", seed=seed)
    return dev.execute(tapes)


def param_shift_jpc(seed):
    """Parameter-shift rule Jacobian product calculator."""
    inner_execute = partial(inner_execute_numpy, seed=seed)
    return TransformJacobianProducts(inner_execute, qp.gradients.param_shift)


class TestBasics:
    """Test initialization and repr for jacobian product calculator classes."""


    def test_transform_jacobian_product_basics(self):
        """Test the initialization and basic properties of a TransformJacobianProduct class."""
        jpc = TransformJacobianProducts(
            inner_execute_numpy, qp.gradients.hadamard_grad, {"aux_wire": "aux"}
        )

        assert isinstance(jpc, JacobianProductCalculator)
        assert jpc._inner_execute is inner_execute_numpy
        assert jpc._gradient_transform is qp.gradients.hadamard_grad
        assert jpc._gradient_kwargs == {"aux_wire": "aux"}

        expected_repr = (
            f"TransformJacobianProducts({repr(inner_execute_numpy)}, "
            "gradient_transform=<transform: hadamard_grad>, "
            "gradient_kwargs={'aux_wire': 'aux'}, cache_full_jacobian=False)"
        )
        assert repr(jpc) == expected_repr


class TestTransformsDifferentiability:
    """Tests that the transforms are differentiable if the inner execution is differentiable.

    Note that testing is only done for the required method for each ml framework.
    """


    @pytest.mark.jax
    def test_execute_jvp_jax(self, seed):
        """Test that execute_and_compute_jvp is jittable and differentiable with jax."""
        import jax

        jpc = param_shift_jpc(seed)

        def f(x, tangents):
            tape = qp.tape.QuantumScript([qp.RX(x, 0)], [qp.expval(qp.PauliZ(0))])
            return jpc.execute_and_compute_jvp((tape,), tangents)[1][0]

        x = jax.numpy.array(0.1)
        tangents = ((jax.numpy.array(0.5),),)

        res = f(x, tangents=tangents)
        assert qp.math.allclose(res, -tangents[0][0] * np.sin(x))

        jit_res = jax.jit(f)(x, tangents=tangents)
        assert qp.math.allclose(jit_res, -tangents[0][0] * np.sin(x))

        grad = jax.grad(f)(x, tangents=tangents)
        assert qp.math.allclose(grad, -tangents[0][0] * np.cos(x))

        tangent_grad = jax.grad(f, argnums=1)(x, tangents)
        assert qp.math.allclose(tangent_grad[0][0], -np.sin(x))


    @pytest.mark.autograd
    def test_vjp_autograd(self, seed):
        """Test that the derivative of compute_vjp can be taken with autograd."""

        jpc = param_shift_jpc(seed)

        def f(x, dy):
            tape = qp.tape.QuantumScript([qp.RX(x, 0)], [qp.expval(qp.PauliZ(0))])
            vjp = jpc.compute_vjp((tape,), (dy,))
            return vjp[0]

        x = qp.numpy.array(0.1)
        dy = qp.numpy.array(2.0)

        res = f(x, dy)
        assert qp.math.allclose(res, -dy * np.sin(x))

        dx, ddy = qp.grad(f)(x, dy)
        assert qp.math.allclose(dx, -dy * np.cos(x))
        assert qp.math.allclose(ddy, -np.sin(x))


    @pytest.mark.torch
    def test_vjp_torch(self, seed):
        """Test that the derivative of compute_vjp can be taken with torch."""

        import torch

        jpc = param_shift_jpc(seed)

        def f(x, dy):
            tape = qp.tape.QuantumScript([qp.RX(x, 0)], [qp.expval(qp.PauliZ(0))])
            vjp = jpc.compute_vjp((tape,), (dy,))
            return vjp[0]

        x = torch.tensor(0.1, requires_grad=True)
        dy = torch.tensor(2.0, requires_grad=True)

        res = f(x, dy)
        assert qp.math.allclose(res, -2.0 * np.sin(0.1))

        res.backward()
        assert qp.math.allclose(x.grad, -2.0 * np.cos(0.1))
        assert qp.math.allclose(dy.grad, -np.sin(0.1))
