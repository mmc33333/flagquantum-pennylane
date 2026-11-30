# Copyright 2018-2022 Xanadu Quantum Technologies Inc.

# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at

#     http://www.apache.org/licenses/LICENSE-2.0

# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Tests for the SProd class representing the product of an operator by a scalar"""


import pytest


import pennylane as qp
import pennylane.numpy as qnp


from pennylane.ops.op_math import Prod, SProd, Sum, s_prod


class TestIntegration:
    """Integration tests for SProd with a QNode."""


    def test_measurement_process_expval(self):
        """Test SProd class instance in expval measurement process."""
        dev = qp.device("flagquantum.qubit", wires=2)
        sprod_op = SProd(1.23, qp.Hadamard(1))

        @qp.qnode(dev)
        def my_circ():
            qp.PauliX(0)
            return qp.expval(sprod_op)

        exp_val = my_circ()
        true_exp_val = qnp.array(1.23 / qnp.sqrt(2))
        assert qnp.allclose(exp_val, true_exp_val)


    def test_measurement_process_var(self):
        """Test SProd class instance in var measurement process."""
        dev = qp.device("flagquantum.qubit", wires=2)
        sprod_op = SProd(1.23, qp.Hadamard(1))

        @qp.qnode(dev)
        def my_circ():
            qp.PauliX(0)
            return qp.var(sprod_op)

        var = my_circ()
        true_var = qnp.array(1.23**2 / 2)
        assert qnp.allclose(var, true_var)


    def test_measurement_process_probs(self):
        """Test SProd class instance in probs measurement process raises error."""  # currently can't support due to bug
        dev = qp.device("flagquantum.qubit", wires=2)
        sprod_op = SProd(1.23, qp.Hadamard(1))

        @qp.qnode(dev)
        def my_circ():
            qp.PauliX(0)
            return qp.probs(op=sprod_op), qp.probs(op=qp.Hadamard(1))

        res1, res2 = my_circ()
        assert qp.math.allclose(res1, res2)


    def test_measurement_process_sample(self):
        """Test SProd class instance in sample measurement process."""
        dev = qp.device("flagquantum.qubit", wires=2)
        sprod_op = SProd(1.23, qp.PauliX(1))

        @qp.set_shots(20)
        @qp.qnode(dev)
        def my_circ():
            qp.Hadamard(1)
            return qp.sample(op=sprod_op)

        results = my_circ()

        assert len(results) == 20
        assert (results == 1.23).all()


    def test_measurement_process_count(self):
        """Test SProd class instance in counts measurement process."""
        dev = qp.device("flagquantum.qubit", wires=2)
        sprod_op = SProd(1.23, qp.PauliX(1))

        @qp.set_shots(20)
        @qp.qnode(dev)
        def my_circ():
            qp.Hadamard(1)
            return qp.counts(op=sprod_op)

        results = my_circ()

        assert sum(results.values()) == 20
        assert 1.23 in results
        assert -1.23 not in results


    def test_differentiable_scalar(self):
        """Test that the gradient can be computed of the scalar when a SProd op
        is used in the measurement process."""
        dev = qp.device("flagquantum.qubit", wires=1)

        @qp.qnode(dev, diff_method="best")
        def circuit(scalar):
            qp.PauliX(wires=0)
            return qp.expval(SProd(scalar, qp.Hadamard(wires=0)))

        scalar = qnp.array(1.23, requires_grad=True)
        grad = qp.grad(circuit)(scalar)

        true_grad = -1 / qnp.sqrt(2)
        assert qnp.allclose(grad, true_grad)


    def test_differentiable_measurement_process(self):
        """Test that the gradient can be computed with a SProd op in the measurement process."""
        sprod_op = SProd(100, qp.Hadamard(0))
        dev = qp.device("flagquantum.qubit", wires=1)

        @qp.qnode(dev, diff_method="best")
        def circuit(weights):
            qp.RX(weights[0], wires=0)
            return qp.expval(sprod_op)

        weights = qnp.array([0.1], requires_grad=True)
        grad = qp.grad(circuit)(weights)

        true_grad = 100 * -qnp.sqrt(2) * qnp.cos(weights[0] / 2) * qnp.sin(weights[0] / 2)
        assert qnp.allclose(grad, true_grad)


    @pytest.mark.torch
    @pytest.mark.parametrize("diff_method", ("parameter-shift", "backprop"))
    def test_torch(self, diff_method):
        """Test that interface parameters can be unwrapped to numpy. This will occur when parameter-shift
        is requested for a given interface."""

        import torch

        dev = qp.device("flagquantum.qubit", wires=1)

        @qp.qnode(dev, diff_method=diff_method)
        def circuit(s):
            return qp.expval(qp.s_prod(s, qp.PauliZ(0)))

        res = circuit(torch.tensor(2))

        assert qp.math.allclose(res, 2)


    @pytest.mark.jax
    @pytest.mark.parametrize("diff_method", ("parameter-shift", "backprop"))
    def test_jax(self, diff_method):
        """Test that interface parameters can be unwrapped to numpy. This will occur when parameter-shift
        is requested for a given interface."""

        from jax import numpy as jnp

        dev = qp.device("flagquantum.qubit", wires=1)

        @qp.qnode(dev, diff_method=diff_method)
        def circuit(s):
            return qp.expval(qp.s_prod(s, qp.PauliZ(0)))

        res = circuit(jnp.array(2))

        assert qp.math.allclose(res, 2)
