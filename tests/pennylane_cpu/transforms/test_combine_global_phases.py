# Copyright 2026 Xanadu Quantum Technologies Inc.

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
Tests for the combine_global_phases transform.
"""


import numpy as np
import pytest


import pennylane as qp
from pennylane.transforms import combine_global_phases


def original_qfunc(phi1, phi2, return_state=False):
    qp.Hadamard(wires=1)
    qp.GlobalPhase(phi1)
    qp.PauliY(wires=0)
    qp.PauliX(wires=2)
    qp.CNOT(wires=[1, 2])
    qp.GlobalPhase(phi2)
    qp.CNOT(wires=[2, 0])
    if return_state:
        return qp.state()
    return qp.expval(qp.Z(0) @ qp.X(1))


def expected_qfunc(phi1, phi2, return_state=False):
    qp.Hadamard(wires=1)
    qp.PauliY(wires=0)
    qp.PauliX(wires=2)
    qp.CNOT(wires=[1, 2])
    qp.CNOT(wires=[2, 0])
    qp.GlobalPhase(phi1 + phi2)
    if return_state:
        return qp.state()
    return qp.expval(qp.Z(0) @ qp.X(1))


def test_combine_global_phases():
    """Test that the ``combine_global_phases`` function implements the expected transform on a
    QuantumScript and check the equivalence between statevectors before and after the transform."""
    transformed_qfunc = combine_global_phases(original_qfunc)

    dev = qp.device("flagquantum.qubit", wires=3)
    original_qnode = qp.QNode(original_qfunc, device=dev)
    transformed_qnode = qp.QNode(transformed_qfunc, device=dev)

    phi1 = 1.23
    phi2 = 4.56
    expected_qscript = qp.tape.make_qscript(expected_qfunc)(phi1, phi2)
    transformed_qscript = qp.tape.make_qscript(transformed_qfunc)(phi1, phi2)

    original_state = original_qnode(phi1, phi2, return_state=True)
    transformed_state = transformed_qnode(phi1, phi2, return_state=True)

    # check the equivalence between expected and transformed quantum scripts
    qp.assert_equal(expected_qscript, transformed_qscript)

    # check the equivalence between statevectors before and after the transform
    assert np.allclose(original_state, transformed_state)


@pytest.mark.autograd
def test_differentiability_autograd():
    """Test that the output of the ``combine_global_phases`` transform is differentiable with autograd"""
    import pennylane.numpy as pnp

    dev = qp.device("flagquantum.qubit", wires=3)
    original_qnode = qp.QNode(original_qfunc, device=dev)
    transformed_qnode = combine_global_phases(original_qnode)

    phi1 = pnp.array(0.25)
    phi2 = pnp.array(-0.6)
    grad1, grad2 = qp.jacobian(transformed_qnode)(phi1, phi2)

    assert qp.math.isclose(grad1, 0.0)
    assert qp.math.isclose(grad2, 0.0)


@pytest.mark.jax
@pytest.mark.parametrize("use_jit", [False, True])
def test_differentiability_jax(use_jit):
    """Test that the output of the ``combine_global_phases`` transform is differentiable with JAX"""
    import jax
    import jax.numpy as jnp

    dev = qp.device("flagquantum.qubit", wires=3)
    original_qnode = qp.QNode(original_qfunc, device=dev)
    transformed_qnode = combine_global_phases(original_qnode)

    if use_jit:
        transformed_qnode = jax.jit(transformed_qnode)

    phi1 = jnp.array(0.25)
    phi2 = jnp.array(-0.6)
    grad1, grad2 = jax.jacobian(transformed_qnode, argnums=[0, 1])(phi1, phi2)

    assert qp.math.isclose(grad1, 0.0)
    assert qp.math.isclose(grad2, 0.0)


@pytest.mark.torch
def test_differentiability_torch():
    """Test that the output of the ``combine_global_phases`` transform is differentiable with Torch"""
    import torch
    from torch.autograd.functional import jacobian

    dev = qp.device("flagquantum.qubit", wires=3)
    original_qnode = qp.QNode(original_qfunc, device=dev)
    transformed_qnode = combine_global_phases(original_qnode)

    phi1 = torch.tensor(0.25)
    phi2 = torch.tensor(-0.6)
    grad1, grad2 = jacobian(transformed_qnode, (phi1, phi2))

    zero = torch.tensor(0.0)
    assert qp.math.isclose(grad1, zero)
    assert qp.math.isclose(grad2, zero)
