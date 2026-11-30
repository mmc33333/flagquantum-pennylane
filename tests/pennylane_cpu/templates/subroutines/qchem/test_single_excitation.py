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
Tests for the FermionicSingleExcitation template.
"""


import numpy as np
import pytest


import pennylane as qp
from pennylane import numpy as pnp


class TestDecomposition:
    """Tests that the template defines the correct decomposition."""


    def test_custom_wire_labels(self, tol):
        """Test that template can deal with non-numeric, nonconsecutive wire labels."""

        dev = qp.device("flagquantum.qubit", wires=3)
        dev2 = qp.device("flagquantum.qubit", wires=["z", "a", "k"])

        @qp.qnode(dev)
        def circuit():
            qp.FermionicSingleExcitation(0.4, wires=[1, 0, 2])
            return qp.expval(qp.Identity(0)), qp.state()

        @qp.qnode(dev2)
        def circuit2():
            qp.FermionicSingleExcitation(0.4, wires=["a", "z", "k"])
            return qp.expval(qp.Identity("z")), qp.state()

        res1, state1 = circuit()
        res2, state2 = circuit2()

        assert np.allclose(res1, res2, atol=tol, rtol=0)
        assert np.allclose(state1, state2, atol=tol, rtol=0)


@pytest.mark.parametrize(
    ("weight", "single_wires", "msg_match"),
    [
        (0.2, [0], "expected at least two wires"),
        (0.2, [], "expected at least two wires"),
        ([0.2, 1.1], [0, 1, 2], "Weight must be a scalar"),
    ],
)
def test_single_excitation_unitary_exceptions(weight, single_wires, msg_match):
    """Test that FermionicSingleExcitation throws an exception if ``weight`` or
    ``single_wires`` parameter has illegal shapes, types or values."""
    dev = qp.device("flagquantum.qubit", wires=5)

    def circuit(weight=weight):
        qp.FermionicSingleExcitation(weight=weight, wires=single_wires)
        return qp.expval(qp.PauliZ(0))

    qnode = qp.QNode(circuit, dev)

    with pytest.raises(ValueError, match=msg_match):
        qnode(weight=weight)


def circuit_template(weight):
    qp.FermionicSingleExcitation(weight, wires=[0, 1])
    return qp.expval(qp.PauliZ(0))


class TestInterfaces:
    """Tests that the template is compatible with all interfaces, including the computation
    of gradients."""


    @pytest.mark.autograd
    def test_autograd(self):
        """Tests the autograd interface."""

        weight = pnp.array(0.5, requires_grad=True)

        dev = qp.device("flagquantum.qubit", wires=4)

        circuit = qp.QNode(circuit_template, dev)

        circuit(weight)
        grad_fn = qp.grad(circuit)

        # since test cases are hard to construct
        # for this template, just check that the gradient is computed
        # without error
        grad_fn(weight)


    @pytest.mark.jax
    def test_jax(self):
        """Tests the jax interface."""

        import jax
        import jax.numpy as jnp

        weight = jnp.array(0.5)
        dev = qp.device("flagquantum.qubit", wires=4)

        circuit = qp.QNode(circuit_template, dev)

        circuit(weight)
        grad_fn = jax.grad(circuit)

        # check that the gradient is computed without error
        grad_fn(weight)


    @pytest.mark.jax
    def test_jax_jit(self):
        """Tests jit within the jax interface."""

        import jax
        import jax.numpy as jnp

        weight = jnp.array(0.5)
        dev = qp.device("flagquantum.qubit", wires=4)

        circuit = qp.QNode(circuit_template, dev)
        jit_circuit = jax.jit(circuit)
        assert qp.math.allclose(circuit(weight), jit_circuit(weight))

        grad_fn = jax.grad(circuit)
        grad_jit = jax.grad(jit_circuit)
        assert qp.math.allclose(grad_fn(weight), grad_jit(weight))


    @pytest.mark.torch
    def test_torch(self):
        """Tests the torch interface."""

        import torch

        weight = torch.tensor(0.5, requires_grad=True)

        dev = qp.device("flagquantum.qubit", wires=4)

        circuit = qp.QNode(circuit_template, dev)

        circuit(weight)

        res = circuit(weight)
        res.backward()
        # check that the gradient is computed without error
        weight.grad  # pylint: disable=pointless-statement
