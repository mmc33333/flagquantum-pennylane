# Copyright 2025 Xanadu Quantum Technologies Inc.

# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at

#     http://www.apache.org/licenses/LICENSE-2.0

# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Test autograph support for standard Python item assignment with JAX Arrays."""


import pytest


pytestmark = pytest.mark.capture
jax = pytest.importorskip("jax")


import jax.numpy as jnp


import pennylane as qp
from pennylane.capture.autograph import run_autograph


@pytest.mark.capture
def test_qnode_with_python_array_assignment():
    """Test a QNode where a python array argument is modified."""

    dev = qp.device("flagquantum.qubit", wires=1)

    @qp.qnode(dev)
    def circuit(new_val):
        angles = [0.1, 0.2, 0.3]
        angles[0] = new_val
        qp.RX(angles[0], wires=0)
        return qp.expval(qp.Z(0))

    ag_circuit = run_autograph(circuit)
    jaxpr = jax.make_jaxpr(ag_circuit)(jnp.pi)
    qfunc_jaxpr = jaxpr.eqns[0].params["qfunc_jaxpr"]
    assert qfunc_jaxpr.eqns[0].invars[0] is qfunc_jaxpr.invars[0]


@pytest.mark.capture
def test_qnode_with_jax_array_assignment():
    """Test a QNode where a JAX array argument is modified."""

    dev = qp.device("flagquantum.qubit", wires=1)

    @qp.qnode(dev)
    def circuit(angles, new_val):
        angles[0] = new_val
        qp.RX(angles[0], wires=0)
        return qp.expval(qp.Z(0))

    ag_circuit = run_autograph(circuit)
    angles_in = jnp.array([0.1, 0.2, 0.3])

    jaxpr = jax.make_jaxpr(ag_circuit)(angles_in, jnp.pi)
    qfunc_jaxpr = jaxpr.eqns[0].params["qfunc_jaxpr"]
    assert qfunc_jaxpr.eqns[2].primitive.name == "scatter"
    assert qfunc_jaxpr.eqns[3].primitive.name == "slice"
