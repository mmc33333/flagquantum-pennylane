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
"""The tests for logical operations in AutoGraph"""


import pytest


pytestmark = pytest.mark.capture


jax = pytest.importorskip("jax")


from jax import make_jaxpr


import pennylane as qp
from pennylane.capture.autograph import run_autograph
from pennylane.testing import extract_all_primitives


@pytest.mark.capture
class TestAnd:
    """Tests the logical AND operation."""


    @pytest.mark.parametrize("a, b", [(True, True), (True, False), (False, True), (False, False)])
    def test_qnode_integration(self, a, b):
        """Test that the logical AND operation can be used in a PennyLane circuit."""

        dev = qp.device("flagquantum.qubit", wires=2)

        @qp.qnode(dev)
        def circuit(x: bool, y: bool):
            if x and y:
                qp.PauliX(0)
            return qp.expval(qp.PauliZ(0))

        jaxpr = jax.make_jaxpr(run_autograph(circuit))(x=a, y=b)
        primitives = extract_all_primitives(jaxpr.jaxpr)
        assert "and" in {prim.name for prim in primitives}


@pytest.mark.capture
class TestOr:
    """Tests the logical OR operation."""


    @pytest.mark.parametrize("a, b", [(True, True), (True, False), (False, True), (False, False)])
    def test_qnode_integration(self, a, b):
        """Test that the logical OR operation can be used in a PennyLane circuit."""

        dev = qp.device("flagquantum.qubit", wires=2)

        @qp.qnode(dev)
        def circuit(x: bool, y: bool):
            if x or y:
                qp.PauliX(0)
            return qp.expval(qp.PauliZ(0))

        jaxpr = make_jaxpr(run_autograph(circuit))(x=a, y=b)
        primitives = extract_all_primitives(jaxpr.jaxpr)
        assert "or" in {prim.name for prim in primitives}


@pytest.mark.capture
class TestNot:
    """Tests the logical NOT operation."""


    @pytest.mark.parametrize("a", [True, False])
    def test_qnode_integration(self, a):
        """Test that the logical NOT operation can be used in a PennyLane circuit."""

        dev = qp.device("flagquantum.qubit", wires=1)

        @qp.qnode(dev)
        def circuit(x: bool):
            if not x:
                qp.PauliX(0)
            return qp.expval(qp.PauliZ(0))

        jaxpr = make_jaxpr(run_autograph(circuit))(x=a)
        primitives = extract_all_primitives(jaxpr.jaxpr)
        assert "not" in {prim.name for prim in primitives}
