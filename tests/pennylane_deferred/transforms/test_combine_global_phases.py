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


import pytest


import pennylane as qp
from pennylane.transforms import combine_global_phases


@pytest.mark.catalyst
def test_catalyst_integration():
    """Test that combine_global_phases works with catalyst."""

    assert combine_global_phases.pass_name == "combine-global-phases"

    n = 3
    dev = qp.device("null.qubit", wires=n)

    @qp.qjit(capture=True)
    @qp.transforms.combine_global_phases
    @qp.qnode(dev)
    def circuit():
        qp.GlobalPhase(0.1)
        qp.X(n - 1)
        qp.GlobalPhase(0.1)
        qp.H(n - 2)
        qp.GlobalPhase(0.1)
        qp.GlobalPhase(0.1)

        return qp.expval(qp.Z(0))

    specs = qp.specs(circuit)()
    assert specs.resources.quantum_operations["GlobalPhase"] == 1
