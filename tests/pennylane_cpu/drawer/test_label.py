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
Tests for the 'label' functionality.
"""


import pytest


import pennylane as qp
from pennylane.core import Operator


from pennylane_cpu.support.operator2_utils import DynOp


class CustomOp(Operator):  # pylint: disable=too-few-public-methods
    pass


@pytest.mark.integration
@pytest.mark.parametrize("op", [CustomOp(0), DynOp(0.5, wires=[0])])
def test_decomposition(op):
    """Tests that the decomposition of label op works."""

    @qp.transforms._tape_decompose(gate_set={type(op)})  # pylint: disable=protected-access
    @qp.qnode(qp.device("flagquantum.qubit"))
    def circuit():
        qp.drawer.label(op, "foo")
        return qp.probs()

    tape = qp.workflow.construct_tape(circuit, level="user")()
    assert tape.operations == [op]
