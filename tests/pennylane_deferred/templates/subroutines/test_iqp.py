# Copyright 2018-2025 Xanadu Quantum Technologies Inc.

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
Unit tests for the :func:`pennylane.template.subroutines.iqp` class.
"""


import pytest


import pennylane as qp


def test_lower_to_mlir():
    """Test that IQP can be lowered to MLIR through ``qjit``."""
    pytest.importorskip("catalyst")

    @qp.qjit(capture=True, target="mlir")
    @qp.qnode(qp.device("lightning.qubit", wires=2))
    def circuit():
        qp.IQP([0.1, 0.2], wires=[0, 1], pattern=[[[0]], [[1]]], spin_sym=False)
        return qp.state()

    resources = qp.specs(circuit, level=0)()["resources"]
    assert resources.counts == {"IQP": 1}
