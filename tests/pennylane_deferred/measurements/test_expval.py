# Copyright 2018-2020 Xanadu Quantum Technologies Inc.

# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at

#     http://www.apache.org/licenses/LICENSE-2.0

# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Unit tests for the expval module"""


import pytest


import pennylane as qp


def test_expval_identity_nowires_LQ():
    """Test that attempting to measure qp.Identity() with no wires raises an explicit error in lightning.qubit"""

    # temporary solution to merge https://github.com/PennyLaneAI/pennylane/pull/5106
    @qp.qnode(qp.device("lightning.qubit", wires=[0]))
    def qnode():
        return qp.expval(qp.Identity())

    with pytest.raises(NotImplementedError, match="Expectation values of qp.Identity()"):
        _ = qnode()
