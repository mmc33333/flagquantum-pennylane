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
"""Unit tests for the mid_measure module"""


import pytest


import pennylane as qp


@pytest.mark.catalyst
def test_measure_catalyst_dispatch():
    """Test that qp.measure can be used with qjit and capture disabled."""

    pytest.importorskip("catalyst")

    @qp.qjit
    @qp.qnode(qp.device("lightning.qubit", wires=2))
    def c():
        qp.X(0)
        m = qp.measure(0, reset=True, postselect=True)

        def f():
            qp.X(1)

        qp.cond(m, f)()

        return qp.expval(qp.Z(0)), qp.expval(qp.Z(1))

    z0, z1 = c()

    assert qp.math.allclose(z0, 1)
    assert qp.math.allclose(z1, -1)
