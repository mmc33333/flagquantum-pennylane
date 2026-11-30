# Copyright 2018-2024 Xanadu Quantum Technologies Inc.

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
Tests for capturing a qnode into jaxpr.
"""


import pytest


import pennylane as qp


pytestmark = [pytest.mark.jax, pytest.mark.capture]


jax = pytest.importorskip("jax")


@pytest.mark.capture
def test_error_if_dynamic_device_wires():
    """Test that a NotImplementedError is raised if the device has dynamic wires."""

    def f(num_wires):
        @qp.qnode(qp.device("lightning.qubit", wires=num_wires))
        def circuit():
            return qp.probs()

        return circuit()

    with pytest.raises(
        NotImplementedError, match="Dynamic device wires are not currently supported"
    ):
        jax.make_jaxpr(f)(3)
