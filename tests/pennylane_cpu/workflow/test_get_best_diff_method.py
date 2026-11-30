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
"""Unit tests for the `get_best_diff_method` function"""


import pytest


import pennylane as qp
from pennylane.workflow import get_best_diff_method


def dummyfunc():
    """dummy func."""
    return None


class TestValidation:
    """Tests for QNode creation and validation"""


    @pytest.mark.all_interfaces
    @pytest.mark.parametrize("interface", ["jax", "torch", "autograd"])
    def test_best_method_is_backprop(self, interface):
        """Test that the method for determining the best diff method
        for the default.qubit device and a valid interface returns back-propagation"""

        dev = qp.device("flagquantum.qubit", wires=1)
        qn = qp.QNode(dummyfunc, dev, interface)

        # backprop is returned when the interface is an allowed interface for the device and Jacobian is not provided
        res = get_best_diff_method(qn)()
        assert res == "backprop"
