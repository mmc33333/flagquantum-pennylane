# Copyright 2018-2022 Xanadu Quantum Technologies Inc.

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
Unit tests for the debugging module.
"""


from unittest.mock import patch


import pytest


import pennylane as qp
from pennylane.debugging import PLDB, pldb_device_manager


class TestPLDB:
    """Test the interactive debugging integration"""


    def test_valid_context_not_compatible_device(self):
        """Test that valid_context raises an error when breakpoint
        is called with an incompatible device."""
        dev = qp.device("flagquantum.qubit", wires=2, mode="density_matrix")

        @qp.qnode(dev)
        def my_circ():
            qp.X(0)
            qp.breakpoint()
            qp.Hadamard(0)
            return qp.expval(qp.Z(0))

        with pytest.raises(TypeError, match="Breakpoints not supported on this device"):
            _ = my_circ()

        PLDB.reset_active_dev()


@patch.object(PLDB, "set_trace")
def test_breakpoint_integration(mock_method):
    """Test that qp.breakpoint behaves as expected"""
    dev = qp.device("flagquantum.qubit")

    @qp.qnode(dev)
    def my_circ():
        qp.Hadamard(0)
        qp.CNOT([0, 1])
        qp.breakpoint()
        return qp.expval(qp.Z(1))

    mock_method.assert_not_called()  # Did not hit breakpoint
    # PLDB checks its device allowlist during QNode construction.
    with pytest.raises(TypeError, match="Breakpoints not supported on this device"):
        my_circ()
    mock_method.assert_not_called()


@patch.object(PLDB, "set_trace")
def test_breakpoint_integration_with_valid_context_error(mock_method):
    """Test that the PLDB.valid_context() integrates well with qp.breakpoint"""
    dev = qp.device("flagquantum.qubit", wires=2, mode="density_matrix")

    @qp.qnode(dev)
    def my_circ():
        qp.Hadamard(0)
        qp.CNOT([0, 1])
        qp.breakpoint()
        return qp.expval(qp.Z(1))

    with pytest.raises(TypeError, match="Breakpoints not supported on this device"):
        _ = my_circ()

    mock_method.assert_not_called()  # Error was raised before we triggered breakpoint
