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
"""Unit tests for the state module"""


import pytest
from default_qubit_legacy import DefaultQubitLegacy


import pennylane as qp


from pennylane.exceptions import QuantumFunctionError, WireError


from pennylane.measurements import DensityMatrixMP, StateMP, density_matrix, expval, state


class TestState:
    """Tests for the state function"""


    def test_no_state_capability(self, monkeypatch):
        """Test if an error is raised for devices that are not capable of returning the state.
        This is tested by changing the capability of default.qubit"""
        dev = DefaultQubitLegacy(wires=1)
        capabilities = dev.capabilities().copy()
        capabilities["returns_state"] = False

        @qp.qnode(dev)
        def func():
            return state()

        with monkeypatch.context() as m:
            m.setattr(DefaultQubitLegacy, "capabilities", lambda *args, **kwargs: capabilities)
            with pytest.raises(QuantumFunctionError, match="The current device is not capable"):
                func()


class TestDensityMatrix:  # pylint: disable=too-many-public-methods
    """Tests for the density matrix function"""


    def test_return_with_other_types_fails(self):
        """Test that no exception is raised when a state is returned along with another return
        type"""

        dev = DefaultQubitLegacy(wires=2)

        @qp.qnode(dev)
        def func():
            qp.Hadamard(wires=0)
            return density_matrix(0), expval(qp.PauliZ(1))

        with pytest.raises(QuantumFunctionError, match="cannot be returned in combination"):
            func()


    def test_no_state_capability(self, monkeypatch):
        """Test if an error is raised for devices that are not capable of returning
        the density matrix. This is tested by changing the capability of default.qubit"""
        dev = DefaultQubitLegacy(wires=2)
        capabilities = dev.capabilities().copy()
        capabilities["returns_state"] = False

        @qp.qnode(dev)
        def func():
            return density_matrix(0)

        with monkeypatch.context() as m:
            m.setattr(DefaultQubitLegacy, "capabilities", lambda *args, **kwargs: capabilities)
            with pytest.raises(
                QuantumFunctionError,
                match="The current device is not capable" " of returning the state",
            ):
                func()
