# Copyright 2022 Xanadu Quantum Technologies Inc.

# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at

#     http://www.apache.org/licenses/LICENSE-2.0

# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Tests for the gradients.parameter_shift module using the new return types and devices that define a shot vector."""


import pytest
from default_qubit_legacy import DefaultQubitLegacy


import pennylane as qp
from pennylane import numpy as np


@pytest.mark.slow
@pytest.mark.parametrize("broadcast", [False, True])
class TestParameterShiftRule:  # pylint: disable=too-many-public-methods
    """Unit tests for the param_shift function used with a device that has a
    shot vector defined"""


    def test_special_observable_qnode_differentiation(self, broadcast):
        """Test differentiation of a QNode on a device supporting a
        special observable that returns an object rather than a number."""
        if broadcast:
            pytest.skip("SpecialObject is not compatible with non-scalar objects.")

        class SpecialObject:
            """SpecialObject

            A special object that conveniently encapsulates the return value of
            a special observable supported by a special device and which supports
            multiplication with scalars and addition.
            """

            def __init__(self, val):
                self.val = val

            def __mul__(self, other):
                return SpecialObject(self.val * other)

            def __add__(self, other):
                new = self.val + (other.val if isinstance(other, self.__class__) else other)
                return SpecialObject(new)

        class SpecialObservable(qp.operation.Operator):
            """SpecialObservable"""

            def diagonalizing_gates(self):
                """Diagonalizing gates"""
                return []

        class DeviceSupporingSpecialObservable(DefaultQubitLegacy):
            """A custom device that supports the above SpecialObservable."""

            name = "Device supporting SpecialObservable"
            short_name = "default.qubit.specialobservable"
            observables = DefaultQubitLegacy.observables.union({"SpecialObservable"})

            @staticmethod
            def _asarray(arr, dtype=None):  # pylint: disable=unused-argument
                return np.array(arr)

            def __init__(self, *args, **kwargs):
                super().__init__(*args, **kwargs)
                self.R_DTYPE = SpecialObservable

            def expval(self, observable, **kwargs):
                """Compute the expectation value of an observable."""
                if self.analytic and isinstance(observable, SpecialObservable):
                    val = super().expval(qp.PauliZ(wires=0), **kwargs)
                    return SpecialObject(val)

                return super().expval(observable, **kwargs)

        dev = DeviceSupporingSpecialObservable(wires=1, shots=None)

        @qp.qnode(dev, diff_method="parameter-shift", gradient_kwargs={"broadcast": broadcast})
        def qnode(x):
            qp.RY(x, wires=0)
            return qp.expval(SpecialObservable(wires=0))

        @qp.qnode(dev, diff_method="parameter-shift", gradient_kwargs={"broadcast": broadcast})
        def reference_qnode(x):
            qp.RY(x, wires=0)
            return qp.expval(qp.PauliZ(wires=0))

        par = np.array(0.2, requires_grad=True)
        assert np.isclose(qnode(par).item().val, reference_qnode(par))
        assert np.isclose(qp.jacobian(qnode)(par).item().val, qp.jacobian(reference_qnode)(par))
