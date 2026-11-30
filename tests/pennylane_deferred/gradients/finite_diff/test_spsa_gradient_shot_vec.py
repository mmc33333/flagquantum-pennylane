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
"""
Tests for the gradients.spsa_gradient module using shot vectors.
"""


import numpy as np


from default_qubit_legacy import DefaultQubitLegacy


import pennylane as qp
from pennylane import numpy as pnp
from pennylane.core.operator import Operator


class TestSpsaGradient:
    """Tests for the SPSA gradient transform"""


    def test_special_observable_qnode_differentiation(self):
        """Test differentiation of a QNode on a device supporting a
        special observable that returns an object rather than a number."""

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

            def __rmul__(self, other):
                return self * other

            def __add__(self, other):
                new = self.val + (other.val if isinstance(other, self.__class__) else other)
                return SpecialObject(new)

        class SpecialObservable(Operator):  # pylint: disable=too-few-public-methods
            """SpecialObservable"""

            def diagonalizing_gates(self):
                """Diagonalizing gates"""
                return []

        class DeviceSupportingSpecialObservable(DefaultQubitLegacy):
            """A device class supporting SpecialObservable."""

            name = "Device supporting SpecialObservable"
            short_name = "default.qubit.specialobservable"
            observables = DefaultQubitLegacy.observables.union({"SpecialObservable"})

            @staticmethod
            def _asarray(arr, dtype=None):
                return np.array(arr, dtype=dtype)

            def __init__(self, *args, **kwargs):
                super().__init__(*args, **kwargs)
                self.R_DTYPE = SpecialObservable

            def expval(self, observable, **kwargs):
                """Compute the expectation value by returning a SpecialObject
                if the observable is a SpecialObservable and the device is analytic."""
                if self.analytic and isinstance(observable, SpecialObservable):
                    val = super().expval(qp.PauliZ(wires=0), **kwargs)
                    return SpecialObject(val)

                return super().expval(observable, **kwargs)

        dev = DeviceSupportingSpecialObservable(wires=1, shots=None)

        @qp.qnode(dev, diff_method="spsa")
        def qnode(x):
            qp.RY(x, wires=0)
            return qp.expval(SpecialObservable(wires=0))

        @qp.qnode(dev, diff_method="spsa")
        def reference_qnode(x):
            qp.RY(x, wires=0)
            return qp.expval(qp.PauliZ(wires=0))

        par = pnp.array(0.2, requires_grad=True)
        assert np.isclose(qnode(par).item().val, reference_qnode(par).item())
        assert np.isclose(
            qp.jacobian(qnode)(par).item().val, qp.jacobian(reference_qnode)(par).item()
        )
