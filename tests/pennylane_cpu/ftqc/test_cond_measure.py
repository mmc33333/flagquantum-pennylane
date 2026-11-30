# Copyright 2025 Xanadu Quantum Technologies Inc.

# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at

#     http://www.apache.org/licenses/LICENSE-2.0

# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Unit tests for the cond_measure function"""


import numpy as np
import pytest


import pennylane as qp
from pennylane.exceptions import DecompositionWarning
from pennylane.ftqc import (
    ParametricMidMeasure,
    XMidMeasure,
    YMidMeasure,
    cond_measure,
    diagonalize_mcms,
    measure_arbitrary_basis,
    measure_x,
    measure_y,
    measure_z,
)


PARAMETRIC_MCM_XFAIL = pytest.mark.pl2do(
    reason="Parametric mid-circuit measurements have not yet been migrated to Operator2 [sc-130033]."
)


@PARAMETRIC_MCM_XFAIL
class TestWorkflows:

    @pytest.mark.parametrize("mcm_method, shots", [("tree-traversal", None), ("one-shot", 10000)])
    def test_execution_in_cond(self, mcm_method, shots):
        """Test that we can execute a QNode with a ParametricMidMeasure applied in a conditional,
        and produce an accurate result"""

        dev = qp.device("flagquantum.qubit")

        @qp.set_shots(shots)
        @qp.qnode(dev, mcm_method=mcm_method)
        def circ():
            qp.RX(np.pi, 0)
            m = qp.measure(0)  # always 1

            qp.RX(2.345, 1)
            cond_measure(m == 0, measure_x, measure_y)(1)  # always measure_y
            return qp.expval(qp.Z(1))

        if shots:
            # the result is on the order of 1 (-0.7), and an uncertainty ~1.5-2 orders of magnitude
            # smaller than the result is sufficiently accurate for a shots-based measurement
            assert np.isclose(diagonalize_mcms(circ)(), -np.sin(2.345), atol=0.03)
        else:
            assert np.isclose(diagonalize_mcms(circ)(), -np.sin(2.345))

        # without the transform, the mid-circuit measurements are all treated as computational
        # basis measurements, and they are inside Conditional, which doesn't execute correctly,
        # so we return incorrect results, even with a high atol (± ~20-30% of expected outcome)
        with pytest.warns(DecompositionWarning):
            assert not np.isclose(circ(), -np.sin(2.345), atol=0.2)


    @pytest.mark.parametrize("mcm_method, shots", [("tree-traversal", None), ("one-shot", 10000)])
    def test_cascading_conditional_measurements(self, mcm_method, shots):
        """Test a workflow that feeds measurement values from conditional measurements forward
        into subsequent measurements and operations applied in `cond_measure` and `cond`"""

        dev = qp.device("flagquantum.qubit")

        @qp.set_shots(shots)
        @qp.qnode(dev, mcm_method=mcm_method)
        def circ(x_rot, y_rot):
            qp.RX(np.pi, 0)
            m = qp.measure(0)  # always 1

            qp.RX(np.pi / 2, 1)
            m2 = cond_measure(m == 0, measure_x, measure_y)(1)  # always measure_y, always 1

            qp.RY(y_rot, 2)
            qp.RX(x_rot, 2)
            cond_measure(m2, measure_z, measure_y)(2)

            qp.cond(m2, qp.X)(3)

            return qp.expval(qp.Z(2)), qp.expval(qp.Z(3))

        x, y = 1.23, 3.45

        if shots:
            # the result is on the order of 1 (-0.7), and an uncertainty ~1.5-2 orders of magnitude
            # smaller than the result is sufficiently accurate for a shots-based measurement
            assert np.allclose(diagonalize_mcms(circ)(x, y), [np.cos(x) * np.cos(y), -1], atol=0.03)
        else:
            assert np.allclose(diagonalize_mcms(circ)(x, y), [np.cos(x) * np.cos(y), -1])

        # this can't be executed without diagonalize_mcms, because without the transform, it
        # tries to get concrete values for measurements that weren't executed when it hits
        # the conditional that depends on m2, and can't find it in the measurements dictionary
        with pytest.raises(KeyError):
            with pytest.warns(DecompositionWarning):
                circ(x, y)
