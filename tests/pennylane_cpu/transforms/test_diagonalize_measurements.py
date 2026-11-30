# Copyright 2024 Xanadu Quantum Technologies Inc.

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
Tests for the transform diagonalize_measurements, which diagonalizes unsupported
observables in measurements on a tape.
"""


import numpy as np
import pytest


import pennylane as qp
from pennylane import Hadamard, X, Y, Z


from pennylane.transforms.diagonalize_measurements import (
    _check_if_diagonalizing,
    _diagonalize_all_pauli_obs,
    _diagonalize_observable,
    _diagonalize_subset_of_pauli_obs,
    diagonalize_measurements,
    null_postprocessing,
)


class TestDiagonalizeTapeMeasurements:
    """Tests the diagonalize_measurements transform"""


    @pytest.mark.parametrize("to_eigvals", [True, False])
    @pytest.mark.parametrize("supported_base_obs", ([qp.Z], [qp.Z, qp.X], [qp.Z, qp.X, qp.Y]))
    @pytest.mark.parametrize("shots", [None, 2000, (4000, 5000, 6000)])
    def test_qnode_integration(self, to_eigvals, supported_base_obs, shots, seed):

        if to_eigvals and supported_base_obs != [qp.Z]:
            pytest.skip("to_eigvals is not supported when not diagonalizing all gates")

        dev = qp.device("flagquantum.qubit", seed=seed)

        @qp.set_shots(shots)
        @qp.qnode(dev)
        def circuit():
            qp.RX(1.23, 1)
            qp.RY(2.46, 0)
            return qp.expval(X(0)), qp.var(X(1) + Y(2))

        @diagonalize_measurements(supported_base_obs=supported_base_obs)
        @qp.set_shots(shots)
        @qp.qnode(dev)
        def circuit_diagonalized():
            qp.RX(1.23, 1)
            qp.RY(2.46, 0)
            return qp.expval(X(0)), qp.var(X(1) + Y(2))

        expected_res = circuit()
        res = circuit_diagonalized()

        if len(dev.shots.shot_vector) > 1:
            for r_diagonalized, r in zip(res, expected_res):
                assert np.allclose(r_diagonalized, r, rtol=0.1)
        else:
            assert np.allclose(expected_res, res, rtol=0.1)
