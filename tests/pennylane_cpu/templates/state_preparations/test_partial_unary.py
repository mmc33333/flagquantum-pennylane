# Copyright 2026 Xanadu Quantum Technologies Inc.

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
Unit tests for the PartialUnaryStatePreparation template.
"""


import numpy as np


import pennylane as qp


from pennylane.templates.state_preparations.partial_unary import (
    PartialUnaryStatePreparation,
    PUIsometryFinder,
    _find_affine_subspace_isometry,
    _is_affine_subspace,
    _partial_unary_dense_state,
    _partial_unary_state_prep_core,
    _partial_unary_state_prep_resources,
)


class TestPartialUnaryStatePreparation:
    """Test the quantum template ``PartialUnaryStatePreparation``."""


    def test_complex_coefficients_on_non_affine_support(self):
        """The generic PUI path preserves arbitrary relative phases."""
        indices = (0, 3, 7, 17, 25)
        coefficients = np.array([1, 1j, -2, -2j, 3], dtype=complex)
        coefficients /= np.linalg.norm(coefficients)
        assert _find_affine_subspace_isometry(indices, 5, 3) is None

        dev = qp.device("flagquantum.qubit", wires=7)

        @qp.qnode(dev)
        def circuit():
            PartialUnaryStatePreparation(coefficients, range(5), indices, [5, 6])
            return qp.state()

        target = np.zeros(32, dtype=complex)
        target[list(indices)] = coefficients
        assert np.allclose(circuit()[::4], target)
