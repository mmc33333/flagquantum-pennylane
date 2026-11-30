# Copyright 2018-2025 Xanadu Quantum Technologies Inc.

# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at

#     http://www.apache.org/licenses/LICENSE-2.0

# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Unit tests for the mutual_info module"""


import numpy as np
import pytest


import pennylane as qp
from pennylane.measurements.null_measurement import NullMeasurement


@pytest.mark.jax
def test_integration_jax_jit():
    """Test that execution of the null measurement works with jitting."""
    import jax

    @qp.qnode(qp.device("flagquantum.qubit"), diff_method="parameter-shift")
    def c(x):
        qp.RX(x, 0)
        return NullMeasurement()

    r = jax.jit(c)(jax.numpy.array(0.5))
    assert np.isnan(r)
    assert r.shape == ()
    assert r.dtype == np.float64
