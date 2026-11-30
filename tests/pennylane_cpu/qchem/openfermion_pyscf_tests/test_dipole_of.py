# Copyright 2018-2023 Xanadu Quantum Technologies Inc.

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
Unit tests for the ``dipole_of`` function.
"""


import numpy as np
import pytest


import pennylane as qp


h2 = ["H", "H"]
x_h2 = np.array([0.0, 0.0, -0.661, 0.0, 0.0, 0.661])


h3p = ["H", "H", "H"]
x_h3p = np.array([0.028, 0.054, 0.0, 0.986, 1.610, 0.0, 1.855, 0.002, 0.0])


@pytest.mark.parametrize(
    ("symbols", "coords", "charge", "hf_state", "exp_dipole"),
    [
        (h2, x_h2, 0, np.array([1, 1, 0, 0]), np.array([0.0, 0.0, 0.0])),
        (h3p, x_h3p, 1, np.array([1, 1, 0, 0, 0, 0]), np.array([0.95655073, 0.55522528, 0.0])),
    ],
)
@pytest.mark.usefixtures("skip_if_no_openfermion_support")
def test_dipole(symbols, coords, charge, hf_state, exp_dipole, tol, tmpdir):
    r"""Tests the correctness of the computed dipole moment."""

    dev = qp.device("flagquantum.qubit")

    dip_obs = qp.qchem.dipole_of(symbols, coords, charge=charge, outpath=tmpdir.strpath)

    @qp.qnode(dev)
    def circuit(hf_state, obs):
        qp.BasisState(hf_state, wires=range(len(hf_state)))
        return qp.expval(obs)

    dipole = np.array([circuit(hf_state, obs) for obs in dip_obs])

    assert np.allclose(dipole, exp_dipole, **tol)
