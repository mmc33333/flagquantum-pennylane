# Copyright 2018-2026 Xanadu Quantum Technologies Inc.

# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at

#     http://www.apache.org/licenses/LICENSE-2.0

# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Tests of the Fast Fermionic Fourier Transform (FFFT)."""


import numpy as np
import pytest


from pennylane import FermionicSWAP, PauliZ, device, qnode
from pennylane.measurements import state
from pennylane.templates import BasisEmbedding
from pennylane.templates.subroutines.ffft import FFFT, TwoWireFFT, _permute_and_apply_parallel


dev = device("flagquantum.qubit")


@qnode(dev)
def ffft(wires, input=None):
    if input is not None:
        BasisEmbedding(input, wires)
    FFFT(wires)
    return state()


def fermionic_superposition_state(amplitudes):
    n = len(amplitudes)
    st = np.zeros(1 << n)
    for m in range(n):
        st[1 << (n - m - 1)] = amplitudes[m]
    return st / np.linalg.norm(st)


@pytest.mark.parametrize(
    "amplitudes",
    [
        (1, 0),
        (0, 1),
        (1, 0, 0, 0),
        (0, 1, 0, 0),
        (0, 0, 1, 0),
        (0, 0, 0, 1),
    ],
)
def test_ffft_correct(amplitudes):
    n = len(amplitudes)

    def ft(k, m):
        return sum(np.exp(-2j * (k / m) * np.pi) ** j * amplitudes[j] for j in range(m)) / np.sqrt(
            m
        )

    modes = [ft(k, n) for k in range(n)]

    initial = fermionic_superposition_state(amplitudes)
    expected = fermionic_superposition_state(modes)

    result = ffft(list(range(n**2)), initial)

    for elem in np.argwhere(expected):
        assert elem in np.argwhere(result)
