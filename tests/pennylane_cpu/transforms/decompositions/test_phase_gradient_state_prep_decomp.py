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
"""Tests for the Jones PhaseGradientStatePrep decomposition."""


import numpy as np
import pytest


import pennylane as qp


from pennylane.transforms.decompositions.phase_gradient_state_prep_decomp import (
    _jones_num_rounds,
    _jones_register_sizes,
    _jones_seed,
    _jones_success_probabilities,
    make_phase_gradient_distillation_decomp,
)


def _seed_state(num_wires):
    state = np.array([1.0 + 0.0j])
    for index in range(num_wires):
        phase = np.exp(-1j * np.pi / 2**index) if index < 2 else 1
        state = np.kron(state, np.array([1, phase]) / np.sqrt(2))
    return state


def _distill(state):
    """Apply coefficient squaring in the Fourier basis and renormalize."""
    dim = len(state)
    squared = (np.sqrt(dim) * np.fft.ifft(state)) ** 2
    return np.fft.fft(squared / np.linalg.norm(squared)) / np.sqrt(dim)


def _simulate_schedule(num_wires):
    sizes = _jones_register_sizes(num_wires)
    state = _seed_state(sizes[0])
    for old_size, new_size in zip(sizes[:-1], sizes[1:], strict=True):
        tail = np.ones(2 ** (new_size - old_size)) / np.sqrt(2 ** (new_size - old_size))
        state = _distill(np.kron(state, tail))
    return state


def test_seed_sign_and_endianness():
    """Test that the seed has Z and S-dagger phases on the two most-significant wires."""

    @qp.qnode(qp.device("flagquantum.qubit", wires=[10, 14, 19]))
    def circuit():
        _jones_seed([10, 14, 19])
        return qp.state()

    assert np.allclose(circuit(), _seed_state(3))


@pytest.mark.parametrize("num_wires", [3, 4])
def test_postselected_rule_matches_schedule_simulation(num_wires):
    """Test that the postselected circuit prepares the state predicted by the Fourier-space
    model."""
    rule = make_phase_gradient_distillation_decomp(
        aux_wires=range(num_wires, 2 * num_wires),
        work_wires=range(2 * num_wires, 3 * num_wires - 1),
        mode="postselect",
    )

    @qp.qnode(qp.device("flagquantum.qubit"), mcm_method="deferred")
    def circuit():
        rule(wires=range(num_wires))
        return qp.density_matrix(range(num_wires))

    rho = circuit()
    expected = _simulate_schedule(num_wires)
    assert np.allclose(rho, np.outer(expected, expected.conj()))


@pytest.mark.parametrize("num_wires", [3, 4])
def test_success_probability_matches_circuit(num_wires):
    """Test that the simulated success probability is the all-zero probability of the source
    register."""
    output = list(range(num_wires))
    source = list(range(num_wires, 2 * num_wires))
    work = list(range(2 * num_wires, 3 * num_wires - 1))

    @qp.qnode(qp.device("flagquantum.qubit"))
    def circuit():
        _jones_seed(output[:2])
        _jones_seed(source[:2])
        for wire in output[2:] + source[2:]:
            qp.Hadamard(wire)
        qp.SemiAdder(source, output, work)
        for wire in source:
            qp.Hadamard(wire)
        return qp.probs(source)

    probabilities = _jones_success_probabilities(_jones_register_sizes(num_wires))
    assert circuit()[0] == pytest.approx(probabilities[0])
