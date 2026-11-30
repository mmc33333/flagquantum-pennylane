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
"""Tests for UniformPrep, AliasSampling, and alias_sampling_wires."""


import numpy as np
import pytest


import pennylane as qp
from pennylane.templates.subroutines.alias_sampling import _build_alias_tables


def _wire_layout(n_states):
    """Return (target_wires, work_wires, n_wires) for a given n_states."""
    k = (n_states & -n_states).bit_length() - 1
    L = n_states >> k
    logL = (L - 1).bit_length()
    n_tgt = k + logL
    n_work = max(logL - 1, 1)

    target_wires = list(range(n_tgt))
    work_wires = list(range(n_tgt, n_tgt + 1 + n_work))
    n_wires = n_tgt + 1 + n_work
    return target_wires, work_wires, n_wires


def _target_probs(n_states):
    """Run the circuit and return the probability on the target register."""
    target_wires, work_wires, n_wires = _wire_layout(n_states)
    dev = qp.device("flagquantum.qubit", wires=n_wires)

    @qp.qnode(dev)
    def circuit():
        qp.UniformPrep(n_states, target_wires, work_wires)
        return qp.probs(wires=target_wires)

    return np.asarray(circuit())


class TestUniformPrep:
    """Test UniformPrep state preparation."""


    @pytest.mark.parametrize("n_states", [3, 5, 10, 11, 20, 24])
    def test_uniform_distribution(self, n_states):
        """Test that the first n_states basis states are equally likely; the rest are zero."""
        probs = _target_probs(n_states)
        assert np.allclose(probs[:n_states], 1 / n_states)
        assert np.allclose(probs[n_states:], 0.0)


    @pytest.mark.parametrize("n_states", [3, 4, 10, 11])
    def test_state_amplitudes(self, n_states):
        """Test that amplitudes on the target register have equal magnitude sqrt(1/n_states)."""
        target_wires, work_wires, n_wires = _wire_layout(n_states)
        dev = qp.device("flagquantum.qubit", wires=n_wires)

        @qp.qnode(dev)
        def circuit():
            qp.UniformPrep(n_states, target_wires, work_wires)
            return qp.state()

        state = np.asarray(circuit())
        block = 2 ** (n_wires - len(target_wires))
        target_amps = state[::block][: 2 ** len(target_wires)]
        assert np.allclose(target_amps[:n_states], np.sqrt(1 / n_states))
        assert np.allclose(target_amps[n_states:], 0.0)


    @pytest.mark.parametrize("n_states", [2, 4, 8, 16])
    def test_power_of_two(self, n_states):
        """Test that powers of two reduce to plain Hadamards over the whole register."""
        probs = _target_probs(n_states)
        assert np.allclose(probs, 1 / n_states)


def _reconstruct_amplitudes(alt, keep, mu):
    """Exact ground-truth distribution from the integer alias tables (Eq. 29 from arXiv:1805.03662)."""
    L, n = len(alt), 2**mu
    rho = np.zeros(L)
    for l in range(L):
        rho[l] += keep[l]
        for k in range(L):
            if alt[k] == l:
                rho[l] += n - keep[k]
    return rho / (n * L)


def _alias_registers(L, mu, w=None):
    if w is None:
        w = np.random.default_rng(L).random(L) + 0.05
    req = qp.alias_sampling_wires(L, mu)
    n = sum(req.values())
    wires, temp, work = np.split(np.arange(n), np.cumsum([req["target_wires"], req["temp_wires"]]))
    return w, wires, temp, work, n


def _as_probs(w):
    """Hashable tuple for compilable ``probs``."""
    return tuple(float(x) for x in np.asarray(w, dtype=float))


class TestAliasSampling:
    """Test the alias sampling circuit."""


    @pytest.mark.parametrize("L", [2, 3, 4, 5, 6])
    def test_marginal_matches_reconstruction(self, L):
        """Test that the target marginal matches the classical tables within the mu-bit
        bound, and that no probability leaks onto indices >= L."""
        mu = 3
        rng = np.random.default_rng(L * 13 + 1)
        w = rng.random(L) + 0.05
        recon = _reconstruct_amplitudes(*_build_alias_tables(w, mu), mu)
        w, wires, temp, work, n = _alias_registers(L, mu, w)

        # The decomposition can allocate additional clean ancillas.
        @qp.qnode(qp.device("flagquantum.qubit"))
        def circuit():
            qp.AliasSampling(_as_probs(w), mu, wires, temp, work)
            return qp.probs(wires=wires)

        probs = np.asarray(circuit())
        target = w / w.sum()
        assert np.allclose(probs[:L], target, atol=1 / 2**mu)
        assert np.allclose(probs[:L], recon, atol=1e-9)
        assert np.isclose(probs[:L].sum(), 1.0, atol=1e-6)
        assert np.allclose(probs[L:], 0.0, atol=1e-9)


    @pytest.mark.parametrize("L", [3, 5])
    def test_work_wires_clean_temp_wires_entangled(self, L):
        """Test that work_wires return to |0> while temp_wires stay entangled."""
        mu = 2
        w, wires, temp, work, n = _alias_registers(L, mu)

        @qp.qnode(qp.device("flagquantum.qubit", wires=n))
        def circuit():
            qp.AliasSampling(_as_probs(w), mu, wires, temp, work)
            return qp.probs(wires=work), qp.probs(wires=temp)

        work_probs, temp_probs = circuit()
        assert np.isclose(np.asarray(work_probs)[0], 1.0)
        assert not np.isclose(np.asarray(temp_probs)[0], 1.0)


    def test_adjoint_uncomputes(self):
        """Test that prepare-dagger returns every register, temp_wires included, to |0>."""
        L, mu = 3, 2
        w, wires, temp, work, n = _alias_registers(L, mu, np.random.default_rng(0).random(L) + 0.05)

        @qp.qnode(qp.device("flagquantum.qubit", wires=n))
        def circuit():
            qp.AliasSampling(_as_probs(w), mu, wires, temp, work)
            qp.adjoint(qp.AliasSampling(_as_probs(w), mu, wires, temp, work))
            return qp.probs()

        assert np.isclose(np.asarray(circuit())[0], 1.0)
