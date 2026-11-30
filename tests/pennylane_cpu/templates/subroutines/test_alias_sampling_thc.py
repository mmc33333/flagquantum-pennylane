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
"""Tests for AliasSamplingTHC and alias_sampling_thc_wires."""

from pennylane_cpu.backend import cpu_device


import numpy as np
import pytest


import pennylane as qp
from pennylane.templates.subroutines.alias_sampling_thc import (
    _build_alias_tables,
    _build_qrom_data,
    _build_thc_pairs,
    _compute_contiguous_register,
    _cswap_pair,
    _symmetrize,
)


def _wire_layout(M, N, aleph):
    """mu / nu / superposition-work / edge-flag / alias-work registers.

    Register sizes come from ``alias_sampling_thc_wires``, so ``n`` is derived from
    ``M`` rather than passed in. ``SuperpositionTHC`` prepares the input
    superposition and its ``work_wires[3]`` carries the one-body sentinel flag that
    ``AliasSamplingTHC`` consumes as ``edge_flag``.
    """
    sizes = qp.alias_sampling_thc_wires(M, N, aleph)
    n = sizes["mu_wires"]
    num_work = sizes["work_wires"]
    mu_wires = list(range(0, n))
    nu_wires = list(range(n, 2 * n))
    sup_work = list(range(2 * n, 2 * n + sizes["superposition_work_wires"]))
    edge_flag = sup_work[3]

    # SuperpositionTHC returns every work wire to |0> except its flags at indices
    # 0, 3 and 6, so the remaining wires can be reused as alias-sampling scratch.
    clean = [w for i, w in enumerate(sup_work) if i not in (0, 3, 6)]
    start = sup_work[-1] + 1
    fresh = list(range(start, start + max(0, num_work - len(clean))))
    work_wires = (clean + fresh)[:num_work]
    return mu_wires, nu_wires, sup_work, edge_flag, work_wires


def _static_coeffs(zeta, t_ell):
    """Hashable nested tuples for compilable ``zeta`` / ``t_ell``."""
    return (
        tuple(tuple(map(float, row)) for row in np.asarray(zeta, dtype=float)),
        tuple(map(float, np.asarray(t_ell, dtype=float).ravel())),
    )


def _reconstruct_distribution(M, N, zeta, t_ell, aleph):
    """Exact distribution over |mu>|nu> prepared by ``AliasSamplingTHC``.

    This is the THC analogue of ``_reconstruct_amplitudes`` in
    ``test_alias_sampling.py``: it plays the *same* integer alias tables the circuit
    loads into the QROM back classically, so the comparison is exact (independent of
    ``aleph``).

    Each address keeps its original pair with probability ``keep / 2 ** aleph`` (the
    circuit tests ``keep_thresh <= sigma`` against a uniform ``aleph``-bit sample, so
    only ``sigma < keep`` keeps the original), and routes the remaining mass to its
    alternate. The symmetrization step then splits every two-body weight across the
    two orderings ``(mu, nu)`` and ``(nu, mu)``, while the one-body sentinel column
    ``nu = M`` is excluded from the swap and keeps its full weight.
    """
    entries, weights = _build_thc_pairs(M, N, zeta, t_ell)
    probs = np.abs(weights)
    alt, keep = _build_alias_tables(probs, aleph)

    d = len(entries)
    n_levels = 2**aleph
    per_pair = {e: 0.0 for e in entries}
    for i, entry in enumerate(entries):
        keep_prob = keep[i] / n_levels  # comparator "<=" against uniform sample
        per_pair[entry] += (1 / d) * keep_prob
        per_pair[entries[alt[i]]] += (1 / d) * (1 - keep_prob)

    size = 2 ** qp.alias_sampling_thc_wires(M, N, aleph)["mu_wires"]
    P = np.zeros((size, size))
    for (mu, nu), p in per_pair.items():
        if nu == M:  # one-body block: excluded from the symmetrizing swap
            P[mu, nu] += p
        else:  # two-body block: split across both orderings
            P[mu, nu] += p / 2.0
            P[nu, mu] += p / 2.0
    return P


def _run(M, N, zeta, t_ell, aleph, device="flagquantum.qubit"):  # pylint: disable=too-many-arguments
    """Run SuperpositionTHC and AliasSamplingTHC and return the probability distribution on the
    index wires, reshaped into square shape."""

    zeta, t_ell = _static_coeffs(zeta, t_ell)
    mu_wires, nu_wires, sup_work, edge_flag, work_wires = _wire_layout(M, N, aleph)
    total = max(mu_wires + nu_wires + sup_work + work_wires) + 1
    dev = cpu_device(device, wires=total)

    @qp.qnode(dev)
    def circuit():
        qp.SuperpositionTHC(M, N, mu_wires, nu_wires, sup_work)
        qp.AliasSamplingTHC(M, N, zeta, t_ell, mu_wires, nu_wires, edge_flag, work_wires, aleph)
        return qp.probs(wires=mu_wires + nu_wires)

    n = len(mu_wires)
    probs = np.asarray(circuit())
    return probs.reshape((2**n, 2**n))


@pytest.mark.parametrize(("M", "N"), [(3, 2), (5, 2)])
def test_compute_contiguous_register_index(M, N):
    """Test that ``_compute_contiguous_register`` computes s = mu + nu (nu + 1) / 2."""
    n = qp.alias_sampling_thc_wires(M, N, aleph=1)["mu_wires"]
    n_d = int(np.ceil(np.log2(N // 2 + M * (M + 1) // 2))) + 1
    mu_wires = list(range(n))
    nu_wires = list(range(n, 2 * n))
    work_wires = list(range(2 * n, 2 * n + 2 * n_d + 5))
    dev = qp.device("flagquantum.qubit", wires=2 * n + len(work_wires))

    @qp.qnode(dev)
    def circuit(mu_val, nu_val):
        qp.BasisState(qp.math.int_to_binary(mu_val, n), wires=mu_wires)
        qp.BasisState(qp.math.int_to_binary(nu_val, n), wires=nu_wires)
        _compute_contiguous_register(M, N, mu_wires, nu_wires, work_wires)
        return qp.probs(wires=work_wires[: n_d - 1])

    for nu in range(M):
        for mu in range(nu + 1):
            probs = circuit(mu, nu)
            s = int(np.argmax(probs))
            assert s == mu + nu * (nu + 1) // 2


class TestAliasSamplingTHC:
    """Test the full alias-sampling PREPARE routine."""


    _INSTANCES = [
        (2, 2, 1),  # n = 2, 21 wires, ~1 s
        (2, 2, 2),  # n = 2, 24 wires, ~5 s
        (3, 2, 2),  # n = 2, 25 wires, ~12 s
        # (2, 2, 3),
        # (2, 2, 4),
        # (5, 2, 5),
    ]


    @pytest.mark.parametrize(("M", "N", "aleph"), _INSTANCES)
    def test_marginal_matches_reconstruction(self, M, N, aleph, seed):
        """Test that the prepared distribution matches the classical alias reconstruction."""
        np.random.seed(seed)
        zeta = np.random.randn(M, M)
        zeta = (zeta + zeta.T) / 2
        t_ell = np.random.randn(N // 2)

        probs = _run(M, N, zeta, t_ell, aleph)
        recon = _reconstruct_distribution(M, N, zeta, t_ell, aleph)

        # Test that the probabilities sum to one
        assert np.isclose(probs.sum(), 1.0), "Probabilities are not normalized"
        assert np.allclose(probs, recon, atol=1e-9)


    def test_ancillas_returned_to_zero(self, seed):
        """Test that the comparator flag and the scratch above it are left in |0>.

        The inequality test is uncomputed with the *same* comparator, and the QROM and the
        CSWAPs restore the pool they share, so everything from the comparator flag upwards
        ends in |0>. The sampling register just below it does *not*: the conditional swaps
        correlate it with the index registers, so it stays entangled and must be reflected
        by :class:`~.QubitizationTHC`.
        """
        M, N, aleph = 2, 2, 2
        mu_wires, nu_wires, sup_work, edge_flag, work_wires = _wire_layout(M, N, aleph)
        n = len(mu_wires)
        n_d = int(np.ceil(np.log2(N // 2 + M * (M + 1) // 2))) + 1
        # The comparator flag sits at ``f + 2 * aleph + 2`` with ``f = n_d + 1 + 2 * n``.
        b = n_d + 2 * n + 2 * aleph
        ancillas = list(work_wires[b + 3 :])

        np.random.seed(seed)
        zeta = np.random.randn(M, M)
        zeta, t_ell = _static_coeffs((zeta + zeta.T) / 2, np.random.randn(N // 2))

        total = max(mu_wires + nu_wires + sup_work + work_wires) + 1
        dev = qp.device("flagquantum.qubit", wires=total)

        @qp.qnode(dev)
        def circuit():
            qp.SuperpositionTHC(M, N, mu_wires, nu_wires, sup_work)
            qp.AliasSamplingTHC(M, N, zeta, t_ell, mu_wires, nu_wires, edge_flag, work_wires, aleph)
            return qp.probs(wires=ancillas)

        probs = np.asarray(circuit())
        assert np.isclose(probs[0], 1.0, atol=1e-9)
