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


class TestAliasSamplingTHC:
    """Test the full alias-sampling PREPARE routine."""


    @pytest.mark.catalyst
    def test_qjit_operation_result(self):
        """Test the compiler-specific decomposition branches."""
        M, N, aleph = 2, 2, 1
        zeta, t_ell = _static_coeffs(np.ones((M, M)), np.ones(N // 2))
        mu_wires, nu_wires, sup_work, edge_flag, work_wires = _wire_layout(M, N, aleph)
        total_wires = max(mu_wires + nu_wires + sup_work + work_wires) + 1

        @qp.qjit
        @qp.qnode(qp.device("lightning.qubit", wires=total_wires))
        def circuit():
            qp.SuperpositionTHC(M, N, mu_wires, nu_wires, sup_work)
            qp.AliasSamplingTHC(
                M,
                N,
                zeta,
                t_ell,
                mu_wires,
                nu_wires,
                edge_flag,
                work_wires,
                aleph,
            )
            return qp.probs(wires=mu_wires + nu_wires)

        n = len(mu_wires)
        probs = np.asarray(circuit()).reshape((2**n, 2**n))
        expected = _reconstruct_distribution(M, N, zeta, t_ell, aleph)
        assert np.allclose(probs, expected)
