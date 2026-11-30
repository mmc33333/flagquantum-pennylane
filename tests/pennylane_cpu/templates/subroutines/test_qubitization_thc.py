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
"""Tests for the qubitized tensor hypercontraction walk operator ``QubitizationTHC``."""


import numpy as np
import pytest


import pennylane as qp
from pennylane.decomposition.gate_sets import ROTATIONS_PLUS_CNOT
from pennylane.templates.subroutines.alias_sampling import _build_alias_tables
from pennylane.templates.subroutines.alias_sampling_thc import _build_thc_pairs, _lcu_signs


def _dummy_input(M, N):
    """Create dummy inputs zeta, t_ell, chi, t_eigenvectors for QubitizationTHC."""
    return (
        tuple(map(tuple, np.eye(M))),
        tuple(np.ones(N // 2)),
        tuple(map(tuple, np.ones((M, N // 2)))),
        tuple(map(tuple, np.eye(N // 2))),
    )


def _reference_V(leaf, N, sector):
    r"""Reference :math:`V = I - 2 c^\dagger c` from Jordan-Wigner, no circuit involved."""
    leaf = np.asarray(leaf, dtype=float)
    leaf = leaf / np.linalg.norm(leaf)
    off = 0 if sector == 0 else N // 2
    cdag = sum(float(leaf[p]) * qp.FermiC(off + p) for p in range(len(leaf)))
    ann = sum(float(leaf[p]) * qp.FermiA(off + p) for p in range(len(leaf)))
    n_op = qp.jordan_wigner(cdag * ann, wire_map={w: w for w in range(N)})
    return np.eye(2**N) - 2.0 * qp.matrix(n_op, wire_order=list(range(N)))


def _realized_lcu(M, N, zeta, t_ell, aleph):
    """Per-entry probability and sign the alias tables actually realize.

    This replays the integer tables the ``QROM`` loads, so the comparison is exact for
    any ``aleph`` instead of an approximation of the ideal coefficients.
    """
    entries, weights = _build_thc_pairs(M, N, zeta, t_ell)
    signs = _lcu_signs(M, entries, weights)
    alt, keep = _build_alias_tables([abs(w) for w in weights], aleph)

    per_pair = {entry: 0.0 for entry in entries}
    for i, entry in enumerate(entries):
        keep_prob = keep[i] / 2**aleph
        per_pair[entry] += keep_prob / len(entries)
        per_pair[entries[alt[i]]] += (1 - keep_prob) / len(entries)
    return per_pair, {e: (-1.0 if s else 1.0) for e, s in zip(entries, signs)}


def _reference_block(M, N, zeta, t_ell, chi, t_eigenvectors, aleph):
    """The operator the walk block-encodes, assembled from the documented LCU."""
    zeta = np.array(zeta)
    t_ell = np.array(t_ell)
    chi = np.array(chi)
    t_eigenvectors = np.array(t_eigenvectors)
    per_pair, sign_of = _realized_lcu(M, N, zeta, t_ell, aleph)
    block = np.zeros((2**N, 2**N), dtype=complex)
    for (mu, nu), prob in per_pair.items():
        if prob == 0.0:
            continue
        if nu == M:  # one-body column: a single V, its spin flag averaged
            term = 0.5 * sum(_reference_V(t_eigenvectors[:, mu], N, a) for a in (0, 1))
        else:  # two-body: the symmetrized product, both spin flags averaged
            term = np.zeros((2**N, 2**N), dtype=complex)
            for a in (0, 1):
                for b in (0, 1):
                    v_mu_a, v_nu_b = _reference_V(chi[mu], N, a), _reference_V(chi[nu], N, b)
                    v_nu_a, v_mu_b = _reference_V(chi[nu], N, a), _reference_V(chi[mu], N, b)
                    term += 0.125 * (v_nu_b @ v_mu_a + v_mu_b @ v_nu_a)
        block += prob * sign_of[(mu, nu)] * term
    return block


def _run(zeta, t_ell, chi, t_eigenvectors, aleph, beth, psi, num_walks=1):
    """Apply the walk ``num_walks`` times to ``psi`` and return the system amplitudes with
    every auxiliary wire on |0>."""
    M, n_half = np.shape(chi)
    sizes = qp.qubitization_thc_wires(M, 2 * n_half, aleph, beth)
    total = sum(sizes.values())
    wires = qp.registers(sizes)
    system = list(wires["system_wires"])
    auxiliaries = [w for w in range(total) if w not in system]

    # pylint: disable-next=protected-access
    @qp.transforms._tape_decompose(
        gate_set=ROTATIONS_PLUS_CNOT, stopping_condition=lambda op: len(op.wires) <= 3
    )
    @qp.qnode(qp.device("flagquantum.qubit", wires=total))
    def circuit():
        qp.StatePrep(psi, wires=system)
        qp.PhaseGradientStatePrep(wires["gradient_wires"])
        for _ in range(num_walks):
            qp.QubitizationTHC(
                tuple(map(tuple, zeta)),
                tuple(t_ell),
                tuple(map(tuple, chi)),
                tuple(map(tuple, t_eigenvectors)),
                aleph,
                beth,
                system,
                wires["index_wires"],
                wires["prep_garbage_wires"],
                wires["gradient_wires"],
                wires["work_wires"],
            )
        qp.adjoint(qp.PhaseGradientStatePrep(wires["gradient_wires"]))
        return qp.state()

    state = np.asarray(circuit()).reshape([2] * total)
    selector = [slice(None)] * total
    for wire in auxiliaries:
        selector[wire] = 0
    return np.asarray(state[tuple(selector)]).reshape(-1)


class TestQubitizationTHC:
    """Test the QubitizationTHC class."""


    @pytest.mark.parametrize("zeta, t_ell", [([[2.0]], [-1.0]), ([[-2.0]], [1.0])])
    def test_block_matches_reference(self, zeta, t_ell, seed):
        """Test that the |0> block is the signed LCU, and in particular that flipping every
        sign flips the block: the coefficient signs must survive PREPARE^dagger."""
        M, N, aleph, beth = 1, 2, 1, 1
        zeta, t_ell = np.array(zeta), np.array(t_ell)
        *_, chi, tev = _dummy_input(M, N)

        psi = np.random.default_rng(seed).standard_normal(2**N) + 0j
        psi /= np.linalg.norm(psi)

        got = _run(zeta, t_ell, chi, tev, aleph, beth, psi)
        expected = _reference_block(M, N, zeta, t_ell, chi, tev, aleph) @ psi
        assert np.allclose(got, expected, atol=1e-8)


    def test_second_chebyshev_moment(self, seed):
        """Test that two walks give T_2(H / lambda) = 2 (H / lambda)^2 - I.

        The single-walk test above cannot detect a reflection of the wrong scope, because
        ``<0| R = <0|`` for any reflection whose fixed subspace contains ``|0>``. This one
        can: it is the first moment that sees the reflection, and it fails by O(1) if the
        garbage is left out of the reflected register.
        """
        M, N, aleph, beth = 1, 2, 1, 1
        zeta, t_ell = np.array([[2.0]]), np.array([-1.0])
        *_, chi, tev = _dummy_input(M, N)

        psi = np.random.default_rng(seed).standard_normal(2**N) + 0j
        psi /= np.linalg.norm(psi)

        block = _reference_block(M, N, zeta, t_ell, chi, tev, aleph)
        chebyshev_2 = 2 * block @ block - np.eye(2**N)

        got = _run(zeta, t_ell, chi, tev, aleph, beth, psi, num_walks=2)
        assert np.allclose(got, chebyshev_2 @ psi, atol=1e-8)
