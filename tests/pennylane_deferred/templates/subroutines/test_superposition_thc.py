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
Tests for the SuperpositionTHC template.
"""


import numpy as np
import pytest


import pennylane as qp
from pennylane.templates.subroutines.superposition_thc import SuperpositionTHC


def _wire_layout(n):
    """Build disjoint mu / nu / work registers for ``n`` index wires.

    The minimum number of work wires required by ``SuperpositionTHC`` is
    ``3 * n + 5``.
    """
    mu_wires = list(range(0, n))
    nu_wires = list(range(n, 2 * n))
    work_wires = list(range(2 * n, 2 * n + 3 * n + 5))
    return mu_wires, nu_wires, work_wires


def _valid_pairs(M, N):
    r"""The valid THC index pairs :math:`\mathcal{S}` flagged by the success qubit.

    Following Lee et al. (2021) `arXiv:2011.03494
    <https://arxiv.org/abs/2011.03494>`_, the template prepares a *uniform*
    superposition over

    * the upper-triangular two-body pairs ``{(mu, nu): mu <= nu < M}``
      (0-indexed registers), of size ``M (M + 1) / 2``, and
    * the ``N / 2`` one-body terms ``{(mu, M): mu < N / 2}``, flagged by the
      sentinel column ``nu = M`` (``M + 1`` in the paper since they use 1-indexed
      convention).

    The total size is the THC coefficient count ``d = N / 2 + M (M + 1) / 2``.

    .. note::
        This assumes the physical THC regime where the rank ``M`` is large
        relative to the number of spatial orbitals ``N / 2`` (specifically
        ``N / 2 <= M + 1``), so that every one-body index ``mu < N / 2`` also
        satisfies the always-enforced ``mu <= nu = M`` constraint.
    """
    two_body = {(mu, nu) for nu in range(M) for mu in range(nu + 1)}
    one_body = {(mu, M) for mu in range(N // 2)}
    return two_body | one_body


def _full_state(M, N, n):
    """Return the full state vector after applying SuperpositionTHC."""
    mu_wires, nu_wires, work_wires = _wire_layout(n)
    dev = qp.device("lightning.qubit", wires=2 * n + len(work_wires))

    @qp.qnode(dev)
    def circuit():
        SuperpositionTHC(M, N, mu_wires, nu_wires, work_wires)
        return qp.state()

    return np.asarray(circuit())


class TestSuperpositionTHC:
    """Test the SuperpositionTHC template."""


    @pytest.mark.catalyst
    @pytest.mark.parametrize("qjit", [False, True])
    @pytest.mark.parametrize(
        ("M", "N", "n"),
        [
            (1, 2, 2),
            (2, 4, 3),
            (3, 4, 3),
            (3, 6, 3),
            (4, 4, 3),
            (4, 8, 3),
            (7, 4, 3),
            (15, 2, 4),
        ],
    )
    def test_operation_result(self, M, N, n, qjit):
        """The template prepares a uniform superposition over the valid index set
        ``S = {(mu, nu): mu <= nu < M} U {(mu, M): mu < N / 2}`` conditioned on
        the output success flag (``work_wires[6] == 1``).
        """

        mu_wires, nu_wires, work_wires = _wire_layout(n)
        success_flag = work_wires[6]
        dev = qp.device("lightning.qubit", wires=2 * n + len(work_wires))

        @qp.qnode(dev)
        def circuit():
            SuperpositionTHC(M, N, mu_wires, nu_wires, work_wires)
            return qp.probs(wires=mu_wires + nu_wires + [success_flag])

        if qjit:
            circuit = qp.qjit(circuit)

        # probs[mu, nu, flag]: flag == 1 is the "success" subspace.
        probs = np.asarray(circuit()).reshape((2**n, 2**n, 2))
        success = probs[:, :, 1]

        support = {tuple(map(int, arr)) for arr in zip(*np.where(success > 1e-9))}

        assert set(support) == _valid_pairs(M, N)

        d = N // 2 + M * (M + 1) // 2
        assert len(support) == d

        # The flagged amplitudes must be uniform.
        weights = success[success > 1e-9]
        assert np.allclose(weights, weights[0])


    @pytest.mark.parametrize(
        ("M", "N", "n"),
        [
            (1, 2, 2),
            (2, 4, 3),
            (4, 8, 3),
        ],
    )
    def test_no_phase_errors(self, M, N, n):
        """The template introduces no complex phases: the full prepared state
        vector is real-valued."""
        state = _full_state(M, N, n)
        assert np.allclose(state.imag, 0.0), "Phase error: imaginary components detected"
        assert np.allclose(state, np.abs(state)), "Phase error: negative components detected"


    @pytest.mark.parametrize(
        ("M", "N", "n"),
        [
            (1, 2, 2),  # frac < 1/4: partial success
            (2, 4, 3),  # frac < 1/4: partial success
            (1, 4, 3),  # frac < 1/4: partial success
            (2, 4, 4),  # frac < 1/4: partial success
            (4, 8, 3),  # frac < 1/4: partial success (close to 1)
            (5, 2, 3),  # frac == 1/4: exact preparation
            (7, 4, 3),  # frac > 1/4: exact preparation
            (15, 2, 4),  # frac > 1/4: exact preparation
        ],
    )
    def test_success_probability(self, M, N, n):
        r"""The measured probability of the success flag matches the value predicted
        by a single round of amplitude amplification.

        With ``frac = d / 2 ** (2 * n)`` the fraction of valid index pairs and
        ``theta = arcsin(sqrt(frac))``, one amplification round yields amplitude
        ``sin(3 * theta)`` on the flagged subspace, so

        * ``P(success) = frac * (3 - 4 * frac) ** 2`` when ``frac < 1 / 4``, and
        * ``P(success) = 1`` when ``frac >= 1 / 4`` (the state is prepared exactly).

        Testing this bounds the quality of the prepared state: whenever the valid
        pairs make up at least a quarter of the ``2 ** (2 * n)`` index combinations,
        the preparation is exact.
        """
        mu_wires, nu_wires, work_wires = _wire_layout(n)
        success_flag = work_wires[6]
        dev = qp.device("lightning.qubit", wires=2 * n + len(work_wires))

        @qp.qnode(dev)
        def circuit():
            SuperpositionTHC(M, N, mu_wires, nu_wires, work_wires)
            return qp.probs(wires=[success_flag])

        p_success = float(np.asarray(circuit())[1])

        d = N // 2 + M * (M + 1) // 2
        frac = d / 2 ** (2 * n)
        expected = 1.0 if frac >= 0.25 else frac * (3 - 4 * frac) ** 2

        assert np.isclose(p_success, expected)
