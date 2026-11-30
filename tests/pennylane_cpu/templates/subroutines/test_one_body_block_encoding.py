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
"""Tests for the one-body block-encoding."""


import numpy as np
import pytest


import pennylane as qp
from pennylane.fermi import FermiSentence, FermiWord, jordan_wigner
from pennylane.templates.subroutines.alias_sampling import _build_alias_tables


def _registers(norbs, mu_bits):
    """Return the three registers with the sizes from ``one_body_block_encoding_wires``."""
    req = qp.one_body_block_encoding_wires(norbs, mu_bits)
    n_prep, n_sys, n_work = req["prep_wires"], req["system_wires"], req["work_wires"]
    prep = list(range(n_prep))
    system = list(range(n_prep, n_prep + n_sys))
    work = list(range(n_prep + n_sys, n_prep + n_sys + n_work))
    return prep, system, work


def _static(op_matrix):
    """Return ``op_matrix`` as the nested tuple that ``OneBodyBlockEncoding`` requires.

    The numerical tests build their matrices with numpy, but ``op_matrix`` is a compilable
    argument, so the operator only accepts hashable static data.
    """
    return tuple(tuple(float(entry) for entry in row) for row in np.asarray(op_matrix))


def _discretized_weights(weights, mu_bits):
    r"""Return the probability distribution that coherent alias sampling actually prepares.

    The only approximation of :class:`~.OneBodyBlockEncoding` is that PREP loads a ``mu_bits``-bit
    approximation of :math:`\sqrt{|\mu_p| / \lambda}` rather than the exact value. Because the
    alias tables ``alt`` and ``keep`` are deterministic, that approximation is classically
    predictable:

    .. math::

        \tilde{\rho}_\ell = \frac{1}{L 2^\mu} \Big( \mathrm{keep}_\ell +
        \sum_{k \,:\, \mathrm{alt}_k = \ell} (2^\mu - \mathrm{keep}_k) \Big) ,

    where :math:`L` is the number of weights and :math:`\mu` is ``mu_bits``. The tests can
    therefore compare the block-encoding against :math:`\tilde{\rho}` to machine precision,
    instead of against the exact weights to the loose ``L / 2**mu_bits`` alias bound.

    Args:
        weights (array): the non-negative weights :math:`|\mu_p|` that PREP loads
        mu_bits (int): number of bits of precision used by coherent alias sampling

    Returns:
        array: the normalized probabilities :math:`\tilde{\rho}_\ell`, of length ``len(weights)``

    """
    alt, keep = _build_alias_tables(weights, mu_bits)
    n_states, n_keep = len(alt), 2**mu_bits
    rho = np.zeros(n_states)
    for target in range(n_states):
        rho[target] += keep[target]
        for source in range(n_states):
            if alt[source] == target:
                rho[target] += n_keep - keep[source]
    return rho / (n_keep * n_states)


def _reference_block_matrix(op_matrix, system_wires, mu_bits=None):
    r"""Independent reference for the encoded block.

    Builds

    .. math::

        -\frac{1}{2} \sum_{p,\sigma} \rho_p\, \mathrm{sign}(\mu_p)\,
        \hat V^\dagger \hat Z_{p\sigma} \hat V

    The rotated Pauli comes from Jordan-Wigner mapping
    :math:`\sum_{qs} V_{qp} V_{sp} c_q^\dagger c_s` and using
    :math:`\hat Z = \hat 1 - 2 \hat n`.

    Args:
        op_matrix (array): the real symmetric one-body matrix.
        system_wires (list[int]): wires for representing the ``2 * norbs`` system spin-orbitals
        mu_bits (int or None): alias sampling precision; if None, the exact weights are used.

    Returns:
        array: the Hermitian matrix of shape ``(2**(2 * norbs), 2**(2 * norbs))`` that
        :class:`~.OneBodyBlockEncoding` is expected to encode in its :math:`|\vec 0\rangle` block,
        namely :math:`\hat O / \lambda`. With ``mu_bits=None`` this is the exact
        :math:`\hat O / \lambda`; otherwise it uses the discretized weights that PREP
        really loads.

    """
    norbs = qp.math.shape(op_matrix)[0]
    mu, vmat = np.linalg.eigh(op_matrix)
    weights = np.abs(mu)
    signs = np.where(weights > 0, np.sign(mu), 1.0)
    rho = weights / weights.sum() if mu_bits is None else _discretized_weights(weights, mu_bits)

    # The sum over p is done classically: with V^dag n_{p sigma} V = sum_{qs} V_qp V_sp
    # c^dag_{q sigma} c_{s sigma}, one has sum_p rho_p sign(mu_p) V^dag n_{p sigma} V =
    # sum_{qs} coeffs_qs c^dag_{q sigma} c_{s sigma} with coeffs = V diag(rho * sign(mu)) V^T.
    # Only one Jordan-Wigner mapping per spin sector is left.
    coeffs = vmat @ np.diag(rho * signs) @ vmat.T

    dim = 2 ** (2 * norbs)
    wire_map = {m: system_wires[m] for m in range(2 * norbs)}
    total = np.sum(rho * signs) * 2 * np.eye(dim, dtype=complex)
    for sigma in (0, 1):
        fermi_op = FermiSentence(
            {
                FermiWord({(0, sigma * norbs + q): "+", (1, sigma * norbs + s): "-"}): coeffs[q, s]
                for q in range(norbs)
                for s in range(norbs)
            }
        )
        total -= 2 * qp.matrix(jordan_wigner(fermi_op, wire_map=wire_map), wire_order=system_wires)
    return -0.5 * total


def _apply_block_encoding(op_matrix, mu_bits, state):
    r"""Apply the block-encoding to one system state and project onto :math:`|\vec 0\rangle`.

    Args:
        op_matrix (array): the real symmetric one-body matrix
        mu_bits (int): number of bits of precision used by coherent alias sampling
        state (array): normalized system state of dimension ``2**(2 * norbs)``

    Returns:
        tuple[array, float]: the ``2**(2 * norbs)`` system amplitudes left after projecting both
        the prep and the work register onto :math:`|\vec 0\rangle`, and the norm of the full state
        outside :math:`|\vec 0\rangle` on the work register, which must vanish because the
        block-encoding returns the work wires to :math:`|0\rangle`
    """
    norbs = qp.math.shape(op_matrix)[0]
    prep, system, work = _registers(norbs, mu_bits)
    n_prep, n_sys, n_work = len(prep), len(system), len(work)

    n_wires = n_prep + n_sys + n_work

    dev = qp.device("flagquantum.qubit", wires=n_wires)

    @qp.qnode(dev)
    def circuit():
        qp.StatePrep(state, wires=system)
        qp.OneBodyBlockEncoding(_static(op_matrix), mu_bits, prep, system, work)
        return qp.state()

    psi = np.asarray(circuit()).reshape(2**n_prep, 2**n_sys, 2**n_work)
    work_scratch = float(np.linalg.norm(psi[:, :, 1:]))
    return psi[0, :, 0], work_scratch


def _encoded_block(op_matrix, mu_bits):
    r"""Build the full encoded block, one column per system basis state.

    Args:
        op_matrix (array): the real symmetric one-body matrix
        mu_bits (int): number of bits of precision used by coherent alias sampling

    Returns:
        array: the matrix of shape ``(2**(2 * norbs), 2**(2 * norbs))`` encoded in the
        :math:`|\vec 0\rangle` block, directly comparable to :func:`_reference_block_matrix`
    """
    norbs = qp.math.shape(op_matrix)[0]
    _, system, _ = _registers(norbs, mu_bits)
    dim = 2 ** len(system)

    block = np.zeros((dim, dim), dtype=complex)
    for column in range(dim):
        basis = np.zeros(dim)
        basis[column] = 1.0
        block[:, column], _ = _apply_block_encoding(op_matrix, mu_bits, basis)

    return block


class TestOneBodyBlockEncoding:
    """Test the validity of the operator, the block it encodes, and its input validation.

    The tests of the encoded block run the real ``AliasSampling`` and compare against
    ``_reference_block_matrix``, which accounts for the ``mu_bits`` discretization, so they hold
    to machine precision instead of only to the ``L / 2**mu_bits`` alias bound.
    """


    @pytest.mark.parametrize("norbs, mu_bits", [(2, 1), (2, 2), (2, 3), (3, 2)])
    def test_encodes_operator_on_random_state(self, norbs, mu_bits):
        """Test that the block reproduces the discretized operator on a random state."""

        rng = np.random.default_rng(10 * norbs + mu_bits)
        a = rng.standard_normal((norbs, norbs))
        op_matrix = (a + a.T) / 2

        _, system, _ = _registers(norbs, mu_bits)

        dim = 2 ** (2 * norbs)
        state = rng.standard_normal(dim) + 1j * rng.standard_normal(dim)
        state /= np.linalg.norm(state)

        block_encoded_state, work_scratch = _apply_block_encoding(op_matrix, mu_bits, state)

        expected = _reference_block_matrix(op_matrix, system, mu_bits) @ state
        assert np.allclose(block_encoded_state, expected, atol=1e-8)
        assert work_scratch < 1e-10

        # the discretized block also stays within the alias bound of the exact operator
        exact = _reference_block_matrix(op_matrix, system) @ state
        assert np.allclose(block_encoded_state, exact, atol=np.linalg.norm(state) / 2**mu_bits)


    def test_encodes_operator_full_block(self):
        """Test that the full block matches column by column, not just on one vector."""

        rng = np.random.default_rng(1000)
        a = rng.standard_normal((2, 2))
        op_matrix = (a + a.T) / 2
        _, system, _ = _registers(2, 2)

        block = _encoded_block(op_matrix, 2)

        assert np.allclose(block, _reference_block_matrix(op_matrix, system, 2), atol=1e-8)


    @pytest.mark.parametrize("norbs", [2, 3])
    def test_negative_definite_spectrum(self, norbs):
        """Test that a negative-definite spectrum is encoded correctly, with the signs of the
        eigenvalues phased onto the index register and only their magnitudes loaded by PREP.
        """
        rng = np.random.default_rng(1000 * norbs)
        a = rng.standard_normal((norbs, norbs))
        op_matrix = (a + a.T) / 2
        op_matrix -= (np.linalg.eigvalsh(op_matrix).max() + 0.5) * np.eye(norbs)
        assert np.all(np.linalg.eigvalsh(op_matrix) < 0)

        _, system, _ = _registers(norbs, 2)
        dim = 2 ** (2 * norbs)
        state = rng.standard_normal(dim) + 1j * rng.standard_normal(dim)
        state /= np.linalg.norm(state)

        got, _ = _apply_block_encoding(op_matrix, 2, state)

        assert np.allclose(got, _reference_block_matrix(op_matrix, system, 2) @ state, atol=1e-8)


    def test_singular_matrix(self):
        """Test that a zero eigenvalue is encoded correctly: zero weight and no sign phase."""
        op_matrix = np.array([[1.0, 1.0], [1.0, 1.0]])

        _, system, _ = _registers(2, 2)
        dim = 2 ** (2 * 2)
        rng = np.random.default_rng(1000)
        state = rng.standard_normal(dim) + 1j * rng.standard_normal(dim)
        state /= np.linalg.norm(state)

        got, _ = _apply_block_encoding(op_matrix, 2, state)

        assert np.allclose(got, _reference_block_matrix(op_matrix, system, 2) @ state, atol=1e-8)


    @pytest.mark.parametrize("mu_bits", [1, 2, 3])
    def test_within_precision_bound(self, mu_bits):
        """Test that the gap to the ideal operator stays inside the O(L / 2**mu) alias bound."""
        rng = np.random.default_rng(1000 * mu_bits)
        a = rng.standard_normal((2, 2))
        op_matrix = (a + a.T) / 2

        _, system, _ = _registers(2, mu_bits)

        block = _encoded_block(op_matrix, mu_bits)

        error = np.abs(block - _reference_block_matrix(op_matrix, system_wires=system)).max()
        assert error <= 1 / 2**mu_bits
