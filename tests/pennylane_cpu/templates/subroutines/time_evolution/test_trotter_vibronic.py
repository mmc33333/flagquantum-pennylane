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
"""Tests for the ``TrotterVibronic`` template."""


import numpy as np
import pytest


import pennylane as qp


from pennylane.templates.subroutines import AQFT, QROM, SemiAdder


from pennylane.templates.subroutines.time_evolution.trotter_vibronic import (
    _diagonalization_matrix,
    _diagonalize_probs,
    _diagonalize_vibronic_circuit,
    _half_signed_out_multiplier,
    _momentum_coefficients,
    _num_applied_terms,
    _position_coefficients,
    _validate_registers,
    _wires_are_concrete,
)
from pennylane.transforms.decompositions import make_rz_to_phase_gradient_decomp


def make_wires(n_states, n_modes, k=3, b=3, num_extra_pg_wires=0):
    """Create the wire registers required by :class:`~.TrotterVibronic`."""
    n = int(qp.math.ceil_log2(n_states))
    sizes = {
        "electronic": n,
        "vib_wires": n_modes * k,
        "cache": 2 * k,
        "coefficients": b,
        "phase_gradient": b + num_extra_pg_wires,
        "work": max(n - 1, b + 1, 2 * k + 2),
    }
    return qp.registers(sizes)


def make_op(
    hamiltonian, wires, evolution_time=0.52, num_trotter_steps=1, aqft_order=None, **kwargs
):
    """Construct a :class:`~.TrotterVibronic` operator from a Hamiltonian and wire registers."""
    if aqft_order is None and getattr(hamiltonian, "num_modes", None):
        k = len(wires["vib_wires"]) // hamiltonian.num_modes
        # ``None`` resolves to ``k - 1`` in the template, which triggers AQFT's QFT-equivalence
        # warning; use a genuine approximate order on the usual ``k >= 3`` test grids.
        if k >= 3:
            aqft_order = 1
    return qp.TrotterVibronic(
        evolution_time=evolution_time,
        num_trotter_steps=num_trotter_steps,
        hamiltonian=hamiltonian,
        electronic_wires=wires["electronic"],
        vib_wires=wires["vib_wires"],
        cache_wires=wires["cache"],
        coefficient_wires=wires["coefficients"],
        phase_gradient_wires=wires["phase_gradient"],
        work_wires=wires["work"],
        aqft_order=aqft_order,
        **kwargs,
    )


def count_ops(queue, *op_types):
    return sum(isinstance(op, op_types) for op in queue)


@pytest.mark.parametrize(
    "sizes, x, y, z",
    [
        ((3, 3, 6), 3, -3, 5),
        ((3, 3, 6), 2, 3, 1),
        ((3, 3, 6), 4, -1, 0),
        ((3, 3, 6), 7, -4, 9),
        ((3, 1, 4), 5, -1, 2),
        ((3, 1, 4), 5, 0, 2),
        ((2, 4, 3), 3, -6, 1),
        ((3, 5, 4), 6, -16, 3),
    ],
)
def test_half_signed_out_multiplier(sizes, x, y, z):
    """Test that the half-signed multiplier computes ``(z + x*y) mod 2^k`` for a signed ``y``,
    restores the input registers and leaves the work wires clean."""
    num_x, num_y, num_out = sizes
    x_wires, y_wires = list(range(num_x)), list(range(num_x, num_x + num_y))
    output_wires = list(range(num_x + num_y, num_x + num_y + num_out))
    work_wires = list(range(num_x + num_y + num_out, num_x + num_y + 2 * num_out + 1))
    y_unsigned = y % 2**num_y
    expected = (z + x * y) % 2**num_out
    dev = qp.device("flagquantum.qubit")

    @qp.qnode(dev)
    def circuit():
        qp.BasisState(qp.math.int_to_binary(x, len(x_wires)), wires=x_wires)
        qp.BasisState(qp.math.int_to_binary(y_unsigned, len(y_wires)), wires=y_wires)
        qp.BasisState(qp.math.int_to_binary(z, len(output_wires)), wires=output_wires)
        _half_signed_out_multiplier(x_wires, y_wires, output_wires, work_wires)
        return qp.probs(wires=x_wires + y_wires + output_wires + work_wires)

    # the circuit permutes basis states, so the output is a single basis state
    expected_state = ((x * 2**num_y + y_unsigned) * 2**num_out + expected) * 2 ** len(work_wires)
    assert int(np.argmax(circuit())) == expected_state


def test_default_qubit_execution():
    """Test that a small vibronic Trotter circuit executes on default.qubit."""
    n_states, n_modes, k, b = 2, 1, 3, 2
    n = int(qp.math.ceil_log2(n_states))
    hamiltonian = qp.VibronicHamiltonian(
        constant=np.zeros((1, n_states, n_states)),
        linear=np.zeros((1, n_states, n_states, n_modes)),
        quadratic=np.zeros((1, n_states, n_states, n_modes, n_modes)),
        kinetic=np.einsum("ab,cd->abcd", np.eye(n_states), np.diag(0.3 * np.ones(n_modes))),
    )
    wires = qp.registers(
        {
            "electronic": n,
            "vib_wires": n_modes * k,
            "cache": 2 * k,
            "coefficients": b,
            "phase_gradient": b,
            "work": max(n - 1, b + 1, 2 * k + 2),
        }
    )
    num_wires = max(w for reg in wires.values() for w in reg) + 1
    dev = qp.device("flagquantum.qubit", wires=num_wires)

    @qp.qnode(dev)
    def circuit():
        make_op(hamiltonian, wires, evolution_time=1.0, num_trotter_steps=1)
        return qp.state()

    state = circuit()
    assert np.all(np.isfinite(state))
    assert np.isclose(np.linalg.norm(state), 1.0)


def _binary_decimals_int(value, precision):
    """Integer that ``binary_decimals(value, precision, unit=2*pi)`` encodes (big-endian)."""
    bits = qp.math.binary_decimals(value, precision, unit=2 * np.pi)
    return int(np.dot(np.asarray(bits), 2 ** np.arange(precision)[::-1]))


def _phase_gradient_int(hamiltonian, wires, mode_value=0, electronic_state=0, evolution_time=1.0):
    """Run ``TrotterVibronic`` with the phase-gradient register prepared in ``|0>`` and return the
    integer it holds afterwards.

    Preparing the phase-gradient register (and everything else) in a computational basis state
    turns the phase-gradient arithmetic into an exact integer accumulation: every sub-operation
    permutes basis states, so the final register content is a single basis state whose integer can
    be predicted exactly from ``binary_decimals`` -- no phase-gradient resource state, no
    truncation error, no statevector comparison (see `Motlagh et al, arXiv:2411.13669`).
    """
    k = len(wires["vib_wires"])
    n = len(wires["electronic"])
    num_wires = max(w for reg in wires.values() for w in reg) + 1
    dev = qp.device("flagquantum.qubit", wires=num_wires)

    @qp.qnode(dev)
    def circuit():
        if mode_value:
            qp.BasisState(qp.math.int_to_binary(mode_value, k), wires=wires["vib_wires"])
        if electronic_state:
            qp.BasisState(qp.math.int_to_binary(electronic_state, n), wires=wires["electronic"])
        make_op(hamiltonian, wires, evolution_time=evolution_time, num_trotter_steps=1)
        return qp.probs(wires=wires["phase_gradient"])

    probs = circuit()
    return int(np.argmax(probs))


class TestNumericalCorrectness:
    """Exact checks of the accumulated phase-gradient integer (mod ``2**b``).

    Predicts the result from ``binary_decimals``; fails if the wrong phases are applied.
    """


    @pytest.mark.parametrize("electronic_state, m", [(0, 5), (1, 3)])
    def test_constant_term_phase(self, electronic_state, m):
        """A diagonal constant fragment adds ``binary_decimals(c/2)`` per pass (twice per step)."""
        n_states, n_modes, k, b = 2, 1, 3, 4
        # Choose the constant as an exact fraction of 2*pi so ``binary_decimals`` is exact:
        # ``c / 2 = 2*pi * m / 2**b``.
        c = 2 * np.pi * m / 2 ** (b - 1)
        constant = np.zeros((1, n_states, n_states))
        constant[0, electronic_state, electronic_state] = c
        hamiltonian = qp.VibronicHamiltonian(
            constant=constant,
            linear=np.zeros((1, n_states, n_states, n_modes)),
            quadratic=np.zeros((1, n_states, n_states, n_modes, n_modes)),
            kinetic=np.zeros((n_states, n_states, n_modes, n_modes)),
        )
        wires = make_wires(n_states, n_modes, k=k, b=b)
        got = _phase_gradient_int(hamiltonian, wires, electronic_state=electronic_state)
        # Coefficients are negated before loading (phase-gradient sign convention), so the
        # accumulated integer is ``-2 * m`` rather than ``2 * m`` (both mod ``2**b``).
        expected = (2 * _binary_decimals_int(-c / 2, b)) % (2**b)
        assert got == expected == (-2 * m) % (2**b)


    def test_linear_term_phase(self):
        """A linear fragment multiplies ``binary_decimals(lambda/2)`` by the (signed) mode value,
        exercising the half-signed multiplier."""
        n_states, n_modes, k, b = 2, 1, 3, 5
        m, q = 2, 3  # linear coefficient -> bd integer ``m``; positive mode value ``q``
        lam = 2 * np.pi * m / 2 ** (b - 1)
        linear = np.zeros((1, n_states, n_states, n_modes))
        linear[0, 0, 0, 0] = lam
        hamiltonian = qp.VibronicHamiltonian(
            constant=np.zeros((1, n_states, n_states)),
            linear=linear,
            quadratic=np.zeros((1, n_states, n_states, n_modes, n_modes)),
            kinetic=np.zeros((n_states, n_states, n_modes, n_modes)),
        )
        wires = make_wires(n_states, n_modes, k=k, b=b)
        got = _phase_gradient_int(hamiltonian, wires, mode_value=q, electronic_state=0)
        # Negated coefficient (see ``test_constant_term_phase``) times the (signed) mode value.
        expected = (2 * _binary_decimals_int(-lam / 2, b) * q) % (2**b)
        assert got == expected == (-2 * m * q) % (2**b)


    @pytest.mark.parametrize("num_extra_pg_wires", [0, 2])
    @pytest.mark.parametrize("mode_value", [0, 1, -1])
    def test_sign_matches_exact_evolution(self, mode_value, num_extra_pg_wires):
        """With a genuine phase-gradient state the template realizes ``e^{-iHt}`` (not
        ``e^{+iHt}``): the global sign that the integer-accumulation tests above cannot see.

        A single position fragment (kinetic zero) is diagonal, so one Trotter step is exact and
        the electronic register picks up the diagonal phase ``e^{-i theta_a}`` per electronic
        state ``a``. Comparing the measured relative phase against the exact one pins the sign.
        Phase-gradient wires beyond the first ``b`` must not change the result.
        """
        n_states, n_modes, k, b = 2, 1, 2, 3
        t = 1.0
        # Exact binary fractions of 2*pi (so ``binary_decimals`` is exact): coeff = 2*pi*m/2**(b-1).
        scale = 2 * np.pi / 2 ** (b - 1)
        const_m, lin_m, quad_m = [1, -1], [1, -1], [1, 0]
        constant = np.zeros((1, n_states, n_states))
        linear = np.zeros((1, n_states, n_states, n_modes))
        quadratic = np.zeros((1, n_states, n_states, n_modes, n_modes))
        for a in range(n_states):
            constant[0, a, a] = const_m[a] * scale
            linear[0, a, a, 0] = lin_m[a] * scale
            quadratic[0, a, a, 0, 0] = quad_m[a] * scale
        hamiltonian = qp.VibronicHamiltonian(
            constant=constant,
            linear=linear,
            quadratic=quadratic,
            kinetic=np.zeros((n_states, n_states, n_modes, n_modes)),
        )
        wires = make_wires(n_states, n_modes, k=k, b=b, num_extra_pg_wires=num_extra_pg_wires)
        num_wires = max(w for reg in wires.values() for w in reg) + 1
        dev = qp.device("flagquantum.qubit", wires=num_wires)

        @qp.qnode(dev)
        def circuit():
            qp.Hadamard(wires["electronic"][0])  # electronic |+>
            if mode_value:
                qp.BasisState(qp.math.int_to_binary(mode_value % 2**k, k), wires=wires["vib_wires"])
            qp.PhaseGradientStatePrep(wires["phase_gradient"])
            make_op(hamiltonian, wires, evolution_time=t, num_trotter_steps=1)
            return qp.density_matrix(wires=wires["electronic"])

        measured = np.angle(circuit()[1, 0])

        def theta(a):
            q = mode_value
            return t * (
                constant[0, a, a] + linear[0, a, a, 0] * q + quadratic[0, a, a, 0, 0] * q**2
            )

        expected = -(theta(1) - theta(0))  # arg(e^{-i theta_1} conj(e^{-i theta_0}))
        assert np.isclose(np.exp(1j * measured), np.exp(1j * expected))


    def test_kinetic_aqft_with_phase_gradient_rotations(self):
        """Test that the ``AQFT`` of the kinetic fragment may be decomposed into phase-gradient
        rotations that reuse the coefficient wires as angle wires, which requires the coefficient
        register to be zeroed during the ``AQFT``."""
        n_states, n_modes, k, b = 2, 1, 2, 4
        # The kinetic coefficient loads the bitstring 0101 into the coefficient register. For most
        # other bitstrings, a coefficient register that is occupied during the ``AQFT`` leads to a
        # global phase or to an error that commutes with the kinetic evolution, and thus would
        # not be detected.
        kinetic = 2 * np.pi * 11 / 2**b
        hamiltonian = qp.VibronicHamiltonian(
            constant=np.zeros((1, n_states, n_states)),
            linear=np.zeros((1, n_states, n_states, n_modes)),
            quadratic=np.zeros((1, n_states, n_states, n_modes, n_modes)),
            kinetic=np.einsum("ab,cd->abcd", np.eye(n_states), np.diag([kinetic])),
        )
        wires = make_wires(n_states, n_modes, k=k, b=b)
        num_wires = max(w for reg in wires.values() for w in reg) + 1
        rz_rule = make_rz_to_phase_gradient_decomp(
            wires["coefficients"], wires["phase_gradient"], wires["work"][: b - 1]
        )
        gate_set = {
            "Hadamard",
            "SWAP",
            "CNOT",
            "PauliX",
            "RX",
            "RY",
            "GlobalPhase",
            "MultiX",
            "C(MultiX)",
            "SemiAdder",
            "QROM",
            "OutMultiplier",
            "SignedOutSquare",
            "Adjoint(SignedOutSquare)",
            "PhaseGradientStatePrep",
        }

        @qp.qnode(qp.device("flagquantum.qubit", wires=num_wires))
        def circuit():
            mode_0, mode_1 = wires["vib_wires"]
            qp.Hadamard(mode_0)
            qp.Hadamard(mode_1)
            qp.RY(0.4, mode_1)
            qp.RX(0.7, mode_0)
            qp.CNOT([mode_0, mode_1])
            qp.PhaseGradientStatePrep(wires["phase_gradient"])
            make_op(hamiltonian, wires, evolution_time=1.0, num_trotter_steps=1)
            return qp.state()

        expected = circuit()
        # pylint: disable-next=protected-access
        pg_circuit = qp.transforms._tape_decompose(
            circuit, gate_set=gate_set, fixed_decomps={qp.RZ: rz_rule}
        )
        assert count_ops(qp.workflow.construct_tape(pg_circuit)().operations, SemiAdder) > 0
        assert np.isclose(np.abs(np.vdot(expected, pg_circuit())), 1.0)
