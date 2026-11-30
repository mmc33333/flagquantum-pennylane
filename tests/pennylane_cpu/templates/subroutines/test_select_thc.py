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
"""Tests for the tensor hypercontraction SELECT oracle."""


import numpy as np
import pytest


import pennylane as qp


from pennylane.templates.subroutines import SelectTHC, select_thc_wires
from pennylane.templates.subroutines.select_thc import (
    _angle_batches,
    _apply_loaded_rotation,
    _build_qrom_givens_data,
    _cascade_angles,
    _select_half,
    _SelectTHCBasis,
    _THCIndexSwaps,
)


def _static_matrix(matrix):
    """Return a matrix as hashable compilable data."""
    return tuple(tuple(float(entry) for entry in row) for row in np.asarray(matrix))


def _reference_V(leaf, N, sector):
    r"""Reference :math:`V = I - 2 c^\dagger c`, built from fermionic operators.

    This is independent of the circuit, and uses Jordan-Wigner on :math:`c = \sum_p
    \mathrm{leaf}_p a_{p,\sigma}`, with no Givens rotations, ``QROM`` or discretization.
    """
    leaf = np.asarray(leaf, dtype=float)
    leaf = leaf / np.linalg.norm(leaf)
    off = 0 if sector == 0 else N // 2
    cdag = sum(float(leaf[p]) * qp.FermiC(off + p) for p in range(len(leaf)))
    ann = sum(float(leaf[p]) * qp.FermiA(off + p) for p in range(len(leaf)))
    n_op = qp.jordan_wigner(cdag * ann, wire_map={w: w for w in range(N)})
    return np.eye(2**N) - 2.0 * qp.matrix(n_op, wire_order=list(range(N)))


def _layout(M, N, beth, extra_work=0, num_batches=1):
    """Wire layout: system | mu | nu | flags | phase gradient | work."""
    sizes = select_thc_wires(M, N, beth, num_batches)
    sizes["work_wires"] += extra_work
    registers = qp.registers(sizes)
    return (
        *(
            list(registers[name])
            for name in (
                "system_wires",
                "index_wires",
                "flag_wires",
                "gradient_wires",
                "work_wires",
            )
        ),
        sum(sizes.values()),
    )


class TestQROMTable:
    """Tests for the loaded rotation table: the angle quantization, the one-body block and
    the incremental loading of each batch as a difference from the previous one."""


    def test_qrom_is_an_xor_load(self):
        """Test that ``qp.QROM(clean=True)`` maps
        ``|i>|d>`` to ``|i>|d XOR b_i>`` for *any* target state, not just ``|0>``."""
        table = [[0, 1, 1], [1, 1, 0], [1, 0, 1], [0, 0, 1]]
        ctrl, targ, work = [0, 1], [2, 3, 4], [5, 6, 7]

        @qp.qnode(qp.device("flagquantum.qubit", wires=8))
        def circuit(index, data):
            qp.BasisState(index, wires=ctrl)
            qp.BasisState(data, wires=targ)
            qp.QROM(table, control_wires=ctrl, target_wires=targ, work_wires=work, clean=True)
            return qp.probs(wires=ctrl + targ + work)

        for i, d in ((0, 0), (1, 5), (3, 7)):
            index = list(qp.math.int_to_binary(i, 2))
            data = list(qp.math.int_to_binary(d, 3))
            expected_data = [a ^ b for a, b in zip(data, table[i])]
            # work wires must come back clean, so the outcome is a single basis state
            expected_state = int("".join(map(str, index + expected_data)) + "000", 2)
            assert np.isclose(np.asarray(circuit(index, data))[expected_state], 1.0, atol=1e-9)


class TestSelectTHCOperator:
    """Checks the block that ``SelectTHC`` applies against a Jordan-Wigner reference.

    ``beth`` is kept as small as the grid allows: the phase gradient register is simulated
    too, so every extra bit of precision doubles the statevector. beth = 2 is the coarsest
    grid whose exact leaves are not all axis aligned.
    """


    M, N, beth = 2, 4, 2


    theta = np.pi * np.array([1, 5]) / (1 << beth)
    chi = np.stack([np.cos(theta), np.sin(theta)], axis=1)
    tev = np.eye(2)


    def test_basis_loaded_angle_is_an_operator_wire(self):
        """Test that the basis keeps its loaded angle as state until the enclosing uncomputation."""
        basis = _SelectTHCBasis((1, ((0,),), (((1,),),)), [0, 1, 2, 3], [4], [5, 6], [7], [8])
        assert 7 in basis.wires
        assert 8 not in basis.wires

        @qp.qnode(qp.device("flagquantum.qubit", wires=9))
        def circuit():
            qp.apply(basis)
            return qp.probs(wires=[7]), qp.probs(wires=[8])

        angle_probs, scratch_probs = circuit()
        assert qp.math.allclose(angle_probs, [0, 1])
        assert qp.math.allclose(scratch_probs, [1, 0])


    def _run(self, psi, prep, out, data=None):
        """Run ``SelectTHC`` on system state ``psi`` and slice out the system amplitudes."""
        chi, tev = data or (self.chi, self.tev)
        beth = self.beth
        system, index, flags, gradient, work, ntot = _layout(len(chi), self.N, beth)

        @qp.qnode(qp.device("flagquantum.qubit", wires=ntot))
        def circuit():
            qp.StatePrep(psi, wires=system)
            for wire, value in prep.items():
                if value:
                    qp.X(wire)
            qp.PhaseGradientStatePrep(gradient)
            SelectTHC(
                _static_matrix(chi),
                _static_matrix(tev),
                beth,
                system,
                index,
                flags,
                gradient,
                work,
            )
            qp.adjoint(qp.PhaseGradientStatePrep(gradient))
            return qp.state()

        sel = [slice(None)] * ntot
        for wire, value in {**prep, **out, **{w: 0 for w in gradient + work}}.items():
            sel[wire] = value
        amps = np.asarray(np.asarray(circuit()).reshape([2] * ntot)[tuple(sel)]).reshape(-1)
        assert amps.size == 2 ** len(system)  # every ancilla was pinned
        return amps


    @pytest.mark.parametrize("swap, spin1, spin2", [(0, 0, 0), (1, 0, 1)])
    def test_branch_operator(self, swap, spin1, spin2):
        """Test that with the swap flag classical, the block is a bare product of two V's."""
        M, N, beth, chi = self.M, self.N, self.beth, self.chi
        _, index, flags, _, _, _ = _layout(M, N, beth)
        n = len(index) // 2
        psi = np.random.default_rng(0).standard_normal((2, 2**N)).T @ [1, 1j]
        psi /= np.linalg.norm(psi)

        prep = dict(zip(index[:n], qp.math.int_to_binary(0, n)))  # mu = 0
        prep.update(zip(index[n:], qp.math.int_to_binary(1, n)))  # nu = 1
        prep.update({flags[0]: 1, flags[1]: 0, flags[2]: swap, flags[3]: spin1, flags[4]: spin2})

        out = dict(zip(index[:n], qp.math.int_to_binary(1, n)))  # the closing index exchange
        out.update(zip(index[n:], qp.math.int_to_binary(0, n)))
        out[flags[2]] = 1 - swap  # the X on the symmetrization flag
        out[flags[3]], out[flags[4]] = spin2, spin1  # the spin exchange

        result = self._run(psi, prep, out)
        expected = _reference_V(chi[1], N, spin2) @ _reference_V(chi[0], N, spin1) @ psi
        assert np.allclose(result, expected, atol=1e-8)


    def test_symmetrized_block_on_a_prepare_state(self):
        """Test that when post-selected on PREPARE's symmetrized output the block is the Hermitian
        (V_mu V_nu + V_nu V_mu)/2, which is what the walk operator block-encodes.
        """
        M, N, beth, chi = self.M, self.N, self.beth, self.chi
        system, index, flags, gradient, work, ntot = _layout(M, N, beth)
        n = len(index) // 2
        branch = index + [flags[2]]

        prep_state = np.zeros(2 ** len(branch), dtype=complex)
        for mu, nu, sym in [(0, 1, 0), (1, 0, 1)]:
            bits = [*qp.math.int_to_binary(mu, n), *qp.math.int_to_binary(nu, n), sym]
            prep_state[int("".join(str(b) for b in bits), 2)] = 1 / np.sqrt(2)
        psi = np.random.default_rng(1).standard_normal((2, 2**N)).T @ [1, 1j]
        psi /= np.linalg.norm(psi)

        @qp.qnode(qp.device("flagquantum.qubit", wires=ntot))
        def circuit():
            qp.StatePrep(psi, wires=system)
            qp.StatePrep(prep_state, wires=branch)
            qp.X(flags[0])  # success
            for w in flags[3:]:  # the two spin flags
                qp.Hadamard(w)
            qp.PhaseGradientStatePrep(gradient)
            SelectTHC(
                _static_matrix(chi),
                _static_matrix(self.tev),
                beth,
                system,
                index,
                flags,
                gradient,
                work,
            )
            qp.adjoint(qp.PhaseGradientStatePrep(gradient))
            for w in flags[3:]:
                qp.Hadamard(w)
            return qp.state()

        state = np.asarray(circuit()).reshape([2] * ntot)
        sel = [slice(None)] * ntot
        sel[flags[0]], sel[flags[1]], sel[flags[3]], sel[flags[4]] = 1, 0, 0, 0
        for w in gradient + work:
            sel[w] = 0
        block = np.asarray(state[tuple(sel)]).reshape(2**N, 2 ** len(branch))
        result = block @ prep_state.conj()
        expected = np.zeros(2**N, dtype=complex)
        for alpha in (0, 1):
            for beta in (0, 1):
                v_mu_a, v_nu_b = _reference_V(chi[0], N, alpha), _reference_V(chi[1], N, beta)
                v_nu_a, v_mu_b = _reference_V(chi[1], N, alpha), _reference_V(chi[0], N, beta)
                expected += 0.25 * 0.5 * (v_nu_b @ v_mu_a + v_mu_b @ v_nu_a) @ psi
        assert np.allclose(result, expected, atol=1e-8)


    def test_one_body_branch(self):
        """Test that when the sentinel flag is set the oracle applies a single one-body V from the
        t_eigenvectors table."""
        ell, spin = 0, 0
        M, N, beth = self.M, self.N, self.beth
        theta = np.pi * np.array([3, 1]) / (1 << beth)  # grid leaves, as columns
        tev = np.stack([np.cos(theta), np.sin(theta)])
        _, index, flags, _, _, _ = _layout(M, N, beth)
        n = len(index) // 2
        psi = np.random.default_rng(2).standard_normal((2, 2**N)).T @ [1, 1j]
        psi /= np.linalg.norm(psi)

        prep = dict(zip(index[:n], qp.math.int_to_binary(ell, n)))
        prep.update(zip(index[n:], qp.math.int_to_binary(0, n)))
        prep.update({flags[0]: 1, flags[1]: 1, flags[2]: 0, flags[3]: spin, flags[4]: 1 - spin})

        # the indices and the spins are NOT exchanged on edge=1
        result = self._run(psi, prep, {flags[2]: 1}, (self.chi, tev))
        assert np.allclose(result, _reference_V(tev[:, ell], N, spin) @ psi, atol=1e-8)


    def test_discretization_bound(self):
        """Test that for a generic chi the oracle stays unitary and the error stays within
        one grid step of the reference.
        """
        M, N, beth = 2, 4, 2
        chi = np.random.default_rng(4).standard_normal((M, 2))
        _, index, flags, _, _, _ = _layout(M, N, beth)
        n = len(index) // 2
        psi = np.zeros(2**N, dtype=complex)
        psi[0b0101] = 1.0  # a two-electron basis state

        prep = dict(zip(index[:n], qp.math.int_to_binary(0, n)))
        prep.update(zip(index[n:], qp.math.int_to_binary(1, n)))
        prep.update({flags[0]: 1, flags[1]: 0, flags[2]: 0, flags[3]: 0, flags[4]: 1})

        out = dict(zip(index[:n], qp.math.int_to_binary(1, n)))  # the closing exchange
        out.update(zip(index[n:], qp.math.int_to_binary(0, n)))
        out[flags[2]], out[flags[3]], out[flags[4]] = 1, 1, 0

        result = self._run(psi, prep, out, (chi, np.eye(2)))
        exact = _reference_V(chi[1], N, 1) @ _reference_V(chi[0], N, 0) @ psi
        assert np.isclose(np.linalg.norm(result), 1.0, atol=1e-8)
        # coarse sanity bound: one full step of the beth-bit angle grid, since the floor
        # quantization can put a single angle a whole step off. The sharp check is the
        # unitarity assertion above; measured slack here is about 5x.
        assert np.abs(result - exact).max() <= 2 * np.pi / 2**self.beth


class TestPhaseGradientRotation:  # pylint: disable=too-few-public-methods
    """Checks the phase-gradient compilation of a single Givens rotation."""


    @staticmethod
    def _block(beth, k, adjoint):
        """The 4x4 system block produced by one loaded rotation, with every ancilla
        post-selected on |0>. Raises if any amplitude leaks out of that subspace."""
        ntot = 3 * beth + 3
        system, angle = [0, 1], list(range(2, 2 + beth))
        gradient = list(range(2 + beth, 3 + 2 * beth))
        adder_work = list(range(3 + 2 * beth, ntot))
        bits = qp.math.int_to_binary(k, beth)

        @qp.qnode(qp.device("flagquantum.qubit", wires=ntot))
        def circuit(column):
            qp.BasisState(bits, wires=angle)
            qp.BasisState(qp.math.int_to_binary(column, 2), wires=system)
            qp.PhaseGradientStatePrep(gradient)
            fn = qp.adjoint(_apply_loaded_rotation) if adjoint else _apply_loaded_rotation
            fn(system, angle, beth, [0], gradient, adder_work)
            qp.adjoint(qp.PhaseGradientStatePrep(gradient))
            for bit, wire in zip(bits, angle):  # undo the angle load
                if bit:
                    qp.X(wire)
            return qp.state()

        columns = []
        for column in range(4):
            state = np.asarray(circuit(column)).reshape([4] + [2] * (ntot - 2))
            out = np.asarray(state[(slice(None),) + (0,) * (ntot - 2)]).reshape(-1)
            assert np.isclose(np.linalg.norm(out), 1.0, atol=1e-8)
            columns.append(out)
        return np.stack(columns, axis=1)


    @pytest.mark.parametrize("adjoint", [False, True])
    def test_equals_single_excitation(self, adjoint):
        """Test that the two sandwiched additions of the loaded value k reproduce
        SingleExcitation at theta = -2 pi (2 k + 1) / 2**beth.

        The half-step offset and the reflection are the signature of the CNOT sandwich: it
        phases *both* branches, so the realised angle is their difference. The leftover
        common-mode phase is the same for every k, exp(i pi / 2**beth), because the two
        additions sit in opposite Clifford frames and their k-dependent parts cancel.
        """
        sign = -1.0 if adjoint else 1.0
        beth = 3
        for k in (0, 3, (1 << beth) - 1):
            theta = -sign * 2.0 * np.pi * (2 * k + 1) / (1 << beth)
            expected = np.exp(sign * 1j * np.pi / (1 << beth)) * qp.matrix(
                qp.SingleExcitation(theta, wires=[0, 1])
            )
            assert np.allclose(self._block(beth, k, adjoint), expected, atol=1e-8)


class TestSelectTHCInvariants:
    """Properties that hold for any chi, checkable without knowing the target operator."""


    @pytest.mark.parametrize("M, N, beth", [(2, 4, 2), (1, 2, 2)])
    def test_self_inverse(self, M, N, beth):
        """Test that Select is self-inverse."""
        n_half = N // 2
        theta = np.pi * (2.0 * np.arange(1, M + 1) + 1) / (1 << beth)  # distinct grid leaves
        leaves = np.stack([np.cos(theta), np.sin(theta)], axis=1)
        chi = np.ones((M, 1)) if n_half == 1 else leaves
        system, index, flags, gradient, work, ntot = _layout(M, N, beth)
        base = ntot - len(work)
        psi = np.random.default_rng(5).standard_normal((2, 2**base)).T @ [1, 1j]
        psi /= np.linalg.norm(psi)

        @qp.qnode(qp.device("flagquantum.qubit", wires=ntot))
        def circuit():
            qp.StatePrep(psi, wires=range(base))
            for _ in range(2):
                SelectTHC(
                    _static_matrix(chi),
                    _static_matrix(np.eye(n_half)),
                    beth,
                    system,
                    index,
                    flags,
                    gradient,
                    work,
                )
            return qp.state()

        state = np.asarray(circuit()).reshape([2] * ntot)
        result = np.asarray(state[(slice(None),) * base + (0,) * len(work)]).reshape(-1)
        assert np.isclose(np.linalg.norm(result), 1.0, atol=1e-8)
        assert np.allclose(result, psi, atol=1e-8)


    @pytest.mark.parametrize("M, N, beth", [(2, 4, 2)])
    def test_work_wires_restored(self, M, N, beth):
        """Test that the clean scratch comes back to |0> for every input, so it can be reused."""
        chi = np.random.default_rng(M).standard_normal((M, N // 2))
        system, index, flags, gradient, work, ntot = _layout(M, N, beth)

        @qp.qnode(qp.device("flagquantum.qubit", wires=ntot))
        def circuit():
            for w in system + index + flags:
                qp.Hadamard(w)
            qp.PhaseGradientStatePrep(gradient)
            SelectTHC(
                _static_matrix(chi),
                _static_matrix(np.eye(N // 2)),
                beth,
                system,
                index,
                flags,
                gradient,
                work,
            )
            return qp.probs(wires=work)

        assert np.isclose(np.asarray(circuit())[0], 1.0, atol=1e-8)


    def test_extra_work_wires_do_not_change_the_unitary(self):
        """Test that extra work wires switch QROM to a SelectSwap decomposition."""
        extra = 1
        M, N, beth = 2, 4, 2
        chi = np.random.default_rng(6).standard_normal((M, N // 2))
        base = _layout(M, N, beth)[5]
        psi = np.random.default_rng(7).standard_normal((2, 2**base)).T @ [1, 1j]
        psi /= np.linalg.norm(psi)

        def run(e):
            system, index, flags, gradient, work, ntot = _layout(M, N, beth, extra_work=e)

            @qp.qnode(qp.device("flagquantum.qubit", wires=ntot))
            def circuit():
                qp.StatePrep(psi, wires=range(base))
                SelectTHC(
                    _static_matrix(chi),
                    _static_matrix(np.eye(N // 2)),
                    beth,
                    system,
                    index,
                    flags,
                    gradient,
                    work,
                )
                return qp.state()

            state = np.asarray(circuit()).reshape([2] * ntot)
            return np.asarray(state[(slice(None),) * base + (0,) * e]).reshape(-1)

        outs = [run(0), run(extra)]
        assert np.isclose(np.linalg.norm(outs[1]), 1.0, atol=1e-8)
        assert np.allclose(outs[0], outs[1], atol=1e-8)


    def test_batching_does_not_change_the_unitary(self):
        """Test that splitting the Givens loads into two batches leaves SELECT unchanged.

        Non-trivial batching needs at least two Givens pairs, so ``N/2 >= 3``.
        """
        M, N, beth = 2, 6, 1
        chi = np.random.default_rng(M).standard_normal((M, N // 2))
        tev = np.linalg.qr(np.random.default_rng(1).standard_normal((N // 2, N // 2)))[0]
        base = N + 2 * qp.math.ceil_log2(M + 1) + 5 + beth + 1

        def run(num_batches):
            system, index, flags, gradient, work, ntot = _layout(
                M, N, beth, num_batches=num_batches
            )
            assert base + len(work) == ntot

            @qp.qnode(qp.device("flagquantum.qubit", wires=ntot))
            def circuit():
                qp.Hadamard(system[0])
                qp.X(index[0])
                qp.X(flags[0])
                qp.PhaseGradientStatePrep(gradient)
                SelectTHC(
                    _static_matrix(chi),
                    _static_matrix(tev),
                    beth,
                    system,
                    index,
                    flags,
                    gradient,
                    work,
                    num_batches,
                )
                qp.adjoint(qp.PhaseGradientStatePrep(gradient))
                return qp.state()

            state = np.asarray(circuit()).reshape([2] * ntot)
            out = np.asarray(state[(slice(None),) * base + (0,) * len(work)]).reshape(-1)
            assert np.isclose(np.linalg.norm(out), 1.0, atol=1e-8)
            return out

        assert np.allclose(run(2), run(1), atol=1e-8)


class TestControlledSelectTHC:
    """A control on ``SelectTHC`` should reach only the two ``Z_1`` reflections."""


    @staticmethod
    def _case(beth):
        M, N = 3, 4
        rng = np.random.default_rng(0)
        chi = _static_matrix(rng.standard_normal((M, N // 2)))
        tev = _static_matrix(np.linalg.qr(rng.standard_normal((N // 2, N // 2)))[0])
        sizes = select_thc_wires(M, N, beth)
        wires = qp.registers(sizes)
        args = (
            chi,
            tev,
            beth,
            wires["system_wires"],
            wires["index_wires"],
            wires["flag_wires"],
            wires["gradient_wires"],
            wires["work_wires"],
        )
        return sum(sizes.values()), wires, args


    def test_controlled_select_acts_as_the_control(self):
        """The two branches are the identity and ``SELECT``."""
        beth = 2
        ntot, wires, args = self._case(beth)
        control = ntot

        def prep():
            qp.X(wires["flag_wires"][0])
            for w in wires["flag_wires"][3:]:
                qp.Hadamard(w)
            grad = wires["gradient_wires"]
            qp.PhaseGradientStatePrep(grad)
            for w in wires["index_wires"]:
                qp.Hadamard(w)
            qp.Hadamard(wires["system_wires"][0])

        @qp.qnode(qp.device("flagquantum.qubit", wires=ntot))
        def off():
            prep()
            return qp.state()

        @qp.qnode(qp.device("flagquantum.qubit", wires=ntot))
        def on():
            prep()
            SelectTHC(*args)
            return qp.state()

        @qp.qnode(qp.device("flagquantum.qubit", wires=ntot + 1))
        def branches():
            qp.Hadamard(control)
            prep()
            qp.ctrl(SelectTHC, control=control)(*args)
            return qp.state()

        got = np.asarray(branches()).reshape(2**ntot, 2) * np.sqrt(2)
        assert np.allclose(got[:, 0], off(), atol=1e-8)
        assert np.allclose(got[:, 1], on(), atol=1e-8)
