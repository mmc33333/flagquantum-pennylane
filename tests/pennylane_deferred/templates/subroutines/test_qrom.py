# Copyright 2018-2025 Xanadu Quantum Technologies Inc.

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
Tests for the QROM template.
"""


import math


import pytest


import pennylane as qp
from pennylane import numpy as np


from pennylane.templates.subroutines.qrom import (
    _calculate_select_swap_sizes,
    _count_tempAND_in_measurement_qrom,
    _measurement_qrom_inner,
    _qrom_measurement_condition,
    _qrom_measurement_decomposition,
    _qrom_measurement_resources,
    _qrom_unary_iteration,
    _select_swap,
)


class TestMeasurementQROM:
    """Test the correctness of the measurement-based QROM decomposition."""


    @pytest.mark.catalyst
    @pytest.mark.parametrize(
        ("num_bitstrings", "num_extra_controls", "adjoint", "dtype"),
        [
            (4, 0, False, bool),
            (3, 1, False, float),
            (3, 2, False, bool),
            (8, 0, False, bool),
            (16, 0, False, bool),
            (32, 0, False, bool),
            (8, 1, False, bool),
            (4, 0, True, float),
            (32, 0, True, bool),
        ],
        ids=[
            "outer",
            "extra-control",
            "extra-controls",
            "inner-pair",
            "inner-loop",
            "nested-ladders",
            "nested-ladders-extra-control",
            "adjoint",
            "nested-ladders-adjoint",
        ],
    )
    def test_graph_decomposition_dynamic_bitstrings(
        self, num_bitstrings, num_extra_controls, adjoint, dtype, seed
    ):
        """Dynamic tables update the base load and corrections, preserving phases and work wires."""
        num_controls = math.ceil(math.log2(num_bitstrings)) + num_extra_controls
        num_targets = 2
        num_work = num_controls - 1
        num_wires = num_controls + num_targets + num_work
        rng = np.random.default_rng(seed)
        logical_state = rng.normal(size=(2**num_controls, 2**num_targets)) + 1j * rng.normal(
            size=(2**num_controls, 2**num_targets)
        )
        logical_state /= qp.math.linalg.norm(logical_state)
        initial_state = qp.math.zeros((*logical_state.shape, 2**num_work), dtype=complex)
        initial_state[:, :, 0] = logical_state

        @qp.qjit(capture=True, seed=seed)
        @qp.decompose(
            gate_set=qp.gate_sets.CLIFFORD_T_PLUS_RZ | {"PauliMeasure"},
            fixed_decomps={
                "QROM": "_qrom_measurement_decomposition",
                "Adjoint(QROM)": "_qrom_measurement_decomposition",
            },
        )
        @qp.qnode(qp.device("lightning.qubit", wires=num_wires))
        def circuit(bitstrings):
            qp.StatePrep(initial_state.ravel(), wires=range(num_wires))
            op = qp.QROM(
                bitstrings,
                control_wires=range(num_controls),
                target_wires=range(num_controls, num_controls + num_targets),
                work_wires=range(num_controls + num_targets, num_wires),
            )
            if adjoint:
                qp.adjoint(op)
            return qp.state()

        # Change both the nonzero base row and the relative XOR masks between runtime inputs.
        for pattern in ((1, 2, 0, 3, 2, 3, 1, 0), (2, 2, 3, 2, 0, 1, 3, 1)):
            table = tuple(mask ^ offset for offset in range(4) for mask in pattern)[:num_bitstrings]
            bitstrings = qp.math.int_to_binary(qp.math.array(table), num_targets).astype(dtype)
            # Addresses >= num_bitstrings have no table entry, so their amplitudes stay
            # unchanged, including those selected by nonzero extra control bits.
            expected = initial_state.copy()
            for address, mask in enumerate(table):
                expected[address, :, 0] = logical_state[
                    address, qp.math.arange(2**num_targets) ^ mask
                ]
            # Include relative/global phases and the clean work register in the comparison.
            assert qp.math.allclose(circuit(bitstrings), expected.ravel())


    @pytest.mark.catalyst
    @pytest.mark.parametrize(
        "L",
        [3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 15, 16],
    )
    def test_correctness(self, L, seed):
        """Test correctness of measurement-based QROM for various sizes."""
        rng = np.random.default_rng(seed)
        n_target = 3
        n_input = math.ceil(math.log2(L))
        n_work = n_input - 1

        bitstrings = rng.choice(2, size=(L, n_target))

        total_wires = n_input + n_work + n_target
        dev = qp.device("lightning.qubit", wires=total_wires)

        wires = qp.registers(
            {"control_wires": n_input, "work_wires": n_work, "target_wires": n_target}
        )

        shots = 10

        @qp.qjit(capture=True)
        @qp.decompose(gate_set=qp.gate_sets.CLIFFORD_T_PLUS_RZ)
        @qp.set_shots(shots)
        @qp.qnode(dev)
        def circuit(j):
            qp.BasisState(
                qp.math.int_to_binary(j, len(wires["control_wires"])), wires=wires["control_wires"]
            )
            _qrom_measurement_decomposition(bitstrings=bitstrings, **wires, clean=True)
            return qp.sample(wires=wires["target_wires"]), qp.sample(wires=wires["work_wires"])

        for j in range(L):
            target_samples, work_samples = circuit(j)

            assert target_samples.shape == (shots, n_target)
            assert np.all(
                target_samples == bitstrings[j]
            ), f"L={L}, j={j}: got {target_samples}, expected {bitstrings[j]} (x{shots})"
            assert np.allclose(work_samples, 0), f"j={j}: work wires not clean, got {work_samples}"


    @pytest.mark.catalyst
    @pytest.mark.parametrize("L", range(1, 26))
    def test_no_phases_error(self, L, seed):
        """Test that QROM introduces no relative or global phases."""
        rng = np.random.default_rng(seed)
        n_target = 3

        n_input = max(1, math.ceil(math.log2(L)))
        n_work = max(1, n_input - 1)

        bitstrings = rng.integers(0, 2, size=(L, n_target)).tolist()

        total_wires = n_input + n_work + n_target
        dev = qp.device("lightning.qubit", wires=total_wires)

        control_wires = list(range(n_input))
        work_wires = list(range(n_input, n_input + n_work))
        target_wires = list(range(n_input + n_work, total_wires))

        x_state = rng.random(L) + 1j * rng.random(L)
        x_state /= np.linalg.norm(x_state)

        @qp.qjit(
            capture=True, seed=seed
        )  # Provide a seed for deterministic measurement projections
        @qp.decompose(gate_set=qp.gate_sets.CLIFFORD_T_PLUS_RZ)
        @qp.qnode(dev)
        def circuit():
            qp.StatePrep(x_state, wires=control_wires, pad_with=0.0)

            # Put target wires in |+> state, so that QROM should act like the identity overall.
            for wire in target_wires:
                qp.Hadamard(wire)

            _qrom_measurement_decomposition(
                bitstrings=bitstrings,
                control_wires=control_wires,
                target_wires=target_wires,
                work_wires=work_wires,
                clean=True,
            )

            return qp.state()

        control_state = np.zeros(2**n_input, dtype=complex)
        control_state[:L] = x_state
        work_state = np.zeros(2**n_work)
        work_state[0] = 1.0
        target_state = np.ones(2**n_target) / np.sqrt(2**n_target)
        expected = np.kron(np.kron(control_state, work_state), target_state)

        # Each execution samples new mid-circuit measurement outcomes, and the phase must be
        # correct for all of them.
        for _ in range(10):
            assert np.allclose(circuit(), expected)


    @pytest.mark.catalyst
    @pytest.mark.parametrize(
        "L",
        [3, 5, 6, 7, 9, 10, 11, 12, 13, 14, 15],
    )
    def test_out_of_range_maps_to_identity(self, L, seed):
        """Non-partial QROM: indices j in [L, 2**c) must map to the identity.

        For a non-power-of-two number of bitstrings, the unary iterator fires no
        operator on the out-of-range control states. Those states must therefore
        leave the target register untouched (it stays in |0>) and the work wires
        clean. This is exactly the property that distinguishes the non-partial
        decomposition from the partial one.
        """
        rng = np.random.default_rng(seed)
        n_target = 3
        n_input = math.ceil(math.log2(L))
        n_work = max(1, n_input - 1)

        # Sanity: there must actually be out-of-range states to test.
        assert L < 2**n_input, f"L={L} is a power of two; no out-of-range states"

        bitstrings = rng.choice(2, size=(L, n_target))

        total_wires = n_input + n_work + n_target
        dev = qp.device("lightning.qubit", wires=total_wires)

        wires = qp.registers(
            {"control_wires": n_input, "work_wires": n_work, "target_wires": n_target}
        )

        shots = 10

        @qp.qjit(capture=True)
        @qp.decompose(gate_set=qp.gate_sets.CLIFFORD_T_PLUS_RZ)
        @qp.set_shots(shots)
        @qp.qnode(dev)
        def circuit(j):
            qp.BasisState(
                qp.math.int_to_binary(j, len(wires["control_wires"])), wires=wires["control_wires"]
            )
            _qrom_measurement_decomposition(bitstrings=bitstrings, **wires, clean=True)
            return qp.sample(wires=wires["target_wires"]), qp.sample(wires=wires["work_wires"])

        for j in range(L, 2**n_input):
            target_samples, work_samples = circuit(j)

            assert target_samples.shape == (shots, n_target)
            assert np.allclose(
                target_samples, 0
            ), f"L={L}, out-of-range j={j}: target not identity, got {target_samples}"
            assert np.allclose(
                work_samples, 0
            ), f"L={L}, out-of-range j={j}: work wires not clean, got {work_samples}"


    @pytest.mark.catalyst
    @pytest.mark.parametrize(
        ("L", "n_extra"),
        [
            pytest.param(
                1,
                1,
                marks=pytest.mark.xfail(
                    reason="Controlled MultiX needs work wire support for control regions in Catalyst "
                    "(Catalyst #3376).",
                    strict=True,
                ),
            ),
            (1, 2),
            (4, 1),
            (4, 2),
            (4, 3),
            (5, 1),
            (5, 2),
            (3, 2),
            (8, 1),
            (8, 2),
            (2, 1),
            (2, 2),
        ],
    )
    def test_extra_control_wires(self, L, n_extra, seed):
        """Extra control wires (beyond ceil_log2(L)) must gate the whole QROM."""

        rng = np.random.default_rng(seed)
        n_target = 3
        n_input = math.ceil(math.log2(L)) + n_extra
        n_work = n_input - 1

        bitstrings = rng.choice(2, size=(L, n_target))

        total_wires = n_input + n_work + n_target
        dev = qp.device("lightning.qubit", wires=total_wires)

        wires = qp.registers(
            {"control_wires": n_input, "work_wires": n_work, "target_wires": n_target}
        )

        shots = 10

        @qp.qjit(capture=True)
        @qp.decompose(gate_set=qp.gate_sets.CLIFFORD_T_PLUS_RZ)
        @qp.set_shots(shots)
        @qp.qnode(dev)
        def circuit(j):
            qp.BasisState(
                qp.math.int_to_binary(j, len(wires["control_wires"])), wires=wires["control_wires"]
            )
            _qrom_measurement_decomposition(bitstrings=bitstrings, **wires, clean=True)
            return qp.sample(wires=wires["target_wires"]), qp.sample(wires=wires["work_wires"])

        for j in range(2**n_input):
            target_samples, work_samples = circuit(j)

            # Real data is loaded only when all extra (top) wires are zero, i.e. j < L.
            expected = bitstrings[j] if j < L else np.zeros(n_target, dtype=int)
            assert np.all(
                target_samples == expected
            ), f"L={L}, n_extra={n_extra}, j={j}: got {target_samples}, expected {expected}"
            assert np.allclose(
                work_samples, 0
            ), f"L={L}, n_extra={n_extra}, j={j}: work wires not clean, got {work_samples}"
