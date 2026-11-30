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
Tests for the TrotterCGF template.

Correctness is checked definitionally: for an identity-leaf (Trotter-exact) Hamiltonian the
base and both controlled constructions are compared against ``expm(-i H t)`` of the
Hamiltonian implied by the CGF definition. Only the leaf-handling helpers, which those
identity-leaf checks do not exercise, are additionally unit tested. There are two controlled
variants selected by the ``double_phase`` flag: the default (``False``) genuine controlled
unitary and the (``True``) double-phase Hadamard-test circuit of Fig. 6 of arXiv:2506.15784.
"""


import numpy as np
import pytest


import pennylane as qp


from pennylane.numeric_hamiltonians import CGFHamiltonian


from pennylane_cpu.support.trotter_test_helpers import (
    CATALYST_GATE_SET_DOUBLE_PHASE,
    CATALYST_GATE_SET_GENUINE,
    _single_z,
    assert_merged_trotter_matches,
    assert_resource_counts_match,
    cgf_reference_hamiltonian,
    control_branches,
    hadamard_test,
    random_orthogonal,
)


pytestmark = pytest.mark.jax


class TestIntegration:
    """Integration tests via the graph-based decomposition system."""


    @pytest.mark.catalyst
    @pytest.mark.parametrize(
        ("double_phase", "target_gates"),
        [
            (False, CATALYST_GATE_SET_GENUINE),
            (True, CATALYST_GATE_SET_DOUBLE_PHASE),
        ],
    )
    def test_catalyst_legacy_frontend(self, double_phase, target_gates, seed):
        """Test that the controlled template runs with the legacy catalyst frontend."""
        L = 2
        M = 2
        N = 2
        rng = np.random.default_rng(seed)
        hamiltonian = CGFHamiltonian(
            core_tensors=rng.random((L, M, M, N, N)),
            leaf_tensors=rng.random((L, M, N, N)),
            nuc_constant=0.5,
        )
        registers = qp.registers({"hadamard": 1, "system": M * N})

        @qp.qjit(capture=False)
        @qp.transforms._tape_decompose(gate_set=target_gates)  # pylint: disable=protected-access
        @qp.qnode(qp.device("lightning.qubit"))
        def trotter_circuit():
            qp.H(registers["hadamard"])
            qp.ctrl(
                qp.TrotterCGF(
                    1.0, 10, hamiltonian, wires=registers["system"], double_phase=double_phase
                ),
                control=registers["hadamard"],
            )
            return qp.expval(qp.X(registers["hadamard"]))

        assert not np.isclose(trotter_circuit(), 0)
