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
Tests for the TrotterCDF template.

Correctness is checked definitionally: for an identity-leaf (Trotter-exact) Hamiltonian the
base and both controlled constructions are compared against ``expm(-i H t)`` of the
Hamiltonian implied by the CDF definition. Only the leaf-handling helpers, which those
identity-leaf checks do not exercise, are additionally unit tested. There are two controlled
variants selected by the ``double_phase`` flag: the default (``False``) genuine controlled
unitary and the (``True``) double-phase Hadamard-test circuit of Fig. 6 of arXiv:2506.15784.
"""


import numpy as np
import pytest


jax = pytest.importorskip("jax")


import pennylane as qp


from pennylane.numeric_hamiltonians import CDFHamiltonian
from pennylane.templates.subroutines.time_evolution.trotter_cdf import (
    _apply_system_basis_rotation,
    _apply_two_body_diagonal_with_work_wires,
    _cdf_resource_counts,
    _controlled_trotter_cdf_decomp,
    _energy_shift,
    _merge_leaves,
    _multi_controlled_trotter_cdf_decomp,
    _trotter_cdf_decomposition,
)


from pennylane.typing import Float, Wire


from pennylane_cpu.support.trotter_test_helpers import (
    CATALYST_GATE_SET_DOUBLE_PHASE,
    CATALYST_GATE_SET_GENUINE,
    _single_z,
    assert_merged_trotter_matches,
    assert_resource_counts_match,
    cdf_reference_hamiltonian,
    control_branches,
    hadamard_test,
    random_orthogonal,
)


pytestmark = pytest.mark.jax


def toy_hamiltonian_cdf_generator(seed, abstract=False):
    """Synthetic CDF (electronic-structure) Hamiltonian: 2 spatial orbitals
    (4 qubits, alpha/beta interleaved), 1 two-body fragment."""
    rng = np.random.default_rng(seed)
    num_orbitals = 2

    eps = rng.normal(size=num_orbitals) * 0.4
    one_body_core = np.diag(eps)
    one_body_leaf = random_orthogonal(num_orbitals, rng)

    lam = rng.normal(size=(num_orbitals, num_orbitals)) * 0.3
    core_2b = np.expand_dims(lam, axis=0)
    leaf_2b = np.expand_dims(random_orthogonal(num_orbitals, rng), axis=0)

    core_tensors = np.concatenate([np.expand_dims(one_body_core, axis=0), core_2b], axis=0)
    leaf_tensors = np.concatenate([np.expand_dims(one_body_leaf, axis=0), leaf_2b], axis=0)
    nuc_constant = 0.6

    if abstract:
        core_tensors = Float[core_tensors.shape]
        leaf_tensors = Float[leaf_tensors.shape]
        nuc_constant = Float

    return core_tensors, leaf_tensors, nuc_constant, num_orbitals


@pytest.fixture
def toy_hamiltonian_cdf_concrete(seed):
    core_tensors, leaf_tensors, nuc_constant, num_orbitals = toy_hamiltonian_cdf_generator(seed)

    hamiltonian = CDFHamiltonian(
        core_tensors=core_tensors, leaf_tensors=leaf_tensors, nuc_constant=nuc_constant
    )

    return hamiltonian, num_orbitals


class TestTwoBodyWorkWireDecomposition:
    """Check the clean-work-wire two-body layer independently of Trotter and basis rotations."""


    @pytest.mark.catalyst
    def test_analyze_concrete_resources(self):
        """Tests that the compiler preserves fractional loop hints, which assert_valid does not exercise."""
        core = jax.numpy.ones((3, 3))
        wires = jax.numpy.arange(6)

        @qp.qjit(capture=True, target="mlir")
        @qp.qnode(qp.device("null.qubit", wires=9))
        def circuit():
            _apply_two_body_diagonal_with_work_wires(core, wires, 0.1, [6], False, [7, 8])
            return qp.expval(qp.Z(0))

        resources = qp.analyze(circuit, level=0)().resources
        assert not resources.is_symbolic
        assert resources.counts == {
            "CNOT": 12,
            "CRZ": 6,
            "TemporaryAND": 5,
            "Adjoint(TemporaryAND)": 5,
        }


class TestIntegration:
    """Integration tests via the graph-based decomposition system."""


    @pytest.mark.catalyst
    @pytest.mark.parametrize(
        "mode", ["uncontrolled", "standard_control", "double_phase", "multiple_controls"]
    )
    def test_work_wire_decomposition_catalyst(self, toy_hamiltonian_cdf_concrete, mode):
        """Compile the optimized layer with separate CDF and control work registers."""
        ham, num_orbitals = toy_hamiltonian_cdf_concrete
        num_system = 2 * num_orbitals
        system_wires = list(range(num_system))
        num_controls = 2 if mode == "multiple_controls" else 1
        control_wires = list(range(num_system, num_system + num_controls))
        work_wires = [num_system + num_controls, num_system + num_controls + 1]
        num_wires = num_system + 2 * num_controls + 1
        control_work_wires = list(range(work_wires[-1] + 1, num_wires))
        control_values = [1, 0] if mode == "multiple_controls" else [1]
        gate_set = CATALYST_GATE_SET_GENUINE | {
            "Cond",
            "CRZ",
            "IsingZZ",
            "GlobalPhase",
            "HybridAdjoint",
            "Toffoli",
            "PauliX",
        }

        def circuit(t, clean_wires):
            for wire in system_wires:
                qp.H(wire)
            if mode != "uncontrolled":
                for wire in control_wires:
                    qp.H(wire)
            op = qp.TrotterCDF(
                t,
                2,
                ham,
                system_wires,
                double_phase=mode == "double_phase",
                work_wires=clean_wires,
            )
            if mode != "uncontrolled":
                qp.ctrl(
                    op,
                    control=control_wires,
                    control_values=control_values,
                    work_wires=control_work_wires if clean_wires else [],
                    work_wire_type="zeroed",
                )
            return qp.state()

        @qp.qjit(capture=False)
        @qp.transforms._tape_decompose(gate_set=gate_set)
        @qp.qnode(qp.device("lightning.qubit", wires=num_wires))
        def optimized(t):
            return circuit(t, work_wires)

        @qp.qnode(qp.device("default.qubit", wires=num_wires))
        def reference(t):
            return circuit(t, ())

        assert qp.math.allclose(optimized(0.31), reference(0.31), atol=1e-9, rtol=0)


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
        N = 2
        L = 1
        rng = np.random.default_rng(seed)
        hamiltonian = CDFHamiltonian(
            core_tensors=rng.random((L + 1, N, N)),
            leaf_tensors=rng.random((L + 1, N, N)),
            nuc_constant=0.5,
        )
        registers = qp.registers({"hadamard": 1, "system": 2 * N})

        @qp.qjit(capture=False)
        @qp.transforms._tape_decompose(gate_set=target_gates)
        @qp.qnode(qp.device("lightning.qubit"))
        def trotter_circuit():
            qp.H(registers["hadamard"])
            qp.ctrl(
                qp.TrotterCDF(
                    1.0, 10, hamiltonian, wires=registers["system"], double_phase=double_phase
                ),
                control=registers["hadamard"],
            )
            return qp.expval(qp.X(registers["hadamard"]))

        assert not np.isclose(trotter_circuit(), 0)
