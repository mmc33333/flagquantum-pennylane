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
"""Tests for the Jones PhaseGradientStatePrep decomposition."""


import numpy as np
import pytest


import pennylane as qp


from pennylane.decomposition.decomposition_rule import _fix_decomp


from pennylane.transforms.decompositions.phase_gradient_state_prep_decomp import (
    _jones_num_rounds,
    _jones_register_sizes,
    _jones_seed,
    _jones_success_probabilities,
    make_phase_gradient_distillation_decomp,
)


def _seed_state(num_wires):
    state = np.array([1.0 + 0.0j])
    for index in range(num_wires):
        phase = np.exp(-1j * np.pi / 2**index) if index < 2 else 1
        state = np.kron(state, np.array([1, phase]) / np.sqrt(2))
    return state


def _distill(state):
    """Apply coefficient squaring in the Fourier basis and renormalize."""
    dim = len(state)
    squared = (np.sqrt(dim) * np.fft.ifft(state)) ** 2
    return np.fft.fft(squared / np.linalg.norm(squared)) / np.sqrt(dim)


def _simulate_schedule(num_wires):
    sizes = _jones_register_sizes(num_wires)
    state = _seed_state(sizes[0])
    for old_size, new_size in zip(sizes[:-1], sizes[1:], strict=True):
        tail = np.ones(2 ** (new_size - old_size)) / np.sqrt(2 ** (new_size - old_size))
        state = _distill(np.kron(state, tail))
    return state


@pytest.mark.catalyst
def test_qjit_graph_decomposition_and_analyze():
    """Test that the retry rule survives capture and graph decomposition to Clifford+T and
    MCM."""
    catalyst = pytest.importorskip("catalyst")
    num_wires = 3
    registers = qp.registers({"grad": num_wires, "aux": num_wires, "work": num_wires - 1})
    rule = make_phase_gradient_distillation_decomp(registers["aux"], registers["work"])
    gate_set = {
        "X",
        "Y",
        "Z",
        "T",
        "Adjoint(T)",
        "S",
        "Adjoint(S)",
        "CNOT",
        "GlobalPhase",
        "Hadamard",
        "measure",
        "PauliMeasure",
    }

    with qp.decomposition.local_decomps():
        _fix_decomp(qp.PhaseGradientStatePrep, rule)

        @qp.qjit(capture=True, target="mlir")
        @catalyst.passes.graph_decomposition(gate_set=gate_set)
        @qp.qnode(qp.device("null.qubit", wires=3 * num_wires - 1))
        def circuit():
            qp.PhaseGradientStatePrep(registers["grad"])
            return qp.state()

        analysis = qp.analyze(circuit, level="all")()

    final_resources = analysis.resources[max(analysis.resources)]
    gate_types = final_resources.quantum_operations

    assert gate_types.get("SemiAdder", 0) == 0
    assert gate_types.get("TemporaryAND", 0) == 0
    assert gate_types.get("PhaseShift", 0) == 0
    assert gate_types.get("RZ", 0) == 0
    assert gate_types["MidCircuitMeasure"] > 0
    assert gate_types["PPM-w1"] > 0
    # 8 T gates per attempt (16 without measurement-based uncomputation), scaled by the expected
    # 4/3 attempts if graph decomposition keeps the loop hint
    assert 8 <= gate_types["T"] + gate_types["Adjoint(T)"] < 16


@pytest.mark.catalyst
def test_qjit_analyze_counts_expected_attempts():
    """Test that the retry and reset hints survive compilation and weight the reported
    resources."""
    pytest.importorskip("catalyst")
    rule = make_phase_gradient_distillation_decomp(aux_wires=range(3, 6), work_wires=range(6, 8))

    @qp.qjit(capture=True, target="mlir")
    @qp.qnode(qp.device("null.qubit", wires=8))
    def circuit():
        rule(wires=range(3))
        return qp.state()

    gate_types = qp.analyze(circuit, level=0)().resources.quantum_operations
    assert gate_types["Hadamard"] == 6 / 0.75
    # three X measurements and three source resets per attempt, three output resets per failed
    # attempt
    assert gate_types["PPM-w1"] == 6 / 0.75 + 3 * 0.25 / 0.75


@pytest.mark.catalyst
@pytest.mark.parametrize("num_wires", [3, 5])
def test_repeat_rule_prepares_distilled_state(num_wires, monkeypatch):
    """Test that the repeat-until-success rule prepares the distilled state and resets all
    scratch wires."""
    pytest.importorskip("catalyst")
    # Catalyst's lowering of the SemiAdder decomposition leaves a work wire dirty, so the rule is
    # traced by PennyLane instead
    semi_adder_rule = qp.list_decomps(qp.SemiAdder)[0]
    monkeypatch.setattr(
        qp, "SemiAdder", lambda x, y, w: semi_adder_rule(x_wires=x, y_wires=y, work_wires=w)
    )
    rule = make_phase_gradient_distillation_decomp(
        aux_wires=range(num_wires, 2 * num_wires),
        work_wires=range(2 * num_wires, 3 * num_wires - 1),
    )
    gate_set = {"Toffoli", "CNOT", "X", "Z", "Hadamard", "Adjoint(S)", "S", "T", "Adjoint(T)"}
    gate_set |= {"CZ", "PauliMeasure", "measure"}

    @qp.qjit(capture=True, seed=42)
    @qp.decompose(gate_set=gate_set)
    @qp.qnode(qp.device("lightning.qubit", wires=3 * num_wires - 1))
    def circuit():
        rule(wires=range(num_wires))
        return qp.state()

    clean_scratch = np.eye(1, 2 ** (2 * num_wires - 1))[0]
    expected = np.kron(_simulate_schedule(num_wires), clean_scratch)
    assert np.abs(np.vdot(expected, circuit())) ** 2 == pytest.approx(1)
