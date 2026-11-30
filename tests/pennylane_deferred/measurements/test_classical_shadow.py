# Copyright 2022 Xanadu Quantum Technologies Inc.

# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at

#     http://www.apache.org/licenses/LICENSE-2.0

# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Unit tests for the classical shadows measurement processes"""


import pytest
from default_qubit_legacy import DefaultQubitLegacy


import pennylane as qp
from pennylane import numpy as np
from pennylane.exceptions import DeviceError, PennyLaneDeprecationWarning


obs_hadamard = [
    qp.PauliX(1),
    qp.PauliX(0) @ qp.PauliX(2),
    qp.PauliX(0) @ qp.Identity(1) @ qp.PauliX(2),
    qp.PauliY(2),
    qp.PauliY(1) @ qp.PauliZ(2),
    qp.PauliX(0) @ qp.PauliY(1),
    qp.PauliX(0) @ qp.PauliY(1) @ qp.Identity(2),
]
expected_hadamard = [1, 1, 1, 0, 0, 0, 0]


@pytest.mark.parametrize("wires", [1, 3])
@pytest.mark.all_interfaces
@pytest.mark.parametrize("interface", ["numpy", "autograd", "jax", "torch"])
@pytest.mark.parametrize("circuit_basis, basis_recipe", [("x", 0), ("y", 1), ("z", 2)])
def test_return_distribution_legacy(wires, interface, circuit_basis, basis_recipe, seed):
    """Test that the distribution of the bits and recipes are correct for a circuit
    that prepares all qubits in a Pauli basis"""
    # high number of shots to prevent true negatives
    shots = 1000

    dev = DefaultQubitLegacy(wires=wires, shots=shots, seed=seed)

    with pytest.warns(PennyLaneDeprecationWarning, match="shots on device is deprecated"):

        @qp.qnode(dev, interface=interface)
        def circuit():
            for wire in range(wires):
                if circuit_basis in ("x", "y"):
                    qp.Hadamard(wire)
                if circuit_basis == "y":
                    qp.RZ(np.pi / 2, wire)

            return qp.classical_shadow(wires=range(wires), seed=seed)

    bits, recipes = circuit()
    tape = qp.workflow.construct_tape(circuit)()
    new_bits, new_recipes = tape.measurements[0].process(tape, circuit.device.target_device)

    # test that the recipes follow a rough uniform distribution
    ratios = np.unique(recipes, return_counts=True)[1] / (wires * shots)
    assert np.allclose(ratios, 1 / 3, atol=1e-1)
    new_ratios = np.unique(new_recipes, return_counts=True)[1] / (wires * shots)
    assert np.allclose(new_ratios, 1 / 3, atol=1e-1)

    # test that the bit is 0 for all X measurements
    assert qp.math.allequal(bits[recipes == basis_recipe], 0)
    assert qp.math.allequal(new_bits[new_recipes == basis_recipe], 0)

    # test that the bits are uniformly distributed for all Y and Z measurements
    bits1 = bits[recipes == (basis_recipe + 1) % 3]
    ratios1 = np.unique(bits1, return_counts=True)[1] / bits1.shape[0]
    assert np.allclose(ratios1, 1 / 2, atol=1e-1)
    new_bits1 = new_bits[new_recipes == (basis_recipe + 1) % 3]
    new_ratios1 = np.unique(new_bits1, return_counts=True)[1] / new_bits1.shape[0]
    assert np.allclose(new_ratios1, 1 / 2, atol=1e-1)

    bits2 = bits[recipes == (basis_recipe + 2) % 3]
    ratios2 = np.unique(bits2, return_counts=True)[1] / bits2.shape[0]
    assert np.allclose(ratios2, 1 / 2, atol=1e-1)

    new_bits2 = new_bits[new_recipes == (basis_recipe + 2) % 3]
    new_ratios2 = np.unique(new_bits2, return_counts=True)[1] / new_bits2.shape[0]
    assert np.allclose(new_ratios2, 1 / 2, atol=1e-1)


def hadamard_circuit_legacy(wires, shots=10000, interface="autograd"):
    dev = DefaultQubitLegacy(wires=wires, shots=shots)

    @qp.qnode(dev, interface=interface)
    def circuit(obs, k=1):
        for i in range(wires):
            qp.Hadamard(wires=i)
        return qp.shadow_expval(obs, k=k)

    return circuit


def test_hadamard_expval_legacy(k=1, obs=obs_hadamard, expected=expected_hadamard):
    """Test that the expval estimation is correct for a uniform
    superposition of qubits"""
    with pytest.warns(PennyLaneDeprecationWarning, match="shots on device is deprecated"):
        circuit = hadamard_circuit_legacy(3, shots=50000)
    actual = circuit(obs, k=k)

    tape = qp.workflow.construct_tape(circuit)(obs)
    new_actual = tape.measurements[0].process(tape, circuit.device.target_device)

    assert actual.shape == (len(obs_hadamard),)
    assert actual.dtype == np.float64
    assert qp.math.allclose(actual, expected, atol=1e-1)
    assert qp.math.allclose(new_actual, expected, atol=1e-1)
