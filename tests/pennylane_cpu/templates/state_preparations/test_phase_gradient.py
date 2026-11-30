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
Unit tests for the PhaseGradientStatePrep template.
"""


import numpy as np
import pytest


import pennylane as qp


class TestDecomposition:
    """Tests that the template defines the correct decomposition."""


    def test_custom_wire_labels(self):
        """Test that template can deal with non-numeric, nonconsecutive wire labels."""

        @qp.qnode(qp.device("flagquantum.qubit", wires=3))
        def circuit():
            qp.PhaseGradientStatePrep(wires=range(3))
            return qp.state()

        @qp.qnode(qp.device("flagquantum.qubit", wires=["z", "a", "k"]))
        def circuit2():
            qp.PhaseGradientStatePrep(wires=["z", "a", "k"])
            return qp.state()

        assert np.allclose(circuit(), circuit2())


class TestPhaseGradientConsistency:
    """Test that the prepared state is consistent with the phase gradient features of PennyLane."""


    @pytest.mark.parametrize("num_wires, value", [(1, 1), (2, 1), (3, 5), (4, 11)])
    def test_addition_imprints_phase(self, num_wires, value):
        """Test that adding an integer M with SemiAdder imprints the phase exp(2πiM/B)."""
        x_wires = [f"x{i}" for i in range(num_wires)]
        grad_wires = [f"g{i}" for i in range(num_wires)]
        work_wires = [f"w{i}" for i in range(num_wires - 1)]

        @qp.qnode(qp.device("flagquantum.qubit", wires=x_wires + grad_wires + work_wires))
        def circuit(add):
            qp.BasisState(qp.math.int_to_binary(value, num_wires), wires=x_wires)
            qp.PhaseGradientStatePrep(wires=grad_wires)
            if add:
                qp.SemiAdder(x_wires, grad_wires, work_wires)
            return qp.state()

        phase = np.exp(2j * np.pi * value / 2**num_wires)
        assert np.allclose(circuit(True), phase * circuit(False))


    def test_rz_phase_gradient_transform(self):
        """Test that the template can be used as resource state for ``rz_phase_gradient``."""
        precision = 3
        phi = (1 / 2 + 1 / 8) * 2 * np.pi
        angle_wires = [f"ang_{i}" for i in range(precision)]
        phase_grad_wires = [f"phg_{i}" for i in range(precision)]
        work_wires = [f"work_{i}" for i in range(precision - 1)]

        @qp.transforms.rz_phase_gradient(
            angle_wires=angle_wires, phase_grad_wires=phase_grad_wires, work_wires=work_wires
        )
        @qp.qnode(qp.device("flagquantum.qubit"))
        def circuit():
            qp.PhaseGradientStatePrep(wires=phase_grad_wires)
            qp.H("targ")
            qp.RZ(phi, "targ")
            qp.H("targ")
            return qp.probs("targ")

        expected = np.abs(qp.RX(phi, 0).matrix()[:, 0]) ** 2
        assert np.allclose(circuit(), expected)
