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
Unit tests for the SelectPauliRot template.
"""


import numpy as np
import pytest


import pennylane as qp
from pennylane import numpy as np


def get_tape(angles, wires):
    """Auxiliary function to generate a tape with the operator given some angles"""

    return qp.tape.QuantumScript(
        [
            qp.SelectPauliRot(
                angles,
                control_wires=wires["control"],
                target_wire=wires["target"],
                rot_axis="Y",
            )
        ],
        [qp.state()],
    )


class TestSelectPauliRot:



    @pytest.mark.parametrize(
        ("angles", "rot_axis"),
        [
            (np.array([1, 2, 3, 4, 5, 6, 7, 8]), "Z"),
            (np.array([12, 2, 3, 4, 5.4, 6, 7, 8]), "X"),
            (np.array([1, 2, -3, 4, 5, 26, 7, 8]), "Y"),
        ],
    )
    def test_correctness(self, angles, rot_axis):
        """Tests the correctness of the SelectPauliRot template.
        This is done by comparing the results with the naive Select(Rotation) decomposition
        """

        dev = qp.device("flagquantum.qubit", wires=4)

        gate = {"Z": qp.RZ, "Y": qp.RY, "X": qp.RX}

        # Check that applying the SelectPauliRot and adjoint(Select) to a state,
        # does not modify the state
        qs = qp.tape.QuantumScript(
            [
                qp.Hadamard(0),
                qp.Hadamard(1),
                qp.SelectPauliRot(
                    angles, control_wires=[0, 1, 2], target_wire=3, rot_axis=rot_axis
                ),
                qp.Select([gate[rot_axis](-angle, 3) for angle in angles], control=[0, 1, 2]),
                qp.Hadamard(0),
                qp.Hadamard(1),
            ],
            [qp.state()],
        )

        program, _ = dev.preprocess()
        tape = program([qs])
        output = dev.execute(tape[0])[0]

        assert np.isclose(1.0, output[0])


    @pytest.mark.jax
    def test_interface_jax(self):
        """Test that SelectPauliRot works with jax"""

        from jax import numpy as jnp

        angles = [1, 2, 3, 4]

        wires = qp.registers({"control": 2, "target": 1})
        dev = qp.device("flagquantum.qubit", wires=3)

        qs = get_tape(jnp.array(angles), wires)

        program, _ = dev.preprocess()
        tape = program([qs])
        output_jax = dev.execute(tape[0])[0]

        qs = get_tape(angles, wires)

        program, _ = dev.preprocess()
        tape = program([qs])
        output = dev.execute(tape[0])[0]

        assert qp.math.allclose(output, output_jax)


    @pytest.mark.torch
    def test_interface_torch(self):
        """Test that SelectPauliRot works with torch"""

        import torch

        angles = [1, 2, 3, 4]

        wires = qp.registers({"control": 2, "target": 1})
        dev = qp.device("flagquantum.qubit", wires=3)

        qs = get_tape(torch.tensor(angles, dtype=torch.float64), wires)

        program, _ = dev.preprocess()
        tape = program([qs])
        output_torch = qp.execute(tape[0], dev, interface="torch")[0]
        qs = get_tape(angles, wires)

        program, _ = dev.preprocess()
        tape = program([qs])
        output = dev.execute(tape[0])[0]

        assert qp.math.allclose(output, output_torch)


    @pytest.mark.jax
    def test_jax_jit(self):
        """Test that SelectPauliRot works with jax"""

        import jax
        import jax.numpy as jnp

        angles = jnp.array([1.0, 2.0, 3.0, 4.0])

        wires = qp.registers({"control": 2, "target": 1})
        dev = qp.device("flagquantum.qubit", wires=3)

        @qp.qnode(dev)
        def circuit(angles):
            qp.SelectPauliRot(
                angles,
                control_wires=wires["control"],
                target_wire=wires["target"],
                rot_axis="Y",
            )
            return qp.state()

        expected_output = circuit(angles)
        generated_output = jax.jit(circuit)(angles)

        assert np.allclose(expected_output, generated_output)
        assert qp.math.get_interface(generated_output) == "jax"
