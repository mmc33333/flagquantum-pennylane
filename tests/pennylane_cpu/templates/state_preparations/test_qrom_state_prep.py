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
Unit tests for the QROMStatePreparation template.
"""


import numpy as np
import pytest


import pennylane as qp
from pennylane import numpy as np


class TestQROMStatePreparation:



    @pytest.mark.parametrize(
        ("state", "num_wires", "num_work_wires", "num_precision_wires"),
        [
            (np.array([0, 0, 0, 1]), 2, 5, 5),
            (np.array([0, 0, 0, 1 / 2, 0, 1 / 2, 1 / 2, -1j / 2]), 3, 5, 5),
            (np.array([-0.84223628, -0.40036496, 0.08974619, -0.34970212]), 2, 1, 6),
            (
                np.array(
                    [
                        0.17157142 + 0.09585932j,
                        0.00852997 - 0.21056896j,
                        0.12986199 + 0.94654822j,
                        0.04206036 - 0.04873857j,
                    ]
                ),
                2,
                1,
                7,
            ),
        ],
    )
    def test_correctness(self, state, num_wires, num_work_wires, num_precision_wires):

        wires = qp.registers(
            {"work": num_work_wires, "precision": num_precision_wires, "state": num_wires}
        )

        dev = qp.device("flagquantum.qubit", wires=num_work_wires + num_precision_wires + num_wires)

        qs = qp.tape.QuantumScript(
            [
                qp.QROMStatePreparation(
                    state,
                    wires=wires["state"],
                    work_wires=wires["work"],
                    precision_wires=wires["precision"],
                )
            ],
            [qp.state()],
        )

        program, _ = dev.preprocess()
        tape = program([qs])
        output = dev.execute(tape[0])[0][: 2**num_wires]

        assert np.allclose(state, output, atol=0.05)


    @pytest.mark.jax
    def test_interface_jax(self):
        """Test QROMStatePreparation works with jax"""

        from jax import numpy as jnp

        state = [1 / 2, -1 / 2, 1j / 2, -1j / 2]

        wires = qp.registers({"work": 2, "precision": 2, "state": 2})
        dev = qp.device("flagquantum.qubit", wires=6)

        qs = qp.tape.QuantumScript(
            [
                qp.QROMStatePreparation(
                    jnp.array(state),
                    wires=wires["state"],
                    work_wires=wires["work"],
                    precision_wires=wires["precision"],
                )
            ],
            [qp.state()],
        )

        program, _ = dev.preprocess()
        tape = program([qs])
        output_jax = dev.execute(tape[0])[0]

        qs = qp.tape.QuantumScript(
            [
                qp.QROMStatePreparation(
                    state,
                    wires=wires["state"],
                    work_wires=wires["work"],
                    precision_wires=wires["precision"],
                )
            ],
            [qp.state()],
        )

        program, _ = dev.preprocess()
        tape = program([qs])
        output = dev.execute(tape[0])[0]

        assert qp.math.allclose(output, output_jax)


    @pytest.mark.torch
    def test_interface_torch(self):
        """Test QROMStatePreparation works with torch"""

        import torch

        state = [1 / 2, -1 / 2, 1j / 2, -1j / 2]

        wires = qp.registers({"work": 2, "precision": 2, "state": 2})
        dev = qp.device("flagquantum.qubit", wires=6)

        qs = qp.tape.QuantumScript(
            [
                qp.QROMStatePreparation(
                    torch.tensor(state, dtype=torch.complex64),
                    wires=wires["state"],
                    work_wires=wires["work"],
                    precision_wires=wires["precision"],
                )
            ],
            [qp.state()],
        )

        program, _ = dev.preprocess()
        tape = program([qs])
        output_torch = dev.execute(tape[0])[0]

        qs = qp.tape.QuantumScript(
            [
                qp.QROMStatePreparation(
                    state,
                    wires=wires["state"],
                    work_wires=wires["work"],
                    precision_wires=wires["precision"],
                )
            ],
            [qp.state()],
        )

        program, _ = dev.preprocess()
        tape = program([qs])
        output = dev.execute(tape[0])[0]

        assert qp.math.allclose(output, output_torch)
