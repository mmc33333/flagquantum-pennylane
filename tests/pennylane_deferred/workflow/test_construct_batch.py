# Copyright 2018-2024 Xanadu Quantum Technologies Inc.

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
Contains tests for `construct_batch`.

"""


import pytest
from default_qubit_legacy import DefaultQubitLegacy


import pennylane as qp
from pennylane.workflow import construct_batch


class TestMarker:
    """Tests the integration with the QNode."""


    def test_level_not_found(self):
        """Test the error message when a requested level is not found."""

        @qp.marker("something")
        @qp.qnode(qp.device("null.qubit"))
        def c():
            return qp.state()

        expected = (
            r"Level bla not found in transform program. "
            r"Builtin options are 'top', 'user', 'device', and 'gradient'."
            r" Custom levels are \['something'\]."
        )
        with pytest.raises(ValueError, match=expected):
            construct_batch(c, level="bla")()


    def test_accessing_custom_level(self):
        """Test that custom levels can be specified and accessed."""

        @qp.transforms.merge_rotations
        @qp.marker("my_level")
        @qp.transforms.cancel_inverses
        @qp.qnode(qp.device("null.qubit"))
        def c():
            qp.RX(0.2, 0)
            qp.X(0)
            qp.X(0)
            qp.RX(0.2, 0)
            return qp.state()

        (tape,), _ = construct_batch(c, level="my_level")()
        expected = qp.tape.QuantumScript([qp.RX(0.2, 0), qp.RX(0.2, 0)], [qp.state()])
        qp.assert_equal(tape, expected)


    def test_custom_level_as_arg(self):
        """Test that custom levels can be specified as positional arg and accessed."""

        @qp.transforms.cancel_inverses
        @qp.qnode(qp.device("null.qubit"))
        def c():
            qp.RX(0.2, 0)
            qp.X(0)
            qp.X(0)
            qp.RX(0.2, 0)
            return qp.state()

        c = qp.marker(c, "my_level")
        c = qp.transforms.merge_rotations(c)

        (tape,), _ = construct_batch(c, level="my_level")()
        expected = qp.tape.QuantumScript([qp.RX(0.2, 0), qp.RX(0.2, 0)], [qp.state()])
        qp.assert_equal(tape, expected)


class TestConstructBatch:
    """Tests for the construct_batch function."""


    @pytest.mark.parametrize("level", [[], 0.5, True])
    def test_level_not_recognized(self, level):
        """Tests when the level is not recognized."""

        @qp.qnode(qp.device("null.qubit"))
        def c():
            return qp.state()

        with pytest.raises(ValueError, match=r"level .* not recognized"):
            construct_batch(c, level=level)()


    def test_device_transforms_legacy_interface(self):
        """Test that the device transforms can be selected with level=device or None without trainable parameters"""

        @qp.transforms.cancel_inverses
        @qp.set_shots(50)
        @qp.qnode(DefaultQubitLegacy(wires=2))
        def circuit(order):
            qp.Permute(order, wires=(0, 1, 2))
            qp.X(0)
            qp.X(0)
            return [qp.expval(qp.PauliX(0)), qp.expval(qp.PauliY(0))]

        batch, fn = qp.workflow.construct_batch(circuit, level="device")((2, 1, 0))

        expected0 = qp.tape.QuantumScript([qp.SWAP((0, 2))], [qp.expval(qp.PauliX(0))], shots=50)
        qp.assert_equal(expected0, batch[0])
        expected1 = qp.tape.QuantumScript([qp.SWAP((0, 2))], [qp.expval(qp.PauliY(0))], shots=50)
        qp.assert_equal(expected1, batch[1])
        assert len(batch) == 2

        assert fn((1.0, 2.0)) == ((1.0, 2.0),)
