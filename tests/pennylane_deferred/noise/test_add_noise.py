# Copyright 2024 Xanadu Quantum Technologies Inc.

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
Tests for the add_noise transform.
"""


from default_qubit_legacy import DefaultQubitLegacy


import pennylane as qp


from pennylane.core.transforms import BoundTransform, CompilePipeline
from pennylane.noise.add_noise import _get_transform_program, add_noise


class TestGetTransformProgramHelper:
    """Tests the private _get_transform_program helper."""


    def test_get_transform_program_legacy_device_interface(self):
        """Test the contents of the transform program with the legacy device interface."""

        dev = DefaultQubitLegacy(wires=5)

        @qp.transforms.merge_rotations
        @qp.qnode(dev, diff_method="backprop")
        def circuit(x):
            qp.RX(x, wires=0)
            return qp.expval(qp.PauliZ(0))

        program = _get_transform_program(circuit)

        m1 = BoundTransform(qp.transforms.merge_rotations)
        assert program[:1] == CompilePipeline([m1])

        m2 = BoundTransform(qp.devices.legacy_facade.legacy_device_batch_transform)
        assert program[1].tape_transform == m2.tape_transform
        assert program[1].kwargs["device"] == dev

        # a little hard to check the contents of a expand_fn transform
        # this is the best proxy I can find
        assert (
            program[2].tape_transform
            == qp.devices.legacy_facade.legacy_device_expand_fn.tape_transform
        )


    def test_marker_integration(self):
        """Tests marker integration."""

        @qp.marker("after-merge-rotations")
        @qp.transforms.merge_rotations
        @qp.qnode(qp.device("null.qubit"))
        def c():
            return qp.state()

        program = _get_transform_program(c, level="after-merge-rotations")
        expected_program = 1 * qp.transforms.merge_rotations
        assert len(program) == 1
        assert program == expected_program
