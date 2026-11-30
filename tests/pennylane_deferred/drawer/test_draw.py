# Copyright 2018-2022 Xanadu Quantum Technologies Inc.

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
Integration tests for the draw transform
"""


import pennylane as qp


class TestLevelExpansionStrategy:
    """Tests for the level expansion strategy in the draw function."""


    def test_custom_level(self):
        """Test that we can draw at a custom level."""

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

        expected = "0: ──RX(0.20)──RX(0.20)─┤  State"
        assert qp.draw(c, level="my_level")() == expected
