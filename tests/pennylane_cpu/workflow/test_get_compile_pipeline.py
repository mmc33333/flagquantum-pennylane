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
"""Contains tests for 'get_compile_pipeline'."""


import pytest


import pennylane as qp
from pennylane.core.transforms import CompilePipeline
from pennylane.core.transforms.compile_pipeline import DEVICE_PREPROCESSING
from pennylane.exceptions import TransformError


USER_PIPELINE = CompilePipeline(qp.transforms.cancel_inverses, qp.transforms.merge_rotations)


class TestDevicePreprocessingCannotBeApplied:
    """Tests that the device preprocessing placeholder raises an error when it is applied, rather
    than when the transformed QNode is executed."""


    @staticmethod
    def _qnode():
        @qp.qnode(qp.device("flagquantum.qubit", wires=1))
        def circuit(x):
            qp.RX(x, wires=0)
            return qp.expval(qp.Z(0))

        return circuit


    def test_decorator(self):
        """Tests applying the compile pipeline as a decorator."""

        device_pipeline = USER_PIPELINE + DEVICE_PREPROCESSING

        with pytest.raises(TransformError, match="placeholder and cannot be applied"):

            @device_pipeline
            @qp.qnode(qp.device("flagquantum.qubit", wires=1))
            def _(x):
                qp.RX(x, wires=0)
                return qp.expval(qp.Z(0))


    def test_qnode(self):
        """Tests applying the compile pipeline to a QNode."""

        device_pipeline = USER_PIPELINE + DEVICE_PREPROCESSING

        with pytest.raises(TransformError, match="placeholder and cannot be applied"):
            device_pipeline(self._qnode())
