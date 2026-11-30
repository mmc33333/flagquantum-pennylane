# Copyright 2023 Xanadu Quantum Technologies Inc.

# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at

#     http://www.apache.org/licenses/LICENSE-2.0

# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Unit and integration tests for the transform dispatcher."""


import numpy as np
import pytest
from default_qubit_legacy import DefaultQubitLegacy


import pennylane as qp
from pennylane.core.qscript import QuantumScript, QuantumScriptBatch
from pennylane.core.transforms import BoundTransform, CompilePipeline, Transform


from pennylane.typing import PostprocessingFn, TensorLike


def first_valid_transform(
    tape: QuantumScript, index: int
) -> tuple[QuantumScriptBatch, PostprocessingFn]:
    """A valid transform."""
    tape = tape.copy()
    tape._ops.pop(index)  # pylint: disable=protected-access
    _ = (qp.PauliX(0), qp.S(0))
    return [tape], lambda x: x


def second_valid_transform(
    tape: QuantumScript, index: int
) -> tuple[QuantumScriptBatch, PostprocessingFn]:
    """A valid trasnform."""
    tape1 = tape.copy()
    tape2 = tape.copy()
    tape._ops.pop(index)  # pylint: disable=protected-access

    def fn(results):
        return qp.math.sum(results)

    return [tape1, tape2], fn


valid_transforms = [first_valid_transform, second_valid_transform]


class TestTransform:  # pylint: disable=too-many-public-methods
    """Test the transform function (validate and dispatch)."""


    @pytest.mark.catalyst
    def test_transform_on_qjit(self):
        """Test that applying a transform to a qjit object transforms the wrapped workflow."""

        import catalyst

        @qp.qjit(capture=False)
        @qp.qnode(qp.device("lightning.qubit", wires=1))
        def cost():
            qp.RY(0.1, wires=0)
            qp.RY(0.2, wires=0)
            return qp.expval(qp.Z(0))

        dispatched_transform = qp.transform(first_valid_transform)
        transformed = dispatched_transform(cost, index=0)

        assert isinstance(transformed, catalyst.QJIT)
        assert np.allclose(transformed(), np.cos(0.2))
        assert np.allclose(cost(), np.cos(0.3))


    @pytest.mark.parametrize("valid_transform", valid_transforms)
    def test_old_device_transform(self, valid_transform):
        """Test a device transform."""
        device = qp.devices.LegacyDeviceFacade(DefaultQubitLegacy(wires=2))

        dispatched_transform = qp.transform(valid_transform)
        new_dev = dispatched_transform(device, index=0)

        assert new_dev.original_device is device
        assert repr(new_dev).startswith("Transformed Device")

        config = device.setup_execution_config()
        program = device.preprocess_transforms(config)
        config = new_dev.setup_execution_config()
        new_program = new_dev.preprocess_transforms(config)

        assert isinstance(program, qp.CompilePipeline)
        assert isinstance(new_program, qp.CompilePipeline)

        assert len(program) == 3
        assert len(new_program) == 4

        assert new_program[-1].tape_transform is valid_transform

        @qp.qnode(new_dev)
        def circuit():
            qp.PauliX(0)
            return qp.state()

        circuit()


class TestPassName:


    def test_providing_pass_name_without_tape_def(self):
        """Test that a transform can be defined by a pass_name without a tape based transform."""

        t = qp.transform(pass_name="my_pass_name")
        assert t.tape_transform is None
        assert t.pass_name == "my_pass_name"

        assert repr(t) == "<transform: my_pass_name>"

        tape = qp.tape.QuantumScript()
        with pytest.raises(
            NotImplementedError,
            match="Transform <transform: my_pass_name> has no defined tape implementation",
        ):
            t(tape)

        with pytest.raises(
            NotImplementedError,
            match="Transform <transform: my_pass_name> has no defined tape implementation",
        ):
            t((tape, tape))

        @t
        @qp.qnode(qp.device("null.qubit"))
        def c():
            return qp.expval(qp.Z(0))

        expected_container = BoundTransform(t)
        assert expected_container.pass_name == "my_pass_name"
        assert repr(expected_container) == "<my_pass_name()>"
        assert expected_container.tape_transform is None
        assert c.compile_pipeline[-1] == expected_container
        assert c.compile_pipeline == CompilePipeline(t)

        with pytest.raises(NotImplementedError, match="has no defined tape transform"):
            c.compile_pipeline((tape,))

        with pytest.raises(NotImplementedError, match="has no defined tape transform"):
            c()
