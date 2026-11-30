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


from collections.abc import Callable, Sequence
from functools import partial


import pytest


import pennylane as qp
from pennylane.core.qscript import QuantumScript, QuantumScriptBatch
from pennylane.core.transforms import BoundTransform, CompilePipeline, Transform


from pennylane.typing import PostprocessingFn, TensorLike


dev = qp.device("flagquantum.qubit", wires=2)

with qp.tape.QuantumTape() as tape_circuit:
    qp.Hadamard(wires=0)
    qp.CNOT(wires=[0, 1])
    qp.PauliX(wires=0)
    qp.RZ(0.42, wires=1)
    qp.expval(qp.PauliZ(wires=0))


def qfunc_circuit(a: TensorLike):
    """Qfunc circuit/"""
    qp.Hadamard(wires=0)
    qp.CNOT(wires=[0, 1])
    qp.PauliX(wires=0)
    qp.RZ(a, wires=1)
    return qp.expval(qp.PauliZ(wires=0))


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


def expand_transform(
    tape: QuantumScript, index: int
) -> tuple[QuantumScriptBatch, PostprocessingFn]:
    """Multiple args expand fn."""
    tape._ops.pop(index)  # pylint: disable=protected-access
    return [tape], lambda x: x


def informative_transform(tape: QuantumScript) -> tuple[QuantumScriptBatch, PostprocessingFn]:
    """A valid informative transform"""

    def fn(results):
        return len(results[0].operations)

    return [tape], fn


class TestBoundTransform:
    """Tests for the BoundTransform dataclass."""


    def test_dispatch_container(self):
        """Test that transform containers can be called on objects with their various stored args and kwargs."""

        def postprocessing(results):
            return results[0]

        @qp.transform
        def repeat_ops(tape, n, new_ops=()):
            return (tape.copy(ops=tape.operations * n + list(new_ops)),), postprocessing

        container = BoundTransform(repeat_ops, (3,), {"new_ops": [qp.X(0)]})

        tape = qp.tape.QuantumScript([qp.X(0)])
        expected = qp.tape.QuantumScript([qp.X(0), qp.X(0), qp.X(0), qp.X(0)])
        [out], fn = container(tape)
        assert fn is postprocessing
        qp.assert_equal(expected, out)

        @qp.qnode(qp.device("flagquantum.qubit"))
        def c():
            qp.Y(0)
            return qp.state()

        new_c = container(c)
        assert container == new_c.compile_pipeline[0]


class TestTransform:  # pylint: disable=too-many-public-methods
    """Test the transform function (validate and dispatch)."""


    @pytest.mark.parametrize("valid_transform", valid_transforms)
    def test_integration_dispatcher_with_valid_transform(self, valid_transform):
        """Test that no error is raised with the transform function and that the transform dispatcher returns
        the right object."""

        dispatched_transform = qp.transform(valid_transform)

        # Applied on a tape
        tapes, fn = dispatched_transform(tape_circuit, 0)

        assert isinstance(tapes, Sequence)
        assert callable(fn)

        # Applied on a qfunc (return a qfunc)
        qfunc = dispatched_transform(qfunc_circuit, 0)
        assert callable(qfunc)

        # Applied on a qnode (return a qnode with populated the program)
        @qp.qnode(device=dev)
        def qnode_circuit(a):
            """QNode circuit."""
            qp.Hadamard(wires=0)
            qp.CNOT(wires=[0, 1])
            qp.PauliX(wires=0)
            qp.RZ(a, wires=1)
            return qp.expval(qp.PauliZ(wires=0))

        qnode_transformed = dispatched_transform(qnode_circuit, 0)
        assert not qnode_circuit.compile_pipeline

        assert qnode_transformed.device is qnode_circuit.device

        with dev.tracker:
            qnode_circuit(0.1)
        assert dev.tracker.totals["executions"] == 1

        assert isinstance(qnode_transformed, qp.QNode)
        assert isinstance(qnode_transformed.compile_pipeline, qp.CompilePipeline)
        assert isinstance(
            qnode_transformed.compile_pipeline.pop(0), qp.transforms.core.BoundTransform
        )
        assert dispatched_transform.is_informative is False


    def test_integration_dispatcher_with_informative_transform(self):
        """Test that no error is raised with the transform function and that the transform dispatcher returns
        the right object when an informative transform is applied."""

        dispatched_transform = qp.transform(informative_transform, is_informative=True)

        # Applied on a tape (return processed results)
        expected = len(tape_circuit.operations)
        num_ops = dispatched_transform(tape_circuit)
        assert num_ops == expected

        # Applied on a qfunc (return a qfunc)
        qfunc = dispatched_transform(qfunc_circuit)
        assert callable(qfunc)

        # Applied on a qnode (return a qnode with populated the program)
        @qp.qnode(device=dev)
        def qnode_circuit(a):
            """QNode circuit."""
            qp.Hadamard(wires=0)
            qp.CNOT(wires=[0, 1])
            qp.PauliX(wires=0)
            qp.RZ(a, wires=1)
            return qp.expval(qp.PauliZ(wires=0))

        qnode_transformed = dispatched_transform(qnode_circuit)
        assert not qnode_circuit.compile_pipeline

        assert qnode_transformed(0.1) == 4
        assert isinstance(qnode_transformed, qp.QNode)
        assert isinstance(qnode_transformed.compile_pipeline, qp.CompilePipeline)
        assert isinstance(
            qnode_transformed.compile_pipeline.pop(0), qp.transforms.core.BoundTransform
        )
        assert dispatched_transform.is_informative


    @pytest.mark.parametrize("valid_transform", valid_transforms)
    def test_integration_dispatcher_with_valid_transform_decorator_partial(self, valid_transform):
        """Test that no error is raised with the transform function and that the transform dispatcher returns
        the right object."""

        dispatched_transform = qp.transform(valid_transform)
        targs = [0]

        @dispatched_transform(targs=targs)
        @qp.qnode(device=dev)
        def qnode_circuit(a):
            """QNode circuit."""
            qp.Hadamard(wires=0)
            qp.CNOT(wires=[0, 1])
            qp.PauliX(wires=0)
            qp.RZ(a, wires=1)
            return qp.expval(qp.PauliZ(wires=0))

        assert isinstance(qnode_circuit, qp.QNode)
        assert isinstance(qnode_circuit.compile_pipeline, qp.CompilePipeline)
        assert isinstance(qnode_circuit.compile_pipeline.pop(0), qp.transforms.core.BoundTransform)


    def test_qnode_with_expand_transform(self):
        """Test qnode with a transform program and expand transform."""

        dispatched_transform = qp.transform(
            first_valid_transform, expand_transform=expand_transform
        )

        # Applied on a tape
        tapes, fn = dispatched_transform(tape_circuit, 0)

        assert isinstance(tapes, Sequence)
        assert callable(fn)

        @qp.qnode(device=dev)
        def qnode_circuit(a):
            """QNode circuit."""
            qp.Hadamard(wires=0)
            qp.CNOT(wires=[0, 1])
            qp.PauliX(wires=0)
            qp.RZ(a, wires=1)
            return qp.expval(qp.PauliZ(wires=0))

        # Applied on a qfunc (return a qfunc)
        qnode_transformed = dispatched_transform(qnode_circuit, 0)

        assert isinstance(qnode_transformed.compile_pipeline, qp.CompilePipeline)
        expand_transform_container = qnode_transformed.compile_pipeline.pop(0)
        assert isinstance(expand_transform_container, qp.transforms.core.BoundTransform)
        assert expand_transform_container.args == (0,)
        assert expand_transform_container.kwargs == {}
        assert expand_transform_container.classical_cotransform is None
        assert not expand_transform_container.is_informative

        transform_container = qnode_transformed.compile_pipeline.pop(0)

        assert isinstance(transform_container, qp.transforms.core.BoundTransform)
        assert transform_container.args == (0,)
        assert transform_container.kwargs == {}
        assert transform_container.classical_cotransform is None
        assert not expand_transform_container.is_informative


    @pytest.mark.parametrize("valid_transform", valid_transforms)
    @pytest.mark.parametrize("batch_type", (tuple, list))
    def test_batch_transform(self, valid_transform, batch_type, num_margin=1e-8):
        """Test that dispatcher can dispatch onto a batch of tapes."""

        def check_batch(batch):
            return isinstance(batch, Sequence) and all(
                isinstance(tape, qp.tape.QuantumScript) for tape in batch
            )

        def comb_postproc(results: TensorLike, fn1: Callable, fn2: Callable):
            return fn1(fn2(results))

        # Create a simple device and tape
        tmp_dev = qp.device("flagquantum.qubit", wires=3)

        H = qp.Hamiltonian(
            [0.5, 1.0, 1.0], [qp.PauliZ(2), qp.PauliY(2) @ qp.PauliZ(1), qp.PauliZ(1)]
        )
        measur = [qp.expval(H)]
        ops = [qp.Hadamard(0), qp.RX(0.2, 0), qp.RX(0.6, 0), qp.CNOT((0, 1))]
        tape = QuantumScript(ops, measur)

        ############################################################
        ### Test with two elementary user-defined transforms
        ############################################################

        dispatched_transform1 = qp.transform(valid_transform)
        dispatched_transform2 = qp.transform(valid_transform)

        batch1, fn1 = dispatched_transform1(tape, index=0)
        assert check_batch(batch1)

        batch2, fn2 = dispatched_transform2(batch1, index=0)
        assert check_batch(batch2)

        result = tmp_dev.execute(batch2)
        assert isinstance(result, TensorLike)

        ############################################################
        ### Test with two `concrete` transforms
        ############################################################

        tape = QuantumScript(ops, measur)

        batch1, fn1 = qp.transforms.split_non_commuting(tape)
        assert check_batch(batch1)

        batch2, fn2 = qp.transforms.merge_rotations(batch1)
        assert check_batch(batch2)

        result = tmp_dev.execute(batch2)
        assert isinstance(result, TensorLike)

        # check that final batch and post-processing functions are what we expect after the two transforms
        fin_ops = [qp.Hadamard(0), qp.RX(0.8, 0), qp.CNOT([0, 1])]
        tp1 = QuantumScript(fin_ops, [qp.expval(qp.PauliZ(2)), qp.expval(qp.PauliZ(1))])
        tp2 = QuantumScript(fin_ops, [qp.expval(qp.PauliY(2) @ qp.PauliZ(1))])
        fin_batch = batch_type([tp1, tp2])

        for tapeA, tapeB in zip(fin_batch, batch2):
            qp.assert_equal(tapeA, tapeB)
        assert abs(comb_postproc(result, fn1, fn2).item() - 0.5) < num_margin


    @pytest.mark.parametrize("valid_transform", valid_transforms)
    def test_custom_qnode_transform(self, valid_transform):
        """Test that the custom qnode transform is correctly executed"""

        dispatched_transform = qp.transform(valid_transform)

        history = []

        @dispatched_transform.custom_qnode_transform
        def _custom_qnode_transform(self, qnode, targs, tkwargs):
            history.append((targs, tkwargs))
            return self.default_qnode_transform(qnode, targs, tkwargs)

        @dispatched_transform(index=0)
        @qp.qnode(dev)
        def qnode1():
            """QNode circuit."""
            qp.Hadamard(wires=0)
            return qp.expval(qp.PauliZ(wires=0))

        assert isinstance(qnode1, qp.QNode)
        assert isinstance(qnode1.compile_pipeline, qp.CompilePipeline)
        assert isinstance(qnode1.compile_pipeline.pop(0), qp.transforms.core.BoundTransform)

        @qp.qnode(dev)
        def qnode2():
            """QNode circuit."""
            qp.Hadamard(wires=0)
            qp.CNOT(wires=[0, 1])
            return qp.expval(qp.PauliZ(wires=0))

        qnode2 = dispatched_transform(qnode2, 1)

        assert isinstance(qnode2, qp.QNode)
        assert isinstance(qnode2.compile_pipeline, qp.CompilePipeline)
        assert isinstance(qnode2.compile_pipeline.pop(0), qp.transforms.core.BoundTransform)

        # check that the custom qnode transform was called
        assert history == [((), {"index": 0}), ((1,), {})]


    @pytest.mark.parametrize(
        "fn, type_",
        [(list, list), (tuple, tuple), (qp.numpy.array, qp.numpy.ndarray)],
    )
    def test_qfunc_transform_multiple_measurements(self, fn, type_):
        """Ensure that return type is preserved with qfunc transforms."""

        def qfunc():
            qp.Hadamard(0)
            qp.CNOT([0, 1])
            qp.PauliZ(1)
            return fn([qp.expval(qp.PauliZ(0)), qp.expval(qp.PauliZ(1))])

        dispatched_transform = qp.transform(first_valid_transform)
        transformed_qfunc = dispatched_transform(qfunc, 2)
        qnode = qp.QNode(transformed_qfunc, qp.device("flagquantum.qubit"))
        result = qnode()
        assert isinstance(result, type_)


def dummy_fn():
    return qp.state()


dummy_qnode = qp.QNode(dummy_fn, qp.device("flagquantum.qubit", wires=1))


class TestSetupInputs:
    def test_setup_inputs_called_once_on_qnode(self, mocker):
        """Tests that the setup_inputs function is called once when a transform is applied to a qnode."""

        def setup_inputs():
            return (), {}

        @partial(qp.transform, setup_inputs=setup_inputs)
        def dummy_transform(tape):
            return (tape,), lambda x: x[0]

        spy = mocker.spy(dummy_transform, "setup_inputs")

        _ = dummy_transform(dummy_qnode)()

        assert spy.call_count == 1


    @pytest.mark.parametrize(
        "target", (dummy_qnode, qp.device("flagquantum.qubit"), qp.CompilePipeline())
    )
    def test_eager_error_on_bad_input_dispatch(self, target):
        """Test that an eager error is provided on binding a transform with bad inputs when dispatched onto various objects.."""

        def f(tape, val=1):  # pylint: disable=unused-argument
            return (tape,), lambda res: res[0]

        def setup_inputs(val=1):
            return (val,), {}

        t = qp.transform(f, setup_inputs=setup_inputs)

        with pytest.raises(TypeError, match="got an unexpected keyword argument 'bad'"):
            t(target, bad=3)
