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
"""Unit and integration tests for the compile pipeline."""


import pytest
import rustworkx as rx


import pennylane as qp
from pennylane.core.qscript import QuantumScript, QuantumScriptBatch
from pennylane.core.transforms.compile_pipeline import (
    DEVICE_PREPROCESSING,
    CotransformCache,
    ProtectedLevel,
    _apply_postprocessing_stack,
    _batch_postprocessing,
    null_postprocessing,
)
from pennylane.exceptions import QuantumFunctionError
from pennylane.transforms.core import (
    BoundTransform,
    CompilePipeline,
    TransformError,
    transform,
)
from pennylane.typing import PostprocessingFn, Result, ResultBatch


def first_valid_transform(
    tape: QuantumScript, index: int
) -> tuple[QuantumScriptBatch, PostprocessingFn]:
    """A valid transform."""
    tape = tape.copy()
    tape._ops.pop(index)
    return [tape], lambda x: x


def second_valid_transform(
    tape: QuantumScript, index: int
) -> tuple[QuantumScriptBatch, PostprocessingFn]:
    """A valid trasnform."""
    tape1 = tape.copy()
    tape2 = tape.copy()
    tape2 = tape._ops.pop(index)

    def fn(results):
        return qp.math.sum(results)

    return [tape1, tape2], fn


def informative_transform(tape: QuantumScript) -> tuple[QuantumScriptBatch, PostprocessingFn]:
    """A valid informative transform"""

    def fn(results):
        return len(results[0].operations)

    return [tape], fn


class TestCompilePipelineDunders:  # pylint: disable=too-many-public-methods
    """Test the dunder methods."""


    def test_pipeline_iadd_pipeline_with_cotransform_cache(self):
        """Test that __iadd__ correctly handles cotransform_cache when adding pipelines."""

        @qp.qnode(qp.device("flagquantum.qubit"))
        def f(*_, **__):
            return qp.state()

        new_t = qp.transform(
            qp.gradients.param_shift.tape_transform, classical_cotransform=lambda *args: 0
        )
        hybrid_t = BoundTransform(new_t, (), {"hybrid": True})

        # pipeline1 has no cotransform_cache, pipeline2 has cotransform_cache
        pipeline1 = CompilePipeline()
        pipeline2 = CompilePipeline((hybrid_t,))
        pipeline2.set_classical_component(f, (1,), {"a": 2})

        pipeline1 += pipeline2
        assert pipeline1.cotransform_cache == CotransformCache(f, (1,), {"a": 2})


    def test_pipeline_iadd_pipeline_with_both_cotransform_cache_error(self):
        """Test that __iadd__ raises error when both pipelines have cotransform_cache."""

        @qp.qnode(qp.device("flagquantum.qubit"))
        def f(*_, **__):
            return qp.state()

        new_t = qp.transform(
            qp.gradients.param_shift.tape_transform, classical_cotransform=lambda *args: 0
        )
        hybrid_t = BoundTransform(new_t, (), {"hybrid": True})

        pipeline1 = CompilePipeline((hybrid_t,))
        pipeline1.set_classical_component(f, (1,), {"a": 2})
        pipeline2 = CompilePipeline((hybrid_t,))
        pipeline2.set_classical_component(f, (2,), {"b": 3})

        with pytest.raises(
            ValueError, match="Cannot add two compile pipelines with cotransform caches"
        ):
            pipeline1 += pipeline2


class TestClassicalCotransfroms:
    """Test for handling the classical cotransform component."""


    def test_classical_cotransform_caching(self):
        """Tests for setting the classical cotransform."""

        @qp.qnode(qp.device("flagquantum.qubit"))
        def f(*_, **__):
            return qp.state()

        pipeline1 = CompilePipeline()  # no hybrid transforms
        assert pipeline1.cotransform_cache is None
        pipeline1.set_classical_component(f, (1,), {"a": 2})
        assert pipeline1.cotransform_cache is None

        new_t = qp.transform(
            qp.gradients.param_shift.tape_transform, classical_cotransform=lambda *args: 0
        )

        hybrid_t = BoundTransform(new_t, (), {"hybrid": True})
        pipeline2 = CompilePipeline((hybrid_t,))
        pipeline2.set_classical_component(f, (1,), {"a": 2})
        assert pipeline2.cotransform_cache == CotransformCache(f, (1,), {"a": 2})

        pipeline3 = pipeline1 + pipeline2
        assert pipeline3.cotransform_cache == CotransformCache(f, (1,), {"a": 2})

        pipeline4 = pipeline2 + pipeline1
        assert pipeline4.cotransform_cache == CotransformCache(f, (1,), {"a": 2})

        with pytest.raises(ValueError, match=r"pipelines with cotransform caches"):
            _ = pipeline2 + pipeline2


    @pytest.mark.parametrize("arg", (0.5, rx.PyGraph()))
    def test_error_on_numpy_qnode(self, arg):
        """Test an error is raised if there are no trainable parameters for a hybrid pipeline."""

        @qp.qnode(qp.device("flagquantum.qubit"))
        def circuit(x):
            qp.RX(x, 0)
            return qp.expval(qp.Z(0))

        circuit = qp.gradients.param_shift(circuit, hybrid=True)
        circuit.compile_pipeline.set_classical_component(circuit, (arg,), {})

        tape = qp.tape.QuantumScript([], [])
        with pytest.raises(QuantumFunctionError, match="No trainable parameters"):
            circuit.compile_pipeline((tape,))


class TestCompilePipelineCall:
    """Tests for calling a CompilePipeline on a batch of quantum tapes."""


    def test_call_fallback_on_qnode(self):
        """Test that a CompilePipeline can be applied to a QNode using the fallback."""

        program = CompilePipeline()
        program += qp.transforms.cancel_inverses
        program += transform(first_valid_transform)(0)

        dev = qp.device("flagquantum.qubit", wires=2)

        @qp.qnode(device=dev)
        def circuit(a):
            qp.Hadamard(wires=0)
            qp.PauliX(wires=0)
            qp.PauliX(wires=0)  # Should be cancelled
            qp.RZ(a, wires=1)
            return qp.expval(qp.PauliZ(wires=0))

        # Apply the program to the QNode
        new_qnode = program(circuit)

        assert isinstance(new_qnode, qp.QNode)
        # The QNode should have the transforms from the program
        assert len(new_qnode.compile_pipeline) == 2
        assert (
            new_qnode.compile_pipeline[0].tape_transform
            is qp.transforms.cancel_inverses.tape_transform
        )
        assert new_qnode.compile_pipeline[1].tape_transform is first_valid_transform


    def test_call_fallback_on_qnode_already_transformed(self):
        """Test that a CompilePipeline can be applied to a QNode that already has transforms."""

        program = CompilePipeline()
        program += transform(first_valid_transform)(0)

        dev = qp.device("flagquantum.qubit", wires=2)

        @qp.transforms.cancel_inverses
        @qp.qnode(device=dev)
        def circuit(a):
            qp.Hadamard(wires=0)
            qp.PauliX(wires=0)
            qp.PauliX(wires=0)  # Should be cancelled
            qp.RZ(a, wires=1)
            return qp.expval(qp.PauliZ(wires=0))

        # Apply the program to the QNode
        new_qnode = program(circuit)

        assert isinstance(new_qnode, qp.QNode)
        # The QNode should have the transforms from the program
        assert len(new_qnode.compile_pipeline) == 2
        assert (
            new_qnode.compile_pipeline[0].tape_transform
            is qp.transforms.cancel_inverses.tape_transform
        )
        assert new_qnode.compile_pipeline[1].tape_transform is first_valid_transform


    def test_call_fallback_on_qnode_empty_program(self):
        """Test that an empty program returns the original QNode."""

        program = CompilePipeline()

        dev = qp.device("flagquantum.qubit", wires=2)

        @qp.qnode(device=dev)
        def circuit():
            qp.Hadamard(wires=0)
            return qp.expval(qp.PauliZ(wires=0))

        new_qnode = program(circuit)

        # For empty program, the fallback returns the original object unchanged
        assert new_qnode is circuit


    def test_call_fallback_chain_applies_transforms(self):
        """Test that the fallback chain-applies each transform in order."""

        # Track how many times each transform is applied
        call_order = []

        def tracking_transform_1(tape):
            call_order.append(1)
            return [tape], lambda x: x[0]

        def tracking_transform_2(tape):
            call_order.append(2)
            return [tape], lambda x: x[0]

        program = CompilePipeline()
        program += transform(tracking_transform_1)
        program += transform(tracking_transform_2)

        dev = qp.device("flagquantum.qubit", wires=1)

        @qp.qnode(device=dev)
        def circuit():
            qp.Hadamard(wires=0)
            return qp.expval(qp.PauliZ(wires=0))

        # Apply the program - transforms should be in the QNode's transform_program
        new_qnode = program(circuit)

        assert len(new_qnode.compile_pipeline) == 2
        # First transform in program should be first in QNode's transform_program
        assert new_qnode.compile_pipeline[0].tape_transform is tracking_transform_1
        assert new_qnode.compile_pipeline[1].tape_transform is tracking_transform_2


    def test_call_on_qnode_execution(self):
        """Test that a CompilePipeline applied to a QNode actually transforms execution."""

        program = CompilePipeline()
        program += transform(qp.transforms.cancel_inverses)

        dev = qp.device("flagquantum.qubit", wires=2)

        @qp.qnode(device=dev)
        def circuit():
            qp.Hadamard(wires=0)
            qp.PauliX(wires=0)
            qp.PauliX(wires=0)  # These should be cancelled
            qp.PauliY(wires=1)
            qp.PauliY(wires=1)  # These should be cancelled
            return qp.expval(qp.PauliZ(0))

        # Apply the program to the QNode
        transformed_qnode = program(circuit)

        # Execute and verify the transform was applied
        with dev.tracker:
            result = transformed_qnode()

        # Check that the transform was applied: only Hadamard should remain
        # (X-X and Y-Y pairs should be cancelled)
        resources = dev.tracker.history["resources"][0]
        assert resources.quantum_operations == {"Hadamard": 1}
        assert resources.total_quantum_operations == 1
        assert resources.circuit_depth == 1

        # Check the numerical output: H|0> gives |+>, expectation of Z is 0
        assert qp.math.allclose(result, 0.0)


class TestCompilePipelineIntegration:
    """Test the compile pipeline and its integration with QNodes"""


    def test_qnode_integration(self):
        """Test the integration with QNode wiht two similar transforms."""

        dispatched_transform = transform(first_valid_transform)

        dev = qp.device("flagquantum.qubit", wires=2)

        @qp.qnode(device=dev)
        def qnode_circuit(a):
            """QNode circuit."""
            qp.Hadamard(wires=0)
            qp.CNOT(wires=[0, 1])
            qp.PauliX(wires=0)
            qp.RZ(a, wires=1)
            return qp.expval(qp.PauliZ(wires=0))

        new_qnode = dispatched_transform(dispatched_transform(qnode_circuit, 0), 0)

        pipeline = new_qnode.compile_pipeline
        assert pipeline == CompilePipeline(
            BoundTransform(dispatched_transform, args=(0,)),
            BoundTransform(dispatched_transform, args=(0,)),
        )

        assert pipeline
        assert len(pipeline) == 2
        assert pipeline[0].tape_transform is first_valid_transform
        assert pipeline[1].tape_transform is first_valid_transform


    def test_qnode_integration_informative_transform(self):
        """Test the integration with QNode with two transforms, one of which is
        informative."""
        dispatched_transform_1 = transform(first_valid_transform)
        dispatched_transform_2 = transform(informative_transform, is_informative=True)

        dev = qp.device("flagquantum.qubit", wires=2)

        @qp.qnode(device=dev)
        def qnode_circuit(a):
            """QNode circuit."""
            qp.Hadamard(wires=0)
            qp.CNOT(wires=[0, 1])
            qp.PauliX(wires=0)
            qp.RZ(a, wires=1)
            return qp.expval(qp.PauliZ(wires=0))

        new_qnode = dispatched_transform_2(dispatched_transform_1(qnode_circuit, 0))
        pipeline = new_qnode.compile_pipeline
        assert pipeline == CompilePipeline(
            BoundTransform(dispatched_transform_1, args=(0,)), dispatched_transform_2
        )

        assert pipeline
        assert len(pipeline) == 2
        assert pipeline[0].tape_transform is first_valid_transform
        assert pipeline[1].tape_transform is informative_transform

        result = new_qnode(0.1)
        assert result == (3,)


    def test_qnode_integration_different_transforms(self):
        """Test the integration with QNode with two different transforms."""

        dispatched_transform_1 = transform(first_valid_transform)
        dispatched_transform_2 = transform(second_valid_transform)

        dev = qp.device("flagquantum.qubit", wires=2)

        @qp.qnode(device=dev)
        def qnode_circuit(a):
            """QNode circuit."""
            qp.Hadamard(wires=0)
            qp.CNOT(wires=[0, 1])
            qp.PauliX(wires=0)
            qp.RZ(a, wires=1)
            return qp.expval(qp.PauliZ(wires=0))

        new_qnode = dispatched_transform_2(dispatched_transform_1(qnode_circuit, 0), 0)

        pipeline = new_qnode.compile_pipeline
        assert pipeline == CompilePipeline(
            BoundTransform(dispatched_transform_1, args=(0,)),
            BoundTransform(dispatched_transform_2, args=(0,)),
        )
        assert pipeline
        assert len(pipeline) == 2
        assert pipeline[0].tape_transform is first_valid_transform
        assert pipeline[1].tape_transform is second_valid_transform
