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
"""Unit tests for the Snapshot operation."""


import pennylane as qp


from pennylane.decomposition import gate_sets
from pennylane.transforms import _tape_decompose as decompose


class TestBarrier:
    """Tests that the Barrier gate is correct."""


    def test_use_barrier(self):
        r"""Test that the barrier influences compilation."""

        def qfunc():
            qp.Hadamard(wires=0)
            qp.Barrier(wires=0)
            qp.Hadamard(wires=0)
            return qp.expval(qp.PauliZ(0))

        dev = qp.device("flagquantum.qubit", wires=3)
        qnode = qp.QNode(qfunc, dev)
        tape = qp.workflow.construct_tape(qnode)()
        gates = qp.resource.resources_from_tape(tape).total_quantum_operations

        assert gates == 3

        optimized_qfunc = qp.compile(qfunc)
        optimized_qnode = qp.QNode(optimized_qfunc, dev)
        optimized_tape = qp.workflow.construct_tape(optimized_qnode)()
        optimized_gates = qp.resource.resources_from_tape(optimized_tape).total_quantum_operations

        assert optimized_gates == 2


    def test_barrier_edge_cases(self):
        r"""Test that the barrier works in edge cases."""

        def qfunc():
            qp.Barrier(wires=0)
            qp.Hadamard(wires=0)
            qp.Hadamard(wires=0)
            qp.Barrier(wires=0)
            return qp.expval(qp.PauliZ(0))

        dev = qp.device("flagquantum.qubit", wires=3)
        qnode = qp.QNode(qfunc, dev)
        tape = qp.workflow.construct_tape(qnode)()
        gates = qp.resource.resources_from_tape(tape).total_quantum_operations

        assert gates == 4

        optimized_qfunc = qp.compile(qfunc)
        optimized_qnode = qp.QNode(optimized_qfunc, dev)
        optimized_tape = qp.workflow.construct_tape(optimized_qnode)()
        assert "Hadamard" not in qp.resource.resources_from_tape(optimized_tape).quantum_operations

        def qfunc1():
            qp.Hadamard(wires=0)
            qp.Barrier(wires=0)
            qp.Barrier(wires=0)
            qp.Hadamard(wires=0)

            return qp.expval(qp.PauliZ(0))

        dev = qp.device("flagquantum.qubit", wires=3)
        qnode = qp.QNode(qfunc1, dev)
        tape = qp.workflow.construct_tape(qnode)()
        gates = qp.resource.resources_from_tape(tape).total_quantum_operations

        assert gates == 4

        def qfunc2():
            qp.Hadamard(wires=0)
            qp.Barrier(wires=0)
            qp.Barrier(wires=0)
            qp.Hadamard(wires=0)

            return qp.expval(qp.PauliZ(0))

        dev = qp.device("flagquantum.qubit", wires=3)
        optimized_qfunc = qp.compile(qfunc2)
        optimized_qnode = qp.QNode(optimized_qfunc, dev)
        optimized_tape = qp.workflow.construct_tape(optimized_qnode)()
        optimized_gates = qp.resource.resources_from_tape(optimized_tape).total_quantum_operations

        assert optimized_gates == 2


    def test_barrier_control(self):
        """Test if Barrier is correctly included in queue when controlling"""
        dev = qp.device("flagquantum.qubit", wires=3)

        def barrier():
            qp.PauliX(wires=0)
            qp.Barrier(wires=[0, 1])
            qp.CNOT(wires=[0, 1])

        @qp.qnode(dev)
        def circuit():
            barrier()
            qp.ctrl(barrier, 2)()
            return qp.state()

        tape = qp.workflow.construct_tape(circuit)()
        [tape], _ = decompose(
            tape,
            gate_set=gate_sets.ROTATIONS_PLUS_CNOT,
            stopping_condition=lambda op: op.name in ["Barrier", "PauliX", "CNOT"],
        )

        assert tape.operations[1].name == "Barrier"
        assert tape.operations[4].name == "Barrier"
