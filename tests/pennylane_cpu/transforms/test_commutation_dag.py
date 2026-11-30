# Copyright 2021 Xanadu Quantum Technologies Inc.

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
Unit tests for CommutationDAG
"""


import pytest


import pennylane as qp
import pennylane.numpy as np


class TestCommutationDAG:
    """Commutation DAG tests."""


    def test_dag_transform_simple_dag_qnode(self):
        """Test a simple DAG on 1 wire with a qnode."""

        dev = qp.device("flagquantum.qubit", wires=1)

        @qp.qnode(dev)
        def circuit():
            qp.PauliZ(wires=0)
            qp.PauliX(wires=0)
            return qp.expval(qp.PauliX(wires=0))

        dag = qp.transforms.commutation_dag(circuit)()

        a = qp.PauliZ(wires=0)
        b = qp.PauliX(wires=0)

        nodes = [a, b]
        edges = [(0, 1, {"commute": False})]

        assert dag.get_node(0).op == (a)
        assert dag.get_node(1).op == (b)
        assert dag.get_edge(0, 1) == {0: {"commute": False}}
        assert dag.get_edge(0, 2) is None
        assert dag.observables[0].name == "PauliX"
        assert dag.observables[0].wires.tolist() == [0]
        for i, node in enumerate(dag.get_nodes()):
            assert node[1].op == (nodes[i])
        for i, edge in enumerate(dag.get_edges()):
            assert edges[i] == edge


    @pytest.mark.autograd
    def test_dag_parameters_autograd(self):
        "Test a the DAG and its attributes for autograd parameters."

        dev = qp.device("flagquantum.qubit", wires=3)

        @qp.qnode(dev)
        def circuit(x, y, z):
            qp.RX(x, wires=0)
            qp.RX(y, wires=0)
            qp.CNOT(wires=[1, 2])
            qp.RY(y, wires=1)
            qp.Hadamard(wires=2)
            qp.CRZ(z, wires=[2, 0])
            qp.RY(-y, wires=1)
            return qp.expval(qp.PauliZ(0))

        x = np.array([np.pi / 4, np.pi / 3, np.pi / 2], requires_grad=False)

        get_dag = qp.transforms.commutation_dag(circuit)
        dag = get_dag(x[0], x[1], x[2])

        nodes = [
            qp.RX(x[0], wires=0),
            qp.RX(x[1], wires=0),
            qp.CNOT(wires=[1, 2]),
            qp.RY(x[1], wires=1),
            qp.Hadamard(wires=2),
            qp.CRZ(x[2], wires=[2, 0]),
            qp.RY(-x[1], wires=1),
        ]

        edges = [
            (0, 5, {"commute": False}),
            (1, 5, {"commute": False}),
            (2, 3, {"commute": False}),
            (2, 4, {"commute": False}),
            (2, 6, {"commute": False}),
            (4, 5, {"commute": False}),
        ]

        direct_successors = [[5], [5], [3, 4, 6], [], [5], [], []]
        successors = [[5], [5], [3, 4, 5, 6], [], [5], [], []]
        direct_predecessors = [[], [], [], [2], [2], [0, 1, 4], [2]]
        predecessors = [[], [], [], [2], [2], [0, 1, 2, 4], [2]]

        for i in range(0, 7):
            assert dag.get_node(i).op.name == nodes[i].name
            assert dag.get_node(i).op.data == nodes[i].data
            assert dag.get_node(i).op.wires == nodes[i].wires
            assert dag.direct_successors(i) == direct_successors[i]
            assert dag.get_node(i).successors == successors[i] == dag.successors(i)
            assert dag.direct_predecessors(i) == direct_predecessors[i]
            assert dag.get_node(i).predecessors == predecessors[i] == dag.predecessors(i)

        for i, edge in enumerate(dag.get_edges()):
            assert edges[i] == edge


    @pytest.mark.torch
    def test_dag_parameters_torch(self):
        "Test a the DAG and its attributes for torch parameters."
        import torch

        dev = qp.device("flagquantum.qubit", wires=3)

        @qp.qnode(dev)
        def circuit(x, y, z):
            qp.RX(x, wires=0)
            qp.RX(y, wires=0)
            qp.CNOT(wires=[1, 2])
            qp.RY(y, wires=1)
            qp.Hadamard(wires=2)
            qp.CRZ(z, wires=[2, 0])
            qp.RY(-y, wires=1)
            return qp.expval(qp.PauliZ(0))

        x = torch.tensor([np.pi / 4, np.pi / 3, np.pi / 2], requires_grad=False)

        get_dag = qp.transforms.commutation_dag(circuit)
        dag = get_dag(x[0], x[1], x[2])

        nodes = [
            qp.RX(x[0], wires=0),
            qp.RX(x[1], wires=0),
            qp.CNOT(wires=[1, 2]),
            qp.RY(x[1], wires=1),
            qp.Hadamard(wires=2),
            qp.CRZ(x[2], wires=[2, 0]),
            qp.RY(-x[1], wires=1),
        ]

        edges = [
            (0, 5, {"commute": False}),
            (1, 5, {"commute": False}),
            (2, 3, {"commute": False}),
            (2, 4, {"commute": False}),
            (2, 6, {"commute": False}),
            (4, 5, {"commute": False}),
        ]

        direct_successors = [[5], [5], [3, 4, 6], [], [5], [], []]
        successors = [[5], [5], [3, 4, 5, 6], [], [5], [], []]
        direct_predecessors = [[], [], [], [2], [2], [0, 1, 4], [2]]
        predecessors = [[], [], [], [2], [2], [0, 1, 2, 4], [2]]

        for i in range(0, 7):
            assert dag.get_node(i).op.name == nodes[i].name
            assert dag.get_node(i).op.data == nodes[i].data
            assert dag.get_node(i).op.wires == nodes[i].wires
            assert dag.direct_successors(i) == direct_successors[i]
            assert dag.get_node(i).successors == successors[i] == dag.successors(i)
            assert dag.direct_predecessors(i) == direct_predecessors[i]
            assert dag.get_node(i).predecessors == predecessors[i] == dag.predecessors(i)

        for i, edge in enumerate(dag.get_edges()):
            assert edges[i] == edge


    @pytest.mark.jax
    def test_dag_parameters_jax(self):
        "Test a the DAG and its attributes for jax parameters."

        from jax import numpy as jnp

        dev = qp.device("flagquantum.qubit", wires=3)

        @qp.qnode(dev)
        def circuit(x, y, z):
            qp.RX(x, wires=0)
            qp.RX(y, wires=0)
            qp.CNOT(wires=[1, 2])
            qp.RY(y, wires=1)
            qp.Hadamard(wires=2)
            qp.CRZ(z, wires=[2, 0])
            qp.RY(-y, wires=1)
            return qp.expval(qp.PauliZ(0))

        x = jnp.array([np.pi / 4, np.pi / 3, np.pi / 2], dtype=jnp.float64)
        get_dag = qp.transforms.commutation_dag(circuit)
        dag = get_dag(x[0], x[1], x[2])

        nodes = [
            qp.RX(x[0], wires=0),
            qp.RX(x[1], wires=0),
            qp.CNOT(wires=[1, 2]),
            qp.RY(x[1], wires=1),
            qp.Hadamard(wires=2),
            qp.CRZ(x[2], wires=[2, 0]),
            qp.RY(-x[1], wires=1),
        ]

        edges = [
            (0, 5, {"commute": False}),
            (1, 5, {"commute": False}),
            (2, 3, {"commute": False}),
            (2, 4, {"commute": False}),
            (2, 6, {"commute": False}),
            (4, 5, {"commute": False}),
        ]

        direct_successors = [[5], [5], [3, 4, 6], [], [5], [], []]
        successors = [[5], [5], [3, 4, 5, 6], [], [5], [], []]
        direct_predecessors = [[], [], [], [2], [2], [0, 1, 4], [2]]
        predecessors = [[], [], [], [2], [2], [0, 1, 2, 4], [2]]

        for i in range(0, 7):
            assert dag.get_node(i).op.name == nodes[i].name
            assert dag.get_node(i).op.data == nodes[i].data
            assert dag.get_node(i).op.wires == nodes[i].wires
            assert dag.direct_successors(i) == direct_successors[i]
            assert dag.get_node(i).successors == successors[i] == dag.successors(i)
            assert dag.direct_predecessors(i) == direct_predecessors[i]
            assert dag.get_node(i).predecessors == predecessors[i] == dag.predecessors(i)

        for i, edge in enumerate(dag.get_edges()):
            assert edges[i] == edge
