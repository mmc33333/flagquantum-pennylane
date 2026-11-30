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
"""
Test the profiler functionality.
"""


import pennylane as qp
import pennylane.labs.estimator_beta as qre
from pennylane.estimator.resources_base import Resources
from pennylane.labs.profiler import ProfileNode, export_flame_graph_data, profile


def _basic_circuit():
    """A simple quantum function which queues operators for profiling."""
    for _ in range(5):
        qre.Hadamard()
        qre.CRZ(1e-9)

    qre.CRZ(1e-3)
    qre.CNOT()


def _manually_generate_profile():
    h_node = ProfileNode(
        cmpr_op=qre.Hadamard.resource_rep(),
        scalar=1,
        gate_data={qre.Hadamard.resource_rep(): 1},
        children=None,
    )
    t_node_1 = ProfileNode(
        cmpr_op=qre.T.resource_rep(), scalar=44, gate_data={qre.T.resource_rep(): 88}, children=None
    )
    t_node_2 = ProfileNode(
        cmpr_op=qre.T.resource_rep(), scalar=21, gate_data={qre.T.resource_rep(): 42}, children=None
    )
    cnot_node_1 = ProfileNode(
        cmpr_op=qre.CNOT.resource_rep(),
        scalar=1,
        gate_data={qre.CNOT.resource_rep(): 1},
        children=None,
    )
    cnot_node_2 = ProfileNode(
        cmpr_op=qre.CNOT.resource_rep(),
        scalar=2,
        gate_data={qre.CNOT.resource_rep(): 2},
        children=None,
    )

    rz_node_1 = ProfileNode(
        cmpr_op=qre.RZ.resource_rep(1e-9),
        scalar=2,
        gate_data={qre.T.resource_rep(): 88},
        children=[t_node_1],
    )
    rz_node_2 = ProfileNode(
        cmpr_op=qre.RZ.resource_rep(1e-3),
        scalar=2,
        gate_data={qre.T.resource_rep(): 42},
        children=[t_node_2],
    )

    crz_node_1 = ProfileNode(
        cmpr_op=qre.CRZ.resource_rep(1e-9),
        scalar=1,
        gate_data={
            qre.T.resource_rep(): 88,
            qre.CNOT.resource_rep(): 2,
        },
        children=[cnot_node_2, rz_node_1],
    )
    crz_node_2 = ProfileNode(
        cmpr_op=qre.CRZ.resource_rep(1e-3),
        scalar=1,
        gate_data={
            qre.T.resource_rep(): 42,
            qre.CNOT.resource_rep(): 2,
        },
        children=[cnot_node_2, rz_node_2],
    )

    root_node = ProfileNode(
        gate_data={
            qre.T.resource_rep(): 482,
            qre.CNOT.resource_rep(): 13,
            qre.Hadamard.resource_rep(): 5,
        },
        children=[
            h_node,
            crz_node_1,
            h_node,
            crz_node_1,
            h_node,
            crz_node_1,
            h_node,
            crz_node_1,
            h_node,
            crz_node_1,
            crz_node_2,
            cnot_node_1,
        ],
    )
    return root_node


def _manually_generated_resources():
    gate_data = {
        qre.T.resource_rep(): 482,
        qre.CNOT.resource_rep(): 13,
        qre.Hadamard.resource_rep(): 5,
    }
    return Resources(0, 0, 2, gate_data)


def equal_resource_profile(root: ProfileNode, other_root: ProfileNode):
    """Check equality of resource profiles"""

    equality_checks = (
        root.cmpr_op == other_root.cmpr_op,
        root.scalar == other_root.scalar,
        root.gate_data == other_root.gate_data,
        len(root.children) == len(other_root.children),
    )
    if all(equality_checks) and all(
        equal_resource_profile(c1, c2) for c1, c2 in zip(root.children, other_root.children)
    ):
        return True
    return False


class TestProfile:
    """Tests for the ``profile`` function and its dispatch across input types."""


    expected_profile = _manually_generate_profile()
    expected_resources = _manually_generated_resources()


    def test_profile_qnode(self):
        """Test profiling a QNode profiles the underlying quantum function."""
        dev = qp.device("flagquantum.qubit", wires=4)

        @qp.qnode(dev)
        def circuit():
            _basic_circuit()
            return qp.state()

        res_profile, resources = profile(circuit, {"T", "Hadamard", "CNOT"})()
        assert isinstance(res_profile, ProfileNode)
        assert equal_resource_profile(res_profile, self.expected_profile)
        assert isinstance(resources, Resources)
        assert resources == self.expected_resources
