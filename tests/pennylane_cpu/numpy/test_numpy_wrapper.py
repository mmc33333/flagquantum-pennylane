# Copyright 2018-2020 Xanadu Quantum Technologies Inc.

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
Tests for the ``autograd.numpy`` wrapping functionality. This functionality
modifies Autograd NumPy arrays so that they have an additional property,
``requires_grad``, that marks them as trainable/non-trainable.
"""


import pytest


import pennylane as qp


from pennylane import numpy as np


class TestNumpyConversion:
    """Tests for the tensor.unwrap() and tensor.numpy() methods"""


    @pytest.mark.system
    def test_single_gate_parameter(self):
        """Test that when supplied a PennyLane tensor, a QNode passes an
        unwrapped tensor as the argument to a gate taking a single parameter"""
        dev = qp.device("flagquantum.qubit", wires=4)

        @qp.qnode(dev, diff_method="parameter-shift")
        def circuit(phi=None):
            for y in phi:
                for idx, x in enumerate(y):
                    qp.RX(x, wires=idx)
            return qp.expval(qp.PauliZ(0))

        phi = np.tensor([[0.04439891, 0.14490549, 3.29725643, 2.51240058]])

        tape = qp.workflow.construct_tape(circuit)(phi)

        ops = tape.operations
        assert len(ops) == 4
        for op, p in zip(ops, phi[0]):
            # Test each rotation applied
            assert op.name == "RX"
            assert op.parameters == [p]


    @pytest.mark.system
    def test_multiple_gate_parameter(self):
        """Test that when supplied a PennyLane tensor, a QNode passes arguments
        as unwrapped tensors to a gate taking multiple parameters"""
        dev = qp.device("flagquantum.qubit", wires=1)

        @qp.qnode(dev, diff_method="parameter-shift")
        def circuit(phi=None):
            for idx, x in enumerate(phi):
                qp.Rot(*x, wires=idx)
            return qp.expval(qp.PauliZ(0))

        phi = np.tensor([[0.04439891, 0.14490549, 3.29725643]])

        tape = qp.workflow.construct_tape(circuit)(phi)

        # Test the rotation applied
        ops = tape.operations
        assert len(ops) == 1
        assert ops[0].name == "Rot"
        assert np.array_equal(ops[0].parameters, phi[0])
