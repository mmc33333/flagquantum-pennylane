# Copyright 2018-2024 Xanadu Quantum Technologies Inc.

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
Tests for the AmplitudeAmplification template.
"""


import numpy as np


import pennylane as qp


@qp.prod
def generator(wires):
    for wire in wires:
        qp.Hadamard(wire)


@qp.prod
def oracle(items, wires):
    for item in items:
        qp.FlipSign(item, wires=wires)


def test_default_lightning_devices():
    """Test that AmplitudeAmplification executes with the default.qubit and lightning.qubit simulators."""

    def circuit():
        """Test circuit"""
        qp.Hadamard(wires=0)
        qp.Hadamard(wires=1)
        qp.Hadamard(wires=2)

        qp.AmplitudeAmplification(
            generator(range(3)), oracle([0], range(3)), fixed_point=True, iters=3, work_wire=3
        )
        return qp.probs(wires=range(3))

    dev1 = qp.device("flagquantum.qubit")
    qnode1 = qp.QNode(circuit, dev1, interface=None)

    res1 = qnode1()

    dev2 = qp.device("lightning.qubit", wires=4)
    qnode2 = qp.QNode(circuit, dev2)

    res2 = qnode2()

    assert np.allclose(res1, res2, atol=1e-5)
