# Copyright 2022 Xanadu Quantum Technologies Inc.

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
Unit tests for the cond transforms.

Note: integration tests use the defer_measurements transform and a QNode and
are located in the:

* tests/transforms/test_defer_measurements.py
* tests/test_qnode.py

files.
"""


import numpy as np
import pytest


import pennylane as qp


from pennylane.exceptions import ConditionalTransformError


class TestPythonFallback:
    """Test python fallback"""


    def test_error_mcms_elif(self):
        """Test that an error is raised if elifs are provided
        when the conditional includes an MCM"""
        dev = qp.device("flagquantum.qubit")

        @qp.qnode(dev)
        def circuit(x):
            qp.RX(x, wires=0)
            m = qp.measure(0)
            qp.cond(m, qp.RX, elifs=[(~m, qp.RY)])
            return qp.probs

        with pytest.raises(ConditionalTransformError, match="'elif' branches are not supported"):
            circuit(0.5)


    def test_error_no_true_fn(self):
        """Test that an error is raised if no true_fn is provided
        when the conditional includes an MCM"""
        dev = qp.device("flagquantum.qubit")

        @qp.qnode(dev)
        def circuit(x):
            qp.RX(x, wires=0)
            m = qp.measure(0)

            @qp.cond(m)
            def conditional():
                qp.RZ(x**2)

            conditional()
            return qp.probs

        with pytest.raises(TypeError, match="cannot be used as a decorator"):
            circuit(0.5)


    def test_qnode(self):
        """Test that qp.cond falls back to Python when used
        within a QNode"""
        dev = qp.device("flagquantum.qubit", wires=1)

        @qp.qnode(dev)
        def circuit(x):
            elifs = [(x > 1.4, lambda y, wires: qp.RY(y**2, wires=wires))]
            c = qp.cond(x > 2.7, qp.RX, qp.RZ, elifs)
            c(x, wires=0)
            return qp.probs(wires=0)

        tape = qp.workflow.construct_tape(circuit)(3)
        ops = tape.operations
        assert len(ops) == 1
        assert ops[0].name == "RX"

        tape = qp.workflow.construct_tape(circuit)(2)
        ops = tape.operations
        assert len(ops) == 1
        assert ops[0].name == "RY"
        assert np.allclose(ops[0].parameters[0], 2**2)

        tape = qp.workflow.construct_tape(circuit)(1)
        ops = tape.operations
        assert len(ops) == 1
        assert ops[0].name == "RZ"
