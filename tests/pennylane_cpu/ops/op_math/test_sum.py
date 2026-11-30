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
"""
Unit tests for the Sum arithmetic class of qubit operations
"""


import numpy as np
import pytest


import pennylane as qp
import pennylane.numpy as qnp


from pennylane.ops.op_math import Prod, Sum


class TestIntegration:
    """Integration tests for the Sum class."""


    def test_measurement_process_expval(self):
        """Test Sum class instance in expval measurement process."""
        dev = qp.device("flagquantum.qubit", wires=2)
        sum_op = Sum(qp.PauliX(0), qp.Hadamard(1))

        @qp.qnode(dev)
        def my_circ():
            qp.PauliX(0)
            return qp.expval(sum_op)

        exp_val = my_circ()
        true_exp_val = qnp.array(1 / qnp.sqrt(2))
        assert qnp.allclose(exp_val, true_exp_val)


    def test_measurement_process_var(self):
        """Test Sum class instance in var measurement process."""
        dev = qp.device("flagquantum.qubit", wires=2)
        sum_op = Sum(qp.PauliX(0), qp.Hadamard(1))

        @qp.qnode(dev)
        def my_circ():
            qp.PauliX(0)
            return qp.var(sum_op)

        var = my_circ()
        true_var = qnp.array(3 / 2)
        assert qnp.allclose(var, true_var)


    def test_measurement_process_probs(self):
        """Test Sum class instance in probs measurement process raises error."""
        dev = qp.device("flagquantum.qubit", wires=2)
        sum_op = Sum(qp.PauliX(0), qp.Hadamard(1))

        @qp.qnode(dev)
        def my_circ():
            qp.PauliX(0)
            return qp.probs(op=sum_op)

        x_probs = np.array([0.5, 0.5])
        h_probs = np.array([np.cos(-np.pi / 4 / 2) ** 2, np.sin(-np.pi / 4 / 2) ** 2])
        expected = np.tensordot(x_probs, h_probs, axes=0).flatten()
        out = my_circ()
        assert qp.math.allclose(out, expected)


    def test_measurement_process_sample(self):
        """Test Sum class instance in sample measurement process."""
        dev = qp.device("flagquantum.qubit", wires=2)
        sum_op = Sum(qp.PauliX(0), qp.PauliX(0))

        @qp.set_shots(20)
        @qp.qnode(dev)
        def my_circ():
            qp.prod(qp.Hadamard(0), qp.Hadamard(1))
            return qp.sample(op=sum_op)

        results = my_circ()

        assert len(results) == 20
        assert np.allclose(results, qnp.tensor([2.0] * 20, requires_grad=True))


    def test_measurement_process_count(self):
        """Test Sum class instance in counts measurement process."""
        dev = qp.device("flagquantum.qubit", wires=2)
        sum_op = Sum(qp.PauliX(0), qp.PauliX(0))

        @qp.set_shots(20)
        @qp.qnode(dev)
        def my_circ():
            qp.prod(qp.Hadamard(0), qp.Hadamard(1))
            return qp.counts(op=sum_op)

        results = my_circ()

        assert sum(results.values()) == 20
        assert np.allclose(
            2, list(results.keys())[0]
        )  # rounding errors due to float type of measurement outcome


    def test_differentiable_measurement_process(self):
        """Test that the gradient can be computed with a Sum op in the measurement process."""
        sum_op = Sum(qp.PauliX(0), qp.PauliZ(1))
        dev = qp.device("flagquantum.qubit", wires=2)

        @qp.qnode(dev, diff_method="best")
        def circuit(weights):
            qp.RX(weights[0], wires=0)
            qp.RY(weights[1], wires=1)
            qp.CNOT(wires=[0, 1])
            qp.RX(weights[2], wires=1)
            return qp.expval(sum_op)

        weights = qnp.array([0.1, 0.2, 0.3], requires_grad=True)
        grad = qp.grad(circuit)(weights)

        true_grad = qnp.array([-0.09347337, -0.18884787, -0.28818254])
        assert qnp.allclose(grad, true_grad)


    def test_params_can_be_considered_trainable(self):
        """Tests that the parameters of a Sum are considered trainable."""
        dev = qp.device("flagquantum.qubit", wires=2)

        @qp.qnode(dev, interface=None)
        def circuit():
            return qp.expval(
                Sum(qp.s_prod(1.1, qp.PauliX(0)), qp.s_prod(qnp.array(2.2), qp.PauliY(1)))
            )

        tape = qp.workflow.construct_tape(circuit)()
        assert tape.trainable_params == [1]


class TestGrouping:
    """Test grouping functionality of Sum"""


    @pytest.mark.parametrize("shots", [None, 1000])
    def test_grouping_integration(self, shots):
        """Test that grouping does not impact the results of a circuit."""
        dev = qp.device("flagquantum.qubit")

        @qp.set_shots(shots)
        @qp.qnode(dev)
        def qnode(grouping_type):
            H = qp.dot(
                [1.0, 2.0, 3.0],
                [qp.X(0), qp.prod(qp.X(0), qp.X(1)), qp.prod(qp.X(0), qp.X(1), qp.X(2))],
                grouping_type=grouping_type,
            )
            for i in range(3):
                qp.Hadamard(i)
            return qp.expval(H)

        assert np.allclose(qnode("qwc"), 6.0)
        assert np.allclose(qnode(None), 6.0)
