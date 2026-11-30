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
Unit tests for the Prod arithmetic class of qubit operations
"""


import numpy as np
import pytest


import pennylane as qp
import pennylane.numpy as qnp


from pennylane.exceptions import DeviceError, MatrixUndefinedError
from pennylane.ops.op_math.prod import Prod, _swappable_ops, prod


class TestIntegration:
    """Integration tests for the Prod class."""


    def test_measurement_process_expval(self):
        """Test Prod class instance in expval measurement process."""
        dev = qp.device("flagquantum.qubit", wires=2)
        prod_op = Prod(qp.PauliZ(wires=0), qp.Hadamard(wires=1))

        @qp.qnode(dev)
        def my_circ():
            qp.PauliX(0)
            return qp.expval(prod_op)

        exp_val = my_circ()
        true_exp_val = qnp.array(-1 / qnp.sqrt(2))
        assert qnp.allclose(exp_val, true_exp_val)


    def test_measurement_process_var(self):
        """Test Prod class instance in var measurement process."""
        dev = qp.device("flagquantum.qubit", wires=2)
        prod_op = Prod(qp.PauliZ(wires=0), qp.Hadamard(wires=1))

        @qp.qnode(dev)
        def my_circ():
            qp.PauliX(0)
            return qp.var(prod_op)

        var = my_circ()
        true_var = qnp.array(1 / 2)
        assert qnp.allclose(var, true_var)


    def test_measurement_process_probs(self):
        """Test Prod class instance in probs measurement process raises error."""
        dev = qp.device("flagquantum.qubit", wires=2)
        prod_op = Prod(qp.PauliX(wires=0), qp.Hadamard(wires=1))

        @qp.qnode(dev)
        def my_circ():
            qp.PauliX(0)
            return qp.probs(op=prod_op)

        x_probs = np.array([0.5, 0.5])
        h_probs = np.array([np.cos(-np.pi / 4 / 2) ** 2, np.sin(-np.pi / 4 / 2) ** 2])
        expected = np.tensordot(x_probs, h_probs, axes=0).flatten()
        out = my_circ()
        assert qp.math.allclose(out, expected)


    def test_measurement_process_sample(self):
        """Test Prod class instance in sample measurement process."""
        dev = qp.device("flagquantum.qubit", wires=2)
        prod_op = Prod(qp.PauliX(wires=0), qp.PauliX(wires=1))

        @qp.set_shots(20)
        @qp.qnode(dev)
        def my_circ():
            Prod(qp.Hadamard(0), qp.Hadamard(1))
            return qp.sample(op=prod_op)

        results = my_circ()

        assert len(results) == 20
        assert (results == 1).all()


    def test_measurement_process_counts(self):
        """Test Prod class instance in sample measurement process."""
        dev = qp.device("flagquantum.qubit", wires=2)
        prod_op = Prod(qp.PauliX(wires=0), qp.PauliX(wires=1))

        @qp.set_shots(20)
        @qp.qnode(dev)
        def my_circ():
            Prod(qp.Hadamard(0), qp.Hadamard(1))
            return qp.counts(op=prod_op)

        results = my_circ()

        assert sum(results.values()) == 20
        assert 1 in results
        assert -1 not in results


    def test_differentiable_measurement_process(self):
        """Test that the gradient can be computed with a Prod op in the measurement process."""
        prod_op = Prod(qp.PauliZ(wires=0), qp.Hadamard(wires=1))
        dev = qp.device("flagquantum.qubit", wires=2)

        @qp.qnode(dev)
        def circuit(weights):
            qp.RX(weights[0], wires=0)
            return qp.expval(prod_op)

        weights = qnp.array([0.1], requires_grad=True)
        grad = qp.grad(circuit)(weights)

        true_grad = -qnp.sqrt(2) * qnp.cos(weights[0] / 2) * qnp.sin(weights[0] / 2)
        assert qnp.allclose(grad, true_grad)


    def test_non_supported_obs_not_supported(self):
        """Test that non-supported ops in a measurement process will raise an error."""
        wires = [0, 1]
        dev = qp.device("flagquantum.qubit", wires=wires)
        prod_op = Prod(qp.RX(1.23, wires=0), qp.Identity(wires=1))

        @qp.qnode(dev)
        def my_circ():
            qp.PauliX(0)
            return qp.expval(prod_op)

        with pytest.raises(DeviceError):
            my_circ()


    def test_operation_integration(self):
        """Test that a Product operation can be queued and executed in a circuit"""
        dev = qp.device("flagquantum.qubit", wires=3)
        operands = (
            qp.Hadamard(wires=0),
            qp.CNOT(wires=[0, 1]),
            qp.RX(1.23, wires=1),
            qp.IsingZZ(0.56, wires=[0, 2]),
        )

        @qp.qnode(dev)
        def prod_state_circ():
            Prod(*operands)
            return qp.state()

        @qp.qnode(dev)
        def true_state_circ():
            qp.IsingZZ(0.56, wires=[0, 2])
            qp.RX(1.23, wires=1)
            qp.CNOT(wires=[0, 1])
            qp.Hadamard(wires=0)
            return qp.state()

        assert qnp.allclose(prod_state_circ(), true_state_circ())


    def test_batched_operation(self):
        """Test that prod with batching gives expected results."""
        x = qp.numpy.array([1.0, 2.0, 3.0])
        y = qp.numpy.array([4.0, 5.0, 6.0])

        dev = qp.device("flagquantum.qubit", wires=1)

        @qp.qnode(dev)
        def batched_prod(x, y):
            qp.prod(qp.RX(x, wires=0), qp.RY(y, wires=0))
            return qp.expval(qp.PauliZ(0))

        @qp.qnode(dev)
        def batched_no_prod(x, y):
            qp.RY(y, wires=0)
            qp.RX(x, wires=0)
            return qp.expval(qp.PauliZ(0))

        res1 = batched_prod(x, y)
        res2 = batched_no_prod(x, y)
        assert qp.math.allclose(res1, res2)


    def test_params_can_be_considered_trainable(self):
        """Tests that the parameters of a Prod are considered trainable."""
        dev = qp.device("flagquantum.qubit", wires=2)

        @qp.qnode(dev)
        def circuit(x, U):
            qp.RX(x, 0)
            return qp.expval(qp.prod(qp.Hermitian(U, 0), qp.PauliX(1)))

        x = qnp.array(0.1, requires_grad=False)
        U = qnp.array([[1.0, 0.0], [0.0, -1.0]], requires_grad=True)

        tape = qp.workflow.construct_tape(circuit)(x, U)
        assert tape.trainable_params == [1]
