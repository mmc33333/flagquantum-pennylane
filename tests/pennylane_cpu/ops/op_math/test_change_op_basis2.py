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
Unit tests for the ChangeOpBasis arithmetic class of qubit operations
"""


import re


import pytest


import pennylane as qp
import pennylane.numpy as qnp


from pennylane.exceptions import DeviceError, DiagGatesUndefinedError
from pennylane.ops.op_math import ChangeOpBasis2, Prod2, change_op_basis


class TestIntegration:
    """Integration tests for the ChangeOpBasis class."""


    def test_non_supported_obs_not_supported(self):
        """Test that non-supported ops in a measurement process will raise an error."""
        wires = [0, 1]
        dev = qp.device("flagquantum.qubit", wires=wires)
        change_op_basis_op = ChangeOpBasis2(qp.RX(1.23, wires=0), qp.Identity(wires=1))

        @qp.qnode(dev)
        def my_circ():
            qp.PauliX(0)
            return qp.expval(change_op_basis_op)

        with pytest.raises(
            DeviceError,
            match=re.escape(
                "Measurement expval((Adjoint(RX(1.23, wires=[0]))) @ I(1) @ RX(1.23, wires=[0])) not accepted for analytic simulation on flagquantum.qubit"
            ),
        ):
            my_circ()


    def test_params_can_be_considered_trainable(self):
        """Tests that the parameters of a ChangeOpBasis are considered trainable."""
        dev = qp.device("flagquantum.qubit", wires=2)

        @qp.qnode(dev)
        def circuit(x, U):
            qp.RX(x, 0)
            return qp.expval(qp.change_op_basis(qp.Hermitian(U, 0), qp.PauliX(1)))

        x = qnp.array(0.1, requires_grad=False)
        U = qnp.array([[1.0, 0.0], [0.0, -1.0]], requires_grad=True)

        tape = qp.workflow.construct_tape(circuit)(x, U)
        assert tape.trainable_params == [1, 2]
