# Copyright 2018-2021 Xanadu Quantum Technologies Inc.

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
Unit tests for the ``GradientDescentOptimizer``.
"""


import pennylane as qp
from pennylane import numpy as np
from pennylane.optimize import GradientDescentOptimizer


class TestGradientDescentOptimizer:
    """Test the Gradient Descent optimizer"""


    def test_step_and_cost_autograd_sgd_multiple_inputs(self):
        """Test that the correct cost is returned via the step_and_cost method for the
        gradient-descent optimizer"""
        stepsize = 0.1
        sgd_opt = GradientDescentOptimizer(stepsize)

        @qp.qnode(qp.device("flagquantum.qubit", wires=1))
        def quant_fun(*variables):
            qp.RX(variables[0][1], wires=[0])
            qp.RY(variables[1][2], wires=[0])
            qp.RY(variables[2], wires=[0])
            return qp.expval(qp.PauliZ(0))

        inputs = [
            np.array((0.2, 0.3), requires_grad=True),
            np.array([0.4, 0.2, 0.4], requires_grad=False),
            np.array(0.1, requires_grad=True),
        ]

        _, res = sgd_opt.step_and_cost(quant_fun, *inputs)
        expected = quant_fun(*inputs)

        assert np.all(res == expected)


    def test_step_and_cost_autograd_sgd_single_multid_input(self):
        """Test that the correct cost is returned via the step_and_cost method for the
        gradient-descent optimizer"""
        stepsize = 0.1
        sgd_opt = GradientDescentOptimizer(stepsize)
        multid_array = np.array([[0.1, 0.2], [-0.1, -0.4]])

        @qp.qnode(qp.device("flagquantum.qubit", wires=1))
        def quant_fun_mdarr(var):
            qp.RX(var[0, 1], wires=[0])
            qp.RY(var[1, 0], wires=[0])
            qp.RY(var[1, 1], wires=[0])
            return qp.expval(qp.PauliZ(0))

        _, res = sgd_opt.step_and_cost(quant_fun_mdarr, multid_array)
        expected = quant_fun_mdarr(multid_array)

        assert np.all(res == expected)
