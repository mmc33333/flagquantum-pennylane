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
Unit tests for the :mod:`pennylane` optimizers.
"""


import pytest


import pennylane as qp
from pennylane import numpy as np
from pennylane.optimize import (
    AdagradOptimizer,
    AdamOptimizer,
    GradientDescentOptimizer,
    MomentumOptimizer,
    NesterovMomentumOptimizer,
    RMSPropOptimizer,
)


@pytest.fixture
def opt(opt_name):
    stepsize, gamma, delta = 0.1, 0.5, 0.8

    map = {
        "gd": GradientDescentOptimizer(stepsize),
        "nest": NesterovMomentumOptimizer(stepsize, momentum=gamma),
        "moment": MomentumOptimizer(stepsize, momentum=gamma),
        "ada": AdagradOptimizer(stepsize),
        "rms": RMSPropOptimizer(stepsize, decay=gamma),
        "adam": AdamOptimizer(stepsize, beta1=gamma, beta2=delta),
    }

    return map[opt_name]


@pytest.mark.parametrize("opt_name", ["gd", "moment", "nest", "ada", "rms", "adam"])
class TestOverOpts:
    """Tests keywords, multiple arguments, and non-training arguments in relevant optimizers"""


    def test_one_trainable_one_non_trainable(self, opt):
        """Tests that a cost function that takes one trainable and one
        non-trainable parameter executes well."""
        dev = qp.device("flagquantum.qubit", wires=2)

        @qp.qnode(dev)
        def circuit(x):
            qp.RX(x, wires=0)
            return qp.expval(qp.PauliZ(0) @ qp.PauliZ(1))

        def cost(x, target):
            return (circuit(x) - target) ** 2

        ev = np.tensor(0.7781, requires_grad=False)
        x = np.tensor(0.0, requires_grad=True)

        original_ev = ev

        (x, ev), cost = opt.step_and_cost(cost, x, ev)

        # check that the argument to RX doesn't change, as the X rotation doesn't influence <Z>
        assert x == 0
        assert ev == original_ev


    def test_one_non_trainable_one_trainable(self, opt):
        """Tests that a cost function that takes one non-trainable and one
        trainable parameter executes well."""
        dev = qp.device("flagquantum.qubit", wires=2)

        @qp.qnode(dev)
        def circuit(x):
            qp.RX(x, wires=0)
            return qp.expval(qp.PauliZ(0) @ qp.PauliZ(1))

        def cost(target, x):  # Note: the order of the arguments has been swapped
            return (circuit(x) - target) ** 2

        ev = np.tensor(0.7781, requires_grad=False)
        x = np.tensor(0.0, requires_grad=True)

        original_ev = ev

        (ev, x), cost = opt.step_and_cost(cost, ev, x)
        # check that the argument to RX doesn't change, as the X rotation doesn't influence <Z>
        assert x == 0
        assert ev == original_ev


    def test_two_trainable_args(self, opt):
        """Tests that a cost function that takes at least two trainable
        arguments executes well."""
        dev = qp.device("flagquantum.qubit", wires=2)

        @qp.qnode(dev)
        def circuit(x, y):
            qp.RX(x, wires=0)
            qp.RX(y, wires=0)
            return qp.expval(qp.PauliZ(0) @ qp.PauliZ(1))

        def cost(x, y, target):
            return (circuit(x, y) - target) ** 2

        ev = np.tensor(0.7781, requires_grad=False)
        x = np.tensor(0.0, requires_grad=True)
        y = np.tensor(0.0, requires_grad=True)

        original_ev = ev

        (x, y, ev), cost = opt.step_and_cost(cost, x, y, ev)

        # check that the argument to RX doesn't change, as the X rotation doesn't influence <Z>
        assert x == 0
        assert ev == original_ev
