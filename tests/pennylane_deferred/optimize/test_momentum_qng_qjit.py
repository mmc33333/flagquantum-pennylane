# Copyright 2018-2025 Xanadu Quantum Technologies Inc.

# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at

#     http://www.apache.org/licenses/LICENSE-2.0

# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Test Jax-based Catalyst-compatible Momentum-QNG optimizer"""


from functools import partial


import numpy as np
import pytest


import pennylane as qp


def circuit(params):
    """Simple circuit to use for testing."""
    qp.RX(params[0], wires=0)
    qp.RY(params[1], wires=1)
    return qp.expval(qp.Z(wires=0))


class TestOptimize:
    """Test basic optimization integration."""


    @pytest.mark.jax
    @pytest.mark.catalyst
    def test_qjit(self):
        """Test optimizer compatibility with qp.qjit compilation."""
        import jax.numpy as jnp

        pytest.importorskip("catalyst")

        device = qp.device("lightning.qubit", wires=2)
        qnode = qp.QNode(circuit, device=device)

        opt = qp.MomentumQNGOptimizerQJIT()
        params = jnp.array([0.1, 0.2])
        state = opt.init(params)

        new_params1, state1 = opt.step(qnode, params, state)
        new_params2, state2, cost = opt.step_and_cost(qnode, params, state)

        step = qp.qjit(partial(opt.step, qnode), capture=False)
        step_and_cost = qp.qjit(partial(opt.step_and_cost, qnode), capture=False)
        new_params1_qjit, state1_qjit = step(params, state)
        new_params2_qjit, state2_qjit, cost_qjit = step_and_cost(params, state)

        # check params and state have been updated
        assert not np.allclose(params, new_params1)
        assert not np.allclose(state, state1)
        assert not np.allclose(params, new_params2)
        assert not np.allclose(state, state2)

        # check qjitted results match
        assert np.allclose(new_params1, new_params1_qjit)
        assert np.allclose(state1, state1_qjit)
        assert np.allclose(new_params2, new_params2_qjit)
        assert np.allclose(state2, state2_qjit)
        assert np.allclose(cost, cost_qjit)
