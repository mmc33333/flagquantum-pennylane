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
Unit tests for the ``RotosolveOptimizer``.
"""


import pytest
from scipy.optimize import shgo


import pennylane as qp
from pennylane import numpy as np
from pennylane.optimize import RotosolveOptimizer
from pennylane.optimize.qng import _flatten_np, _unflatten_np


def custom_optimizer(fun, **kwargs):
    r"""Wrapper for ``scipy.optimize.shgo`` that does not return y_min."""
    opt_res = shgo(fun, **kwargs)
    return opt_res.x[0], None


substep_optimizers = ["brute", "shgo", custom_optimizer]
all_substep_kwargs = [
    {"Ns": 93, "num_steps": 3},
    {"bounds": ((-1.0, 1.0),), "n": 512},
    {"bounds": ((-1.1, 1.4),)},
]


num_wires = 3
dev = qp.device("flagquantum.qubit", wires=num_wires)


@qp.qnode(dev)
def scalar_qnode(x):
    for w in dev.wires:
        qp.RX(x, wires=w)
    return qp.expval(qp.PauliZ(0) @ qp.PauliZ(1) @ qp.PauliZ(2))


@qp.qnode(dev)
def array_qnode(x, y, z):
    for _x, w in zip(x, dev.wires):
        qp.RX(_x, wires=w)

    for i in range(num_wires):
        qp.CRY(y, wires=[i, (i + 1) % num_wires])

    qp.RZ(z[0], wires=0)
    qp.RZ(z[1], wires=1)
    qp.RZ(z[1], wires=2)  # z[1] is used twice on purpose

    return qp.expval(qp.PauliZ(0) @ qp.PauliZ(1) @ qp.PauliZ(2))


@qp.qnode(dev)
def _postprocessing_qnode(x, y, z):
    for w in dev.wires:
        qp.RX(x, wires=w)
    for w in dev.wires:
        qp.RY(y, wires=w)
    for w in dev.wires:
        qp.RZ(z, wires=w)
    return [qp.expval(qp.PauliZ(w)) for w in dev.wires]


def postprocessing_qnode(x, y, z):
    return np.sum(_postprocessing_qnode(x, y, z))


qnodes = [scalar_qnode, array_qnode, postprocessing_qnode]
qnode_params = [
    (0.2,),
    (np.array([0.1, -0.3, 2.9]), 1.3, [0.2, 0.1]),
    (1.2, -2.3, -0.2),
]
qnode_nums_frequency = [
    {"x": {(): num_wires}},
    {"x": {(0,): 1, (1,): 1, (2,): 1}, "y": {(): 2 * num_wires}, "z": {(0,): 1, (1,): 2}},
    None,
]
qnode_spectra = [
    None,
    None,
    {
        "x": {(): list(range(num_wires + 1))},
        "y": {(): list(range(num_wires + 1))},
        "z": {(): list(range(num_wires + 1))},
    },
]


@pytest.mark.parametrize(
    "qnode, param, nums_frequency, spectra",
    list(zip(qnodes, qnode_params, qnode_nums_frequency, qnode_spectra)),
)
@pytest.mark.parametrize(
    "substep_optimizer, substep_kwargs",
    list(zip(substep_optimizers, all_substep_kwargs)),
)
class TestWithQNodes:
    def test_single_step(
        self, qnode, param, nums_frequency, spectra, substep_optimizer, substep_kwargs
    ):
        """Test executing a single step of the RotosolveOptimizer on a QNode."""
        param = tuple(np.array(p, requires_grad=True) for p in param)
        opt = RotosolveOptimizer(substep_optimizer, substep_kwargs)

        repack_param = len(param) == 1
        new_param_step = opt.step(
            qnode,
            *param,
            nums_frequency=nums_frequency,
            spectra=spectra,
        )
        if repack_param:
            new_param_step = (new_param_step,)

        assert (np.isscalar(new_param_step) and np.isscalar(param)) or len(new_param_step) == len(
            param
        )
        new_param_step_and_cost, old_cost = opt.step_and_cost(
            qnode,
            *param,
            nums_frequency=nums_frequency,
            spectra=spectra,
        )
        if repack_param:
            new_param_step_and_cost = (new_param_step_and_cost,)

        assert np.allclose(
            np.fromiter(_flatten_np(new_param_step_and_cost), dtype=float),
            np.fromiter(_flatten_np(new_param_step), dtype=float),
        )
        assert np.isclose(qnode(*param), old_cost)


    def test_multiple_steps(
        self, qnode, param, nums_frequency, spectra, substep_optimizer, substep_kwargs
    ):
        """Test executing multiple steps of the RotosolveOptimizer on a QNode."""
        param = tuple(np.array(p, requires_grad=True) for p in param)
        # For the following 1D substep_optimizer, the bounds need to be expanded for these QNodes
        if substep_optimizer in ["shgo", custom_optimizer]:
            substep_kwargs["bounds"] = ((-2.0, 2.0),)
        opt = RotosolveOptimizer(substep_optimizer, substep_kwargs)

        repack_param = len(param) == 1
        initial_cost = qnode(*param)

        for _ in range(3):
            param = opt.step(
                qnode,
                *param,
                nums_frequency=nums_frequency,
                spectra=spectra,
            )
            # The following accounts for the unpacking functionality for length-1 param
            if repack_param:
                param = (param,)

        assert qnode(*param) < initial_cost
