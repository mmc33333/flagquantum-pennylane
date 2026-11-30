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
"""Contains tests for `construct_execution_config`."""


from dataclasses import replace


import pennylane as qp
from pennylane.devices import ExecutionConfig, MCMConfig
from pennylane.workflow import construct_execution_config


def dummycircuit():
    """Dummy function."""
    qp.X(0)
    return qp.expval(qp.Z(0))


def test_resolved_construction_lightning_qubit(interface):
    """Test that an resolved execution config is created correctly."""
    qn = qp.QNode(dummycircuit, qp.device("lightning.qubit", wires=1), interface=interface)

    config = construct_execution_config(qn, resolve=True)()

    postselect_mode = "fill-shots" if "jax-jit" == interface else None
    mcm_config = MCMConfig("deferred", postselect_mode)
    expected_config = ExecutionConfig(
        grad_on_execution=True,
        use_device_gradient=True,
        use_device_jacobian_product=False,
        gradient_method="adjoint",
        gradient_keyword_arguments={},
        interface=interface,
        derivative_order=1,
        mcm_config=mcm_config,
        convert_to_numpy=True,
    )

    # ignore comparison of device_options, could change
    assert replace(config, device_options={}) == replace(expected_config, device_options={})
