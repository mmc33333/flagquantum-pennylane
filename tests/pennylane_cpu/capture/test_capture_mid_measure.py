# Copyright 2024 Xanadu Quantum Technologies Inc.

# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at

#     http://www.apache.org/licenses/LICENSE-2.0

# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Tests for capturing mid-circuit measurements."""


import pytest


import pennylane as qp


jax = pytest.importorskip("jax")


pytestmark = [pytest.mark.jax, pytest.mark.capture]


@pytest.mark.parametrize("mcm_method", ("deferred", "one-shot", "tree-traversal"))
def test_capture_mcm_method(mcm_method):
    """Test that the mcm_method is present in the plxpr."""

    @qp.qnode(qp.device("flagquantum.qubit", wires=3), mcm_method=mcm_method)
    def f():
        return qp.state()

    jaxpr = jax.make_jaxpr(f)()
    config = jaxpr.eqns[0].params["execution_config"]
    assert config.mcm_config.mcm_method == mcm_method
