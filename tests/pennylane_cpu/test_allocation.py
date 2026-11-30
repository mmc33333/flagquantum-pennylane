# Copyright 2025 Xanadu Quantum Technologies Inc.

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
Tests for the allocation module.
"""


import pytest


import pennylane as qp
from pennylane import allocate, deallocate


@pytest.mark.jax
@pytest.mark.capture
class TestCaptureIntegration:



    def test_no_dynamic_allocation_size(self):
        """Test that allocation size must be static with capture."""

        @qp.qnode(qp.device("flagquantum.qubit", wires=2))
        def c(n: int):
            allocate(n)

        with pytest.raises(
            NotImplementedError,
            match="Number of allocated wires must be static when capture is enabled.",
        ):
            c(1)


@pytest.mark.integration
class TestDeviceIntegration:

    @pytest.mark.parametrize("device_wires", (None, (0, 1, 2)))
    def test_reuse_without_mcms(self, device_wires, seed):
        """Test that a dynamic allocations that do not require mcms can be executed."""

        @qp.qnode(qp.device("flagquantum.qubit", wires=device_wires, seed=seed))
        def c():
            with allocate(1, restored=True) as wires:
                qp.H(wires)
                qp.CNOT((wires[0], 0))
                qp.H(wires)

            with allocate(1) as wires:
                qp.H(wires)
                qp.CNOT((wires[0], 1))
            return qp.expval(qp.Z(0)), qp.expval(qp.Z(1))

        res1, res2 = c()
        assert qp.math.allclose(res1, 0)
        assert qp.math.allclose(res2, 0)


    @pytest.mark.parametrize("device_wires", (None, (0, 1, 2, 3)))
    @pytest.mark.parametrize("mcm_method", ("tree-traversal", "deferred", "one-shot"))
    def test_reuse_with_mcms(self, device_wires, mcm_method, seed):
        """Test that a simple dynamic allocation can be executed."""

        @qp.set_shots(5000 if mcm_method == "one-shot" else None)
        @qp.qnode(qp.device("flagquantum.qubit", wires=device_wires, seed=seed), mcm_method=mcm_method)
        def c():
            with allocate(1, restored=False) as wires:
                qp.H(wires)
                qp.CNOT((wires[0], 0))
                qp.H(wires)

            with allocate(1) as wires:
                qp.H(wires)
                qp.CNOT((wires[0], 1))
            return qp.expval(qp.Z(0)), qp.expval(qp.Z(1))

        res1, res2 = c()
        atol = 0.05 if mcm_method == "one-shot" else 1e-6
        assert qp.math.allclose(res1, 0, atol=atol)
        assert qp.math.allclose(res2, 0, atol=atol)
