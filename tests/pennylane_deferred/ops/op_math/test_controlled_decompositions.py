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
Tests for the controlled decompositions.
"""


import pytest


import pennylane as qp


class TestMCXDecomposition:
    """Tests the decomposition rules for MCX."""


    @pytest.mark.catalyst
    @pytest.mark.parametrize("num_control_wires, num_work_wires", [(4, 1), (4, 2)])
    @pytest.mark.parametrize("work_wire_type", ["zeroed", "borrowed"])
    def test_mcx_qjit(self, num_control_wires, num_work_wires, work_wire_type):
        """Test that MultiControlledX decomposition is QJIT compatible with JAX-traced wires."""
        jax = pytest.importorskip("jax")
        from catalyst.device.decomposition import catalyst_decompose

        jnp = jax.numpy

        gate_set = {
            "X",
            "CNOT",
            "Toffoli",
            "TemporaryAND",
            "Adjoint(TemporaryAND)",
            "Cond",
            "HybridAdjoint",
            "ForLoop",
            "S",
            "T",
            "Adjoint(S)",
            "Adjoint(T)",
            "RZ",
            "Hadamard",
            "GlobalPhase",
        }

        wires = jnp.arange(num_control_wires + 1)
        work_wires = jnp.arange(num_control_wires + 1, num_control_wires + 1 + num_work_wires)
        cvals = (0, 1, 0, 1, 1, 0, 0, 1, 0, 0, 0, 1, 1, 0)[:num_control_wires]

        @qp.qjit(capture=False, static_argnums=2)
        @catalyst_decompose(capabilities=None, target_gates=gate_set)
        @qp.qnode(qp.device("lightning.qubit"))
        def circuit(wires, work_wires, cvals):
            qp.MultiControlledX(
                wires,
                work_wires=work_wires,
                control_values=cvals,
                work_wire_type=work_wire_type,
            )
            return qp.probs(wires=wires)

        result = circuit(wires, work_wires, cvals)
        assert result is not None
