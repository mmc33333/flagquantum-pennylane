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
Tests for the QubitUnitary decomposition transforms.
"""


import pytest


import pennylane as qp


class TestTwoQubitUnitaryDecompositionInterfaces:
    """Test the decomposition in the non-autograd interfaces."""


    @pytest.mark.jax
    @pytest.mark.catalyst
    def test_two_qubit_decomposition_2_cnots_qjit(self):
        """Test that two_qubit_decomposition does not raise TracerArrayConversionError
        under qjit. Regression test for #9016."""
        pytest.importorskip("catalyst")
        import jax.numpy as jnp
        from catalyst import grad as catalyst_grad
        from catalyst.utils.exceptions import DifferentiableCompileError

        A = jnp.array([[1, 0], [0, 1]])
        dev = qp.device("lightning.qubit", wires=2)

        @qp.qnode(dev)
        def circuit(angle):
            qp.BlockEncode(A, wires=[0, 1])
            qp.RZ(angle, wires=0)
            return qp.expval(qp.Z(0))

        grad_fn = qp.qjit(catalyst_grad(circuit), capture=False)

        # Before the fix, this raised TracerArrayConversionError inside _decompose_2_cnots
        # because np.lexsort received abstract traced arrays under qjit.
        # After the fix, compiler.active() correctly skips the 2-CNOT path.
        # The DifferentiableCompileError here is a separate catalyst limitation
        # (QubitUnitary is non-differentiable), not the bug being fixed.
        with pytest.raises(DifferentiableCompileError):
            grad_fn(jnp.array(0.5))
