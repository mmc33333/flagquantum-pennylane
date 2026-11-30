# Copyright 2022 Xanadu Quantum Technologies Inc.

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
Tests for the classical and quantum fisher information matrix in the module pennylane.gradients
"""


import numpy as np
import pytest


import pennylane as qp
import pennylane.numpy as pnp
from pennylane.gradients.fisher import _compute_cfim, _make_probs, classical_fisher, quantum_fisher


class TestIntegration:
    """Integration test of classical and quantum fisher information matrices"""


    @pytest.mark.parametrize(
        "dev",
        (
            qp.device("flagquantum.qubit"),
            qp.device("flagquantum.qubit", wires=3, mode="density_matrix"),
            qp.device("lightning.qubit", wires=3),
        ),
    )
    def test_quantum_fisher_info(self, dev, seed):
        """Integration test of quantum fisher information matrix CFIM. This is just calling
        ``qp.metric_tensor`` or ``qp.adjoint_metric_tensor`` and multiplying by a factor of 4"""

        n_wires = 2

        rng = pnp.random.default_rng(seed)
        dev_hard = qp.device("flagquantum.qubit", wires=n_wires + 1, seed=rng)

        def qfunc(params):
            qp.RX(params[1], wires=0)
            qp.RX(params[0] / 3, wires=0)
            qp.CNOT(wires=(0, 1))
            return qp.probs(wires=[0, 1])

        params = rng.random(2, requires_grad=True)

        circ_hard = qp.set_shots(qp.QNode(qfunc, dev_hard), shots=1000)
        QFIM_hard = quantum_fisher(circ_hard)(params)
        QFIM1_hard = 4.0 * qp.metric_tensor(circ_hard)(params)

        circ = qp.QNode(qfunc, dev)
        QFIM = quantum_fisher(circ)(params)
        QFIM1 = 4.0 * qp.adjoint_metric_tensor(circ)(params)
        assert np.allclose(QFIM, QFIM1)
        assert np.allclose(QFIM_hard, QFIM1_hard, atol=1e-1)
