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
Unit tests for the metric tensor transform.
"""


import pytest


import pennylane as qp
from pennylane import numpy as np


def autodiff_metric_tensor(ansatz, num_wires):
    """Compute the metric tensor by full state vector
    differentiation via autograd."""
    dev = qp.device("flagquantum.qubit", wires=num_wires)

    @qp.qnode(dev)
    def qnode(*params):
        ansatz(*params, wires=dev.wires)
        return qp.state()

    def mt(*params):
        state = qnode(*params)

        def rqnode(*params):
            return np.real(qnode(*params))

        def iqnode(*params):
            return np.imag(qnode(*params))

        rjac = qp.jacobian(rqnode)(*params)
        ijac = qp.jacobian(iqnode)(*params)

        if isinstance(rjac, tuple):
            out = []
            for rc, ic in zip(rjac, ijac):
                c = rc + 1j * ic
                psidpsi = np.tensordot(np.conj(state), c, axes=([0], [0]))
                out.append(
                    np.real(
                        np.tensordot(np.conj(c), c, axes=([0], [0]))
                        - np.tensordot(np.conj(psidpsi), psidpsi, axes=0)
                    )
                )
            return tuple(out)

        jac = rjac + 1j * ijac
        psidpsi = np.tensordot(np.conj(state), jac, axes=([0], [0]))
        return np.real(
            np.tensordot(np.conj(jac), jac, axes=([0], [0]))
            - np.tensordot(np.conj(psidpsi), psidpsi, axes=0)
        )

    return mt


class TestFullMetricTensor:
    num_wires = 3


    @pytest.mark.catalyst
    def test_catalyst_compatibility(self):
        """Test that the metric tensor can be executed with catalyst."""

        pytest.importorskip("catalyst")
        jax = pytest.importorskip("jax")

        def ansatz(params, wires=None):  # pylint: disable=unused-argument
            qp.RX(params[0], 0)
            qp.RX(params[1], 1)
            qp.CNOT((0, 1))
            qp.RX(params[2], 0)
            qp.RY(params[3], 1)

        @qp.qnode(qp.device("lightning.qubit", wires=4))
        def circuit(params):
            ansatz(params)
            return qp.expval(qp.Z(0)), qp.expval(qp.Z(1))

        x = jax.numpy.array([1.0, 2.0, 3.0, 4.0])

        qjit_res = qp.qjit(qp.metric_tensor(circuit), capture=False)(x)

        cost_autograd = autodiff_metric_tensor(ansatz, num_wires=3)(qp.numpy.array(x))

        assert qp.math.allclose(qjit_res, cost_autograd)
