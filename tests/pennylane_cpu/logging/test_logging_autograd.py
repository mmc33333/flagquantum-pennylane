# Copyright 2018-2023 Xanadu Quantum Technologies Inc.

# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at

#     http://www.apache.org/licenses/LICENSE-2.0

# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Unit tests for the the logging module"""


import logging


import pytest


import pennylane as qp


_grad_log_map = {
    "adjoint": "diff_method=adjoint, interface=autograd, grad_on_execution=best, gradient_kwargs={}",
    "backprop": "diff_method=backprop, interface=autograd, grad_on_execution=best, gradient_kwargs={}",
    "parameter-shift": "diff_method=<transform: param_shift>",
}


@pytest.mark.logging
class TestLogging:
    """Tests for logging integration"""


    def test_qd_qnode_creation(self, caplog):
        "Test logging of QNode creation"

        dev = qp.device("flagquantum.qubit", wires=2)

        # Single log entry, QNode creation
        with caplog.at_level(logging.DEBUG):

            @qp.qnode(dev, diff_method=None)
            def circuit():
                qp.PauliX(wires=0)
                return qp.expval(qp.PauliZ(0)), qp.var(qp.PauliZ(0))

        assert len(caplog.records) == 1
        assert "Creating QNode" in caplog.text


    def test_dq_qnode_execution(self, caplog):
        "Test logging of QNode forward pass"

        dev = qp.device("flagquantum.qubit", wires=2)

        with caplog.at_level(logging.DEBUG):
            params = qp.numpy.array(0.1234)

            @qp.qnode(dev, diff_method=None)
            def circuit(params):
                qp.RX(params, wires=0)
                return qp.expval(qp.PauliZ(0))

            circuit(params)
        assert any(r.name == "pennylane.workflow.execution" and "flagquantum.qubit" in r.getMessage()
                   for r in caplog.records)
        assert any(r.name == "pennylane.workflow.qnode" and "Creating QNode" in r.getMessage()
                   for r in caplog.records)


    @pytest.mark.parametrize(
        "diff_method", ["parameter-shift", "backprop", "adjoint"]
    )
    def test_dq_qnode_execution_grad(self, caplog, diff_method):
        "Test logging of QNode with parametrized gradients"

        dev = qp.device("flagquantum.qubit", wires=2)
        params = qp.numpy.array(0.1234)

        # Single log entry, QNode creation
        with caplog.at_level(logging.DEBUG):

            @qp.qnode(dev, diff_method=diff_method)
            def circuit(params):
                qp.RX(params, wires=0)
                return qp.expval(qp.PauliZ(0))

            qp.grad(circuit)(params)

        assert any(r.name == "pennylane.workflow.qnode" and "flagquantum.qubit" in r.getMessage()
                   and f"diff_method={diff_method}" in r.getMessage() for r in caplog.records)
        assert any(r.name == "pennylane.workflow.execution" for r in caplog.records)
