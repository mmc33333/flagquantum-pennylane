# Copyright 2026 Xanadu Quantum Technologies Inc.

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
Tests for the capture utilities in ``pennylane.testing``.
"""


import pytest


import pennylane as qp


pytestmark = [pytest.mark.jax, pytest.mark.capture]


jax = pytest.importorskip("jax")


class TestPlxprToTape:
    """Tests for the plxpr_to_tape function."""


    def test_qnode(self):
        """Test a qnode can be transformed into a tape."""
        dev = qp.device("flagquantum.qubit", wires=3)

        @qp.qnode(dev)
        def f(x):
            qp.RX(x, 0)
            qp.CNOT((0, 1))
            qp.QFT(wires=(0, 1, 2))
            return qp.expval(qp.Z(0))

        jaxpr = jax.make_jaxpr(f)(-0.5)
        tape = qp.testing.plxpr_to_tape(jaxpr.jaxpr, jaxpr.consts, 1.2)
        qp.assert_equal(tape[0], qp.RX(1.2, 0))
        qp.assert_equal(tape[1], qp.CNOT((0, 1)))
        qp.assert_equal(tape[2], qp.QFT((0, 1, 2)))
        assert len(tape.operations) == 3

        qp.assert_equal(tape.measurements[0], qp.expval(qp.Z(0)))


class TestExtractAllPrimitives:
    """Tests for the extract_all_primitives function."""


    def test_nested_jaxpr(self):
        """Test that primitives inside a higher-order primitive are collected."""

        @qp.qnode(qp.device("flagquantum.qubit", wires=2))
        def circuit(x):
            qp.RX(x, 0)
            return qp.expval(qp.Z(0))

        jaxpr = jax.make_jaxpr(circuit)(0.5)
        names = {p.name for p in qp.testing.extract_all_primitives(jaxpr.jaxpr)}
        assert {"qnode", "operator", "expval_obs"} <= names
