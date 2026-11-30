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
"""
Unit tests for the :mod:`pennylane.io` module.
"""


from textwrap import dedent


import numpy as np
import pytest


import pennylane as qp


@pytest.mark.external
class TestOpenQasm:
    """Test the qp.to_openqasm and qp.from_qasm3 functions."""


    dev = qp.device("flagquantum.qubit", wires=2)


    def test_basic_example(self):
        """Test basic usage on simple circuit with parameters."""

        @qp.set_shots(100)
        @qp.qnode(self.dev)
        def circuit(theta, phi):
            qp.RX(theta, wires=0)
            qp.CNOT(wires=[0, 1])
            qp.RZ(phi, wires=1)
            return qp.sample()

        qasm = qp.to_openqasm(circuit)(1.2, 0.9)

        expected = dedent("""\
            OPENQASM 2.0;
            include "qelib1.inc";
            qreg q[2];
            creg c[2];
            rx(1.2) q[0];
            cx q[0],q[1];
            rz(0.9) q[1];
            measure q[0] -> c[0];
            measure q[1] -> c[1];
            """)
        assert qasm == expected


    def test_measure_qubits_subset_only(self):
        """Test OpenQASM program includes measurements only over the qubits subset specified in the QNode."""

        @qp.set_shots(100)
        @qp.qnode(self.dev)
        def circuit():
            qp.Hadamard(0)
            qp.CNOT(wires=[0, 1])
            return qp.sample(wires=1)

        qasm = qp.to_openqasm(circuit, measure_all=False)()

        expected = dedent("""\
            OPENQASM 2.0;
            include "qelib1.inc";
            qreg q[2];
            creg c[1];
            h q[0];
            cx q[0],q[1];
            measure q[1] -> c[0];
            """)
        assert qasm == expected


    def test_rotations_with_expval(self):
        """Test OpenQASM program includes gates that make the measured observables diagonal in the computational basis."""

        @qp.set_shots(100)
        @qp.qnode(self.dev)
        def circuit():
            qp.Hadamard(0)
            qp.CNOT(wires=[0, 1])
            return qp.expval(qp.PauliX(0) @ qp.PauliY(1))

        qasm = qp.to_openqasm(circuit, rotations=True)()

        expected = dedent("""\
            OPENQASM 2.0;
            include "qelib1.inc";
            qreg q[2];
            creg c[2];
            h q[0];
            cx q[0],q[1];
            h q[0];
            z q[1];
            s q[1];
            h q[1];
            measure q[0] -> c[0];
            measure q[1] -> c[1];
            """)
        assert qasm == expected


    def test_precision(self):
        """Test OpenQASM program takes into account the desired numerical precision of the circuit's parameters."""

        @qp.set_shots(100)
        @qp.qnode(self.dev)
        def circuit():
            qp.RX(np.pi, wires=0)
            qp.CNOT(wires=[0, 1])
            return qp.expval(qp.PauliZ(0) @ qp.PauliZ(1))

        qasm = qp.to_openqasm(circuit, precision=4)()

        expected = dedent("""\
            OPENQASM 2.0;
            include "qelib1.inc";
            qreg q[2];
            creg c[2];
            rx(3.142) q[0];
            cx q[0],q[1];
            measure q[0] -> c[0];
            measure q[1] -> c[1];
            """)

        assert qasm == expected


    def test_to_openqasm_without_measurements(self):
        """Test unitary circuit without measurements exports to qasm `measure_all=False`
        does not add classical registers."""

        @qp.qnode(self.dev)
        def circuit():
            qp.Hadamard(wires=0)
            qp.CNOT(wires=[0, 1])
            return qp.state()

        qasm = qp.to_openqasm(circuit, measure_all=False)()

        assert "creg" not in qasm


    def test_final_measurements_with_measure_all_false(self):
        """Test circuits with terminal measurements still generate classical registers
        when ``measure_all=False``."""

        @qp.qnode(self.dev)
        def circuit():
            qp.RX(np.pi, wires=0)
            qp.CNOT(wires=[0, 1])
            return qp.expval(qp.PauliZ(0))

        qasm = qp.to_openqasm(circuit, measure_all=False)()
        assert "creg c[1];" in qasm


    def test_mid_circuit_measurements_with_measure_all_false(self):
        """Test circuits with mid-circuit measurements generate a dedicated classical
        register for measurement results when `measure_all=False`."""

        @qp.qnode(self.dev)
        def circuit():
            qp.Hadamard(wires=0)
            m = qp.measure(0)
            qp.cond(m, qp.PauliX)(wires=0)
            return m

        qasm = qp.to_openqasm(circuit, measure_all=False)()

        assert "creg c[" not in qasm
        assert "creg mcms[1];" in qasm


    def test_mid_and_final_measurements_with_measure_all_false(self):
        """Test circuits with both mid-circuit and terminal measurements generate
        separate classical registers for each measurement type when `measure_all=False`."""

        @qp.qnode(self.dev)
        def circuit():
            qp.Hadamard(wires=0)
            m = qp.measure(0)
            qp.cond(m, qp.PauliX)(wires=0)
            return qp.expval(qp.PauliZ(0))

        qasm = qp.to_openqasm(circuit, measure_all=False)()

        assert "creg c[1];" in qasm
        assert "creg mcms[1];" in qasm
