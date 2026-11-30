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
"""Unit tests for the QNode"""

from pennylane_cpu.backend import fq_qubit


import pennylane as qp


from pennylane.core.qscript import QuantumScript, QuantumScriptBatch


from pennylane.typing import PostprocessingFn


class TestCompilePipelineIntegration:


    def test_scaling_shots_transform(self):
        """Test a transform that scales the number of shots used in an execution."""

        # note that this won't work with the old device interface :(
        dev = fq_qubit()

        def num_of_shots_from_sample(results):
            return len(results[0])

        @qp.transform
        def use_n_shots(tape: QuantumScript, n) -> tuple[QuantumScriptBatch, PostprocessingFn]:
            return (
                qp.tape.QuantumScript(tape.operations, tape.measurements, shots=n),
            ), num_of_shots_from_sample

        @use_n_shots(n=100)
        @qp.qnode(dev, interface=None, diff_method=None)
        def circuit():
            return qp.sample(wires=0)

        assert circuit() == 100
