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

"""PyTests for the AutoGraph source-to-source transformation feature for
converting if/else statements to qp.cond."""


import pytest


import pennylane as qp
from pennylane import cond, measure


pytestmark = pytest.mark.capture


jax = pytest.importorskip("jax")


from pennylane.capture.autograph.transformer import TRANSFORMER, run_autograph
from pennylane.capture.primitives import cond_prim


from pennylane.testing import extract_all_primitives


class TestConditionals:
    """Test that the autograph transformations produce correct results on conditionals."""


    def test_qubit_manipulation_cond(self):
        """Test conditional with quantum operation."""

        @qp.qnode(qp.device("flagquantum.qubit", wires=2))
        def circuit(x):
            if x > 4:
                qp.PauliX(wires=0)

            m = measure(wires=0)

            return qp.expval(m)

        ag_circuit = run_autograph(circuit)
        jaxpr = jax.make_jaxpr(ag_circuit)(0)
        assert cond_prim in extract_all_primitives(jaxpr)


    def test_multiple_return_different_measurements(self):
        """Test that different measurements be used in the return in different branches, as
        they are all represented by the AbstractMeasurement class."""

        @qp.qnode(qp.device("flagquantum.qubit", wires=1))
        def f(switch: bool):
            if switch:
                return qp.expval(qp.PauliY(0))

            return qp.expval(qp.PauliZ(0))

        ag_circuit = run_autograph(f)
        jaxpr = jax.make_jaxpr(ag_circuit)(0)
        assert cond_prim in extract_all_primitives(jaxpr.jaxpr)
