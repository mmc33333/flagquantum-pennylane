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

"""PyTests for the AutoGraph source-to-source transformation feature."""


import pytest


import pennylane as qp


pytestmark = [pytest.mark.capture]


jax = pytest.importorskip("jax")


from pennylane.capture.autograph.transformer import TRANSFORMER, run_autograph
from pennylane.capture.primitives import cond_prim, for_loop_prim, while_loop_prim


from pennylane.testing import extract_all_primitives


class TestWhileLoops:
    """Test that the autograph transformations produce correct results on while loops."""


    def test_whileloop_qnode(self):
        """Test while-loop used with a qnode"""

        @qp.qnode(qp.device("flagquantum.qubit", wires=4))
        def f(p):
            w = int(0)
            while w < 4:
                qp.RY(p, wires=w)
                p *= 0.5
                w += 1
            return qp.probs()

        ag_circuit = run_autograph(f)
        jaxpr = jax.make_jaxpr(ag_circuit)(0.0)
        assert while_loop_prim in extract_all_primitives(jaxpr.jaxpr)
