# Copyright 2023 Xanadu Quantum Technologies Inc.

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


import numpy as np
import pytest


import pennylane as qp
from pennylane.exceptions import AutoGraphError


pytestmark = [pytest.mark.jax, pytest.mark.capture]


jax = pytest.importorskip("jax")


from jax import numpy as jnp


from pennylane.capture.autograph.transformer import TRANSFORMER, run_autograph
from pennylane.capture.primitives import cond_prim, for_loop_prim
from pennylane.testing import extract_all_primitives


class TestForLoops:  # pylint: disable=too-many-public-methods
    """Test that the autograph transformations produce correct results on for loops."""


    def test_for_in_array(self):
        """Test for loop over JAX array."""

        @qp.qnode(qp.device("flagquantum.qubit", wires=1))
        def f(params):
            for x in params:
                qp.RY(x, wires=0)
            return qp.expval(qp.PauliZ(0))

        ag_circuit = run_autograph(f)
        jaxpr = jax.make_jaxpr(ag_circuit)(jnp.array([1.0, 2.0, 3.0]))
        qfunc_jaxpr = jaxpr.eqns[0].params["qfunc_jaxpr"]
        assert qfunc_jaxpr.eqns[0].primitive.name == "for_loop"


    def test_for_in_array_unpack(self):
        """Test for loop over a 2D JAX array unpacking the inner dimension."""

        @qp.qnode(qp.device("flagquantum.qubit", wires=1))
        def f(params):
            for x1, x2 in params:
                qp.RY(x1, wires=0)
                qp.RY(x2, wires=0)
            return qp.expval(qp.PauliZ(0))

        ag_circuit = run_autograph(f)
        jaxpr = jax.make_jaxpr(ag_circuit)(jnp.array([[0.0, 0.0], [0.0, 0.0]]))
        qfunc_jaxpr = jaxpr.eqns[0].params["qfunc_jaxpr"]
        assert qfunc_jaxpr.eqns[0].primitive.name == "for_loop"


    def test_for_in_numeric_list(self):
        """Test for loop over a Python list that is convertible to an array."""

        @qp.qnode(qp.device("flagquantum.qubit", wires=1))
        def f():
            params = [0.0, 1 / 4 * jnp.pi, 2 / 4 * jnp.pi]
            for x in params:
                qp.RY(x, wires=0)
            return qp.expval(qp.PauliZ(0))

        ag_circuit = run_autograph(f)
        jaxpr = jax.make_jaxpr(ag_circuit)()
        qfunc_jaxpr = jaxpr.eqns[0].params["qfunc_jaxpr"]
        assert qfunc_jaxpr.eqns[0].primitive.name == "for_loop"


    def test_for_in_numeric_list_of_list(self):
        """Test for loop over a nested Python list that is convertible to an array."""

        @qp.qnode(qp.device("flagquantum.qubit", wires=1))
        def f():
            params = [[0.0, 1 / 4 * jnp.pi], [2 / 4 * jnp.pi, jnp.pi]]
            for xx in params:
                for x in xx:
                    qp.RY(x, wires=0)
            return qp.expval(qp.PauliZ(0))

        ag_circuit = run_autograph(f)
        jaxpr = jax.make_jaxpr(ag_circuit)()
        qfunc_jaxpr = jaxpr.eqns[0].params["qfunc_jaxpr"]
        assert qfunc_jaxpr.eqns[0].primitive.name == "for_loop"
        inner_jaxpr = qfunc_jaxpr.eqns[0].params["jaxpr_body_fn"]
        assert inner_jaxpr.eqns[-1].primitive.name == "for_loop"


    def test_for_in_object_list(self):
        """Test for loop over a Python list that is *not* convertible to an array.
        The behaviour should fall back to standard Python."""

        @qp.qnode(qp.device("flagquantum.qubit", wires=1))
        def f():
            params = ["0", "1", "2"]
            for x in params:
                qp.RY(int(x) / 4 * jnp.pi, wires=0)
            return qp.expval(qp.PauliZ(0))

        ag_circuit = run_autograph(f)
        jaxpr = jax.make_jaxpr(ag_circuit)()
        qfunc_jaxpr = jaxpr.eqns[0].params["qfunc_jaxpr"]
        assert for_loop_prim not in extract_all_primitives(qfunc_jaxpr)
        tape = qp.testing.plxpr_to_tape(jaxpr.jaxpr, jaxpr.consts)
        assert [op.name for op in tape.operations] == ["RY", "RY", "RY"]
        assert np.allclose([op.data[0] for op in tape.operations], [0, jnp.pi / 4, jnp.pi / 2])


    def test_for_in_static_range(self):
        """Test for loop over a Python range with static bounds."""

        @qp.qnode(qp.device("flagquantum.qubit", wires=3))
        def f():
            for i in range(3):
                qp.Hadamard(i)
            return qp.probs()

        ag_circuit = run_autograph(f)
        jaxpr = jax.make_jaxpr(ag_circuit)()
        qfunc_jaxpr = jaxpr.eqns[0].params["qfunc_jaxpr"]
        assert qfunc_jaxpr.eqns[0].primitive.name == "for_loop"


    def test_for_in_static_range_indexing_array(self):
        """Test for loop over a Python range with static bounds that is used to index an array."""

        @qp.qnode(qp.device("flagquantum.qubit", wires=1))
        def f():
            params = jnp.array([0.0, 1 / 4 * jnp.pi, 2 / 4 * jnp.pi])
            for i in range(3):
                qp.RY(params[i], wires=0)
            return qp.expval(qp.PauliZ(0))

        ag_circuit = run_autograph(f)
        jaxpr = jax.make_jaxpr(ag_circuit)()
        qfunc_jaxpr = jaxpr.eqns[0].params["qfunc_jaxpr"]
        assert qfunc_jaxpr.eqns[0].primitive.name == "for_loop"


    def test_for_in_dynamic_range(self):
        """Test for loop over a Python range with dynamic bounds."""

        @qp.qnode(qp.device("flagquantum.qubit", wires=3))
        def f(n: int):
            for i in range(n):
                qp.Hadamard(i)
            return qp.probs()

        ag_circuit = run_autograph(f)
        jaxpr = jax.make_jaxpr(ag_circuit)(0)
        qfunc_jaxpr = jaxpr.eqns[0].params["qfunc_jaxpr"]
        assert qfunc_jaxpr.eqns[0].primitive.name == "for_loop"


    def test_for_in_dynamic_range_indexing_array(self):
        """Test for loop over a Python range with dynamic bounds that is used to index an array."""

        @qp.qnode(qp.device("flagquantum.qubit", wires=1))
        def f(n: int):
            params = jnp.array([0.0, 1 / 4 * jnp.pi, 2 / 4 * jnp.pi])
            for i in range(n):
                qp.RY(params[i], wires=0)
            return qp.expval(qp.PauliZ(0))

        ag_circuit = run_autograph(f)
        jaxpr = jax.make_jaxpr(ag_circuit)(0)
        qfunc_jaxpr = jaxpr.eqns[0].params["qfunc_jaxpr"]
        assert qfunc_jaxpr.eqns[0].primitive.name == "for_loop"


    def test_for_in_enumerate_array(self):
        """Test for loop over a Python enumeration on an array."""

        @qp.qnode(qp.device("flagquantum.qubit", wires=3))
        def f(params):
            for i, x in enumerate(params):
                qp.RY(x, wires=i)
            return [qp.expval(qp.PauliZ(i)) for i in range(3)]

        ag_circuit = run_autograph(f)
        jaxpr = jax.make_jaxpr(ag_circuit)(jnp.array([0.0, 0.0, 0.0]))
        qfunc_jaxpr = jaxpr.eqns[0].params["qfunc_jaxpr"]
        assert qfunc_jaxpr.eqns[0].primitive.name == "for_loop"


    def test_for_in_enumerate_array_no_unpack(self):
        """Test for loop over a Python enumeration with delayed unpacking."""

        @qp.qnode(qp.device("flagquantum.qubit", wires=3))
        def f(params):
            for v in enumerate(params):
                qp.RY(v[1], wires=v[0])
            return [qp.expval(qp.PauliZ(i)) for i in range(3)]

        ag_circuit = run_autograph(f)
        jaxpr = jax.make_jaxpr(ag_circuit)(jnp.array([0.0, 0.0, 0.0]))
        qfunc_jaxpr = jaxpr.eqns[0].params["qfunc_jaxpr"]
        assert qfunc_jaxpr.eqns[0].primitive.name == "for_loop"


    def test_for_in_enumerate_nested_unpack(self):
        """Test for loop over a Python enumeration with nested unpacking."""

        @qp.qnode(qp.device("flagquantum.qubit", wires=3))
        def f(params):
            for i, (x1, x2) in enumerate(params):
                qp.RY(x1, wires=i)
                qp.RY(x2, wires=i)
            return [qp.expval(qp.PauliZ(i)) for i in range(3)]

        ag_circuit = run_autograph(f)
        jaxpr = jax.make_jaxpr(ag_circuit)(jnp.array([[0.0, 0.0], [0.0, 0.0], [0.0, 0.0]]))
        qfunc_jaxpr = jaxpr.eqns[0].params["qfunc_jaxpr"]
        assert qfunc_jaxpr.eqns[0].primitive.name == "for_loop"


    def test_for_in_enumerate_start(self):
        """Test for loop over a Python enumeration with offset indices."""

        @qp.qnode(qp.device("flagquantum.qubit", wires=5))
        def f(params):
            for i, x in enumerate(params, start=2):
                qp.RY(x, wires=i)
            return [qp.expval(qp.PauliZ(i)) for i in range(5)]

        ag_circuit = run_autograph(f)
        jaxpr = jax.make_jaxpr(ag_circuit)(jnp.array([0.0, 0.0, 0.0]))
        qfunc_jaxpr = jaxpr.eqns[0].params["qfunc_jaxpr"]
        assert qfunc_jaxpr.eqns[0].primitive.name == "for_loop"


    def test_for_in_enumerate_numeric_list(self):
        """Test for loop over a Python enumeration on a list that is convertible to an array."""

        @qp.qnode(qp.device("flagquantum.qubit", wires=3))
        def f():
            params = [0.0, 1 / 4 * jnp.pi, 2 / 4 * jnp.pi]
            for i, x in enumerate(params):
                qp.RY(x, wires=i)
            return [qp.expval(qp.PauliZ(i)) for i in range(3)]

        ag_circuit = run_autograph(f)
        jaxpr = jax.make_jaxpr(ag_circuit)()
        qfunc_jaxpr = jaxpr.eqns[0].params["qfunc_jaxpr"]
        assert qfunc_jaxpr.eqns[0].primitive.name == "for_loop"


    def test_for_in_enumerate_object_list(self):
        """Test for loop over a Python enumeration on a list that is *not* convertible to an array.
        The behaviour should fall back to standard Python."""

        @qp.qnode(qp.device("flagquantum.qubit", wires=3))
        def f():
            params = ["0", "1", "2"]
            for i, x in enumerate(params):
                qp.RY(int(x) / 4 * jnp.pi, wires=i)
            return [qp.expval(qp.PauliZ(i)) for i in range(3)]

        ag_circuit = run_autograph(f)
        jaxpr = jax.make_jaxpr(ag_circuit)()
        assert for_loop_prim not in extract_all_primitives(jaxpr.jaxpr)
        tape = qp.testing.plxpr_to_tape(jaxpr.jaxpr, jaxpr.consts)
        assert [op.name for op in tape.operations] == ["RY", "RY", "RY"]
        assert [list(op.wires) for op in tape.operations] == [[0], [1], [2]]
        assert np.allclose([op.data[0] for op in tape.operations], [0, jnp.pi / 4, jnp.pi / 2])


    @pytest.mark.parametrize(
        "wires, expected_names",
        [
            ([2, 0, 1], ["PauliX", "PauliY", "PauliZ"]),
            ([2, 0], ["PauliX", "PauliY"]),
            ([], []),
        ],
    )
    def test_for_in_zip(self, wires, expected_names):
        """Zip loops unroll in order and stop at the shortest iterable."""

        @qp.qnode(qp.device("flagquantum.qubit", wires=3))
        def f():
            ops = [qp.X, qp.Y, qp.Z]
            for op, wire in zip(ops, wires):
                op(wire)
            return qp.probs()

        jaxpr = jax.make_jaxpr(run_autograph(f))()

        assert for_loop_prim not in extract_all_primitives(jaxpr.jaxpr)
        tape = qp.testing.plxpr_to_tape(jaxpr.jaxpr, jaxpr.consts)
        assert [op.name for op in tape.operations] == expected_names
        assert [list(op.wires) for op in tape.operations] == [[wire] for wire in wires]


    def test_for_in_other_iterable_object(self):
        """Test for loop over arbitrary iterable Python objects.
        The behaviour should fall back to standard Python."""

        @qp.qnode(qp.device("flagquantum.qubit", wires=1))
        def f():
            params = {"a": 0.0, "b": 1 / 4 * jnp.pi, "c": 2 / 4 * jnp.pi}
            for _, v in params.items():
                qp.RY(v, wires=0)
            return qp.expval(qp.PauliZ(0))

        ag_circuit = run_autograph(f)
        jaxpr = jax.make_jaxpr(ag_circuit)()
        assert for_loop_prim not in extract_all_primitives(jaxpr.jaxpr)
        tape = qp.testing.plxpr_to_tape(jaxpr.jaxpr, jaxpr.consts)
        assert [op.name for op in tape.operations] == ["RY", "RY", "RY"]
        assert np.allclose([op.data[0] for op in tape.operations], [0, jnp.pi / 4, jnp.pi / 2])


class TestErrors:
    """Test that informative errors are raised where expected"""


    def test_for_in_static_range_indexing_numeric_list(self):
        """Test an informative error is raised when using a for loop with a static range
        to index through an array-compatible Python list. This can be fixed by wrapping the
        list in a jax array, so the error raised here is actionable."""

        @qp.qnode(qp.device("flagquantum.qubit", wires=1))
        def f():
            params = [0.0, 1 / 4 * jnp.pi, 2 / 4 * jnp.pi]
            for i in range(3):
                qp.RY(params[i], wires=0)
            return qp.expval(qp.PauliZ(0))

        with pytest.warns(
            qp.exceptions.CaptureWarning, match="Structured capture of qp.for_loop failed"
        ):
            jax.make_jaxpr(run_autograph(f))()


    def test_for_in_dynamic_range_indexing_numeric_list(self):
        """Test an informative error is raised when using a for loop with a dynamic range
        to index through an array-compatible Python list. This can be fixed by wrapping the
        list in a jax array, so the error raised here is actionable."""

        @qp.qnode(qp.device("flagquantum.qubit", wires=1))
        def f(n: int):
            params = [0.0, 1 / 4 * jnp.pi, 2 / 4 * jnp.pi]
            for i in range(n):
                qp.RY(params[i], wires=0)
            return qp.expval(qp.PauliZ(0))

        with pytest.raises(
            AutoGraphError,
            match="Make sure that loop variables are not used in tracing-incompatible ways",
        ):
            _ = run_autograph(f)(2)


    def test_for_in_dynamic_range_indexing_object_list(self):
        """Test that an error is raised for a for loop over a Python range with dynamic bounds
        that is used to index an array-incompatible Python list. This use-case is never possible,
        even with AutoGraph, because the list can't be wrapped in a jax array."""

        @qp.qnode(qp.device("flagquantum.qubit", wires=1))
        def f(n: int):
            params = ["0", "1", "2"]
            for i in range(n):
                qp.RY(int(params[i]) * jnp.pi, wires=0)
            return qp.expval(qp.PauliZ(0))

        with pytest.raises(
            AutoGraphError,
            match="Make sure that loop variables are not used in tracing-incompatible ways",
        ):
            run_autograph(f)(2)
