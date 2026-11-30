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

"""Tests for the Controlled2 class."""


import pytest


import pennylane as qp


from pennylane.decomposition.decomposition_rule import register_resources


from pennylane.ops.op_math.controlled2 import Controlled2, ControlledOp2, _make_controlled_decomp


from pennylane_cpu.support.operator2_utils import CompilableOp, DynOp, NonParametricOp, OneWireDynOp


@pytest.mark.catalyst
def test_make_controlled_decomp_closes_over_compilable_args():
    """Regression test for ``_make_controlled_decomp``: ``static_argnames``/``compilable_argnames``
    must be closed over (via ``functools.partial``) rather than forwarded as keyword arguments
    to ``qp.ctrl(...)``. Catalyst's controlled-callable tracing traces *all* keyword arguments
    passed to the wrapped callable, so forwarding a compilable arg would turn it into a tracer
    and break any decomposition that branches on it with a Python ``if`` (as
    :class:`~.OutMultiplier`'s ``mod``/``output_wires_zeroed`` do)."""

    @register_resources(lambda n, wires: {qp.X: 1} if n else {qp.Y: 1})
    def _some_decomp(n, wires):
        if n:
            qp.X(wires[0])
        else:
            qp.Y(wires[0])

    op = CompilableOp(True, wires=[0])
    rule = _make_controlled_decomp(_some_decomp)

    @qp.qjit(capture=False)
    @qp.qnode(qp.device("lightning.qubit", wires=2))
    def f():
        rule(
            base=op,
            control_wires=[1],
            control_values=[True],
            work_wires=[],
            work_wire_type="zeroed",
        )
        return qp.probs()

    # Would raise a ``TracerBoolConversionError`` if ``n`` were forwarded as a traced kwarg.
    f()

    # ``n=True`` must take the ``qp.X`` branch, not the ``qp.Y`` one.
    assert "PauliX" in f.mlir
    assert "PauliY" not in f.mlir
