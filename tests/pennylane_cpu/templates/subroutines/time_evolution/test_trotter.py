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
"""
Tests for the TrotterProduct template and helper functions.
"""


from functools import partial, reduce


import pytest


import pennylane as qp
from pennylane import numpy as qnp
from pennylane.math import allclose, get_interface
from pennylane.templates.subroutines.time_evolution.trotter import (
    TrotterizedQfunc,
    _recursive_expression,
    _recursive_qfunc,
    _scalar,
)


p_4 = (4 - 4 ** (1 / 3)) ** -1


p4_comp = 1 - (4 * p_4)


@qp.QueuingManager.stop_recording()
def _generate_simple_decomp(coeffs, ops, time, order, n):
    """Given coeffs, ops and a time argument in a given framework, generate the
    Trotter product for order and number of trotter steps."""
    decomp = []
    if order == 1:
        decomp.extend(qp.evolve(op, -coeff * (time / n)) for coeff, op in zip(coeffs, ops))

    coeffs_ops = zip(coeffs, ops)

    if get_interface(coeffs) == "torch":
        import torch

        coeffs_ops_reversed = zip(torch.flip(coeffs, dims=(0,)), ops[::-1])
    else:
        coeffs_ops_reversed = zip(coeffs[::-1], ops[::-1])

    if order == 2:
        decomp.extend(qp.evolve(op, -coeff * (time / n) / 2) for coeff, op in coeffs_ops)
        decomp.extend(qp.evolve(op, -coeff * (time / n) / 2) for coeff, op in coeffs_ops_reversed)

    if order == 4:
        s_2 = []
        s_2_p = []

        for coeff, op in coeffs_ops:
            s_2.append(qp.evolve(op, -(p_4 * coeff) * (time / n) / 2))
            s_2_p.append(qp.evolve(op, -((1 - (4 * p_4)) * coeff) * (time / n) / 2))

        for coeff, op in coeffs_ops_reversed:
            s_2.append(qp.evolve(op, -(p_4 * coeff) * (time / n) / 2))
            s_2_p.append(qp.evolve(op, -((1 - (4 * p_4)) * coeff) * (time / n) / 2))

        decomp = (s_2 * 2) + s_2_p + (s_2 * 2)

    return decomp * n


class TestIntegration:
    """Test that the TrotterProduct can be executed and differentiated
    through all interfaces."""


    @pytest.mark.torch
    @pytest.mark.parametrize("order, n", ((1, 1), (1, 2), (2, 1), (4, 1)))
    def test_torch_gradient(self, order, n):
        """Test that the gradient is computed correctly using torch"""
        import torch

        time = torch.tensor(1.5, dtype=torch.complex64, requires_grad=True)
        coeffs = torch.tensor([1.23, -0.45], dtype=torch.complex64, requires_grad=True)
        time_reference = torch.tensor(1.5, dtype=torch.complex64, requires_grad=True)
        coeffs_reference = torch.tensor([1.23, -0.45], dtype=torch.complex64, requires_grad=True)
        terms = [qp.PauliX(0), qp.PauliZ(0)]

        dev = qp.device("flagquantum.qubit", wires=1)

        @qp.qnode(dev)
        def circ(time, coeffs):
            h = qp.dot(coeffs, terms)
            qp.TrotterProduct(h, time, n=n, order=order)
            return qp.expval(qp.Hadamard(0))

        @qp.qnode(dev)
        def reference_circ(time, coeffs):
            decomp = _generate_simple_decomp(coeffs, terms, time, order, n)

            for op in decomp[::-1]:
                qp.apply(op)

            return qp.expval(qp.Hadamard(0))

        res_circ = circ(time, coeffs)
        res_circ.backward()
        measured_time_grad = time.grad
        measured_coeff_grad = coeffs.grad

        ref_circ = reference_circ(time_reference, coeffs_reference)
        ref_circ.backward()
        reference_time_grad = time_reference.grad
        reference_coeff_grad = coeffs_reference.grad

        assert allclose(measured_time_grad, reference_time_grad)
        assert allclose(measured_coeff_grad, reference_coeff_grad)


class TestTrotterizedQfuncIntegration:
    """Test the TrotterizedQfunc decomposes correctly."""


    @qp.QueuingManager.stop_recording()
    def _generate_simple_decomp_trotterize(self, time, order, reverse, args, wires):
        arg1, arg2 = args

        if order == 1:
            expected_decomp = [
                qp.RX(time * arg1, wires=wires[0]),
                qp.RY(time * arg2, wires=wires[0]),
                qp.MultiRZ(arg1, wires=wires),
                qp.CNOT([wires[0], wires[1]]),
                qp.ControlledPhaseShift(time * arg2, wires=[wires[1], wires[0]]),
                qp.CNOT([wires[0], wires[1]]),
                qp.QFT(wires=wires[1:-1]),
            ]

            if reverse:
                expected_decomp = expected_decomp[::-1]

        if order == 2:
            expected_decomp = [
                qp.RX((time / 2) * arg1, wires=wires[0]),
                qp.RY((time / 2) * arg2, wires=wires[0]),
                qp.MultiRZ(arg1, wires=wires),
                qp.CNOT([wires[0], wires[1]]),
                qp.ControlledPhaseShift((time / 2) * arg2, wires=[wires[1], wires[0]]),
                qp.CNOT([wires[0], wires[1]]),
                qp.QFT(wires=wires[1:-1]),
            ]

            if reverse:
                expected_decomp = expected_decomp[::-1]

            expected_decomp = expected_decomp + expected_decomp[::-1]

        if order == 4:
            expected_decomp1 = [
                qp.RX((p_4 * time / 2) * arg1, wires=wires[0]),
                qp.RY((p_4 * time / 2) * arg2, wires=wires[0]),
                qp.MultiRZ(arg1, wires=wires),
                qp.CNOT([wires[0], wires[1]]),
                qp.ControlledPhaseShift((p_4 * time / 2) * arg2, wires=[wires[1], wires[0]]),
                qp.CNOT([wires[0], wires[1]]),
                qp.QFT(wires=wires[1:-1]),
            ]

            expected_decomp1 = (
                expected_decomp1[::-1] + expected_decomp1
                if reverse
                else expected_decomp1 + expected_decomp1[::-1]
            )

            expected_decomp2 = [
                qp.RX((p4_comp * time / 2) * arg1, wires=wires[0]),
                qp.RY((p4_comp * time / 2) * arg2, wires=wires[0]),
                qp.MultiRZ(arg1, wires=wires),
                qp.CNOT([wires[0], wires[1]]),
                qp.ControlledPhaseShift((p4_comp * time / 2) * arg2, wires=[wires[1], wires[0]]),
                qp.CNOT([wires[0], wires[1]]),
                qp.QFT(wires=wires[1:-1]),
            ]

            expected_decomp2 = (
                expected_decomp2[::-1] + expected_decomp2
                if reverse
                else expected_decomp2 + expected_decomp2[::-1]
            )

            expected_decomp = expected_decomp1 * 2 + expected_decomp2 + expected_decomp1 * 2

        return expected_decomp


    @pytest.mark.parametrize("n", (1, 2, 3))
    @pytest.mark.parametrize("order", (1, 2, 4))
    @pytest.mark.parametrize("reverse", (True, False))
    def test_execute_circuit(self, n, order, reverse):
        """Test that the gate executes correctly in a circuit."""
        time = 0.1
        wires = ["aux1", "aux2", 0, 1, "target"]
        arg1 = 2.34
        arg2 = -6.78
        args = (arg1, arg2)
        kwargs = {"kwarg1": True, "kwarg2": 1}

        def my_qfunc(time, arg1, arg2, wires, kwarg1=False, kwarg2=None):
            """Arbitrarily complex qfunc"""
            qp.RX(time * arg1, wires=wires[0])
            qp.RY(time * arg2, wires=wires[0])
            qp.MultiRZ(arg1, wires=wires)

            if kwarg1:
                qp.CNOT([wires[0], wires[1]])
                qp.ControlledPhaseShift(time * arg2, wires=[wires[1], wires[0]])
                qp.CNOT([wires[0], wires[1]])

            for _ in range(kwarg2):
                qp.QFT(wires=wires[1:-1])

        expected_t = time / n
        expected_decomp = self._generate_simple_decomp_trotterize(
            expected_t, order, reverse, args, wires
        )
        expected_decomp = expected_decomp * n

        @qp.qnode(qp.device("flagquantum.qubit", wires=wires))
        def circ(time, alpha, beta, wires, **kwargs):
            TrotterizedQfunc(
                time,
                alpha,
                beta,
                qfunc=my_qfunc,
                n=n,
                order=order,
                reverse=reverse,
                wires=wires,
                **kwargs,
            )
            return qp.state()

        initial_state = qnp.zeros(2 ** (len(wires)))
        initial_state[0] = 1

        expected_state = (
            reduce(
                lambda x, y: x @ y,
                [qp.matrix(op, wire_order=wires) for op in expected_decomp[::-1]],
            )
            @ initial_state
        )

        state = circ(time, *args, wires=wires, **kwargs)
        assert qnp.allclose(expected_state, state)


    @pytest.mark.jax
    @pytest.mark.parametrize("n", (1, 2, 3))
    @pytest.mark.parametrize("order", (1, 2, 4))
    @pytest.mark.parametrize("reverse", (True, False))
    def test_jax_execute(self, n, order, reverse):
        """Test that the gate executes correctly in the jax interface."""
        from jax import numpy as jnp

        time = jnp.array(0.1)
        wires = ["aux1", "aux2", 0, 1, "target"]
        arg1 = jnp.array(2.34)
        arg2 = jnp.array(-6.78)
        args = (arg1, arg2)
        kwargs = {"kwarg1": True, "kwarg2": 1}

        def my_qfunc(time, arg1, arg2, wires, kwarg1=False, kwarg2=None):
            """Arbitrarily complex qfunc"""
            qp.RX(time * arg1, wires=wires[0])
            qp.RY(time * arg2, wires=wires[0])
            qp.MultiRZ(arg1, wires=wires)

            if kwarg1:
                qp.CNOT([wires[0], wires[1]])
                qp.ControlledPhaseShift(time * arg2, wires=[wires[1], wires[0]])
                qp.CNOT([wires[0], wires[1]])

            for _ in range(kwarg2):
                qp.QFT(wires=wires[1:-1])

        expected_t = time / n
        expected_decomp = self._generate_simple_decomp_trotterize(
            expected_t, order, reverse, args, wires
        )
        expected_decomp = expected_decomp * n

        @qp.qnode(qp.device("flagquantum.qubit", wires=wires))
        def circ(time, alpha, beta, wires, **kwargs):
            TrotterizedQfunc(
                time,
                alpha,
                beta,
                qfunc=my_qfunc,
                n=n,
                order=order,
                reverse=reverse,
                wires=wires,
                **kwargs,
            )
            return qp.state()

        initial_state = qnp.zeros(2 ** (len(wires)))
        initial_state[0] = 1

        initial_state = jnp.array(initial_state)

        expected_state = (
            reduce(
                lambda x, y: x @ y,
                [qp.matrix(op, wire_order=wires) for op in expected_decomp[::-1]],
            )
            @ initial_state
        )

        state = circ(time, *args, wires=wires, **kwargs)
        assert allclose(expected_state, state)


    @pytest.mark.jax
    @pytest.mark.parametrize("n", (1, 2, 3))
    @pytest.mark.parametrize("order", (1, 2, 4))
    @pytest.mark.parametrize("reverse", (True, False))
    @pytest.mark.parametrize("method", ("backprop", "parameter-shift"))
    def test_jaxjit_execute(self, n, order, reverse, method):
        """Test that the gate executes correctly in the jax interface."""
        import jax
        from jax import numpy as jnp

        time = jnp.array(0.1)
        wires = ("aux1", "aux2", 0, 1, "target")
        arg1 = jnp.array(2.34)
        arg2 = jnp.array(-6.78)
        args = (arg1, arg2)
        kwargs = {"kwarg1": True, "kwarg2": 1}

        def my_qfunc(time, arg1, arg2, wires, kwarg1=False, kwarg2=None):
            """Arbitrarily complex qfunc"""
            qp.RX(time * arg1, wires=wires[0])
            qp.RY(time * arg2, wires=wires[0])
            qp.MultiRZ(arg1, wires=wires)

            if kwarg1:
                qp.CNOT([wires[0], wires[1]])
                qp.ControlledPhaseShift(time * arg2, wires=[wires[1], wires[0]])
                qp.CNOT([wires[0], wires[1]])

            for _ in range(kwarg2):
                qp.QFT(wires=wires[1:-1])

        expected_t = time / n
        expected_decomp = self._generate_simple_decomp_trotterize(
            expected_t, order, reverse, args, wires
        )
        expected_decomp = expected_decomp * n

        @partial(jax.jit, static_argnames=["wires", "kwarg1", "kwarg2"])
        @qp.qnode(qp.device("flagquantum.qubit", wires=wires), interface="jax", diff_method=method)
        def circ(time, alpha, beta, wires, **kwargs):
            TrotterizedQfunc(
                time,
                alpha,
                beta,
                qfunc=my_qfunc,
                n=n,
                order=order,
                reverse=reverse,
                wires=wires,
                **kwargs,
            )
            return qp.state()

        initial_state = qnp.zeros(2 ** (len(wires)))
        initial_state[0] = 1

        initial_state = jnp.array(initial_state)

        expected_state = (
            reduce(
                lambda x, y: x @ y,
                [qp.matrix(op, wire_order=wires) for op in expected_decomp[::-1]],
            )
            @ initial_state
        )

        state = circ(time, *args, wires=wires, **kwargs)
        assert allclose(expected_state, state)


    @pytest.mark.parametrize("n", (1, 2, 3))
    @pytest.mark.parametrize("order", (1, 2, 4))
    @pytest.mark.parametrize("reverse", (True, False))
    @pytest.mark.parametrize("method", ("backprop", "parameter-shift"))
    def test_gradient(self, n, order, reverse, method):
        """Test that the gradient is computed correctly"""
        time = qnp.array(0.1)
        wires = ["aux1", "aux2", 0, 1, "target"]
        arg1 = qnp.array(2.34)
        arg2 = qnp.array(-6.78)
        kwargs = {"kwarg1": True, "kwarg2": 1}

        def my_qfunc(time, arg1, arg2, wires, kwarg1=False, kwarg2=None):
            """Arbitrarily complex qfunc"""
            qp.RX(time * arg1, wires=wires[0])
            qp.RY(time * arg2, wires=wires[0])
            qp.MultiRZ(arg1, wires=wires)

            if kwarg1:
                qp.CNOT([wires[0], wires[1]])
                qp.ControlledPhaseShift(time * arg2, wires=[wires[1], wires[0]])
                qp.CNOT([wires[0], wires[1]])

            for _ in range(kwarg2):
                qp.QFT(wires=wires[1:-1])

        @qp.qnode(qp.device("flagquantum.qubit", wires=wires), diff_method=method)
        def circ(time, alpha, beta, wires, **kwargs):
            TrotterizedQfunc(
                time,
                alpha,
                beta,
                qfunc=my_qfunc,
                n=n,
                order=order,
                reverse=reverse,
                wires=wires,
                **kwargs,
            )
            return qp.expval(qp.Hadamard(wires[0]))

        @qp.qnode(qp.device("flagquantum.qubit", wires=wires), diff_method=method)
        def reference_circ(time, alpha, beta, wires):
            expected_t = time / n
            expected_decomp = self._generate_simple_decomp_trotterize(
                expected_t, order, reverse, (alpha, beta), wires
            )
            expected_decomp = expected_decomp * n

            for op in expected_decomp:
                qp.apply(op)

            return qp.expval(qp.Hadamard(wires[0]))

        measured_time_grad, measured_arg1_grad, measured_arg2_grad = qp.grad(circ)(
            time, arg1, arg2, wires, **kwargs
        )
        reference_time_grad, reference_arg1_grad, reference_arg2_grad = qp.grad(reference_circ)(
            time, arg1, arg2, wires
        )
        assert allclose(measured_time_grad, reference_time_grad)
        assert allclose(measured_arg1_grad, reference_arg1_grad)
        assert allclose(measured_arg2_grad, reference_arg2_grad)


    @pytest.mark.jax
    @pytest.mark.parametrize("n", (1, 2, 3))
    @pytest.mark.parametrize("order", (1, 2, 4))
    @pytest.mark.parametrize("reverse", (True, False))
    @pytest.mark.parametrize("method", ("backprop", "parameter-shift"))
    def test_jax_gradient(self, n, order, reverse, method):
        """Test that the gradient is computed correctly"""
        import jax
        from jax import numpy as jnp

        time = jnp.array(0.1)
        wires = ["aux1", "aux2", 0, 1, "target"]
        arg1 = jnp.array(2.34)
        arg2 = jnp.array(-6.78)
        args = (arg1, arg2)
        kwargs = {"kwarg1": True, "kwarg2": 1}

        def my_qfunc(time, arg1, arg2, wires, kwarg1=False, kwarg2=None):
            """Arbitrarily complex qfunc"""
            qp.RX(time * arg1, wires=wires[0])
            qp.RY(time * arg2, wires=wires[0])
            qp.MultiRZ(arg1, wires=wires)

            if kwarg1:
                qp.CNOT([wires[0], wires[1]])
                qp.ControlledPhaseShift(time * arg2, wires=[wires[1], wires[0]])
                qp.CNOT([wires[0], wires[1]])

            for _ in range(kwarg2):
                qp.QFT(wires=wires[1:-1])

        expected_t = time / n
        expected_decomp = self._generate_simple_decomp_trotterize(
            expected_t, order, reverse, args, wires
        )
        expected_decomp = expected_decomp * n

        @qp.qnode(qp.device("flagquantum.qubit", wires=wires), diff_method=method)
        def circ(time, alpha, beta, wires, **kwargs):
            TrotterizedQfunc(
                time,
                alpha,
                beta,
                qfunc=my_qfunc,
                n=n,
                order=order,
                reverse=reverse,
                wires=wires,
                **kwargs,
            )
            return qp.expval(qp.Hadamard(wires[0]))

        @qp.qnode(qp.device("flagquantum.qubit", wires=wires), diff_method=method)
        def reference_circ(time, alpha, beta, wires):
            expected_t = time / n
            expected_decomp = self._generate_simple_decomp_trotterize(
                expected_t, order, reverse, (alpha, beta), wires
            )
            expected_decomp = expected_decomp * n

            for op in expected_decomp:
                qp.apply(op)

            return qp.expval(qp.Hadamard(wires[0]))

        measured_time_grad, measured_arg1_grad, measured_arg2_grad = jax.grad(
            circ, argnums=[0, 1, 2]
        )(time, arg1, arg2, wires, **kwargs)
        reference_time_grad, reference_arg1_grad, reference_arg2_grad = jax.grad(
            reference_circ, argnums=[0, 1, 2]
        )(time, arg1, arg2, wires)
        assert allclose(measured_time_grad, reference_time_grad)
        assert allclose(measured_arg1_grad, reference_arg1_grad)
        assert allclose(measured_arg2_grad, reference_arg2_grad)
