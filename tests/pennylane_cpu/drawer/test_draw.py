# Copyright 2018-2022 Xanadu Quantum Technologies Inc.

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
Integration tests for the draw transform
"""

from pennylane_cpu.backend import cpu_device


from functools import partial


import pytest


import pennylane as qp
from pennylane import numpy as pnp
from pennylane.drawer import draw


@qp.qnode(qp.device("flagquantum.qubit", wires=(0, 5, 9)))
def circuit(x, y, z):
    """A quantum circuit on three wires."""
    qp.RX(x, wires=0)
    qp.RY(y, wires=5)
    qp.RZ(z, wires=9)
    return qp.expval(qp.PauliZ(0))


class TestPartial:
    """Test partial-wrapped callables."""


    def test_qnode_positional_partial(self):
        """Test drawing a QNode with a positional argument bound by partial."""
        fixed = partial(circuit, 1.234)

        expected = "\n".join(
            (
                "0: ──RX(1.23)─┤  <Z>",
                "5: ──RY(2.35)─┤",
                "9: ──RZ(3.46)─┤",
            )
        )
        assert draw(fixed)(2.345, 3.456) == expected


    def test_qnode_keyword_partial(self):
        """Test drawing a QNode with keyword arguments bound by partial."""
        fixed = partial(circuit, y=2.345, z=3.456)

        expected = "\n".join(
            (
                "0: ──RX(1.23)─┤  <Z>",
                "5: ──RY(2.35)─┤",
                "9: ──RZ(3.46)─┤",
            )
        )
        assert draw(fixed)(1.234) == expected


    def test_nested_qnode_partial(self):
        """Test drawing a QNode wrapped by nested partials."""
        fixed = partial(partial(circuit, 1.234), z=3.456)

        expected = "\n".join(
            (
                "0: ──RX(1.23)─┤  <Z>",
                "5: ──RY(2.35)─┤",
                "9: ──RZ(3.46)─┤",
            )
        )
        assert draw(fixed)(2.345) == expected


class TestLabelling:
    """Test the wire labels."""


    @pytest.mark.parametrize("as_qnode", (True, False))
    def test_wire_order(self, as_qnode):
        """Test wire_order keyword changes order of the wires."""

        def f(x, y, z):
            """A quantum circuit on three wires."""
            qp.RX(x, wires=0)
            qp.RY(y, wires=5)
            qp.RZ(z, wires=9)
            return qp.expval(qp.PauliZ(0))

        if as_qnode:
            f = qp.QNode(f, qp.device("flagquantum.qubit", wires=(0, 5, 9)))

        split_str = draw(f, wire_order=[9, 5, 0, 7])(1.2, 2.3, 3.4).split("\n")
        assert split_str[0][:2] == "9:"
        assert split_str[1][:2] == "5:"
        assert split_str[2][:2] == "0:"


    def test_show_all_wires(self):
        """Test show_all_wires=True forces empty wires to display."""

        @qp.qnode(qp.device("flagquantum.qubit", wires=(0, 1)))
        def circ():
            return qp.expval(qp.PauliZ(0))

        split_str = draw(circ, show_all_wires=True)().split("\n")
        assert split_str[0][:2] == "0:"
        assert split_str[1][:2] == "1:"


    def test_show_all_wires_and_wire_order(self):
        """Test show_all_wires forces empty wires to display when empty wire is in wire order."""

        @qp.qnode(qp.device("flagquantum.qubit", wires=1))
        def circ():
            return qp.expval(qp.PauliZ(0))

        split_str = draw(circ, wire_order=[0, 5], show_all_wires=True)().split("\n")
        assert split_str[0][:2] == "0:"
        assert split_str[1][:2] == "5:"


    def test_hiding_labels(self):
        """Test that printing wire labels can be skipped with show_wire_labels=False."""

        @qp.qnode(qp.device("flagquantum.qubit"))
        def circ():
            return qp.expval(qp.Z(0) @ qp.X(1))

        split_str = draw(circ, show_wire_labels=False)().split("\n")
        assert split_str[0].startswith("─")
        assert split_str[1].startswith("─")


class TestDecimals:
    """Test the decimals keyword argument."""


    def test_decimals_None(self):
        """Test that when decimals is ``None``, parameters are omitted."""

        expected = "0: ──RX─┤  <Z>\n5: ──RY─┤\n9: ──RZ─┤"
        assert draw(circuit, decimals=None)(1.234, 2.345, 3.456) == expected


    def test_decimals(self):
        """Test decimals keyword makes the operation parameters included to given precision"""

        expected = "0: ──RX(1.2)─┤  <Z>\n5: ──RY(2.3)─┤\n9: ──RZ(3.5)─┤"
        assert draw(circuit, decimals=1)(1.234, 2.345, 3.456) == expected


    def test_decimals_higher_value(self):
        """Test all decimals places display when requested value is bigger than number precision."""

        out = "0: ──RX(1.0000)─┤  <Z>\n5: ──RY(2.0000)─┤\n9: ──RZ(3.0000)─┤"
        assert qp.draw(circuit, decimals=4)(1, 2, 3) == out


    def test_decimals_multiparameters(self):
        """Test decimals also displays parameters when the operation has multiple parameters."""

        @qp.qnode(qp.device("flagquantum.qubit", wires=[0]))
        def circ(x):
            qp.Rot(*x, wires=0)
            return qp.expval(qp.PauliZ(0))

        expected = "0: ──Rot(1.2,2.3,3.5)─┤  <Z>"
        assert draw(circ, decimals=1)([1.234, 2.345, 3.456]) == expected


    def test_decimals_0(self):
        """Test decimals=0 rounds to integers."""

        expected = "0: ──RX(1)─┤  <Z>\n5: ──RY(2)─┤\n9: ──RZ(3)─┤"
        assert draw(circuit, decimals=0)(1.234, 2.3456, 3.456) == expected


    def test_qp_numpy_parameters(self):
        """Test numpy parameters display as normal numbers."""

        expected = "0: ──RX(1.00)─┤  <Z>\n5: ──RY(2.00)─┤\n9: ──RZ(3.00)─┤"
        assert draw(circuit)(pnp.array(1), pnp.array(2), pnp.array(3)) == expected


    @pytest.mark.torch
    def test_torch_parameters(self):
        """Test torch parameters display as normal numbers."""

        import torch

        expected = "0: ──RX(1.2)─┤  <Z>\n5: ──RY(2.3)─┤\n9: ──RZ(3.5)─┤"
        out = draw(circuit, decimals=1)(torch.tensor(1.23), torch.tensor(2.34), torch.tensor(3.45))
        assert out == expected


    @pytest.mark.jax
    def test_jax_parameters(self):
        """Test jax parameters in tape display as normal numbers."""
        import jax.numpy as jnp

        expected = "0: ──RX(1.2)─┤  <Z>\n5: ──RY(2.3)─┤\n9: ──RZ(3.5)─┤"
        out = draw(circuit, decimals=1)(jnp.array(1.234), jnp.array(2.345), jnp.array(3.456))
        assert out == expected


class TestMatrixParameters:
    """Test that tapes containing matrix-valued parameters are drawn correctly."""


    def test_matrix_parameters(self):
        """Test matrix valued parameters remembered and printed out upon request."""

        @qp.qnode(qp.device("flagquantum.qubit", wires=2))
        def matrices_circuit():
            qp.StatePrep([1.0, 0.0, 0.0, 0.0], wires=(0, 1))
            qp.QubitUnitary(pnp.eye(2), wires=0)
            return qp.expval(qp.Hermitian(pnp.eye(2), wires=0))

        expected1 = "0: ─╭|Ψ⟩──U(M0)─┤  <𝓗(M0)>\n1: ─╰|Ψ⟩────────┤"

        assert draw(matrices_circuit, show_matrices=False)() == expected1

        expected2 = "0: ─╭|Ψ⟩──U(M0)─┤  <𝓗(M0)>\n1: ─╰|Ψ⟩────────┤\n\nM0 = \n[[1. 0.]\n [0. 1.]]"
        assert draw(matrices_circuit)() == expected2


    def test_matrix_parameters_batch_transform(self):
        """Test matrix parameters only printed once after a batch transform."""

        @qp.gradients.param_shift(shifts=[(0.2,)])
        @qp.qnode(qp.device("flagquantum.qubit", wires=2))
        def matrices_circuit(x):
            qp.StatePrep([1.0, 0.0, 0.0, 0.0], wires=(0, 1))
            qp.QubitUnitary(pnp.eye(2, requires_grad=False), wires=0)
            qp.RX(x, wires=1)
            return qp.expval(qp.Hermitian(pnp.eye(2, requires_grad=False), wires=1))

        expected1 = (
            "0: ─╭|Ψ⟩──U(M0)────┤\n"
            "1: ─╰|Ψ⟩──RX(1.20)─┤  <𝓗(M0)>\n\n"
            "0: ─╭|Ψ⟩──U(M0)────┤\n"
            "1: ─╰|Ψ⟩──RX(0.80)─┤  <𝓗(M0)>\n\n"
            "M0 = \n[[1. 0.]\n [0. 1.]]"
        )
        output = draw(matrices_circuit, level="gradient")(pnp.array(1.0, requires_grad=True))
        assert output == expected1

        expected2 = (
            "0: ─╭|Ψ⟩──U(M0)────┤\n"
            "1: ─╰|Ψ⟩──RX(1.20)─┤  <𝓗(M0)>\n\n"
            "0: ─╭|Ψ⟩──U(M0)────┤\n"
            "1: ─╰|Ψ⟩──RX(0.80)─┤  <𝓗(M0)>"
        )
        output = draw(matrices_circuit, show_matrices=False)(pnp.array(1.0, requires_grad=True))
        assert output == expected2


class TestMaxLength:
    """Test the max_length keyword."""


    def test_max_length_default(self):
        """Test max length default to 100."""

        @qp.qnode(qp.device("flagquantum.qubit", wires=1))
        def long_circuit():
            for _ in range(100):
                qp.PauliX(0)
            return qp.expval(qp.PauliZ(0))

        out = draw(long_circuit)()

        assert 95 <= max(len(s) for s in out.split("\n")) <= 100


    @pytest.mark.parametrize("ml", [25, 50, 75])
    def test_setting_max_length(self, ml):
        """Test that setting a maximal length works as expected."""

        @qp.qnode(qp.device("flagquantum.qubit", wires=1))
        def long_circuit():
            for _ in range(10):
                qp.PauliX(0)
            return [qp.expval(qp.PauliZ(0)) for _ in range(4)]

        out = draw(long_circuit, max_length=ml)()

        assert max(len(s) for s in out.split("\n")) <= ml


class TestLayering:
    """Test operations are placed in the correct locations."""


    def test_adjacent_ops(self):
        """Test non-blocking gates end up on same layer."""

        @qp.qnode(qp.device("flagquantum.qubit", wires=3))
        def circ():
            _ = [qp.PauliX(i) for i in range(3)]
            return [qp.expval(qp.PauliZ(i)) for i in range(3)]

        expected = "0: ──X─┤  <Z>\n1: ──X─┤  <Z>\n2: ──X─┤  <Z>"
        assert draw(circ)() == expected


    def test_blocking_ops(self):
        """Test single qubits gates on the same wire block each other."""

        @qp.qnode(qp.device("flagquantum.qubit", wires=1))
        def circ():
            _ = [qp.PauliX(0) for i in range(3)]
            return qp.expval(qp.PauliZ(0))

        expected = "0: ──X──X──X─┤  <Z>"
        assert draw(circ)() == expected


    def test_blocking_multiwire_gate(self):
        """Test gate gets blocked by multi-wire gate."""

        @qp.qnode(qp.device("flagquantum.qubit", wires=3))
        def circ():
            qp.PauliX(0)
            qp.IsingXX(1.234, wires=(0, 2))
            qp.PauliX(1)
            return qp.expval(qp.PauliZ(0))

        expected = (
            "0: ──X─╭IsingXX(1.23)────┤  <Z>\n"
            "1: ────│───────────────X─┤\n"
            "2: ────╰IsingXX(1.23)────┤"
        )
        assert draw(circ)() == expected


class TestMidCircuitMeasurements:  # pylint: disable=too-many-public-methods
    """Tests for drawing mid-circuit measurements and classical conditions."""


    @pytest.mark.parametrize("device_name", ["default.qubit"])
    def test_qnode_mid_circuit_measurement_not_deferred(self, device_name, mocker):
        """Test that a circuit containing mid-circuit measurements is transformed by the drawer
        to use deferred measurements if the device uses the new device API."""
        dev = cpu_device(device_name)

        @qp.qnode(dev)
        def circ():
            qp.PauliX(0)
            qp.measure(0)
            return qp.probs(wires=0)

        draw_qnode = qp.draw(circ)
        spy = mocker.spy(qp.defer_measurements, "_tape_transform")

        drawing = draw_qnode()
        spy.assert_not_called()

        assert drawing == "0: ──X──┤↗├─┤  Probs"


class TestLevelExpansionStrategy:
    """Tests for the level expansion strategy in the draw function."""


    @pytest.fixture
    def transforms_circuit(self):
        """Fixture for a circuit with transforms applied."""

        @qp.transforms.merge_rotations
        @qp.transforms.cancel_inverses
        @qp.qnode(qp.device("flagquantum.qubit"), diff_method="parameter-shift")
        def circ(weights, order):
            qp.RandomLayers(weights, wires=(0, 1))
            qp.Permute(order, wires=(0, 1, 2))
            qp.PauliX(0)
            qp.PauliX(0)
            qp.RX(0.1, wires=0)
            qp.RX(-0.1, wires=0)
            return qp.expval(qp.PauliX(0))

        return circ


    @pytest.mark.parametrize(
        "var1,var2,expected",
        [
            (
                0,
                "top",
                "0: ─╭RandomLayers(M0)─╭Permute──X──X──RX(0.10)──RX(-0.10)─┤  <X>\n"
                "1: ─╰RandomLayers(M0)─├Permute────────────────────────────┤\n"
                "2: ───────────────────╰Permute────────────────────────────┤",
            ),
            (
                2,
                "user",
                "0: ─╭RandomLayers(M0)─╭Permute─┤  <X>\n"
                "1: ─╰RandomLayers(M0)─├Permute─┤\n"
                "2: ───────────────────╰Permute─┤",
            ),
            (
                3,
                "gradient",
                "0: ──RY(1.00)──╭Permute─┤  <X>\n"
                "1: ──RX(20.00)─├Permute─┤\n"
                "2: ────────────╰Permute─┤",
            ),
            (
                8,
                "device",
                "0: ──RY(1.00)──╭SWAP─┤  <X>\n1: ──RX(20.00)─│─────┤\n2: ────────────╰SWAP─┤",
            ),
        ],
    )
    def test_equivalent_levels(self, transforms_circuit, var1, var2, expected):
        """Test that drawing the circuit at different levels produces equivalent results."""
        order = [2, 1, 0]
        weights = pnp.array([[1.0, 20]])

        out1 = qp.draw(transforms_circuit, level=var1, show_matrices=False)(weights, order)
        out2 = qp.draw(transforms_circuit, level=var2, show_matrices=False)(weights, order)

        assert out1 == out2 == expected


    def test_draw_at_level_1(self, transforms_circuit):
        """Test that at level one the first transform has been applied, cancelling inverses."""

        order = [2, 1, 0]
        weights = pnp.array([[1.0, 20]])

        out = qp.draw(transforms_circuit, level=1, show_matrices=False)(weights, order)

        expected = (
            "0: ─╭RandomLayers(M0)─╭Permute──RX(0.10)──RX(-0.10)─┤  <X>\n"
            "1: ─╰RandomLayers(M0)─├Permute──────────────────────┤\n"
            "2: ───────────────────╰Permute──────────────────────┤"
        )
        assert out == expected


def test_draw_batch_transform():
    """Test that drawing a batch transform works correctly."""

    @qp.gradients.param_shift(shifts=[(0.2,)])
    @qp.qnode(qp.device("flagquantum.qubit", wires=1))
    def circ(x):
        qp.Hadamard(wires=0)
        qp.RX(x, wires=0)
        return qp.expval(qp.PauliZ(0))

    expected = "0: ──H──RX(0.8)─┤  <Z>\n\n0: ──H──RX(0.4)─┤  <Z>"
    assert draw(circ, decimals=1)(pnp.array(0.6, requires_grad=True)) == expected


def test_applied_transforms():
    """Test that any transforms applied to the qnode are included in the output."""

    @qp.transform
    def just_pauli_x(_):
        new_tape = qp.tape.QuantumScript([qp.PauliX(0)])
        return (new_tape,), lambda res: res[0]

    @just_pauli_x
    @qp.qnode(qp.device("flagquantum.qubit", wires=2))
    def my_circuit(x):
        qp.RX(x, wires=0)
        qp.SWAP(wires=(0, 1))
        return qp.probs(wires=(0, 1))

    expected = "0: ──X─┤"
    assert qp.draw(my_circuit)(1.234) == expected


@pytest.mark.parametrize("use_qnode", [True, False])
def test_sort_wires(use_qnode):
    """Test that drawing a qnode with no wire order or device wires sorts the wires automatically."""

    def func():
        qp.X(4)
        qp.X(2)
        qp.X(0)
        return qp.expval(qp.Z(0))

    if use_qnode:
        func = qp.QNode(func, qp.device("flagquantum.qubit"))

    expected = "0: ──X─┤  <Z>\n2: ──X─┤\n4: ──X─┤"
    assert qp.draw(func)() == expected
