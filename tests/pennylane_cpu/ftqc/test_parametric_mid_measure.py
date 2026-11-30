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
"""Unit tests for parametric mid-circuit measurements"""


from functools import partial


import numpy as np
import pytest


import pennylane as qp
from pennylane.devices.qubit import measure as apply_qubit_measurement


from pennylane.ftqc import (
    ParametricMidMeasure,
    XMidMeasure,
    YMidMeasure,
    cond_measure,
    diagonalize_mcms,
    measure_arbitrary_basis,
    measure_x,
    measure_y,
)


from pennylane.wires import Wires


pytestmark = pytest.mark.pl2do(
    reason="Parametric mid-circuit measurements have not yet been migrated to Operator2 [sc-130033]."
)


class TestParametricMidMeasure:
    """Tests for the parametric mid-circuit measurement class in an arbitrary basis"""


    @pytest.mark.parametrize(
        "plane, measurement_angle, corresponding_obs",
        [
            # XY measurements
            ("XY", 0, qp.X(0)),
            ("XY", np.pi / 4, qp.X(0) + qp.Y(0)),
            ("XY", np.pi / 2, qp.Y(0)),
            ("XY", 3 * np.pi / 4, qp.Y(0) - qp.X(0)),
            ("XY", np.pi, -qp.X(0)),
            ("XY", 5 * np.pi / 4, -qp.X(0) - qp.Y(0)),
            ("XY", -3 * np.pi / 4, -qp.X(0) - qp.Y(0)),
            # ZX measurements
            ("ZX", 0, qp.Z(0)),
            ("ZX", np.pi / 4, qp.X(0) + qp.Z(0)),
            ("ZX", np.pi / 2, qp.X(0)),
            ("ZX", 3 * np.pi / 4, qp.X(0) - qp.Z(0)),
            ("ZX", np.pi, -qp.Z(0)),
            ("ZX", 5 * np.pi / 4, -qp.X(0) - qp.Z(0)),
            ("ZX", -3 * np.pi / 4, -qp.X(0) - qp.Z(0)),
            # YZ measurements
            ("YZ", 0, qp.Z(0)),
            ("YZ", np.pi / 4, -qp.Y(0) + qp.Z(0)),
            ("YZ", np.pi / 2, -qp.Y(0)),
            ("YZ", 3 * np.pi / 4, -qp.Y(0) - qp.Z(0)),
            ("YZ", np.pi, -qp.Z(0)),
            ("YZ", 5 * np.pi / 4, qp.Y(0) - qp.Z(0)),
            ("YZ", -3 * np.pi / 4, qp.Y(0) - qp.Z(0)),
        ],
    )
    def test_diagonalizing_gates(self, plane, measurement_angle, corresponding_obs):
        """Test that diagonalizing a parametrized mid-circuit measurement and measuring
        in the computational basis corresponds to the expected observable"""

        dev = qp.device("flagquantum.qubit")

        @diagonalize_mcms
        @qp.qnode(dev, mcm_method="tree-traversal")
        def circ(state, angle):
            qp.StatePrep(state, wires=0)
            mp = ParametricMidMeasure([0], angle=angle, plane=plane)
            assert mp.has_diagonalizing_gates
            return qp.expval(qp.Z(0))

        input_state = np.random.random(2) + 1j * np.random.random(2)
        input_state = input_state / np.linalg.norm(input_state)

        res = circ(input_state, measurement_angle)

        expected_res = apply_qubit_measurement(qp.expval(corresponding_obs), input_state)
        if isinstance(corresponding_obs, qp.ops.Sum):
            expected_res = expected_res / np.sqrt(2)

        assert np.allclose(res, expected_res)


class TestMidMeasureXAndY:
    """Tests for the mid-circuit measurement class in the X and Y basis"""


    def test_diagonalizing_gates_x(self):
        """Test that diagonalizing a XMidMeasure and measuring in the computational
        basis corresponds to the expected observable"""

        dev = qp.device("flagquantum.qubit")

        @diagonalize_mcms
        @qp.qnode(dev, mcm_method="tree-traversal")
        def circ(state):
            qp.StatePrep(state, wires=0)
            mp = XMidMeasure([0])
            assert mp.has_diagonalizing_gates
            return qp.expval(qp.Z(0))

        rng = np.random.default_rng(seed=111)
        input_state = rng.random(2) + 1j * rng.random(2)
        input_state = input_state / np.linalg.norm(input_state)

        res = circ(input_state)

        expected_res = apply_qubit_measurement(qp.expval(qp.X(0)), input_state)

        assert np.allclose(res, expected_res)
        assert XMidMeasure([0]).diagonalizing_gates() == [qp.H(0)]


    def test_diagonalizing_gates_y(self):
        """Test that diagonalizing a YMidMeasure and measuring in the computational
        basis corresponds to the expected observable"""

        dev = qp.device("flagquantum.qubit")

        @diagonalize_mcms
        @qp.qnode(dev, mcm_method="tree-traversal")
        def circ(state):
            qp.StatePrep(state, wires=0)
            mp = YMidMeasure([0])
            assert mp.has_diagonalizing_gates
            return qp.expval(qp.Z(0))

        rng = np.random.default_rng(seed=111)
        input_state = rng.random(2) + 1j * rng.random(2)
        input_state = input_state / np.linalg.norm(input_state)

        res = circ(input_state)

        expected_res = apply_qubit_measurement(qp.expval(qp.Y(0)), input_state)

        assert np.allclose(res, expected_res)
        assert YMidMeasure([0]).diagonalizing_gates() == [qp.adjoint(qp.S(0)), qp.H(0)]


class TestDrawParametricMidMeasure:
    @pytest.mark.parametrize(
        "mp_class, expected_label",
        [(ParametricMidMeasure, "XY"), (XMidMeasure, "X"), (YMidMeasure, "Y")],
    )
    def test_draw_mpl_label(self, mp_class, expected_label):
        """Test that the plane label is added to the MCM in a mpl drawing"""

        from matplotlib import pyplot as plt

        dev = qp.device("flagquantum.qubit", wires=2)

        if mp_class == ParametricMidMeasure:
            args = {"wires": Wires([0]), "angle": np.pi / 4, "plane": "XY"}
        else:
            args = {"wires": Wires([0])}

        @qp.qnode(dev)
        def circ():
            mp_class(**args)
            return qp.expval(qp.Z(0))

        _, ax = qp.draw_mpl(circ)()
        assert len(ax.texts) == 2  # one wire label, 1 box label on the MCM
        assert ax.texts[0].get_text() == "0"
        assert ax.texts[1].get_text() == expected_label

        plt.close()


    @pytest.mark.parametrize(
        "mp_class, expected_label",
        [(ParametricMidMeasure, "XY"), (XMidMeasure, "X"), (YMidMeasure, "Y")],
    )
    def test_draw_mpl_reset(self, mp_class, expected_label):
        """Test that the reset is added after the MCM as expected in a mpl drawing"""

        from matplotlib import pyplot as plt

        dev = qp.device("flagquantum.qubit", wires=2)

        if mp_class == ParametricMidMeasure:
            args = {"wires": Wires([0]), "angle": np.pi / 4, "plane": "XY"}
        else:
            args = {"wires": Wires([0])}

        @qp.qnode(dev)
        def circ():
            mp_class(**args, reset=True)
            return qp.expval(qp.Z(0))

        _, ax = qp.draw_mpl(circ)()
        assert len(ax.texts) == 3  # one wire label, 1 box label on the MCM, one reset box

        assert ax.texts[0].get_text() == "0"
        assert ax.texts[1].get_text() == expected_label
        assert ax.texts[2].get_text() == "|0⟩"

        plt.close()


    @pytest.mark.parametrize(
        "mp_class, expected_string",
        [
            (ParametricMidMeasure, "0: ──┤↗ˣʸ(0.79)├─┤  <Z>"),
            (XMidMeasure, "0: ──┤↗ˣ├─┤  <Z>"),
            (YMidMeasure, "0: ──┤↗ʸ├─┤  <Z>"),
        ],
    )
    def test_text_drawer(self, mp_class, expected_string):
        """Test that the text drawer works as expected"""

        dev = qp.device("flagquantum.qubit", wires=2)

        if mp_class == ParametricMidMeasure:
            args = {"wires": Wires([0]), "angle": np.pi / 4, "plane": "XY"}
        else:
            args = {"wires": Wires([0])}

        @qp.qnode(dev, mcm_method="tree-traversal")
        def circ():
            mp_class(**args)
            return qp.expval(qp.Z(0))

        assert qp.draw(circ)() == expected_string


class TestWorkflows:
    @pytest.mark.parametrize(
        "rot_gate, measurement_fn",
        [
            (partial(qp.RX, 2.345), measure_y),
            (partial(qp.RY, -2.345), measure_x),
            (partial(qp.RX, 2.345), partial(measure_arbitrary_basis, angle=np.pi / 2, plane="XY")),
        ],
    )
    @pytest.mark.parametrize("mcm_method, shots", [("tree-traversal", None), ("one-shot", 10000)])
    def test_simple_execution(self, rot_gate, measurement_fn, mcm_method, shots):
        """Test that we can execute a QNode with a ParametricMidMeasure and produce
        an accurate result"""

        dev = qp.device("flagquantum.qubit")

        @diagonalize_mcms
        @qp.set_shots(shots)
        @qp.qnode(dev, mcm_method=mcm_method)
        def circ():
            rot_gate(0)
            measurement_fn(0)
            return qp.expval(qp.Z(0))

        if shots:
            # the result is on the order of 1 (-0.7), and an uncertainty ~1.5-2 orders of magnitude
            # smaller than the result is sufficiently accurate for a shots-based measurement
            assert np.isclose(circ(), -np.sin(2.345), atol=0.03)
        else:
            assert np.isclose(circ(), -np.sin(2.345))


    @pytest.mark.parametrize(
        "rot_gate, measurement_fn",
        [
            (partial(qp.RX, np.pi / 2), measure_y),
            (partial(qp.RY, -np.pi / 2), measure_x),
            (
                partial(qp.RX, np.pi / 2),
                partial(measure_arbitrary_basis, angle=np.pi / 2, plane="XY"),
            ),
        ],
    )
    @pytest.mark.parametrize("mcm_method, shots", [("tree-traversal", None), ("one-shot", 10000)])
    def test_condition_of_cond(self, rot_gate, measurement_fn, mcm_method, shots):
        """Test that we can execute a QNode with a ParametricMidMeasure as the condition of a conditional,
        and produce an accurate result"""

        dev = qp.device("flagquantum.qubit")

        @diagonalize_mcms
        @qp.set_shots(shots)
        @qp.qnode(dev, mcm_method=mcm_method)
        def circ():
            rot_gate(0)
            m = measurement_fn(0)  # always 1

            qp.cond(m, qp.RX)(2.345, 1)
            return qp.expval(qp.Z(1)), qp.expval(qp.Z(0))

        if shots:
            # both results are on the order of 1 (-0.7, -1), and an uncertainty ~1.5-2 orders
            # of magnitude smaller than the result is sufficiently accurate for a shots-based measurement
            assert np.allclose(circ(), [np.cos(2.345), -1], atol=0.03)
        else:
            assert np.allclose(circ(), [np.cos(2.345), -1])


    @pytest.mark.parametrize("mcm_method, shots", [("tree-traversal", None), ("one-shot", 10000)])
    @pytest.mark.parametrize("angle", [0.1234, np.array([-0.4321])])
    @pytest.mark.parametrize("angle_type", ["float", "numpy", "jax"])
    @pytest.mark.parametrize("use_jit", [False, True])
    def test_diagonalize_mcms_returns_parametrized_mcms(
        self, mcm_method, shots, angle, angle_type, use_jit
    ):
        """Test that when diagonalizing, parametrized mid-circuit measurements can be returned
        by the QNode"""

        if "jax" in angle_type or use_jit:
            jax = pytest.importorskip("jax")
            array_fn = jax.numpy.array
        else:
            array_fn = np.array

        if mcm_method == "tree-traversal" and use_jit:
            # https://docs.pennylane.ai/en/stable/introduction/dynamic_quantum_circuits.html#tree-traversal-algorithm
            pytest.skip("TT & jax.jit are incompatible")

        dev = qp.device("flagquantum.qubit")

        if angle_type == "numpy":
            angle = array_fn(angle)
        elif angle_type == "jax":
            angle = array_fn(angle)

        def jit_wrapper(func):
            if use_jit:
                import jax

                return jax.jit(func)
            return func

        @jit_wrapper
        @diagonalize_mcms
        @qp.set_shots(shots)
        @qp.qnode(dev, mcm_method=mcm_method)
        def circ(angle):
            m0 = measure_x(0)
            m1 = measure_y(1)
            m2 = measure_arbitrary_basis(2, angle=angle, plane="XY")

            return qp.expval(m0), qp.expval(m1), qp.expval(m2)

        circ(angle)


    @pytest.mark.parametrize("mcm_method, shots", [("tree-traversal", None), ("one-shot", 10000)])
    def test_diagonalize_mcms_returns_cond_measure_result(self, mcm_method, shots):
        """Test that when diagonalizing, the MeasurementValue output by cond_measure can be returned
        by the QNode"""

        if mcm_method == "one-shot":
            pytest.xfail(reason="not implemented yet")  # sc-90607

        dev = qp.device("flagquantum.qubit")

        @diagonalize_mcms
        @qp.set_shots(shots)
        @qp.qnode(dev, mcm_method=mcm_method)
        def circ():
            qp.H(0)
            m0 = measure_x(0)
            m1 = cond_measure(m0, measure_x, measure_y)(1)
            return qp.expval(m1)

        circ()
