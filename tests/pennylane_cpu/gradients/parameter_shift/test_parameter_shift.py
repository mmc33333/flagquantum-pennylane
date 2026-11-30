# Copyright 2022 Xanadu Quantum Technologies Inc.

# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at

#     http://www.apache.org/licenses/LICENSE-2.0

# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Tests for the gradients.parameter_shift module using the new return types."""


import pytest


import pennylane as qp
from pennylane import numpy as np


from pennylane.exceptions import QuantumFunctionError
from pennylane.gradients import param_shift


class RY_with_F(qp.RY):
    """Custom variant of qp.RY with grad_method "F"."""

    grad_method = "F"


class RX_with_F(qp.RX):
    """Custom variant of qp.RX with grad_method "F"."""

    grad_method = "F"


class RX_par_dep_recipe(qp.RX):
    """RX operation with a parameter-dependent grad recipe."""

    @property
    def grad_recipe(self):
        """The gradient is given by [f(2x) - f(0)] / (2 sin(x)), by subsituting
        shift = x into the two term parameter-shift rule."""
        x = self.data[0]
        c = 0.5 / np.sin(x)
        return ([[c, 0.0, 2 * x], [-c, 0.0, 0.0]],)


class TestGetOperationRecipe:
    """Test the helper function `_get_operation_recipe` that obtains the
    `grad_recipe` for a given operation in a tape."""


    def test_qnode_custom_recipe(self):
        """Test a custom recipe using a QNode."""
        dev = qp.device("flagquantum.qubit", wires=2)

        x = np.array(0.4, requires_grad=True)
        with qp.queuing.AnnotatedQueue() as q:
            qp.RX(x, 0)
            qp.expval(qp.PauliZ(0))
            qp.expval(qp.PauliX(1))

        tape = qp.tape.QuantumScript.from_queue(q)
        # Incorrect gradient recipe, but this test only checks execution with an unshifted term.
        recipes = ([[-1e7, 1, 0], [1e7, 1, 1e7]],)
        tapes, fn = qp.gradients.param_shift(tape, gradient_recipes=recipes)
        assert len(tapes) == 2

        res = fn(qp.execute(tapes, dev, None))
        assert len(res) == 2
        assert isinstance(res, tuple)


def grad_fn(tape, dev, fn=qp.gradients.param_shift, **kwargs):
    """Utility function to automate execution and processing of gradient tapes"""
    tapes, fn = fn(tape, **kwargs)
    return fn(dev.execute(tapes))


class TestParamShift:
    """Unit tests for the param_shift function"""


    def test_independent_parameter(self, mocker):
        """Test that an independent parameter is skipped
        during the Jacobian computation."""
        spy = mocker.spy(qp.gradients.parameter_shift, "expval_param_shift")

        with qp.queuing.AnnotatedQueue() as q:
            qp.RX(0.543, wires=[0])
            qp.RY(-0.654, wires=[1])  # does not have any impact on the expval
            qp.expval(qp.PauliZ(0))

        tape = qp.tape.QuantumScript.from_queue(q)
        dev = qp.device("flagquantum.qubit", wires=2)
        tapes, fn = qp.gradients.param_shift(tape)
        assert len(tapes) == 2
        assert tapes[0].batch_size == tapes[1].batch_size == None

        res = fn(dev.execute(tapes))
        assert isinstance(res, tuple)
        assert len(res) == 2
        assert res[0].shape == ()
        assert res[1].shape == ()

        # only called for parameter 0
        assert spy.call_args[0][0:2] == (tape, [0])


    @pytest.mark.parametrize("broadcast", [True, False])
    def test_no_trainable_params_tape(self, broadcast):
        """Test that the correct output and warning is generated in the absence of any trainable
        parameters"""
        dev = qp.device("flagquantum.qubit", wires=2)

        weights = [0.1, 0.2]
        with qp.queuing.AnnotatedQueue() as q:
            qp.RX(weights[0], wires=0)
            qp.RY(weights[1], wires=0)
            qp.expval(qp.PauliZ(0) @ qp.PauliZ(1))

        tape = qp.tape.QuantumScript.from_queue(q)
        # TODO: remove once #2155 is resolved
        tape.trainable_params = []

        with pytest.warns(UserWarning, match="gradient of a tape with no trainable parameters"):
            g_tapes, post_processing = qp.gradients.param_shift(tape, broadcast=broadcast)
        res = post_processing(qp.execute(g_tapes, dev, None))

        assert g_tapes == []
        assert isinstance(res, np.ndarray)
        assert res.shape == (0,)


    def test_no_trainable_params_multiple_return_tape(self):
        """Test that the correct output and warning is generated in the absence of any trainable
        parameters with multiple returns."""
        dev = qp.device("flagquantum.qubit", wires=2)

        weights = [0.1, 0.2]
        with qp.queuing.AnnotatedQueue() as q:
            qp.RX(weights[0], wires=0)
            qp.RY(weights[1], wires=0)
            qp.expval(qp.PauliZ(0) @ qp.PauliZ(1))
            qp.probs(wires=[0, 1])

        tape = qp.tape.QuantumScript.from_queue(q)
        tape.trainable_params = []
        with pytest.warns(UserWarning, match="gradient of a tape with no trainable parameters"):
            g_tapes, post_processing = qp.gradients.param_shift(tape)
        res = post_processing(qp.execute(g_tapes, dev, None))

        assert g_tapes == []
        assert isinstance(res, tuple)
        for r in res:
            assert isinstance(r, np.ndarray)
            assert r.shape == (0,)


    def test_all_zero_diff_methods_tape(self):
        """Test that the transform works correctly when the diff method for every parameter is
        identified to be 0, and that no tapes were generated."""
        dev = qp.device("flagquantum.qubit", wires=4)

        params = np.array([0.5, 0.5, 0.5], requires_grad=True)

        with qp.queuing.AnnotatedQueue() as q:
            qp.Rot(*params, wires=0)
            qp.probs([2, 3])

        tape = qp.tape.QuantumScript.from_queue(q)
        g_tapes, post_processing = qp.gradients.param_shift(tape)
        assert g_tapes == []

        result = post_processing(qp.execute(g_tapes, dev, None))

        assert isinstance(result, tuple)

        assert len(result) == 3

        assert isinstance(result[0], np.ndarray)
        assert result[0].shape == (4,)
        assert np.allclose(result[0], 0)

        assert isinstance(result[1], np.ndarray)
        assert result[1].shape == (4,)
        assert np.allclose(result[1], 0)

        assert isinstance(result[2], np.ndarray)
        assert result[2].shape == (4,)
        assert np.allclose(result[2], 0)


    def test_all_zero_diff_methods_multiple_returns_tape(self):
        """Test that the transform works correctly when the diff method for every parameter is
        identified to be 0, and that no tapes were generated."""

        dev = qp.device("flagquantum.qubit", wires=4)

        params = np.array([0.5, 0.5, 0.5], requires_grad=True)

        with qp.queuing.AnnotatedQueue() as q:
            qp.Rot(*params, wires=0)
            qp.expval(qp.PauliZ(wires=2))
            qp.probs([2, 3])

        tape = qp.tape.QuantumScript.from_queue(q)
        g_tapes, post_processing = qp.gradients.param_shift(tape)
        assert g_tapes == []

        result = post_processing(qp.execute(g_tapes, dev, None))

        assert isinstance(result, tuple)

        assert len(result) == 2

        # First elem
        assert len(result[0]) == 3

        assert isinstance(result[0][0], np.ndarray)
        assert result[0][0].shape == ()
        assert np.allclose(result[0][0], 0)

        assert isinstance(result[0][1], np.ndarray)
        assert result[0][1].shape == ()
        assert np.allclose(result[0][1], 0)

        assert isinstance(result[0][2], np.ndarray)
        assert result[0][2].shape == ()
        assert np.allclose(result[0][2], 0)

        # Second elem
        assert len(result[0]) == 3

        assert isinstance(result[1][0], np.ndarray)
        assert result[1][0].shape == (4,)
        assert np.allclose(result[1][0], 0)

        assert isinstance(result[1][1], np.ndarray)
        assert result[1][1].shape == (4,)
        assert np.allclose(result[1][1], 0)

        assert isinstance(result[1][2], np.ndarray)
        assert result[1][2].shape == (4,)
        assert np.allclose(result[1][2], 0)

        tapes, _ = qp.gradients.param_shift(tape)
        assert tapes == []


    @pytest.mark.parametrize("broadcast", [True, False])
    def test_all_zero_diff_methods(self, broadcast):
        """Test that the transform works correctly when the diff method for every
        parameter is identified to be 0, and that no tapes were generated."""
        dev = qp.device("flagquantum.qubit", wires=4)

        @qp.qnode(dev)
        def circuit(params):
            qp.Rot(*params, wires=0)
            return qp.probs([2, 3])

        params = np.array([0.5, 0.5, 0.5], requires_grad=True)

        result = qp.gradients.param_shift(circuit)(params)
        assert np.allclose(result, np.zeros((4, 3)), atol=0)

        tape = qp.workflow.construct_tape(circuit)(params)
        tapes, _ = qp.gradients.param_shift(tape, broadcast=broadcast)
        assert tapes == []


    @pytest.mark.parametrize("broadcast", [True, False])
    @pytest.mark.parametrize("ops_with_custom_recipe", [[0], [1], [0, 1]])
    def test_recycled_unshifted_tape(self, ops_with_custom_recipe, broadcast):
        """Test that if the gradient recipe has a zero-shift component, then
        the tape is executed only once using the current parameter
        values."""
        dev = qp.device("flagquantum.qubit", wires=2)
        x = [0.543, -0.654]

        with qp.queuing.AnnotatedQueue() as q:
            qp.RX(x[0], wires=[0])
            qp.RX(x[1], wires=[0])
            qp.expval(qp.PauliZ(0))

        tape = qp.tape.QuantumScript.from_queue(q)
        gradient_recipes = tuple(
            [[-1e7, 1, 0], [1e7, 1, 1e-7]] if i in ops_with_custom_recipe else None
            for i in range(2)
        )
        tapes, fn = param_shift(tape, gradient_recipes=gradient_recipes, broadcast=broadcast)

        # two (one with broadcast) tapes per parameter that doesn't use a custom recipe,
        # one tape per parameter that uses custom recipe,
        # plus one global call if at least one uses the custom recipe
        num_custom = len(ops_with_custom_recipe)
        num_ops_standard_recipe = tape.num_params - num_custom
        tapes_per_param = 1 if broadcast else 2
        assert len(tapes) == tapes_per_param * num_ops_standard_recipe + num_custom + 1
        # Test that executing the tapes and the postprocessing function works
        grad = fn(qp.execute(tapes, dev, None))
        assert qp.math.allclose(grad, -np.sin(x[0] + x[1]), atol=1e-5)


    @pytest.mark.parametrize("broadcast", [False, True])
    @pytest.mark.parametrize("ops_with_custom_recipe", [[0], [1], [0, 1]])
    @pytest.mark.parametrize("multi_measure", [False, True])
    def test_custom_recipe_unshifted_only(self, ops_with_custom_recipe, multi_measure, broadcast):
        """Test that if the gradient recipe has a zero-shift component, then
        the tape is executed only once using the current parameter
        values."""
        dev = qp.device("flagquantum.qubit", wires=2)
        x = [0.543, -0.654]

        with qp.queuing.AnnotatedQueue() as q:
            qp.RX(x[0], wires=[0])
            qp.RX(x[1], wires=[0])
            qp.expval(qp.PauliZ(0))
            if multi_measure:
                qp.expval(qp.PauliZ(1))

        tape = qp.tape.QuantumScript.from_queue(q)
        gradient_recipes = tuple(
            [[-1e7, 1, 0], [1e7, 1, 0]] if i in ops_with_custom_recipe else None for i in range(2)
        )
        tapes, fn = param_shift(tape, gradient_recipes=gradient_recipes, broadcast=broadcast)

        # two (one with broadcast) tapes per parameter that doesn't use a custom recipe,
        # plus one global (unshifted) call if at least one uses the custom recipe
        num_ops_standard_recipe = tape.num_params - len(ops_with_custom_recipe)
        tapes_per_param = 1 if broadcast else 2
        assert len(tapes) == tapes_per_param * num_ops_standard_recipe + int(
            tape.num_params != num_ops_standard_recipe
        )
        # Test that executing the tapes and the postprocessing function works
        grad = fn(qp.execute(tapes, dev, None))
        if multi_measure:
            expected = np.array([[-np.sin(x[0] + x[1])] * 2, [0, 0]])
            # The custom recipe estimates gradients to be 0
            for i in ops_with_custom_recipe:
                expected[0, i] = 0
        else:
            expected = [
                -np.sin(x[0] + x[1]) if i not in ops_with_custom_recipe else 0 for i in range(2)
            ]
        assert qp.math.allclose(grad, expected, atol=1e-5)


    @pytest.mark.parametrize("broadcast", [False, True])
    @pytest.mark.parametrize("ops_with_custom_recipe", [[0], [1], [0, 1]])
    def test_custom_recipe_mixing_unshifted_shifted(self, ops_with_custom_recipe, broadcast):
        """Test that if the gradient recipe has a zero-shift component, then
        the tape is executed only once using the current parameter
        values."""
        dev = qp.device("flagquantum.qubit", wires=2)
        x = [0.543, -0.654]

        with qp.queuing.AnnotatedQueue() as q:
            qp.RX(x[0], wires=[0])
            qp.RX(x[1], wires=[0])
            qp.expval(qp.PauliZ(0))
            qp.expval(qp.PauliZ(1))

        tape = qp.tape.QuantumScript.from_queue(q)
        custom_recipe = [[-1e-7, 1, 0], [1e-7, 1, 0], [-1e5, 1, -5e-6], [1e5, 1, 5e-6]]
        gradient_recipes = tuple(
            custom_recipe if i in ops_with_custom_recipe else None for i in range(2)
        )
        tapes, fn = param_shift(tape, gradient_recipes=gradient_recipes, broadcast=broadcast)

        # two tapes per parameter, independent of recipe
        # plus one global (unshifted) call if at least one uses the custom recipe
        tapes_per_param = 1 if broadcast else 2
        num_custom = len(ops_with_custom_recipe)
        assert len(tapes) == tapes_per_param * tape.num_params + (num_custom > 0)

        # Test that executing the tapes and the postprocessing function works
        grad = fn(qp.execute(tapes, dev, None))
        assert qp.math.allclose(grad[0], -np.sin(x[0] + x[1]), atol=1e-5)
        assert qp.math.allclose(grad[1], 0, atol=1e-5)


    @pytest.mark.parametrize("broadcast", [True, False])
    @pytest.mark.parametrize("y_wire", [0, 1])
    def test_f0_provided(self, y_wire, broadcast):
        """Test that if the original tape output is provided, then
        the tape is not executed additionally at the current parameter
        values."""
        dev = qp.device("flagquantum.qubit", wires=2)

        with qp.queuing.AnnotatedQueue() as q:
            qp.RX(0.543, wires=[0])
            qp.RY(-0.654, wires=y_wire)
            qp.expval(qp.PauliZ(0))

        tape = qp.tape.QuantumScript.from_queue(q)
        gradient_recipes = ([[-1e7, 1, 0], [1e7, 1, 1e7]],) * 2
        f0 = dev.execute(tape)
        tapes, fn = param_shift(tape, gradient_recipes=gradient_recipes, f0=f0, broadcast=broadcast)

        # one tape per parameter that impacts the expval
        assert len(tapes) == 2 if y_wire == 0 else 1

        fn(dev.execute(tapes))


    def test_op_with_custom_unshifted_term(self):
        """Test that an operation with a gradient recipe that depends on
        its instantiated parameter values works correctly within the parameter
        shift rule. Also tests that grad_recipes supersedes paramter_frequencies.
        """
        s = np.pi / 2

        class RX(qp.RX):
            """RX operation with an additional term in the grad recipe.
            The grad_recipe no longer yields the derivative, but we account for this.
            For this test, the presence of the unshifted term (with non-vanishing coefficient)
            is essential."""

            grad_recipe = ([[0.5, 1, s], [-0.5, 1, -s], [0.2, 1, 0]],)

        x = np.array([-0.361, 0.654], requires_grad=True)
        dev = qp.device("flagquantum.qubit", wires=2)

        with qp.queuing.AnnotatedQueue() as q:
            qp.RX(x[0], wires=0)
            RX(x[1], wires=0)
            qp.expval(qp.PauliZ(0))

        tape = qp.tape.QuantumScript.from_queue(q)
        tapes, fn = qp.gradients.param_shift(tape)

        # Unshifted tapes always are first within the tapes created for one operation;
        # They are not batched together because we trust operation recipes to be condensed already
        expected_shifts = [[0, 0], [s, 0], [-s, 0], [0, s], [0, -s]]
        assert len(tapes) == 5
        for tape, expected in zip(tapes, expected_shifts):
            assert tape.operations[0].data[0] == x[0] + expected[0]
            assert tape.operations[1].data[0] == x[1] + expected[1]

        grad = fn(dev.execute(tapes))
        exp = np.stack([-np.sin(x[0] + x[1]), -np.sin(x[0] + x[1]) + 0.2 * np.cos(x[0] + x[1])])
        assert len(grad) == len(exp)
        for (
            a,
            b,
        ) in zip(grad, exp):
            assert np.allclose(a, b)


    def test_independent_parameters_analytic(self):
        """Test the case where expectation values are independent of some parameters. For those
        parameters, the gradient should be evaluated to zero without executing the device."""
        dev = qp.device("flagquantum.qubit", wires=2)

        with qp.queuing.AnnotatedQueue() as q1:
            qp.RX(1.0, wires=[0])
            qp.RX(1.0, wires=[1])
            qp.expval(qp.PauliZ(0))

        tape1 = qp.tape.QuantumScript.from_queue(q1)
        with qp.queuing.AnnotatedQueue() as q2:
            qp.RX(1.0, wires=[0])
            qp.RX(1.0, wires=[1])
            qp.expval(qp.PauliZ(1))

        tape2 = qp.tape.QuantumScript.from_queue(q2)
        tapes, fn = qp.gradients.param_shift(tape1)
        with qp.Tracker(dev) as tracker:
            j1 = fn(dev.execute(tapes))

        # We should only be executing the device twice: Two shifted evaluations to differentiate
        # one parameter overall, as the other parameter does not impact the returned measurement.

        assert tracker.totals["executions"] == 2

        tapes, fn = qp.gradients.param_shift(tape2)
        j2 = fn(dev.execute(tapes))

        exp = -np.sin(1)

        assert np.allclose(j1[0], exp)
        assert np.allclose(j1[1], 0)
        assert np.allclose(j2[0], 0)
        assert np.allclose(j2[1], exp)


    def test_grad_recipe_parameter_dependent(self):
        """Test that an operation with a gradient recipe that depends on
        its instantiated parameter values works correctly within the parameter
        shift rule. Also tests that `grad_recipe` supersedes `parameter_frequencies`.
        """

        x = np.array(0.654, requires_grad=True)
        dev = qp.device("flagquantum.qubit", wires=2)

        with qp.queuing.AnnotatedQueue() as q:
            RX_par_dep_recipe(x, wires=0)
            qp.expval(qp.PauliZ(0))

        tape = qp.tape.QuantumScript.from_queue(q)
        tapes, fn = qp.gradients.param_shift(tape)

        assert len(tapes) == 2
        assert [t.batch_size for t in tapes] == [None, None]
        assert qp.math.allclose(tapes[0].operations[0].data[0], 0)
        assert qp.math.allclose(tapes[1].operations[0].data[0], 2 * x)

        grad = fn(dev.execute(tapes))
        assert np.allclose(grad, -np.sin(x))


class TestParamShiftWithBroadcasted:
    """Tests for the `param_shift` transform on already broadcasted tapes.
    The tests for `param_shift` using broadcasting itself can be found
    further below."""


    @pytest.mark.skip(reason="Applying gradient transforms to broadcasted tapes is disallowed")
    @pytest.mark.parametrize("dim", [1, 3])
    @pytest.mark.parametrize("pos", [0, 1])
    def test_with_single_trainable_parameter_broadcasted(self, dim, pos):
        """Test that the parameter-shift transform works with a tape that has
        one of its parameters broadcasted already."""
        x = np.array([0.23, 9.1, 2.3])
        x = x[:dim]
        y = -0.654
        if pos == 1:
            x, y = y, x

        with qp.queuing.AnnotatedQueue() as q:
            qp.RX(x, wires=[0])
            qp.RY(y, wires=[0])  # does not have any impact on the expval
            qp.expval(qp.PauliZ(0))

        tape = qp.tape.QuantumScript.from_queue(q)
        assert tape.batch_size == dim
        tapes, fn = qp.gradients.param_shift(tape, argnum=[0, 1])
        assert len(tapes) == 4
        assert np.allclose([t.batch_size for t in tapes], dim)

        dev = qp.device("flagquantum.qubit", wires=2)
        res = fn(dev.execute(tapes))
        assert isinstance(res, tuple)
        assert len(res) == 2

        assert res[0].shape == (dim,)
        assert res[1].shape == (dim,)


    @pytest.mark.skip(reason="Applying gradient transforms to broadcasted tapes is disallowed")
    @pytest.mark.parametrize("argnum", [(0, 2), (0, 1), (1,), (2,)])
    @pytest.mark.parametrize("dim", [1, 3])
    def test_with_multiple_parameters_broadcasted(self, dim, argnum):
        """Test that the parameter-shift transform works with a tape that has
        multiple of its parameters broadcasted already."""
        x, y = np.array([[0.23, 9.1, 2.3], [0.2, 1.2, -0.6]])[:, :dim]
        z = -0.654

        with qp.queuing.AnnotatedQueue() as q:
            qp.RX(x, wires=[0])
            qp.RZ(z, wires=[0])
            qp.RY(y, wires=[0])  # does not have any impact on the expval
            qp.expval(qp.PauliZ(0))

        tape = qp.tape.QuantumScript.from_queue(q)
        assert tape.batch_size == dim
        tapes, fn = qp.gradients.param_shift(tape, argnum=argnum)
        assert len(tapes) == 2 * len(argnum)
        assert np.allclose([t.batch_size for t in tapes], dim)

        dev = qp.device("flagquantum.qubit", wires=2)
        res = fn(dev.execute(tapes))
        assert isinstance(res, tuple)
        assert len(res) == 3

        assert res[0].shape == res[1].shape == res[2].shape == (dim,)


    @pytest.mark.parametrize("dim", [1, 3])
    @pytest.mark.parametrize("pos", [0, 1])
    def test_with_single_nontrainable_parameter_broadcasted(self, dim, pos):
        """Test that the parameter-shift transform works with a tape that has
        one of its nontrainable parameters broadcasted."""
        x = np.array([0.23, 9.1, 2.3])
        x = x[:dim]
        y = -0.654
        if pos == 1:
            x, y = y, x

        with qp.queuing.AnnotatedQueue() as q:
            qp.RX(x, wires=[0])
            qp.RY(y, wires=[0])  # does not have any impact on the expval
            qp.expval(qp.PauliZ(0))

        tape = qp.tape.QuantumScript.from_queue(q)
        tape.trainable_params = [1 - pos]
        assert tape.batch_size == dim
        tapes, fn = qp.gradients.param_shift(tape, argnum=[0])
        assert len(tapes) == 2
        assert np.allclose([t.batch_size for t in tapes], dim)

        dev = qp.device("flagquantum.qubit", wires=2)
        res = fn(dev.execute(tapes))
        assert res.shape == (dim,)


class TestParamShiftUsingBroadcasting:
    """Tests for the `param_shift` function using broadcasting.
    The tests for `param_shift` on already broadcasted tapes can be found above."""


    def test_independent_parameter(self, mocker):
        """Test that an independent parameter is skipped during the Jacobian computation."""
        spy = mocker.spy(qp.gradients.parameter_shift, "expval_param_shift")

        with qp.queuing.AnnotatedQueue() as q:
            qp.RX(0.543, wires=[0])
            qp.RY(-0.654, wires=[1])  # does not have any impact on the expval
            qp.expval(qp.PauliZ(0))

        tape = qp.tape.QuantumScript.from_queue(q)
        dev = qp.device("flagquantum.qubit", wires=2)
        tapes, fn = qp.gradients.param_shift(tape, broadcast=True)
        assert len(tapes) == 1
        assert tapes[0].batch_size == 2

        res = fn(dev.execute(tapes))
        assert len(res) == 2
        assert res[0].shape == ()
        assert res[1].shape == ()

        # only called for parameter 0
        assert spy.call_args[0][0:2] == (tape, [0])


    def test_independent_parameters_analytic(self):
        """Test the case where expectation values are independent of some parameters. For those
        parameters, the gradient should be evaluated to zero without executing the device."""
        dev = qp.device("flagquantum.qubit")

        with qp.queuing.AnnotatedQueue() as q1:
            qp.RX(1.0, wires=[0])
            qp.RX(1.0, wires=[1])
            qp.expval(qp.PauliZ(0))

        tape1 = qp.tape.QuantumScript.from_queue(q1)
        with qp.queuing.AnnotatedQueue() as q2:
            qp.RX(1.0, wires=[0])
            qp.RX(1.0, wires=[1])
            qp.expval(qp.PauliZ(1))

        tape2 = qp.tape.QuantumScript.from_queue(q2)
        tapes, fn = qp.gradients.param_shift(tape1, broadcast=True)
        with qp.Tracker(dev) as tracker:
            j1 = fn(dev.execute(tapes))

        # We should only be executing the device to differentiate 1 parameter
        # (1 broadcasted execution)

        assert tracker.totals["executions"] == 2
        assert tracker.totals["simulations"] == 1

        tapes, fn = qp.gradients.param_shift(tape2, broadcast=True)
        j2 = fn(dev.execute(tapes))

        exp = -np.sin(1)

        assert np.allclose(j1[0], exp)
        assert np.allclose(j1[1], 0)
        assert np.allclose(j2[0], 0)
        assert np.allclose(j2[1], exp)


    def test_grad_recipe_parameter_dependent(self):
        """Test that an operation with a gradient recipe that depends on
        its instantiated parameter values works correctly within the parameter
        shift rule. Also tests that grad_recipes supersedes parameter_frequencies.
        """

        class NewRX(RX_par_dep_recipe):  # pylnit: disable=too-few-public-methods

            @property
            def parameter_frequencies(self):
                raise qp.operation.ParameterFrequenciesUndefinedError

        x = np.array(0.654, requires_grad=True)
        dev = qp.device("flagquantum.qubit", wires=2)

        with qp.queuing.AnnotatedQueue() as q:
            NewRX(x, wires=0)
            qp.expval(qp.PauliZ(0))

        tape = qp.tape.QuantumScript.from_queue(q)
        tapes, fn = qp.gradients.param_shift(tape, broadcast=True)

        assert len(tapes) == 1
        assert tapes[0].batch_size == 2
        assert qp.math.allclose(tapes[0].operations[0].data[0], [0, 2 * x])

        grad = fn(dev.execute(tapes))
        assert np.allclose(grad, -np.sin(x))


class TestParameterShiftRule:  # pylint: disable=too-many-public-methods
    """Tests for the parameter shift implementation"""


    @pytest.mark.parametrize("theta", np.linspace(-2 * np.pi, 2 * np.pi, 7))
    @pytest.mark.parametrize("shift", [np.pi / 2, 0.3, np.sqrt(2)])
    @pytest.mark.parametrize("G", [qp.RX, qp.RY, qp.RZ, qp.PhaseShift])
    def test_pauli_rotation_gradient(self, mocker, G, theta, shift, tol):
        """Tests that the automatic gradients of Pauli rotations are correct."""

        spy = mocker.spy(qp.gradients.parameter_shift, "_get_operation_recipe")
        dev = qp.device("flagquantum.qubit", wires=1)

        with qp.queuing.AnnotatedQueue() as q:
            qp.StatePrep(np.array([1.0, -1.0], requires_grad=False) / np.sqrt(2), wires=0)
            G(theta, wires=[0])
            qp.expval(qp.PauliZ(0))

        tape = qp.tape.QuantumScript.from_queue(q)
        tape.trainable_params = {1}

        tapes, fn = qp.gradients.param_shift(tape, shifts=[(shift,)])
        assert len(tapes) == 2

        autograd_val = fn(dev.execute(tapes))

        tape_fwd = tape.bind_new_parameters([theta + np.pi / 2], [1])
        tape_bwd = tape.bind_new_parameters([theta - np.pi / 2], [1])

        manualgrad_val = np.subtract(*dev.execute([tape_fwd, tape_bwd])) / 2
        assert np.allclose(autograd_val, manualgrad_val, atol=tol, rtol=0)

        assert isinstance(autograd_val, np.ndarray)
        assert autograd_val.shape == ()

        assert spy.call_args[1]["shifts"] == (shift,)

        tapes, fn = qp.gradients.finite_diff(tape)
        numeric_val = fn(dev.execute(tapes))
        assert np.allclose(autograd_val, numeric_val, atol=tol, rtol=0)


    @pytest.mark.parametrize("theta", np.linspace(-2 * np.pi, 2 * np.pi, 7))
    @pytest.mark.parametrize("shift", [np.pi / 2, 0.3, np.sqrt(2)])
    def test_Rot_gradient(self, mocker, theta, shift, tol):
        """Tests that the automatic gradient of an arbitrary Euler-angle-parametrized gate is correct."""
        spy = mocker.spy(qp.gradients.parameter_shift, "_get_operation_recipe")
        dev = qp.device("flagquantum.qubit", wires=1)
        params = np.array([theta, theta**3, np.sqrt(2) * theta])

        with qp.queuing.AnnotatedQueue() as q:
            qp.StatePrep(np.array([1.0, -1.0], requires_grad=False) / np.sqrt(2), wires=0)
            qp.Rot(*params, wires=[0])
            qp.expval(qp.PauliZ(0))

        tape = qp.tape.QuantumScript.from_queue(q)
        tape.trainable_params = {1, 2, 3}

        tapes, fn = qp.gradients.param_shift(tape, shifts=[(shift,)] * 3)
        num_params = len(tape.trainable_params)
        assert len(tapes) == 2 * num_params

        autograd_val = fn(dev.execute(tapes))
        assert isinstance(autograd_val, tuple)
        assert len(autograd_val) == num_params

        manualgrad_val = []
        for idx in list(np.ndindex(*params.shape)):
            s = np.zeros_like(params)
            s[idx] += np.pi / 2

            tape = tape.bind_new_parameters(params + s, [1, 2, 3])
            forward = dev.execute(tape)

            tape = tape.bind_new_parameters(params - s, [1, 2, 3])
            backward = dev.execute(tape)

            component = (forward - backward) / 2
            manualgrad_val.append(component)

        assert len(autograd_val) == len(manualgrad_val)

        for a_val, m_val in zip(autograd_val, manualgrad_val):
            assert np.allclose(a_val, m_val, atol=tol, rtol=0)
            assert spy.call_args[1]["shifts"] == (shift,)

        tapes, fn = qp.gradients.finite_diff(tape)
        numeric_val = fn(dev.execute(tapes))
        for a_val, n_val in zip(autograd_val, numeric_val):
            assert np.allclose(a_val, n_val, atol=tol, rtol=0)


    @pytest.mark.parametrize("G", [qp.CRX, qp.CRY, qp.CRZ])
    def test_controlled_rotation_gradient(self, G, tol):
        """Test gradient of controlled rotation gates"""
        dev = qp.device("flagquantum.qubit", wires=2)
        b = 0.123

        with qp.queuing.AnnotatedQueue() as q:
            qp.StatePrep(np.array([1.0, -1.0], requires_grad=False) / np.sqrt(2), wires=0)
            G(b, wires=[0, 1])
            qp.expval(qp.PauliX(0))

        tape = qp.tape.QuantumScript.from_queue(q)
        tape.trainable_params = {1}

        res = dev.execute(tape)
        assert np.allclose(res, -np.cos(b / 2), atol=tol, rtol=0)

        tapes, fn = qp.gradients.param_shift(tape)
        grad = fn(dev.execute(tapes))
        expected = np.sin(b / 2) / 2
        assert np.allclose(grad, expected, atol=tol, rtol=0)

        tapes, fn = qp.gradients.finite_diff(tape)
        numeric_val = fn(dev.execute(tapes))
        assert np.allclose(grad, numeric_val, atol=tol, rtol=0)


    @pytest.mark.parametrize("theta", np.linspace(-2 * np.pi, np.pi, 7))
    def test_CRot_gradient(self, theta, tol):
        """Tests that the automatic gradient of an arbitrary controlled Euler-angle-parametrized
        gate is correct."""
        dev = qp.device("flagquantum.qubit", wires=2)
        a, b, c = np.array([theta, theta**3, np.sqrt(2) * theta])

        with qp.queuing.AnnotatedQueue() as q:
            qp.StatePrep(np.array([1.0, -1.0], requires_grad=False) / np.sqrt(2), wires=0)
            qp.CRot(a, b, c, wires=[0, 1])
            qp.expval(qp.PauliX(0))

        tape = qp.tape.QuantumScript.from_queue(q)
        tape.trainable_params = {1, 2, 3}

        res = dev.execute(tape)
        expected = -np.cos(b / 2) * np.cos(0.5 * (a + c))
        assert np.allclose(res, expected, atol=tol, rtol=0)

        tapes, fn = qp.gradients.param_shift(tape)
        assert len(tapes) == 4 * len(tape.trainable_params)

        grad = fn(dev.execute(tapes))
        expected = np.array(
            [
                0.5 * np.cos(b / 2) * np.sin(0.5 * (a + c)),
                0.5 * np.sin(b / 2) * np.cos(0.5 * (a + c)),
                0.5 * np.cos(b / 2) * np.sin(0.5 * (a + c)),
            ]
        )
        assert isinstance(grad, tuple)
        assert len(grad) == 3
        for idx, g in enumerate(grad):
            assert np.allclose(g, expected[idx], atol=tol, rtol=0)

        tapes, fn = qp.gradients.finite_diff(tape)
        numeric_val = fn(dev.execute(tapes))
        for idx, g in enumerate(grad):
            assert np.allclose(g, numeric_val[idx], atol=tol, rtol=0)


    def test_gradients_agree_finite_differences(self, tol):
        """Tests that the parameter-shift rule agrees with the first and second
        order finite differences"""
        params = np.array([0.1, -1.6, np.pi / 5])

        with qp.queuing.AnnotatedQueue() as q:
            qp.RX(params[0], wires=[0])
            qp.CNOT(wires=[0, 1])
            qp.RY(-1.6, wires=[0])
            qp.RY(params[1], wires=[1])
            qp.CNOT(wires=[1, 0])
            qp.RX(params[2], wires=[0])
            qp.CNOT(wires=[0, 1])
            qp.expval(qp.PauliZ(0))

        tape = qp.tape.QuantumScript.from_queue(q)
        tape.trainable_params = {0, 2, 3}
        dev = qp.device("flagquantum.qubit", wires=2)

        grad_F1 = grad_fn(tape, dev, fn=qp.gradients.finite_diff, approx_order=1)
        grad_F2 = grad_fn(tape, dev, fn=qp.gradients.finite_diff, approx_order=2, strategy="center")
        grad_A = grad_fn(tape, dev)

        # gradients computed with different methods must agree
        assert np.allclose(grad_A, grad_F1, atol=tol, rtol=0)
        assert np.allclose(grad_A, grad_F2, atol=tol, rtol=0)


    def test_variance_gradients_agree_finite_differences(self, tol):
        """Tests that the variance parameter-shift rule agrees with the first and second
        order finite differences"""
        params = np.array([0.1, -1.6, np.pi / 5])

        with qp.queuing.AnnotatedQueue() as q:
            qp.RX(params[0], wires=[0])
            qp.CNOT(wires=[0, 1])
            qp.RY(-1.6, wires=[0])
            qp.RY(params[1], wires=[1])
            qp.CNOT(wires=[1, 0])
            qp.RX(params[2], wires=[0])
            qp.CNOT(wires=[0, 1])
            qp.expval(qp.PauliZ(0))
            qp.var(qp.PauliZ(0) @ qp.PauliX(1))

        tape = qp.tape.QuantumScript.from_queue(q)
        tape.trainable_params = {0, 2, 3}
        dev = qp.device("flagquantum.qubit", wires=2)

        grad_F1 = grad_fn(tape, dev, fn=qp.gradients.finite_diff, approx_order=1)
        grad_F2 = grad_fn(tape, dev, fn=qp.gradients.finite_diff, approx_order=2, strategy="center")
        grad_A = grad_fn(tape, dev)

        # gradients computed with different methods must agree
        for idx1, _grad_A in enumerate(grad_A):
            for idx2, g in enumerate(_grad_A):
                assert np.allclose(g, grad_F1[idx1][idx2], atol=tol, rtol=0)
                assert np.allclose(g, grad_F2[idx1][idx2], atol=tol, rtol=0)


    @pytest.mark.autograd
    def test_fallback(self, mocker, tol):
        """Test that fallback gradient functions are correctly used"""
        spy = mocker.spy(qp.gradients, "finite_diff")
        dev = qp.device("flagquantum.qubit", wires=3)
        x = 0.543
        y = -0.654

        params = np.array([x, y], requires_grad=True)

        def cost_fn(params):
            with qp.queuing.AnnotatedQueue() as q:
                qp.RX(params[0], wires=[0])
                RY_with_F(params[1], wires=[1])
                qp.CNOT(wires=[0, 1])
                qp.expval(qp.PauliZ(0))
                qp.var(qp.PauliX(1))
                qp.expval(qp.PauliZ(2))

            tape = qp.tape.QuantumScript.from_queue(q)
            tapes, fn = param_shift(tape, fallback_fn=qp.gradients.finite_diff)
            assert len(tapes) == 5

            # check that the fallback method was called for the specified argnums
            spy.assert_called()
            assert spy.call_args[1]["argnum"] == {1}

            return fn(dev.execute(tapes))

        res = cost_fn(params)

        assert isinstance(res, tuple)

        assert len(res) == 3

        for r in res:
            assert isinstance(r, tuple)
            assert len(r) == 2

            assert isinstance(r[0], np.ndarray)
            assert r[0].shape == ()
            assert isinstance(r[1], np.ndarray)
            assert r[1].shape == ()

        expected = np.array([[-np.sin(x), 0], [0, -2 * np.cos(y) * np.sin(y)], [0, 0]])
        assert np.allclose(res, expected, atol=tol, rtol=0)


    @pytest.mark.autograd
    def test_fallback_single_meas(self, mocker):
        """Test that fallback gradient functions are correctly used for a single measurement."""
        spy = mocker.spy(qp.gradients, "finite_diff")
        dev = qp.device("flagquantum.qubit", wires=2)
        x = 0.543
        y = -0.654

        params = np.array([x, y], requires_grad=True)

        def cost_fn(params):
            with qp.queuing.AnnotatedQueue() as q:
                qp.RX(params[0], wires=[0])
                RX_with_F(params[1], wires=[0])
                qp.expval(qp.PauliZ(0))

            tape = qp.tape.QuantumScript.from_queue(q)
            tapes, fn = param_shift(tape, fallback_fn=qp.gradients.finite_diff)
            assert len(tapes) == 4

            # check that the fallback method was called for the specified argnums
            spy.assert_called()
            assert spy.call_args[1]["argnum"] == {1}

            return fn(dev.execute(tapes))

        res = cost_fn(params)

        assert isinstance(res, tuple)
        assert len(res) == 2

        for r in res:
            assert isinstance(r, np.ndarray)
            assert r.shape == ()

        expval_expected = [-np.sin(x + y), -np.sin(x + y)]
        assert np.allclose(res[0], expval_expected[0])
        assert np.allclose(res[1], expval_expected[1])


    @pytest.mark.autograd
    @pytest.mark.parametrize("RX, RY, argnum", [(RX_with_F, qp.RY, 0), (qp.RX, RY_with_F, 1)])
    def test_fallback_probs(self, RX, RY, argnum, mocker):
        """Test that fallback gradient functions are correctly used with probs"""
        spy = mocker.spy(qp.gradients, "finite_diff")
        dev = qp.device("flagquantum.qubit", wires=2)
        x = 0.543
        y = -0.654

        params = np.array([x, y], requires_grad=True)

        def cost_fn(params):
            with qp.queuing.AnnotatedQueue() as q:
                RX(params[0], wires=[0])
                RY(params[1], wires=[1])
                qp.CNOT(wires=[0, 1])
                qp.expval(qp.PauliZ(0))
                qp.probs(wires=[0, 1])

            tape = qp.tape.QuantumScript.from_queue(q)
            tapes, fn = param_shift(tape, fallback_fn=qp.gradients.finite_diff)
            assert len(tapes) == 4

            # check that the fallback method was called for the specified argnums
            spy.assert_called()
            assert spy.call_args[1]["argnum"] == {argnum}

            return fn(dev.execute(tapes))

        res = cost_fn(params)

        assert isinstance(res, tuple)

        assert len(res) == 2

        expval_res = res[0]
        assert isinstance(expval_res, tuple)
        assert len(expval_res) == 2

        for param_r in expval_res:
            assert isinstance(param_r, np.ndarray)
            assert param_r.shape == ()

        probs_res = res[1]
        assert isinstance(probs_res, tuple)
        assert len(probs_res) == 2
        for param_r in probs_res:
            assert isinstance(param_r, np.ndarray)
            assert param_r.shape == (4,)

        expval_expected = [-2 * np.sin(x) / 2, 0]
        probs_expected = (
            np.array(
                [
                    [
                        -(np.cos(y / 2) ** 2 * np.sin(x)),
                        -(np.cos(x / 2) ** 2 * np.sin(y)),
                    ],
                    [
                        -(np.sin(x) * np.sin(y / 2) ** 2),
                        (np.cos(x / 2) ** 2 * np.sin(y)),
                    ],
                    [
                        (np.sin(x) * np.sin(y / 2) ** 2),
                        (np.sin(x / 2) ** 2 * np.sin(y)),
                    ],
                    [
                        (np.cos(y / 2) ** 2 * np.sin(x)),
                        -(np.sin(x / 2) ** 2 * np.sin(y)),
                    ],
                ]
            )
            / 2
        )

        # Expvals
        assert np.allclose(res[0][0], expval_expected[0])
        assert np.allclose(res[0][1], expval_expected[1])

        # Probs
        assert np.allclose(res[1][0], probs_expected[:, 0])
        assert np.allclose(res[1][1], probs_expected[:, 1])


    @pytest.mark.autograd
    def test_all_fallback(self, mocker, tol):
        """Test that *only* the fallback logic is called if no parameters
        support the parameter-shift rule"""
        spy_fd = mocker.spy(qp.gradients, "finite_diff")
        spy_ps = mocker.spy(qp.gradients.parameter_shift, "expval_param_shift")

        dev = qp.device("flagquantum.qubit", wires=2)
        x = 0.543
        y = -0.654

        with qp.queuing.AnnotatedQueue() as q:
            RX_with_F(x, wires=[0])
            RY_with_F(y, wires=[1])
            qp.CNOT(wires=[0, 1])
            qp.expval(qp.PauliZ(0) @ qp.PauliX(1))

        tape = qp.tape.QuantumScript.from_queue(q)
        tapes, fn = param_shift(tape, fallback_fn=qp.gradients.finite_diff)
        assert len(tapes) == 1 + 2

        # check that the fallback method was called for all argnums
        spy_fd.assert_called()
        spy_ps.assert_not_called()

        res = fn(dev.execute(tapes))

        assert isinstance(res, tuple)
        assert res[0].shape == ()
        assert res[1].shape == ()

        expected = np.array([[-np.sin(y) * np.sin(x), np.cos(y) * np.cos(x)]])
        assert np.allclose(res, expected, atol=tol, rtol=0)


    def test_single_expectation_value(self, tol):
        """Tests correct output shape and evaluation for a tape
        with a single expval output"""
        dev = qp.device("flagquantum.qubit", wires=2)
        x = 0.543
        y = -0.654

        with qp.queuing.AnnotatedQueue() as q:
            qp.RX(x, wires=[0])
            qp.RY(y, wires=[1])
            qp.CNOT(wires=[0, 1])
            qp.expval(qp.PauliZ(0) @ qp.PauliX(1))

        tape = qp.tape.QuantumScript.from_queue(q)
        tapes, fn = qp.gradients.param_shift(tape)
        assert len(tapes) == 4

        res = fn(dev.execute(tapes))
        assert len(res) == 2
        assert not isinstance(res[0], tuple)
        assert not isinstance(res[1], tuple)

        expected = np.array([-np.sin(y) * np.sin(x), np.cos(y) * np.cos(x)])
        assert np.allclose(res[0], expected[0], atol=tol, rtol=0)
        assert np.allclose(res[1], expected[1], atol=tol, rtol=0)


    @pytest.mark.parametrize(
        "par", [0, 1, 2, 3, np.int8(1), np.int16(1), np.int32(1), np.int64(1)]
    )  # integers, zero
    def test_integer_parameters(self, tol, par):
        """Test that the gradient of the RY gate matches the exact analytic formula."""
        dev = qp.device("flagquantum.qubit", wires=2)

        tape = qp.tape.QuantumScript([qp.RY(par, wires=[0])], [qp.expval(qp.PauliX(0))])
        tape.trainable_params = {0}

        # gradients
        exact = np.cos(par)
        gtapes, fn = qp.gradients.param_shift(tape)
        grad_PS = fn(qp.execute(gtapes, dev, diff_method=None))

        # different methods must agree
        assert np.allclose(grad_PS, exact, atol=tol, rtol=0)


    def test_multiple_expectation_values(self, tol):
        """Tests correct output shape and evaluation for a tape
        with multiple expval outputs"""
        dev = qp.device("flagquantum.qubit", wires=2)
        x = 0.543
        y = -0.654

        with qp.queuing.AnnotatedQueue() as q:
            qp.RX(x, wires=[0])
            qp.RY(y, wires=[1])
            qp.CNOT(wires=[0, 1])
            qp.expval(qp.PauliZ(0))
            qp.expval(qp.PauliX(1))

        tape = qp.tape.QuantumScript.from_queue(q)
        tapes, fn = qp.gradients.param_shift(tape)
        assert len(tapes) == 4

        res = fn(dev.execute(tapes))
        assert len(res) == 2
        assert len(res[0]) == 2
        assert len(res[1]) == 2

        expected = np.array([[-np.sin(x), 0], [0, np.cos(y)]])
        assert np.allclose(res[0], expected[0], atol=tol, rtol=0)
        assert np.allclose(res[1], expected[1], atol=tol, rtol=0)


    def test_var_expectation_values(self, tol):
        """Tests correct output shape and evaluation for a tape
        with expval and var outputs"""
        dev = qp.device("flagquantum.qubit", wires=2)
        x = 0.543
        y = -0.654

        with qp.queuing.AnnotatedQueue() as q:
            qp.RX(x, wires=[0])
            qp.RY(y, wires=[1])
            qp.CNOT(wires=[0, 1])
            qp.expval(qp.PauliZ(0))
            qp.var(qp.PauliX(1))

        tape = qp.tape.QuantumScript.from_queue(q)
        tapes, fn = qp.gradients.param_shift(tape)
        assert len(tapes) == 5

        res = fn(dev.execute(tapes))
        assert len(res) == 2
        assert len(res[0]) == 2
        assert len(res[1]) == 2

        expected = np.array([[-np.sin(x), 0], [0, -2 * np.cos(y) * np.sin(y)]])

        for a, e in zip(res, expected):
            assert np.allclose(np.squeeze(np.stack(a)), e, atol=tol, rtol=0)


    def test_prob_expectation_values(self):
        """Tests correct output shape and evaluation for a tape
        with prob and expval outputs"""

        dev = qp.device("flagquantum.qubit", wires=2)
        x = 0.543
        y = -0.654

        with qp.queuing.AnnotatedQueue() as q:
            qp.RX(x, wires=[0])
            qp.RY(y, wires=[1])
            qp.CNOT(wires=[0, 1])
            qp.expval(qp.PauliZ(0))
            qp.probs(wires=[0, 1])

        tape = qp.tape.QuantumScript.from_queue(q)
        tapes, fn = qp.gradients.param_shift(tape)
        assert len(tapes) == 4

        res = fn(dev.execute(tapes))
        assert len(res) == 2

        for r in res:
            assert len(r) == 2

        expval_expected = [-2 * np.sin(x) / 2, 0]
        probs_expected = (
            np.array(
                [
                    [
                        -(np.cos(y / 2) ** 2 * np.sin(x)),
                        -(np.cos(x / 2) ** 2 * np.sin(y)),
                    ],
                    [
                        -(np.sin(x) * np.sin(y / 2) ** 2),
                        (np.cos(x / 2) ** 2 * np.sin(y)),
                    ],
                    [
                        (np.sin(x) * np.sin(y / 2) ** 2),
                        (np.sin(x / 2) ** 2 * np.sin(y)),
                    ],
                    [
                        (np.cos(y / 2) ** 2 * np.sin(x)),
                        -(np.sin(x / 2) ** 2 * np.sin(y)),
                    ],
                ]
            )
            / 2
        )

        # Expvals
        assert np.allclose(res[0][0], expval_expected[0])
        assert np.allclose(res[0][1], expval_expected[1])

        # Probs
        assert np.allclose(res[1][0], probs_expected[:, 0])
        assert np.allclose(res[1][1], probs_expected[:, 1])


    def test_involutory_variance_single_param(self, tol):
        """Tests qubit observables that are involutory with a single trainable param"""
        dev = qp.device("flagquantum.qubit", wires=1)
        a = 0.54

        with qp.queuing.AnnotatedQueue() as q:
            qp.RX(a, wires=0)
            qp.var(qp.PauliZ(0))

        tape = qp.tape.QuantumScript.from_queue(q)
        tape.trainable_params = {0}

        res = dev.execute(tape)
        expected = 1 - np.cos(a) ** 2
        assert np.allclose(res, expected, atol=tol, rtol=0)

        # circuit jacobians
        tapes, fn = qp.gradients.param_shift(tape)
        gradA = fn(dev.execute(tapes))
        assert isinstance(gradA, np.ndarray)
        assert gradA.shape == ()
        assert len(tapes) == 1 + 2 * 1

        tapes, fn = qp.gradients.finite_diff(tape)
        gradF = fn(dev.execute(tapes))
        assert len(tapes) == 2

        expected = 2 * np.sin(a) * np.cos(a)
        assert gradF == pytest.approx(expected, abs=tol)
        assert gradA == pytest.approx(expected, abs=tol)


    def test_involutory_variance_multi_param(self, tol):
        """Tests qubit observables that are involutory with multiple trainable params"""
        dev = qp.device("flagquantum.qubit", wires=1)
        a = 0.34
        b = 0.20

        with qp.queuing.AnnotatedQueue() as q:
            qp.RX(a, wires=0)
            qp.RX(b, wires=0)
            qp.var(qp.PauliZ(0))

        tape = qp.tape.QuantumScript.from_queue(q)
        tape.trainable_params = {0, 1}

        res = dev.execute(tape)
        expected = 1 - np.cos(a + b) ** 2
        assert np.allclose(res, expected, atol=tol, rtol=0)

        # circuit jacobians
        tapes, fn = qp.gradients.param_shift(tape)
        gradA = fn(dev.execute(tapes))
        assert isinstance(gradA, tuple)

        assert isinstance(gradA[0], np.ndarray)
        assert gradA[0].shape == ()

        assert isinstance(gradA[1], np.ndarray)
        assert gradA[1].shape == ()

        assert len(tapes) == 1 + 2 * 2

        tapes, fn = qp.gradients.finite_diff(tape)
        gradF = fn(dev.execute(tapes))
        assert len(tapes) == 3

        expected = 2 * np.sin(a + b) * np.cos(a + b)
        assert gradF[0] == pytest.approx(expected, abs=tol)
        assert gradA[0] == pytest.approx(expected, abs=tol)

        assert gradF[1] == pytest.approx(expected, abs=tol)
        assert gradA[1] == pytest.approx(expected, abs=tol)


    def test_non_involutory_variance_single_param(self, tol):
        """Tests a qubit Hermitian observable that is not involutory with a single trainable parameter"""
        dev = qp.device("flagquantum.qubit", wires=1)
        A = np.array([[4, -1 + 6j], [-1 - 6j, 2]])
        a = 0.54

        with qp.queuing.AnnotatedQueue() as q:
            qp.RX(a, wires=0)
            qp.var(qp.Hermitian(A, 0))

        tape = qp.tape.QuantumScript.from_queue(q)
        tape.trainable_params = {0}

        res = dev.execute(tape)
        expected = (39 / 2) - 6 * np.sin(2 * a) + (35 / 2) * np.cos(2 * a)
        assert np.allclose(res, expected, atol=tol, rtol=0)

        # circuit jacobians
        tapes, fn = qp.gradients.param_shift(tape)
        gradA = fn(dev.execute(tapes))
        assert isinstance(gradA, np.ndarray)
        assert gradA.shape == ()
        assert len(tapes) == 1 + 4 * 1

        tapes, fn = qp.gradients.finite_diff(tape)
        gradF = fn(dev.execute(tapes))
        assert len(tapes) == 2

        expected = -35 * np.sin(2 * a) - 12 * np.cos(2 * a)
        assert gradA == pytest.approx(expected, abs=tol)
        assert gradF == pytest.approx(expected, abs=tol)


    def test_non_involutory_variance_multi_param(self, tol):
        """Tests a qubit Hermitian observable that is not involutory with multiple trainable parameters"""
        dev = qp.device("flagquantum.qubit", wires=1)
        A = np.array([[4, -1 + 6j], [-1 - 6j, 2]])
        a = 0.34
        b = 0.20

        with qp.queuing.AnnotatedQueue() as q:
            qp.RX(a, wires=0)
            qp.RX(b, wires=0)
            qp.var(qp.Hermitian(A, 0))

        tape = qp.tape.QuantumScript.from_queue(q)
        tape.trainable_params = {0, 1}

        res = dev.execute(tape)
        expected = (39 / 2) - 6 * np.sin(2 * (a + b)) + (35 / 2) * np.cos(2 * (a + b))
        assert np.allclose(res, expected, atol=tol, rtol=0)

        # circuit jacobians
        tapes, fn = qp.gradients.param_shift(tape)
        gradA = fn(dev.execute(tapes))
        assert isinstance(gradA, tuple)

        assert isinstance(gradA[0], np.ndarray)
        assert gradA[0].shape == ()

        assert isinstance(gradA[1], np.ndarray)
        assert gradA[1].shape == ()
        assert len(tapes) == 1 + 4 * 2

        tapes, fn = qp.gradients.finite_diff(tape)
        gradF = fn(dev.execute(tapes))
        assert len(tapes) == 3

        expected = -35 * np.sin(2 * (a + b)) - 12 * np.cos(2 * (a + b))
        assert gradA[0] == pytest.approx(expected, abs=tol)
        assert gradF[0] == pytest.approx(expected, abs=tol)

        assert gradA[1] == pytest.approx(expected, abs=tol)
        assert gradF[1] == pytest.approx(expected, abs=tol)


    def test_involutory_and_noninvolutory_variance_single_param(self, tol, seed):
        """Tests a qubit Hermitian observable that is not involutory alongside
        an involutory observable when there's a single trainable parameter."""
        dev = qp.device("flagquantum.qubit", wires=2, seed=seed)
        A = np.array([[4, -1 + 6j], [-1 - 6j, 2]])
        a = 0.54

        with qp.queuing.AnnotatedQueue() as q:
            qp.RX(a, wires=0)
            qp.RX(a, wires=1)
            qp.var(qp.PauliZ(0))
            qp.var(qp.Hermitian(A, 1))

        tape = qp.tape.QuantumScript.from_queue(q)
        # Note: only the first param is trainable
        tape.trainable_params = {0}

        res = dev.execute(tape)
        expected = [1 - np.cos(a) ** 2, (39 / 2) - 6 * np.sin(2 * a) + (35 / 2) * np.cos(2 * a)]
        assert np.allclose(res, expected, atol=tol, rtol=0)

        # circuit jacobians
        tapes, fn = qp.gradients.param_shift(tape)
        gradA = fn(dev.execute(tapes))
        assert len(tapes) == 1 + 4

        tapes, fn = qp.gradients.finite_diff(tape)
        gradF = fn(dev.execute(tapes))
        assert len(tapes) == 1 + 1

        expected = [2 * np.sin(a) * np.cos(a), 0]

        assert isinstance(gradA, tuple)
        assert len(gradA) == 2
        for param_res in gradA:
            assert isinstance(param_res, np.ndarray)
            assert param_res.shape == ()

        assert gradA[0] == pytest.approx(expected[0], abs=tol)
        assert gradA[1] == pytest.approx(expected[1], abs=tol)

        assert gradF[0] == pytest.approx(expected[0], abs=tol)
        assert gradF[1] == pytest.approx(expected[1], abs=tol)


    @pytest.mark.parametrize("ind", [0, 1])
    def test_var_and_probs_single_param(self, ind):
        """Tests a qubit Hermitian observable that is not involutory alongside an involutory observable and probs when
        there's one trainable parameter."""
        dev = qp.device("flagquantum.qubit", wires=4)
        A = np.array([[4, -1 + 6j], [-1 - 6j, 2]])
        a = 0.54

        x = 0.543
        y = -0.654

        with qp.queuing.AnnotatedQueue() as q:
            # Ops influencing var res
            qp.RX(a, wires=0)
            qp.RX(a, wires=1)

            # Ops influencing probs res
            qp.RX(x, wires=[2])
            qp.RY(y, wires=[3])
            qp.CNOT(wires=[2, 3])

            qp.var(qp.PauliZ(0))
            qp.var(qp.Hermitian(A, 1))

            qp.probs(wires=[2, 3])

        tape = qp.tape.QuantumScript.from_queue(q)
        tape.trainable_params = {ind}

        # circuit jacobians
        tapes, fn = qp.gradients.param_shift(tape)

        gradA = fn(dev.execute(tapes))

        assert isinstance(gradA, tuple)
        assert len(gradA) == 3
        assert gradA[0].shape == ()
        assert gradA[1].shape == ()
        assert gradA[2].shape == (4,)

        # Vars
        vars_expected = [2 * np.sin(a) * np.cos(a), -35 * np.sin(2 * a) - 12 * np.cos(2 * a)]
        assert isinstance(gradA[0], np.ndarray)
        assert np.allclose(gradA[0], vars_expected[0] if ind == 0 else 0)

        assert isinstance(gradA[1], np.ndarray)
        assert np.allclose(gradA[1], vars_expected[1] if ind == 1 else 0)

        # Probs
        assert isinstance(gradA[2], np.ndarray)
        assert np.allclose(gradA[2], 0)


    def test_var_and_probs_multi_params(self):
        """Tests a qubit Hermitian observable that is not involutory alongside an involutory observable and probs when
        there are more trainable parameters."""
        dev = qp.device("flagquantum.qubit", wires=4)
        A = np.array([[4, -1 + 6j], [-1 - 6j, 2]])
        a = 0.54

        x = 0.543
        y = -0.654

        with qp.queuing.AnnotatedQueue() as q:
            # Ops influencing var res
            qp.RX(a, wires=0)
            qp.RX(a, wires=1)

            # Ops influencing probs res
            qp.RX(x, wires=[2])
            qp.RY(y, wires=[3])
            qp.CNOT(wires=[2, 3])

            qp.var(qp.PauliZ(0))
            qp.var(qp.Hermitian(A, 1))

            qp.probs(wires=[2, 3])

        tape = qp.tape.QuantumScript.from_queue(q)
        tape.trainable_params = {0, 1, 2, 3}

        # circuit jacobians
        tapes, fn = qp.gradients.param_shift(tape)
        gradA = fn(dev.execute(tapes))

        assert isinstance(gradA, tuple)
        assert len(gradA) == 3
        var1_res = gradA[0]
        for param_res in var1_res:
            assert isinstance(param_res, np.ndarray)
            assert param_res.shape == ()

        var2_res = gradA[1]
        for param_res in var2_res:
            assert isinstance(param_res, np.ndarray)
            assert param_res.shape == ()

        probs_res = gradA[2]
        for param_res in probs_res:
            assert isinstance(param_res, np.ndarray)
            assert param_res.shape == (4,)

        # Vars
        vars_expected = [2 * np.sin(a) * np.cos(a), -35 * np.sin(2 * a) - 12 * np.cos(2 * a)]
        assert isinstance(gradA[0], tuple)
        assert np.allclose(gradA[0][0], vars_expected[0])
        assert np.allclose(gradA[0][1], 0)
        assert np.allclose(gradA[0][2], 0)
        assert np.allclose(gradA[0][3], 0)

        assert isinstance(gradA[1], tuple)
        assert np.allclose(gradA[1][0], 0)
        assert np.allclose(gradA[1][1], vars_expected[1])
        assert np.allclose(gradA[1][2], 0)
        assert np.allclose(gradA[1][3], 0)

        # Probs
        probs_expected = (
            np.array(
                [
                    [
                        -(np.cos(y / 2) ** 2 * np.sin(x)),
                        -(np.cos(x / 2) ** 2 * np.sin(y)),
                    ],
                    [
                        -(np.sin(x) * np.sin(y / 2) ** 2),
                        (np.cos(x / 2) ** 2 * np.sin(y)),
                    ],
                    [
                        (np.sin(x) * np.sin(y / 2) ** 2),
                        (np.sin(x / 2) ** 2 * np.sin(y)),
                    ],
                    [
                        (np.cos(y / 2) ** 2 * np.sin(x)),
                        -(np.sin(x / 2) ** 2 * np.sin(y)),
                    ],
                ]
            )
            / 2
        )
        assert isinstance(gradA[2], tuple)
        assert np.allclose(gradA[2][0], 0)
        assert np.allclose(gradA[2][1], 0)
        assert np.allclose(gradA[2][2], probs_expected[:, 0])
        assert np.allclose(gradA[2][3], probs_expected[:, 1])


    def test_expval_and_variance_single_param(self, tol):
        """Test an expectation value and the variance of involutory and non-involutory observables work well with a
        single trainable parameter"""
        dev = qp.device("flagquantum.qubit", wires=3)

        a = 0.54
        b = -0.423
        c = 0.123

        with qp.queuing.AnnotatedQueue() as q:
            qp.RX(a, wires=0)
            qp.RY(b, wires=1)
            qp.CNOT(wires=[1, 2])
            qp.RX(c, wires=2)
            qp.CNOT(wires=[0, 1])
            qp.var(qp.PauliZ(0))
            qp.expval(qp.PauliZ(1))
            qp.var(qp.PauliZ(2))

        tape = qp.tape.QuantumScript.from_queue(q)
        tape.trainable_params = {0}

        res = dev.execute(tape)
        expected = np.array(
            [
                np.sin(a) ** 2,
                np.cos(a) * np.cos(b),
                0.25 * (3 - 2 * np.cos(b) ** 2 * np.cos(2 * c) - np.cos(2 * b)),
            ]
        )

        assert isinstance(res, tuple)
        assert np.allclose(res, expected, atol=tol, rtol=0)

        # # circuit jacobians
        tapes, fn = qp.gradients.param_shift(tape)
        gradA = fn(dev.execute(tapes))

        tapes, fn = qp.gradients.finite_diff(tape)
        gradF = fn(dev.execute(tapes))

        expected = np.array([2 * np.cos(a) * np.sin(a), -np.cos(b) * np.sin(a), 0])
        assert isinstance(gradA, tuple)
        for a_comp, e_comp in zip(gradA, expected):
            assert isinstance(a_comp, np.ndarray)
            assert a_comp.shape == ()
            assert np.allclose(a_comp, e_comp, atol=tol, rtol=0)
        assert gradF == pytest.approx(expected, abs=tol)


    def test_expval_and_variance_multi_param(self, tol):
        """Test an expectation value and the variance of involutory and non-involutory observables work well with
        multiple trainable parameters"""
        dev = qp.device("flagquantum.qubit", wires=3)

        a = 0.54
        b = -0.423
        c = 0.123

        with qp.queuing.AnnotatedQueue() as q:
            qp.RX(a, wires=0)
            qp.RY(b, wires=1)
            qp.CNOT(wires=[1, 2])
            qp.RX(c, wires=2)
            qp.CNOT(wires=[0, 1])
            qp.var(qp.PauliZ(0))
            qp.expval(qp.PauliZ(1))
            qp.var(qp.PauliZ(2))

        tape = qp.tape.QuantumScript.from_queue(q)
        res = dev.execute(tape)
        expected = np.array(
            [
                np.sin(a) ** 2,
                np.cos(a) * np.cos(b),
                0.25 * (3 - 2 * np.cos(b) ** 2 * np.cos(2 * c) - np.cos(2 * b)),
            ]
        )

        assert isinstance(res, tuple)
        assert np.allclose(res, expected, atol=tol, rtol=0)

        # # circuit jacobians
        tapes, fn = qp.gradients.param_shift(tape)
        gradA = fn(dev.execute(tapes))

        tapes, fn = qp.gradients.finite_diff(tape)
        gradF = fn(dev.execute(tapes))

        expected = np.array(
            [
                [2 * np.cos(a) * np.sin(a), -np.cos(b) * np.sin(a), 0],
                [
                    0,
                    -np.cos(a) * np.sin(b),
                    0.5 * (2 * np.cos(b) * np.cos(2 * c) * np.sin(b) + np.sin(2 * b)),
                ],
                [0, 0, np.cos(b) ** 2 * np.sin(2 * c)],
            ]
        ).T
        assert isinstance(gradA, tuple)
        for a, e in zip(gradA, expected):
            for a_comp, e_comp in zip(a, e):
                assert isinstance(a_comp, np.ndarray)
                assert a_comp.shape == ()
                assert np.allclose(a_comp, e_comp, atol=tol, rtol=0)
        assert gradF == pytest.approx(expected, abs=tol)


    @pytest.mark.parametrize("state", [[1], [0, 1]])  # Basis state and state vector
    def test_projector_variance(self, state, tol):
        """Test that the variance of a projector is correctly returned"""
        dev = qp.device("flagquantum.qubit", wires=2)
        x, y = 0.765, -0.654

        with qp.queuing.AnnotatedQueue() as q:
            qp.RX(x, wires=0)
            qp.RY(y, wires=1)
            qp.CNOT(wires=[0, 1])
            qp.var(qp.Projector(state, wires=0) @ qp.PauliX(1))

        tape = qp.tape.QuantumScript.from_queue(q)
        tape.trainable_params = {0, 1}

        res = dev.execute(tape)
        expected = 0.25 * np.sin(x / 2) ** 2 * (3 + np.cos(2 * y) + 2 * np.cos(x) * np.sin(y) ** 2)
        assert np.allclose(res, expected, atol=tol, rtol=0)

        # # circuit jacobians
        tapes, fn = qp.gradients.param_shift(tape)
        gradA = fn(dev.execute(tapes))

        tapes, fn = qp.gradients.finite_diff(tape)
        gradF = fn(dev.execute(tapes))

        expected = np.array(
            [
                0.5 * np.sin(x) * (np.cos(x / 2) ** 2 + np.cos(2 * y) * np.sin(x / 2) ** 2),
                -2 * np.cos(y) * np.sin(x / 2) ** 4 * np.sin(y),
            ]
        )
        assert np.allclose(gradA, expected, atol=tol, rtol=0)
        assert gradF == pytest.approx(expected, abs=tol)


    @staticmethod
    def cost1(x):
        """Perform rotation and return a scalar expectation value."""
        qp.Rot(x[0], 0.3 * x[1], x[2], wires=0)
        return qp.expval(qp.PauliZ(0))


    @staticmethod
    def cost2(x):
        """Perform rotation and return an expectation value in a 1d array."""
        qp.Rot(*x, wires=0)
        return [qp.expval(qp.PauliZ(0))]


    @staticmethod
    def cost3(x):
        """Perform rotation and return two expectation value in a 1d array."""
        qp.Rot(*x, wires=0)
        return (qp.expval(qp.PauliZ(0)), qp.expval(qp.PauliZ(1)))


    @staticmethod
    def cost4(x):
        """Perform rotation and return probabilities."""
        qp.Rot(*x, wires=0)
        return qp.probs([0, 1])


    @staticmethod
    def cost5(x):
        """Perform rotation and return probabilities in a 2d object."""
        qp.Rot(*x, wires=0)
        return [qp.probs([0, 1])]


    @staticmethod
    def cost6(x):
        """Perform rotation and return two sets of probabilities in a 2d object."""
        qp.Rot(*x, wires=0)
        return (qp.probs([0, 1]), qp.probs([2, 3]))


    @staticmethod
    def cost7(x):
        """Perform rotation and return a scalar expectation value."""
        qp.RX(x, wires=0)
        return qp.expval(qp.PauliZ(0))


    @staticmethod
    def cost8(x):
        """Perform rotation and return an expectation value in a 1d array."""
        qp.RX(x, wires=0)
        return [qp.expval(qp.PauliZ(0))]


    @staticmethod
    def cost9(x):
        """Perform rotation and return two expectation value in a 1d array."""
        qp.RX(x, wires=0)
        return (qp.expval(qp.PauliZ(0)), qp.expval(qp.PauliZ(1)))


    costs_and_expected_expval_scalar = [
        (cost7, (), np.ndarray),
        (cost8, (1,), list),
        (cost9, (2,), tuple),
    ]


    @pytest.mark.parametrize("cost, exp_shape, exp_type", costs_and_expected_expval_scalar)
    def test_output_shape_matches_qnode_expval_scalar(self, cost, exp_shape, exp_type):
        """Test that the transform output shape matches that of the QNode for
        expectation values and a scalar parameter."""
        dev = qp.device("flagquantum.qubit", wires=4)

        x = np.array(0.419)
        circuit = qp.QNode(cost, dev)

        res_parshift = qp.gradients.param_shift(circuit)(x)

        assert isinstance(res_parshift, exp_type)
        assert np.array(res_parshift).shape == exp_shape


    costs_and_expected_expval = [
        (cost1, [3], np.ndarray),
        (cost2, [3], list),
        (cost3, [2, 3], tuple),
    ]


    @pytest.mark.parametrize("cost, exp_shape, exp_type", costs_and_expected_expval)
    def test_output_shape_matches_qnode_expval_array(self, cost, exp_shape, exp_type):
        """Test that the transform output shape matches that of the QNode for
        expectation values and an array-valued parameter."""
        dev = qp.device("flagquantum.qubit", wires=4)

        x = np.random.rand(3)
        circuit = qp.QNode(cost, dev)

        res = qp.gradients.param_shift(circuit)(x)

        assert isinstance(res, exp_type)
        if len(res) == 1:
            res = res[0]
        assert len(res) == exp_shape[0]

        if len(exp_shape) > 1:
            for r in res:
                assert isinstance(r, np.ndarray)
                assert len(r) == exp_shape[1]


    costs_and_expected_probs = [
        (cost4, [4, 3], np.ndarray),
        (cost5, [4, 3], list),
        (cost6, [2, 4, 3], tuple),
    ]


    @pytest.mark.parametrize("cost, exp_shape, exp_type", costs_and_expected_probs)
    def test_output_shape_matches_qnode_probs(self, cost, exp_shape, exp_type):
        """Test that the transform output shape matches that of the QNode."""
        dev = qp.device("flagquantum.qubit", wires=4)

        x = np.random.rand(3)
        circuit = qp.QNode(cost, dev)

        res_parshift = qp.gradients.param_shift(circuit)(x)

        # Check data types
        assert isinstance(res_parshift, exp_type)
        if len(exp_shape) > 1:
            for r in res_parshift:
                assert isinstance(r, np.ndarray)

        # Check shape, result can be put into a single array by assumption
        assert np.allclose(np.squeeze(np.array(res_parshift)).shape, exp_shape)


    def test_multi_measure_no_warning(self):
        """Test computing the gradient of a tape that contains multiple
        measurements omits no warnings."""
        import warnings

        dev = qp.device("flagquantum.qubit", wires=4)

        par1 = qp.numpy.array(0.3)
        par2 = qp.numpy.array(0.1)

        with qp.queuing.AnnotatedQueue() as q:
            qp.RY(par1, wires=0)
            qp.RX(par2, wires=1)
            qp.probs(wires=[1, 2])
            qp.expval(qp.PauliZ(0))

        tape = qp.tape.QuantumScript.from_queue(q)
        with warnings.catch_warnings(record=True) as record:
            tapes, fn = qp.gradients.param_shift(tape)
            fn(dev.execute(tapes))

        assert len(record) == 0


class TestParameterShiftRuleBroadcast:
    """Tests for the parameter shift implementation using broadcasting"""


    @pytest.mark.parametrize("theta", np.linspace(-2 * np.pi, 2 * np.pi, 7))
    @pytest.mark.parametrize("shift", [np.pi / 2, 0.3, np.sqrt(2)])
    @pytest.mark.parametrize("G", [qp.RX, qp.RY, qp.RZ, qp.PhaseShift])
    def test_pauli_rotation_gradient(self, mocker, G, theta, shift, tol):
        """Tests that the automatic gradients of Pauli rotations are correct with broadcasting."""
        spy = mocker.spy(qp.gradients.parameter_shift, "_get_operation_recipe")
        dev = qp.device("flagquantum.qubit", wires=1)

        with qp.queuing.AnnotatedQueue() as q:
            qp.StatePrep(np.array([1.0, -1.0], requires_grad=False) / np.sqrt(2), wires=0)
            G(theta, wires=[0])
            qp.expval(qp.PauliZ(0))

        tape = qp.tape.QuantumScript.from_queue(q)
        tape.trainable_params = {1}

        tapes, fn = qp.gradients.param_shift(tape, shifts=[(shift,)], broadcast=True)
        assert len(tapes) == 1
        assert tapes[0].batch_size == 2

        autograd_val = fn(dev.execute(tapes))

        tape_fwd = tape.bind_new_parameters([theta + np.pi / 2], [1])
        tape_bwd = tape.bind_new_parameters([theta - np.pi / 2], [1])

        manualgrad_val = np.subtract(*dev.execute([tape_fwd, tape_bwd])) / 2
        assert np.allclose(autograd_val, manualgrad_val, atol=tol, rtol=0)

        assert spy.call_args[1]["shifts"] == (shift,)

        tapes, fn = qp.gradients.finite_diff(tape)
        numeric_val = fn(dev.execute(tapes))
        assert np.allclose(autograd_val, numeric_val, atol=tol, rtol=0)


    @pytest.mark.parametrize("theta", np.linspace(-2 * np.pi, 2 * np.pi, 7))
    @pytest.mark.parametrize("shift", [np.pi / 2, 0.3, np.sqrt(2)])
    def test_Rot_gradient(self, mocker, theta, shift, tol):
        """Tests that the automatic gradient of an arbitrary Euler-angle-parametrized gate is correct."""
        spy = mocker.spy(qp.gradients.parameter_shift, "_get_operation_recipe")
        dev = qp.device("flagquantum.qubit", wires=1)
        params = np.array([theta, theta**3, np.sqrt(2) * theta])

        with qp.queuing.AnnotatedQueue() as q:
            qp.StatePrep(np.array([1.0, -1.0], requires_grad=False) / np.sqrt(2), wires=0)
            qp.Rot(*params, wires=[0])
            qp.expval(qp.PauliZ(0))

        tape = qp.tape.QuantumScript.from_queue(q)
        tape.trainable_params = {1, 2, 3}

        tapes, fn = qp.gradients.param_shift(tape, shifts=[(shift,)] * 3, broadcast=True)
        assert len(tapes) == len(tape.trainable_params)
        assert [t.batch_size for t in tapes] == [2, 2, 2]

        autograd_val = fn(dev.execute(tapes))
        manualgrad_val = np.zeros_like(autograd_val)

        for idx in list(np.ndindex(*params.shape)):
            s = np.zeros_like(params)
            s[idx] += np.pi / 2

            tape = tape.bind_new_parameters(params + s, [1, 2, 3])
            forward = dev.execute(tape)

            tape = tape.bind_new_parameters(params - s, [1, 2, 3])
            backward = dev.execute(tape)

            manualgrad_val[idx] = (forward - backward) / 2

        assert np.allclose(autograd_val, manualgrad_val, atol=tol, rtol=0)
        assert spy.call_args[1]["shifts"] == (shift,)

        tapes, fn = qp.gradients.finite_diff(tape)
        numeric_val = fn(dev.execute(tapes))

        assert len(autograd_val) == len(numeric_val)
        for a, n in zip(autograd_val, numeric_val):
            assert np.allclose(a, n, atol=tol, rtol=0)


    @pytest.mark.parametrize("G", [qp.CRX, qp.CRY, qp.CRZ])
    def test_controlled_rotation_gradient(self, G, tol):
        """Test gradient of controlled rotation gates"""
        dev = qp.device("flagquantum.qubit", wires=2)
        b = 0.123

        with qp.queuing.AnnotatedQueue() as q:
            qp.StatePrep(np.array([1.0, -1.0], requires_grad=False) / np.sqrt(2), wires=0)
            G(b, wires=[0, 1])
            qp.expval(qp.PauliX(0))

        tape = qp.tape.QuantumScript.from_queue(q)
        tape.trainable_params = {1}

        res = dev.execute(tape)
        assert np.allclose(res, -np.cos(b / 2), atol=tol, rtol=0)

        tapes, fn = qp.gradients.param_shift(tape, broadcast=True)
        grad = fn(dev.execute(tapes))
        expected = np.sin(b / 2) / 2
        assert np.allclose(grad, expected, atol=tol, rtol=0)

        tapes, fn = qp.gradients.finite_diff(tape)
        numeric_val = fn(dev.execute(tapes))
        assert np.allclose(grad, numeric_val, atol=tol, rtol=0)


    @pytest.mark.parametrize("theta", np.linspace(-2 * np.pi, np.pi, 7))
    def test_CRot_gradient(self, theta, tol):
        """Tests that the automatic gradient of an arbitrary controlled Euler-angle-parametrized
        gate is correct."""
        dev = qp.device("flagquantum.qubit", wires=2)
        a, b, c = np.array([theta, theta**3, np.sqrt(2) * theta])

        with qp.queuing.AnnotatedQueue() as q:
            qp.StatePrep(np.array([1.0, -1.0], requires_grad=False) / np.sqrt(2), wires=0)
            qp.CRot(a, b, c, wires=[0, 1])
            qp.expval(qp.PauliX(0))

        tape = qp.tape.QuantumScript.from_queue(q)
        tape.trainable_params = {1, 2, 3}

        res = dev.execute(tape)
        expected = -np.cos(b / 2) * np.cos(0.5 * (a + c))
        assert np.allclose(res, expected, atol=tol, rtol=0)

        tapes, fn = qp.gradients.param_shift(tape, broadcast=True)
        assert len(tapes) == len(tape.trainable_params)
        assert [t.batch_size for t in tapes] == [4, 4, 4]

        grad = fn(dev.execute(tapes))
        expected = np.array(
            [
                0.5 * np.cos(b / 2) * np.sin(0.5 * (a + c)),
                0.5 * np.sin(b / 2) * np.cos(0.5 * (a + c)),
                0.5 * np.cos(b / 2) * np.sin(0.5 * (a + c)),
            ]
        )
        assert len(grad) == len(expected)
        for g, e in zip(grad, expected):
            assert np.allclose(g, e, atol=tol, rtol=0)

        tapes, fn = qp.gradients.finite_diff(tape)
        numeric_val = fn(dev.execute(tapes))
        assert np.allclose(grad, numeric_val, atol=tol, rtol=0)


    def test_gradients_agree_finite_differences(self, tol):
        """Tests that the parameter-shift rule agrees with the first and second
        order finite differences"""
        params = np.array([0.1, -1.6, np.pi / 5])

        with qp.queuing.AnnotatedQueue() as q:
            qp.RX(params[0], wires=[0])
            qp.CNOT(wires=[0, 1])
            qp.RY(-1.6, wires=[0])
            qp.RY(params[1], wires=[1])
            qp.CNOT(wires=[1, 0])
            qp.RX(params[2], wires=[0])
            qp.CNOT(wires=[0, 1])
            qp.expval(qp.PauliZ(0))

        tape = qp.tape.QuantumScript.from_queue(q)
        tape.trainable_params = {0, 2, 3}
        dev = qp.device("flagquantum.qubit", wires=2)

        grad_F1 = grad_fn(tape, dev, fn=qp.gradients.finite_diff, approx_order=1)
        grad_F2 = grad_fn(tape, dev, fn=qp.gradients.finite_diff, approx_order=2, strategy="center")
        grad_A = grad_fn(tape, dev, broadcast=True)

        # gradients computed with different methods must agree
        assert np.allclose(grad_A, grad_F1, atol=tol, rtol=0)
        assert np.allclose(grad_A, grad_F2, atol=tol, rtol=0)


    def test_variance_gradients_agree_finite_differences(self, tol):
        """Tests that the variance parameter-shift rule agrees with the first and second
        order finite differences"""
        params = np.array([0.1, -1.6, np.pi / 5])

        with qp.queuing.AnnotatedQueue() as q:
            qp.RX(params[0], wires=[0])
            qp.CNOT(wires=[0, 1])
            qp.RY(-1.6, wires=[0])
            qp.RY(params[1], wires=[1])
            qp.CNOT(wires=[1, 0])
            qp.RX(params[2], wires=[0])
            qp.CNOT(wires=[0, 1])
            qp.expval(qp.PauliZ(0))
            qp.var(qp.PauliZ(0) @ qp.PauliX(1))

        tape = qp.tape.QuantumScript.from_queue(q)
        tape.trainable_params = {0, 2, 3}
        dev = qp.device("flagquantum.qubit", wires=2)

        grad_F1 = grad_fn(tape, dev, fn=qp.gradients.finite_diff, approx_order=1)
        grad_F2 = grad_fn(tape, dev, fn=qp.gradients.finite_diff, approx_order=2, strategy="center")
        grad_A = grad_fn(tape, dev, broadcast=True)

        # gradients computed with different methods must agree
        for idx1, _grad_A in enumerate(grad_A):
            for idx2, g in enumerate(_grad_A):
                assert np.allclose(g, grad_F1[idx1][idx2], atol=tol, rtol=0)
                assert np.allclose(g, grad_F2[idx1][idx2], atol=tol, rtol=0)


    @pytest.mark.jax
    def test_fallback(self, mocker, tol):
        """Test that fallback gradient functions are correctly used"""

        import jax
        from jax import numpy as jnp

        spy = mocker.spy(qp.gradients, "finite_diff")
        dev = qp.device("flagquantum.qubit", wires=2)
        x = 0.543
        y = -0.654

        params = jnp.array([x, y])

        def cost_fn(params):
            with qp.queuing.AnnotatedQueue() as q:
                qp.RX(params[0], wires=[0])
                RY_with_F(params[1], wires=[1])  # Use finite differences for this op
                qp.CNOT(wires=[0, 1])
                qp.expval(qp.PauliZ(0))
                qp.var(qp.PauliX(1))

            tape = qp.tape.QuantumScript.from_queue(q)
            tapes, fn = param_shift(tape, fallback_fn=qp.gradients.finite_diff, broadcast=True)
            assert len(tapes) == 4

            # check that the fallback method was called for the specified argnums
            spy.assert_called()
            assert spy.call_args[1]["argnum"] == {1}

            return fn(dev.execute(tapes))

        res = cost_fn(params)
        assert len(res) == 2 and isinstance(res, tuple)
        assert all(len(r) == 2 and isinstance(r, tuple) for r in res)
        expected = ((-np.sin(x), 0), (0, -2 * np.cos(y) * np.sin(y)))
        assert np.allclose(res, expected, atol=tol, rtol=0)

        # double check the derivative
        jac = jax.jacobian(cost_fn)(params)
        assert np.allclose(jac[0][0][0], -np.cos(x), atol=tol, rtol=0)
        assert np.allclose(jac[1][1][1], -2 * np.cos(2 * y), atol=tol, rtol=0)


    @pytest.mark.autograd
    def test_all_fallback(self, mocker, tol):
        """Test that *only* the fallback logic is called if no parameters
        support the parameter-shift rule"""
        spy_fd = mocker.spy(qp.gradients, "finite_diff")
        spy_ps = mocker.spy(qp.gradients.parameter_shift, "expval_param_shift")

        dev = qp.device("flagquantum.qubit", wires=2)
        x = 0.543
        y = -0.654

        with qp.queuing.AnnotatedQueue() as q:
            RX_with_F(x, wires=[0])
            RY_with_F(y, wires=[1])
            qp.CNOT(wires=[0, 1])
            qp.expval(qp.PauliZ(0) @ qp.PauliX(1))

        tape = qp.tape.QuantumScript.from_queue(q)
        tapes, fn = param_shift(tape, fallback_fn=qp.gradients.finite_diff, broadcast=True)
        assert len(tapes) == 1 + 2

        # check that the fallback method was called for all argnums
        spy_fd.assert_called()
        spy_ps.assert_not_called()

        res = fn(dev.execute(tapes))
        assert len(res) == 2
        assert res[0].shape == ()
        assert res[1].shape == ()

        expected = np.array([[-np.sin(y) * np.sin(x), np.cos(y) * np.cos(x)]])
        assert np.allclose(res, expected, atol=tol, rtol=0)


    def test_single_expectation_value(self, tol):
        """Tests correct output shape and evaluation for a tape
        with a single expval output"""
        dev = qp.device("flagquantum.qubit", wires=2)
        x = 0.543
        y = -0.654

        with qp.queuing.AnnotatedQueue() as q:
            qp.RX(x, wires=[0])
            qp.RY(y, wires=[1])
            qp.CNOT(wires=[0, 1])
            qp.expval(qp.PauliZ(0) @ qp.PauliX(1))

        tape = qp.tape.QuantumScript.from_queue(q)
        tapes, fn = qp.gradients.param_shift(tape, broadcast=True)
        assert len(tapes) == 2
        assert tapes[0].batch_size == tapes[1].batch_size == 2

        res = fn(dev.execute(tapes))
        assert len(res) == 2
        assert res[0].shape == ()
        assert res[1].shape == ()

        expected = np.array([-np.sin(y) * np.sin(x), np.cos(y) * np.cos(x)])
        assert len(res) == len(expected)
        for r, e in zip(res, expected):
            assert np.allclose(r, e, atol=tol, rtol=0)


    def test_multiple_expectation_values(self, tol):
        """Tests correct output shape and evaluation for a tape
        with multiple expval outputs"""
        x = 0.543
        y = -0.654
        ops = [qp.RX(x, 0), qp.RY(y, 1), qp.CNOT([0, 1])]
        meas = [qp.expval(qp.Z(0)), qp.expval(qp.X(1))]
        tape = qp.tape.QuantumScript(ops, meas)

        tapes, fn = qp.gradients.param_shift(tape, broadcast=True)
        assert len(tapes) == 2
        assert tapes[0].batch_size == tapes[1].batch_size == 2

        dev = qp.device("flagquantum.qubit", wires=2)
        res = fn(dev.execute(tapes))
        assert len(res) == 2
        assert all(len(r) == 2 for r in res)

        expected = np.array([[-np.sin(x), 0], [0, np.cos(y)]])
        assert np.allclose(res, expected, atol=tol, rtol=0)


    def test_var_expectation_values(self, tol):
        """Tests correct output shape and evaluation for a tape
        with expval and var outputs"""
        x = 0.543
        y = -0.654
        ops = [qp.RX(x, 0), qp.RY(y, 1), qp.CNOT([0, 1])]
        meas = [qp.expval(qp.Z(0)), qp.var(qp.X(1))]
        tape = qp.tape.QuantumScript(ops, meas)

        tapes, fn = qp.gradients.param_shift(tape, broadcast=True)
        assert len(tapes) == 3  # One unshifted, two broadcasted shifted tapes
        assert tapes[0].batch_size is None
        assert tapes[1].batch_size == tapes[2].batch_size == 2

        dev = qp.device("flagquantum.qubit", wires=2)
        res = fn(dev.execute(tapes))
        assert len(res) == 2
        assert all(len(r) == 2 for r in res)

        expected = np.array([[-np.sin(x), 0], [0, -2 * np.cos(y) * np.sin(y)]])
        assert np.allclose(res, expected, atol=tol, rtol=0)


    def test_prob_expectation_values(self, tol):
        """Tests correct output shape and evaluation for a tape
        with prob and expval outputs"""
        x = 0.543
        y = -0.654
        ops = [qp.RX(x, 0), qp.RY(y, 1), qp.CNOT([0, 1])]
        meas = [qp.expval(qp.Z(0)), qp.probs([0, 1])]
        tape = qp.tape.QuantumScript(ops, meas)

        tapes, fn = qp.gradients.param_shift(tape, broadcast=True)
        assert len(tapes) == 2
        assert tapes[0].batch_size == tapes[1].batch_size == 2

        dev = qp.device("flagquantum.qubit", wires=2)
        res = fn(dev.execute(tapes))
        assert isinstance(res, tuple) and len(res) == 2
        assert all(isinstance(r, tuple) and len(r) == 2 for r in res)
        assert all(isinstance(r, np.ndarray) and r.shape == () for r in res[0])
        assert all(isinstance(r, np.ndarray) and r.shape == (4,) for r in res[1])

        expected_expval = (-np.sin(x), 0)
        sx, cx, sy, cy = np.sin(x / 2), np.cos(x / 2), np.sin(y / 2), np.cos(y / 2)
        expected_probs = (
            np.sin(x) / 2 * np.array([-(cy**2), -(sy**2), sy**2, cy**2]),
            np.array([-(cx**2), cx**2, sx**2, -(sx**2)]) * np.sin(y) / 2,
        )

        assert np.allclose(res[0], expected_expval, atol=tol, rtol=0)
        assert np.allclose(res[1], expected_probs, atol=tol, rtol=0)


    def test_involutory_variance(self, tol):
        """Tests qubit observables that are involutory"""
        dev = qp.device("flagquantum.qubit", wires=1)
        a = 0.54

        with qp.queuing.AnnotatedQueue() as q:
            qp.RX(a, wires=0)
            qp.var(qp.PauliZ(0))

        tape = qp.tape.QuantumScript.from_queue(q)
        res = dev.execute(tape)
        expected = 1 - np.cos(a) ** 2
        assert np.allclose(res, expected, atol=tol, rtol=0)

        # circuit jacobians
        tapes, fn = qp.gradients.param_shift(tape, broadcast=True)
        gradA = fn(dev.execute(tapes))
        assert isinstance(gradA, np.ndarray)
        assert gradA.shape == ()

        assert len(tapes) == 2
        assert tapes[0].batch_size is None
        assert tapes[1].batch_size == 2

        tapes, fn = qp.gradients.finite_diff(tape)
        gradF = fn(dev.execute(tapes))
        assert len(tapes) == 2

        expected = 2 * np.sin(a) * np.cos(a)

        assert gradF == pytest.approx(expected, abs=tol)
        assert gradA == pytest.approx(expected, abs=tol)


    def test_non_involutory_variance(self, tol):
        """Tests a qubit Hermitian observable that is not involutory"""
        dev = qp.device("flagquantum.qubit", wires=1)
        A = np.array([[4, -1 + 6j], [-1 - 6j, 2]])
        a = 0.54

        with qp.queuing.AnnotatedQueue() as q:
            qp.RX(a, wires=0)
            qp.var(qp.Hermitian(A, 0))

        tape = qp.tape.QuantumScript.from_queue(q)
        tape.trainable_params = {0}

        res = dev.execute(tape)
        expected = (39 / 2) - 6 * np.sin(2 * a) + (35 / 2) * np.cos(2 * a)
        assert np.allclose(res, expected, atol=tol, rtol=0)

        # circuit jacobians
        tapes, fn = qp.gradients.param_shift(tape, broadcast=True)
        gradA = fn(dev.execute(tapes))
        assert isinstance(gradA, np.ndarray)
        assert gradA.shape == ()

        assert len(tapes) == 1 + 2 * 1
        assert tapes[0].batch_size is None
        assert tapes[1].batch_size == tapes[2].batch_size == 2

        tapes, fn = qp.gradients.finite_diff(tape)
        gradF = fn(dev.execute(tapes))
        assert len(tapes) == 2

        expected = -35 * np.sin(2 * a) - 12 * np.cos(2 * a)
        assert gradA == pytest.approx(expected, abs=tol)
        assert gradF == pytest.approx(expected, abs=tol)


    def test_involutory_and_noninvolutory_variance(self, tol):
        """Tests a qubit Hermitian observable that is not involutory alongside
        an involutory observable."""
        dev = qp.device("flagquantum.qubit", wires=2)
        A = np.array([[4, -1 + 6j], [-1 - 6j, 2]])
        a = 0.54

        meas = [qp.var(qp.Z(0)), qp.var(qp.Hermitian(A, 1))]
        tape = qp.tape.QuantumScript([qp.RX(a, 0), qp.RX(a, 1)], meas)
        tape.trainable_params = {0, 1}

        res = dev.execute(tape)
        expected = [1 - np.cos(a) ** 2, (39 / 2) - 6 * np.sin(2 * a) + (35 / 2) * np.cos(2 * a)]
        assert np.allclose(res, expected, atol=tol, rtol=0)

        # circuit jacobians
        tapes, fn = qp.gradients.param_shift(tape, broadcast=True)
        gradA = fn(dev.execute(tapes))
        # 1 unshifted tape and 4 broadcasted shifted tapes
        assert len(tapes) == 1 + 4

        tapes, fn = qp.gradients.finite_diff(tape)
        gradF = fn(dev.execute(tapes))
        assert len(tapes) == 1 + 2

        expected = [2 * np.sin(a) * np.cos(a), -35 * np.sin(2 * a) - 12 * np.cos(2 * a)]
        assert np.diag(gradA) == pytest.approx(expected, abs=tol)
        assert np.diag(gradF) == pytest.approx(expected, abs=tol)


    def test_expval_and_variance(self, tol):
        """Test that the gradient transform works for a combination of expectation
        values and variances"""
        dev = qp.device("flagquantum.qubit", wires=3)

        a = 0.54
        b = -0.423
        c = 0.123
        ops = [qp.RX(a, 0), qp.RY(b, 1), qp.CNOT([1, 2]), qp.RX(c, 2), qp.CNOT([0, 1])]
        meas = [qp.var(qp.Z(0)), qp.expval(qp.Z(1)), qp.var(qp.Z(2))]

        tape = qp.tape.QuantumScript(ops, meas)
        res = dev.execute(tape)
        expected = np.array(
            [
                np.sin(a) ** 2,
                np.cos(a) * np.cos(b),
                0.25 * (3 - 2 * np.cos(b) ** 2 * np.cos(2 * c) - np.cos(2 * b)),
            ]
        )
        assert np.allclose(res, expected, atol=tol, rtol=0)

        # circuit jacobians
        tapes, fn = qp.gradients.param_shift(tape, broadcast=True)
        gradA = fn(dev.execute(tapes))

        tapes, fn = qp.gradients.finite_diff(tape)
        gradF = fn(dev.execute(tapes))
        ca, sa, cb, sb = np.cos(a), np.sin(a), np.cos(b), np.sin(b)
        c2c, s2c, s2b = np.cos(2 * c), np.sin(2 * c), np.sin(2 * b)
        expected = np.array(
            [
                [2 * ca * sa, -cb * sa, 0],
                [0, -ca * sb, 0.5 * (2 * cb * c2c * sb + s2b)],
                [0, 0, cb**2 * s2c],
            ]
        ).T
        assert gradA == pytest.approx(expected, abs=tol)
        assert gradF == pytest.approx(expected, abs=tol)


    @pytest.mark.parametrize("state", [[1], [0, 1]])  # Basis state and state vector
    def test_projector_variance(self, state, tol):
        """Test that the variance of a projector is correctly returned"""
        dev = qp.device("flagquantum.qubit", wires=2)
        x, y = 0.765, -0.654

        with qp.queuing.AnnotatedQueue() as q:
            qp.RX(x, wires=0)
            qp.RY(y, wires=1)
            qp.CNOT(wires=[0, 1])
            qp.var(qp.Projector(state, wires=0) @ qp.PauliX(1))

        tape = qp.tape.QuantumScript.from_queue(q)
        tape.trainable_params = {0, 1}

        res = dev.execute(tape)
        expected = 0.25 * np.sin(x / 2) ** 2 * (3 + np.cos(2 * y) + 2 * np.cos(x) * np.sin(y) ** 2)
        assert np.allclose(res, expected, atol=tol, rtol=0)

        # circuit jacobians
        tapes, fn = qp.gradients.param_shift(tape, broadcast=True)
        gradA = fn(dev.execute(tapes))

        tapes, fn = qp.gradients.finite_diff(tape)
        gradF = fn(dev.execute(tapes))

        expected = np.array(
            [
                0.5 * np.sin(x) * (np.cos(x / 2) ** 2 + np.cos(2 * y) * np.sin(x / 2) ** 2),
                -2 * np.cos(y) * np.sin(x / 2) ** 4 * np.sin(y),
            ]
        )
        assert len(gradA) == len(expected)
        for a, e in zip(gradA, expected):
            assert np.allclose(a, e, atol=tol, rtol=0)

        assert gradF == pytest.approx(expected, abs=tol)


    def test_output_shape_matches_qnode(self):
        """Test that the transform output shape matches that of the QNode."""
        dev = qp.device("flagquantum.qubit", wires=4)

        def cost1(x):
            """Perform rotation and return a scalar expectation value."""
            qp.Rot(x[0], 0.3 * x[1], x[2], wires=0)
            return qp.expval(qp.PauliZ(0))

        def cost2(x):
            """Perform rotation and return an expectation value in a 1d array."""
            qp.Rot(*x, wires=0)
            return [qp.expval(qp.PauliZ(0))]

        def cost3(x):
            """Perform rotation and return two expectation values in a 1d array."""
            qp.Rot(*x, wires=0)
            return [qp.expval(qp.PauliZ(0)), qp.expval(qp.PauliZ(1))]

        def cost4(x):
            """Perform rotation and return probabilities."""
            qp.Rot(*x, wires=0)
            return qp.probs([0, 1])

        def cost5(x):
            """Perform rotation and return probabilities in a 2d object."""
            qp.Rot(*x, wires=0)
            return [qp.probs([0, 1])]

        def cost6(x):
            """Perform rotation and return two sets of probabilities in a 2d object."""
            qp.Rot(*x, wires=0)
            return [qp.probs([0, 1]), qp.probs([2, 3])]

        x = np.random.rand(3)
        single_measure_circuits = [qp.QNode(cost, dev) for cost in (cost1, cost2, cost4, cost5)] + [
            qp.QNode(cost, dev) for cost in (cost3, cost6)
        ]
        expected_shapes = [(3,), (1, 3), (4, 3), (1, 4, 3), (2, 3), (2, 4, 3)]

        for c, exp_shape in zip(single_measure_circuits, expected_shapes):
            grad = qp.gradients.param_shift(c, broadcast=True)(x)
            assert qp.math.shape(grad) == exp_shape


@pytest.mark.parametrize(
    "broadcast, expected", [(False, (5, [None] * 5)), (True, (3, [None, 2, 2]))]
)
class TestParamShiftGradients:
    """Test that the transform is differentiable"""


    @pytest.mark.autograd
    # TODO: support Hessian with the new return types
    @pytest.mark.skip
    def test_autograd(self, tol, broadcast, expected):
        """Tests that the output of the parameter-shift transform
        can be differentiated using autograd, yielding second derivatives."""
        dev = qp.device("flagquantum.qubit", wires=2)
        params = np.array([0.543, -0.654], requires_grad=True)
        exp_num_tapes, exp_batch_sizes = expected

        def cost_fn(x):
            with qp.queuing.AnnotatedQueue() as q:
                qp.RX(x[0], wires=[0])
                qp.RY(x[1], wires=[1])
                qp.CNOT(wires=[0, 1])
                qp.var(qp.PauliZ(0) @ qp.PauliX(1))

            tape = qp.tape.QuantumScript.from_queue(q)
            tape.trainable_params = {0, 1}
            tapes, fn = qp.gradients.param_shift(tape, broadcast=broadcast)
            assert len(tapes) == exp_num_tapes
            assert [t.batch_size for t in tapes] == exp_batch_sizes
            jac = fn(dev.execute(tapes))
            return jac

        res = qp.jacobian(cost_fn)(params)
        x, y = params
        expected = np.array(
            [
                [2 * np.cos(2 * x) * np.sin(y) ** 2, np.sin(2 * x) * np.sin(2 * y)],
                [np.sin(2 * x) * np.sin(2 * y), -2 * np.cos(x) ** 2 * np.cos(2 * y)],
            ]
        )
        assert np.allclose(res, expected, atol=tol, rtol=0)


@pytest.mark.parametrize("broadcast", [True, False])
class TestHamiltonianExpvalGradients:
    """Test that tapes ending with expval(H) can be
    differentiated"""


    def test_no_trainable_coeffs(self, tol, broadcast):
        """Test no trainable Hamiltonian coefficients"""
        dev = qp.device("flagquantum.qubit", wires=2)

        obs = [qp.PauliZ(0), qp.PauliZ(0) @ qp.PauliX(1), qp.PauliY(0)]
        coeffs = np.array([0.1, 0.2, 0.3], requires_grad=False)
        H = qp.Hamiltonian(coeffs, obs)

        weights = np.array([0.4, 0.5])

        with qp.queuing.AnnotatedQueue() as q:
            qp.RX(weights[0], wires=0)
            qp.RY(weights[1], wires=1)
            qp.CNOT(wires=[0, 1])
            qp.expval(H)

        tape = qp.tape.QuantumScript.from_queue(q)
        a, b, c = coeffs
        x, y = weights
        tape.trainable_params = {0, 1}

        res = dev.execute([tape])
        expected = -c * np.sin(x) * np.sin(y) + np.cos(x) * (a + b * np.sin(y))
        assert np.allclose(res, expected, atol=tol, rtol=0)

        tapes, fn = qp.gradients.param_shift(tape, broadcast=broadcast)
        # two (broadcasted if broadcast=True) shifts per rotation gate
        assert len(tapes) == (2 if broadcast else 2 * 2)
        assert [t.batch_size for t in tapes] == ([2, 2] if broadcast else [None] * 4)

        res = fn(dev.execute(tapes))
        assert isinstance(res, tuple)

        assert len(res) == 2
        assert res[0].shape == ()
        assert res[1].shape == ()

        expected = [
            -c * np.cos(x) * np.sin(y) - np.sin(x) * (a + b * np.sin(y)),
            b * np.cos(x) * np.cos(y) - c * np.cos(y) * np.sin(x),
        ]
        assert np.allclose(res[0], expected[0], atol=tol, rtol=0)
        assert np.allclose(res[1], expected[1], atol=tol, rtol=0)


    def test_trainable_coeffs(self, tol, broadcast):
        """Test trainable Hamiltonian coefficients"""
        dev = qp.device("flagquantum.qubit", wires=2)

        obs = [qp.PauliZ(0), qp.PauliZ(0) @ qp.PauliX(1), qp.PauliY(0)]
        coeffs = np.array([0.1, 0.2, 0.3])
        H = qp.Hamiltonian(coeffs, obs)

        weights = np.array([0.4, 0.5])

        with qp.queuing.AnnotatedQueue() as q:
            qp.RX(weights[0], wires=0)
            qp.RY(weights[1], wires=1)
            qp.CNOT(wires=[0, 1])
            qp.expval(H)

        tape = qp.tape.QuantumScript.from_queue(q)
        a, b, c = coeffs
        x, y = weights
        tape.trainable_params = {0, 1, 2, 4}

        res = dev.execute([tape])
        expected = -c * np.sin(x) * np.sin(y) + np.cos(x) * (a + b * np.sin(y))
        assert np.allclose(res, expected, atol=tol, rtol=0)

        tapes, fn = qp.gradients.param_shift(tape, broadcast=broadcast)
        # two (broadcasted if broadcast=True) shifts per rotation gate
        # one circuit per trainable H term
        assert len(tapes) == (2 if broadcast else 2 * 2)
        assert [t.batch_size for t in tapes] == ([2, 2] if broadcast else [None] * 4)

        res = fn(dev.execute(tapes))

        expected = [
            -c * np.cos(x) * np.sin(y) - np.sin(x) * (a + b * np.sin(y)),
            b * np.cos(x) * np.cos(y) - c * np.cos(y) * np.sin(x),
        ]
        assert np.allclose(res[0], expected[0], atol=tol, rtol=0)
        assert np.allclose(res[1], expected[1], atol=tol, rtol=0)


@pytest.mark.autograd
class TestQnodeAutograd:
    """Class to test the parameter shift transform on QNode with some classical processing."""


    interfaces = ["auto", "autograd"]


    @pytest.mark.parametrize("interface", interfaces)
    def test_single_measurement_single_param(self, interface):
        """Test for a single measurement and a single param."""
        dev = qp.device("flagquantum.qubit", wires=2)

        @qp.qnode(dev, interface=interface)
        def circuit(x):
            qp.RX(2 * x, wires=[0])
            qp.CNOT(wires=[0, 1])
            return qp.expval(qp.PauliZ(0))

        x = qp.numpy.array(0.543, requires_grad=True)

        res = qp.gradients.param_shift(circuit)(x)

        res_expected = qp.jacobian(circuit)(x)

        assert res.shape == res_expected.shape
        assert np.allclose(res, res_expected)


    @pytest.mark.parametrize("interface", interfaces)
    def test_single_measurement_single_param_not_hybrid(self, interface):
        """Test for a single measurement and a single param with hybrid False."""
        dev = qp.device("flagquantum.qubit", wires=2)

        @qp.qnode(dev, interface=interface)
        def circuit(x):
            qp.RX(2 * x, wires=[0])
            qp.CNOT(wires=[0, 1])
            return qp.expval(qp.PauliZ(0))

        x = qp.numpy.array(0.543, requires_grad=True)

        res = qp.gradients.param_shift(circuit, hybrid=False)(x)

        res_expected = qp.jacobian(circuit)(x)
        assert res.shape == res_expected.shape
        assert np.allclose(2 * res, res_expected)


    @pytest.mark.parametrize("interface", interfaces)
    def test_single_measurement_single_param_2(self, interface):
        """Test for a single measurement and a single param."""
        dev = qp.device("flagquantum.qubit", wires=2)

        @qp.qnode(dev, interface=interface)
        def circuit(x):
            qp.RX(x[0], wires=[0])
            qp.CNOT(wires=[0, 1])
            return qp.expval(qp.PauliZ(0))

        x = qp.numpy.array([0.543, 0.2], requires_grad=True)

        res = qp.gradients.param_shift(circuit)(x)

        res_expected = qp.jacobian(circuit)(x)

        assert res.shape == res_expected.shape
        assert np.allclose(res, res_expected)


    @pytest.mark.parametrize("interface", interfaces)
    def test_single_measurement_prob_single_param(self, interface):
        """Test for a single measurement (probs) and a single param."""
        dev = qp.device("flagquantum.qubit", wires=2)

        @qp.qnode(dev, interface=interface)
        def circuit(x):
            qp.RX(2 * x, wires=[0])
            qp.CNOT(wires=[0, 1])
            return qp.probs(wires=[0, 1])

        x = qp.numpy.array(0.543, requires_grad=True)

        res = qp.gradients.param_shift(circuit)(x)

        res_expected = qp.jacobian(circuit)(x)

        assert res.shape == res_expected.shape
        assert np.allclose(res, res_expected)


    @pytest.mark.parametrize("interface", interfaces)
    def test_single_measurement_prob_single_param_2(self, interface):
        """Test for a single measurement (probs) and a single param."""
        dev = qp.device("flagquantum.qubit", wires=2)

        @qp.qnode(dev, interface=interface)
        def circuit(x):
            qp.RX(x[0], wires=[0])
            qp.CNOT(wires=[0, 1])
            return qp.probs(wires=[0, 1])

        x = qp.numpy.array([0.543, 0.2], requires_grad=True)

        res = qp.gradients.param_shift(circuit)(x)
        res_expected = qp.jacobian(circuit)(x)

        assert np.allclose(res, res_expected)


    @pytest.mark.parametrize("interface", interfaces)
    def test_multi_measurement_single_param(self, interface):
        """Test for multiple measurement and a single param."""
        dev = qp.device("flagquantum.qubit", wires=2)

        @qp.qnode(dev, interface=interface)
        def circuit(x):
            qp.RX(x[0], wires=[0])
            qp.CNOT(wires=[0, 1])
            return qp.expval(qp.PauliZ(0)), qp.expval(qp.PauliX(1))

        x = qp.numpy.array([0.543, 0.2], requires_grad=True)

        res = qp.gradients.param_shift(circuit)(x)

        def cost(x):
            return qp.math.stack(circuit(x))

        res_expected = qp.jacobian(cost)(x)

        assert np.allclose(res[0], res_expected[0])
        assert np.allclose(res[1], res_expected[1])


    @pytest.mark.parametrize("interface", interfaces)
    def test_multi_measurement_expval_probs_single_param(self, interface):
        """Test for multiple measurement (expval, probs) and a single param."""
        dev = qp.device("flagquantum.qubit", wires=2)

        @qp.qnode(dev, interface=interface)
        def circuit(x):
            qp.RX(x[0], wires=[0])
            qp.CNOT(wires=[0, 1])
            return qp.expval(qp.PauliZ(0)), qp.probs(wires=[0, 1])

        x = qp.numpy.array([0.543, 0.2], requires_grad=True)

        res = qp.gradients.param_shift(circuit)(x)

        def cost(x):
            return qp.math.hstack(circuit(x))

        res_expected = qp.jacobian(cost)(x)

        assert np.allclose(res[0], res_expected[0])
        assert np.allclose(res[1][0], res_expected[1])
        assert np.allclose(res[1][1], res_expected[2])
        assert np.allclose(res[1][2], res_expected[3])
        assert np.allclose(res[1][3], res_expected[4])


    @pytest.mark.parametrize("interface", interfaces)
    def test_single_measurement_multiple_params(self, interface):
        """Test for a single measurement and multiple params."""
        dev = qp.device("flagquantum.qubit", wires=2)

        @qp.qnode(dev, interface=interface)
        def circuit(x, y):
            qp.RX(x[0], wires=[0])
            qp.RY(y, wires=[1])
            qp.CNOT(wires=[0, 1])
            return qp.expval(qp.PauliZ(0) @ qp.PauliX(1))

        x = qp.numpy.array([0.543, 0.2], requires_grad=True)
        y = qp.numpy.array(-0.654, requires_grad=True)

        res = qp.gradients.param_shift(circuit)(x, y)
        res_expected = qp.jacobian(circuit)(x, y)

        assert np.allclose(res[0], res_expected[0])
        assert np.allclose(res[1], res_expected[1])


    @pytest.mark.parametrize("interface", interfaces)
    def test_single_measurement_probs_multiple_params(self, interface):
        """Test for a single measurement (probs) and multiple params."""
        dev = qp.device("flagquantum.qubit", wires=2)

        @qp.qnode(dev, interface=interface)
        def circuit(x, y):
            qp.RX(x[0], wires=[0])
            qp.RY(y, wires=[1])
            qp.CNOT(wires=[0, 1])
            return qp.probs(wires=[0, 1])

        x = qp.numpy.array([0.543, 0.2], requires_grad=True)
        y = qp.numpy.array(-0.654, requires_grad=True)

        res = qp.gradients.param_shift(circuit)(x, y)
        res_expected = qp.jacobian(circuit)(x, y)

        assert np.allclose(res[0], res_expected[0])
        assert np.allclose(res[1], res_expected[1])


    @pytest.mark.parametrize("interface", interfaces)
    def test_multi_measurements_expval_multi_params(self, interface):
        """Test for multiple measurements and multiple params."""

        dev = qp.device("flagquantum.qubit", wires=2)

        @qp.qnode(dev, interface=interface)
        def circuit(x, y):
            qp.RX(x[0], wires=[0])
            qp.RY(y, wires=[1])
            qp.CNOT(wires=[0, 1])
            return qp.expval(qp.PauliZ(0)), qp.expval(qp.PauliX(1))

        x = qp.numpy.array([0.543, 0.2], requires_grad=True)
        y = qp.numpy.array(-0.654, requires_grad=True)

        res = qp.gradients.param_shift(circuit)(x, y)

        def cost(x, y):
            return qp.math.stack(circuit(x, y))

        res_expected = qp.jacobian(cost)(x, y)

        assert np.allclose(res[0][0], res_expected[0][0])
        assert np.allclose(res[0][1], res_expected[1][0])
        assert np.allclose(res[1][0], res_expected[0][1])
        assert np.allclose(res[1][1], res_expected[1][1])


    @pytest.mark.parametrize("interface", interfaces)
    def test_multi_meas_expval_probs__multi_params(self, interface):
        """Test for multiple measurements (expval , probs) and multiple params."""

        dev = qp.device("flagquantum.qubit", wires=2)

        @qp.qnode(dev, interface=interface)
        def circuit(x, y):
            qp.RX(x[0], wires=[0])
            qp.RY(y, wires=[1])
            qp.CNOT(wires=[0, 1])
            return qp.expval(qp.PauliZ(0)), qp.probs(wires=[0, 1])

        x = qp.numpy.array([0.543, 0.2], requires_grad=True)
        y = qp.numpy.array(-0.654, requires_grad=True)

        res = qp.gradients.param_shift(circuit)(x, y)

        def cost(x, y):
            return qp.math.hstack(circuit(x, y))

        res_expected = qp.jacobian(cost)(x, y)

        assert np.allclose(res[0][0], res_expected[0][0])
        assert np.allclose(res[0][1], res_expected[1][0])
        assert np.allclose(res[1][0][0], res_expected[0][1])
        assert np.allclose(res[1][0][1], res_expected[0][2])
        assert np.allclose(res[1][0][2], res_expected[0][3])
        assert np.allclose(res[1][0][3], res_expected[0][4])
        assert np.allclose(res[1][1][0], res_expected[1][1])
        assert np.allclose(res[1][1][1], res_expected[1][2])
        assert np.allclose(res[1][1][2], res_expected[1][3])
        assert np.allclose(res[1][1][3], res_expected[1][4])


    @pytest.mark.parametrize("interface", interfaces)
    def test_identity_classical_jacobian(self, interface):
        """Test for an identity cjac."""

        dev = qp.device("flagquantum.qubit", wires=2)

        @qp.qnode(dev, interface=interface)
        def circuit(x):
            qp.RX(x[0], wires=[0])
            qp.RY(x[1], wires=[1])
            qp.CNOT(wires=[0, 1])
            return qp.expval(qp.PauliZ(0))

        x = qp.numpy.array([0.543, -0.654], requires_grad=True)
        res = qp.gradients.param_shift(circuit)(x)
        res_expected = qp.jacobian(circuit)(x)

        assert np.allclose(res, res_expected)


@pytest.mark.torch
class TestQnodeTorch:
    """Class to test the parameter shift transform on QNode with some classical processing."""


    interfaces = ["auto", "torch"]


    @pytest.mark.parametrize("interface", interfaces)
    def test_single_measurement_single_param(self, interface):
        """Test for a single measurement and a single param."""
        dev = qp.device("flagquantum.qubit", wires=2)

        import torch

        @qp.qnode(dev, interface=interface)
        def circuit(x):
            qp.RX(2 * x, wires=[0])
            qp.CNOT(wires=[0, 1])
            return qp.expval(qp.PauliZ(0))

        x = torch.tensor(0.543, requires_grad=True)

        res = qp.gradients.param_shift(circuit)(x)

        res_expected = torch.autograd.functional.jacobian(circuit, x)

        assert res.shape == res_expected.shape
        assert np.allclose(res.detach().numpy(), res_expected)


    @pytest.mark.parametrize("interface", interfaces)
    def test_single_measurement_single_param_2(self, interface):
        """Test for a single measurement and a single param."""
        dev = qp.device("flagquantum.qubit", wires=2)
        import torch

        @qp.qnode(dev, interface=interface)
        def circuit(x):
            qp.RX(x[0], wires=[0])
            qp.CNOT(wires=[0, 1])
            return qp.expval(qp.PauliZ(0))

        x = torch.tensor([0.543, 0.2], requires_grad=True)

        res = qp.gradients.param_shift(circuit)(x)

        res_expected = torch.autograd.functional.jacobian(circuit, x)

        assert res.shape == res_expected.shape
        assert np.allclose(res.detach().numpy(), res_expected)


    @pytest.mark.parametrize("interface", interfaces)
    def test_single_measurement_probs_single_param(self, interface):
        """Test for a single measurement (probs) and a single param."""
        dev = qp.device("flagquantum.qubit", wires=2)
        import torch

        @qp.qnode(dev, interface=interface)
        def circuit(x):
            qp.RX(2 * x, wires=[0])
            qp.CNOT(wires=[0, 1])
            return qp.probs(wires=[0, 1])

        x = torch.tensor(0.543, requires_grad=True)

        res = qp.gradients.param_shift(circuit)(x)

        res_expected = torch.autograd.functional.jacobian(circuit, x)

        assert res.shape == res_expected.shape
        assert np.allclose(res.detach().numpy(), res_expected)


    @pytest.mark.parametrize("interface", interfaces)
    def test_single_measurement_probs_single_param_2(self, interface):
        """Test for a single measurement (probs) and a single param."""
        dev = qp.device("flagquantum.qubit", wires=2)

        import torch

        @qp.qnode(dev, interface=interface)
        def circuit(x):
            qp.RX(x[0], wires=[0])
            qp.CNOT(wires=[0, 1])
            return qp.probs(wires=[0, 1])

        x = torch.tensor([0.543, 0.2], requires_grad=True)

        res = qp.gradients.param_shift(circuit)(x)
        res_expected = torch.autograd.functional.jacobian(circuit, x)

        assert np.allclose(res.detach().numpy(), res_expected)


    @pytest.mark.parametrize("interface", interfaces)
    def test_multi_measurement_single_param(self, interface):
        """Test for multiple measurements (expvals) and a single param."""
        dev = qp.device("flagquantum.qubit", wires=2)
        import torch

        @qp.qnode(dev, interface=interface)
        def circuit(x):
            qp.RX(x[0], wires=[0])
            qp.CNOT(wires=[0, 1])
            return qp.expval(qp.PauliZ(0)), qp.expval(qp.PauliX(1))

        x = torch.tensor([0.543, 0.2], requires_grad=True)

        res = qp.gradients.param_shift(circuit)(x)

        res_expected = torch.autograd.functional.jacobian(circuit, x)

        assert np.allclose(res[0].detach().numpy(), res_expected[0])
        assert np.allclose(res[1].detach().numpy(), res_expected[1])


    @pytest.mark.parametrize("interface", interfaces)
    def test_multi_measurement_expval_probs_single_param(self, interface):
        """Test for multiple measurement (with shape) and a single param."""
        dev = qp.device("flagquantum.qubit", wires=2)
        import torch

        @qp.qnode(dev, interface=interface)
        def circuit(x):
            qp.RX(x[0], wires=[0])
            qp.CNOT(wires=[0, 1])
            return qp.expval(qp.PauliZ(0)), qp.probs(wires=[0, 1])

        x = torch.tensor([0.543, 0.2], requires_grad=True)

        res = qp.gradients.param_shift(circuit)(x)

        res_expected = torch.autograd.functional.jacobian(circuit, x)

        assert np.allclose(res[0].detach().numpy(), res_expected[0])
        assert np.allclose(res[1].detach().numpy(), res_expected[1])


    @pytest.mark.parametrize("interface", interfaces)
    def test_single_measurement_multiple_params(self, interface):
        """Test for a single measurement and multiple params."""
        dev = qp.device("flagquantum.qubit", wires=2)
        import torch

        @qp.qnode(dev, interface=interface)
        def circuit(x, y):
            qp.RX(x[0], wires=[0])
            qp.RY(y, wires=[1])
            qp.CNOT(wires=[0, 1])
            return qp.expval(qp.PauliZ(0) @ qp.PauliX(1))

        x = torch.tensor([0.543, 0.2], requires_grad=True)
        y = torch.tensor(-0.654, requires_grad=True)

        res = qp.gradients.param_shift(circuit)(x, y)
        res_expected = torch.autograd.functional.jacobian(circuit, (x, y))

        assert np.allclose(res[0].detach().numpy(), res_expected[0])
        assert np.allclose(res[1].detach().numpy(), res_expected[1])


    @pytest.mark.parametrize("interface", interfaces)
    def test_single_measurement_probs_multiple_params(self, interface):
        """Test for a single measurement (probs) and multiple params."""
        dev = qp.device("flagquantum.qubit", wires=2)
        import torch

        @qp.qnode(dev, interface=interface)
        def circuit(x, y):
            qp.RX(x[0], wires=[0])
            qp.RY(y, wires=[1])
            qp.CNOT(wires=[0, 1])
            return qp.probs(wires=[0, 1])

        x = torch.tensor([0.543, 0.2], requires_grad=True)
        y = torch.tensor(-0.654, requires_grad=True)

        res = qp.gradients.param_shift(circuit)(x, y)
        res_expected = torch.autograd.functional.jacobian(circuit, (x, y))

        assert np.allclose(res[0].detach().numpy(), res_expected[0])
        assert np.allclose(res[1].detach().numpy(), res_expected[1])


    @pytest.mark.parametrize("interface", interfaces)
    def test_multiple_measurements_multiple_params(self, interface):
        """Test for multiple measurements and multiple params."""
        dev = qp.device("flagquantum.qubit", wires=2)
        import torch

        @qp.qnode(dev, interface=interface)
        def circuit(x, y):
            qp.RX(x[0], wires=[0])
            qp.RY(y, wires=[1])
            qp.CNOT(wires=[0, 1])
            return qp.expval(qp.PauliZ(0)), qp.expval(qp.PauliX(1))

        x = torch.tensor([0.543, 0.2], requires_grad=True, dtype=torch.float64)
        y = torch.tensor(-0.654, requires_grad=True, dtype=torch.float64)

        res = qp.gradients.param_shift(circuit)(x, y)

        res_expected = torch.autograd.functional.jacobian(circuit, (x, y))

        assert np.allclose(res[0][0].detach().numpy(), res_expected[0][0])
        assert np.allclose(res[0][1].detach().numpy(), res_expected[0][1])
        assert np.allclose(res[1][0].detach().numpy(), res_expected[1][0])
        assert np.allclose(res[1][1].detach().numpy(), res_expected[1][1])


    @pytest.mark.parametrize("interface", interfaces)
    def test_multiple_measurements_expval_probs_multiple_params(self, interface):
        """Test for multiple measurements (expval, probs) and multiple params."""
        import torch

        dev = qp.device("flagquantum.qubit", wires=2)

        @qp.qnode(dev, interface=interface)
        def circuit(x, y):
            qp.RX(x[0], wires=[0])
            qp.RY(y, wires=[1])
            qp.CNOT(wires=[0, 1])
            return qp.expval(qp.PauliZ(0)), qp.probs(wires=[0, 1])

        x = torch.tensor([0.543, 0.2], requires_grad=True, dtype=torch.float64)
        y = torch.tensor(-0.654, requires_grad=True, dtype=torch.float64)

        res = qp.gradients.param_shift(circuit)(x, y)

        res_expected = torch.autograd.functional.jacobian(circuit, (x, y))

        assert np.allclose(res[0][0].detach().numpy(), res_expected[0][0])
        assert np.allclose(res[0][1].detach().numpy(), res_expected[0][1])
        assert np.allclose(res[1][0].detach().numpy(), res_expected[1][0])
        assert np.allclose(res[1][1].detach().numpy(), res_expected[1][1])


    @pytest.mark.parametrize("interface", interfaces)
    def test_identity_classical_jacobian(self, interface):
        """Test for an identity cjac."""
        import torch

        dev = qp.device("flagquantum.qubit", wires=2)

        @qp.qnode(dev, interface=interface)
        def circuit(x):
            qp.RX(x[0], wires=[0])
            qp.RY(x[1], wires=[1])
            qp.CNOT(wires=[0, 1])
            return qp.expval(qp.PauliZ(0))

        x = torch.tensor([0.543, -0.654], requires_grad=True, dtype=torch.float64)
        res = qp.gradients.param_shift(circuit)(x)
        res_expected = torch.autograd.functional.jacobian(circuit, x)

        assert np.allclose(res[0].detach().numpy(), res_expected[0])
        assert np.allclose(res[1].detach().numpy(), res_expected[1])


@pytest.mark.jax
class TestQnodeJax:
    """Class to the parameter shift transform with some classical processing."""


    interfaces = ["auto", "jax"]


    @pytest.mark.parametrize("interface", interfaces)
    def test_single_measurement_single_param(self, interface):
        """Test for a single measurement and a single param."""
        dev = qp.device("flagquantum.qubit", wires=2)

        import jax

        @qp.qnode(dev, interface=interface)
        def circuit(x):
            qp.RX(2 * x, wires=[0])
            qp.CNOT(wires=[0, 1])
            return qp.expval(qp.PauliZ(0))

        x = jax.numpy.array(0.543)

        res = qp.gradients.param_shift(circuit)(x)

        res_expected = jax.jacobian(circuit)(x)

        assert res.shape == res_expected.shape
        assert np.allclose(res, res_expected)


    @pytest.mark.parametrize("interface", interfaces)
    def test_single_measurement_single_param_2(self, interface):
        """Test for a single measurement and a single param."""
        dev = qp.device("flagquantum.qubit", wires=2)
        import jax

        @qp.qnode(dev, interface=interface)
        def circuit(x):
            qp.RX(x[0], wires=[0])
            qp.CNOT(wires=[0, 1])
            return qp.expval(qp.PauliZ(0))

        x = jax.numpy.array([0.543, 0.2])

        res = qp.gradients.param_shift(circuit)(x)

        res_expected = jax.jacobian(circuit)(x)
        assert res.shape == res_expected.shape
        assert np.allclose(res, res_expected)


    @pytest.mark.parametrize("interface", interfaces)
    def test_single_measurement_probs_single_param(self, interface):
        """Test for a single measurement (probs) and a single param."""
        dev = qp.device("flagquantum.qubit", wires=2)
        import jax

        @qp.qnode(dev, interface=interface)
        def circuit(x):
            qp.RX(2 * x, wires=[0])
            qp.CNOT(wires=[0, 1])
            return qp.probs(wires=[0, 1])

        x = jax.numpy.array(0.543)

        res = qp.gradients.param_shift(circuit)(x)

        res_expected = jax.jacobian(circuit)(x)

        assert res.shape == res_expected.shape
        assert np.allclose(res, res_expected)


    @pytest.mark.parametrize("interface", interfaces)
    def test_single_measurement_probs_single_param_2(self, interface):
        """Test for a single measurement (probs) and a single param."""
        dev = qp.device("flagquantum.qubit", wires=2)

        import jax

        @qp.qnode(dev, interface=interface)
        def circuit(x):
            qp.RX(x[0], wires=[0])
            qp.CNOT(wires=[0, 1])
            return qp.probs(wires=[0, 1])

        x = jax.numpy.array([0.543, 0.2])

        res = qp.gradients.param_shift(circuit)(x)
        res_expected = jax.jacobian(circuit)(x)

        assert np.allclose(res, res_expected)


    @pytest.mark.parametrize("interface", interfaces)
    def test_multi_measurement_single_param(self, interface):
        """Test for multiple measurements and a single param."""
        dev = qp.device("flagquantum.qubit", wires=2)
        import jax

        @qp.qnode(dev, interface=interface)
        def circuit(x):
            qp.RX(x[0], wires=[0])
            qp.CNOT(wires=[0, 1])
            return qp.expval(qp.PauliZ(0)), qp.expval(qp.PauliX(1))

        x = jax.numpy.array([0.543, 0.2])

        res = qp.gradients.param_shift(circuit)(x)

        res_expected = jax.jacobian(circuit)(x)

        assert np.allclose(res[0], res_expected[0])
        assert np.allclose(res[1], res_expected[1])


    @pytest.mark.parametrize("interface", interfaces)
    def test_multi_measurement_expval_probs_single_param(self, interface):
        """Test for multiple measurement (probs) and a single param."""
        dev = qp.device("flagquantum.qubit", wires=2)
        import jax

        @qp.qnode(dev, interface=interface)
        def circuit(x):
            qp.RX(x[0], wires=[0])
            qp.CNOT(wires=[0, 1])
            return qp.expval(qp.PauliZ(0)), qp.probs(wires=[0, 1])

        x = jax.numpy.array([0.543, 0.2])

        res = qp.gradients.param_shift(circuit)(x)

        res_expected = jax.jacobian(circuit)(x)

        assert np.allclose(res[0], res_expected[0])
        assert np.allclose(res[1], res_expected[1])


    @pytest.mark.parametrize("interface", interfaces)
    def test_single_measurement_multiple_params(self, interface):
        """Test for a single measurement and multiple params."""
        dev = qp.device("flagquantum.qubit", wires=2)
        import jax

        @qp.qnode(dev, interface=interface)
        def circuit(x, y):
            qp.RX(x[0], wires=[0])
            qp.RY(y, wires=[1])
            qp.CNOT(wires=[0, 1])
            return qp.expval(qp.PauliZ(0) @ qp.PauliX(1))

        x = jax.numpy.array([0.543, 0.2])
        y = jax.numpy.array(-0.654)

        res = qp.gradients.param_shift(circuit, argnums=[0, 1])(x, y)
        res_expected = jax.jacobian(circuit, argnums=[0, 1])(x, y)

        assert np.allclose(res[0], res_expected[0])
        assert np.allclose(res[1], res_expected[1])


    @pytest.mark.parametrize("interface", interfaces)
    def test_single_measurement_probs_multiple_params(self, interface):
        """Test for a single measurement (probs) and multiple params."""
        dev = qp.device("flagquantum.qubit", wires=2)
        import jax

        @qp.qnode(dev, interface=interface)
        def circuit(x, y):
            qp.RX(x[0], wires=[0])
            qp.RY(y, wires=[1])
            qp.CNOT(wires=[0, 1])
            return qp.probs(wires=[0, 1])

        x = jax.numpy.array([0.543, 0.2])
        y = jax.numpy.array(-0.654)

        res = qp.gradients.param_shift(circuit, argnums=[0, 1])(x, y)
        res_expected = jax.jacobian(circuit, argnums=[0, 1])(x, y)

        assert np.allclose(res[0], res_expected[0])
        assert np.allclose(res[1], res_expected[1])


    @pytest.mark.parametrize("interface", interfaces)
    def test_multiple_measurements_multi_params(self, interface, tol):
        """Test for multiple measurements and multiple params."""
        dev = qp.device("flagquantum.qubit", wires=2)
        import jax

        @qp.qnode(dev, interface=interface)
        def circuit(x, y):
            qp.RX(x[0], wires=[0])
            qp.RY(y, wires=[1])
            qp.CNOT(wires=[0, 1])
            return qp.expval(qp.PauliZ(0)), qp.expval(qp.PauliX(1))

        x = jax.numpy.array([0.543, 0.2])
        y = jax.numpy.array(-0.654)

        res = qp.gradients.param_shift(circuit, argnums=[0, 1])(x, y)

        res_expected = jax.jacobian(circuit, argnums=[0, 1])(x, y)

        assert np.allclose(res[0][0], res_expected[0][0], atol=tol)
        assert np.allclose(res[0][1], res_expected[0][1], atol=tol)
        assert np.allclose(res[1][0], res_expected[1][0], atol=tol)
        assert np.allclose(res[1][1], res_expected[1][1], atol=tol)


    @pytest.mark.parametrize("interface", interfaces)
    def test_multiple_measurements_expval_probs_multi_params(self, interface, tol):
        """Test for multiple measurements (with shape) and multiple params."""
        import jax

        dev = qp.device("flagquantum.qubit", wires=2)

        @qp.qnode(dev, interface=interface)
        def circuit(x, y):
            qp.RX(x[0], wires=[0])
            qp.RY(y, wires=[1])
            qp.CNOT(wires=[0, 1])
            return qp.expval(qp.PauliZ(0)), qp.probs(wires=[0, 1])

        x = jax.numpy.array([0.543, 0.2])
        y = jax.numpy.array(-0.654)

        res = qp.gradients.param_shift(circuit, argnums=[0, 1])(x, y)

        res_expected = jax.jacobian(circuit, argnums=[0, 1])(x, y)

        assert np.allclose(res[0][0], res_expected[0][0], atol=tol)
        assert np.allclose(res[0][1], res_expected[0][1], atol=tol)
        assert np.allclose(res[1][0], res_expected[1][0], atol=tol)
        assert np.allclose(res[1][1], res_expected[1][1], atol=tol)


    @pytest.mark.parametrize("interface", interfaces)
    def test_identity_classical_jacobian(self, interface, tol):
        """Test for an identity cjac."""
        import jax

        dev = qp.device("flagquantum.qubit", wires=2)

        @qp.qnode(dev, interface=interface)
        def circuit(x):
            qp.RX(x[0], wires=[0])
            qp.RY(x[1], wires=[1])
            qp.CNOT(wires=[0, 1])
            return qp.expval(qp.PauliZ(0))

        x = jax.numpy.array([0.543, -0.654])
        res = qp.gradients.param_shift(circuit)(x)
        res_expected = jax.jacobian(circuit)(x)

        assert np.allclose(res[0], res_expected[0], atol=tol)
        assert np.allclose(res[1], res_expected[1], atol=tol)


@pytest.mark.jax
class TestQnodeJaxJit:
    """Class to the parameter shift transform with some classical processing."""


    interfaces = ["auto", "jax-jit"]


    @pytest.mark.parametrize("interface", interfaces)
    def test_single_measurement_single_param(self, interface):
        """Test for a single measurement and a single param."""
        dev = qp.device("flagquantum.qubit", wires=2)

        import jax

        @qp.qnode(dev, interface=interface, cache=False)
        def circuit(x):
            qp.RX(2 * x, wires=[0])
            qp.CNOT(wires=[0, 1])
            return qp.expval(qp.PauliZ(0))

        x = jax.numpy.array(0.543)

        res = jax.jit(qp.gradients.param_shift(circuit))(x)

        res_expected = jax.jacobian(circuit)(x)

        assert res.shape == res_expected.shape
        assert np.allclose(res, res_expected)


    @pytest.mark.parametrize("interface", interfaces)
    def test_single_measurement_single_param_2(self, interface):
        """Test for a single measurement and a single param."""
        dev = qp.device("flagquantum.qubit", wires=2)
        import jax

        @qp.qnode(dev, interface=interface, cache=False)
        def circuit(x):
            qp.RX(x[0], wires=[0])
            qp.CNOT(wires=[0, 1])
            return qp.expval(qp.PauliZ(0))

        x = jax.numpy.array([0.543, 0.2])

        res = qp.gradients.param_shift(circuit)(x)

        res_expected = jax.jacobian(circuit)(x)

        assert res.shape == res_expected.shape
        assert np.allclose(res, res_expected)


    @pytest.mark.parametrize("interface", interfaces)
    def test_single_measurement_probs_single_param(self, interface):
        """Test for a single measurement (probs) and a single param."""
        dev = qp.device("flagquantum.qubit", wires=2)
        import jax

        @qp.qnode(dev, interface=interface, cache=False)
        def circuit(x):
            qp.RX(2 * x, wires=[0])
            qp.CNOT(wires=[0, 1])
            return qp.probs(wires=[0, 1])

        x = jax.numpy.array(0.543)

        res = jax.jit(qp.gradients.param_shift(circuit))(x)

        res_expected = jax.jacobian(circuit)(x)

        assert res.shape == res_expected.shape
        assert np.allclose(res, res_expected)


    @pytest.mark.parametrize("interface", interfaces)
    def test_single_measurement_probs_single_param_2(self, interface):
        """Test for a single measurement (probs) and a single param."""
        dev = qp.device("flagquantum.qubit", wires=2)

        import jax

        @qp.qnode(dev, interface=interface, cache=False)
        def circuit(x):
            qp.RX(x[0], wires=[0])
            qp.CNOT(wires=[0, 1])
            return qp.probs(wires=[0, 1])

        x = jax.numpy.array([0.543, 0.2])

        res = jax.jit(qp.gradients.param_shift(circuit))(x)
        res_expected = jax.jacobian(circuit)(x)

        assert np.allclose(res, res_expected)


    @pytest.mark.parametrize("interface", interfaces)
    def test_multi_measurement_single_param(self, interface):
        """Test for multiple measurements and a single param."""
        dev = qp.device("flagquantum.qubit", wires=2)
        import jax

        @qp.qnode(dev, interface=interface, cache=False)
        def circuit(x):
            qp.RX(x[0], wires=[0])
            qp.CNOT(wires=[0, 1])
            return qp.expval(qp.PauliZ(0)), qp.expval(qp.PauliX(1))

        x = jax.numpy.array([0.543, 0.2])

        res = jax.jit(qp.gradients.param_shift(circuit))(x)

        res_expected = jax.jacobian(circuit)(x)

        assert np.allclose(res[0], res_expected[0])
        assert np.allclose(res[1], res_expected[1])


    @pytest.mark.parametrize("interface", interfaces)
    def test_multi_measurement_expval_probs_single_param(self, interface):
        """Test for multiple measurement (expval,probs) and a single param."""
        dev = qp.device("flagquantum.qubit", wires=2)
        import jax

        @qp.qnode(dev, interface=interface, cache=False)
        def circuit(x):
            qp.RX(x[0], wires=[0])
            qp.CNOT(wires=[0, 1])
            return qp.expval(qp.PauliZ(0)), qp.probs(wires=[0, 1])

        x = jax.numpy.array([0.543, 0.2])

        res = jax.jit(qp.gradients.param_shift(circuit))(x)

        res_expected = jax.jacobian(circuit)(x)

        assert np.allclose(res[0], res_expected[0])
        assert np.allclose(res[1], res_expected[1])


    @pytest.mark.parametrize("interface", interfaces)
    def test_single_measurement_multiple_params(self, interface):
        """Test for a single measurement and multiple params."""
        dev = qp.device("flagquantum.qubit", wires=2)
        import jax

        @qp.qnode(dev, interface=interface, cache=False)
        def circuit(x, y):
            qp.RX(x[0], wires=[0])
            qp.RY(y, wires=[1])
            qp.CNOT(wires=[0, 1])
            return qp.expval(qp.PauliZ(0) @ qp.PauliX(1))

        x = jax.numpy.array([0.543, 0.2])
        y = jax.numpy.array(-0.654)

        res = jax.jit(qp.gradients.param_shift(circuit, argnums=[0, 1]))(x, y)
        res_expected = jax.jacobian(circuit, argnums=[0, 1])(x, y)

        assert np.allclose(res[0], res_expected[0])
        assert np.allclose(res[1], res_expected[1])


    @pytest.mark.parametrize("interface", interfaces)
    def test_single_measurement_probs_multiple_params(self, interface):
        """Test for a single measurement (probs) and multiple params."""
        dev = qp.device("flagquantum.qubit", wires=2)
        import jax

        @qp.qnode(dev, interface=interface, cache=False)
        def circuit(x, y):
            qp.RX(x[0], wires=[0])
            qp.RY(y, wires=[1])
            qp.CNOT(wires=[0, 1])
            return qp.probs(wires=[0, 1])

        x = jax.numpy.array([0.543, 0.2])
        y = jax.numpy.array(-0.654)

        res = jax.jit(qp.gradients.param_shift(circuit, argnums=[0, 1]))(x, y)
        res_expected = jax.jacobian(circuit, argnums=[0, 1])(x, y)

        assert np.allclose(res[0], res_expected[0])
        assert np.allclose(res[1], res_expected[1])


    @pytest.mark.parametrize("interface", interfaces)
    def test_multiple_measurement_multi_params(self, interface, tol):
        """Test for multiple measurements and multiple params."""
        dev = qp.device("flagquantum.qubit", wires=2)
        import jax

        @qp.qnode(dev, interface=interface, cache=False)
        def circuit(x, y):
            qp.RX(x[0], wires=[0])
            qp.RY(y, wires=[1])
            qp.CNOT(wires=[0, 1])
            return qp.expval(qp.PauliZ(0)), qp.expval(qp.PauliX(1))

        x = jax.numpy.array([0.543, 0.2])
        y = jax.numpy.array(-0.654)

        res = jax.jit(qp.gradients.param_shift(circuit, argnums=[0, 1]))(x, y)

        res_expected = jax.jacobian(circuit, argnums=[0, 1])(x, y)

        assert np.allclose(res[0][0], res_expected[0][0], atol=tol)
        assert np.allclose(res[0][1], res_expected[0][1], atol=tol)
        assert np.allclose(res[1][0], res_expected[1][0], atol=tol)
        assert np.allclose(res[1][1], res_expected[1][1], atol=tol)


    @pytest.mark.parametrize("interface", interfaces)
    def test_multiple_measurements_expval_probs_multi_params(self, interface, tol):
        """Test for multiple measurements (expval, probs) and multiple params."""
        import jax

        dev = qp.device("flagquantum.qubit", wires=2)

        @qp.qnode(dev, interface=interface, cache=False)
        def circuit(x, y):
            qp.RX(x[0], wires=[0])
            qp.RY(y, wires=[1])
            qp.CNOT(wires=[0, 1])
            return qp.expval(qp.PauliZ(0)), qp.probs(wires=[0, 1])

        x = jax.numpy.array([0.543, 0.2])
        y = jax.numpy.array(-0.654)

        res = jax.jit(qp.gradients.param_shift(circuit, argnums=[0, 1]))(x, y)

        res_expected = jax.jacobian(circuit, argnums=[0, 1])(x, y)

        assert np.allclose(res[0][0], res_expected[0][0], atol=tol)
        assert np.allclose(res[0][1], res_expected[0][1], atol=tol)
        assert np.allclose(res[1][0], res_expected[1][0], atol=tol)
        assert np.allclose(res[1][1], res_expected[1][1], atol=tol)


    @pytest.mark.parametrize("interface", interfaces)
    def test_identity_classical_jacobian(self, interface, tol):
        """Test for an identity cjac."""
        import jax

        dev = qp.device("flagquantum.qubit", wires=2)

        @qp.qnode(dev, interface=interface, cache=False)
        def circuit(x):
            qp.RX(x[0], wires=[0])
            qp.RY(x[1], wires=[1])
            qp.CNOT(wires=[0, 1])
            return qp.expval(qp.PauliZ(0))

        x = jax.numpy.array([0.543, -0.654])
        res = jax.jit(qp.gradients.param_shift(circuit))(x)
        res_expected = jax.jacobian(circuit)(x)

        assert np.allclose(res[0], res_expected[0], atol=tol)
        assert np.allclose(res[1], res_expected[1], atol=tol)


    @pytest.mark.parametrize("interface", interfaces)
    def test_identity_classical_jacobian_multi_meas(self, interface, tol):
        """Test for an identity cjac with qjac multiple measurements."""
        import jax

        dev = qp.device("flagquantum.qubit", wires=2)

        @qp.qnode(dev, interface=interface, cache=False)
        def circuit(x):
            qp.RX(x[0], wires=[0])
            qp.RY(x[1], wires=[1])
            qp.CNOT(wires=[0, 1])
            return qp.expval(qp.PauliZ(0)), qp.expval(qp.PauliZ(1))

        x = jax.numpy.array([0.543, -0.654])
        res = jax.jit(qp.gradients.param_shift(circuit))(x)
        res_expected = jax.jacobian(circuit)(x)

        assert np.allclose(res[0], res_expected[0], atol=tol)
        assert np.allclose(res[1], res_expected[1], atol=tol)


@pytest.mark.parametrize("argnums", [[0], [1], [0, 1]])
@pytest.mark.parametrize("interface", ["jax"])
@pytest.mark.jax
class TestJaxArgnums:
    """Class to test the integration of argnums (Jax) and the parameter shift transform."""


    def test_argnum_error(self, argnums, interface):
        """Test that giving argnum to Jax, raises an error."""
        import jax

        dev = qp.device("flagquantum.qubit", wires=2)

        @qp.qnode(dev, interface=interface)
        def circuit(x, y):
            qp.RX(x[0], wires=[0])
            qp.RY(y, wires=[1])
            qp.CNOT(wires=[0, 1])
            return qp.expval(qp.PauliZ(0) @ qp.PauliX(1))

        x = jax.numpy.array([0.543, 0.2])
        y = jax.numpy.array(-0.654)

        with pytest.raises(
            QuantumFunctionError,
            match="argnum does not work with the Jax interface. You should use argnums instead.",
        ):
            qp.gradients.param_shift(circuit, argnum=argnums)(x, y)


    def test_single_expectation_value(self, argnums, interface):
        """Test for single expectation value."""
        import jax

        dev = qp.device("flagquantum.qubit", wires=2)

        @qp.qnode(dev, interface=interface)
        def circuit(x, y):
            qp.RX(x[0], wires=[0])
            qp.RY(y, wires=[1])
            qp.CNOT(wires=[0, 1])
            return qp.expval(qp.PauliZ(0) @ qp.PauliX(1))

        x = jax.numpy.array([0.543, 0.2])
        y = jax.numpy.array(-0.654)

        res = qp.gradients.param_shift(circuit, argnums=argnums)(x, y)

        expected_0 = np.array([-np.sin(y) * np.sin(x[0]), 0])
        expected_1 = np.array(np.cos(y) * np.cos(x[0]))

        if argnums == [0]:
            assert np.allclose(res, expected_0)
        if argnums == [1]:
            assert np.allclose(res, expected_1)
        if argnums == [0, 1]:
            assert np.allclose(res[0], expected_0)
            assert np.allclose(res[1], expected_1)


    def test_single_probs(self, argnums, interface):
        """Test for single probs."""
        import jax

        dev = qp.device("flagquantum.qubit", wires=2)

        @qp.qnode(dev, interface=interface)
        def circuit(x, y):
            qp.RX(x[0], wires=[0])
            qp.RY(y, wires=[1])
            qp.CNOT(wires=[0, 1])
            return qp.probs()

        x = jax.numpy.array([0.543, 0.2])
        y = jax.numpy.array(-0.654)

        res = qp.gradients.param_shift(circuit, argnums=argnums)(x, y)

        c_x, s_x = np.cos(x / 2), np.sin(x / 2)
        c_y, s_y = np.cos(y / 2), np.sin(y / 2)
        sqrt_probs = np.array([c_x * c_y, c_x * s_y, s_x * s_y, s_x * c_y])
        dsqrt_probs_0 = 0.5 * np.array([-s_x * c_y, -s_x * s_y, c_x * s_y, c_x * c_y])
        dsqrt_probs_0[:, 1] = 0.0  # Second parameter in x is not being used
        dsqrt_probs_1 = 0.5 * np.array([-c_x * s_y, c_x * c_y, s_x * c_y, -s_x * s_y])[:, 0]
        expected_0 = 2 * sqrt_probs * dsqrt_probs_0
        expected_1 = 2 * sqrt_probs[:, 0] * dsqrt_probs_1

        if argnums == [0]:
            assert np.allclose(res, expected_0)
        if argnums == [1]:
            assert np.allclose(res, expected_1)
        if argnums == [0, 1]:
            assert np.allclose(res[0], expected_0)
            assert np.allclose(res[1], expected_1)


    def test_multi_expectation_values(self, argnums, interface):
        """Test for multiple expectation values."""
        import jax

        dev = qp.device("flagquantum.qubit", wires=2)

        @qp.qnode(dev, interface=interface)
        def circuit(x, y):
            qp.RX(x[0], wires=[0])
            qp.RY(y, wires=[1])
            qp.CNOT(wires=[0, 1])
            return qp.expval(qp.PauliZ(0)), qp.expval(qp.PauliX(1))

        x = jax.numpy.array([0.543, 0.2])
        y = jax.numpy.array(-0.654)

        res = qp.gradients.param_shift(circuit, argnums=argnums)(x, y)

        expected_0 = np.array([[-np.sin(x[0]), 0.0], [0.0, 0.0]])
        expected_1 = np.array([0, np.cos(y)])

        if argnums == [0]:
            assert np.allclose(res[0], expected_0[0])
            assert np.allclose(res[1], expected_0[1])
        if argnums == [1]:
            assert np.allclose(res[0][0], expected_1[0])
            assert np.allclose(res[1][0], expected_1[1])
        if argnums == [0, 1]:
            assert np.allclose(res[0][0], expected_0[0])
            assert np.allclose(res[0][1], expected_0[1])
            assert np.allclose(res[1][0], expected_1[0])
            assert np.allclose(res[1][1], expected_1[1])


    def test_hessian(self, argnums, interface):
        """Test for hessian."""
        import jax

        dev = qp.device("flagquantum.qubit", wires=2)

        @qp.qnode(dev, interface=interface)
        def circuit(x, y):
            qp.RX(x[0], wires=[0])
            qp.RY(x[1], wires=[1])
            qp.RY(y, wires=[1])
            return qp.var(qp.PauliZ(0) @ qp.PauliX(1))

        x = jax.numpy.array([0.543, -0.654])
        y = jax.numpy.array(-0.123)

        res = jax.jacobian(qp.gradients.param_shift(circuit, argnums=argnums), argnums=argnums)(
            x, y
        )
        res_expected = jax.hessian(circuit, argnums=argnums)(x, y)

        if len(argnums) == 1:
            # jax.hessian produces an additional tuple axis, which we have to index away here
            assert np.allclose(res, res_expected[0])
        else:
            # The Hessian is a 2x2 nested tuple "matrix" for argnums=[0, 1]
            for r, r_e in zip(res, res_expected):
                for r_, r_e_ in zip(r, r_e):
                    assert np.allclose(r_, r_e_)
