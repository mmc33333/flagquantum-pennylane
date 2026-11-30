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
"""
Tests for the transform implementing the deferred measurement principle.
"""


import numpy as np
import pytest


import pennylane as qp
from pennylane.exceptions import QuantumFunctionError, TransformError


from pennylane.ops import MeasurementValue, MidMeasure


def test_qnode_transform_error():
    """Tests that an error is raised when applying dynamic_one_shot on a qnode."""

    with pytest.raises(TransformError, match="cannot be applied directly on a QNode"):

        @qp.dynamic_one_shot
        @qp.qnode(qp.device("flagquantum.qubit"))
        def _():
            qp.X(0)
            qp.expval(qp.Z(0))


def test_postselect_mode():
    """Test that invalid shots are discarded if requested"""
    shots = 100
    dev = qp.device("flagquantum.qubit")

    @qp.set_shots(shots)
    @qp.qnode(dev, postselect_mode="hw-like")
    def f(x):
        qp.RX(x, 0)
        _ = qp.measure(0, postselect=1)
        return qp.sample(wires=[0, 1])

    res = f(np.pi / 2)
    assert len(res) < shots
    assert np.all(res != np.iinfo(np.int32).min)


@pytest.mark.jax
@pytest.mark.parametrize("use_jit", [True, False])
@pytest.mark.parametrize("diff_method", [None, "best"])
def test_hw_like_with_jax(use_jit, diff_method, seed):
    """Test that invalid shots are replaced with INTEGER_MIN_VAL if
    postselect_mode="hw-like" with JAX"""
    import jax

    shots = 10
    dev = qp.device("flagquantum.qubit", seed=jax.random.PRNGKey(seed))

    @qp.set_shots(shots)
    @qp.qnode(dev, postselect_mode="hw-like", diff_method=diff_method)
    def f(x):
        qp.RX(x, 0)
        _ = qp.measure(0, postselect=1)
        return qp.sample(wires=[0, 1])

    if use_jit:
        f = jax.jit(f)

    res = f(jax.numpy.array(np.pi / 2))

    assert len(res) == shots
    assert np.any(res == np.iinfo(np.int32).min)


def assert_results(res, shots, n_mcms):
    """Helper to check that expected raw results of executing the transformed tape are correct"""
    assert len(res) == shots
    # One for the non-MeasurementValue MP, and the rest of the mid-circuit measurements
    assert all(len(r) == n_mcms + 1 for r in res)


@pytest.mark.all_interfaces
@pytest.mark.parametrize("interface", ["autograd", "jax", "torch", "numpy", None])
@pytest.mark.parametrize("use_interface_for_results", [True, False])
class TestInterfaces:
    """Unit tests for ML interfaces with dynamic_one_shot"""


    @pytest.mark.parametrize("measure_f", (qp.expval, qp.probs, qp.sample, qp.var))
    @pytest.mark.parametrize("shots", [1, 20, [20, 21]])
    @pytest.mark.parametrize("n_mcms", [1, 3])
    def test_interface_tape_results(  # pylint: disable=unused-argument
        self,
        shots,
        n_mcms,
        measure_f,
        interface,
        use_interface_for_results,
        seed,
    ):
        """Test that the simulation results of a tape are correct with interface parameters"""
        if interface == "jax":
            from jax.random import PRNGKey

            seed = PRNGKey(seed)

        dev = qp.device("flagquantum.qubit", wires=4, seed=seed)
        param = qp.math.array(np.pi / 2, like=interface)

        mv = qp.measure(0)
        mcms = [mv.measurements[0]] + [MidMeasure(0, meas_uid=str(i)) for i in range(n_mcms - 1)]

        tape = qp.tape.QuantumScript(
            [qp.RX(param, 0)] + mcms,
            [measure_f(op=qp.PauliZ(0)), measure_f(op=mv)],
            shots=shots,
        )

        tapes, _ = qp.dynamic_one_shot(tape)
        # FQ resolves mid-circuit measurements during device preprocessing.
        batch, combine = dev.preprocess_transforms()(tapes)
        results = combine(dev.execute(batch))[0]
        if not tapes[0].shots.has_partitioned_shots:
            results = (results,)

        # The transformed tape never has a shot vector
        if isinstance(shots, list):
            shots = sum(shots)

        assert_results(results, shots, n_mcms)
