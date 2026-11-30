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
Tests for the add_noise transform.
"""

from pennylane_cpu.backend import cpu_device


import numpy as np
import pytest


import pennylane as qp
from pennylane.core.qscript import QuantumScript
from pennylane.core.transforms import BoundTransform, CompilePipeline
from pennylane.noise.add_noise import _get_transform_program, add_noise


class TestAddNoiseInterface:
    """Tests for the add_noise transform using input qnode and devices"""


    def test_add_noise_qnode(self):
        """Test that a QNode with add_noise decorator gives a different result."""
        dev = qp.device("flagquantum.qubit", wires=2, mode="density_matrix")

        c, n = qp.noise.op_in([qp.RY, qp.RZ]), qp.noise.partial_wires(qp.AmplitudeDamping, 0.4)

        @add_noise(noise_model=qp.NoiseModel({c: n}))
        @qp.qnode(dev)
        def f_noisy(w, x, y, z):
            qp.RX(w, wires=0)
            qp.RY(x, wires=1)
            qp.CNOT(wires=[0, 1])
            qp.RY(y, wires=0)
            qp.RX(z, wires=1)
            return qp.expval(qp.PauliZ(0) @ qp.PauliZ(1))

        @qp.qnode(dev)
        def f(w, x, y, z):
            qp.RX(w, wires=0)
            qp.RY(x, wires=1)
            qp.CNOT(wires=[0, 1])
            qp.RY(y, wires=0)
            qp.RX(z, wires=1)
            return qp.expval(qp.PauliZ(0) @ qp.PauliZ(1))

        @qp.qnode(dev)
        def g(w, x, y, z):
            qp.RX(w, wires=0)
            qp.RY(x, wires=1)
            qp.AmplitudeDamping(0.4, wires=1)
            qp.CNOT(wires=[0, 1])
            qp.RY(y, wires=0)
            qp.AmplitudeDamping(0.4, wires=0)
            qp.RX(z, wires=1)
            return qp.expval(qp.PauliZ(0) @ qp.PauliZ(1))

        args = [0.1, 0.2, 0.3, 0.4]

        assert not np.isclose(f_noisy(*args), f(*args))
        assert np.isclose(f_noisy(*args), g(*args))


    @pytest.mark.parametrize("dev_name", ["default.qubit", "default.mixed"])
    def test_add_noise_dev(self, dev_name):
        """Test if an device transformed by the add_noise transform does successfully add noise to
        subsequent circuit executions"""
        with qp.queuing.AnnotatedQueue() as q_in_tape:
            qp.RX(0.9, wires=0)
            qp.RY(0.4, wires=1)
            qp.CNOT(wires=[0, 1])
            qp.RY(0.5, wires=0)
            qp.RX(0.6, wires=1)
            qp.expval(qp.PauliZ(0) @ qp.PauliZ(1))
            qp.expval(qp.PauliZ(0))

        in_tape = QuantumScript.from_queue(q_in_tape)
        dev = cpu_device(dev_name, wires=2)

        program = dev.preprocess_transforms()
        res_without_noise = qp.execute(
            [in_tape], dev, qp.gradients.param_shift, transform_program=program
        )

        c, n = qp.noise.op_in([qp.RX, qp.RY]), qp.noise.partial_wires(qp.PhaseShift, 0.4)
        new_dev = add_noise(dev, noise_model=qp.NoiseModel({c: n}))
        new_program = new_dev.preprocess_transforms()
        [tape], _ = new_program([in_tape])
        res_with_noise = qp.execute(
            [in_tape], new_dev, qp.gradients.param_shift, transform_program=new_program
        )

        with qp.queuing.AnnotatedQueue() as q_tape_exp:
            qp.RX(0.9, wires=0)
            qp.PhaseShift(0.4, wires=0)
            qp.RY(0.4, wires=1)
            qp.PhaseShift(0.4, wires=1)
            qp.CNOT(wires=[0, 1])
            qp.RY(0.5, wires=0)
            qp.PhaseShift(0.4, wires=0)
            qp.RX(0.6, wires=1)
            qp.PhaseShift(0.4, wires=1)
            qp.expval(qp.PauliZ(0) @ qp.PauliZ(1))
            qp.expval(qp.PauliZ(0))

        tape_exp = QuantumScript.from_queue(q_tape_exp)
        assert all(o1.name == o2.name for o1, o2 in zip(tape.operations, tape_exp.operations))
        assert all(o1.wires == o2.wires for o1, o2 in zip(tape.operations, tape_exp.operations))
        assert all(
            np.allclose(o1.parameters, o2.parameters)
            for o1, o2 in zip(tape.operations, tape_exp.operations)
        )
        assert len(tape.measurements) == 2
        assert tape.observables[0].name == "Prod"

        assert tape.observables[0].wires.tolist() == [0, 1]
        assert isinstance(tape.measurements[0], qp.measurements.ExpectationMP)
        assert tape.observables[1].name == "PauliZ"
        assert tape.observables[1].wires.tolist() == [0]
        assert isinstance(tape.measurements[1], qp.measurements.ExpectationMP)

        assert not np.allclose(res_without_noise, res_with_noise)


    def test_add_noise_template(self):
        """Test that noisy ops are inserted correctly into a decomposed template"""
        dev = qp.device("flagquantum.qubit", wires=2, mode="density_matrix")

        c, n = qp.noise.op_in([qp.RX, qp.RY]), qp.noise.partial_wires(qp.PhaseDamping, 0.3)

        @add_noise(noise_model=qp.NoiseModel({c: n}))
        @qp.qnode(dev)
        def f1(w1, w2):
            qp.SimplifiedTwoDesign(w1, w2, wires=[0, 1])
            return qp.expval(qp.PauliZ(0))

        @qp.qnode(dev)
        def f2(w1, w2):
            qp.RY(w1[0], wires=0)
            qp.PhaseDamping(0.3, wires=0)
            qp.RY(w1[1], wires=1)
            qp.PhaseDamping(0.3, wires=1)
            qp.CZ(wires=[0, 1])
            qp.RY(w2[0][0][0], wires=0)
            qp.PhaseDamping(0.3, wires=0)
            qp.RY(w2[0][0][1], wires=1)
            qp.PhaseDamping(0.3, wires=1)
            return qp.expval(qp.PauliZ(0))

        w1 = np.random.random(2)
        w2 = np.random.random((1, 1, 2))

        assert np.allclose(f1(w1, w2), f2(w1, w2))


    def test_add_noise_with_non_qwc_obs_and_mid_meas(self):
        """Test that the add_noise transform catches and reports errors from the enclosed function."""

        dev = qp.device("flagquantum.qubit", wires=5)

        fcond = qp.noise.wires_in([0, 1])

        def noise(op, **kwargs):  # pylint: disable=unused-argument
            qp.CNOT(wires=[1, 0])
            qp.CRX(kwargs["noise_param"], wires=[0, 1])

        @qp.qnode(dev)
        @add_noise(noise_model=qp.NoiseModel({fcond: noise}, noise_param=0.3))
        def noisy_circuit(circuit_param):
            qp.RY(circuit_param, wires=0)
            qp.Hadamard(wires=0)
            qp.T(wires=0)
            m0 = qp.measure(0)
            m1 = qp.measure(1)
            qp.cond(~m0 & m1 == 0, qp.X)(wires=2)
            return qp.expval(qp.PauliX(0)), qp.expval(qp.PauliY(0)), qp.expval(qp.PauliZ(0))

        @qp.qnode(dev)
        def explicit_circuit(circuit_param):
            qp.RY(circuit_param, wires=0)
            noise(op=None, noise_param=0.3)
            qp.Hadamard(wires=0)
            noise(op=None, noise_param=0.3)
            qp.T(wires=0)
            noise(op=None, noise_param=0.3)
            m0 = qp.measure(0)
            noise(op=None, noise_param=0.3)
            m1 = qp.measure(1)
            noise(op=None, noise_param=0.3)
            qp.cond(~m0 & m1 == 0, qp.X)(wires=2)
            return qp.expval(qp.PauliX(0)), qp.expval(qp.PauliY(0)), qp.expval(qp.PauliZ(0))

        assert np.allclose(noisy_circuit(0.4), explicit_circuit(0.4))


    def test_add_noise_with_readout_errors(self):
        """Test that a add_noise works with readout errors."""
        dev = qp.device("flagquantum.qubit", wires=2, mode="density_matrix")

        fc, fn = qp.noise.op_in([qp.RY, qp.RZ]), qp.noise.partial_wires(qp.AmplitudeDamping, 0.4)
        mc, mn = (qp.noise.meas_eq(qp.expval) | qp.noise.meas_eq(qp.var)) & qp.noise.wires_in(
            [0, 1]
        ), qp.noise.partial_wires(qp.PhaseFlip, 0.2)

        @add_noise(noise_model=qp.NoiseModel({fc: fn}, {mc: mn}))
        @qp.qnode(dev)
        def f_noisy(w, x, y, z):
            qp.RX(w, wires=0)
            qp.RY(x, wires=1)
            qp.CNOT(wires=[0, 1])
            qp.RY(y, wires=0)
            qp.RX(z, wires=1)
            return (
                qp.expval(qp.PauliZ(0) @ qp.PauliZ(1)),
                qp.probs(op=qp.Z(0) @ qp.Z(1)),
                qp.purity(wires=0),
                qp.var(qp.PauliZ(0) @ qp.PauliZ(1)),
            )

        args = [0.1, 0.2, 0.3, 0.4]

        results = []
        for mp in [
            qp.expval(qp.PauliZ(0) @ qp.PauliZ(1)),
            qp.var(qp.PauliZ(0) @ qp.PauliZ(1)),
        ]:

            @qp.qnode(dev)
            def f(w, x, y, z):
                qp.RX(w, wires=0)
                qp.RY(x, wires=1)
                qp.AmplitudeDamping(0.4, wires=1)
                qp.CNOT(wires=[0, 1])
                qp.RY(y, wires=0)
                qp.AmplitudeDamping(0.4, wires=0)
                qp.RX(z, wires=1)
                qp.PhaseFlip(0.2, wires=0)
                qp.PhaseFlip(0.2, wires=1)
                return qp.apply(mp)  # pylint: disable=cell-var-from-loop

            results.append(f(*args))

        for mp in [qp.probs(op=qp.Z(0) @ qp.Z(1)), qp.purity(wires=0)]:

            @qp.qnode(dev)
            def g(w, x, y, z):
                qp.RX(w, wires=0)
                qp.RY(x, wires=1)
                qp.AmplitudeDamping(0.4, wires=1)
                qp.CNOT(wires=[0, 1])
                qp.RY(y, wires=0)
                qp.AmplitudeDamping(0.4, wires=0)
                qp.RX(z, wires=1)
                return qp.apply(mp)  # pylint: disable=cell-var-from-loop

            results.append(g(*args))

        noise_res = f_noisy(*args)
        assert qp.math.allclose(results[0], noise_res[0])
        assert qp.math.allclose(results[2], noise_res[1])
        assert qp.math.allclose(results[3], noise_res[2])
        assert qp.math.allclose(results[1], noise_res[3])


class TestAddNoiseLevels:
    """Tests for custom insertion of add_noise transform at correct level."""


    @pytest.mark.xfail(strict=False, reason="https://github.com/PennyLaneAI/pennylane/issues/8779")
    @pytest.mark.parametrize(
        "level1, level2",
        [
            ("top", 0),
            (0, slice(0, 0)),
            ("user", 4),
            ("user", slice(0, 4)),
            (-1, slice(0, -1)),
            ("device", slice(0, None)),
        ],
    )
    def test_add_noise_level(self, level1, level2):
        """Test that add_noise can be inserted to correct level in the CompilePipeline"""
        dev = qp.device("flagquantum.qubit", wires=2, mode="density_matrix")

        @qp.metric_tensor
        @qp.transforms.undo_swaps
        @qp.transforms.merge_rotations
        @qp.transforms.cancel_inverses
        @qp.qnode(dev, diff_method="parameter-shift", gradient_kwargs={"shifts": np.pi / 4})
        def f(w, x, y, z):
            qp.RX(w, wires=0)
            qp.RY(x, wires=1)
            qp.CNOT(wires=[0, 1])
            qp.RY(y, wires=0)
            qp.RX(z, wires=1)
            return qp.expval(qp.Z(0) @ qp.Z(1))

        fcond = qp.noise.op_eq(qp.RX)
        fcall = qp.noise.partial_wires(qp.PhaseDamping, 0.4)
        noise_model = qp.NoiseModel({fcond: fcall})

        noisy_qnode = add_noise(f, noise_model=noise_model, level=level1)

        transform_level1 = noisy_qnode.compile_pipeline
        transform_level2 = _get_transform_program(f, level=level2)
        transform_level2.add_transform(add_noise, noise_model=noise_model, level=level1)

        assert len(transform_level1) == len(transform_level2) + bool(level1 == "user")
        for t1, t2 in zip(transform_level1, transform_level2):
            if t1.tape_transform.__name__ == t2.tape_transform.__name__ == "expand_fn":
                continue
            assert t1 == t2


    def test_add_noise_level_with_final(self):
        """Test that add_noise can be inserted in the CompilePipeline with a final transform"""
        dev = qp.device("flagquantum.qubit", wires=2, mode="density_matrix")

        @qp.metric_tensor
        @qp.transforms.undo_swaps
        @qp.transforms.merge_rotations
        @qp.transforms.cancel_inverses
        @qp.qnode(dev, diff_method="parameter-shift", gradient_kwargs={"shifts": np.pi / 4})
        def f(w, x, y, z):
            qp.RX(w, wires=0)
            qp.RY(x, wires=1)
            qp.CNOT(wires=[0, 1])
            qp.RY(y, wires=0)
            qp.RX(z, wires=1)
            return qp.expval(qp.Z(0) @ qp.Z(1))

        fcond = qp.noise.op_eq(qp.RX)
        fcall = qp.noise.partial_wires(qp.PhaseDamping, 0.4)
        noise_model = qp.NoiseModel({fcond: fcall})

        noisy_qnode = add_noise(f, noise_model=noise_model)

        transform_level1 = _get_transform_program(f)
        transform_level2 = _get_transform_program(noisy_qnode)

        assert len(transform_level1) == len(transform_level2) - 1
        assert transform_level2[4].tape_transform == qp.metric_tensor.tape_transform
        assert transform_level2[5].tape_transform == add_noise.tape_transform
