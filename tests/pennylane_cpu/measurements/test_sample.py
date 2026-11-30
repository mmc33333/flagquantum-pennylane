# Copyright 2018-2020 Xanadu Quantum Technologies Inc.

# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at

#     http://www.apache.org/licenses/LICENSE-2.0

# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Unit tests for the sample module"""


import numpy as np
import pytest


import pennylane as qp


class TestSample:  # pylint: disable=too-many-public-methods
    """Tests for the sample function"""


    def test_sample_combination(self):
        """Test the output of combining expval, var and sample"""
        n_sample = 10

        dev = qp.device("flagquantum.qubit", wires=3)

        @qp.set_shots(n_sample)
        @qp.qnode(dev, diff_method="parameter-shift")
        def circuit():
            qp.RX(0.54, wires=0)

            return qp.sample(qp.PauliZ(0)), qp.expval(qp.PauliX(1)), qp.var(qp.PauliY(2))

        result = circuit()

        assert len(result) == 3
        assert np.array_equal(result[0].shape, (n_sample,))
        # pylint: disable-next=protected-access
        assert circuit._qfunc_output[0].shape(shots=n_sample, num_device_wires=3) == (n_sample,)
        assert isinstance(result[1], np.float64)
        assert isinstance(result[2], np.float64)


    def test_single_wire_sample(self):
        """Test the return type and shape of sampling a single wire"""
        n_sample = 10

        dev = qp.device("flagquantum.qubit", wires=1)

        @qp.set_shots(n_sample)
        @qp.qnode(dev)
        def circuit():
            qp.RX(0.54, wires=0)
            return qp.sample(qp.PauliZ(0))

        result = circuit()

        assert isinstance(result, np.ndarray)
        assert np.array_equal(result.shape, (n_sample,))
        # pylint: disable-next=protected-access
        assert circuit._qfunc_output.shape(shots=n_sample, num_device_wires=1) == (n_sample,)


    def test_multi_wire_sample_regular_shape(self):
        """Test the return type and shape of sampling multiple wires
        where a rectangular array is expected"""
        # pylint: disable=protected-access
        n_sample = 10

        dev = qp.device("flagquantum.qubit", wires=3)

        @qp.set_shots(n_sample)
        @qp.qnode(dev)
        def circuit():
            return qp.sample(qp.PauliZ(0)), qp.sample(qp.PauliZ(1)), qp.sample(qp.PauliZ(2))

        result = circuit()

        assert circuit._qfunc_output[0].shape(shots=n_sample, num_device_wires=3) == (n_sample,)
        assert circuit._qfunc_output[1].shape(shots=n_sample, num_device_wires=3) == (n_sample,)
        assert circuit._qfunc_output[2].shape(shots=n_sample, num_device_wires=3) == (n_sample,)

        # If all the dimensions are equal the result will end up to be a proper rectangular array
        assert isinstance(result, tuple)
        assert len(result) == 3
        assert result[0].dtype == np.dtype("float")


    def test_sample_output_type_in_combination(self):
        """Test the return type and shape of sampling multiple works
        in combination with expvals and vars"""
        n_sample = 10

        dev = qp.device("flagquantum.qubit", wires=3)

        @qp.set_shots(n_sample)
        @qp.qnode(dev, diff_method="parameter-shift")
        def circuit():
            return qp.expval(qp.PauliZ(0)), qp.var(qp.PauliZ(1)), qp.sample(qp.PauliZ(2))

        result = circuit()

        # If all the dimensions are equal the result will end up to be a proper rectangular array
        assert len(result) == 3
        assert result[2].dtype == np.dtype("float")
        assert np.array_equal(result[2].shape, (n_sample,))


    @pytest.mark.parametrize("shots", [5, [5, 5]])
    @pytest.mark.parametrize("phi", np.arange(0, 2 * np.pi, np.pi / 2))
    def test_observable_is_measurement_value(self, shots, phi):
        """Test that samples for mid-circuit measurement values
        are correct for a single measurement value."""
        dev = qp.device("flagquantum.qubit", wires=2)

        @qp.set_shots(shots)
        @qp.qnode(dev)
        def circuit(phi):
            qp.RX(phi, 0)
            m0 = qp.measure(0)
            return qp.sample(m0)

        for func in [circuit, qp.defer_measurements(circuit)]:
            res = func(phi)
            if isinstance(shots, list):
                assert len(res) == len(shots)
                assert all(r.shape == (s,) for r, s in zip(res, shots))
            else:
                assert res.shape == (shots,)


    @pytest.mark.parametrize("shots", [5, [5, 5]])
    @pytest.mark.parametrize("phi", np.arange(0, 2 * np.pi, np.pi / 2))
    def test_observable_is_composite_measurement_value(self, shots, phi):
        """Test that samples for mid-circuit measurement values
        are correct for a composite measurement value."""
        dev = qp.device("flagquantum.qubit")

        @qp.set_shots(shots)
        @qp.qnode(dev)
        def circuit(phi):
            qp.RX(phi, 0)
            m0 = qp.measure(0)
            qp.RX(phi, 1)
            m1 = qp.measure(1)
            return qp.sample(op=m0 + m1)

        for func in [circuit, qp.defer_measurements(circuit)]:
            res = func(phi)
            if isinstance(shots, list):
                assert len(res) == len(shots)
                assert all(r.shape == (s,) for r, s in zip(res, shots))
            else:
                assert res.shape == (shots,)


    @pytest.mark.parametrize("shots", [5, [5, 5]])
    @pytest.mark.parametrize("phi", np.arange(0, 2 * np.pi, np.pi / 2))
    def test_observable_is_measurement_value_list(self, shots, phi):
        """Test that samples for mid-circuit measurement values
        are correct for a measurement value list."""
        dev = qp.device("flagquantum.qubit")

        @qp.defer_measurements
        @qp.set_shots(shots)
        @qp.qnode(dev)
        def circuit(phi):
            qp.RX(phi, 0)
            m0 = qp.measure(0)
            m1 = qp.measure(1)
            return qp.sample(op=[m0, m1])

        for func in [circuit, qp.defer_measurements(circuit)]:
            res = func(phi)
            if isinstance(shots, list):
                assert len(res) == len(shots)
                assert all(r.shape == (s, 2) for r, s in zip(res, shots))
            else:
                assert res.shape == (shots, 2)


    def test_providing_observable_and_wires(self):
        """Test that a ValueError is raised if both an observable is provided and wires are specified"""
        dev = qp.device("flagquantum.qubit", wires=2)

        @qp.qnode(dev)
        def circuit():
            qp.Hadamard(wires=0)
            return qp.sample(qp.PauliZ(0), wires=[0, 1])

        with pytest.raises(
            ValueError,
            match="Cannot specify the wires to sample if an observable is provided."
            " The wires to sample will be determined directly from the observable.",
        ):
            _ = circuit()


    def test_providing_no_observable_and_no_wires(self):
        """Test that we can provide no observable and no wires to sample function"""
        dev = qp.device("flagquantum.qubit", wires=2)

        @qp.set_shots(1000)
        @qp.qnode(dev)
        def circuit():
            qp.Hadamard(wires=0)
            res = qp.sample()
            assert res.obs is None
            assert res.wires == qp.wires.Wires([])
            return res

        circuit()


    def test_providing_no_observable_and_no_wires_shot_vector(self):
        """Test that we can provide no observable and no wires to sample
        function when using a shot vector"""
        num_wires = 2

        shots1 = 1
        shots2 = 10
        shots3 = 1000
        dev = qp.device("flagquantum.qubit", wires=num_wires)

        @qp.set_shots([shots1, shots2, shots3])
        @qp.qnode(dev)
        def circuit():
            qp.Hadamard(wires=0)
            qp.CNOT(wires=[0, 1])
            return qp.sample()

        res = circuit()

        assert isinstance(res, tuple)

        expected_shapes = [(shots1, num_wires), (shots2, num_wires), (shots3, num_wires)]
        assert len(res) == len(expected_shapes)
        assert all(r.shape == exp_shape for r, exp_shape in zip(res, expected_shapes))

        # assert first wire is always the same as second
        assert np.all(res[0][:, 0] == res[0][:, 1])
        assert np.all(res[1][:, 0] == res[1][:, 1])
        assert np.all(res[2][:, 0] == res[2][:, 1])


    def test_providing_no_observable_and_wires(self):
        """Test that we can provide no observable but specify wires to the sample function"""
        wires = [0, 2]
        wires_obj = qp.wires.Wires(wires)
        dev = qp.device("flagquantum.qubit", wires=3)

        @qp.set_shots(1000)
        @qp.qnode(dev)
        def circuit():
            qp.Hadamard(wires=0)
            res = qp.sample(wires=wires)

            assert res.obs is None
            assert res.wires == wires_obj
            return res

        circuit()


    def test_shape_shot_vector_obs(self):
        """Test that the shape is correct with the shot vector and a observable too."""
        shot_vec = (2, 2)
        dev = qp.device("flagquantum.qubit", wires=3)

        @qp.set_shots(shot_vec)
        @qp.qnode(dev)
        def circuit():
            qp.Hadamard(wires=0)
            qp.PauliZ(0)
            return qp.sample(qp.PauliZ(0))

        binned_samples = circuit()

        assert isinstance(binned_samples, tuple)
        assert len(binned_samples) == len(shot_vec)
        assert binned_samples[0].shape == (shot_vec[0],)


    @pytest.mark.parametrize("shots", [2, 100])
    def test_sample_no_arguments(self, shots):
        """Test that using ``qp.sample`` with no arguments returns the samples of all wires."""
        dev = qp.device("flagquantum.qubit", wires=3)

        @qp.set_shots(shots)
        @qp.qnode(dev)
        def circuit():
            return qp.sample()

        res = circuit()

        assert res.shape == (shots, 3)


    def test_sample_allowed_with_parameter_shift(self):
        """Test that qp.sample doesn't raise an error with parameter-shift and autograd."""
        dev = qp.device("flagquantum.qubit")

        @qp.set_shots(10)
        @qp.qnode(dev, diff_method="parameter-shift")
        def circuit(angle):
            qp.RX(angle, wires=0)
            return qp.sample(qp.PauliX(0))

        angle = qp.numpy.array(0.1)
        res = qp.jacobian(circuit)(angle)
        assert qp.math.shape(res) == (10,)
        assert all(r in {-1, 0, 1} for r in np.round(res, 13))


    @pytest.mark.jax
    def test_sample_with_jax_jacobian(self):
        """Test that qp.sample executes with parameter-shift and jax."""
        import jax

        dev = qp.device("flagquantum.qubit")

        @qp.set_shots(10)
        @qp.qnode(dev, diff_method="parameter-shift")
        def circuit(angle):
            qp.RX(angle, wires=0)
            return qp.sample(qp.PauliX(0))

        angle = jax.numpy.array(0.1)
        _ = jax.jacobian(circuit)(angle)


    @pytest.mark.all_interfaces
    @pytest.mark.parametrize("interface", ["autograd", "torch", "jax"])
    @pytest.mark.parametrize(
        "dtype, obs",
        [
            ("int8", None),
            ("int16", None),
            ("int32", None),
            ("int64", None),
            ("float16", qp.Z(0)),
            ("float32", qp.Z(0)),
            ("float64", qp.Z(0)),
        ],
    )
    def test_sample_dtype_combined(self, interface, dtype, obs):
        """Test that the dtype argument changes the dtype of the returned samples,
        both with and without an observable."""

        @qp.set_shots(10)
        @qp.qnode(device=qp.device("flagquantum.qubit", wires=1), interface=interface)
        def circuit():
            qp.Hadamard(wires=0)
            return qp.sample(obs, dtype=dtype) if obs is not None else qp.sample(dtype=dtype)

        samples = circuit()
        assert qp.math.get_interface(samples) == interface
        assert qp.math.get_dtype_name(samples) == dtype


@pytest.mark.jax
class TestJAXCompatibility:
    """Tests for JAX compatibility"""


    @pytest.mark.parametrize("samples", (1, 10))
    def test_jitting_with_sampling_on_subset_of_wires(self, samples):
        """Test case covering bug in Issue #3904.  Sampling should be jit-able
        when sampling occurs on a subset of wires. The bug was occurring due an improperly
        set shape method."""
        import jax

        jax.config.update("jax_enable_x64", True)

        dev = qp.device("flagquantum.qubit", wires=3)

        @qp.set_shots(samples)
        @qp.qnode(dev, interface="jax")
        def circuit(x):
            qp.RX(x, wires=0)
            return qp.sample(wires=(0, 1))

        results = jax.jit(circuit)(jax.numpy.array(0.123, dtype=jax.numpy.float64))

        expected = (samples, 2)
        assert results.shape == expected
        # pylint: disable-next=protected-access
        assert circuit._qfunc_output.shape(samples, 3) == (samples, 2) if samples != 1 else (2,)


    @pytest.mark.parametrize(
        "obs",
        [
            # Single observables
            (qp.PauliX(0)),
            (qp.PauliY(0)),
            (qp.PauliZ(0)),
            (qp.Hadamard(0)),
            (qp.Identity(0)),
        ],
    )
    def test_jitting_with_sampling_on_different_observables(self, obs):
        """Test that jitting works when sampling observables (using their eigvals) rather than returning raw samples"""
        import jax

        jax.config.update("jax_enable_x64", True)

        dev = qp.device("flagquantum.qubit", wires=5)

        @qp.set_shots(100)
        @qp.qnode(dev, interface="jax")
        def circuit(x):
            qp.RX(x, wires=0)
            return qp.sample(obs)

        results = jax.jit(circuit)(jax.numpy.array(0.123, dtype=jax.numpy.float64))

        assert results.dtype == jax.numpy.float64
        assert np.all([r in [1, -1] for r in results])


    @pytest.mark.parametrize(
        "dtype, obs",
        [
            ("int8", None),
            ("int16", None),
            ("int32", None),
            ("int64", None),
            ("float16", qp.Z(0)),
            ("float32", qp.Z(0)),
            ("float64", qp.Z(0)),
        ],
    )
    def test_jitting_with_dtype(self, dtype, obs):
        """Test that jitting works when the dtype argument is provided"""
        import jax

        @qp.set_shots(10)
        @qp.qnode(device=qp.device("flagquantum.qubit", wires=1), interface="jax")
        def circuit(x):
            qp.RX(x, wires=0)
            return qp.sample(obs, dtype=dtype) if obs is not None else qp.sample(dtype=dtype)

        samples = jax.jit(circuit)(jax.numpy.array(0.123))
        assert qp.math.get_interface(samples) == "jax"
        assert qp.math.get_dtype_name(samples) == dtype
