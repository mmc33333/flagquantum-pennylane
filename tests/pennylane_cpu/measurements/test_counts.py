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
"""Tests for the qp.counts measurement process."""


import numpy as np
import pytest


import pennylane as qp


class TestCountsIntegration:  # pylint: disable=too-many-public-methods

    def test_counts_all_outcomes_with_mcm(self):
        """Test that all outcomes are present in results if requested."""
        n_sample = 10

        dev = qp.device("flagquantum.qubit")

        @qp.set_shots(n_sample)
        @qp.qnode(device=dev, mcm_method="one-shot")
        def single_mcm():
            m = qp.measure(0)
            return qp.counts(m, all_outcomes=True)

        res = single_mcm()

        assert list(res.keys()) == [0.0, 1.0]
        assert sum(res.values()) == n_sample
        assert res[0.0] == n_sample

        @qp.set_shots(n_sample)
        @qp.qnode(device=dev, mcm_method="one-shot")
        def double_mcm():
            m1 = qp.measure(0)
            m2 = qp.measure(1)
            return qp.counts([m1, m2], all_outcomes=True)

        res = double_mcm()

        assert list(res.keys()) == ["00", "01", "10", "11"]
        assert sum(res.values()) == n_sample
        assert res["00"] == n_sample


    def test_counts_dimension(self):
        """Test that the counts function outputs counts of the right size"""
        n_sample = 10

        dev = qp.device("flagquantum.qubit", wires=2)

        @qp.set_shots(n_sample)
        @qp.qnode(dev)
        def circuit():
            qp.RX(0.54, wires=0)
            return qp.counts(qp.PauliZ(0)), qp.counts(qp.PauliX(1))

        sample = circuit()

        assert len(sample) == 2
        assert np.all([sum(s.values()) == n_sample for s in sample])


    def test_batched_counts_dimension(self):
        """Test that the counts function outputs counts of the right size with batching"""
        n_sample = 10

        dev = qp.device("flagquantum.qubit", wires=2)

        @qp.set_shots(n_sample)
        @qp.qnode(dev)
        def circuit():
            qp.RX([0.54, 0.65], wires=0)
            return qp.counts(qp.PauliZ(0)), qp.counts(qp.PauliX(1))

        sample = circuit()

        assert isinstance(sample, tuple)
        assert len(sample) == 2
        assert np.all([sum(s.values()) == n_sample for batch in sample for s in batch])


    def test_counts_combination(self):
        """Test the output of combining expval, var and counts"""
        n_sample = 10

        dev = qp.device("flagquantum.qubit", wires=3)

        @qp.set_shots(n_sample)
        @qp.qnode(dev, diff_method="parameter-shift")
        def circuit():
            qp.RX(0.54, wires=0)

            return (
                qp.counts(qp.PauliZ(0)),
                qp.expval(qp.PauliX(1)),
                qp.var(qp.PauliY(2)),
            )

        result = circuit()

        assert len(result) == 3
        assert sum(result[0].values()) == n_sample


    def test_single_wire_counts(self):
        """Test the return type and shape of sampling counts from a single wire"""
        n_sample = 10

        dev = qp.device("flagquantum.qubit", wires=1)

        @qp.set_shots(n_sample)
        @qp.qnode(dev)
        def circuit():
            qp.RX(0.54, wires=0)

            return qp.counts(qp.PauliZ(0))

        result = circuit()

        assert isinstance(result, dict)
        assert sum(result.values()) == n_sample


    def test_multi_wire_counts_regular_shape(self):
        """Test the return type and shape of sampling multiple wires
        where a rectangular array is expected"""
        n_sample = 10

        dev = qp.device("flagquantum.qubit", wires=3)

        @qp.set_shots(n_sample)
        @qp.qnode(dev)
        def circuit():
            return (
                qp.counts(qp.PauliZ(0)),
                qp.counts(qp.PauliZ(1)),
                qp.counts(qp.PauliZ(2)),
            )

        result = circuit()

        # If all the dimensions are equal the result will end up to be a proper rectangular array
        assert isinstance(result, tuple)
        assert len(result) == 3
        assert all(sum(r.values()) == n_sample for r in result)
        assert all(all(v.dtype == np.dtype("int") for v in r.values()) for r in result)


    def test_providing_no_observable_and_no_wires_counts(self):
        """Test that we can provide no observable and no wires to sample function"""
        dev = qp.device("flagquantum.qubit", wires=2)

        @qp.set_shots(1000)
        @qp.qnode(dev)
        def circuit():
            qp.Hadamard(wires=0)
            res = qp.counts()
            assert res.obs is None
            assert res.wires == qp.wires.Wires([])
            return res

        circuit()


    def test_providing_no_observable_and_wires_counts(self):
        """Test that we can provide no observable but specify wires to the sample function"""
        wires = [0, 2]
        wires_obj = qp.wires.Wires(wires)
        dev = qp.device("flagquantum.qubit", wires=3)

        @qp.set_shots(1000)
        @qp.qnode(dev)
        def circuit():
            qp.Hadamard(wires=0)
            res = qp.counts(wires=wires)

            assert res.obs is None
            assert res.wires == wires_obj
            return res

        circuit()


    @pytest.mark.pl2do(reason="parameter broadcasting not supported with Operator2.")
    def test_batched_counts_work_individually(self):
        """Test that each counts call operates independently"""
        n_shots = 10
        dev = qp.device("flagquantum.qubit", wires=1)

        @qp.set_shots(n_shots)
        @qp.qnode(dev)
        def circuit():
            qp.pow(qp.PauliX(0), z=[1, 2])
            return qp.counts()

        assert circuit() == [{"1": 10}, {"0": 10}]


    @pytest.mark.all_interfaces
    @pytest.mark.parametrize("wires, basis_state", [(None, "010"), ([2, 1], "01")])
    @pytest.mark.parametrize("interface", ["autograd", "jax", "torch"])
    def test_counts_no_op_finite_shots(self, interface, wires, basis_state):
        """Check all interfaces with computational basis state counts and
        finite shot"""
        n_shots = 10
        dev = qp.device("flagquantum.qubit", wires=3)

        @qp.set_shots(n_shots)
        @qp.qnode(dev, interface=interface)
        def circuit():
            qp.PauliX(1)
            return qp.counts(wires=wires)

        res = circuit()
        assert res == {basis_state: n_shots}
        assert qp.math.get_interface(res[basis_state]) == interface


    @pytest.mark.all_interfaces
    @pytest.mark.parametrize("interface", ["autograd", "jax", "torch"])
    def test_counts_operator_finite_shots(self, interface):
        """Check all interfaces with observable measurement counts and finite
        shot"""
        n_shots = 10
        dev = qp.device("flagquantum.qubit", wires=3)

        @qp.set_shots(n_shots)
        @qp.qnode(dev, interface=interface)
        def circuit():
            return qp.counts(qp.PauliZ(0))

        res = circuit()
        assert res == {1: n_shots}


    @pytest.mark.all_interfaces
    @pytest.mark.parametrize("shot_vec", [(1, 10, 10), (1, 10, 1000)])
    @pytest.mark.parametrize("wires, basis_state", [(None, "010"), ([2, 1], "01")])
    @pytest.mark.parametrize("interface", ["autograd", "jax", "torch"])
    def test_counts_binned(self, shot_vec, interface, wires, basis_state):
        """Check all interfaces with computational basis state counts and
        different shot vectors"""
        dev = qp.device("flagquantum.qubit", wires=3)

        @qp.set_shots(shot_vec)
        @qp.qnode(dev, interface=interface)
        def circuit():
            qp.PauliX(1)
            return qp.counts(wires=wires)

        res = circuit()

        assert isinstance(res, tuple)
        assert res[0] == {basis_state: shot_vec[0]}
        assert res[1] == {basis_state: shot_vec[1]}
        assert res[2] == {basis_state: shot_vec[2]}
        assert len(res) == len(shot_vec)
        assert sum(sum(res_bin.values()) for res_bin in res) == sum(shot_vec)


    @pytest.mark.all_interfaces
    @pytest.mark.parametrize("shot_vec", [(1, 10, 10), (1, 10, 1000)])
    @pytest.mark.parametrize("interface", ["autograd", "jax", "torch"])
    def test_counts_operator_binned(self, shot_vec, interface):
        """Check all interfaces with observable measurement counts and different
        shot vectors"""
        dev = qp.device("flagquantum.qubit", wires=3)

        @qp.set_shots(shot_vec)
        @qp.qnode(dev, interface=interface)
        def circuit():
            return qp.counts(qp.PauliZ(0))

        res = circuit()

        assert isinstance(res, tuple)
        assert res[0] == {1: shot_vec[0]}
        assert res[1] == {1: shot_vec[1]}
        assert res[2] == {1: shot_vec[2]}
        assert len(res) == len(shot_vec)
        assert sum(sum(res_bin.values()) for res_bin in res) == sum(shot_vec)


    @pytest.mark.parametrize("shot_vec", [(1, 10, 10), (1, 10, 1000)])
    def test_counts_binned_4_wires(self, shot_vec):
        """Check the autograd interface with computational basis state counts and
        different shot vectors on a device with 4 wires"""
        dev = qp.device("flagquantum.qubit", wires=4)

        @qp.set_shots(shot_vec)
        @qp.qnode(dev, interface="autograd")
        def circuit():
            qp.PauliX(1)
            qp.PauliX(2)
            qp.PauliX(3)
            return qp.counts()

        res = circuit()
        basis_state = "0111"

        assert isinstance(res, tuple)
        assert res[0][basis_state] == shot_vec[0]
        assert res[1][basis_state] == shot_vec[1]
        assert res[2][basis_state] == shot_vec[2]
        assert len(res) == len(shot_vec)
        assert sum(sum(res_bin.values()) for res_bin in res) == sum(shot_vec)


    @pytest.mark.parametrize("shot_vec", [(1, 10, 10), (1, 10, 1000)])
    def test_counts_operator_binned_4_wires(self, shot_vec):
        """Check the autograd interface with observable samples to obtain
        counts from and different shot vectors on a device with 4 wires"""
        dev = qp.device("flagquantum.qubit", wires=4)

        @qp.set_shots(shot_vec)
        @qp.qnode(dev, interface="autograd")
        def circuit():
            qp.PauliX(1)
            qp.PauliX(2)
            qp.PauliX(3)
            return qp.counts(qp.PauliZ(0))

        res = circuit()
        sample = 1

        assert isinstance(res, tuple)
        assert res[0][sample] == shot_vec[0]
        assert res[1][sample] == shot_vec[1]
        assert res[2][sample] == shot_vec[2]
        assert len(res) == len(shot_vec)
        assert sum(sum(res_bin.values()) for res_bin in res) == sum(shot_vec)


    meas2 = [
        qp.expval(qp.PauliZ(0)),
        qp.var(qp.PauliZ(0)),
        qp.probs(wires=[1, 0]),
        qp.sample(wires=1),
    ]


    @pytest.mark.all_interfaces
    @pytest.mark.parametrize("interface", ["autograd", "jax", "torch"])
    @pytest.mark.parametrize("meas2", meas2)
    @pytest.mark.parametrize("shots", [1000, (1, 10)])
    def test_counts_observable_finite_shots(self, interface, meas2, shots):
        """Check all interfaces with observable measurement counts and finite
        shot"""
        dev = qp.device("flagquantum.qubit", wires=3)

        if isinstance(shots, tuple) and interface == "torch":
            pytest.skip("Torch needs to be updated for shot vectors.")

        @qp.set_shots(shots)
        @qp.qnode(dev, interface=interface)
        def circuit():
            qp.PauliX(0)
            return qp.counts(wires=0), qp.apply(meas2)

        res = circuit()
        assert isinstance(res, tuple)

        num_shot_bins = 1 if isinstance(shots, int) else len(shots)

        if num_shot_bins == 1:
            counts_term_indices = [i * 2 for i in range(num_shot_bins)]
            for ind in counts_term_indices:
                assert isinstance(res[ind], dict)
        else:
            assert len(res) == 2

            assert isinstance(res[0], tuple)
            assert isinstance(res[0][0], dict)
            assert isinstance(res[1], tuple)
            assert isinstance(res[1][0], dict)


    def test_all_outcomes_kwarg_providing_observable(self):
        """Test that the dictionary keys *all* eigenvalues of the observable,
        including 0 count values, if observable is given and all_outcomes=True"""

        n_shots = 10
        dev = qp.device("flagquantum.qubit", wires=1)

        @qp.set_shots(n_shots)
        @qp.qnode(dev)
        def circuit():
            res = qp.counts(qp.PauliZ(0), all_outcomes=True)
            return res

        res = circuit()

        assert res == {1: n_shots, -1: 0}


    def test_all_outcomes_kwarg_no_observable_no_wires(self):
        """Test that the dictionary keys are *all* the possible combinations
        of basis states for the device, including 0 count values, if no wire
        count and no observable are given and all_outcomes=True"""

        n_shots = 10
        dev = qp.device("flagquantum.qubit", wires=2)

        @qp.set_shots(n_shots)
        @qp.qnode(dev)
        def circuit():
            return qp.counts(all_outcomes=True)

        res = circuit()

        assert res == {"00": n_shots, "01": 0, "10": 0, "11": 0}


    def test_all_outcomes_kwarg_providing_wires_and_no_observable(self):
        """Test that the dictionary keys are *all* possible combinations
        of basis states for the specified wires, including 0 count values,
        if wire count is given and all_outcomes=True"""

        n_shots = 10
        dev = qp.device("flagquantum.qubit", wires=4)

        @qp.set_shots(n_shots)
        @qp.qnode(dev)
        def circuit():
            return qp.counts(wires=[0, 2], all_outcomes=True)

        res = circuit()

        assert res == {"00": n_shots, "01": 0, "10": 0, "11": 0}


    def test_all_outcomes_hermitian(self):
        """Tests that the all_outcomes=True option for counts works with the
        qp.Hermitian observable"""

        n_shots = 10
        dev = qp.device("flagquantum.qubit", wires=2)

        A = np.array([[1, 0], [0, -1]])

        @qp.set_shots(n_shots)
        @qp.qnode(dev)
        def circuit(x):
            return qp.counts(qp.Hermitian(x, wires=0), all_outcomes=True)

        res = circuit(A)

        assert res == {-1.0: 0, 1.0: n_shots}


    def test_all_outcomes_multiple_measurements(self):
        """Tests that the all_outcomes=True option for counts works when
        multiple measurements are performed"""

        dev = qp.device("flagquantum.qubit", wires=2)

        @qp.set_shots(10)
        @qp.qnode(dev)
        def circuit():
            return qp.sample(qp.PauliZ(0)), qp.counts(), qp.counts(all_outcomes=True)

        res = circuit()

        assert len(res[0]) == 10
        assert res[1] == {"00": 10}
        assert res[2] == {"00": 10, "01": 0, "10": 0, "11": 0}


    @pytest.mark.pl2do(reason="parameter broadcasting not supported with Operator2.")
    def test_batched_all_outcomes(self):
        """Tests that all_outcomes=True works with broadcasting."""
        n_shots = 10
        dev = qp.device("flagquantum.qubit", wires=1)

        @qp.set_shots(n_shots)
        @qp.qnode(dev)
        def circuit():
            qp.pow(qp.PauliX(0), z=[1, 2])
            return qp.counts(qp.PauliZ(0), all_outcomes=True)

        assert circuit() == [{1: 0, -1: n_shots}, {1: n_shots, -1: 0}]


    @pytest.mark.parametrize("shots", [1, 100])
    def test_counts_no_arguments(self, shots):
        """Test that using ``qp.counts`` with no arguments returns the counts of all wires."""
        dev = qp.device("flagquantum.qubit", wires=3)

        @qp.set_shots(shots)
        @qp.qnode(dev)
        def circuit():
            return qp.counts()

        res = circuit()

        assert qp.math.allequal(res, {"000": shots})


@pytest.mark.all_interfaces
@pytest.mark.parametrize("wires, basis_state", [(None, "010"), ([2, 1], "01")])
@pytest.mark.parametrize("interface", ["autograd", "jax", "torch"])
def test_counts_no_op_finite_shots(interface, wires, basis_state):
    """Check all interfaces with computational basis state counts and finite shot"""
    n_shots = 10
    dev = qp.device("flagquantum.qubit", wires=3)

    @qp.set_shots(n_shots)
    @qp.qnode(dev, interface=interface)
    def circuit():
        qp.PauliX(1)
        return qp.counts(wires=wires)

    res = circuit()
    assert res == {basis_state: n_shots}
    assert qp.math.get_interface(res[basis_state]) == interface


@pytest.mark.all_interfaces
@pytest.mark.pl2do(reason="parameter broadcasting not supported with Operator2.")
@pytest.mark.parametrize("wires, basis_states", [(None, ("010", "000")), ([2, 1], ("01", "00"))])
@pytest.mark.parametrize("interface", ["autograd", "jax", "torch"])
def test_batched_counts_no_op_finite_shots(interface, wires, basis_states):
    """Check all interfaces with computational basis state counts and
    finite shot"""
    n_shots = 10
    dev = qp.device("flagquantum.qubit", wires=3)

    @qp.set_shots(n_shots)
    @qp.qnode(dev, interface=interface)
    def circuit():
        qp.pow(qp.PauliX(1), z=[1, 2])
        return qp.counts(wires=wires)

    res = circuit()
    assert res == type(res)([{basis_state: n_shots} for basis_state in basis_states])


@pytest.mark.all_interfaces
@pytest.mark.pl2do(reason="parameter broadcasting not supported with Operator2.")
@pytest.mark.parametrize("wires, basis_states", [(None, ("010", "000")), ([2, 1], ("01", "00"))])
@pytest.mark.parametrize("interface", ["autograd", "jax", "torch"])
def test_batched_counts_and_expval_no_op_finite_shots(interface, wires, basis_states):
    """Check all interfaces with computational basis state counts and
    finite shot"""
    n_shots = 10
    dev = qp.device("flagquantum.qubit", wires=3)

    @qp.set_shots(n_shots)
    @qp.qnode(dev, interface=interface)
    def circuit():
        qp.pow(qp.PauliX(1), z=[1, 2])
        return qp.counts(wires=wires), qp.expval(qp.PauliZ(0))

    res = circuit()
    assert isinstance(res, tuple) and len(res) == 2
    for i, basis_state in enumerate(basis_states):
        assert list(res[0][i].keys()) == [basis_state]
        assert qp.math.allequal(list(res[0][i].values()), n_shots)
    # assert res[0] == [{basis_state: expected_n_shots} for basis_state in basis_states]
    assert len(res[1]) == 2 and qp.math.allequal(res[1], 1)


@pytest.mark.all_interfaces
@pytest.mark.pl2do(reason="parameter broadcasting not supported with Operator2.")
@pytest.mark.parametrize("interface", ["autograd", "jax", "torch"])
def test_batched_counts_operator_finite_shots(interface):
    """Check all interfaces with observable measurement counts, batching and finite shots"""
    n_shots = 10
    dev = qp.device("flagquantum.qubit", wires=3)

    @qp.set_shots(n_shots)
    @qp.qnode(dev, interface=interface)
    def circuit():
        qp.pow(qp.PauliX(0), z=[1, 2])
        return qp.counts(qp.PauliZ(0))

    res = circuit()
    assert res == type(res)([{-1: n_shots}, {1: n_shots}])


@pytest.mark.all_interfaces
@pytest.mark.pl2do(reason="parameter broadcasting not supported with Operator2.")
@pytest.mark.parametrize("interface", ["autograd", "jax", "torch"])
def test_batched_counts_and_expval_operator_finite_shots(interface):
    """Check all interfaces with observable measurement counts, batching and finite shots"""
    n_shots = 10
    dev = qp.device("flagquantum.qubit", wires=3)

    @qp.set_shots(n_shots)
    @qp.qnode(dev, interface=interface)
    def circuit():
        qp.pow(qp.PauliX(0), z=[1, 2])
        return qp.counts(qp.PauliZ(0)), qp.expval(qp.PauliZ(0))

    res = circuit()
    assert isinstance(res, tuple) and len(res) == 2
    assert res[0] == type(res[0])([{-1: n_shots}, {1: n_shots}])
    assert len(res[1]) == 2 and qp.math.allequal(res[1], [-1, 1])
