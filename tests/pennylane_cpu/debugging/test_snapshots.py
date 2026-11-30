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
Tests for snapshots.
"""


import numpy as np
import pytest


import pennylane as qp


def _compare_numpy_dicts(dict1, dict2):
    assert dict1.keys() == dict2.keys()
    assert all(np.allclose(dict1[key], dict_2_val) for key, dict_2_val in dict2.items())


class TestSnapshotTape:


    def test_int_tag_fails_during_transform_qnode(self):
        """Test ValueError is raised if the user provided an int snapshot tag."""
        dev = qp.device("flagquantum.qubit")

        @qp.qnode(dev)
        def c():
            qp.Snapshot(2)
            return qp.expval(qp.Z(0))

        with pytest.raises(ValueError, match="can only be of type 'str'"):
            qp.snapshots(c)()


class TestSnapshotSupportedQNode:
    """Test the Snapshot instruction for simulators."""


    @pytest.mark.parametrize("diff_method", ["backprop", "adjoint"])
    def test_default_qubit_with_backprob_and_adjoint(self, diff_method):
        dev = qp.device("flagquantum.qubit")

        # pylint: disable-next=protected-access
        assert qp.debugging.snapshot._is_snapshot_compatible(dev)

        @qp.qnode(dev, diff_method=diff_method)
        def circuit():
            qp.Hadamard(wires=0)
            qp.Snapshot("important_expval", measurement=qp.expval(qp.PauliX(0)))
            qp.CNOT(wires=[0, 1])
            qp.Snapshot()
            return qp.expval(qp.PauliX(0))

        circuit()
        assert dev._debugger is None  # pylint: disable=protected-access
        if diff_method is not None:
            assert circuit.interface == "auto"

        result = qp.snapshots(circuit)()
        expected = {
            "important_expval": np.array(1.0),
            1: np.array([1 / np.sqrt(2), 0, 0, 1 / np.sqrt(2)]),
            "execution_results": np.array(0),
        }

        _compare_numpy_dicts(result, expected)


    @pytest.mark.parametrize("method", [None, "parameter-shift"])
    def test_default_mixed(self, method):
        """Test that multiple snapshots are returned correctly on the density-matrix simulator."""
        dev = qp.device("flagquantum.qubit", wires=2, mode="density_matrix")

        # pylint: disable-next=protected-access
        assert qp.debugging.snapshot._is_snapshot_compatible(dev)

        @qp.qnode(dev, diff_method=method)
        def circuit():
            qp.Snapshot(measurement=qp.expval(qp.PauliX(0)))
            qp.Hadamard(wires=0)
            qp.Snapshot("very_important_state")
            qp.CNOT(wires=[0, 1])
            qp.Snapshot(measurement=qp.probs())
            return qp.expval(qp.PauliX(0))

        circuit()
        assert dev._debugger is None  # pylint: disable=protected-access

        result = qp.snapshots(circuit)()
        expected = {
            0: np.array(0),
            2: np.array([0.5, 0.0, 0.0, 0.5]),
            "very_important_state": np.array(
                [[0.5, 0, 0.5, 0], [0, 0, 0, 0], [0.5, 0, 0.5, 0], [0, 0, 0, 0]]
            ),
            "execution_results": np.array(0),
        }

        _compare_numpy_dicts(result, expected)


    @pytest.mark.parametrize(
        "m,expected_result",
        [
            ("expval", np.array(0)),
            ("var", np.array(1)),
            ("probs", np.array([0.5, 0, 0, 0.5])),
            ("state", np.array([1 / np.sqrt(2), 0, 0, 1 / np.sqrt(2)])),
        ],
    )
    @pytest.mark.parametrize("force_qnode_transform", [False, True])
    def test_different_measurements(self, m, expected_result, force_qnode_transform, mocker):
        """Test that snapshots are returned correctly with different QNode measurements."""
        mocker.patch(
            "pennylane.debugging.snapshot._is_snapshot_compatible",
            return_value=not force_qnode_transform,
        )

        # Since we can't spy on `get_snapshots`, we do it the other way around
        # and verify that the default transform function is(not) called
        spy = mocker.spy(qp.debugging.snapshots, "default_qnode_transform")

        dev = qp.device("flagquantum.qubit", wires=2)

        @qp.qnode(dev, interface=None)
        def circuit():
            qp.Snapshot()
            qp.Hadamard(wires=0)
            qp.Snapshot("very_important_state")
            qp.CNOT(wires=[0, 1])
            qp.Snapshot()
            if m == "expval":
                return qp.expval(qp.PauliZ(0))
            if m == "var":
                return qp.var(qp.PauliY(1))
            if m == "probs":
                return qp.probs([0, 1])
            return qp.state()

        result = qp.snapshots(circuit)()
        expected = {
            0: np.array([1, 0, 0, 0]),
            "very_important_state": np.array([1 / np.sqrt(2), 0, 1 / np.sqrt(2), 0]),
            2: np.array([1 / np.sqrt(2), 0, 0, 1 / np.sqrt(2)]),
            "execution_results": expected_result,
        }

        assert spy.call_count == (1 if force_qnode_transform else 0)

        _compare_numpy_dicts(result, expected)

        if m == "state":
            assert np.allclose(result[2], result["execution_results"])


    def test_controlled_circuit(self):
        """Test that snapshots are returned correctly even with a controlled circuit."""
        dev = qp.device("flagquantum.qubit", wires=2)

        def circuit(params, wire):
            qp.Hadamard(wire)
            qp.Snapshot()
            qp.Snapshot(measurement=qp.probs())
            qp.Rot(*params, wire)

        @qp.qnode(dev)
        def qnode(params):
            qp.Hadamard(0)
            qp.ctrl(circuit, 0)(params, wire=1)
            return qp.expval(qp.PauliZ(1))

        params = np.array([1.3, 1.4, 0.2])
        result = qp.snapshots(qnode)(params)
        expected = {
            0: np.array([1 / np.sqrt(2), 0, 0.5, 0.5]),
            1: np.array([0.5, 0.0, 0.25, 0.25]),
            "execution_results": np.array(0.36819668),
        }

        _compare_numpy_dicts(result, expected)


    def test_adjoint_circuit(self):
        """Test that snapshots are returned correctly when adjointed."""

        # TODO: not sure what to do with this test so leaving this here for now.
        np.random.seed(9872653)

        dev = qp.device("flagquantum.qubit", wires=2)

        def circuit(params, wire):
            qp.Rot(*params, wire)
            qp.Snapshot()
            qp.Snapshot(measurement=qp.probs())
            qp.Hadamard(wire)

        @qp.qnode(dev)
        def qnode(params):
            qp.Hadamard(0)
            qp.adjoint(circuit)(params, wire=1)
            return qp.expval(qp.PauliZ(1))

        params = np.array([1.3, 1.4, 0.2])
        result = qp.snapshots(qnode)(params)
        expected = {
            0: np.array([0.25, 0.25, 0.25, 0.25]),
            1: np.array([0.5, 0.5, 0.5, 0.5]),
            "execution_results": np.array(0.96580634),
        }

        _compare_numpy_dicts(result, expected)


    def test_all_sample_measurement_snapshot(self, seed):
        """Test that the correct measurement snapshots are returned for different measurement types."""

        dev = qp.device("flagquantum.qubit", wires=1, seed=seed)

        @qp.set_shots(10)
        @qp.qnode(dev)
        def circuit():
            qp.Hadamard(wires=0)
            # Shot-based measurements
            qp.Snapshot(measurement=qp.expval(qp.PauliZ(0)))
            qp.Snapshot(measurement=qp.var(qp.PauliZ(0)))
            qp.Snapshot(measurement=qp.probs(0))
            qp.Snapshot(measurement=qp.counts(wires=0))
            qp.Snapshot(measurement=qp.sample(wires=0))
            qp.Snapshot()

            return qp.expval(qp.PauliZ(0))

        result = qp.snapshots(circuit)()

        assert -1 <= result[0] <= 1
        assert 0 <= result[1] <= 1
        assert np.allclose(np.sum(result[2]), 1)
        assert sum(result[3].values()) == 10
        assert set(result[3]).issubset({"0", "1"})
        assert result[4].shape == (10, 1)
        assert set(result[4].flat).issubset({0, 1})
        assert np.allclose(result[5], np.array([0.70710678, 0.70710678]))
        assert -1 <= result["execution_results"] <= 1

        result = qp.snapshots(qp.set_shots(circuit, shots=200))()
        assert sum(result[3].values()) == 200
        assert set(result[3]).issubset({"0", "1"})
        assert np.allclose(result[5], np.array([0.70710678, 0.70710678]))


    def test_unsupported_snapshot_measurement(self):
        """Test that an exception is raised when an unsupported measurement is provided to the snapshot."""
        dev = qp.device("flagquantum.qubit")

        @qp.qnode(dev)
        def circuit():
            qp.Hadamard(0)
            with pytest.raises(
                ValueError,
                match="The measurement PauliZ is not supported as it is not an instance "
                "of <class 'pennylane.core.measurements.MeasurementProcess'>",
            ):
                qp.Snapshot(measurement=qp.PauliZ(0))
            return qp.expval(qp.PauliZ(0))

        qp.snapshots(circuit)()


class TestSnapshotUnsupportedQNode:
    """Unit tests for qp.snapshots when using with qnodes with unsupported devices"""


    def test_state_wire_order_preservation(self):
        """Test that the snapshots wire order reflects the wire order on the device."""

        @qp.qnode(qp.device("flagquantum.qubit", wires=2))
        def circuit():
            qp.X(1)
            qp.Snapshot()
            return qp.state()

        out = qp.snapshots(circuit)()

        assert qp.math.allclose(out[0], out["execution_results"])


class TestSnapshotMCMS:
    def test_default_qubit_tree_traversal(self):
        """Test that tree-traversal can be used with snapshots on DQ."""

        @qp.qnode(qp.device("flagquantum.qubit"), mcm_method="tree-traversal")
        def c():
            qp.H(0)
            qp.measure(0)
            qp.Snapshot(measurement=qp.expval(qp.Z(0)))
            qp.H(0)
            qp.measure(0, reset=True)
            qp.Snapshot(measurement=qp.expval(qp.Z(0)))
            qp.H(0)
            qp.measure(0, postselect=True)
            qp.Snapshot("tag", measurement=qp.expval(qp.Z(0)))

            return qp.expval(qp.Z(0))

        results = qp.snapshots(c)()

        # FQ reports the expectation across deferred branches at each snapshot.
        np.testing.assert_allclose([results[0], results[1], results["tag"]], [0, 1, -1], atol=1e-10)


    def test_default_qubit_one_shot(self, seed):
        """Test that one shot can be used with snapshots."""

        @qp.qnode(qp.device("flagquantum.qubit", seed=seed), mcm_method="one-shot", shots=1000)
        def c():
            qp.H(0)
            qp.measure(0)
            qp.Snapshot(measurement=qp.expval(qp.Z(0)))
            qp.H(0)
            qp.measure(0, reset=True)
            qp.Snapshot(measurement=qp.expval(qp.Z(0)))
            qp.H(0)
            qp.measure(0, postselect=True)
            qp.Snapshot("tag", measurement=qp.expval(qp.Z(0)))

            return qp.expval(qp.Z(0))

        res = qp.snapshots(c)()

        np.testing.assert_allclose(res[0], 0, atol=0.1)
        np.testing.assert_allclose([res[1], res["tag"], res["execution_results"]], [1, -1, -1])
