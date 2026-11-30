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


from contextlib import nullcontext


import numpy as np
import pytest
from scipy.stats import ttest_ind


import pennylane as qp
from pennylane.exceptions import DeviceError, QuantumFunctionError


def _compare_numpy_dicts(dict1, dict2):
    assert dict1.keys() == dict2.keys()
    assert all(np.allclose(dict1[key], dict_2_val) for key, dict_2_val in dict2.items())


@pytest.mark.parametrize(
    "dev",
    [
        # Two supported devices
        qp.device("flagquantum.qubit"),
        qp.device("flagquantum.qubit", wires=2, mode="density_matrix"),
        # A non-supported device
        qp.device("lightning.qubit", wires=2),
    ],
)
class TestSnapshotGeneral:
    def test_sample_measurement_with_analytical_device_fails(self, dev):
        @qp.qnode(dev)
        def circuit():
            qp.Hadamard(0)
            qp.Snapshot(measurement=qp.sample())
            return qp.expval(qp.PauliZ(0))

        # Expect a DeviceError to be raised here since no shots has
        # been provided to the snapshot due to the analytical device
        with pytest.raises(DeviceError):
            qp.snapshots(circuit)()


    def test_non_StateMP_state_measurements_with_finite_shot_device_fails(self, dev):
        @qp.set_shots(shots=200)
        @qp.qnode(dev)
        def circuit():
            qp.Hadamard(0)
            qp.Snapshot(measurement=qp.mutual_info(0, 1))
            return qp.expval(qp.PauliZ(0))

        # Expect a DeviceError to be raised here since no shots has
        # been provided to the snapshot due to the finite-shot device
        with pytest.raises(DeviceError):
            qp.snapshots(circuit)()


    def test_StateMP_with_finite_shot_device_passes(self, dev):
        if "lightning" in dev.name or "mixed" in dev.name:
            pytest.skip()

        @qp.set_shots(shots=200)
        @qp.qnode(dev)
        def circuit():
            qp.Snapshot(measurement=qp.state())
            qp.Snapshot()

            return qp.expval(qp.PauliZ(0))

        _ = qp.snapshots(circuit)()


    @pytest.mark.parametrize("diff_method", [None, "parameter-shift"])
    def test_all_state_measurement_snapshot_pure_qubit_dev(self, dev, diff_method):
        """Test that the correct measurement snapshots are returned for different measurement types."""
        if isinstance(dev, qp.devices.default_mixed.DefaultMixed):
            pytest.skip()

        @qp.qnode(dev, diff_method=diff_method)
        def circuit(x):
            qp.Snapshot(measurement=qp.expval(qp.PauliZ(0)))
            qp.RX(x, wires=0)
            qp.Snapshot(measurement=qp.var(qp.PauliZ(0)))
            qp.Snapshot(measurement=qp.probs(0))
            qp.Snapshot(measurement=qp.state())

            return qp.expval(qp.PauliZ(0))

        phi = 0.1
        with (
            pytest.warns(UserWarning, match="Snapshots are not supported for the given device")
            if "lightning" in dev.name
            else nullcontext()
        ):
            result = qp.snapshots(circuit)(phi)

        expected = {
            0: np.array(1),
            1: np.array(1 - np.cos(phi) ** 2),
            2: np.array([np.cos(phi / 2) ** 2, np.sin(phi / 2) ** 2]),
            3: np.array([np.cos(phi / 2), -1j * np.sin(phi / 2)]),
            "execution_results": np.array(np.cos(phi)),
        }

        if "lightning" in dev.name:
            expected[3] = np.kron(expected[3], np.array([1.0, 0.0]))

        _compare_numpy_dicts(result, expected)


    def test_empty_snapshots(self, dev):
        """Test that snapshots function in the absence of any Snapshot operations."""

        @qp.qnode(dev)
        def circuit():
            qp.Hadamard(wires=0)
            return qp.expval(qp.PauliX(0))

        result = qp.snapshots(circuit)()
        expected = {"execution_results": np.array(1.0)}

        _compare_numpy_dicts(result, expected)


    def test_override_shots(self, dev):
        """Test that override shots allow snapshots to work with different numbers of measurements."""

        @qp.qnode(dev)
        def c():
            qp.H(0)
            qp.Snapshot("sample", qp.sample(wires=0), shots=5)
            qp.Snapshot("counts", qp.counts(wires=0, all_outcomes=True), shots=20)
            qp.Snapshot("probs", qp.probs(wires=0), shots=21)
            return qp.state()

        out = qp.snapshots(c)()

        # very rare that it will be *exactly* [0.5, 0.5] if 20 shots
        assert not qp.math.allclose(out["probs"], np.array([0.5, 0.5]), atol=1e-8)


    def test_override_analytic(self, dev):
        """Test that finite shots can be written with analytic calculations."""

        @qp.transform
        def set_shots(tape, shots):
            return (tape.copy(shots=shots),), lambda res: res[0]

        @qp.qnode(dev, diff_method=None)
        def c():
            qp.H(0)
            qp.Snapshot("probs", qp.probs(wires=0), shots=None)
            return qp.sample(wires=0)

        out = qp.snapshots(set_shots(c, shots=10))()
        assert qp.math.allclose(out["probs"], np.array([0.5, 0.5]))
        assert out["execution_results"].shape == (10, 1)


class TestSnapshotUnsupportedQNode:
    """Unit tests for qp.snapshots when using with qnodes with unsupported devices"""


    def test_unsupported_device_warning(self):
        """Test that a warning is raised when the device being used by a qnode does not natively support
        qp.Snapshot"""

        dev = qp.device("lightning.qubit", wires=2)

        @qp.qnode(dev)
        def circuit():
            qp.Hadamard(0)
            qp.Snapshot()
            qp.CNOT([0, 1])
            return qp.expval(qp.Z(1))

        with pytest.warns(UserWarning, match="Snapshots are not supported"):
            _ = qp.snapshots(circuit)


    def test_lightning_qubit_finite_shots(self, seed):
        dev = qp.device("lightning.qubit", wires=2, seed=seed)

        @qp.set_shots(500)
        @qp.qnode(dev, diff_method=None)
        def circuit():
            qp.Hadamard(0)
            qp.Snapshot(measurement=qp.counts(wires=0))
            return qp.expval(qp.PauliX(1))

        # TODO: fallback to simple `np.allclose` tests once `setRandomSeed` is exposed from the lightning C++ code
        counts, expvals = tuple(zip(*(qp.snapshots(circuit)().values() for _ in range(50))))
        assert ttest_ind([count["0"] for count in counts], 250).pvalue >= 0.75
        assert ttest_ind(expvals, 0.0).pvalue >= 0.75

        # Make sure shots are overridden correctly
        counts, _ = tuple(
            zip(*(qp.snapshots(qp.set_shots(circuit, shots=1000))().values() for _ in range(50)))
        )
        assert ttest_ind([count["0"] for count in counts], 500).pvalue >= 0.75


    @pytest.mark.parametrize("diff_method", ["backprop", "adjoint"])
    def test_lightning_qubit_fails_for_state_snapshots_with_adjoint_and_backprop(self, diff_method):
        """Test lightning with backprop and adjoint differentiation fails with default snapshot as it
        falls to qp.state() which is not supported"""

        dev = qp.device("lightning.qubit", wires=2)

        with pytest.raises(
            QuantumFunctionError,
            match=f"does not support {diff_method} with requested circuit",
        ):

            @qp.qnode(dev, diff_method=diff_method)
            def circuit():
                qp.Snapshot()
                return qp.expval(qp.PauliX(0))

            qp.snapshots(circuit)()
