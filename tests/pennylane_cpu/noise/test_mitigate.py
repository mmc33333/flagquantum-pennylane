# Copyright 2021 Xanadu Quantum Technologies Inc.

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
Tests for mitigation transforms.
"""


import pytest
from packaging import version


import pennylane as qp
from pennylane import numpy as np


from pennylane.noise.insert_ops import insert
from pennylane.noise.mitigate import (
    _polyfit,
    exponential_extrapolate,
    fold_global,
    mitigate_with_zne,
    richardson_extrapolate,
)
from pennylane.transforms import _tape_decompose as decompose


@pytest.fixture
def skip_if_no_mitiq_support():
    mitiq = pytest.importorskip("mitiq")
    if version.parse(mitiq.__version__) < version.parse("0.11.0"):
        pytest.skip("Mitiq version too low")


@pytest.fixture
def skip_if_no_pl_qiskit_support():
    pytest.importorskip("pennylane_qiskit")


@pytest.mark.external
@pytest.mark.usefixtures("skip_if_no_pl_qiskit_support")
@pytest.mark.usefixtures("skip_if_no_mitiq_support")
class TestMitiqIntegration:
    """Tests if the mitigate_with_zne transform is compatible with using mitiq as a backend"""


    def test_multiple_returns(self):
        """Tests if the expected shape is returned when mitigating a circuit with two returns"""
        from mitiq.zne.inference import RichardsonFactory

        noise_strength = 0.05

        dev_noise_free = qp.device("flagquantum.qubit", wires=2, mode="density_matrix")
        dev = insert(dev_noise_free, qp.AmplitudeDamping, noise_strength)

        n_wires = 2
        n_layers = 2

        shapes = qp.SimplifiedTwoDesign.shape(n_layers, n_wires)
        w1, w2 = (np.random.random(s) for s in shapes)

        @mitigate_with_zne(
            scale_factors=[1, 2, 3],
            folding=fold_global,
            extrapolate=RichardsonFactory.extrapolate,
        )
        @decompose(gate_set=["RY", "CZ"])
        @qp.qnode(dev)
        def mitigated_circuit(w1, w2):
            qp.SimplifiedTwoDesign(w1, w2, wires=range(2))
            return qp.expval(qp.PauliZ(0)), qp.expval(qp.Hadamard(1))

        @qp.qnode(dev_noise_free)
        def ideal_circuit(w1, w2):
            qp.SimplifiedTwoDesign(w1, w2, wires=range(2))
            return qp.expval(qp.PauliZ(0)), qp.expval(qp.Hadamard(1))

        res_mitigated = mitigated_circuit(w1, w2)
        res_ideal = ideal_circuit(w1, w2)

        # check shapes
        assert isinstance(res_mitigated, tuple)
        assert len(res_mitigated) == 2
        assert all(res.shape == () for res in res_mitigated)

        assert isinstance(res_ideal, tuple)
        assert len(res_ideal) == 2
        assert all(res.shape == () for res in res_ideal)

        res_mitigated = qp.math.stack(res_mitigated)
        res_ideal = qp.math.stack(res_ideal)

        assert res_mitigated.shape == res_ideal.shape
        assert not np.allclose(res_mitigated, res_ideal)


    def test_single_return(self):
        """Tests if the expected shape is returned when mitigating a circuit with a single return"""
        from mitiq.zne.inference import RichardsonFactory

        noise_strength = 0.05

        dev_noise_free = qp.device("flagquantum.qubit", wires=2, mode="density_matrix")
        dev = insert(dev_noise_free, qp.AmplitudeDamping, noise_strength)

        n_wires = 2
        n_layers = 2

        shapes = qp.SimplifiedTwoDesign.shape(n_layers, n_wires)
        w1, w2 = (np.random.random(s) for s in shapes)

        @mitigate_with_zne(
            scale_factors=[1, 2, 3],
            folding=fold_global,
            extrapolate=RichardsonFactory.extrapolate,
        )
        @decompose(gate_set=["RY", "CZ"])
        @qp.qnode(dev)
        def mitigated_circuit(w1, w2):
            qp.SimplifiedTwoDesign(w1, w2, wires=range(2))
            return qp.expval(qp.PauliZ(0))

        @qp.qnode(dev_noise_free)
        def ideal_circuit(w1, w2):
            qp.SimplifiedTwoDesign(w1, w2, wires=range(2))
            return qp.expval(qp.PauliZ(0))

        res_mitigated = mitigated_circuit(w1, w2)
        res_ideal = ideal_circuit(w1, w2)

        assert res_mitigated.shape == res_ideal.shape
        assert not np.allclose(res_mitigated, res_ideal)


    @pytest.mark.xfail(
        reason="Mitiq 0.47.0 uses removed QuantumScript.to_openqasm. Note that Mitiq 0.48.1 "
        "no longer raises this error as per https://github.com/unitaryfoundation/mitiq/issues/2814. "
        "However, as there is no stable dependency resolution for qualtran, cirq and mitiq==0.48.1, "
        "we cannot test this case for the time being. Qualtran should update soon and enable this "
        "test case to pass."
    )
    def test_with_reps_per_factor(self):
        """Tests if the expected shape is returned when mitigating a circuit with a reps_per_factor
        set not equal to 1"""
        from mitiq.zne.inference import RichardsonFactory
        from mitiq.zne.scaling import fold_gates_at_random

        noise_strength = 0.05

        dev_noise_free = qp.device("flagquantum.qubit", wires=2, mode="density_matrix")
        dev = insert(dev_noise_free, qp.AmplitudeDamping, noise_strength)

        n_wires = 2
        n_layers = 2

        shapes = qp.SimplifiedTwoDesign.shape(n_layers, n_wires)
        w1, w2 = (np.random.random(s) for s in shapes)

        @mitigate_with_zne(
            scale_factors=[1, 2, 3],
            folding=fold_gates_at_random,
            extrapolate=RichardsonFactory.extrapolate,
            reps_per_factor=2,
        )
        @decompose(gate_set=["RY", "CZ"])
        @qp.qnode(dev)
        def mitigated_circuit(w1, w2):
            qp.SimplifiedTwoDesign(w1, w2, wires=range(2))
            return qp.expval(qp.PauliZ(0))

        @qp.qnode(dev_noise_free)
        def ideal_circuit(w1, w2):
            qp.SimplifiedTwoDesign(w1, w2, wires=range(2))
            return qp.expval(qp.PauliZ(0))

        # Raises CircuitConversionError
        # Note that Mitiq should no longer raise this error once it has reached v0.48.1
        res_mitigated = mitigated_circuit(w1, w2)

        res_ideal = ideal_circuit(w1, w2)

        assert res_mitigated.shape == res_ideal.shape
        assert not np.allclose(res_mitigated, res_ideal, atol=0, rtol=0)


    def test_integration(self):
        """Test if the error of the mitigated result is less than the error of the unmitigated
        result for a circuit with known expectation values"""
        from mitiq.zne.inference import RichardsonFactory

        noise_strength = 0.05

        dev_noise_free = qp.device("flagquantum.qubit", wires=2, mode="density_matrix")
        dev = insert(dev_noise_free, qp.AmplitudeDamping, noise_strength)

        n_wires = 2
        n_layers = 2

        shapes = qp.SimplifiedTwoDesign.shape(n_layers, n_wires)
        w1, w2 = (np.random.random(s) for s in shapes)

        def circuit(w1, w2):
            qp.SimplifiedTwoDesign(w1, w2, wires=range(2))
            qp.adjoint(qp.SimplifiedTwoDesign)(w1, w2, wires=range(2))
            return qp.expval(qp.PauliZ(0)), qp.expval(qp.PauliZ(1))

        exact_qnode = qp.QNode(circuit, dev_noise_free)
        noisy_qnode = qp.QNode(circuit, dev)

        @mitigate_with_zne(
            scale_factors=[1, 2, 3],
            folding=fold_global,
            extrapolate=RichardsonFactory.extrapolate,
        )
        @decompose(gate_set=["RY", "CZ"])
        @qp.qnode(dev)
        def mitigated_qnode(w1, w2):
            qp.SimplifiedTwoDesign(w1, w2, wires=range(2))
            qp.adjoint(qp.SimplifiedTwoDesign)(w1, w2, wires=range(2))
            return qp.expval(qp.PauliZ(0)), qp.expval(qp.PauliZ(1))

        exact_val = exact_qnode(w1, w2)
        noisy_val = noisy_qnode(w1, w2)
        mitigated_val = mitigated_qnode(w1, w2)

        for res in [exact_val, noisy_val, mitigated_val]:
            assert isinstance(res, tuple)
            assert len(res) == 2
            assert all(r.shape == () for r in res)

        exact_val = qp.math.stack(exact_val)
        noisy_val = qp.math.stack(noisy_val)
        mitigated_val = qp.math.stack(mitigated_val)

        mitigated_err = np.abs(exact_val - mitigated_val)
        noisy_err = np.abs(exact_val - noisy_val)

        assert np.allclose(exact_val, [1, 1])
        assert all(mitigated_err < noisy_err)


    @pytest.mark.xfail(
        reason="Using external tape transforms breaks differentiability",
    )
    def test_grad(self):
        """Tests if the gradient is calculated successfully."""
        from mitiq.zne.inference import RichardsonFactory

        noise_strength = 0.05

        dev_noise_free = qp.device("flagquantum.qubit", wires=2, mode="density_matrix")
        dev = insert(dev_noise_free, qp.AmplitudeDamping, noise_strength)

        n_wires = 2
        n_layers = 2

        shapes = qp.SimplifiedTwoDesign.shape(n_layers, n_wires)
        w1, w2 = (np.random.random(s, requires_grad=True) for s in shapes)

        @mitigate_with_zne(
            scale_factors=[1, 2, 3],
            folding=fold_global,
            extrapolate=RichardsonFactory.extrapolate,
        )
        @decompose(gate_set=["RY", "CZ"])
        @qp.qnode(dev)
        def mitigated_circuit(w1, w2):
            qp.SimplifiedTwoDesign(w1, w2, wires=range(2))
            return qp.expval(qp.PauliZ(0))

        g = qp.grad(mitigated_circuit)(w1, w2)
        for g_ in g:
            assert not np.allclose(g_, 0)


class TestDifferentiableZNE:
    """Testing differentiable ZNE"""


    def test_global_fold_constant_result(self):
        """Ensuring that the folded circuits always yields the same results."""

        dev = qp.device("flagquantum.qubit", wires=5)

        # Select template to use within circuit and generate parameters
        n_layers = 2
        n_wires = 3
        template = qp.SimplifiedTwoDesign
        weights_shape = template.shape(n_layers, n_wires)
        w1, w2 = (np.arange(np.prod(s)).reshape(s) for s in weights_shape)

        dev = qp.device("flagquantum.qubit", wires=range(n_wires))

        # This circuit itself produces the identity by construction
        @decompose(gate_set=["RY", "CZ"])
        @qp.qnode(dev)
        def circuit(w1, w2):
            template(w1, w2, wires=range(n_wires))
            qp.adjoint(template(w1, w2, wires=range(n_wires)))
            return qp.expval(qp.PauliZ(0))

        res = [
            fold_global(circuit, scale_factor=scale_factor)(w1, w2) for scale_factor in range(1, 5)
        ]
        assert np.allclose(res, 1)
