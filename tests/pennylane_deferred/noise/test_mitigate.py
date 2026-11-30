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


from pennylane.transforms import broadcast_expand


dev_ideal = qp.device("default.mixed", wires=2)
fq_device = qp.device("flagquantum.qubit", wires=2, mode="density_matrix")


class TestMitigateWithZNE:
    """Tests for the mitigate_with_zne function"""


    extrapolate = lambda *args, **kwargs: [3.141]


    @pytest.mark.parametrize("extrapolate", [richardson_extrapolate, exponential_extrapolate])
    def test_multi_returns(self, extrapolate):
        """Tests if the expected shape is returned when mitigating a circuit with two returns"""
        noise_strength = 0.05

        dev_noise = insert(fq_device, qp.AmplitudeDamping, noise_strength)

        n_wires = 2
        n_layers = 2

        shapes = qp.SimplifiedTwoDesign.shape(n_layers, n_wires)
        w1, w2 = (np.random.random(s) for s in shapes)

        @mitigate_with_zne(
            scale_factors=[1, 2, 3],
            folding=fold_global,
            extrapolate=extrapolate,
        )
        @qp.qnode(dev_noise)
        def mitigated_circuit(w1, w2):
            qp.SimplifiedTwoDesign(w1, w2, wires=range(2))
            return qp.expval(qp.PauliZ(0)), qp.expval(qp.Hadamard(1))

        @qp.qnode(dev_ideal)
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


    def test_broadcasting(self, seed):
        """Tests that mitigate_with_zne supports batch arguments"""

        batch_size = 2

        @qp.qnode(dev_noisy)
        def original_qnode(inputs):
            qp.AmplitudeEmbedding(features=inputs, wires=range(2), normalize=True)
            return [qp.expval(qp.PauliZ(wires=i)) for i in range(2)]

        expanded_qnode = broadcast_expand(original_qnode)

        mitigated_qnode_orig = mitigate_with_zne(
            original_qnode, [1, 2, 3], fold_global, richardson_extrapolate
        )
        mitigated_qnode_expanded = mitigate_with_zne(
            expanded_qnode, [1, 2, 3], fold_global, richardson_extrapolate
        )
        rng = np.random.default_rng(seed=seed)
        inputs = rng.uniform(0, 1, size=(batch_size, 2**2))
        result_orig = mitigated_qnode_orig(inputs)
        result_expanded = mitigated_qnode_expanded(inputs)
        # !TODO: double check if this shape mismatch needs to be taken care of from user side PR6684
        assert qp.math.allclose(
            np.array(result_orig).flatten(), np.array(result_expanded).flatten()
        )


    def test_zne_with_noise_models(self):
        """Test that mitigate_with_zne transform works with noise models"""
        fcond = qp.noise.wires_in([0, 1])
        noise = qp.noise.partial_wires(qp.AmplitudeDamping, 0.05)
        noise_model = qp.NoiseModel({fcond: noise})

        def circuit():
            qp.RX(1.23, wires=0)
            qp.RZ(0.45, wires=1)
            return qp.expval(qp.Z(0) @ qp.Z(1))

        noise_qnode = qp.QNode(circuit, device=qp.add_noise(fq_device, noise_model))
        zne_qnode = mitigate_with_zne(noise_qnode, [1, 2, 3], fold_global, richardson_extrapolate)

        # following result has been obtained manually and also by using
        # mitigate_with_zne(
        #     noise_qnode, [1, 2, 3],
        #     mitiq.zne.scaling.fold_global, mitiq.zne.inference.RichardsonFactory.extrapolate
        # )()
        mitigated_result = 0.39843788456
        assert qp.math.allclose(zne_qnode(), mitigated_result, atol=1e-2)


    def test_zne_error_with_channels(self):
        """Test that mitigate_with_zne transform raises correct error with channels"""
        fcond = qp.noise.wires_in([0, 1])
        noise = qp.noise.partial_wires(qp.AmplitudeDamping, 0.05)
        noise_model = qp.NoiseModel({fcond: noise})

        def circuit():
            qp.RX(1.23, wires=0)
            qp.RZ(0.45, wires=1)
            return qp.expval(qp.Z(0) @ qp.Z(1))

        with pytest.raises(
            ValueError,
            match="Circuits containing quantum channels cannot be folded with mitigate_with_zne.",
        ):
            noisy_qnode = qp.add_noise(qp.QNode(circuit, device=fq_device), noise_model)
            mitigate_with_zne(noisy_qnode, [1, 2, 3], fold_global, richardson_extrapolate)()


def qfunc(theta):
    qp.RY(theta[0], wires=0)
    qp.RY(theta[1], wires=1)
    return qp.expval(1 * qp.PauliZ(0) + 2 * qp.PauliZ(1))


def qfunc_multi(theta):
    qp.RY(theta[0], wires=0)
    qp.RY(theta[1], wires=1)
    return (qp.expval(qp.PauliZ(0)), qp.expval(qp.PauliZ(1)))


noise_gate = qp.PhaseDamping


dev_noisy = insert(fq_device, noise_gate, 0.05)


out_ideal = np.sqrt(2) / 2 + np.sqrt(2)
grad_ideal_0 = [-np.sqrt(2) / 2, -np.sqrt(2)]


out_ideal_multi = np.array([np.sqrt(2) / 2, np.sqrt(3) / 2])
grad_ideal_0_multi = np.array([[-np.sqrt(2) / 2, 0], [0, -0.5]])


class TestDifferentiableZNE:
    """Testing differentiable ZNE"""


    @pytest.mark.autograd
    @pytest.mark.parametrize("extrapolate", [richardson_extrapolate, exponential_extrapolate])
    def test_diffability_autograd(self, extrapolate):
        """Testing that the mitigated qnode can be differentiated and returns the correct gradient in autograd"""
        qnode_noisy = qp.QNode(qfunc, dev_noisy)
        qnode_ideal = qp.QNode(qfunc, dev_ideal)

        scale_factors = [1.0, 2.0, 3.0]

        mitigated_qnode = mitigate_with_zne(qnode_noisy, scale_factors, fold_global, extrapolate)

        theta = np.array([np.pi / 4, np.pi / 4], requires_grad=True)

        res = mitigated_qnode(theta)
        assert qp.math.allclose(res, out_ideal, atol=1e-2)
        grad = qp.grad(mitigated_qnode)(theta)
        grad_ideal = qp.grad(qnode_ideal)(theta)
        assert qp.math.allclose(grad_ideal, grad_ideal_0)
        assert qp.math.allclose(grad, grad_ideal, atol=1e-2)
        qp.grad(qnode_noisy)(theta)


    @pytest.mark.jax
    @pytest.mark.parametrize("interface", ["auto", "jax"])
    @pytest.mark.parametrize("extrapolate", [richardson_extrapolate, exponential_extrapolate])
    def test_diffability_jax(self, interface, extrapolate):
        """Testing that the mitigated qnode can be differentiated and returns the correct gradient in jax"""
        import jax
        import jax.numpy as jnp

        qnode_noisy = qp.QNode(qfunc, dev_noisy, interface=interface)
        qnode_ideal = qp.QNode(qfunc, dev_ideal, interface=interface)

        scale_factors = [1.0, 2.0, 3.0]

        mitigated_qnode = mitigate_with_zne(qnode_noisy, scale_factors, fold_global, extrapolate)

        theta = jnp.array(
            [np.pi / 4, np.pi / 4],
        )

        res = mitigated_qnode(theta)
        assert qp.math.allclose(res, out_ideal, atol=1e-2)
        grad = jax.grad(mitigated_qnode)(theta)
        grad_ideal = jax.grad(qnode_ideal)(theta)
        assert qp.math.allclose(grad_ideal, grad_ideal_0)
        assert qp.math.allclose(grad, grad_ideal, atol=1e-2)
        jax.grad(qnode_noisy)(theta)


    @pytest.mark.jax
    @pytest.mark.parametrize("interface", ["auto", "jax", "jax-jit"])
    @pytest.mark.parametrize("extrapolate", [richardson_extrapolate, exponential_extrapolate])
    def test_diffability_jaxjit(self, interface, extrapolate):
        """Testing that the mitigated qnode can be differentiated and returns the correct gradient in jax-jit"""
        import jax
        import jax.numpy as jnp

        qnode_noisy = qp.QNode(qfunc, dev_noisy, interface=interface)
        qnode_ideal = qp.QNode(qfunc, dev_ideal, interface=interface)

        scale_factors = [1.0, 2.0, 3.0]

        mitigated_qnode = jax.jit(
            mitigate_with_zne(qnode_noisy, scale_factors, fold_global, extrapolate)
        )

        theta = jnp.array(
            [np.pi / 4, np.pi / 4],
        )

        res = mitigated_qnode(theta)
        assert qp.math.allclose(res, out_ideal, atol=1e-2)
        grad = jax.grad(mitigated_qnode)(theta)
        grad_ideal = jax.grad(qnode_ideal)(theta)
        assert qp.math.allclose(grad_ideal, grad_ideal_0)
        assert qp.math.allclose(grad, grad_ideal, atol=1e-2)
        jax.grad(qnode_noisy)(theta)


    @pytest.mark.torch
    @pytest.mark.parametrize("interface", ["auto", "torch"])
    @pytest.mark.parametrize("extrapolate", [richardson_extrapolate, exponential_extrapolate])
    def test_diffability_torch(self, interface, extrapolate):
        """Testing that the mitigated qnode can be differentiated and returns the correct gradient in torch"""
        import torch

        qnode_noisy = qp.QNode(qfunc, dev_noisy, interface=interface)
        qnode_ideal = qp.QNode(qfunc, dev_ideal, interface=interface)

        scale_factors = [1.0, 2.0, 3.0]

        mitigated_qnode = mitigate_with_zne(qnode_noisy, scale_factors, fold_global, extrapolate)

        theta = torch.tensor([np.pi / 4, np.pi / 4], requires_grad=True)

        res = mitigated_qnode(theta)

        assert qp.math.allclose(res, out_ideal, atol=1e-2)
        res.backward()
        grad = theta.grad
        theta0 = torch.tensor([np.pi / 4, np.pi / 4], requires_grad=True)
        res_ideal = qnode_ideal(theta0)
        res_ideal.backward()
        grad_ideal = theta0.grad
        assert qp.math.allclose(grad_ideal, grad_ideal_0)
        assert qp.math.allclose(grad, grad_ideal, atol=1e-2)


    @pytest.mark.autograd
    @pytest.mark.parametrize("extrapolate", [richardson_extrapolate, exponential_extrapolate])
    def test_diffability_autograd_multi(self, extrapolate):
        """Testing that the mitigated qnode can be differentiated and returns
        the correct gradient in autograd for multiple measurements"""
        qnode_noisy = qp.QNode(qfunc_multi, dev_noisy)
        qnode_ideal = qp.QNode(qfunc_multi, dev_ideal)

        scale_factors = [1.0, 2.0, 3.0]

        mitigated_qnode = mitigate_with_zne(qnode_noisy, scale_factors, fold_global, extrapolate)

        theta = np.array([np.pi / 4, np.pi / 6], requires_grad=True)

        res = qp.math.stack(mitigated_qnode(theta))
        assert qp.math.allclose(res, out_ideal_multi, atol=1e-2)

        grad = qp.jacobian(lambda t: qp.math.stack(mitigated_qnode(t)))(theta)
        grad_ideal = qp.jacobian(lambda t: qp.math.stack(qnode_ideal(t)))(theta)
        assert qp.math.allclose(grad_ideal, grad_ideal_0_multi, atol=1e-6)
        assert qp.math.allclose(grad, grad_ideal, atol=1e-2)


    @pytest.mark.jax
    @pytest.mark.parametrize("interface", ["auto", "jax"])
    @pytest.mark.parametrize("extrapolate", [richardson_extrapolate, exponential_extrapolate])
    def test_diffability_jax_multi(self, interface, extrapolate):
        """Testing that the mitigated qnode can be differentiated and returns
        the correct gradient in jax for multiple measurements"""
        import jax
        import jax.numpy as jnp

        qnode_noisy = qp.QNode(qfunc_multi, dev_noisy, interface=interface)
        qnode_ideal = qp.QNode(qfunc_multi, dev_ideal, interface=interface)

        scale_factors = [1.0, 2.0, 3.0]

        mitigated_qnode = mitigate_with_zne(qnode_noisy, scale_factors, fold_global, extrapolate)

        theta = jnp.array(
            [np.pi / 4, np.pi / 6],
        )

        res = qp.math.stack(mitigated_qnode(theta))
        assert qp.math.allclose(res, out_ideal_multi, atol=1e-2)

        grad = jax.jacobian(lambda t: qp.math.stack(mitigated_qnode(t)))(theta)
        grad_ideal = jax.jacobian(lambda t: qp.math.stack(qnode_ideal(t)))(theta)
        assert qp.math.allclose(grad_ideal, grad_ideal_0_multi, atol=1e-6)
        assert qp.math.allclose(grad, grad_ideal, atol=1e-2)


    @pytest.mark.jax
    @pytest.mark.parametrize("interface", ["auto", "jax", "jax-jit"])
    @pytest.mark.parametrize("extrapolate", [richardson_extrapolate, exponential_extrapolate])
    def test_diffability_jaxjit_multi(self, interface, extrapolate):
        """Testing that the mitigated qnode can be differentiated and
        returns the correct gradient in jax-jit for multiple measurements"""
        import jax
        import jax.numpy as jnp

        qnode_noisy = qp.QNode(qfunc_multi, dev_noisy, interface=interface)
        qnode_ideal = qp.QNode(qfunc_multi, dev_ideal, interface=interface)

        scale_factors = [1.0, 2.0, 3.0]

        mitigated_qnode = jax.jit(
            mitigate_with_zne(qnode_noisy, scale_factors, fold_global, extrapolate)
        )

        theta = jnp.array(
            [np.pi / 4, np.pi / 6],
        )

        res = qp.math.stack(mitigated_qnode(theta))
        assert qp.math.allclose(res, out_ideal_multi, atol=1e-2)

        grad = jax.jacobian(lambda t: qp.math.stack(mitigated_qnode(t)))(theta)
        grad_ideal = jax.jacobian(lambda t: qp.math.stack(qnode_ideal(t)))(theta)
        assert qp.math.allclose(grad_ideal, grad_ideal_0_multi, atol=1e-6)
        assert qp.math.allclose(grad, grad_ideal, atol=1e-2)


    @pytest.mark.torch
    @pytest.mark.parametrize("interface", ["auto", "torch"])
    @pytest.mark.parametrize("extrapolate", [richardson_extrapolate, exponential_extrapolate])
    def test_diffability_torch_multi(self, interface, extrapolate):
        """Testing that the mitigated qnode can be differentiated and returns
        the correct gradient in torch for multiple measurements"""
        import torch

        qnode_noisy = qp.QNode(qfunc_multi, dev_noisy, interface=interface)
        qnode_ideal = qp.QNode(qfunc_multi, dev_ideal, interface=interface)

        scale_factors = [1.0, 2.0, 3.0]

        mitigated_qnode = mitigate_with_zne(qnode_noisy, scale_factors, fold_global, extrapolate)

        theta = torch.tensor([np.pi / 4, np.pi / 6], requires_grad=True)

        res = qp.math.stack(mitigated_qnode(theta))
        assert qp.math.allclose(res, out_ideal_multi, atol=1e-2)

        grad = torch.autograd.functional.jacobian(
            lambda t: qp.math.stack(mitigated_qnode(t)), theta
        )
        grad_ideal = torch.autograd.functional.jacobian(
            lambda t: qp.math.stack(qnode_ideal(t)), theta
        )
        assert qp.math.allclose(grad_ideal, grad_ideal_0_multi, atol=1e-6)
        assert qp.math.allclose(grad, grad_ideal, atol=1e-2)
