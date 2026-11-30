"""Real-device conformance: run with pytest -s to see observed absolute errors."""
import flagquantum as fq
import numpy as np
import pennylane as qml
import pytest
import torch

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires real NVIDIA CUDA")


def gpu(**kwargs):
    return qml.device("flagquantum.qubit", compute_device="cuda", **kwargs)


@pytest.mark.parametrize("precision,tol", [("complex64", 3e-6), ("complex128", 1e-11)])
@pytest.mark.parametrize("depth", [2, 12])
def test_state_precision_and_placement(monkeypatch, precision, tol, depth):
    seen = []
    original = fq.Circuit.state
    def traced(circuit, *args, **kwargs):
        result = original(circuit, *args, **kwargs)
        seen.append(result.device.type)
        return result
    monkeypatch.setattr(fq.Circuit, "state", traced)
    def circuit():
        for i in range(depth):
            qml.RY(0.23 * (i+1), i % 3)
            qml.CNOT([i % 3, (i+1) % 3])
            qml.RZ(-0.37, (i+1) % 3)
        return qml.state(), qml.probs(wires=[2, 0])
    actual, ref = [qml.QNode(circuit, dev, diff_method=None)() for dev in
                   (gpu(wires=3, precision=precision), qml.device("default.qubit", wires=3))]
    errors = [np.max(np.abs(a-b)) for a, b in zip(actual, ref, strict=True)]
    print(precision, depth, "state/probability max abs", errors)
    assert seen == ["cuda"]
    assert max(errors) < tol


def test_noise_and_density_input(monkeypatch):
    import pennylane_flagquantum.cuda_state as impl
    seen = []
    orig = impl.apply_kraus_density
    def check(rho, *args):
        seen.append(rho.device.type)
        return orig(rho, *args)
    monkeypatch.setattr(impl, "apply_kraus_density", check)
    def circuit():
        qml.Hadamard(0)
        qml.CNOT([0, 1])
        qml.QubitDensityMatrix(np.diag([0.15, 0.85]), wires=0)
        qml.AmplitudeDamping(0.3, 1)
        return qml.state(), qml.probs(wires=[1, 0])
    for a, b in zip(*[qml.QNode(circuit, d, diff_method=None)() for d in
                    (gpu(wires=2), qml.device("default.mixed", wires=2))], strict=True):
        np.testing.assert_allclose(a, b, atol=1e-12, rtol=0)
    assert seen and set(seen) == {"cuda"}


@pytest.mark.parametrize("method", ["parameter-shift", "adjoint", "backprop"])
def test_derivatives(method):
    @qml.qnode(gpu(wires=2), interface="torch", diff_method=method)
    def cost(x, y):
        qml.RY(x, 0)
        qml.CNOT([0, 1])
        qml.RY(y, 1)
        return qml.expval(qml.Z(1))
    x = torch.tensor(0.34, device="cuda", requires_grad=True, dtype=torch.float64)
    y = torch.tensor(-0.21, device="cuda", requires_grad=True, dtype=torch.float64)
    value = cost(x, y)
    value.backward()
    for g, ref in ((x.grad, -x.sin()*y.cos()), (y.grad, -x.cos()*y.sin())):
        assert g.is_cuda
        torch.testing.assert_close(g, ref, atol=1e-10, rtol=0)


@pytest.mark.parametrize("interface", ["autograd", "jax"])
@pytest.mark.parametrize("mixed", [False, True])
def test_interfaces(interface, mixed):
    dev = gpu(wires=1, mode="density_matrix" if mixed else "statevector")
    @qml.qnode(dev, interface=interface, diff_method="backprop")
    def cost(x):
        qml.RY(x, 0)
        if mixed:
            qml.AmplitudeDamping(0.25, 0)
        return qml.expval(qml.Z(0))
    if interface == "jax":
        import jax
        import jax.numpy as xp
        grad = jax.jit(jax.grad(cost))
    else:
        from pennylane import numpy as xp
        grad = qml.grad(cost)
    x = xp.array(0.56)
    np.testing.assert_allclose(grad(x), -(0.75 if mixed else 1)*np.sin(0.56), atol=2e-6)


@pytest.mark.parametrize("shots", [None, (60, 30)])
def test_postselection(shots):
    @qml.qnode(gpu(wires=2), diff_method=None, postselect_mode="fill-shots")
    def run():
        qml.Hadamard(0)
        qml.CNOT([0, 1])
        qml.measure(0, postselect=1)
        return qml.probs(wires=1)
    result = qml.set_shots(run, shots=shots)()
    for p in (result if shots else (result,)):
        np.testing.assert_allclose(p, [0, 1], atol=1e-12)


def test_sample_partitions_share_bits():
    @qml.set_shots([40, 80])
    @qml.qnode(gpu(wires=2), diff_method=None)
    def run():
        qml.Hadamard(0)
        qml.CNOT([0, 1])
        return qml.sample(wires=[0, 1]), qml.counts(wires=[0, 1])
    for size, (bits, counts) in zip([40, 80], run(), strict=True):
        assert bits.shape == (size, 2)
        assert np.array_equal(bits[:, 0], bits[:, 1])
        assert counts["11"] == bits[:, 1].sum()


def test_density_cuda_inputs_and_channel_gradient():
    @qml.qnode(gpu(wires=1), interface="torch", diff_method=None)
    def prepared(rho):
        qml.QubitDensityMatrix(rho, wires=0)
        return qml.probs(wires=0)
    rho = torch.diag(torch.tensor([0.3, 0.7], device="cuda", dtype=torch.float64))
    torch.testing.assert_close(prepared(rho), rho.diagonal())
    @qml.qnode(gpu(wires=1, mode="density_matrix"), interface="torch", diff_method="backprop")
    def damp(gamma):
        qml.X(0)
        qml.AmplitudeDamping(gamma, 0)
        return qml.expval(qml.Z(0))
    gamma = torch.tensor(0.4, device="cuda", dtype=torch.float64, requires_grad=True)
    damp(gamma).backward()
    torch.testing.assert_close(gamma.grad, torch.full_like(gamma, 2))


@pytest.mark.parametrize("mode", ["hw-like", "pad-invalid-samples"])
def test_postselection_sample_survival(mode):
    @qml.set_shots([400, 400])
    @qml.qnode(gpu(wires=2, seed=31), diff_method=None, postselect_mode=mode)
    def sample():
        qml.H(0)
        qml.CNOT([0, 1])
        qml.measure(0, postselect=1)
        return qml.sample(wires=1)
    for bins in sample():
        samples = np.asarray(bins).reshape(-1)
        if mode == "pad-invalid-samples":
            assert len(samples) == 400
            samples = samples[samples != np.iinfo(np.int32).min]
        assert 130 < len(samples) < 270
        np.testing.assert_array_equal(samples, np.ones_like(samples))
