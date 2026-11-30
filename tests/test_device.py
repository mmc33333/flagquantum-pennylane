import numpy as np
import pennylane as qp
import pytest


def test_exact_outputs_match_reference():
    def circuit(angle):
        qp.RY(angle, "b")
        qp.CNOT(["b", "a"])
        return (
            qp.probs(wires=["b", "idle"]),
            qp.expval(0.5 * (qp.X("a") @ qp.X("b")) - qp.Z("b")),
            qp.var(qp.Y("a")), qp.state(), qp.density_matrix(["b", "a"]),
        )

    wires = ["idle", "a", "b"]
    actual = qp.QNode(circuit, qp.device("flagquantum.qubit", wires=wires))(0.41)
    expected = qp.QNode(circuit, qp.device("default.qubit", wires=wires))(0.41)
    for value, reference in zip(actual, expected, strict=True):
        np.testing.assert_allclose(value, reference, atol=1e-10)


def test_state_without_gates_preserves_register():
    dev = qp.device("flagquantum.qubit", wires=2, precision="complex64")
    state = qp.QNode(lambda: qp.state(), dev)()
    np.testing.assert_array_equal(state, [1, 0, 0, 0])
    assert state.dtype == np.complex64


def test_native_expectation_terms_and_interleaved_outputs():
    @qp.qnode(qp.device("flagquantum.qubit", wires=2))
    def circuit():
        qp.PauliX(1)
        return (
            qp.probs(wires=[1, 0]),
            qp.expval(0.5 * qp.Z(0) - qp.Z(1)),
            qp.density_matrix(wires=[1]),
            qp.expval(qp.X(0)),
        )

    probs, energy, density, x = circuit()
    np.testing.assert_array_equal(probs, [0, 0, 1, 0])
    np.testing.assert_allclose(energy, 1.5)
    np.testing.assert_array_equal(density, [[0, 0], [0, 1]])
    np.testing.assert_allclose(x, 0)


def test_samples_counts_and_shot_partitions():
    dev = qp.device("flagquantum.qubit", wires=["a", "b", "idle"])

    @qp.set_shots([11, 17])
    @qp.qnode(dev)
    def circuit():
        qp.Hadamard("b")
        qp.CNOT(["b", "a"])
        return qp.sample(wires=["b", "a"]), qp.counts(wires=["b", "a"]), qp.expval(qp.X("a") @ qp.X("b"))

    for (samples, counts, xx), shots in zip(circuit(), (11, 17), strict=True):
        assert samples.shape == (shots, 2)
        np.testing.assert_array_equal(samples[:, 0], samples[:, 1])
        assert counts == {key: n for key, n in (("00", int(sum(samples[:, 0] == 0))),
                                                 ("11", int(sum(samples[:, 0] == 1)))) if n}
        assert xx == pytest.approx(1)


def test_shift_gradient_and_broadcast():
    @qp.qnode(qp.device("flagquantum.qubit", wires=1), diff_method="parameter-shift")
    def circuit(angle):
        qp.RX(angle, 0)
        return qp.expval(qp.Z(0))

    angle = qp.numpy.array(0.31, requires_grad=True)
    np.testing.assert_allclose(qp.grad(circuit)(angle), -np.sin(0.31))
    np.testing.assert_allclose(circuit(np.array([0.1, 0.2])), np.cos([0.1, 0.2]))


def test_template_and_rot_match_reference_state():
    weights = np.linspace(-0.5, 0.7, 12).reshape(2, 2, 3)

    def circuit():
        qp.Rot(0.1, -0.2, 0.4, "b")
        qp.StronglyEntanglingLayers(weights, wires=["a", "b"])
        return qp.state()

    def run(device):
        return qp.QNode(circuit, qp.device(device, wires=["idle", "b", "a"]))()

    np.testing.assert_allclose(run("flagquantum.qubit"), run("default.qubit"), atol=1e-10)


def test_state_prep_preserves_complex_amplitudes_and_global_phase():
    state = np.array([1j, -1, 1 + 1j, -2j]) / np.sqrt(8)

    @qp.qnode(qp.device("flagquantum.qubit", wires=2))
    def circuit():
        qp.StatePrep(state, wires=[0, 1])
        qp.GlobalPhase(0.23)
        return qp.state()

    np.testing.assert_allclose(circuit(), np.exp(-0.23j) * state, atol=1e-10)


def test_sampling_decomposes_measurement_basis_unitary():
    @qp.set_shots(12)
    @qp.qnode(qp.device("flagquantum.qubit", wires=1))
    def circuit():
        qp.Rot(0.0, np.pi / 2, 0.0, 0)
        return qp.sample(qp.Hermitian(np.array([[0, 1], [1, 0]]), wires=0))

    np.testing.assert_array_equal(circuit(), np.ones(12))


def test_gate_without_decomposition_reports_device_error():
    class UnknownGate(qp.operation.Operation):
        num_wires = 1

    @qp.qnode(qp.device("flagquantum.qubit", wires=1))
    def circuit():
        UnknownGate(wires=0)
        return qp.expval(qp.Z(0))

    with pytest.raises(qp.exceptions.DeviceError, match="UnknownGate"):
        circuit()


@pytest.mark.parametrize("diff_method", ["backprop", "best"])
def test_torch_backprop_matches_reference(diff_method):
    import torch

    def circuit(x):
        qp.Rot(x[0], x[1], 0.3, "b")
        qp.CNOT(["b", "a"])
        qp.RX(x[0], "a")
        qp.GlobalPhase(x[1] / 2)
        return qp.probs(wires="b"), qp.expval(qp.Y("a")), qp.state()

    def run(name):
        x = torch.tensor([0.31, -0.45], dtype=torch.float64, requires_grad=True)
        dev = qp.device(name, wires=["idle", "a", "b"])
        probs, energy, state = qp.QNode(circuit, dev, diff_method=diff_method)(x)
        loss = probs[1] + energy + state[0].imag
        return probs, energy, state, torch.autograd.grad(loss, x)[0]

    for actual, expected in zip(run("flagquantum.qubit"), run("default.qubit"), strict=True):
        torch.testing.assert_close(actual, expected)


def test_torch_backprop_rejects_finite_shots_and_shift_still_works():
    import torch

    dev = qp.device("flagquantum.qubit", wires=1)
    theta = torch.tensor(np.pi / 2, dtype=torch.float64, requires_grad=True)

    def circuit(x):
        qp.RY(x, 0)
        return qp.expval(qp.Z(0))

    with pytest.raises(qp.exceptions.QuantumFunctionError, match="backprop"):
        qp.QNode(circuit, dev, interface="torch", diff_method="backprop", shots=100)(theta)
    for method in ("parameter-shift", "best"):
        result = qp.QNode(circuit, dev, interface="torch", diff_method=method, shots=100)(theta)
        torch.testing.assert_close(torch.autograd.grad(result, theta)[0], -torch.ones_like(theta))


@pytest.mark.parametrize("grad_on_execution", [True, False])
def test_adjoint_values_and_jacobian_match_reference(grad_on_execution):
    import torch

    def circuit(x):
        qp.Rot(x[0], x[1], -0.17, "b")
        qp.CNOT(["b", "a"])
        qp.RY(x[0], "a")
        return qp.expval(qp.X("a") @ qp.X("b")), qp.expval(qp.Z("a") + 0.2 * qp.Z("idle"))

    def run(name):
        dev = qp.device(name, wires=["idle", "a", "b", "unused"])
        # 用另一种精确算法独立核验梯度，避免两个设备共用同一反向扫描。
        kwargs = (dict(diff_method="adjoint", grad_on_execution=grad_on_execution)
                  if name == "flagquantum.qubit" else dict(diff_method="backprop"))
        node = qp.QNode(circuit, dev, **kwargs)
        x = torch.tensor([0.32, -0.49], dtype=torch.float64, requires_grad=True)
        return torch.stack(node(x)), torch.autograd.functional.jacobian(lambda x: torch.stack(node(x)), x)

    for actual, expected in zip(run("flagquantum.qubit"), run("default.qubit"), strict=True):
        torch.testing.assert_close(actual, expected)


def test_adjoint_batched_tapes_reuse_forward_state(monkeypatch):
    import flagquantum as fq

    calls = []
    run = fq.run

    def counted_run(*args, **kwargs):
        calls.append(None)
        return run(*args, **kwargs)

    monkeypatch.setattr(fq, "run", counted_run)
    dev = qp.device("flagquantum.qubit", wires=["idle", "q"])
    tapes = [qp.tape.QuantumScript([qp.RY(x, "q")], [qp.expval(qp.Z("q"))],
                                    trainable_params=[0]) for x in [0.17, 0.48]]
    values, jac = dev.execute_and_compute_derivatives(tapes)
    np.testing.assert_allclose(values, np.cos([0.17, 0.48]))
    np.testing.assert_allclose(jac, -np.sin([0.17, 0.48]))
    assert len(calls) == len(tapes)


def test_adjoint_rejects_sampling_and_trainable_observables():
    dev = qp.device("flagquantum.qubit", wires=1)
    config = qp.devices.ExecutionConfig(gradient_method="adjoint")
    theta = qp.numpy.array(0.3, requires_grad=True)

    def circuit(x):
        qp.RY(x, 0)
        return qp.expval(qp.Z(0))

    exact = qp.QNode(circuit, dev, interface="autograd", diff_method="adjoint")
    np.testing.assert_allclose(qp.grad(exact)(theta), -np.sin(theta))
    with pytest.raises(qp.exceptions.QuantumFunctionError, match="adjoint"):
        qp.QNode(circuit, dev, diff_method="adjoint", shots=100)(theta)
    tape = qp.tape.QuantumScript([qp.RY(0.3, 0)], [qp.expval(theta * qp.Z(0))],
                                 trainable_params=[1])
    assert not dev.supports_derivatives(config, tape)
    with pytest.raises(qp.exceptions.DeviceError, match="fixed observables"):
        dev.compute_derivatives(tape, config)


@pytest.mark.parametrize("wires", [None, ["out", "q"], [7, "out", "q"]])
def test_mid_measure_reset_reuse_and_conditional_results(wires):
    @qp.qnode(qp.device("flagquantum.qubit", wires=wires))
    def circuit(angle):
        qp.RY(angle, "q")
        first = qp.measure("q", reset=True)
        qp.X("q")
        second = qp.measure("q")
        qp.cond(first != second, qp.X)("out")
        return (qp.probs(wires=["q", "out"]), qp.expval(first), qp.var(first),
                qp.probs(op=[second, first]))

    p = np.sin(0.61 / 2) ** 2
    probs, mean, variance, records = circuit(0.61)
    np.testing.assert_allclose(probs, [0, 0, p, 1 - p], atol=1e-10)
    np.testing.assert_allclose([mean, variance], [p, p * (1 - p)])
    np.testing.assert_allclose(records, [0, 0, 1 - p, p], atol=1e-10)


def test_mid_measure_sample_feedback_shares_each_shot():
    @qp.set_shots([37, 53])
    @qp.qnode(qp.device("flagquantum.qubit", wires=2), mcm_method="deferred")
    def circuit():
        qp.H(0)
        bit = qp.measure(0, reset=True)
        qp.cond(bit, qp.X)(1)
        return qp.sample(bit), qp.sample(wires=[1, 0]), qp.counts(bit, all_outcomes=True)

    for shots, (bit, sample, counts) in zip((37, 53), circuit(), strict=True):
        assert bit.shape == (shots,)
        np.testing.assert_array_equal(sample[:, 0], bit)
        np.testing.assert_array_equal(sample[:, 1], np.zeros(shots))
        assert counts == {0: int(sum(bit == 0)), 1: int(sum(bit == 1))}


@pytest.mark.parametrize("method", ["backprop", "parameter-shift", "adjoint"])
def test_conditional_rotation_gradient(method):
    import torch

    @qp.qnode(qp.device("flagquantum.qubit", wires=2), interface="torch", diff_method=method)
    def circuit(theta):
        qp.H(0)
        bit = qp.measure(0, reset=True)
        qp.cond(bit, qp.RY)(theta, 1)
        return qp.expval(qp.Z(1))

    x = torch.tensor(0.54, dtype=torch.float64, requires_grad=True)
    value = circuit(x)
    torch.testing.assert_close(value, (1 + torch.cos(x)) / 2)
    torch.testing.assert_close(torch.autograd.grad(value, x)[0], -torch.sin(x) / 2)


@pytest.mark.parametrize("wires, expected", [(None, "01"), (["idle", "out", "q"], "010")])
def test_mid_measure_all_wires_excludes_record_wires(wires, expected):
    dev = qp.device("flagquantum.qubit", wires=wires)

    def prepare():
        qp.X("q")
        qp.cond(qp.measure("q", reset=True), qp.X)("out")

    @qp.qnode(dev)
    def analytic():
        prepare()
        return qp.probs()

    @qp.set_shots(5)
    @qp.qnode(dev)
    def sampled():
        prepare()
        return qp.sample(), qp.counts()

    np.testing.assert_array_equal(analytic(), np.eye(2 ** len(expected))[int(expected, 2)])
    samples, counts = sampled()
    np.testing.assert_array_equal(samples, [[int(bit) for bit in expected]] * 5)
    assert counts == {expected: 5}


def test_mid_measure_postselection_sampling_and_unknown_wire():
    dev = qp.device("flagquantum.qubit", wires=[0, 1])

    def circuit(wire, postselect=None):
        qp.H(wire)
        bit = qp.measure(wire, postselect=postselect)
        qp.cond(bit, qp.X)(1)
        return qp.probs(wires=1)

    np.testing.assert_allclose(qp.QNode(circuit, dev)(0, postselect=1), [0, 1], atol=1e-12)
    for method in ("tree-traversal", "one-shot"):
        counts = qp.QNode(circuit, dev, mcm_method=method, shots=1000)(0)
        np.testing.assert_allclose(counts, [0.5, 0.5], atol=0.1)
    with pytest.raises(qp.exceptions.DeviceError, match="outside the device"):
        qp.QNode(circuit, dev)(2)
