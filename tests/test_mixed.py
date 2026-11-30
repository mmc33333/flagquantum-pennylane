"""End-to-end tests for mixed-state circuits on the registered FQ device."""

import numpy as np
import pennylane as qml
import pytest


FQ = "flagquantum.qubit"


@pytest.mark.parametrize("channel,params", [
    (qml.AmplitudeDamping, (0.23,)), (qml.GeneralizedAmplitudeDamping, (0.4, 0.2)),
    (qml.DepolarizingChannel, (0.3,)), (qml.PhaseDamping, (0.61,)),
    (qml.BitFlip, (0.35,)), (qml.PhaseFlip, (0.7,)), (qml.ResetError, (0.1, 0.3)),
    (qml.ThermalRelaxationError, (0.1, 1.2, 1.3, 0.1)),
])
def test_entangled_channel_matches_default_mixed(channel, params):
    def circuit():
        qml.RY(1.1, "a")
        qml.CNOT(["a", "b"])
        qml.S("b")
        channel(*params, wires="b")
        qml.RX(0.51, "b")
        return (qml.state(), qml.density_matrix(["b", "a"]), qml.probs(op=qml.X("b")),
                qml.var(qml.Y("a")), qml.expval(qml.X("a") @ qml.Y("b")))

    def run(name):
        return qml.QNode(circuit, qml.device(name, wires=["idle", "b", "a"]))()

    for actual, expected in zip(run(FQ), run("default.mixed"), strict=True):
        np.testing.assert_allclose(actual, expected, atol=1e-10)


def test_density_input_then_noise_and_native_outputs():
    rho = np.array([[0.3, 0.1j], [-0.1j, 0.7]])

    @qml.qnode(qml.device(FQ, wires=["q"]))
    def circuit(rho):
        qml.QubitDensityMatrix(rho, wires="q")
        qml.AmplitudeDamping(0.25, wires="q")
        return qml.state(), qml.probs(wires="q"), qml.expval(qml.Y("q"))

    state, probs, y = circuit(rho)
    coherence = 0.1j * np.sqrt(0.75)
    np.testing.assert_allclose(state, [[0.475, coherence], [coherence.conjugate(), 0.525]], atol=1e-12)
    np.testing.assert_allclose(probs, [0.475, 0.525])
    np.testing.assert_allclose(y, -2 * coherence.imag)


def test_replace_entangled_subsystem_in_supplied_wire_order():
    rng = np.random.default_rng(37)
    mat = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
    rho = mat @ mat.conj().T
    rho /= np.trace(rho)

    @qml.qnode(qml.device(FQ, wires=["a", "b", "c"]))
    def circuit():
        qml.H("b")
        qml.CNOT(["b", "a"])
        qml.QubitDensityMatrix(rho, wires=["c", "a"])
        return qml.density_matrix(["c", "a", "b"])

    np.testing.assert_allclose(circuit(), np.kron(rho, np.eye(2) / 2), atol=1e-12)


def test_custom_two_wire_kraus_and_order():
    phase = np.diag([1, 1j, -1, -1j])
    kraus = [np.sqrt(0.4) * np.eye(4), np.sqrt(0.6) * phase]

    def circuit():
        qml.H(0)
        qml.H(2)
        qml.QubitChannel(kraus, wires=[2, 0])
        qml.RY(0.3, 0)
        return qml.density_matrix([0, 2])

    result = [qml.QNode(circuit, qml.device(name, wires=3))() for name in (FQ, "default.mixed")]
    np.testing.assert_allclose(*result, atol=1e-12)


def test_noise_model_inserts_channel_in_sequence():
    dev = qml.device(FQ, wires=1)

    @qml.qnode(dev)
    def circuit():
        qml.X(0)
        qml.H(0)
        return qml.expval(qml.X(0))

    model = qml.NoiseModel({qml.noise.op_eq(qml.X): qml.noise.partial_wires(qml.AmplitudeDamping, 0.25)})
    np.testing.assert_allclose(qml.noise.add_noise(circuit, model)(), -0.5, atol=1e-12)


def test_noise_model_targets_only_one_measurement():
    @qml.qnode(qml.device(FQ, wires=1, mode="density_matrix"))
    def circuit():
        qml.X(0)
        return qml.expval(qml.Z(0)), qml.probs(wires=0)

    readout = {qml.noise.meas_eq(qml.probs): qml.noise.partial_wires(qml.BitFlip, 0.2)}
    model = qml.NoiseModel({}, meas_map=readout)
    value, probs = qml.noise.add_noise(circuit, model)()
    np.testing.assert_allclose(value, -1)
    np.testing.assert_allclose(probs, [0.2, 0.8], atol=1e-12)


def test_shot_vector_preserves_mixed_distribution_and_shared_samples():
    @qml.set_shots([2500, 3500])
    @qml.qnode(qml.device(FQ, wires=2))
    def circuit():
        qml.QubitDensityMatrix(np.diag([0.75, 0.25]), wires=1)
        qml.BitFlip(0.2, wires=1)
        qml.CNOT([1, 0])
        return qml.sample(wires=[0, 1]), qml.counts(wires=[0, 1])

    for (samples, counts), shots in zip(circuit(), (2500, 3500), strict=True):
        assert samples.shape == (shots, 2)
        np.testing.assert_array_equal(samples[:, 0], samples[:, 1])
        ones = int(samples[:, 0].sum())
        assert counts == {"00": shots - ones, "11": ones}
        assert ones / shots == pytest.approx(0.35, abs=0.06)


@pytest.mark.parametrize("rho,reason", [
    (np.eye(4), "shape"), (np.diag([np.nan, 1]), "finite"),
    ([[0.5, 1j], [0, 0.5]], "Hermitian"), (np.eye(2), "trace"),
    (np.diag([1.1, -0.1]), "positive semidefinite"),
])
def test_invalid_input_is_rejected(rho, reason):
    @qml.qnode(qml.device(FQ, wires=1))
    def circuit():
        qml.QubitDensityMatrix(rho, wires=0)
        return qml.state()

    with pytest.raises(ValueError, match=reason):
        circuit()


def test_explicit_density_mode_and_pinned_statevector():
    dev = qml.device(FQ, wires=2, mode="density_matrix", precision="complex64")
    state = qml.QNode(lambda: qml.state(), dev)()
    np.testing.assert_array_equal(state, np.diag([1, 0, 0, 0]))
    assert state.dtype == np.complex64

    @qml.qnode(qml.device(FQ, wires=1, mode="statevector"))
    def circuit():
        qml.BitFlip(0.1, 0)
        return qml.state()

    with pytest.raises(qml.exceptions.DeviceError, match="density_matrix"):
        circuit()


@pytest.mark.parametrize("method", ["best", "parameter-shift"])
def test_gate_gradient_with_fixed_noise(method):
    @qml.qnode(qml.device(FQ, wires=1), diff_method=method)
    def circuit(angle):
        qml.RY(angle, 0)
        qml.AmplitudeDamping(0.4, 0)
        return qml.expval(qml.Z(0))

    theta = qml.numpy.array(0.7, requires_grad=True)
    np.testing.assert_allclose(qml.grad(circuit)(theta), -0.6 * np.sin(0.7), atol=1e-10)


@pytest.mark.parametrize("method", ["backprop", "adjoint"])
def test_no_pure_state_derivatives_for_mixed_circuits(method):
    @qml.qnode(qml.device(FQ, wires=1), diff_method=method)
    def circuit(x):
        qml.RY(x, 0)
        qml.BitFlip(0.5, 0)
        return qml.expval(qml.Z(0))

    with pytest.raises(qml.exceptions.QuantumFunctionError, match=method):
        circuit(qml.numpy.array(0.3, requires_grad=True))
