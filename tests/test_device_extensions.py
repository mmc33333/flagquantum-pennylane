import flagquantum as fq
import numpy as np
import pennylane as qp
import pytest
from pennylane.measurements import MeasurementTransform, SampleMeasurement


@pytest.mark.parametrize("gate", [qp.DoubleExcitationPlus, qp.DoubleExcitationMinus])
def test_excitation_mixes_amplitudes_and_preserves_relative_phase(gate):
    def circuit():
        qp.X("b")
        qp.H("d")
        gate(0.71, wires=["c", "a", "d", "b"])
        return qp.state()

    def run(name):
        return qp.QNode(circuit, qp.device(name, wires=["a", "b", "c", "d"]), diff_method=None)()

    np.testing.assert_allclose(run("flagquantum.qubit"), run("default.qubit"), atol=1e-12)


@pytest.mark.parametrize("interface", ["jax", "autograd"])
def test_cross_interface_phase_gradient_uses_fq(interface, monkeypatch):
    if interface == "jax":
        jax = pytest.importorskip("jax")
        import jax.numpy as xp
        grad = jax.grad
    else:
        from pennylane import numpy as xp
        grad = qp.grad

    calls = []
    original = fq.Circuit.state

    def state(circuit, *args, **kwargs):
        calls.append(circuit.n_qubits)
        return original(circuit, *args, **kwargs)

    monkeypatch.setattr(fq.Circuit, "state", state)

    def cost(name):
        @qp.qnode(qp.device(name, wires=3), interface=interface, diff_method="backprop")
        def circuit(x):
            qp.RY(x, 2)
            qp.CNOT([2, 0])
            qp.RX(-0.4 * x, 1)
            qp.GlobalPhase(x / 3)
            return qp.state()

        def loss(x):
            psi = circuit(x)
            return xp.real(psi[5]) + 0.7 * xp.imag(psi[0])

        return loss

    x = xp.array(0.47)
    actual = grad(cost("flagquantum.qubit"))(x)
    expected = grad(cost("default.qubit"))(x)
    np.testing.assert_allclose(actual, expected, atol=1e-6)
    assert 3 in calls


def test_custom_measurement_uses_fq_wires_and_shot_partitions():
    class BitTotal(SampleMeasurement):
        def process_samples(self, samples, wire_order, shot_range=None, bin_size=None):
            return samples[:, wire_order.index(self.wires[0])].sum()

        def process_counts(self, counts, wire_order):
            raise AssertionError("This measurement requests raw samples.")

    class ReadAgain(MeasurementTransform):
        def process(self, tape, device):
            return device.execute(tape.copy(measurements=[BitTotal(wires=self.wires)]))

    dev = qp.device("flagquantum.qubit", wires=["other", "set"])

    @qp.qnode(dev, shots=[3, 7], diff_method=None)
    def circuit():
        qp.X("set")
        return (BitTotal(wires=qp.wires.Wires(["other"])),
                ReadAgain(wires=qp.wires.Wires(["set"])), qp.expval(qp.Z("set")))

    np.testing.assert_allclose(circuit(), [(0, 3, -1), (0, 7, -1)])
