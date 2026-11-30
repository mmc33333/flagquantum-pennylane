"""Route portable upstream parameter rows to the CPU plugin."""
import pennylane as qp
import pytest


class DeferredDevice:
    def __init__(self, name):
        self.name = name

    def __getattr__(self, name):
        if name.startswith("_"):
            raise AttributeError(name)
        pytest.skip(f"deferred simulator: {self.name}")


def other_device(*args, **kwargs):
    return DeferredDevice("specialized upstream device")


def fq_qubit(*args, **kwargs):
    return qp.device("flagquantum.qubit", *args, **kwargs)


def fq_mixed(*args, **kwargs):
    return fq_qubit(*args, mode="density_matrix", **kwargs)


def cpu_device(name, *args, **kwargs):
    if name in ("default.qubit", "flagquantum.qubit"):
        return fq_qubit(*args, **kwargs)
    if name == "default.mixed":
        return fq_mixed(*args, **kwargs)
    return DeferredDevice(name)
