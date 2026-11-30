"""Select an implementation at device construction, before processing any tapes."""


def create_device(*args, **kwargs):
    target = str(kwargs.get("compute_device", "cpu"))
    if target == "cuda" or target.startswith("cuda:"):
        from .cuda import CUDADevice as implementation
    else:
        from .device import FlagQuantumDevice as implementation
    return implementation(*args, **kwargs)
