"""Scope FQ execution checks and upstream fixtures to the ported tests."""
from functools import wraps
from pathlib import Path
import json
import os
from importlib.util import find_spec
import sys

import pytest
import pennylane as qp
from pennylane_flagquantum.device import FlagQuantumDevice
from pennylane_cpu.backend import DeferredDevice

sys.path.insert(0, str(Path(__file__).parent / "support"))
from pennylane_cpu.support.fixtures import *  # noqa: F403
from pennylane_cpu.support import fixtures


def pytest_configure(config):
    if config.getoption("--fq-cuda-matrix"):
        # Some tests construct devices at import time, before any fixture runs.
        import torch
        if not torch.cuda.is_available():
            raise pytest.UsageError("--fq-cuda-matrix requires a working CUDA runtime")
        original = qp.device
        @wraps(original)
        def matrix_device(name, *args, **kwargs):
            if name == "flagquantum.qubit":
                kwargs.setdefault("compute_device", "cuda")
            return original(name, *args, **kwargs)
        qp.device = matrix_device
        config.add_cleanup(lambda: setattr(qp, "device", original))
    for mark in fixtures.CUSTOM_MARKERS | {"system", "integration", "unit", "core", "slow", "gpu", "logging", "xfail_if_capture", "local_salt", "pl2do"}:
        config.addinivalue_line("markers", f"{mark}: upstream PennyLane test marker")


def pytest_addoption(parser):
    parser.addoption("--fq-cuda-matrix", action="store_true", default=False,
                     help="Run the ported CPU matrix against FlagQuantum CUDA.")
    parser.addoption("--fq-id-list", help="Restrict the ported matrix to these exact pytest IDs.")
    parser.addoption("--fq-per-file", type=int, default=0,
                     help="Run up to N distinct CPU test functions per module (0: all parameters).")


def pytest_collection_modifyitems(items, config):
    local = [i for i in items if Path(__file__).parent in i.path.parents]
    fixtures.pytest_collection_modifyitems(local, config)
    if path := config.getoption("--fq-id-list"):
        wanted = set(Path(path).read_text(encoding="utf-8").splitlines())
        # A matrix output directory may reserve part of its IDs for a second
        # worker. The worker has its own directory and its own positive ID list.
        reserved = Path(path).parent / "reserved-for-other-worker.ids"
        if config.getoption("--fq-cuda-matrix") and reserved.exists():
            wanted.difference_update(reserved.read_text(encoding="utf-8").splitlines())
        remove = {i for i in local if i.nodeid not in wanted}
        config.hook.pytest_deselected(items=[i for i in local if i in remove])
        items[:] = [i for i in items if i not in remove]
        local = [i for i in local if i not in remove]
    for item in local:
        deps = {"transforms/zx/": "pyzx", "test_qsvt_optax.py": "optax"}
        for fragment, dependency in deps.items():
            if fragment in item.path.as_posix() and find_spec(dependency) is None:
                item.add_marker(pytest.mark.skip(reason=f"optional dependency unavailable: {dependency}"))
        for value in getattr(getattr(item, "callspec", None), "params", {}).values():
            if isinstance(value, DeferredDevice) or (isinstance(value, str) and value.startswith(("lightning.", "reference.", "default.gaussian", "default.qutrit", "param_shift."))):
                item.add_marker(pytest.mark.skip(reason="requires another simulator"))
    limit = config.getoption("--fq-per-file")
    if limit:
        from collections import defaultdict
        groups = defaultdict(list)
        for item in local:
            groups[item.path].append(item)
        keep = set()
        for group in groups.values():
            functions = {}
            for it in group:
                if it.originalname not in functions and not any(it.get_closest_marker(k) for k in ("skip", "xfail","slow")):
                    functions[it.originalname] = it
            def priority(it):
                label = it.originalname.lower()
                return (any(x in label for x in ("error","raise","invalid","exception","warn","draw","shape","transform_program","jax","jit","seed","gradient","jacob","slow","unsupported")),
                        not any(x in label for x in ("correct","integration","state","expectation","execution","example","simple")))
            pool = functions.values() if functions else group[:1]
            keep.update(sorted(pool, key=priority)[:limit])
        remove = set(local) - keep
        config.hook.pytest_deselected(items=[it for it in items if it in remove])
        items[:] = [it for it in items if it not in remove]


@pytest.fixture(autouse=True)
def _fq_execution(request, monkeypatch):
    counts = {"entries": 0, "returns": 0}
    cuda = request.config.getoption("--fq-cuda-matrix")
    if cuda:
        from pennylane_flagquantum.cuda import CUDADevice
    request.node._fq_counts = counts
    def track(fn):
        @wraps(fn)
        def wrapped(self, *args, **kwargs):
            if cuda:
                assert isinstance(self, CUDADevice) and self.target.type == "cuda", (
                    "CUDA matrix unexpectedly reached a non-CUDA FQ device"
                )
            elif self.compute_device != "cpu":
                pytest.skip("requires non-CPU compute")
            counts["entries"] += 1
            result = fn(self, *args, **kwargs)
            counts["returns"] += 1
            return result
        return wrapped
    methods = ("execute", "compute_derivatives", "execute_and_compute_derivatives",
               "compute_jvp", "compute_vjp", "execute_and_compute_jvp", "execute_and_compute_vjp")
    for method in methods:
        monkeypatch.setattr(FlagQuantumDevice, method, track(getattr(FlagQuantumDevice, method)))
    # A transform or helper may request a reference simulator internally.
    from pennylane.devices.device_api import Device
    def blocked(*args, **kwargs):
        pytest.skip("requires execution on a different simulator")
    def descendants(cls):
        for sub in cls.__subclasses__():
            yield sub
            yield from descendants(sub)
    for cls in set(descendants(Device)):
        if issubclass(cls, FlagQuantumDevice):
            continue
        for method in (*methods, "eval_jaxpr"):
            if method in cls.__dict__:
                monkeypatch.setattr(cls, method, blocked)
    yield


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_call(item):
    audit_path = os.environ.get("FQ_AUDIT_LOG")
    if audit_path and item.config.getoption("--fq-cuda-matrix"):
        # A native abort or the Windows timeout handler can terminate pytest
        # before it produces a call report. Preserve the active parameter ID.
        with Path(audit_path).with_suffix(".started").open("a", encoding="utf8") as output:
            print(item.nodeid, file=output)
    outcome = yield
    if outcome.excinfo is None and not getattr(item, "_fq_counts", {}).get("returns"):
        outcome.force_exception(pytest.skip.Exception("no completed FQ device execution"))


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_makereport(item, call):
    report = (yield).get_result()
    if not os.environ.get("FQ_AUDIT_LOG") or (report.when != "call" and report.passed):
        return
    msg = getattr(getattr(report.longrepr, "reprcrash", None), "message", None)
    if msg is None and report.longrepr:
        msg = str(report.longrepr).splitlines()[-1]
    info = dict(node=item.nodeid, phase=report.when, status=report.outcome,
                xfail=getattr(report,"wasxfail",None), reason=msg,
                **getattr(item,"_fq_counts",{}))
    with open(os.environ["FQ_AUDIT_LOG"], "a", encoding="utf8") as output:
        output.write(json.dumps(info)+"\n")
