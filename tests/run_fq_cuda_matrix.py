"""Run historical CPU IDs on the CUDA plugin, without selecting prior GPU suites."""
import argparse
from collections import Counter
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("baseline", type=Path)
parser.add_argument("output", type=Path)
parser.add_argument("--size", type=int, default=650)
args = parser.parse_args()
out = args.output.resolve()
out.mkdir(exist_ok=True, parents=True)
baseline = {r["node"]: r["verdict"] for line in args.baseline.read_text(encoding="utf-8").splitlines()
            if (r := json.loads(line))}
assert all(n.startswith("tests/pennylane_cpu/") for n in baseline)
env = dict(os.environ, PYTEST_DISABLE_PLUGIN_AUTOLOAD="1", JAX_PLATFORMS="cpu", JAX_ENABLE_X64="1",
           PYTHONUTF8="1", OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1",
           MPLBACKEND="Agg")
records = {}
def ingest(path):
    if path.exists():
        for ln in path.read_text(encoding="utf-8").splitlines():
            r = json.loads(ln)
            n = r["node"]
            if n in baseline:
                if r["status"] == "failed" and r["phase"] != "call":
                    verdict = "error"
                elif r["xfail"] is not None:
                    verdict = "xpassed" if r["status"] == "passed" else "xfailed"
                else:
                    verdict = r["status"]
                records[n] = dict(r, gpu=verdict, cpu=baseline[n], batch=path.stem)
for old in sorted(out.glob("run-*.jsonl")):
    ingest(old)
groups, group = [], []
for node in baseline:
    if node in records:
        continue
    if group and len(group) >= args.size and group[-1].split("::")[0] != node.split("::")[0]:
        groups.append(group)
        group = []
    group.append(node)
if group:
    groups.append(group)
i = max((int(p.stem.split("-")[1]) for p in out.glob("run-*.ids")), default=-1) + 1
def run(nodes, depth=0):
    global i
    name = f"run-{i:04}"
    i += 1
    ids, audit, log = (out / (name + ext) for ext in (".ids", ".jsonl", ".log"))
    ids.write_text("\n".join(nodes) + "\n", encoding="utf-8")
    modules = sorted({n.split("::")[0] for n in nodes})
    cmd = [sys.executable, "-m", "pytest", "-p", "pytest_mock", "-p", "pytest_rng.plugin",
           "-p", "pytest_timeout", "-p", "flaky.flaky_pytest_plugin", *modules, "--fq-cuda-matrix",
           f"--fq-id-list={ids}", "-m", "not gpu", "-q", "--tb=short", "--disable-warnings",
           "--timeout=600", "-o", "faulthandler_timeout=0"]
    print(name, len(nodes), modules[0], flush=True)
    with log.open("w", encoding="utf-8") as f:
        code = subprocess.run(cmd, cwd=ROOT, env={**env, "FQ_AUDIT_LOG": str(audit)},
                              stdout=f, stderr=subprocess.STDOUT).returncode
    ingest(audit)
    missing = [n for n in nodes if n not in records]
    print(name, "exit", code, "missing", len(missing), "total", len(records), flush=True)
    if missing and code not in (0, 1, 5) and depth < 8:
        # Isolate a collection error or interpreter abort without repeating completed IDs.
        if len(missing) == len(nodes) == 1:
            return
        mid = max(1, len(missing) // 2)
        run(missing[:mid], depth+1)
        if missing[mid:]:
            run(missing[mid:], depth+1)
for g in groups:
    run(g)
with (out / "gpu-ledger.jsonl").open("w", encoding="utf-8") as f:
    for n in baseline:
        r = records.get(n, dict(node=n, cpu=baseline[n], gpu="unrun"))
        print(json.dumps(r), file=f)
print("verdicts", Counter(r["gpu"] for r in records.values()), "missing", len(baseline)-len(records), flush=True)
sys.exit(int(len(records) != len(baseline) or any(r["gpu"] in ("failed", "error") for r in records.values())))
