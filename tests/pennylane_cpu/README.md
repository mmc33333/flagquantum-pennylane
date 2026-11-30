# PennyLane integration tests on FlagQuantum CPU

These modules contain selected tests from the PennyLane checkout pinned in
[`PENNYLANE_TEST_SCOPE.md`](../PENNYLANE_TEST_SCOPE.md). Their original
assertions are retained; portable default-qubit circuits run on
`flagquantum.qubit`. The CPU batch is not the entire upstream suite, and the
parameter combinations tried so far are listed in
[`PENNYLANE_CPU_RESULTS.md`](../PENNYLANE_CPU_RESULTS.md).

Run a small stratified probe, the focused batch, or the full CPU projection
with `bash tests/run_fq_cpu.sh`; commands and pinned environment details are
in the results report. Modules in `pennylane_deferred/` are excluded from
ordinary pytest discovery.
