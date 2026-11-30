#!/usr/bin/env bash
# Run from the plugin directory (also usable as "wsl -d Debian -- bash tests/run_fq_cpu.sh").
set -eu
cd "$(dirname "$0")/.."
plugin_root=$PWD
cache=${PLFQ_CACHE:-"$HOME/.cache/plfq-run-01a20e0d"}
python_cmd=${PLFQ_PYTHON:-python}
if [[ -d "$cache/localpl/pennylane" && -x "$cache/env/bin/python" ]]; then
    python_cmd=${PLFQ_PYTHON:-"$cache/env/bin/python"}
    export PYTHONPATH="$plugin_root/src:$plugin_root/../FlagQuantum:$cache/localdeps:$cache/localpl:$cache/auditdeps${PYTHONPATH:+:$PYTHONPATH}"
fi
export JAX_PLATFORMS=cpu JAX_ENABLE_X64=1 CUDA_VISIBLE_DEVICES=""
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTEST_DISABLE_PLUGIN_AUTOLOAD=1
if [[ $# == 0 ]]; then
    set -- tests/pennylane_cpu --fq-per-file=1 --timeout=90 -q -rs
fi
exec "$python_cmd" -m pytest -p pytest_mock -p pytest_rng.plugin -p pytest_timeout -p flaky.flaky_pytest_plugin "$@"
