# Copyright 2026 Xanadu Quantum Technologies Inc.

# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at

#     http://www.apache.org/licenses/LICENSE-2.0

# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Reference and regression tests for the qudit IQP expectation estimator."""


import itertools


import numpy as np
import pytest


import pennylane as qp
from pennylane.labs.tcdq.qudit_expval_functions import (
    _BYTES_PER_GB,
    QuditCircuitConfig,
    _dims_to_numpy,
    _parse_qudit_gate_dict,
    _qudit_phase_block_size,
    _qudit_phase_bytes_per_gate,
    build_qudit_expval_func,
)


jax = pytest.importorskip("jax")
jnp = pytest.importorskip("jax.numpy")


NUM_SAMPLES = 10000


def _dense_generators(gates, n_qudits):
    """Expand the sparse ``gates`` dict into dense generator rows plus a parameter map.

    Test-only reference: deliberately does not reuse the estimator's gate parser.
    Powers are summed per qudit and not reduced mod ``d``; the reference's cosines are
    periodic in the power, so reduction and dropped identity gates make no difference.
    """
    rows, param_map = [], []
    for param_idx in sorted(gates):
        for gate in gates[param_idx]:
            row = np.zeros(n_qudits, dtype=int)
            for qudit, power in gate.items():
                row[qudit] += power
            rows.append(row)
            param_map.append(param_idx)
    return np.array(rows, dtype=int).reshape(-1, n_qudits), np.array(param_map, dtype=int)


def _build_qudit_expval_func_exact(config):
    """Build a brute-force reference evaluator by summing over all basis states."""
    dims = _dims_to_numpy(config.dims, config.n_qudits)  # (n_qudits,)
    dims_f = jnp.asarray(dims, dtype=jnp.float32)  # (n_qudits,)
    generators, param_map = _dense_generators(config.gates, config.n_qudits)
    generators, param_map = jnp.array(generators), jnp.array(param_map)

    all_states = jnp.array(
        list(itertools.product(*(range(int(d_j)) for d_j in dims))),
        dtype=jnp.int32,
    )  # (prod(dims), n_qudits)

    l_vecs = jnp.array(config.observables[0], dtype=jnp.int32)
    m_vecs = jnp.array(config.observables[1], dtype=jnp.int32)

    d_n = int(np.prod(dims))
    n_obs = l_vecs.shape[0]
    d_col = dims_f[jnp.newaxis, :, jnp.newaxis]

    g_f = generators.astype(jnp.float32)
    s_f = all_states.astype(jnp.float32)
    outer = g_f[:, :, jnp.newaxis] * s_f.T[jnp.newaxis, :, :]
    per_qudit_vals = jnp.sqrt(2.0) * jnp.cos(2 * jnp.pi * outer / d_col + jnp.pi / 4)
    val_k = jnp.prod(per_qudit_vals, axis=1)  # (n_gates, prod(dims))

    def qudit_expval(gates_params):
        expanded_params = jnp.asarray(gates_params)[param_map]

        def single_obs(l, m):
            k_shifted = (all_states - l[jnp.newaxis, :]) % dims[jnp.newaxis, :]
            ks_f = k_shifted.astype(jnp.float32)
            m_f = m.astype(jnp.float32)
            l_f = l.astype(jnp.float32)
            obs_phase_scalar = jnp.exp(1j * jnp.pi * jnp.sum(m_f * l_f / dims_f))
            obs_state_phase = jnp.exp(1j * 2 * jnp.pi * (ks_f @ (m_f / dims_f)))
            obs_phase = obs_phase_scalar * obs_state_phase
            outer_shifted = g_f[:, :, jnp.newaxis] * ks_f.T[jnp.newaxis, :, :]
            val_k_shifted = jnp.prod(
                jnp.sqrt(2.0) * jnp.cos(2 * jnp.pi * outer_shifted / d_col + jnp.pi / 4),
                axis=1,
            )
            gate_phase_sum = jnp.sum(
                expanded_params[:, jnp.newaxis] * (val_k - val_k_shifted), axis=0
            )
            gate_phase = jnp.exp(1j * gate_phase_sum)
            return jnp.sum(obs_phase * gate_phase) / d_n

        expvals = jax.vmap(single_obs)(l_vecs, m_vecs)
        return expvals, jnp.zeros(n_obs), jnp.zeros(n_obs)

    return qudit_expval


def _pennylane_qubit_expval(generators_list, thetas_list, l_vec, m_vec):
    """Use ``default.qubit`` as a ``d=2`` reference implementation."""
    n = len(l_vec)

    def pauli_map(l, m, n):
        if (l, m) == (0, 1):
            return qp.X(n)

        if (l, m) == (1, 0):
            return qp.Z(n)

        if (l, m) == (1, 1):
            return qp.Y(n)

        return qp.I(n)

    obs_list = []
    for j in range(n):
        l, m = int(l_vec[j]), int(m_vec[j])
        obs_list.append(pauli_map(l, m, j))

    obs = qp.prod(*obs_list) if len(obs_list) > 1 else obs_list[0]
    dev = qp.device("flagquantum.qubit", wires=n)

    @qp.qnode(dev)
    def circuit():
        for i in range(n):
            qp.Hadamard(i)

        for theta, gen in zip(thetas_list, generators_list):
            active = [i for i, g in enumerate(gen) if g == 1]
            if active:
                qp.MultiRZ(2 * -theta, wires=active)

        for i in range(n):
            qp.Hadamard(i)

        return qp.expval(obs)

    return float(circuit())


def _dense_rows_to_sparse(generators_array):
    """Convert dense generator rows into the sparse ``{qudit: power}`` gate format."""
    return {
        i: [{j: int(p) for j, p in enumerate(gen) if int(p) != 0}]
        for i, gen in enumerate(generators_array)
    }


def _sparse_gates_to_rows(gates, n_qudits):
    """Expand a list of sparse ``{qudit: power}`` gates into dense generator rows."""
    rows = np.zeros((len(gates), n_qudits), dtype=int)
    for i, gate in enumerate(gates):
        for qudit, power in gate.items():
            rows[i, qudit] = power
    return rows


def _make_config_one_param_per_gate(
    d, n, generators_array, thetas, l_vecs, m_vecs, n_samples=NUM_SAMPLES, key=None
):
    """Build a QuditCircuitConfig with one unique parameter per gate."""
    if key is None:
        key = jax.random.PRNGKey(0)
    gates = _dense_rows_to_sparse(generators_array)
    return QuditCircuitConfig(
        dims=d,
        n_qudits=n,
        gates=gates,
        observables=(np.array(l_vecs), np.array(m_vecs)),
        n_samples=n_samples,
        key=key,
    ), np.array(thetas)


class TestQuditExpvalVsPennyLane:
    """For d=2 the qudit framework must match the qubit PennyLane simulation."""


    @pytest.mark.parametrize(
        "n, generators, thetas, l_vecs, m_vecs",
        [
            # Single qubit, X observable
            (1, [{0: 1}], [0.37], [[1]], [[0]]),
            # Single qubit, Z observable
            (1, [{0: 1}], [0.7], [[0]], [[1]]),
            # Single qubit, Y observable (D(1,1) = Y)
            (1, [{0: 1}], [0.5], [[1]], [[1]]),
            # Single qubit, identity observable
            (1, [{0: 1}], [0.9], [[0]], [[0]]),
            # Two qubits, X0 X1
            (2, [{0: 1}, {0: 1, 1: 1}], [0.5, 0.2], [[1, 1]], [[0, 0]]),
            # Two qubits, X0 Z1
            (2, [{0: 1}, {1: 1}], [0.3, 0.6], [[1, 0]], [[0, 1]]),
            # Two qubits, Y0 Y1 (sign = +1 since (-1)^2 = +1)
            (2, [{0: 1, 1: 1}], [0.4], [[1, 1]], [[1, 1]]),
            # Two qubits, Z0 Z1; two-body gate
            (2, [{0: 1, 1: 1}], [0.2], [[0, 0]], [[1, 1]]),
            # Three qubits, batch of observables
            (
                3,
                [{0: 1}, {1: 1}, {2: 1}],
                [0.1, 0.2, 0.3],
                [[1, 0, 0], [0, 1, 0], [1, 1, 0]],
                [[0, 0, 0], [0, 0, 0], [0, 0, 0]],
            ),
        ],
    )
    def test_matches_pennylane(self, n, generators, thetas, l_vecs, m_vecs):
        """Qudit expectation values must match exact PennyLane simulation for d=2."""
        generators_arr = _sparse_gates_to_rows(generators, n)
        thetas_arr = np.array(thetas)
        l_arr = np.array(l_vecs)
        m_arr = np.array(m_vecs)

        config, params = _make_config_one_param_per_gate(
            2, n, generators_arr, thetas_arr, l_arr, m_arr
        )
        expval_fn = _build_qudit_expval_func_exact(config)
        our_vals, *_ = expval_fn(jnp.array(params))

        for i, (l, m) in enumerate(zip(l_arr, m_arr)):
            pl_val = _pennylane_qubit_expval(generators_arr.tolist(), thetas_arr.tolist(), l, m)
            assert np.isclose(our_vals[i], pl_val, atol=1e-6), (
                f"Observable {i} (l={l}, m={m}): got {our_vals[i]:.8f}, "
                f"PennyLane gives {pl_val:.8f}"
            )


@pytest.mark.parametrize(
    "n, thetas, generators, l, m",
    [
        # Single qubit, Z observable
        (1, [0.7], [{0: 1}], [0], [1]),
        # Single qubit, X observable
        (1, [0.37], [{0: 1}], [1], [0]),
        # Two qubits, two gates, X0 Z1
        (2, [0.3, 0.6], [{0: 1}, {1: 1}], [1, 0], [0, 1]),
        # Two qubits, entangling gate, Y0 Y1
        (2, [0.4], [{0: 1, 1: 1}], [1, 1], [1, 1]),
        # Three qubits, three gates, Z0 I1 X2
        (3, [0.1, 0.2, 0.3], [{0: 1}, {1: 1}, {2: 1}], [0, 0, 1], [1, 0, 0]),
    ],
)
def test_qudit_expval_exact_matches_pennylane(n, thetas, generators, l, m):
    """Test _build_qudit_expval_func_exact against PennyLane for d=2."""
    generators = _sparse_gates_to_rows(generators, n)
    thetas = np.array(thetas)
    l_vecs = np.array([l])
    m_vecs = np.array([m])

    config, gate_params = _make_config_one_param_per_gate(2, n, generators, thetas, l_vecs, m_vecs)
    expval_fn = _build_qudit_expval_func_exact(config)
    our_vals, *_ = expval_fn(jnp.array(gate_params))

    pl_val = _pennylane_qubit_expval(generators.tolist(), thetas.tolist(), l, m)

    assert np.isclose(
        our_vals[0], pl_val, atol=1e-5
    ), f"Mismatch: _build_qudit_expval_func_exact={our_vals[0]}, PennyLane={pl_val}"
