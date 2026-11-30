"""Differentiate a CPU FlagQuantum statevector from Autograd or JAX."""

from functools import partial

import flagquantum as fq
import numpy as np
import pennylane as qp
import torch


def _fq_state(matrices, *, gate_wires, n, precision, has_input=False):
    """Only concrete values cross into the PyTorch simulator."""
    dtype = getattr(torch, precision)
    inputs = None
    if has_input:
        inputs = torch.tensor(np.asarray(matrices[0]), dtype=dtype).reshape(1, -1)
        matrices = matrices[1:]
    circuit = fq.Circuit(n, device="cpu", dtype=dtype, inputs=inputs)
    for wires, matrix in zip(gate_wires, matrices, strict=True):
        circuit.any(*wires, matrix=torch.tensor(np.asarray(matrix), dtype=dtype))
    return circuit.state().detach().numpy().reshape(-1)


def _matrix_product(matrices, *, gate_wires, n, precision, xp, has_input=False):
    """Differentiable product underlying the FQ forward: A_last ... A_first |0>.

    Keep each gate local to its wires. The interface differentiates these
    contractions only when a derivative is requested (also for higher orders).
    """
    if has_input:
        state, matrices = matrices[0], matrices[1:]
    else:
        state = xp.concatenate((xp.ones(1, dtype=precision), xp.zeros(2**n - 1, dtype=precision)))
    for wires, matrix in zip(gate_wires, matrices, strict=True):
        axes = wires + tuple(i for i in range(n) if i not in wires)
        inverse = tuple(axes.index(i) for i in range(n))
        blocks = xp.transpose(xp.reshape(state, (2,) * n), axes)
        blocks = xp.dot(matrix, xp.reshape(blocks, (2 ** len(wires), -1)))
        state = xp.transpose(xp.reshape(blocks, (2,) * n), inverse)
    return xp.reshape(state, (-1,))


def interface_state(tape, n, precision, interface):
    gate_wires, matrices = [], []
    phase = 1
    operations = tape.operations
    has_input = bool(operations and isinstance(operations[0], qp.StatePrep))
    if has_input:
        matrices.append(qp.math.reshape(operations[0].state_vector(wire_order=range(n)), (-1,)))
        operations = operations[1:]
    for op in operations:
        if isinstance(op, qp.GlobalPhase):
            phase = phase * qp.math.exp(-1j * op.data[0])
        elif not op.wires and op.has_matrix:
            phase = phase * qp.math.reshape(qp.matrix(op), ())
        elif op.name != "Identity":
            gate_wires.append(tuple(op.wires))
            matrices.append(qp.matrix(op, wire_order=op.wires))

    layout = dict(gate_wires=tuple(gate_wires), n=n, precision=precision, has_input=has_input)
    forward = partial(_fq_state, **layout)
    if interface == "autograd":
        import autograd.numpy as anp
        from autograd import make_vjp
        from autograd.builtins import tuple as differentiable_tuple
        from autograd.extend import defvjp, primitive

        @primitive
        def evolve(gates):
            return forward(gates)

        product = partial(_matrix_product, **layout, xp=anp)
        defvjp(evolve, lambda _state, gates: make_vjp(product)(gates)[0])
        gates = differentiable_tuple(anp.array(m, dtype=precision) for m in matrices)
    else:
        import jax
        import jax.numpy as jnp

        dtype = jax.dtypes.canonicalize_dtype(precision)
        real_dtype = jnp.empty((), dtype=dtype).real.dtype
        shape = jax.ShapeDtypeStruct((2**n, 2), real_dtype)

        def host_state(gates):
            state = np.ascontiguousarray(forward(gates), dtype=dtype)
            return state.view(real_dtype).reshape(-1, 2)

        @jax.custom_jvp
        def evolve(gates):
            # Keep the host callback out of the root of the compiled circuit:
            # JAX 0.7.1's CPU dot emitter misreads a root FFI backend_config.
            parts = jax.pure_callback(host_state, shape, gates, vmap_method="sequential")
            return jax.lax.complex(parts[:, 0], parts[:, 1])

        @evolve.defjvp
        def jvp(primals, tangents):
            product = partial(_matrix_product, **layout, xp=jnp)
            return evolve(*primals), jax.jvp(product, primals, tangents)[1]

        gates = tuple(jnp.asarray(m, dtype=dtype) for m in matrices)

    return (phase * evolve(gates)).reshape((2,) * n)
