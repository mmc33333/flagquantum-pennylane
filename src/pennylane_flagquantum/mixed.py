"""Lower PennyLane mixed-state operations to FlagQuantum instructions."""

import flagquantum as fq
import numpy as np
import pennylane as qp


def is_mixed_operation(op):
    return isinstance(op, (qp.operation.Channel, qp.QubitDensityMatrix))


def differentiable_channel_state(tape, wires, precision, interface):
    """Evolve unitary gates and Kraus channels on the FQ CPU density backend."""
    import torch
    from flagquantum.simulation.density_matrix import apply_kraus_density

    layout = [tuple(op.wires) for op in tape.operations]
    matrices = [op.kraus_matrices() if isinstance(op, qp.operation.Channel)
                else [qp.matrix(op, wire_order=op.wires)] for op in tape.operations]
    n = len(wires)
    dim = 2**n

    def torch_evolve(gates):
        dtype = getattr(torch, precision)
        rho = torch.zeros((1, dim, dim), dtype=dtype)
        rho[0, 0, 0] = 1
        for group, targets in zip(gates, layout, strict=True):
            operators = [torch.as_tensor(k, dtype=dtype) for k in group]
            rho = apply_kraus_density(rho, operators, targets, n)
        return rho.reshape((2,) * (2 * n))

    if interface != "autograd":
        state = torch_evolve(matrices)
        return state if interface == "torch" else state.detach().numpy()

    import autograd.numpy as anp
    from autograd import make_vjp
    from autograd.builtins import tuple as ag_tuple
    from autograd.extend import defvjp, primitive

    @primitive
    def evolve(gates):
        return torch_evolve(gates).detach().numpy()

    def kraus_product(gates):
        rho = anp.diag(anp.concatenate((anp.ones(1), anp.zeros(dim - 1))))
        for group, targets in zip(gates, layout, strict=True):
            expanded = [qp.math.expand_matrix(k, targets, wire_order=wires) for k in group]
            rho = sum(k @ rho @ anp.conj(k.T) for k in expanded)
        return anp.reshape(rho, (2,) * (2 * n))

    defvjp(evolve, lambda _rho, gates: make_vjp(kraus_product)(gates)[0])
    return evolve(ag_tuple(ag_tuple(anp.array(k, dtype=precision) for k in group)
                           for group in matrices))


def _channel(name, wires, kraus):
    matrices = tuple(np.asarray(k).tolist() for k in kraus)
    return fq.Instruction(name, tuple(wires), matrix=matrices, metadata={"is_channel": True})


def mixed_instructions(op):
    if isinstance(op, qp.operation.Channel):
        return (_channel("pennylane_" + op.name, op.wires, op.kraus_matrices()),)

    wires = tuple(op.wires)
    dim = 2 ** len(wires)
    rho = np.asarray(op.data[0])
    if not wires or rho.shape != (dim, dim):
        raise ValueError(f"QubitDensityMatrix on {len(wires)} wires requires shape {(dim, dim)}.")
    # Allow round-off at the input precision, including complex64 input on a complex128 device.
    atol = 1e-6 if rho.dtype in (np.float32, np.complex64) else 1e-10
    rho = np.asarray(rho, dtype=np.complex128)
    if not np.isfinite(rho).all() or not np.allclose(rho, rho.conj().T, atol=atol, rtol=0):
        raise ValueError("QubitDensityMatrix must be finite and Hermitian.")
    if not np.isclose(np.trace(rho), 1, atol=atol, rtol=0):
        raise ValueError("QubitDensityMatrix must have trace one.")
    values, basis = np.linalg.eigh((rho + rho.conj().T) / 2)
    if values[0] < -atol:
        raise ValueError("QubitDensityMatrix must be positive semidefinite.")
    values = values.clip(min=0)

    # Reset only the replaced subsystem, preserving the marginal on all other wires.
    zero, one = np.eye(2)
    p0, p1 = np.outer(zero, zero), np.outer(one, one)
    reset = (p0, np.outer(zero, one))
    # A Householder reflection takes |0> to -sqrt(values). Dephasing each wire
    # leaves diag(values), which the eigenbasis rotation turns into rho. This
    # uses O(dim**2) storage instead of materializing dim**2 dense Kraus operators.
    v = np.sqrt(values / values.sum())
    v[0] += 1
    reflection = np.eye(dim) - (2 / np.dot(v, v)) * np.outer(v, v)
    return (
        *(_channel("pl_reset_zero", (w,), reset) for w in wires),
        fq.Instruction("any", wires, matrix=reflection.tolist()),
        *(_channel("pl_dephase", (w,), (p0, p1)) for w in wires),
        fq.Instruction("any", wires, matrix=basis.tolist()),
    )
