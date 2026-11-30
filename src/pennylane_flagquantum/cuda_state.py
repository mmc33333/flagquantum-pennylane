"""FlagQuantum state evolution. All physical states and operators live on the requested GPU."""
import flagquantum as fq
from importlib.util import find_spec
import numpy as np
import pennylane as qml
import torch
from flagquantum.simulation.density_matrix import apply_kraus_density
from flagquantum.simulation.statevector.noisy import apply_matrix_batched
from pennylane.allocation import Allocate, Deallocate
from .mixed import mixed_instructions


def program(tape, n):
    """Keep interface-native matrices until the Torch or callback boundary."""
    ops = tape.operations
    has_input = bool(ops and isinstance(ops[0], qml.StatePrep))
    arrays = [ops[0].state_vector(wire_order=range(n)).reshape(-1)] if has_input else []
    layout = []
    for op in ops[int(has_input):]:
        if isinstance(op, (Allocate, Deallocate)) or op.name == "Identity":
            if isinstance(op, Allocate) and op.state != qml.allocation.AllocateState.ZERO:
                raise ValueError("Only zero-state wire allocation is supported.")
            continue
        if isinstance(op, qml.QubitDensityMatrix):
            # The CPU helper validates the fixed preparation and builds its Kraus
            # representation. Only its input is copied; evolution stays on CUDA.
            if isinstance(op.data[0], torch.Tensor):
                if op.data[0].requires_grad:
                    raise ValueError("Differentiating an input density matrix is not supported.")
                op = qml.QubitDensityMatrix(op.data[0].detach().cpu().numpy(), wires=op.wires)
            for inst in mixed_instructions(op):
                mats = inst.matrix if inst.metadata.get("is_channel") else (inst.matrix,)
                layout.append((tuple(inst.wires), len(mats)))
                arrays.extend(mats)
        else:
            if isinstance(op, (qml.ops.op_math.Pow, qml.ops.op_math.Pow2)) and isinstance(
                op.base, (qml.RX, qml.RY, qml.RZ, qml.PhaseShift)
            ):
                # PennyLane defines powers of these rotations by scaling the angle.
                # This path also works for traced angles and integer/negative powers.
                (op,) = op.base.pow(op.z)
            mats = (op.kraus_matrices() if isinstance(op, qml.operation.Channel)
                    else [qml.matrix(op, wire_order=op.wires)])
            layout.append((tuple(op.wires), len(mats)))
            arrays.extend(mats)
    return arrays, tuple(layout), has_input


def evolve(arrays, layout, has_input, n, dtype, device, mixed):
    mats = iter(torch.as_tensor(m, dtype=dtype, device=device) for m in arrays)
    initial = next(mats).reshape(1, -1) if has_input else None
    if mixed:
        if initial is None:
            rho = torch.zeros((1, 2**n, 2**n), device=device, dtype=dtype)
            rho[0, 0, 0] = 1
        else:
            rho = initial.unsqueeze(-1) * initial.conj().unsqueeze(-2)
        for wires, count in layout:
            operators = [next(mats) for _ in range(count)]
            if wires:
                rho = apply_kraus_density(rho, operators, wires, n)
            else:
                rho = rho * sum(k.abs().square().reshape(()) for k in operators)
        return rho.reshape(2**n, 2**n)
    circuit = fq.Circuit(n, device=device, dtype=dtype, inputs=initial)
    # FQ selects optional Triton kernels for complex64. On installations without
    # Triton, use FQ's differentiable Torch contractions on the same CUDA device.
    portable = dtype == torch.complex64 and find_spec("triton") is None
    state = circuit.state().reshape(-1) if portable else None
    phase = 1
    for wires, count in layout:
        if count != 1:
            raise ValueError("Kraus channels require density_matrix mode.")
        matrix = next(mats)
        if wires and portable:
            state = apply(state, matrix, wires, n)
        elif wires:
            circuit.any(*wires, matrix=matrix)
        else:
            phase = phase * matrix.reshape(())
    if not portable:
        state = circuit.state().reshape(-1)
    if state.device != device:
        raise RuntimeError(f"FQ returned a state on {state.device}, requested {device}.")
    return phase * state


def apply(state, matrix, wires, n):
    """Use FQ's local gate contraction, including for adjoint bras and sampling bases."""
    matrix = torch.as_tensor(matrix, device=state.device, dtype=state.dtype)
    if not wires:
        return state * matrix.reshape(())
    return apply_matrix_batched(state.reshape(1, 1, -1), matrix, tuple(wires), n).reshape(-1)


def bridged_state(arrays, layout, has_input, n, dtype, device, mixed, interface):
    """FQ CUDA forward; exact interface-native tangent rule for Autograd/JAX."""
    def forward(args):
        return evolve(args, layout, has_input, n, dtype, device, mixed).detach().cpu().numpy()

    def product(args, xp):
        from .interface_backprop import _matrix_product
        if not mixed:
            return _matrix_product(args, gate_wires=tuple(w for w, _ in layout), n=n,
                                   precision=dtype_name, xp=xp, has_input=has_input)
        it = iter(args)
        psi = (next(it) if has_input else
               xp.concatenate((xp.ones(1, dtype=dtype_name), xp.zeros(2**n-1, dtype=dtype_name))))
        rho = xp.outer(psi, xp.conj(psi))
        for wires, count in layout:
            ops = [qml.math.expand_matrix(next(it), wires, wire_order=range(n))
                   if wires else next(it).reshape(()) * xp.eye(2**n) for _ in range(count)]
            rho = sum(k @ rho @ xp.conj(k.T) for k in ops)
        return rho

    dtype_name = str(dtype).split(".")[-1]
    if interface == "autograd":
        import autograd.numpy as xp
        from autograd import make_vjp
        from autograd.builtins import tuple as agtuple
        from autograd.extend import primitive, defvjp
        fn = primitive(forward)
        defvjp(fn, lambda _ans, args: make_vjp(lambda v: product(v, xp))(args)[0])
        return fn(agtuple(xp.array(a, dtype=dtype_name) for a in arrays))
    import jax
    import jax.numpy as xp
    shape = (2**n, 2**n) if mixed else (2**n,)
    cast = jax.dtypes.canonicalize_dtype(dtype_name)
    real_dtype = xp.empty((), dtype=cast).real.dtype

    def host_parts(args):
        state = np.ascontiguousarray(forward(args), dtype=cast)
        return state.view(real_dtype).reshape(*shape, 2)

    @jax.custom_jvp
    def fn(args):
        # As in the CPU bridge, keep the FFI callback out of the root of the
        # compiled function on JAX 0.7.1's CPU backend.
        parts = jax.pure_callback(host_parts, jax.ShapeDtypeStruct((*shape, 2), real_dtype),
                                  args, vmap_method="sequential")
        return jax.lax.complex(parts[..., 0], parts[..., 1])
    @fn.defjvp
    def rule(primals, tangents):
        return fn(*primals), jax.jvp(lambda a: product(a, xp), primals, tangents)[1]
    return fn(tuple(xp.asarray(a, dtype=cast) for a in arrays))
