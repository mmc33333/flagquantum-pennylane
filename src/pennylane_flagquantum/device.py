from dataclasses import dataclass, replace
from functools import partial

import flagquantum as fq
import numpy as np
import pennylane as qp
import torch
from flagquantum.ecosystem.pennylane import from_pennylane
from pennylane.devices import Device
from pennylane.devices.modifiers import simulator_tracking, single_tape_support
from pennylane.devices.preprocess import decompose, device_resolve_dynamic_wires, validate_device_wires
from pennylane.devices.qubit import adjoint_jacobian, adjoint_jvp, adjoint_vjp, measure
from pennylane.devices.qubit.sampling import measure_with_samples
from pennylane.devices.qubit.simulate import _postselection_postprocess
from pennylane.devices.qubit_mixed import measure as measure_mixed
from pennylane.exceptions import DeviceError, QuantumFunctionError
from pennylane.allocation import Allocate, AllocateState, Deallocate
from pennylane.measurements import (
    ClassicalShadowMP,
    CountsMP,
    DensityMatrixMP,
    ExpectationMP,
    MeasurementTransform,
    MutualInfoMP,
    PurityMP,
    ProbabilityMP,
    SampleMP,
    SampleMeasurement,
    ShadowExpvalMP,
    StateMP,
    StateMeasurement,
    VnEntropyMP,
    VarianceMP,
)
from pennylane.ops.mid_measure import MidMeasure
from pennylane.tape import QuantumScript
from pennylane.wires import Wires

from .interface_backprop import interface_state
from .mixed import differentiable_channel_state, is_mixed_operation, mixed_instructions


# FlagQuantum 的 PennyLane 转换器接受的门名；全局相位由插件在转 IR 时处理。
_NATIVE_GATES = frozenset({
    "Identity", "PauliX", "PauliY", "PauliZ", "Hadamard", "S", "T", "SX",
    "RX", "RY", "RZ", "PhaseShift", "CNOT", "CY", "CZ", "SWAP",
    "CRX", "CRY", "CRZ", "ControlledPhaseShift",
    "IsingXX", "IsingYY", "IsingZZ", "Toffoli", "CSWAP",
})

_MAX_MATRIX_WIRES = 4
# PennyLane 过渡版本里，ctrl、pow、adjoint 各有两套算子类。
_MATRIX_WRAPPERS = tuple(
    cls for name in ("Controlled", "Pow", "Adjoint", "Controlled2", "Pow2", "Adjoint2")
    if (cls := getattr(qp.ops.op_math, name, None)) is not None
)


def _matrix_gate(op):
    base = op
    while isinstance(base, _MATRIX_WRAPPERS):
        base = base.base
    if isinstance(base, qp.QubitUnitary) and len(op.wires) <= 8:
        return True
    if not 0 < len(op.wires) <= _MAX_MATRIX_WIRES:
        return False
    supported = isinstance(base, (qp.QubitUnitary, qp.BlockEncode,
                                  qp.DoubleExcitationPlus, qp.DoubleExcitationMinus,
                                  qp.ops.op_math.Evolution, qp.TwoWireFFT,
                                  qp.RX, qp.RY, qp.RZ, qp.PhaseShift,
                                  qp.PauliX, qp.PauliY, qp.PauliZ, qp.Hadamard,
                                  qp.S, qp.T, qp.SX, qp.CNOT, qp.CY, qp.CZ,
                                  qp.SWAP, qp.CRX, qp.CRY, qp.CRZ,
                                  qp.ControlledPhaseShift, qp.IsingXX, qp.IsingYY,
                                  qp.IsingZZ, qp.Toffoli, qp.CSWAP))
    # ``has_matrix`` may inspect traced parameters and force a Python boolean
    # conversion under JAX JIT. SpecialUnitary is known to have a matrix, so
    # accept it without querying that data-dependent property.
    if isinstance(base, qp.SpecialUnitary):
        return True
    # A custom gate may supply only a matrix, without a named FQ equivalent.
    if not supported and not type(base).__module__.startswith("pennylane."):
        return isinstance(base, qp.operation.Operation) and op.has_matrix
    return supported and op.has_matrix


def _matrix_enabled(mode, backend, device):
    return mode in (None, "statevector", "density_matrix") and (backend, device) == ("pytorch", "cpu")


def _accepts_gate(op, *, allow_matrix=False):
    zero_allocation = isinstance(op, Allocate) and op.state == AllocateState.ZERO
    return (op.name in _NATIVE_GATES or isinstance(op, (qp.GlobalPhase, qp.Snapshot, Deallocate))
            or zero_allocation or is_mixed_operation(op)
            or (allow_matrix and (isinstance(op, qp.Projector) or _matrix_gate(op))))


def _is_mid_measurement(op):
    name = type(op).__name__
    return isinstance(op, MidMeasure) or "MidMeasure" in name or "MidCircuitMeasure" in name


def _stop_before_deferred_operations(op, *, allow_matrix=False):
    return (_is_mid_measurement(op) or op.name.startswith("Conditional")
            or _accepts_gate(op, allow_matrix=allow_matrix))


@qp.transform
def _decompose_subroutines(tape, allow_matrix=False):
    """Expose mid-circuit measurements nested inside PennyLane subroutines."""
    if allow_matrix:
        operations = []
        for op in tape.operations:
            power = getattr(op, "base", None)
            base = getattr(power, "base", None)
            if (not operations and isinstance(op, qp.BasisState) and
                    any(qp.math.is_tracer(param) for param in op.data)):
                op = qp.StatePrep(qp.math.reshape(op.state_vector(), (-1,)), wires=op.wires)
            elif isinstance(op, qp.SpecialUnitary) and op.batch_size is not None:
                op = qp.QubitUnitary(qp.matrix(op), op.wires)
            elif isinstance(op, qp.BlockEncode) and not op.has_matrix and op.has_sparse_matrix and len(op.wires) <= _MAX_MATRIX_WIRES:
                op = qp.QubitUnitary(op.sparse_matrix().toarray(), op.wires)
            elif (type(op) is qp.ops.op_math.Exp and qp.math.ndim(op.coeff) == 1
                  and not qp.math.is_tracer(op.coeff) and not np.any(qp.math.toarray(qp.math.real(op.coeff)))
                  and qp.is_hermitian(op.base) and len(op.wires) <= _MAX_MATRIX_WIRES):
                op = qp.QubitUnitary(qp.math.stack([qp.matrix(qp.exp(op.base, coeff=c)) for c in op.coeff]), op.wires)
            elif (isinstance(op, qp.ControlledQubitUnitary) and len(op.wires) <= _MAX_MATRIX_WIRES
                    and qp.math.ndim(op.data[0]) == 3):
                op = qp.QubitUnitary(qp.matrix(op, wire_order=op.wires), op.wires)
            elif (isinstance(op, qp.ops.op_math.Controlled) and isinstance(power, qp.ops.op_math.Pow)
                    and isinstance(base, qp.Qubitization) and isinstance(power.z, int)
                    and len(op.wires) <= 6):
                # Iterative QPE applies U^(2^k). Power the small matrix rather than
                # synthesizing exponentially many controlled copies of U.
                matrix = qp.math.linalg.matrix_power(qp.matrix(base, wire_order=base.wires), power.z)
                controlled = qp.ctrl(qp.QubitUnitary(matrix, base.wires), op.control_wires,
                                     control_values=op.control_values)
                op = qp.QubitUnitary(qp.matrix(controlled, wire_order=op.wires), op.wires)
            operations.append(op)
        if any(a is not b for a, b in zip(operations, tape.operations)):
            tape = tape.copy(operations=operations)
    return decompose(tape, stopping_condition=partial(
        _stop_before_deferred_operations, allow_matrix=allow_matrix
    ), skip_initial_state_prep=_keep_initial_state(tape, allow_matrix), name="flagquantum.qubit")


def _keep_initial_state(tape, allow_matrix):
    # Preserve the amplitudes themselves, including their derivatives at zero.
    return bool(allow_matrix and tape.operations and isinstance(tape[0], qp.StatePrep)
                and not tape[0].is_sparse and not any(map(is_mixed_operation, tape.operations)))


@qp.transform
def _decompose_gates(tape, allow_matrix=False):
    return decompose(tape, stopping_condition=partial(_accepts_gate, allow_matrix=allow_matrix),
                     skip_initial_state_prep=_keep_initial_state(tape, allow_matrix),
                     name="flagquantum.qubit")


def _one_or_tuple(values):
    return values[0] if len(values) == 1 else tuple(values)


def _device_rng(seed):
    """Create a NumPy generator from the seed forms accepted by PennyLane."""
    if isinstance(seed, np.random.Generator):
        return seed
    if isinstance(seed, np.random.RandomState):
        seed = int(seed.randint(0, np.iinfo(np.uint32).max))
    if seed is None or isinstance(seed, (int, np.integer)):
        return np.random.default_rng(None if seed is None else int(seed))
    if hasattr(seed, "detach"):
        seed = seed.detach().cpu().numpy()
    try:
        values = np.asarray(seed).reshape(-1)
    except (TypeError, ValueError):
        # JAX's typed PRNG keys intentionally reject direct NumPy conversion.
        try:
            import jax

            values = np.asarray(jax.random.key_data(seed)).reshape(-1)
        except (ImportError, TypeError, ValueError) as exc:
            raise TypeError("seed must be an integer or a supported random key.") from exc
    entropy = [int(value) for value in values]
    return np.random.default_rng(np.random.SeedSequence(entropy))


def _identity_placeholder(wire):
    return qp.Identity(wire)


@dataclass(frozen=True)
class _MeasurementWire:
    """仅供设备保存中途读数，和用户的整数或字符串标签区分开。"""

    index: int


@qp.transform
def _defer_mid_measurements(tape, device_wires, allow_postselect=False):
    if not any(_is_mid_measurement(op) for op in tape.operations):
        return (tape,), _one_or_tuple
    if device_wires is not None and any(w not in device_wires for w in tape.wires):
        raise DeviceError("Circuit contains wires outside the device.")

    # 在添加辅助比特以前确定 probs()、sample()、counts() 的可见线路。
    if any(isinstance(mp, (ProbabilityMP, SampleMP, CountsMP)) and not mp.wires
           and mp.obs is None and mp.mv is None for mp in tape.measurements):
        register = device_wires
        if register is None:
            tape = tape.map_to_standard_wires()
            register = Wires(range(len(tape.wires)))
        (tape,), _ = validate_device_wires(tape, register)

    (deferred,), postprocess = qp.defer_measurements(tape, allow_postselect=allow_postselect)
    if device_wires is not None:
        # 延迟测量会生成整数标签，可能与用户声明但未使用的线路重名。
        # 优先使用空闲线路；其余读数只在本次模拟中扩充寄存器。
        spare = iter(w for w in device_wires if w not in tape.wires)
        extra = (w for w in deferred.wires if w not in tape.wires)
        mapping = {w: next(spare, _MeasurementWire(i)) for i, w in enumerate(extra)}
        if mapping:
            (deferred,), _ = qp.map_wires(deferred, mapping)
    return (deferred,), postprocess


def _execution_wires(tape, device_wires):
    extra = [w for w in tape.wires if w not in device_wires]
    if not all(isinstance(w, _MeasurementWire) for w in extra):
        raise DeviceError("Circuit contains wires outside the device.")
    return device_wires + Wires(extra)


def _adjoint_tape_supported(tape):
    """伴随扫描只对门参数求导，测量必须是固定可观测量的期望值。"""
    return (not tape.shots and bool(tape.measurements)
            and not any(is_mixed_operation(op) for op in tape.operations)
            and all(isinstance(mp, ExpectationMP) and mp.obs is not None and mp.obs.has_matrix
                    for mp in tape.measurements)
            and all(tape.par_info[i]["op_idx"] < len(tape.operations)
                    and not isinstance(tape.par_info[i]["op"], qp.operation.StatePrepBase)
                    for i in tape.trainable_params))


def _adjoint_gate(op):
    return op.num_params == 0 or (op.num_params == 1 and
            (op.has_generator or not any(qp.math.requires_grad(p) for p in op.data)))


def _measure_state(mp, state):
    try:
        return measure(mp, state)
    except NotImplementedError as exc:
        raise DeviceError(f"Measurement {mp} not accepted for analytic simulation on "
                          "flagquantum.qubit.") from exc


def _backprop_results(tape, wires, precision, interface, *, density=False):
    """用 FlagQuantum 演化状态，并保留所选接口的梯度。"""
    # A parameterless QNode may close over JAX arrays under jit.
    if interface in ("numpy", None) and qp.math.get_interface(
        *tape.get_parameters(trainable_only=False)
    ) == "jax":
        interface = "jax"
    if tape.shots:
        raise DeviceError("backprop requires shots=None; use parameter-shift with finite shots.")
    if not all(isinstance(mp, StateMeasurement) for mp in tape.measurements):
        raise DeviceError("backprop requires analytic state measurements.")
    if interface in ("autograd", "jax"):
        state = interface_state(tape, len(wires), precision, interface)
    else:
        state = _torch_state(tape, wires, precision)
    if any(isinstance(op, qp.Projector) for op in tape.operations):
        state = state / qp.math.norm(qp.math.reshape(state, (-1,)))
    if interface in (None, "numpy") and isinstance(state, torch.Tensor):
        state = state.detach().numpy()
    if density:
        flat_state = qp.math.reshape(state, (-1,))
        rho = qp.math.reshape(
            qp.math.outer(flat_state, qp.math.conj(flat_state)), (2,) * (2 * len(wires))
        )
        return _one_or_tuple([qp.math.reshape(rho, (flat_state.shape[0], -1))
                              if type(mp) is StateMP else measure_mixed(mp, rho)
                              for mp in tape.measurements])
    return _one_or_tuple([_measure_state(mp, state) for mp in tape.measurements])


def _torch_state(tape, wires, precision):
    dtype = getattr(torch, precision)
    operations = tape.operations
    inputs = None
    if operations and isinstance(operations[0], qp.StatePrep):
        inputs = torch.as_tensor(operations[0].state_vector(wire_order=wires), dtype=dtype).reshape(1, -1)
        operations = operations[1:]
    circuit = fq.Circuit(len(wires), device="cpu", dtype=dtype, inputs=inputs)
    phase = 1
    for op in operations:
        if isinstance(op, qp.GlobalPhase):
            phase = phase * torch.exp(-1j * torch.as_tensor(op.data[0], dtype=dtype))
        elif not op.wires and op.has_matrix:
            phase = phase * torch.as_tensor(qp.matrix(op), dtype=dtype).reshape(())
        elif op.name != "Identity":
            matrix = torch.as_tensor(qp.matrix(op, wire_order=op.wires), dtype=dtype)
            circuit.any(*op.wires, matrix=matrix)
    return (phase * circuit.state()).reshape((2,) * len(wires))


def _gate_ir(operations, wires, options):
    """转换门，并保留只参与测量或完全空闲的比特。此处 wires 已是整数编号。"""
    allow_matrix = _matrix_enabled(options.mode, options.backend, options.device)
    if any(not _accepts_gate(op, allow_matrix=allow_matrix) for op in operations):
        # 采样的基变换门是在设备预处理之后生成的。
        (tape,), _ = _decompose_gates(QuantumScript(operations), allow_matrix=allow_matrix)
        operations = tape.operations
    gates = []
    replacements = {}
    for op in operations:
        if isinstance(op, (Allocate, Deallocate)):
            # Static simulation starts every newly introduced wire in |0>.
            # Dynamic-wire labels are unique, so deallocation only ends the
            # lifetime of an otherwise unobserved subsystem.
            if isinstance(op, Allocate) and op.state != AllocateState.ZERO:
                raise DeviceError("Only zero-state dynamic wire allocation is supported.")
        elif isinstance(op, qp.GlobalPhase):
            # 两个对角门的乘积为 exp(-i * phi) I；直接丢弃会改变 state() 的结果。
            phi = op.data[0]
            gates.extend((qp.RZ(2 * phi, wires[0]), qp.PhaseShift(-2 * phi, wires[0])))
        elif is_mixed_operation(op):
            replacements[len(gates)] = mixed_instructions(op)
            gates.append(qp.Identity(op.wires[0]))
        elif allow_matrix and op.name not in _NATIVE_GATES and _matrix_gate(op):
            # 保留受控、幂和伴随的完整矩阵，以及矩阵的比特顺序。
            matrix = qp.math.toarray(qp.matrix(op, wire_order=op.wires)).tolist()
            replacements[len(gates)] = (fq.Instruction("any", tuple(op.wires), matrix=matrix),)
            # 转换器只识别基本门；先占据原位置，转换后换回矩阵指令。
            gates.append(qp.Identity(op.wires[0]))
        elif op.name != "Identity":
            gates.append(op)
    used = {wire for op in gates for wire in op.wires}
    padding = [qp.Identity(wire) for wire in wires if wire not in used]
    ir = from_pennylane(QuantumScript([*gates, *padding]))
    instructions = tuple(item for i, inst in enumerate(ir.instructions)
                         for item in replacements.get(i, (inst,)))
    return replace(ir, instructions=instructions, dtype=options.precision)


def _native_output(mp, name, mixed):
    """能直接向 FlagQuantum 请求的精确测量。"""
    if isinstance(mp, ProbabilityMP) and mp.obs is None and mp.mv is None:
        return fq.probabilities(qubits=tuple(mp.wires) or None, name=name)
    if isinstance(mp, DensityMatrixMP):
        return fq.density_matrix(qubits=tuple(mp.wires), name=name)
    if mixed and type(mp) is StateMP:
        return fq.density_matrix(qubits=tuple(mp.wires) or None, name=name)
    if isinstance(mp, ExpectationMP) and mp.obs is not None and mp.obs.pauli_rep:
        # 例如 0.5 * X(0) @ Y(1) + Z(0)：逐项保留系数和比特编号。
        observable = None
        for word, coeff in mp.obs.pauli_rep.items():
            term = fq.I()
            for wire, axis in word.items():
                term = term @ {"X": fq.X, "Y": fq.Y, "Z": fq.Z}[axis](wire)
            term = float(coeff) * term
            observable = term if observable is None else observable + term
        return fq.expectation(observable, name=name)
    return None


def _exact_results(tape, wires, options):
    for mp in tape.measurements:
        if not isinstance(mp, StateMeasurement):
            raise DeviceError(f"Measurement {mp} not accepted for analytic simulation on flagquantum.qubit.")
    ir = _gate_ir(tape.operations, wires, options)
    if not tape.measurements:
        fq.run(ir, options=options)
        return ()
    mixed = options.mode == "density_matrix"
    outputs = [_native_output(mp, f"m{i}", mixed) for i, mp in enumerate(tape.measurements)]
    if any(output is None for output in outputs):
        # 需要完整状态时只执行一次，然后在各自的测量基下读取结果。
        if mixed:
            result = fq.run(ir, options=options, outputs=fq.density_matrix())
            rho = result.density_matrix[0].detach().cpu().numpy()
            state = rho.reshape((2,) * (2 * len(wires)))
            return _one_or_tuple([measure_mixed(mp, state) for mp in tape.measurements])
        result = fq.run(ir, options=options)
        state = result.statevector().detach().cpu().numpy().reshape((2,) * len(wires))
        return _one_or_tuple([_measure_state(mp, state) for mp in tape.measurements])

    result = fq.run(ir, options=options, outputs=outputs)
    values = []
    for output in outputs:
        if output.kind == "expectation":
            # 一个哈密顿量可能产生多条测量记录；此方法按原系数组合它们。
            tensor = result.expectation(output.name)
        else:
            tensor = result.measurement(output.name).value
        values.append(tensor[0].detach().cpu().numpy())
    return _one_or_tuple(values)


def _sample_group(tape, wires, options):
    # 同组测量共用同一批样本，以保留不同线路读数之间的关联。
    (diagonal,), _ = qp.transforms.diagonalize_measurements(tape)
    operations = [*diagonal.operations, *diagonal.diagonalizing_gates]
    ir = _gate_ir(operations, wires, options)
    result = fq.run(ir, options=options, outputs=fq.samples(), shots=tape.shots.total_shots)
    samples = result.require_samples()[0].detach().cpu().numpy()
    partitions = [
        _one_or_tuple([mp.process_samples(samples[start:end], wires) for mp in tape.measurements])
        for start, end in tape.shots.bins()
    ]
    return tuple(partitions) if tape.shots.has_partitioned_shots else partitions[0]


@simulator_tracking
@single_tape_support
class FlagQuantumDevice(Device):
    """PennyLane 的 FlagQuantum 设备。"""

    name = "flagquantum.qubit"

    def __init__(
        self,
        wires=None,
        shots=None,
        *,
        compute_device: str = "cpu",
        backend: str = "pytorch",
        mode: str | None = None,
        precision: str = "complex128",
        seed=None,
    ):
        """保存设备的运行硬件、数值后端、模拟方式和精度。"""
        super().__init__(wires=wires, shots=shots)
        self.compute_device = compute_device
        self.backend = backend
        self.mode = mode
        self.precision = precision
        self.seed = seed
        self._rng = _device_rng(seed)
        self._debugger = None

    def _supports_statevector_gradients(self):
        return (self.mode in (None, "statevector")
                and (self.backend, self.compute_device) == ("pytorch", "cpu"))

    def supports_derivatives(self, execution_config=None, circuit=None):
        pure_in_density_mode = (self.mode == "density_matrix" and
                                (self.backend, self.compute_device) == ("pytorch", "cpu")
                                and execution_config is not None
                                and execution_config.gradient_method in ("best", "backprop"))
        if not (self._supports_statevector_gradients() or pure_in_density_mode):
            return False
        if circuit is not None and any(map(is_mixed_operation, circuit.operations)):
            if not pure_in_density_mode or circuit.shots:
                return False
            if any(isinstance(op, qp.QubitDensityMatrix) for op in circuit.operations):
                return False
            if execution_config.interface.get_like() not in (None, "numpy", "autograd", "torch"):
                return False
        if self.precision not in ("complex64", "complex128"):
            return False
        if execution_config is None:
            return True
        if execution_config.gradient_method == "adjoint":
            return (execution_config.derivative_order == 1
                    and (circuit is None or _adjoint_tape_supported(circuit)))
        if execution_config.gradient_method not in ("backprop", "best"):
            return False
        # QNode 构造时只查询算法；执行时才提供实际电路与接口。
        interface = execution_config.interface.get_like()
        if circuit is None:
            return interface in ("torch", "autograd", "jax", None, "numpy")
        if interface is None:
            interface = qp.math.get_interface(*circuit.get_parameters(trainable_only=False))
        differentiable_state_measurements = (StateMeasurement, PurityMP, VnEntropyMP, MutualInfoMP)
        return (interface in ("torch", "autograd", "jax", "numpy") and not circuit.shots
                and all(isinstance(mp, differentiable_state_measurements)
                        and not isinstance(mp.obs, qp.SparseHamiltonian)
                        for mp in circuit.measurements))

    def setup_execution_config(self, config=None, circuit=None):
        if config is not None and config.gradient_method == "adjoint":
            config = replace(config, use_device_gradient=True, convert_to_numpy=True,
                             grad_on_execution=(True if config.grad_on_execution is None
                                                else config.grad_on_execution))
        if (config is not None and config.gradient_method in ("best", "backprop")
                and self.supports_derivatives(config, circuit)):
            config = replace(config, gradient_method="backprop", convert_to_numpy=False,
                             use_device_gradient=True, grad_on_execution=False)
        elif config is not None and callable(config.gradient_method) and config.use_device_gradient is None:
            config = replace(config, use_device_gradient=False)
        config = super().setup_execution_config(config, circuit)
        if config.mcm_config.mcm_method not in (None, "deferred", "one-shot", "tree-traversal"):
            raise QuantumFunctionError("flagquantum.qubit supports deferred mid-circuit measurements.")
        # FQ currently executes static circuits. The deferred-measurement
        # transform preserves the sampling distribution for non-postselected
        # one-shot and tree-traversal requests.
        return replace(config, mcm_config=replace(config.mcm_config, mcm_method="deferred"))

    def preprocess_transforms(self, execution_config=None):
        """在电路执行前，拆开广播参数和非原生门（包括态制备与模板）。"""
        program = super().preprocess_transforms(execution_config)
        allow_matrix = _matrix_enabled(self.mode, self.backend, self.compute_device)
        program.add_transform(_decompose_subroutines, allow_matrix=allow_matrix)
        program.add_transform(device_resolve_dynamic_wires, wires=self.wires, allow_resets=False)
        program.add_transform(_defer_mid_measurements, device_wires=self.wires,
                              allow_postselect=allow_matrix and self.mode != "density_matrix")
        program.add_transform(qp.transforms.broadcast_expand)
        program.add_transform(_decompose_gates, allow_matrix=allow_matrix)
        if execution_config is not None and execution_config.gradient_method == "adjoint":
            program.add_transform(decompose, stopping_condition=_adjoint_gate,
                                  skip_initial_state_prep=False, name=self.name)
        return program

    def execute(self, circuits, execution_config=None):
        """逐条执行电路，并按输入顺序返回结果。"""
        backprop = execution_config is not None and execution_config.gradient_method == "backprop"
        interface = execution_config.interface.get_like() if backprop else None
        mode = execution_config.mcm_config.postselect_mode if execution_config else None
        results = []
        for tape in circuits:
            method = interface
            if execution_config is None and not tape.shots and self._supports_statevector_gradients():
                params = tape.get_parameters(trainable_only=False)
                if any(qp.math.requires_grad(p) for p in params) and not any(map(is_mixed_operation, tape.operations)):
                    method = qp.math.get_interface(*params)
            results.append(self.run_circuit(tape, backprop=backprop or method in ("autograd", "jax", "torch"),
                                            interface=method, postselect_mode=mode))
        return tuple(results)

    def _adjoint(self, tape, *, return_value, product=None, vector=None):
        if any(isinstance(op, qp.Snapshot) for op in tape.operations):
            tape = self._record_snapshots(tape)
        if not self._supports_statevector_gradients():
            raise DeviceError("adjoint requires the CPU PyTorch statevector backend.")
        if not _adjoint_tape_supported(tape):
            raise DeviceError("adjoint requires shots=None and expectation values with "
                              "fixed observables and fixed initial state preparation.")
        if self.wires is not None:
            _execution_wires(tape, self.wires)
        if any(op.num_params > 1 for op in tape.operations):
            raise DeviceError("Decompose multi-parameter gates before computing adjoint derivatives.")
        for i in tape.trainable_params:
            if not tape.par_info[i]["op"].has_generator:
                raise DeviceError("Trainable gates for adjoint must have a generator.")

        # 只返回期望值，完全空闲的比特可以省略；前向及反向必须用同一编号。
        trainable = tape.trainable_params
        tape = tape.map_to_standard_wires().copy(trainable_params=trainable)
        (tape,), _ = qp.transforms.convert_to_numpy_parameters(tape)
        wires = Wires(range(max(1, len(tape.wires))))
        options = self._execution_options()
        result = fq.run(_gate_ir(tape.operations, wires, options), options=options)
        state = result.statevector().detach().cpu().numpy().reshape((2,) * len(wires))
        if product is not None:
            jac = product(tape, vector, state=state)
        else:
            jac = adjoint_jacobian(tape, state=state) if tape.trainable_params else ()
        if not return_value:
            return jac
        return _one_or_tuple([measure(mp, state) for mp in tape.measurements]), jac

    def compute_derivatives(self, circuits, execution_config=None):
        return tuple(self._adjoint(tape, return_value=False) for tape in circuits)

    def supports_vjp(self, execution_config=None, circuit=None):
        return (execution_config is not None and execution_config.gradient_method == "adjoint"
                and self.supports_derivatives(execution_config, circuit))

    supports_jvp = supports_vjp

    def compute_vjp(self, circuits, cotangents, execution_config=None):
        return tuple(self._adjoint(t, return_value=False, product=adjoint_vjp, vector=v)
                     for t, v in zip(circuits, cotangents, strict=True))

    def compute_jvp(self, circuits, tangents, execution_config=None):
        return tuple(self._adjoint(t, return_value=False, product=adjoint_jvp, vector=v)
                     for t, v in zip(circuits, tangents, strict=True))

    def execute_and_compute_derivatives(self, circuits, execution_config=None):
        pairs = [self._adjoint(tape, return_value=True) for tape in circuits]
        return tuple(value for value, _ in pairs), tuple(jac for _, jac in pairs)

    def _execution_options(self, operations=()):
        mode = self.mode or "statevector"
        if any(map(is_mixed_operation, operations)):
            if self.mode not in (None, "auto", "density_matrix"):
                raise DeviceError(f"Noise channels and QubitDensityMatrix require density_matrix "
                                  f"execution. Omit mode or set mode='density_matrix' (got {self.mode!r}).")
            mode = "density_matrix"
        return fq.ExecutionOptions(mode=mode, backend=self.backend, device=self.compute_device,
                                   precision=self.precision, seed=self._next_seed(),
                                   allow_backend_fallback=False)

    def _next_seed(self):
        return int(self._rng.integers(0, np.iinfo(np.int32).max))

    def _record_snapshots(self, tape):
        """Evaluate each requested prefix with the same physical wire ordering."""
        ops = []
        if self.wires is None:
            tape = tape.map_to_standard_wires()
        register = self.wires if self.wires is not None else range(len(tape.wires))
        for op in tape.operations:
            if not isinstance(op, qp.Snapshot):
                ops.append(op)
            elif self._debugger is not None and self._debugger.active:
                mp = op.hyperparameters["measurement"]
                shots = op.hyperparameters["shots"]
                prefix = tape.copy(operations=[*ops, *(qp.Identity(w) for w in register)],
                                   measurements=[mp], shots=tape.shots if shots == "workflow" else shots)
                key = op.tag if op.tag is not None else len(self._debugger.snapshots)
                self._debugger.snapshots[key] = self.run_circuit(prefix)
        return tape.copy(operations=ops, trainable_params=tape.trainable_params)

    def _classical_shadow(self, tape, measurement):
        """Produce PennyLane classical-shadow snapshots from an FQ-computed state."""
        if not tape.shots:
            raise DeviceError("Classical shadows are not accepted for analytic simulation on "
                              "flagquantum.qubit; finite shots are required.")
        original = tape
        if self.wires is None:
            tape = tape.map_to_standard_wires()
            idx = next(i for i, mp in enumerate(original.measurements) if mp is measurement)
            measurement = tape.measurements[idx]
            register = Wires(range(len(tape.wires)))
        else:
            register = _execution_wires(tape, self.wires)
        wire_order = register
        # Include idle measurement wires when requesting the intermediate state.
        state_tape = tape.copy(operations=[*tape.operations, *map(_identity_placeholder, register)],
                               measurements=[qp.state()], shots=None)
        state = self.run_circuit(state_tape)
        state = np.asarray(state)
        mixed = self.mode == "density_matrix" or any(map(is_mixed_operation, tape.operations))
        num_wires = len(wire_order)
        if mixed:
            state = state.reshape((2,) * (2 * num_wires))
        else:
            state = state.reshape((2,) * num_wires)
        process = (measurement.process_density_matrix_with_shots
                   if mixed
                   else measurement.process_state_with_shots)
        return process(state, wire_order, tape.shots.total_shots, rng=self._rng)

    def _measurement_transforms(self, tape):
        """Give each transform its original wire labels and a single shot partition."""
        if self.wires is not None:
            _execution_wires(tape, self.wires)
        if tape.shots.has_partitioned_shots:
            return tuple(self._measurement_transforms(tape.copy(shots=n)) for n in tape.shots)

        def needs_transform(mp):
            return isinstance(mp, MeasurementTransform) and not (
                tape.shots and isinstance(mp, SampleMeasurement))
        ordinary = [mp for mp in tape.measurements if not needs_transform(mp)]
        values = iter(())
        if ordinary:
            result = self.run_circuit(tape.copy(measurements=ordinary))
            values = iter((result,) if len(ordinary) == 1 else result)
        results = []
        for mp in tape.measurements:
            if isinstance(mp, (ClassicalShadowMP, ShadowExpvalMP)):
                results.append(self._classical_shadow(tape, mp))
            elif needs_transform(mp):
                results.append(mp.process(tape.copy(measurements=[mp]), self))
            else:
                results.append(next(values))
        return _one_or_tuple(results)

    def run_circuit(self, tape, *, backprop=False, interface=None, postselect_mode=None):
        """执行一条 PennyLane 电路。"""
        if any(isinstance(op, qp.Snapshot) for op in tape.operations):
            tape = self._record_snapshots(tape)
        # Operator2 may omit batch_size even though its decomposition contains
        # broadcast rotations. Direct Device.execute callers bypass preprocessing.
        if tape.batch_size is None and any(
                isinstance(op, qp.DoubleExcitation) and qp.math.ndim(op.data[0]) == 1
                for op in tape.operations):
            (tape,), _ = _decompose_gates(tape, allow_matrix=_matrix_enabled(
                self.mode, self.backend, self.compute_device))
        if tape.batch_size is not None:
            tapes, combine = qp.transforms.broadcast_expand(tape)
            return combine(tuple(self.run_circuit(t, backprop=backprop, interface=interface,
                                                  postselect_mode=postselect_mode) for t in tapes))

        if any(isinstance(mp, MeasurementTransform) and not (
                tape.shots and isinstance(mp, SampleMeasurement)) for mp in tape.measurements):
            return self._measurement_transforms(tape)

        # FlagQuantum 以 0、1、… 标记比特；门和测量必须使用同一套映射。
        if self.wires is None:
            tape = tape.map_to_standard_wires()
            num_wires = len(tape.wires)
        else:
            register = _execution_wires(tape, self.wires)
            mapping = {wire: i for i, wire in enumerate(register)}
            (tape,), _ = qp.map_wires(tape, mapping)
            num_wires = len(register)
        if not num_wires:
            raise DeviceError("Specify at least one wire on the circuit or the device.")
        wires = Wires(range(num_wires))
        options = self._execution_options(tape.operations)
        if options.mode == "density_matrix" and any(isinstance(op, qp.Projector) for op in tape.operations):
            raise DeviceError("Postselection requires the CPU statevector backend.")
        if backprop:
            if any(map(is_mixed_operation, tape.operations)):
                if self.mode != "density_matrix" or tape.shots or interface == "jax":
                    raise DeviceError("Channel backprop requires analytic CPU density_matrix execution.")
                state = differentiable_channel_state(tape, wires, self.precision, interface)
                return _one_or_tuple([measure_mixed(mp, state) for mp in tape.measurements])
            interface = interface or qp.math.get_interface(*tape.get_parameters(trainable_only=False))
            return _backprop_results(tape, wires, self.precision, interface,
                                     density=options.mode == "density_matrix")
        (tape,), _ = qp.transforms.convert_to_numpy_parameters(tape)
        projected = any(isinstance(op, qp.Projector) for op in tape.operations)
        prepared = tape.operations and isinstance(tape[0], qp.StatePrep)
        if projected or (prepared and options.mode == "statevector"):
            if not self._supports_statevector_gradients() or options.mode != "statevector":
                raise DeviceError("Postselection and direct state preparation require the CPU statevector backend.")
            state = _torch_state(tape, wires, self.precision).detach().numpy()
            shots = tape.shots
            if projected:
                state, shots = _postselection_postprocess(state, False, shots, rng=self._rng,
                                                          postselect_mode=postselect_mode)
            if not tape.shots:
                return _one_or_tuple([_measure_state(mp, state) for mp in tape.measurements])
            if (projected and postselect_mode == "pad-invalid-samples"
                    and any(isinstance(mp, SampleMP) for mp in tape.measurements)):
                parts = []
                for requested, valid in zip(tape.shots, shots, strict=True):
                    mask = self._rng.permutation(requested) < valid
                    valid_results = (measure_with_samples(tape.measurements, state,
                                     qp.measurements.Shots(valid), rng=self._rng) if valid else None)
                    part = []
                    for idx, mp in enumerate(tape.measurements):
                        if isinstance(mp, SampleMP):
                            shape = mp.shape(shots=requested, num_device_wires=len(wires))
                            dtype = (valid_results[idx].dtype if valid else mp.numeric_type)
                            value = np.full(shape, np.iinfo(np.int32).min, dtype=dtype)
                            if valid:
                                value[mask] = valid_results[idx]
                        else:
                            value = (valid_results[idx] if valid else
                                     np.full(mp.shape(shots=requested, num_device_wires=len(wires)), np.nan))
                        part.append(value)
                    parts.append(_one_or_tuple(part))
                return tuple(parts) if tape.shots.has_partitioned_shots else parts[0]
            values = measure_with_samples(tape.measurements, state, shots, rng=self._rng)
            if shots.has_partitioned_shots:
                return tuple(_one_or_tuple(part) for part in values)
            return _one_or_tuple(values)
        if not tape.shots:
            return _exact_results(tape, wires, options)
        for mp in tape.measurements:
            if not isinstance(mp, SampleMeasurement):
                raise DeviceError(f"Measurement {mp} not accepted with finite shots on flagquantum.qubit.")
            if isinstance(mp.obs, qp.SparseHamiltonian):
                raise qp.operation.DiagGatesUndefinedError("SparseHamiltonian has no sampling basis.")
        if len(tape.measurements) == 1 and isinstance(tape.measurements[0], (SampleMP, CountsMP)):
            return _sample_group(tape, wires, options)
        # A sum's variance includes covariances. Measure its eigenvalues in one
        # basis instead of letting split_non_commuting split the observable.
        if any(isinstance(mp, VarianceMP) and isinstance(mp.obs, qp.ops.Sum)
               for mp in tape.measurements):
            measurements = [
                qp.var(qp.Hermitian(qp.matrix(mp.obs, wire_order=mp.wires), wires=mp.wires))
                if isinstance(mp, VarianceMP) and isinstance(mp.obs, qp.ops.Sum) else mp
                for mp in tape.measurements
            ]
            tape = tape.copy(measurements=measurements)
        groups, combine = qp.transforms.split_non_commuting(tape)
        return combine(tuple(_sample_group(group, wires, options) for group in groups))
