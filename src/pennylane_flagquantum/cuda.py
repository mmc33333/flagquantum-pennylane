"""CUDA device for PennyLane. The CPU implementation is never substituted on failure."""
from dataclasses import replace

import numpy as np
import pennylane as qml
import torch
from pennylane.devices import Device
from pennylane.devices.preprocess import decompose, device_resolve_dynamic_wires
from pennylane.exceptions import DeviceError
from pennylane.measurements import MeasurementTransform, SampleMeasurement, SampleMP, StateMP
from pennylane.operation import operation_derivative
from pennylane.wires import Wires

from . import device as base
from .cuda_state import apply, bridged_state, evolve, program


def _expectation(state, obs, n):
    """Accumulate operator sums on CUDA, without NumPy coercing Torch tensors."""
    if isinstance(obs, (qml.ops.Sum, qml.ops.LinearCombination)):
        coeffs, terms = obs.terms()
        return sum(torch.as_tensor(c, device=state.device) * _expectation(state, term, n)
                   for c, term in zip(coeffs, terms, strict=True)).real
    if isinstance(obs, qml.ops.SProd):
        return (torch.as_tensor(obs.scalar, device=state.device)
                * _expectation(state, obs.base, n)).real
    return torch.vdot(state, apply(state, qml.matrix(obs), obs.wires, n)).real


class CUDADevice(base.FlagQuantumDevice):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        target = torch.device(self.compute_device)
        if self.backend != "pytorch" or self.mode not in (None, "auto", "statevector", "density_matrix"):
            raise DeviceError("CUDA requires backend='pytorch' and statevector or density_matrix mode.")
        if self.precision not in ("complex64", "complex128"):
            raise DeviceError("CUDA precision must be complex64 or complex128.")
        if not torch.cuda.is_available() or (target.index is not None and target.index >= torch.cuda.device_count()):
            raise DeviceError(f"Requested {target}, but a CUDA-enabled PyTorch and an available GPU are required.")
        self.target = target
        self.dtype = getattr(torch, self.precision)

    def _target(self, params):
        # An unindexed CUDA target follows CUDA inputs; explicit cuda:N always wins.
        cuda = next((p.device for p in params if isinstance(p, torch.Tensor) and p.is_cuda), None)
        return (self.target if self.target.index is not None else
                (cuda or torch.device("cuda", torch.cuda.current_device())))

    def _supports_statevector_gradients(self):
        return self.mode != "density_matrix"

    def supports_derivatives(self, execution_config=None, circuit=None):
        if execution_config is None:
            return True
        method = execution_config.gradient_method
        if method == "adjoint":
            return (self._supports_statevector_gradients() and execution_config.derivative_order == 1
                    and (circuit is None or base._adjoint_tape_supported(circuit)
                         and not any(isinstance(op, qml.Projector) for op in circuit.operations)))
        if method not in ("best", "backprop"):
            return False
        if circuit is None:
            return True
        if any(isinstance(op, qml.QubitDensityMatrix) for op in circuit.operations):
            return False
        methods = (base.StateMeasurement, base.PurityMP, base.VnEntropyMP, base.MutualInfoMP)
        return not circuit.shots and all(isinstance(m, methods) and
            not isinstance(m.obs, qml.SparseHamiltonian) for m in circuit.measurements)

    def setup_execution_config(self, config=None, circuit=None):
        config = super().setup_execution_config(config, circuit)
        if config.gradient_method is None and config.interface.get_like() == "torch":
            # NumPy conversion here would discard the caller's device even when
            # running an explicitly non-differentiable Torch circuit.
            config = replace(config, convert_to_numpy=False)
        return config

    def preprocess_transforms(self, execution_config=None):
        pipeline = Device.preprocess_transforms(self, execution_config)
        pipeline.add_transform(base._decompose_subroutines, allow_matrix=True)
        pipeline.add_transform(device_resolve_dynamic_wires, wires=self.wires, allow_resets=False)
        pipeline.add_transform(base._defer_mid_measurements, device_wires=self.wires,
                               allow_postselect=self.mode != "density_matrix")
        pipeline.add_transform(qml.transforms.broadcast_expand)
        pipeline.add_transform(base._decompose_gates, allow_matrix=True)
        if execution_config and execution_config.gradient_method == "adjoint":
            pipeline.add_transform(decompose, stopping_condition=base._adjoint_gate,
                                   skip_initial_state_prep=False, name=self.name)
        return pipeline

    def _map(self, tape):
        if self.wires is None:
            tape = tape.map_to_standard_wires()
            n = len(tape.wires)
        else:
            register = base._execution_wires(tape, self.wires)
            (tape,), _ = qml.map_wires(tape, {w: i for i, w in enumerate(register)})
            n = len(register)
        if not n:
            raise DeviceError("Specify at least one wire on the circuit or device.")
        return tape, n

    def run_circuit(self, tape, *, backprop=False, interface=None, postselect_mode=None):
        if any(isinstance(op, qml.Snapshot) for op in tape.operations):
            tape = self._record_snapshots(tape)
        if tape.batch_size is not None:
            batch, combine = qml.transforms.broadcast_expand(tape)
            return combine(tuple(self.run_circuit(t, backprop=backprop, interface=interface,
                                                   postselect_mode=postselect_mode) for t in batch))
        if any(isinstance(m, MeasurementTransform) and not
               (tape.shots and isinstance(m, SampleMeasurement)) for m in tape.measurements):
            return self._measurement_transforms(tape)
        tape, n = self._map(tape)
        params = tape.get_parameters(trainable_only=False)
        target = self._target(params)
        tensors = [p for p in params if isinstance(p, torch.Tensor)]
        output_device = next((p.device for p in tensors if p.is_cuda),
                             tensors[0].device if tensors else target)
        interface = interface or qml.math.get_interface(*params)
        mixed = self._execution_options(tape.operations).mode == "density_matrix"
        projected = any(isinstance(op, qml.Projector) for op in tape.operations)
        if mixed and projected:
            raise DeviceError("Postselection requires statevector simulation.")
        arrays, layout, initial = program(tape, n)
        if backprop and interface in ("jax", "autograd"):
            state = bridged_state(arrays, layout, initial, n, self.dtype, target, mixed, interface)
        else:
            state = evolve(arrays, layout, initial, n, self.dtype, target, mixed)
        if tape.shots:
            return self._sample(tape, n, state, mixed, projected, postselect_mode)
        if projected:
            state = state / qml.math.norm(state)
        values = []
        for m in tape.measurements:
            if mixed:
                value = state if type(m) is StateMP else base.measure_mixed(m, state.reshape((2,) * (2*n)))
            elif (isinstance(state, torch.Tensor) and isinstance(m, base.ExpectationMP)
                  and isinstance(m.obs, (qml.ops.Sum, qml.ops.LinearCombination, qml.ops.SProd))):
                value = _expectation(state, m.obs, n)
            else:
                value = base._measure_state(m, state.reshape((2,) * n))
            if isinstance(value, torch.Tensor):
                value = (value.to(output_device) if tensors or interface == "torch"
                         else value.detach().cpu().numpy())
            values.append(value)
        return base._one_or_tuple(values)

    def _sample(self, tape, n, state, mixed, projected, mode):
        from flagquantum.simulation.density_matrix import apply_unitary_density
        for m in tape.measurements:
            if not isinstance(m, SampleMeasurement):
                raise DeviceError(f"Measurement {m} not accepted with finite shots on {self.name}.")
        shots = tape.shots
        if projected:
            state, shots = base._postselection_postprocess(state, False, shots,
                                                          postselect_mode=mode, rng=self._rng)
        measurements = [qml.var(qml.Hermitian(qml.matrix(m.obs), wires=m.wires))
                        if isinstance(m, base.VarianceMP) and isinstance(m.obs, qml.ops.Sum) else m
                        for m in tape.measurements]
        measure_tape = tape.copy(operations=[], measurements=measurements)
        groups, combine = qml.transforms.split_non_commuting(measure_tape)
        parts = []
        generator = torch.Generator(device=state.device).manual_seed(self._next_seed())
        for requested, valid in zip(tape.shots, shots, strict=True):
            keep = self._rng.permutation(requested) < valid if projected and mode == "pad-invalid-samples" else None
            grouped = []
            for group in groups:
                (diag,), _ = qml.transforms.diagonalize_measurements(group)
                rotated = state
                for op in [*diag.operations, *diag.diagonalizing_gates]:
                    mat = torch.as_tensor(qml.matrix(op), device=state.device, dtype=state.dtype)
                    rotated = (apply_unitary_density(rotated, mat, tuple(op.wires), n)
                               if mixed else apply(rotated, mat, op.wires, n))
                probs = (rotated.reshape(2**n, 2**n).diagonal().real.clamp_min(0) if mixed
                         else rotated.abs().square())
                ids = (torch.multinomial(probs, valid, replacement=True, generator=generator)
                       if valid else torch.empty(0, dtype=torch.long, device=state.device))
                shifts = torch.arange(n-1, -1, -1, device=state.device)
                bits = ((ids[:, None] >> shifts) & 1).cpu().numpy()
                vals = []
                for m in group.measurements:
                    value = m.process_samples(bits, Wires(range(n)))
                    if keep is not None and isinstance(m, SampleMP):
                        padded = np.full((requested, *value.shape[1:]), np.iinfo(np.int32).min,
                                         dtype=value.dtype)
                        padded[keep] = value
                        value = padded
                    vals.append(value)
                grouped.append(base._one_or_tuple(vals))
            # Group combiners treat a shot-vector as a nesting level. We already split it.
            if tape.shots.has_partitioned_shots:
                single = measure_tape.copy(shots=requested)
                _, single_combine = qml.transforms.split_non_commuting(single)
                parts.append(single_combine(grouped))
            else:
                parts.append(combine(grouped))
        return tuple(parts) if tape.shots.has_partitioned_shots else parts[0]

    def _adjoint(self, tape, *, return_value, product=None, vector=None):
        if not base._adjoint_tape_supported(tape):
            raise DeviceError("CUDA adjoint requires fixed observables and analytic pure-state expectations.")
        train = tuple(tape.trainable_params)
        tape, n = self._map(tape)
        target = self._target(tape.get_parameters(trainable_only=False))
        args, layout, initial = program(tape, n)
        ket = evolve(args, layout, initial, n, self.dtype, target, False)
        bras = [apply(ket, qml.matrix(m.obs), m.obs.wires, n) for m in tape.measurements]
        values = [torch.vdot(ket, b).real for b in bras]
        jac = torch.empty((len(bras), len(train)), dtype=ket.real.dtype, device=target)
        param = sum(op.num_params for op in tape.operations)
        for op in reversed(tape.operations[tape.num_preps:]):
            param -= op.num_params
            mat = torch.as_tensor(qml.matrix(op), device=target, dtype=ket.dtype).mH
            ket = apply(ket, mat, op.wires, n)
            if op.num_params and param in train:
                if op.num_params != 1 or not op.has_generator:
                    raise DeviceError("Decompose trainable gates before CUDA adjoint.")
                delta = apply(ket, operation_derivative(op), op.wires, n)
                jac[:, train.index(param)] = torch.stack([2*torch.vdot(b, delta).real for b in bras])
            bras = [apply(b, mat, op.wires, n) for b in bras]
        if product is not None:
            v = torch.as_tensor(vector, device=target, dtype=jac.dtype).reshape(-1)
            result = jac @ v if product is base.adjoint_jvp else v @ jac
            deriv = base._one_or_tuple(list(result.detach().cpu().numpy()))
        else:
            rows = jac.detach().cpu().numpy()
            deriv = base._one_or_tuple([base._one_or_tuple(list(row)) for row in rows]) if train else ()
        if not return_value:
            return deriv
        return base._one_or_tuple([v.detach().cpu().numpy() for v in values]), deriv
