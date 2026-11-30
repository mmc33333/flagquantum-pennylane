# Copyright 2018-2023 Xanadu Quantum Technologies Inc.

# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at

#     http://www.apache.org/licenses/LICENSE-2.0

# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Unit tests for the Clifford+T transform."""


import math


import pytest


import pennylane as qp
from pennylane.transforms.decompositions.clifford_t_transform import (
    _CLIFFORD_T_GATES,
    _CachedCallable,
    _map_wires,
    _merge_param_gates,
    _one_qubit_decompose,
    _rot_decompose,
    _two_qubit_decompose,
    check_clifford_t,
    clifford_t_decomposition,
)


_SKIP_GATES = (qp.Barrier, qp.Snapshot)
_CLIFFORD_PHASE_GATES = _CLIFFORD_T_GATES + _SKIP_GATES


INVSQ2 = 1 / math.sqrt(2)
PI = math.pi


class CustomOneQubitOperation(qp.operation.Operation):
    num_wires = 1

    @staticmethod
    def compute_matrix():
        return qp.math.conj(qp.math.transpose(qp.S.compute_matrix()))


class CustomTwoQubitOperation(qp.operation.Operation):
    num_wires = 2

    @staticmethod
    def compute_matrix():
        return qp.math.conj(qp.math.transpose(qp.CNOT.compute_matrix()))


def circuit_1():
    """Circuit 1 with quantum chemistry gates"""
    qp.RZ(1.0, wires=[0])
    qp.PhaseShift(1.0, wires=[1])
    qp.SingleExcitation(2.0, wires=[1, 2])
    qp.PauliX(0)
    return qp.expval(qp.PauliZ(1))


def circuit_2():
    """Circuit 2 without chemistry gates"""
    qp.CRX(1, wires=[0, 1])
    qp.ISWAP(wires=[0, 1])
    qp.CSWAP(wires=[0, 1, 2])
    return qp.expval(qp.PauliZ(0))


def circuit_3():
    """Circuit 3 with Clifford gates"""
    qp.GlobalPhase(PI)
    qp.CNOT(wires=[0, 1])
    qp.PauliX(wires=[1])
    qp.ISWAP(wires=[0, 1])
    qp.Hadamard(wires=[0])
    qp.RZ(PI, wires=[0])
    return qp.expval(qp.PauliZ(0))


def circuit_4():
    """Circuit 4 with a Template"""
    qp.RandomLayers(weights=qp.math.array([[0.1, -2.1, 1.4]]), wires=range(2))
    return qp.expval(qp.PauliZ(0))


def circuit_5():
    """Circuit 5 with Qubit Unitaries"""
    qp.DiagonalQubitUnitary(
        [qp.math.exp(1j * 0.1), qp.math.exp(1j * PI), INVSQ2 * (1 + 1j), INVSQ2 * (1 - 1j)],
        wires=[0, 1],
    )
    return qp.expval(qp.PauliZ(0))


class TestCliffordCompile:
    """Unit tests for clifford compilation function."""


    @pytest.mark.parametrize("circuit", [circuit_1, circuit_2, circuit_3, circuit_4, circuit_5])
    def test_decomposition(self, circuit):
        """Test decomposition for the Clifford transform."""

        old_tape = qp.tape.make_qscript(circuit)()

        [new_tape], tape_fn = clifford_t_decomposition(old_tape, method="sk", max_depth=3)

        assert all(
            isinstance(op, _CLIFFORD_PHASE_GATES)
            or isinstance(getattr(op, "base", None), _CLIFFORD_PHASE_GATES)
            for op in new_tape.operations
        )

        dev = qp.device("flagquantum.qubit")
        transform_program = dev.preprocess_transforms()
        res1, res2 = qp.execute(
            [old_tape, new_tape], device=dev, transform_program=transform_program
        )
        assert qp.math.allclose(res1, tape_fn([res2]), atol=1e-2)


    @pytest.mark.parametrize("circuit", [circuit_1, circuit_2, circuit_3])
    def test_decomposition_with_rs(self, circuit):
        """Test decomposition for the Clifford transform with Ross-Selinger method."""

        old_tape = qp.tape.make_qscript(circuit)()

        [new_tape], tape_fn = clifford_t_decomposition(old_tape, method="gridsynth")

        assert all(
            isinstance(op, _CLIFFORD_PHASE_GATES)
            or isinstance(getattr(op, "base", None), _CLIFFORD_PHASE_GATES)
            for op in new_tape.operations
        )

        dev = qp.device("flagquantum.qubit")
        transform_program = dev.preprocess_transforms()
        res1, res2 = qp.execute(
            [old_tape, new_tape], device=dev, transform_program=transform_program
        )
        qp.math.isclose(res1, tape_fn([res2]), atol=1e-2)


    def test_qnode_decomposition(self):
        """Test decomposition for the Clifford transform applied to a QNode."""

        dev = qp.device("flagquantum.qubit")

        def qfunc():
            qp.PhaseShift(1.0, wires=[0])
            qp.PhaseShift(2.0, wires=[1])
            qp.ISWAP(wires=[0, 1])
            return qp.expval(qp.PauliZ(0))

        original_qnode = qp.QNode(qfunc, dev)
        transformed_qnode = qp.QNode(clifford_t_decomposition(qfunc), dev)

        res1, res2 = original_qnode(), transformed_qnode()
        assert qp.math.isclose(res1, res2, atol=1e-2)

        tape = qp.workflow.construct_tape(transformed_qnode)()

        assert all(
            isinstance(op, _CLIFFORD_PHASE_GATES)
            or isinstance(getattr(op, "base", None), _CLIFFORD_PHASE_GATES)
            for op in tape.operations
        )


    @pytest.mark.parametrize("epsilon", [2e-2, 5e-2, 7e-2])
    @pytest.mark.parametrize("circuit", [circuit_3, circuit_4, circuit_5])
    def test_total_error(self, epsilon, circuit):
        """Ensure that given a certain epsilon, the total operator error is below the threshold."""
        dev = qp.device("flagquantum.qubit")

        qnode_basic = qp.QNode(circuit, dev)
        qnode_transformed = clifford_t_decomposition(
            qnode_basic, epsilon=epsilon, method="sk", max_depth=10, basis_set=("T", "T*", "H")
        )
        mat_exact = qp.matrix(qnode_basic, wire_order=[0, 1])()
        mat_approx = qp.matrix(qnode_transformed, wire_order=[0, 1])()
        phase = qp.math.divide(
            mat_exact,
            mat_approx,
            out=qp.math.zeros_like(mat_exact, dtype=complex),
            where=mat_exact != 0,
        )[qp.math.nonzero(qp.math.round(mat_exact, 10))][0]
        mat_exact /= phase
        diff = mat_exact - mat_approx
        error = qp.math.sqrt(qp.math.real(qp.math.trace(qp.math.conj(diff).T @ diff)) / 2)
        assert error < epsilon


    @pytest.mark.parametrize(
        "op",
        [CustomOneQubitOperation(wires=0)],
    )
    def test_zxz_rotation_decomposition(self, op):
        """Test single-qubit gates are decomposed correctly using ZXZ rotations"""

        def circuit():
            qp.apply(op)
            return qp.probs(wires=0)

        old_tape = qp.tape.make_qscript(circuit)()

        [new_tape], tape_fn = clifford_t_decomposition(old_tape, method="sk", max_depth=3)

        assert all(
            isinstance(op, _CLIFFORD_PHASE_GATES)
            or isinstance(getattr(op, "base", None), _CLIFFORD_PHASE_GATES)
            for op in new_tape.operations
        )

        dev = qp.device("flagquantum.qubit")
        transform_program = dev.preprocess_transforms()
        res1, res2 = qp.execute(
            [old_tape, new_tape], device=dev, transform_program=transform_program
        )
        qp.math.isclose(res1, tape_fn([res2]), atol=1e-2)


    @pytest.mark.parametrize(
        "op",
        [CustomTwoQubitOperation(wires=[0, 1])],
    )
    def test_su4_rotation_decomposition(self, op):
        """Test two-qubit gates are decomposed correctly using SU(4) rotations"""

        def circuit():
            qp.apply(op)
            return qp.probs(wires=0)

        old_tape = qp.tape.make_qscript(circuit)()

        [new_tape], tape_fn = clifford_t_decomposition(old_tape)

        assert all(
            isinstance(op, _CLIFFORD_PHASE_GATES)
            or isinstance(getattr(op, "base", None), _CLIFFORD_PHASE_GATES)
            for op in new_tape.operations
        )

        dev = qp.device("flagquantum.qubit")
        transform_program = dev.preprocess_transforms()
        res1, res2 = qp.execute(
            [old_tape, new_tape], device=dev, transform_program=transform_program
        )
        qp.math.isclose(res1, tape_fn([res2]), atol=1e-2)


    @pytest.mark.all_interfaces
    @pytest.mark.parametrize("method, kwargs", [("sk", {"max_depth": 3}), ("gridsynth", {})])
    def test_clifford_decompose_interfaces(self, method, kwargs):
        """Test that unwrap converts lists to lists and interface variables to numpy."""

        dev = qp.device("flagquantum.qubit")

        def circuit(x):
            qp.RZ(x[0], wires=[0])
            qp.PhaseShift(x[1], wires=[1])
            qp.SingleExcitation(x[2], wires=[1, 2])
            qp.PauliX(0)
            return qp.expval(qp.PauliZ(1))

        original_qnode = qp.QNode(circuit, dev)
        transfmd_qnode = qp.QNode(clifford_t_decomposition(circuit, method=method, **kwargs), dev)

        import jax
        import torch

        funres = []
        igrads = []
        coeffs = [1.0, 2.0, 3.0]
        for qcirc in [original_qnode, transfmd_qnode]:
            # Autograd Interface
            A = qp.numpy.array(coeffs)
            fres_numpy = qcirc(A)
            grad_numpy = qp.grad(qcirc, argnums=0)(A)

            # Jax Interface
            A = jax.numpy.array(coeffs)
            fres_jax = qcirc(A)
            grad_jax = jax.grad(qcirc, argnums=0)(A)

            # PyTorch Interface
            A = torch.tensor(coeffs, requires_grad=True)
            result = qcirc(A)
            result.backward()
            grad_torch = A.grad
            fres_torch = result

            funres.append([fres_numpy, fres_jax, fres_torch])
            igrads.append([grad_numpy, grad_jax, grad_torch])

        # Compare results
        assert all(qp.math.allclose(res1, res2, atol=1e-2) for res1, res2 in zip(*funres))
        assert all(qp.math.allclose(res1, res2, atol=1e-2) for res1, res2 in zip(*igrads))
