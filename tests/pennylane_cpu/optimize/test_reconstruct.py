# Copyright 2018-2021 Xanadu Quantum Technologies Inc.

# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at

#     http://www.apache.org/licenses/LICENSE-2.0

# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""
Tests for the Fourier reconstruction transform.
"""


from functools import reduce
from inspect import signature


import numpy as np
import pytest


import pennylane as qp
from pennylane import numpy as pnp
from pennylane.optimize.reconstruct import (
    _prepare_jobs,
    _reconstruct_equ,
    _reconstruct_gen,
    reconstruct,
)


dev_0 = qp.device("flagquantum.qubit", wires=1)


def join_spectra(spec1, spec2):
    """Join two non-negative frequency spectra (copied from former fourier.utils)."""
    if spec1 == {0}:
        return spec2
    if spec2 == {0}:
        return spec1

    sums = set()
    diffs = set()
    for s1 in spec1:
        for s2 in spec2:
            sums.add(s1 + s2)
            diffs.add(np.abs(s1 - s2))
    return sums.union(diffs)


class Lambda:  # pylint: disable=too-few-public-methods
    def __init__(self, fun):
        self.fun = fun

    def __call__(self, *args, **kwargs):
        return self.fun(*args, **kwargs)


@qp.qnode(dev_0)
def dummy_qnode(x):
    qp.RX(x, wires=0)
    return qp.expval(qp.PauliZ(0))


def get_RX_circuit(scales):
    """Generate a circuit with Pauli-X rotation gates with ``f*x``
    as argument where the ``f`` s are stored in ``scales`` ."""

    @qp.qnode(dev_0)
    def circuit(x):
        for f in scales:
            qp.RX(f * x, wires=0)
        return qp.expval(qp.PauliZ(0))

    return circuit


def fun_close(fun1, fun2, zero=None, tol=1e-5, samples=10):
    X = np.linspace(-np.pi, np.pi, samples)
    if zero is not None:
        X = qp.math.convert_like(X, zero)

    for x in X:
        if not np.isclose(fun1(x), fun2(x), atol=tol, rtol=0):
            return False
    return True


class TestErrors:
    """Test that errors are raised e.g. for invalid inputs."""


    def test_nums_frequency_and_spectra_missing(self):
        """Tests that an error is raised if neither information about the number
        of frequencies nor about the spectrum is given to ``reconstruct``."""
        with pytest.raises(ValueError, match="Either nums_frequency or spectra must be given."):
            reconstruct(dummy_qnode)


    @pytest.mark.parametrize("num_frequency", [-3, -9.2, 0.999])
    def test_num_frequency_invalid(self, num_frequency):
        """Tests that an error is raised if ``_reconstruct_equ`` receives a
        negative or non-integer ``num_frequency`` ."""
        with pytest.raises(ValueError, match="num_frequency must be a non-negative integer"):
            _reconstruct_equ(dummy_qnode, num_frequency=num_frequency)


    @pytest.mark.parametrize(
        "spectra, shifts",
        [
            ({"x": {(): [0.0, 1.0]}}, {"x": {(): [0.3]}}),
            ({"x": {(): [0.0, 1.0, 2.0]}}, {"x": {(): list(range(20))}}),
        ],
    )
    def test_wrong_number_of_shifts(self, spectra, shifts):
        """Tests that an error is raised if the number of provided shifts does not match."""
        with pytest.raises(ValueError, match="The number of provided shifts"):
            reconstruct(dummy_qnode, spectra=spectra, shifts=shifts)


class TestWarnings:  # pylint: disable=too-few-public-methods
    """Test that warnings are raised e.g. for an ill-conditioned
    Fourier transform during the reconstruction."""


    def test_ill_conditioned(self):
        """Test that a warning is raised for an ill-conditioned matrix in the Fourier trafo."""
        shifts = [-np.pi / 2 - 1e-9, -np.pi / 2, 0, np.pi / 2, np.pi / 2 + 1e-9]
        with pytest.warns(UserWarning, match="condition number of the Fourier"):
            _reconstruct_gen(dummy_qnode, spectrum=[1.0, 2.0], shifts=shifts)


class TestReconstructEqu:
    """Tests the one-dimensional reconstruction subroutine based on equidistantly
    shifted evaluations for equidistant frequencies."""


    all_scales = [
        [1],
        [0],
        [1, 1],
        [1, 2],
        [1, 5],
        [1, 2, 10],
    ]


    @pytest.mark.parametrize("scales", all_scales)
    def test_with_qnode(self, scales, mocker):
        """Test that integer-frequency qnodes are reconstructed correctly."""
        circuit = get_RX_circuit(scales)
        Fun = Lambda(circuit)
        spy = mocker.spy(Fun, "fun")
        num_frequency = sum(scales)
        rec = _reconstruct_equ(Fun, num_frequency)
        assert spy.call_count == num_frequency * 2 + 1
        assert fun_close(circuit, rec)

        # Repeat, using precomputed f0
        f0 = circuit(0.0)
        Fun = Lambda(circuit)
        spy = mocker.spy(Fun, "fun")
        rec = _reconstruct_equ(Fun, num_frequency, f0=f0)
        assert spy.call_count == num_frequency * 2
        assert fun_close(circuit, rec)


class TestReconstructGen:
    """Tests the one-dimensional reconstruction subroutine based on arbitrary
    shifted evaluations for arbitrary frequencies."""


    all_scales = [
        [1.3],
        [1.02, 1.59],
        [0.08, 20.2],
        [1.2, 5.0001],
        [1.0, 2.0, 3.0],
    ]


    @pytest.mark.parametrize("scales", all_scales)
    def test_with_qnode(self, scales, mocker):
        """Test that arbitrary-frequency qnodes are reconstructed correctly."""
        circuit = get_RX_circuit(scales)
        Fun = Lambda(circuit)
        spy = mocker.spy(Fun, "fun")
        if len(scales) == 1:
            spectrum = sorted({0.0, scales[0]})
        else:
            _spectra = [{0.0, s} for s in scales]
            spectrum = sorted(reduce(join_spectra, _spectra, {0.0}))

        rec = _reconstruct_gen(Fun, spectrum)
        assert spy.call_count == len([f for f in spectrum if f > 0.0]) * 2 + 1
        assert fun_close(circuit, rec)

        # Repeat, using precomputed f0
        f0 = circuit(0.0)
        Fun = Lambda(circuit)
        spy = mocker.spy(Fun, "fun")
        rec = _reconstruct_gen(Fun, spectrum, f0=f0)
        assert spy.call_count == len([f for f in spectrum if f > 0.0]) * 2
        assert fun_close(circuit, rec)


all_spectra = [
    {
        "x": {0: [0.0], 1: [4.2, 0.0, 0.2]},
        "y": {3: [0.3, 0.0, 0.2], 1: [0.0, 1.1, 5.2], 5: [0.0, 1.2]},
        "z": {i: [0.0, i * 8.7] for i in range(20)},
    },
]


all_shifts = [
    {
        "x": {0: [-1.3], 1: [1.0, -0.4, 4.2, 2.3, -1.5]},
        "y": {
            3: [0.3 * i + 0.05 for i in range(-2, 3)],
            1: [-1, -0.5, -0.1, 0.1, 0.9],
            5: [-1, -0.5, -0.2],
        },
        "z": {i: [-np.pi / 2, 0.0, np.pi / 2] for i in range(20)},
    },
]


all_nums_frequency = [
    {
        "x": {0: 1, 1: 4},
        "y": {3: 1, 1: 1, 5: 9},
        "z": {i: 2 * i for i in range(20)},
    },
]


dev_1 = qp.device("flagquantum.qubit", wires=2)


def qnode_0(x):
    qp.RX(x, wires=0)
    return qp.expval(qp.PauliZ(0))


def qnode_1(X):
    qp.RX(X[0], wires=0)
    qp.RX(X[0], wires=1)
    qp.RX(X[1], wires=0)
    qp.RX(X[1], wires=1)
    return qp.expval(qp.PauliZ(0) @ qp.PauliZ(1))


def qnode_2(X, y):
    qp.RX(X[0], wires=0)
    qp.RX(X[2], wires=1)
    qp.RY(y, wires=0)
    qp.RX(0.5 * X[0], wires=0)
    return qp.expval(qp.PauliZ(0) @ qp.PauliZ(1))


def qnode_3(X, Y):
    for i in range(3):
        qp.RX(X[i], wires=0)
        qp.RY(Y[i], wires=0)
        qp.RX(X[i], wires=0)
    return qp.expval(qp.PauliZ(0) @ qp.PauliZ(1))


def qnode_4(x):  # pylint: disable=unused-argument
    return qp.expval(qp.PauliX(0))


def qnode_5(Z, y):
    qp.Hadamard(wires=0)
    qp.Hadamard(wires=1)
    qp.RZ(Z[0, 1], wires=0)
    qp.RZ(Z[2, 4], wires=1)
    qp.RY(y, wires=0)
    return qp.expval(qp.PauliZ(0) @ qp.PauliZ(1))


_x = 0.1
_y = 2.3


_X = pnp.array([i**1.2 - 2.0 / i for i in range(1, 6)])
_Y = pnp.array([i**0.9 - 1.0 / i for i in range(1, 6)])
_Z = pnp.array(
    [
        [0.3, 9.1, -0.2, 0.6, 1.2],
        [0.9, -0.1, 1.6, 2.3, -1.5],
        [0.3, 0.1, -0.9, 0.6, 1.8],
    ]
)


test_cases_qnodes = [
    (qnode_0, (_x,), "x", None, {"x": {(): [0.0, 1.0]}}, None, 3),
    (
        qnode_0,
        (_x,),
        {"x": [()]},
        None,
        {"x": {(): [0.0, 1.0]}},
        {"x": {(): [-np.pi / 3, 0.0, np.pi / 3]}},
        3,
    ),
    (qnode_0, (_x,), "x", {"x": {(): 1}}, None, None, 3),
    (qnode_1, (_X,), {"X"}, None, {"X": {(0,): [0.0, 1.0, 2.0], (1,): [0.0, 2.0]}}, None, 7),
    (
        qnode_1,
        (_X,),
        "X",
        None,
        {"X": {(0,): [0.0, 2.0]}},
        {"X": {(0,): [-np.pi / 2, -0.1, np.pi / 5]}},
        3,
    ),
    (qnode_1, (_X,), ["X"], {"X": {(0,): 2, (1,): 2}}, None, None, 9),
    (
        qnode_2,
        (_X, _y),
        ["X", "y"],
        None,
        {"X": {(0,): [0.0, 0.5, 1.0, 1.5], (2,): [0.0, 1.0]}, "y": {(): [0.0, 1.0]}},
        None,
        11,
    ),
    (
        qnode_3,
        (_X, _Y),
        {"X": [(0,), (3,)], "Y": ((4,), (1,))},
        {"X": {(i,): 2 for i in range(5)}, "Y": {(i,): 1 for i in range(5)}},
        None,
        None,
        13,
    ),
    (qnode_4, (_x,), ["x"], {"x": {(): 0}}, None, None, 1),
    (qnode_5, (_Z, _y), ["Z"], {"Z": {(0, 1): 1, (2, 4): 1, (1, 3): 0}}, None, None, 5),
]


class TestReconstruct:
    """Tests the integration of ``_reconstruct_equ`` and ``_reconstruct_gen`` via
    the full ``reconstruct`` function as well as the differentiability of the
    reconstructed function with respect to their single scalar argument."""


    @pytest.mark.parametrize(
        "qnode, params, ids, nums_frequency, spectra, shifts, exp_calls",
        test_cases_qnodes,
    )
    def test_with_qnode(self, qnode, params, ids, nums_frequency, spectra, shifts, exp_calls):
        """Run a full reconstruction on a QNode."""
        # pylint: disable=cell-var-from-loop
        qnode = qp.QNode(qnode, dev_1, interface="autograd")

        with qp.Tracker(qnode.device) as tracker:
            recons = reconstruct(qnode, ids, nums_frequency, spectra, shifts)(*params)

        assert tracker.totals["executions"] == exp_calls
        arg_names = list(signature(qnode.func).parameters.keys())
        for outer_key in recons:
            outer_key_num = arg_names.index(outer_key)
            for inner_key, rec in recons[outer_key].items():
                x0 = params[outer_key_num]
                if not pnp.isscalar(x0):
                    x0 = x0[inner_key]
                    shift_vec = qp.math.zeros_like(params[outer_key_num])
                    shift_vec[inner_key] = 1.0
                shift_vec = 1.0 if pnp.isscalar(params[outer_key_num]) else shift_vec
                mask = (
                    0.0
                    if pnp.isscalar(params[outer_key_num])
                    else pnp.ones(qp.math.shape(params[outer_key_num])) - shift_vec
                )
                univariate = lambda x: qnode(
                    *params[:outer_key_num],
                    params[outer_key_num] * mask + x * shift_vec,
                    *params[outer_key_num + 1 :],
                )
                assert np.isclose(rec(x0), qnode(*params))
                assert np.isclose(rec(x0 + 0.1), univariate(x0 + 0.1))
                assert fun_close(rec, univariate, 10)


    @pytest.mark.parametrize(
        "qnode, params, ids, nums_frequency, spectra, shifts, exp_calls",
        test_cases_qnodes,
    )
    def test_differentiability_autograd(
        self, qnode, params, ids, nums_frequency, spectra, shifts, exp_calls
    ):
        """Tests the reconstruction and differentiability with autograd."""
        # pylint: disable=cell-var-from-loop
        qnode = qp.QNode(qnode, dev_1, interface="autograd")
        with qp.Tracker(qnode.device) as tracker:
            recons = reconstruct(qnode, ids, nums_frequency, spectra, shifts)(*params)
        assert tracker.totals["executions"] == exp_calls
        arg_names = list(signature(qnode.func).parameters.keys())
        for outer_key in recons:
            outer_key_num = arg_names.index(outer_key)
            for inner_key, rec in recons[outer_key].items():
                x0 = params[outer_key_num]
                if not pnp.isscalar(x0):
                    x0 = x0[inner_key]
                    shift_vec = qp.math.zeros_like(params[outer_key_num])
                    shift_vec[inner_key] = 1.0
                shift_vec = 1.0 if pnp.isscalar(params[outer_key_num]) else shift_vec
                mask = (
                    0.0
                    if pnp.isscalar(params[outer_key_num])
                    else pnp.ones(qp.math.shape(params[outer_key_num])) - shift_vec
                )
                univariate = lambda x: qnode(
                    *params[:outer_key_num],
                    params[outer_key_num] * mask + x * shift_vec,
                    *params[outer_key_num + 1 :],
                )
                exp_qnode_grad = qp.grad(qnode, argnums=outer_key_num)
                exp_grad = qp.grad(univariate)
                grad = qp.grad(rec)
                if nums_frequency is None:
                    # Gradient evaluation at reconstruction point not supported for
                    # Dirichlet reconstruction
                    assert np.isclose(
                        grad(pnp.array(x0, requires_grad=True)),
                        exp_qnode_grad(*params)[inner_key],
                    )
                assert np.isclose(
                    grad(pnp.array(x0 + 0.1, requires_grad=True)),
                    exp_grad(pnp.array(x0 + 0.1, requires_grad=True)),
                )
                assert fun_close(grad, exp_grad, pnp.array(10, requires_grad=True))


    @pytest.mark.jax
    @pytest.mark.parametrize(
        "qnode, params, ids, nums_frequency, spectra, shifts, exp_calls",
        test_cases_qnodes,
    )
    def test_differentiability_jax(
        self, qnode, params, ids, nums_frequency, spectra, shifts, exp_calls
    ):
        """Tests the reconstruction and differentiability with JAX."""
        # pylint: disable=cell-var-from-loop
        import jax

        jax.config.update("jax_enable_x64", True)

        params = tuple(jax.numpy.array(par) for par in params)
        qnode = qp.QNode(qnode, dev_1, interface="jax")
        with qp.Tracker(qnode.device) as tracker:
            recons = reconstruct(qnode, ids, nums_frequency, spectra, shifts)(*params)
        assert tracker.totals["executions"] == exp_calls
        arg_names = list(signature(qnode.func).parameters.keys())
        for outer_key in recons:
            outer_key_num = arg_names.index(outer_key)
            for inner_key, rec in recons[outer_key].items():
                x0 = params[outer_key_num]
                if not pnp.isscalar(x0):
                    x0 = x0[inner_key]
                    shift_vec = qp.math.zeros_like(params[outer_key_num])
                    shift_vec = qp.math.scatter_element_add(shift_vec, inner_key, 1.0)
                shift_vec = 1.0 if pnp.isscalar(params[outer_key_num]) else shift_vec
                mask = (
                    0.0
                    if pnp.isscalar(params[outer_key_num])
                    else pnp.ones(qp.math.shape(params[outer_key_num])) - shift_vec
                )
                univariate = lambda x: qnode(
                    *params[:outer_key_num],
                    params[outer_key_num] * mask + x * shift_vec,
                    *params[outer_key_num + 1 :],
                )
                exp_qnode_grad = jax.grad(qnode, argnums=outer_key_num)
                exp_grad = jax.grad(univariate)
                grad = jax.grad(rec)
                assert np.isclose(grad(x0), exp_qnode_grad(*params)[inner_key])
                assert np.isclose(grad(x0 + 0.1), exp_grad(x0 + 0.1))
                assert fun_close(grad, exp_grad, samples=3)


    @pytest.mark.torch
    @pytest.mark.parametrize(
        "qnode, params, ids, nums_frequency, spectra, shifts, exp_calls",
        test_cases_qnodes,
    )
    def test_differentiability_torch(
        self, qnode, params, ids, nums_frequency, spectra, shifts, exp_calls
    ):
        """Tests the reconstruction and differentiability with Torch."""
        # pylint: disable=cell-var-from-loop
        import torch

        qnode = qp.QNode(qnode, dev_1, interface="torch")
        params = tuple(torch.tensor(par, requires_grad=True, dtype=torch.float64) for par in params)
        if spectra is not None:
            spectra = {
                outer_key: {
                    inner_key: torch.tensor(val, dtype=torch.float64)
                    for inner_key, val in outer_val.items()
                }
                for outer_key, outer_val in spectra.items()
            }
        if shifts is not None:
            shifts = {
                outer_key: {
                    inner_key: torch.tensor(val, dtype=torch.float64)
                    for inner_key, val in outer_val.items()
                }
                for outer_key, outer_val in shifts.items()
            }
        with qp.Tracker(qnode.device) as tracker:
            recons = reconstruct(qnode, ids, nums_frequency, spectra, shifts)(*params)
        assert tracker.totals["executions"] == exp_calls
        arg_names = list(signature(qnode.func).parameters.keys())
        for outer_key in recons:
            outer_key_num = arg_names.index(outer_key)
            for inner_key, rec in recons[outer_key].items():
                x0 = params[outer_key_num]
                if not len(qp.math.shape(x0)) == 0:
                    x0 = x0[inner_key]
                    shift_vec = qp.math.zeros_like(params[outer_key_num])
                    shift_vec = qp.math.scatter_element_add(shift_vec, inner_key, 1.0)
                    mask = torch.ones(qp.math.shape(params[outer_key_num])) - shift_vec
                else:
                    shift_vec = 1.0
                    mask = 0.0
                univariate = lambda x: qnode(
                    *params[:outer_key_num],
                    params[outer_key_num] * mask + x * shift_vec,
                    *params[outer_key_num + 1 :],
                )
                exp_qnode_grad = torch.autograd.functional.jacobian(qnode, params)[outer_key_num]

                exp_grad = lambda x: torch.autograd.functional.jacobian(univariate, x)
                grad = lambda x: torch.autograd.functional.jacobian(rec, x)

                assert np.isclose(grad(x0), exp_qnode_grad[inner_key])
                assert np.isclose(grad(x0 + 0.1), exp_grad(x0 + 0.1))
                assert fun_close(
                    grad, exp_grad, zero=torch.tensor(0.0, requires_grad=True), samples=10
                )
