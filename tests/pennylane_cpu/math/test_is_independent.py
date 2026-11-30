# Copyright 2018-2020 Xanadu Quantum Technologies Inc.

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
Unit tests for the :func:`pennylane.math.is_independent` function.
"""


import numpy as np
import pytest


import pennylane as qp


from pennylane.math import is_independent


pytestmark = pytest.mark.all_interfaces


torch = pytest.importorskip("torch")
jax = pytest.importorskip("jax")


dependent_lambdas = [
    lambda x: x,
    lambda x: (x, x),
    lambda x: [x] * 10,
    lambda x: (2.0 * x, x),
    lambda x: 0.0 * x,
    lambda x, y: (0.0 * x, 0.0 * y),
    lambda x: x if x > 0 else 0.0,  # RELU for x>0 is okay numerically
    lambda x: x if x > 0 else 0.0,  # RELU for x<0 is okay numerically
    lambda x: 1.0 if abs(x) < 1e-5 else 0.0,  # delta for x=0 is okay numerically
    lambda x: x if abs(x) < 1e-4 else 0.0,  # x*delta for x=0 is okay
    lambda x: 1.0 if x > 0 else 0.0,  # Heaviside is okay numerically
    lambda x: 1.0 if x > 0 else 0.0,  # Heaviside is okay numerically
    lambda x: qp.math.log(1 + qp.math.exp(100.0 * x)) / 100.0,  # Softplus is okay
    lambda x: qp.math.log(1 + qp.math.exp(100.0 * x)) / 100.0,  # Softplus is okay
]


args_dependent_lambdas = [
    (np.array(1.2),),
    (2.19,),
    (2.19,),
    (1.0,),
    (np.ones((2, 3)),),
    (np.array([2.0, 5.0]), 1.2),
    (1.6,),
    (-2.0,),
    (0.0,),
    (0.0,),
    (-2.0,),
    (2.0,),
    (-0.2,),
    (0.9,),
]


lambdas_expect_torch_fail = [
    False,
    False,
    False,
    False,
    True,
    True,
    False,
    False,
    False,
    True,
    False,
    False,
    False,
    False,
]


def const_circuit(x, y):  # pylint: disable=unused-argument
    qp.RX(0.1, wires=0)
    return qp.expval(qp.PauliZ(0))


def dependent_circuit(x, y, z):  # pylint: disable=unused-argument
    qp.RX(0.1, wires=0)
    qp.RY(y / 2, wires=0)
    qp.RZ(qp.math.sin(z), wires=0)
    return qp.expval(qp.PauliX(0))


class TestIsIndependentAutograd:
    """Tests for is_independent, which tests a function to be
    independent of its inputs, using Autograd."""


    interface = "autograd"


    dev = qp.device("flagquantum.qubit", wires=1)


    constant_functions = [
        qp.QNode(const_circuit, dev, interface=interface),
        lambda x: np.arange(20).reshape((2, 5, 2)),
        lambda x: (np.ones(3), -0.1),
        qp.jacobian(lambda x, y: 4 * x - 2.1 * y, argnums=[0, 1]),
    ]


    args_constant = [
        (0.1, np.array([-2.1, 0.1])),
        (1.2,),
        (np.ones((2, 3)),),
        (np.ones((3, 8)) * 0.1, -0.2 * np.ones((3, 8))),
    ]


    dependent_functions = [
        qp.QNode(dependent_circuit, dev, interface=interface),
        np.array,
        lambda x: np.array(x * 0.0),
        lambda x: (1 + qp.math.tanh(100 * x)) / 2,
        *dependent_lambdas,
    ]


    args_dependent = [
        (0.1, np.array(-2.1), -0.9),
        (-4.1,),
        (-4.1,),
        (np.ones((3, 8)) * 1.1,),
        *args_dependent_lambdas,
    ]


    @pytest.mark.parametrize("func, args", list(zip(constant_functions, args_constant)))
    def test_independent(self, func, args):
        """Tests that an independent function is correctly detected as such."""
        assert is_independent(func, self.interface, args)


    @pytest.mark.parametrize("func, args", list(zip(dependent_functions, args_dependent)))
    def test_dependent(self, func, args):
        """Tests that a dependent function is correctly detected as such."""
        assert not is_independent(func, self.interface, args)


class TestIsIndependentJax:
    """Tests for is_independent, which tests a function to be
    independent of its inputs, using JAX."""


    interface = "jax"


    dev = qp.device("flagquantum.qubit", wires=1)


    constant_functions = [
        qp.QNode(const_circuit, dev, interface=interface),
        lambda x: np.arange(20).reshape((2, 5, 2)),
        lambda x: (np.ones(3), -0.1),
        jax.jacobian(lambda x, y: 4.0 * x - 2.1 * y, argnums=[0, 1]),
    ]


    args_constant = [
        (0.1, np.array([-2.1, 0.1])),
        (1.2,),
        (np.ones((2, 3)),),
        (jax.numpy.ones((3, 8)) * 0.1, -0.2 * jax.numpy.ones((3, 8))),
    ]


    dependent_functions = [
        qp.QNode(dependent_circuit, dev, interface=interface),
        jax.numpy.array,
        lambda x: (1 + qp.math.tanh(1000 * x)) / 2,
        *dependent_lambdas,
    ]


    args_dependent = [
        (0.1, np.array(-2.1), -0.9),
        (-4.1,),
        (jax.numpy.ones((3, 8)) * 1.1,),
        *args_dependent_lambdas,
    ]


    @pytest.mark.parametrize("func, args", list(zip(constant_functions, args_constant)))
    def test_independent(self, func, args):
        """Tests that an independent function is correctly detected as such."""
        assert is_independent(func, self.interface, args)


    @pytest.mark.parametrize("func, args", list(zip(dependent_functions, args_dependent)))
    def test_dependent(self, func, args):
        """Tests that a dependent function is correctly detected as such."""
        assert not is_independent(func, self.interface, args)


class TestIsIndependentTorch:
    """Tests for is_independent, which tests a function to be
    independent of its inputs, using PyTorch."""


    interface = "torch"


    dev = qp.device("flagquantum.qubit", wires=1)


    constant_functions = [
        qp.QNode(const_circuit, dev, interface=interface),
        lambda x: np.arange(20).reshape((2, 5, 2)),
        lambda x: (np.ones(3), -0.1),
    ]


    args_constant = [
        (0.1, torch.tensor([-2.1, 0.1])),
        (1.2,),
        (torch.ones((2, 3)),),
    ]


    dependent_functions = [
        qp.QNode(dependent_circuit, dev, interface=interface),
        torch.as_tensor,
        lambda x: (1 + qp.math.tanh(1000 * x)) / 2,
        *dependent_lambdas,
    ]


    args_dependent = [
        (0.1, torch.tensor(-2.1), -0.9),
        (-4.1,),
        (torch.ones((3, 8)) * 1.1,),
        *args_dependent_lambdas,
    ]


    dependent_expect_torch_fail = [False, False, False, *lambdas_expect_torch_fail]


    @pytest.mark.parametrize("func, args", list(zip(constant_functions, args_constant)))
    def test_independent(self, func, args):
        """Tests that an independent function is correctly detected as such."""
        with pytest.warns(UserWarning, match=r"The function is_independent is only available"):
            assert is_independent(func, self.interface, args)


    @pytest.mark.parametrize(
        "func, args, exp_fail",
        list(zip(dependent_functions, args_dependent, dependent_expect_torch_fail)),
    )
    def test_dependent(self, func, args, exp_fail):
        """Tests that a dependent function is correctly detected as such."""
        with pytest.warns(UserWarning, match=r"The function is_independent is only available"):
            if exp_fail:
                assert is_independent(func, self.interface, args)
            else:
                assert not is_independent(func, self.interface, args)
