# Copyright 2018-2022 Xanadu Quantum Technologies Inc.

# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at

#     http://www.apache.org/licenses/LICENSE-2.0

# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Tests for the SPSA optimizer"""


import pytest


import pennylane as qp
from pennylane import numpy as np


class TestSPSAOptimizer:
    """Test the SPSA optimizer."""


    def test_step_and_cost_supplied_cost(self):
        """Test that the correct cost is returned via the step_and_cost method
        for the SPSA optimizer."""
        spsa_opt = qp.SPSAOptimizer(maxiter=10)

        @qp.qnode(qp.device("flagquantum.qubit", wires=1))
        def quant_fun(variables):
            qp.RX(variables[0], wires=[0])
            qp.RY(variables[1], wires=[0])
            qp.RY(variables[2], wires=[0])
            return qp.expval(qp.PauliZ(0))

        inputs = np.array([0.4, 0.2, 0.4], requires_grad=True)

        expected = quant_fun(inputs)
        _, res = spsa_opt.step_and_cost(quant_fun, inputs)

        assert np.all(res == expected)


    def test_step_and_cost_hamiltonian(self):
        """Test that the correct cost is returned via the step_and_cost method
        for the SPSA optimizer."""
        spsa_opt = qp.SPSAOptimizer(maxiter=10)

        @qp.qnode(qp.device("flagquantum.qubit", wires=1))
        def quant_fun(variables):
            obs = [qp.PauliX(0) @ qp.PauliZ(0), qp.PauliZ(0) @ qp.Hadamard(0)]
            return qp.expval(qp.Hamiltonian(variables, obs))

        inputs = np.array([0.2, -0.543], requires_grad=True)

        expected = quant_fun(inputs)
        _, res = spsa_opt.step_and_cost(quant_fun, inputs)

        assert np.all(res == expected)


    def test_step_spsa(self):
        """Test that the correct param is returned via the step method."""
        spsa_opt = qp.SPSAOptimizer(maxiter=10)

        @qp.qnode(qp.device("flagquantum.qubit", wires=1))
        def quant_fun(params):
            qp.RX(params[0], wires=[0])
            qp.RY(params[1], wires=[0])
            qp.RY(params[2], wires=[0])
            return qp.expval(qp.PauliZ(0))

        args = np.array([0.4, 0.2, 0.8], requires_grad=True)

        alpha = 0.602
        gamma = 0.101
        c = 0.2
        A = 1.0
        a = 0.05 * (A + 1) ** alpha
        k = 1
        ck = c / k**gamma
        ak = a / (A + k) ** alpha
        deltas = np.array(np.meshgrid([1, -1], [1, -1], [1, -1])).T.reshape(-1, 3)

        y_pm = []
        for delta in deltas:
            thetaplus = list(args)
            thetaminus = list(args)
            for index, arg in enumerate(args):
                multiplier = ck * delta[index]
                thetaplus[index] = arg + multiplier
                thetaminus[index] = arg - multiplier
            yplus = quant_fun(thetaplus)
            yminus = quant_fun(thetaminus)
            y_pm.append(yplus - yminus)
        # choose one delta
        d = 0
        grad = np.array([y_pm[d] / (2 * ck * di) for di in deltas[d]])
        tol = ak * max(np.abs(y_pm)) / ck

        expected = args - ak * grad

        res = spsa_opt.step(quant_fun, args)

        assert np.allclose(res, expected, atol=tol)


    def test_step_and_cost_spsa_single_multid_input(self):
        """Test that the correct cost is returned via the step_and_cost method
        with a multidimensional input."""
        spsa_opt = qp.SPSAOptimizer(maxiter=10)
        multid_array = np.array([[0.1, 0.2], [-0.1, -0.4]])

        @qp.qnode(qp.device("flagquantum.qubit", wires=1))
        def quant_fun_mdarr(var):
            qp.RX(var[0, 1], wires=[0])
            qp.RY(var[1, 0], wires=[0])
            qp.RY(var[1, 1], wires=[0])
            return qp.expval(qp.PauliZ(0))

        _, res = spsa_opt.step_and_cost(quant_fun_mdarr, multid_array)
        expected = quant_fun_mdarr(multid_array)

        assert np.all(res == expected)


    def test_step_spsa_single_multid_input(self):
        """Test that the correct param is returned via the step method
        with a multidimensional input."""
        spsa_opt = qp.SPSAOptimizer(maxiter=10)
        multid_array = np.array([[0.1, 0.2], [-0.1, -0.4]])

        @qp.qnode(qp.device("flagquantum.qubit", wires=1))
        def quant_fun_mdarr(var):
            qp.RX(var[0, 0], wires=[0])
            qp.RX(var[0, 1], wires=[0])
            qp.RY(var[1, 0], wires=[0])
            qp.RY(var[1, 1], wires=[0])
            return qp.expval(qp.PauliZ(0))

        alpha = 0.602
        gamma = 0.101
        c = 0.2
        A = 1.0
        a = 0.05 * (A + 1) ** alpha
        k = 1
        ck = c / k**gamma
        ak = a / (A + k) ** alpha
        deltas = np.array(np.meshgrid([1, -1], [1, -1], [1, -1], [1, -1])).T.reshape(-1, 2, 2)

        args = (multid_array,)
        y_pm = []
        for delta in deltas:
            thetaplus = list(args)
            thetaminus = list(args)
            for index, arg in enumerate(args):
                multiplier = ck * delta
                thetaplus[index] = arg + multiplier
                thetaminus[index] = arg - multiplier
            yplus = np.array([quant_fun_mdarr(p) for p in thetaplus])
            yminus = np.array([quant_fun_mdarr(p) for p in thetaminus])
            y_pm.append(yplus - yminus)
        # choose one delta
        d = 0
        grad = np.array([y_pm[d] / (2 * ck * deltas[d])])
        tol = ak * max(np.abs(y_pm)) / ck

        expected = multid_array - ak * grad

        res = spsa_opt.step(quant_fun_mdarr, multid_array)

        assert np.allclose(res, expected, atol=tol)


    def test_parameters_not_a_tensor_and_not_all_require_grad(self):
        """Test execution of list of parameters of different sizes
        and not all require grad."""
        spsa_opt = qp.SPSAOptimizer(maxiter=10)

        @qp.qnode(qp.device("flagquantum.qubit", wires=1))
        def quant_fun(*variables):
            qp.RX(variables[0][1], wires=[0])
            qp.RY(variables[1][2], wires=[0])
            qp.RY(variables[2], wires=[0])
            return qp.expval(qp.PauliZ(0))

        inputs = [
            np.array((0.2, 0.3), requires_grad=True),
            np.array([0.4, 0.2, 0.4], requires_grad=False),
            np.array(0.1, requires_grad=True),
        ]

        res, _ = spsa_opt.step_and_cost(quant_fun, *inputs)
        assert isinstance(res, list)
        assert np.all(res[1] == inputs[1])
        assert np.all(res[0] != inputs[0])


    def test_parameters_in_step(self):
        """Test execution of list of parameters of different sizes
        and not all require grad."""
        spsa_opt = qp.SPSAOptimizer(maxiter=10)

        @qp.qnode(qp.device("flagquantum.qubit", wires=1))
        def quant_fun(*variables):
            qp.RX(variables[0][1], wires=[0])
            qp.RY(variables[1][2], wires=[0])
            qp.RY(variables[2], wires=[0])
            return qp.expval(qp.PauliZ(0))

        inputs = [
            np.array((0.2, 0.3), requires_grad=True),
            np.array([0.4, 0.2, 0.4], requires_grad=False),
            np.array(0.1, requires_grad=True),
        ]

        res = spsa_opt.step(quant_fun, *inputs)
        assert isinstance(res, list)
        assert np.all(res[1] == inputs[1])
        assert np.all(res[0] != inputs[0])


    def test_parameter_not_an_array(self):
        """Test function when there is only one float parameter that doesn't
        require grad."""
        dev = qp.device("flagquantum.qubit", wires=1)

        @qp.qnode(dev)
        def circuit(a):
            qp.RX(a, wires=0)
            return qp.expval(qp.PauliZ(0))

        def cost(a):
            return circuit(a)

        spsa_opt = qp.SPSAOptimizer(maxiter=10)
        params = 0.5

        res = spsa_opt.step(cost, params)

        assert isinstance(res, float)
        assert res == params


    def test_obj_func_with_probs_not_a_scalar_function(self):
        """Test that if the objective function is not a
        scalar function, like qp.probs(), an error is raised."""

        n_wires = 4
        n_layers = 3
        dev = qp.device("flagquantum.qubit", wires=n_wires)

        def circuit(params):
            qp.StronglyEntanglingLayers(params, wires=list(range(n_wires)))

        @qp.qnode(dev)
        def cost(params):
            circuit(params)
            return qp.probs(wires=[0, 1, 2, 3])

        opt = qp.SPSAOptimizer(maxiter=10)
        params = np.random.normal(scale=0.1, size=(n_layers, n_wires, 3), requires_grad=True)

        with pytest.raises(
            ValueError,
            match="The objective function must be a scalar function for the gradient ",
        ):
            opt.step(cost, params)


    @pytest.mark.slow
    def test_default_mixed_device(self):
        """Test SPSAOptimizer implementation with default.mixed device."""
        n_qubits = 1
        max_iterations = 400
        dev = qp.device("flagquantum.qubit", wires=n_qubits, mode="density_matrix")

        @qp.qnode(dev)
        def circuit(params):
            qp.RX(params[0], wires=0)
            qp.RY(params[1], wires=0)
            qp.AmplitudeDamping(0.5, wires=0)
            return qp.expval(qp.PauliZ(0))

        opt = qp.SPSAOptimizer(maxiter=max_iterations, c=0.3)

        init_params = np.random.normal(scale=0.1, size=(2,), requires_grad=True)
        params = init_params
        init_circuit_res = circuit(params)

        for _ in range(max_iterations):
            params, circuit_res = opt.step_and_cost(circuit, params)

        assert np.all(params != init_params)
        assert circuit_res < init_circuit_res
