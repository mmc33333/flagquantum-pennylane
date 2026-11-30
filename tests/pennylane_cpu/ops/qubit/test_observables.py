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
"""Unit tests for qubit observables."""


import numpy as np
import pytest


import pennylane as qp


@pytest.fixture(autouse=True)
def run_before_tests():
    qp.Hermitian._eigs = {}
    yield


@pytest.mark.xdist_group(name="hermitian_cache_group")
@pytest.mark.usefixtures("tear_down_hermitian")
class TestHermitian:
    """Test the Hermitian observable"""


    @pytest.mark.jax
    def test_jit_execution(self):
        """Test that the Hermitian observable executes correctly under a jitted function."""

        import jax

        dev = qp.device("flagquantum.qubit", wires=2)
        matrix = jax.numpy.array([[1, 0], [0, 1]])

        # Here the matrix is captured and traced
        @jax.jit
        @qp.qnode(dev, interface="jax")
        def circuit(matrix):
            return qp.expval(qp.Hermitian(matrix, wires=[1]))

        assert qp.math.allclose(circuit(matrix), 1.0)

        # Here the matrix is captured as a constant
        @jax.jit
        @qp.qnode(dev, interface="jax")
        def circuit():  # pylint: disable=function-redefined
            return qp.expval(qp.Hermitian(matrix, wires=[1]))

        assert qp.math.allclose(circuit(), 1.0)


class TestProjector:
    """Tests for the projector observable."""


    @pytest.mark.jax
    def test_jit_measurement(self):
        """Test that the measurement of a projector can be jitted."""

        import jax

        @jax.jit
        @qp.qnode(qp.device("flagquantum.qubit"))
        def circuit(state):
            qp.X(1)
            return qp.expval(qp.Projector(state, wires=(0, 1)))

        state00 = jax.numpy.array([0, 0])
        out00 = circuit(state00)
        assert qp.math.allclose(out00, 0)
        state01 = jax.numpy.array([0, 1])
        out01 = circuit(state01)
        assert qp.math.allclose(out01, 1)
        state10 = jax.numpy.array([True, False])
        out10 = circuit(state10)
        assert qp.math.allclose(out10, 0)

        with pytest.raises(ValueError, match=r"Basis state must consist of integers or booleans."):
            circuit(jax.numpy.array([0.5, 0.6]))


class TestBasisStateProjector:
    """Tests for the basis state projector observable."""


    def test_projector_exceptions(self):
        """Tests that the projector construction raises the proper errors on incorrect inputs."""
        dev = qp.device("flagquantum.qubit", wires=2)

        @qp.qnode(dev)
        def circuit(basis_state):
            obs = qp.Projector(basis_state, wires=range(2))
            return qp.expval(obs)

        with pytest.raises(ValueError, match="Basis state must only consist of 0s"):
            basis_state = np.array([0, 2])
            circuit(basis_state)


    def test_integration_batched_state(self):
        dev = qp.device("flagquantum.qubit", wires=1)

        @qp.qnode(dev)
        def circuit(x):
            qp.RX(x, wires=0)
            return qp.expval(qp.Projector([0], wires=0))

        x = np.array([0.4, 0.8, 1.2])
        res = circuit(x)
        assert qp.math.allclose(res, np.cos(x / 2) ** 2)


class TestStateVectorProjector:
    """Tests for state vector projector observable."""


    @pytest.mark.jax
    def test_jit_execution(self):
        """Test that executing a StateVectorProjector can be jitted."""

        import jax

        @jax.jit
        @qp.qnode(qp.device("flagquantum.qubit"))
        def circuit(state):
            return qp.expval(qp.Projector(state, wires=(0, 1)))

        basis_state = jax.numpy.array([1, 1, 1, 1.0]) / 2
        out = circuit(basis_state)
        assert qp.math.allclose(out, 0.25)

        basis_state2 = jax.numpy.array([0, 0, 0, 0])
        assert qp.math.allclose(circuit(basis_state2), 0)
