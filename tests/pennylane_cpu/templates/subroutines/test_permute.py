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
Tests for the Permute template.
"""


import numpy as np
import pytest


import pennylane as qp


class TestDecomposition:
    """Tests that the template defines the correct decomposition."""


    def test_identity_permutation_qnode(self, mocker):
        """Test that identity permutations have no effect on QNodes."""

        dev = qp.device("flagquantum.qubit", wires=4)

        @qp.qnode(dev, interface="autograd")
        def identity_permutation():
            qp.Permute([0, 1, 2, 3], wires=dev.wires)
            return qp.expval(qp.PauliZ(0))

        spy = mocker.spy(identity_permutation.device, "execute")
        identity_permutation()

        # expand the Permute operation
        tape = spy.call_args[0][0][0]

        assert len(tape.operations) == 0


    @pytest.mark.parametrize(
        "permutation_order,expected_wires",
        [
            ([1, 0], [(0, 1)]),
            ([1, 0, 2], [(0, 1)]),
            ([1, 0, 2, 3], [(0, 1)]),
            ([0, 2, 1, 3], [(1, 2)]),
            ([2, 3, 0, 1], [(0, 2), (1, 3)]),
        ],
    )
    def test_two_cycle_permutations_qnode(self, mocker, permutation_order, expected_wires):
        """Test some two-cycles on QNodes."""

        dev = qp.device("flagquantum.qubit", wires=len(permutation_order))

        @qp.qnode(dev, interface="autograd")
        def two_cycle():
            qp.Permute(permutation_order, wires=dev.wires)
            return qp.expval(qp.PauliZ(0))

        spy = mocker.spy(two_cycle.device, "execute")
        two_cycle()

        tape = spy.call_args[0][0][0]

        # Check that the Permute operation was expanded to SWAPs when the QNode
        # is evaluated, and that the wires are the same
        assert all(op.name == "SWAP" for op in tape.operations)
        assert [op.wires.labels for op in tape.operations] == expected_wires


    @pytest.mark.parametrize(
        "permutation_order,expected_wires",
        [
            ([1, 2, 0], [(0, 1), (1, 2)]),
            ([3, 0, 1, 2], [(0, 3), (1, 3), (2, 3)]),
            ([1, 2, 3, 0], [(0, 1), (1, 2), (2, 3)]),
        ],
    )
    def test_cyclic_permutations_qnode(self, mocker, permutation_order, expected_wires):
        """Test more general cycles on QNodes."""

        dev = qp.device("flagquantum.qubit", wires=len(permutation_order))

        @qp.qnode(dev, interface="autograd")
        def cycle():
            qp.Permute(permutation_order, wires=dev.wires)
            return qp.expval(qp.PauliZ(0))

        spy = mocker.spy(cycle.device, "execute")
        cycle()

        tape = spy.call_args[0][0][0]

        # Check that the Permute operation was expanded to SWAPs when the QNode
        # is evaluated, and that the wires are the same
        assert all(op.name == "SWAP" for op in tape.operations)
        assert [op.wires.labels for op in tape.operations] == expected_wires


    @pytest.mark.parametrize(
        "permutation_order,expected_wires",
        [
            ([3, 0, 2, 1], [(0, 3), (1, 3)]),
            ([1, 3, 0, 4, 2], [(0, 1), (1, 3), (2, 3), (3, 4)]),
            ([5, 1, 4, 2, 3, 0], [(0, 5), (2, 4), (3, 4)]),
        ],
    )
    def test_arbitrary_permutations_qnode(self, mocker, permutation_order, expected_wires):
        """Test arbitrarily generated permutations on QNodes."""

        dev = qp.device("flagquantum.qubit", wires=len(permutation_order))

        @qp.qnode(dev, interface="autograd")
        def arbitrary_perm():
            qp.Permute(permutation_order, wires=dev.wires)
            return qp.expval(qp.PauliZ(0))

        spy = mocker.spy(arbitrary_perm.device, "execute")
        arbitrary_perm()

        tape = spy.call_args[0][0][0]

        # Check that the Permute operation was expanded to SWAPs when the QNode
        # is evaluated, and that the wires are the same
        assert all(op.name == "SWAP" for op in tape.operations)
        assert [op.wires.labels for op in tape.operations] == expected_wires


    @pytest.mark.parametrize(
        "num_wires,permutation_order,wire_subset,expected_wires",
        [
            (3, [1, 0], [0, 1], [(0, 1)]),
            (4, [3, 0, 2], [0, 2, 3], [(0, 3), (2, 3)]),
            (6, [4, 2, 1, 3], [1, 2, 3, 4], [(1, 4), (3, 4)]),
        ],
    )
    def test_subset_permutations_qnode(
        self, mocker, num_wires, permutation_order, wire_subset, expected_wires
    ):
        """Test permutation of wire subsets on QNodes."""

        dev = qp.device("flagquantum.qubit", wires=num_wires)

        @qp.qnode(dev, interface="autograd")
        def subset_perm():
            qp.Permute(permutation_order, wires=wire_subset)
            return qp.expval(qp.PauliZ(0))

        spy = mocker.spy(subset_perm.device, "execute")
        subset_perm()

        tape = spy.call_args[0][0][0]

        # Check that the Permute operation was expanded to SWAPs when the QNode
        # is evaluated, and that the wires are the same
        assert all(op.name == "SWAP" for op in tape.operations)
        assert [op.wires.labels for op in tape.operations] == expected_wires


    def test_custom_wire_labels(self, tol):
        """Test that template can deal with non-numeric, nonconsecutive wire labels."""

        permutation = [3, 0, 2, 1]
        permutation2 = ["o", "z", "k", "a"]
        dev = qp.device("flagquantum.qubit", wires=4)
        dev2 = qp.device("flagquantum.qubit", wires=["z", "a", "k", "o"])

        @qp.qnode(dev)
        def circuit():
            qp.Permute(permutation, wires=range(4))
            return qp.expval(qp.Identity(0)), qp.state()

        @qp.qnode(dev2)
        def circuit2():
            qp.Permute(permutation2, wires=["z", "a", "k", "o"])
            return qp.expval(qp.Identity("z")), qp.state()

        res1, state1 = circuit()
        res2, state2 = circuit2()

        assert np.allclose(res1, res2, atol=tol, rtol=0)
        assert np.allclose(state1, state2, atol=tol, rtol=0)


    @pytest.mark.jax
    def test_jax_jit(self):
        """Tests the template is correctly compiled with JAX JIT."""
        import jax

        dev = qp.device("flagquantum.qubit", wires=5)

        @qp.qnode(dev)
        def apply_perm():
            qp.Permute([4, 2, 0, 1, 3], wires=dev.wires)
            return qp.expval(qp.Z(0))

        jit_perm = jax.jit(apply_perm)

        assert qp.math.allclose(apply_perm(), jit_perm())


class TestInputs:
    """Test inputs and pre-processing."""


    @pytest.mark.parametrize(
        "permutation_order,expected_error_message",
        [
            ([0], "Permutations must involve at least 2 qubits."),
            ([0, 1, 2], "Permutation must specify outcome of all wires."),
            ([0, 1, 1, 3], "Values in a permutation must all be unique"),
            ([4, 3, 2, 1], "not present in wire set"),
        ],
    )
    def test_invalid_inputs_qnodes(self, permutation_order, expected_error_message):
        """Tests if errors are thrown for invalid permutations with QNodes."""

        dev = qp.device("flagquantum.qubit", wires=4)

        @qp.qnode(dev)
        def permute_qubits():
            qp.Permute(permutation_order, wires=dev.wires)
            return qp.expval(qp.PauliZ(0))

        with pytest.raises(ValueError, match=expected_error_message):
            permute_qubits()
